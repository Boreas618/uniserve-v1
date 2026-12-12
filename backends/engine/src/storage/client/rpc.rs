//! Storage Server control-plane RPCs: tensor lookup/allocation/publication, quota and
//! reservation enforcement, retention bookkeeping, and transfer sessions.

use std::collections::{BTreeMap, BTreeSet};
use std::os::fd::OwnedFd;

use platform::{Background, DeviceId};
use service::lock;
use storage::protocol::{
    ErrorKind, Priority, Request, Response, Rounds, Sharing, Span, TaskStatus, TensorListing,
    Tensors, Usage,
};
use storage::{
    HostStorage, Key, Location, Mode, Quota, RetainedWeights, Segment, StorageRecord, StorageTag,
    TensorRecord,
};

use super::exclusive::untaken_device_bytes;
use super::transport::{decode_tensors, unexpected_response};
use super::{StorageClient, byte_tensor, quota_limit, segment_name, storage_error, storage_of};
use crate::error::{Error, Result};
use crate::storage::allocation::{Storage, await_returned};
use crate::storage::capacity::CapacityPlanner;
use crate::storage::exclusive::{ExclusiveConfig, SegmentPart, SegmentedConfig};

/// Result of a batch allocation RPC: `(storage_id, record, memfd)` per allocated segment.
pub(super) type AllocatedBatch = Vec<(u64, StorageRecord, OwnedFd)>;

impl StorageClient {
    /// Lists all storages and tensors held by the host's Storage Server.
    pub fn list(&self, what: &str) -> Result<storage::Listing> {
        self.list_raw().map_err(|error| storage_error(what, error))
    }

    /// Attaches or extends a temporary switch-time host region on this head's open buffer pool
    /// session (`Request::AttachHost`), returning `(region_number, active_units, limit_units)`.
    pub(crate) fn attach_host_with_limit(
        &self,
        attach: storage::runtime::HostAttachment,
    ) -> anyhow::Result<(u8, u32, u32)> {
        match self
            .inner
            .transport
            .request(&Request::AttachHost(attach))
            .map_err(|error| anyhow::anyhow!("attaching a switch-time host region: {error}"))?
            .0
        {
            Response::HostAttached {
                region,
                units,
                limit,
            } => Ok((region, units, limit)),
            other => Err(anyhow::Error::new(unexpected_response(
                "attach_host",
                &other,
            ))),
        }
    }

    /// Reserves `units` free units of switch-time host region `region` of this head's open
    /// buffer pool session for the stores of one reclaim (`Request::ReserveHost`), growing the
    /// region to at most `limit` active units for it. Returns `Ok((reservation, active_units))`,
    /// the reservation's number, which the stores name, and the region's active units on this
    /// host after the growth; or `Err(lacking)`, the units the region lacks, when the limit, its
    /// address range or the host's memory cannot hold the growth, reserving nothing.
    pub(crate) fn reserve_host(
        &self,
        region: String,
        (units, limit): (u32, u32),
    ) -> anyhow::Result<std::result::Result<(u64, u32), u32>> {
        match self
            .inner
            .transport
            .request(&Request::ReserveHost {
                region,
                units,
                limit,
            })
            .map_err(|error| anyhow::anyhow!("reserving switch-time host region units: {error}"))?
            .0
        {
            Response::HostReserved { reservation, units } => Ok(Ok((reservation, units))),
            Response::HostShort { units, .. } => Ok(Err(units)),
            other => Err(anyhow::Error::new(unexpected_response(
                "reserve_host",
                &other,
            ))),
        }
    }

    /// Ends reservation `reservation` of this head's open buffer pool session
    /// (`Request::EndReservation`): the units it still holds return to every store.
    pub(crate) fn end_reservation(&self, reservation: u64) -> anyhow::Result<()> {
        match self
            .inner
            .transport
            .request(&Request::EndReservation { reservation })
            .map_err(|error| anyhow::anyhow!("ending a host region reservation: {error}"))?
            .0
        {
            Response::ReservationEnded => Ok(()),
            other => Err(anyhow::Error::new(unexpected_response(
                "end_reservation",
                &other,
            ))),
        }
    }

    /// Detaches a temporary switch-time host region from this head's open buffer pool session
    /// (`Request::DetachHost`), returning whether the region was retired by the last holder.
    pub(crate) fn detach_host(&self, region: String) -> anyhow::Result<bool> {
        match self
            .inner
            .transport
            .request(&Request::DetachHost { region })
            .map_err(|error| anyhow::anyhow!("detaching a switch-time host region: {error}"))?
            .0
        {
            Response::HostDetached { retired } => Ok(retired),
            other => Err(anyhow::Error::new(unexpected_response(
                "detach_host",
                &other,
            ))),
        }
    }

    fn list_raw(&self) -> storage::Result<storage::Listing> {
        match self.inner.transport.request(&Request::List)?.0 {
            Response::Listing(listing) => Ok(*listing),
            other => Err(unexpected_response("list", &other)),
        }
    }

    /// Reads the copies of `keys` at `at` (every location when empty) in `mode`.
    pub fn get(
        &self,
        what: &str,
        keys: Vec<Key>,
        mode: Mode,
        at: Vec<Location>,
    ) -> Result<(Tensors, Vec<OwnedFd>)> {
        self.get_raw(keys, mode, at)
            .map_err(|error| storage_error(what, error))
    }

    pub(super) fn get_raw(
        &self,
        keys: Vec<Key>,
        mode: Mode,
        at: Vec<Location>,
    ) -> storage::Result<(Tensors, Vec<OwnedFd>)> {
        decode_tensors(
            self.inner
                .transport
                .request(&Request::Get { keys, mode, at })?,
        )
    }

    /// Allocates one storage of at least `bytes` at `location`.
    pub(crate) fn allocate(
        &self,
        what: &str,
        location: Location,
        bytes: u64,
        segment: Option<Segment>,
    ) -> Result<(u64, StorageRecord, OwnedFd)> {
        self.allocate_raw(location, bytes, segment)
            .map_err(|error| storage_error(what, error))
    }

    pub(super) fn allocate_raw(
        &self,
        location: Location,
        bytes: u64,
        segment: Option<Segment>,
    ) -> storage::Result<(u64, StorageRecord, OwnedFd)> {
        match self.inner.transport.request(&Request::Allocate {
            location,
            bytes,
            segment,
        })? {
            (Response::Allocated { storage, record }, descriptors) => {
                let mut descriptors = descriptors.into_iter();
                match (descriptors.next(), descriptors.next()) {
                    (Some(descriptor), None) => Ok((storage, record, descriptor)),
                    _ => Err(storage::Error::Protocol(
                        "an allocation arrived without its one descriptor".to_owned(),
                    )),
                }
            }
            (other, _) => Err(unexpected_response("allocate", &other)),
        }
    }

    /// Allocates a batch of storages atomically at `location` (Protocol v53+).
    pub(crate) fn allocate_batch(
        &self,
        what: &str,
        location: Location,
        sizes: Vec<u64>,
    ) -> Result<Vec<(u64, StorageRecord, OwnedFd)>> {
        self.allocate_batch_raw(location, sizes, Vec::new())
            .map_err(|error| storage_error(what, error))
    }

    /// Allocates a batch of storages atomically at `location`, tagging each storage with its
    /// corresponding cache `Segment` so Storage Server indexes and accounts for every batched
    /// segment identically to single-storage [`Self::allocate`].
    pub(crate) fn allocate_batch_segments(
        &self,
        what: &str,
        location: Location,
        sizes: Vec<u64>,
        segments: Vec<Option<Segment>>,
    ) -> Result<Vec<(u64, StorageRecord, OwnedFd)>> {
        self.allocate_batch_raw(location, sizes, segments)
            .map_err(|error| storage_error(what, error))
    }

    /// Like [`Self::allocate_batch`], surfacing [`ErrorKind::Quota`] refusals as `Ok(Err(message))`.
    pub(crate) fn allocate_batch_within_quota(
        &self,
        what: &str,
        location: Location,
        sizes: Vec<u64>,
    ) -> Result<std::result::Result<AllocatedBatch, String>> {
        match self.allocate_batch_raw(location, sizes, Vec::new()) {
            Ok(granted) => Ok(Ok(granted)),
            Err(storage::Error::Server {
                kind: ErrorKind::Quota,
                message,
            }) => Ok(Err(message)),
            Err(error) => Err(storage_error(what, error)),
        }
    }

    pub(super) fn allocate_batch_raw(
        &self,
        location: Location,
        sizes: Vec<u64>,
        segments: Vec<Option<Segment>>,
    ) -> storage::Result<Vec<(u64, StorageRecord, OwnedFd)>> {
        if sizes.is_empty() {
            return Ok(Vec::new());
        }
        let expected = sizes.len();
        match self.inner.transport.request(&Request::AllocateBatch {
            location,
            sizes,
            segments,
        })? {
            (Response::AllocatedBatch { storages }, descriptors) => {
                if storages.len() != expected || descriptors.len() != expected {
                    return Err(storage::Error::Protocol(format!(
                        "allocate_batch returned {} records and {} descriptors for {expected} requested",
                        storages.len(),
                        descriptors.len()
                    )));
                }
                Ok(storages
                    .into_iter()
                    .zip(descriptors)
                    .map(|((storage, record), descriptor)| (storage, record, descriptor))
                    .collect())
            }
            (other, _) => Err(unexpected_response("allocate_batch", &other)),
        }
    }

    /// Publishes `tensors` backed by `storages` (or frees `storages` when `tensors` is empty).
    pub(crate) fn put(
        &self,
        what: &str,
        storages: Vec<u64>,
        tensors: Vec<TensorRecord>,
    ) -> Result<()> {
        self.put_raw(storages, tensors)
            .map_err(|error| storage_error(what, error))
    }

    pub(super) fn put_raw(
        &self,
        storages: Vec<u64>,
        tensors: Vec<TensorRecord>,
    ) -> storage::Result<()> {
        match self
            .inner
            .transport
            .request(&Request::Put { storages, tensors })?
            .0
        {
            Response::Put => Ok(()),
            other => Err(unexpected_response("put", &other)),
        }
    }

    /// Retains `keys` at `at` (every location when empty), releasing other retained tensors there.
    pub(crate) fn retain(&self, what: &str, keys: Vec<Key>, at: Vec<Location>) -> Result<u64> {
        self.retain_raw(keys, at)
            .map_err(|error| storage_error(what, error))
    }

    /// Ends this rank's retention of `keys` at `at` (every location when empty) without disturbing
    /// other tensors retained by the same `(scope, epoch)`.
    pub(crate) fn unretain(&self, what: &str, keys: Vec<Key>, at: Vec<Location>) -> Result<u64> {
        self.unretain_raw(keys, at)
            .map_err(|error| storage_error(what, error))
    }

    pub(super) fn retain_raw(&self, keys: Vec<Key>, at: Vec<Location>) -> storage::Result<u64> {
        match self
            .inner
            .transport
            .request(&Request::Retain { keys, at })?
            .0
        {
            Response::Retained { released } => Ok(released),
            other => Err(unexpected_response("retain", &other)),
        }
    }

    pub(super) fn unretain_raw(&self, keys: Vec<Key>, at: Vec<Location>) -> storage::Result<u64> {
        match self
            .inner
            .transport
            .request(&Request::Unretain { keys, at })?
            .0
        {
            Response::Retained { released } => Ok(released),
            other => Err(unexpected_response("unretain", &other)),
        }
    }

    /// Derives `tensors` via Transfer Server `spans` in `rounds`, surfacing quota refusals as
    /// `Ok(Err(message))`.
    pub(crate) fn derive_within_quota(
        &self,
        what: &str,
        tensors: Vec<(Location, TensorRecord)>,
        spans: Vec<Span>,
        rounds: Rounds,
    ) -> Result<std::result::Result<u64, String>> {
        let request = Request::Derive {
            tensors,
            spans,
            rounds,
        };
        match self.inner.transport.request(&request) {
            Ok((Response::Derived { bytes }, _)) => Ok(Ok(bytes)),
            Ok((other, _)) => Err(storage_error(what, unexpected_response("derive", &other))),
            Err(storage::Error::Server {
                kind: ErrorKind::Quota,
                message,
            }) => Ok(Err(message)),
            Err(error) => Err(storage_error(what, error)),
        }
    }

    /// Submits `spans` as one transfer task and blocks until `Event::TaskEnded` reports its outcome.
    pub(crate) fn copy_and_wait(
        &self,
        what: &str,
        spans: Vec<Span>,
        priority: Priority,
        update: u64,
    ) -> Result<(u64, u64, TaskStatus)> {
        let task = match self
            .inner
            .transport
            .request(&Request::Submit {
                spans,
                priority,
                update,
                token: None,
            })
            .map_err(|error| storage_error(what, error))?
            .0
        {
            Response::Submitted { task } => task,
            other => {
                return Err(storage_error(what, unexpected_response("submit", &other)));
            }
        };
        let (bytes, status) = self
            .inner
            .transport
            .wait_task(task)
            .map_err(|error| storage_error(what, error))?;
        Ok((task, bytes, status))
    }

    /// Opens a Transfer Server GPU-context session covering `gpus`.
    pub(crate) fn open_transfer_session(&self, what: &str, gpus: Vec<[u8; 16]>) -> Result<u64> {
        self.open_session_raw(gpus)
            .map_err(|error| storage_error(what, error))
    }

    pub(super) fn open_session_raw(&self, gpus: Vec<[u8; 16]>) -> storage::Result<u64> {
        match self
            .inner
            .transport
            .request(&Request::OpenSession { gpus })?
            .0
        {
            Response::SessionOpened { session } => Ok(session),
            other => Err(unexpected_response("open session", &other)),
        }
    }

    /// Closes a Transfer Server GPU-context session.
    pub(crate) fn close_transfer_session(&self, what: &str, session: u64) -> Result<()> {
        self.close_session_raw(session)
            .map_err(|error| storage_error(what, error))
    }

    pub(super) fn close_session_raw(&self, session: u64) -> storage::Result<()> {
        match self
            .inner
            .transport
            .request(&Request::CloseSession { session })?
            .0
        {
            Response::SessionClosed => Ok(()),
            other => Err(unexpected_response("close session", &other)),
        }
    }

    /// Reads the shared tensors and weights manifests retained by peer Storage Server `endpoint`.
    pub(crate) fn peer_weights(&self, what: &str, endpoint: String) -> Result<RetainedWeights> {
        match self
            .inner
            .transport
            .request(&Request::PeerWeights { endpoint })
            .map_err(|error| storage_error(what, error))?
            .0
        {
            Response::Weights(weights) => Ok(weights),
            other => Err(storage_error(
                what,
                unexpected_response("peer_weights", &other),
            )),
        }
    }

    pub(super) fn usage_raw(&self, gpus: Vec<[u8; 16]>) -> storage::Result<Usage> {
        match self.inner.transport.request(&Request::Usage { gpus })?.0 {
            Response::Usage(usage) => Ok(usage),
            other => Err(unexpected_response("usage", &other)),
        }
    }

    pub(super) fn locations(&self) -> Vec<Location> {
        lock(&self.inner.local).locations()
    }

    /// The UUID of `device`, which the keys and records of its storage name.
    pub(in crate::storage) fn gpu(&self, device: DeviceId) -> Result<[u8; 16]> {
        if let Some(&uuid) = lock(&self.inner.local).gpus.get(&device.0) {
            return Ok(uuid);
        }
        let uuid = device.uuid()?.0;
        lock(&self.inner.local).gpus.insert(device.0, uuid);
        Ok(uuid)
    }

    /// Records keys retained at the Storage Server, keeping the local retention set complete so
    /// [`Self::release_keys`] avoids full-server `list()` round trips.
    pub(crate) fn record_retained(&self, keys: impl IntoIterator<Item = Key>) {
        lock(&self.inner.local).retained.extend(keys);
    }

    /// [`Self::record_retained`] for copies at `location`, which may lie outside the rank's own
    /// locations (another GPU of the host): every later restatement of what the rank retains
    /// names that location, so it keeps those copies until the rank releases them.
    pub(crate) fn record_retained_at(
        &self,
        keys: impl IntoIterator<Item = Key>,
        location: Location,
    ) {
        let mut local = lock(&self.inner.local);
        local.retained.extend(keys);
        local.elsewhere.insert(location);
    }

    /// Ends the epoch's retention of `keys` at the rank's locations, as the rank doing `doing`.
    pub(in crate::storage) fn end_retention(
        &self,
        keys: &BTreeSet<Key>,
        doing: &str,
    ) -> Result<()> {
        self.release_keys(keys, doing)
    }

    /// The key of an exclusive storage of the rank: the digest of its scope, the epoch of its
    /// region's memory (the rank's own for a storage of no segmented region), its name, its
    /// length and its GPU. It covers the storage's shape only, so every epoch that names the
    /// region, and a restart of the epoch, maps the storage again whatever else changed.
    pub(super) fn exclusive_key(
        &self,
        config: &ExclusiveConfig<'_>,
        gpu: &[u8; 16],
    ) -> Result<Key> {
        Ok(storage::key::exclusive(
            self.rank_scope()?,
            config.name,
            config.bytes as u64,
            gpu,
            config.epoch.unwrap_or(self.inner.epoch),
        ))
    }

    /// The key of one part of a segmented storage, as the exclusive storage
    /// `{name}#{column}/{ordinal}` of the part's length that the segment's epoch created.
    pub(super) fn part_key(&self, name: &str, part: &SegmentPart, gpu: &[u8; 16]) -> Result<Key> {
        Ok(storage::key::exclusive(
            self.rank_scope()?,
            &segment_name(name, part),
            part.length as u64,
            gpu,
            part.segment.epoch,
        ))
    }

    /// The scope's retained device bytes on `device`, which NVML attributes to no process: the
    /// bytes of the storages the rank uses (its weights and the exclusive storages it took), and
    /// the bytes of the exclusive storages a predecessor left that the rank has not taken.
    ///
    /// The owners take the second again, or release them when their shape changed, before
    /// allocating storage of their own, so a rank sizing its memory counts the first as its
    /// own and the second as free.
    pub(crate) fn scope_bytes(&self, device: DeviceId) -> Result<(u64, u64)> {
        let scope = self.rank_scope()?;
        let gpu = self.gpu(device)?;
        let listing = self.list("listing the storage server")?;

        let total: u64 = listing
            .device_bytes
            .iter()
            .filter(|entry| {
                entry.gpu == Some(gpu) && entry.scope == *scope && entry.epoch == self.inner.epoch
            })
            .map(|entry| entry.bytes)
            .sum();

        let untaken = {
            let local = lock(&self.inner.local);
            untaken_device_bytes(&listing, scope, self.inner.epoch, gpu, &local.taken).min(total)
        };

        Ok((total.saturating_sub(untaken), untaken))
    }

    /// Releases the exclusive storages a predecessor left that no owner of this rank took and
    /// that `taking` does not take now, of the owner `owner` alone when it names one.
    pub(super) fn release_untaken(
        &self,
        taking: &BTreeSet<Key>,
        owner: Option<&str>,
    ) -> Result<()> {
        let listing = self.list("listing the storage server")?;

        let (keep, untaken, at) = {
            let local = lock(&self.inner.local);
            let mut keep = Vec::new();
            let mut untaken = 0usize;
            for tensor in listing.tensors.iter().filter(|tensor| self.retains(tensor)) {
                if tensor.access == Sharing::Private
                    && owner.is_none_or(|owner| storage_of(&tensor.name) == owner)
                    && !local.taken.contains(&tensor.key)
                    && !taking.contains(&tensor.key)
                {
                    untaken += 1;
                } else {
                    keep.push(tensor.key);
                }
            }
            (keep, untaken, local.locations())
        };

        if untaken > 0 {
            self.retain("releasing untaken storages", keep.clone(), at)?;
            tracing::info!(
                released = untaken,
                "released exclusive storages no owner takes again"
            );
        }
        let mut local = lock(&self.inner.local);
        local.retained = keep.into_iter().collect();
        local.retained_synced = true;
        Ok(())
    }

    /// The Storage Server's half of taking the segmented storage of `config`, whose parts are
    /// retained under `keys` in their order.
    pub(super) fn take_parts(
        &self,
        config: &SegmentedConfig<'_>,
        keys: &[Option<Key>],
    ) -> Result<(Tensors, Vec<OwnedFd>)> {
        let retained_count = keys
            .iter()
            .zip(config.parts)
            .filter(|(key, part)| key.is_some() && part.is_retained())
            .count();
        let wanted: Vec<Key> = keys
            .iter()
            .zip(config.parts)
            .filter_map(|(key, part)| {
                (part.is_retained() && part.create)
                    .then_some(*key)
                    .flatten()
            })
            .collect();
        let has_ungranted = wanted.len() < retained_count;
        let (got, descriptors) = if wanted.is_empty() {
            (
                Tensors {
                    tensors: Vec::new(),
                    storages: Vec::new(),
                    missing: Vec::new(),
                },
                Vec::new(),
            )
        } else {
            self.get(
                "taking a segmented storage",
                wanted,
                Mode::Standby,
                Vec::new(),
            )?
        };

        if (!got.missing.is_empty() || has_ungranted) && retained_count > 0 {
            let taking = got.tensors.iter().map(|tensor| tensor.key).collect();
            self.release_untaken(&taking, Some(config.name))?;
        }
        Ok((got, descriptors))
    }

    /// Ends the epoch's retention of `keys` alone.
    pub(super) fn release_keys(&self, keys: &BTreeSet<Key>, doing: &str) -> Result<()> {
        if keys.is_empty() {
            return Ok(());
        }

        let at = self.locations();
        let dropped: Vec<Key> = keys.iter().copied().collect();
        self.unretain_raw(dropped, at)
            .map_err(|error| storage_error(doing, error))?;
        let mut local = lock(&self.inner.local);
        if local.retained_synced {
            for key in keys {
                local.retained.remove(key);
            }
        }
        Ok(())
    }

    /// Whether the rank's scope retains `tensor` in the rank's epoch; the head's connection
    /// retains nothing.
    pub(super) fn retains(&self, tensor: &TensorListing) -> bool {
        tensor.retainers.iter().any(|retainer| {
            self.inner.scope.as_ref() == Some(&retainer.scope) && retainer.epoch == self.inner.epoch
        })
    }

    /// States this epoch's quota of the GPU of `device`, `fraction` of the whole of it.
    pub(crate) fn state_quota(&self, device: DeviceId, fraction: f64) -> Result<bool> {
        let total = device.total_memory()?;

        let quota = self.reserve(device, total, quota_limit(total, fraction), Vec::new())?;
        let replaces =
            self.inner.scope.as_ref().is_some_and(|scope| {
                CapacityPlanner::reserved_by(&quota, scope, self.inner.epoch) > 0
            });
        // A fresh `(scope, epoch)` with zero existing quota reservations has no pre-existing
        // tensors at the Storage Server, so local retention tracking starts synchronized.
        if !replaces && self.inner.scope.is_some() {
            let mut local = lock(&self.inner.local);
            if local.retained.is_empty() {
                local.retained_synced = true;
            }
        }
        Ok(replaces)
    }

    /// The deployment's quota of the GPU of `device`, and what the host admits of new host
    /// storage.
    pub fn usage(&self, device: DeviceId) -> Result<(Quota, HostStorage)> {
        let gpu = self.gpu(device)?;
        let usage = self
            .usage_raw(vec![gpu])
            .map_err(|error| storage_error("reading the quota", error))?;

        Ok((self.of_deployment(gpu, usage.quotas), usage.host))
    }

    /// The bytes the ledger counts on the GPU of `device`: every reservation of every quota of
    /// the GPU, each deployment's and the Transfer Server's, whichever epoch holds it.
    pub(crate) fn gpu_ledger(&self, device: DeviceId) -> Result<u64> {
        let gpu = self.gpu(device)?;
        let usage = self
            .usage_raw(vec![gpu])
            .map_err(|error| storage_error("reading the GPU's quotas", error))?;

        Ok(usage
            .quotas
            .iter()
            .filter(|quota| quota.gpu == gpu)
            .map(Quota::usage)
            .sum())
    }

    /// Unallocated quota/device room currently free on each GPU in `gpus` without triggering
    /// reclaim (`None` for a GPU whose quota and total have not been stated yet).
    pub(in crate::storage) fn available_device_room(
        &self,
        gpus: &[[u8; 16]],
    ) -> Result<BTreeMap<[u8; 16], Option<u64>>> {
        if gpus.is_empty() {
            return Ok(BTreeMap::new());
        }
        let usage = self
            .usage_raw(gpus.to_vec())
            .map_err(|error| storage_error("reading available GPU quota room", error))?;
        Ok(available_device_room_from_quotas(
            &self.inner.deployment,
            &usage.quotas,
            gpus,
        ))
    }

    /// Reserves `items` of the rank on the GPU of `device` of `total` bytes, stating the
    /// epoch's limit `quota` there, and returns the deployment's quota of the GPU after it.
    pub(crate) fn reserve(
        &self,
        device: DeviceId,
        total: u64,
        quota: u64,
        items: Vec<(StorageTag, u64)>,
    ) -> Result<Quota> {
        let gpu = self.gpu(device)?;
        let quotas = self
            .inner
            .transport
            .reserve(gpu, total, Some(quota), None, items)
            .map_err(|error| match error {
                storage::Error::Server {
                    kind: ErrorKind::Quota,
                    message,
                } => Error::Unsupported(format!(
                    "the device storage the rank holds on {device} does not fit its quota: \
                     {message}"
                )),
                error => storage_error("reserving device storage", error),
            })?;

        Ok(self.of_deployment(gpu, quotas))
    }

    /// Reserves `bytes` for the colocated sanitizer outside the deployment's quota on `device`.
    ///
    /// When this client registered a [`super::accounting::SanitizerAccounting`] backend on
    /// `device`, routes directly through that backend's single Storage Server connection
    /// (`WindowOwner`) so private VMM deltas, `MeasuredWindow` settlements, and explicit
    /// `reserve_sanitizer` updates share one `ClientId` and one serialized ledger.
    pub(crate) fn reserve_sanitizer(&self, device: DeviceId, bytes: u64, limit: u64) -> Result<()> {
        if let Some(accounting) = self.sanitizer_accounting(device) {
            return accounting.reserve_explicit(device, bytes, limit);
        }
        if bytes > limit {
            return Err(Error::Unsupported(format!(
                "sanitizer reservation of {bytes} bytes on {device} exceeds \
                 sanitizer_config.memory_limit ({limit} bytes)"
            )));
        }
        let total = device.total_memory()?;
        let gpu = self.gpu(device)?;
        self.inner
            .transport
            .reserve(
                gpu,
                total,
                None,
                Some(limit),
                vec![(StorageTag::Sanitizer, bytes)],
            )
            .map_err(|error| match error {
                storage::Error::Server {
                    kind: ErrorKind::Quota,
                    message,
                } => Error::Unsupported(format!(
                    "sanitizer reservation of {bytes} bytes on {device} exceeds \
                     sanitizer_config.memory_limit ({limit} bytes) or whole-GPU calibrated room: \
                     {message}"
                )),
                error => storage_error("reserving sanitizer outside-quota storage", error),
            })?;
        Ok(())
    }

    /// Takes the room the sanitizer's refused requests on `device` lacked under
    /// `sanitizer_config.memory_limit` since the last call: the most bytes by which one of them
    /// stood above the limit, from the requests' exact sizes, and zero when none was refused or
    /// the device has no sanitizer accounting.
    pub(crate) fn take_sanitizer_refused_excess(&self, device: DeviceId) -> u64 {
        self.sanitizer_accounting(device)
            .map_or(0, |accounting| accounting.take_refused_excess())
    }

    /// Records that the sanitizer's worker refused a request which would have brought its
    /// storage on `device` to `wanted` bytes, so [`Self::take_sanitizer_refused_excess`] states
    /// the room that request lacked.
    pub(crate) fn note_sanitizer_refused(&self, device: DeviceId, wanted: u64) {
        if let Some(accounting) = self.sanitizer_accounting(device) {
            accounting.note_refused(wanted);
        }
    }

    /// Queries the authoritative `storage::StorageTag::Sanitizer` bytes currently reserved for this
    /// deployment on `device` in Storage Server's `DeviceStorage`.
    pub(crate) fn sanitizer_usage(&self, device: DeviceId) -> Result<u64> {
        let gpu = self.gpu(device)?;
        let usage = self
            .usage_raw(vec![gpu])
            .map_err(|error| storage_error("querying sanitizer outside-quota usage", error))?;
        let quota = self.of_deployment(gpu, usage.quotas);
        Ok(quota
            .reservations
            .iter()
            .find(|reservation| reservation.tag == StorageTag::Sanitizer)
            .map_or(0, |reservation| reservation.bytes))
    }

    /// The quota of the rank's deployment among `quotas` of `gpu`; an empty one when the
    /// server keeps none yet.
    pub(super) fn of_deployment(&self, gpu: [u8; 16], quotas: Vec<Quota>) -> Quota {
        quotas
            .into_iter()
            .find(|quota| quota.deployment.as_ref() == Some(&self.inner.deployment))
            .unwrap_or(Quota {
                gpu,
                deployment: Some(self.inner.deployment.clone()),
                total: 0,
                limit: None,
                reservations: Vec::new(),
                host_link_bytes_per_second: None,
            })
    }

    /// Has the Storage Server create, then maps and publishes, `requests` (each
    /// `(plane_index, part_index, key)`) across `planes` in one atomic Storage Server `put`.
    ///
    /// Uses a [`SegmentAllocationTxn`] RAII transaction that owns every allocated storage ID and
    /// mapped segment until `put` succeeds: if any allocation, VMM import, or `put` fails (or
    /// panics), every mapped segment is unmapped and every allocated storage ID is returned to the
    /// Storage Server via `put_raw(storages, [])` (`put-frees-named`).
    pub(super) fn create_and_publish_segments(
        &self,
        background: &Background,
        planes: &[(&SegmentedConfig<'_>, &Storage)],
        requests: &[(usize, usize, Key)],
    ) -> Result<()> {
        if requests.is_empty() {
            return Ok(());
        }

        let mut txn = SegmentAllocationTxn::new(self, background, planes, requests.len());
        let staged: Result<()> = (|| {
            let mut granted_by_plane: Vec<Vec<(usize, OwnedFd)>> =
                (0..planes.len()).map(|_| Vec::new()).collect();

            let batch_gpu = if requests.len() > 1 {
                let first_gpu = self.gpu(planes[requests[0].0].0.device)?;
                let mut same_gpu = true;
                for &(plane_idx, _, _) in &requests[1..] {
                    if self.gpu(planes[plane_idx].0.device)? != first_gpu {
                        same_gpu = false;
                        break;
                    }
                }
                same_gpu.then_some(first_gpu)
            } else {
                None
            };

            if let Some(gpu) = batch_gpu {
                // Bound each `AllocateBatch` RPC strictly by Linux `SCM_MAX_FD`
                // (`service::frame::MAX_DESCRIPTORS`) because each storage returns one FD.
                // Tag every batched storage with its cache `Segment` so `StorageServer` records
                // `StorageTag::CacheSegment` and `SegmentIndex` identically to single `Allocate`.
                for chunk in requests.chunks(service::frame::MAX_DESCRIPTORS) {
                    let sizes: Vec<u64> = chunk
                        .iter()
                        .map(|&(plane_idx, part_idx, _)| {
                            planes[plane_idx].0.parts[part_idx].length as u64
                        })
                        .collect();
                    let segments: Vec<Option<Segment>> = chunk
                        .iter()
                        .map(|&(plane_idx, part_idx, _)| {
                            let part = &planes[plane_idx].0.parts[part_idx];
                            Some(Segment {
                                epoch: part.segment.epoch,
                                ordinal: part.segment.ordinal,
                            })
                        })
                        .collect();
                    let allocated = self.allocate_batch_segments(
                        "creating a cache plane's segment batch",
                        Location::Device { gpu },
                        sizes,
                        segments,
                    )?;
                    // Record every allocated storage ID inside the RAII transaction immediately so
                    // even a subsequent local validation error releases all of them.
                    let storage_ids: Vec<u64> = allocated.iter().map(|&(id, _, _)| id).collect();
                    let base_idx = txn.push_allocated_ids(&storage_ids);
                    for (offset, (&(plane_idx, part_idx, key), (_, _, descriptor))) in
                        chunk.iter().zip(allocated).enumerate()
                    {
                        let (config, _) = planes[plane_idx];
                        let part = &config.parts[part_idx];
                        let bytes = part.length as u64;
                        let storage_idx = u32::try_from(base_idx + offset).map_err(|_| {
                            Error::Invalid("a cache plane has too many parts".into())
                        })?;
                        let mut tensor = byte_tensor(
                            key,
                            segment_name(config.name, part),
                            0,
                            bytes,
                            Sharing::Private,
                        );
                        tensor.storage = storage_idx;
                        txn.push_tensor(tensor);
                        granted_by_plane[plane_idx].push((part_idx, descriptor));
                    }
                }
            } else {
                for &(plane_idx, part_idx, key) in requests {
                    let (config, _) = planes[plane_idx];
                    let gpu = self.gpu(config.device)?;
                    let part = &config.parts[part_idx];
                    let bytes = part.length as u64;
                    let segment = Segment {
                        epoch: part.segment.epoch,
                        ordinal: part.segment.ordinal,
                    };
                    let (storage_id, _, descriptor) = self.allocate(
                        "creating a cache plane's segment",
                        Location::Device { gpu },
                        bytes,
                        Some(segment),
                    )?;
                    let idx = txn.push_allocated_id(storage_id);
                    let storage_idx = u32::try_from(idx)
                        .map_err(|_| Error::Invalid("a cache plane has too many parts".into()))?;
                    let mut tensor = byte_tensor(
                        key,
                        segment_name(config.name, part),
                        0,
                        bytes,
                        Sharing::Private,
                    );
                    tensor.storage = storage_idx;
                    txn.push_tensor(tensor);
                    granted_by_plane[plane_idx].push((part_idx, descriptor));
                }
            }

            for (plane_idx, granted) in granted_by_plane.iter().enumerate() {
                if granted.is_empty() {
                    continue;
                }
                let imports: Vec<(usize, &OwnedFd)> = granted
                    .iter()
                    .map(|(part_idx, descriptor)| (*part_idx, descriptor))
                    .collect();
                planes[plane_idx].1.import_segments(background, &imports)?;
                txn.record_mapped(plane_idx, granted.iter().map(|(part_idx, _)| *part_idx));
            }
            Ok(())
        })();

        if let Err(error) = staged {
            return Err(txn.rollback(error));
        }
        txn.commit()
    }
}

/// RAII transaction owning every Storage Server storage ID allocated and every VMM segment mapped
/// during [`StorageClient::create_and_publish_segments`].
///
/// Storage IDs stay owned inside `self.storages` across `put` so a failed `put` (unlike the old
/// `std::mem::take(&mut storages)` pattern) still frees every allocated storage ID via
/// `put_raw(storages, [])` (`put-frees-named`) after unmapping any imported segments.
pub(super) struct SegmentAllocationTxn<'a> {
    client: &'a StorageClient,
    /// The capability of the thread that runs the transaction, which a rollback unmaps with,
    /// on a drop too.
    background: &'a Background,
    planes: &'a [(&'a SegmentedConfig<'a>, &'a Storage)],
    storages: Vec<u64>,
    tensors: Vec<TensorRecord>,
    mapped_by_plane: Vec<Vec<usize>>,
    committed: bool,
}

impl<'a> SegmentAllocationTxn<'a> {
    pub(super) fn new(
        client: &'a StorageClient,
        background: &'a Background,
        planes: &'a [(&'a SegmentedConfig<'a>, &'a Storage)],
        capacity: usize,
    ) -> Self {
        Self {
            client,
            background,
            planes,
            storages: Vec::with_capacity(capacity),
            tensors: Vec::with_capacity(capacity),
            mapped_by_plane: vec![Vec::new(); planes.len()],
            committed: false,
        }
    }

    pub(super) fn push_allocated_id(&mut self, storage_id: u64) -> usize {
        let idx = self.storages.len();
        self.storages.push(storage_id);
        idx
    }

    pub(super) fn push_allocated_ids(&mut self, storage_ids: &[u64]) -> usize {
        let base = self.storages.len();
        self.storages.extend_from_slice(storage_ids);
        base
    }

    pub(super) fn push_tensor(&mut self, tensor: TensorRecord) {
        self.tensors.push(tensor);
    }

    pub(super) fn record_mapped(
        &mut self,
        plane_idx: usize,
        indices: impl IntoIterator<Item = usize>,
    ) {
        self.mapped_by_plane[plane_idx].extend(indices);
    }

    /// Publishes all allocated storages and tensors atomically. Marks the transaction committed
    /// ONLY when `put` returns `Ok(())`; on `Err`, rolls back mapped segments and releases every
    /// allocated storage ID before returning the error.
    pub(super) fn commit(mut self) -> Result<()> {
        let put_storages = self.storages.clone();
        let put_tensors = std::mem::take(&mut self.tensors);
        match self.client.put(
            "publishing a cache plane's segments",
            put_storages,
            put_tensors,
        ) {
            Ok(()) => {
                self.committed = true;
                self.storages.clear();
                for mapped in &mut self.mapped_by_plane {
                    mapped.clear();
                }
                Ok(())
            }
            Err(error) => Err(self.rollback(error)),
        }
    }

    /// Explicitly rolls back all mapped segments and releases every allocated storage ID,
    /// combining any unmap error with `cause` while preserving [`Error::Fatal`] when either
    /// `cause` or any unmap rollback carries a partial VMM unmap divergence.
    fn rollback(mut self, cause: Error) -> Error {
        self.committed = true;
        let mut combined: Option<Error> = None;
        self.undo(|indices, undo| {
            let err = crate::error::rollback_error(
                cause.is_partial_unmap() || undo.is_partial_unmap(),
                format!(
                    "creating a cache plane's segments failed ({cause}), and unmapping the {indices} \
                     part(s) it created failed too ({undo})",
                ),
            );
            crate::error::merge_error(&mut combined, err);
        });
        combined.unwrap_or(cause)
    }

    /// Unmaps every segment the transaction mapped, then frees every storage ID it allocated
    /// (`put_raw(storages, [])`). `unmap_failed` receives the part count and error of each
    /// plane whose unmap failed.
    ///
    /// The storage IDs are freed only once this process's handles of the unmapped segments are
    /// back at the driver, because the Storage Server grants the freed bytes to waiting requests
    /// at once. When a handle's release fails the IDs are freed all the same, because the
    /// unpublished storages have no other owner that could free them later; the failure is
    /// logged.
    fn undo(&mut self, mut unmap_failed: impl FnMut(usize, Error)) {
        let background = self.background;
        let mut returned = Vec::with_capacity(self.mapped_by_plane.len());
        for (plane_idx, undo_indices) in self.mapped_by_plane.iter_mut().enumerate() {
            if undo_indices.is_empty() {
                continue;
            }
            let indices = std::mem::take(undo_indices);
            match self.planes[plane_idx]
                .1
                .release_segments(background, &indices)
            {
                Ok(completion) => returned.push(completion),
                Err(undo) => unmap_failed(indices.len(), undo),
            }
        }

        if let Err(error) = await_returned(background, returned) {
            tracing::warn!(
                %error,
                "the handles of a cache plane's unpublished segments were not released"
            );
        }

        let unput = std::mem::take(&mut self.storages);
        if !unput.is_empty() {
            let _ = self.client.put_raw(unput, Vec::new());
        }
    }
}

impl Drop for SegmentAllocationTxn<'_> {
    fn drop(&mut self) {
        if self.committed {
            return;
        }
        self.undo(|_, _| {});
    }
}

/// Computes each requested GPU's immediately available unallocated ledger room from Storage Server
/// `quotas`, capping this deployment's free quota headroom by whole-GPU free ledger capacity.
/// Returns `None` for a GPU that has neither a stated quota limit nor a stated total memory.
pub(in crate::storage) fn available_device_room_from_quotas(
    deployment: &str,
    quotas: &[Quota],
    gpus: &[[u8; 16]],
) -> BTreeMap<[u8; 16], Option<u64>> {
    let mut rooms = BTreeMap::new();
    for &gpu in gpus {
        let dep_quota = quotas
            .iter()
            .find(|quota| quota.gpu == gpu && quota.deployment.as_deref() == Some(deployment));
        let total = quotas
            .iter()
            .filter(|quota| quota.gpu == gpu)
            .map(|quota| quota.total)
            .max()
            .unwrap_or(0);
        let gpu_used: u64 = quotas
            .iter()
            .filter(|quota| quota.gpu == gpu)
            .map(Quota::usage)
            .fold(0_u64, u64::saturating_add);
        let dep_limit = dep_quota.and_then(|quota| quota.limit);
        let room = match (dep_limit, total) {
            (Some(limit), total) => {
                let dep_used = dep_quota.map_or(0, Quota::usage);
                let dep_free = limit.saturating_sub(dep_used);
                if total > 0 {
                    Some(dep_free.min(total.saturating_sub(gpu_used)))
                } else {
                    Some(dep_free)
                }
            }
            (None, 0) => None,
            (None, total) => Some(total.saturating_sub(gpu_used)),
        };
        rooms.insert(gpu, room);
    }
    rooms
}

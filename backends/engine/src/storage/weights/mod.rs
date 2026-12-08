//! The rank's retained weights.
//!
//! A weight is converted once and kept: `weights::WeightLoader` reads a checkpoint tensor, converts
//! it to the deployment's representation and publishes the bytes through
//! [`weights::RetainedWeights`], which [`WeightStore`] implements over the host's Storage Server.
//! Every later load of the same weight, by this rank, another rank of the GPU or a later
//! epoch, is a read-only mapping of what was published.
//!
//! ## The key
//!
//! A weight is filed under the digest of [`weights::WeightKey`]'s text ([`storage_key`]): its logical
//! identity (the identity of every checkpoint file the weight was read from, the tensors, the
//! element type the loader resolved and the layout the reading operator declares) and its
//! regions, the indices of each logical tensor it holds. No kernel's name or revision enters it,
//! so a generation that changes which kernel reads a weight finds the weight retained; a change
//! of mathematics, precision or format changes the element type, the layout or the checkpoint,
//! and the key with it, and another parallel configuration's shard is another region.
//!
//! A record names the allocation on the GPU that published it, so each GPU keeps a copy of its
//! own under the key of that GPU (`storage::key::device_weight`): two ranks of one host never
//! read one allocation across the link between their devices.
//!
//! ## The manifest
//!
//! Each load a store finishes retains, beside the weights, the manifest of the weights it maps on
//! its device ([`manifest`]): every weight's layout in logical tensors and the record it lies
//! in. The manifests an epoch retains are the source epoch another epoch's copy manifest is
//! computed from (`storage::manifest::weights::sources`). A manifest is keyed by the records it
//! lists, so an epoch that maps the weights of the one it replaces retains that epoch's manifest
//! again rather than stating it anew.
//!
//! ## The allocations
//!
//! A weight is published as a device allocation the Storage Server retains by its descriptor,
//! outside the rank's own regions, and every reader maps it read-only: a kernel reads the
//! weight in device memory with no copy at load, and none can write what the epochs share. A
//! record that states host storage (an epoch's weights the daemon moved to the host,
//! `storage::protocol::Request::Offload`) is refused by name rather than mapped, because every
//! forward would then read the model across the host link; the daemon moves such weights back
//! before the epoch's engines start (`Request::Restore`).
//!
//! The server imports an allocation in whole multiples of the device's allocation granularity
//! (2 MiB), so a weight of its own allocation takes its length rounded up to one. A weight
//! smaller than the granularity (a norm, a bias, a quantization scale) is **packed**: it lies
//! in an allocation shared with other small weights, which is published as one storage whose
//! tensors lie at their offsets when the load ends ([`WeightStore::finish`]). Every weight has
//! a mapping of its own, a packed one included.
//!
//! A table a model writes after its load ([`weights::RetainedWeights::writable`]) is device storage
//! of this process alone, since published storage is read-only.
//!
//! ## Allocation admission
//!
//! The server creates every allocation a weight is published in and admits or queues it against
//! the GPU's exact ledger and demand-reclaim queue.
//!
//! ## A replacement in place
//!
//! A weight tensor is `ops::retained` over the lease of the weight's mapping, and the modules
//! and the captured graphs of a rank hold that lease, so the mapping outlives a store that forgot
//! it for as long as any of them reads it. An expert redistribution
//! (`docs/admin.md`, "Expert redistribution") keeps it: the model is loaded again in the new
//! expert order beside the weights that serve ([`Reload`](crate::storage::reload::Reload)), each
//! weight whose key changed is published where the one it replaces lies (in an allocation of the
//! same length, or at the same offset of a shared allocation of its own), and
//! [`WeightStore::rebind`] then maps each replacement's allocation at the address of the weight
//! it replaces. No module is rebuilt and no published byte is written.
//!
//! ## An offloaded layer stack
//!
//! A rank whose blocks keep their weights in host storage (`weights = "host"`) holds the matrices
//! of its layer stack in host storage instead ([`HostLayers`], set by [`WeightStore::offload`]):
//! the store answers for them through the stack, which maps or writes their host copies and
//! returns tensors over the device slots their layers stream through, and answers for every other
//! weight as above.

pub(crate) mod convert;
mod layout;

use std::collections::{BTreeMap, BTreeSet};
use std::ops::Range;
use std::os::fd::OwnedFd;
use std::os::unix::fs::FileExt;
use std::sync::{Arc, Mutex, OnceLock};

use platform::{DeviceId, HandleType, Protection, Quiet, Stream};
use serde::{Deserialize, Serialize};
use storage::protocol::Sharing;
use storage::{Key, Location, Mode, StorageRecord, TensorRecord};
use weights::{RetainedWeights, Shape, Tensor, WeightKey};

use self::convert::Converter;
pub(crate) use self::layout::refusal;
use self::layout::{byte_length, packed_offset, rounded_allocation_bytes, weight_name};
use crate::error::{Error, Result};
use crate::storage::allocation::Storage;
use crate::storage::client::{StorageClient, byte_tensor};
use crate::storage::manifest;
use crate::storage::offload::{HostLayers, Plan, Scope};
use crate::storage::pool::local_copy::{BufferRegistration, LiveDeviceBuffer, host_buffers};
pub(crate) use crate::storage::storage_key;
use service::lock;

/// One granted storage in a batch allocation: `(storage_id, record, descriptor)`.
pub(crate) type BatchEntry = (u64, StorageRecord, OwnedFd);

/// What a rank responds of an expert commit.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct WeightsUpdated {
    /// The rank's worker group and rank; `None` from a worker of no
    /// storage scope.
    #[serde(default)]
    pub(crate) group: Option<String>,
    #[serde(default)]
    pub(crate) rank: Option<u32>,
    /// The weights the commit mapped at the addresses of the ones they replace.
    #[serde(default)]
    pub(crate) moved: usize,
}

/// A rank's read-only mapping of one retained weight.
///
/// The mapping is the weight's own, also when its allocation is shared with other weights, so
/// a replacement maps another allocation at this weight's address without moving its neighbours.
/// The mappings of a shared allocation share its physical memory.
#[derive(Clone)]
struct Mapping {
    storage: Arc<Storage>,
    /// The weight's first byte in the allocation.
    offset: u64,
    /// The weight's length in bytes, as its record states it.
    length: u64,
    /// RAII registration in the process-wide [`host_buffers()`] table so co-resident `EpochSlot`s
    /// resolve this weight's live VA directly for zero-IPC P2P derivation.
    registration: Option<Arc<BufferRegistration>>,
}

impl Mapping {
    fn new(storage: Arc<Storage>, offset: u64, length: u64) -> Self {
        Self {
            storage,
            offset,
            length,
            registration: None,
        }
    }

    /// The device address of the weight's first byte.
    fn address(&self) -> u64 {
        self.storage.address() + self.offset
    }

    /// The lease of the weight's bytes, which shares the mapping's storage: a tensor of the
    /// weight, and a graph captured over it, keep the mapping after the store forgets it.
    fn lease(&self) -> Result<platform::Lease> {
        Ok(self.storage.lease().narrow(self.address(), self.length)?)
    }
}

/// Whether a shared pack allocation holds retained weights published on [`WeightStore::finish`]
/// or unpublished candidate-only weights freed once every key in it is forgotten or the store ends.
enum PackEntries {
    Retained(Vec<TensorRecord>),
    Ephemeral(BTreeSet<Key>),
}

impl PackEntries {
    /// Removes any forgotten keys from this pack; returns `true` when an ephemeral pack is now
    /// empty and its backing Storage Server allocation should be freed.
    fn retain_unforgotten(&mut self, released: &BTreeSet<Key>) -> bool {
        match self {
            Self::Retained(tensors) => {
                tensors.retain(|tensor| !released.contains(&tensor.key));
                false
            }
            Self::Ephemeral(keys) => {
                keys.retain(|key| !released.contains(key));
                keys.is_empty()
            }
        }
    }
}

/// A shared granularity-sized Storage Server allocation small (`< granularity`) weights are
/// packed into, parameterized by [`PackEntries`] across retained and read-only ephemeral stores.
struct Pack {
    /// The number the Storage Server gave the allocation it created.
    storage: u64,
    /// The allocation's writable mapping, which weights are copied in through.
    written: Arc<Storage>,
    /// The descriptor the server granted the allocation with, shared across read-only weight
    /// mappings created outside `WeightStore::state`.
    descriptor: Arc<OwnedFd>,
    /// The byte ranges its weights take.
    taken: Vec<Range<usize>>,
    /// Retained tensor records awaiting `finish()` or ephemeral keys awaiting `forget()`/`close()`.
    entries: PackEntries,
}

impl Pack {
    fn is_retained(&self) -> bool {
        matches!(self.entries, PackEntries::Retained(_))
    }

    fn retain_unforgotten(&mut self, released: &BTreeSet<Key>) -> bool {
        self.entries.retain_unforgotten(released)
    }
}

/// A reserved byte slot inside a shared [`Pack`] allocation, carrying cloned handles so writes,
/// stream synchronization, and read-only VMM mapping execute without holding `WeightStore::state`.
struct ReservedPackSlot {
    storage: u64,
    offset: usize,
    written: Arc<Storage>,
    descriptor: Arc<OwnedFd>,
}

/// A newly allocated whole-granularity Storage Server allocation mapped writable for population.
struct WritableAllocation {
    storage: u64,
    descriptor: OwnedFd,
    bytes: usize,
    written: Arc<Storage>,
}

/// One output target prepared for [`WeightStore::derive_replacing`].
enum DeriveTarget {
    /// Output was already retained; write into private scratch so read-only storage is never
    /// written, then keep the existing mapping.
    Existing {
        mapping: Mapping,
        scratch: Arc<Storage>,
    },
    /// Small output (`< granularity`) reserved inside a shared [`Pack`] (retained or ephemeral).
    Packed {
        slot: ReservedPackSlot,
        storage_key: Key,
        length: usize,
    },
    /// Whole-granularity output backed by its own [`WritableAllocation`] (retained or ephemeral).
    Own {
        alloc: WritableAllocation,
        storage_key: Key,
        length: usize,
    },
}

impl DeriveTarget {
    fn write_lease(&self, length: usize) -> Result<platform::Lease> {
        let len = length as u64;
        match self {
            Self::Existing { scratch, .. } => Ok(scratch.lease().slice(0, len)?),
            Self::Packed { slot, .. } => Ok(slot.written.lease().slice(slot.offset as u64, len)?),
            Self::Own { alloc, .. } => Ok(alloc.written.lease().slice(0, len)?),
        }
    }
}

/// A table a model writes after its load ([`weights::RetainedWeights::writable`]): device storage of
/// this process alone, under the key the load asked it by.
#[derive(Clone)]
struct Written {
    key: WeightKey,
    storage: Arc<Storage>,
    /// The table's bytes, from the storage's first: the storage is rounded up to the allocation
    /// granularity.
    length: usize,
}

/// What a [`WeightStore`] changes while it serves loads.
#[derive(Default)]
struct State {
    /// Every weight this rank has mapped on the device, by the key of the device's copy.
    mapped: BTreeMap<Key, Mapping>,
    /// Shared granularity-sized allocations for small (`< granularity`) weights: retained packs
    /// awaiting [`WeightStore::finish`], or ephemeral packs for read-only stores.
    packs: Vec<Pack>,
    /// Unpublished Storage Server allocations backing whole-granularity candidate-only weights
    /// loaded into a read-only store (`WeightStore::new_readonly`).
    ephemeral_storages: BTreeMap<Key, u64>,
    /// The tables the serving model writes after its load, released when a replacement commits.
    serving_tables: Option<Vec<Written>>,
    /// Writable tables allocated during the load currently in progress.
    loading_tables: Vec<Written>,
    /// Writable tables from a completed replacement load awaiting commit or rollback.
    staged_tables: Option<Vec<Written>>,
    /// The weights the load in progress reached, in its order, each with whether the model
    /// writes it after the load.
    order: Vec<(WeightKey, bool)>,
    /// How many weights this rank read back from the Storage Server instead of converting.
    from_store: usize,
    /// How many weights this rank published.
    published: usize,
    /// The bytes of the weights it published from its load's checkpoint reads
    /// ([`WeightStore::publish`]); a computed weight's bytes are not among them.
    checkpoint_bytes: u64,
    /// The bytes of the weights the Storage Server derived on its GPU for it from copies of
    /// weights the host's GPUs retain ([`super::derive`]).
    derived_bytes: u64,
    /// Of the weights published, how many were packed, and the allocations they share.
    packed: usize,
    packed_allocations: usize,
    /// The key of the weights manifest the store retains for its device's weights
    /// ([`WeightStore::finish`]).
    manifest: Option<Key>,
}

/// A rank's retained weights on one device: the mappings of the weights it serves from, and
/// the publication of the ones nobody published yet.
///
/// The store lives as long as the rank serves from its weights: a tensor it returned is over an
/// address the store keeps mapped, and [`WeightStore::rebind`] and [`WeightStore::forget`] are
/// the only calls that change what an address holds. A rank that serves two devices holds one
/// store per device, over the same client.
///
/// A store serves one load at a time. A load asks for its weights in a deterministic order (the
/// same code over a checkpoint of the same model asks for the same weights one after another),
/// which the store records: [`WeightStore::finish`] or [`WeightStore::abandon`] ends the load
/// and returns its order. A position in that order identifies a weight across two loads, which
/// is what pairs each serving weight with its replacement although their keys differ
/// ([`paired`](crate::storage::reload::paired)).
pub struct WeightStore {
    client: Arc<StorageClient>,
    /// The device this store's weights are mapped on.
    device: DeviceId,
    /// The UUID of the device's GPU, which the key of every copy on it names.
    gpu: [u8; 16],
    /// The granularity the Storage Server imports a retained allocation in, on the device.
    granularity: usize,
    /// The stream the store's copies run on, beside the streams the rank serves on.
    stream: Stream,
    /// The rank's offloaded layer stack, whose weights the store holds in host storage; unset
    /// for a rank that keeps every weight in device storage.
    offload: OnceLock<Arc<HostLayers>>,
    /// For a read-only store ([`Self::new_readonly`]), the keys the Storage Server retained on
    /// the device when the store was made: the only weights it maps from the server. `None` for a
    /// store that publishes its weights there.
    readonly: Option<BTreeSet<Key>>,
    /// The gather of runs on the store's device that its conversions between layouts launch
    /// ([`Self::converter`]); `None` for a store that converts nothing on its device.
    converter: Option<Arc<Converter>>,
    state: Mutex<State>,
}

impl WeightStore {
    /// A store over `client` that maps every weight on `device`, with nothing mapped yet.
    ///
    /// # Errors
    ///
    /// When the device does not state its identity or its allocation granularity, or gives no
    /// stream.
    pub fn new(client: Arc<StorageClient>, device: DeviceId) -> Result<Self> {
        let gpu = client.gpu(device)?;
        let granularity = HandleType::Descriptor.granularity(device)?;
        if granularity == 0 {
            return Err(Error::Invariant(format!(
                "{device} states a zero allocation granularity"
            )));
        }

        Ok(Self {
            client,
            device,
            gpu,
            granularity,
            stream: Stream::with_least_priority(device)?,
            offload: OnceLock::new(),
            readonly: None,
            converter: None,
            state: Mutex::new(State::default()),
        })
    }

    /// A store over `client` that maps on `device` the weights the Storage Server retains there
    /// now, read-only, and never changes what the server retains or what its quota holds: the
    /// store of the resident shadow sandbox (`process::shadow`), which computes with the serving
    /// epoch's weights in place. A weight the server does not retain, such as one a model writes
    /// after its load, is written into this process's own device memory instead.
    ///
    /// # Errors
    ///
    /// As [`Self::new`], or a listing the server refuses.
    pub(crate) fn new_readonly(client: Arc<StorageClient>, device: DeviceId) -> Result<Self> {
        let mut store = Self::new(client, device)?;
        let listing = store
            .client
            .list("listing the weights the shadow sandbox maps")?;
        store.readonly = Some(listing.tensors.iter().map(|tensor| tensor.key).collect());
        Ok(store)
    }

    /// Holds the matrices of the layer stack the weights of a load of `loads` (as a meta load
    /// states them) form within `scope` in host storage from here on: every load of the store
    /// answers for them through the stack ([`HostLayers`]). Returns the stack's plan.
    ///
    /// # Errors
    ///
    /// A store that holds a stack already, no stack among the weights of the scope, or the
    /// refusal of the stack's slots or host storage.
    pub fn offload(
        &self,
        loads: &[(WeightKey, bool, u64)],
        scope: &Scope,
    ) -> Result<Arc<HostLayers>> {
        if self.offload.get().is_some() {
            return Err(Error::State(
                "the rank's store holds an offloaded layer stack already",
            ));
        }
        let plan = Plan::of(loads, scope, self.granularity as u64)?;
        let layers = Arc::new(HostLayers::new(
            plan,
            Arc::clone(&self.client),
            self.device,
        )?);
        self.offload
            .set(Arc::clone(&layers))
            .map_err(|_| Error::State("the rank's store holds an offloaded layer stack already"))?;
        Ok(layers)
    }

    /// The rank's offloaded layer stack when `key` is one of its weights.
    fn offloaded(&self, key: &WeightKey) -> Option<&Arc<HostLayers>> {
        self.offload.get().filter(|layers| layers.holds(key))
    }

    /// The store, converting weights between layouts on its device with `converter`, the
    /// gather of runs loaded on it ([`convert`]).
    pub(crate) fn with_converter(mut self, converter: Arc<Converter>) -> Self {
        self.converter = Some(converter);
        self
    }

    /// The gather of runs on the store's device; `None` for a store given none (a start onto
    /// the meta device, or a process that compiles nothing).
    pub(crate) fn converter(&self) -> Option<&Converter> {
        self.converter.as_deref()
    }

    /// Has the Storage Server derive `tensors`, each on the GPU it states, from the copies
    /// `spans`, in `rounds` over them ([`storage::Client::derive`]), doing `what`: all of them
    /// are published once every copy landed, or none, retained by this store's scope. Returns the
    /// bytes derived.
    ///
    /// # Errors
    ///
    /// When the server refuses or the derivation fails.
    pub(crate) fn derive_tensor(
        &self,
        what: &str,
        tensors: Vec<(Location, TensorRecord)>,
        (spans, rounds): (Vec<storage::protocol::Span>, storage::protocol::Rounds),
    ) -> Result<u64> {
        self.try_derive_within_room(what, tensors, (spans, rounds))?
            .map_err(Error::Unsupported)
    }

    /// Like [`Self::derive_tensor`], returning `Ok(Err(reason))` when the GPU's quota refuses
    /// after server-side `ReclaimQueue` admission, so bounded-staging callers can halve their wave
    /// budget without losing typed quota-refusal distinction.
    pub(crate) fn try_derive_within_room(
        &self,
        what: &str,
        tensors: Vec<(Location, TensorRecord)>,
        (spans, rounds): (Vec<storage::protocol::Span>, storage::protocol::Rounds),
    ) -> Result<std::result::Result<u64, String>> {
        let bytes: u64 = tensors
            .iter()
            .filter_map(|(location, tensor)| match location {
                Location::Device { .. } => Some(self.storage_bytes(tensor.bytes)),
                Location::Host { .. } => None,
            })
            .sum();
        match self
            .client
            .derive_within_quota(what, tensors, spans, rounds)?
        {
            Ok(derived) => Ok(Ok(derived)),
            Err(refused) => Ok(Err(format!(
                "{what}: the GPUs' quotas refused {bytes} bytes ({refused})"
            ))),
        }
    }

    /// Submits `spans` as one background transfer task writing into already-published exclusive
    /// tensors and waits synchronously until the Transfer Server reports `TaskStatus::Complete`.
    pub(crate) fn copy_spans(
        &self,
        what: &str,
        spans: Vec<storage::protocol::Span>,
    ) -> Result<u64> {
        let (task, bytes, status) =
            self.client
                .copy_and_wait(what, spans, storage::protocol::Priority::Background, 0)?;
        match status {
            storage::protocol::TaskStatus::Complete => Ok(bytes),
            storage::protocol::TaskStatus::Cancelled => Err(Error::transport_source(
                what,
                storage::Error::Server {
                    kind: storage::protocol::ErrorKind::Invalid,
                    message: format!("transfer task {task} was cancelled"),
                },
            )),
            storage::protocol::TaskStatus::Failed { failure, message } => {
                Err(Error::transport_source(
                    what,
                    storage::Error::Server {
                        kind: storage::protocol::ErrorKind::Unavailable,
                        message: format!("transfer task {task} failed ({failure:?}): {message}"),
                    },
                ))
            }
            storage::protocol::TaskStatus::Lost { message } => Err(Error::transport_source(
                what,
                storage::Error::Server {
                    kind: storage::protocol::ErrorKind::Unavailable,
                    message: format!("transfer task {task} lost: {message}"),
                },
            )),
        }
    }

    /// The device bytes the GPU's quota counts for a storage of `length` bytes of its own: its
    /// length rounded up to the granularity the server creates storage in.
    pub(crate) fn storage_bytes(&self, length: u64) -> u64 {
        crate::storage::capacity::CapacityPlanner::allocation_bytes(length, self.granularity as u64)
    }
    /// Runs `read` over the lease of the record `key` the Storage Server retains on the store's
    /// GPU, mapped read-only for the call alone, then ends this rank's retention of it; `None`,
    /// running nothing, when the server retains no such record. The caller has observed the
    /// completion of every device read `read` issued before it returns, since the mapping ends
    /// with the call.
    ///
    /// The mapping is released on this thread before the retention ends, so a record no one
    /// else retains has left the GPU once this returns: a conversion's staging, whose release
    /// frees device memory before the next conversion allocates.
    ///
    /// # Errors
    ///
    /// When the record cannot be mapped, as `read` fails, or the mapping or the retention
    /// cannot be released.
    pub(crate) fn with_record<T>(
        &self,
        key: Key,
        read: impl FnOnce(&platform::Lease) -> Result<T>,
    ) -> Result<Option<T>> {
        let Some(mapping) = self.fetch(key)? else {
            return Ok(None);
        };
        let lease = mapping.lease()?;
        let read = read(&lease);
        drop(lease);
        // A read that failed may have left device work behind: its mapping goes through the
        // reclaimer, which a drop defers to, and only a completed read's goes at once.
        match &read {
            Ok(_) => mapping.storage.release_mapping()?,
            Err(_) => drop(mapping),
        }
        self.client
            .end_retention(&BTreeSet::from([key]), "releasing a record read once")?;
        read.map(Some)
    }

    /// Has the Storage Server create device storage of at least `bytes` on the store's GPU, the
    /// server's request doing `what`: the GPU's quota counts the storage from this request on, at
    /// the size the server's Transfer Server made it.
    ///
    /// Returns the storage's number, which a put names, its record and its descriptor.
    ///
    /// # Errors
    ///
    /// The server's refusal or connection failure.
    fn allocate(&self, what: &str, bytes: u64) -> Result<(u64, StorageRecord, OwnedFd)> {
        let location = Location::Device { gpu: self.gpu };
        self.client.allocate(what, location, bytes, None)
    }

    /// The device this store's weights are mapped on.
    pub(crate) fn device(&self) -> DeviceId {
        self.device
    }

    /// The VMM allocation granularity of this store's device, in bytes.
    pub(crate) fn granularity(&self) -> u64 {
        self.granularity as u64
    }

    /// The dedicated CUDA stream this store uses for weight copies and layout conversions.
    pub(crate) fn stream(&self) -> &Stream {
        &self.stream
    }

    /// Atomically allocates `sizes` device storages on this store's GPU in one request
    /// (`Request::AllocateBatch`), triggering at most one server-side reclaim for the combined
    /// size.
    pub(crate) fn allocate_batch(&self, what: &str, sizes: &[u64]) -> Result<Vec<BatchEntry>> {
        self.try_allocate_batch(what, sizes)?
            .map_err(Error::Unsupported)
    }

    /// Like [`Self::allocate_batch`], returning `Ok(Err(reason))` when the GPU's quota refuses,
    /// so callers with optional staging can halve or drop the staging entry cleanly.
    pub(crate) fn try_allocate_batch(
        &self,
        what: &str,
        sizes: &[u64],
    ) -> Result<std::result::Result<Vec<BatchEntry>, String>> {
        let total: u64 = sizes.iter().copied().fold(0_u64, u64::saturating_add);
        let location = Location::Device { gpu: self.gpu };
        match self
            .client
            .allocate_batch_within_quota(what, location, sizes.to_vec())?
        {
            Ok(granted) => Ok(Ok(granted)),
            Err(refused) => Ok(Err(format!(
                "{what}: the GPU's quota refused {total} bytes ({refused})"
            ))),
        }
    }

    /// Maps an allocated device descriptor writable on this store's GPU.
    pub(crate) fn map_writable(&self, descriptor: &OwnedFd, bytes: usize) -> Result<Arc<Storage>> {
        Storage::map_device(descriptor, bytes, self.device, &[], Protection::ReadWrite)
    }

    /// Publishes `tensors` placed inside `storages` (read-only, retained by this rank's epoch)
    /// without mapping them immediately: `Model::open` maps each weight as it loads.
    pub(crate) fn publish_batch(
        &self,
        what: &str,
        storages: Vec<u64>,
        tensors: Vec<TensorRecord>,
    ) -> Result<()> {
        let keys: Vec<Key> = tensors.iter().map(|tensor| tensor.key).collect();
        self.client.put(what, storages, tensors)?;
        self.client.record_retained(keys);
        Ok(())
    }

    /// Frees unpublished storages allocated by this rank via an empty `Request::Put`.
    pub(crate) fn free_storages(&self, storages: Vec<u64>) -> Result<()> {
        if storages.is_empty() {
            return Ok(());
        }
        self.client
            .put("freeing unpublished weight storages", storages, Vec::new())
    }
    /// Ends the load: publishes the shared allocations of the weights packed since the last
    /// call and returns the weights the load reached, in its order, each with whether the
    /// model writes it after the load. All Storage Server IPC, GPU stream synchronization,
    /// readback, and launch-fingerprint registration execute outside `self.state`.
    ///
    /// A packed weight is retained only from here on: until its allocation is published, a
    /// reader of another process misses it.
    ///
    /// # Errors
    ///
    /// When the Storage Server refuses a put: its weights are not retained, and the load fails.
    pub fn finish(&self) -> Result<Vec<(WeightKey, bool)>> {
        // The offloaded weights this load wrote are put before the device weights: every weight
        // of the load is retained once its order is returned.
        if let Some(layers) = self.offload.get() {
            layers.finish()?;
        }

        let (retained_packs, loaded_tables, serving_tables, order, manifest_entries, prev_manifest) = {
            let mut state = lock(&self.state);
            let mut retained_packs = Vec::new();
            let mut remaining_packs = Vec::new();
            for pack in std::mem::take(&mut state.packs) {
                if pack.is_retained() {
                    retained_packs.push(pack);
                } else {
                    remaining_packs.push(pack);
                }
            }
            state.packs = remaining_packs;

            let loaded_tables = std::mem::take(&mut state.loading_tables);
            let serving_tables = state.serving_tables.clone();
            let order = std::mem::take(&mut state.order);
            let manifest_entries = if self.readonly.is_none() {
                let mut listed = BTreeSet::new();
                let mut retained = Vec::new();
                for (key, writable) in &order {
                    if *writable || self.offloaded(key).is_some() {
                        continue;
                    }
                    let record = self.key(key);
                    if !state.mapped.contains_key(&record) {
                        continue;
                    }
                    if listed.insert(record) {
                        retained.push((key.clone(), record));
                    }
                }
                retained
            } else {
                Vec::new()
            };
            let prev_manifest = state.manifest;
            (
                retained_packs,
                loaded_tables,
                serving_tables,
                order,
                manifest_entries,
                prev_manifest,
            )
        };

        // Each retained pack's storage was created, and counted by the GPU's quota, when the pack
        // began ([`Self::reserve_pack_slot`]); the put names it, and an empty pack is given back.
        for pack in retained_packs {
            if let PackEntries::Retained(tensors) = pack.entries {
                let keys: Vec<Key> = tensors.iter().map(|tensor| tensor.key).collect();
                self.client.put(
                    "publishing an allocation of packed weights",
                    vec![pack.storage],
                    tensors,
                )?;
                self.client.record_retained(keys);
            }
        }

        self.equate(&loaded_tables, serving_tables.as_deref())?;
        let new_manifest = self.prepare_manifest(prev_manifest, &manifest_entries)?;

        let superseded_manifest = {
            let mut state = lock(&self.state);
            if state.serving_tables.is_none() {
                state.serving_tables = Some(loaded_tables);
            } else {
                state.staged_tables = Some(loaded_tables);
            }
            new_manifest.and_then(|key| state.manifest.replace(key))
        };
        if let Some(previous) = superseded_manifest {
            self.client.end_retention(
                &BTreeSet::from([previous]),
                "releasing a superseded weights manifest",
            )?;
        }

        Ok(order)
    }

    /// Retains or publishes the weights manifest for `retained` without holding `self.state`,
    /// returning `Some(key)` when the active manifest key changed from `prev_manifest`.
    fn prepare_manifest(
        &self,
        prev_manifest: Option<Key>,
        retained: &[(WeightKey, Key)],
    ) -> Result<Option<Key>> {
        if self.readonly.is_some() || retained.is_empty() {
            return Ok(None);
        }

        // The manifest's key follows from the records alone (`manifest::key`), so the manifest
        // of weights an earlier epoch retained as they are (an epoch that maps the weights of
        // the one it replaces) is found by its key and retained for this store's epoch by the
        // get, without stating the layout of every weight again.
        let key = manifest::key(retained.iter().map(|(_, record)| *record));
        if prev_manifest == Some(key) {
            return Ok(None);
        }
        let host = Location::Host { numa_node: None };
        let (found, _) = self.client.get(
            "retaining an earlier epoch's weights manifest",
            vec![key],
            Mode::Read,
            vec![host],
        )?;
        if found.tensors.iter().any(|tensor| tensor.key == key) {
            self.client.record_retained([key]);
        } else {
            self.publish_manifest(key, retained)?;
        }
        Ok(Some(key))
    }

    /// Publishes the manifest of the weights `retained` (each its key and the record its copy on
    /// this store's GPU is retained under) as host bytes under `key`, which this store's epoch
    /// retains from then on.
    ///
    /// # Errors
    ///
    /// When a weight's layout cannot be stated, or the Storage Server refuses the manifest's
    /// storage or its put.
    fn publish_manifest(&self, key: Key, retained: &[(WeightKey, Key)]) -> Result<()> {
        let storages = retained
            .iter()
            .map(|(weight, record)| Ok((weight, manifest::storage(weight, *record)?)))
            .collect::<Result<Vec<_>>>()?;
        let text = manifest::text(&storages)?;

        let length = text.len() as u64;
        let (storage, _, descriptor) = self.client.allocate(
            "creating the host storage of the weights manifest",
            Location::Host { numa_node: None },
            length,
            None,
        )?;
        std::fs::File::from(descriptor)
            .write_all_at(text.as_bytes(), 0)
            .map_err(|error| Error::Invalid(format!("writing the weights manifest: {error}")))?;
        let record = byte_tensor(
            key,
            storage::manifest::weights::NAME.to_owned(),
            0,
            length,
            Sharing::Shared,
        );
        self.client.put(
            "publishing the weights manifest",
            vec![storage],
            vec![record],
        )?;
        self.client.record_retained([key]);
        Ok(())
    }

    /// Ends a load that will not serve: returns the weights it reached, in its order, for the
    /// caller to [`forget`](Self::forget). The shared allocations it packed stay unpublished and
    /// any writable tables allocated during the load are released immediately.
    pub(crate) fn abandon(&self) -> Vec<(WeightKey, bool)> {
        let mut state = lock(&self.state);
        state.loading_tables.clear();
        std::mem::take(&mut state.order)
    }

    /// States the address ranges of `loaded`, the tables a load just wrote, to the launch
    /// fingerprints (`ops::fingerprint::equate`): a table of a replacement load whose key, length
    /// and bytes are a serving table's folds as that table, so a graph captured over the serving
    /// table fingerprints as one the replacement model would capture; any other table folds as
    /// itself. Each range is kept by its storage: once a commit or a rollback released a table
    /// and no graph holds it (`ops::Context::take_referenced`), its addresses fold as plain
    /// addresses again.
    ///
    /// The load's writes have completed: what fills a table is issued on this store's stream or
    /// copied synchronously while `Model::open` runs, and the stream is waited for first.
    ///
    /// # Errors
    ///
    /// When the stream cannot be waited for or a table cannot be read.
    fn equate(&self, loaded: &[Written], serving: Option<&[Written]>) -> Result<()> {
        if !loaded.is_empty() && serving.is_some() {
            self.stream.synchronize()?;
        }
        for table in loaded {
            let address = table.storage.address();
            let earlier = serving
                .into_iter()
                .flatten()
                .find(|held| held.key == table.key && held.length == table.length);
            let canonical = match earlier {
                Some(held) if self.read(held)? == self.read(table)? => {
                    ops::fingerprint::canonical(held.storage.address())
                }
                _ => address,
            };
            let table_lease = table.storage.lease().narrow(address, table.length as u64)?;
            ops::fingerprint::equate(&table_lease, canonical);
        }
        Ok(())
    }

    /// The bytes of `table`, read to the host on this store's stream.
    fn read(&self, table: &Written) -> Result<Vec<u8>> {
        let mut bytes = vec![0_u8; table.length];
        let from = table.storage.lease().slice(0, table.length as u64)?;
        platform::copy_to_host(&mut bytes, &from, &self.stream)?;
        Ok(bytes)
    }

    /// Promotes the staged writable tables of a committed replacement model, dropping the
    /// superseded serving model's writable device allocations.
    pub(crate) fn commit_tables(&self) {
        let replaced = {
            let mut state = lock(&self.state);
            state
                .staged_tables
                .take()
                .and_then(|staged| state.serving_tables.replace(staged))
        };
        drop(replaced);
    }

    /// Releases the staged writable tables of a rolled-back or discarded replacement model.
    pub(crate) fn release_tables(&self) {
        let released = lock(&self.state).staged_tables.take();
        drop(released);
    }

    /// How many weights the load in progress reached: the position of the next one.
    pub(crate) fn reached(&self) -> usize {
        lock(&self.state).order.len()
    }

    /// Records a table the load in progress reached and that this store holds no storage for.
    pub(crate) fn note_table(&self, key: &WeightKey) {
        lock(&self.state).order.push((key.clone(), true));
    }

    /// How many weights this rank read back from the Storage Server instead of converting them.
    pub fn from_store(&self) -> usize {
        lock(&self.state).from_store
    }

    /// The bytes of the weights this rank published from what its load read from the
    /// checkpoint: zero for a load whose every weight the Storage Server already held, mapped in
    /// place or derived from another epoch's copies ([`super::derive`]).
    pub fn checkpoint_bytes(&self) -> u64 {
        lock(&self.state).checkpoint_bytes
    }

    /// The bytes of the weights the Storage Server derived on this rank's GPU for its loads from
    /// copies of weights the host's GPUs retain ([`super::derive`]), which no checkpoint read
    /// gave.
    pub fn derived_bytes(&self) -> u64 {
        lock(&self.state).derived_bytes
    }

    /// Counts `bytes` of a weight derived for this store's loads.
    pub(crate) fn note_derived(&self, bytes: u64) {
        lock(&self.state).derived_bytes += bytes;
    }

    /// The key the Storage Server retains this device's copy of `weight` under.
    pub(crate) fn record(&self, weight: &WeightKey) -> Key {
        self.key(weight)
    }

    /// Whether this rank maps the record `record`: a weight it serves, whose retention by the
    /// rank's epoch outlives any one load.
    pub(crate) fn maps(&self, record: Key) -> bool {
        lock(&self.state).mapped.contains_key(&record)
    }

    /// The GPU of the store's device.
    pub(crate) fn gpu(&self) -> [u8; 16] {
        self.gpu
    }

    /// The connection the store retains its weights over.
    pub(crate) fn client(&self) -> &Arc<StorageClient> {
        &self.client
    }

    /// Whether the store publishes nothing ([`Self::new_readonly`]).
    pub(crate) fn is_readonly(&self) -> bool {
        self.readonly.is_some()
    }

    /// Whether `key` lies in the host storage of an offloaded layer stack.
    pub(crate) fn is_offloaded(&self, key: &WeightKey) -> bool {
        self.offloaded(key).is_some()
    }

    /// How many weights this rank published to the Storage Server.
    ///
    /// The server keeps a weight for as long as an epoch retains it, so this is what the host
    /// gained: a load that published nothing grew the store by nothing, and one that published
    /// after a key change added that many records beside the ones the previous key left.
    pub fn published(&self) -> usize {
        lock(&self.state).published
    }

    /// The device bytes a replacement of the weight under `key` takes beside it: the weight's
    /// own length when it shares an allocation, else its whole allocation.
    ///
    /// # Errors
    ///
    /// When this rank maps no weight under `key` and the Storage Server holds none.
    pub(crate) fn replacement_bytes(&self, key: &WeightKey) -> Result<u64> {
        let mapping = self
            .resolve_mapping(self.key(key))?
            .ok_or_else(|| Error::Invariant(format!("the rank maps no weight {key}")))?;

        Ok(if self.packs(mapping.length) {
            mapping.length
        } else {
            mapping.storage.bytes() as u64
        })
    }

    /// Publishes `bytes` under `key` as [`RetainedWeights::publish`] does, placed as the weight
    /// under `replaced` lies, so that [`Self::rebind`] maps it at that weight's address: a
    /// packed weight at the same offset of a shared allocation. A `replaced` this rank does not
    /// map places the weight as a first load does.
    pub(crate) fn publish_replacing(
        &self,
        key: &WeightKey,
        shape: &Shape,
        bytes: &[u8],
        replaced: &WeightKey,
    ) -> Result<Tensor> {
        // The bytes a reload publishes are the ones it read from the checkpoint, as a first
        // load's are.
        lock(&self.state).checkpoint_bytes += bytes.len() as u64;
        self.publish_bytes(key, shape, bytes, Some(replaced))
    }

    /// Publishes under `key` the stack that is the weight under `replaced` with its slots in
    /// another order: slot `to` of the published weight holds slot `slots[to]` of the one that
    /// serves. Returns `None`, publishing nothing, when this rank maps no weight under
    /// `replaced`.
    ///
    /// The bytes are on the device already, at the address the rank serves from, so they are
    /// copied over the device's own memory rather than read from the checkpoint again: on the
    /// store's stream, beside the batches, which read the same bytes.
    ///
    /// # Errors
    ///
    /// When the two weights differ in length or `slots` is no order of the stack's slots, and
    /// as [`RetainedWeights::publish`].
    pub(crate) fn publish_rearranged(
        &self,
        key: &WeightKey,
        shape: &Shape,
        replaced: &WeightKey,
        slots: &[usize],
    ) -> Result<Option<Tensor>> {
        let length = byte_length(key, shape)?;
        let Some(source) = self.resolve_mapping(self.key(replaced))? else {
            return Ok(None);
        };

        let count = slots.len() as u64;
        if count == 0
            || source.length != length
            || !length.is_multiple_of(count)
            || slots.iter().any(|from| *from as u64 >= count)
        {
            return Err(Error::Invalid(format!(
                "{key} of {length} bytes is no order of the {} slots of {replaced}, of {} bytes",
                slots.len(),
                source.length
            )));
        }
        let slot = length / count;
        let base = source.lease()?;

        let tensor = self.publish_with(
            key,
            shape,
            length as usize,
            Some(replaced),
            |target, stream| {
                // The source is the serving weight's read-only mapping and the destination the
                // writable mapping this publication created; the copies hold both until the
                // device passed them.
                let mut copied = platform::Event::recording(stream);
                for (to, from) in slots.iter().enumerate() {
                    let to = target.slice(to as u64 * slot, slot)?;
                    let from = base.slice(*from as u64 * slot, slot)?;
                    copied.join(platform::copy(&to, &from, stream)?)?;
                }
                copied.wait()?;
                Ok(())
            },
        )?;
        drop(source);

        Ok(Some(tensor))
    }

    /// Puts each pair's replacement at the address of the weight that serves, and ends the
    /// rank's retention of the weights replaced. Each pair is the key that serves and the key
    /// that takes its place ([`paired`](crate::storage::reload::paired)).
    ///
    /// The address is what the rank's captured graphs and its modules' tensors hold, so it
    /// stays; the allocation behind it becomes the replacement's, which the Storage Server
    /// retains under the key a load of that expert order asks for. A relaunch therefore finds it
    /// without this rank saying anything, and the mapping stays read-only throughout: no
    /// process writes a published weight.
    ///
    /// `quiet` states that the device ran every use it was given (`platform::quiesce`), which
    /// the region permission map requires before it grants each replacement; the caller issues
    /// no read of the weights until this returns. Returns how many weights moved.
    ///
    /// # Errors
    ///
    /// When the rank maps no weight under a key of a pair, or a replacement does not lie as
    /// the weight it replaces does: nothing moved, and the rank serves on. A refusal of the
    /// permission map or the driver while the weights move leaves the rank with weights of two
    /// orders, and the caller retires the rank.
    pub fn rebind(&self, pairs: &[(WeightKey, WeightKey)], quiet: &Quiet) -> Result<usize> {
        // Validate every pair and extract the mappings under one brief lock so a refusal changes
        // nothing, then execute CUDA VMM rebinds, buffer registration, and Storage Server IPC
        // outside `self.state`.
        let planned: Vec<(Key, Key, Mapping, Mapping)> = {
            let mut state = lock(&self.state);
            let mut named = BTreeSet::new();
            for (serving, replacement) in pairs {
                let (serving_key, replacement_key) = (self.key(serving), self.key(replacement));
                if !named.insert(serving_key) || !named.insert(replacement_key) {
                    return Err(Error::Invariant(format!(
                        "the weight {serving} or its replacement {replacement} is named by two \
                         pairs"
                    )));
                }

                let target = state.mapped.get(&serving_key).ok_or_else(|| {
                    Error::Invariant(format!("the rank maps no weight {serving} to rebind"))
                })?;
                let source = state.mapped.get(&replacement_key).ok_or_else(|| {
                    Error::Invariant(format!(
                        "the rank mapped no weight {replacement} to rebind onto"
                    ))
                })?;

                // The replacement's allocation is mapped over the whole of the serving one: a
                // packed weight's replacement lies at its offset of a shared allocation, so the
                // address the rank's tensors and graphs hold is the replacement's first byte.
                if (target.offset, target.storage.bytes())
                    != (source.offset, source.storage.bytes())
                {
                    return Err(Error::Invariant(format!(
                        "the weight {serving} lies at byte {} of {} and its replacement at byte \
                         {} of {}",
                        target.offset,
                        target.storage.bytes(),
                        source.offset,
                        source.storage.bytes()
                    )));
                }
            }

            let mut planned = Vec::with_capacity(pairs.len());
            for (serving, replacement) in pairs {
                let (serving_key, replacement_key) = (self.key(serving), self.key(replacement));
                let (Some(target), Some(source)) = (
                    state.mapped.remove(&serving_key),
                    state.mapped.remove(&replacement_key),
                ) else {
                    return Err(Error::Invariant(format!(
                        "the weight {serving} or its replacement {replacement} left the store \
                         while it moved"
                    )));
                };
                planned.push((serving_key, replacement_key, target, source));
            }
            planned
        };

        let mut rebound = Vec::with_capacity(planned.len());
        let mut released = BTreeSet::new();
        for (serving_key, replacement_key, target, source) in planned {
            target.storage.rebind(&source.storage, quiet)?;
            // The mapping the replacement was published through ends with `source`: its address
            // is one nothing reads, and the allocation lives on behind the serving address. Drop
            // old registrations outside `self.state` and register under `replacement_key`.
            let mapping = self.with_live_buffer(
                replacement_key,
                Mapping::new(target.storage, target.offset, source.length),
            );
            drop(target.registration);
            drop(source);
            rebound.push((replacement_key, mapping));
            released.insert(serving_key);
        }

        let superseded = {
            let mut state = lock(&self.state);
            let mut superseded = Vec::new();
            for (replacement_key, mapping) in rebound {
                if let Some(old) = state.mapped.insert(replacement_key, mapping) {
                    superseded.push(old);
                }
            }
            superseded
        };
        drop(superseded);

        self.client
            .end_retention(&released, "ending the retention of replaced weights")?;
        Ok(released.len())
    }

    /// The device bytes a load of `weights`, `(key, writable, length)` of weights this rank
    /// maps none of, takes on the device: a weight of its own allocation its length rounded up
    /// to the granularity, the packed weights the allocations of the granularity their aligned
    /// lengths fill, and a table the model writes its length. A weight another rank of the GPU
    /// published is mapped and takes nothing more, which this figure does not know: it bounds
    /// what the load takes from above.
    pub(crate) fn added_bytes(&self, weights: &[(WeightKey, bool, u64)]) -> u64 {
        let granularity = self.granularity as u64;
        let alignment = ops::allocator::ALIGNMENT;
        let (mut own, mut packed) = (0_u64, 0_u64);
        for (key, writable, length) in weights {
            // An offloaded weight lies in host storage and takes no device storage of its own.
            if self.offloaded(key).is_some() {
                continue;
            }
            if *writable {
                own = own.saturating_add(length.next_multiple_of(alignment));
            } else if self.packs(*length) {
                packed = packed.saturating_add(length.next_multiple_of(alignment));
            } else {
                own = own.saturating_add(length.div_ceil(granularity).saturating_mul(granularity));
            }
        }
        let packs = packed.div_ceil(granularity).saturating_mul(granularity);
        own.saturating_add(packs)
    }

    /// Unmaps the weights of `keys` and ends the rank's retention of them: a load that will
    /// not serve leaves no storage behind. The caller holds no tensor over them that a kernel
    /// may still read.
    pub(crate) fn forget(&self, keys: &[WeightKey]) -> Result<()> {
        let (released, dropped_mappings, dropped_packs, freed_ephemeral) = {
            let mut state = lock(&self.state);

            let mut released = BTreeSet::new();
            let mut dropped_mappings = Vec::with_capacity(keys.len());
            for key in keys {
                let key = self.key(key);
                if let Some(mapping) = state.mapped.remove(&key) {
                    dropped_mappings.push(mapping);
                }
                released.insert(key);
            }

            let mut freed_ephemeral = Vec::new();
            let mut dropped_packs = Vec::new();
            if self.readonly.is_some() {
                for key in &released {
                    if let Some(storage) = state.ephemeral_storages.remove(key) {
                        freed_ephemeral.push(storage);
                    }
                }
            }
            // Retained packs drop unpublished tensor records for forgotten weights; ephemeral
            // packs are freed once their last key is forgotten.
            let mut kept_packs = Vec::with_capacity(state.packs.len());
            for mut pack in std::mem::take(&mut state.packs) {
                if pack.retain_unforgotten(&released) {
                    freed_ephemeral.push(pack.storage);
                    dropped_packs.push(pack);
                } else {
                    kept_packs.push(pack);
                }
            }
            state.packs = kept_packs;
            (released, dropped_mappings, dropped_packs, freed_ephemeral)
        };

        drop(dropped_mappings);
        drop(dropped_packs);

        // A read-only store retains no published keys at the server; release any unpublished
        // ephemeral Storage Server allocations backing forgotten candidate-only weights.
        if self.readonly.is_some() {
            if !freed_ephemeral.is_empty() {
                let _ = platform::reclaim::flush();
                self.free_storages(freed_ephemeral)?;
            }
            return Ok(());
        }
        self.client
            .end_retention(&released, "releasing an abandoned weight load")
    }

    /// Explicitly drains and frees any unpublished ephemeral Storage Server allocations held by
    /// this store, returning any transport or server error synchronously instead of deferring to
    /// background teardown in [`Drop`]. Safe to call multiple times or on retained stores.
    pub fn close(&self) -> Result<()> {
        let (dropped_mappings, dropped_packs, freed_ephemeral) = self.drain_ephemeral();
        drop(dropped_mappings);
        drop(dropped_packs);
        if !freed_ephemeral.is_empty() {
            let _ = platform::reclaim::flush();
            self.free_storages(freed_ephemeral)?;
        }
        Ok(())
    }

    /// Removes all remaining unpublished ephemeral storages and packs from `self.state`.
    fn drain_ephemeral(&self) -> (Vec<Mapping>, Vec<Pack>, Vec<u64>) {
        let mut state = lock(&self.state);
        let mut freed = Vec::new();
        let mut dropped_mappings = Vec::new();
        let mut dropped_packs = Vec::new();
        for (key, storage) in std::mem::take(&mut state.ephemeral_storages) {
            if let Some(mapping) = state.mapped.remove(&key) {
                dropped_mappings.push(mapping);
            }
            freed.push(storage);
        }
        let mut kept_packs = Vec::new();
        for pack in std::mem::take(&mut state.packs) {
            match &pack.entries {
                PackEntries::Ephemeral(keys) => {
                    for key in keys {
                        if let Some(mapping) = state.mapped.remove(key) {
                            dropped_mappings.push(mapping);
                        }
                    }
                    freed.push(pack.storage);
                    dropped_packs.push(pack);
                }
                PackEntries::Retained(_) => kept_packs.push(pack),
            }
        }
        state.packs = kept_packs;
        (dropped_mappings, dropped_packs, freed)
    }

    /// The key this device's copy of `weight` is retained under.
    fn key(&self, weight: &WeightKey) -> Key {
        storage::key::device_weight(&storage_key(weight), &self.gpu)
    }

    /// Whether a weight of `length` bytes shares an allocation with other weights rather than
    /// taking one of its own.
    fn packs(&self, length: u64) -> bool {
        length < self.granularity as u64
    }

    /// The tensor of `shape` elements of `key`'s element type over `mapping`.
    fn tensor(&self, mapping: &Mapping, key: &WeightKey, shape: &Shape) -> Result<Tensor> {
        let expected = byte_length(key, shape)?;
        if expected != mapping.length {
            return Err(Error::Invalid(format!(
                "the store holds {} bytes under {key}, and {:?} of {} take {expected}",
                mapping.length,
                shape.dims(),
                ops::abi::name(key.dtype)
            )));
        }

        Ok(ops::retained(
            &mapping.lease()?,
            shape.clone(),
            key.dtype,
            &ops::cuda(self.device.0 as usize),
        )?)
    }

    /// The rank's mapping of the weight retained under `key`, mapped outside `self.state` when
    /// the rank has not mapped it yet; `None` when the Storage Server holds nothing under the
    /// key. A miss is not remembered: another rank of the deployment may publish the weight while
    /// this one serves.
    fn resolve_mapping(&self, key: Key) -> Result<Option<Mapping>> {
        if let Some(mapping) = lock(&self.state).mapped.get(&key).cloned() {
            return Ok(Some(mapping));
        }

        let Some(fetched) = self.fetch(key)? else {
            return Ok(None);
        };
        let fetched = self.with_live_buffer(key, fetched);
        let (mapping, unused) = {
            let mut state = lock(&self.state);
            if let Some(existing) = state.mapped.get(&key) {
                (existing.clone(), Some(fetched))
            } else {
                let cloned = fetched.clone();
                state.mapped.insert(key, fetched);
                state.from_store += 1;
                (cloned, None)
            }
        };
        drop(unused);
        Ok(Some(mapping))
    }

    /// Registers `mapping` in the process-wide [`host_buffers()`] table outside `self.state` when
    /// it backs live device memory (for zero-IPC intra-host weight derivation).
    fn with_live_buffer(&self, key: Key, mut mapping: Mapping) -> Mapping {
        if mapping.length > 0 && mapping.storage.device().is_some() {
            let keepalive: Arc<dyn std::any::Any + Send + Sync> =
                Arc::clone(&mapping.storage) as Arc<dyn std::any::Any + Send + Sync>;
            let reg = host_buffers().register(
                key,
                LiveDeviceBuffer::new(
                    self.device,
                    self.gpu,
                    mapping.address(),
                    None,
                    mapping.length,
                    keepalive,
                ),
            );
            mapping.registration = Some(Arc::new(reg));
        }
        mapping
    }

    /// Maps `key` read-only on this device if the Storage Server holds it; returns `None` when no
    /// epoch has published it there.
    fn fetch(&self, key: Key) -> Result<Option<Mapping>> {
        // A read-only store maps only what the server retained when it was made.
        if self
            .readonly
            .as_ref()
            .is_some_and(|retained| !retained.contains(&key))
        {
            return Ok(None);
        }
        let (got, descriptors) = self.client.get(
            "taking a retained weight",
            vec![key],
            Mode::Read,
            Vec::new(),
        )?;
        let Some(tensor) = got.tensors.iter().find(|tensor| tensor.key == key) else {
            return Ok(None);
        };
        if self.readonly.is_none() {
            self.client.record_retained([key]);
        }
        let (record, descriptor) = got
            .storages
            .iter()
            .zip(descriptors)
            .nth(tensor.storage as usize)
            .ok_or_else(|| Error::Interface("a retained weight names no storage".into()))?;

        // Host storage registered with the device is addressable from a kernel, but every
        // forward would read the model's bytes across the host link: the record is refused by
        // name, where a mapping of it would hide the cost behind a slow run.
        if let Location::Host { .. } = record.location {
            return Err(Error::Interface(format!(
                "the weight {} lies in host storage; a weight is mapped from a device allocation, \
                 so the epoch's weights are moved back to their GPUs before its engines start",
                key.hex()
            )));
        }
        let storage = Storage::map_device(
            &descriptor,
            record.bytes as usize,
            self.device,
            &[],
            Protection::ReadOnly,
        )?;

        let length = tensor.shape.iter().product::<u64>();
        let inside = tensor
            .offset
            .checked_add(length)
            .is_some_and(|end| end <= storage.bytes() as u64);
        if !inside {
            return Err(Error::Interface(format!(
                "the weight {} is recorded as {length} bytes at byte {} of an allocation of {}",
                key.hex(),
                tensor.offset,
                storage.bytes()
            )));
        }

        Ok(Some(Mapping::new(storage, tensor.offset, length)))
    }

    /// Publishes the host bytes `bytes` under `key`, placed as `replaced` lies when it names a
    /// weight this rank maps.
    fn publish_bytes(
        &self,
        key: &WeightKey,
        shape: &Shape,
        bytes: &[u8],
        replaced: Option<&WeightKey>,
    ) -> Result<Tensor> {
        // The key states the element type the bytes are in, so a length the shape does not
        // state would make the next load read the bytes as other numbers.
        let expected = byte_length(key, shape)?;
        if bytes.len() as u64 != expected {
            return Err(Error::Invalid(format!(
                "{:?} of {} is {expected} bytes, not {}",
                shape.dims(),
                ops::abi::name(key.dtype),
                bytes.len()
            )));
        }

        self.publish_with(key, shape, bytes.len(), replaced, |target, stream| {
            // `target` is the weight's writable device bytes of the mapping this publication
            // created; the copy is waited for before the weight is mapped read-only.
            platform::copy_from_host(target, bytes, stream)?.wait()?;
            Ok(())
        })
    }

    /// Publishes a weight of `length` bytes under `key`, whose bytes `write` copies on the
    /// device, and returns the tensor over its read-only mapping. All Storage Server IPC, CUDA
    /// VMM mapping, writes, stream synchronization, and buffer registration run outside
    /// `self.state`.
    ///
    /// `write` is given the device address of the weight's first byte in a writable mapping
    /// and the store's stream to issue its copies on; the stream is waited for before the
    /// weight's record is published, so no reader maps a weight that is partly written.
    fn publish_with(
        &self,
        key: &WeightKey,
        shape: &Shape,
        length: usize,
        replaced: Option<&WeightKey>,
        write: impl FnOnce(&platform::Lease, &Stream) -> Result<()>,
    ) -> Result<Tensor> {
        if length == 0 {
            return Err(Error::Invalid(format!("the weight {key} holds no bytes")));
        }
        let storage_key = self.key(key);

        let at = {
            let mut state = lock(&self.state);
            state.order.push((key.clone(), false));

            // Publishing a key this rank already mapped returns the tensor over the mapping it
            // holds: the bytes are the same weight.
            if let Some(mapping) = state.mapped.get(&storage_key).cloned() {
                drop(state);
                return self.tensor(&mapping, key, shape);
            }

            if self.readonly.is_none() && self.packs(length as u64) {
                // The replacement of a packed weight lies at that weight's offset of a shared
                // allocation of its own, which the rebind then maps at the serving address.
                replaced
                    .and_then(|replaced| state.mapped.get(&self.key(replaced)))
                    .filter(|replaced| self.packs(replaced.length))
                    .map(|replaced| replaced.offset as usize)
            } else {
                None
            }
        };

        let mapping = if self.packs(length as u64) {
            let slot = self.reserve_pack_slot(length, at)?;
            write(
                &slot
                    .written
                    .lease()
                    .slice(slot.offset as u64, length as u64)?,
                &self.stream,
            )?;
            self.stream.synchronize()?;
            self.commit_packed_mapping(slot, storage_key, length)?
        } else {
            self.publish_own(storage_key, length, write)?
        };
        self.tensor(&mapping, key, shape)
    }

    /// Allocates a whole-granularity Storage Server allocation and maps it writable, freeing the
    /// server allocation if VMM mapping fails so no allocation leaks.
    fn allocate_writable_storage(&self, what: &str, length: usize) -> Result<WritableAllocation> {
        let allocation = rounded_allocation_bytes(length, self.granularity).ok_or_else(|| {
            Error::Invalid(format!(
                "a weight of {length} bytes has no allocation of whole multiples of {}",
                self.granularity
            ))
        })?;
        let (storage, record, descriptor) = self.allocate(what, allocation as u64)?;
        let bytes = record.bytes as usize;
        let written = match Storage::map_device(
            &descriptor,
            bytes,
            self.device,
            &[],
            Protection::ReadWrite,
        ) {
            Ok(written) => written,
            Err(error) => {
                let _ = self.free_storages(vec![storage]);
                return Err(error);
            }
        };
        Ok(WritableAllocation {
            storage,
            descriptor,
            bytes,
            written,
        })
    }

    /// Publishes (or, on a read-only store, maps ephemerally) a whole-granularity weight of
    /// `length` bytes in its own allocation outside `self.state`.
    fn publish_own(
        &self,
        key: Key,
        length: usize,
        write: impl FnOnce(&platform::Lease, &Stream) -> Result<()>,
    ) -> Result<Mapping> {
        let what = if self.readonly.is_some() {
            "creating an ephemeral sanitizer weight's storage"
        } else {
            "creating a retained weight's storage"
        };
        let alloc = self.allocate_writable_storage(what, length)?;
        let write_result = (|| -> Result<()> {
            write(
                &alloc.written.lease().slice(0, length as u64)?,
                &self.stream,
            )?;
            self.stream.synchronize()?;
            Ok(())
        })();
        if let Err(error) = write_result {
            drop(alloc.written);
            let _ = platform::reclaim::flush();
            let _ = self.free_storages(vec![alloc.storage]);
            return Err(error);
        }

        if self.readonly.is_some() {
            drop(alloc.written);
            let ro = match Storage::map_device(
                &alloc.descriptor,
                alloc.bytes,
                self.device,
                &[],
                Protection::ReadOnly,
            ) {
                Ok(ro) => ro,
                Err(error) => {
                    let _ = platform::reclaim::flush();
                    let _ = self.free_storages(vec![alloc.storage]);
                    return Err(error);
                }
            };
            let mapping = self.with_live_buffer(key, Mapping::new(ro, 0, length as u64));
            let superseded = {
                let mut state = lock(&self.state);
                state.ephemeral_storages.insert(key, alloc.storage);
                state.mapped.insert(key, mapping.clone())
            };
            drop(superseded);
            return Ok(mapping);
        }

        let tensor = byte_tensor(key, weight_name(&key), 0, length as u64, Sharing::Shared);
        if let Err(error) = self.client.put(
            "publishing a retained weight",
            vec![alloc.storage],
            vec![tensor],
        ) {
            drop(alloc.written);
            let _ = platform::reclaim::flush();
            let _ = self.free_storages(vec![alloc.storage]);
            return Err(error);
        }
        self.client.record_retained([key]);
        drop(alloc.written);

        // The weight is mapped as any reader maps it. When another rank published the key first,
        // the server kept that allocation, and this is the one both read.
        let fetched = self.fetch(key)?.ok_or_else(|| {
            Error::Interface("a published weight was not found under its own key".into())
        })?;
        let mapping = self.with_live_buffer(key, fetched);
        let superseded = {
            let mut state = lock(&self.state);
            state.published += 1;
            state.mapped.insert(key, mapping.clone())
        };
        drop(superseded);
        Ok(mapping)
    }

    /// Reserves `length` bytes at `at` (or the first free aligned offset) inside a shared pack
    /// allocation, allocating a new granularity-sized storage outside `self.state` when none fits.
    fn reserve_pack_slot(&self, length: usize, at: Option<usize>) -> Result<ReservedPackSlot> {
        let allocation = self.granularity;
        {
            let mut state = lock(&self.state);
            let found = state.packs.iter().enumerate().find_map(|(index, pack)| {
                packed_offset(&pack.taken, length, at, allocation).map(|offset| (index, offset))
            });
            if let Some((index, offset)) = found {
                let pack = &mut state.packs[index];
                pack.taken.push(offset..offset + length);
                return Ok(ReservedPackSlot {
                    storage: pack.storage,
                    offset,
                    written: Arc::clone(&pack.written),
                    descriptor: Arc::clone(&pack.descriptor),
                });
            }
        }

        let offset = packed_offset(&[], length, at, allocation).ok_or_else(|| {
            Error::Invariant(format!(
                "a weight of {length} bytes at {at:?} does not fit an empty allocation of \
                 {allocation} bytes"
            ))
        })?;
        let what = if self.readonly.is_some() {
            "creating an ephemeral sanitizer weight pack"
        } else {
            "creating an allocation of packed weights"
        };
        let alloc = self.allocate_writable_storage(what, allocation)?;
        let descriptor = Arc::new(alloc.descriptor);
        let entries = if self.readonly.is_some() {
            PackEntries::Ephemeral(BTreeSet::new())
        } else {
            PackEntries::Retained(Vec::new())
        };
        let slot = ReservedPackSlot {
            storage: alloc.storage,
            offset,
            written: Arc::clone(&alloc.written),
            descriptor: Arc::clone(&descriptor),
        };
        let first_range = offset..offset + length;
        let mut state = lock(&self.state);
        state.packs.push(Pack {
            storage: alloc.storage,
            written: alloc.written,
            descriptor,
            taken: vec![first_range],
            entries,
        });
        if self.readonly.is_none() {
            state.packed_allocations += 1;
        }
        Ok(slot)
    }

    /// Maps a populated [`ReservedPackSlot`] read-only and registers its live buffer outside
    /// `self.state`, then records the weight in its pack and `state.mapped` under a brief lock.
    fn commit_packed_mapping(
        &self,
        slot: ReservedPackSlot,
        key: Key,
        length: usize,
    ) -> Result<Mapping> {
        let storage = Storage::map_device(
            &slot.descriptor,
            self.granularity,
            self.device,
            &[],
            Protection::ReadOnly,
        )?;
        let mapping = self.with_live_buffer(
            key,
            Mapping::new(storage, slot.offset as u64, length as u64),
        );
        let superseded = {
            let mut state = lock(&self.state);
            let pack = state
                .packs
                .iter_mut()
                .find(|pack| pack.storage == slot.storage)
                .ok_or_else(|| {
                    Error::Invariant(format!(
                        "shared weight pack {} disappeared before commit",
                        slot.storage
                    ))
                })?;
            match &mut pack.entries {
                PackEntries::Retained(tensors) => {
                    tensors.push(byte_tensor(
                        key,
                        weight_name(&key),
                        slot.offset as u64,
                        length as u64,
                        Sharing::Shared,
                    ));
                    state.packed += 1;
                    state.published += 1;
                }
                PackEntries::Ephemeral(keys) => {
                    keys.insert(key);
                }
            }
            state.mapped.insert(key, mapping.clone())
        };
        drop(superseded);
        Ok(mapping)
    }

    /// Retains a group of device-computed weights (`outputs`), placed as `replaced` states when
    /// replacing serving weights in place.
    ///
    /// When the store or the Storage Server already retains every output of the group, `write` is
    /// not called and their read-only mappings are returned directly. Otherwise writable storage
    /// is allocated and zeroed for each output, `write` runs without holding the store lock, the
    /// active execution stream is synchronized, and each newly created output is published and
    /// mapped read-only.
    pub(crate) fn derive_replacing(
        &self,
        outputs: &[(&WeightKey, &Shape)],
        replaced: &[Option<&WeightKey>],
        write: &mut dyn FnMut(&[Tensor]) -> weights::Result<()>,
    ) -> weights::Result<Vec<Tensor>> {
        if outputs.is_empty() {
            return Ok(Vec::new());
        }
        for (key, _) in outputs {
            if self.offload.get().is_some_and(|layers| layers.strays(key)) {
                return Err(refusal(
                    key,
                    Error::Unsupported(
                        "the rank keeps its layer stack in host storage, and this load derives \
                         weights outside what it holds there"
                            .into(),
                    ),
                ));
            }
        }

        let storage_keys: Vec<Key> = outputs.iter().map(|(key, _)| self.key(key)).collect();
        let lengths: Vec<usize> = outputs
            .iter()
            .map(|(key, shape)| {
                let bytes = byte_length(key, shape).map_err(|error| refusal(key, error))?;
                let length = usize::try_from(bytes).map_err(|_| {
                    refusal(
                        key,
                        Error::Invalid(format!("{:?} elements overflow a length", shape.dims())),
                    )
                })?;
                if length == 0 {
                    return Err(refusal(
                        key,
                        Error::Invalid(format!("the weight {key} holds no bytes")),
                    ));
                }
                Ok(length)
            })
            .collect::<weights::Result<Vec<_>>>()?;

        let mut existing: Vec<Option<Mapping>> = Vec::with_capacity(outputs.len());
        let mut all_hit = true;
        for (index, &storage_key) in storage_keys.iter().enumerate() {
            let mapping = self
                .resolve_mapping(storage_key)
                .map_err(|error| refusal(outputs[index].0, error))?;
            if mapping.is_none() {
                all_hit = false;
            }
            existing.push(mapping);
        }

        if all_hit {
            let tensors = self.tensors_from_mappings(outputs, existing)?;
            let mut state = lock(&self.state);
            for (key, _) in outputs {
                state.order.push(((*key).clone(), false));
            }
            return Ok(tensors);
        }

        let targets =
            self.build_derive_targets(outputs, replaced, &storage_keys, &lengths, existing)?;
        if let Err(error) = self.execute_derive_write(outputs, &lengths, &targets, write) {
            self.release_unpublished_targets(targets);
            return Err(error);
        }
        let resolved = self.finalize_derive_targets(outputs, targets)?;
        let tensors = self.tensors_from_mappings(outputs, resolved)?;

        let mut state = lock(&self.state);
        for (key, _) in outputs {
            state.order.push(((*key).clone(), false));
        }
        Ok(tensors)
    }

    fn tensors_from_mappings(
        &self,
        outputs: &[(&WeightKey, &Shape)],
        mappings: Vec<Option<Mapping>>,
    ) -> weights::Result<Vec<Tensor>> {
        let mut tensors = Vec::with_capacity(outputs.len());
        for ((key, shape), mapping) in outputs.iter().zip(mappings) {
            let mapping = mapping.ok_or_else(|| {
                refusal(
                    key,
                    Error::Invariant("derived output missing mapping".into()),
                )
            })?;
            tensors.push(
                self.tensor(&mapping, key, shape)
                    .map_err(|error| refusal(key, error))?,
            );
        }
        Ok(tensors)
    }

    fn release_unpublished_targets(&self, targets: Vec<DeriveTarget>) {
        let mut freed = Vec::new();
        for target in targets {
            if let DeriveTarget::Own { alloc, .. } = target {
                drop(alloc.written);
                freed.push(alloc.storage);
            }
        }
        if !freed.is_empty() {
            let _ = platform::reclaim::flush();
            let _ = self.free_storages(freed);
        }
    }

    fn build_derive_targets(
        &self,
        outputs: &[(&WeightKey, &Shape)],
        replaced: &[Option<&WeightKey>],
        storage_keys: &[Key],
        lengths: &[usize],
        existing: Vec<Option<Mapping>>,
    ) -> weights::Result<Vec<DeriveTarget>> {
        let pack_offsets: Vec<Option<usize>> = if self.readonly.is_none() {
            let state = lock(&self.state);
            (0..outputs.len())
                .map(|index| {
                    replaced
                        .get(index)
                        .copied()
                        .flatten()
                        .and_then(|old| state.mapped.get(&self.key(old)))
                        .filter(|old| self.packs(old.length))
                        .map(|old| old.offset as usize)
                })
                .collect()
        } else {
            vec![None; outputs.len()]
        };

        let own_what = if self.readonly.is_some() {
            "creating an ephemeral sanitizer weight's storage"
        } else {
            "creating a retained weight's storage"
        };
        let mut targets = Vec::with_capacity(outputs.len());
        for (index, ((key, _), existing_mapping)) in outputs.iter().zip(existing).enumerate() {
            let length = lengths[index];
            let storage_key = storage_keys[index];
            let built: weights::Result<DeriveTarget> = if let Some(mapping) = existing_mapping {
                Storage::linear(self.device, length)
                    .map(|scratch| DeriveTarget::Existing { mapping, scratch })
                    .map_err(|error| refusal(key, error))
            } else if self.packs(length as u64) {
                self.reserve_pack_slot(length, pack_offsets[index])
                    .map(|slot| DeriveTarget::Packed {
                        slot,
                        storage_key,
                        length,
                    })
                    .map_err(|error| refusal(key, error))
            } else {
                self.allocate_writable_storage(own_what, length)
                    .map(|alloc| DeriveTarget::Own {
                        alloc,
                        storage_key,
                        length,
                    })
                    .map_err(|error| refusal(key, error))
            };
            match built {
                Ok(target) => targets.push(target),
                Err(error) => {
                    self.release_unpublished_targets(targets);
                    return Err(error);
                }
            }
        }
        Ok(targets)
    }

    fn execute_derive_write(
        &self,
        outputs: &[(&WeightKey, &Shape)],
        lengths: &[usize],
        targets: &[DeriveTarget],
        write: &mut dyn FnMut(&[Tensor]) -> weights::Result<()>,
    ) -> weights::Result<()> {
        let cuda_device = ops::cuda(self.device.0 as usize);
        // Zero-initialize all writable targets on the store stream in one joined wait before
        // `write` runs on the active execution stream so kernels observe clean zeroed memory.
        let mut zeroed = platform::Event::recording(&self.stream);
        for (index, target) in targets.iter().enumerate() {
            let lease = target
                .write_lease(lengths[index])
                .map_err(|error| refusal(outputs[index].0, error))?;
            let fill = platform::fill_u8(&lease, 0, &self.stream)
                .map_err(|error| refusal(outputs[index].0, Error::Cuda(error)))?;
            zeroed
                .join(fill)
                .map_err(|error| refusal(outputs[index].0, Error::Cuda(error)))?;
        }
        zeroed
            .wait()
            .map_err(|error| refusal(outputs[0].0, Error::Cuda(error)))?;

        let writable_tensors: Vec<Tensor> = targets
            .iter()
            .zip(outputs.iter())
            .zip(lengths.iter())
            .map(|((target, (key, shape)), &length)| {
                let lease = target
                    .write_lease(length)
                    .map_err(|error| refusal(key, error))?;
                Ok(ops::retained(
                    &lease,
                    (*shape).clone(),
                    key.dtype,
                    &cuda_device,
                )?)
            })
            .collect::<weights::Result<Vec<_>>>()?;

        write(&writable_tensors)?;
        drop(writable_tensors);

        // Synchronize the active execution stream (falling back to device sync when no explicit
        // stream is bound) and the store's own stream so no reader maps partly-written storage.
        if let Some(stream) = ops::context::current_stream() {
            stream
                .synchronize()
                .map_err(|error| refusal(outputs[0].0, Error::Cuda(error)))?;
        } else if ops::compute::device().ok().flatten().is_some() {
            cuda_device.synchronize()?;
        }
        self.stream
            .synchronize()
            .map_err(|error| refusal(outputs[0].0, Error::Cuda(error)))?;
        Ok(())
    }

    fn finalize_derive_targets(
        &self,
        outputs: &[(&WeightKey, &Shape)],
        targets: Vec<DeriveTarget>,
    ) -> weights::Result<Vec<Option<Mapping>>> {
        let mut resolved: Vec<Option<Mapping>> = vec![None; outputs.len()];
        let mut newly_mapped_own: Vec<(Key, Mapping, Option<u64>)> = Vec::new();
        let cleanup_own =
            |extra_id: Option<u64>,
             mapped: Vec<(Key, Mapping, Option<u64>)>,
             remaining: &mut dyn Iterator<Item = (usize, DeriveTarget)>| {
                let mut freed = Vec::new();
                if let Some(id) = extra_id {
                    freed.push(id);
                }
                for (_, mapping, id) in mapped {
                    drop(mapping);
                    if let Some(id) = id {
                        freed.push(id);
                    }
                }
                for (_, rem) in remaining {
                    if let DeriveTarget::Own { alloc, .. } = rem {
                        drop(alloc.written);
                        freed.push(alloc.storage);
                    }
                }
                if !freed.is_empty() {
                    let _ = platform::reclaim::flush();
                    let _ = self.free_storages(freed);
                }
            };

        let mut iter = targets.into_iter().enumerate();
        while let Some((index, target)) = iter.next() {
            let key = outputs[index].0;
            match target {
                DeriveTarget::Existing { mapping, scratch } => {
                    drop(scratch);
                    resolved[index] = Some(mapping);
                }
                DeriveTarget::Packed {
                    slot,
                    storage_key,
                    length,
                } => match self.commit_packed_mapping(slot, storage_key, length) {
                    Ok(mapping) => resolved[index] = Some(mapping),
                    Err(error) => {
                        cleanup_own(None, newly_mapped_own, &mut iter);
                        return Err(refusal(key, error));
                    }
                },
                DeriveTarget::Own {
                    alloc,
                    storage_key,
                    length,
                } => {
                    let storage_id = alloc.storage;
                    if self.readonly.is_some() {
                        drop(alloc.written);
                        let ro = match Storage::map_device(
                            &alloc.descriptor,
                            alloc.bytes,
                            self.device,
                            &[],
                            Protection::ReadOnly,
                        ) {
                            Ok(ro) => ro,
                            Err(error) => {
                                cleanup_own(Some(storage_id), newly_mapped_own, &mut iter);
                                return Err(refusal(key, error));
                            }
                        };
                        let mapping =
                            self.with_live_buffer(storage_key, Mapping::new(ro, 0, length as u64));
                        newly_mapped_own.push((storage_key, mapping.clone(), Some(storage_id)));
                        resolved[index] = Some(mapping);
                    } else {
                        let tensor = byte_tensor(
                            storage_key,
                            weight_name(&storage_key),
                            0,
                            length as u64,
                            Sharing::Shared,
                        );
                        if let Err(error) = self.client.put(
                            "publishing a retained weight",
                            vec![storage_id],
                            vec![tensor],
                        ) {
                            drop(alloc.written);
                            cleanup_own(Some(storage_id), newly_mapped_own, &mut iter);
                            return Err(refusal(key, error));
                        }
                        self.client.record_retained([storage_key]);
                        drop(alloc.written);
                        let fetched = match self.fetch(storage_key) {
                            Ok(Some(fetched)) => fetched,
                            Ok(None) => {
                                cleanup_own(None, newly_mapped_own, &mut iter);
                                return Err(refusal(
                                    key,
                                    Error::Interface(
                                        "a published derived weight was not found under its own \
                                         key"
                                        .into(),
                                    ),
                                ));
                            }
                            Err(error) => {
                                cleanup_own(None, newly_mapped_own, &mut iter);
                                return Err(refusal(key, error));
                            }
                        };
                        let mapping = self.with_live_buffer(storage_key, fetched);
                        newly_mapped_own.push((storage_key, mapping.clone(), None));
                        resolved[index] = Some(mapping);
                    }
                }
            }
        }

        if !newly_mapped_own.is_empty() {
            let superseded = {
                let mut state = lock(&self.state);
                let mut superseded = Vec::new();
                for (storage_key, mapping, ephemeral_id) in newly_mapped_own {
                    if let Some(id) = ephemeral_id {
                        state.ephemeral_storages.insert(storage_key, id);
                    } else {
                        state.published += 1;
                    }
                    if let Some(old) = state.mapped.insert(storage_key, mapping) {
                        superseded.push(old);
                    }
                }
                superseded
            };
            drop(superseded);
        }

        Ok(resolved)
    }

    /// The weight retained under `key` as a tensor, when the store or the server holds it.
    fn find(&self, key: &WeightKey, shape: &Shape) -> Result<Option<Tensor>> {
        let Some(mapping) = self.resolve_mapping(self.key(key))? else {
            return Ok(None);
        };
        let tensor = self.tensor(&mapping, key, shape)?;
        lock(&self.state).order.push((key.clone(), false));
        Ok(Some(tensor))
    }

    /// A table of `shape` elements, all zero, in device storage of this process that kernels
    /// may write: the device zeroes it, so no host bytes are produced or copied for it.
    fn table(&self, key: &WeightKey, shape: &Shape) -> Result<Tensor> {
        let length = usize::try_from(byte_length(key, shape)?).map_err(|_| {
            Error::Invalid(format!("{:?} elements overflow a length", shape.dims()))
        })?;

        let storage = Storage::linear(self.device, length)?;
        let zeroed = storage.lease().slice(0, length as u64)?;
        platform::fill_u8(&zeroed, 0, &self.stream)?.wait()?;

        let tensor = ops::retained(
            &storage.lease(),
            shape.clone(),
            key.dtype,
            &ops::cuda(self.device.0 as usize),
        )?;

        let mut state = lock(&self.state);
        state.order.push((key.clone(), true));
        state.loading_tables.push(Written {
            key: key.clone(),
            storage,
            length,
        });
        Ok(tensor)
    }
}

impl Drop for WeightStore {
    /// One line when the store goes: what this rank's loads read back and what they published.
    ///
    /// A reader looking at the Storage Server's size after a key change cannot tell a rank that
    /// reused its weights from one that grew the store; these two figures do, once per store
    /// because the question is about the store and not about a weight.
    fn drop(&mut self) {
        {
            let state = lock(&self.state);
            if state.from_store > 0 || state.published > 0 {
                tracing::info!(
                    device = %self.device,
                    mapped = state.mapped.len(),
                    from_store = state.from_store,
                    published = state.published,
                    packed = state.packed,
                    packed_allocations = state.packed_allocations,
                    "the rank's retained weights: what it mapped, read back and published"
                );
            }
        }
        let (dropped_mappings, dropped_packs, freed_ephemeral) = self.drain_ephemeral();
        drop(dropped_mappings);
        drop(dropped_packs);
        if !freed_ephemeral.is_empty() {
            let client = Arc::clone(&self.client);
            crate::reaper::run(move || {
                let _ = platform::reclaim::flush();
                let _ = client.put(
                    "freeing unpublished candidate weight storages",
                    freed_ephemeral,
                    Vec::new(),
                );
            });
        }
    }
}

impl RetainedWeights for WeightStore {
    fn retained(&self, key: &WeightKey, shape: &Shape) -> weights::Result<Option<Tensor>> {
        if let Some(layers) = self.offloaded(key) {
            let found = layers
                .retained(key, shape)
                .map_err(|error| refusal(key, error))?;
            if found.is_some() {
                lock(&self.state).order.push((key.clone(), false));
            }
            return Ok(found);
        }
        self.find(key, shape).map_err(|error| refusal(key, error))
    }

    fn publish(&self, key: &WeightKey, shape: &Shape, bytes: &[u8]) -> weights::Result<Tensor> {
        // The bytes a load publishes are the ones it read and converted from the checkpoint,
        // except a computed weight's (one with a provenance), which no checkpoint read gave.
        if key.provenance.is_none() {
            lock(&self.state).checkpoint_bytes += bytes.len() as u64;
        }
        if let Some(layers) = self.offloaded(key) {
            let tensor = layers
                .publish(key, shape, bytes)
                .map_err(|error| refusal(key, error))?;
            lock(&self.state).order.push((key.clone(), false));
            return Ok(tensor);
        }
        // A load of other weights of the stack than the ones its host storage holds would read
        // them from device storage beside it, without the slots: a rank serves the stack it
        // started with.
        if self.offload.get().is_some_and(|layers| layers.strays(key)) {
            return Err(refusal(
                key,
                Error::Unsupported(
                    "the rank keeps its layer stack in host storage, and this load reads other \
                     weights of the stack than the ones it holds there"
                        .into(),
                ),
            ));
        }
        self.publish_bytes(key, shape, bytes, None)
            .map_err(|error| refusal(key, error))
    }

    /// The table lives in this process alone and is not retained: the launch that fills it
    /// runs in every load.
    fn writable(&self, key: &WeightKey, shape: &Shape) -> weights::Result<Tensor> {
        self.table(key, shape).map_err(|error| refusal(key, error))
    }

    fn derive(
        &self,
        outputs: &[(&WeightKey, &Shape)],
        write: &mut dyn FnMut(&[Tensor]) -> weights::Result<()>,
    ) -> weights::Result<Vec<Tensor>> {
        self.derive_replacing(outputs, &[], write)
    }
}

#[cfg(test)]
mod tests;

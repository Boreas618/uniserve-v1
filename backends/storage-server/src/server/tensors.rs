//! The requests the server's ledger decides ([`super::ledger`]): a head's claims, epochs and
//! retention, a worker's allocations, puts, maps and write access, the GPUs' quotas, and the
//! host's admission of new host storage. Each request becomes one input of the ledger; its
//! response is made from what the ledger answered.

use std::collections::{BTreeMap, BTreeSet};
use std::io;
use std::os::fd::OwnedFd;

use ::storage::protocol::{
    Claim, Claimant, ErrorKind, FabricHandle, HostStorage, Key, Location, Mode, Response, Scope,
    Segment, StorageRecord, StorageTag, TensorRecord, Tensors, UNNAMED_HOST_REGIONS, Usage,
};
use hlse_core::device_storage::{Allocate, AllocateBatch, Done, Put, Refusal, WindowOwner};

use super::ledger::{
    Answer, Backing, Input, Meta, access_of, mode_of, random_token, refused, token,
};
use super::{Attachment, Handling, Server, invalid, resource};
use crate::ClientId;
use crate::memory;

/// Maximum number of settlement-time reclaim retries per worker device allocation request if the
/// Transfer Server reports a larger observed VMM size or concurrent device reservations consume
/// headroom while the allocation was in flight.
const MAX_SETTLEMENT_RETRIES: u8 = 4;

/// Linear ledger token carried by a pending device allocation until the Transfer Server reports
/// its outcome.
enum PendingAlloc {
    Single {
        allocate: Allocate,
        segment: Option<Segment>,
    },
    Batch {
        allocate: AllocateBatch,
        segments: Vec<Option<Segment>>,
    },
}

/// Result of settling a completed allocation (`Input::Allocated` / `Input::AllocatedBatch`)
/// against [`DeviceStorage`].
struct GrantOutcome {
    handling: Handling,
    quota_or_device_refused: bool,
}

/// Refusal classification for [`Server::try_reserve_immediate`].
pub(super) enum ReserveError {
    /// Quota or whole-GPU room exceeded; reclaiming other epochs' space may admit the request.
    Reclaimable((ErrorKind, String)),
    /// Non-reclaimable refusal (including [`Refusal::OutsideExceeded`] or invalid request).
    Immediate((ErrorKind, String)),
}

/// A worker's device storage allocation (single or atomic batch) that the Transfer Server makes
/// for the ledger, until it reports it ([`Server::worker_allocated`] /
/// [`Server::worker_allocated_batch`]).
///
/// Keyed in `Server::allocating` by the single storage ID (or the batch's first storage ID).
pub(super) struct Pending {
    alloc: PendingAlloc,
    client: ClientId,
    request: u64,
    pub(super) gpu: [u8; 16],
    settlement_retries: u8,
}

impl Server {
    /// `claim`: see [`::storage::protocol::Request::Claim`], by `claimant` for `scopes`.
    /// Returns the handling result together with any uncommitted trial epochs that were rolled
    /// back so the caller can notify the buffer pool sessions.
    pub(super) fn claim(
        &mut self,
        id: ClientId,
        deployment: &str,
        (claimant, scopes): (Claimant, &[Scope]),
        epoch: u64,
        retire: &[u64],
    ) -> Result<(Handling, Vec<u64>), (ErrorKind, String)> {
        let what = format!("claiming epoch {epoch} of {deployment}");
        let deployment_id = self.store.names.deployment_id(deployment);
        // The numbers the deployment's epochs name their claimants by: a claimant they no
        // longer name gives its number up.
        let named: BTreeSet<u8> = self
            .store
            .ledger()
            .deployment(deployment_id)
            .into_iter()
            .flat_map(|entry| &entry.named)
            .flat_map(|(_, claimants)| claimants.iter().map(|(claimant, _)| *claimant))
            .collect();
        let claimant = self
            .store
            .names
            .claimant_id(deployment_id, claimant, &named)
            .ok_or_else(|| invalid(&format!("{what}: every claimant number is taken")))?;
        let scopes = self.store.names.scope_ids(scopes);
        let secret = random_token().map_err(resource)?;
        let input = Input::Claim {
            head: id,
            claimant,
            scopes,
            epoch,
            retire: retire.to_vec(),
            secret,
        };
        match self.take(input) {
            Answer::Done(Done::Claimed {
                secret,
                rolled_back,
                ..
            }) => {
                tracing::info!(deployment, epoch, ?retire, "a head claimed the deployment");
                let claim = Claim(secret.to_le_bytes());
                Ok((
                    Handling::Response(Response::Claimed { claim }, Vec::new()),
                    rolled_back,
                ))
            }
            Answer::Wait => Ok((Handling::Wait, Vec::new())),
            Answer::Refused(Refusal::NotHead) => Err((
                ErrorKind::Claimed,
                format!("deployment {deployment} has a connected head"),
            )),
            Answer::Refused(reason) => Err(refused(reason, &what)),
            _ => Err(unanswered(&what)),
        }
    }

    /// `take_claim`: see [`Request::TakeClaim`](::storage::protocol::Request::TakeClaim). The
    /// head connection `id` of this host, stating the token of `deployment`'s claim, becomes the
    /// deployment's head in place of the connection that holds the claim, which retires: it is
    /// answered nothing more and ended once what it was owed is written.
    ///
    /// # Errors
    ///
    /// Refused when `claim` is not the deployment's claim, when the claim is held by no other
    /// connected head, or when that connection has a request in flight.
    pub(super) fn take_claim(
        &mut self,
        id: ClientId,
        deployment: &str,
        claim: Claim,
    ) -> Result<Handling, (ErrorKind, String)> {
        let Some(dep_id) = self.store.names.find_deployment(deployment) else {
            return Err(invalid("the deployment holds no claim on this host"));
        };
        let Some(entry) = self.store.ledger().deployment(dep_id) else {
            return Err(invalid("the deployment holds no claim on this host"));
        };
        if entry.claim == 0 || entry.secret != token(claim) {
            return Err(invalid(&format!(
                "the token stated is not the claim of {deployment}"
            )));
        }
        let Some(from) = entry.head.filter(|&head| head != id) else {
            return Err(invalid(&format!(
                "no other connection holds the claim of {deployment}"
            )));
        };
        let (from_version, quiet) = match self
            .connections
            .clients
            .get(&id)
            .zip(self.connections.clients.get(&from))
        {
            Some((taking, holding)) if taking.pidfd.is_some() => (
                holding.version,
                !holding.held && holding.high.is_empty() && holding.low.is_empty(),
            ),
            _ => {
                return Err(invalid(
                    "a claim is taken over on its host, from a connected head",
                ));
            }
        };
        if !quiet {
            return Err(invalid(&format!(
                "the connection holding the claim of {deployment} has a request in flight"
            )));
        }

        self.report(Input::HeadMove { from, to: id });
        if !self.claim_held_by(deployment, id) {
            return Err(invalid(&format!(
                "the ledger kept the claim of {deployment} where it was"
            )));
        }
        let version = self
            .connections
            .clients
            .get(&id)
            .map_or(0, |client| client.version);
        if let Some(holding) = self.connections.clients.get_mut(&from) {
            holding.retiring = true;
        }
        tracing::info!(
            deployment,
            from = from_version,
            to = version,
            "a head connection took the deployment's claim over"
        );
        Ok(Handling::Response(Response::ClaimTaken, Vec::new()))
    }

    /// `unclaim`: see [`::storage::protocol::Request::Unclaim`]. Every claimant of `epoch` stops
    /// naming `scopes`, and the epoch's retention of them ends.
    pub(super) fn unclaim(
        &mut self,
        id: ClientId,
        deployment: &str,
        epoch: u64,
        scopes: &[Scope],
    ) -> Result<Handling, (ErrorKind, String)> {
        let what = format!("ending epoch {epoch}'s retention of scopes of {deployment}");
        let scopes = self.store.names.scope_ids(scopes);
        match self.take(Input::Unclaim {
            head: id,
            epoch,
            scopes,
        }) {
            Answer::Done(Done::Retained { released }) => {
                tracing::info!(
                    deployment,
                    epoch,
                    released,
                    "a head ended an epoch's retention of scopes"
                );
                Ok(Handling::Response(
                    Response::Unclaimed { released },
                    Vec::new(),
                ))
            }
            Answer::Refused(Refusal::NotHead) => {
                Err(invalid("only the claiming head ends an epoch's scopes"))
            }
            Answer::Refused(reason) => Err(refused(reason, &what)),
            _ => Err(unanswered(&what)),
        }
    }

    /// Publish a committed set atomically before any reader can observe it.
    /// Returns the response together with newly published epochs so the caller can commit them
    /// in the buffer pool sessions.
    pub(super) fn publish_epochs(
        &mut self,
        id: ClientId,
        deployment: &str,
        epochs: &[u64],
    ) -> Result<(Handling, Vec<u64>), (ErrorKind, String)> {
        let what = format!("publishing epochs {epochs:?} of {deployment}");
        // The epochs that leave now because the successor an update prepares is unpublished: once
        // it is published they keep leaving until they retire ([`super::reclaim::leaving`]).
        let predecessors: Vec<u64> = self
            .store
            .names
            .find_deployment(deployment)
            .and_then(|dep_id| {
                let dep = self.store.ledger().deployment(dep_id)?;
                Some(
                    dep.epochs
                        .iter()
                        .copied()
                        .filter(|epoch| {
                            !epochs.contains(epoch)
                                && self.reclaim.leaving(&self.store, dep_id, *epoch)
                        })
                        .collect(),
                )
            })
            .unwrap_or_default();
        match self.take(Input::Publish {
            head: id,
            epochs: epochs.to_vec(),
        }) {
            Answer::Done(Done::Published { newly }) => {
                if !newly.is_empty()
                    && let Some(dep_id) = self.store.names.find_deployment(deployment)
                    && let Some(dep) = self.store.ledger().deployment(dep_id)
                {
                    let claim = dep.claim;
                    let held: Vec<u64> = predecessors
                        .into_iter()
                        .filter(|epoch| dep.epochs.contains(epoch))
                        .collect();
                    self.reclaim.succeed(dep_id, claim, &held);
                }
                Ok((Handling::Response(Response::Published, Vec::new()), newly))
            }
            Answer::Refused(Refusal::NotHead) => {
                Err(invalid("only the claiming head publishes committed epochs"))
            }
            Answer::Refused(Refusal::UnheldEpoch) => {
                Err(invalid("only claimed epochs can be published"))
            }
            Answer::Refused(reason) => Err(refused(reason, &what)),
            _ => Err(unanswered(&what)),
        }
    }

    /// `keep_weights`: see [`::storage::protocol::Request::KeepWeights`]. Refused unless the
    /// caller is the deployment's head.
    pub(super) fn keep_weights(
        &mut self,
        id: ClientId,
        deployment: &str,
        epochs: &[u64],
        cache_keys: &[Key],
    ) -> Result<Handling, (ErrorKind, String)> {
        let what = format!("keeping epochs {epochs:?} of {deployment} as their weights");
        match self.take(Input::KeepWeights {
            head: id,
            epochs: epochs.to_vec(),
            keep_exclusive: cache_keys.to_vec(),
        }) {
            Answer::Done(Done::Retained { released }) => {
                tracing::info!(
                    deployment,
                    ?epochs,
                    released,
                    "epochs retain their weights and rollback cache"
                );
                Ok(Handling::Response(
                    Response::Retained { released },
                    Vec::new(),
                ))
            }
            Answer::Refused(Refusal::NotHead) => Err(invalid(&format!(
                "only the head that claimed {deployment} keeps its epochs' weights"
            ))),
            Answer::Refused(reason) => Err(refused(reason, &what)),
            _ => Err(unanswered(&what)),
        }
    }

    /// Admits `bytes` of new host storage, or refuses what the host cannot hold
    /// ([`HostStorage::room`]): its available storage, with the bytes the host regions no session
    /// names return as they retire, less the server's reserve and what retained storage has yet
    /// to allocate. When `bytes` fits only with some of those regions' bytes, the regions unnamed
    /// longest retire until the bytes they return cover what the host lacks
    /// ([`HostStorage::lacking`], [`super::sessions::Sessions::make_host_room`]), and their parts
    /// are released. A refusal retires none and states the bytes still lacking.
    pub(super) fn admit_host(&mut self, bytes: u64) -> Result<(), (ErrorKind, String)> {
        let host = self.host_storage().map_err(resource)?;
        if bytes > host.room() {
            return Err(host_refusal(bytes, &host));
        }

        let lacking = host.lacking(bytes);
        if lacking > 0 {
            let (released, returned) = self.sessions.make_host_room(lacking);
            self.release_host_parts(released);
            // The room counted every unnamed region, so their bytes cover what the host lacks
            // unless the buffer pools' thread retired fewer of them than it was asked to: then
            // the host holds what the regions that did retire returned.
            if returned < lacking {
                let retired = HostStorage {
                    available: host.available.saturating_add(returned),
                    unnamed: 0,
                    ..host
                };
                return Err(host_refusal(bytes, &retired));
            }
        }
        Ok(())
    }

    /// What the host admits of new host storage now, as the connection `id` is told it: one of a
    /// version before [`UNNAMED_HOST_REGIONS`] is told no unnamed bytes
    /// ([`HostStorage::unnamed`]), which its version does not state.
    pub(super) fn host_report(&self, id: ClientId) -> io::Result<HostStorage> {
        let mut host = self.host_storage()?;
        let version = self
            .connections
            .clients
            .get(&id)
            .map_or(0, |client| client.version);
        if version < UNNAMED_HOST_REGIONS {
            host.unnamed = 0;
        }
        Ok(host)
    }

    /// What the host admits of new host storage now ([`Self::admit_host`]).
    pub(super) fn host_storage(&self) -> io::Result<HostStorage> {
        let available = platform::host::available_memory()?;
        Ok(HostStorage {
            available,
            reserve: self.settings.server.host_reserve_bytes(available),
            unnamed: self.sessions.unnamed_bytes(),
            // Every host storage the server holds was admitted as it was created: what it has yet
            // to allocate of what it promises counts here. A host storage promises its bytes,
            // except a part of a host region, which promises its region's active prefix
            // ([`super::sessions::Sessions::part_promises`]).
            unallocated: {
                let promises = self.sessions.part_promises();
                self.store
                    .host_storages()
                    .iter()
                    .filter_map(|id| Some((id, self.store.storage(id)?)))
                    .map(|(id, storage)| {
                        let allocated = rustix::fs::fstat(&storage.descriptor)
                            .map_or(0, |stat| (stat.st_blocks as u64).saturating_mul(512));
                        let promised = promises.get(id).map_or(storage.record.bytes, |&bytes| {
                            bytes.min(storage.record.bytes)
                        });
                        promised.saturating_sub(allocated)
                    })
                    .sum::<u64>()
            },
        })
    }

    /// `reserve`: see [`::storage::protocol::Request::Quota`]. A worker reserves in its
    /// deployment's quota, the Transfer Server in every quota of the GPU.
    pub(super) fn reserve(
        &mut self,
        (id, request_id): (ClientId, u64),
        owner: WindowOwner,
        gpu: [u8; 16],
        (total, limit, outside_limit): (u64, Option<u64>, Option<u64>),
        items: &[(StorageTag, u64)],
    ) -> Result<Handling, (ErrorKind, String)> {
        let allowed = |tag: &StorageTag| match owner {
            WindowOwner::Proc(_) => {
                matches!(
                    tag,
                    StorageTag::GraphPool
                        | StorageTag::Process
                        | StorageTag::Staging
                        | StorageTag::Sanitizer
                        | StorageTag::Private
                )
            }
            WindowOwner::TransferServer => {
                matches!(tag, StorageTag::Staging | StorageTag::TransferContext)
            }
        };
        if let Some(&(tag, _)) = items.iter().find(|(tag, _)| !allowed(tag)) {
            return Err(invalid(&match owner {
                WindowOwner::Proc(_) => format!("a worker reserves no {}", tag.name()),
                WindowOwner::TransferServer => {
                    format!("the Transfer Server reserves no {}", tag.name())
                }
            }));
        }
        let location = self.store.names.location_id(Location::Device { gpu })?;
        if matches!(owner, WindowOwner::TransferServer)
            && items
                .iter()
                .any(|&(tag, bytes)| tag == StorageTag::Staging && bytes > 0)
        {
            self.on_transfer_context_pinned_transient(location);
        }
        let (raises_bytes, in_quota) = self.reservation_raise_delta(owner, location, items);
        let caller = match owner {
            WindowOwner::Proc(proc_id) => self.proc_caller(proc_id),
            WindowOwner::TransferServer => super::reclaim::Caller::Host,
        };
        self.check_private_credit(owner, location, items)?;
        let current_limit = match owner {
            WindowOwner::Proc(proc_id) => self.store.ledger().proc(proc_id).and_then(|st| {
                self.store
                    .ledger()
                    .quota(st.identity.deployment, location)
                    .limit
            }),
            WindowOwner::TransferServer => None,
        };
        let tightens_limit = match (limit, current_limit) {
            (Some(proposed), Some(existing)) => proposed < existing,
            (Some(_), None) => true,
            (None, _) => false,
        };
        let quota_in_scope = in_quota || tightens_limit;
        let physical_shortfall = if raises_bytes > 0 || tightens_limit {
            self.physical_shortfall(caller, location, raises_bytes, quota_in_scope, limit)
        } else {
            0
        };
        // Reject reservations that already violate `OutsideBound` before queuing behind any
        // window or reclaim waiter: reclaiming in-quota KV cache cannot admit an outside-quota
        // request that exceeds its own `outside_limit`.
        if let Some(err) = self.outside_bound_refusal(owner, gpu, location, outside_limit, items) {
            return Err(err);
        }
        let transient_staging =
            Self::is_transient_transfer_staging(owner, limit, outside_limit, items);
        let queue_blocked = if transient_staging {
            self.window_or_overrun_blocks(location, owner)
        } else {
            self.must_queue_on(location, owner)
        };
        if ((raises_bytes > 0 && queue_blocked) || physical_shortfall > 0)
            && let Some(held) = self.try_enqueue_admission(
                (id, request_id),
                owner,
                caller,
                location,
                (raises_bytes, quota_in_scope),
                super::reclaim::Waiter::Quota {
                    owner,
                    gpu,
                    location,
                    total,
                    limit,
                    outside_limit,
                    tags: items.to_vec(),
                },
            )
        {
            return Ok(held);
        }
        let prev_usage = self.device_total_usage(location);
        // The bytes this statement lowers of each item, read before the ledger takes it: the
        // owner's reservations that wait on this GPU were stated over what it held until now.
        let lowered: Vec<(StorageTag, u64)> = items
            .iter()
            .filter_map(|&(tag, bytes)| {
                let held = self.current_booked(owner, location, tag.slot_id()?);
                (bytes < held).then(|| (tag, held - bytes))
            })
            .collect();
        match self.try_reserve_immediate(id, owner, gpu, (total, limit, outside_limit), items) {
            Ok(handling) => {
                if matches!(owner, WindowOwner::TransferServer)
                    && self.transfer_staging_bytes_on(location) > 0
                {
                    self.on_transfer_context_pinned(location);
                }
                if !lowered.is_empty() {
                    self.reclaim
                        .lower_pending_reservations(owner, location, &lowered);
                }
                if self.device_total_usage(location) < prev_usage {
                    self.reclaim.note_freed_gpu(location);
                }
                Ok(handling)
            }
            Err(ReserveError::Reclaimable((ErrorKind::Quota, msg)))
                if raises_bytes > 0 || tightens_limit =>
            {
                if let Some(held) = self.try_enqueue_admission(
                    (id, request_id),
                    owner,
                    caller,
                    location,
                    (raises_bytes, quota_in_scope),
                    super::reclaim::Waiter::Quota {
                        owner,
                        gpu,
                        location,
                        total,
                        limit,
                        outside_limit,
                        tags: items.to_vec(),
                    },
                ) {
                    Ok(held)
                } else {
                    // Nothing on the GPU can be reclaimed for the request: the refusal states the
                    // bytes it adds and how many of them find no room, from the ledger's exact
                    // usage, limits and room.
                    let lacks = self.physical_shortfall(
                        caller,
                        location,
                        raises_bytes,
                        quota_in_scope,
                        limit,
                    );
                    Err((
                        ErrorKind::Quota,
                        format!(
                            "{msg}: the request adds {raises_bytes} bytes, {lacks} of which find \
                             no room that storage held on the GPU can give back"
                        ),
                    ))
                }
            }
            Err(ReserveError::Reclaimable(err) | ReserveError::Immediate(err)) => Err(err),
        }
    }

    /// Checks whether a worker reservation already violates `OutsideBound` on `location` so
    /// `reserve` fails immediately instead of queuing in `Waiter::Quota` behind a window or
    /// reclaim waiter.
    fn outside_bound_refusal(
        &self,
        owner: WindowOwner,
        gpu: [u8; 16],
        location: hlse_core::device_storage::LocationId,
        outside_limit: Option<u64>,
        items: &[(StorageTag, u64)],
    ) -> Option<(ErrorKind, String)> {
        let WindowOwner::Proc(proc_id) = owner else {
            return None;
        };
        let dep_id = self
            .store
            .ledger()
            .proc(proc_id)
            .map(|st| st.identity.deployment);
        let effective_limit = match outside_limit {
            Some(0) => None,
            Some(cap) => Some(cap),
            None => dep_id.and_then(|dep| self.store.ledger().outside_limit(dep, location)),
        }?;
        let what = format!("reserving on GPU {}", ::storage::protocol::gpu_name(&gpu));
        // Tightening `outside_limit` below existing outside usage is immediately refused by
        // `Input::SetOutsideLimit` before `Input::Reserve` runs.
        if let (Some(cap), Some(dep)) = (outside_limit.filter(|&c| c > 0), dep_id)
            && self
                .store
                .ledger()
                .outside_usage(dep, location)
                .is_none_or(|used| used > cap)
        {
            return Some(refused(Refusal::OutsideExceeded, &what));
        }
        // Compute this worker process's own post-request outside-quota bytes on `location`: if
        // this single process already exceeds `effective_limit`, `DeviceStorage` will always
        // refuse with `Refusal::OutsideExceeded` regardless of other epochs' in-quota usage.
        let mut proc_outside: BTreeMap<hlse_core::device_storage::ItemId, u64> = BTreeMap::new();
        if let Some(st) = self.store.ledger().proc(proc_id) {
            for &((loc, iid), bytes) in &st.reservations {
                if loc == location && !hlse_core::device_storage::item_quota_class(iid).in_quota() {
                    proc_outside.insert(iid, bytes);
                }
            }
        }
        for &(tag, bytes) in items {
            if !tag.in_quota()
                && let Some(iid) = tag.slot_id()
            {
                proc_outside.insert(iid, bytes);
            }
        }
        let proc_total: u64 = proc_outside
            .values()
            .copied()
            .fold(0u64, u64::saturating_add);
        if proc_total > effective_limit {
            return Some(refused(Refusal::OutsideExceeded, &what));
        }
        None
    }

    /// Refuses a statement of `items` by a process whose epoch released bytes that are booked to
    /// its successor, unless what the statement adds fits beside them
    /// ([`Self::check_credit`]). A statement replaces the named slots together, so it adds the
    /// net increase of its slots inside the quota over what the process holds of them.
    fn check_private_credit(
        &self,
        owner: WindowOwner,
        location: hlse_core::device_storage::LocationId,
        items: &[(StorageTag, u64)],
    ) -> Result<(), (ErrorKind, String)> {
        let WindowOwner::Proc(id) = owner else {
            return Ok(());
        };
        let Some(process) = self.store.ledger().proc(id) else {
            return Ok(());
        };
        let mut change = 0i128;
        for &(tag, bytes) in items {
            if tag.in_quota()
                && let Some(slot) = tag.slot_id()
            {
                let current = process
                    .reservations
                    .iter()
                    .find(|(key, _)| *key == (location, slot))
                    .map_or(0, |(_, value)| *value);
                change += i128::from(bytes) - i128::from(current);
            }
        }
        if change > 0 {
            self.check_credit(
                self.proc_caller(id),
                location,
                u64::try_from(change).unwrap_or(u64::MAX),
            )?;
        }
        Ok(())
    }

    /// Computes the exact positive raise in bytes (`0` if non-increasing) and whether any raised
    /// tag counts inside the deployment's quota.
    pub(super) fn reservation_raise_delta(
        &self,
        owner: WindowOwner,
        location: hlse_core::device_storage::LocationId,
        items: &[(StorageTag, u64)],
    ) -> (u64, bool) {
        let mut add: u64 = 0;
        let mut in_quota = false;
        for &(tag, new_bytes) in items {
            let Some(iid) = tag.slot_id() else {
                continue;
            };
            let cur = match owner {
                WindowOwner::Proc(proc_id) => self
                    .store
                    .ledger()
                    .proc(proc_id)
                    .and_then(|st| {
                        st.reservations
                            .iter()
                            .find(|((loc, it), _)| *loc == location && *it == iid)
                            .map(|(_, b)| *b)
                    })
                    .unwrap_or(0),
                WindowOwner::TransferServer => self
                    .store
                    .ledger()
                    .transfer_reservations()
                    .iter()
                    .find(|((loc, it), _)| *loc == location && *it == iid)
                    .map_or(0, |(_, b)| *b),
            };
            if new_bytes > cur {
                add = add.saturating_add(new_bytes - cur);
                if tag.in_quota() {
                    in_quota = true;
                }
            }
        }
        (add, in_quota)
    }

    /// Attempts to apply a reservation directly against [`DeviceStorage`] without queuing.
    pub(super) fn try_reserve_immediate(
        &mut self,
        id: ClientId,
        owner: WindowOwner,
        gpu: [u8; 16],
        (total, limit, outside_limit): (u64, Option<u64>, Option<u64>),
        items: &[(StorageTag, u64)],
    ) -> Result<Handling, ReserveError> {
        let numbered: Vec<_> = items
            .iter()
            .filter_map(|(tag, bytes)| Some((tag.slot_id()?, *bytes)))
            .collect();
        let location = self
            .store
            .names
            .location_id(Location::Device { gpu })
            .map_err(ReserveError::Immediate)?;
        let what = format!("reserving on GPU {}", ::storage::protocol::gpu_name(&gpu));
        self.check_private_credit(owner, location, items)
            .map_err(ReserveError::Immediate)?;
        let dep_id = match owner {
            WindowOwner::Proc(proc_id) => self
                .store
                .ledger()
                .proc(proc_id)
                .map(|st| st.identity.deployment),
            WindowOwner::TransferServer => None,
        };
        if let (Some(dep_id), Some(cap)) = (dep_id, outside_limit) {
            let desired = (cap > 0).then_some(cap);
            if self.store.ledger().outside_limit(dep_id, location) != desired {
                match self.take(Input::SetOutsideLimit {
                    deployment: dep_id,
                    gpu: location,
                    bytes: cap,
                }) {
                    Answer::Done(Done::OutsideLimitSet) => {}
                    Answer::Refused(reason) => {
                        return Err(ReserveError::Immediate(refused(reason, &what)));
                    }
                    _ => return Err(ReserveError::Immediate(unanswered(&what))),
                }
            }
        }
        let deployment = dep_id.map(|dep| self.store.names.deployment(dep).to_owned());
        let input = match owner {
            WindowOwner::Proc(proc_id) => Input::Reserve {
                proc_id,
                gpu: location,
                limit,
                items: numbered.clone(),
            },
            WindowOwner::TransferServer => Input::TransferServerReserve {
                gpu: location,
                items: numbered.clone(),
            },
        };
        match self.take(input) {
            Answer::Done(Done::Reserved { .. }) => {
                // Clear any prior measurement overrun for items whose exact reservation was just
                // accepted cleanly into `DeviceStorage`.
                for &(iid, _) in &numbered {
                    self.clear_overrun(owner, location, iid);
                }
                // The GPU's total as the last process that reserved on it stated it.
                if total > 0 {
                    self.store.record_total(gpu, total);
                }
                Ok(Handling::Response(
                    Response::Usage(Usage {
                        quotas: self.quotas(&[gpu], deployment.as_deref()),
                        host: self
                            .host_report(id)
                            .map_err(resource)
                            .map_err(ReserveError::Immediate)?,
                        tasks: Vec::new(),
                    }),
                    Vec::new(),
                ))
            }
            Answer::Refused(Refusal::QuotaExceeded) => {
                let deployments: Vec<String> = match deployment {
                    Some(deployment) => vec![deployment],
                    None => self
                        .quotas(&[gpu], None)
                        .into_iter()
                        .filter_map(|quota| quota.deployment)
                        .collect(),
                };
                let mut refusal = refused(Refusal::QuotaExceeded, &what);
                for deployment in deployments {
                    refusal = self.quota_refusal(&deployment, location, &what);
                }
                Err(ReserveError::Reclaimable(refusal))
            }
            Answer::Refused(Refusal::OutsideExceeded) => Err(ReserveError::Immediate(refused(
                Refusal::OutsideExceeded,
                &what,
            ))),
            Answer::Refused(Refusal::DeviceExceeded) => Err(ReserveError::Reclaimable(
                self.device_refusal(location, &what),
            )),
            Answer::Refused(reason) => Err(ReserveError::Immediate(refused(reason, &what))),
            _ => Err(ReserveError::Immediate(unanswered(&what))),
        }
    }

    /// `retain`: the copies on `at` of the listed keys that exist are held for the caller's
    /// scope in its epoch, and the epoch releases every other tensor of the scope; other epochs
    /// keep theirs.
    pub(super) fn retain(
        &mut self,
        id: ClientId,
        keys: &[Key],
        at: &[Location],
    ) -> Result<Handling, (ErrorKind, String)> {
        let at = self.store.names.location_ids(at)?;
        match self.take(Input::Retain {
            proc_id: id,
            keys: keys.to_vec(),
            at,
        }) {
            Answer::Done(Done::Retained { released }) => Ok(Handling::Response(
                Response::Retained { released },
                Vec::new(),
            )),
            Answer::Refused(reason) => Err(refused(reason, "retaining tensors")),
            _ => Err(unanswered("retaining tensors")),
        }
    }

    /// `unretain` (version 56): ends the caller's scope+epoch retention of `keys` at `at` (every
    /// location when empty) directly in `O(|keys|)` via [`Input::Unretain`], leaving every other
    /// retained tensor untouched without scanning or rewriting the retained set.
    pub(super) fn unretain(
        &mut self,
        id: ClientId,
        keys: &[Key],
        at: &[Location],
    ) -> Result<Handling, (ErrorKind, String)> {
        let at = self.store.names.location_ids(at)?;
        match self.take(Input::Unretain {
            proc_id: id,
            keys: keys.to_vec(),
            at,
        }) {
            Answer::Done(Done::Retained { released }) => Ok(Handling::Response(
                Response::Retained { released },
                Vec::new(),
            )),
            Answer::Refused(reason) => Err(refused(reason, "unretaining tensors")),
            _ => Err(unanswered("unretaining tensors")),
        }
    }

    /// `get`: see [`::storage::protocol::Request::Get`].
    pub(super) fn get(
        &mut self,
        id: ClientId,
        keys: &[Key],
        mode: Mode,
        at: &[Location],
    ) -> Result<Handling, (ErrorKind, String)> {
        let at = self.store.names.location_ids(at)?;
        let grant = match self.take(Input::Get {
            proc_id: id,
            keys: keys.to_vec(),
            at,
            mode: mode_of(mode),
        }) {
            Answer::Grant(grant) => grant,
            Answer::Wait => return Ok(Handling::Wait),
            Answer::Refused(reason) => return Err(refused(reason, "mapping tensors")),
            _ => return Err(unanswered("mapping tensors")),
        };

        // Each storage once, in the order the grant lists them, which the tensors index.
        let mut index = BTreeMap::new();
        let mut storages = Vec::with_capacity(grant.storages().len());
        let mut attachments = Vec::with_capacity(grant.storages().len());
        for (storage, _, _) in grant.storages() {
            let Some(backing) = self.store.storage(storage) else {
                return Err(invalid(&format!("storage {storage} has no descriptor")));
            };
            index.insert(*storage, storages.len() as u32);
            storages.push(backing.record);
            attachments.push(Attachment::Storage(*storage));
        }
        let tensors = grant
            .tensors()
            .iter()
            .filter_map(|granted| {
                let storage = *index.get(&granted.storage)?;
                Some(Meta::decode(&granted.meta).record(
                    granted.key,
                    storage,
                    (granted.offset, granted.len),
                    granted.access,
                ))
            })
            .collect();
        Ok(Handling::Response(
            Response::Tensors(Tensors {
                tensors,
                storages,
                missing: grant.missing().clone(),
            }),
            attachments,
        ))
    }

    /// Exact physical byte size the Transfer Server's VMM allocator allocates for `bytes` on
    /// `gpu`, matching `transfer::device_storage` (`bytes.checked_next_multiple_of(granularity)`).
    fn physical_device_bytes(&self, gpu: [u8; 16], bytes: u64) -> Result<u64, (ErrorKind, String)> {
        let gran = self.gpu_granularity(gpu)?;
        bytes.checked_next_multiple_of(gran).ok_or_else(|| {
            (
                ErrorKind::Resource,
                format!("allocating {bytes} bytes of storage: granularity alignment overflow"),
            )
        })
    }

    /// Exact per-storage physical byte sizes and their sum for a device batch allocation on `gpu`.
    fn physical_device_batch(
        &self,
        gpu: [u8; 16],
        sizes: &[u64],
    ) -> Result<(Vec<u64>, u64), (ErrorKind, String)> {
        let gran = self.gpu_granularity(gpu)?;
        let mut physical_sizes = Vec::with_capacity(sizes.len());
        let mut total_bytes: u64 = 0;
        for &bytes in sizes {
            let aligned = bytes.checked_next_multiple_of(gran).ok_or_else(|| {
                (
                    ErrorKind::Resource,
                    "allocating storage batch: granularity alignment overflow".into(),
                )
            })?;
            total_bytes = total_bytes.checked_add(aligned).ok_or_else(|| {
                (
                    ErrorKind::Resource,
                    "allocating storage batch: total bytes overflow".into(),
                )
            })?;
            physical_sizes.push(aligned);
        }
        Ok((physical_sizes, total_bytes))
    }

    /// `allocate`: see [`::storage::protocol::Request::Allocate`], request `request` of the
    /// worker `id`. Host storage is created here and responded at once; device storage is the
    /// Transfer Server's to create, and its request is responded once it reported it
    /// ([`Self::allocated`]).
    pub(super) fn allocate(
        &mut self,
        (id, request): (ClientId, u64),
        location: Location,
        bytes: u64,
        segment: Option<Segment>,
    ) -> Result<Handling, (ErrorKind, String)> {
        if let Location::Device { gpu } = location {
            if self.transfers.awaiting_measurement() {
                return Ok(Handling::Wait);
            }
            if self.transfers.client().is_none() {
                return Err(super::transfers::unavailable());
            }
            // Align to the GPU's exact VMM allocation granularity up front so shortfall calculation,
            // `ReclaimQueue` demand, and in-flight `DeviceStorage` booking match the physical size
            // the Transfer Server allocates (preventing settlement-time rounding overshoot).
            let physical_bytes = self.physical_device_bytes(gpu, bytes)?;
            let location_id = self.store.names.location_id(location)?;
            let owner = hlse_core::device_storage::WindowOwner::Proc(id);
            let caller = self.proc_caller(id);
            self.check_credit(caller, location_id, physical_bytes)?;
            // Opportunistic KV cache segment growth from a serving predecessor (or single-epoch
            // steady state, where no older reclaimable engine epoch exists) must never suspend on
            // `ReclaimQueue`: if a reclaim, overrun, or measurement window is active on the GPU,
            // refuse immediately with `ErrorKind::Quota` so the predecessor's serial thread exits
            // `grow` at once and can service incoming `Event::Reclaim` without self-deadlocking.
            // A newer epoch opening its initial KV arena beside an older epoch enters
            // `ReclaimQueue` normally to trigger switch-time reclaim from its predecessor.
            if segment.is_some() && !self.segment_can_reclaim(location_id, caller) {
                let shortfall =
                    self.compute_shortfall(caller, location_id, physical_bytes, true, None);
                let physical_shortfall =
                    self.physical_shortfall(caller, location_id, physical_bytes, true, None);
                if self.is_reclaim_target_on(location_id, caller) {
                    return Err((
                        ErrorKind::Quota,
                        format!(
                            "KV segment growth on GPU {} deferred while reclaim needs the room",
                            platform::DeviceUuid(gpu)
                        ),
                    ));
                }
                // Zero-shortfall single-epoch KV segment growth arriving behind a transient
                // measurement window, queue, or in-flight Transfer Server release falls through to
                // `ReclaimQueue` FIFO wait; any other non-reclaimable allocation runs
                // immediately and returns the standard quota refusal if it exceeds the limit (while
                // asking an idle Transfer Server to release its primary context so subsequent grows
                // see the reclaimed headroom).
                if shortfall > 0
                    || (!self.must_queue_on(location_id, owner) && physical_shortfall == 0)
                {
                    if shortfall > 0 && !self.has_active_engine_demand(location_id) {
                        self.request_transfer_context_release(location_id, shortfall);
                    }
                    return self.try_allocate_immediate(
                        (id, request),
                        location,
                        physical_bytes,
                        segment,
                        0,
                    );
                }
            }
            if (self.must_queue_on(location_id, owner)
                || self.physical_shortfall(caller, location_id, physical_bytes, true, None) > 0)
                && let Some(held) = self.try_enqueue_admission(
                    (id, request),
                    owner,
                    caller,
                    location_id,
                    (physical_bytes, true),
                    super::reclaim::Waiter::Allocate {
                        location: location_id,
                        gpu,
                        bytes: physical_bytes,
                        segment,
                        settlement_retries: 0,
                    },
                )
            {
                return Ok(held);
            }
            match self.try_allocate_immediate((id, request), location, physical_bytes, segment, 0) {
                Ok(handling) => return Ok(handling),
                Err((ErrorKind::Quota, msg)) => {
                    if let Some(held) = self.try_enqueue_admission(
                        (id, request),
                        owner,
                        caller,
                        location_id,
                        (physical_bytes, true),
                        super::reclaim::Waiter::Allocate {
                            location: location_id,
                            gpu,
                            bytes: physical_bytes,
                            segment,
                            settlement_retries: 0,
                        },
                    ) {
                        return Ok(held);
                    }
                    return Err((ErrorKind::Quota, msg));
                }
                Err(err) => return Err(err),
            }
        }
        self.try_allocate_immediate((id, request), location, bytes, segment, 0)
    }

    /// Attempts to allocate storage immediately against [`DeviceStorage`] without queuing.
    pub(super) fn try_allocate_immediate(
        &mut self,
        (id, request): (ClientId, u64),
        location: Location,
        bytes: u64,
        segment: Option<Segment>,
        settlement_retries: u8,
    ) -> Result<Handling, (ErrorKind, String)> {
        let what = format!("allocating {bytes} bytes of storage");
        let location_id = self.store.names.location_id(location)?;
        self.check_credit(self.proc_caller(id), location_id, bytes)?;
        let allocate = match self.take(Input::Allocate {
            proc_id: id,
            location: location_id,
            bytes,
            tag: request,
        }) {
            Answer::Allocate(allocate) => allocate,
            Answer::Refused(Refusal::QuotaExceeded) => {
                let deployment = self.deployment_of_proc(id);
                return Err(self.quota_refusal(&deployment, location_id, &what));
            }
            Answer::Refused(Refusal::DeviceExceeded) => {
                return Err(self.device_refusal(location_id, &what));
            }
            Answer::Refused(reason) => return Err(refused(reason, &what)),
            _ => return Err(unanswered(&what)),
        };
        match location {
            Location::Host { numa_node } => {
                // The host admits it whole, as the server creates it; the ledger counts it at
                // the size the server made it.
                let created = self.admit_host(bytes).and_then(|()| {
                    memory::shared_memory("hlse-storage", bytes, numa_node, false).map_err(resource)
                });
                match created {
                    Ok((descriptor, observed)) => Ok(self
                        .grant(
                            id,
                            allocate.done(observed),
                            (location, segment, None),
                            descriptor,
                        )
                        .handling),
                    Err(refusal) => {
                        self.allocation_failed(allocate);
                        Err(refusal)
                    }
                }
            }
            Location::Device { gpu } => {
                let Some(transfer_server) = self.transfers.client() else {
                    self.allocation_failed(allocate);
                    if self.transfers.starting() {
                        return Ok(Handling::Wait);
                    }
                    return Err(super::transfers::unavailable());
                };
                self.connections.push_event(
                    transfer_server,
                    ::storage::protocol::Event::Allocate {
                        request: allocate.storage(),
                        gpu,
                        bytes,
                    },
                    Vec::new(),
                );
                self.transfers.in_flight.allocating.insert(
                    allocate.storage(),
                    Pending {
                        alloc: PendingAlloc::Single { allocate, segment },
                        client: id,
                        request,
                        gpu,
                        settlement_retries,
                    },
                );
                if let Some(loc) = self.store.names.find_gpu(&gpu) {
                    self.note_transfer_context_pinned(loc);
                }
                Ok(Handling::Held)
            }
        }
    }

    /// `allocate_batch`: see [`::storage::protocol::Request::AllocateBatch`], request `request` of
    /// worker `id`. Every admission and rollback decision lives inside `DeviceStorage` via ONE
    /// `Input::AllocateBatch` and ONE linear [`AllocateBatch`] token.
    pub(super) fn allocate_batch(
        &mut self,
        (id, request): (ClientId, u64),
        location: Location,
        sizes: &[u64],
        segments: &[Option<Segment>],
    ) -> Result<Handling, (ErrorKind, String)> {
        if sizes.is_empty() {
            return Err(invalid("allocating an empty storage batch"));
        }
        if !segments.is_empty() && segments.len() != sizes.len() {
            return Err(invalid(&format!(
                "allocating storage batch: {} segments do not match {} sizes",
                segments.len(),
                sizes.len()
            )));
        }
        let segments_vec: Vec<Option<Segment>> = if segments.is_empty() {
            vec![None; sizes.len()]
        } else {
            segments.to_vec()
        };
        let has_segments = segments_vec.iter().any(Option::is_some);
        if let Location::Device { gpu } = location {
            if self.transfers.awaiting_measurement() {
                return Ok(Handling::Wait);
            }
            if self.transfers.client().is_none() {
                return Err(super::transfers::unavailable());
            }
            // Round every storage in the batch up to the GPU's exact VMM allocation granularity up
            // front so shortfall calculation, `ReclaimQueue` demand, and in-flight `DeviceStorage`
            // booking match the physical sizes the Transfer Server allocates.
            let (physical_sizes, physical_total) = self.physical_device_batch(gpu, sizes)?;
            let location_id = self.store.names.location_id(location)?;
            let owner = hlse_core::device_storage::WindowOwner::Proc(id);
            let caller = self.proc_caller(id);
            self.check_credit(caller, location_id, physical_total)?;
            // Apply the exact same anti-deadlock guard as single-segment `Allocate { segment:
            // Some(_) }` when a batch allocates KV cache segments (such as `kv_rw`): a serving
            // predecessor or single-epoch steady-state worker never suspends in `ReclaimQueue`
            // against its own reclaim.
            if has_segments && !self.segment_can_reclaim(location_id, caller) {
                let shortfall =
                    self.compute_shortfall(caller, location_id, physical_total, true, None);
                let physical_shortfall =
                    self.physical_shortfall(caller, location_id, physical_total, true, None);
                if self.is_reclaim_target_on(location_id, caller) {
                    return Err((
                        ErrorKind::Quota,
                        format!(
                            "KV segment batch growth on GPU {} deferred while reclaim needs the \
                             room",
                            platform::DeviceUuid(gpu)
                        ),
                    ));
                }
                if shortfall > 0
                    || (!self.must_queue_on(location_id, owner) && physical_shortfall == 0)
                {
                    if shortfall > 0 && !self.has_active_engine_demand(location_id) {
                        self.request_transfer_context_release(location_id, shortfall);
                    }
                    return self.try_allocate_batch_immediate(
                        (id, request),
                        location,
                        &physical_sizes,
                        &segments_vec,
                        0,
                    );
                }
            }
            if (self.must_queue_on(location_id, owner)
                || self.physical_shortfall(caller, location_id, physical_total, true, None) > 0)
                && let Some(held) = self.try_enqueue_admission(
                    (id, request),
                    owner,
                    caller,
                    location_id,
                    (physical_total, true),
                    super::reclaim::Waiter::AllocateBatch {
                        location: location_id,
                        gpu,
                        sizes: physical_sizes.clone(),
                        segments: segments_vec.clone(),
                        total_bytes: physical_total,
                        settlement_retries: 0,
                    },
                )
            {
                return Ok(held);
            }
            match self.try_allocate_batch_immediate(
                (id, request),
                location,
                &physical_sizes,
                &segments_vec,
                0,
            ) {
                Ok(handling) => return Ok(handling),
                Err((ErrorKind::Quota, msg)) => {
                    if let Some(held) = self.try_enqueue_admission(
                        (id, request),
                        owner,
                        caller,
                        location_id,
                        (physical_total, true),
                        super::reclaim::Waiter::AllocateBatch {
                            location: location_id,
                            gpu,
                            sizes: physical_sizes,
                            segments: segments_vec,
                            total_bytes: physical_total,
                            settlement_retries: 0,
                        },
                    ) {
                        return Ok(held);
                    }
                    return Err((ErrorKind::Quota, msg));
                }
                Err(err) => return Err(err),
            }
        }
        let Some(_total_bytes) = sizes
            .iter()
            .try_fold(0_u64, |acc, &bytes| acc.checked_add(bytes))
        else {
            return Err((
                ErrorKind::Resource,
                "allocating storage batch: total bytes overflow".into(),
            ));
        };
        self.try_allocate_batch_immediate((id, request), location, sizes, &segments_vec, 0)
    }

    /// Attempts to allocate an atomic batch of storages immediately against [`DeviceStorage`]
    /// without queuing.
    pub(super) fn try_allocate_batch_immediate(
        &mut self,
        (id, request): (ClientId, u64),
        location: Location,
        sizes: &[u64],
        segments: &[Option<Segment>],
        settlement_retries: u8,
    ) -> Result<Handling, (ErrorKind, String)> {
        let total_bytes = sizes.iter().copied().fold(0_u64, u64::saturating_add);
        let what = format!(
            "allocating batch of {} storages ({total_bytes} bytes)",
            sizes.len()
        );
        let location_id = self.store.names.location_id(location)?;
        self.check_credit(self.proc_caller(id), location_id, total_bytes)?;
        let allocate = match self.take(Input::AllocateBatch {
            proc_id: id,
            location: location_id,
            sizes: sizes.to_vec(),
            tag: request,
        }) {
            Answer::AllocateBatch(allocate) => allocate,
            Answer::Refused(Refusal::QuotaExceeded) => {
                let deployment = self.deployment_of_proc(id);
                return Err(self.quota_refusal(&deployment, location_id, &what));
            }
            Answer::Refused(Refusal::DeviceExceeded) => {
                return Err(self.device_refusal(location_id, &what));
            }
            Answer::Refused(reason) => return Err(refused(reason, &what)),
            _ => return Err(unanswered(&what)),
        };
        match location {
            Location::Host { numa_node } => {
                if let Err(refusal) = self.admit_host(total_bytes) {
                    self.allocation_batch_failed(allocate);
                    return Err(refusal);
                }
                let mut observed = Vec::with_capacity(allocate.storages().len());
                let mut items = Vec::with_capacity(allocate.storages().len());
                for (&(_, bytes), &segment) in allocate
                    .storages()
                    .iter()
                    .zip(segments.iter().chain(std::iter::repeat(&None)))
                {
                    match memory::shared_memory("hlse-storage", bytes, numa_node, false)
                        .map_err(resource)
                    {
                        Ok((descriptor, actual)) => {
                            observed.push(actual);
                            items.push((segment, None, descriptor));
                        }
                        Err(refusal) => {
                            drop(items);
                            self.allocation_batch_failed(allocate);
                            return Err(refusal);
                        }
                    }
                }
                Ok(self
                    .grant_batch(id, allocate.done(observed), location, items)
                    .handling)
            }
            Location::Device { gpu } => {
                let Some(transfer_server) = self.transfers.client() else {
                    self.allocation_batch_failed(allocate);
                    if self.transfers.starting() {
                        return Ok(Handling::Wait);
                    }
                    return Err(super::transfers::unavailable());
                };
                let storages = allocate.storages().to_vec();
                let first_storage = storages[0].0;
                self.connections.push_event(
                    transfer_server,
                    ::storage::protocol::Event::AllocateBatch {
                        request: first_storage,
                        gpu,
                        storages,
                    },
                    Vec::new(),
                );
                self.transfers.in_flight.allocating.insert(
                    first_storage,
                    Pending {
                        alloc: PendingAlloc::Batch {
                            allocate,
                            segments: segments.to_vec(),
                        },
                        client: id,
                        request,
                        gpu,
                        settlement_retries,
                    },
                );
                if let Some(loc) = self.store.names.find_gpu(&gpu) {
                    self.note_transfer_context_pinned(loc);
                }
                Ok(Handling::Held)
            }
        }
    }

    /// The ledger takes `done`, an atomic batch allocation's settlement for worker `id`, created
    /// over `items` (optional segment tag + fabric handle + descriptor in matching order) at
    /// `location`: either grants every storage together or refuses and frees all of them.
    fn grant_batch(
        &mut self,
        id: ClientId,
        done: Input,
        location: Location,
        items: Vec<(Option<Segment>, Option<FabricHandle>, OwnedFd)>,
    ) -> GrantOutcome {
        let what = "allocating storage batch";
        match self.take(done) {
            Answer::GrantingBatch(granting) => {
                let mut storages = Vec::with_capacity(granting.storages().len());
                let mut attachments = Vec::with_capacity(granting.storages().len());
                for (&(storage, bytes), (segment, fabric, descriptor)) in
                    granting.storages().iter().zip(items)
                {
                    let record = StorageRecord {
                        location,
                        bytes,
                        segment,
                        fabric,
                    };
                    self.back(storage, Backing { record, descriptor });
                    storages.push((storage, record));
                    attachments.push(Attachment::Storage(storage));
                }
                GrantOutcome {
                    handling: Handling::Response(
                        Response::AllocatedBatch { storages },
                        attachments,
                    ),
                    quota_or_device_refused: false,
                }
            }
            Answer::Refused(reason) => {
                let quota_or_device_refused =
                    matches!(reason, Refusal::QuotaExceeded | Refusal::DeviceExceeded);
                let (kind, message) = match reason {
                    Refusal::QuotaExceeded => {
                        let deployment = self.deployment_of_proc(id);
                        match self.store.names.find_location(&location) {
                            Some(location) => self.quota_refusal(&deployment, location, what),
                            None => refused(reason, what),
                        }
                    }
                    Refusal::DeviceExceeded => match self.store.names.find_location(&location) {
                        Some(location) => self.device_refusal(location, what),
                        None => refused(reason, what),
                    },
                    reason => refused(reason, what),
                };
                GrantOutcome {
                    handling: Handling::Response(Response::Error { kind, message }, Vec::new()),
                    quota_or_device_refused,
                }
            }
            _ => {
                let (kind, message) = unanswered(what);
                GrantOutcome {
                    handling: Handling::Response(Response::Error { kind, message }, Vec::new()),
                    quota_or_device_refused: false,
                }
            }
        }
    }

    /// The ledger takes `done`, an allocation's end for worker `id`, created over `descriptor`
    /// at `location` for `segment`, with the fabric handle its creator exported: the response
    /// grants the storage, or refuses it, freeing it.
    fn grant(
        &mut self,
        id: ClientId,
        done: Input,
        (location, segment, fabric): (Location, Option<Segment>, Option<FabricHandle>),
        descriptor: OwnedFd,
    ) -> GrantOutcome {
        let what = "allocating storage";
        match self.take(done) {
            Answer::Granting(granting) => {
                let storage = granting.storage();
                let record = StorageRecord {
                    location,
                    bytes: granting.bytes(),
                    segment,
                    fabric,
                };
                self.back(storage, Backing { record, descriptor });
                GrantOutcome {
                    handling: Handling::Response(
                        Response::Allocated { storage, record },
                        vec![Attachment::Storage(storage)],
                    ),
                    quota_or_device_refused: false,
                }
            }
            Answer::Refused(reason) => {
                let quota_or_device_refused =
                    matches!(reason, Refusal::QuotaExceeded | Refusal::DeviceExceeded);
                let (kind, message) = match reason {
                    Refusal::QuotaExceeded => {
                        let deployment = self.deployment_of_proc(id);
                        match self.store.names.find_location(&location) {
                            Some(location) => self.quota_refusal(&deployment, location, what),
                            None => refused(reason, what),
                        }
                    }
                    Refusal::DeviceExceeded => match self.store.names.find_location(&location) {
                        Some(location) => self.device_refusal(location, what),
                        None => refused(reason, what),
                    },
                    reason => refused(reason, what),
                };
                GrantOutcome {
                    handling: Handling::Response(Response::Error { kind, message }, Vec::new()),
                    quota_or_device_refused,
                }
            }
            _ => {
                let (kind, message) = unanswered(what);
                GrantOutcome {
                    handling: Handling::Response(Response::Error { kind, message }, Vec::new()),
                    quota_or_device_refused: false,
                }
            }
        }
    }

    /// The Transfer Server created the device storage of a worker's pending ledger storage
    /// `storage` (`descriptor`, `bytes` long as it made it, exporting `fabric`), or `failure`
    /// says why it did not. Storage with a fabric handle that the server does not retain after
    /// all is released at once, so the Transfer Server holds no creating handle of it.
    pub(super) fn worker_allocated(
        &mut self,
        storage: u64,
        (bytes, fabric): (u64, Option<FabricHandle>),
        failure: Option<&str>,
        descriptor: Option<OwnedFd>,
    ) {
        if !matches!(
            self.transfers.in_flight.allocating.get(&storage),
            Some(Pending {
                alloc: PendingAlloc::Single { .. },
                ..
            })
        ) {
            if fabric.is_some() {
                self.storage_released(storage, None);
            }
            return;
        }
        let Some(Pending {
            alloc: PendingAlloc::Single { allocate, segment },
            client,
            request,
            gpu,
            settlement_retries,
        }) = self.transfers.in_flight.allocating.remove(&storage)
        else {
            return;
        };
        let outcome = match (failure, descriptor) {
            (None, Some(descriptor)) => self.grant(
                client,
                allocate.done(bytes),
                (Location::Device { gpu }, segment, fabric),
                descriptor,
            ),
            (failure, _) => {
                self.allocation_failed(allocate);
                let reason = failure.unwrap_or("the device storage came without its descriptor");
                GrantOutcome {
                    handling: Handling::Response(
                        Response::Error {
                            kind: ErrorKind::Resource,
                            message: format!("creating device storage: {reason}"),
                        },
                        Vec::new(),
                    ),
                    quota_or_device_refused: false,
                }
            }
        };
        // A refused grant freed the storage; release any unretained fabric handle immediately.
        if self.store.storage(&storage).is_none() {
            if fabric.is_some() {
                let device_release = self.store.names.find_gpu(&gpu).map(|loc| (loc, bytes));
                self.storage_released(storage, device_release);
            }
            // If settlement hit `QuotaExceeded` or `DeviceExceeded` (for example because the
            // Transfer Server returned a larger observed size or concurrent reservations took
            // headroom while the RPC was in flight), flush the rolled-back headroom and re-enter
            // `ReclaimQueue` with the exact observed size when reclaimable epochs exist.
            if outcome.quota_or_device_refused
                && settlement_retries < MAX_SETTLEMENT_RETRIES
                && self.connections.clients.contains_key(&client)
                && let Some(loc) = self.store.names.find_gpu(&gpu)
            {
                self.reclaim.clear_freed_gpu(loc);
                self.on_gpu_space_freed(loc);
                let caller = self.proc_caller(client);
                if (segment.is_none() || self.segment_can_reclaim(loc, caller))
                    && let Some(Handling::Held) = self.try_enqueue_admission(
                        (client, request),
                        hlse_core::device_storage::WindowOwner::Proc(client),
                        caller,
                        loc,
                        (bytes, true),
                        super::reclaim::Waiter::Allocate {
                            location: loc,
                            gpu,
                            bytes,
                            segment,
                            settlement_retries: settlement_retries + 1,
                        },
                    )
                {
                    return;
                }
            } else if let Some(loc) = self.store.names.find_gpu(&gpu) {
                self.reclaim.note_freed_gpu(loc);
            }
        }
        if let Handling::Response(reply, attachments) = outcome.handling {
            self.respond(client, request, reply, &attachments);
        }
        self.connections.clear_held(client);
        self.serve_queue(client);
    }

    /// The Transfer Server finished an atomic batch allocation keyed by `first_storage`: either
    /// every storage with its descriptor and observed size, or `failure`. Any fabric handle whose
    /// storage is not retained by the server after ledger settlement is released immediately.
    pub(super) fn worker_allocated_batch(
        &mut self,
        first_storage: u64,
        storages: &[(u64, u64, Option<FabricHandle>)],
        failure: Option<&str>,
        descriptors: Vec<OwnedFd>,
    ) {
        if !matches!(
            self.transfers.in_flight.allocating.get(&first_storage),
            Some(Pending {
                alloc: PendingAlloc::Batch { .. },
                ..
            })
        ) {
            for &(storage, _, fabric) in storages {
                if fabric.is_some() {
                    self.storage_released(storage, None);
                }
            }
            return;
        }
        let Some(Pending {
            alloc: PendingAlloc::Batch { allocate, segments },
            client,
            request,
            gpu,
            settlement_retries,
        }) = self.transfers.in_flight.allocating.remove(&first_storage)
        else {
            return;
        };
        let expected = allocate.storages();
        let valid = failure.is_none()
            && storages.len() == expected.len()
            && descriptors.len() == expected.len()
            && storages
                .iter()
                .zip(expected.iter())
                .all(|(&(id, _, _), &(exp_id, _))| id == exp_id);
        let outcome = if valid {
            let observed: Vec<u64> = storages.iter().map(|&(_, bytes, _)| bytes).collect();
            let items: Vec<(Option<Segment>, Option<FabricHandle>, OwnedFd)> = storages
                .iter()
                .zip(descriptors)
                .zip(segments.iter().copied().chain(std::iter::repeat(None)))
                .map(|((&(_, _, fabric), fd), segment)| (segment, fabric, fd))
                .collect();
            self.grant_batch(
                client,
                allocate.done(observed),
                Location::Device { gpu },
                items,
            )
        } else {
            self.allocation_batch_failed(allocate);
            let reason = failure
                .unwrap_or("the device storage batch came with mismatched storages or descriptors");
            GrantOutcome {
                handling: Handling::Response(
                    Response::Error {
                        kind: ErrorKind::Resource,
                        message: format!("creating device storage batch: {reason}"),
                    },
                    Vec::new(),
                ),
                quota_or_device_refused: false,
            }
        };
        let gpu_loc = self.store.names.find_gpu(&gpu);
        for &(storage, bytes, fabric) in storages {
            if fabric.is_some() && self.store.storage(&storage).is_none() {
                self.storage_released(storage, gpu_loc.map(|loc| (loc, bytes)));
            }
        }
        if self.store.storage(&first_storage).is_none() {
            // If settlement hit `QuotaExceeded` or `DeviceExceeded`, flush the rolled-back batch
            // headroom and re-enter `ReclaimQueue` with the exact observed VMM sizes so older
            // non-exhausted epochs reclaim space before retrying.
            if outcome.quota_or_device_refused
                && settlement_retries < MAX_SETTLEMENT_RETRIES
                && self.connections.clients.contains_key(&client)
                && let Some(loc) = self.store.names.find_gpu(&gpu)
            {
                self.reclaim.clear_freed_gpu(loc);
                self.on_gpu_space_freed(loc);
                let observed: Vec<u64> = storages.iter().map(|&(_, bytes, _)| bytes).collect();
                if let Some(observed_total) = observed
                    .iter()
                    .try_fold(0_u64, |acc, &bytes| acc.checked_add(bytes))
                {
                    let caller = self.proc_caller(client);
                    let has_segments = segments.iter().any(Option::is_some);
                    if (!has_segments || self.segment_can_reclaim(loc, caller))
                        && let Some(Handling::Held) = self.try_enqueue_admission(
                            (client, request),
                            hlse_core::device_storage::WindowOwner::Proc(client),
                            caller,
                            loc,
                            (observed_total, true),
                            super::reclaim::Waiter::AllocateBatch {
                                location: loc,
                                gpu,
                                sizes: observed,
                                segments,
                                total_bytes: observed_total,
                                settlement_retries: settlement_retries + 1,
                            },
                        )
                    {
                        return;
                    }
                }
            } else if let Some(loc) = self.store.names.find_gpu(&gpu) {
                self.reclaim.note_freed_gpu(loc);
            }
        }
        if let Handling::Response(reply, attachments) = outcome.handling {
            self.respond(client, request, reply, &attachments);
        }
        self.connections.clear_held(client);
        self.serve_queue(client);
    }

    /// The Transfer Server ended: every worker allocation (single or batch) it owed fails, and the
    /// request that waits for it learns why.
    pub(super) fn fail_worker_allocations(&mut self) {
        let requests: Vec<u64> = self
            .transfers
            .in_flight
            .allocating
            .keys()
            .copied()
            .collect();
        for request in requests {
            match self
                .transfers
                .in_flight
                .allocating
                .get(&request)
                .map(|p| &p.alloc)
            {
                Some(PendingAlloc::Single { .. }) => self.worker_allocated(
                    request,
                    (0, None),
                    Some("the Transfer Server ended"),
                    None,
                ),
                Some(PendingAlloc::Batch { .. }) => self.worker_allocated_batch(
                    request,
                    &[],
                    Some("the Transfer Server ended"),
                    Vec::new(),
                ),
                None => {}
            }
        }
    }

    /// `put`: see [`::storage::protocol::Request::Put`].
    pub(super) fn put(
        &mut self,
        id: ClientId,
        storages: &[u64],
        tensors: &[TensorRecord],
    ) -> Result<Handling, (ErrorKind, String)> {
        let mut puts = Vec::with_capacity(tensors.len());
        for tensor in tensors {
            let Some(storage) = storages.get(tensor.storage as usize) else {
                return Err(invalid(&format!("{} names no storage", tensor.name)));
            };
            if tensor.shape.len() != tensor.strides.len() {
                return Err(invalid(&format!("{} has one stride per axis", tensor.name)));
            }
            // A copy or an exposure reaches the tensor's stated bytes alone, so its elements lie
            // within them; an element type the server does not know the width of is taken at
            // its stated length.
            if let Some(extent) = tensor_bytes(&tensor.dtype, &tensor.shape, &tensor.strides)
                && extent > tensor.bytes
            {
                return Err(invalid(&format!(
                    "{}'s elements take {extent} bytes, past its {} bytes",
                    tensor.name, tensor.bytes
                )));
            }
            puts.push(Put {
                key: tensor.key,
                access: access_of(tensor.access),
                storage: *storage,
                offset: tensor.offset,
                len: tensor.bytes,
                meta: Meta::of(tensor).encode(),
            });
        }
        // Every storage the request names goes to the ledger, a storage no tensor lies in among
        // them: the put frees it.
        match self.take(Input::Put {
            proc_id: id,
            tensors: puts,
            storages: storages.to_vec(),
        }) {
            Answer::Done(Done::Put) => Ok(Handling::Response(Response::Put, Vec::new())),
            Answer::Refused(reason) => Err(refused(reason, "putting tensors")),
            _ => Err(unanswered("putting tensors")),
        }
    }

    /// `promote`: see [`::storage::protocol::Request::Promote`].
    pub(super) fn promote(
        &mut self,
        id: ClientId,
        keys: &[Key],
    ) -> Result<Handling, (ErrorKind, String)> {
        match self.take(Input::Promote {
            proc_id: id,
            keys: keys.to_vec(),
        }) {
            Answer::Done(Done::Promoted) => Ok(Handling::Response(Response::Promoted, Vec::new())),
            Answer::Wait => Ok(Handling::Wait),
            Answer::Refused(reason) => Err(refused(reason, "promoting tensors held in standby")),
            _ => Err(unanswered("promoting tensors held in standby")),
        }
    }

    /// `release`: see [`::storage::protocol::Request::Release`].
    pub(super) fn release(
        &mut self,
        id: ClientId,
        keys: &[Key],
    ) -> Result<Handling, (ErrorKind, String)> {
        match self.take(Input::ReleaseWrite {
            proc_id: id,
            keys: keys.to_vec(),
        }) {
            Answer::Done(Done::Released) => Ok(Handling::Response(Response::Released, Vec::new())),
            Answer::Refused(reason) => Err(refused(reason, "giving up write access")),
            _ => Err(unanswered("giving up write access")),
        }
    }

    /// Whether worker `id` is a worker of its deployment's current head, of an epoch the
    /// deployment holds: only such a worker reaches its deployment's sessions and host regions.
    pub(super) fn current(&self, id: ClientId) -> bool {
        self.store.ledger().proc(id).is_some_and(|process| {
            process.claim > 0
                && self
                    .store
                    .ledger()
                    .deployment(process.identity.deployment)
                    .is_some_and(|entry| {
                        entry.claim == process.claim && entry.epochs.contains(&process.epoch)
                    })
        })
    }
}

/// A claim token as the ledger states it, for a worker's or a head's hello.
pub(super) fn stated(claim: Option<Claim>) -> Option<u128> {
    claim.map(token)
}

/// The refusal of `bytes` of new host storage that `host`'s room cannot hold
/// ([`HostStorage::room`]), with the bytes it lacks and the figures the room is made of.
fn host_refusal(bytes: u64, host: &HostStorage) -> (ErrorKind, String) {
    let room = host.room();
    (
        ErrorKind::Resource,
        format!(
            "{bytes} bytes of host storage exceed the {room} bytes the host can hold, {} bytes \
             short: {} bytes available and {} bytes the host regions no session names return as \
             they retire, less {} bytes retained storage has yet to allocate and the server's \
             reserve of {} bytes",
            bytes.saturating_sub(room),
            host.available,
            host.unnamed,
            host.unallocated,
            host.reserve
        ),
    )
}

/// The refusal of a request the ledger answered with nothing it could answer it with.
fn unanswered(what: &str) -> (ErrorKind, String) {
    (
        ErrorKind::Resource,
        format!("{what}: the server's ledger gave no answer"),
    )
}

pub(super) fn stale(pid: i32, scope: &Scope, epoch: u64) -> (ErrorKind, String) {
    (
        ErrorKind::Invalid,
        format!(
            "process {pid} of {scope} in epoch {epoch} belongs to a previous head of its \
             deployment or to an epoch its head does not hold"
        ),
    )
}

/// The bytes a tensor's elements take, from its first: one element past the farthest an index
/// of its shape reaches along its strides, at its element type's width; `None` for an element
/// type the server does not know the width of, or an extent that overflows. A tensor with an
/// axis of no element takes none.
fn tensor_bytes(dtype: &str, shape: &[u64], strides: &[u64]) -> Option<u64> {
    let width: u64 = match dtype {
        "bool" | "uint8" | "int8" | "float8_e4m3fn" | "float8_e5m2" | "float8_e4m3fnuz"
        | "float8_e5m2fnuz" | "float8_e8m0fnu" | "float4_e2m1fn_x2" => 1,
        "uint16" | "int16" | "float16" | "bfloat16" => 2,
        "uint32" | "int32" | "float32" => 4,
        "uint64" | "int64" | "float64" => 8,
        _ => return None,
    };
    if shape.len() != strides.len() {
        return None;
    }
    if shape.contains(&0) {
        return Some(0);
    }
    let farthest = shape
        .iter()
        .zip(strides)
        .try_fold(0_u64, |reach, (&size, &stride)| {
            (size - 1)
                .checked_mul(stride)
                .and_then(|along| reach.checked_add(along))
        })?;
    farthest.checked_add(1)?.checked_mul(width)
}

#[cfg(test)]
mod tests {
    use super::tensor_bytes;

    /// A tensor's bytes are its elements' extent along its strides: a byte tensor's length, a
    /// row-major matrix's elements, a column of one alone, and nothing for an unknown type.
    #[test]
    fn a_tensor_takes_the_bytes_its_strides_reach() {
        assert_eq!(tensor_bytes("uint8", &[4096], &[1]), Some(4096));
        assert_eq!(tensor_bytes("bfloat16", &[3, 4], &[4, 1]), Some(24));
        assert_eq!(tensor_bytes("float32", &[3], &[4]), Some(36));
        assert_eq!(tensor_bytes("float32", &[0, 4], &[4, 1]), Some(0));
        assert_eq!(tensor_bytes("complex32", &[1], &[1]), None);
        assert_eq!(tensor_bytes("uint8", &[u64::MAX, 2], &[2, 1]), None);
    }
}

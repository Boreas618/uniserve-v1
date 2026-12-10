//! The GPUs' quotas ([`Quota`]) as the server's ledger counts them: one per GPU for each
//! deployment that uses it, which the server states in its responses ([`Request::Usage`],
//! [`Request::Quota`], its listing). No headroom, unheld context prediction, or staging formula is
//! added; every byte counted is an exact allocation or a measured process/context reservation.
//!
//! A quota's usage has three parts:
//!
//! - The storages the deployment owns on the GPU, each once at the size its creator observed
//!   (the Transfer Server's device allocation): read-only storages as [`StorageTag::Weights`], one
//!   a worker allocated for a KV cache segment as [`StorageTag::CacheSegment`], any other as
//!   [`StorageTag::Exclusive`]. An entry names the scopes and epochs that retain its storages, so a
//!   segment a successor epoch maps read-only appears once, held by both epochs, and becomes the
//!   successor's alone when the predecessor is retired. An allocation not put yet is its
//!   worker's scope and epoch's.
//! - What the processes reserve themselves ([`Request::Quota`]), which the server cannot see: a
//!   worker's graph pool, process storage and staging under its scope and epoch, the largest of
//!   the processes of one scope and epoch (a rank and the relaunch or standby that replaces it)
//!   and of what a lost process of theirs left for its relaunch.
//! - The Transfer Server's staging, and its CUDA context while it holds the context on the GPU,
//!   against every quota of the GPU.
//!
//! The storage part is kept as the storages change ([`Tally`]), not counted per answer: a host
//! holds hundreds of thousands of tensors, and every worker, the Transfer Server and the daemon's
//! status sampler ask for quotas while the engines serve. The ledger notes each storage its
//! changes touch ([`DeviceStorage::take_changed`]), and the server recounts those alone after
//! each input, so an answer costs its entries and the processes' reservations. The same count
//! keeps who holds each KV cache segment's storage ([`SegmentIndex`]), which the buffer pools'
//! tables ask at every grant.
//!
//! The limit of a deployment's quota is `⌊total × fraction⌋` of the whole GPU, which its workers
//! state with their reservations; while two epochs that state different fractions hold storage
//! on the GPU, the smaller limit holds.
//!
//! [`Request::Quota`]: ::storage::protocol::Request::Quota
//! [`Request::Usage`]: ::storage::protocol::Request::Usage
//! [`DeviceStorage::take_changed`]: hlse_core::device_storage::DeviceStorage::take_changed

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::sync::{Arc, Mutex};

use ::storage::protocol::{ErrorKind, Quota, Reservation, Scope, Segment, StorageTag};
use hlse_core::device_storage::{
    DeploymentId, ItemId, LocationId, ProcId, Refusal, ScopeId, StorageHolder, StorageId,
    StorageState, TensorAccess, WindowOwner,
};

use super::Server;
use super::holders::SegmentIndex;
use super::ledger::refused;
use crate::ClientId;

/// One entry of a quota's storages: its tag, the scope that alone holds it (`None` when several
/// do), the epochs that hold it, and the segment of a cache segment. Ordered as a quota states
/// its entries.
type Entry = (StorageTag, Option<Scope>, Vec<u64>, Option<Segment>);

/// The storages of every quota, by entry, as the ledger's storages stand: what
/// [`Server::quotas`] states of them without visiting a storage or a tensor.
///
/// Each storage of the ledger is counted once, under the quota of its owner at its location and
/// the entry its tensors and its allocation's process give it ([`Server::place`]). The entries
/// sum the bytes of the storages counted under them; an entry no storage is counted under is
/// gone, as it is from a count of the ledger.
#[derive(Default)]
pub(super) struct Tally {
    /// Where each storage of the ledger is counted.
    counted: HashMap<StorageId, Place>,
    /// The entries of each quota by `(owner, location)`: their bytes and how many storages they
    /// count.
    quotas: BTreeMap<(DeploymentId, LocationId), BTreeMap<Entry, (u64, usize)>>,
    /// The storages counted under the scope and epoch of the process whose allocation (not put
    /// yet) they are, by process: they move to another entry when the ledger forgets the process
    /// ([`Server::count_changes`]), which changes no storage.
    held: BTreeMap<ProcId, BTreeSet<StorageId>>,
    /// Who holds each segment's storage, from the storages counted here whose backing names a
    /// segment: shared with the buffer pools' thread, which reads it while the main loop waits.
    pub(super) segments: Arc<Mutex<SegmentIndex>>,
    /// Reference count of ledger storages retained or held by `(deployment, scope, epoch)` at each
    /// location: O(1) derived index rebuilt by [`Self::from_ledger`], used to match an engine
    /// head's worker scopes to the GPUs they actually occupy without scanning all storages/tensors.
    scope_locations: BTreeMap<(DeploymentId, ScopeId, u64), BTreeMap<LocationId, usize>>,
    /// Reference count of ledger storages counted for `(deployment, epoch)` at each `LocationId`,
    /// maintained incrementally in O(1) per storage change so `Server::gpu_epoch_holders` never
    /// scans the full tensor/storage tables.
    gpu_epoch_storages: BTreeMap<LocationId, BTreeMap<(DeploymentId, u64), usize>>,
}

/// Where one storage is counted.
#[derive(PartialEq, Eq)]
pub(super) struct Place {
    quota: (DeploymentId, LocationId),
    entry: Entry,
    /// The size its creator observed.
    bytes: u64,
    /// The process whose allocation it is, while the ledger knows the process and the storage
    /// holds no tensor yet.
    holder: Option<ProcId>,
    /// The KV cache segment its backing was created for, whatever its entry's item.
    segment: Option<Segment>,
    /// Distinct `(scope, epoch)` pairs retaining or holding this storage.
    retainers: Vec<(ScopeId, u64)>,
}

impl Tally {
    /// Counts `storage` at `place`, where it was not counted.
    fn add(&mut self, storage: StorageId, place: Place) {
        let sum = self
            .quotas
            .entry(place.quota)
            .or_default()
            .entry(place.entry.clone())
            .or_default();
        // The ledger keeps the bytes of a quota's storages within u64 (`bytes[(d, g)]`), and an
        // entry's are part of them.
        sum.0 += place.bytes;
        sum.1 += 1;
        if let Some(holder) = place.holder {
            self.held.entry(holder).or_default().insert(storage);
        }
        if let Some(segment) = place.segment {
            ::service::lock(&self.segments).add(place.quota.0, segment, &place.entry.2);
        }
        for &(scope, epoch) in &place.retainers {
            *self
                .scope_locations
                .entry((place.quota.0, scope, epoch))
                .or_default()
                .entry(place.quota.1)
                .or_insert(0) += 1;
        }
        if !place.entry.2.is_empty() {
            let gpu_epochs = self.gpu_epoch_storages.entry(place.quota.1).or_default();
            for &epoch in &place.entry.2 {
                *gpu_epochs.entry((place.quota.0, epoch)).or_insert(0) += 1;
            }
        }
        self.counted.insert(storage, place);
    }

    /// Stops counting `storage`, wherever it was counted.
    fn remove(&mut self, storage: StorageId) {
        let Some(place) = self.counted.remove(&storage) else {
            return;
        };
        if let Some(entries) = self.quotas.get_mut(&place.quota) {
            if let Some(sum) = entries.get_mut(&place.entry) {
                sum.0 -= place.bytes;
                sum.1 -= 1;
                if sum.1 == 0 {
                    entries.remove(&place.entry);
                }
            }
            if entries.is_empty() {
                self.quotas.remove(&place.quota);
            }
        }
        if let Some(holder) = place.holder
            && let Some(storages) = self.held.get_mut(&holder)
        {
            storages.remove(&storage);
            if storages.is_empty() {
                self.held.remove(&holder);
            }
        }
        if let Some(segment) = place.segment {
            ::service::lock(&self.segments).remove(place.quota.0, segment, &place.entry.2);
        }
        for &(scope, epoch) in &place.retainers {
            let key = (place.quota.0, scope, epoch);
            if let Some(locs) = self.scope_locations.get_mut(&key) {
                if let Some(count) = locs.get_mut(&place.quota.1) {
                    *count -= 1;
                    if *count == 0 {
                        locs.remove(&place.quota.1);
                    }
                }
                if locs.is_empty() {
                    self.scope_locations.remove(&key);
                }
            }
        }
        if !place.entry.2.is_empty()
            && let Some(gpu_epochs) = self.gpu_epoch_storages.get_mut(&place.quota.1)
        {
            for &epoch in &place.entry.2 {
                let key = (place.quota.0, epoch);
                if let Some(count) = gpu_epochs.get_mut(&key) {
                    *count -= 1;
                    if *count == 0 {
                        gpu_epochs.remove(&key);
                    }
                }
            }
            if gpu_epochs.is_empty() {
                self.gpu_epoch_storages.remove(&place.quota.1);
            }
        }
    }

    /// Extends `out` with every `(deployment, epoch)` that currently retains or holds at least one
    /// ledger storage on `location`.
    pub(super) fn extend_gpu_storage_epochs(
        &self,
        location: LocationId,
        out: &mut BTreeSet<(DeploymentId, u64)>,
    ) {
        if let Some(epochs) = self.gpu_epoch_storages.get(&location) {
            out.extend(epochs.keys().copied());
        }
    }

    /// Extends `out` with every location where `(dep, scope, epoch)` currently retains or holds at
    /// least one ledger storage (`Weights`, `CacheSegment`, or `Exclusive`).
    pub(super) fn extend_scope_locations(
        &self,
        dep: DeploymentId,
        scope: ScopeId,
        epoch: u64,
        out: &mut BTreeSet<LocationId>,
    ) {
        if let Some(locs) = self.scope_locations.get(&(dep, scope, epoch)) {
            out.extend(locs.keys().copied());
        }
    }

    /// Whether `(dep, epoch)` currently retains at least one KV [`StorageTag::CacheSegment`] on
    /// `location`.
    pub(super) fn epoch_holds_cache_segments(
        &self,
        dep: DeploymentId,
        location: LocationId,
        epoch: u64,
    ) -> bool {
        self.quotas.get(&(dep, location)).is_some_and(|entries| {
            entries.keys().any(|(tag, _, epochs, _)| {
                *tag == StorageTag::CacheSegment && epochs.contains(&epoch)
            })
        })
    }

    /// Counts every storage of `ledger` afresh against `names` and `storages`.
    pub(super) fn from_ledger(
        ledger: &hlse_core::device_storage::DeviceStorage,
        names: &super::ledger::Names,
        storages: &HashMap<StorageId, super::ledger::Backing>,
    ) -> Self {
        let mut tally = Self::default();
        for (id, _) in ledger.list_storages() {
            if let Some(place) = place_in(ledger, names, storages, *id) {
                tally.add(*id, place);
            }
        }
        tally
    }
}

/// Where storage `id` of `ledger` is counted, as it stands: under the quota of its owner
/// at its location, as read-only weights, a cache segment, or other exclusive storage, held
/// by the scopes and epochs that retain its tensors, or by the process an allocation not put
/// yet is for. `None` for a storage the ledger does not hold.
fn place_in(
    ledger: &hlse_core::device_storage::DeviceStorage,
    names: &super::ledger::Names,
    storages: &HashMap<StorageId, super::ledger::Backing>,
    id: StorageId,
) -> Option<Place> {
    let storage = ledger.storage(id)?;
    let segment = storages.get(&id).and_then(|backing| backing.record.segment);
    let mut shared = false;
    // Most storages have 1-4 distinct `(scope, epoch)` retainers; collecting into a small sorted
    // `Vec` avoids three per-storage `BTreeSet` tree allocations on mass `Claim` retirement.
    let mut retainers: Vec<(ScopeId, u64)> = Vec::new();
    for (key, location) in ledger.storage_tensors(id) {
        if let Some(tensor) = ledger.tensor(*key, *location) {
            shared |= tensor.access == TensorAccess::Shared;
            for &(_, scope, epoch) in &tensor.retainers {
                retainers.push((scope, epoch));
            }
        }
    }
    let mut holder = None;
    if let StorageState::Allocating(StorageHolder::Proc(proc_id))
    | StorageState::Allocated(StorageHolder::Proc(proc_id)) = storage.state
        && let Some(process) = ledger.proc(proc_id)
    {
        retainers.push((process.identity.scope, process.epoch));
        holder = Some(proc_id);
    }
    if retainers.len() > 1 {
        retainers.sort_unstable();
        retainers.dedup();
    }
    let tag = match (shared, segment) {
        (true, _) => StorageTag::Weights,
        (false, Some(_)) => StorageTag::CacheSegment,
        (false, None) => StorageTag::Exclusive,
    };
    let mut only_scope: Option<ScopeId> = None;
    let mut multi_scope = false;
    let mut epochs: Vec<u64> = Vec::with_capacity(retainers.len());
    for &(scope_id, epoch) in &retainers {
        match only_scope {
            None => only_scope = Some(scope_id),
            Some(prev) if prev == scope_id => {}
            Some(_) => multi_scope = true,
        }
        epochs.push(epoch);
    }
    let scope = if multi_scope {
        None
    } else {
        only_scope.and_then(|only| names.scope(only).cloned())
    };
    if epochs.len() > 1 {
        epochs.sort_unstable();
        epochs.dedup();
    }
    Some(Place {
        quota: (storage.owner, storage.location),
        entry: (
            tag,
            scope,
            epochs,
            segment.filter(|_| tag == StorageTag::CacheSegment),
        ),
        bytes: storage.size,
        holder,
        segment,
        retainers,
    })
}

/// Fast O(1) zero-allocation check for whether a single-tensor storage's counted [`Place`] is
/// completely unchanged since the last tally update.
///
/// `DeviceStorage::do_retain` touches every retained tensor on every `Request::Retain`, marking
/// all 7,000–15,578 unchanged KV segments in `self.changed`. Verifying equality directly against
/// `prev` avoids `tally.remove` / `place_in` / `tally.add` (and per-storage `BTreeSet`
/// allocations and `SegmentIndex` mutex locks) when nothing about the storage changed.
fn place_unchanged(
    ledger: &hlse_core::device_storage::DeviceStorage,
    storages: &HashMap<StorageId, super::ledger::Backing>,
    id: StorageId,
    prev: &Place,
) -> bool {
    let Some(storage) = ledger.storage(id) else {
        return false;
    };
    if prev.quota != (storage.owner, storage.location) || prev.bytes != storage.size {
        return false;
    }
    let segment = storages.get(&id).and_then(|backing| backing.record.segment);
    if prev.segment != segment {
        return false;
    }
    let holder = match storage.state {
        StorageState::Allocating(StorageHolder::Proc(proc_id))
        | StorageState::Allocated(StorageHolder::Proc(proc_id))
            if ledger.proc(proc_id).is_some() =>
        {
            Some(proc_id)
        }
        _ => None,
    };
    if prev.holder != holder || holder.is_some() {
        return false;
    }
    let mut tensors = ledger.storage_tensors(id);
    let Some(&(key, location)) = tensors.next() else {
        return false;
    };
    if tensors.next().is_some() {
        return false;
    }
    let Some(tensor) = ledger.tensor(key, location) else {
        return false;
    };
    let tag = match (tensor.access == TensorAccess::Shared, segment) {
        (true, _) => StorageTag::Weights,
        (false, Some(_)) => StorageTag::CacheSegment,
        (false, None) => StorageTag::Exclusive,
    };
    if prev.entry.0 != tag {
        return false;
    }
    // `prev.retainers` is sorted and deduplicated; verify exact set equality against
    // `tensor.retainers` without allocating.
    if !tensor
        .retainers
        .iter()
        .all(|&(_, scope, epoch)| prev.retainers.binary_search(&(scope, epoch)).is_ok())
    {
        return false;
    }
    prev.retainers.iter().all(|&(scope, epoch)| {
        tensor
            .retainers
            .iter()
            .any(|&(_, ts, te)| ts == scope && te == epoch)
    })
}

impl Server {
    /// Where storage `id` of the ledger is counted ([`place_in`]).
    fn place(&self, id: StorageId) -> Option<Place> {
        place_in(
            &self.store.ledger,
            &self.store.names,
            &self.store.storages,
            id,
        )
    }

    /// Counts storage `id` where it stands now ([`Self::place`]), or no more once the ledger
    /// released it, skipping redundant remove/re-add churn when the storage's [`Place`] did not
    /// change.
    pub(super) fn count(&mut self, id: StorageId) {
        if let Some(prev) = self.store.tally.counted.get(&id)
            && place_unchanged(&self.store.ledger, &self.store.storages, id, prev)
        {
            return;
        }
        let next = self.place(id);
        if self.store.tally.counted.get(&id) == next.as_ref() {
            return;
        }
        self.store.tally.remove(id);
        if let Some(place) = next {
            self.store.tally.add(id, place);
        }
    }

    /// Recounts what the ledger's last inputs changed: each storage it noted
    /// ([`DeviceStorage::take_changed`]), once however many of its tensors changed, and the
    /// allocations of each process it forgot, which no longer count under that process's scope
    /// and epoch.
    ///
    /// [`DeviceStorage::take_changed`]: hlse_core::device_storage::DeviceStorage::take_changed
    pub(super) fn count_changes(&mut self) {
        let mut changed = self.store.ledger.take_changed();
        for (proc_id, storages) in &self.store.tally.held {
            if self.store.ledger.proc(*proc_id).is_none() {
                changed.extend(storages.iter().copied());
            }
        }
        if changed.is_empty() {
            return;
        }
        if changed.len() > 1 {
            changed.sort_unstable();
            changed.dedup();
        }
        for id in changed {
            self.count(id);
        }
    }

    /// Counts every storage of the ledger afresh and has the ledger note its changes from now
    /// on: at the server's start, and once an exec restored the ledger from its image.
    pub(super) fn count_all(&mut self) {
        self.store.tally =
            Tally::from_ledger(&self.store.ledger, &self.store.names, &self.store.storages);
        self.store.ledger.track_changes();
    }

    /// The quotas of `gpus` (every GPU when empty) of `deployment` (every deployment when
    /// `None`), as the ledger counts them: each storage once, at the size its creator observed,
    /// under its deployment, each process's reservation (the largest of its scope, epoch and
    /// item, and of what a lost process of theirs left), and the Transfer Server's against every
    /// quota of its GPU. A GPU only the Transfer Server uses has a quota of no deployment.
    pub(super) fn quotas_of(&self, gpus: &[[u8; 16]], deployment: Option<&str>) -> Vec<Quota> {
        self.quotas_for(None, gpus, deployment)
    }

    /// [`Self::quotas_of`] as the client `id` reads them.
    pub(super) fn quotas_for(
        &self,
        _id: Option<ClientId>,
        gpus: &[[u8; 16]],
        deployment: Option<&str>,
    ) -> Vec<Quota> {
        self.quotas(gpus, deployment)
    }

    /// The quotas [`Self::quotas_of`] states.
    fn quotas(&self, gpus: &[[u8; 16]], deployment: Option<&str>) -> Vec<Quota> {
        let selected_gpu = |location: LocationId| -> Option<[u8; 16]> {
            let gpu = self.store.names.gpu(location)?;
            (gpus.is_empty() || gpus.contains(&gpu)).then_some(gpu)
        };
        let selected_deployment = |id: DeploymentId| {
            deployment.is_none_or(|name| name == self.store.names.deployment(id))
        };
        let mut usage: BTreeMap<(Option<DeploymentId>, LocationId), BTreeMap<Entry, u64>> =
            BTreeMap::new();

        // Each storage once, under its owner, as the tally keeps them.
        let owner = deployment.map(|name| self.store.names.find_deployment(name));
        for (&(of, location), entries) in &self.store.tally.quotas {
            if owner.is_some_and(|owner| owner != Some(of)) || selected_gpu(location).is_none() {
                continue;
            }
            usage.insert(
                (Some(of), location),
                entries
                    .iter()
                    .map(|(entry, &(bytes, _))| (entry.clone(), bytes))
                    .collect(),
            );
        }

        // Each scope and epoch's reservation of an item, the largest of its processes' and of
        // what a lost process of theirs left.
        let mut workers: BTreeMap<(DeploymentId, LocationId, ScopeId, u64, ItemId), u64> =
            BTreeMap::new();
        let mut largest = |key, bytes: u64| {
            let counted = workers.entry(key).or_default();
            *counted = (*counted).max(bytes);
        };
        for (_, process) in self.store.ledger.list_procs() {
            let identity = process.identity;
            for ((location, item), bytes) in &process.reservations {
                largest(
                    (
                        identity.deployment,
                        *location,
                        identity.scope,
                        process.epoch,
                        *item,
                    ),
                    *bytes,
                );
            }
        }
        for ((of, scope, epoch), items) in self.store.ledger.list_lost() {
            for ((location, item), bytes) in items {
                largest((*of, *location, *scope, *epoch, *item), *bytes);
            }
        }
        for ((of, location, scope, epoch, item), bytes) in workers {
            if !selected_deployment(of) || selected_gpu(location).is_none() {
                continue;
            }
            let (Some(tag), Some(scope)) = (
                StorageTag::from_slot_id(item),
                self.store.names.scope(scope),
            ) else {
                continue;
            };
            *usage
                .entry((Some(of), location))
                .or_default()
                .entry((tag, Some(scope.clone()), vec![epoch], None))
                .or_default() += bytes;
        }

        // A deployment that stated a limit for a GPU has a quota there even before it holds
        // anything.
        for ((of, location, _), _) in self.store.ledger.list_limits() {
            if selected_deployment(*of) && selected_gpu(*location).is_some() {
                usage.entry((Some(*of), *location)).or_default();
            }
        }

        // The Transfer Server's items count against every quota of their GPU; a GPU no
        // deployment uses has a quota of its own for them, which only a listing of every
        // deployment states.
        let transfer = self.store.ledger.transfer_reservations();
        let transfer_gpus: BTreeSet<LocationId> = transfer
            .iter()
            .map(|((location, _), _)| *location)
            .filter(|location| selected_gpu(*location).is_some())
            .collect();
        for location in transfer_gpus {
            let mut holders: Vec<Option<DeploymentId>> = usage
                .keys()
                .filter(|(_, of)| *of == location)
                .map(|(holder, _)| *holder)
                .collect();
            if holders.is_empty() && deployment.is_none() {
                holders.push(None);
            }
            for holder in holders {
                let entries = usage.entry((holder, location)).or_default();
                for ((of, item), bytes) in transfer {
                    if *of == location
                        && let Some(tag) = StorageTag::from_slot_id(*item)
                    {
                        *entries.entry((tag, None, Vec::new(), None)).or_default() += *bytes;
                    }
                }
            }
        }

        // Add exact physical driver-measured overrun bytes (when a driver op succeeded past soft
        // quota limit or startup room and awaits reclaim) so the reported ledger matches NVML.
        for ov in self.reclaim.overruns() {
            if ov.bytes == 0 || selected_gpu(ov.gpu).is_none() {
                continue;
            }
            let Some(tag) = StorageTag::from_slot_id(ov.item) else {
                continue;
            };
            match ov.owner {
                WindowOwner::Proc(proc_id) => {
                    let Some(process) = self.store.ledger.proc(proc_id) else {
                        continue;
                    };
                    let identity = process.identity;
                    if !selected_deployment(identity.deployment) {
                        continue;
                    }
                    let Some(scope) = self.store.names.scope(identity.scope) else {
                        continue;
                    };
                    *usage
                        .entry((Some(identity.deployment), ov.gpu))
                        .or_default()
                        .entry((tag, Some(scope.clone()), vec![process.epoch], None))
                        .or_default() += ov.bytes;
                }
                WindowOwner::TransferServer => {
                    let mut holders: Vec<Option<DeploymentId>> = usage
                        .keys()
                        .filter(|(_, of)| *of == ov.gpu)
                        .map(|(holder, _)| *holder)
                        .collect();
                    if holders.is_empty() && deployment.is_none() {
                        holders.push(None);
                    }
                    for holder in holders {
                        *usage
                            .entry((holder, ov.gpu))
                            .or_default()
                            .entry((tag, None, Vec::new(), None))
                            .or_default() += ov.bytes;
                    }
                }
            }
        }

        usage
            .into_iter()
            .filter_map(|((holder, location), entries)| {
                let gpu = self.store.names.gpu(location)?;
                Some(Quota {
                    gpu,
                    deployment: holder.map(|id| self.store.names.deployment(id).to_owned()),
                    total: self.store.totals.get(&gpu).copied().unwrap_or(0),
                    limit: holder.and_then(|id| self.store.ledger.quota(id, location).limit),
                    reservations: entries
                        .into_iter()
                        .map(|((tag, scope, epochs, segment), bytes)| Reservation {
                            tag,
                            scope,
                            epochs,
                            segment,
                            bytes,
                        })
                        .collect(),
                    host_link_bytes_per_second: self.host_link(gpu),
                })
            })
            .collect()
    }

    /// The refusal of a request doing `what` that would take the quota of `deployment` on `gpu`
    /// past its limit, naming every reservation of the quota.
    pub(super) fn quota_refusal(
        &self,
        deployment: &str,
        location: LocationId,
        what: &str,
    ) -> (ErrorKind, String) {
        let Some(gpu) = self.store.names.gpu(location) else {
            return refused(Refusal::QuotaExceeded, what);
        };
        let quotas = self.quotas_of(&[gpu], Some(deployment));
        let described: Vec<String> = quotas.iter().map(Quota::describe).collect();
        let limit = quotas
            .iter()
            .find_map(|quota| quota.limit)
            .map_or_else(String::new, |limit| format!(" of {limit} bytes"));
        (
            ErrorKind::Quota,
            format!(
                "{what} would take the usage of GPU {} past its quota{limit}:\n{}",
                ::storage::protocol::gpu_name(&gpu),
                described.join("\n")
            ),
        )
    }

    /// The refusal of a request doing `what` that would take what the ledger counts on `location`
    /// past its calibrated room, naming the GPU's room, its counted usage and every quota on it.
    pub(super) fn device_refusal(&self, location: LocationId, what: &str) -> (ErrorKind, String) {
        let Some(gpu) = self.store.names.gpu(location) else {
            return refused(Refusal::DeviceExceeded, what);
        };
        let device = self.store.ledger.device(location);
        let room = device
            .room
            .map_or_else(String::new, |room| format!(" of {room} bytes"));
        let usage = device
            .usage()
            .map_or_else(|| "overflow".to_owned(), |usage| format!("{usage} bytes"));
        let quotas = self.quotas_of(&[gpu], None);
        let described: Vec<String> = quotas.iter().map(Quota::describe).collect();
        let details = if described.is_empty() {
            String::new()
        } else {
            format!(":\n{}", described.join("\n"))
        };
        (
            ErrorKind::Quota,
            format!(
                "{what} would take the usage of GPU {} ({usage} counted) past its calibrated \
                 room{room}{details}",
                ::storage::protocol::gpu_name(&gpu),
            ),
        )
    }
}

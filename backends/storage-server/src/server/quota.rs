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
    DeploymentId, DeviceStorage, ItemId, LocationId, OverrunEntry, ProcId, Refusal, ScopeId,
    StorageHolder, StorageId, StorageState, TensorAccess, WindowOwner,
};

use super::Server;
use super::holders::SegmentIndex;
use super::ledger::{Backing, Names, Store, refused};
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
    /// The bytes of the storages counted under each quota, the sum of its entries.
    charged: BTreeMap<(DeploymentId, LocationId), u64>,
    /// The bytes of each quota's storages that exactly one epoch retains or holds, by that
    /// epoch: what ends on the quota when the epoch gives the storage up. A storage several
    /// epochs retain is counted under none of them, since one of them leaving it frees nothing.
    exclusive: BTreeMap<(DeploymentId, LocationId, u64), u64>,
    /// The entries of each quota by `(owner, location)`: their bytes and how many storages they
    /// count.
    quotas: BTreeMap<(DeploymentId, LocationId), BTreeMap<Entry, (u64, usize)>>,
    /// The storages counted under the scope and epoch of the process whose allocation (not put
    /// yet) they are, by process: they move to another entry when the ledger forgets the process
    /// ([`Server::count_changes`]), which changes no storage.
    held: BTreeMap<ProcId, BTreeSet<StorageId>>,
    /// Who holds each segment's storage, from the storages counted here whose backing names a
    /// segment: shared with the buffer pools' thread, which reads it while the main loop waits.
    segments: Arc<Mutex<SegmentIndex>>,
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
    /// The process whose allocation or in-flight derivation it is, while the ledger knows the
    /// process.
    holder: Option<ProcId>,
    /// `(deployment, epoch)` of the process holding an in-flight `StorageHolder::Derive` storage,
    /// tracked separately from `retainers` so quota entries stay unchanged while
    /// `gpu_epoch_storages` matches `DeviceStorage::gpu_epoch_holders` exactly.
    derive_epoch: Option<(DeploymentId, u64)>,
    /// The KV cache segment its backing was created for, whatever its entry's item.
    segment: Option<Segment>,
    /// Distinct `(deployment, scope, epoch)` triples retaining or holding this storage.
    retainers: Vec<(DeploymentId, ScopeId, u64)>,
}

impl Place {
    /// The one epoch whose storage this is on its quota, if a single epoch retains or holds it.
    fn exclusive(&self) -> Option<(DeploymentId, LocationId, u64)> {
        let (owner, gpu) = self.quota;
        match self.entry.2.as_slice() {
            [epoch] => Some((owner, gpu, *epoch)),
            [] => self
                .derive_epoch
                .map(|(deployment, epoch)| (deployment, gpu, epoch)),
            _ => None,
        }
    }
}

impl Tally {
    /// The bytes of the storages counted under the quota of `deployment` on `gpu`.
    pub(super) fn storage_bytes(&self, deployment: DeploymentId, gpu: LocationId) -> u64 {
        self.charged.get(&(deployment, gpu)).copied().unwrap_or(0)
    }

    /// The bytes of the storages on `gpu` that `epoch` of `deployment` alone retains or holds.
    pub(super) fn exclusive_bytes(
        &self,
        deployment: DeploymentId,
        gpu: LocationId,
        epoch: u64,
    ) -> u64 {
        self.exclusive
            .get(&(deployment, gpu, epoch))
            .copied()
            .unwrap_or(0)
    }

    /// Counts `storage` at `place`, where it was not counted.
    fn add(&mut self, storage: StorageId, place: Place) {
        *self.charged.entry(place.quota).or_default() += place.bytes;
        if let Some(key) = place.exclusive() {
            *self.exclusive.entry(key).or_default() += place.bytes;
        }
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
        for &(dep, scope, epoch) in &place.retainers {
            *self
                .scope_locations
                .entry((dep, scope, epoch))
                .or_default()
                .entry(place.quota.1)
                .or_insert(0) += 1;
            *self
                .gpu_epoch_storages
                .entry(place.quota.1)
                .or_default()
                .entry((dep, epoch))
                .or_insert(0) += 1;
        }
        if let Some((dep, epoch)) = place.derive_epoch {
            *self
                .gpu_epoch_storages
                .entry(place.quota.1)
                .or_default()
                .entry((dep, epoch))
                .or_insert(0) += 1;
        }
        self.counted.insert(storage, place);
    }

    /// Stops counting `storage`, wherever it was counted.
    fn remove(&mut self, storage: StorageId) {
        let Some(place) = self.counted.remove(&storage) else {
            return;
        };
        if let Some(bytes) = self.charged.get_mut(&place.quota) {
            *bytes -= place.bytes;
            if *bytes == 0 {
                self.charged.remove(&place.quota);
            }
        }
        if let Some(key) = place.exclusive()
            && let Some(bytes) = self.exclusive.get_mut(&key)
        {
            *bytes -= place.bytes;
            if *bytes == 0 {
                self.exclusive.remove(&key);
            }
        }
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
        for &(dep, scope, epoch) in &place.retainers {
            let scope_key = (dep, scope, epoch);
            if let Some(locs) = self.scope_locations.get_mut(&scope_key) {
                if let Some(count) = locs.get_mut(&place.quota.1) {
                    *count -= 1;
                    if *count == 0 {
                        locs.remove(&place.quota.1);
                    }
                }
                if locs.is_empty() {
                    self.scope_locations.remove(&scope_key);
                }
            }
            if let Some(gpu_epochs) = self.gpu_epoch_storages.get_mut(&place.quota.1) {
                let epoch_key = (dep, epoch);
                if let Some(count) = gpu_epochs.get_mut(&epoch_key) {
                    *count -= 1;
                    if *count == 0 {
                        gpu_epochs.remove(&epoch_key);
                    }
                }
                if gpu_epochs.is_empty() {
                    self.gpu_epoch_storages.remove(&place.quota.1);
                }
            }
        }
        if let Some((dep, epoch)) = place.derive_epoch
            && let Some(gpu_epochs) = self.gpu_epoch_storages.get_mut(&place.quota.1)
        {
            let epoch_key = (dep, epoch);
            if let Some(count) = gpu_epochs.get_mut(&epoch_key) {
                *count -= 1;
                if *count == 0 {
                    gpu_epochs.remove(&epoch_key);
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

    /// Shared handle to the ledger-derived segment holder index.
    pub(super) fn segment_index(&self) -> Arc<Mutex<SegmentIndex>> {
        Arc::clone(&self.segments)
    }

    /// Counts storage `id` where it stands now ([`place_in`]), or no more once the ledger released
    /// it, skipping redundant remove/re-add churn when the storage's [`Place`] did not change.
    pub(super) fn recount(
        &mut self,
        ledger: &DeviceStorage,
        names: &Names,
        storages: &HashMap<StorageId, Backing>,
        id: StorageId,
    ) {
        if let Some(prev) = self.counted.get(&id)
            && place_unchanged(ledger, storages, id, prev)
        {
            return;
        }
        let next = place_in(ledger, names, storages, id);
        if self.counted.get(&id) == next.as_ref() {
            return;
        }
        self.remove(id);
        if let Some(place) = next {
            self.add(id, place);
        }
    }

    /// Synchronizes all storages touched since the last ledger transition plus any allocations
    /// held by processes the ledger has since forgotten.
    pub(super) fn sync_changes(
        &mut self,
        ledger: &mut DeviceStorage,
        names: &Names,
        storages: &HashMap<StorageId, Backing>,
    ) {
        let mut changed = ledger.take_changed();
        for (proc_id, held_storages) in &self.held {
            if ledger.proc(*proc_id).is_none() {
                changed.extend(held_storages.iter().copied());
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
            self.recount(ledger, names, storages, id);
        }
    }

    /// Counts every storage of `ledger` afresh against `names` and `storages`.
    pub(super) fn from_ledger(
        ledger: &DeviceStorage,
        names: &Names,
        storages: &HashMap<StorageId, Backing>,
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
    // Most storages have 1-4 distinct `(deployment, scope, epoch)` retainers; collecting into a
    // small sorted `Vec` avoids per-storage `BTreeSet` tree allocations on mass `Claim` retirement
    // while preserving the real retainer deployment for cross-deployment shared tensors.
    let mut retainers: Vec<(DeploymentId, ScopeId, u64)> = Vec::new();
    for (key, location) in ledger.storage_tensors(id) {
        if let Some(tensor) = ledger.tensor(*key, *location) {
            shared |= tensor.access == TensorAccess::Shared;
            for &(dep, scope, epoch) in &tensor.retainers {
                retainers.push((dep, scope, epoch));
            }
        }
    }
    let mut holder = None;
    let mut derive_epoch = None;
    match storage.state {
        StorageState::Allocating(StorageHolder::Proc(proc_id))
        | StorageState::Allocated(StorageHolder::Proc(proc_id)) => {
            if let Some(process) = ledger.proc(proc_id) {
                retainers.push((
                    process.identity.deployment,
                    process.identity.scope,
                    process.epoch,
                ));
                holder = Some(proc_id);
            }
        }
        StorageState::Allocating(StorageHolder::Derive(proc_id))
        | StorageState::Allocated(StorageHolder::Derive(proc_id)) => {
            if let Some(process) = ledger.proc(proc_id) {
                derive_epoch = Some((process.identity.deployment, process.epoch));
                holder = Some(proc_id);
            }
        }
        _ => {}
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
    for &(_, scope_id, epoch) in &retainers {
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
        derive_epoch,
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
        StorageState::Allocating(StorageHolder::Proc(proc_id) | StorageHolder::Derive(proc_id))
        | StorageState::Allocated(StorageHolder::Proc(proc_id) | StorageHolder::Derive(proc_id))
            if ledger.proc(proc_id).is_some() =>
        {
            Some(proc_id)
        }
        _ => None,
    };
    if prev.holder != holder || holder.is_some() || prev.derive_epoch.is_some() {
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
    // `prev.retainers` is sorted and deduplicated; verify exact `(dep, scope, epoch)` set equality
    // against `tensor.retainers` without allocating.
    if !tensor
        .retainers
        .iter()
        .all(|&(dep, scope, epoch)| prev.retainers.binary_search(&(dep, scope, epoch)).is_ok())
    {
        return false;
    }
    prev.retainers.iter().all(|&(dep, scope, epoch)| {
        tensor
            .retainers
            .iter()
            .any(|&(td, ts, te)| td == dep && ts == scope && te == epoch)
    })
}

impl Store {
    /// Derives the complete quota summary for `gpus` (all GPUs when empty) and `deployment` (all
    /// deployments when `None`) directly from the authoritative ledger, its synchronized storage
    /// tally, and the active driver-measured `overruns`.
    pub(super) fn quotas(
        &self,
        gpus: &[[u8; 16]],
        deployment: Option<&str>,
        overruns: &[OverrunEntry],
        host_link: impl Fn([u8; 16]) -> Option<u64>,
    ) -> Vec<Quota> {
        let selected_gpu = |location: LocationId| -> Option<[u8; 16]> {
            let gpu = self.names.gpu(location)?;
            (gpus.is_empty() || gpus.contains(&gpu)).then_some(gpu)
        };
        let selected_deployment =
            |id: DeploymentId| deployment.is_none_or(|name| name == self.names.deployment(id));
        let mut usage: BTreeMap<(Option<DeploymentId>, LocationId), BTreeMap<Entry, u64>> =
            BTreeMap::new();

        // Each storage once, under its owner, as the ledger-owned tally keeps them.
        let owner = deployment.map(|name| self.names.find_deployment(name));
        for (&(of, location), entries) in &self.tally().quotas {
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
        for (_, process) in self.ledger().list_procs() {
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
        for ((of, scope, epoch), items) in self.ledger().list_lost() {
            for ((location, item), bytes) in items {
                largest((*of, *location, *scope, *epoch, *item), *bytes);
            }
        }
        for ((of, location, scope, epoch, item), bytes) in workers {
            if !selected_deployment(of) || selected_gpu(location).is_none() {
                continue;
            }
            let (Some(tag), Some(scope)) =
                (StorageTag::from_slot_id(item), self.names.scope(scope))
            else {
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
        for ((of, location, _), _) in self.ledger().list_limits() {
            if selected_deployment(*of) && selected_gpu(*location).is_some() {
                usage.entry((Some(*of), *location)).or_default();
            }
        }

        // The Transfer Server's items count against every quota of their GPU; a GPU no
        // deployment uses has a quota of its own for them, which only a listing of every
        // deployment states.
        let transfer = self.ledger().transfer_reservations();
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
        for ov in overruns {
            if ov.bytes == 0 || selected_gpu(ov.gpu).is_none() {
                continue;
            }
            let Some(tag) = StorageTag::from_slot_id(ov.item) else {
                continue;
            };
            match ov.owner {
                WindowOwner::Proc(proc_id) => {
                    let Some(process) = self.ledger().proc(proc_id) else {
                        continue;
                    };
                    let identity = process.identity;
                    if !selected_deployment(identity.deployment) {
                        continue;
                    }
                    let Some(scope) = self.names.scope(identity.scope) else {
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
                let gpu = self.names.gpu(location)?;
                Some(Quota {
                    gpu,
                    deployment: holder.map(|id| self.names.deployment(id).to_owned()),
                    total: self.totals().get(&gpu).copied().unwrap_or(0),
                    limit: holder.and_then(|id| self.ledger().quota(id, location).limit),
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
                    host_link_bytes_per_second: host_link(gpu),
                })
            })
            .collect()
    }
}

impl Server {
    /// The quotas of `gpus` (every GPU when empty) of `deployment` (every deployment when
    /// `None`), derived directly by [`Store::quotas`].
    pub(super) fn quotas(&self, gpus: &[[u8; 16]], deployment: Option<&str>) -> Vec<Quota> {
        self.store
            .quotas(gpus, deployment, self.reclaim.overruns(), |gpu| {
                self.host_link(gpu)
            })
    }

    /// Forwarding alias retained for `server/reclaim.rs` (in-flight hotspot file).
    pub(super) fn quotas_for(
        &self,
        _id: Option<ClientId>,
        gpus: &[[u8; 16]],
        deployment: Option<&str>,
    ) -> Vec<Quota> {
        self.quotas(gpus, deployment)
    }

    /// The refusal of a request doing `what` that would take the quota of `deployment` on `gpu`
    /// past its limit, naming every reservation of the quota.
    pub(super) fn quota_refusal(
        &self,
        deployment: &str,
        location: LocationId,
        what: &str,
    ) -> (ErrorKind, String) {
        self.quota_refusal_with_limit(deployment, location, None, what)
    }

    /// Like [`Self::quota_refusal`], naming `effective_limit` when the request itself proposed a
    /// tighter deployment quota limit than currently recorded in the ledger.
    pub(super) fn quota_refusal_with_limit(
        &self,
        deployment: &str,
        location: LocationId,
        effective_limit: Option<u64>,
        what: &str,
    ) -> (ErrorKind, String) {
        let Some(gpu) = self.store.names.gpu(location) else {
            return refused(Refusal::QuotaExceeded, what);
        };
        let quotas = self.quotas(&[gpu], Some(deployment));
        let described: Vec<String> = quotas.iter().map(Quota::describe).collect();
        let limit = effective_limit
            .or_else(|| quotas.iter().find_map(|quota| quota.limit))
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
        let device = self.store.ledger().device(location);
        let room = device
            .room
            .map_or_else(String::new, |room| format!(" of {room} bytes"));
        let usage = device
            .usage()
            .map_or_else(|| "overflow".to_owned(), |usage| format!("{usage} bytes"));
        let quotas = self.quotas(&[gpu], None);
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

#[cfg(test)]
mod tests {
    use std::collections::{BTreeSet, HashMap};

    use hlse_core::device_storage::{
        DeviceStorage, GetMode, Input, LocationId, Output, ProcIdentity, Put, TensorAccess,
    };
    use hlse_core::{Key, Machine};

    use super::{Tally, place_in, place_unchanged};
    use crate::server::ledger::Names;

    fn sync_tally(ledger: &mut DeviceStorage, names: &Names, tally: &mut Tally) {
        let empty = HashMap::new();
        for id in ledger.take_changed() {
            if let Some(prev) = tally.counted.get(&id)
                && place_unchanged(ledger, &empty, id, prev)
            {
                continue;
            }
            tally.remove(id);
            if let Some(place) = place_in(ledger, names, &empty, id) {
                tally.add(id, place);
            }
        }
    }

    fn tally_gpu_holders(tally: &Tally, loc: LocationId) -> Vec<(u32, u64)> {
        let mut out = BTreeSet::new();
        tally.extend_gpu_storage_epochs(loc, &mut out);
        out.into_iter().collect()
    }

    #[test]
    fn tally_gpu_epoch_storages_tracks_real_retainer_deployments_and_derives() {
        let gpu: LocationId = 0;
        let mut ledger = DeviceStorage::new(vec![gpu]);
        ledger.track_changes();
        let names = Names::default();
        let mut tally = Tally::default();

        // Connect head + worker for deployment 1 (epoch 1) and deployment 2 (epoch 5).
        for (head, dep, scope, proc_id, epoch) in [(1, 1, 1, 10, 1), (2, 2, 2, 20, 5)] {
            ledger.take(Input::HeadConnect {
                head,
                deployment: dep,
            });
            ledger.take(Input::Claim {
                head,
                claimant: 0,
                scopes: vec![scope],
                epoch,
                retire: Vec::new(),
                secret: u128::from(head),
            });
            ledger.take(Input::LaunchProc {
                proc_id,
                identity: ProcIdentity {
                    deployment: dep,
                    scope,
                    generation: 1,
                },
                epoch,
                token: Some(u128::from(head)),
            });
            ledger.take(Input::ConnectProc { proc_id });
            while ledger.next().is_some() {}
        }

        // Deployment 1 (epoch 1) allocates and publishes a shared weight tensor `key1` on GPU 0.
        ledger.take(Input::Allocate {
            proc_id: 10,
            location: gpu,
            bytes: 256,
            tag: 1,
        });
        let alloc = loop {
            match ledger.next().expect("Allocate output") {
                Output::Allocate(alloc) => break alloc,
                _ => continue,
            }
        };
        let storage_id = alloc.storage();
        sync_tally(&mut ledger, &names, &mut tally);
        assert_eq!(
            tally_gpu_holders(&tally, gpu),
            ledger.gpu_epoch_holders(gpu)
        );
        assert_eq!(tally_gpu_holders(&tally, gpu), vec![(1, 1)]);

        ledger.take(alloc.done(256));
        while ledger.next().is_some() {}
        let key1 = Key([1u8; 32]);
        ledger.take(Input::Put {
            proc_id: 10,
            storages: vec![storage_id],
            tensors: vec![Put {
                key: key1,
                storage: storage_id,
                offset: 0,
                len: 256,
                access: TensorAccess::Shared,
                meta: Vec::new(),
            }],
        });
        while ledger.next().is_some() {}
        sync_tally(&mut ledger, &names, &mut tally);
        assert_eq!(tally_gpu_holders(&tally, gpu), vec![(1, 1)]);

        // Publish deployment 1 epoch 1 so deployment 1 epoch 2 can read-map `key1`.
        ledger.take(Input::Publish {
            head: 1,
            epochs: vec![1],
        });
        ledger.take(Input::Claim {
            head: 1,
            claimant: 0,
            scopes: vec![1],
            epoch: 2,
            retire: Vec::new(),
            secret: 1,
        });
        ledger.take(Input::LaunchProc {
            proc_id: 11,
            identity: ProcIdentity {
                deployment: 1,
                scope: 1,
                generation: 2,
            },
            epoch: 2,
            token: Some(1),
        });
        ledger.take(Input::ConnectProc { proc_id: 11 });
        while ledger.next().is_some() {}

        // Deployment 1 (epoch 2) maps `key1` read-only -> retainers become `[(1, 1, 1), (1, 1, 2)]`.
        ledger.take(Input::Get {
            proc_id: 11,
            keys: vec![key1],
            at: vec![gpu],
            mode: GetMode::Read,
        });
        while ledger.next().is_some() {}
        let empty = HashMap::new();
        assert!(
            !place_unchanged(&ledger, &empty, storage_id, &tally.counted[&storage_id]),
            "retainer addition must invalidate place_unchanged"
        );
        sync_tally(&mut ledger, &names, &mut tally);
        assert_eq!(ledger.gpu_epoch_holders(gpu), vec![(1, 1), (1, 2)]);
        assert_eq!(tally_gpu_holders(&tally, gpu), vec![(1, 1), (1, 2)]);
        let rebuilt = Tally::from_ledger(&ledger, &names, &empty);
        assert_eq!(tally_gpu_holders(&rebuilt, gpu), vec![(1, 1), (1, 2)]);

        // Deployment 1 (epoch 1) drops `key1` while epoch 2 keeps it; deployment 2 (epoch 5)
        // allocates and publishes its own tensor `key2` plus an in-flight `Input::Derive`
        // (`StorageHolder::Derive`), and deployment 1 (epoch 2) holds an un-put `Allocate`
        // (`StorageHolder::Proc`).
        ledger.take(Input::Retain {
            proc_id: 10,
            keys: Vec::new(),
            at: vec![gpu],
        });
        while ledger.next().is_some() {}
        sync_tally(&mut ledger, &names, &mut tally);
        assert_eq!(ledger.gpu_epoch_holders(gpu), vec![(1, 2)]);
        assert_eq!(tally_gpu_holders(&tally, gpu), vec![(1, 2)]);

        ledger.take(Input::Allocate {
            proc_id: 20,
            location: gpu,
            bytes: 256,
            tag: 2,
        });
        let alloc2 = loop {
            match ledger.next().expect("dep 2 Allocate output") {
                Output::Allocate(alloc) => break alloc,
                _ => continue,
            }
        };
        let storage2 = alloc2.storage();
        ledger.take(alloc2.done(256));
        while ledger.next().is_some() {}
        let key2 = Key([2u8; 32]);
        ledger.take(Input::Put {
            proc_id: 20,
            storages: vec![storage2],
            tensors: vec![Put {
                key: key2,
                storage: storage2,
                offset: 0,
                len: 256,
                access: TensorAccess::Shared,
                meta: Vec::new(),
            }],
        });
        while ledger.next().is_some() {}
        ledger.take(Input::Derive {
            proc_id: 20,
            key: Key([3u8; 32]),
            location: gpu,
            bytes: 128,
            len: 128,
            sources: vec![(key2, gpu)],
            meta: Vec::new(),
            tag: 3,
        });
        let derive_tok = loop {
            match ledger.next().expect("Derive output") {
                Output::Derive(tok) => break tok,
                _ => continue,
            }
        };
        let derive_storage = derive_tok.storage();
        ledger.take(Input::Allocate {
            proc_id: 11,
            location: gpu,
            bytes: 64,
            tag: 4,
        });
        while ledger.next().is_some() {}
        sync_tally(&mut ledger, &names, &mut tally);
        assert!(
            !place_unchanged(
                &ledger,
                &empty,
                derive_storage,
                &tally.counted[&derive_storage]
            ),
            "StorageHolder::Derive must never match place_unchanged fast path"
        );
        let expected_all = vec![(1, 2), (2, 5)];
        assert_eq!(ledger.gpu_epoch_holders(gpu), expected_all);
        assert_eq!(tally_gpu_holders(&tally, gpu), expected_all);
        let rebuilt_all = Tally::from_ledger(&ledger, &names, &empty);
        assert_eq!(tally_gpu_holders(&rebuilt_all, gpu), expected_all);

        // Drop deployment 2's retainer on `key2` while keeping its in-flight `Derive` storage:
        // `(2, 5)` must still be present via `derive_epoch`.
        ledger.take(Input::Retain {
            proc_id: 20,
            keys: Vec::new(),
            at: vec![gpu],
        });
        while ledger.next().is_some() {}
        sync_tally(&mut ledger, &names, &mut tally);
        assert_eq!(ledger.gpu_epoch_holders(gpu), vec![(1, 2), (2, 5)]);
        assert_eq!(tally_gpu_holders(&tally, gpu), vec![(1, 2), (2, 5)]);

        // Direct cross-deployment verification on `Place`/`Tally`/`place_unchanged`: a storage
        // owned by deployment 1 retained by `(dep 1, scope 1, epoch 1)` and
        // `(dep 2, scope 2, epoch 5)` must index `(2, 5)` under deployment 2 (never fabricating
        // `(1, 5)`), and `place_unchanged` must distinguish retainer deployment IDs even when
        // `(scope, epoch)` match.
        let mut cross_tally = Tally::default();
        let cross_place = super::Place {
            quota: (1, gpu),
            entry: (::storage::StorageTag::Weights, None, vec![1, 5], None),
            bytes: 512,
            holder: None,
            derive_epoch: None,
            segment: None,
            retainers: vec![(1, 1, 1), (2, 2, 5)],
        };
        cross_tally.add(999, cross_place);
        assert_eq!(tally_gpu_holders(&cross_tally, gpu), vec![(1, 1), (2, 5)]);
        let mut wrong_dep_place = place_in(&ledger, &names, &empty, storage_id).unwrap();
        wrong_dep_place.retainers = vec![(2, 1, 2)];
        assert!(
            !place_unchanged(&ledger, &empty, storage_id, &wrong_dep_place),
            "place_unchanged must reject mismatched retainer deployment IDs"
        );
        cross_tally.remove(999);
        assert!(tally_gpu_holders(&cross_tally, gpu).is_empty());
    }
}

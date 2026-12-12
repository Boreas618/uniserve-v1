//! Active GPU reclaim coordination state and event-driven bound-cancellation wakeups.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::{Arc, Condvar, Mutex};

use crossbeam_channel::{Receiver, Sender};
use service::lock;

/// Active reclaim pass claiming a set of KV regions so concurrent `Event::Reclaim` signals on
/// sibling GPUs sharing the same TP/TEP KV region coalesce into one reclaim pass while disjoint
/// GPU/region groups execute in parallel.
struct ActiveGroup {
    regions: Vec<u8>,
    /// Coalesced GPUs owned by this pass -> `start_lift_epoch` captured when each GPU joined.
    peers: BTreeMap<[u8; 16], u64>,
    /// All original demands were lifted before a new request joined this pass.
    /// The owner may already be unwinding and cannot serve the new request.
    interrupted: bool,
    /// Maximum reclaim byte demand across all GPUs coalesced into this group.
    demand_bytes: u64,
}

/// Outcome of attempting to claim a set of KV regions for a queued GPU reclaim pass.
pub(super) enum GroupClaim {
    /// This worker claimed all requested regions and owns the unified reclaim pass (`gid`) for
    /// `demand_bytes` (already incorporating any sibling GPUs eagerly swept from
    /// `pending_reclaim`).
    Owner { gid: u64, demand_bytes: u64 },
    /// Another active worker already owns at least one of the requested regions; this GPU's
    /// demand was merged into that group and will be reported when the owner finishes.
    Coalesced,
    /// This GPU's reclaim was lifted or cancelled before claiming regions.
    Cancelled,
}

/// Registered event-driven cancellation waiter woken immediately (by dropping its channel sender)
/// when its GPU or coalesced group is lifted or cancelled.
struct CancelWaiter {
    gpu: [u8; 16],
    start_lift_epoch: u64,
    active_group: Option<u64>,
    _signal: Sender<()>,
}

/// One temporary switch-time host region attached dynamically on demand when `host_tier = false`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct AttachedSwitchHost {
    pub(super) class: u8,
    pub(super) name: String,
    pub(super) region_number: u8,
    /// The region's active units on the head's host as the last reservation in it left them:
    /// the prefix every rank maps, whichever sessions' stores take its units.
    pub(super) active_units: u32,
    pub(super) limit_units: u32,
    pub(super) unit_bytes: u64,
}

/// Active Storage Server GPU-reclaim coordination state for one engine process.
pub(crate) struct ReclaimState {
    /// GPUs currently under an active Storage Server reclaim request.
    pub(super) active_gpus: BTreeSet<[u8; 16]>,
    /// Latest coalesced reclaim byte demand per GPU awaiting execution.
    pub(super) pending_reclaim: BTreeMap<[u8; 16], u64>,
    /// GPUs that already have a reclaim worker dispatched to drain `pending_reclaim`.
    dispatched_gpus: BTreeSet<[u8; 16]>,
    /// Active reclaim groups indexed by group ID.
    active_groups: BTreeMap<u64, ActiveGroup>,
    /// Region number -> owning active group ID, preventing competing `Message::Bound` calls on
    /// the same shared TP/TEP KV region across parallel reclaim workers.
    in_flight_regions: BTreeMap<u8, u64>,
    /// Monotonic active-group identifier generator.
    next_group: u64,
    /// Count + condvar of currently executing detached reclaim workers so `lift_reclaim` awaits
    /// cancelled workers' unwind before regrowing KV segments.
    workers: Arc<(Mutex<usize>, Condvar)>,
    /// Monotonic per-GPU generation incremented on every `Event::Reclaim` and `Event::LiftReclaim`
    /// so a stale `LiftReclaim` queued before a newer `Event::Reclaim` never triggers `grow`.
    gpu_gen: BTreeMap<[u8; 16], u64>,
    /// Monotonic per-GPU lift epoch incremented ONLY when a reclaim is lifted or cancelled
    /// (`clear_pending_with_regions` / `clear_all_pending`), never by a follow-up `Event::Reclaim`.
    lift_epoch: BTreeMap<[u8; 16], u64>,
    /// Event-driven cancellation waiters woken immediately when a GPU or group cancels.
    cancel_waiters: BTreeMap<u64, CancelWaiter>,
    next_waiter: u64,
    /// Serializes dynamic switch-time `AttachHost` / `DetachHost` RPCs without holding
    /// `ReclaimState`'s lock across Storage Server or scheduler calls.
    host_op: Arc<Mutex<()>>,
    /// Temporary switch-time host regions currently attached to this epoch's session.
    attached_hosts: Vec<AttachedSwitchHost>,
    /// The number of the close under way: the attached regions take no more stores, and a job
    /// waits for their blocks to leave before it detaches them (`host::close_switch_hosts`).
    /// `None` while the regions are open to stores or none is attached.
    closing: Option<u64>,
    /// The number the next close takes, which tells one close from a later one of the same
    /// regions after a switch reclaim opened them again.
    next_close: u64,
}

impl Default for ReclaimState {
    fn default() -> Self {
        Self {
            active_gpus: BTreeSet::new(),
            pending_reclaim: BTreeMap::new(),
            dispatched_gpus: BTreeSet::new(),
            active_groups: BTreeMap::new(),
            in_flight_regions: BTreeMap::new(),
            next_group: 1,
            workers: Arc::new((Mutex::new(0), Condvar::new())),
            gpu_gen: BTreeMap::new(),
            lift_epoch: BTreeMap::new(),
            cancel_waiters: BTreeMap::new(),
            next_waiter: 1,
            host_op: Arc::new(Mutex::new(())),
            attached_hosts: Vec::new(),
            closing: None,
            next_close: 0,
        }
    }
}

/// RAII guard tracking one live detached reclaim worker in `ReclaimState::workers`.
pub(super) struct ReclaimWorkerGuard {
    workers: Arc<(Mutex<usize>, Condvar)>,
}

impl Drop for ReclaimWorkerGuard {
    fn drop(&mut self) {
        let (count, idle) = &*self.workers;
        let mut active = lock(count);
        *active = active.saturating_sub(1);
        if *active == 0 {
            idle.notify_all();
        }
    }
}

impl ReclaimState {
    /// Registers one live reclaim worker thread and returns an RAII guard that decrements the
    /// count and wakes any waiting `lift_reclaim` when the worker exits.
    pub(super) fn enter_worker(&self) -> ReclaimWorkerGuard {
        let workers = Arc::clone(&self.workers);
        let (count, _) = &*workers;
        *lock(count) += 1;
        ReclaimWorkerGuard { workers }
    }

    /// Clones the worker-tracking handle so callers can wait for active reclaim workers to finish
    /// unwinding without holding `ReclaimState`'s lock.
    pub(super) fn worker_tracker(&self) -> Arc<(Mutex<usize>, Condvar)> {
        Arc::clone(&self.workers)
    }

    /// Clones the serialization mutex for dynamic switch-time host attach/detach operations.
    pub(super) fn host_op_lock(&self) -> Arc<Mutex<()>> {
        Arc::clone(&self.host_op)
    }

    /// Snapshot of currently attached temporary switch-time host regions.
    pub(super) fn attached_hosts(&self) -> Vec<AttachedSwitchHost> {
        self.attached_hosts.clone()
    }

    /// Records or updates a temporary switch-time host region entry.
    pub(super) fn upsert_attached_host(&mut self, entry: AttachedSwitchHost) {
        if let Some(existing) = self
            .attached_hosts
            .iter_mut()
            .find(|known| known.class == entry.class)
        {
            *existing = entry;
        } else {
            self.attached_hosts.push(entry);
        }
    }

    /// Takes all currently attached temporary switch-time host regions for clean teardown,
    /// which ends a close of them.
    pub(super) fn take_attached_hosts(&mut self) -> Vec<AttachedSwitchHost> {
        self.closing = None;
        std::mem::take(&mut self.attached_hosts)
    }

    /// Begins closing the attached host regions to stores and returns the close's number;
    /// `None` when nothing is attached or a close is already under way, whose job detaches them.
    pub(super) fn begin_close(&mut self) -> Option<u64> {
        if self.attached_hosts.is_empty() || self.closing.is_some() {
            return None;
        }
        let number = self.next_close;
        self.next_close += 1;
        self.closing = Some(number);
        Some(number)
    }

    /// Whether close `number` is still the one under way: no switch reclaim opened the regions
    /// again and nothing detached them since it began.
    pub(super) fn is_closing(&self, number: u64) -> bool {
        self.closing == Some(number)
    }

    /// Ends close `number` without a detach, when it is still the one under way.
    pub(super) fn end_close(&mut self, number: u64) {
        if self.closing == Some(number) {
            self.closing = None;
        }
    }

    /// Opens the attached host regions to stores again for a switch reclaim; returns the classes
    /// to open at the schedulers, none when no close was under way.
    pub(super) fn reopen_hosts(&mut self) -> Vec<u8> {
        if self.closing.take().is_none() {
            return Vec::new();
        }
        self.attached_hosts.iter().map(|host| host.class).collect()
    }

    /// Whether any temporary switch-time host regions are currently attached.
    pub(crate) fn has_attached_hosts(&self) -> bool {
        !self.attached_hosts.is_empty()
    }

    /// Records the latest Storage Server reclaim demand for `gpu`, returning `true` when the
    /// caller should dispatch a new reclaim worker for `gpu`.
    pub(crate) fn enqueue_reclaim(&mut self, gpu: [u8; 16], bytes: u64) -> bool {
        let generation = self.gpu_gen.entry(gpu).or_insert(0);
        *generation = generation.wrapping_add(1);
        self.active_gpus.insert(gpu);
        self.pending_reclaim.insert(gpu, bytes);
        self.dispatched_gpus.insert(gpu)
    }

    /// Cancels any queued-not-yet-started reclaim demand for `gpu`, clears `gpu` from
    /// `active_gpus` and `dispatched_gpus`, advances `lift_epoch[gpu]`, wakes cancelled waiters,
    /// and returns the monotonic lift generation.
    #[cfg(test)]
    pub(crate) fn clear_pending(&mut self, gpu: [u8; 16]) -> u64 {
        self.clear_pending_with_regions(gpu).0
    }

    /// Cancels any queued-not-yet-started reclaim demand for `gpu`, wakes event-driven bound
    /// waiters whose group/GPU became cancelled, and returns `(lift_gen, cancelled_regions,
    /// all_clear)`.
    pub(crate) fn clear_pending_with_regions(&mut self, gpu: [u8; 16]) -> (u64, Vec<u8>, bool) {
        let generation = {
            let entry = self.gpu_gen.entry(gpu).or_insert(0);
            *entry = entry.wrapping_add(1);
            *entry
        };
        let lift = self.lift_epoch.entry(gpu).or_insert(0);
        *lift = lift.wrapping_add(1);
        self.pending_reclaim.remove(&gpu);
        self.active_gpus.remove(&gpu);
        self.dispatched_gpus.remove(&gpu);
        let cancelled_regions = self.fully_cancelled_group_regions();
        let all_clear = self.active_gpus.is_empty();
        self.notify_cancelled_waiters();
        (generation, cancelled_regions, all_clear)
    }

    /// Collects all in-flight region numbers whose active group has zero remaining non-cancelled
    /// peer GPUs.
    fn fully_cancelled_group_regions(&self) -> Vec<u8> {
        let mut regions = Vec::new();
        for group in self.active_groups.values() {
            if group
                .peers
                .iter()
                .all(|(&peer_gpu, &peer_epoch)| self.is_reclaim_cancelled(peer_gpu, peer_epoch))
            {
                regions.extend(group.regions.iter().copied());
            }
        }
        regions
    }

    /// Cancels every active or queued reclaim across all GPUs, waking all waiting bounds
    /// immediately. Returns `true` if any GPU had an active or queued reclaim.
    pub(crate) fn clear_all_pending(&mut self) -> bool {
        let mut affected: BTreeSet<[u8; 16]> = self
            .active_gpus
            .iter()
            .copied()
            .chain(self.pending_reclaim.keys().copied())
            .chain(self.dispatched_gpus.iter().copied())
            .collect();
        for group in self.active_groups.values() {
            affected.extend(group.peers.keys().copied());
        }
        if affected.is_empty() {
            return false;
        }
        for gpu in affected {
            let generation = self.gpu_gen.entry(gpu).or_insert(0);
            *generation = generation.wrapping_add(1);
            let lift = self.lift_epoch.entry(gpu).or_insert(0);
            *lift = lift.wrapping_add(1);
        }
        self.pending_reclaim.clear();
        self.active_gpus.clear();
        self.dispatched_gpus.clear();
        self.notify_cancelled_waiters();
        true
    }

    /// Registers an event-driven cancellation receiver for `(gpu, start_lift_epoch, active_group)`,
    /// returning `None` if already cancelled.
    pub(super) fn register_cancel_waiter(
        &mut self,
        gpu: [u8; 16],
        start_lift_epoch: u64,
        active_group: Option<u64>,
    ) -> Option<(u64, Receiver<()>)> {
        let cancelled = match active_group {
            Some(gid) => self.is_group_cancelled(gid),
            None => self.is_reclaim_cancelled(gpu, start_lift_epoch),
        };
        if cancelled {
            return None;
        }
        let id = self.next_waiter;
        self.next_waiter = self.next_waiter.wrapping_add(1).max(1);
        let (tx, rx) = crossbeam_channel::bounded(0);
        self.cancel_waiters.insert(
            id,
            CancelWaiter {
                gpu,
                start_lift_epoch,
                active_group,
                _signal: tx,
            },
        );
        Some((id, rx))
    }

    /// Removes a previously registered cancellation waiter once its `select!` returns.
    pub(super) fn unregister_cancel_waiter(&mut self, waiter_id: u64) {
        self.cancel_waiters.remove(&waiter_id);
    }

    /// Drops the channel senders of every registered waiter whose GPU/group is now cancelled,
    /// waking their `crossbeam_channel::select!` immediately.
    fn notify_cancelled_waiters(&mut self) {
        let cancelled_ids: Vec<u64> = self
            .cancel_waiters
            .iter()
            .filter_map(|(&id, waiter)| {
                let cancelled = match waiter.active_group {
                    Some(gid) => self.is_group_cancelled(gid),
                    None => self.is_reclaim_cancelled(waiter.gpu, waiter.start_lift_epoch),
                };
                cancelled.then_some(id)
            })
            .collect();
        for id in cancelled_ids {
            self.cancel_waiters.remove(&id);
        }
    }

    /// Current monotonic lift epoch for `gpu` (`0` if never lifted).
    fn lift_epoch(&self, gpu: [u8; 16]) -> u64 {
        self.lift_epoch.get(&gpu).copied().unwrap_or(0)
    }

    /// Marks `gpu` active for a direct pass that no Storage Server demand queued (the epoch's own
    /// pass for its generation, `reclaim_own`, and `reclaim_gpu` in tests) and returns the
    /// starting `lift_epoch` used to detect concurrent lifts or rollbacks.
    pub(super) fn enter_direct_reclaim(&mut self, gpu: [u8; 16]) -> u64 {
        self.active_gpus.insert(gpu);
        self.lift_epoch(gpu)
    }

    /// Whether an in-flight reclaim for `gpu` that began at `start_lift_epoch` has been lifted or
    /// cancelled (including when lifted and followed by a brand-new reclaim).
    pub(super) fn is_reclaim_cancelled(&self, gpu: [u8; 16], start_lift_epoch: u64) -> bool {
        !self.active_gpus.contains(&gpu) || self.lift_epoch(gpu) != start_lift_epoch
    }

    /// Whether every coalesced GPU in active group `gid` has been lifted or cancelled.
    pub(super) fn is_group_cancelled(&self, gid: u64) -> bool {
        let Some(group) = self.active_groups.get(&gid) else {
            return true;
        };
        group.interrupted
            || group
                .peers
                .iter()
                .all(|(&peer_gpu, &peer_epoch)| self.is_reclaim_cancelled(peer_gpu, peer_epoch))
    }

    /// Current maximum reclaim byte demand across all GPUs coalesced into active group `gid`.
    #[cfg(test)]
    pub(super) fn group_demand_bytes(&self, gid: u64) -> u64 {
        self.active_groups
            .get(&gid)
            .map_or(0, |group| group.demand_bytes)
    }

    #[cfg(test)]
    pub(super) fn cancel_waiter_count(&self) -> usize {
        self.cancel_waiters.len()
    }

    /// Claims `regions` for a unified reclaim pass starting from `gpu`, or coalesces `gpu` into
    /// an already-active group owning any of `regions`.
    pub(super) fn claim_or_coalesce_group(
        &mut self,
        gpu: [u8; 16],
        bytes: u64,
        start_lift_epoch: u64,
        regions: &[u8],
        touched_gpus: &[[u8; 16]],
    ) -> GroupClaim {
        if self.is_reclaim_cancelled(gpu, start_lift_epoch) {
            return GroupClaim::Cancelled;
        }
        let owner = regions
            .iter()
            .find_map(|r| self.in_flight_regions.get(r).copied());
        if let Some((gid, interrupted)) = owner.map(|gid| (gid, self.is_group_cancelled(gid)))
            && let Some(group) = self.active_groups.get_mut(&gid)
        {
            // The lift may already have woken the old worker. Register the
            // outstanding report without reactivating its cancelled bound.
            group.interrupted = interrupted;
            group.peers.insert(gpu, start_lift_epoch);
            group.demand_bytes = group.demand_bytes.max(bytes);
            return GroupClaim::Coalesced;
        }
        let gid = self.next_group;
        self.next_group = self.next_group.wrapping_add(1).max(1);
        let mut claimed_regions = Vec::with_capacity(regions.len());
        for &r in regions {
            if !claimed_regions.contains(&r) {
                claimed_regions.push(r);
                self.in_flight_regions.insert(r, gid);
            }
        }
        let mut peers = BTreeMap::new();
        peers.insert(gpu, start_lift_epoch);
        let mut max_bytes = bytes;
        for &peer in touched_gpus {
            if peer == gpu {
                continue;
            }
            if let Some(peer_bytes) = self.pending_reclaim.remove(&peer) {
                self.dispatched_gpus.remove(&peer);
                if self.active_gpus.contains(&peer) {
                    peers.insert(peer, self.lift_epoch(peer));
                    max_bytes = max_bytes.max(peer_bytes);
                }
            }
        }
        self.active_groups.insert(
            gid,
            ActiveGroup {
                regions: claimed_regions,
                interrupted: false,
                peers,
                demand_bytes: max_bytes,
            },
        );
        GroupClaim::Owner {
            gid,
            demand_bytes: max_bytes,
        }
    }

    /// Releases active group `gid` and its region claims, returning every non-cancelled GPU that
    /// belonged to the group so the caller reports `Reclaimed` for all coalesced GPUs together.
    pub(super) fn finish_group(&mut self, gid: u64) -> Vec<[u8; 16]> {
        let Some(group) = self.active_groups.remove(&gid) else {
            return Vec::new();
        };
        for r in group.regions {
            if self.in_flight_regions.get(&r) == Some(&gid) {
                self.in_flight_regions.remove(&r);
            }
        }
        group
            .peers
            .into_iter()
            .filter(|&(peer_gpu, peer_epoch)| !self.is_reclaim_cancelled(peer_gpu, peer_epoch))
            .map(|(peer_gpu, _)| peer_gpu)
            .collect()
    }

    /// Clears `active_gpus` for a GPU that this engine does not serve.
    pub(super) fn clear_foreign_gpu(&mut self, gpu: [u8; 16], start_lift_epoch: u64) {
        if self.lift_epoch(gpu) == start_lift_epoch && !self.pending_reclaim.contains_key(&gpu) {
            self.active_gpus.remove(&gpu);
        }
    }

    /// Whether any GPU of this engine is currently under an active Storage Server reclaim window.
    pub(crate) fn has_active_reclaim(&self) -> bool {
        !self.active_gpus.is_empty()
    }

    /// Current monotonic signal generation for `gpu` (`0` if never signaled).
    fn current_gen(&self, gpu: [u8; 16]) -> u64 {
        self.gpu_gen.get(&gpu).copied().unwrap_or(0)
    }

    /// Whether `lift_gen` is still the latest signal for `gpu` (no newer `Event::Reclaim` or
    /// `Event::LiftReclaim` superseded it).
    pub(super) fn is_current_lift(&self, gpu: [u8; 16], lift_gen: u64) -> bool {
        self.current_gen(gpu) == lift_gen
    }

    /// Pops the queued reclaim demand and starting `lift_epoch` for `gpu` when its worker starts,
    /// returning `None` if `gpu` was already lifted/cancelled or swept into a sibling group before
    /// execution began.
    pub(super) fn take_queued(&mut self, gpu: [u8; 16]) -> Option<(u64, u64)> {
        self.dispatched_gpus.remove(&gpu);
        let bytes = self.pending_reclaim.remove(&gpu)?;
        if !self.active_gpus.contains(&gpu) {
            return None;
        }
        Some((bytes, self.lift_epoch(gpu)))
    }

    /// Snapshots each touched GPU's current signal generation before a multi-GPU segment release
    /// starts, so [`Self::credit_freed`] only credits demands that existed *before* the release.
    pub(super) fn snapshot_gens(&self, gpus: &[[u8; 16]]) -> BTreeMap<[u8; 16], u64> {
        gpus.iter()
            .map(|&gpu| (gpu, self.gpu_gen.get(&gpu).copied().unwrap_or(0)))
            .collect()
    }

    /// Credits `freed_bytes` released across shared multi-GPU segments against pre-release queued
    /// reclaim demands on peer GPUs whose signal generation has not advanced since
    /// `pre_release_gens`.
    pub(super) fn credit_freed(
        &mut self,
        pre_release_gens: &BTreeMap<[u8; 16], u64>,
        freed_bytes: u64,
    ) -> Vec<[u8; 16]> {
        let mut cleared = Vec::new();
        if freed_bytes == 0 {
            return cleared;
        }
        for (&gpu, &before_gen) in pre_release_gens {
            let current_gen = self.gpu_gen.get(&gpu).copied().unwrap_or(0);
            if current_gen != before_gen {
                continue;
            }
            if let Some(remaining) = self.pending_reclaim.get_mut(&gpu) {
                if *remaining <= freed_bytes {
                    self.pending_reclaim.remove(&gpu);
                    self.dispatched_gpus.remove(&gpu);
                    cleared.push(gpu);
                } else {
                    *remaining -= freed_bytes;
                }
            }
        }
        cleared
    }
}

/// Waits on `workers`'s condvar until all active detached reclaim workers have exited.
pub(super) fn wait_workers_idle(workers: &(Mutex<usize>, Condvar)) {
    let (count, idle) = workers;
    let guard = lock(count);
    drop(idle.wait_while(guard, |active| *active > 0));
}

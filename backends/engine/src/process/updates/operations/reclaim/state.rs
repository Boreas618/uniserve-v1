//! Active GPU reclaim pressure and temporary switch-time host region accounting.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::{Arc, Condvar, Mutex};
use std::time::Duration;

use service::lock;

/// One temporary switch-time host region attached via Interface v19 `AttachHost`.
#[derive(Clone, Debug)]
pub(super) struct TemporaryHost {
    pub(super) class: u8,
    pub(super) name: String,
    pub(super) region_number: u8,
    pub(super) limit_units: u32,
    pub(super) active_units: u32,
    /// Units this engine session itself added to the canonical host region (excluding units
    /// already allocated by sibling sessions such as other `DP4` replicas or an adopted
    /// predecessor), so local slack accounting never treats another session's occupied host
    /// slots as free capacity for this session.
    pub(super) owned_units: u32,
    pub(super) limit_bytes: u64,
}

/// Active reclaim pass claiming a set of KV regions so concurrent `Event::Reclaim` signals on
/// sibling GPUs sharing the same TP/TEP KV region coalesce into one Pass 1 / Pass 2 run while
/// disjoint GPU/region groups execute in parallel.
struct ActiveGroup {
    regions: Vec<u8>,
    /// Coalesced GPUs owned by this pass -> `start_lift_epoch` captured when each GPU joined.
    peers: BTreeMap<[u8; 16], u64>,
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

/// State of active switch-time reclaim and temporary host regions for one engine process.
pub(crate) struct SwitchHostState {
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
    /// Count + condvar of currently executing detached reclaim workers so `lift_reclaim` can
    /// briefly await cancelled workers' unwind before regrowing KV segments.
    workers: Arc<(Mutex<usize>, Condvar)>,
    /// Serializes temporary host attach/adopt/detach RPC sequences across parallel reclaim
    /// workers and `Lane::Serial` lift/detach without holding `SwitchHostState`'s lock across
    /// blocking I/O.
    host_op_lock: Arc<Mutex<()>>,
    /// Monotonic per-GPU generation incremented on every `Event::Reclaim` and `Event::LiftReclaim`
    /// so a stale `LiftReclaim` queued before a newer `Event::Reclaim` never triggers `grow` or
    /// detaches temporary host regions.
    gpu_gen: BTreeMap<[u8; 16], u64>,
    /// Monotonic per-GPU lift epoch incremented ONLY when a reclaim is lifted or cancelled
    /// (`clear_pending` / `clear_all_pending`), never by a follow-up `Event::Reclaim`. An active
    /// `reclaim_gpu` captures this epoch at start and aborts immediately between phases whenever
    /// `active_gpus` drops `gpu` or `lift_epoch[gpu]` advances (even if a brand-new reclaim starts
    /// right after the lift).
    lift_epoch: BTreeMap<[u8; 16], u64>,
    /// Temporary switch-time host regions attached because the deployment runs with
    /// `host_tier = false`.
    pub(super) attached: Vec<TemporaryHost>,
}

impl Default for SwitchHostState {
    fn default() -> Self {
        Self {
            active_gpus: BTreeSet::new(),
            pending_reclaim: BTreeMap::new(),
            dispatched_gpus: BTreeSet::new(),
            active_groups: BTreeMap::new(),
            in_flight_regions: BTreeMap::new(),
            next_group: 1,
            workers: Arc::new((Mutex::new(0), Condvar::new())),
            host_op_lock: Arc::new(Mutex::new(())),
            gpu_gen: BTreeMap::new(),
            lift_epoch: BTreeMap::new(),
            attached: Vec::new(),
        }
    }
}

/// RAII guard tracking one live detached reclaim worker in `SwitchHostState::workers`.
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

impl SwitchHostState {
    /// Clones the lock serializing temporary host attach/adopt/detach sequences across threads.
    pub(super) fn host_op_lock(&self) -> Arc<Mutex<()>> {
        Arc::clone(&self.host_op_lock)
    }

    /// Registers one live reclaim worker thread and returns an RAII guard that decrements the
    /// count and wakes any waiting `lift_reclaim` when the worker exits.
    pub(super) fn enter_worker(&self) -> ReclaimWorkerGuard {
        let workers = Arc::clone(&self.workers);
        let (count, _) = &*workers;
        *lock(count) += 1;
        ReclaimWorkerGuard { workers }
    }

    /// Clones the worker-tracking handle so callers can wait for active reclaim workers to finish
    /// unwinding without holding `SwitchHostState`'s lock.
    pub(super) fn worker_tracker(&self) -> Arc<(Mutex<usize>, Condvar)> {
        Arc::clone(&self.workers)
    }

    /// Records the latest Storage Server reclaim demand for `gpu`, returning `true` when the
    /// caller should dispatch a new reclaim worker for `gpu`.
    ///
    /// Replaces any queued demand with the server's latest authoritative remaining shortfall so a
    /// smaller post-release residual shortfall (`Event::Reclaim`) supersedes a stale larger
    /// pre-release demand instead of over-shrinking.
    pub(crate) fn enqueue_reclaim(&mut self, gpu: [u8; 16], bytes: u64) -> bool {
        let generation = self.gpu_gen.entry(gpu).or_insert(0);
        *generation = generation.wrapping_add(1);
        self.active_gpus.insert(gpu);
        self.pending_reclaim.insert(gpu, bytes);
        self.dispatched_gpus.insert(gpu)
    }

    /// Cancels any queued-not-yet-started reclaim demand for `gpu`, clears `gpu` from
    /// `active_gpus` and `dispatched_gpus`, advances `lift_epoch[gpu]` so any in-flight reclaim
    /// sees `gpu` lifted, and returns the monotonic lift generation.
    #[cfg(test)]
    pub(crate) fn clear_pending(&mut self, gpu: [u8; 16]) -> u64 {
        self.clear_pending_with_regions(gpu).0
    }

    /// Cancels any queued-not-yet-started reclaim demand for `gpu` and returns
    /// `(lift_gen, cancelled_regions, all_clear)`:
    /// - `lift_gen`: monotonic signal generation so `lift_reclaim` skips stale lifts superseded
    ///   by a newer `Event::Reclaim`;
    /// - `cancelled_regions`: region numbers of any active reclaim group whose *every* coalesced
    ///   GPU is now cancelled (so `on_lift_reclaim` cancels only those regions without disturbing
    ///   disjoint GPUs still reclaiming on sibling schedulers);
    /// - `all_clear`: `true` when zero GPUs remain in `active_gpus`.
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

    /// Cancels every active or queued reclaim across all GPUs (for example when `Command::Grow`
    /// arrives after a failed target epoch rolls back), advancing `gpu_gen` and `lift_epoch` for
    /// every affected GPU so in-flight `reclaim_gpu` runs abort before host attach, offload,
    /// wait, or segment release and never leave `active_gpus` stuck non-empty.
    ///
    /// Returns `true` if any GPU had an active or queued reclaim.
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
        true
    }

    /// Current monotonic lift epoch for `gpu` (`0` if never lifted).
    fn lift_epoch(&self, gpu: [u8; 16]) -> u64 {
        self.lift_epoch.get(&gpu).copied().unwrap_or(0)
    }

    /// Marks `gpu` active for a direct (non-queued) `reclaim_gpu` invocation in tests and returns
    /// the starting `lift_epoch` used to detect concurrent lifts or rollbacks.
    #[cfg(test)]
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
        group
            .peers
            .iter()
            .all(|(&peer_gpu, &peer_epoch)| self.is_reclaim_cancelled(peer_gpu, peer_epoch))
    }

    /// Current maximum reclaim byte demand across all GPUs coalesced into active group `gid`.
    pub(super) fn group_demand_bytes(&self, gid: u64) -> u64 {
        self.active_groups
            .get(&gid)
            .map_or(0, |group| group.demand_bytes)
    }

    /// Claims `regions` for a unified reclaim pass starting from `gpu`, or coalesces `gpu` into
    /// an already-active group owning any of `regions`.
    ///
    /// When claiming as owner, eagerly sweeps every sibling GPU in `touched_gpus` that already
    /// has a queued demand in `pending_reclaim`, taking `max(bytes)` so 4/8 TP/TEP GPUs execute
    /// one shared Pass 1 / Pass 2 instead of serializing 4x/8x redundant waits.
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
        if let Some(existing_gid) = regions
            .iter()
            .find_map(|r| self.in_flight_regions.get(r).copied())
            && let Some(group) = self.active_groups.get_mut(&existing_gid)
        {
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

    /// Clears `active_gpus` for a GPU that this engine does not serve so a foreign
    /// `Event::Reclaim` cannot keep `has_active_reclaim()` permanently true and block temporary
    /// host detachment.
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

    /// Whether any temporary switch-time host region is currently attached to this engine.
    pub(super) fn has_attached(&self) -> bool {
        !self.attached.is_empty()
    }

    /// Attached `(class, region_name)` pairs for probing live Storage Server active units.
    pub(super) fn attached_names(&self) -> Vec<(u8, String)> {
        self.attached
            .iter()
            .map(|entry| (entry.class, entry.name.clone()))
            .collect()
    }

    /// Per attached class: `(active_units, limit_units)` currently pinned in the temporary switch
    /// host regions.
    pub(super) fn attached_units(&self) -> BTreeMap<u8, (u32, u32)> {
        self.attached
            .iter()
            .map(|entry| (entry.class, (entry.active_units, entry.limit_units)))
            .collect()
    }

    /// Per attached class: units contributed by this session itself (excluding units already live
    /// on the Storage Server from sibling sessions or an adopted predecessor).
    pub(super) fn owned_units(&self) -> BTreeMap<u8, u32> {
        self.attached
            .iter()
            .map(|entry| (entry.class, entry.owned_units))
            .collect()
    }

    /// Per attached class: Storage Server region number assigned on initial attach/adopt.
    pub(super) fn attached_region_numbers(&self) -> BTreeMap<u8, u8> {
        self.attached
            .iter()
            .map(|entry| (entry.class, entry.region_number))
            .collect()
    }

    /// Combined sparse `limit` byte footprint of all currently attached temporary switch-time host
    /// regions.
    pub(super) fn attached_bytes(&self) -> u64 {
        self.attached
            .iter()
            .fold(0u64, |acc, entry| acc.saturating_add(entry.limit_bytes))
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
    /// starts, so [`Self::credit_freed`] only credits demands that existed *before* the release
    /// and never double-credits a residual `Event::Reclaim` emitted by the Storage Server after
    /// already accounting for that release.
    pub(super) fn snapshot_gens(&self, gpus: &[[u8; 16]]) -> BTreeMap<[u8; 16], u64> {
        gpus.iter()
            .map(|&gpu| (gpu, self.gpu_gen.get(&gpu).copied().unwrap_or(0)))
            .collect()
    }

    /// Credits `freed_bytes` released across shared multi-GPU segments against pre-release queued
    /// reclaim demands on peer GPUs whose signal generation has not advanced since
    /// `pre_release_gens`, returning every GPU whose queued demand was cleared so the caller still
    /// reports `Reclaimed(peer_gpu, false)` and never drops a residual server shortfall.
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
                // A newer `Event::Reclaim` arrived during or after `release_segments`; the
                // Storage Server already accounted for our release when computing it.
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

    /// Whether no GPU reclaim remains active and temporary host regions can be detached.
    pub(crate) fn ready_to_detach(&self) -> bool {
        self.active_gpus.is_empty() && !self.attached.is_empty()
    }
}

/// Waits up to `timeout` for all active detached reclaim workers tracked by `workers` to exit.
pub(super) fn wait_workers_idle(workers: &(Mutex<usize>, Condvar), timeout: Duration) {
    let (count, idle) = workers;
    let guard = lock(count);
    let _ = idle.wait_timeout_while(guard, timeout, |active| *active > 0);
}

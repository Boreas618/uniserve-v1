//! Verified engine-side GPU reclaim and switch-host coordination state machine
//! (`ReclaimControl`).
//!
//! Owns all protocol control state for Storage Server `Event::Reclaim` /
//! `Event::LiftReclaim` deduplication, cross-region coalescing groups, per-GPU
//! monotonic signal/lift generations, event-driven cancellation waiter tracking,
//! and temporary switch-time host region attach/close/reopen lifecycles inside a
//! single Verus-verified [`Machine`].
//!
//! All state fields and mutation helpers are private; callers mutate state
//! exclusively through [`Machine::take`], consume directives via
//! [`Machine::next`], and inspect state through pure read-only queries.

use vstd::prelude::*;

use crate::collections::{DenseMap, FifoQueue, TableKey};
use crate::machine::Machine;

verus! {

/// One temporary switch-time host region attached dynamically on demand when `host_tier = false`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AttachedHost {
    pub class: u8,
    pub name: String,
    pub region_number: u8,
    /// Active units on the head's host as the last reservation left them.
    pub active_units: u32,
    pub limit_units: u32,
    pub unit_bytes: u64,
}

/// Outcome of attempting to claim KV regions for a queued GPU reclaim pass.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GroupClaim {
    /// Claimed all requested regions and owns the unified reclaim pass (`gid`) for `demand_bytes`.
    Owner { gid: u64, demand_bytes: u64 },
    /// Merged into an already-active group owning at least one requested region.
    Coalesced,
    /// This GPU's reclaim was lifted or cancelled before claiming regions.
    Cancelled,
}

/// Metadata of one active coalesced reclaim group (`gid`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct GroupRecord {
    interrupted: bool,
    demand_bytes: u64,
}

/// Target watched by one registered event-driven cancellation waiter.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct WaiterTarget {
    gpu: [u8; 16],
    start_lift_epoch: u64,
    active_group: Option<u64>,
}

/// Every control input reaching [`ReclaimControl`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ReclaimInput {
    /// Records a Storage Server `Event::Reclaim { gpu, bytes }`.
    EnqueueReclaim { gpu: [u8; 16], bytes: u64 },
    /// Marks `gpu` active for a direct pass not queued by Storage Server (`reclaim_own`).
    EnterDirectReclaim { gpu: [u8; 16] },
    /// Pops queued reclaim demand for `gpu` when its worker starts.
    TakeQueued { gpu: [u8; 16] },
    /// Cancels queued/active reclaim for `gpu`, advances `gpu_gen` and `lift_epoch`, and wakes
    /// cancelled waiters.
    ClearPending { gpu: [u8; 16] },
    /// Cancels every active or queued reclaim across all GPUs and wakes all affected waiters.
    ClearAllPending,
    /// Claims `regions` for a unified reclaim pass or coalesces into an existing owner group.
    ClaimOrCoalesceGroup {
        gpu: [u8; 16],
        bytes: u64,
        start_lift_epoch: u64,
        regions: Vec<u8>,
        touched_gpus: Vec<[u8; 16]>,
    },
    /// Releases active group `gid` and its region/peer claims, returning non-cancelled peers.
    FinishGroup { gid: u64 },
    /// Clears `active_gpus` for a GPU this engine does not serve if no newer signal arrived.
    ClearForeignGpu { gpu: [u8; 16], start_lift_epoch: u64 },
    /// Credits `freed_bytes` released across shared segments against pre-release peer demands.
    CreditFreed {
        pre_release_gens: Vec<([u8; 16], u64)>,
        freed_bytes: u64,
    },
    /// Confirms an `Event::LiftReclaim` on `Lane::Serial`, removing `gpu` from `active_gpus` if
    /// `lift_gen` is still current and reporting whether all GPUs are now clear to regrow.
    ConfirmLift { gpu: [u8; 16], lift_gen: u64 },
    /// Registers an event-driven cancellation waiter if not already cancelled.
    RegisterCancelWaiter {
        gpu: [u8; 16],
        start_lift_epoch: u64,
        active_group: Option<u64>,
    },
    /// Unregisters a previously registered cancellation waiter.
    UnregisterCancelWaiter { waiter_id: u64 },
    /// Records or updates one attached temporary switch-time host region.
    UpsertAttachedHost(AttachedHost),
    /// Takes all attached switch-time host regions for teardown and clears any active close.
    TakeAttachedHosts,
    /// Begins closing attached host regions to new stores.
    BeginClose,
    /// Ends close `number` without detaching if it is still the active close.
    EndClose { number: u64 },
    /// Reopens attached host regions to stores for a new switch reclaim.
    ReopenHosts,
}

/// Every directive emitted by [`ReclaimControl`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ReclaimOutput {
    /// Transition completed with no extra payload.
    Ok,
    /// Result of `EnqueueReclaim`: whether the caller should dispatch a new reclaim worker.
    Enqueued { dispatch_worker: bool },
    /// Result of `EnterDirectReclaim`: starting `lift_epoch` for cancellation checks.
    DirectEntered { start_lift_epoch: u64 },
    /// Result of `TakeQueued`: `Some((bytes, start_lift_epoch))` if still active and queued.
    QueuedTaken(Option<(u64, u64)>),
    /// Result of `ClearPending`: monotonic `lift_gen`, regions whose group became fully
    /// cancelled, whether this lift cleared the last active legacy reclaim GPU (false when no
    /// legacy reclaim was active, so a lift never cancels an unrelated handover release bound),
    /// and waiter IDs to wake immediately.
    PendingCleared {
        lift_gen: u64,
        cancelled_regions: Vec<u8>,
        all_clear: bool,
        wake_waiters: Vec<u64>,
    },
    /// Result of `ClearAllPending`: whether any GPU was active/queued, and waiter IDs to wake.
    AllPendingCleared {
        had_any: bool,
        wake_waiters: Vec<u64>,
    },
    /// Result of `ClaimOrCoalesceGroup`.
    GroupClaimed(GroupClaim),
    /// Result of `FinishGroup`: non-cancelled peer GPUs to report and whether the group had been
    /// interrupted/cancelled.
    GroupFinished {
        reported_peers: Vec<[u8; 16]>,
        interrupted: bool,
    },
    /// Result of `CreditFreed`: peer GPUs whose queued demand was completely satisfied.
    FreedCredited(Vec<[u8; 16]>),
    /// Result of `ConfirmLift`: whether all GPUs are clear and ready to await idle workers and
    /// regrow.
    LiftChecked { should_grow: bool },
    /// Result of `RegisterCancelWaiter`: assigned waiter ID, or `None` if already cancelled.
    WaiterRegistered(Option<u64>),
    /// Result of `TakeAttachedHosts`.
    AttachedHostsTaken(Vec<AttachedHost>),
    /// Result of `BeginClose`: close generation number, or `None` if nothing attached or already
    /// closing.
    CloseBegun(Option<u64>),
    /// Result of `ReopenHosts`: classes to reopen at schedulers (empty if no close was active).
    HostsReopened(Vec<u8>),
}

/// Authoritative, Verus-verified engine-side GPU reclaim and switch-host state machine.
#[derive(Clone, Debug)]
pub struct ReclaimControl {
    active_gpus: DenseMap<[u8; 16], bool>,
    pending_reclaim: DenseMap<[u8; 16], u64>,
    dispatched_gpus: DenseMap<[u8; 16], bool>,
    groups: DenseMap<u64, GroupRecord>,
    in_flight_regions: DenseMap<u8, u64>,
    group_peers: DenseMap<(u64, [u8; 16]), u64>,
    next_group: u64,
    gpu_gen: DenseMap<[u8; 16], u64>,
    lift_epoch: DenseMap<[u8; 16], u64>,
    cancel_waiters: DenseMap<u64, WaiterTarget>,
    next_waiter: u64,
    attached_hosts: DenseMap<u8, AttachedHost>,
    closing: Option<u64>,
    next_close: u64,
    outputs: FifoQueue<ReclaimOutput>,
}

impl Default for ReclaimControl {
    fn default() -> Self {
        Self::new()
    }
}

impl ReclaimControl {
    pub closed spec fn spec_active_count(&self) -> nat {
        self.active_gpus.keys_spec().len()
    }

    pub closed spec fn spec_pending_count(&self) -> nat {
        self.pending_reclaim.keys_spec().len()
    }

    pub closed spec fn spec_attached_count(&self) -> nat {
        self.attached_hosts.keys_spec().len()
    }

    pub closed spec fn spec_closing(&self) -> Option<u64> {
        self.closing
    }

    pub closed spec fn spec_next_close(&self) -> u64 {
        self.next_close
    }

    pub closed spec fn spec_waiter_count(&self) -> nat {
        self.cancel_waiters.keys_spec().len()
    }

    pub closed spec fn spec_active_dom(&self) -> Set<[u8; 16]> {
        self.active_gpus.dom_spec()
    }

    pub closed spec fn spec_pending_map(&self) -> Map<[u8; 16], u64> {
        self.pending_reclaim.map_view()
    }

    pub closed spec fn spec_dispatched_dom(&self) -> Set<[u8; 16]> {
        self.dispatched_gpus.dom_spec()
    }

    pub closed spec fn spec_groups_dom(&self) -> Set<u64> {
        self.groups.dom_spec()
    }

    pub closed spec fn spec_in_flight_regions(&self) -> Map<u8, u64> {
        self.in_flight_regions.map_view()
    }

    pub closed spec fn spec_group_peers(&self) -> Map<(u64, [u8; 16]), u64> {
        self.group_peers.map_view()
    }

    pub closed spec fn spec_gpu_gen(&self, gpu: [u8; 16]) -> u64 {
        if self.gpu_gen.dom_spec().contains(gpu) {
            self.gpu_gen.map_view()[gpu]
        } else {
            0
        }
    }

    pub closed spec fn spec_lift_epoch(&self, gpu: [u8; 16]) -> u64 {
        if self.lift_epoch.dom_spec().contains(gpu) {
            self.lift_epoch.map_view()[gpu]
        } else {
            0
        }
    }

    pub closed spec fn spec_waiters_dom(&self) -> Set<u64> {
        self.cancel_waiters.dom_spec()
    }

    pub closed spec fn spec_attached_map(&self) -> Map<u8, AttachedHost> {
        self.attached_hosts.map_view()
    }

    pub closed spec fn spec_outputs(&self) -> Seq<ReclaimOutput> {
        self.outputs.view()
    }

    /// Creates an empty [`ReclaimControl`] with zero active reclaims and zero attached hosts.
    pub fn new() -> (res: Self)
        ensures
            res.inv(),
            res.spec_active_count() == 0,
            res.spec_pending_count() == 0,
            res.spec_attached_count() == 0,
            res.spec_closing().is_none(),
    {
        Self {
            active_gpus: DenseMap::new(),
            pending_reclaim: DenseMap::new(),
            dispatched_gpus: DenseMap::new(),
            groups: DenseMap::new(),
            in_flight_regions: DenseMap::new(),
            group_peers: DenseMap::new(),
            next_group: 1,
            gpu_gen: DenseMap::new(),
            lift_epoch: DenseMap::new(),
            cancel_waiters: DenseMap::new(),
            next_waiter: 1,
            attached_hosts: DenseMap::new(),
            closing: None,
            next_close: 0,
            outputs: FifoQueue::new(),
        }
    }

    // ------------------------------------------------------------------------
    // Read-only queries (public contract)
    // ------------------------------------------------------------------------

    /// Whether any GPU of this engine is currently under an active reclaim window.
    pub fn has_active_reclaim(&self) -> (res: bool)
        requires
            self.inv(),
        ensures
            res <==> self.spec_active_count() > 0,
    {
        !self.active_gpus.is_empty()
    }

    /// Whether any GPU has queued reclaim demand waiting for a worker.
    pub fn has_pending_reclaim(&self) -> (res: bool)
        requires
            self.inv(),
        ensures
            res <==> self.spec_pending_count() > 0,
    {
        !self.pending_reclaim.is_empty()
    }

    /// Whether any temporary switch-time host regions are currently attached.
    pub fn has_attached_hosts(&self) -> (res: bool)
        requires
            self.inv(),
        ensures
            res <==> self.spec_attached_count() > 0,
    {
        !self.attached_hosts.is_empty()
    }

    /// Snapshot of currently attached temporary switch-time host regions.
    pub fn attached_hosts(&self) -> (res: Vec<AttachedHost>)
        requires
            self.inv(),
        ensures
            res@.len() == self.spec_attached_count(),
    {
        let mut out: Vec<AttachedHost> = Vec::new();
        let len = self.attached_hosts.len();
        let mut i: usize = 0;
        while i < len
            invariant
                self.inv(),
                len == self.attached_hosts.keys_spec().len(),
                0 <= i <= len,
                out@.len() == i,
            decreases len - i,
        {
            out.push(self.attached_hosts.val_at(i).clone());
            i = i + 1;
        }
        out
    }

    /// Whether close `number` is still the active close under way.
    pub fn is_closing(&self, number: u64) -> (res: bool)
        ensures
            res == (self.spec_closing() == Some(number)),
    {
        match self.closing {
            Some(cur) => cur == number,
            None => false,
        }
    }

    /// Whether `lift_gen` is still the latest signal generation for `gpu`.
    pub fn is_current_lift(&self, gpu: [u8; 16], lift_gen: u64) -> (res: bool)
        requires
            self.inv(),
    {
        self.current_gen(gpu) == lift_gen
    }

    /// Whether an in-flight reclaim for `gpu` starting at `start_lift_epoch` has been cancelled.
    pub fn is_reclaim_cancelled(&self, gpu: [u8; 16], start_lift_epoch: u64) -> (res: bool)
        requires
            self.inv(),
        ensures
            res <==> (!self.spec_active_dom().contains(gpu)
                || self.spec_lift_epoch(gpu) != start_lift_epoch),
    {
        !self.active_gpus.contains_key(&gpu) || self.lift_epoch_of(gpu) != start_lift_epoch
    }

    /// Whether active group `gid` is missing, interrupted, or has zero remaining non-cancelled
    /// peer GPUs.
    pub fn is_group_cancelled(&self, gid: u64) -> (res: bool)
        requires
            self.inv(),
    {
        let Some(&record) = self.groups.get(&gid) else {
            return true;
        };
        if record.interrupted {
            return true;
        }
        self.all_group_peers_cancelled(gid)
    }

    /// Snapshots each GPU's current signal generation before a multi-GPU segment release.
    pub fn snapshot_gens(&self, gpus: &[[u8; 16]]) -> (res: Vec<([u8; 16], u64)>)
        requires
            self.inv(),
    {
        let mut out: Vec<([u8; 16], u64)> = Vec::new();
        let mut i: usize = 0;
        while i < gpus.len()
            invariant
                self.inv(),
                0 <= i <= gpus@.len(),
            decreases gpus@.len() - i,
        {
            let gpu = gpus[i];
            out.push((gpu, self.current_gen(gpu)));
            i = i + 1;
        }
        out
    }

    /// Current maximum reclaim byte demand across all GPUs coalesced into active group `gid`.
    pub fn group_demand_bytes(&self, gid: u64) -> (res: u64)
        requires
            self.inv(),
    {
        match self.groups.get(&gid) {
            Some(record) => record.demand_bytes,
            None => 0,
        }
    }

    /// Number of currently registered event-driven cancellation waiters.
    pub fn cancel_waiter_count(&self) -> (res: usize)
        requires
            self.inv(),
        ensures
            res as nat == self.spec_waiter_count(),
    {
        self.cancel_waiters.len()
    }

    // ------------------------------------------------------------------------
    // Private helpers (only callable inside `ReclaimControl`)
    // ------------------------------------------------------------------------

    fn current_gen(&self, gpu: [u8; 16]) -> (res: u64)
        requires
            self.inv(),
        ensures
            res == self.spec_gpu_gen(gpu),
    {
        match self.gpu_gen.get(&gpu) {
            Some(&v) => v,
            None => 0,
        }
    }

    fn lift_epoch_of(&self, gpu: [u8; 16]) -> (res: u64)
        requires
            self.inv(),
        ensures
            res == self.spec_lift_epoch(gpu),
    {
        match self.lift_epoch.get(&gpu) {
            Some(&v) => v,
            None => 0,
        }
    }

    fn bump_gpu_gen(&mut self, gpu: [u8; 16]) -> (res: u64)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            res == old(self).spec_gpu_gen(gpu).wrapping_add(1),
            final(self).spec_gpu_gen(gpu) == res,
            forall|g: [u8; 16]| g != gpu ==> final(self).spec_gpu_gen(g) == old(self).spec_gpu_gen(g),
            final(self).active_gpus.map_view() == old(self).active_gpus.map_view(),
            final(self).active_gpus.keys_spec() == old(self).active_gpus.keys_spec(),
            final(self).pending_reclaim.map_view() == old(self).pending_reclaim.map_view(),
            final(self).pending_reclaim.keys_spec() == old(self).pending_reclaim.keys_spec(),
            final(self).dispatched_gpus.map_view() == old(self).dispatched_gpus.map_view(),
            final(self).groups.map_view() == old(self).groups.map_view(),
            final(self).in_flight_regions.map_view() == old(self).in_flight_regions.map_view(),
            final(self).group_peers.map_view() == old(self).group_peers.map_view(),
            final(self).lift_epoch.map_view() == old(self).lift_epoch.map_view(),
            final(self).cancel_waiters.map_view() == old(self).cancel_waiters.map_view(),
            final(self).attached_hosts.map_view() == old(self).attached_hosts.map_view(),
            final(self).attached_hosts.keys_spec() == old(self).attached_hosts.keys_spec(),
            final(self).closing == old(self).closing,
            final(self).next_close == old(self).next_close,
            final(self).outputs.view() == old(self).outputs.view(),
    {
        let next = self.current_gen(gpu).wrapping_add(1);
        let _ = self.gpu_gen.insert(gpu, next);
        next
    }

    fn bump_lift_epoch(&mut self, gpu: [u8; 16]) -> (res: u64)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            res == old(self).spec_lift_epoch(gpu).wrapping_add(1),
            final(self).spec_lift_epoch(gpu) == res,
            forall|g: [u8; 16]|
                g != gpu ==> final(self).spec_lift_epoch(g) == old(self).spec_lift_epoch(g),
            final(self).active_gpus.map_view() == old(self).active_gpus.map_view(),
            final(self).active_gpus.keys_spec() == old(self).active_gpus.keys_spec(),
            final(self).pending_reclaim.map_view() == old(self).pending_reclaim.map_view(),
            final(self).pending_reclaim.keys_spec() == old(self).pending_reclaim.keys_spec(),
            final(self).dispatched_gpus.map_view() == old(self).dispatched_gpus.map_view(),
            final(self).groups.map_view() == old(self).groups.map_view(),
            final(self).in_flight_regions.map_view() == old(self).in_flight_regions.map_view(),
            final(self).group_peers.map_view() == old(self).group_peers.map_view(),
            final(self).gpu_gen.map_view() == old(self).gpu_gen.map_view(),
            final(self).cancel_waiters.map_view() == old(self).cancel_waiters.map_view(),
            final(self).attached_hosts.map_view() == old(self).attached_hosts.map_view(),
            final(self).attached_hosts.keys_spec() == old(self).attached_hosts.keys_spec(),
            final(self).closing == old(self).closing,
            final(self).next_close == old(self).next_close,
            final(self).outputs.view() == old(self).outputs.view(),
    {
        let next = self.lift_epoch_of(gpu).wrapping_add(1);
        let _ = self.lift_epoch.insert(gpu, next);
        next
    }

    fn all_group_peers_cancelled(&self, gid: u64) -> (res: bool)
        requires
            self.inv(),
    {
        let len = self.group_peers.len();
        let mut i: usize = 0;
        while i < len
            invariant
                self.inv(),
                len == self.group_peers.keys_spec().len(),
                0 <= i <= len,
            decreases len - i,
        {
            let &(peer_gid, peer_gpu) = self.group_peers.key_at(i);
            if peer_gid == gid {
                let peer_epoch = *self.group_peers.val_at(i);
                if !self.is_reclaim_cancelled(peer_gpu, peer_epoch) {
                    return false;
                }
            }
            i = i + 1;
        }
        true
    }

    fn fully_cancelled_group_regions(&self) -> (res: Vec<u8>)
        requires
            self.inv(),
    {
        let mut regions: Vec<u8> = Vec::new();
        let len = self.in_flight_regions.len();
        let mut i: usize = 0;
        while i < len
            invariant
                self.inv(),
                len == self.in_flight_regions.keys_spec().len(),
                0 <= i <= len,
            decreases len - i,
        {
            let region = *self.in_flight_regions.key_at(i);
            let gid = *self.in_flight_regions.val_at(i);
            if self.all_group_peers_cancelled(gid) {
                regions.push(region);
            }
            i = i + 1;
        }
        regions
    }

    fn collect_and_remove_cancelled_waiters(&mut self) -> (res: Vec<u64>)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self).active_gpus.map_view() == old(self).active_gpus.map_view(),
            final(self).active_gpus.keys_spec() == old(self).active_gpus.keys_spec(),
            final(self).pending_reclaim.map_view() == old(self).pending_reclaim.map_view(),
            final(self).pending_reclaim.keys_spec() == old(self).pending_reclaim.keys_spec(),
            final(self).dispatched_gpus.map_view() == old(self).dispatched_gpus.map_view(),
            final(self).groups.map_view() == old(self).groups.map_view(),
            final(self).in_flight_regions.map_view() == old(self).in_flight_regions.map_view(),
            final(self).group_peers.map_view() == old(self).group_peers.map_view(),
            final(self).gpu_gen.map_view() == old(self).gpu_gen.map_view(),
            final(self).lift_epoch.map_view() == old(self).lift_epoch.map_view(),
            final(self).attached_hosts.map_view() == old(self).attached_hosts.map_view(),
            final(self).attached_hosts.keys_spec() == old(self).attached_hosts.keys_spec(),
            final(self).closing == old(self).closing,
            final(self).next_close == old(self).next_close,
            final(self).outputs.view() == old(self).outputs.view(),
    {
        let mut cancelled_ids: Vec<u64> = Vec::new();
        let len = self.cancel_waiters.len();
        let mut i: usize = 0;
        while i < len
            invariant
                self.inv(),
                len == self.cancel_waiters.keys_spec().len(),
                0 <= i <= len,
            decreases len - i,
        {
            let id = *self.cancel_waiters.key_at(i);
            let waiter = *self.cancel_waiters.val_at(i);
            let cancelled = match waiter.active_group {
                Some(gid) => self.is_group_cancelled(gid),
                None => self.is_reclaim_cancelled(waiter.gpu, waiter.start_lift_epoch),
            };
            if cancelled {
                cancelled_ids.push(id);
            }
            i = i + 1;
        }
        let mut j: usize = 0;
        while j < cancelled_ids.len()
            invariant
                self.inv(),
                0 <= j <= cancelled_ids@.len(),
                self.active_gpus.map_view() == old(self).active_gpus.map_view(),
                self.active_gpus.keys_spec() == old(self).active_gpus.keys_spec(),
                self.pending_reclaim.map_view() == old(self).pending_reclaim.map_view(),
                self.pending_reclaim.keys_spec() == old(self).pending_reclaim.keys_spec(),
                self.dispatched_gpus.map_view() == old(self).dispatched_gpus.map_view(),
                self.groups.map_view() == old(self).groups.map_view(),
                self.in_flight_regions.map_view() == old(self).in_flight_regions.map_view(),
                self.group_peers.map_view() == old(self).group_peers.map_view(),
                self.gpu_gen.map_view() == old(self).gpu_gen.map_view(),
                self.lift_epoch.map_view() == old(self).lift_epoch.map_view(),
                self.attached_hosts.map_view() == old(self).attached_hosts.map_view(),
                self.attached_hosts.keys_spec() == old(self).attached_hosts.keys_spec(),
                self.closing == old(self).closing,
                self.next_close == old(self).next_close,
                self.outputs.view() == old(self).outputs.view(),
            decreases cancelled_ids@.len() - j,
        {
            let id = cancelled_ids[j];
            let _ = self.cancel_waiters.remove(&id);
            j = j + 1;
        }
        cancelled_ids
    }

    fn emit(&mut self, output: ReclaimOutput)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self).active_gpus.map_view() == old(self).active_gpus.map_view(),
            final(self).active_gpus.keys_spec() == old(self).active_gpus.keys_spec(),
            final(self).pending_reclaim.map_view() == old(self).pending_reclaim.map_view(),
            final(self).pending_reclaim.keys_spec() == old(self).pending_reclaim.keys_spec(),
            final(self).dispatched_gpus.map_view() == old(self).dispatched_gpus.map_view(),
            final(self).groups.map_view() == old(self).groups.map_view(),
            final(self).in_flight_regions.map_view() == old(self).in_flight_regions.map_view(),
            final(self).group_peers.map_view() == old(self).group_peers.map_view(),
            final(self).gpu_gen.map_view() == old(self).gpu_gen.map_view(),
            final(self).lift_epoch.map_view() == old(self).lift_epoch.map_view(),
            final(self).cancel_waiters.map_view() == old(self).cancel_waiters.map_view(),
            final(self).attached_hosts.map_view() == old(self).attached_hosts.map_view(),
            final(self).attached_hosts.keys_spec() == old(self).attached_hosts.keys_spec(),
            final(self).closing == old(self).closing,
            final(self).next_close == old(self).next_close,
            final(self).outputs.view() == old(self).outputs.view().push(output),
    {
        self.outputs.push_back(output);
    }

    fn handle_enqueue_reclaim(&mut self, gpu: [u8; 16], bytes: u64)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self).spec_gpu_gen(gpu) == old(self).spec_gpu_gen(gpu).wrapping_add(1),
            final(self).spec_active_dom() == old(self).spec_active_dom().insert(gpu),
            final(self).spec_pending_map() == old(self).spec_pending_map().insert(gpu, bytes),
            final(self).spec_dispatched_dom() == old(self).spec_dispatched_dom().insert(gpu),
            final(self).attached_hosts.map_view() == old(self).attached_hosts.map_view(),
            final(self).attached_hosts.keys_spec() == old(self).attached_hosts.keys_spec(),
            final(self).closing == old(self).closing,
            final(self).next_close == old(self).next_close,
            final(self).outputs.view() == old(self).outputs.view().push(ReclaimOutput::Enqueued {
                dispatch_worker: !old(self).spec_dispatched_dom().contains(gpu),
            }),
    {
        let _ = self.bump_gpu_gen(gpu);
        let _ = self.active_gpus.insert(gpu, true);
        let _ = self.pending_reclaim.insert(gpu, bytes);
        let dispatch_worker = self.dispatched_gpus.insert(gpu, true).is_none();
        self.emit(ReclaimOutput::Enqueued { dispatch_worker });
    }

    fn handle_enter_direct_reclaim(&mut self, gpu: [u8; 16])
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self).spec_active_dom() == old(self).spec_active_dom().insert(gpu),
            final(self).spec_pending_map() == old(self).spec_pending_map(),
            final(self).spec_dispatched_dom() == old(self).spec_dispatched_dom(),
            final(self).attached_hosts.map_view() == old(self).attached_hosts.map_view(),
            final(self).attached_hosts.keys_spec() == old(self).attached_hosts.keys_spec(),
            final(self).closing == old(self).closing,
            final(self).next_close == old(self).next_close,
            final(self).outputs.view() == old(self).outputs.view().push(
                ReclaimOutput::DirectEntered {
                    start_lift_epoch: old(self).spec_lift_epoch(gpu),
                },
            ),
    {
        let _ = self.active_gpus.insert(gpu, true);
        let start_lift_epoch = self.lift_epoch_of(gpu);
        self.emit(ReclaimOutput::DirectEntered { start_lift_epoch });
    }

    fn handle_take_queued(&mut self, gpu: [u8; 16])
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self).spec_active_dom() == old(self).spec_active_dom(),
            final(self).spec_pending_map() == old(self).spec_pending_map().remove(gpu),
            final(self).spec_dispatched_dom() == old(self).spec_dispatched_dom().remove(gpu),
            final(self).attached_hosts.map_view() == old(self).attached_hosts.map_view(),
            final(self).attached_hosts.keys_spec() == old(self).attached_hosts.keys_spec(),
            final(self).closing == old(self).closing,
            final(self).next_close == old(self).next_close,
            final(self).outputs.view() == old(self).outputs.view().push(
                ReclaimOutput::QueuedTaken(
                    if old(self).spec_pending_map().dom().contains(gpu)
                        && old(self).spec_active_dom().contains(gpu)
                    {
                        Some((old(self).spec_pending_map()[gpu], old(self).spec_lift_epoch(gpu)))
                    } else {
                        None
                    },
                ),
            ),
    {
        let _ = self.dispatched_gpus.remove(&gpu);
        let taken = match self.pending_reclaim.remove(&gpu) {
            Some(bytes) => {
                if self.active_gpus.contains_key(&gpu) {
                    Some((bytes, self.lift_epoch_of(gpu)))
                } else {
                    None
                }
            }
            None => None,
        };
        self.emit(ReclaimOutput::QueuedTaken(taken));
    }

    fn handle_clear_pending(&mut self, gpu: [u8; 16])
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self).spec_gpu_gen(gpu) == old(self).spec_gpu_gen(gpu).wrapping_add(1),
            final(self).spec_lift_epoch(gpu) == old(self).spec_lift_epoch(gpu).wrapping_add(1),
            final(self).spec_pending_map() == old(self).spec_pending_map().remove(gpu),
            final(self).spec_active_dom() == old(self).spec_active_dom().remove(gpu),
            final(self).spec_dispatched_dom() == old(self).spec_dispatched_dom().remove(gpu),
            final(self).attached_hosts.map_view() == old(self).attached_hosts.map_view(),
            final(self).attached_hosts.keys_spec() == old(self).attached_hosts.keys_spec(),
            final(self).closing == old(self).closing,
            final(self).next_close == old(self).next_close,
            final(self).outputs.view().len() == old(self).outputs.view().len() + 1,
            match final(self).outputs.view().last() {
                ReclaimOutput::PendingCleared {
                    lift_gen,
                    all_clear,
                    ..
                } => lift_gen == final(self).spec_gpu_gen(gpu)
                    && all_clear
                        == (old(self).spec_active_count() > 0
                            && final(self).spec_active_count() == 0),
                _ => false,
            },
    {
        let had_active = !self.active_gpus.is_empty();
        let lift_gen = self.bump_gpu_gen(gpu);
        let _ = self.bump_lift_epoch(gpu);
        let _ = self.pending_reclaim.remove(&gpu);
        let _ = self.active_gpus.remove(&gpu);
        let _ = self.dispatched_gpus.remove(&gpu);
        let cancelled_regions = self.fully_cancelled_group_regions();
        let all_clear = had_active && self.active_gpus.is_empty();
        let wake_waiters = self.collect_and_remove_cancelled_waiters();
        self.emit(ReclaimOutput::PendingCleared {
            lift_gen,
            cancelled_regions,
            all_clear,
            wake_waiters,
        });
    }

    fn handle_clear_all_pending(&mut self)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self).active_gpus.keys_spec().len() == 0,
            final(self).pending_reclaim.keys_spec().len() == 0,
            final(self).dispatched_gpus.dom_spec().is_empty(),
            final(self).attached_hosts.map_view() == old(self).attached_hosts.map_view(),
            final(self).attached_hosts.keys_spec() == old(self).attached_hosts.keys_spec(),
            final(self).closing == old(self).closing,
            final(self).next_close == old(self).next_close,
            final(self).outputs.view().len() == old(self).outputs.view().len() + 1,
            match final(self).outputs.view().last() {
                ReclaimOutput::AllPendingCleared { .. } => true,
                _ => false,
            },
    {
        let mut affected: DenseMap<[u8; 16], bool> = DenseMap::new();
        let mut i: usize = 0;
        let len_a = self.active_gpus.len();
        while i < len_a
            invariant
                self.inv(),
                affected.wf(),
                len_a == self.active_gpus.keys_spec().len(),
                0 <= i <= len_a,
            decreases len_a - i,
        {
            let gpu = *self.active_gpus.key_at(i);
            let _ = affected.insert(gpu, true);
            i = i + 1;
        }
        i = 0;
        let len_p = self.pending_reclaim.len();
        while i < len_p
            invariant
                self.inv(),
                affected.wf(),
                len_p == self.pending_reclaim.keys_spec().len(),
                0 <= i <= len_p,
            decreases len_p - i,
        {
            let gpu = *self.pending_reclaim.key_at(i);
            let _ = affected.insert(gpu, true);
            i = i + 1;
        }
        i = 0;
        let len_d = self.dispatched_gpus.len();
        while i < len_d
            invariant
                self.inv(),
                affected.wf(),
                len_d == self.dispatched_gpus.keys_spec().len(),
                0 <= i <= len_d,
            decreases len_d - i,
        {
            let gpu = *self.dispatched_gpus.key_at(i);
            let _ = affected.insert(gpu, true);
            i = i + 1;
        }
        i = 0;
        let len_g = self.group_peers.len();
        while i < len_g
            invariant
                self.inv(),
                affected.wf(),
                len_g == self.group_peers.keys_spec().len(),
                0 <= i <= len_g,
            decreases len_g - i,
        {
            let &(_, gpu) = self.group_peers.key_at(i);
            let _ = affected.insert(gpu, true);
            i = i + 1;
        }

        if affected.is_empty() {
            // Since `affected` collected every key of `active_gpus` and `pending_reclaim`,
            // `affected.is_empty()` implies both are already empty.
            self.active_gpus.clear();
            self.pending_reclaim.clear();
            self.dispatched_gpus.clear();
            self.emit(ReclaimOutput::AllPendingCleared {
                had_any: false,
                wake_waiters: Vec::new(),
            });
            return;
        }

        let len_aff = affected.len();
        let mut k: usize = 0;
        while k < len_aff
            invariant
                self.inv(),
                affected.wf(),
                len_aff == affected.keys_spec().len(),
                0 <= k <= len_aff,
                self.attached_hosts.map_view() == old(self).attached_hosts.map_view(),
                self.attached_hosts.keys_spec() == old(self).attached_hosts.keys_spec(),
                self.closing == old(self).closing,
                self.next_close == old(self).next_close,
                self.outputs.view() == old(self).outputs.view(),
            decreases len_aff - k,
        {
            let gpu = *affected.key_at(k);
            let _ = self.bump_gpu_gen(gpu);
            let _ = self.bump_lift_epoch(gpu);
            k = k + 1;
        }

        self.pending_reclaim.clear();
        self.active_gpus.clear();
        self.dispatched_gpus.clear();
        let wake_waiters = self.collect_and_remove_cancelled_waiters();
        self.emit(ReclaimOutput::AllPendingCleared {
            had_any: true,
            wake_waiters,
        });
    }

    fn handle_claim_or_coalesce_group(
        &mut self,
        gpu: [u8; 16],
        bytes: u64,
        start_lift_epoch: u64,
        regions: Vec<u8>,
        touched_gpus: Vec<[u8; 16]>,
    )
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self).attached_hosts.map_view() == old(self).attached_hosts.map_view(),
            final(self).attached_hosts.keys_spec() == old(self).attached_hosts.keys_spec(),
            final(self).closing == old(self).closing,
            final(self).next_close == old(self).next_close,
            final(self).outputs.view().len() == old(self).outputs.view().len() + 1,
            match final(self).outputs.view().last() {
                ReclaimOutput::GroupClaimed(claim) => {
                    &&& ((!old(self).spec_active_dom().contains(gpu)
                        || old(self).spec_lift_epoch(gpu) != start_lift_epoch)
                        ==> (claim == GroupClaim::Cancelled
                            && final(self).spec_groups_dom() == old(self).spec_groups_dom()))
                    &&& match claim {
                        GroupClaim::Owner { gid, demand_bytes } => {
                            &&& !old(self).spec_groups_dom().contains(gid)
                            &&& final(self).spec_groups_dom()
                                == old(self).spec_groups_dom().insert(gid)
                            &&& demand_bytes >= bytes
                            &&& final(self).spec_group_peers().dom().contains((gid, gpu))
                            &&& final(self).spec_group_peers()[(gid, gpu)] == start_lift_epoch
                            &&& forall|i: int|
                                0 <= i < regions@.len() ==> {
                                    let r = #[trigger] regions@[i];
                                    final(self).spec_in_flight_regions().dom().contains(r)
                                        && final(self).spec_in_flight_regions()[r] == gid
                                }
                        }
                        GroupClaim::Coalesced => {
                            &&& final(self).spec_groups_dom() == old(self).spec_groups_dom()
                            &&& exists|gid: u64|
                                old(self).spec_groups_dom().contains(gid)
                                    && final(self).spec_group_peers().dom().contains((gid, gpu))
                                    && final(self).spec_group_peers()[(gid, gpu)] == start_lift_epoch
                        }
                        GroupClaim::Cancelled => {
                            final(self).spec_groups_dom() == old(self).spec_groups_dom()
                        }
                    }
                }
                _ => false,
            },
    {
        if self.is_reclaim_cancelled(gpu, start_lift_epoch) {
            self.emit(ReclaimOutput::GroupClaimed(GroupClaim::Cancelled));
            return;
        }

        // Check if any requested region is already claimed by an active group.
        let mut owner: Option<u64> = None;
        let mut i: usize = 0;
        while i < regions.len()
            invariant
                self.inv(),
                0 <= i <= regions@.len(),
                match owner {
                    Some(g) => self.groups.dom_spec().contains(g),
                    None => true,
                },
            decreases regions@.len() - i,
        {
            let r = regions[i];
            if let Some(&gid) = self.in_flight_regions.get(&r) {
                owner = Some(gid);
                break;
            }
            i = i + 1;
        }

        if let Some(gid) = owner {
            let interrupted = self.is_group_cancelled(gid);
            if let Some(&old_rec) = self.groups.get(&gid) {
                let demand_bytes = if bytes > old_rec.demand_bytes {
                    bytes
                } else {
                    old_rec.demand_bytes
                };
                let _ = self.groups.insert(
                    gid,
                    GroupRecord {
                        interrupted,
                        demand_bytes,
                    },
                );
                let _ = self.group_peers.insert((gid, gpu), start_lift_epoch);
                proof {
                    assert(self.groups.dom_spec() =~= old(self).groups.dom_spec());
                    assert(old(self).spec_groups_dom().contains(gid));
                    assert(self.group_peers.map_view().dom().contains((gid, gpu)));
                    assert(self.group_peers.map_view()[(gid, gpu)] == start_lift_epoch);
                }
                self.emit(ReclaimOutput::GroupClaimed(GroupClaim::Coalesced));
                return;
            }
        }

        let gid = self.next_group;
        let next = self.next_group.wrapping_add(1);
        self.next_group = if next == 0 { 1 } else { next };
        if self.groups.contains_key(&gid) {
            self.emit(ReclaimOutput::GroupClaimed(GroupClaim::Cancelled));
            return;
        }

        // Insert group record first so subsequent region and peer insertions preserve
        // referential integrity at every step.
        let _ = self.groups.insert(
            gid,
            GroupRecord {
                interrupted: false,
                demand_bytes: bytes,
            },
        );

        let mut ri: usize = 0;
        while ri < regions.len()
            invariant
                self.inv(),
                !old(self).groups.dom_spec().contains(gid),
                self.groups.dom_spec() == old(self).groups.dom_spec().insert(gid),
                0 <= ri <= regions@.len(),
                forall|k: int|
                    0 <= k < ri ==> {
                        let r = #[trigger] regions@[k];
                        self.in_flight_regions.dom_spec().contains(r)
                            && self.in_flight_regions.map_view()[r] == gid
                    },
                self.attached_hosts.map_view() == old(self).attached_hosts.map_view(),
                self.attached_hosts.keys_spec() == old(self).attached_hosts.keys_spec(),
                self.closing == old(self).closing,
                self.next_close == old(self).next_close,
                self.outputs.view() == old(self).outputs.view(),
            decreases regions@.len() - ri,
        {
            let r = regions[ri];
            let _ = self.in_flight_regions.insert(r, gid);
            ri = ri + 1;
        }

        let _ = self.group_peers.insert((gid, gpu), start_lift_epoch);

        let mut max_bytes = bytes;
        let mut ti: usize = 0;
        while ti < touched_gpus.len()
            invariant
                self.inv(),
                !old(self).groups.dom_spec().contains(gid),
                self.groups.dom_spec() == old(self).groups.dom_spec().insert(gid),
                max_bytes >= bytes,
                self.group_peers.dom_spec().contains((gid, gpu)),
                self.group_peers.map_view()[(gid, gpu)] == start_lift_epoch,
                forall|k: int|
                    0 <= k < regions@.len() ==> {
                        let r = #[trigger] regions@[k];
                        self.in_flight_regions.dom_spec().contains(r)
                            && self.in_flight_regions.map_view()[r] == gid
                    },
                0 <= ti <= touched_gpus@.len(),
                self.attached_hosts.map_view() == old(self).attached_hosts.map_view(),
                self.attached_hosts.keys_spec() == old(self).attached_hosts.keys_spec(),
                self.closing == old(self).closing,
                self.next_close == old(self).next_close,
                self.outputs.view() == old(self).outputs.view(),
            decreases touched_gpus@.len() - ti,
        {
            let peer = touched_gpus[ti];
            if !peer.key_eq(&gpu) {
                if let Some(peer_bytes) = self.pending_reclaim.remove(&peer) {
                    let _ = self.dispatched_gpus.remove(&peer);
                    if self.active_gpus.contains_key(&peer) {
                        let peer_epoch = self.lift_epoch_of(peer);
                        let _ = self.group_peers.insert((gid, peer), peer_epoch);
                        if peer_bytes > max_bytes {
                            max_bytes = peer_bytes;
                        }
                    }
                }
            }
            ti = ti + 1;
        }

        let _ = self.groups.insert(
            gid,
            GroupRecord {
                interrupted: false,
                demand_bytes: max_bytes,
            },
        );
        proof {
            assert(self.groups.dom_spec() =~= old(self).groups.dom_spec().insert(gid));
        }
        self.emit(ReclaimOutput::GroupClaimed(GroupClaim::Owner {
            gid,
            demand_bytes: max_bytes,
        }));
    }

    fn handle_finish_group(&mut self, gid: u64)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self).spec_groups_dom() == old(self).spec_groups_dom().remove(gid),
            forall|r: u8|
                final(self).spec_in_flight_regions().dom().contains(r)
                    ==> final(self).spec_in_flight_regions()[r] != gid,
            forall|p: (u64, [u8; 16])|
                final(self).spec_group_peers().dom().contains(p) ==> p.0 != gid,
            final(self).attached_hosts.map_view() == old(self).attached_hosts.map_view(),
            final(self).attached_hosts.keys_spec() == old(self).attached_hosts.keys_spec(),
            final(self).closing == old(self).closing,
            final(self).next_close == old(self).next_close,
            final(self).outputs.view().len() == old(self).outputs.view().len() + 1,
            match final(self).outputs.view().last() {
                ReclaimOutput::GroupFinished { interrupted, .. } => {
                    !old(self).spec_groups_dom().contains(gid) ==> interrupted
                }
                _ => false,
            },
    {
        if !self.groups.contains_key(&gid) {
            proof {
                assert(self.groups.dom_spec() =~= old(self).groups.dom_spec().remove(gid));
                assert forall|r: u8|
                    self.in_flight_regions.map_view().dom().contains(r) implies self.in_flight_regions.map_view()[r] != gid by {
                    assert(self.in_flight_regions.dom_spec().contains(r));
                };
                assert forall|p: (u64, [u8; 16])|
                    self.group_peers.map_view().dom().contains(p) implies p.0 != gid by {
                    assert(self.group_peers.dom_spec().contains(p));
                };
            }
            self.emit(ReclaimOutput::GroupFinished {
                reported_peers: Vec::new(),
                interrupted: true,
            });
            return;
        }
        let interrupted = self.is_group_cancelled(gid);

        // Remove all in_flight_regions owned by `gid`.
        proof {
            self.in_flight_regions.lemma_wf_lens();
        }
        let mut owned_regions: Vec<u8> = Vec::new();
        let rlen = self.in_flight_regions.len();
        let mut ri: usize = 0;
        while ri < rlen
            invariant
                self.inv(),
                rlen == self.in_flight_regions.keys_spec().len(),
                rlen == self.in_flight_regions.vals_spec().len(),
                0 <= ri <= rlen,
                forall|idx: int| 0 <= idx < ri ==>
                    (self.in_flight_regions.vals_spec()[idx] == gid
                        ==> owned_regions@.contains(self.in_flight_regions.keys_spec()[idx])),
            decreases rlen - ri,
        {
            let r = *self.in_flight_regions.key_at(ri);
            let owner = *self.in_flight_regions.val_at(ri);
            if owner == gid {
                let ghost prev = owned_regions@;
                owned_regions.push(r);
                proof {
                    assert(owned_regions@[prev.len() as int] == r);
                    assert forall|idx: int|
                        0 <= idx < ri + 1 && self.in_flight_regions.vals_spec()[idx] == gid
                        implies owned_regions@.contains(self.in_flight_regions.keys_spec()[idx])
                    by {
                        if idx == ri as int {
                            assert(owned_regions@[prev.len() as int] == r);
                        } else {
                            let k = self.in_flight_regions.keys_spec()[idx];
                            assert(prev.contains(k));
                            let w = choose|w: int| 0 <= w < prev.len() && prev[w] == k;
                            assert(owned_regions@[w] == k);
                        }
                    };
                }
            }
            ri = ri + 1;
        }
        proof {
            assert forall|r: u8|
                (self.in_flight_regions.dom_spec().contains(r)
                    && self.in_flight_regions.map_view()[r] == gid)
                implies exists|k: int| 0 <= k < owned_regions@.len() && owned_regions@[k] == r
            by {
                let idx = choose|i: int|
                    0 <= i < self.in_flight_regions.keys_spec().len()
                        && self.in_flight_regions.keys_spec()[i] == r;
                self.in_flight_regions.lemma_map_view_at(idx);
                assert(owned_regions@.contains(r));
            };
        }
        let mut rj: usize = 0;
        while rj < owned_regions.len()
            invariant
                self.inv(),
                0 <= rj <= owned_regions@.len(),
                self.groups.dom_spec() == old(self).groups.dom_spec(),
                self.attached_hosts.map_view() == old(self).attached_hosts.map_view(),
                self.attached_hosts.keys_spec() == old(self).attached_hosts.keys_spec(),
                self.closing == old(self).closing,
                self.next_close == old(self).next_close,
                self.outputs.view() == old(self).outputs.view(),
                forall|r: u8|
                    (self.in_flight_regions.dom_spec().contains(r)
                        && self.in_flight_regions.map_view()[r] == gid)
                    ==> exists|k: int| rj <= k < owned_regions@.len() && owned_regions@[k] == r,
            decreases owned_regions@.len() - rj,
        {
            let r = owned_regions[rj];
            let _ = self.in_flight_regions.remove(&r);
            rj = rj + 1;
        }

        // Remove all group_peers belonging to `gid` and collect non-cancelled peers.
        let mut peer_keys: Vec<(u64, [u8; 16])> = Vec::new();
        let mut reported_peers: Vec<[u8; 16]> = Vec::new();
        let plen = self.group_peers.len();
        let mut pi: usize = 0;
        while pi < plen
            invariant
                self.inv(),
                plen == self.group_peers.keys_spec().len(),
                0 <= pi <= plen,
                forall|r: u8| self.in_flight_regions.dom_spec().contains(r)
                    ==> self.in_flight_regions.map_view()[r] != gid,
                forall|idx: int| 0 <= idx < pi ==>
                    (self.group_peers.keys_spec()[idx].0 == gid
                        ==> peer_keys@.contains(self.group_peers.keys_spec()[idx])),
            decreases plen - pi,
        {
            let &(peer_gid, peer_gpu) = self.group_peers.key_at(pi);
            if peer_gid == gid {
                let peer_epoch = *self.group_peers.val_at(pi);
                let ghost prev = peer_keys@;
                peer_keys.push((peer_gid, peer_gpu));
                proof {
                    assert(peer_keys@[prev.len() as int] == (peer_gid, peer_gpu));
                    assert forall|idx: int|
                        0 <= idx < pi + 1 && self.group_peers.keys_spec()[idx].0 == gid
                        implies peer_keys@.contains(self.group_peers.keys_spec()[idx])
                    by {
                        if idx == pi as int {
                            assert(peer_keys@[prev.len() as int] == (peer_gid, peer_gpu));
                        } else {
                            let k = self.group_peers.keys_spec()[idx];
                            assert(prev.contains(k));
                            let w = choose|w: int| 0 <= w < prev.len() && prev[w] == k;
                            assert(peer_keys@[w] == k);
                        }
                    };
                }
                if !self.is_reclaim_cancelled(peer_gpu, peer_epoch) {
                    reported_peers.push(peer_gpu);
                }
            }
            pi = pi + 1;
        }
        proof {
            assert forall|p: (u64, [u8; 16])|
                (self.group_peers.dom_spec().contains(p) && p.0 == gid)
                implies exists|k: int| 0 <= k < peer_keys@.len() && peer_keys@[k] == p
            by {
                let idx = choose|i: int|
                    0 <= i < self.group_peers.keys_spec().len()
                        && self.group_peers.keys_spec()[i] == p;
                assert(peer_keys@.contains(p));
            };
        }
        let mut pj: usize = 0;
        while pj < peer_keys.len()
            invariant
                self.inv(),
                0 <= pj <= peer_keys@.len(),
                self.groups.dom_spec() == old(self).groups.dom_spec(),
                self.attached_hosts.map_view() == old(self).attached_hosts.map_view(),
                self.attached_hosts.keys_spec() == old(self).attached_hosts.keys_spec(),
                self.closing == old(self).closing,
                self.next_close == old(self).next_close,
                self.outputs.view() == old(self).outputs.view(),
                forall|r: u8| self.in_flight_regions.dom_spec().contains(r)
                    ==> self.in_flight_regions.map_view()[r] != gid,
                forall|p: (u64, [u8; 16])|
                    (self.group_peers.dom_spec().contains(p) && p.0 == gid)
                    ==> exists|k: int| pj <= k < peer_keys@.len() && peer_keys@[k] == p,
            decreases peer_keys@.len() - pj,
        {
            let key = peer_keys[pj];
            let _ = self.group_peers.remove(&key);
            pj = pj + 1;
        }

        // Now zero entries in `in_flight_regions` or `group_peers` reference `gid`, so removing
        // `gid` from `groups` preserves referential integrity.
        let _ = self.groups.remove(&gid);
        proof {
            assert forall|p: (u64, [u8; 16])|
                self.group_peers.map_view().dom().contains(p) implies p.0 != gid by {
                assert(self.group_peers.dom_spec().contains(p));
            };
        }
        self.emit(ReclaimOutput::GroupFinished {
            reported_peers,
            interrupted,
        });
    }

    fn handle_clear_foreign_gpu(&mut self, gpu: [u8; 16], start_lift_epoch: u64)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self).spec_active_dom() == if old(self).spec_lift_epoch(gpu) == start_lift_epoch
                && !old(self).spec_pending_map().dom().contains(gpu)
            {
                old(self).spec_active_dom().remove(gpu)
            } else {
                old(self).spec_active_dom()
            },
            final(self).spec_pending_map() == old(self).spec_pending_map(),
            final(self).attached_hosts.map_view() == old(self).attached_hosts.map_view(),
            final(self).attached_hosts.keys_spec() == old(self).attached_hosts.keys_spec(),
            final(self).closing == old(self).closing,
            final(self).next_close == old(self).next_close,
            final(self).outputs.view() == old(self).outputs.view().push(ReclaimOutput::Ok),
    {
        if self.lift_epoch_of(gpu) == start_lift_epoch && !self.pending_reclaim.contains_key(&gpu)
        {
            let _ = self.active_gpus.remove(&gpu);
        }
        self.emit(ReclaimOutput::Ok);
    }

    fn handle_credit_freed(&mut self, pre_release_gens: Vec<([u8; 16], u64)>, freed_bytes: u64)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self).spec_active_dom() == old(self).spec_active_dom(),
            forall|g: [u8; 16]|
                final(self).spec_pending_map().dom().contains(g) ==> (
                    old(self).spec_pending_map().dom().contains(g)
                        && final(self).spec_pending_map()[g] <= old(self).spec_pending_map()[g]
                ),
            freed_bytes == 0 ==> (final(self).spec_pending_map() == old(self).spec_pending_map()
                && final(self).spec_dispatched_dom() == old(self).spec_dispatched_dom()),
            final(self).attached_hosts.map_view() == old(self).attached_hosts.map_view(),
            final(self).attached_hosts.keys_spec() == old(self).attached_hosts.keys_spec(),
            final(self).closing == old(self).closing,
            final(self).next_close == old(self).next_close,
            final(self).outputs.view().len() == old(self).outputs.view().len() + 1,
            match final(self).outputs.view().last() {
                ReclaimOutput::FreedCredited(_) => true,
                _ => false,
            },
    {
        let mut cleared: Vec<[u8; 16]> = Vec::new();
        if freed_bytes == 0 {
            self.emit(ReclaimOutput::FreedCredited(cleared));
            return;
        }
        let mut seen: DenseMap<[u8; 16], bool> = DenseMap::new();
        let mut i: usize = 0;
        while i < pre_release_gens.len()
            invariant
                self.inv(),
                seen.wf(),
                0 <= i <= pre_release_gens@.len(),
                self.active_gpus.dom_spec() == old(self).active_gpus.dom_spec(),
                forall|g: [u8; 16]|
                    self.pending_reclaim.map_view().dom().contains(g) ==> (
                        old(self).pending_reclaim.map_view().dom().contains(g)
                            && self.pending_reclaim.map_view()[g]
                                <= old(self).pending_reclaim.map_view()[g]
                    ),
                self.attached_hosts.map_view() == old(self).attached_hosts.map_view(),
                self.attached_hosts.keys_spec() == old(self).attached_hosts.keys_spec(),
                self.closing == old(self).closing,
                self.next_close == old(self).next_close,
                self.outputs.view() == old(self).outputs.view(),
            decreases pre_release_gens@.len() - i,
        {
            let (gpu, before_gen) = pre_release_gens[i];
            if !seen.contains_key(&gpu) {
                let _ = seen.insert(gpu, true);
                if self.current_gen(gpu) == before_gen {
                    if let Some(&remaining) = self.pending_reclaim.get(&gpu) {
                        if remaining <= freed_bytes {
                            let _ = self.pending_reclaim.remove(&gpu);
                            let _ = self.dispatched_gpus.remove(&gpu);
                            cleared.push(gpu);
                        } else {
                            let _ = self.pending_reclaim.insert(gpu, remaining - freed_bytes);
                        }
                    }
                }
            }
            i = i + 1;
        }
        self.emit(ReclaimOutput::FreedCredited(cleared));
    }

    fn handle_confirm_lift(&mut self, gpu: [u8; 16], lift_gen: u64)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self).spec_pending_map() == old(self).spec_pending_map(),
            final(self).attached_hosts.map_view() == old(self).attached_hosts.map_view(),
            final(self).attached_hosts.keys_spec() == old(self).attached_hosts.keys_spec(),
            final(self).closing == old(self).closing,
            final(self).next_close == old(self).next_close,
            if old(self).spec_gpu_gen(gpu) != lift_gen {
                final(self).spec_active_dom() == old(self).spec_active_dom()
                    && final(self).outputs.view() == old(self).outputs.view().push(
                        ReclaimOutput::LiftChecked { should_grow: false },
                    )
            } else {
                final(self).spec_active_dom() == old(self).spec_active_dom().remove(gpu)
                    && final(self).outputs.view() == old(self).outputs.view().push(
                        ReclaimOutput::LiftChecked {
                            should_grow: final(self).spec_active_count() == 0
                                && final(self).spec_pending_count() == 0,
                        },
                    )
            },
    {
        if self.current_gen(gpu) != lift_gen {
            self.emit(ReclaimOutput::LiftChecked { should_grow: false });
            return;
        }
        let _ = self.active_gpus.remove(&gpu);
        let should_grow = self.active_gpus.is_empty() && self.pending_reclaim.is_empty();
        self.emit(ReclaimOutput::LiftChecked { should_grow });
    }

    fn handle_register_cancel_waiter(
        &mut self,
        gpu: [u8; 16],
        start_lift_epoch: u64,
        active_group: Option<u64>,
    )
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self).attached_hosts.map_view() == old(self).attached_hosts.map_view(),
            final(self).attached_hosts.keys_spec() == old(self).attached_hosts.keys_spec(),
            final(self).closing == old(self).closing,
            final(self).next_close == old(self).next_close,
            final(self).outputs.view().len() == old(self).outputs.view().len() + 1,
            match final(self).outputs.view().last() {
                ReclaimOutput::WaiterRegistered(Some(id)) => {
                    final(self).spec_waiters_dom() == old(self).spec_waiters_dom().insert(id)
                }
                ReclaimOutput::WaiterRegistered(None) => {
                    final(self).spec_waiters_dom() == old(self).spec_waiters_dom()
                }
                _ => false,
            },
    {
        let cancelled = match active_group {
            Some(gid) => self.is_group_cancelled(gid),
            None => self.is_reclaim_cancelled(gpu, start_lift_epoch),
        };
        if cancelled {
            self.emit(ReclaimOutput::WaiterRegistered(None));
            return;
        }
        let id = self.next_waiter;
        let next = self.next_waiter.wrapping_add(1);
        self.next_waiter = if next == 0 { 1 } else { next };
        let _ = self.cancel_waiters.insert(
            id,
            WaiterTarget {
                gpu,
                start_lift_epoch,
                active_group,
            },
        );
        self.emit(ReclaimOutput::WaiterRegistered(Some(id)));
    }

    fn handle_unregister_cancel_waiter(&mut self, waiter_id: u64)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self).spec_waiters_dom() == old(self).spec_waiters_dom().remove(waiter_id),
            final(self).attached_hosts.map_view() == old(self).attached_hosts.map_view(),
            final(self).attached_hosts.keys_spec() == old(self).attached_hosts.keys_spec(),
            final(self).closing == old(self).closing,
            final(self).next_close == old(self).next_close,
            final(self).outputs.view() == old(self).outputs.view().push(ReclaimOutput::Ok),
    {
        let _ = self.cancel_waiters.remove(&waiter_id);
        self.emit(ReclaimOutput::Ok);
    }

    fn handle_upsert_attached_host(&mut self, entry: AttachedHost)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self).spec_attached_map() == old(self).spec_attached_map().insert(entry.class, entry),
            final(self).closing == old(self).closing,
            final(self).next_close == old(self).next_close,
            final(self).outputs.view() == old(self).outputs.view().push(ReclaimOutput::Ok),
    {
        let class = entry.class;
        let _ = self.attached_hosts.insert(class, entry);
        proof {
            assert(self.attached_hosts.dom_spec().contains(class));
            assert(self.attached_hosts.keys_spec().contains(class));
            assert(self.attached_hosts.keys_spec().len() > 0);
        }
        self.emit(ReclaimOutput::Ok);
    }

    fn handle_take_attached_hosts(&mut self)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self).attached_hosts.keys_spec().len() == 0,
            final(self).closing.is_none(),
            final(self).next_close == old(self).next_close,
            final(self).outputs.view().len() == old(self).outputs.view().len() + 1,
            match final(self).outputs.view().last() {
                ReclaimOutput::AttachedHostsTaken(v) => v@.len() == old(self).spec_attached_count(),
                _ => false,
            },
    {
        let taken = self.attached_hosts();
        self.attached_hosts.clear();
        self.closing = None;
        self.emit(ReclaimOutput::AttachedHostsTaken(taken));
    }

    fn handle_begin_close(&mut self)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self).attached_hosts.map_view() == old(self).attached_hosts.map_view(),
            final(self).attached_hosts.keys_spec() == old(self).attached_hosts.keys_spec(),
            if old(self).spec_attached_count() == 0
                || old(self).closing.is_some()
                || old(self).next_close == u64::MAX
            {
                final(self).closing == old(self).closing
                    && final(self).next_close == old(self).next_close
                    && final(self).outputs.view() == old(self).outputs.view().push(
                        ReclaimOutput::CloseBegun(None),
                    )
            } else {
                final(self).closing == Some(old(self).next_close)
                    && final(self).next_close == old(self).next_close + 1
                    && final(self).outputs.view() == old(self).outputs.view().push(
                        ReclaimOutput::CloseBegun(Some(old(self).next_close)),
                    )
            },
    {
        if self.attached_hosts.is_empty() || self.closing.is_some() || self.next_close == u64::MAX {
            self.emit(ReclaimOutput::CloseBegun(None));
            return;
        }
        let number = self.next_close;
        self.next_close = number + 1;
        self.closing = Some(number);
        self.emit(ReclaimOutput::CloseBegun(Some(number)));
    }

    fn handle_end_close(&mut self, number: u64)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self).attached_hosts.map_view() == old(self).attached_hosts.map_view(),
            final(self).attached_hosts.keys_spec() == old(self).attached_hosts.keys_spec(),
            final(self).closing == if old(self).closing == Some(number) {
                None
            } else {
                old(self).closing
            },
            final(self).next_close == old(self).next_close,
            final(self).outputs.view() == old(self).outputs.view().push(ReclaimOutput::Ok),
    {
        if let Some(cur) = self.closing {
            if cur == number {
                self.closing = None;
            }
        }
        self.emit(ReclaimOutput::Ok);
    }

    fn handle_reopen_hosts(&mut self)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self).attached_hosts.map_view() == old(self).attached_hosts.map_view(),
            final(self).attached_hosts.keys_spec() == old(self).attached_hosts.keys_spec(),
            final(self).closing.is_none(),
            final(self).next_close == old(self).next_close,
            final(self).outputs.view().len() == old(self).outputs.view().len() + 1,
            match final(self).outputs.view().last() {
                ReclaimOutput::HostsReopened(classes) => {
                    &&& (old(self).closing.is_none() ==> classes@.len() == 0)
                    &&& (old(self).closing.is_some()
                        ==> classes@.len() == old(self).spec_attached_count())
                }
                _ => false,
            },
    {
        if self.closing.is_none() {
            self.emit(ReclaimOutput::HostsReopened(Vec::new()));
            return;
        }
        self.closing = None;
        let mut classes: Vec<u8> = Vec::new();
        let len = self.attached_hosts.len();
        let mut i: usize = 0;
        while i < len
            invariant
                self.inv(),
                self.closing.is_none(),
                self.next_close == old(self).next_close,
                self.attached_hosts.map_view() == old(self).attached_hosts.map_view(),
                self.attached_hosts.keys_spec() == old(self).attached_hosts.keys_spec(),
                self.outputs.view() == old(self).outputs.view(),
                len == self.attached_hosts.keys_spec().len(),
                0 <= i <= len,
                classes@.len() == i,
            decreases len - i,
        {
            classes.push(*self.attached_hosts.key_at(i));
            i = i + 1;
        }
        self.emit(ReclaimOutput::HostsReopened(classes));
    }
}

impl Machine for ReclaimControl {
    type Input = ReclaimInput;
    type Output = ReclaimOutput;

    closed spec fn inv(&self) -> bool {
        &&& self.active_gpus.wf()
        &&& self.pending_reclaim.wf()
        &&& self.dispatched_gpus.wf()
        &&& self.groups.wf()
        &&& self.in_flight_regions.wf()
        &&& self.group_peers.wf()
        &&& self.gpu_gen.wf()
        &&& self.lift_epoch.wf()
        &&& self.cancel_waiters.wf()
        &&& self.attached_hosts.wf()
        &&& self.outputs.wf()
        &&& self.next_group >= 1
        &&& self.next_waiter >= 1
        &&& forall|r: u8|
            self.in_flight_regions.dom_spec().contains(r)
                ==> self.groups.dom_spec().contains(self.in_flight_regions.map_view()[r])
        &&& forall|p: (u64, [u8; 16])|
            self.group_peers.dom_spec().contains(p) ==> self.groups.dom_spec().contains(p.0)
        &&& forall|c: u8|
            self.attached_hosts.dom_spec().contains(c)
                ==> self.attached_hosts.map_view()[c].class == c
        &&& (self.closing.is_some() ==> self.attached_hosts.keys_spec().len() > 0)
        &&& match self.closing {
            Some(n) => n < self.next_close,
            None => true,
        }
    }

    open spec fn spec_step(pre: Self, post: Self, input: Self::Input) -> bool {
        &&& post.inv()
        &&& post.spec_next_close() >= pre.spec_next_close()
        &&& post.spec_outputs().len() == pre.spec_outputs().len() + 1
        &&& match input {
            ReclaimInput::EnqueueReclaim { gpu, bytes } => {
                &&& post.spec_gpu_gen(gpu) == pre.spec_gpu_gen(gpu).wrapping_add(1)
                &&& post.spec_active_dom() == pre.spec_active_dom().insert(gpu)
                &&& post.spec_pending_map() == pre.spec_pending_map().insert(gpu, bytes)
                &&& post.spec_dispatched_dom() == pre.spec_dispatched_dom().insert(gpu)
                &&& post.spec_attached_map() == pre.spec_attached_map()
                &&& post.spec_closing() == pre.spec_closing()
                &&& post.spec_next_close() == pre.spec_next_close()
                &&& post.spec_outputs() == pre.spec_outputs().push(ReclaimOutput::Enqueued {
                    dispatch_worker: !pre.spec_dispatched_dom().contains(gpu),
                })
            }
            ReclaimInput::EnterDirectReclaim { gpu } => {
                &&& post.spec_active_dom() == pre.spec_active_dom().insert(gpu)
                &&& post.spec_pending_map() == pre.spec_pending_map()
                &&& post.spec_dispatched_dom() == pre.spec_dispatched_dom()
                &&& post.spec_attached_map() == pre.spec_attached_map()
                &&& post.spec_closing() == pre.spec_closing()
                &&& post.spec_next_close() == pre.spec_next_close()
                &&& post.spec_outputs() == pre.spec_outputs().push(ReclaimOutput::DirectEntered {
                    start_lift_epoch: pre.spec_lift_epoch(gpu),
                })
            }
            ReclaimInput::TakeQueued { gpu } => {
                &&& post.spec_active_dom() == pre.spec_active_dom()
                &&& post.spec_pending_map() == pre.spec_pending_map().remove(gpu)
                &&& post.spec_dispatched_dom() == pre.spec_dispatched_dom().remove(gpu)
                &&& post.spec_attached_map() == pre.spec_attached_map()
                &&& post.spec_closing() == pre.spec_closing()
                &&& post.spec_next_close() == pre.spec_next_close()
                &&& post.spec_outputs() == pre.spec_outputs().push(ReclaimOutput::QueuedTaken(
                    if pre.spec_pending_map().dom().contains(gpu)
                        && pre.spec_active_dom().contains(gpu)
                    {
                        Some((pre.spec_pending_map()[gpu], pre.spec_lift_epoch(gpu)))
                    } else {
                        None
                    },
                ))
            }
            ReclaimInput::ClearPending { gpu } => {
                &&& post.spec_gpu_gen(gpu) == pre.spec_gpu_gen(gpu).wrapping_add(1)
                &&& post.spec_lift_epoch(gpu) == pre.spec_lift_epoch(gpu).wrapping_add(1)
                &&& post.spec_pending_map() == pre.spec_pending_map().remove(gpu)
                &&& post.spec_active_dom() == pre.spec_active_dom().remove(gpu)
                &&& post.spec_dispatched_dom() == pre.spec_dispatched_dom().remove(gpu)
                &&& post.spec_attached_map() == pre.spec_attached_map()
                &&& post.spec_closing() == pre.spec_closing()
                &&& post.spec_next_close() == pre.spec_next_close()
                &&& match post.spec_outputs().last() {
                    ReclaimOutput::PendingCleared {
                        lift_gen,
                        all_clear,
                        ..
                    } => lift_gen == post.spec_gpu_gen(gpu)
                        && all_clear
                            == (pre.spec_active_count() > 0 && post.spec_active_count() == 0),
                    _ => false,
                }
            }
            ReclaimInput::ClearAllPending => {
                &&& post.spec_active_count() == 0
                &&& post.spec_pending_count() == 0
                &&& post.spec_dispatched_dom().is_empty()
                &&& post.spec_attached_map() == pre.spec_attached_map()
                &&& post.spec_closing() == pre.spec_closing()
                &&& post.spec_next_close() == pre.spec_next_close()
                &&& match post.spec_outputs().last() {
                    ReclaimOutput::AllPendingCleared { .. } => true,
                    _ => false,
                }
            }
            ReclaimInput::ClaimOrCoalesceGroup {
                gpu,
                bytes,
                start_lift_epoch,
                regions,
                ..
            } => {
                &&& post.spec_attached_map() == pre.spec_attached_map()
                &&& post.spec_closing() == pre.spec_closing()
                &&& post.spec_next_close() == pre.spec_next_close()
                &&& match post.spec_outputs().last() {
                    ReclaimOutput::GroupClaimed(claim) => {
                        &&& ((!pre.spec_active_dom().contains(gpu)
                            || pre.spec_lift_epoch(gpu) != start_lift_epoch)
                            ==> (claim == GroupClaim::Cancelled
                                && post.spec_groups_dom() == pre.spec_groups_dom()))
                        &&& match claim {
                            GroupClaim::Owner { gid, demand_bytes } => {
                                &&& !pre.spec_groups_dom().contains(gid)
                                &&& post.spec_groups_dom() == pre.spec_groups_dom().insert(gid)
                                &&& demand_bytes >= bytes
                                &&& post.spec_group_peers().dom().contains((gid, gpu))
                                &&& post.spec_group_peers()[(gid, gpu)] == start_lift_epoch
                                &&& forall|i: int|
                                    0 <= i < regions@.len() ==> {
                                        let r = #[trigger] regions@[i];
                                        post.spec_in_flight_regions().dom().contains(r)
                                            && post.spec_in_flight_regions()[r] == gid
                                    }
                            }
                            GroupClaim::Coalesced => {
                                &&& post.spec_groups_dom() == pre.spec_groups_dom()
                                &&& exists|gid: u64|
                                    pre.spec_groups_dom().contains(gid)
                                        && post.spec_group_peers().dom().contains((gid, gpu))
                                        && post.spec_group_peers()[(gid, gpu)] == start_lift_epoch
                            }
                            GroupClaim::Cancelled => {
                                post.spec_groups_dom() == pre.spec_groups_dom()
                            }
                        }
                    }
                    _ => false,
                }
            }
            ReclaimInput::FinishGroup { gid } => {
                &&& post.spec_groups_dom() == pre.spec_groups_dom().remove(gid)
                &&& forall|r: u8|
                    post.spec_in_flight_regions().dom().contains(r)
                        ==> post.spec_in_flight_regions()[r] != gid
                &&& forall|p: (u64, [u8; 16])|
                    post.spec_group_peers().dom().contains(p) ==> p.0 != gid
                &&& post.spec_attached_map() == pre.spec_attached_map()
                &&& post.spec_closing() == pre.spec_closing()
                &&& post.spec_next_close() == pre.spec_next_close()
                &&& match post.spec_outputs().last() {
                    ReclaimOutput::GroupFinished { interrupted, .. } => {
                        !pre.spec_groups_dom().contains(gid) ==> interrupted
                    }
                    _ => false,
                }
            }
            ReclaimInput::ClearForeignGpu {
                gpu,
                start_lift_epoch,
            } => {
                &&& post.spec_active_dom() == if pre.spec_lift_epoch(gpu) == start_lift_epoch
                    && !pre.spec_pending_map().dom().contains(gpu)
                {
                    pre.spec_active_dom().remove(gpu)
                } else {
                    pre.spec_active_dom()
                }
                &&& post.spec_pending_map() == pre.spec_pending_map()
                &&& post.spec_attached_map() == pre.spec_attached_map()
                &&& post.spec_closing() == pre.spec_closing()
                &&& post.spec_next_close() == pre.spec_next_close()
                &&& post.spec_outputs() == pre.spec_outputs().push(ReclaimOutput::Ok)
            }
            ReclaimInput::CreditFreed { freed_bytes, .. } => {
                &&& post.spec_active_dom() == pre.spec_active_dom()
                &&& forall|g: [u8; 16]|
                    post.spec_pending_map().dom().contains(g) ==> (
                        pre.spec_pending_map().dom().contains(g)
                            && post.spec_pending_map()[g] <= pre.spec_pending_map()[g]
                    )
                &&& (freed_bytes == 0 ==> (post.spec_pending_map() == pre.spec_pending_map()
                    && post.spec_dispatched_dom() == pre.spec_dispatched_dom()))
                &&& post.spec_attached_map() == pre.spec_attached_map()
                &&& post.spec_closing() == pre.spec_closing()
                &&& post.spec_next_close() == pre.spec_next_close()
                &&& match post.spec_outputs().last() {
                    ReclaimOutput::FreedCredited(_) => true,
                    _ => false,
                }
            }
            ReclaimInput::ConfirmLift { gpu, lift_gen } => {
                &&& post.spec_pending_map() == pre.spec_pending_map()
                &&& post.spec_attached_map() == pre.spec_attached_map()
                &&& post.spec_closing() == pre.spec_closing()
                &&& post.spec_next_close() == pre.spec_next_close()
                &&& if pre.spec_gpu_gen(gpu) != lift_gen {
                    post.spec_active_dom() == pre.spec_active_dom()
                        && post.spec_outputs() == pre.spec_outputs().push(
                            ReclaimOutput::LiftChecked { should_grow: false },
                        )
                } else {
                    post.spec_active_dom() == pre.spec_active_dom().remove(gpu)
                        && post.spec_outputs() == pre.spec_outputs().push(
                            ReclaimOutput::LiftChecked {
                                should_grow: post.spec_active_count() == 0
                                    && post.spec_pending_count() == 0,
                            },
                        )
                }
            }
            ReclaimInput::RegisterCancelWaiter { .. } => {
                &&& post.spec_attached_map() == pre.spec_attached_map()
                &&& post.spec_closing() == pre.spec_closing()
                &&& post.spec_next_close() == pre.spec_next_close()
                &&& match post.spec_outputs().last() {
                    ReclaimOutput::WaiterRegistered(Some(id)) => {
                        post.spec_waiters_dom() == pre.spec_waiters_dom().insert(id)
                    }
                    ReclaimOutput::WaiterRegistered(None) => {
                        post.spec_waiters_dom() == pre.spec_waiters_dom()
                    }
                    _ => false,
                }
            }
            ReclaimInput::UnregisterCancelWaiter { waiter_id } => {
                &&& post.spec_waiters_dom() == pre.spec_waiters_dom().remove(waiter_id)
                &&& post.spec_attached_map() == pre.spec_attached_map()
                &&& post.spec_closing() == pre.spec_closing()
                &&& post.spec_next_close() == pre.spec_next_close()
                &&& post.spec_outputs() == pre.spec_outputs().push(ReclaimOutput::Ok)
            }
            ReclaimInput::UpsertAttachedHost(entry) => {
                &&& post.spec_attached_map() == pre.spec_attached_map().insert(entry.class, entry)
                &&& post.spec_closing() == pre.spec_closing()
                &&& post.spec_next_close() == pre.spec_next_close()
                &&& post.spec_outputs() == pre.spec_outputs().push(ReclaimOutput::Ok)
            }
            ReclaimInput::TakeAttachedHosts => {
                &&& post.spec_attached_count() == 0
                &&& post.spec_closing().is_none()
                &&& post.spec_next_close() == pre.spec_next_close()
                &&& match post.spec_outputs().last() {
                    ReclaimOutput::AttachedHostsTaken(v) => v@.len() == pre.spec_attached_count(),
                    _ => false,
                }
            }
            ReclaimInput::BeginClose => {
                &&& post.spec_attached_map() == pre.spec_attached_map()
                &&& if pre.spec_attached_count() == 0
                    || pre.spec_closing().is_some()
                    || pre.spec_next_close() == u64::MAX
                {
                    post.spec_closing() == pre.spec_closing()
                        && post.spec_next_close() == pre.spec_next_close()
                        && post.spec_outputs() == pre.spec_outputs().push(
                            ReclaimOutput::CloseBegun(None),
                        )
                } else {
                    post.spec_closing() == Some(pre.spec_next_close())
                        && post.spec_next_close() == pre.spec_next_close() + 1
                        && post.spec_outputs() == pre.spec_outputs().push(
                            ReclaimOutput::CloseBegun(Some(pre.spec_next_close())),
                        )
                }
            }
            ReclaimInput::EndClose { number } => {
                &&& post.spec_attached_map() == pre.spec_attached_map()
                &&& post.spec_closing() == if pre.spec_closing() == Some(number) {
                    None
                } else {
                    pre.spec_closing()
                }
                &&& post.spec_next_close() == pre.spec_next_close()
                &&& post.spec_outputs() == pre.spec_outputs().push(ReclaimOutput::Ok)
            }
            ReclaimInput::ReopenHosts => {
                &&& post.spec_attached_map() == pre.spec_attached_map()
                &&& post.spec_closing().is_none()
                &&& post.spec_next_close() == pre.spec_next_close()
                &&& match post.spec_outputs().last() {
                    ReclaimOutput::HostsReopened(classes) => {
                        &&& (pre.spec_closing().is_none() ==> classes@.len() == 0)
                        &&& (pre.spec_closing().is_some()
                            ==> classes@.len() == pre.spec_attached_count())
                    }
                    _ => false,
                }
            }
        }
    }

    fn take(&mut self, input: Self::Input) {
        match input {
            ReclaimInput::EnqueueReclaim { gpu, bytes } => {
                self.handle_enqueue_reclaim(gpu, bytes);
            }
            ReclaimInput::EnterDirectReclaim { gpu } => {
                self.handle_enter_direct_reclaim(gpu);
            }
            ReclaimInput::TakeQueued { gpu } => {
                self.handle_take_queued(gpu);
            }
            ReclaimInput::ClearPending { gpu } => {
                self.handle_clear_pending(gpu);
            }
            ReclaimInput::ClearAllPending => {
                self.handle_clear_all_pending();
            }
            ReclaimInput::ClaimOrCoalesceGroup {
                gpu,
                bytes,
                start_lift_epoch,
                regions,
                touched_gpus,
            } => {
                self.handle_claim_or_coalesce_group(
                    gpu,
                    bytes,
                    start_lift_epoch,
                    regions,
                    touched_gpus,
                );
            }
            ReclaimInput::FinishGroup { gid } => {
                self.handle_finish_group(gid);
            }
            ReclaimInput::ClearForeignGpu {
                gpu,
                start_lift_epoch,
            } => {
                self.handle_clear_foreign_gpu(gpu, start_lift_epoch);
            }
            ReclaimInput::CreditFreed {
                pre_release_gens,
                freed_bytes,
            } => {
                self.handle_credit_freed(pre_release_gens, freed_bytes);
            }
            ReclaimInput::ConfirmLift { gpu, lift_gen } => {
                self.handle_confirm_lift(gpu, lift_gen);
            }
            ReclaimInput::RegisterCancelWaiter {
                gpu,
                start_lift_epoch,
                active_group,
            } => {
                self.handle_register_cancel_waiter(gpu, start_lift_epoch, active_group);
            }
            ReclaimInput::UnregisterCancelWaiter { waiter_id } => {
                self.handle_unregister_cancel_waiter(waiter_id);
            }
            ReclaimInput::UpsertAttachedHost(entry) => {
                self.handle_upsert_attached_host(entry);
            }
            ReclaimInput::TakeAttachedHosts => {
                self.handle_take_attached_hosts();
            }
            ReclaimInput::BeginClose => {
                self.handle_begin_close();
            }
            ReclaimInput::EndClose { number } => {
                self.handle_end_close(number);
            }
            ReclaimInput::ReopenHosts => {
                self.handle_reopen_hosts();
            }
        }
    }

    fn next(&mut self) -> Option<Self::Output> {
        self.outputs.pop_front()
    }
}

} // verus!

#[cfg(test)]
mod tests {
    use super::*;
    use crate::machine::drain;

    #[test]
    fn enqueue_coalesce_cancel_and_finish_group() {
        let mut ctrl = ReclaimControl::new();
        let gpu_a = [1u8; 16];
        let gpu_b = [2u8; 16];

        ctrl.take(ReclaimInput::EnqueueReclaim {
            gpu: gpu_a,
            bytes: 4 << 30,
        });
        assert_eq!(
            drain(&mut ctrl),
            vec![ReclaimOutput::Enqueued {
                dispatch_worker: true,
            }]
        );
        // Second enqueue while dispatched deduplicates worker dispatch.
        ctrl.take(ReclaimInput::EnqueueReclaim {
            gpu: gpu_a,
            bytes: 6 << 30,
        });
        assert_eq!(
            drain(&mut ctrl),
            vec![ReclaimOutput::Enqueued {
                dispatch_worker: false,
            }]
        );

        ctrl.take(ReclaimInput::TakeQueued { gpu: gpu_a });
        let (bytes, epoch_a) = match drain(&mut ctrl).as_slice() {
            [ReclaimOutput::QueuedTaken(Some(pair))] => *pair,
            other => panic!("unexpected outputs: {other:?}"),
        };
        assert_eq!(bytes, 6 << 30);

        ctrl.take(ReclaimInput::ClaimOrCoalesceGroup {
            gpu: gpu_a,
            bytes,
            start_lift_epoch: epoch_a,
            regions: vec![0, 1],
            touched_gpus: vec![gpu_a, gpu_b],
        });
        let gid = match drain(&mut ctrl).as_slice() {
            [ReclaimOutput::GroupClaimed(GroupClaim::Owner { gid, demand_bytes })] => {
                assert_eq!(*demand_bytes, 6 << 30);
                *gid
            }
            other => panic!("unexpected outputs: {other:?}"),
        };

        // gpu_b coalesces into the same group with higher demand.
        ctrl.take(ReclaimInput::EnqueueReclaim {
            gpu: gpu_b,
            bytes: 8 << 30,
        });
        let _ = drain(&mut ctrl);
        ctrl.take(ReclaimInput::TakeQueued { gpu: gpu_b });
        let (bytes_b, epoch_b) = match drain(&mut ctrl).as_slice() {
            [ReclaimOutput::QueuedTaken(Some(pair))] => *pair,
            other => panic!("unexpected outputs: {other:?}"),
        };
        ctrl.take(ReclaimInput::ClaimOrCoalesceGroup {
            gpu: gpu_b,
            bytes: bytes_b,
            start_lift_epoch: epoch_b,
            regions: vec![1],
            touched_gpus: vec![gpu_a, gpu_b],
        });
        assert_eq!(
            drain(&mut ctrl),
            vec![ReclaimOutput::GroupClaimed(GroupClaim::Coalesced)]
        );
        assert_eq!(ctrl.group_demand_bytes(gid), 8 << 30);

        // Register waiter on the group; lifting gpu_a alone keeps group alive; lifting gpu_b
        // cancels the group and wakes the waiter.
        ctrl.take(ReclaimInput::RegisterCancelWaiter {
            gpu: gpu_a,
            start_lift_epoch: epoch_a,
            active_group: Some(gid),
        });
        let wid = match drain(&mut ctrl).as_slice() {
            [ReclaimOutput::WaiterRegistered(Some(id))] => *id,
            other => panic!("unexpected outputs: {other:?}"),
        };
        ctrl.take(ReclaimInput::ClearPending { gpu: gpu_a });
        match drain(&mut ctrl).as_slice() {
            [
                ReclaimOutput::PendingCleared {
                    cancelled_regions,
                    all_clear,
                    wake_waiters,
                    ..
                },
            ] => {
                assert!(cancelled_regions.is_empty());
                assert!(!all_clear);
                assert!(wake_waiters.is_empty());
            }
            other => panic!("unexpected outputs: {other:?}"),
        }
        ctrl.take(ReclaimInput::ClearPending { gpu: gpu_b });
        match drain(&mut ctrl).as_slice() {
            [
                ReclaimOutput::PendingCleared {
                    cancelled_regions,
                    all_clear,
                    wake_waiters,
                    ..
                },
            ] => {
                assert_eq!(cancelled_regions.len(), 2);
                assert!(*all_clear);
                assert_eq!(wake_waiters, &vec![wid]);
            }
            other => panic!("unexpected outputs: {other:?}"),
        }

        ctrl.take(ReclaimInput::FinishGroup { gid });
        assert_eq!(
            drain(&mut ctrl),
            vec![ReclaimOutput::GroupFinished {
                reported_peers: Vec::new(),
                interrupted: true,
            }]
        );
    }

    #[test]
    fn clear_pending_with_no_active_reclaim_sets_all_clear_false() {
        let mut ctrl = ReclaimControl::new();
        let gpu = [7u8; 16];
        ctrl.take(ReclaimInput::ClearPending { gpu });
        match drain(&mut ctrl).as_slice() {
            [
                ReclaimOutput::PendingCleared {
                    cancelled_regions,
                    all_clear,
                    wake_waiters,
                    ..
                },
            ] => {
                assert!(cancelled_regions.is_empty());
                assert!(!all_clear);
                assert!(wake_waiters.is_empty());
            }
            other => panic!("unexpected outputs: {other:?}"),
        }
    }

    #[test]
    fn attached_host_close_reopen_and_take_lifecycle() {
        let mut ctrl = ReclaimControl::new();
        ctrl.take(ReclaimInput::BeginClose);
        assert_eq!(drain(&mut ctrl), vec![ReclaimOutput::CloseBegun(None)]);

        ctrl.take(ReclaimInput::UpsertAttachedHost(AttachedHost {
            class: 0,
            name: "host kv 0".to_owned(),
            region_number: 3,
            active_units: 10,
            limit_units: 64,
            unit_bytes: 4096,
        }));
        let _ = drain(&mut ctrl);
        assert!(ctrl.has_attached_hosts());

        ctrl.take(ReclaimInput::BeginClose);
        assert_eq!(drain(&mut ctrl), vec![ReclaimOutput::CloseBegun(Some(0))]);
        assert!(ctrl.is_closing(0));

        // Reopen cancels close and returns class 0.
        ctrl.take(ReclaimInput::ReopenHosts);
        assert_eq!(
            drain(&mut ctrl),
            vec![ReclaimOutput::HostsReopened(vec![0])]
        );
        assert!(!ctrl.is_closing(0));

        // Next close gets monotonic number 1; TakeAttachedHosts clears closing & hosts.
        ctrl.take(ReclaimInput::BeginClose);
        assert_eq!(drain(&mut ctrl), vec![ReclaimOutput::CloseBegun(Some(1))]);
        ctrl.take(ReclaimInput::TakeAttachedHosts);
        match drain(&mut ctrl).as_slice() {
            [ReclaimOutput::AttachedHostsTaken(hosts)] => assert_eq!(hosts.len(), 1),
            other => panic!("unexpected outputs: {other:?}"),
        }
        assert!(!ctrl.has_attached_hosts());
        assert!(!ctrl.is_closing(1));
    }
}

//! The leaving epoch's engine head in an update's request-granular hand over of device memory
//! (the Storage Server protocol's release plans: `Event::DescribeRelease`, `Event::Release`,
//! `Event::Hand`, `Event::LiftReclaim`).
//!
//! Device memory is unified and used up in the steady state, so every byte the new epoch of a
//! deployment asks for during an update comes from the epoch that leaves. The Storage Server
//! decides each such demand (`hlse_core::device_storage::handover`): it asks the leaving epoch for
//! a release plan of the GPU, grants the demand from the free quota and the leading objects of the
//! plan that nobody holds, or has the leaving epoch hand over the first request that holds the
//! next object, or refuses with the exact shortfall. The head carries out the three commands:
//!
//! - **The plan** ([`describe_release`]). The objects are the tail segments of the epoch's KV
//!   regions on the GPU, from each region's tail toward its head, the only order a region gives
//!   memory back in: each region's segments form one release chain, which the region's number
//!   names, so a region's held segment holds back only that region's segments. A segment shared
//!   with the other epoch frees no byte of this epoch's and is not listed, nor is segment 0. Each object states the bytes it frees on the GPU and the
//!   requests that hold a page of it (`crate::scheduler::Message::Holders`); the regions' tails
//!   are merged by taking, each time, the region tail with the fewest holders. A plan lists
//!   objects until they cover the demand; a later plan starts with the objects that remain and
//!   appends more, and it is `complete` once it lists every segment the epoch can release before
//!   it retires. Each region is fenced at its lowest planned segment
//!   (`crate::scheduler::Message::Fence`), so no planned object gains a holder.
//! - **The writable half of a dual arena** ([`Writable`]). The read-only half of a dual arena is
//!   planned like any region, but the writable half maps (borrows) some of its handles, and the
//!   rank's dual pool releases no handle of the read-only half while the writable half maps any
//!   (its `BorrowedByPeer` rule). The writable half's slots form a stack that gives handles back
//!   only from its top, so it returns its borrowed handles by unmapping every slot from its
//!   lowest borrowed slot (the floor) on, and every page that lies there must leave first. The
//!   owners of those pages therefore hold the first object the plan lists of the read-only half,
//!   beside the requests that hold that segment itself; the chain of the region keeps every later
//!   object of it behind. While a plan holds an object of the read-only half, the writable half
//!   is fenced at its floor (at the end of what it maps when it borrows nothing), so the return
//!   gains no holder. When no page lies past the floor, the borrowed handles are given back at
//!   once and nothing waits on the writable half.
//! - **A release** ([`release`]). The named objects of a region form its planned tail from some
//!   segment on, and no request holds them any more. Their cached blocks no request holds are
//!   demoted to the switch's host memory, the region is bounded at the first released segment,
//!   which it reaches once the pool's shrink evicted them, and the segments are withdrawn and
//!   released on every rank. A dual arena's writable half first gives its borrowed handles back:
//!   its cached blocks past the floor are demoted the same way, it is bounded at the floor, its
//!   slots from the floor on are unmapped and its own handles among them mapped again below.
//! - **A hand over** ([`hand`]). The scheduler that holds the request stops it at a step
//!   boundary and lends it; the switch's host region grows by exactly the host units its lent
//!   owner's pages and unhosted blocks take; the pool swaps the lent owner out to the host; the
//!   demanding epoch's import reads the request from there once it serves. The request then holds
//!   nothing in this epoch's device memory.
//!
//! Every command is answered with `Request::CommandDone`, or with `Request::ReclaimFailed` and
//! the cause when it fails, so no demand waits on an answer that never comes. No wait here has a
//! deadline: each waits for a scheduler or the pool to carry out what was asked, none for the
//! other epoch to advance.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::sync::{Arc, Condvar, Mutex};

use anyhow::{Context as _, Result, anyhow, bail};
use crossbeam_channel::Sender;
use proto::config::EngineConfig;
use service::lock;
use storage::protocol::{Holder, ReleaseStep, RequestKey};
use storage::runtime::GroupId;

use super::handover_steps::{self, StepObject};
use super::reclaim::{self, HostContext, HostReservations, ReclaimState, reserve_switch_host_for};
use crate::process::topology::binding::{Restructuring, WeightBinding};
use crate::process::updates::epoch::{self, ask, receive, stopped};
use crate::scheduler::{BoundMode, Bounded, Handed, Message, SegmentHolders};
use crate::storage::client::StorageClient;
use crate::storage::pool::info::DualLayout;

/// The buffer pool runtime interface version that adds `Request::SwapOut` (queue-pair record 29):
/// a hand over swaps the lent owner's blocks out to the host only in a session of this version or
/// a later one.
const SWAP_OUT: u32 = 22;

/// The buffer pool runtime interface version that adds `Request::SwapOut::reservations` (queue-pair
/// record 32): a swap-out that names host reservations requires this version or a later one.
const RESERVED_SWAP_OUT: u32 = 23;

/// The engine's parts a hand over command reads.
pub(crate) struct Parts<'a> {
    pub(crate) background: &'a platform::Background,
    pub(crate) schedulers: &'a [Sender<Message>],
    pub(crate) head: &'a StorageClient,
    pub(crate) binding: &'a WeightBinding,
    pub(crate) switch_host: &'a Mutex<ReclaimState>,
    pub(crate) config: &'a EngineConfig,
    pub(crate) plans: &'a Mutex<Plans>,
}

/// The release plans the head stated, by GPU.
#[derive(Default)]
pub(crate) struct Plans {
    gpus: HashMap<[u8; 16], GpuPlan>,
    /// GPUs with an active or in-flight release plan (`describe_release` entered through `lift` /
    /// `end_switch`). Checked alongside `ReclaimState::has_active_reclaim` for whole-epoch gates
    /// (`GrowRound`, `on_lift_reclaim` lift deferral).
    active: BTreeSet<[u8; 16]>,
    /// GPUs currently inside `describe_release` (between entry and plan commit/cancel), mapped to
    /// the exact KV region numbers touching that GPU (`None` only in rankless test harnesses where
    /// `groups_on_gpu` is empty, acting as a conservative wildcard).
    planning: HashMap<[u8; 16], Option<BTreeSet<u8>>>,
    /// Per-region fences installed by handover planning: `fenced_region -> (scheduler_idx,
    /// owner_regions)` where `owner_regions` are the planned region numbers whose active release
    /// plan requires the fence (itself for a planned region, and/or its paired `kv_ro` for a
    /// peer-borrowed `kv_rw` hole fence). Once every `owner_region` has zero unreleased planned
    /// objects, zero in-flight `planning`, and zero active `tail_gate` work, the fence is lifted
    /// immediately via `Message::Fence(fenced_region, Vec::new())` without waiting for unrelated
    /// GPUs of the epoch to finish or lift.
    fenced: BTreeMap<u8, (usize, BTreeSet<u8>)>,
    /// Per-group plan/release locks (`GroupId` -> `Arc<Mutex<()>>`), acquired in strict ascending
    /// `GroupId` order so GPUs belonging to disjoint worker groups (e.g. DP4 / DEP4) state and
    /// release their plans concurrently while GPUs sharing a region still serialize its bounds,
    /// withdrawals, and releases cleanly.
    releasing: BTreeMap<GroupId, Arc<Mutex<()>>>,
    /// Fallback lock for rankless test harnesses whose GPU group set is empty.
    releasing_all: Arc<Mutex<()>>,
    /// The requests handed over while the epoch leaves: none holds anything in a plan's objects
    /// any more, so no plan names them, including one stated while the hand over ended.
    handed: BTreeSet<RequestKey>,
    /// Coordinates per-region tail demotion/compaction (`describe_release`) and tail releases
    /// (`release`) outside `releasing_locks` (`_serial`) so multi-second host-memory registration
    /// and GPU tail compaction never hold `_serial` or supersede each other on shared regions.
    tail_gate: Arc<RegionTailGate>,
}

/// Per-region tail operation coordinated by [`RegionTailGate`] outside `releasing_locks`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RegionTailOp {
    /// `describe_release` is demoting unheld blocks and compacting live tail pages to `kept` units.
    Compacting { kept: u32 },
    /// `release` is executing `release_tail` for this region.
    Releasing,
}

/// Outcome of requesting tail compaction on a region via [`RegionTailGate::begin_compaction`].
enum CompactionSlot {
    /// This caller holds the exclusive compaction guard and must run `demote_unheld` +
    /// `BoundMode::Compact`, then call [`RegionTailGuard::mark_done`] on success.
    Run(RegionTailGuard),
    /// A sibling compaction on the same region just completed to `<= kept` units; no duplicate
    /// compaction is needed.
    Coalesced,
    /// A concurrent release finished or an earlier compaction aborted before reaching `kept`;
    /// re-read region state under `_serial` without marking the region already compacted.
    Retry,
    /// A wire-later `Event::LiftReclaim` superseded this GPU's `DescribeRelease` while waiting.
    Cancelled,
}

/// Per-region gate serializing conflicting tail operations (`DemoteUnheld` / `Bound`) on the same
/// region while keeping `releasing_locks` (`_serial`) completely unheld across slow host/GPU I/O,
/// and tracking in-flight deferred release RPCs (`finishing`) plus per-GPU wire-order lift
/// cancellation (`wire_seq` / `lifted_seq`).
///
/// Lock order is strictly acyclic (`RegionTailGate::state` is a pure leaf mutex):
/// - `describe_release` drops `_serial` before entering [`Self::wait_finishing_unless`] or
///   [`Self::begin_compaction`] and drops the returned guard before re-acquiring `_serial`.
/// - `release` acquires [`Self::begin_releasing`] atomically for all its target regions BEFORE
///   acquiring `_serial`, transitions to [`RegionFinishGuard`] via
///   [`RegionTailGuard::into_finishing`] after dropping `_serial`, drops its own
///   [`RegionFinishGuard`] after `pending_releases.finish()`, and calls [`Self::wait_finishing`]
///   with no locks held before reporting `CommandDone`.
#[derive(Default)]
struct RegionTailGate {
    state: Mutex<RegionTailState>,
    done: Condvar,
}

#[derive(Default)]
struct RegionTailState {
    ops: HashMap<u8, RegionTailOp>,
    /// Count of in-flight deferred release batches (`pending_releases.finish()`) per region whose
    /// segments have left the local table (`RegionTailOp::Releasing` already released) but whose
    /// Storage Server release RPCs have not yet completed.
    finishing: HashMap<u8, usize>,
    /// Generation counter + `(kept, succeeded)` of the most recent finished compaction per region.
    last_compaction: HashMap<u8, (u64, u32, bool)>,
    next_gen: u64,
    /// Monotonic wire-arrival sequence shared across `DescribeRelease` and `LiftReclaim` events
    /// processed by `EpochLoop` in strict per-GPU FIFO order.
    wire_seq: u64,
    /// Highest `wire_seq` at which `Event::LiftReclaim` arrived for each GPU.
    lifted_seq: HashMap<[u8; 16], u64>,
    /// Whether this epoch has entered orderly shutdown (`SIGTERM` / `StopEpoch` / `Shutdown`):
    /// wakes and cancels every parked handover waiter immediately so shutdown never blocks or
    /// executes stale RPCs against closing peers.
    shutting_down: bool,
}

impl RegionTailState {
    fn is_lifted_after(&self, gpu: [u8; 16], describe_seq: u64) -> bool {
        self.lifted_seq
            .get(&gpu)
            .is_some_and(|&lifted| lifted > describe_seq)
    }

    fn is_cancelled(&self, cancel: Option<([u8; 16], u64)>) -> bool {
        self.shutting_down || cancel.is_some_and(|(gpu, seq)| self.is_lifted_after(gpu, seq))
    }

    fn any_finishing(&self, regions: &[u8]) -> bool {
        regions
            .iter()
            .any(|region| self.finishing.get(region).copied().unwrap_or(0) > 0)
    }
}

/// RAII release guard for active entries registered in [`RegionTailGate`].
struct RegionTailGuard {
    gate: Arc<RegionTailGate>,
    regions: Vec<u8>,
    compacting_kept: Option<u32>,
    succeeded: bool,
}

/// RAII guard keeping `RegionTailState::finishing` incremented for every region with detached
/// segments currently running `pending_releases.finish()` outside `RegionTailOp::Releasing` and
/// `_serial`.
struct RegionFinishGuard {
    gate: Arc<RegionTailGate>,
    regions: Vec<u8>,
}

impl Drop for RegionFinishGuard {
    fn drop(&mut self) {
        if self.regions.is_empty() {
            return;
        }
        let mut state = self
            .gate
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        for &region in &self.regions {
            if let Some(count) = state.finishing.get_mut(&region) {
                if *count <= 1 {
                    state.finishing.remove(&region);
                } else {
                    *count -= 1;
                }
            }
        }
        self.gate.done.notify_all();
    }
}

impl RegionTailGuard {
    /// Marks a compaction guard as having completed successfully so waiting sibling GPUs with
    /// `kept >= active_kept` coalesce without running duplicate compaction.
    fn mark_done(&mut self) {
        self.succeeded = true;
    }

    /// Atomically releases `RegionTailOp::Releasing` for this guard's regions and registers
    /// `finishing` counts for `finishing_regions` under a single mutex acquisition, leaving zero
    /// window where a sibling GPU can observe detached segments without seeing the in-flight
    /// deferred release barrier.
    fn into_finishing(mut self, finishing_regions: &[u8]) -> RegionFinishGuard {
        let releasing = std::mem::take(&mut self.regions);
        let unique_finishing: Vec<u8> = finishing_regions
            .iter()
            .copied()
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect();
        if !releasing.is_empty() || !unique_finishing.is_empty() {
            let mut state = self
                .gate
                .state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            for region in releasing {
                state.ops.remove(&region);
            }
            for &region in &unique_finishing {
                *state.finishing.entry(region).or_insert(0) += 1;
            }
            self.gate.done.notify_all();
        }
        RegionFinishGuard {
            gate: Arc::clone(&self.gate),
            regions: unique_finishing,
        }
    }
}

impl Drop for RegionTailGuard {
    fn drop(&mut self) {
        if self.regions.is_empty() {
            return;
        }
        let mut state = self
            .gate
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        for &region in &self.regions {
            state.ops.remove(&region);
            if let Some(kept) = self.compacting_kept {
                state.next_gen = state.next_gen.wrapping_add(1);
                let generation = state.next_gen;
                state
                    .last_compaction
                    .insert(region, (generation, kept, self.succeeded));
            }
        }
        self.gate.done.notify_all();
    }
}

impl RegionTailGate {
    /// Stamps a newly arrived `Event::DescribeRelease` with a monotonic wire-order sequence.
    fn record_describe(&self) -> u64 {
        let mut state = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        state.wire_seq = state.wire_seq.saturating_add(1);
        state.wire_seq
    }

    /// Records a wire-ordered `Event::LiftReclaim` for `gpu` and wakes any `describe_release`
    /// parked on this gate so superseded compactions or finishing waits exit immediately.
    fn record_lift(&self, gpu: [u8; 16]) {
        let mut state = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        state.wire_seq = state.wire_seq.saturating_add(1);
        let seq = state.wire_seq;
        state.lifted_seq.insert(gpu, seq);
        self.done.notify_all();
    }

    /// Marks that this epoch entered orderly shutdown and wakes every waiter parked on this gate.
    fn record_shutdown(&self) {
        let mut state = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        state.shutting_down = true;
        self.done.notify_all();
    }

    /// Whether this epoch has entered orderly shutdown.
    fn is_shutting_down(&self) -> bool {
        self.state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .shutting_down
    }

    /// Whether a wire-later `Event::LiftReclaim` arrived for `gpu` after `describe_seq`.
    fn is_lifted_after(&self, gpu: [u8; 16], describe_seq: u64) -> bool {
        let state = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        state.is_lifted_after(gpu, describe_seq)
    }

    /// Fast check for whether any region in `regions` has an in-flight deferred release batch.
    fn any_finishing(&self, regions: &[u8]) -> bool {
        if regions.is_empty() {
            return false;
        }
        let state = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        state.any_finishing(regions)
    }

    /// Whether any region in `regions` currently has an active compaction/release op or an
    /// in-flight deferred release batch.
    fn is_busy_for(&self, regions: &[u8]) -> bool {
        if regions.is_empty() {
            return false;
        }
        let state = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        regions.iter().any(|region| state.ops.contains_key(region)) || state.any_finishing(regions)
    }

    /// Blocks until every region in `regions` has finished its in-flight deferred release RPCs,
    /// returning `false` immediately if orderly epoch shutdown begins.
    /// Must be called with no `RegionTailGuard`, `RegionFinishGuard`, or `_serial` held.
    fn wait_finishing(&self, regions: &[u8]) -> bool {
        if regions.is_empty() {
            return !self.is_shutting_down();
        }
        let mut state = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        loop {
            if state.shutting_down {
                return false;
            }
            if !state.any_finishing(regions) {
                return true;
            }
            state = self
                .done
                .wait(state)
                .unwrap_or_else(std::sync::PoisonError::into_inner);
        }
    }

    /// Blocks until every region in `regions` has finished its in-flight deferred release RPCs,
    /// returning `false` immediately if orderly shutdown or a wire-later `Event::LiftReclaim`
    /// superseded `cancel`.
    fn wait_finishing_unless(&self, regions: &[u8], cancel: Option<([u8; 16], u64)>) -> bool {
        let mut state = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        loop {
            if state.is_cancelled(cancel) {
                return false;
            }
            if !state.any_finishing(regions) {
                return true;
            }
            state = self
                .done
                .wait(state)
                .unwrap_or_else(std::sync::PoisonError::into_inner);
        }
    }

    /// Claims exclusive tail compaction of `region` down to `kept` units, coalesces behind an
    /// already running compaction / release on `region`, or returns [`CompactionSlot::Cancelled`]
    /// if orderly shutdown or a wire-later `Event::LiftReclaim` superseded `cancel`.
    fn begin_compaction(
        self: &Arc<Self>,
        region: u8,
        kept: u32,
        cancel: Option<([u8; 16], u64)>,
    ) -> CompactionSlot {
        let mut state = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        loop {
            if state.is_cancelled(cancel) {
                return CompactionSlot::Cancelled;
            }
            match state.ops.get(&region).copied() {
                Some(RegionTailOp::Compacting { .. }) => {
                    let prev_gen = state.last_compaction.get(&region).map(|&(g, _, _)| g);
                    while matches!(
                        state.ops.get(&region),
                        Some(RegionTailOp::Compacting { .. })
                    ) {
                        if state.is_cancelled(cancel) {
                            return CompactionSlot::Cancelled;
                        }
                        state = self
                            .done
                            .wait(state)
                            .unwrap_or_else(std::sync::PoisonError::into_inner);
                    }
                    if state.is_cancelled(cancel) {
                        return CompactionSlot::Cancelled;
                    }
                    if let Some(&(generation, completed_kept, succeeded)) =
                        state.last_compaction.get(&region)
                        && Some(generation) != prev_gen
                        && succeeded
                        && completed_kept <= kept
                    {
                        return CompactionSlot::Coalesced;
                    }
                }
                Some(RegionTailOp::Releasing) => {
                    while matches!(state.ops.get(&region), Some(RegionTailOp::Releasing)) {
                        if state.is_cancelled(cancel) {
                            return CompactionSlot::Cancelled;
                        }
                        state = self
                            .done
                            .wait(state)
                            .unwrap_or_else(std::sync::PoisonError::into_inner);
                    }
                    if state.is_cancelled(cancel) {
                        return CompactionSlot::Cancelled;
                    }
                    return CompactionSlot::Retry;
                }
                None => {
                    state.ops.insert(region, RegionTailOp::Compacting { kept });
                    return CompactionSlot::Run(RegionTailGuard {
                        gate: Arc::clone(self),
                        regions: vec![region],
                        compacting_kept: Some(kept),
                        succeeded: false,
                    });
                }
            }
        }
    }

    /// Atomically claims `RegionTailOp::Releasing` for every region in `regions` once no
    /// compaction or release is active on any of them, returning `None` if orderly epoch shutdown
    /// has begun.
    fn begin_releasing(self: &Arc<Self>, regions: &[u8]) -> Option<RegionTailGuard> {
        let unique: Vec<u8> = regions
            .iter()
            .copied()
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect();
        let mut state = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if state.shutting_down {
            return None;
        }
        if unique.is_empty() {
            return Some(RegionTailGuard {
                gate: Arc::clone(self),
                regions: Vec::new(),
                compacting_kept: None,
                succeeded: false,
            });
        }
        while unique.iter().any(|region| state.ops.contains_key(region)) {
            if state.shutting_down {
                return None;
            }
            state = self
                .done
                .wait(state)
                .unwrap_or_else(std::sync::PoisonError::into_inner);
        }
        if state.shutting_down {
            return None;
        }
        for &region in &unique {
            state.ops.insert(region, RegionTailOp::Releasing);
        }
        Some(RegionTailGuard {
            gate: Arc::clone(self),
            regions: unique,
            compacting_kept: None,
            succeeded: false,
        })
    }
}

impl Plans {
    /// Whether any GPU on this epoch has an active or in-flight handover release plan.
    pub(crate) fn is_active(&self) -> bool {
        !self.planning.is_empty() || !self.active.is_empty() || !self.gpus.is_empty()
    }

    /// Whether any region in `regions` is currently governed by an in-flight `describe_release`,
    /// an unreleased planned object, an active `RegionTailGate` op/finishing batch, or an
    /// unscoped active-plan marker.
    ///
    /// Scopes `ExpandArena` suppression strictly to regions actually under an active handover
    /// plan so disjoint worker groups (e.g. DP4 / DEP4 decode GPUs) are never starved while
    /// sibling GPUs finish their own tail offloads or releases.
    pub(crate) fn is_active_for_regions(&self, regions: &[u8]) -> bool {
        if regions.is_empty() {
            return self.is_active();
        }
        if self.has_unscoped_active_gpu() {
            return true;
        }
        if regions
            .iter()
            .any(|&region| self.region_has_active_plan(region))
        {
            return true;
        }
        for &region in regions {
            if let Some((_, owners)) = self.fenced.get(&region)
                && owners
                    .iter()
                    .any(|&owner| self.region_has_active_plan(owner))
            {
                return true;
            }
        }
        false
    }

    /// Whether `self.active` holds a GPU that is tracked in neither `self.planning` nor
    /// `self.gpus` (e.g. unit tests registering synthetic GPU plans via `insert_active_for_test`).
    fn has_unscoped_active_gpu(&self) -> bool {
        self.active
            .iter()
            .any(|gpu| !self.planning.contains_key(gpu) && !self.gpus.contains_key(gpu))
    }

    /// Whether `region` is covered by any in-flight `describe_release`, any unreleased object in
    /// any GPU's committed `GpuPlan`, or any active `tail_gate` compaction/release/finishing op.
    fn region_has_active_plan(&self, region: u8) -> bool {
        if self.planning.values().any(|scope| {
            scope
                .as_ref()
                .is_none_or(|regions| regions.contains(&region))
        }) {
            return true;
        }
        if self
            .gpus
            .values()
            .any(|plan| plan.objects.iter().any(|object| object.region == region))
        {
            return true;
        }
        self.tail_gate.is_busy_for(&[region])
    }

    /// Records that `fenced_region` (owned by `scheduler`) currently carries a non-empty handover
    /// fence required by planned region `owner_region`.
    fn record_fence(&mut self, fenced_region: u8, scheduler: usize, owner_region: u8) {
        let entry = self
            .fenced
            .entry(fenced_region)
            .or_insert_with(|| (scheduler, BTreeSet::new()));
        entry.0 = scheduler;
        entry.1.insert(owner_region);
    }

    /// Replaces the tracked fence state for `fenced_region` (clearing it when `owners` is empty).
    fn set_fence_owners(
        &mut self,
        fenced_region: u8,
        scheduler: usize,
        owners: impl IntoIterator<Item = u8>,
    ) {
        let set: BTreeSet<u8> = owners.into_iter().collect();
        if set.is_empty() {
            self.fenced.remove(&fenced_region);
        } else {
            self.fenced.insert(fenced_region, (scheduler, set));
        }
    }

    /// Drains and returns `(scheduler, fenced_region)` for every tracked fence whose owning
    /// planned region(s) now have zero in-flight `planning`, zero remaining planned objects, and
    /// zero active `tail_gate` ops/finishing batches.
    fn drain_cleared_fences(&mut self) -> Vec<(usize, u8)> {
        if self.has_unscoped_active_gpu() {
            return Vec::new();
        }
        let mut cleared = Vec::new();
        let regions: Vec<u8> = self.fenced.keys().copied().collect();
        for region in regions {
            let still_needed = self.fenced.get(&region).is_some_and(|(_, owners)| {
                owners
                    .iter()
                    .any(|&owner| self.region_has_active_plan(owner))
            });
            if !still_needed && let Some((scheduler, _)) = self.fenced.remove(&region) {
                cleared.push((scheduler, region));
            }
        }
        cleared
    }

    /// Stamps an arriving `Event::DescribeRelease` in per-GPU wire order so a wire-later
    /// `Event::LiftReclaim` can cancel it without waiting behind slow compaction or host offload.
    pub(crate) fn record_describe(&self) -> u64 {
        self.tail_gate.record_describe()
    }

    /// Records an arriving `Event::LiftReclaim` for `gpu` in wire order and wakes any superseded
    /// `describe_release` parked on `tail_gate`.
    pub(crate) fn record_lift(&self, gpu: [u8; 16]) {
        self.tail_gate.record_lift(gpu);
    }

    /// Records that this epoch entered orderly shutdown and wakes every parked handover waiter on
    /// `tail_gate`.
    pub(crate) fn record_shutdown(&self) {
        self.tail_gate.record_shutdown();
    }

    /// Test helper: marks `gpu` as having an active handover plan.
    #[cfg(test)]
    pub(crate) fn insert_active_for_test(&mut self, gpu: [u8; 16]) {
        self.active.insert(gpu);
    }
}

/// Keeps `gpu` registered in `Plans::planning` (for the duration of `describe_release`) and in
/// `Plans::active` (until committed into `Plans::gpus` or cancelled/errored out).
struct ActivePlanGuard<'a> {
    plans: &'a Mutex<Plans>,
    gpu: [u8; 16],
    committed: bool,
}

impl<'a> ActivePlanGuard<'a> {
    fn enter(plans: &'a Mutex<Plans>, gpu: [u8; 16], regions: Option<BTreeSet<u8>>) -> Self {
        let mut guard = lock(plans);
        guard.active.insert(gpu);
        guard.planning.insert(gpu, regions);
        Self {
            plans,
            gpu,
            committed: false,
        }
    }

    fn commit(&mut self) {
        self.committed = true;
    }
}

impl Drop for ActivePlanGuard<'_> {
    fn drop(&mut self) {
        let mut plans = lock(self.plans);
        plans.planning.remove(&self.gpu);
        if !self.committed && !plans.gpus.contains_key(&self.gpu) {
            plans.active.remove(&self.gpu);
        }
    }
}

/// Computes the exact set of KV region numbers touching `gpu` from local session metadata
/// (`None` only in rankless test harnesses where `groups_on_gpu` is empty).
fn gpu_kv_regions(parts: &Parts<'_>, gpu: [u8; 16]) -> Option<BTreeSet<u8>> {
    let gpu_groups = parts.binding.groups_on_gpu(gpu);
    if gpu_groups.is_empty() {
        return None;
    }
    let (open, opened) = epoch::session(parts.head).ok()?;
    let mut regions = BTreeSet::new();
    for index in epoch::kv_regions(&open) {
        let Some(&(number, _)) = opened.regions.get(index) else {
            continue;
        };
        let groups = epoch::groups_of(&open, index);
        if groups.iter().any(|group| gpu_groups.contains(group)) {
            regions.insert(number);
        }
    }
    Some(regions)
}

/// Lifts every tracked per-region handover fence whose owning planned region(s) are now clear.
fn lift_cleared_fences(schedulers: &[Sender<Message>], cleared: Vec<(usize, u8)>) {
    for (scheduler, region) in cleared {
        if let Some(inbox) = schedulers.get(scheduler) {
            let _ = inbox.send(Message::Fence(region, Vec::new()));
        }
    }
}

/// Returns the sorted ascending plan/release mutexes for the worker groups residing on `gpu`
/// (falling back to the process-wide `releasing_all` mutex only in rankless test harnesses).
fn releasing_locks(parts: &Parts<'_>, gpu: [u8; 16]) -> Vec<Arc<Mutex<()>>> {
    let groups = parts.binding.groups_on_gpu(gpu);
    let mut plans = lock(parts.plans);
    if groups.is_empty() {
        return vec![Arc::clone(&plans.releasing_all)];
    }
    groups
        .into_iter()
        .map(|group| {
            Arc::clone(
                plans
                    .releasing
                    .entry(group)
                    .or_insert_with(|| Arc::new(Mutex::new(()))),
            )
        })
        .collect()
}

/// The plan of one GPU: the objects not yet released, in plan order, and the scheduler that
/// reported each holder.
#[derive(Clone, Default)]
struct GpuPlan {
    /// The regions' tail segments the plan lists.
    objects: Vec<Object>,
    /// The step-page chunks the plan lists (`handover_steps`).
    chunks: Vec<StepObject>,
    /// The names of the objects of `objects` and `chunks` in the order the plan first listed
    /// them: every later plan states the objects that remain in this order.
    order: Vec<u64>,
    holders: HashMap<RequestKey, usize>,
    /// By read-only region of a dual arena: the requests whose pages lie in the writable half
    /// from its floor on ([`Writable`]), which hold the region's first object of the plan.
    returns: BTreeMap<u8, Vec<(RequestKey, bool)>>,
}

impl GpuPlan {
    /// The plan as it is stated, in the order it first listed its objects ([`ordered_steps`]):
    /// each object with the requests that hold it, the first object of a dual arena's read-only
    /// half also with the requests the writable half's return waits for.
    fn steps(&mut self) -> Vec<ReleaseStep> {
        let mut steps = ordered_steps(self);
        let mut seen: BTreeSet<u8> = BTreeSet::new();
        for step in &mut steps {
            // Only a region's tail segments are of a chain; a step-page chunk is of none.
            let Some(region) = step.chain.and_then(|chain| u8::try_from(chain).ok()) else {
                continue;
            };
            if !seen.insert(region) {
                continue;
            }
            for &(request, import) in self.returns.get(&region).into_iter().flatten() {
                if !step.holders.iter().any(|holder| holder.request == request) {
                    step.holders.push(Holder { request, import });
                }
            }
        }
        steps
    }

    /// Every request the plan states as a holder of an object: the holders of its tail segments
    /// and step-page chunks, and the requests the writable halves' returns wait for.
    fn named(&self) -> BTreeSet<RequestKey> {
        self.objects
            .iter()
            .flat_map(|object| object.holders.iter().map(|&(key, _)| key))
            .chain(
                self.chunks
                    .iter()
                    .flat_map(|chunk| chunk.holders().iter().copied()),
            )
            .chain(self.returns.values().flatten().map(|&(key, _)| key))
            .collect()
    }
}

/// One object of a plan: a tail segment of a KV region.
#[derive(Clone, Debug)]
struct Object {
    region: u8,
    segment: usize,
    bytes: u64,
    holders: Vec<(RequestKey, bool)>,
}

impl Object {
    /// The object's name in the protocol: its region's number and its segment's index, the same
    /// on every GPU the region spans.
    fn id(&self) -> u64 {
        object_id(self.region, self.segment)
    }

    /// The object as the plan states it. A region gives memory back from its tail, so its
    /// segments release in one chain, which the region's number names.
    fn step(&self) -> ReleaseStep {
        ReleaseStep {
            object: self.id(),
            bytes: self.bytes,
            chain: Some(u64::from(self.region)),
            holders: self
                .holders
                .iter()
                .map(|&(request, import)| Holder { request, import })
                .collect(),
        }
    }
}

/// The plan's objects as it states them, in the order it first listed them; objects listed for
/// the first time are appended to that order, tail segments before chunks being immaterial since
/// chunks are of no chain.
fn ordered_steps(plan: &mut GpuPlan) -> Vec<ReleaseStep> {
    let present: Vec<u64> = plan
        .objects
        .iter()
        .map(Object::id)
        .chain(plan.chunks.iter().map(StepObject::id))
        .collect();
    plan.order.retain(|id| present.contains(id));
    for id in present {
        if !plan.order.contains(&id) {
            plan.order.push(id);
        }
    }
    plan.order
        .iter()
        .filter_map(|&id| {
            plan.objects
                .iter()
                .find(|object| object.id() == id)
                .map(Object::step)
                .or_else(|| {
                    plan.chunks
                        .iter()
                        .find(|chunk| chunk.id() == id)
                        .map(StepObject::step)
                })
        })
        .collect()
}

fn object_id(region: u8, segment: usize) -> u64 {
    (u64::from(region) << 32) | u64::try_from(segment).unwrap_or(u64::from(u32::MAX))
}

fn object_parts(id: u64) -> (u8, usize) {
    let region = u8::try_from(id >> 32).unwrap_or(u8::MAX);
    let segment = usize::try_from(id & u64::from(u32::MAX)).unwrap_or(usize::MAX);
    (region, segment)
}

/// A KV region of the epoch that spans the GPU, as the session states it now.
struct Region {
    index: usize,
    number: u8,
    name: String,
    scheduler: usize,
    reserved: u32,
    min_segments: usize,
    part_bytes: u64,
    groups: Vec<storage::runtime::GroupId>,
    /// The bytes one unit of the region takes on the GPU.
    unit_bytes: u64,
    /// `(segment, first unit, units)` of each segment the region holds.
    table: Vec<(storage::Segment, u32, u32)>,
    /// The first segment the epoch alone holds from there on to the tail.
    tail_start: usize,
    retained: bool,
    /// Whether this region is a dual arena's epoch-private writable half (`kv_rw`), whose
    /// physical segments are owned by `DualPool(Mutable)` rather than tracked in the Storage
    /// Server's shared segment table.
    unsegmented: bool,
}

impl Region {
    /// The region's byte offset where segment `segment` starts.
    fn start_bytes(&self, segment: usize) -> u64 {
        u64::from(self.kept_units(segment)).saturating_mul(self.part_bytes.max(1))
    }

    /// The units the region keeps when it releases from segment `segment` on.
    fn kept_units(&self, segment: usize) -> u32 {
        self.table
            .get(segment)
            .map_or(0, |&(_, start, _)| start.saturating_sub(self.reserved))
    }

    /// The bytes segment `segment` frees on the GPU.
    fn segment_bytes(&self, segment: usize) -> u64 {
        self.table.get(segment).map_or(0, |&(_, _, units)| {
            u64::from(units).saturating_mul(self.unit_bytes)
        })
    }
}

/// The KV regions of the epoch that span `gpu` and can give segments back.
///
/// When `query_shared` is `true` (release planning), queries the Storage Server's
/// `gpu_reclaim_info` so each segmented region's `tail_start` skips segments shared with another
/// session. Callers executing an already-planned `release` supply `query_shared = false` to avoid
/// redundant cross-host Storage Server RPCs inside `_serial`.
fn regions_on(parts: &Parts<'_>, gpu: [u8; 16], query_shared: bool) -> Result<Vec<Region>> {
    let gpu_groups = parts.binding.groups_on_gpu(gpu);
    let (open, opened) = epoch::session(parts.head)?;
    // Acquire the structural lock for every group spanned by any KV region touching `gpu` in
    // ascending `GroupId` order so `dual_layout` never reads a multi-group region half-locked.
    let mut lock_groups: BTreeSet<GroupId> = gpu_groups.iter().copied().collect();
    for index in epoch::kv_regions(&open) {
        let groups = epoch::groups_of(&open, index);
        if gpu_groups.is_empty() || groups.iter().any(|group| gpu_groups.contains(group)) {
            lock_groups.extend(groups);
        }
    }
    let lock_groups: Vec<GroupId> = lock_groups.into_iter().collect();
    let _held = parts.binding.restructuring_groups(&lock_groups);
    let dual_mutable = epoch::dual_mutable_regions(&open);
    let retained_regions = reclaim::retained_regions(&open);
    let mut regions = Vec::new();
    for index in epoch::kv_regions(&open) {
        let unsegmented = dual_mutable.contains(&index);
        let (Some(stated), Some(&(number, _))) =
            (open.regions.get(index), opened.regions.get(index))
        else {
            continue;
        };
        let groups = epoch::groups_of(&open, index);
        if !gpu_groups.is_empty() && !groups.iter().any(|group| gpu_groups.contains(group)) {
            continue;
        }
        let rooms = parts.binding.device_rooms(&groups, number)?;
        let unit_bytes = if rooms.is_empty() {
            stated.part_bytes
        } else {
            match rooms.iter().find(|(uuid, _, _)| *uuid == gpu) {
                Some(&(_, _, unit_bytes)) => unit_bytes,
                None => continue,
            }
        };
        let mut table =
            epoch::region_segment_table(&open, &opened, parts.binding, index, number, &groups)?;
        let retained = retained_regions.contains(&index);
        let tail_start = if unsegmented {
            // An epoch-private dual writable half (`kv_rw`) owns its physical segments directly in
            // `DualPool(Mutable)` and may also map borrowed `kv_ro` handles. Only contiguous
            // `Mutable`-owned slots below any borrowed tail (`owned_tail_end`) and above any
            // interior borrowed `kv_ro` slot can be detached by `DualPool::detach(Mutable)`
            // without double-counting `kv_ro`'s segments.
            let Some(rw_layout) = parts.binding.dual_layout(&groups, number)? else {
                continue;
            };
            let owned_tail_end = rw_layout.mapped.saturating_sub(rw_layout.borrowed_tail) as usize;
            table.truncate(owned_tail_end);
            let interior_borrowed_end = parts
                .binding
                .dual_layout(&groups, rw_layout.peer_region)?
                .map_or(0, |ro_layout| {
                    ro_layout
                        .borrowed_slots()
                        .iter()
                        .copied()
                        .filter(|&slot| (slot as usize) < owned_tail_end)
                        .map(|slot| (slot as usize).saturating_add(1))
                        .max()
                        .unwrap_or(0)
                });
            // Keep at least `peer_borrowed` owned handles intact per `DualPool::detach`'s
            // `MutablePeerPreserved` invariant.
            let mapped_owned_cap = rw_layout
                .owned
                .saturating_sub(rw_layout.peer_borrowed)
                .saturating_sub(rw_layout.parked_owned) as usize;
            let peer_floor = owned_tail_end.saturating_sub(mapped_owned_cap);
            interior_borrowed_end.max(peer_floor).max(1)
        } else {
            1
        };
        if table.len() <= 1 {
            continue;
        }
        regions.push(Region {
            index,
            number,
            name: stated.name.clone(),
            scheduler: epoch::scheduler_of(&open, &opened, number)?,
            reserved: stated.reserved,
            min_segments: epoch::min_live_segments(&open, index),
            part_bytes: stated.part_bytes,
            groups,
            unit_bytes,
            table,
            tail_start,
            retained,
            unsegmented,
        });
    }
    drop(_held);
    // Query `gpu_reclaim_info` after `device_rooms` has populated remote `peer_gpus` so even a
    // cold first call on a remote GPU routes to that peer's Storage Server for shared segments.
    if query_shared && regions.iter().any(|region| !region.unsegmented) {
        let shared =
            reclaim::gpu_reclaim_info(parts.head, parts.binding, gpu)?.shared_cache_segments;
        for region in &mut regions {
            if !region.unsegmented {
                region.tail_start = reclaim::unshared_tail_start(&region.table, &shared);
            }
        }
    }
    Ok(regions)
}

/// The writable half of the dual arena whose read-only half is a region of the plan, as the
/// rank's dual pool states it now.
///
/// The writable half's slots map handles as a stack: it gives a handle back only by unmapping
/// every slot from that handle's on. The read-only half releases no handle while the writable half
/// maps one of its handles (the dual pool's `BorrowedByPeer` rule), so the read-only half's first
/// release needs the writable half to unmap every slot from its lowest borrowed slot (its floor)
/// on, and every page that lies there to leave first.
struct Writable {
    /// The writable half's region number, which its scheduler's arena also carries.
    region: u8,
    /// Its name at the Storage Server, which resolves its pages to cached blocks by address.
    name: String,
    /// The scheduler that places its pages.
    scheduler: usize,
    /// Its reserved units, which lie below the units of its first slot.
    reserved: u32,
    /// The bytes of one of its units: its scheduler's allocator states places in them.
    part_bytes: u64,
    /// The dual pool's layout as the read-only half sees it: `peer_*` are the writable half's.
    layout: DualLayout,
}

impl Writable {
    /// The writable half's units below its slot `slot`.
    fn units_below(&self, slot: u32) -> u32 {
        slot.saturating_mul(self.layout.seg_units)
            .saturating_sub(self.reserved)
    }

    /// The byte offset in the writable half's arena where slot `slot` starts.
    fn slot_bytes(&self, slot: u32) -> u64 {
        u64::from(self.units_below(slot)).saturating_mul(self.part_bytes)
    }

    /// The writable half's units below its floor (lowest borrowed slot).
    fn floor_units(&self) -> u32 {
        self.units_below(self.layout.peer_borrowed_floor.min(self.layout.peer_mapped))
    }

    /// Byte ranges `[start, end)` of every slot the writable half currently borrows from the
    /// read-only half.
    fn borrowed_ranges(&self) -> Vec<(u64, u64)> {
        self.layout
            .borrowed_slots()
            .iter()
            .map(|&slot| {
                (
                    self.slot_bytes(slot),
                    self.slot_bytes(slot.saturating_add(1)),
                )
            })
            .filter(|&(start, end)| start < end)
            .collect()
    }

    /// Relocation windows `(src_start, src_end, shift)` for every peer-owned slot at or above
    /// `L' = peer_mapped - peer_borrowed` that `DualPoolInput::Relocate` will alias into a
    /// borrowed hole below `L'`.
    fn mover_windows(&self) -> Vec<(u64, u64, u64)> {
        let seg_bytes = u64::from(self.layout.seg_units).saturating_mul(self.part_bytes);
        self.layout
            .relocation_aliases()
            .iter()
            .map(|&(src_slot, dst_slot)| {
                let start = self.slot_bytes(src_slot);
                let end = self.slot_bytes(src_slot.saturating_add(1));
                let shift = u64::from(src_slot.saturating_sub(dst_slot)).saturating_mul(seg_bytes);
                (start, end, shift)
            })
            .filter(|&(start, end, _)| start < end)
            .collect()
    }

    /// Byte ranges fenced on the writable half while a plan holds an object of the read-only half:
    /// every borrowed slot range (plus any non-relocatable reserved prefix of a mover targeting
    /// slot 0 when `reserved > 0`), and `[mapped_bytes, u64::MAX)` so a handle borrowed meanwhile
    /// holds no page when the read-only half releases. Owned slots remain open to new pages.
    fn fence_ranges(&self) -> Vec<(u64, u64)> {
        let mut ranges = self.borrowed_ranges();
        if self.reserved > 0 {
            let reserved_bytes = u64::from(self.reserved).saturating_mul(self.part_bytes);
            for &(src_slot, dst_slot) in self.layout.relocation_aliases() {
                if dst_slot == 0 {
                    let start = self.slot_bytes(src_slot);
                    let end = start
                        .saturating_add(reserved_bytes)
                        .min(self.slot_bytes(src_slot.saturating_add(1)));
                    if start < end {
                        ranges.push((start, end));
                    }
                }
            }
        }
        ranges.push((self.slot_bytes(self.layout.peer_mapped), u64::MAX));
        ranges
    }

    /// The scheduler's inbox of the writable half.
    fn inbox<'a>(&self, parts: &'a Parts<'_>) -> Result<&'a Sender<Message>> {
        parts
            .schedulers
            .get(self.scheduler)
            .ok_or_else(|| stopped(self.scheduler))
    }
}

/// The writable half of `region`'s dual arena, or `None` when `region` is no dual arena's
/// read-only half.
///
/// Requires the caller to hold [`Restructuring`] for `region.groups` so cross-rank and cross-host
/// `dual_layout` snapshots never observe a mid-flight peer grow, shrink, or park.
fn writable_of(
    parts: &Parts<'_>,
    _held: &Restructuring<'_>,
    region: &Region,
) -> Result<Option<Writable>> {
    if region.unsegmented {
        return Ok(None);
    }
    let Some(layout) = parts.binding.dual_layout(&region.groups, region.number)? else {
        return Ok(None);
    };
    if layout.seg_units == 0 {
        return Ok(None);
    }
    let (open, opened) = epoch::session(parts.head)?;
    let Some(stated) = opened
        .regions
        .iter()
        .position(|&(number, _)| number == layout.peer_region)
        .and_then(|index| open.regions.get(index))
    else {
        return Ok(None);
    };
    Ok(Some(Writable {
        region: layout.peer_region,
        name: stated.name.clone(),
        scheduler: epoch::scheduler_of(&open, &opened, layout.peer_region)?,
        reserved: stated.reserved,
        part_bytes: stated.part_bytes.max(1),
        layout,
    }))
}

/// Gives back, under the structural lock `held`, every handle of `region` that the writable half
/// `writable` of its dual arena borrows (the dual arena's peer return,
/// `epoch::return_peer_borrowed_tail`): the writable half's slots from its floor on are unmapped,
/// and its own handles among them are mapped again from the floor on. The return waits for no
/// request: it gives back only when no running request's page lies past the floor, and answers
/// what it found otherwise.
fn give_back(
    parts: &Parts<'_>,
    held: &mut Restructuring<'_>,
    region: &Region,
    writable: &Writable,
) -> Result<epoch::PeerTailReturn> {
    let never = || false;
    let target = epoch::PeerReturnTarget {
        index: region.index,
        region: region.number,
        reserved: region.reserved,
        unsegmented: false,
        name: &region.name,
        scheduler: region.scheduler,
        part_bytes: region.part_bytes,
        groups: &region.groups,
        info: writable.layout.clone(),
    };
    // Every borrowed handle is returned via three-phase page relocation: peer-owned handles and
    // their live pages stay in place while borrowed holes are parked and movers alias into them.
    let options = epoch::PeerReturnOptions {
        protect_writable: false,
        restore_writable_headroom: true,
        allow_partial_park: false,
        relocate: true,
        is_cancelled: &never,
        wait: epoch::TailWait::Immediate,
    };
    epoch::return_peer_borrowed_tail(
        parts.background,
        parts.schedulers,
        parts.head,
        parts.binding,
        held,
        &target,
        options,
    )
}

/// Gives back now the handles of `region` the writable half of its dual arena borrows when no
/// page blocks relocation (no page in borrowed slots and no non-relocatable/fixed page in mover
/// slots), so no request holds the return. Returns whether the dual pool's layout changed.
fn return_unheld(parts: &Parts<'_>, region: &Region) -> Result<bool> {
    let mut held = parts.binding.restructuring_groups(&region.groups);
    let Some(writable) = writable_of(parts, &held, region)? else {
        return Ok(false);
    };
    if writable.layout.peer_borrowed == 0 {
        return Ok(false);
    }
    let borrowed = writable.borrowed_ranges();
    let movers = writable.mover_windows();
    let pages = ask_one(writable.inbox(parts)?, writable.scheduler, |reply| {
        Message::RelocatePages {
            region: writable.region,
            borrowed: borrowed.clone(),
            movers: movers.clone(),
            reply,
        }
    })?;
    if !pages.offsets.is_empty() {
        return Ok(false);
    }
    Ok(matches!(
        give_back(parts, &mut held, region, &writable)?,
        epoch::PeerTailReturn::Ready { parked, .. } if parked > 0
    ))
}

/// Before `describe_release` fences a dual-arena `kv_ro` region (`region`), satisfies any active
/// per-size-class `writable_next_block_places` slot deficit on its paired `kv_rw` via the
/// scheduler's `DualExpandPolicy` so `kv_rw` does not enter a multi-second handover fence with
/// zero free slots in a large slab class (such as 64 MiB recurrent state) and trigger boundary
/// preemptions. Returns whether `kv_rw` expanded and `regions_on` must be refreshed.
fn provision_dual_writable(parts: &Parts<'_>, region: &Region) -> Result<bool> {
    if region.unsegmented {
        return Ok(false);
    }
    let writable_sched = {
        let held = parts.binding.restructuring_groups(&region.groups);
        writable_of(parts, &held, region)?.map(|w| w.scheduler)
    };
    let Some(scheduler) = writable_sched else {
        return Ok(false);
    };
    let inbox = parts
        .schedulers
        .get(scheduler)
        .ok_or_else(|| stopped(scheduler))?;
    let Some((target, donor, units, flight_id)) = ask_one(inbox, scheduler, |reply| {
        Message::ProvisionDualWritable(region.number, reply)
    })?
    else {
        return Ok(false);
    };
    epoch::expand_arena(
        parts.background,
        inbox,
        parts.head,
        parts.binding,
        true,
        epoch::ExpandRequest {
            target,
            donor,
            units,
            flight_id,
        },
    )?;
    Ok(true)
}

/// Fences the writable half of `region`'s dual arena ([`Writable::fence_ranges`]) and reads the
/// requests whose pages block relocation: pages overlapping borrowed slots, plus fixed or
/// non-relocatable pages in mover slots. Returns `(tier1_fence, blocked_holders)` where
/// `tier1_fence` carries the writable peer's `(region, fence_ranges)` whenever `region` is a dual
/// arena's read-only half and `blocked_holders` is `None` when its writable half borrows none of
/// its handles.
///
/// The hole fence is sent under the structural lock the layout is read under: a handle the
/// writable half borrows after the read is mapped only once the fence stands in its scheduler, so
/// no page lands in any borrowed hole or past the mapped end, while owned slots stay usable.
#[allow(clippy::type_complexity)]
fn fence_writable(
    parts: &Parts<'_>,
    region: &Region,
    rw_tail_floors: &BTreeMap<u8, u64>,
) -> Result<(
    Option<(u8, Vec<(u64, u64)>)>,
    Option<(usize, SegmentHolders)>,
)> {
    let (writable, tier1_fence) = {
        let held = parts.binding.restructuring_groups(&region.groups);
        let Some(writable) = writable_of(parts, &held, region)? else {
            return Ok((None, None));
        };
        let fence_ranges = writable.fence_ranges();
        let mut ranges = fence_ranges.clone();
        if let Some(&tail_start) = rw_tail_floors.get(&writable.region) {
            ranges.push((tail_start, u64::MAX));
        }
        writable
            .inbox(parts)?
            .send(Message::Fence(writable.region, ranges))
            .map_err(|_| stopped(writable.scheduler))?;
        lock(parts.plans).record_fence(writable.region, writable.scheduler, region.number);
        let writable_region = writable.region;
        (writable, Some((writable_region, fence_ranges)))
    };
    if writable.layout.peer_borrowed == 0 {
        return Ok((tier1_fence, None));
    }
    let inbox = writable.inbox(parts)?;
    let borrowed = writable.borrowed_ranges();
    let movers = writable.mover_windows();
    let pages = ask_one(inbox, writable.scheduler, |reply| Message::RelocatePages {
        region: writable.region,
        borrowed: borrowed.clone(),
        movers: movers.clone(),
        reply,
    })?;
    let blocks: Arc<[storage::protocol::CachedBlock]> = if pages.offsets.is_empty() {
        Arc::from([])
    } else {
        parts.head.cached_blocks(&writable.name, pages)?.into()
    };
    let found = ask_one(inbox, writable.scheduler, |reply| {
        Message::RelocateHolders {
            region: writable.region,
            borrowed: borrowed.clone(),
            movers: movers.clone(),
            blocks: Arc::clone(&blocks),
            reply,
        }
    })?;
    Ok((tier1_fence, Some((writable.scheduler, found))))
}

/// Asks `inbox` and waits for its one reply.
fn ask_one<T>(
    inbox: &Sender<Message>,
    scheduler: usize,
    message: impl Fn(Sender<T>) -> Message,
) -> Result<T> {
    ask(std::slice::from_ref(inbox), message)?
        .into_iter()
        .next()
        .ok_or_else(|| stopped(scheduler))
}

/// The holders of segments `segments` (ascending) of `region`, from the scheduler that owns it
/// and the cached blocks the pool resolves past the first of them.
fn holders_of(
    parts: &Parts<'_>,
    region: &Region,
    segments: &[usize],
) -> Result<Vec<SegmentHolders>> {
    let Some(&first) = segments.first() else {
        return Ok(Vec::new());
    };
    let inbox = parts
        .schedulers
        .get(region.scheduler)
        .ok_or_else(|| stopped(region.scheduler))?;
    let kept = region.kept_units(first);
    let pages = ask_one(inbox, region.scheduler, |reply| {
        Message::TailPages(region.number, kept, reply)
    })?;
    let blocks: Arc<[storage::protocol::CachedBlock]> = if pages.offsets.is_empty() {
        Arc::from([])
    } else {
        parts.head.cached_blocks(&region.name, pages)?.into()
    };
    let starts: Vec<u64> = segments
        .iter()
        .map(|&segment| region.start_bytes(segment))
        .collect();
    ask_one(inbox, region.scheduler, |reply| {
        Message::Holders(region.number, starts.clone(), Arc::clone(&blocks), reply)
    })
}

/// Returns the lowest segment to compact past in a Tier 1 KV region when the releasable suffix
/// above any foreign owner (`ascending` sorted ascending, matching `queried`) contains at least
/// one live running request (`import == false`), or `None` when no running request holds any
/// releasable tail segment.
///
/// When no foreign owner interrupts `ascending`, returns `floor` (the lowest segment planned on
/// the region across all GPUs) so compaction matches the region's active fence; when a foreign
/// owner cuts the chain, returns only the lowest releasable segment strictly above it so
/// unreleasable segments below the foreign cut are neither demoted nor compacted.
fn releasable_compact_floor(
    ascending: &[usize],
    queried: &[SegmentHolders],
    floor: usize,
) -> Option<usize> {
    let lowest = *ascending.first()?;
    let mut releasable_from = None;
    let mut has_running_holder = false;
    for (&segment, found) in ascending.iter().zip(queried).rev() {
        if found.foreign {
            break;
        }
        releasable_from = Some(segment);
        if found.holders.iter().any(|&(_, import)| !import) {
            has_running_holder = true;
        }
    }
    let from = releasable_from.filter(|_| has_running_holder)?;
    Some(if from == lowest { floor } else { from })
}

/// Fences `region` at the byte start of segment `segment`: no page is placed and no cached block
/// mapped there from now on.
fn fence(parts: &Parts<'_>, region: &Region, segment: usize) -> Result<()> {
    let inbox = parts
        .schedulers
        .get(region.scheduler)
        .ok_or_else(|| stopped(region.scheduler))?;
    inbox
        .send(Message::Fence(
            region.number,
            vec![(region.start_bytes(segment), u64::MAX)],
        ))
        .map_err(|_| stopped(region.scheduler))?;
    lock(parts.plans).record_fence(region.number, region.scheduler, region.number);
    Ok(())
}

/// Answers `Event::DescribeRelease { gpu, need }`: states the epoch's release plan of `gpu`
/// (`Request::ReleasePlan`). The objects that remain from the last plan come first, as they
/// were; segments below them are appended, region tail by region tail, the tail with the fewest
/// holders first, until the plan's bytes cover `need` or every releasable segment is listed.
///
/// # Errors
///
/// A scheduler that stopped, or the Storage Server's refusal of a query or of the plan.
pub(crate) fn describe_release(
    parts: &Parts<'_>,
    gpu: [u8; 16],
    need: u64,
    describe_seq: Option<u64>,
) -> Result<()> {
    let tail_gate = Arc::clone(&lock(parts.plans).tail_gate);
    let cancel = describe_seq.map(|seq| (gpu, seq));
    let is_cancelled = || {
        tail_gate.is_shutting_down()
            || describe_seq.is_some_and(|seq| tail_gate.is_lifted_after(gpu, seq))
    };
    let finish_cancelled = |stage: &str| -> Result<()> {
        let cleared = lock(parts.plans).drain_cleared_fences();
        lift_cleared_fences(parts.schedulers, cleared);
        if tail_gate.is_shutting_down() {
            tracing::info!(
                gpu = %platform::DeviceUuid(gpu),
                need,
                stage,
                "aborted describe_release during orderly epoch shutdown"
            );
            return Ok(());
        }
        tracing::info!(
            gpu = %platform::DeviceUuid(gpu),
            need,
            stage,
            "aborted superseded describe_release after wire-later LiftReclaim"
        );
        report_plan(parts, gpu, Vec::new(), false, Vec::new())
    };
    if is_cancelled() {
        return finish_cancelled("entry");
    }
    // Physical memory the process keeps parked for reuse holds no object of any plan: it goes
    // back to the driver at once.
    let parked = parts
        .binding
        .release_free_slabs_for_gpu(parts.background, gpu, u64::MAX);
    // Mark this GPU active before reading regions so concurrent `GrowRound` and same-region
    // `ExpandArena` jobs pause and never append segments behind the stated release plan.
    let gpu_regions = gpu_kv_regions(parts, gpu);
    let known_region_numbers: Vec<u8> = gpu_regions
        .as_ref()
        .map(|set| set.iter().copied().collect())
        .unwrap_or_default();
    let mut active_guard = ActivePlanGuard::enter(parts.plans, gpu, gpu_regions);
    let serial = releasing_locks(parts, gpu);
    // Track regions already compacted by this `describe_release` invocation so a pinned
    // (`Bounded::Held`) tail falls through cleanly to holder reporting without looping.
    let mut compacted_regions: BTreeSet<u8> = BTreeSet::new();

    let (
        _serial,
        regions,
        mut plan,
        mut listed,
        planned,
        mut primary_queues,
        mut private_rw_queues,
        mut holders,
        tail_floors,
    ) = loop {
        // Wait outside `_serial` if a sibling GPU is still committing a detached release on any
        // known KV region of `gpu`, avoiding wasted `_serial` contention and `regions_on` RPCs.
        if !known_region_numbers.is_empty() && tail_gate.any_finishing(&known_region_numbers) {
            if !tail_gate.wait_finishing_unless(&known_region_numbers, cancel) {
                drop(active_guard);
                return finish_cancelled("waiting for shared-region release commit");
            }
            continue;
        }
        // Plans are stated and released one at a time per overlapping worker-group set: disjoint
        // GPUs (such as DP4/DEP4 replicas) proceed concurrently while GPUs sharing a region still
        // serialize its plan, fences, and releases. Slow host demotion and GPU tail compaction
        // execute outside `_serial` under `tail_gate` so sibling GPUs never stall on this lock.
        let _serial: Vec<_> = serial.iter().map(|mutex| lock(mutex)).collect();
        if is_cancelled() {
            drop(_serial);
            drop(active_guard);
            return finish_cancelled("before planning");
        }
        // A dual arena's writable half that maps no page past its floor gives its borrowed handles
        // back before the plan is read: no request holds that return.
        let regions = regions_on(parts, gpu, true)?;
        let region_numbers: Vec<u8> = regions.iter().map(|region| region.number).collect();
        if tail_gate.any_finishing(&region_numbers) {
            // A sibling GPU detached tail segments of a shared region and is still committing its
            // Storage Server release RPCs. Wait outside `_serial` so we never plan an obsolete
            // shortfall against the remaining tail before those freed bytes are booked (or exit
            // immediately if the Storage Server lifts this GPU's demand once the release lands).
            drop(_serial);
            if !tail_gate.wait_finishing_unless(&region_numbers, cancel) {
                drop(active_guard);
                return finish_cancelled("waiting for shared-region release commit");
            }
            continue;
        }
        // Return any stale unheld peer-borrowed handles first, then ensure `kv_rw` holds its
        // verified headroom before `describe_release` fences `kv_ro` for multi-second demotion and
        // tail compaction (reversing this order would immediately give back freshly-provisioned
        // unheld headroom segments).
        let mut returned = false;
        for region in &regions {
            if is_cancelled() {
                drop(_serial);
                drop(active_guard);
                return finish_cancelled("before provisioning writable");
            }
            returned |= return_unheld(parts, region)?;
            if is_cancelled() {
                drop(_serial);
                drop(active_guard);
                return finish_cancelled("before provisioning writable");
            }
            returned |= provision_dual_writable(parts, region)?;
        }
        let regions = if returned {
            regions_on(parts, gpu, true)?
        } else {
            regions
        };
        // Read the existing plan non-destructively so any error before commit (fence, holder
        // query, or tail compaction) leaves `plans.gpus` and `plans.active` intact for the
        // Storage Server's previously stated release plan.
        let mut plan = lock(parts.plans)
            .gpus
            .get(&gpu)
            .cloned()
            .unwrap_or_default();
        // The objects whose segments a release on another GPU of their region already took leave the
        // plan wherever they stand; the rest begins the new plan as they were, in their order.
        plan.objects.retain(|object| {
            regions
                .iter()
                .find(|region| region.number == object.region)
                .is_some_and(|region| object.segment < region.table.len())
        });
        // So do the step-page chunks a release on another GPU of their group took. The chunks of
        // the draining groups no plan lists yet come next; they cover the demand before any further
        // tail segment, since they need no host copy of a cached block.
        handover_steps::still_mapped(parts, &mut plan.chunks)?;
        let listed_chunks: BTreeSet<u64> = plan.chunks.iter().map(StepObject::id).collect();
        for chunk in handover_steps::unlisted(parts, gpu, &listed_chunks)? {
            for &key in chunk.holders() {
                plan.holders.insert(key, chunk.scheduler);
            }
            plan.chunks.push(chunk);
        }

        // What each region still has to give below the objects already planned, beside the step-page
        // chunks the plan lists.
        let listed: u64 = plan.objects.iter().map(|object| object.bytes).sum::<u64>()
            + plan
                .chunks
                .iter()
                .map(|chunk| chunk.step().bytes)
                .sum::<u64>();
        let mut queues: Vec<(usize, Vec<usize>)> = Vec::new();
        for (at, region) in regions.iter().enumerate() {
            let planned_floor = plan
                .objects
                .iter()
                .filter(|object| object.region == region.number)
                .map(|object| object.segment)
                .min()
                .unwrap_or(region.table.len());
            let candidates: Vec<usize> = (region.tail_start.max(1)..planned_floor).rev().collect();
            if !candidates.is_empty() {
                queues.push((at, candidates));
            }
        }

        // The lowest segment of each region that a plan of another GPU holds: a fence never rises
        // above it.
        let mut planned: BTreeMap<u8, usize> = BTreeMap::new();
        for object in lock(parts.plans)
            .gpus
            .iter()
            .filter(|&(other_gpu, _)| *other_gpu != gpu)
            .flat_map(|(_, other)| &other.objects)
            .chain(&plan.objects)
        {
            planned
                .entry(object.region)
                .and_modify(|segment| *segment = (*segment).min(object.segment))
                .or_insert(object.segment);
        }

        // Two-tier planning: drain unshared segmented/read-only cache tails (`kv_ro` / non-dual `kv`)
        // FIRST so the live serving epoch keeps its active working buffer (`kv_rw`) untouched whenever
        // `kv_ro` covers `need`. Only fence, query, and plan epoch-private `kv_rw` (`unsegmented`) if
        // the primary tier cannot satisfy `need` (e.g. same-layout switches where `kv_ro` is 100%
        // shared, or after all unshared `kv_ro` is exhausted).
        type RegionQueues = Vec<(usize, Vec<usize>)>;
        let (mut primary_queues, private_rw_queues): (RegionQueues, RegionQueues) = queues
            .into_iter()
            .partition(|(at, _)| !regions[*at].unsegmented);

        // Tier 1: fence and read holders for non-unsegmented (`kv_ro` / non-dual `kv`) regions.
        let mut holders: HashMap<(usize, usize), SegmentHolders> = HashMap::new();
        let mut tail_floors: BTreeMap<u8, u64> = BTreeMap::new();
        for region in &regions {
            if let Some(&segment) = planned.get(&region.number) {
                tail_floors.insert(region.number, region.start_bytes(segment));
            }
        }
        let mut compact_work: Option<(usize, u8, String, usize, u32)> = None;
        for (at, candidates) in &mut primary_queues {
            if is_cancelled() {
                drop(_serial);
                drop(active_guard);
                return finish_cancelled("before querying holders");
            }
            let region = &regions[*at];
            let mut covered = listed;
            let mut take = 0;
            for &segment in candidates.iter() {
                if covered >= need && take > 0 {
                    break;
                }
                covered = covered.saturating_add(region.segment_bytes(segment));
                take += 1;
            }
            candidates.truncate(take);
            let Some(&lowest) = candidates.last() else {
                continue;
            };
            let floor = planned
                .get(&region.number)
                .map_or(lowest, |&segment| segment.min(lowest));
            tail_floors.insert(region.number, region.start_bytes(floor));
            fence(parts, region, floor)?;
            let mut ascending = candidates.clone();
            ascending.reverse();
            let queried = holders_of(parts, region, &ascending)?;
            if !compacted_regions.contains(&region.number)
                && let Some(compact_floor) = releasable_compact_floor(&ascending, &queried, floor)
            {
                let kept = region.kept_units(compact_floor);
                if kept > 0 {
                    compact_work = Some((
                        region.scheduler,
                        region.number,
                        region.name.clone(),
                        compact_floor,
                        kept,
                    ));
                    break;
                }
            }
            for (segment, found) in ascending.iter().zip(queried) {
                holders.insert((*at, *segment), found);
            }
        }
        if let Some((scheduler, number, name, compact_floor, kept)) = compact_work {
            // Drop `_serial` before multi-second switch-host demotion and GPU tail compaction;
            // `tail_gate` coalesces sibling GPUs of the same region without holding `_serial`.
            drop(_serial);
            match tail_gate.begin_compaction(number, kept, cancel) {
                CompactionSlot::Cancelled => {
                    drop(active_guard);
                    return finish_cancelled("compaction wait");
                }
                CompactionSlot::Run(mut tail_guard) => {
                    // Preserve unheld cached blocks past `kept` in switch host memory before
                    // `BoundMode::Compact` submits `SetTarget`, matching `release_segments` so
                    // `BufferPool::evict_past` drops no unheld prefix cache.
                    if !demote_unheld(parts, gpu, (scheduler, number, &name), kept, &is_cancelled)?
                        || is_cancelled()
                    {
                        drop(tail_guard);
                        drop(active_guard);
                        return finish_cancelled("tail demotion");
                    }
                    let inbox = parts
                        .schedulers
                        .get(scheduler)
                        .ok_or_else(|| stopped(scheduler))?;
                    let outcome = ask_one(inbox, scheduler, |reply| {
                        Message::Bound(number, kept, None, BoundMode::Compact, reply)
                    })?;
                    tracing::info!(
                        gpu = %platform::DeviceUuid(gpu),
                        region = number,
                        from = compact_floor,
                        kept,
                        ?outcome,
                        "compacted held pages out of planned KV tail before reporting holders"
                    );
                    tail_guard.mark_done();
                    compacted_regions.insert(number);
                }
                CompactionSlot::Coalesced => {
                    if is_cancelled() {
                        drop(active_guard);
                        return finish_cancelled("post-compaction coalesce");
                    }
                    compacted_regions.insert(number);
                }
                CompactionSlot::Retry => {
                    if is_cancelled() {
                        drop(active_guard);
                        return finish_cancelled("post-compaction retry");
                    }
                }
            }
            continue;
        }
        break (
            _serial,
            regions,
            plan,
            listed,
            planned,
            primary_queues,
            private_rw_queues,
            holders,
            tail_floors,
        );
    };

    // The writable half of each dual arena whose read-only half a plan holds or this plan may
    // take from is fenced, and the requests its return waits for are read. A request the last
    // plan did not name stays unnamed: the fence stood since, so it holds no page past the floor
    // the plan stated, and only those that still do are named again. A foreign owner past the
    // floor ends the read-only half's part of the plan: no hand over releases it, so the region
    // releases nothing before the epoch retires.
    let mut return_cut: BTreeSet<u8> = BTreeSet::new();
    let mut returns: BTreeMap<u8, Vec<(RequestKey, bool)>> = BTreeMap::new();
    let mut tier1_writable_fences: BTreeMap<u8, Vec<(u64, u64)>> = BTreeMap::new();
    for (at, region) in regions.iter().enumerate() {
        let takes = primary_queues
            .iter()
            .any(|(queued, candidates)| *queued == at && !candidates.is_empty());
        if !takes && !planned.contains_key(&region.number) {
            continue;
        }
        let (tier1_fence, fenced) = fence_writable(parts, region, &tail_floors)?;
        if let Some((writable_region, ranges)) = tier1_fence {
            tier1_writable_fences
                .entry(writable_region)
                .or_default()
                .extend(ranges);
        }
        let Some((scheduler, found)) = fenced else {
            continue;
        };
        if found.foreign {
            return_cut.insert(region.number);
            continue;
        }
        let stated = plan
            .objects
            .iter()
            .any(|object| object.region == region.number);
        let mut waits = found.holders;
        if stated {
            let before = plan
                .returns
                .get(&region.number)
                .cloned()
                .unwrap_or_default();
            waits.retain(|(key, _)| before.iter().any(|(named, _)| named == key));
        }
        if !waits.is_empty() {
            for &(key, _) in &waits {
                plan.holders.entry(key).or_insert(scheduler);
            }
            returns.insert(region.number, waits);
        }
    }
    primary_queues.retain(|(at, _)| !return_cut.contains(&regions[*at].number));
    plan.returns = returns;

    // A region the plan holds no object of yet: its first appended object is held by the
    // requests its writable half's return waits for, beside its own holders.
    let mut waiting: HashMap<(usize, usize), usize> = HashMap::new();
    for (at, candidates) in &primary_queues {
        let region = &regions[*at];
        let (Some(&first), Some(waits)) = (candidates.first(), plan.returns.get(&region.number))
        else {
            continue;
        };
        if plan
            .objects
            .iter()
            .any(|object| object.region == region.number)
        {
            continue;
        }
        let own = holders.get(&(*at, first));
        let more = waits
            .iter()
            .filter(|(key, _)| own.is_none_or(|found| !found.holders.iter().any(|(k, _)| k == key)))
            .count();
        waiting.insert((*at, first), more);
    }

    // Merge Tier 1 tails: each time the next segment of the region whose next segment has
    // the fewest holders. A segment a foreign owner holds ends its region's part of the plan.
    let mut cursors: Vec<(usize, std::vec::IntoIter<usize>, Option<usize>)> = primary_queues
        .into_iter()
        .map(|(at, candidates)| {
            let mut iter = candidates.into_iter();
            let next = iter.next();
            (at, iter, next)
        })
        .collect();
    let mut appended = 0usize;
    while listed < need {
        let pick = cursors
            .iter()
            .enumerate()
            .filter_map(|(slot, (at, _, next))| {
                let segment = (*next)?;
                let found = holders.get(&(*at, segment))?;
                let held = found.holders.len() + waiting.get(&(*at, segment)).copied().unwrap_or(0);
                (!found.foreign).then_some((held, slot))
            })
            .min();
        let Some((_, slot)) = pick else {
            break;
        };
        let (at, iter, next) = &mut cursors[slot];
        let Some(segment) = next.take() else {
            break;
        };
        *next = iter.next();
        let region = &regions[*at];
        let found = holders.remove(&(*at, segment)).unwrap_or_default();
        for &(key, _) in &found.holders {
            plan.holders.insert(key, region.scheduler);
        }
        let bytes = region.segment_bytes(segment);
        listed = listed.saturating_add(bytes);
        appended += 1;
        plan.objects.push(Object {
            region: region.number,
            segment,
            bytes,
            holders: found.holders,
        });
    }

    // Tier 2: only when Tier 1 (`kv_ro` / non-dual `kv`) did not cover `need`, fence, read
    // holders of, and merge epoch-private `kv_rw` tails (composing with any Tier 1 writable fence).
    if listed < need && !private_rw_queues.is_empty() {
        for (at, candidates) in &mut private_rw_queues {
            if is_cancelled() {
                drop(_serial);
                drop(active_guard);
                return finish_cancelled("before querying private rw holders");
            }
            let region = &regions[*at];
            let mut covered = listed;
            let mut take = 0;
            for &segment in candidates.iter() {
                if covered >= need && take > 0 {
                    break;
                }
                covered = covered.saturating_add(region.segment_bytes(segment));
                take += 1;
            }
            candidates.truncate(take);
            let Some(&lowest) = candidates.last() else {
                continue;
            };
            let floor = planned
                .get(&region.number)
                .map_or(lowest, |&segment| segment.min(lowest));
            let mut ranges = tier1_writable_fences
                .get(&region.number)
                .cloned()
                .unwrap_or_default();
            ranges.push((region.start_bytes(floor), u64::MAX));
            let inbox = parts
                .schedulers
                .get(region.scheduler)
                .ok_or_else(|| stopped(region.scheduler))?;
            inbox
                .send(Message::Fence(region.number, ranges))
                .map_err(|_| stopped(region.scheduler))?;
            lock(parts.plans).record_fence(region.number, region.scheduler, region.number);
            let mut ascending = candidates.clone();
            ascending.reverse();
            for (segment, found) in ascending.iter().zip(holders_of(parts, region, &ascending)?) {
                holders.insert((*at, *segment), found);
            }
        }
        let tier2_start = cursors.len();
        cursors.extend(private_rw_queues.into_iter().map(|(at, candidates)| {
            let mut iter = candidates.into_iter();
            let next = iter.next();
            (at, iter, next)
        }));
        while listed < need {
            let pick = cursors[tier2_start..]
                .iter()
                .enumerate()
                .filter_map(|(offset, (at, _, next))| {
                    let segment = (*next)?;
                    let found = holders.get(&(*at, segment))?;
                    (!found.foreign).then_some((found.holders.len(), tier2_start + offset))
                })
                .min();
            let Some((_, slot)) = pick else {
                break;
            };
            let (at, iter, next) = &mut cursors[slot];
            let Some(segment) = next.take() else {
                break;
            };
            *next = iter.next();
            let region = &regions[*at];
            let found = holders.remove(&(*at, segment)).unwrap_or_default();
            for &(key, _) in &found.holders {
                plan.holders.insert(key, region.scheduler);
            }
            let bytes = region.segment_bytes(segment);
            listed = listed.saturating_add(bytes);
            appended += 1;
            plan.objects.push(Object {
                region: region.number,
                segment,
                bytes,
                holders: found.holders,
            });
        }
    }
    // The requests a writable half's return waits for hold the plan's first object of its
    // read-only half; a region the plan took nothing of has no object they hold.
    let objects = &plan.objects;
    plan.returns
        .retain(|number, _| objects.iter().any(|object| object.region == *number));

    // The requests whose lends stand and that no planned object names: their pages lie in
    // segment 0, in segments shared with the other epoch or in no segment the plan lists, yet
    // each keeps this epoch's session until it is handed over.
    let named = plan.named();
    let mut lends: BTreeSet<RequestKey> = BTreeSet::new();
    for (scheduler, inbox) in parts.schedulers.iter().enumerate() {
        if is_cancelled() {
            drop(_serial);
            drop(active_guard);
            return finish_cancelled("before querying lends");
        }
        for key in ask_one(inbox, scheduler, Message::Lends)? {
            if !named.contains(&key) {
                lends.insert(key);
            }
        }
    }

    // Each region's fence stands at its lowest segment any GPU's plan holds: a region spans the
    if is_cancelled() {
        drop(_serial);
        drop(active_guard);
        return finish_cancelled("before plan commit");
    }
    // GPUs of its ranks, and each GPU's plan lists the same segments. A region of which no plan
    // took anything is not fenced.
    let mut plans = lock(parts.plans);
    // A hand over that ended while this plan was read names its request no more.
    for object in &mut plan.objects {
        object
            .holders
            .retain(|(key, _)| !plans.handed.contains(key));
    }
    plan.holders.retain(|key, _| !plans.handed.contains(key));
    for chunk in &mut plan.chunks {
        chunk.forget(|key| plans.handed.contains(key));
    }
    for waits in plan.returns.values_mut() {
        waits.retain(|(key, _)| !plans.handed.contains(key));
    }
    plan.returns.retain(|_, waits| !waits.is_empty());
    plans.gpus.insert(gpu, plan);
    active_guard.commit();
    let mut lowest: BTreeMap<u8, usize> = BTreeMap::new();
    for object in plans.gpus.values().flat_map(|plan| &plan.objects) {
        lowest
            .entry(object.region)
            .and_modify(|segment| *segment = (*segment).min(object.segment))
            .or_insert(object.segment);
    }
    let plan = plans
        .gpus
        .get(&gpu)
        .ok_or_else(|| anyhow!("the plan of the GPU vanished"))?;
    // The writable half of a dual arena whose read-only half a plan holds keeps the fence it was
    // given before its holders were read ([`fence_writable`]); the others' is lifted below.
    let unplanned: Vec<&Region> = regions
        .iter()
        .filter(|region| !lowest.contains_key(&region.number))
        .collect();

    // Complete once no region has a releasable segment left below the plan, or the rest of a
    // region is held by an owner no hand over releases, which only the epoch's retirement does.
    // A region whose next segment a foreign owner holds gives nothing more before the epoch
    // retires: no hand over releases that owner.
    let mut blocked: BTreeSet<u8> = cursors
        .iter()
        .filter(|(at, _, next)| {
            next.is_some_and(|segment| {
                holders
                    .get(&(*at, segment))
                    .is_some_and(|found| found.foreign)
            })
        })
        .map(|(at, _, _)| regions[*at].number)
        .collect();
    // A dual arena's read-only half whose writable half maps a foreign owner's page past its
    // floor gives nothing more either: its first release waits for that page.
    blocked.extend(return_cut.iter().copied());
    let complete = regions.iter().all(|region| {
        let floor = region.tail_start.max(1);
        blocked.contains(&region.number)
            || floor >= region.table.len()
            || plan
                .objects
                .iter()
                .filter(|object| object.region == region.number)
                .any(|object| object.segment <= floor)
    });
    let cut_by_foreign = !blocked.is_empty();
    let waits: usize = plan.returns.values().map(Vec::len).sum();
    let steps = plans
        .gpus
        .get_mut(&gpu)
        .ok_or_else(|| anyhow!("the plan of the GPU vanished"))?
        .steps();
    let held: usize = steps.iter().filter(|step| !step.holders.is_empty()).count();
    tracing::info!(
        gpu = %platform::DeviceUuid(gpu),
        need,
        parked,
        objects = steps.len(),
        appended,
        held,
        listed,
        complete,
        cut_by_foreign,
        lends = lends.len(),
        waits,
        "stated the epoch's release plan to the Storage Server"
    );
    drop(plans);
    // Compose each region's final fence after releasing `plans`: a dual writable half (`kv_rw`)
    // combines its own planned tail fence (if any) with the hole fence demanded by its planned
    // read-only peer (`kv_ro`, if any), so neither overwrites the other.
    type PeerWritableFences = BTreeMap<u8, (Vec<(u64, u64)>, Vec<u8>)>;
    let mut peer_writable_fences: PeerWritableFences = BTreeMap::new();
    for region in &regions {
        if lowest.contains_key(&region.number) {
            let writable = {
                let held = parts.binding.restructuring_groups(&region.groups);
                writable_of(parts, &held, region)?
            };
            if let Some(writable) = writable {
                let entry = peer_writable_fences.entry(writable.region).or_default();
                entry.0.extend(writable.fence_ranges());
                entry.1.push(region.number);
            }
        }
    }
    for region in &regions {
        let inbox = parts
            .schedulers
            .get(region.scheduler)
            .ok_or_else(|| stopped(region.scheduler))?;
        let mut owners = Vec::new();
        let mut ranges = lowest
            .get(&region.number)
            .map_or_else(Vec::new, |&segment| {
                owners.push(region.number);
                vec![(region.start_bytes(segment), u64::MAX)]
            });
        if let Some((extra, peer_owners)) = peer_writable_fences.remove(&region.number) {
            ranges.extend(extra);
            owners.extend(peer_owners);
        }
        inbox
            .send(Message::Fence(region.number, ranges))
            .map_err(|_| stopped(region.scheduler))?;
        lock(parts.plans).set_fence_owners(region.number, region.scheduler, owners);
    }
    for region in unplanned {
        let writable = {
            let held = parts.binding.restructuring_groups(&region.groups);
            writable_of(parts, &held, region)?
        };
        if let Some(writable) = writable
            && !regions.iter().any(|r| r.number == writable.region)
        {
            writable
                .inbox(parts)?
                .send(Message::Fence(writable.region, Vec::new()))
                .map_err(|_| stopped(writable.scheduler))?;
            lock(parts.plans).set_fence_owners(writable.region, writable.scheduler, []);
        }
    }
    // Drop `active_guard` and `_serial` now so `plans.planning` no longer covers this GPU after
    // plan commit and sibling GPUs never serialize behind this GPU's `report_plan` Storage Server
    // RPC (`plans.gpus` and all scheduler fences are already committed).
    drop(active_guard);
    let cleared = lock(parts.plans).drain_cleared_fences();
    lift_cleared_fences(parts.schedulers, cleared);
    drop(_serial);
    report_plan(parts, gpu, steps, complete, lends.into_iter().collect())
}

/// Answers `Event::Release { gpu, command, objects }`: releases the named objects, which no
/// request holds, and reports `command` done.
///
/// # Errors
///
/// An object the plan does not hold, a region whose named objects are not its planned tail, a
/// host that cannot keep the unheld cached blocks, a scheduler that stopped, or a refusal of the
/// Storage Server or a rank.
pub(crate) fn release(
    parts: &Parts<'_>,
    gpu: [u8; 16],
    command: u64,
    objects: &[u64],
) -> Result<()> {
    // Step-page chunks are named apart from the regions' tail segments and released on their
    // own, wherever the plan lists them.
    let (chunks, segments): (Vec<u64>, Vec<u64>) = objects
        .iter()
        .partition(|&&id| handover_steps::is_step_object(id));
    let mut by_region: BTreeMap<u8, BTreeSet<usize>> = BTreeMap::new();
    for &id in &segments {
        let (region, segment) = object_parts(id);
        by_region.entry(region).or_default().insert(segment);
    }
    // Wait for any lock-free `describe_release` compaction on the target regions BEFORE acquiring
    // `_serial` (strict lock order: `tail_gate` -> `_serial`), preventing `DemoteUnheld` / `Bound`
    // supersession while never holding `_serial` during the wait.
    let tail_gate = Arc::clone(&lock(parts.plans).tail_gate);
    let release_regions: Vec<u8> = by_region.keys().copied().collect();
    let Some(tail_guard) = tail_gate.begin_releasing(&release_regions) else {
        tracing::info!(
            gpu = %platform::DeviceUuid(gpu),
            command,
            "skipping handover release after orderly epoch shutdown began"
        );
        return Ok(());
    };

    // Run slow per-region tail preparation (`empty_writable_tail`, `demote_unheld` / host
    // registration, and initial `BoundMode::Wait`) strictly OUTSIDE `_serial`, protected
    // exclusively by `tail_guard` (`RegionTailOp::Releasing`), so sibling GPUs sharing `_serial`
    // never stall behind multi-second host registration or D2H demotion.
    let mut any_remaining = !chunks.is_empty();
    {
        let regions = regions_on(parts, gpu, false)?;
        for (number, segments) in &by_region {
            let Some(&from) = segments.first() else {
                continue;
            };
            let Some(region) = regions.iter().find(|region| region.number == *number) else {
                continue;
            };
            if from >= region.table.len() {
                continue;
            }
            let missing: Vec<usize> = (from..region.table.len())
                .filter(|segment| !segments.contains(segment))
                .collect();
            if !missing.is_empty() {
                bail!(
                    "the release of region {number} from segment {from} names no segment \
                     {missing:?}: a region gives its tail back from the end"
                );
            }
            any_remaining = true;
            prepare_release_tail(parts, gpu, region, from)?;
        }
    }

    let mut pending_releases = crate::process::topology::binding::PendingSegmentReleases::empty();
    let mut detached_regions: Vec<u8> = Vec::new();
    let mut place_groups: BTreeSet<GroupId> = BTreeSet::new();
    let release_outcome: Result<u64> = if !any_remaining {
        // Every target segment on this GPU was already detached by a sibling GPU spanning the
        // same shared region(s): prune this GPU's local plan without acquiring `_serial` or
        // repeating `regions_on`, then wait on `tail_gate.wait_finishing` below before sending
        // `command_done`.
        let mut plans = lock(parts.plans);
        if let Some(plan) = plans.gpus.get_mut(&gpu) {
            plan.objects
                .retain(|object| !objects.contains(&object.id()));
            plan.chunks.retain(|chunk| !objects.contains(&chunk.id()));
            plan.order.retain(|id| !objects.contains(id));
        }
        Ok(0)
    } else {
        (|| {
            let serial = releasing_locks(parts, gpu);
            let _serial: Vec<_> = serial.iter().map(|mutex| lock(mutex)).collect();

            let mut freed = if chunks.is_empty() {
                0
            } else {
                handover_steps::release(parts, gpu, &chunks)?
            };
            let regions = regions_on(parts, gpu, false)?;
            for (number, segments) in &by_region {
                let Some(&from) = segments.first() else {
                    continue;
                };
                // A segment the region no longer holds was released already, by the release of the
                // same object on another GPU the region spans.
                let Some(region) = regions.iter().find(|region| region.number == *number) else {
                    continue;
                };
                if from >= region.table.len() {
                    continue;
                }
                let missing: Vec<usize> = (from..region.table.len())
                    .filter(|segment| !segments.contains(segment))
                    .collect();
                if !missing.is_empty() {
                    bail!(
                        "the release of region {number} from segment {from} names no segment \
                         {missing:?}: a region gives its tail back from the end"
                    );
                }
                let (region_freed, pending) =
                    detach_release_tail(parts, gpu, region, from, &mut place_groups)?;
                freed = freed.saturating_add(region_freed);
                detached_regions.push(*number);
                pending_releases.extend(pending);
            }
            {
                let mut plans = lock(parts.plans);
                if let Some(plan) = plans.gpus.get_mut(&gpu) {
                    plan.objects
                        .retain(|object| !objects.contains(&object.id()));
                    plan.chunks.retain(|chunk| !objects.contains(&chunk.id()));
                    plan.order.retain(|id| !objects.contains(id));
                }
            }
            Ok(freed)
        })()
    };

    // Atomically release `RegionTailOp::Releasing` and register `finishing` on every region whose
    // segments are in `pending_releases`: every withdrawn segment has left the region table and
    // scheduler, while sibling GPUs sharing those regions must wait for `place_peers` and
    // `pending_releases.finish()` to commit the Storage Server RPCs before reporting `CommandDone`
    // or replanning.
    let finish_guard = tail_guard.into_finishing(&detached_regions);

    // Publish updated peer placements strictly OUTSIDE `Restructuring` and `_serial` (still under
    // `finish_guard` and strictly before `pending_releases.finish()` unmaps/releases the backing
    // segments), removing cross-host `ask_peers` + `place_remote` RPCs from `_serial`.
    let place_outcome = if place_groups.is_empty() {
        Ok(())
    } else {
        let groups: Vec<GroupId> = place_groups.into_iter().collect();
        parts.binding.place_peers(parts.head, Some(&groups))
    };

    // Execute deferred `cuMemUnmap`, `cuMemRelease`, Storage Server retention release, and free
    // slab teardown strictly after dropping `RegionTailOp::Releasing`, `WeightBinding::restructure`,
    // and `releasing_locks` (`_serial`) so sibling GPU handlers sharing a multi-GPU group (e.g.
    // TP4/TEP4) never serialize behind 900+ ms VMM teardown, while still completing before any
    // GPU sharing these regions reports `command_done` to the Storage Server.
    let finish_outcome = pending_releases.finish();
    let _ = parts
        .binding
        .release_free_slabs_for_gpu(parts.background, gpu, u64::MAX);
    drop(finish_guard);
    let freed = release_outcome?;
    place_outcome?;
    finish_outcome?;

    // Wait for any sibling GPU's already-detached release on the same shared region(s) to finish
    // committing its Storage Server release RPCs before reporting `command_done(freed = 0)`.
    if !tail_gate.wait_finishing(&release_regions) {
        tracing::info!(
            gpu = %platform::DeviceUuid(gpu),
            command,
            "skipping handover command_done after orderly epoch shutdown began"
        );
        return Ok(());
    }

    // Lift any region's handover fence immediately once its released tail has zero remaining
    // planned objects, zero in-flight `describe_release`, and zero active `tail_gate` work across
    // all GPUs of the epoch, so disjoint GPUs (e.g. DP4 / DEP4 decode workers) can immediately
    // resume dual-arena `RoToRw` expansion without waiting for slower sibling GPUs to finish.
    let cleared = lock(parts.plans).drain_cleared_fences();
    lift_cleared_fences(parts.schedulers, cleared);

    tracing::info!(
        gpu = %platform::DeviceUuid(gpu),
        command,
        objects = objects.len(),
        freed,
        "released the plan's objects the Storage Server named"
    );
    command_done(parts, gpu, command)
}

/// Prepares the tail of `region` from `from` on for release strictly OUTSIDE `_serial` and
/// `Restructuring` (while holding `RegionTailOp::Releasing` in [`RegionTailGate`]): clears
/// blocking unheld cached blocks in the writable half of a dual arena, demotes unheld cached
/// blocks past `from` to switch host memory, and bounds the region at `from` via
/// `BoundMode::Wait`.
fn prepare_release_tail(
    parts: &Parts<'_>,
    gpu: [u8; 16],
    region: &Region,
    from: usize,
) -> Result<()> {
    empty_writable_tail(parts, gpu, region)?;
    let inbox = parts
        .schedulers
        .get(region.scheduler)
        .ok_or_else(|| stopped(region.scheduler))?;
    let kept = region.kept_units(from);
    let never = || false;
    demote_unheld(
        parts,
        gpu,
        (region.scheduler, region.number, &region.name),
        kept,
        &never,
    )?;

    let bounded = ask_one(inbox, region.scheduler, |reply| {
        Message::Bound(region.number, kept, None, BoundMode::Wait, reply)
    })?;
    // A bound another operation of the region ended still released the tail when the region
    // held no more than the units this release keeps by then.
    match bounded {
        Bounded::Reached(_) => Ok(()),
        Bounded::Ended(units) if units <= kept => Ok(()),
        other => bail!(
            "region {} did not reach the {kept} units a release from segment {from} keeps: {other:?}",
            region.number
        ),
    }
}

/// Atomically returns peer-borrowed handles, re-confirms the region bound (unlocking
/// `Restructuring` across the scheduler wait), and withdraws/detaches `region`'s segments from
/// `from` on under `_serial`, returning the bytes freed together with deferred VMM/retention
/// teardown to run after dropping `Restructuring`, `_serial`, and `tail_guard`.
fn detach_release_tail(
    parts: &Parts<'_>,
    gpu: [u8; 16],
    region: &Region,
    from: usize,
    place_groups: &mut BTreeSet<GroupId>,
) -> Result<(
    u64,
    crate::process::topology::binding::PendingSegmentReleases,
)> {
    let inbox = parts
        .schedulers
        .get(region.scheduler)
        .ok_or_else(|| stopped(region.scheduler))?;
    let kept = region.kept_units(from);

    let mut held = parts.binding.restructuring_groups(&region.groups);
    let (reached, before) = loop {
        // The writable half gives back, under the lock the release runs under, every handle it
        // borrows of this region: the dual pool releases none of them while it maps one. Its slots
        // from the floor on hold no page: the requests that held one were handed over, its cached
        // blocks there were demoted, and its bound keeps every new page below the floor. A handle
        // it borrowed after its tail was emptied lies above the floor and holds no page either.
        if let Some(writable) = writable_of(parts, &held, region)?
            && writable.layout.peer_borrowed > 0
        {
            let refused = match give_back(parts, &mut held, region, &writable)? {
                epoch::PeerTailReturn::Ready { .. } => None,
                epoch::PeerTailReturn::Held { reach, .. } => {
                    Some(format!("its pages still reach unit {reach}"))
                }
                epoch::PeerTailReturn::HeldWritable { running_reach, .. } => Some(format!(
                    "its running requests' pages still reach unit {running_reach}"
                )),
                _ => Some("its return ended before it gave every handle back".to_owned()),
            };
            if let Some(cause) = refused {
                bail!(
                    "the writable half (region {}) of region {}'s dual arena cannot give back the \
                     {} handles it borrows by unmapping its slots from its floor at unit {} on: \
                     {cause}",
                    writable.region,
                    region.number,
                    writable.layout.peer_borrowed,
                    writable.floor_units()
                );
            }
        }
        let layout_before = parts.binding.dual_layout(&region.groups, region.number)?;
        let tables_before = segment_table_lens(
            &parts
                .binding
                .segment_tables(&region.groups, region.number)?,
        );
        // Re-confirm the bound strictly outside `restructuring_groups` (`held.unlocked`, per
        // `binding/mod.rs`) so a paused or slow worker step never holds `Restructuring` across a
        // blocking scheduler wait. After re-acquiring `held`, verify no concurrent growth,
        // dual-arena expansion, or peer borrow mutated the region while unlocked.
        let bounded_locked = held.unlocked(|| {
            ask_one(inbox, region.scheduler, |reply| {
                Message::Bound(region.number, kept, None, BoundMode::Wait, reply)
            })
        })?;
        let reached = match bounded_locked {
            Bounded::Reached(units) => units,
            Bounded::Ended(units) if units <= kept => units,
            other => bail!(
                "region {} did not remain at the {kept} units a release from segment {from} keeps \
                 under restructuring lock: {other:?}",
                region.number
            ),
        };
        let layout_after = parts.binding.dual_layout(&region.groups, region.number)?;
        let tables_after = segment_table_lens(
            &parts
                .binding
                .segment_tables(&region.groups, region.number)?,
        );
        let peer_reborrowed = writable_of(parts, &held, region)?
            .is_some_and(|writable| writable.layout.peer_borrowed > 0);
        if !region_grew_while_unlocked(
            layout_before.as_ref(),
            layout_after.as_ref(),
            &tables_before,
            &tables_after,
            peer_reborrowed,
        ) {
            break (reached, layout_after);
        }
    };
    let bounded_mapped = epoch::bounded_mapped_segments(
        &region.table,
        region.reserved,
        reached,
        region.min_segments,
    );
    tracing::info!(
        gpu = %platform::DeviceUuid(gpu),
        region = region.number,
        from,
        segments = region.table.len(),
        kept,
        reached,
        bounded_mapped,
        peer_borrowed = before.as_ref().map(|layout| layout.peer_borrowed),
        peer_borrowed_floor = before.as_ref().map(|layout| layout.peer_borrowed_floor),
        borrowed_tail = before.as_ref().map(|layout| layout.borrowed_tail),
        mapped = before.as_ref().map(|layout| layout.mapped),
        owned = before.as_ref().map(|layout| layout.owned),
        "a planned KV tail is withdrawn and released"
    );
    let (released_from, withdrawn) = if region.unsegmented {
        (from, Ok(()))
    } else {
        epoch::withdraw_from_reclaim(parts.head, region.index, from, region.retained)
    };
    let first = u32::try_from(released_from).unwrap_or(u32::MAX);
    let mut layout = parts.binding.dual_layout(&region.groups, region.number)?;
    // For an epoch-private dual writable half (`kv_rw`), park any borrowed `kv_ro` tail above
    // `bounded_mapped` first so `DualPool::detach(Mutable)` releases the exact owned tail
    // `released_from..owned_tail_end` without shrinking below `bounded_mapped`.
    if region.unsegmented
        && let Some(ref info) = layout
        && info.borrowed_tail > 0
        && bounded_mapped < info.mapped
    {
        let parkable = info
            .mapped
            .saturating_sub(bounded_mapped)
            .min(info.borrowed_tail);
        if parkable > 0 {
            parts.binding.park_dual_segments(
                parts.background,
                &region.groups,
                region.number,
                parkable,
            )?;
            place_groups.extend(region.groups.iter().copied());
            layout = parts.binding.dual_layout(&region.groups, region.number)?;
        }
    }
    let keep_owned = layout.as_ref().map_or(first, |layout| {
        if region.unsegmented {
            let owned_tail_end = layout.mapped.saturating_sub(layout.borrowed_tail);
            let mapped_release = owned_tail_end.saturating_sub(first);
            let target_keep = layout
                .owned
                .saturating_sub(layout.parked_owned)
                .saturating_sub(mapped_release);
            layout.safe_keep_owned(target_keep, bounded_mapped)
        } else {
            layout.safe_keep_owned(first, bounded_mapped)
        }
    });
    let (_, pending) = parts.binding.release_segments_bounded_deferred(
        parts.background,
        &region.groups,
        region.number,
        keep_owned,
        bounded_mapped,
    )?;
    place_groups.extend(region.groups.iter().copied());
    // A dual arena's writable half places its pages in the free units the release left.
    if let Some(layout) = layout
        && let Some(pool) = parts
            .binding
            .dual_pool_units_versioned(&region.groups, region.number)?
    {
        let rw_region = if region.unsegmented {
            region.number
        } else {
            layout.peer_region
        };
        let _ = inbox.send(Message::PoolFree(rw_region, pool.free_units, pool.version));
    }

    // The writable half's fence follows what the plans still hold of this region (plus any
    // remaining planned tail of the writable half itself): its floor or the end of what it maps
    // now that its own handles are mapped again, or none once no plan holds either.
    if let Some(writable) = writable_of(parts, &held, region)? {
        let (ro_planned, rw_lowest) = {
            let plans = lock(parts.plans);
            let mut ro_planned = false;
            let mut rw_lowest: Option<usize> = None;
            for object in plans.gpus.values().flat_map(|plan| &plan.objects) {
                if object.region == region.number && object.segment < from {
                    ro_planned = true;
                } else if object.region == writable.region {
                    rw_lowest = Some(rw_lowest.map_or(object.segment, |s| s.min(object.segment)));
                }
            }
            (ro_planned, rw_lowest)
        };
        let mut ranges = if ro_planned {
            writable.fence_ranges()
        } else {
            Vec::new()
        };
        if let Some(segment) = rw_lowest {
            ranges.push((
                writable.slot_bytes(u32::try_from(segment).unwrap_or(u32::MAX)),
                u64::MAX,
            ));
        }
        writable
            .inbox(parts)?
            .send(Message::Fence(writable.region, ranges))
            .map_err(|_| stopped(writable.scheduler))?;
    }
    drop(held);
    if let Err(error) = withdrawn.context("withdrawing the released KV tail segments") {
        let _ = pending.finish();
        return Err(error);
    }
    Ok((
        (released_from..region.table.len())
            .map(|segment| region.segment_bytes(segment))
            .sum(),
        pending,
    ))
}

fn segment_table_lens(
    tables: &[Option<crate::storage::pool::info::CacheTable>],
) -> Vec<(usize, u32)> {
    tables
        .iter()
        .map(|table| {
            table
                .as_ref()
                .map_or((0, 0), |table| (table.segments.len(), table.mapped))
        })
        .collect()
}

fn region_grew_while_unlocked(
    before: Option<&crate::storage::pool::info::DualLayout>,
    after: Option<&crate::storage::pool::info::DualLayout>,
    tables_before: &[(usize, u32)],
    tables_after: &[(usize, u32)],
    peer_reborrowed: bool,
) -> bool {
    if peer_reborrowed {
        return true;
    }
    let dual_grew = match (before, after) {
        (Some(before), Some(after)) => after.mapped > before.mapped || after.owned > before.owned,
        (None, Some(_)) => true,
        _ => false,
    };
    if dual_grew {
        return true;
    }
    tables_before.len() != tables_after.len()
        || tables_before
            .iter()
            .zip(tables_after)
            .any(|(&(len_b, mapped_b), &(len_a, mapped_a))| len_a > len_b || mapped_a > mapped_b)
}

/// Empties every page of the writable half of `region`'s dual arena that would block relocation
/// before `region` releases (pages in borrowed slots, plus fixed or non-relocatable pages in
/// mover slots): demotes unheld cached blocks there to the switch's host memory and waits
/// event-driven for their evictions to free (`Message::WaitRelocateClear`), without bounding
/// owned slots above the floor.
///
/// No request's blocking page lies there any more: the plan named every request holding one as a
/// holder of the region's first object, the Storage Server had each handed over before it
/// commanded this release, and the writable half's hole fence kept every later page out of
/// borrowed slots. A running request's blocking page found there is a broken plan, and the
/// release fails with it rather than wait for a request no command names.
fn empty_writable_tail(parts: &Parts<'_>, gpu: [u8; 16], region: &Region) -> Result<()> {
    let Some(writable) = ({
        let held = parts.binding.restructuring_groups(&region.groups);
        writable_of(parts, &held, region)?
    }) else {
        return Ok(());
    };
    if writable.layout.peer_borrowed == 0 {
        return Ok(());
    }
    let inbox = writable.inbox(parts)?;
    let borrowed = writable.borrowed_ranges();
    let movers = writable.mover_windows();
    let found = ask_one(inbox, writable.scheduler, |reply| {
        Message::RelocateHolders {
            region: writable.region,
            borrowed: borrowed.clone(),
            movers: movers.clone(),
            blocks: Arc::from([]),
            reply,
        }
    })?;
    if !found.holders.is_empty() || found.foreign {
        bail!(
            "blocking pages of the writable half (region {}) of region {}'s dual arena are held \
             by {:?}{}, while the release of region {} needs none there",
            writable.region,
            region.number,
            found.holders,
            if found.foreign {
                " and an owner of no request"
            } else {
                ""
            },
            region.number
        );
    }
    let pages = ask_one(inbox, writable.scheduler, |reply| Message::RelocatePages {
        region: writable.region,
        borrowed: borrowed.clone(),
        movers: movers.clone(),
        reply,
    })?;
    if !pages.offsets.is_empty() {
        let never = || false;
        demote_pages(
            parts,
            gpu,
            (writable.scheduler, writable.region, &writable.name),
            pages,
            format!("in borrowed slots of region {}", writable.region),
            &never,
        )?;
        let cleared = ask_one(inbox, writable.scheduler, |reply| {
            Message::WaitRelocateClear {
                region: writable.region,
                borrowed: borrowed.clone(),
                movers: movers.clone(),
                reply,
            }
        })?;
        if !cleared {
            bail!(
                "the writable half (region {}) of region {}'s dual arena stopped before its \
                 blocking pages cleared",
                writable.region,
                region.number
            );
        }
    }
    Ok(())
}

/// Demotes the published blocks no request holds past `kept` units of the region `number` (named
/// `name` at the Storage Server, its pages placed by scheduler `scheduler`) to the switch's host
/// memory, so the shrink that releases them drops none: resolves the tail's pages to blocks by
/// address, counts the host copies they need (`Message::TailDemand`), grows the switch's host
/// regions by exactly that and has the scheduler store and evict them (`Message::DemoteUnheld`).
///
/// Returns `Ok(false)` if `is_cancelled()` fires before `Message::DemoteUnheld` is submitted.
fn demote_unheld(
    parts: &Parts<'_>,
    gpu: [u8; 16],
    (scheduler, number, name): (usize, u8, &str),
    kept: u32,
    is_cancelled: &dyn Fn() -> bool,
) -> Result<bool> {
    if is_cancelled() {
        return Ok(false);
    }
    let inbox = parts
        .schedulers
        .get(scheduler)
        .ok_or_else(|| stopped(scheduler))?;
    let pages = ask_one(inbox, scheduler, |reply| {
        Message::TailPages(number, kept, reply)
    })?;
    if pages.offsets.is_empty() {
        return Ok(true);
    }
    demote_pages(
        parts,
        gpu,
        (scheduler, number, name),
        pages,
        format!("past unit {kept} of region {number}"),
        is_cancelled,
    )
}

/// Resolves `pages` of region `number` (`name`) to cached blocks, grows the switch's host regions
/// for their unheld demand, and stores and evicts them via `Message::DemoteUnheld`.
///
/// Returns `Ok(false)` if `is_cancelled()` fires before `Message::DemoteUnheld` is submitted.
fn demote_pages(
    parts: &Parts<'_>,
    gpu: [u8; 16],
    (scheduler, number, name): (usize, u8, &str),
    pages: storage::protocol::TailPages,
    where_desc: String,
    is_cancelled: &dyn Fn() -> bool,
) -> Result<bool> {
    if is_cancelled() {
        return Ok(false);
    }
    let inbox = parts
        .schedulers
        .get(scheduler)
        .ok_or_else(|| stopped(scheduler))?;
    let blocks: Arc<[storage::protocol::CachedBlock]> =
        parts.head.cached_blocks(name, pages)?.into();
    if blocks.is_empty() {
        return Ok(true);
    }
    if is_cancelled() {
        return Ok(false);
    }
    // Count every unhosted live block in the fenced tail (`include_held = true`) so blocks held
    // by active running requests when `TailDemand` scans—which may drop to `holder_count == 0`
    // while `reserve_host` registers host memory or while online-paced `DemoteUnheld` classifies
    // slices—never outrun the exact reservation and fail with `Shortage { owner: None }`. Any
    // units left unused by blocks that remain held are returned immediately on `drop(reservations)`.
    let mut demand = ask_one(inbox, scheduler, |reply| {
        Message::TailDemand(Arc::clone(&blocks), true, reply)
    })?;
    loop {
        if is_cancelled() {
            return Ok(false);
        }
        let reservations = reserve_host(parts, gpu, &demand, is_cancelled)?;
        if is_cancelled() {
            drop(reservations);
            return Ok(false);
        }
        let reserved = reservations.reservations();
        let demoted = ask_one(inbox, scheduler, |reply| {
            Message::DemoteUnheld(number, Arc::clone(&blocks), reserved.clone(), reply)
        })?;
        drop(reservations);
        if let Some(failure) = &demoted.unkept {
            if is_cancelled() {
                return Ok(false);
            }
            bail!(
                "the host could not keep the cached blocks no request holds {where_desc}: {failure}"
            );
        }
        if is_cancelled() {
            return Ok(false);
        }
        if demoted.shortfall.iter().all(|&units| units == 0) || reserved.pairs().is_empty() {
            return Ok(true);
        }
        demand = demoted.shortfall;
    }
}

/// Reserves in each class's switch-time host region the exact `units[class]` the hand over or
/// planned release moves there; fails with the exact host byte shortfall when the host cannot
/// hold them, having reserved nothing.
fn reserve_host<'a>(
    parts: &Parts<'a>,
    gpu: [u8; 16],
    units: &[u32],
    is_cancelled: &dyn Fn() -> bool,
) -> Result<HostReservations<'a>> {
    if units.iter().all(|&count| count == 0) || is_cancelled() {
        return Ok(HostReservations::none(parts.head));
    }
    let info = reclaim::gpu_reclaim_info(parts.head, parts.binding, gpu)?;
    let host = HostContext {
        background: parts.background,
        schedulers: parts.schedulers,
        head: parts.head,
        binding: parts.binding,
        switch_host: parts.switch_host,
        config: parts.config,
        gpu,
        host_link_bps: info.host_link_bytes_per_second,
        is_cancelled,
    };
    match reserve_switch_host_for(&host, units)? {
        Ok(reservations) => Ok(reservations),
        Err(missing) => {
            bail!("the host lacks {missing} bytes to keep the KV the hand over moves there")
        }
    }
}

/// Answers `Event::Hand { gpu, command, request }`: hands `request` over to the deployment's
/// other epoch and reports `command` done once it holds nothing in this epoch's device memory.
///
/// # Errors
///
/// No scheduler that holds the request, a host that cannot keep its KV, a refusal of the pool, or
/// a scheduler that stopped.
pub(crate) fn hand(
    parts: &Parts<'_>,
    gpu: [u8; 16],
    command: u64,
    request: RequestKey,
) -> Result<()> {
    // A session opened in an interface older than the swap-out cannot move a lent owner to the
    // host: the request is not lent at all then, and the command fails with the reason.
    let (open, opened) = epoch::session(parts.head)?;
    let agreed = open
        .versions()
        .and_then(|offered| opened.agreed_version(offered));
    if agreed.is_none_or(|version| version < SWAP_OUT) {
        bail!(
            "the epoch's buffer pool session speaks version {agreed:?} of its interface, which \
             cannot swap a lent owner out (from version {SWAP_OUT})"
        );
    }
    let known = lock(parts.plans)
        .gpus
        .get(&gpu)
        .and_then(|plan| plan.holders.get(&request).copied());
    // The scheduler that reported the request as a holder, or else each in turn.
    let order: Vec<usize> = match known {
        Some(scheduler) => vec![scheduler],
        None => (0..parts.schedulers.len()).collect(),
    };
    for scheduler in order {
        let inbox = parts
            .schedulers
            .get(scheduler)
            .ok_or_else(|| stopped(scheduler))?;
        let (reply, replies) = crossbeam_channel::bounded(2);
        inbox
            .send(Message::Hand(request, reply))
            .map_err(|_| stopped(scheduler))?;
        let units = match receive(replies.clone())?.ok_or_else(|| stopped(scheduler))? {
            Handed::Absent => continue,
            Handed::Done => {
                forget_handed(parts.plans, request);
                return command_done(parts, gpu, command);
            }
            Handed::Failed(reason) => return Err(anyhow!(reason)),
            Handed::Lent { units } => units,
        };
        let never = || false;
        let reservations = match reserve_host(parts, gpu, &units, &never) {
            Ok(reservations) => reservations,
            Err(error) => {
                let reason = format!("{error:#}");
                let _ = inbox.send(Message::SwapOut(request, Err(reason)));
                return Err(error);
            }
        };
        let swap_reservations = reservations.reservations();
        if !swap_reservations.pairs().is_empty()
            && agreed.is_none_or(|version| version < RESERVED_SWAP_OUT)
        {
            let reason = format!(
                "the epoch's buffer pool session speaks version {agreed:?} of its interface, \
                 which cannot pass host reservations to a swap-out (from version \
                 {RESERVED_SWAP_OUT})"
            );
            let _ = inbox.send(Message::SwapOut(request, Err(reason.clone())));
            bail!(reason);
        }
        inbox
            .send(Message::SwapOut(request, Ok(swap_reservations)))
            .map_err(|_| stopped(scheduler))?;
        let outcome = receive(replies)?.ok_or_else(|| stopped(scheduler))?;
        drop(reservations);
        return match outcome {
            Handed::Done => {
                tracing::info!(
                    gpu = %platform::DeviceUuid(gpu),
                    command,
                    origin = request.origin,
                    number = request.request,
                    "handed a request over to the deployment's other epoch"
                );
                forget_handed(parts.plans, request);
                command_done(parts, gpu, command)
            }
            Handed::Failed(reason) => Err(anyhow!(reason)),
            other => Err(anyhow!("an unexpected answer to a swap-out: {other:?}")),
        };
    }
    // No scheduler holds the request: it ended, so it holds nothing.
    forget_handed(parts.plans, request);
    command_done(parts, gpu, command)
}

/// Forgets `request` as a holder of every object of every GPU's plan: it was handed over, or it
/// ended, and holds nothing in this epoch's device memory any more. The Storage Server took it out
/// of its book's holders when the command was done, so a later plan that restates the objects
/// names it no more.
fn forget_handed(plans: &Mutex<Plans>, request: RequestKey) {
    let mut plans = lock(plans);
    plans.handed.insert(request);
    for plan in plans.gpus.values_mut() {
        plan.holders.remove(&request);
        for chunk in &mut plan.chunks {
            chunk.forget(|key| *key == request);
        }
        for waits in plan.returns.values_mut() {
            waits.retain(|&(key, _)| key != request);
        }
        plan.returns.retain(|_, waits| !waits.is_empty());
        for object in &mut plan.objects {
            object.holders.retain(|&(key, _)| key != request);
        }
    }
}

/// States the plan of `gpu` to the Storage Server that owns it: this host's, or a peer's.
fn report_plan(
    parts: &Parts<'_>,
    gpu: [u8; 16],
    steps: Vec<ReleaseStep>,
    complete: bool,
    lends: Vec<RequestKey>,
) -> Result<()> {
    if parts
        .binding
        .report_peer_release_plan(gpu, &steps, complete, &lends)?
    {
        return Ok(());
    }
    parts.head.release_plan(gpu, steps, complete, lends)
}

/// Reports `command` on `gpu` done to the Storage Server that owns the GPU.
fn command_done(parts: &Parts<'_>, gpu: [u8; 16], command: u64) -> Result<()> {
    if parts.binding.report_peer_command_done(gpu, command)? {
        return Ok(());
    }
    parts.head.command_done(gpu, command)
}

/// Reports to the Storage Server that owns `gpu` that a hand over command failed with `error`:
/// it refuses the demands waiting on this epoch with the cause, so none waits for an answer that
/// never comes.
pub(crate) fn report_failed(parts: &Parts<'_>, gpu: [u8; 16], error: &anyhow::Error) {
    let reason = format!("{error:#}");
    tracing::error!(gpu = %platform::DeviceUuid(gpu), %reason, "a hand over command failed");
    if let Err(report) = reclaim::report_reclaim_failed(parts.head, parts.binding, gpu, &reason) {
        tracing::warn!(
            gpu = %platform::DeviceUuid(gpu),
            error = %report,
            "reporting the failed hand over command to the Storage Server failed"
        );
    }
}

/// Answers `Event::LiftReclaim { gpu }` for the plans: the Storage Server ended the release
/// plan of `gpu`. Any region whose planned objects and in-flight planning are now clear across
/// all GPUs is unfenced immediately via `Message::Fence(region, Vec::new())`; once no GPU has a
/// standing plan, global `Message::Unfence` clears any remaining fences while handed requests'
/// terminals stay held until the switch itself ends ([`end_switch`]) or this epoch drains.
/// Returns `true` when every GPU's handover release plan is now cleared.
pub(crate) fn lift(schedulers: &[Sender<Message>], plans: &Mutex<Plans>, gpu: [u8; 16]) -> bool {
    let (all_cleared, cleared_fences) = {
        let mut plans = lock(plans);
        plans.gpus.remove(&gpu);
        plans.planning.remove(&gpu);
        plans.active.remove(&gpu);
        let all_cleared = !plans.is_active();
        if all_cleared {
            plans.fenced.clear();
            (true, Vec::new())
        } else {
            (false, plans.drain_cleared_fences())
        }
    };
    if all_cleared {
        for inbox in schedulers {
            let _ = inbox.send(Message::Unfence);
        }
    } else {
        lift_cleared_fences(schedulers, cleared_fences);
    }
    all_cleared
}

/// Ends the switch for the plans of an epoch that keeps serving (after rollback or once no other
/// epoch shares the GPU): clears every plan and handed record, lifts any remaining fence, and
/// releases the held terminals of handed requests (`Message::ReleaseHanded`).
pub(crate) fn end_switch(schedulers: &[Sender<Message>], plans: &Mutex<Plans>) {
    let mut plans = lock(plans);
    plans.gpus.clear();
    plans.planning.clear();
    plans.active.clear();
    plans.fenced.clear();
    plans.handed.clear();
    for inbox in schedulers {
        let _ = inbox.send(Message::ReleaseHanded);
    }
}

#[cfg(test)]
mod tests {
    use storage::runtime::GroupId;

    use super::*;

    fn segment(region: u8, segment: usize, holders: &[u64]) -> Object {
        Object {
            region,
            segment,
            bytes: 100,
            holders: holders
                .iter()
                .map(|&request| (RequestKey { origin: 1, request }, false))
                .collect(),
        }
    }

    fn chunk(group: u8, chunk: u32, holders: &[u64]) -> StepObject {
        StepObject::new(
            GroupId(group),
            chunk,
            200,
            holders
                .iter()
                .map(|&request| RequestKey { origin: 1, request })
                .collect(),
        )
    }

    /// A plan states its step-page chunks of no chain beside the regions' tail segments, each
    /// chunk with the requests whose rows lie in it; a later plan states the objects that remain
    /// in the order it first listed them, leaves out the chunks a release took wherever they
    /// stood, and appends what it lists for the first time.
    #[test]
    fn a_later_plan_keeps_the_remaining_objects_in_order_and_appends_new_chunks() {
        let mut plan = GpuPlan {
            objects: vec![segment(2, 5, &[7])],
            chunks: vec![chunk(0, 1, &[]), chunk(0, 3, &[8, 9])],
            ..GpuPlan::default()
        };
        let first = ordered_steps(&mut plan);
        let names: Vec<u64> = first.iter().map(|step| step.object).collect();
        assert_eq!(names, plan.order);
        assert_eq!(first[0].chain, Some(2));
        assert_eq!(first[1].chain, None);
        assert!(first[1].holders.is_empty());
        assert_eq!(first[2].chain, None);
        assert_eq!(
            first[2]
                .holders
                .iter()
                .map(|holder| holder.request.request)
                .collect::<Vec<_>>(),
            vec![8, 9]
        );

        // Chunk 1 was released; a new tail segment and a new chunk are listed.
        plan.chunks.retain(|object| object.id() != names[1]);
        plan.objects.push(segment(2, 4, &[]));
        plan.chunks.push(chunk(1, 0, &[]));
        let later = ordered_steps(&mut plan);
        let later_names: Vec<u64> = later.iter().map(|step| step.object).collect();
        assert_eq!(&later_names[..2], &[names[0], names[2]]);
        assert_eq!(later_names.len(), 4);
        assert!(!later_names.contains(&names[1]));
    }

    fn holders(entries: &[(u64, bool)], foreign: bool) -> SegmentHolders {
        SegmentHolders {
            holders: entries
                .iter()
                .map(|&(request, import)| (RequestKey { origin: 1, request }, import))
                .collect(),
            foreign,
        }
    }

    #[test]
    fn releasable_compact_floor_selects_exact_floor_for_running_holders_and_respects_foreign_cuts()
    {
        let ascending = [10, 11, 12];

        // No holders, or only already-lent (`import == true`) holders: no compaction needed.
        assert_eq!(
            releasable_compact_floor(
                &ascending,
                &[
                    holders(&[], false),
                    holders(&[(1, true)], false),
                    holders(&[], false)
                ],
                8,
            ),
            None
        );

        // Live running holder (`import == false`) with no foreign owner: compacts to cross-GPU `floor`.
        assert_eq!(
            releasable_compact_floor(
                &ascending,
                &[
                    holders(&[], false),
                    holders(&[(2, false)], false),
                    holders(&[], false)
                ],
                8,
            ),
            Some(8)
        );

        // Live running holder above a foreign owner at segment 10: compacts only `[11..)` above
        // the foreign cut, never demoting or compacting below segment 10.
        assert_eq!(
            releasable_compact_floor(
                &ascending,
                &[
                    holders(&[(3, false)], true),
                    holders(&[], false),
                    holders(&[(4, false)], false)
                ],
                8,
            ),
            Some(11)
        );

        // Running holder exists only below a foreign cut at segment 11 while segment 12 is empty:
        // releasable suffix `[12..)` has no running holders, so skip compaction.
        assert_eq!(
            releasable_compact_floor(
                &ascending,
                &[
                    holders(&[(3, false)], false),
                    holders(&[], true),
                    holders(&[], false)
                ],
                8,
            ),
            None
        );
    }

    #[test]
    fn region_grew_while_unlocked_detects_growth_and_reborrow_and_accepts_shrink() {
        let base = crate::storage::pool::info::DualLayout {
            peer_region: 1,
            mapped: 10,
            peer_mapped: 10,
            peer_borrowed: 0,
            peer_borrowed_floor: 10,
            peer_borrowed_slots: Vec::new(),
            peer_relocation_aliases: Vec::new(),
            parked_owned: 0,
            peer_parked_owned: 0,
            borrowed_tail: 0,
            owned: 10,
            seg_units: 64,
        };
        assert!(!region_grew_while_unlocked(
            Some(&base),
            Some(&base),
            &[(10, 10), (10, 10)],
            &[(10, 10), (10, 10)],
            false
        ));
        let shrunk = crate::storage::pool::info::DualLayout {
            mapped: 8,
            owned: 8,
            ..base.clone()
        };
        assert!(!region_grew_while_unlocked(
            Some(&base),
            Some(&shrunk),
            &[(10, 10), (10, 10)],
            &[(8, 8), (8, 8)],
            false
        ));
        let grown = crate::storage::pool::info::DualLayout {
            mapped: 11,
            owned: 11,
            ..base.clone()
        };
        assert!(region_grew_while_unlocked(
            Some(&base),
            Some(&grown),
            &[(10, 10), (10, 10)],
            &[(10, 10), (10, 10)],
            false
        ));
        assert!(region_grew_while_unlocked(
            None,
            None,
            &[(10, 10), (10, 10)],
            &[(10, 10), (11, 11)],
            false
        ));
        assert!(region_grew_while_unlocked(
            Some(&base),
            Some(&base),
            &[(10, 10), (10, 10)],
            &[(10, 10), (10, 10)],
            true
        ));
    }

    #[test]
    fn region_tail_gate_coalesces_sibling_compactions_and_blocks_releasing_until_done() {
        let gate = Arc::new(RegionTailGate::default());

        // Thread A claims compaction of region 1 down to 100 units.
        let mut guard_a = match gate.begin_compaction(1, 100, None) {
            CompactionSlot::Run(g) => g,
            _ => panic!("first compaction on idle region must run"),
        };

        // Sibling B needs only `kept = 120 >= 100`: must block until A finishes, then coalesce.
        let gate_b = Arc::clone(&gate);
        let (b_started_tx, b_started_rx) = crossbeam_channel::bounded(1);
        let (b_tx, b_rx) = crossbeam_channel::bounded(1);
        let handle_b = std::thread::spawn(move || {
            let _ = b_started_tx.send(());
            let coalesced = matches!(
                gate_b.begin_compaction(1, 120, None),
                CompactionSlot::Coalesced
            );
            let _ = b_tx.send(coalesced);
        });

        // Releaser D wants region 1: must wait until compaction clears.
        let gate_d = Arc::clone(&gate);
        let (d_started_tx, d_started_rx) = crossbeam_channel::bounded(1);
        let (d_tx, d_rx) = crossbeam_channel::bounded(1);
        let handle_d = std::thread::spawn(move || {
            let _ = d_started_tx.send(());
            let _rel = gate_d.begin_releasing(&[1]);
            let _ = d_tx.send(());
        });

        // Wait until both threads are actively parked inside `begin_compaction` / `begin_releasing`
        // (verified by observing neither has completed yet after startup).
        b_started_rx.recv().unwrap();
        d_started_rx.recv().unwrap();
        std::thread::sleep(std::time::Duration::from_millis(20));
        assert!(
            b_rx.try_recv().is_err(),
            "sibling B must wait while A compacts"
        );
        assert!(
            d_rx.try_recv().is_err(),
            "releaser D must wait while A compacts"
        );

        // Complete A successfully -> B coalesces without re-running, D acquires releasing cleanly.
        guard_a.mark_done();
        drop(guard_a);
        assert!(b_rx.recv().unwrap());
        d_rx.recv().unwrap();
        handle_b.join().unwrap();
        handle_d.join().unwrap();

        // Aborted compaction (dropped without `mark_done()`): waiting sibling must run, not coalesce.
        let aborted = match gate.begin_compaction(2, 50, None) {
            CompactionSlot::Run(g) => g,
            _ => panic!("expected Run on idle region 2"),
        };
        let gate_retry = Arc::clone(&gate);
        let (r_started_tx, r_started_rx) = crossbeam_channel::bounded(1);
        let (r_tx, r_rx) = crossbeam_channel::bounded(1);
        let handle_retry = std::thread::spawn(move || {
            let _ = r_started_tx.send(());
            let ran = matches!(
                gate_retry.begin_compaction(2, 50, None),
                CompactionSlot::Run(_)
            );
            let _ = r_tx.send(ran);
        });
        r_started_rx.recv().unwrap();
        std::thread::sleep(std::time::Duration::from_millis(20));
        assert!(r_rx.try_recv().is_err());
        drop(aborted);
        assert!(r_rx.recv().unwrap());
        handle_retry.join().unwrap();
    }

    /// A primary GPU releasing a shared region drops `RegionTailOp::Releasing` via
    /// `into_finishing` before running `pending_releases.finish()` (so sibling GPUs can enter
    /// `begin_releasing` without stalling behind VMM teardown), while keeping `finishing[region]`
    /// raised so the partner GPU blocks in `wait_finishing` before reporting `CommandDone(freed=0)`.
    /// Disjoint regions never wait on an unrelated region's finishing barrier.
    #[test]
    fn region_tail_gate_finish_barrier_blocks_shared_region_command_done_without_blocking_disjoint_regions()
     {
        let gate = Arc::new(RegionTailGate::default());

        // Primary GPU acquires `RegionTailOp::Releasing` on shared region 6, detaches its tail,
        // and atomically transitions to `RegionFinishGuard` before `pending_releases.finish()`.
        let primary_tail = gate.begin_releasing(&[6]).expect("not shutting down");
        let primary_finish = primary_tail.into_finishing(&[6]);
        assert!(gate.any_finishing(&[6]));
        assert!(!gate.any_finishing(&[10]));

        // Partner GPU on the same shared region 6 must NOT block in `begin_releasing` (local table
        // is already shrunk), detaches nothing, transitions cleanly, and then blocks in
        // `wait_finishing(&[6])` strictly until `primary_finish` drops.
        let gate_partner = Arc::clone(&gate);
        let (partner_entered_wait_tx, partner_entered_wait_rx) = crossbeam_channel::bounded(1);
        let (partner_done_tx, partner_done_rx) = crossbeam_channel::bounded(1);
        let partner = std::thread::spawn(move || {
            let partner_tail = gate_partner
                .begin_releasing(&[6])
                .expect("not shutting down");
            let partner_finish = partner_tail.into_finishing(&[]);
            drop(partner_finish);
            let _ = partner_entered_wait_tx.send(());
            assert!(gate_partner.wait_finishing(&[6]));
            let _ = partner_done_tx.send(());
        });

        partner_entered_wait_rx.recv().unwrap();
        // A disjoint replica releasing region 10 must complete `wait_finishing` immediately.
        assert!(gate.wait_finishing(&[10]));

        std::thread::sleep(std::time::Duration::from_millis(20));
        assert!(
            partner_done_rx.try_recv().is_err(),
            "partner GPU must wait for primary's pending_releases.finish() before CommandDone"
        );

        // Once primary finishes its Storage Server release RPCs and drops `primary_finish`,
        // partner unblocks immediately and `any_finishing(&[6])` clears.
        drop(primary_finish);
        partner_done_rx.recv().unwrap();
        partner.join().unwrap();
        assert!(!gate.any_finishing(&[6]));
    }

    /// A wire-later `Event::LiftReclaim` wakes and cancels a superseded `DescribeRelease` parked
    /// in either `wait_finishing_unless` or `begin_compaction` without disturbing other GPUs,
    /// while a subsequent `DescribeRelease` stamped after the lift proceeds normally.
    #[test]
    fn region_tail_gate_wire_lift_cancels_waiting_describe_release_and_allows_subsequent_describe()
    {
        let gate = Arc::new(RegionTailGate::default());
        let gpu_a = [0xAA_u8; 16];
        let gpu_b = [0xBB_u8; 16];

        let seq_before = gate.record_describe();
        assert!(!gate.is_lifted_after(gpu_a, seq_before));

        // Hold a finishing barrier on region 6 and an active compaction on region 7.
        let finish_guard = gate
            .begin_releasing(&[6])
            .expect("not shutting down")
            .into_finishing(&[6]);
        let compact_guard = match gate.begin_compaction(7, 10, None) {
            CompactionSlot::Run(g) => g,
            _ => panic!("expected Run on idle region 7"),
        };

        let gate_w1 = Arc::clone(&gate);
        let (w1_start_tx, w1_start_rx) = crossbeam_channel::bounded(1);
        let (w1_tx, w1_rx) = crossbeam_channel::bounded(1);
        let w1 = std::thread::spawn(move || {
            let _ = w1_start_tx.send(());
            let proceeded = gate_w1.wait_finishing_unless(&[6], Some((gpu_a, seq_before)));
            let _ = w1_tx.send(proceeded);
        });

        let gate_w2 = Arc::clone(&gate);
        let (w2_start_tx, w2_start_rx) = crossbeam_channel::bounded(1);
        let (w2_tx, w2_rx) = crossbeam_channel::bounded(1);
        let w2 = std::thread::spawn(move || {
            let _ = w2_start_tx.send(());
            let cancelled = matches!(
                gate_w2.begin_compaction(7, 10, Some((gpu_a, seq_before))),
                CompactionSlot::Cancelled
            );
            let _ = w2_tx.send(cancelled);
        });

        let gate_w3 = Arc::clone(&gate);
        let (w3_start_tx, w3_start_rx) = crossbeam_channel::bounded(1);
        let (w3_tx, w3_rx) = crossbeam_channel::bounded(1);
        let w3 = std::thread::spawn(move || {
            let _ = w3_start_tx.send(());
            let proceeded = gate_w3.wait_finishing_unless(&[6], Some((gpu_b, seq_before)));
            let _ = w3_tx.send(proceeded);
        });

        w1_start_rx.recv().unwrap();
        w2_start_rx.recv().unwrap();
        w3_start_rx.recv().unwrap();
        std::thread::sleep(std::time::Duration::from_millis(20));
        assert!(w1_rx.try_recv().is_err());
        assert!(w2_rx.try_recv().is_err());
        assert!(w3_rx.try_recv().is_err());

        // Lift `gpu_a`: W1 and W2 must wake and cancel immediately even while guards stay held;
        // `gpu_b` (W3) must remain blocked until `finish_guard` drops.
        gate.record_lift(gpu_a);
        assert!(gate.is_lifted_after(gpu_a, seq_before));
        assert!(!w1_rx.recv().unwrap(), "gpu_a wait_finishing must cancel");
        assert!(w2_rx.recv().unwrap(), "gpu_a begin_compaction must cancel");
        w1.join().unwrap();
        w2.join().unwrap();
        std::thread::sleep(std::time::Duration::from_millis(20));
        assert!(
            w3_rx.try_recv().is_err(),
            "lifting gpu_a must not cancel unrelated gpu_b"
        );

        drop(finish_guard);
        drop(compact_guard);
        assert!(
            w3_rx.recv().unwrap(),
            "gpu_b must proceed once finish_guard drops"
        );
        w3.join().unwrap();

        // A new DescribeRelease arriving strictly after the lift is not superseded.
        let seq_after = gate.record_describe();
        assert!(!gate.is_lifted_after(gpu_a, seq_after));
        assert!(gate.wait_finishing_unless(&[6], Some((gpu_a, seq_after))));
    }

    /// Orderly epoch shutdown (`record_shutdown`) immediately wakes and cancels every waiter
    /// parked in `begin_releasing`, `begin_compaction`, `wait_finishing`, and
    /// `wait_finishing_unless` so shutdown never stalls behind or emits stale peer RPCs.
    #[test]
    fn region_tail_gate_shutdown_wakes_and_cancels_all_parked_handover_waiters() {
        let gate = Arc::new(RegionTailGate::default());
        let gpu = [0xCC_u8; 16];

        let finish_guard = gate
            .begin_releasing(&[6])
            .expect("not shutting down")
            .into_finishing(&[6]);
        let compact_guard = match gate.begin_compaction(7, 10, None) {
            CompactionSlot::Run(g) => g,
            _ => panic!("expected Run on idle region 7"),
        };

        let g_rel = Arc::clone(&gate);
        let (rel_s_tx, rel_s_rx) = crossbeam_channel::bounded(1);
        let (rel_tx, rel_rx) = crossbeam_channel::bounded(1);
        let t_rel = std::thread::spawn(move || {
            let _ = rel_s_tx.send(());
            let _ = rel_tx.send(g_rel.begin_releasing(&[7]).is_none());
        });

        let g_cmp = Arc::clone(&gate);
        let (cmp_s_tx, cmp_s_rx) = crossbeam_channel::bounded(1);
        let (cmp_tx, cmp_rx) = crossbeam_channel::bounded(1);
        let t_cmp = std::thread::spawn(move || {
            let _ = cmp_s_tx.send(());
            let cancelled = matches!(
                g_cmp.begin_compaction(7, 10, None),
                CompactionSlot::Cancelled
            );
            let _ = cmp_tx.send(cancelled);
        });

        let g_fin = Arc::clone(&gate);
        let (fin_s_tx, fin_s_rx) = crossbeam_channel::bounded(1);
        let (fin_tx, fin_rx) = crossbeam_channel::bounded(1);
        let t_fin = std::thread::spawn(move || {
            let _ = fin_s_tx.send(());
            let _ = fin_tx.send(!g_fin.wait_finishing(&[6]));
        });

        let g_fin_u = Arc::clone(&gate);
        let (fin_u_s_tx, fin_u_s_rx) = crossbeam_channel::bounded(1);
        let (fin_u_tx, fin_u_rx) = crossbeam_channel::bounded(1);
        let t_fin_u = std::thread::spawn(move || {
            let _ = fin_u_s_tx.send(());
            let _ = fin_u_tx.send(!g_fin_u.wait_finishing_unless(&[6], Some((gpu, 1))));
        });

        rel_s_rx.recv().unwrap();
        cmp_s_rx.recv().unwrap();
        fin_s_rx.recv().unwrap();
        fin_u_s_rx.recv().unwrap();
        std::thread::sleep(std::time::Duration::from_millis(20));
        assert!(rel_rx.try_recv().is_err());
        assert!(cmp_rx.try_recv().is_err());
        assert!(fin_rx.try_recv().is_err());
        assert!(fin_u_rx.try_recv().is_err());

        gate.record_shutdown();
        assert!(
            rel_rx.recv().unwrap(),
            "begin_releasing must cancel on shutdown"
        );
        assert!(
            cmp_rx.recv().unwrap(),
            "begin_compaction must cancel on shutdown"
        );
        assert!(
            fin_rx.recv().unwrap(),
            "wait_finishing must cancel on shutdown"
        );
        assert!(
            fin_u_rx.recv().unwrap(),
            "wait_finishing_unless must cancel on shutdown"
        );
        t_rel.join().unwrap();
        t_cmp.join().unwrap();
        t_fin.join().unwrap();
        t_fin_u.join().unwrap();

        // Subsequent calls after shutdown also cancel immediately without blocking.
        assert!(gate.begin_releasing(&[6]).is_none());
        assert!(!gate.wait_finishing(&[6]));
        assert!(matches!(
            gate.begin_compaction(6, 1, None),
            CompactionSlot::Cancelled
        ));
        drop(finish_guard);
        drop(compact_guard);
    }

    /// Regression for `#1350` (Curve 3 S7 Spike #2A — per-region `Plans` scoping and immediate
    /// per-region fence release on disjoint DP4 / DEP4 GPUs):
    /// 1. While GPU B (`region 9/10`) is still mid-`describe_release` (`planning`) or holds
    ///    unreleased planned objects, once GPU A (`region 3/4`) empties its planned objects,
    ///    `is_active_for_regions(&[3, 4])` becomes `false` immediately while whole-epoch
    ///    `is_active()` and `is_active_for_regions(&[9, 10])` remain `true`.
    /// 2. `drain_cleared_fences` immediately returns GPU A's `kv_ro` (`4`) and peer-fenced `kv_rw`
    ///    (`3`) without touching GPU B's fenced regions (`9`, `10`).
    /// 3. Shared multi-GPU regions (TP4/TP8) stay active and fenced until EVERY GPU sharing the
    ///    region clears its planned objects, `planning` scope, and `tail_gate`.
    /// 4. `handover::lift(gpu_a)` immediately lifts ONLY `gpu_a`'s cleared fences via per-region
    ///    `Message::Fence(region, Vec::new())` (never sending global `Message::Unfence` while
    ///    sibling `gpu_b` remains active); lifting `gpu_b` then sends global `Message::Unfence`.
    #[test]
    fn plans_scopes_expand_blocking_and_unfencing_per_region_across_disjoint_and_shared_gpus() {
        const GPU_A: [u8; 16] = [0xA1; 16];
        const GPU_B: [u8; 16] = [0xB2; 16];

        let plans = Mutex::new(Plans::default());

        // 1. Disjoint DP4 GPUs: GPU_A owns `{3, 4}` (sched 0), GPU_B owns `{9, 10}` (sched 1).
        let mut guard_a = ActivePlanGuard::enter(&plans, GPU_A, Some(BTreeSet::from([3, 4])));
        let guard_b = ActivePlanGuard::enter(&plans, GPU_B, Some(BTreeSet::from([9, 10])));
        {
            let mut p = lock(&plans);
            p.record_fence(4, 0, 4);
            p.record_fence(3, 0, 4); // peer-borrowed kv_rw fence owned by planned kv_ro 4
            p.record_fence(10, 1, 10);
            assert!(p.is_active());
            assert!(p.is_active_for_regions(&[3, 4]));
            assert!(p.is_active_for_regions(&[9, 10]));
            assert!(!p.is_active_for_regions(&[6, 7]));
        }

        // GPU_A commits plan with object on region 4, then drops its planning guard.
        {
            let mut p = lock(&plans);
            let mut plan_a = GpuPlan::default();
            plan_a.objects.push(segment(4, 189, &[]));
            p.gpus.insert(GPU_A, plan_a);
            guard_a.commit();
        }
        drop(guard_a);
        {
            let mut p = lock(&plans);
            // Planned object still unreleased on region 4 -> `[3, 4]` stays blocked & fenced.
            assert!(p.is_active_for_regions(&[3, 4]));
            assert!(p.drain_cleared_fences().is_empty());
        }

        // GPU_A finishes releasing its planned object on region 4 while GPU_B is STILL planning!
        {
            let mut p = lock(&plans);
            p.gpus.get_mut(&GPU_A).unwrap().objects.clear();
            assert!(
                p.is_active(),
                "whole-epoch is_active must remain true until LiftReclaim"
            );
            assert!(
                !p.is_active_for_regions(&[3, 4]),
                "disjoint GPU_A regions [3, 4] must unblock ExpandArena immediately after release"
            );
            assert!(
                p.is_active_for_regions(&[9, 10]),
                "sibling GPU_B regions [9, 10] must stay blocked while GPU_B is planning"
            );
            assert_eq!(
                p.drain_cleared_fences(),
                vec![(0, 3), (0, 4)],
                "both cleared kv_ro (4) and its peer-fenced kv_rw (3) must unfence immediately"
            );
            // GPU_B's fence on region 10 stays tracked.
            assert!(p.fenced.contains_key(&10));
        }

        // 2. Shared multi-GPU region safety: GPU_A and GPU_B share region 1.
        drop(guard_b);
        {
            let mut p = lock(&plans);
            p.gpus.clear();
            p.active.clear();
            p.fenced.clear();

            let mut plan_a = GpuPlan::default();
            plan_a.objects.push(segment(1, 10, &[]));
            let mut plan_b = GpuPlan::default();
            plan_b.objects.push(segment(1, 10, &[]));
            p.gpus.insert(GPU_A, plan_a);
            p.gpus.insert(GPU_B, plan_b);
            p.active.insert(GPU_A);
            p.active.insert(GPU_B);
            p.record_fence(1, 0, 1);

            // GPU_A empties its copy of region 1 while GPU_B still holds segment 10.
            p.gpus.get_mut(&GPU_A).unwrap().objects.clear();
            assert!(
                p.is_active_for_regions(&[0, 1]),
                "shared TP region 1 must stay blocked while GPU_B still holds planned objects"
            );
            assert!(
                p.drain_cleared_fences().is_empty(),
                "shared TP region 1 must NOT unfence prematurely while GPU_B holds planned objects"
            );

            // Once GPU_B also empties region 1 (and tail_gate is idle), region 1 clears cleanly.
            let tail_gate = Arc::clone(&p.tail_gate);
            let busy = tail_gate.begin_releasing(&[1]).unwrap();
            p.gpus.get_mut(&GPU_B).unwrap().objects.clear();
            assert!(
                p.is_active_for_regions(&[0, 1]),
                "tail_gate busy on region 1 must still keep [0, 1] blocked"
            );
            assert!(p.drain_cleared_fences().is_empty());
            drop(busy);
            assert!(!p.is_active_for_regions(&[0, 1]));
            assert_eq!(p.drain_cleared_fences(), vec![(0, 1)]);
        }

        // 3. Per-GPU `lift` unfences ONLY lifted GPU's regions while sibling GPU remains active.
        let (s0_tx, s0_rx) = crossbeam_channel::unbounded();
        let (s1_tx, s1_rx) = crossbeam_channel::unbounded();
        let scheds = [s0_tx, s1_tx];
        {
            let mut p = lock(&plans);
            p.gpus.clear();
            p.active.clear();
            p.fenced.clear();
            let mut plan_a = GpuPlan::default();
            plan_a.objects.push(segment(4, 189, &[]));
            let mut plan_b = GpuPlan::default();
            plan_b.objects.push(segment(10, 189, &[]));
            p.gpus.insert(GPU_A, plan_a);
            p.gpus.insert(GPU_B, plan_b);
            p.active.insert(GPU_A);
            p.active.insert(GPU_B);
            p.record_fence(4, 0, 4);
            p.record_fence(10, 1, 10);
        }

        assert!(
            !lift(&scheds, &plans, GPU_A),
            "lifting GPU_A while GPU_B is active must return all_cleared = false"
        );
        assert!(matches!(
            s0_rx.try_recv(),
            Ok(Message::Fence(4, ref ranges)) if ranges.is_empty()
        ));
        assert!(s0_rx.try_recv().is_err());
        assert!(
            s1_rx.try_recv().is_err(),
            "sibling scheduler 1 must NOT be unfenced while GPU_B remains active"
        );
        {
            let p = lock(&plans);
            assert!(!p.is_active_for_regions(&[3, 4]));
            assert!(p.is_active_for_regions(&[9, 10]));
        }

        assert!(
            lift(&scheds, &plans, GPU_B),
            "lifting final GPU_B must return all_cleared = true"
        );
        assert!(matches!(s0_rx.try_recv(), Ok(Message::Unfence)));
        assert!(matches!(s1_rx.try_recv(), Ok(Message::Unfence)));

        // 4. Synthetic `insert_active_for_test` remains conservatively active for all regions.
        {
            let mut p = lock(&plans);
            p.insert_active_for_test(GPU_A);
            assert!(p.is_active_for_regions(&[3, 4]));
            assert!(p.is_active_for_regions(&[9, 10]));
        }
    }
}

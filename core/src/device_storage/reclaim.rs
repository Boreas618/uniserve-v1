//! Per-GPU serial device measurement windows, FIFO pending queue, and standing reclaim demands
//! (`DeviceReclaim.tla`).
//!
//! Storage Server composes [`ReclaimQueue`] beside [`super::DeviceStorage`] so its main poll loop
//! never blocks waiting for a GPU window or a serving engine's KV offload/segment withdrawal:
//!
//! - **Device measurement windows**: at most one process (a worker or the Transfer Server) holds a
//!   GPU's window at a time; later callers wait in FIFO order and are granted the window as soon as
//!   the holder exits or dies.
//! - **Standing reclaim demands**: a reclaim target `(gpu, deployment, epoch)` is ledger state, not
//!   a one-shot message. Live processes of that epoch receive [`ReclaimOutput::SendReclaim`] at
//!   once; if the replaced replica has no live process (dead or restarting), the demand stays in
//!   state and is re-emitted the instant a relaunched process of that epoch connects.
//! - **Liveness**: under weak fairness of engine reclaim replies, process/epoch loss, window exit,
//!   and update deadline expiry (`Expire` / `ExpireOne`), every pending request reaches either
//!   [`ReclaimOutput::PendingGranted`] or [`ReclaimOutput::PendingRefused`].

use std::collections::VecDeque;

use vstd::prelude::*;

use super::types::{DeploymentId, EpochId, ItemId, LocationId, ProcId};
use crate::machine::Machine;

verus! {

/// Unique identifier of one pending allocation/reclaim request.
pub type PendingId = u64;

/// Who holds or waits on a GPU's serial device measurement window, or owns a pending request.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WindowOwner {
    Proc(ProcId),
    TransferServer,
}

/// Why a pending request was refused.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReclaimRefusal {
    /// Every other epoch holding storage on the GPU reported nothing more reclaimable.
    Exhausted,
    /// No other epoch holds reclaimable storage on the GPU.
    NothingToReclaim,
    /// The requesting process or Transfer Server disconnected or died.
    RequesterGone,
    /// The update's deadline expired or the update was abandoned / rolled back.
    Deadline,
    /// Duplicate request identifier, zero bytes, or unknown requester.
    Invalid,
}

/// One pending request waiting in FIFO order on `gpu`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PendingEntry {
    pub id: PendingId,
    pub requester: WindowOwner,
    pub gpu: LocationId,
    pub deployment: Option<DeploymentId>,
    pub epoch: Option<EpochId>,
    pub bytes: u64,
    /// Other `(deployment, epoch)` pairs on `gpu` whose reclaim may free room for this request.
    pub targets: Vec<(DeploymentId, EpochId)>,
}

/// Standing reclaim demand on `gpu` against `(deployment, epoch)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ReclaimDemand {
    pub gpu: LocationId,
    pub deployment: DeploymentId,
    pub epoch: EpochId,
    pub bytes: u64,
    /// Whether `(deployment, epoch)` has reported nothing more reclaimable for `bytes`.
    pub exhausted: bool,
}

/// Active driver-measured overrun residual on `gpu` above soft quota or startup device room.
///
/// Tracked directly inside [`ReclaimQueue`] so overrun reclaim demands share the single
/// [`ReclaimQueue::demands`] table (with automatic re-notification on predecessor restart and
/// cleanup on owner disconnect) instead of maintaining a parallel backend shadow state machine.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct OverrunEntry {
    pub owner: WindowOwner,
    pub gpu: LocationId,
    pub item: ItemId,
    pub bytes: u64,
    /// Reclaimable `(deployment, epoch)` pairs on `gpu` notified to absorb this overrun.
    pub targets: Vec<(DeploymentId, EpochId)>,
}

/// Inputs to [`ReclaimQueue`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ReclaimInput {
    /// Worker process or engine head `proc_id` of `(deployment, epoch)` connected.
    ///
    /// When `reclaimable` is true, `(deployment, epoch)` is recorded as a reclaimable engine
    /// epoch until retired via [`Self::EpochRetired`].
    ProcConnected {
        proc_id: ProcId,
        deployment: DeploymentId,
        epoch: EpochId,
        reclaimable: bool,
    },
    /// Engine epoch `(deployment, epoch)` retired and can no longer receive reclaim demands.
    EpochRetired {
        deployment: DeploymentId,
        epoch: EpochId,
    },
    /// Worker process `proc_id` disconnected or exited.
    ProcGone {
        proc_id: ProcId,
    },
    /// The Transfer Server disconnected or exited.
    TransferServerGone,
    /// `owner` asks to enter GPU `gpu`'s serial device measurement window.
    EnterWindow {
        owner: WindowOwner,
        gpu: LocationId,
        tag: u64,
    },
    /// `owner` exits GPU `gpu`'s serial device measurement window.
    ExitWindow {
        owner: WindowOwner,
        gpu: LocationId,
    },
    /// Records, updates, or clears (`bytes == 0`) an active physical driver-measured overrun
    /// residual for `(owner, gpu, item)` and reconciles the single standing reclaim demand table.
    SetOverrun {
        owner: WindowOwner,
        gpu: LocationId,
        item: ItemId,
        bytes: u64,
        targets: Vec<(DeploymentId, EpochId)>,
    },
    /// Enqueue a pending request `id` on `gpu`: either a reclaiming entry (`bytes > 0` with
    /// non-empty `targets`) or a first-class FIFO-only wait entry (`bytes == 0` with empty
    /// `targets`, waiting behind an active window, overrun, or earlier FIFO entry).
    Enqueue {
        id: PendingId,
        requester: WindowOwner,
        gpu: LocationId,
        deployment: Option<DeploymentId>,
        epoch: Option<EpochId>,
        bytes: u64,
        targets: Vec<(DeploymentId, EpochId)>,
    },
    /// Promote the FIFO head zero-shortfall entry `id` on its GPU in place to an active reclaim
    /// demand (`bytes > 0`) targeting `targets`, or refuse it with `NothingToReclaim` if no
    /// non-self target exists.
    Promote {
        id: PendingId,
        bytes: u64,
        targets: Vec<(DeploymentId, EpochId)>,
    },
    /// Worker `proc_id` replied to a reclaim on `gpu` (`exhausted`: nothing more reclaimable).
    Reclaimed {
        proc_id: ProcId,
        gpu: LocationId,
        exhausted: bool,
    },
    /// Storage or lost reservations of `(deployment, epoch)` on `gpu` were released.
    TargetReleased {
        gpu: LocationId,
        deployment: DeploymentId,
        epoch: EpochId,
    },
    /// Storage Server re-evaluated pending request `id` against `DeviceStorage`.
    Resolve {
        id: PendingId,
        granted: bool,
    },
    /// Update deadline expired or update abandoned/rolled back for `(deployment, epoch)`.
    Expire {
        deployment: DeploymentId,
        epoch: EpochId,
    },
    /// Single pending request deadline expired or cancelled.
    ExpireOne {
        id: PendingId,
    },
}

/// Outputs produced by [`ReclaimQueue`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ReclaimOutput {
    /// `owner` now exclusively holds `gpu`'s device measurement window.
    WindowGranted {
        owner: WindowOwner,
        gpu: LocationId,
        tag: u64,
    },
    /// `owner` is waiting in FIFO order for `gpu`'s device measurement window.
    WindowQueued {
        owner: WindowOwner,
        gpu: LocationId,
        tag: u64,
    },
    /// `owner` exited `gpu`'s device measurement window.
    WindowExited {
        owner: WindowOwner,
        gpu: LocationId,
    },
    /// A window input was refused without changing state.
    WindowRefused {
        owner: WindowOwner,
        gpu: LocationId,
        tag: u64,
    },
    /// Pending request `id` was queued on `gpu`.
    PendingQueued {
        id: PendingId,
        gpu: LocationId,
    },
    /// Pending request `id` was granted and removed from the queue.
    PendingGranted {
        id: PendingId,
        requester: WindowOwner,
        gpu: LocationId,
    },
    /// Pending request `id` was refused and removed from the queue.
    PendingRefused {
        id: PendingId,
        requester: WindowOwner,
        gpu: LocationId,
        reason: ReclaimRefusal,
    },
    /// Send a reclaim demand of `bytes` on `gpu` to live process `proc_id` of `(deployment, epoch)`.
    SendReclaim {
        proc_id: ProcId,
        gpu: LocationId,
        deployment: DeploymentId,
        epoch: EpochId,
        bytes: u64,
    },
    /// No pending request on `gpu` requires reclaim from `(deployment, epoch)` anymore: lift bound.
    LiftReclaim {
        gpu: LocationId,
        deployment: DeploymentId,
        epoch: EpochId,
    },
    /// Re-test FIFO pending requests on `gpu` against `DeviceStorage`.
    RetryPending {
        gpu: LocationId,
    },
}

/// Pure, Verus-verified machine governing per-GPU serial device windows, FIFO pending requests,
/// physical driver overruns, reclaimable engine epochs, and standing reclaim demands.
pub struct ReclaimQueue {
    live_procs: Vec<(ProcId, DeploymentId, EpochId)>,
    windows: Vec<(LocationId, WindowOwner, u64)>,
    window_waiters: Vec<(LocationId, Vec<(WindowOwner, u64)>)>,
    pending: Vec<PendingEntry>,
    overruns: Vec<OverrunEntry>,
    reclaimable_epochs: Vec<(DeploymentId, EpochId)>,
    demands: Vec<ReclaimDemand>,
    outputs: VecDeque<ReclaimOutput>,
}

// ---------------------------------------------------------------------------
// Specification helpers
// ---------------------------------------------------------------------------

pub open spec fn live_contains(live: Seq<(ProcId, DeploymentId, EpochId)>, p: ProcId) -> bool {
    exists|i: int| 0 <= i < live.len() && live[i].0 == p
}

pub open spec fn owner_live(live: Seq<(ProcId, DeploymentId, EpochId)>, owner: WindowOwner) -> bool {
    match owner {
        WindowOwner::Proc(p) => live_contains(live, p),
        WindowOwner::TransferServer => true,
    }
}

pub open spec fn windows_has(windows: Seq<(LocationId, WindowOwner, u64)>, gpu: LocationId) -> bool {
    exists|i: int| 0 <= i < windows.len() && windows[i].0 == gpu
}

pub open spec fn targets_has(targets: Seq<(DeploymentId, EpochId)>, d: DeploymentId, e: EpochId) -> bool {
    exists|i: int| 0 <= i < targets.len() && targets[i] == (d, e)
}

pub open spec fn targets_unique(targets: Seq<(DeploymentId, EpochId)>) -> bool {
    forall|i: int, j: int| 0 <= i < j < targets.len() ==> targets[i] != targets[j]
}

/// Same-deployment epoch monotonicity for one reclaim target:
/// - Pending admissions (`allow_self == false`) may only target strictly older epochs of the same
///   deployment (`tgt.0 == d ==> tgt.1 < e`), never self or a starting successor.
/// - Physical driver overruns (`allow_self == true`) may target self or older epochs of the same
///   deployment (`tgt.0 == d ==> tgt.1 <= e`), never a starting successor.
/// - Targets in other deployments (`tgt.0 != d`) are unrestricted.
pub open spec fn target_monotone(
    self_dep: Option<DeploymentId>,
    self_ep: Option<EpochId>,
    allow_self: bool,
    tgt: (DeploymentId, EpochId),
) -> bool {
    match (self_dep, self_ep) {
        (Some(d), Some(e)) => {
            if e > 0 && tgt.0 == d {
                if allow_self {
                    tgt.1 <= e
                } else {
                    tgt.1 < e
                }
            } else {
                true
            }
        }
        _ => true,
    }
}

pub open spec fn targets_monotone(
    targets: Seq<(DeploymentId, EpochId)>,
    self_dep: Option<DeploymentId>,
    self_ep: Option<EpochId>,
    allow_self: bool,
) -> bool {
    forall|i: int|
        0 <= i < targets.len() ==> target_monotone(self_dep, self_ep, allow_self, #[trigger] targets[i])
}

/// Same-deployment epoch monotonicity for an overrun owned by `owner` against `live_procs`.
pub open spec fn overrun_targets_monotone(
    live_procs: Seq<(ProcId, DeploymentId, EpochId)>,
    owner: WindowOwner,
    targets: Seq<(DeploymentId, EpochId)>,
) -> bool {
    forall|pi: int|
        0 <= pi < live_procs.len() && owner == WindowOwner::Proc(live_procs[pi].0) ==>
            targets_monotone(targets, Some(live_procs[pi].1), Some(live_procs[pi].2), true)
}

pub open spec fn demands_has(
    demands: Seq<ReclaimDemand>,
    gpu: LocationId,
    d: DeploymentId,
    e: EpochId,
) -> bool {
    exists|i: int|
        0 <= i < demands.len()
        && demands[i].gpu == gpu
        && demands[i].deployment == d
        && demands[i].epoch == e
}

pub open spec fn demand_covers(
    demands: Seq<ReclaimDemand>,
    gpu: LocationId,
    d: DeploymentId,
    e: EpochId,
    bytes: u64,
) -> bool {
    exists|di: int|
        0 <= di < demands.len()
        && (#[trigger] demands[di]).gpu == gpu
        && demands[di].deployment == d
        && demands[di].epoch == e
        && demands[di].bytes >= bytes
}

proof fn lemma_demand_covers_monotone(
    prev: Seq<ReclaimDemand>,
    next: Seq<ReclaimDemand>,
    gpu: LocationId,
    d: DeploymentId,
    e: EpochId,
    bytes: u64,
)
    requires
        demand_covers(prev, gpu, d, e, bytes),
        next.len() >= prev.len(),
        forall|a: int| 0 <= a < prev.len() ==> {
            &&& (#[trigger] next[a]).gpu == prev[a].gpu
            &&& next[a].deployment == prev[a].deployment
            &&& next[a].epoch == prev[a].epoch
            &&& next[a].bytes >= prev[a].bytes
        },
    ensures
        demand_covers(next, gpu, d, e, bytes),
{
    let di = choose|di: int|
        0 <= di < prev.len()
        && prev[di].gpu == gpu
        && prev[di].deployment == d
        && prev[di].epoch == e
        && prev[di].bytes >= bytes;
    assert(next[di].gpu == gpu);
}

pub open spec fn spec_wf_windows(
    live_procs: Seq<(ProcId, DeploymentId, EpochId)>,
    windows: Seq<(LocationId, WindowOwner, u64)>,
    window_waiters: Seq<(LocationId, Vec<(WindowOwner, u64)>)>,
) -> bool {
    // 1. Live processes have unique ProcIds.
    &&& (forall|i: int, j: int|
        0 <= i < j < live_procs.len() ==> live_procs[i].0 != live_procs[j].0)
    // 2. At most one active window holder per GPU, and every Proc holder is live.
    &&& (forall|i: int, j: int|
        0 <= i < j < windows.len() ==> windows[i].0 != windows[j].0)
    &&& (forall|i: int| 0 <= i < windows.len() ==>
        owner_live(live_procs, windows[i].1))
    // 3. Per-GPU window waiters: unique GPUs, non-empty only while GPU window is held,
    //    distinct live waiters never duplicating the active holder.
    &&& (forall|i: int, j: int|
        0 <= i < j < window_waiters.len() ==> window_waiters[i].0 != window_waiters[j].0)
    &&& (forall|i: int| 0 <= i < window_waiters.len() ==> {
        let entry = #[trigger] window_waiters[i];
        let gpu = entry.0;
        let q = entry.1@;
        &&& q.len() > 0
        &&& windows_has(windows, gpu)
        &&& (forall|a: int, b: int| 0 <= a < b < q.len() ==> q[a].0 != q[b].0)
        &&& (forall|a: int| 0 <= a < q.len() ==> owner_live(live_procs, q[a].0))
        &&& (forall|w: int, a: int|
            0 <= w < windows.len() && windows[w].0 == gpu && 0 <= a < q.len()
                ==> windows[w].1 != q[a].0)
    })
}

pub open spec fn spec_wf_core(
    live_procs: Seq<(ProcId, DeploymentId, EpochId)>,
    windows: Seq<(LocationId, WindowOwner, u64)>,
    window_waiters: Seq<(LocationId, Vec<(WindowOwner, u64)>)>,
    pending: Seq<PendingEntry>,
) -> bool {
    &&& spec_wf_windows(live_procs, windows, window_waiters)
    // 4. Pending entries: unique PendingIds, zero bytes only for FIFO-only waiters with no
    //    reclaim targets (`targets.len() > 0 ==> bytes > 0`), unique targets, live requesters.
    &&& (forall|i: int, j: int|
        0 <= i < j < pending.len() ==> pending[i].id != pending[j].id)
    &&& (forall|i: int| 0 <= i < pending.len() ==> {
        let entry = #[trigger] pending[i];
        &&& (entry.targets@.len() > 0 ==> entry.bytes > 0)
        &&& owner_live(live_procs, entry.requester)
        &&& targets_unique(entry.targets@)
        &&& targets_monotone(entry.targets@, entry.deployment, entry.epoch, false)
    })
}

pub open spec fn spec_wf_overruns(
    live_procs: Seq<(ProcId, DeploymentId, EpochId)>,
    overruns: Seq<OverrunEntry>,
) -> bool {
    &&& (forall|i: int, j: int|
        0 <= i < j < overruns.len() ==>
            (overruns[i].owner, overruns[i].gpu, overruns[i].item)
                != (overruns[j].owner, overruns[j].gpu, overruns[j].item))
    &&& (forall|i: int| 0 <= i < overruns.len() ==> {
        let ov = #[trigger] overruns[i];
        &&& ov.bytes > 0
        &&& owner_live(live_procs, ov.owner)
        &&& targets_unique(ov.targets@)
        &&& overrun_targets_monotone(live_procs, ov.owner, ov.targets@)
    })
}

pub open spec fn spec_wf_reclaimable(reclaimable: Seq<(DeploymentId, EpochId)>) -> bool {
    forall|i: int, j: int| 0 <= i < j < reclaimable.len() ==> reclaimable[i] != reclaimable[j]
}

pub open spec fn demand_backed(
    pending: Seq<PendingEntry>,
    overruns: Seq<OverrunEntry>,
    gpu: LocationId,
    d: DeploymentId,
    e: EpochId,
) -> bool {
    ||| (exists|pi: int|
        0 <= pi < pending.len()
        && pending[pi].gpu == gpu
        && targets_has(pending[pi].targets@, d, e))
    ||| (exists|oi: int|
        0 <= oi < overruns.len()
        && overruns[oi].gpu == gpu
        && targets_has(overruns[oi].targets@, d, e))
}

pub open spec fn spec_wf_demands(
    pending: Seq<PendingEntry>,
    overruns: Seq<OverrunEntry>,
    demands: Seq<ReclaimDemand>,
) -> bool {
    // 5. Standing reclaim demands: unique `(gpu, d, e)`, positive bytes, every demand backed
    //    by at least one live pending entry or active overrun on `gpu` (no orphan demands).
    &&& (forall|i: int, j: int|
        0 <= i < j < demands.len() ==>
            (demands[i].gpu, demands[i].deployment, demands[i].epoch)
                != (demands[j].gpu, demands[j].deployment, demands[j].epoch))
    &&& (forall|i: int| 0 <= i < demands.len() ==> {
        let dem = #[trigger] demands[i];
        &&& dem.bytes > 0
        &&& demand_backed(pending, overruns, dem.gpu, dem.deployment, dem.epoch)
    })
    // 6. Every target of every pending entry and active overrun has a standing demand of at least
    //    its required bytes.
    &&& (forall|pi: int, ti: int|
        0 <= pi < pending.len() && 0 <= ti < pending[pi].targets@.len() ==> {
            let tgt = #[trigger] pending[pi].targets@[ti];
            demand_covers(demands, pending[pi].gpu, tgt.0, tgt.1, pending[pi].bytes)
        })
    &&& (forall|oi: int, ti: int|
        0 <= oi < overruns.len() && 0 <= ti < overruns[oi].targets@.len() ==> {
            let tgt = #[trigger] overruns[oi].targets@[ti];
            demand_covers(demands, overruns[oi].gpu, tgt.0, tgt.1, overruns[oi].bytes)
        })
}

/// Anti-circular-wait invariant: no pending entry of `(deployment, epoch)` on `gpu` waits while
/// a standing reclaim demand on `gpu` targets that same `(deployment, epoch)`.
pub open spec fn spec_wf_no_self_demand(
    pending: Seq<PendingEntry>,
    demands: Seq<ReclaimDemand>,
) -> bool {
    forall|pi: int, di: int|
        0 <= pi < pending.len() && 0 <= di < demands.len() ==>
            !(pending[pi].gpu == demands[di].gpu
                && pending[pi].deployment == Some(demands[di].deployment)
                && pending[pi].epoch == Some(demands[di].epoch))
}

/// Structural equality on [`WindowOwner`] connected to Verus spec equality (`==`).
fn owner_eq(a: WindowOwner, b: WindowOwner) -> (res: bool)
    ensures
        res == (a == b),
{
    match (a, b) {
        (WindowOwner::Proc(x), WindowOwner::Proc(y)) => x == y,
        (WindowOwner::TransferServer, WindowOwner::TransferServer) => true,
        _ => false,
    }
}

proof fn lemma_mark_exhausted_preserves_demands(
    pending: Seq<PendingEntry>,
    overruns: Seq<OverrunEntry>,
    prev_demands: Seq<ReclaimDemand>,
    new_demands: Seq<ReclaimDemand>,
    di: int,
)
    requires
        spec_wf_demands(pending, overruns, prev_demands),
        spec_wf_no_self_demand(pending, prev_demands),
        0 <= di < prev_demands.len(),
        new_demands.len() == prev_demands.len(),
        forall|i: int| 0 <= i < prev_demands.len() && i != di ==> new_demands[i] == prev_demands[i],
        new_demands[di].gpu == prev_demands[di].gpu,
        new_demands[di].deployment == prev_demands[di].deployment,
        new_demands[di].epoch == prev_demands[di].epoch,
        new_demands[di].bytes == prev_demands[di].bytes,
    ensures
        spec_wf_demands(pending, overruns, new_demands),
        spec_wf_no_self_demand(pending, new_demands),
{
    assert forall|a: int| 0 <= a < prev_demands.len() implies {
        &&& (#[trigger] new_demands[a]).gpu == prev_demands[a].gpu
        &&& new_demands[a].deployment == prev_demands[a].deployment
        &&& new_demands[a].epoch == prev_demands[a].epoch
        &&& new_demands[a].bytes >= prev_demands[a].bytes
    } by {
        if a != di {
            assert(new_demands[a] == prev_demands[a]);
        }
    };
    assert forall|i: int, j: int| 0 <= i < j < new_demands.len() implies
        (new_demands[i].gpu, new_demands[i].deployment, new_demands[i].epoch)
            != (new_demands[j].gpu, new_demands[j].deployment, new_demands[j].epoch) by {
        assert(new_demands[i].gpu == prev_demands[i].gpu);
        assert(new_demands[j].gpu == prev_demands[j].gpu);
    };
    assert forall|i: int| 0 <= i < new_demands.len() implies {
        let dem = #[trigger] new_demands[i];
        &&& dem.bytes > 0
        &&& demand_backed(pending, overruns, dem.gpu, dem.deployment, dem.epoch)
    } by {
        let prev_d = prev_demands[i];
        assert(new_demands[i].gpu == prev_d.gpu);
        assert(new_demands[i].bytes == prev_d.bytes);
    };
    assert forall|pi: int, ti: int|
        0 <= pi < pending.len() && 0 <= ti < pending[pi].targets@.len() implies {
            let tgt = #[trigger] pending[pi].targets@[ti];
            demand_covers(new_demands, pending[pi].gpu, tgt.0, tgt.1, pending[pi].bytes)
        } by {
        let tgt = pending[pi].targets@[ti];
        lemma_demand_covers_monotone(
            prev_demands,
            new_demands,
            pending[pi].gpu,
            tgt.0,
            tgt.1,
            pending[pi].bytes,
        );
    };
    assert forall|oi: int, ti: int|
        0 <= oi < overruns.len() && 0 <= ti < overruns[oi].targets@.len() implies {
            let tgt = #[trigger] overruns[oi].targets@[ti];
            demand_covers(new_demands, overruns[oi].gpu, tgt.0, tgt.1, overruns[oi].bytes)
        } by {
        let tgt = overruns[oi].targets@[ti];
        lemma_demand_covers_monotone(
            prev_demands,
            new_demands,
            overruns[oi].gpu,
            tgt.0,
            tgt.1,
            overruns[oi].bytes,
        );
    };
    assert forall|pi: int, d_idx: int|
        0 <= pi < pending.len() && 0 <= d_idx < new_demands.len() implies
            !(pending[pi].gpu == new_demands[d_idx].gpu
                && pending[pi].deployment == Some(new_demands[d_idx].deployment)
                && pending[pi].epoch == Some(new_demands[d_idx].epoch)) by {
        assert(new_demands[d_idx].gpu == prev_demands[d_idx].gpu);
        assert(new_demands[d_idx].deployment == prev_demands[d_idx].deployment);
        assert(new_demands[d_idx].epoch == prev_demands[d_idx].epoch);
    };
}

/// If every surviving pending/overrun target was already covered by `prev_demands` and no
/// surviving pending entry was targeted by `prev_demands`, rebuilding demands preserves
/// `spec_wf_no_self_demand`.
proof fn lemma_subset_preserves_no_self_demand(
    prev_demands: Seq<ReclaimDemand>,
    new_pending: Seq<PendingEntry>,
    new_overruns: Seq<OverrunEntry>,
    new_demands: Seq<ReclaimDemand>,
)
    requires
        spec_wf_demands(new_pending, new_overruns, new_demands),
        forall|pi: int| 0 <= pi < new_pending.len() ==> {
            let pe = #[trigger] new_pending[pi];
            &&& (match (pe.deployment, pe.epoch) {
                (Some(d), Some(e)) => !demands_has(prev_demands, pe.gpu, d, e),
                _ => true,
            })
            &&& (forall|ti: int| 0 <= ti < pe.targets@.len() ==> {
                let tgt = #[trigger] pe.targets@[ti];
                demands_has(prev_demands, pe.gpu, tgt.0, tgt.1)
            })
        },
        forall|oi: int, ti: int|
            0 <= oi < new_overruns.len() && 0 <= ti < new_overruns[oi].targets@.len() ==> {
                let tgt = #[trigger] new_overruns[oi].targets@[ti];
                demands_has(prev_demands, new_overruns[oi].gpu, tgt.0, tgt.1)
            },
    ensures
        spec_wf_no_self_demand(new_pending, new_demands),
{
    assert forall|pi: int, di: int|
        0 <= pi < new_pending.len() && 0 <= di < new_demands.len() implies
            !(new_pending[pi].gpu == new_demands[di].gpu
                && new_pending[pi].deployment == Some(new_demands[di].deployment)
                && new_pending[pi].epoch == Some(new_demands[di].epoch)) by {
        let dem = new_demands[di];
        assert(demand_backed(new_pending, new_overruns, dem.gpu, dem.deployment, dem.epoch));
        if exists|pj: int|
            0 <= pj < new_pending.len()
            && new_pending[pj].gpu == dem.gpu
            && targets_has(new_pending[pj].targets@, dem.deployment, dem.epoch)
        {
            let pj = choose|pj: int|
                0 <= pj < new_pending.len()
                && new_pending[pj].gpu == dem.gpu
                && targets_has(new_pending[pj].targets@, dem.deployment, dem.epoch);
            let ti = choose|ti: int|
                0 <= ti < new_pending[pj].targets@.len()
                && new_pending[pj].targets@[ti] == (dem.deployment, dem.epoch);
            let tgt = new_pending[pj].targets@[ti];
            assert(tgt == (dem.deployment, dem.epoch));
            assert(demands_has(prev_demands, dem.gpu, dem.deployment, dem.epoch));
        } else {
            let oi = choose|oi: int|
                0 <= oi < new_overruns.len()
                && new_overruns[oi].gpu == dem.gpu
                && targets_has(new_overruns[oi].targets@, dem.deployment, dem.epoch);
            let ti = choose|ti: int|
                0 <= ti < new_overruns[oi].targets@.len()
                && new_overruns[oi].targets@[ti] == (dem.deployment, dem.epoch);
            let tgt = new_overruns[oi].targets@[ti];
            assert(tgt == (dem.deployment, dem.epoch));
            assert(demands_has(prev_demands, dem.gpu, dem.deployment, dem.epoch));
        }
        let pe = new_pending[pi];
        if pe.gpu == dem.gpu
            && pe.deployment == Some(dem.deployment)
            && pe.epoch == Some(dem.epoch)
        {
            assert(!demands_has(prev_demands, pe.gpu, dem.deployment, dem.epoch));
        }
    };
}

impl ReclaimQueue {
    /// Structural and safety invariant preserved across every transition.
    pub closed spec fn wf(&self) -> bool {
        &&& spec_wf_core(self.live_procs@, self.windows@, self.window_waiters@, self.pending@)
        &&& spec_wf_overruns(self.live_procs@, self.overruns@)
        &&& spec_wf_reclaimable(self.reclaimable_epochs@)
        &&& spec_wf_demands(self.pending@, self.overruns@, self.demands@)
        &&& spec_wf_no_self_demand(self.pending@, self.demands@)
    }

    /// Creates an empty [`ReclaimQueue`].
    pub fn new() -> (res: Self)
        ensures
            res.wf(),
    {
        Self {
            live_procs: Vec::new(),
            windows: Vec::new(),
            window_waiters: Vec::new(),
            pending: Vec::new(),
            overruns: Vec::new(),
            reclaimable_epochs: Vec::new(),
            demands: Vec::new(),
            outputs: VecDeque::new(),
        }
    }

    /// Current exclusive window holder on `gpu`, if any.
    pub fn window_holder(&self, gpu: LocationId) -> Option<WindowOwner> {
        let mut i: usize = 0;
        while i < self.windows.len()
            invariant 0 <= i <= self.windows@.len(),
            decreases self.windows@.len() - i,
        {
            if self.windows[i].0 == gpu {
                return Some(self.windows[i].1);
            }
            i += 1;
        }
        None
    }

    /// FIFO pending request IDs currently waiting on `gpu`.
    pub fn pending_on(&self, gpu: LocationId) -> Vec<PendingId> {
        let mut out: Vec<PendingId> = Vec::new();
        let mut i: usize = 0;
        while i < self.pending.len()
            invariant 0 <= i <= self.pending@.len(),
            decreases self.pending@.len() - i,
        {
            if self.pending[i].gpu == gpu {
                out.push(self.pending[i].id);
            }
            i += 1;
        }
        out
    }

    /// Standing reclaim demands currently active.
    pub fn demands(&self) -> &[ReclaimDemand] {
        self.demands.as_slice()
    }

    /// Active driver-measured overrun residuals across all GPUs.
    pub fn overruns(&self) -> &[OverrunEntry] {
        self.overruns.as_slice()
    }

    /// Total active driver-measured overrun bytes on `gpu`.
    pub fn overrun_on(&self, gpu: LocationId) -> u64 {
        let mut total: u64 = 0;
        let mut i: usize = 0;
        while i < self.overruns.len()
            invariant 0 <= i <= self.overruns@.len(),
            decreases self.overruns@.len() - i,
        {
            if self.overruns[i].gpu == gpu {
                total = total.saturating_add(self.overruns[i].bytes);
            }
            i += 1;
        }
        total
    }

    /// Whether `(deployment, epoch)` is currently registered as a reclaimable engine epoch.
    pub fn is_reclaimable_epoch(&self, deployment: DeploymentId, epoch: EpochId) -> bool {
        self.find_reclaimable(deployment, epoch).is_some()
    }

    /// Whether a standing reclaim demand on `gpu` currently targets `(deployment, epoch)`.
    pub fn has_demand_targeting(
        &self,
        gpu: LocationId,
        deployment: DeploymentId,
        epoch: EpochId,
    ) -> bool {
        self.find_demand(gpu, deployment, epoch).is_some()
    }

    /// Number of pending requests across all GPUs.
    pub fn pending_len(&self) -> usize {
        self.pending.len()
    }

    /// Recorded shortfall bytes for pending entry `id` (`Some(0)` for a FIFO-only wait entry).
    pub fn pending_bytes(&self, id: PendingId) -> Option<u64> {
        let mut i: usize = 0;
        while i < self.pending.len()
            invariant 0 <= i <= self.pending@.len(),
            decreases self.pending@.len() - i,
        {
            if self.pending[i].id == id {
                return Some(self.pending[i].bytes);
            }
            i += 1;
        }
        None
    }

    fn has_pending_on(&self, gpu: LocationId) -> bool {
        let mut i: usize = 0;
        while i < self.pending.len()
            invariant 0 <= i <= self.pending@.len(),
            decreases self.pending@.len() - i,
        {
            if self.pending[i].gpu == gpu {
                return true;
            }
            i += 1;
        }
        false
    }

    fn push_unique_gpu(gpus: &mut Vec<LocationId>, gpu: LocationId) {
        let mut i: usize = 0;
        while i < gpus.len()
            invariant 0 <= i <= gpus@.len(),
            decreases gpus@.len() - i,
        {
            if gpus[i] == gpu {
                return;
            }
            i += 1;
        }
        gpus.push(gpu);
    }

    fn emit_retry_for_nonempty(&mut self, gpus: &Vec<LocationId>)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            final(self).live_procs@ == old(self).live_procs@,
            final(self).windows@ == old(self).windows@,
            final(self).window_waiters@ == old(self).window_waiters@,
            final(self).pending@ == old(self).pending@,
            final(self).overruns@ == old(self).overruns@,
            final(self).reclaimable_epochs@ == old(self).reclaimable_epochs@,
            final(self).demands@ == old(self).demands@,
    {
        let mut i: usize = 0;
        while i < gpus.len()
            invariant
                0 <= i <= gpus@.len(),
                self.wf(),
                self.live_procs@ == old(self).live_procs@,
                self.windows@ == old(self).windows@,
                self.window_waiters@ == old(self).window_waiters@,
                self.pending@ == old(self).pending@,
                self.overruns@ == old(self).overruns@,
                self.reclaimable_epochs@ == old(self).reclaimable_epochs@,
                self.demands@ == old(self).demands@,
            decreases gpus@.len() - i,
        {
            let gpu = gpus[i];
            if self.has_pending_on(gpu) {
                self.outputs.push_back(ReclaimOutput::RetryPending { gpu });
            }
            i += 1;
        }
    }

    // -----------------------------------------------------------------------
    // Internal lookup helpers
    // -----------------------------------------------------------------------

    fn find_live(&self, proc_id: ProcId) -> (res: Option<usize>)
        requires
            self.wf(),
        ensures
            match res {
                Some(i) => i < self.live_procs@.len() && self.live_procs@[i as int].0 == proc_id,
                None => !live_contains(self.live_procs@, proc_id),
            },
    {
        let mut i: usize = 0;
        while i < self.live_procs.len()
            invariant
                0 <= i <= self.live_procs@.len(),
                forall|j: int| 0 <= j < i ==> self.live_procs@[j].0 != proc_id,
            decreases self.live_procs@.len() - i,
        {
            if self.live_procs[i].0 == proc_id {
                return Some(i);
            }
            i += 1;
        }
        None
    }

    fn is_owner_live(&self, owner: WindowOwner) -> (res: bool)
        requires
            self.wf(),
        ensures
            res == owner_live(self.live_procs@, owner),
    {
        match owner {
            WindowOwner::Proc(p) => self.find_live(p).is_some(),
            WindowOwner::TransferServer => true,
        }
    }

    fn find_window(&self, gpu: LocationId) -> (res: Option<usize>)
        requires
            self.wf(),
        ensures
            match res {
                Some(i) => i < self.windows@.len() && self.windows@[i as int].0 == gpu,
                None => !windows_has(self.windows@, gpu),
            },
    {
        let mut i: usize = 0;
        while i < self.windows.len()
            invariant
                0 <= i <= self.windows@.len(),
                forall|j: int| 0 <= j < i ==> self.windows@[j].0 != gpu,
            decreases self.windows@.len() - i,
        {
            if self.windows[i].0 == gpu {
                return Some(i);
            }
            i += 1;
        }
        None
    }

    fn find_waiters(&self, gpu: LocationId) -> (res: Option<usize>)
        requires
            spec_wf_windows(self.live_procs@, self.windows@, self.window_waiters@),
        ensures
            match res {
                Some(i) => i < self.window_waiters@.len() && self.window_waiters@[i as int].0 == gpu,
                None => forall|j: int| 0 <= j < self.window_waiters@.len()
                    ==> self.window_waiters@[j].0 != gpu,
            },
    {
        let mut i: usize = 0;
        while i < self.window_waiters.len()
            invariant
                0 <= i <= self.window_waiters@.len(),
                forall|j: int| 0 <= j < i ==> self.window_waiters@[j].0 != gpu,
            decreases self.window_waiters@.len() - i,
        {
            if self.window_waiters[i].0 == gpu {
                return Some(i);
            }
            i += 1;
        }
        None
    }

    fn find_pending(&self, id: PendingId) -> (res: Option<usize>)
        requires
            self.wf(),
        ensures
            match res {
                Some(i) => i < self.pending@.len() && self.pending@[i as int].id == id,
                None => forall|j: int| 0 <= j < self.pending@.len() ==> self.pending@[j].id != id,
            },
    {
        let mut i: usize = 0;
        while i < self.pending.len()
            invariant
                0 <= i <= self.pending@.len(),
                forall|j: int| 0 <= j < i ==> self.pending@[j].id != id,
            decreases self.pending@.len() - i,
        {
            if self.pending[i].id == id {
                return Some(i);
            }
            i += 1;
        }
        None
    }

    fn find_overrun(&self, owner: WindowOwner, gpu: LocationId, item: ItemId) -> (res: Option<usize>)
        ensures
            match res {
                Some(i) => {
                    &&& i < self.overruns@.len()
                    &&& self.overruns@[i as int].owner == owner
                    &&& self.overruns@[i as int].gpu == gpu
                    &&& self.overruns@[i as int].item == item
                }
                None => forall|j: int| 0 <= j < self.overruns@.len() ==>
                    (self.overruns@[j].owner, self.overruns@[j].gpu, self.overruns@[j].item)
                        != (owner, gpu, item),
            },
    {
        let mut i: usize = 0;
        while i < self.overruns.len()
            invariant
                0 <= i <= self.overruns@.len(),
                forall|j: int| 0 <= j < i ==>
                    (self.overruns@[j].owner, self.overruns@[j].gpu, self.overruns@[j].item)
                        != (owner, gpu, item),
            decreases self.overruns@.len() - i,
        {
            if owner_eq(self.overruns[i].owner, owner)
                && self.overruns[i].gpu == gpu
                && self.overruns[i].item == item
            {
                return Some(i);
            }
            i += 1;
        }
        None
    }

    fn find_reclaimable(&self, deployment: DeploymentId, epoch: EpochId) -> (res: Option<usize>)
        ensures
            match res {
                Some(i) => i < self.reclaimable_epochs@.len()
                    && self.reclaimable_epochs@[i as int] == (deployment, epoch),
                None => forall|j: int| 0 <= j < self.reclaimable_epochs@.len() ==>
                    self.reclaimable_epochs@[j] != (deployment, epoch),
            },
    {
        let mut i: usize = 0;
        while i < self.reclaimable_epochs.len()
            invariant
                0 <= i <= self.reclaimable_epochs@.len(),
                forall|j: int| 0 <= j < i ==> self.reclaimable_epochs@[j] != (deployment, epoch),
            decreases self.reclaimable_epochs@.len() - i,
        {
            if self.reclaimable_epochs[i].0 == deployment && self.reclaimable_epochs[i].1 == epoch {
                return Some(i);
            }
            i += 1;
        }
        None
    }

    fn find_demand(&self, gpu: LocationId, d: DeploymentId, e: EpochId) -> (res: Option<usize>)
        ensures
            match res {
                Some(i) => {
                    &&& i < self.demands@.len()
                    &&& self.demands@[i as int].gpu == gpu
                    &&& self.demands@[i as int].deployment == d
                    &&& self.demands@[i as int].epoch == e
                }
                None => !demands_has(self.demands@, gpu, d, e),
            },
    {
        let mut i: usize = 0;
        while i < self.demands.len()
            invariant
                0 <= i <= self.demands@.len(),
                forall|j: int| 0 <= j < i ==>
                    (self.demands@[j].gpu, self.demands@[j].deployment, self.demands@[j].epoch)
                        != (gpu, d, e),
            decreases self.demands@.len() - i,
        {
            let dem = self.demands[i];
            if dem.gpu == gpu && dem.deployment == d && dem.epoch == e {
                return Some(i);
            }
            i += 1;
        }
        None
    }

    fn emit_reclaim_to_epoch(&mut self, gpu: LocationId, d: DeploymentId, e: EpochId, bytes: u64)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            final(self).live_procs@ == old(self).live_procs@,
            final(self).windows@ == old(self).windows@,
            final(self).window_waiters@ == old(self).window_waiters@,
            final(self).pending@ == old(self).pending@,
            final(self).overruns@ == old(self).overruns@,
            final(self).reclaimable_epochs@ == old(self).reclaimable_epochs@,
            final(self).demands@ == old(self).demands@,
    {
        let mut i: usize = 0;
        while i < self.live_procs.len()
            invariant
                0 <= i <= self.live_procs@.len(),
                self.wf(),
                self.live_procs@ == old(self).live_procs@,
                self.windows@ == old(self).windows@,
                self.window_waiters@ == old(self).window_waiters@,
                self.pending@ == old(self).pending@,
                self.overruns@ == old(self).overruns@,
                self.reclaimable_epochs@ == old(self).reclaimable_epochs@,
                self.demands@ == old(self).demands@,
            decreases self.live_procs@.len() - i,
        {
            let (p, pd, pe) = self.live_procs[i];
            if pd == d && pe == e {
                self.outputs.push_back(ReclaimOutput::SendReclaim {
                    proc_id: p,
                    gpu,
                    deployment: d,
                    epoch: e,
                    bytes,
                });
            }
            i += 1;
        }
    }

    /// Recomputes `self.demands` strictly from `self.pending`, preserving `exhausted` on surviving
    /// demands whose byte requirement did not grow, and emitting `LiftReclaim` for every removed
    /// demand.
    /// Inserts or raises one `(gpu, td, te) -> bytes` demand in `next`, preserving `exhausted` from
    /// `prev_demands` when the demand did not grow.
    fn upsert_demand(
        next: &mut Vec<ReclaimDemand>,
        prev_demands: &Vec<ReclaimDemand>,
        gpu: LocationId,
        td: DeploymentId,
        te: EpochId,
        bytes: u64,
    )
        requires
            bytes > 0,
            forall|a: int, b: int|
                0 <= a < b < old(next)@.len() ==>
                    (old(next)@[a].gpu, old(next)@[a].deployment, old(next)@[a].epoch)
                        != (old(next)@[b].gpu, old(next)@[b].deployment, old(next)@[b].epoch),
            forall|a: int| 0 <= a < old(next)@.len() ==> (#[trigger] old(next)@[a]).bytes > 0,
        ensures
            forall|a: int, b: int|
                0 <= a < b < final(next)@.len() ==>
                    (final(next)@[a].gpu, final(next)@[a].deployment, final(next)@[a].epoch)
                        != (final(next)@[b].gpu, final(next)@[b].deployment, final(next)@[b].epoch),
            forall|a: int| 0 <= a < final(next)@.len() ==> (#[trigger] final(next)@[a]).bytes > 0,
            // Every prior demand stays at the same index with same key and `>=` bytes.
            final(next)@.len() >= old(next)@.len(),
            forall|a: int| 0 <= a < old(next)@.len() ==> {
                &&& final(next)@[a].gpu == old(next)@[a].gpu
                &&& final(next)@[a].deployment == old(next)@[a].deployment
                &&& final(next)@[a].epoch == old(next)@[a].epoch
                &&& final(next)@[a].bytes >= old(next)@[a].bytes
            },
            // Any newly pushed demand is `(gpu, td, te, bytes)`.
            forall|a: int| old(next)@.len() <= a < final(next)@.len() ==> {
                &&& final(next)@[a].gpu == gpu
                &&& final(next)@[a].deployment == td
                &&& final(next)@[a].epoch == te
                &&& final(next)@[a].bytes == bytes
            },
            // `(gpu, td, te)` is now present with `>= bytes`.
            demand_covers(final(next)@, gpu, td, te, bytes),
    {
        let mut found: Option<usize> = None;
        let mut ni: usize = 0;
        while ni < next.len() && found.is_none()
            invariant
                0 <= ni <= next@.len(),
                match found {
                    Some(idx) => {
                        &&& idx < next@.len()
                        &&& next@[idx as int].gpu == gpu
                        &&& next@[idx as int].deployment == td
                        &&& next@[idx as int].epoch == te
                    }
                    None => forall|j: int| 0 <= j < ni ==>
                        (next@[j].gpu, next@[j].deployment, next@[j].epoch) != (gpu, td, te),
                },
            decreases next@.len() - ni,
        {
            if next[ni].gpu == gpu && next[ni].deployment == td && next[ni].epoch == te {
                found = Some(ni);
            }
            ni += 1;
        }
        match found {
            Some(idx) => {
                if bytes > next[idx].bytes {
                    let old_dem = next[idx];
                    next.set(idx, ReclaimDemand { bytes, ..old_dem });
                }
                proof {
                    assert(next@[idx as int].gpu == gpu);
                    assert(next@[idx as int].deployment == td);
                    assert(next@[idx as int].epoch == te);
                    assert(next@[idx as int].bytes >= bytes);
                }
            }
            None => {
                let mut was_exhausted = false;
                let mut oi: usize = 0;
                while oi < prev_demands.len()
                    invariant 0 <= oi <= prev_demands@.len(),
                    decreases prev_demands@.len() - oi,
                {
                    let old_d = prev_demands[oi];
                    if old_d.gpu == gpu && old_d.deployment == td && old_d.epoch == te {
                        if old_d.exhausted && bytes <= old_d.bytes {
                            was_exhausted = true;
                        }
                        break;
                    }
                    oi += 1;
                }
                next.push(ReclaimDemand {
                    gpu,
                    deployment: td,
                    epoch: te,
                    bytes,
                    exhausted: was_exhausted,
                });
                proof {
                    let last = (next@.len() - 1) as int;
                    assert(next@[last].gpu == gpu);
                    assert(next@[last].deployment == td);
                    assert(next@[last].epoch == te);
                    assert(next@[last].bytes >= bytes);
                }
            }
        }
    }

    /// Merges every target of one pending or overrun entry into `next`.
    fn add_targets_demands(
        next: &mut Vec<ReclaimDemand>,
        prev_demands: &Vec<ReclaimDemand>,
        gpu: LocationId,
        bytes: u64,
        targets: &Vec<(DeploymentId, EpochId)>,
    )
        requires
            bytes > 0,
            forall|a: int, b: int|
                0 <= a < b < old(next)@.len() ==>
                    (old(next)@[a].gpu, old(next)@[a].deployment, old(next)@[a].epoch)
                        != (old(next)@[b].gpu, old(next)@[b].deployment, old(next)@[b].epoch),
            forall|a: int| 0 <= a < old(next)@.len() ==> (#[trigger] old(next)@[a]).bytes > 0,
        ensures
            forall|a: int, b: int|
                0 <= a < b < final(next)@.len() ==>
                    (final(next)@[a].gpu, final(next)@[a].deployment, final(next)@[a].epoch)
                        != (final(next)@[b].gpu, final(next)@[b].deployment, final(next)@[b].epoch),
            forall|a: int| 0 <= a < final(next)@.len() ==> (#[trigger] final(next)@[a]).bytes > 0,
            final(next)@.len() >= old(next)@.len(),
            forall|a: int| 0 <= a < old(next)@.len() ==> {
                &&& final(next)@[a].gpu == old(next)@[a].gpu
                &&& final(next)@[a].deployment == old(next)@[a].deployment
                &&& final(next)@[a].epoch == old(next)@[a].epoch
                &&& final(next)@[a].bytes >= old(next)@[a].bytes
            },
            forall|a: int| old(next)@.len() <= a < final(next)@.len() ==> {
                let dem = #[trigger] final(next)@[a];
                &&& dem.gpu == gpu
                &&& targets_has(targets@, dem.deployment, dem.epoch)
            },
            forall|tj: int| 0 <= tj < targets@.len() ==> {
                let tgt = #[trigger] targets@[tj];
                demand_covers(final(next)@, gpu, tgt.0, tgt.1, bytes)
            },
    {
        let mut ti: usize = 0;
        while ti < targets.len()
            invariant
                0 <= ti <= targets@.len(),
                bytes > 0,
                forall|a: int, b: int|
                    0 <= a < b < next@.len() ==>
                        (next@[a].gpu, next@[a].deployment, next@[a].epoch)
                            != (next@[b].gpu, next@[b].deployment, next@[b].epoch),
                forall|a: int| 0 <= a < next@.len() ==> (#[trigger] next@[a]).bytes > 0,
                next@.len() >= old(next)@.len(),
                forall|a: int| 0 <= a < old(next)@.len() ==> {
                    &&& (#[trigger] next@[a]).gpu == old(next)@[a].gpu
                    &&& next@[a].deployment == old(next)@[a].deployment
                    &&& next@[a].epoch == old(next)@[a].epoch
                    &&& next@[a].bytes >= old(next)@[a].bytes
                },
                forall|a: int| old(next)@.len() <= a < next@.len() ==> {
                    let dem = #[trigger] next@[a];
                    &&& dem.gpu == gpu
                    &&& targets_has(targets@, dem.deployment, dem.epoch)
                },
                forall|tj: int| 0 <= tj < ti ==> {
                    let tgt = #[trigger] targets@[tj];
                    demand_covers(next@, gpu, tgt.0, tgt.1, bytes)
                },
            decreases targets@.len() - ti,
        {
            let (td, te) = targets[ti];
            let ghost prev_next = next@;
            Self::upsert_demand(next, prev_demands, gpu, td, te, bytes);
            proof {
                assert(targets_has(targets@, td, te)) by {
                    assert(targets@[ti as int] == (td, te));
                };
                assert forall|tj: int| 0 <= tj <= ti implies {
                    let tgt = #[trigger] targets@[tj];
                    demand_covers(next@, gpu, tgt.0, tgt.1, bytes)
                } by {
                    if tj < ti {
                        let tgt = targets@[tj];
                        lemma_demand_covers_monotone(prev_next, next@, gpu, tgt.0, tgt.1, bytes);
                    } else {
                        assert(targets@[tj] == (td, te));
                    }
                };
            }
            ti += 1;
        }
    }

    fn rebuild_demands(&mut self)
        requires
            spec_wf_core(
                old(self).live_procs@,
                old(self).windows@,
                old(self).window_waiters@,
                old(self).pending@,
            ),
            spec_wf_overruns(old(self).live_procs@, old(self).overruns@),
            spec_wf_reclaimable(old(self).reclaimable_epochs@),
        ensures
            spec_wf_core(
                final(self).live_procs@,
                final(self).windows@,
                final(self).window_waiters@,
                final(self).pending@,
            ),
            spec_wf_overruns(final(self).live_procs@, final(self).overruns@),
            spec_wf_reclaimable(final(self).reclaimable_epochs@),
            spec_wf_demands(final(self).pending@, final(self).overruns@, final(self).demands@),
            final(self).live_procs@ == old(self).live_procs@,
            final(self).windows@ == old(self).windows@,
            final(self).window_waiters@ == old(self).window_waiters@,
            final(self).pending@ == old(self).pending@,
            final(self).overruns@ == old(self).overruns@,
            final(self).reclaimable_epochs@ == old(self).reclaimable_epochs@,
    {
        // Step 1a: scan every pending entry's targets to compute exact max bytes per `(gpu, d, e)`.
        let mut next: Vec<ReclaimDemand> = Vec::new();
        let mut pi: usize = 0;
        while pi < self.pending.len()
            invariant
                0 <= pi <= self.pending@.len(),
                spec_wf_core(
                    self.live_procs@,
                    self.windows@,
                    self.window_waiters@,
                    self.pending@,
                ),
                spec_wf_overruns(self.live_procs@, self.overruns@),
                spec_wf_reclaimable(self.reclaimable_epochs@),
                self.live_procs@ == old(self).live_procs@,
                self.windows@ == old(self).windows@,
                self.window_waiters@ == old(self).window_waiters@,
                self.pending@ == old(self).pending@,
                self.overruns@ == old(self).overruns@,
                self.reclaimable_epochs@ == old(self).reclaimable_epochs@,
                self.demands@ == old(self).demands@,
                forall|a: int, b: int|
                    0 <= a < b < next@.len() ==>
                        (next@[a].gpu, next@[a].deployment, next@[a].epoch)
                            != (next@[b].gpu, next@[b].deployment, next@[b].epoch),
                forall|a: int| 0 <= a < next@.len() ==> {
                    let dem = #[trigger] next@[a];
                    &&& dem.bytes > 0
                    &&& exists|k: int|
                        0 <= k < pi
                        && self.pending@[k].gpu == dem.gpu
                        && targets_has(self.pending@[k].targets@, dem.deployment, dem.epoch)
                },
                forall|k: int, ti: int|
                    0 <= k < pi && 0 <= ti < self.pending@[k].targets@.len() ==> {
                        let tgt = #[trigger] self.pending@[k].targets@[ti];
                        demand_covers(next@, self.pending@[k].gpu, tgt.0, tgt.1, self.pending@[k].bytes)
                    },
            decreases self.pending@.len() - pi,
        {
            let ghost prev_next = next@;
            if self.pending[pi].bytes > 0 {
                Self::add_targets_demands(
                    &mut next,
                    &self.demands,
                    self.pending[pi].gpu,
                    self.pending[pi].bytes,
                    &self.pending[pi].targets,
                );
            }
            proof {
                assert forall|a: int| 0 <= a < next@.len() implies {
                    let dem = #[trigger] next@[a];
                    &&& dem.bytes > 0
                    &&& exists|k: int|
                        0 <= k < pi + 1
                        && self.pending@[k].gpu == dem.gpu
                        && targets_has(self.pending@[k].targets@, dem.deployment, dem.epoch)
                } by {
                    if a < prev_next.len() {
                        let old_d = prev_next[a];
                        let k = choose|k: int|
                            0 <= k < pi
                            && self.pending@[k].gpu == old_d.gpu
                            && targets_has(self.pending@[k].targets@, old_d.deployment, old_d.epoch);
                        assert(self.pending@[k].gpu == next@[a].gpu);
                    } else {
                        let dem = next@[a];
                        assert(self.pending@[pi as int].gpu == dem.gpu);
                    }
                };
                assert forall|k: int, ti: int|
                    0 <= k < pi + 1 && 0 <= ti < self.pending@[k].targets@.len() implies {
                        let tgt = #[trigger] self.pending@[k].targets@[ti];
                        demand_covers(next@, self.pending@[k].gpu, tgt.0, tgt.1, self.pending@[k].bytes)
                    } by {
                    let tgt = self.pending@[k].targets@[ti];
                    if k < pi {
                        lemma_demand_covers_monotone(
                            prev_next,
                            next@,
                            self.pending@[k].gpu,
                            tgt.0,
                            tgt.1,
                            self.pending@[k].bytes,
                        );
                    } else {
                        let pe = self.pending@[pi as int];
                        assert(pe.targets@.len() > 0);
                        assert(pe.bytes > 0);
                        assert(pe.targets@[ti] == tgt);
                    }
                };
            }
            pi += 1;
        }

        // Step 1b: fold every active overrun entry's targets into the same `next` demand table.
        let mut oi: usize = 0;
        while oi < self.overruns.len()
            invariant
                0 <= oi <= self.overruns@.len(),
                spec_wf_core(
                    self.live_procs@,
                    self.windows@,
                    self.window_waiters@,
                    self.pending@,
                ),
                spec_wf_overruns(self.live_procs@, self.overruns@),
                spec_wf_reclaimable(self.reclaimable_epochs@),
                self.live_procs@ == old(self).live_procs@,
                self.windows@ == old(self).windows@,
                self.window_waiters@ == old(self).window_waiters@,
                self.pending@ == old(self).pending@,
                self.overruns@ == old(self).overruns@,
                self.reclaimable_epochs@ == old(self).reclaimable_epochs@,
                self.demands@ == old(self).demands@,
                forall|a: int, b: int|
                    0 <= a < b < next@.len() ==>
                        (next@[a].gpu, next@[a].deployment, next@[a].epoch)
                            != (next@[b].gpu, next@[b].deployment, next@[b].epoch),
                forall|a: int| 0 <= a < next@.len() ==> {
                    let dem = #[trigger] next@[a];
                    &&& dem.bytes > 0
                    &&& demand_backed(self.pending@, self.overruns@, dem.gpu, dem.deployment, dem.epoch)
                },
                forall|k: int, ti: int|
                    0 <= k < self.pending@.len() && 0 <= ti < self.pending@[k].targets@.len() ==> {
                        let tgt = #[trigger] self.pending@[k].targets@[ti];
                        demand_covers(next@, self.pending@[k].gpu, tgt.0, tgt.1, self.pending@[k].bytes)
                    },
                forall|k: int, ti: int|
                    0 <= k < oi && 0 <= ti < self.overruns@[k].targets@.len() ==> {
                        let tgt = #[trigger] self.overruns@[k].targets@[ti];
                        demand_covers(next@, self.overruns@[k].gpu, tgt.0, tgt.1, self.overruns@[k].bytes)
                    },
            decreases self.overruns@.len() - oi,
        {
            let ghost prev_next = next@;
            Self::add_targets_demands(
                &mut next,
                &self.demands,
                self.overruns[oi].gpu,
                self.overruns[oi].bytes,
                &self.overruns[oi].targets,
            );
            proof {
                assert forall|a: int| 0 <= a < next@.len() implies {
                    let dem = #[trigger] next@[a];
                    &&& dem.bytes > 0
                    &&& demand_backed(self.pending@, self.overruns@, dem.gpu, dem.deployment, dem.epoch)
                } by {
                    if a < prev_next.len() {
                        let old_d = prev_next[a];
                        assert(demand_backed(
                            self.pending@,
                            self.overruns@,
                            old_d.gpu,
                            old_d.deployment,
                            old_d.epoch,
                        ));
                        assert(next@[a].gpu == old_d.gpu);
                        assert(next@[a].deployment == old_d.deployment);
                        assert(next@[a].epoch == old_d.epoch);
                    } else {
                        let dem = next@[a];
                        assert(self.overruns@[oi as int].gpu == dem.gpu);
                        assert(targets_has(
                            self.overruns@[oi as int].targets@,
                            dem.deployment,
                            dem.epoch,
                        ));
                    }
                };
                assert forall|k: int, ti: int|
                    0 <= k < self.pending@.len() && 0 <= ti < self.pending@[k].targets@.len() implies {
                        let tgt = #[trigger] self.pending@[k].targets@[ti];
                        demand_covers(next@, self.pending@[k].gpu, tgt.0, tgt.1, self.pending@[k].bytes)
                    } by {
                    let tgt = self.pending@[k].targets@[ti];
                    lemma_demand_covers_monotone(
                        prev_next,
                        next@,
                        self.pending@[k].gpu,
                        tgt.0,
                        tgt.1,
                        self.pending@[k].bytes,
                    );
                };
                assert forall|k: int, ti: int|
                    0 <= k < oi + 1 && 0 <= ti < self.overruns@[k].targets@.len() implies {
                        let tgt = #[trigger] self.overruns@[k].targets@[ti];
                        demand_covers(next@, self.overruns@[k].gpu, tgt.0, tgt.1, self.overruns@[k].bytes)
                    } by {
                    let tgt = self.overruns@[k].targets@[ti];
                    if k < oi {
                        lemma_demand_covers_monotone(
                            prev_next,
                            next@,
                            self.overruns@[k].gpu,
                            tgt.0,
                            tgt.1,
                            self.overruns@[k].bytes,
                        );
                    } else {
                        assert(self.overruns@[oi as int].targets@[ti] == tgt);
                    }
                };
            }
            oi += 1;
        }

        // Step 2: emit `LiftReclaim` for any prior demand no longer present in `next`.
        self.emit_lifted_demands(&next);
        self.demands = next;
    }

    /// Removes any pending entry whose `(gpu, deployment, epoch)` is currently targeted by a
    /// standing reclaim demand, preventing circular wait between a reclaim target and a waiter.
    fn evict_targeted_pending(&mut self)
        requires
            spec_wf_core(
                old(self).live_procs@,
                old(self).windows@,
                old(self).window_waiters@,
                old(self).pending@,
            ),
            spec_wf_overruns(old(self).live_procs@, old(self).overruns@),
            spec_wf_reclaimable(old(self).reclaimable_epochs@),
            spec_wf_demands(old(self).pending@, old(self).overruns@, old(self).demands@),
        ensures
            final(self).wf(),
            final(self).live_procs@ == old(self).live_procs@,
            final(self).windows@ == old(self).windows@,
            final(self).window_waiters@ == old(self).window_waiters@,
            final(self).overruns@ == old(self).overruns@,
            final(self).reclaimable_epochs@ == old(self).reclaimable_epochs@,
    {
        let ghost prev_pending = self.pending@;
        let ghost prev_demands = self.demands@;
        let mut kept: Vec<PendingEntry> = Vec::new();
        let mut touched_gpus: Vec<LocationId> = Vec::new();
        let mut evicted_any = false;
        let mut pi: usize = 0;
        while pi < self.pending.len()
            invariant
                0 <= pi <= self.pending@.len(),
                spec_wf_core(
                    self.live_procs@,
                    self.windows@,
                    self.window_waiters@,
                    self.pending@,
                ),
                spec_wf_overruns(self.live_procs@, self.overruns@),
                spec_wf_reclaimable(self.reclaimable_epochs@),
                spec_wf_demands(self.pending@, self.overruns@, self.demands@),
                self.live_procs@ == old(self).live_procs@,
                self.windows@ == old(self).windows@,
                self.window_waiters@ == old(self).window_waiters@,
                self.pending@ == prev_pending,
                self.overruns@ == old(self).overruns@,
                self.reclaimable_epochs@ == old(self).reclaimable_epochs@,
                self.demands@ == prev_demands,
                forall|a: int, b: int| 0 <= a < b < kept@.len() ==> kept@[a].id != kept@[b].id,
                forall|a: int| 0 <= a < kept@.len() ==> {
                    let pe = #[trigger] kept@[a];
                    &&& (pe.targets@.len() > 0 ==> pe.bytes > 0)
                    &&& owner_live(self.live_procs@, pe.requester)
                    &&& targets_unique(pe.targets@)
                    &&& targets_monotone(pe.targets@, pe.deployment, pe.epoch, false)
                    &&& (match (pe.deployment, pe.epoch) {
                        (Some(d), Some(e)) => !demands_has(prev_demands, pe.gpu, d, e),
                        _ => true,
                    })
                    &&& (forall|ti: int| 0 <= ti < pe.targets@.len() ==> {
                        let tgt = #[trigger] pe.targets@[ti];
                        demands_has(prev_demands, pe.gpu, tgt.0, tgt.1)
                    })
                    &&& exists|s: int| 0 <= s < pi && self.pending@[s].id == pe.id
                },
                !evicted_any ==> forall|s: int| 0 <= s < pi ==> {
                    let pe = #[trigger] self.pending@[s];
                    match (pe.deployment, pe.epoch) {
                        (Some(d), Some(e)) => !demands_has(prev_demands, pe.gpu, d, e),
                        _ => true,
                    }
                },
            decreases self.pending@.len() - pi,
        {
            let entry = &self.pending[pi];
            let targeted = match (entry.deployment, entry.epoch) {
                (Some(d), Some(e)) => self.find_demand(entry.gpu, d, e).is_some(),
                _ => false,
            };
            if targeted {
                evicted_any = true;
                Self::push_unique_gpu(&mut touched_gpus, entry.gpu);
                self.outputs.push_back(ReclaimOutput::PendingRefused {
                    id: entry.id,
                    requester: entry.requester,
                    gpu: entry.gpu,
                    reason: ReclaimRefusal::NothingToReclaim,
                });
            } else {
                let ghost prev_kept = kept@;
                let entry_targets = Self::clone_targets(&entry.targets);
                kept.push(PendingEntry {
                    id: entry.id,
                    requester: entry.requester,
                    gpu: entry.gpu,
                    deployment: entry.deployment,
                    epoch: entry.epoch,
                    bytes: entry.bytes,
                    targets: entry_targets,
                });
                proof {
                    let src_e = self.pending@[pi as int];
                    assert forall|a: int| 0 <= a < kept@.len() implies {
                        let pe = #[trigger] kept@[a];
                        &&& (pe.targets@.len() > 0 ==> pe.bytes > 0)
                        &&& owner_live(self.live_procs@, pe.requester)
                        &&& targets_unique(pe.targets@)
                        &&& targets_monotone(pe.targets@, pe.deployment, pe.epoch, false)
                        &&& (match (pe.deployment, pe.epoch) {
                            (Some(d), Some(e)) => !demands_has(prev_demands, pe.gpu, d, e),
                            _ => true,
                        })
                        &&& (forall|ti: int| 0 <= ti < pe.targets@.len() ==> {
                            let tgt = #[trigger] pe.targets@[ti];
                            demands_has(prev_demands, pe.gpu, tgt.0, tgt.1)
                        })
                        &&& exists|s: int| 0 <= s < pi + 1 && self.pending@[s].id == pe.id
                    } by {
                        if a < prev_kept.len() {
                            let s = choose|s: int|
                                0 <= s < pi && self.pending@[s].id == prev_kept[a].id;
                            assert(self.pending@[s].id == kept@[a].id);
                        } else {
                            assert(kept@[a].targets@ =~= src_e.targets@);
                            assert(targets_monotone(
                                kept@[a].targets@,
                                kept@[a].deployment,
                                kept@[a].epoch,
                                false,
                            ));
                            assert forall|ti: int| 0 <= ti < kept@[a].targets@.len() implies {
                                let tgt = #[trigger] kept@[a].targets@[ti];
                                demands_has(prev_demands, kept@[a].gpu, tgt.0, tgt.1)
                            } by {
                                let tgt = src_e.targets@[ti];
                                assert(demand_covers(prev_demands, src_e.gpu, tgt.0, tgt.1, src_e.bytes));
                            };
                            assert(self.pending@[pi as int].id == kept@[a].id);
                        }
                    };
                }
            }
            pi += 1;
        }
        if !evicted_any {
            proof {
                assert forall|pi2: int, di: int|
                    0 <= pi2 < self.pending@.len() && 0 <= di < self.demands@.len() implies
                        !(self.pending@[pi2].gpu == self.demands@[di].gpu
                            && self.pending@[pi2].deployment == Some(self.demands@[di].deployment)
                            && self.pending@[pi2].epoch == Some(self.demands@[di].epoch)) by {
                    let pe = self.pending@[pi2];
                    let dem = self.demands@[di];
                    if pe.gpu == dem.gpu
                        && pe.deployment == Some(dem.deployment)
                        && pe.epoch == Some(dem.epoch)
                    {
                        assert(demands_has(prev_demands, pe.gpu, dem.deployment, dem.epoch));
                    }
                };
            }
            return;
        }
        self.pending = kept;
        self.rebuild_demands();
        proof {
            assert forall|oi: int, ti: int|
                0 <= oi < self.overruns@.len() && 0 <= ti < self.overruns@[oi].targets@.len() implies {
                    let tgt = #[trigger] self.overruns@[oi].targets@[ti];
                    demands_has(prev_demands, self.overruns@[oi].gpu, tgt.0, tgt.1)
                } by {
                let tgt = self.overruns@[oi].targets@[ti];
                assert(demand_covers(
                    prev_demands,
                    self.overruns@[oi].gpu,
                    tgt.0,
                    tgt.1,
                    self.overruns@[oi].bytes,
                ));
            };
            lemma_subset_preserves_no_self_demand(
                prev_demands,
                self.pending@,
                self.overruns@,
                self.demands@,
            );
        }
        self.emit_retry_for_nonempty(&touched_gpus);
    }

    fn emit_lifted_demands(&mut self, next: &Vec<ReclaimDemand>)
        ensures
            final(self).live_procs@ == old(self).live_procs@,
            final(self).windows@ == old(self).windows@,
            final(self).window_waiters@ == old(self).window_waiters@,
            final(self).pending@ == old(self).pending@,
            final(self).overruns@ == old(self).overruns@,
            final(self).reclaimable_epochs@ == old(self).reclaimable_epochs@,
            final(self).demands@ == old(self).demands@,
    {
        let mut oi: usize = 0;
        while oi < self.demands.len()
            invariant
                0 <= oi <= self.demands@.len(),
                self.live_procs@ == old(self).live_procs@,
                self.windows@ == old(self).windows@,
                self.window_waiters@ == old(self).window_waiters@,
                self.pending@ == old(self).pending@,
                self.overruns@ == old(self).overruns@,
                self.reclaimable_epochs@ == old(self).reclaimable_epochs@,
                self.demands@ == old(self).demands@,
            decreases self.demands@.len() - oi,
        {
            let old_d = self.demands[oi];
            let mut still = false;
            let mut ni: usize = 0;
            while ni < next.len()
                invariant 0 <= ni <= next@.len(),
                decreases next@.len() - ni,
            {
                if next[ni].gpu == old_d.gpu
                    && next[ni].deployment == old_d.deployment
                    && next[ni].epoch == old_d.epoch
                {
                    still = true;
                    break;
                }
                ni += 1;
            }
            if !still {
                self.outputs.push_back(ReclaimOutput::LiftReclaim {
                    gpu: old_d.gpu,
                    deployment: old_d.deployment,
                    epoch: old_d.epoch,
                });
            }
            oi += 1;
        }
    }

    // -----------------------------------------------------------------------
    // Window transitions
    // -----------------------------------------------------------------------

    fn do_enter_window(&mut self, owner: WindowOwner, gpu: LocationId, tag: u64)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
    {
        if !self.is_owner_live(owner) {
            self.outputs.push_back(ReclaimOutput::WindowRefused { owner, gpu, tag });
            return;
        }
        match self.find_window(gpu) {
            None => {
                // `gpu` has no window holder; by `wf`, `window_waiters` cannot hold `gpu` either.
                let ghost prev_wins = self.windows@;
                self.windows.push((gpu, owner, tag));
                self.outputs.push_back(ReclaimOutput::WindowGranted { owner, gpu, tag });
                proof {
                    assert forall|i: int| 0 <= i < self.window_waiters@.len() implies {
                        let e = #[trigger] self.window_waiters@[i];
                        let g = e.0;
                        let q = e.1@;
                        &&& q.len() > 0
                        &&& windows_has(self.windows@, g)
                        &&& (forall|a: int, b: int| 0 <= a < b < q.len() ==> q[a].0 != q[b].0)
                        &&& (forall|a: int| 0 <= a < q.len() ==> owner_live(self.live_procs@, q[a].0))
                        &&& (forall|w: int, a: int|
                            0 <= w < self.windows@.len() && self.windows@[w].0 == g && 0 <= a < q.len()
                                ==> self.windows@[w].1 != q[a].0)
                    } by {
                        let e = self.window_waiters@[i];
                        let g = e.0;
                        let w = choose|w: int| 0 <= w < prev_wins.len() && prev_wins[w].0 == g;
                        assert(self.windows@[w].0 == g);
                        assert(g != gpu);
                    };
                }
            }
            Some(w_idx) => {
                if owner_eq(self.windows[w_idx].1, owner) {
                    self.outputs.push_back(ReclaimOutput::WindowRefused { owner, gpu, tag });
                    return;
                }
                match self.find_waiters(gpu) {
                    Some(q_idx) => {
                        let mut k: usize = 0;
                        let mut dup = false;
                        while k < self.window_waiters[q_idx].1.len() && !dup
                            invariant
                                self.wf(),
                                q_idx < self.window_waiters@.len(),
                                self.window_waiters@[q_idx as int].0 == gpu,
                                0 <= k <= self.window_waiters@[q_idx as int].1@.len(),
                                !dup ==> forall|j: int| 0 <= j < k
                                    ==> self.window_waiters@[q_idx as int].1@[j].0 != owner,
                            decreases self.window_waiters@[q_idx as int].1@.len() - k,
                        {
                            let cur = self.window_waiters[q_idx].1[k].0;
                            if owner_eq(cur, owner) {
                                dup = true;
                            }
                            k += 1;
                        }
                        if dup {
                            self.outputs.push_back(ReclaimOutput::WindowRefused { owner, gpu, tag });
                            return;
                        }
                        let ghost prev_waiters = self.window_waiters@;
                        proof {
                            let old_e = prev_waiters[q_idx as int];
                            assert(old_e.1@.len() > 0);
                        }
                        let mut entry = self.window_waiters.remove(q_idx);
                        entry.1.push((owner, tag));
                        self.window_waiters.push(entry);
                        self.outputs.push_back(ReclaimOutput::WindowQueued { owner, gpu, tag });
                        proof {
                            assert(windows_has(self.windows@, gpu)) by {
                                assert(self.windows@[w_idx as int].0 == gpu);
                            };
                            assert forall|i: int| 0 <= i < self.window_waiters@.len() implies {
                                let e = #[trigger] self.window_waiters@[i];
                                let g = e.0;
                                let q = e.1@;
                                &&& q.len() > 0
                                &&& windows_has(self.windows@, g)
                                &&& (forall|a: int, b: int| 0 <= a < b < q.len() ==> q[a].0 != q[b].0)
                                &&& (forall|a: int| 0 <= a < q.len() ==> owner_live(self.live_procs@, q[a].0))
                                &&& (forall|w: int, a: int|
                                    0 <= w < self.windows@.len() && self.windows@[w].0 == g && 0 <= a < q.len()
                                        ==> self.windows@[w].1 != q[a].0)
                            } by {
                                if i == self.window_waiters@.len() - 1 {
                                    let old_e = prev_waiters[q_idx as int];
                                    assert(old_e.0 == gpu);
                                    let q = self.window_waiters@[i].1@;
                                    assert forall|w: int, a: int|
                                        0 <= w < self.windows@.len() && self.windows@[w].0 == gpu && 0 <= a < q.len()
                                        implies self.windows@[w].1 != q[a].0 by {
                                        assert(w == w_idx as int);
                                    };
                                } else if i < q_idx {
                                    assert(self.window_waiters@[i] == prev_waiters[i]);
                                } else {
                                    assert(self.window_waiters@[i] == prev_waiters[i + 1]);
                                }
                            };
                        }
                    }
                    None => {
                        let mut q: Vec<(WindowOwner, u64)> = Vec::new();
                        q.push((owner, tag));
                        self.window_waiters.push((gpu, q));
                        self.outputs.push_back(ReclaimOutput::WindowQueued { owner, gpu, tag });
                        proof {
                            assert(windows_has(self.windows@, gpu)) by {
                                assert(self.windows@[w_idx as int].0 == gpu);
                            };
                            assert forall|w: int|
                                0 <= w < self.windows@.len() && self.windows@[w].0 == gpu
                                implies self.windows@[w].1 != owner by {
                                assert(w == w_idx as int);
                            };
                        }
                    }
                }
            }
        }
    }

    /// Whether `w` appears in some GPU's window wait queue in `queues`.
    pub open spec fn waiter_in_queues(
        queues: Seq<(LocationId, Vec<(WindowOwner, u64)>)>,
        w: (WindowOwner, u64),
    ) -> bool {
        exists|oq: int, ou: int|
            0 <= oq < queues.len()
            && 0 <= ou < queues[oq].1@.len()
            && w == queues[oq].1@[ou]
    }

    /// Releases GPU `gpu`'s window at `w_idx` when `q_idx` holds its non-empty FIFO wait queue,
    /// promoting the front waiter to become the new exclusive window holder.
    fn release_window_promote(&mut self, w_idx: usize, q_idx: usize)
        requires
            spec_wf_windows(old(self).live_procs@, old(self).windows@, old(self).window_waiters@),
            w_idx < old(self).windows@.len(),
            q_idx < old(self).window_waiters@.len(),
            old(self).window_waiters@[q_idx as int].0 == old(self).windows@[w_idx as int].0,
        ensures
            spec_wf_windows(final(self).live_procs@, final(self).windows@, final(self).window_waiters@),
            final(self).live_procs@ == old(self).live_procs@,
            final(self).pending@ == old(self).pending@,
            final(self).overruns@ == old(self).overruns@,
            final(self).reclaimable_epochs@ == old(self).reclaimable_epochs@,
            final(self).demands@ == old(self).demands@,
            final(self).windows@.len() == old(self).windows@.len(),
            forall|a: int| 0 <= a < w_idx ==> final(self).windows@[a] == old(self).windows@[a],
            forall|a: int| w_idx <= a < old(self).windows@.len() - 1
                ==> final(self).windows@[a] == old(self).windows@[a + 1],
            exists|q: int, u: int|
                0 <= q < old(self).window_waiters@.len()
                && 0 <= u < old(self).window_waiters@[q].1@.len()
                && final(self).windows@[final(self).windows@.len() - 1].1
                    == old(self).window_waiters@[q].1@[u].0,
            forall|q: int, u: int|
                0 <= q < final(self).window_waiters@.len()
                && 0 <= u < final(self).window_waiters@[q].1@.len() ==>
                    Self::waiter_in_queues(
                        old(self).window_waiters@,
                        #[trigger] final(self).window_waiters@[q].1@[u],
                    ),
    {
        let ghost old_wins = self.windows@;
        let ghost old_waiters = self.window_waiters@;
        let gpu = self.windows[w_idx].0;
        let _ = self.windows.remove(w_idx);
        proof {
            let old_e = old_waiters[q_idx as int];
            assert(old_e.1@.len() > 0);
        }
        let mut entry = self.window_waiters.remove(q_idx);
        let ghost orig_q = entry.1@;
        let (next_owner, next_tag) = entry.1.remove(0);
        let pushed = entry.1.len() > 0;
        if pushed {
            self.window_waiters.push(entry);
        }
        self.windows.push((gpu, next_owner, next_tag));
        self.outputs.push_back(ReclaimOutput::WindowGranted {
            owner: next_owner,
            gpu,
            tag: next_tag,
        });
        proof {
            assert(old_waiters[q_idx as int].1@[0].0 == next_owner);
            assert forall|i: int| 0 <= i < self.window_waiters@.len() implies {
                let e = #[trigger] self.window_waiters@[i];
                let g = e.0;
                let q = e.1@;
                &&& q.len() > 0
                &&& windows_has(self.windows@, g)
                &&& (forall|a: int, b: int| 0 <= a < b < q.len() ==> q[a].0 != q[b].0)
                &&& (forall|a: int| 0 <= a < q.len() ==> owner_live(self.live_procs@, q[a].0))
                &&& (forall|w: int, a: int|
                    0 <= w < self.windows@.len() && self.windows@[w].0 == g && 0 <= a < q.len()
                        ==> self.windows@[w].1 != q[a].0)
            } by {
                let g = self.window_waiters@[i].0;
                if pushed && i == self.window_waiters@.len() - 1 {
                    assert(g == gpu);
                    assert(self.windows@[self.windows@.len() - 1].0 == gpu);
                } else {
                    let src = if i < q_idx { i } else { i + 1 };
                    assert(self.window_waiters@[i] == old_waiters[src]);
                    assert(g != gpu);
                    let w = choose|w: int| 0 <= w < old_wins.len() && old_wins[w].0 == g;
                    assert(w != w_idx);
                    if w < w_idx {
                        assert(self.windows@[w].0 == g);
                    } else {
                        assert(self.windows@[w - 1].0 == g);
                    }
                }
            };
            assert forall|q: int, u: int|
                0 <= q < self.window_waiters@.len()
                && 0 <= u < self.window_waiters@[q].1@.len() implies
                    Self::waiter_in_queues(
                        old_waiters,
                        #[trigger] self.window_waiters@[q].1@[u],
                    ) by {
                if pushed && q == self.window_waiters@.len() - 1 {
                    assert(self.window_waiters@[q].1@[u] == orig_q[u + 1]);
                    assert(old_waiters[q_idx as int].1@[u + 1] == orig_q[u + 1]);
                } else if q < q_idx {
                    assert(self.window_waiters@[q] == old_waiters[q]);
                } else {
                    assert(self.window_waiters@[q] == old_waiters[q + 1]);
                }
            };
        }
    }

    /// Releases GPU `gpu`'s window at `w_idx` when no FIFO waiter is queued on that GPU.
    fn release_window_empty(&mut self, w_idx: usize)
        requires
            spec_wf_windows(old(self).live_procs@, old(self).windows@, old(self).window_waiters@),
            w_idx < old(self).windows@.len(),
            forall|j: int| 0 <= j < old(self).window_waiters@.len()
                ==> old(self).window_waiters@[j].0 != old(self).windows@[w_idx as int].0,
        ensures
            spec_wf_windows(final(self).live_procs@, final(self).windows@, final(self).window_waiters@),
            final(self).live_procs@ == old(self).live_procs@,
            final(self).pending@ == old(self).pending@,
            final(self).overruns@ == old(self).overruns@,
            final(self).reclaimable_epochs@ == old(self).reclaimable_epochs@,
            final(self).demands@ == old(self).demands@,
            final(self).windows@.len() + 1 == old(self).windows@.len(),
            forall|a: int| 0 <= a < w_idx ==> final(self).windows@[a] == old(self).windows@[a],
            forall|a: int| w_idx <= a < old(self).windows@.len() - 1
                ==> final(self).windows@[a] == old(self).windows@[a + 1],
            final(self).window_waiters@ == old(self).window_waiters@,
    {
        let ghost old_wins = self.windows@;
        let ghost old_waiters = self.window_waiters@;
        let ghost gpu = self.windows@[w_idx as int].0;
        let _ = self.windows.remove(w_idx);
        proof {
            assert forall|i: int| 0 <= i < self.window_waiters@.len() implies {
                let e = #[trigger] self.window_waiters@[i];
                let g = e.0;
                let q = e.1@;
                &&& q.len() > 0
                &&& windows_has(self.windows@, g)
                &&& (forall|a: int, b: int| 0 <= a < b < q.len() ==> q[a].0 != q[b].0)
                &&& (forall|a: int| 0 <= a < q.len() ==> owner_live(self.live_procs@, q[a].0))
                &&& (forall|w: int, a: int|
                    0 <= w < self.windows@.len() && self.windows@[w].0 == g && 0 <= a < q.len()
                        ==> self.windows@[w].1 != q[a].0)
            } by {
                let old_e = old_waiters[i];
                let g = old_e.0;
                assert(g != gpu);
                let w = choose|w: int| 0 <= w < old_wins.len() && old_wins[w].0 == g;
                assert(w != w_idx);
                if w < w_idx {
                    assert(self.windows@[w].0 == g);
                } else {
                    assert(self.windows@[w - 1].0 == g);
                }
            };
        }
    }

    /// Releases GPU `gpu`'s window held at `w_idx` and promotes the front FIFO waiter if any.
    fn release_window_at(&mut self, w_idx: usize)
        requires
            spec_wf_windows(old(self).live_procs@, old(self).windows@, old(self).window_waiters@),
            w_idx < old(self).windows@.len(),
        ensures
            spec_wf_windows(final(self).live_procs@, final(self).windows@, final(self).window_waiters@),
            final(self).live_procs@ == old(self).live_procs@,
            final(self).pending@ == old(self).pending@,
            final(self).overruns@ == old(self).overruns@,
            final(self).reclaimable_epochs@ == old(self).reclaimable_epochs@,
            final(self).demands@ == old(self).demands@,
            final(self).windows@.len() <= old(self).windows@.len(),
            final(self).windows@.len() + 1 >= old(self).windows@.len(),
            forall|a: int| 0 <= a < w_idx ==> final(self).windows@[a] == old(self).windows@[a],
            forall|a: int| w_idx <= a < old(self).windows@.len() - 1
                ==> final(self).windows@[a] == old(self).windows@[a + 1],
            final(self).windows@.len() == old(self).windows@.len() ==>
                exists|q: int, u: int|
                    0 <= q < old(self).window_waiters@.len()
                    && 0 <= u < old(self).window_waiters@[q].1@.len()
                    && final(self).windows@[final(self).windows@.len() - 1].1
                        == old(self).window_waiters@[q].1@[u].0,
            forall|q: int, u: int|
                0 <= q < final(self).window_waiters@.len()
                && 0 <= u < final(self).window_waiters@[q].1@.len() ==>
                    Self::waiter_in_queues(
                        old(self).window_waiters@,
                        #[trigger] final(self).window_waiters@[q].1@[u],
                    ),
    {
        let gpu = self.windows[w_idx].0;
        if let Some(q_idx) = self.find_waiters(gpu) {
            self.release_window_promote(w_idx, q_idx);
        } else {
            self.release_window_empty(w_idx);
            proof {
                assert forall|q: int, u: int|
                    0 <= q < self.window_waiters@.len()
                    && 0 <= u < self.window_waiters@[q].1@.len() implies
                        Self::waiter_in_queues(
                            old(self).window_waiters@,
                            #[trigger] self.window_waiters@[q].1@[u],
                        ) by {
                    assert(self.window_waiters@[q] == old(self).window_waiters@[q]);
                    assert(self.window_waiters@[q].1@[u] == old(self).window_waiters@[q].1@[u]);
                };
            }
        }
    }

    fn do_exit_window(&mut self, owner: WindowOwner, gpu: LocationId)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
    {
        match self.find_window(gpu) {
            Some(w_idx) if owner_eq(self.windows[w_idx].1, owner) => {
                self.outputs.push_back(ReclaimOutput::WindowExited { owner, gpu });
                self.release_window_at(w_idx);
                if self.find_window(gpu).is_none() && self.has_pending_on(gpu) {
                    self.outputs.push_back(ReclaimOutput::RetryPending { gpu });
                }
            }
            _ => {
                self.outputs.push_back(ReclaimOutput::WindowRefused { owner, gpu, tag: 0 });
            }
        }
    }

    /// Removes `owner` from every window wait queue, releases any active window held by `owner`,
    /// and refuses every pending request owned by `owner`.
    fn purge_owner(&mut self, owner: WindowOwner, drop_live: Option<ProcId>)
        requires
            old(self).wf(),
            match drop_live {
                Some(p) => owner == WindowOwner::Proc(p),
                None => owner == WindowOwner::TransferServer,
            },
        ensures
            final(self).wf(),
    {
        // Step 1: strip `owner` from every GPU's window wait queue first so promoting waiters
        // cannot promote the departed `owner`.
        let mut new_waiters: Vec<(LocationId, Vec<(WindowOwner, u64)>)> = Vec::new();
        let mut qi: usize = 0;
        while qi < self.window_waiters.len()
            invariant
                0 <= qi <= self.window_waiters@.len(),
                self.wf(),
                forall|a: int, b: int|
                    0 <= a < b < new_waiters@.len() ==> new_waiters@[a].0 != new_waiters@[b].0,
                forall|a: int| 0 <= a < new_waiters@.len() ==> {
                    let entry = #[trigger] new_waiters@[a];
                    let g = entry.0;
                    let q = entry.1@;
                    &&& q.len() > 0
                    &&& windows_has(self.windows@, g)
                    &&& (forall|u: int, v: int| 0 <= u < v < q.len() ==> q[u].0 != q[v].0)
                    &&& (forall|u: int| 0 <= u < q.len() ==> q[u].0 != owner && owner_live(self.live_procs@, q[u].0))
                    &&& (forall|w: int, u: int|
                        0 <= w < self.windows@.len() && self.windows@[w].0 == g && 0 <= u < q.len()
                            ==> self.windows@[w].1 != q[u].0)
                    &&& exists|src: int| 0 <= src < qi && self.window_waiters@[src].0 == g
                },
            decreases self.window_waiters@.len() - qi,
        {
            let gpu = self.window_waiters[qi].0;
            let mut filtered: Vec<(WindowOwner, u64)> = Vec::new();
            let mut k: usize = 0;
            while k < self.window_waiters[qi].1.len()
                invariant
                    0 <= qi < self.window_waiters@.len(),
                    gpu == self.window_waiters@[qi as int].0,
                    0 <= k <= self.window_waiters@[qi as int].1@.len(),
                    self.wf(),
                    forall|u: int, v: int| 0 <= u < v < filtered@.len() ==> filtered@[u].0 != filtered@[v].0,
                    forall|u: int| 0 <= u < filtered@.len() ==> {
                        &&& filtered@[u].0 != owner
                        &&& owner_live(self.live_procs@, filtered@[u].0)
                        &&& exists|s: int| 0 <= s < k && self.window_waiters@[qi as int].1@[s] == filtered@[u]
                    },
                decreases self.window_waiters@[qi as int].1@.len() - k,
            {
                let item = self.window_waiters[qi].1[k];
                if !owner_eq(item.0, owner) {
                    let ghost prev_f = filtered@;
                    proof {
                        let w_entry = self.window_waiters@[qi as int];
                        let q = w_entry.1@;
                        assert(owner_live(self.live_procs@, q[k as int].0));
                        assert forall|u: int| 0 <= u < filtered@.len() implies filtered@[u].0 != item.0 by {
                            let s = choose|s: int| 0 <= s < k && q[s] == filtered@[u];
                            assert(q[s].0 != q[k as int].0);
                        };
                    }
                    filtered.push(item);
                    proof {
                        let w_entry = self.window_waiters@[qi as int];
                        assert forall|u: int| 0 <= u < filtered@.len() implies {
                            &&& filtered@[u].0 != owner
                            &&& owner_live(self.live_procs@, filtered@[u].0)
                            &&& exists|s: int| 0 <= s < k + 1 && self.window_waiters@[qi as int].1@[s] == filtered@[u]
                        } by {
                            if u < prev_f.len() {
                                let s = choose|s: int| 0 <= s < k && self.window_waiters@[qi as int].1@[s] == prev_f[u];
                                assert(self.window_waiters@[qi as int].1@[s] == filtered@[u]);
                            } else {
                                assert(filtered@[u] == item);
                                assert(self.window_waiters@[qi as int].1@[k as int] == item);
                                assert(owner_live(self.live_procs@, w_entry.1@[k as int].0));
                            }
                        };
                    }
                }
                k += 1;
            }
            if filtered.len() > 0 {
                new_waiters.push((gpu, filtered));
            }
            qi += 1;
        }
        self.window_waiters = new_waiters;

        // Step 2: release every active window held by `owner` (promoting next surviving waiter).
        let mut touched_gpus: Vec<LocationId> = Vec::new();
        let mut wi: usize = 0;
        let mut remaining: usize = self.windows.len();
        while wi < remaining
            invariant
                0 <= wi <= remaining <= self.windows@.len(),
                self.wf(),
                forall|a: int| 0 <= a < wi ==> self.windows@[a].1 != owner,
                forall|a: int| remaining <= a < self.windows@.len() ==> self.windows@[a].1 != owner,
                forall|a: int, u: int|
                    0 <= a < self.window_waiters@.len() && 0 <= u < self.window_waiters@[a].1@.len()
                        ==> self.window_waiters@[a].1@[u].0 != owner,
            decreases remaining - wi,
        {
            if owner_eq(self.windows[wi].1, owner) {
                let win_gpu = self.windows[wi].0;
                Self::push_unique_gpu(&mut touched_gpus, win_gpu);
                let ghost prev_wins = self.windows@;
                let ghost prev_waiters = self.window_waiters@;
                self.release_window_at(wi);
                remaining -= 1;
                proof {
                    assert forall|a: int| 0 <= a < wi implies self.windows@[a].1 != owner by {
                        assert(self.windows@[a] == prev_wins[a]);
                    };
                    assert forall|a: int| remaining <= a < self.windows@.len() implies self.windows@[a].1 != owner by {
                        if self.windows@.len() == prev_wins.len() && a == self.windows@.len() - 1 {
                            let (q, u) = choose|q: int, u: int|
                                0 <= q < prev_waiters.len()
                                && 0 <= u < prev_waiters[q].1@.len()
                                && self.windows@[a].1 == prev_waiters[q].1@[u].0;
                            assert(prev_waiters[q].1@[u].0 != owner);
                        } else {
                            assert(self.windows@[a] == prev_wins[a + 1]);
                        }
                    };
                }
            } else {
                wi += 1;
            }
        }

        // Step 3: refuse and remove every pending entry owned by `owner`.
        let ghost prev_demands = self.demands@;
        let mut kept: Vec<PendingEntry> = Vec::new();
        let mut pi: usize = 0;
        while pi < self.pending.len()
            invariant
                0 <= pi <= self.pending@.len(),
                self.wf(),
                self.demands@ == prev_demands,
                forall|a: int| 0 <= a < self.windows@.len() ==> self.windows@[a].1 != owner,
                forall|a: int, u: int|
                    0 <= a < self.window_waiters@.len() && 0 <= u < self.window_waiters@[a].1@.len()
                        ==> self.window_waiters@[a].1@[u].0 != owner,
                forall|a: int, b: int| 0 <= a < b < kept@.len() ==> kept@[a].id != kept@[b].id,
                forall|a: int| 0 <= a < kept@.len() ==> {
                    let pe = #[trigger] kept@[a];
                    &&& (pe.targets@.len() > 0 ==> pe.bytes > 0)
                    &&& pe.requester != owner
                    &&& owner_live(self.live_procs@, pe.requester)
                    &&& targets_unique(pe.targets@)
                    &&& targets_monotone(pe.targets@, pe.deployment, pe.epoch, false)
                    &&& (match (pe.deployment, pe.epoch) {
                        (Some(d), Some(e)) => !demands_has(prev_demands, pe.gpu, d, e),
                        _ => true,
                    })
                    &&& (forall|ti: int| 0 <= ti < pe.targets@.len() ==> {
                        let tgt = #[trigger] pe.targets@[ti];
                        demands_has(prev_demands, pe.gpu, tgt.0, tgt.1)
                    })
                    &&& exists|s: int| 0 <= s < pi && self.pending@[s].id == pe.id
                },
            decreases self.pending@.len() - pi,
        {
            let entry = &self.pending[pi];
            if owner_eq(entry.requester, owner) {
                Self::push_unique_gpu(&mut touched_gpus, entry.gpu);
                self.outputs.push_back(ReclaimOutput::PendingRefused {
                    id: entry.id,
                    requester: entry.requester,
                    gpu: entry.gpu,
                    reason: ReclaimRefusal::RequesterGone,
                });
                proof {
                    assert forall|a: int| 0 <= a < kept@.len() implies {
                        let pe = #[trigger] kept@[a];
                        exists|s: int| 0 <= s < pi + 1 && self.pending@[s].id == pe.id
                    } by {
                        let s = choose|s: int| 0 <= s < pi && self.pending@[s].id == kept@[a].id;
                        assert(0 <= s < pi + 1 && self.pending@[s].id == kept@[a].id);
                    };
                }
            } else {
                let ghost prev_kept = kept@;
                proof {
                    let pe = self.pending@[pi as int];
                    assert(pe.targets@.len() > 0 ==> pe.bytes > 0);
                    assert(owner_live(self.live_procs@, pe.requester));
                    assert(targets_unique(pe.targets@));
                    assert(targets_monotone(pe.targets@, pe.deployment, pe.epoch, false));
                }
                kept.push(PendingEntry {
                    id: entry.id,
                    requester: entry.requester,
                    gpu: entry.gpu,
                    deployment: entry.deployment,
                    epoch: entry.epoch,
                    bytes: entry.bytes,
                    targets: Self::clone_targets(&entry.targets),
                });
                proof {
                    let pe = self.pending@[pi as int];
                    assert forall|a: int| 0 <= a < kept@.len() implies {
                        let ke = #[trigger] kept@[a];
                        &&& (ke.targets@.len() > 0 ==> ke.bytes > 0)
                        &&& ke.requester != owner
                        &&& owner_live(self.live_procs@, ke.requester)
                        &&& targets_unique(ke.targets@)
                        &&& targets_monotone(ke.targets@, ke.deployment, ke.epoch, false)
                        &&& (match (ke.deployment, ke.epoch) {
                            (Some(d), Some(e)) => !demands_has(prev_demands, ke.gpu, d, e),
                            _ => true,
                        })
                        &&& (forall|ti: int| 0 <= ti < ke.targets@.len() ==> {
                            let tgt = #[trigger] ke.targets@[ti];
                            demands_has(prev_demands, ke.gpu, tgt.0, tgt.1)
                        })
                        &&& exists|s: int| 0 <= s < pi + 1 && self.pending@[s].id == ke.id
                    } by {
                        if a < prev_kept.len() {
                            let s = choose|s: int| 0 <= s < pi && self.pending@[s].id == prev_kept[a].id;
                            assert(self.pending@[s].id == kept@[a].id);
                        } else {
                            assert(kept@[a].targets@ =~= pe.targets@);
                            assert(targets_unique(kept@[a].targets@));
                            assert(targets_monotone(
                                kept@[a].targets@,
                                kept@[a].deployment,
                                kept@[a].epoch,
                                false,
                            ));
                            if let (Some(d), Some(e)) = (pe.deployment, pe.epoch) {
                                if demands_has(prev_demands, pe.gpu, d, e) {
                                    let di = choose|di: int|
                                        0 <= di < prev_demands.len()
                                        && prev_demands[di].gpu == pe.gpu
                                        && prev_demands[di].deployment == d
                                        && prev_demands[di].epoch == e;
                                    assert(self.demands@[di] == prev_demands[di]);
                                }
                            }
                            assert forall|ti: int| 0 <= ti < kept@[a].targets@.len() implies {
                                let tgt = #[trigger] kept@[a].targets@[ti];
                                demands_has(prev_demands, kept@[a].gpu, tgt.0, tgt.1)
                            } by {
                                let tgt = pe.targets@[ti];
                                assert(demand_covers(prev_demands, pe.gpu, tgt.0, tgt.1, pe.bytes));
                            };
                            assert(self.pending@[pi as int].id == kept@[a].id);
                        }
                    };
                }
            }
            pi += 1;
        }
        self.pending = kept;

        // Step 3b: remove active overruns owned by `owner` (preserving overruns owned by other
        // live owners even when they target `owner`'s epoch).
        let mut kept_ov: Vec<OverrunEntry> = Vec::new();
        let mut oi: usize = 0;
        while oi < self.overruns.len()
            invariant
                0 <= oi <= self.overruns@.len(),
                spec_wf_overruns(self.live_procs@, self.overruns@),
                forall|ok: int, ti: int|
                    0 <= ok < self.overruns@.len() && 0 <= ti < self.overruns@[ok].targets@.len() ==> {
                        let tgt = #[trigger] self.overruns@[ok].targets@[ti];
                        demands_has(prev_demands, self.overruns@[ok].gpu, tgt.0, tgt.1)
                    },
                forall|a: int, b: int|
                    0 <= a < b < kept_ov@.len() ==>
                        (kept_ov@[a].owner, kept_ov@[a].gpu, kept_ov@[a].item)
                            != (kept_ov@[b].owner, kept_ov@[b].gpu, kept_ov@[b].item),
                forall|a: int| 0 <= a < kept_ov@.len() ==> {
                    let ov = #[trigger] kept_ov@[a];
                    &&& ov.bytes > 0
                    &&& ov.owner != owner
                    &&& owner_live(self.live_procs@, ov.owner)
                    &&& targets_unique(ov.targets@)
                    &&& overrun_targets_monotone(self.live_procs@, ov.owner, ov.targets@)
                    &&& (forall|ti: int| 0 <= ti < ov.targets@.len() ==> {
                        let tgt = #[trigger] ov.targets@[ti];
                        demands_has(prev_demands, ov.gpu, tgt.0, tgt.1)
                    })
                    &&& exists|s: int|
                        0 <= s < oi
                        && (self.overruns@[s].owner, self.overruns@[s].gpu, self.overruns@[s].item)
                            == (ov.owner, ov.gpu, ov.item)
                },
            decreases self.overruns@.len() - oi,
        {
            let ov = &self.overruns[oi];
            if owner_eq(ov.owner, owner) {
                Self::push_unique_gpu(&mut touched_gpus, ov.gpu);
            } else {
                let ghost prev_ko = kept_ov@;
                let src_targets = Self::clone_targets(&ov.targets);
                kept_ov.push(OverrunEntry {
                    owner: ov.owner,
                    gpu: ov.gpu,
                    item: ov.item,
                    bytes: ov.bytes,
                    targets: src_targets,
                });
                proof {
                    let src = self.overruns@[oi as int];
                    assert forall|a: int| 0 <= a < kept_ov@.len() implies {
                        let kv = #[trigger] kept_ov@[a];
                        &&& kv.bytes > 0
                        &&& kv.owner != owner
                        &&& owner_live(self.live_procs@, kv.owner)
                        &&& targets_unique(kv.targets@)
                        &&& overrun_targets_monotone(self.live_procs@, kv.owner, kv.targets@)
                        &&& (forall|ti: int| 0 <= ti < kv.targets@.len() ==> {
                            let tgt = #[trigger] kv.targets@[ti];
                            demands_has(prev_demands, kv.gpu, tgt.0, tgt.1)
                        })
                        &&& exists|s: int|
                            0 <= s < oi + 1
                            && (self.overruns@[s].owner, self.overruns@[s].gpu, self.overruns@[s].item)
                                == (kv.owner, kv.gpu, kv.item)
                    } by {
                        if a < prev_ko.len() {
                            let s = choose|s: int|
                                0 <= s < oi
                                && (self.overruns@[s].owner, self.overruns@[s].gpu, self.overruns@[s].item)
                                    == (prev_ko[a].owner, prev_ko[a].gpu, prev_ko[a].item);
                            assert(self.overruns@[s].owner == kept_ov@[a].owner);
                        } else {
                            assert(kept_ov@[a].targets@ =~= src.targets@);
                            assert(targets_unique(kept_ov@[a].targets@));
                            assert(overrun_targets_monotone(
                                self.live_procs@,
                                kept_ov@[a].owner,
                                kept_ov@[a].targets@,
                            ));
                            assert(self.overruns@[oi as int].owner == kept_ov@[a].owner);
                        }
                    };
                }
            }
            oi += 1;
        }
        self.overruns = kept_ov;

        // Step 4: drop `proc_id` from `live_procs` if this was a worker disconnect.
        if let Some(p) = drop_live {
            let mut next_live: Vec<(ProcId, DeploymentId, EpochId)> = Vec::new();
            let mut li: usize = 0;
            while li < self.live_procs.len()
                invariant
                    0 <= li <= self.live_procs@.len(),
                    forall|a: int, b: int|
                        0 <= a < b < self.live_procs@.len() ==> self.live_procs@[a].0 != self.live_procs@[b].0,
                    forall|a: int, b: int|
                        0 <= a < b < next_live@.len() ==> next_live@[a].0 != next_live@[b].0,
                    forall|a: int| 0 <= a < next_live@.len() ==> {
                        &&& next_live@[a].0 != p
                        &&& exists|s: int| 0 <= s < li && self.live_procs@[s] == next_live@[a]
                    },
                    forall|s: int| 0 <= s < li && self.live_procs@[s].0 != p ==>
                        live_contains(next_live@, self.live_procs@[s].0),
                decreases self.live_procs@.len() - li,
            {
                let item = self.live_procs[li];
                if item.0 != p {
                    let ghost prev_nl = next_live@;
                    next_live.push(item);
                    proof {
                        assert forall|s: int| 0 <= s <= li && self.live_procs@[s].0 != p implies
                            live_contains(next_live@, self.live_procs@[s].0) by {
                            if s < li {
                                let idx = choose|idx: int| 0 <= idx < prev_nl.len()
                                    && prev_nl[idx].0 == self.live_procs@[s].0;
                                assert(next_live@[idx].0 == self.live_procs@[s].0);
                            } else {
                                assert(next_live@[next_live@.len() - 1].0 == item.0);
                            }
                        };
                    }
                }
                li += 1;
            }
            proof {
                assert forall|q: ProcId| q != p && live_contains(self.live_procs@, q) implies
                    live_contains(next_live@, q) by {
                    let s = choose|s: int| 0 <= s < self.live_procs@.len() && self.live_procs@[s].0 == q;
                    assert(self.live_procs@[s].0 != p);
                };
                assert forall|ok: int| 0 <= ok < self.overruns@.len() implies
                    overrun_targets_monotone(next_live@, self.overruns@[ok].owner, self.overruns@[ok].targets@) by {
                    let ov = self.overruns@[ok];
                    assert forall|npi: int|
                        0 <= npi < next_live@.len() && ov.owner == WindowOwner::Proc(next_live@[npi].0) implies
                            targets_monotone(ov.targets@, Some(next_live@[npi].1), Some(next_live@[npi].2), true) by {
                        let s = choose|s: int| 0 <= s < self.live_procs@.len() && self.live_procs@[s] == next_live@[npi];
                        assert(ov.owner == WindowOwner::Proc(self.live_procs@[s].0));
                    };
                };
            }
            self.live_procs = next_live;
        }

        // Step 5: rebuild standing demands from surviving pending and overrun entries (keeping
        // demands against this departed process's epoch alive as long as another owner still needs
        // it!).
        self.rebuild_demands();
        proof {
            lemma_subset_preserves_no_self_demand(
                prev_demands,
                self.pending@,
                self.overruns@,
                self.demands@,
            );
        }
        self.emit_retry_for_nonempty(&touched_gpus);
    }

    fn clone_targets(src: &Vec<(DeploymentId, EpochId)>) -> (res: Vec<(DeploymentId, EpochId)>)
        ensures
            res@ =~= src@,
    {
        let mut out: Vec<(DeploymentId, EpochId)> = Vec::new();
        let mut i: usize = 0;
        while i < src.len()
            invariant
                0 <= i <= src@.len(),
                out@ =~= src@.take(i as int),
            decreases src@.len() - i,
        {
            out.push(src[i]);
            i += 1;
        }
        proof {
            assert(src@.take(src@.len() as int) =~= src@);
        }
        out
    }

    fn dedup_targets(
        raw: &Vec<(DeploymentId, EpochId)>,
        self_dep: Option<DeploymentId>,
        self_ep: Option<EpochId>,
        allow_self: bool,
    ) -> (res: Vec<(DeploymentId, EpochId)>)
        ensures
            targets_unique(res@),
            targets_monotone(res@, self_dep, self_ep, allow_self),
    {
        let mut out: Vec<(DeploymentId, EpochId)> = Vec::new();
        let mut i: usize = 0;
        while i < raw.len()
            invariant
                0 <= i <= raw@.len(),
                targets_unique(out@),
                targets_monotone(out@, self_dep, self_ep, allow_self),
            decreases raw@.len() - i,
        {
            let pair = raw[i];
            let forbidden = match (self_dep, self_ep) {
                (Some(d), Some(e)) => {
                    e > 0 && pair.0 == d && if allow_self { pair.1 > e } else { pair.1 >= e }
                }
                _ => false,
            };
            if !forbidden {
                let mut seen = false;
                let mut j: usize = 0;
                while j < out.len() && !seen
                    invariant
                        0 <= j <= out@.len(),
                        !seen ==> forall|k: int| 0 <= k < j ==> out@[k] != pair,
                    decreases out@.len() - j,
                {
                    if out[j].0 == pair.0 && out[j].1 == pair.1 {
                        seen = true;
                    }
                    j += 1;
                }
                if !seen {
                    out.push(pair);
                }
            }
            i += 1;
        }
        out
    }

    // -----------------------------------------------------------------------
    // Reclaim / pending transitions
    // -----------------------------------------------------------------------

    fn do_proc_connected(
        &mut self,
        proc_id: ProcId,
        deployment: DeploymentId,
        epoch: EpochId,
        reclaimable: bool,
    )
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
    {
        if reclaimable && self.find_reclaimable(deployment, epoch).is_none() {
            self.reclaimable_epochs.push((deployment, epoch));
        }
        if self.find_live(proc_id).is_some() {
            return;
        }
        let ghost prev_live = self.live_procs@;
        self.live_procs.push((proc_id, deployment, epoch));
        proof {
            assert forall|o: WindowOwner| owner_live(prev_live, o) implies owner_live(self.live_procs@, o) by {
                match o {
                    WindowOwner::TransferServer => {}
                    WindowOwner::Proc(q) => {
                        let idx = choose|idx: int| 0 <= idx < prev_live.len() && prev_live[idx].0 == q;
                        assert(self.live_procs@[idx].0 == q);
                    }
                }
            };
            assert forall|ok: int| 0 <= ok < self.overruns@.len() implies
                overrun_targets_monotone(self.live_procs@, self.overruns@[ok].owner, self.overruns@[ok].targets@) by {
                let ov = self.overruns@[ok];
                assert(owner_live(prev_live, ov.owner));
                assert forall|pi: int|
                    0 <= pi < self.live_procs@.len() && ov.owner == WindowOwner::Proc(self.live_procs@[pi].0) implies
                        targets_monotone(ov.targets@, Some(self.live_procs@[pi].1), Some(self.live_procs@[pi].2), true) by {
                    if pi == prev_live.len() {
                        let old_idx = choose|idx: int| 0 <= idx < prev_live.len() && prev_live[idx].0 == proc_id;
                        assert(prev_live[old_idx].0 == proc_id);
                    } else {
                        assert(self.live_procs@[pi] == prev_live[pi]);
                    }
                };
            };
        }
        // Re-emit every standing non-exhausted reclaim demand for `(deployment, epoch)` (covering
        // both pending admission waits and active driver overruns) so a relaunched predecessor
        // immediately learns what it must reclaim.
        let mut i: usize = 0;
        while i < self.demands.len()
            invariant
                0 <= i <= self.demands@.len(),
                self.wf(),
            decreases self.demands@.len() - i,
        {
            let dem = self.demands[i];
            if dem.deployment == deployment && dem.epoch == epoch && !dem.exhausted {
                self.outputs.push_back(ReclaimOutput::SendReclaim {
                    proc_id,
                    gpu: dem.gpu,
                    deployment,
                    epoch,
                    bytes: dem.bytes,
                });
            }
            i += 1;
        }
    }

    fn do_epoch_retired(&mut self, deployment: DeploymentId, epoch: EpochId)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
    {
        if let Some(idx) = self.find_reclaimable(deployment, epoch) {
            let _ = self.reclaimable_epochs.remove(idx);
        }
    }

    fn do_set_overrun(
        &mut self,
        owner: WindowOwner,
        gpu: LocationId,
        item: ItemId,
        bytes: u64,
        raw_targets: Vec<(DeploymentId, EpochId)>,
    )
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
    {
        if bytes == 0 {
            let Some(oi) = self.find_overrun(owner, gpu, item) else {
                return;
            };
            let ghost prev_demands = self.demands@;
            let ghost prev_pending = self.pending@;
            let ghost prev_overruns = self.overruns@;
            let _ = self.overruns.remove(oi);
            self.rebuild_demands();
            proof {
                assert forall|pi: int| 0 <= pi < self.pending@.len() implies {
                    let pe = #[trigger] self.pending@[pi];
                    &&& (match (pe.deployment, pe.epoch) {
                        (Some(d), Some(e)) => !demands_has(prev_demands, pe.gpu, d, e),
                        _ => true,
                    })
                    &&& (forall|ti: int| 0 <= ti < pe.targets@.len() ==> {
                        let tgt = #[trigger] pe.targets@[ti];
                        demands_has(prev_demands, pe.gpu, tgt.0, tgt.1)
                    })
                } by {
                    let pe = self.pending@[pi];
                    assert(pe == prev_pending[pi]);
                    if let (Some(d), Some(e)) = (pe.deployment, pe.epoch) {
                        if demands_has(prev_demands, pe.gpu, d, e) {
                            let di = choose|di: int|
                                0 <= di < prev_demands.len()
                                && prev_demands[di].gpu == pe.gpu
                                && prev_demands[di].deployment == d
                                && prev_demands[di].epoch == e;
                            assert(prev_pending[pi].gpu == prev_demands[di].gpu);
                        }
                    }
                    assert forall|ti: int| 0 <= ti < pe.targets@.len() implies {
                        let tgt = #[trigger] pe.targets@[ti];
                        demands_has(prev_demands, pe.gpu, tgt.0, tgt.1)
                    } by {
                        let tgt = pe.targets@[ti];
                        assert(demand_covers(prev_demands, pe.gpu, tgt.0, tgt.1, pe.bytes));
                    };
                };
                assert forall|ok: int, ti: int|
                    0 <= ok < self.overruns@.len() && 0 <= ti < self.overruns@[ok].targets@.len() implies {
                        let tgt = #[trigger] self.overruns@[ok].targets@[ti];
                        demands_has(prev_demands, self.overruns@[ok].gpu, tgt.0, tgt.1)
                    } by {
                    let src = if ok < oi { ok } else { ok + 1 };
                    assert(self.overruns@[ok] == prev_overruns[src]);
                    let tgt = prev_overruns[src].targets@[ti];
                    assert(demand_covers(
                        prev_demands,
                        prev_overruns[src].gpu,
                        tgt.0,
                        tgt.1,
                        prev_overruns[src].bytes,
                    ));
                };
                lemma_subset_preserves_no_self_demand(
                    prev_demands,
                    self.pending@,
                    self.overruns@,
                    self.demands@,
                );
            }
            if self.overrun_on(gpu) == 0 && self.has_pending_on(gpu) {
                self.outputs.push_back(ReclaimOutput::RetryPending { gpu });
            }
            return;
        }
        if !self.is_owner_live(owner) {
            return;
        }
        let (owner_dep, owner_ep) = match owner {
            WindowOwner::Proc(pid) => match self.find_live(pid) {
                Some(li) => (Some(self.live_procs[li].1), Some(self.live_procs[li].2)),
                None => (None, None),
            },
            WindowOwner::TransferServer => (None, None),
        };
        let targets = Self::dedup_targets(&raw_targets, owner_dep, owner_ep, true);
        proof {
            assert(overrun_targets_monotone(self.live_procs@, owner, targets@)) by {
                match owner {
                    WindowOwner::TransferServer => {}
                    WindowOwner::Proc(pid) => {
                        let li = choose|li: int| 0 <= li < self.live_procs@.len() && self.live_procs@[li].0 == pid;
                        assert forall|pi: int|
                            0 <= pi < self.live_procs@.len() && owner == WindowOwner::Proc(self.live_procs@[pi].0) implies
                                targets_monotone(targets@, Some(self.live_procs@[pi].1), Some(self.live_procs@[pi].2), true) by {
                            assert(self.live_procs@[pi].0 == self.live_procs@[li].0);
                            assert(pi == li);
                        };
                    }
                }
            };
        }
        let notify = Self::clone_targets(&targets);
        let prev_bytes = match self.find_overrun(owner, gpu, item) {
            Some(oi) => {
                let prev = self.overruns[oi].bytes;
                let ghost prev_ov = self.overruns@;
                self.overruns.set(
                    oi,
                    OverrunEntry {
                        owner,
                        gpu,
                        item,
                        bytes,
                        targets,
                    },
                );
                proof {
                    assert forall|a: int, b: int| 0 <= a < b < self.overruns@.len() implies
                        (self.overruns@[a].owner, self.overruns@[a].gpu, self.overruns@[a].item)
                            != (self.overruns@[b].owner, self.overruns@[b].gpu, self.overruns@[b].item) by {
                        assert((self.overruns@[a].owner, self.overruns@[a].gpu, self.overruns@[a].item)
                            == (prev_ov[a].owner, prev_ov[a].gpu, prev_ov[a].item));
                        assert((self.overruns@[b].owner, self.overruns@[b].gpu, self.overruns@[b].item)
                            == (prev_ov[b].owner, prev_ov[b].gpu, prev_ov[b].item));
                    };
                }
                prev
            }
            None => {
                self.overruns.push(OverrunEntry {
                    owner,
                    gpu,
                    item,
                    bytes,
                    targets,
                });
                0
            }
        };
        self.rebuild_demands();
        self.evict_targeted_pending();
        if bytes != prev_bytes {
            let mut ti: usize = 0;
            while ti < notify.len()
                invariant
                    0 <= ti <= notify@.len(),
                    self.wf(),
                decreases notify@.len() - ti,
            {
                let (td, te) = notify[ti];
                if let Some(di) = self.find_demand(gpu, td, te) {
                    let dem = self.demands[di];
                    if !dem.exhausted {
                        self.emit_reclaim_to_epoch(gpu, td, te, dem.bytes);
                    }
                }
                ti += 1;
            }
        }
    }

    fn do_enqueue(
        &mut self,
        id: PendingId,
        requester: WindowOwner,
        gpu: LocationId,
        deployment: Option<DeploymentId>,
        epoch: Option<EpochId>,
        bytes: u64,
        raw_targets: Vec<(DeploymentId, EpochId)>,
    )
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
    {
        if !self.is_owner_live(requester) || self.find_pending(id).is_some() {
            self.outputs.push_back(ReclaimOutput::PendingRefused {
                id,
                requester,
                gpu,
                reason: ReclaimRefusal::Invalid,
            });
            return;
        }
        // Prevent circular wait: never enqueue a caller whose `(deployment, epoch)` is already
        // targeted by an active standing reclaim demand on `gpu`.
        if let (Some(d), Some(e)) = (deployment, epoch) {
            if self.find_demand(gpu, d, e).is_some() {
                self.outputs.push_back(ReclaimOutput::PendingRefused {
                    id,
                    requester,
                    gpu,
                    reason: ReclaimRefusal::NothingToReclaim,
                });
                return;
            }
        }
        if bytes == 0 {
            if raw_targets.len() > 0 {
                self.outputs.push_back(ReclaimOutput::PendingRefused {
                    id,
                    requester,
                    gpu,
                    reason: ReclaimRefusal::Invalid,
                });
                return;
            }
            let ghost prev_pending = self.pending@;
            self.pending.push(PendingEntry {
                id,
                requester,
                gpu,
                deployment,
                epoch,
                bytes: 0,
                targets: Vec::new(),
            });
            proof {
                assert forall|i: int| 0 <= i < self.demands@.len() implies {
                    let dem = #[trigger] self.demands@[i];
                    &&& dem.bytes > 0
                    &&& demand_backed(self.pending@, self.overruns@, dem.gpu, dem.deployment, dem.epoch)
                } by {
                    let dem = self.demands@[i];
                    assert(demand_backed(prev_pending, self.overruns@, dem.gpu, dem.deployment, dem.epoch));
                    if exists|pi: int|
                        0 <= pi < prev_pending.len()
                        && prev_pending[pi].gpu == dem.gpu
                        && targets_has(prev_pending[pi].targets@, dem.deployment, dem.epoch)
                    {
                        let pi = choose|pi: int|
                            0 <= pi < prev_pending.len()
                            && prev_pending[pi].gpu == dem.gpu
                            && targets_has(prev_pending[pi].targets@, dem.deployment, dem.epoch);
                        assert(self.pending@[pi] == prev_pending[pi]);
                    }
                };
                assert forall|pi: int, ti: int|
                    0 <= pi < self.pending@.len() && 0 <= ti < self.pending@[pi].targets@.len() implies {
                        let tgt = #[trigger] self.pending@[pi].targets@[ti];
                        demand_covers(self.demands@, self.pending@[pi].gpu, tgt.0, tgt.1, self.pending@[pi].bytes)
                    } by {
                    if pi < prev_pending.len() {
                        assert(self.pending@[pi] == prev_pending[pi]);
                    } else {
                        assert(self.pending@[pi].targets@.len() == 0);
                    }
                };
                assert forall|pi: int, di: int|
                    0 <= pi < self.pending@.len() && 0 <= di < self.demands@.len() implies
                        !(self.pending@[pi].gpu == self.demands@[di].gpu
                            && self.pending@[pi].deployment == Some(self.demands@[di].deployment)
                            && self.pending@[pi].epoch == Some(self.demands@[di].epoch)) by {
                    if pi < prev_pending.len() {
                        assert(self.pending@[pi] == prev_pending[pi]);
                    } else {
                        let dem = self.demands@[di];
                        if self.pending@[pi].gpu == dem.gpu
                            && self.pending@[pi].deployment == Some(dem.deployment)
                            && self.pending@[pi].epoch == Some(dem.epoch)
                        {
                            assert(demands_has(self.demands@, gpu, dem.deployment, dem.epoch));
                        }
                    }
                };
            }
            self.outputs.push_back(ReclaimOutput::PendingQueued { id, gpu });
            return;
        }
        let targets = Self::dedup_targets(&raw_targets, deployment, epoch, false);
        if targets.len() == 0 {
            self.outputs.push_back(ReclaimOutput::PendingRefused {
                id,
                requester,
                gpu,
                reason: ReclaimRefusal::NothingToReclaim,
            });
            return;
        }
        let notify = Self::clone_targets(&targets);
        let ghost prev_pending = self.pending@;
        let ghost prev_demands = self.demands@;
        self.pending.push(PendingEntry {
            id,
            requester,
            gpu,
            deployment,
            epoch,
            bytes,
            targets,
        });
        self.rebuild_demands();
        let new_idx = self.pending.len() - 1;
        if self.all_targets_exhausted(&self.pending[new_idx]) {
            let entry = self.pending.remove(new_idx);
            self.outputs.push_back(ReclaimOutput::PendingRefused {
                id: entry.id,
                requester: entry.requester,
                gpu: entry.gpu,
                reason: ReclaimRefusal::Exhausted,
            });
            self.rebuild_demands();
            proof {
                assert(self.pending@ =~= prev_pending);
                assert forall|pi: int| 0 <= pi < self.pending@.len() implies {
                    let pe = #[trigger] self.pending@[pi];
                    &&& (match (pe.deployment, pe.epoch) {
                        (Some(d), Some(e)) => !demands_has(prev_demands, pe.gpu, d, e),
                        _ => true,
                    })
                    &&& (forall|ti: int| 0 <= ti < pe.targets@.len() ==> {
                        let tgt = #[trigger] pe.targets@[ti];
                        demands_has(prev_demands, pe.gpu, tgt.0, tgt.1)
                    })
                } by {
                    let pe = self.pending@[pi];
                    assert(pe == prev_pending[pi]);
                    if let (Some(d), Some(e)) = (pe.deployment, pe.epoch) {
                        if demands_has(prev_demands, pe.gpu, d, e) {
                            let di = choose|di: int|
                                0 <= di < prev_demands.len()
                                && prev_demands[di].gpu == pe.gpu
                                && prev_demands[di].deployment == d
                                && prev_demands[di].epoch == e;
                            assert(prev_pending[pi].gpu == prev_demands[di].gpu);
                        }
                    }
                    assert forall|ti: int| 0 <= ti < pe.targets@.len() implies {
                        let tgt = #[trigger] pe.targets@[ti];
                        demands_has(prev_demands, pe.gpu, tgt.0, tgt.1)
                    } by {
                        let tgt = pe.targets@[ti];
                        assert(demand_covers(prev_demands, pe.gpu, tgt.0, tgt.1, pe.bytes));
                    };
                };
                assert forall|oi: int, ti: int|
                    0 <= oi < self.overruns@.len() && 0 <= ti < self.overruns@[oi].targets@.len() implies {
                        let tgt = #[trigger] self.overruns@[oi].targets@[ti];
                        demands_has(prev_demands, self.overruns@[oi].gpu, tgt.0, tgt.1)
                    } by {
                    let tgt = self.overruns@[oi].targets@[ti];
                    assert(demand_covers(
                        prev_demands,
                        self.overruns@[oi].gpu,
                        tgt.0,
                        tgt.1,
                        self.overruns@[oi].bytes,
                    ));
                };
                lemma_subset_preserves_no_self_demand(
                    prev_demands,
                    self.pending@,
                    self.overruns@,
                    self.demands@,
                );
            }
            return;
        }
        self.evict_targeted_pending();
        self.outputs.push_back(ReclaimOutput::PendingQueued { id, gpu });

        // Notify live processes of every targeted epoch with the current standing demand bytes.
        let mut ti: usize = 0;
        while ti < notify.len()
            invariant
                0 <= ti <= notify@.len(),
                self.wf(),
            decreases notify@.len() - ti,
        {
            let (td, te) = notify[ti];
            if let Some(di) = self.find_demand(gpu, td, te) {
                let dem = self.demands[di];
                if !dem.exhausted {
                    self.emit_reclaim_to_epoch(gpu, td, te, dem.bytes);
                }
            }
            ti += 1;
        }
    }

    fn do_promote(
        &mut self,
        id: PendingId,
        bytes: u64,
        raw_targets: Vec<(DeploymentId, EpochId)>,
    )
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
    {
        let Some(idx) = self.find_pending(id) else {
            return;
        };
        if bytes == 0 || self.pending[idx].bytes != 0 {
            return;
        }
        let gpu = self.pending[idx].gpu;
        let requester = self.pending[idx].requester;
        let deployment = self.pending[idx].deployment;
        let epoch = self.pending[idx].epoch;

        // Only promote when `id` is the FIFO head on `gpu`.
        let mut head_check: usize = 0;
        while head_check < idx
            invariant
                0 <= head_check <= idx < self.pending@.len(),
                self.wf(),
            decreases idx - head_check,
        {
            if self.pending[head_check].gpu == gpu {
                return;
            }
            head_check += 1;
        }

        let ghost prev_pending = self.pending@;
        let ghost prev_demands = self.demands@;
        let targets = Self::dedup_targets(&raw_targets, deployment, epoch, false);
        if targets.len() == 0 {
            let entry = self.pending.remove(idx);
            self.outputs.push_back(ReclaimOutput::PendingRefused {
                id: entry.id,
                requester: entry.requester,
                gpu: entry.gpu,
                reason: ReclaimRefusal::NothingToReclaim,
            });
            self.rebuild_demands();
            proof {
                assert forall|pi: int| 0 <= pi < self.pending@.len() implies {
                    let pe = #[trigger] self.pending@[pi];
                    &&& (match (pe.deployment, pe.epoch) {
                        (Some(d), Some(e)) => !demands_has(prev_demands, pe.gpu, d, e),
                        _ => true,
                    })
                    &&& (forall|ti: int| 0 <= ti < pe.targets@.len() ==> {
                        let tgt = #[trigger] pe.targets@[ti];
                        demands_has(prev_demands, pe.gpu, tgt.0, tgt.1)
                    })
                } by {
                    let src = if pi < idx { pi } else { pi + 1 };
                    let pe = self.pending@[pi];
                    assert(pe == prev_pending[src]);
                    if let (Some(d), Some(e)) = (pe.deployment, pe.epoch) {
                        if demands_has(prev_demands, pe.gpu, d, e) {
                            let di = choose|di: int|
                                0 <= di < prev_demands.len()
                                && prev_demands[di].gpu == pe.gpu
                                && prev_demands[di].deployment == d
                                && prev_demands[di].epoch == e;
                            assert(prev_pending[src].gpu == prev_demands[di].gpu);
                        }
                    }
                    assert forall|ti: int| 0 <= ti < pe.targets@.len() implies {
                        let tgt = #[trigger] pe.targets@[ti];
                        demands_has(prev_demands, pe.gpu, tgt.0, tgt.1)
                    } by {
                        let tgt = pe.targets@[ti];
                        assert(demand_covers(prev_demands, pe.gpu, tgt.0, tgt.1, pe.bytes));
                    };
                };
                assert forall|oi: int, ti: int|
                    0 <= oi < self.overruns@.len() && 0 <= ti < self.overruns@[oi].targets@.len() implies {
                        let tgt = #[trigger] self.overruns@[oi].targets@[ti];
                        demands_has(prev_demands, self.overruns@[oi].gpu, tgt.0, tgt.1)
                    } by {
                    let tgt = self.overruns@[oi].targets@[ti];
                    assert(demand_covers(
                        prev_demands,
                        self.overruns@[oi].gpu,
                        tgt.0,
                        tgt.1,
                        self.overruns@[oi].bytes,
                    ));
                };
                lemma_subset_preserves_no_self_demand(
                    prev_demands,
                    self.pending@,
                    self.overruns@,
                    self.demands@,
                );
            }
            if self.has_pending_on(gpu) {
                self.outputs.push_back(ReclaimOutput::RetryPending { gpu });
            }
            return;
        }

        let notify = Self::clone_targets(&targets);
        self.pending.set(
            idx,
            PendingEntry {
                id,
                requester,
                gpu,
                deployment,
                epoch,
                bytes,
                targets,
            },
        );
        proof {
            assert forall|i: int, j: int| 0 <= i < j < self.pending@.len()
                implies self.pending@[i].id != self.pending@[j].id by {
                assert(self.pending@[i].id == prev_pending[i].id);
                assert(self.pending@[j].id == prev_pending[j].id);
            };
            assert forall|i: int| 0 <= i < self.pending@.len() implies {
                let entry = #[trigger] self.pending@[i];
                &&& (entry.targets@.len() > 0 ==> entry.bytes > 0)
                &&& owner_live(self.live_procs@, entry.requester)
                &&& targets_unique(entry.targets@)
                &&& targets_monotone(entry.targets@, entry.deployment, entry.epoch, false)
            } by {
                if i != idx as int {
                    assert(self.pending@[i] == prev_pending[i]);
                } else {
                    assert(self.pending@[i].requester == prev_pending[idx as int].requester);
                }
            };
        }
        self.rebuild_demands();
        if self.all_targets_exhausted(&self.pending[idx]) {
            let entry = self.pending.remove(idx);
            self.outputs.push_back(ReclaimOutput::PendingRefused {
                id: entry.id,
                requester: entry.requester,
                gpu: entry.gpu,
                reason: ReclaimRefusal::Exhausted,
            });
            self.rebuild_demands();
            proof {
                assert forall|pi: int| 0 <= pi < self.pending@.len() implies {
                    let pe = #[trigger] self.pending@[pi];
                    &&& (match (pe.deployment, pe.epoch) {
                        (Some(d), Some(e)) => !demands_has(prev_demands, pe.gpu, d, e),
                        _ => true,
                    })
                    &&& (forall|ti: int| 0 <= ti < pe.targets@.len() ==> {
                        let tgt = #[trigger] pe.targets@[ti];
                        demands_has(prev_demands, pe.gpu, tgt.0, tgt.1)
                    })
                } by {
                    let src = if pi < idx { pi } else { pi + 1 };
                    let pe = self.pending@[pi];
                    assert(pe == prev_pending[src]);
                    if let (Some(d), Some(e)) = (pe.deployment, pe.epoch) {
                        if demands_has(prev_demands, pe.gpu, d, e) {
                            let di = choose|di: int|
                                0 <= di < prev_demands.len()
                                && prev_demands[di].gpu == pe.gpu
                                && prev_demands[di].deployment == d
                                && prev_demands[di].epoch == e;
                            assert(prev_pending[src].gpu == prev_demands[di].gpu);
                        }
                    }
                    assert forall|ti: int| 0 <= ti < pe.targets@.len() implies {
                        let tgt = #[trigger] pe.targets@[ti];
                        demands_has(prev_demands, pe.gpu, tgt.0, tgt.1)
                    } by {
                        let tgt = pe.targets@[ti];
                        assert(demand_covers(prev_demands, pe.gpu, tgt.0, tgt.1, pe.bytes));
                    };
                };
                assert forall|oi: int, ti: int|
                    0 <= oi < self.overruns@.len() && 0 <= ti < self.overruns@[oi].targets@.len() implies {
                        let tgt = #[trigger] self.overruns@[oi].targets@[ti];
                        demands_has(prev_demands, self.overruns@[oi].gpu, tgt.0, tgt.1)
                    } by {
                    let tgt = self.overruns@[oi].targets@[ti];
                    assert(demand_covers(
                        prev_demands,
                        self.overruns@[oi].gpu,
                        tgt.0,
                        tgt.1,
                        self.overruns@[oi].bytes,
                    ));
                };
                lemma_subset_preserves_no_self_demand(
                    prev_demands,
                    self.pending@,
                    self.overruns@,
                    self.demands@,
                );
            }
            if self.has_pending_on(gpu) {
                self.outputs.push_back(ReclaimOutput::RetryPending { gpu });
            }
            return;
        }
        self.evict_targeted_pending();

        let mut ti: usize = 0;
        while ti < notify.len()
            invariant
                0 <= ti <= notify@.len(),
                self.wf(),
            decreases notify@.len() - ti,
        {
            let (td, te) = notify[ti];
            if let Some(di) = self.find_demand(gpu, td, te) {
                let dem = self.demands[di];
                if !dem.exhausted {
                    self.emit_reclaim_to_epoch(gpu, td, te, dem.bytes);
                }
            }
            ti += 1;
        }
    }

    /// Whether every target of `entry` is either absent or marked `exhausted` in `self.demands`.
    fn all_targets_exhausted(&self, entry: &PendingEntry) -> bool {
        let mut ti: usize = 0;
        while ti < entry.targets.len()
            invariant
                0 <= ti <= entry.targets@.len(),
            decreases entry.targets@.len() - ti,
        {
            let (td, te) = entry.targets[ti];
            if let Some(di) = self.find_demand(entry.gpu, td, te) {
                if !self.demands[di].exhausted {
                    return false;
                }
            }
            ti += 1;
        }
        true
    }

    fn mark_demand_exhausted(&mut self, gpu: LocationId, d: DeploymentId, e: EpochId)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
    {
        if let Some(di) = self.find_demand(gpu, d, e) {
            let ghost prev_demands = self.demands@;
            let old_dem = self.demands[di];
            self.demands.set(di, ReclaimDemand { exhausted: true, ..old_dem });
            proof {
                lemma_mark_exhausted_preserves_demands(
                    self.pending@,
                    self.overruns@,
                    prev_demands,
                    self.demands@,
                    di as int,
                );
            }
        }
    }

    /// Removes `self.pending[idx]`, rebuilds demands, and preserves `self.wf()`.
    fn remove_pending_and_rebuild(&mut self, idx: usize) -> (entry: PendingEntry)
        requires
            old(self).wf(),
            idx < old(self).pending@.len(),
        ensures
            final(self).wf(),
            entry == old(self).pending@[idx as int],
    {
        let ghost prev_pending = self.pending@;
        let ghost prev_demands = self.demands@;
        let entry = self.pending.remove(idx);
        self.rebuild_demands();
        proof {
            assert forall|pi: int| 0 <= pi < self.pending@.len() implies {
                let pe = #[trigger] self.pending@[pi];
                &&& (match (pe.deployment, pe.epoch) {
                    (Some(d), Some(e)) => !demands_has(prev_demands, pe.gpu, d, e),
                    _ => true,
                })
                &&& (forall|ti: int| 0 <= ti < pe.targets@.len() ==> {
                    let tgt = #[trigger] pe.targets@[ti];
                    demands_has(prev_demands, pe.gpu, tgt.0, tgt.1)
                })
            } by {
                let src = if pi < idx { pi } else { pi + 1 };
                let pe = self.pending@[pi];
                assert(pe == prev_pending[src]);
                if let (Some(d), Some(e)) = (pe.deployment, pe.epoch) {
                    if demands_has(prev_demands, pe.gpu, d, e) {
                        let di = choose|di: int|
                            0 <= di < prev_demands.len()
                            && prev_demands[di].gpu == pe.gpu
                            && prev_demands[di].deployment == d
                            && prev_demands[di].epoch == e;
                        assert(prev_pending[src].gpu == prev_demands[di].gpu);
                    }
                }
                assert forall|ti: int| 0 <= ti < pe.targets@.len() implies {
                    let tgt = #[trigger] pe.targets@[ti];
                    demands_has(prev_demands, pe.gpu, tgt.0, tgt.1)
                } by {
                    let tgt = pe.targets@[ti];
                    assert(demand_covers(prev_demands, pe.gpu, tgt.0, tgt.1, pe.bytes));
                };
            };
            assert forall|oi: int, ti: int|
                0 <= oi < self.overruns@.len() && 0 <= ti < self.overruns@[oi].targets@.len() implies {
                    let tgt = #[trigger] self.overruns@[oi].targets@[ti];
                    demands_has(prev_demands, self.overruns@[oi].gpu, tgt.0, tgt.1)
                } by {
                let tgt = self.overruns@[oi].targets@[ti];
                assert(demand_covers(
                    prev_demands,
                    self.overruns@[oi].gpu,
                    tgt.0,
                    tgt.1,
                    self.overruns@[oi].bytes,
                ));
            };
            lemma_subset_preserves_no_self_demand(
                prev_demands,
                self.pending@,
                self.overruns@,
                self.demands@,
            );
        }
        entry
    }

    spec fn targets_prefix_has(
        src: Seq<(DeploymentId, EpochId)>,
        upto: int,
        pair: (DeploymentId, EpochId),
    ) -> bool {
        exists|s: int| 0 <= s < upto && src[s] == pair
    }

    fn filter_target_from_vec(
        src: &Vec<(DeploymentId, EpochId)>,
        strip: bool,
        deployment: DeploymentId,
        epoch: EpochId,
    ) -> (res: Vec<(DeploymentId, EpochId)>)
        requires
            targets_unique(src@),
        ensures
            targets_unique(res@),
            forall|u: int|
                0 <= u < res@.len() ==> Self::targets_prefix_has(src@, src@.len() as int, #[trigger] res@[u]),
    {
        let mut filtered: Vec<(DeploymentId, EpochId)> = Vec::new();
        let mut ti: usize = 0;
        while ti < src.len()
            invariant
                0 <= ti <= src@.len(),
                targets_unique(src@),
                targets_unique(filtered@),
                forall|u: int|
                    0 <= u < filtered@.len() ==> Self::targets_prefix_has(src@, ti as int, #[trigger] filtered@[u]),
            decreases src@.len() - ti,
        {
            let pair = src[ti];
            if !(strip && pair.0 == deployment && pair.1 == epoch) {
                let ghost prev_f = filtered@;
                proof {
                    assert forall|u: int| 0 <= u < filtered@.len() implies filtered@[u] != pair by {
                        assert(Self::targets_prefix_has(src@, ti as int, filtered@[u]));
                        let s = choose|s: int| 0 <= s < ti && src@[s] == filtered@[u];
                        assert(src@[s] != src@[ti as int]);
                    };
                }
                filtered.push(pair);
                proof {
                    assert forall|u: int|
                        0 <= u < filtered@.len() implies Self::targets_prefix_has(src@, (ti + 1) as int, #[trigger] filtered@[u]) by {
                        if u < prev_f.len() {
                            assert(Self::targets_prefix_has(src@, ti as int, prev_f[u]));
                            let s = choose|s: int| 0 <= s < ti && src@[s] == prev_f[u];
                            assert(0 <= s < ti + 1 && src@[s] == filtered@[u]);
                        } else {
                            assert(0 <= (ti as int) < ti + 1 && src@[ti as int] == filtered@[u]);
                        }
                    };
                }
            } else {
                proof {
                    assert forall|u: int|
                        0 <= u < filtered@.len() implies Self::targets_prefix_has(src@, (ti + 1) as int, #[trigger] filtered@[u]) by {
                        assert(Self::targets_prefix_has(src@, ti as int, filtered@[u]));
                        let s = choose|s: int| 0 <= s < ti && src@[s] == filtered@[u];
                        assert(0 <= s < ti + 1 && src@[s] == filtered@[u]);
                    };
                }
            }
            ti += 1;
        }
        filtered
    }

    fn do_reclaimed(&mut self, proc_id: ProcId, gpu: LocationId, exhausted: bool)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
    {
        let Some(li) = self.find_live(proc_id) else {
            return;
        };
        let (_, d, e) = self.live_procs[li];
        if !exhausted {
            self.outputs.push_back(ReclaimOutput::RetryPending { gpu });
            if self.overrun_on(gpu) > 0 {
                if let Some(di) = self.find_demand(gpu, d, e) {
                    let dem = self.demands[di];
                    if !dem.exhausted {
                        self.emit_reclaim_to_epoch(gpu, d, e, dem.bytes);
                    }
                }
            }
            return;
        }
        self.mark_demand_exhausted(gpu, d, e);
        // Refuse any reclaiming pending entry on `gpu` whose every target is now exhausted
        // (FIFO-only waiters with `bytes == 0` are waiting on the window/queue, not on reclaim).
        let ghost prev_demands = self.demands@;
        let mut kept: Vec<PendingEntry> = Vec::new();
        let mut refused_any = false;
        let mut kept_on_gpu = false;
        let mut pi: usize = 0;
        while pi < self.pending.len()
            invariant
                0 <= pi <= self.pending@.len(),
                self.wf(),
                self.demands@ == prev_demands,
                forall|a: int, b: int| 0 <= a < b < kept@.len() ==> kept@[a].id != kept@[b].id,
                forall|a: int| 0 <= a < kept@.len() ==> {
                    let pe = #[trigger] kept@[a];
                    &&& (pe.targets@.len() > 0 ==> pe.bytes > 0)
                    &&& owner_live(self.live_procs@, pe.requester)
                    &&& targets_unique(pe.targets@)
                    &&& targets_monotone(pe.targets@, pe.deployment, pe.epoch, false)
                    &&& (match (pe.deployment, pe.epoch) {
                        (Some(pd), Some(pe_ep)) => !demands_has(prev_demands, pe.gpu, pd, pe_ep),
                        _ => true,
                    })
                    &&& (forall|ti: int| 0 <= ti < pe.targets@.len() ==> {
                        let tgt = #[trigger] pe.targets@[ti];
                        demands_has(prev_demands, pe.gpu, tgt.0, tgt.1)
                    })
                    &&& exists|s: int| 0 <= s < pi && self.pending@[s].id == pe.id
                },
            decreases self.pending@.len() - pi,
        {
            let entry = &self.pending[pi];
            if entry.gpu == gpu && entry.bytes > 0 && self.all_targets_exhausted(entry) {
                refused_any = true;
                self.outputs.push_back(ReclaimOutput::PendingRefused {
                    id: entry.id,
                    requester: entry.requester,
                    gpu,
                    reason: ReclaimRefusal::Exhausted,
                });
                proof {
                    assert forall|a: int| 0 <= a < kept@.len() implies {
                        let pe = #[trigger] kept@[a];
                        exists|s: int| 0 <= s < pi + 1 && self.pending@[s].id == pe.id
                    } by {
                        let s = choose|s: int| 0 <= s < pi && self.pending@[s].id == kept@[a].id;
                        assert(0 <= s < pi + 1 && self.pending@[s].id == kept@[a].id);
                    };
                }
            } else {
                if entry.gpu == gpu {
                    kept_on_gpu = true;
                }
                let ghost prev_kept = kept@;
                proof {
                    let src_e = self.pending@[pi as int];
                    assert(src_e.targets@.len() > 0 ==> src_e.bytes > 0);
                    assert(owner_live(self.live_procs@, src_e.requester));
                    assert(targets_unique(src_e.targets@));
                    assert(targets_monotone(src_e.targets@, src_e.deployment, src_e.epoch, false));
                }
                kept.push(PendingEntry {
                    id: entry.id,
                    requester: entry.requester,
                    gpu: entry.gpu,
                    deployment: entry.deployment,
                    epoch: entry.epoch,
                    bytes: entry.bytes,
                    targets: Self::clone_targets(&entry.targets),
                });
                proof {
                    let src_e = self.pending@[pi as int];
                    assert forall|a: int| 0 <= a < kept@.len() implies {
                        let pe = #[trigger] kept@[a];
                        &&& (pe.targets@.len() > 0 ==> pe.bytes > 0)
                        &&& owner_live(self.live_procs@, pe.requester)
                        &&& targets_unique(pe.targets@)
                        &&& targets_monotone(pe.targets@, pe.deployment, pe.epoch, false)
                        &&& (match (pe.deployment, pe.epoch) {
                            (Some(pd), Some(pe_ep)) => !demands_has(prev_demands, pe.gpu, pd, pe_ep),
                            _ => true,
                        })
                        &&& (forall|ti: int| 0 <= ti < pe.targets@.len() ==> {
                            let tgt = #[trigger] pe.targets@[ti];
                            demands_has(prev_demands, pe.gpu, tgt.0, tgt.1)
                        })
                        &&& exists|s: int| 0 <= s < pi + 1 && self.pending@[s].id == pe.id
                    } by {
                        if a < prev_kept.len() {
                            let s = choose|s: int| 0 <= s < pi && self.pending@[s].id == prev_kept[a].id;
                            assert(self.pending@[s].id == kept@[a].id);
                        } else {
                            assert(kept@[a].targets@ =~= src_e.targets@);
                            assert(targets_unique(kept@[a].targets@));
                            assert(targets_monotone(
                                kept@[a].targets@,
                                kept@[a].deployment,
                                kept@[a].epoch,
                                false,
                            ));
                            if let (Some(pd), Some(pe_ep)) = (src_e.deployment, src_e.epoch) {
                                if demands_has(prev_demands, src_e.gpu, pd, pe_ep) {
                                    let di = choose|di: int|
                                        0 <= di < prev_demands.len()
                                        && prev_demands[di].gpu == src_e.gpu
                                        && prev_demands[di].deployment == pd
                                        && prev_demands[di].epoch == pe_ep;
                                    assert(self.demands@[di] == prev_demands[di]);
                                }
                            }
                            assert forall|ti: int| 0 <= ti < kept@[a].targets@.len() implies {
                                let tgt = #[trigger] kept@[a].targets@[ti];
                                demands_has(prev_demands, kept@[a].gpu, tgt.0, tgt.1)
                            } by {
                                let tgt = src_e.targets@[ti];
                                assert(demand_covers(prev_demands, src_e.gpu, tgt.0, tgt.1, src_e.bytes));
                            };
                            assert(self.pending@[pi as int].id == kept@[a].id);
                        }
                    };
                }
            }
            pi += 1;
        }
        self.pending = kept;
        self.rebuild_demands();
        proof {
            assert forall|oi: int, ti: int|
                0 <= oi < self.overruns@.len() && 0 <= ti < self.overruns@[oi].targets@.len() implies {
                    let tgt = #[trigger] self.overruns@[oi].targets@[ti];
                    demands_has(prev_demands, self.overruns@[oi].gpu, tgt.0, tgt.1)
                } by {
                let tgt = self.overruns@[oi].targets@[ti];
                assert(demand_covers(
                    prev_demands,
                    self.overruns@[oi].gpu,
                    tgt.0,
                    tgt.1,
                    self.overruns@[oi].bytes,
                ));
            };
            lemma_subset_preserves_no_self_demand(
                prev_demands,
                self.pending@,
                self.overruns@,
                self.demands@,
            );
        }
        if refused_any && kept_on_gpu {
            self.outputs.push_back(ReclaimOutput::RetryPending { gpu });
        }
    }

    fn do_target_released(&mut self, gpu: LocationId, deployment: DeploymentId, epoch: EpochId)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
    {
        let ghost prev_demands = self.demands@;
        let mut next_pending: Vec<PendingEntry> = Vec::new();
        let mut any_on_gpu = false;
        let mut pi: usize = 0;
        while pi < self.pending.len()
            invariant
                0 <= pi <= self.pending@.len(),
                self.wf(),
                self.demands@ == prev_demands,
                forall|a: int, b: int|
                    0 <= a < b < next_pending@.len() ==> next_pending@[a].id != next_pending@[b].id,
                forall|a: int| 0 <= a < next_pending@.len() ==> {
                    let pe = #[trigger] next_pending@[a];
                    &&& (pe.targets@.len() > 0 ==> pe.bytes > 0)
                    &&& owner_live(self.live_procs@, pe.requester)
                    &&& targets_unique(pe.targets@)
                    &&& targets_monotone(pe.targets@, pe.deployment, pe.epoch, false)
                    &&& (match (pe.deployment, pe.epoch) {
                        (Some(pd), Some(pe_ep)) => !demands_has(prev_demands, pe.gpu, pd, pe_ep),
                        _ => true,
                    })
                    &&& (forall|ti: int| 0 <= ti < pe.targets@.len() ==> {
                        let tgt = #[trigger] pe.targets@[ti];
                        demands_has(prev_demands, pe.gpu, tgt.0, tgt.1)
                    })
                    &&& exists|s: int| 0 <= s < pi && self.pending@[s].id == pe.id
                },
            decreases self.pending@.len() - pi,
        {
            let entry_gpu = self.pending[pi].gpu;
            if entry_gpu == gpu {
                any_on_gpu = true;
            }
            let filtered = Self::filter_target_from_vec(
                &self.pending[pi].targets,
                entry_gpu == gpu,
                deployment,
                epoch,
            );
            let entry = &self.pending[pi];
            let ghost prev_np = next_pending@;
            next_pending.push(PendingEntry {
                id: entry.id,
                requester: entry.requester,
                gpu: entry.gpu,
                deployment: entry.deployment,
                epoch: entry.epoch,
                bytes: entry.bytes,
                targets: filtered,
            });
            proof {
                let src_e = self.pending@[pi as int];
                assert forall|a: int| 0 <= a < next_pending@.len() implies {
                    let pe = #[trigger] next_pending@[a];
                    &&& (pe.targets@.len() > 0 ==> pe.bytes > 0)
                    &&& owner_live(self.live_procs@, pe.requester)
                    &&& targets_unique(pe.targets@)
                    &&& targets_monotone(pe.targets@, pe.deployment, pe.epoch, false)
                    &&& (match (pe.deployment, pe.epoch) {
                        (Some(pd), Some(pe_ep)) => !demands_has(prev_demands, pe.gpu, pd, pe_ep),
                        _ => true,
                    })
                    &&& (forall|ti: int| 0 <= ti < pe.targets@.len() ==> {
                        let tgt = #[trigger] pe.targets@[ti];
                        demands_has(prev_demands, pe.gpu, tgt.0, tgt.1)
                    })
                    &&& exists|s: int| 0 <= s < pi + 1 && self.pending@[s].id == pe.id
                } by {
                    if a < prev_np.len() {
                        let s = choose|s: int| 0 <= s < pi && self.pending@[s].id == prev_np[a].id;
                        assert(self.pending@[s].id == next_pending@[a].id);
                    } else {
                        if next_pending@[a].targets@.len() > 0 {
                            let f0 = next_pending@[a].targets@[0];
                            assert(Self::targets_prefix_has(src_e.targets@, src_e.targets@.len() as int, f0));
                            let s = choose|s: int| 0 <= s < src_e.targets@.len() && src_e.targets@[s] == f0;
                            assert(0 <= s < src_e.targets@.len());
                            assert(src_e.bytes > 0);
                        }
                        if let (Some(pd), Some(pe_ep)) = (src_e.deployment, src_e.epoch) {
                            if demands_has(prev_demands, src_e.gpu, pd, pe_ep) {
                                let di = choose|di: int|
                                    0 <= di < prev_demands.len()
                                    && prev_demands[di].gpu == src_e.gpu
                                    && prev_demands[di].deployment == pd
                                    && prev_demands[di].epoch == pe_ep;
                                assert(self.demands@[di] == prev_demands[di]);
                            }
                        }
                        assert forall|ti: int| 0 <= ti < next_pending@[a].targets@.len() implies {
                            let tgt = #[trigger] next_pending@[a].targets@[ti];
                            &&& demands_has(prev_demands, next_pending@[a].gpu, tgt.0, tgt.1)
                            &&& target_monotone(next_pending@[a].deployment, next_pending@[a].epoch, false, tgt)
                        } by {
                            let f = next_pending@[a].targets@[ti];
                            assert(Self::targets_prefix_has(src_e.targets@, src_e.targets@.len() as int, f));
                            let s = choose|s: int| 0 <= s < src_e.targets@.len() && src_e.targets@[s] == f;
                            let tgt = src_e.targets@[s];
                            assert(demand_covers(prev_demands, src_e.gpu, tgt.0, tgt.1, src_e.bytes));
                            assert(target_monotone(src_e.deployment, src_e.epoch, false, tgt));
                        };
                        assert(self.pending@[pi as int].id == next_pending@[a].id);
                    }
                };
            }
            pi += 1;
        }
        self.pending = next_pending;

        // Also strip `(deployment, epoch)` from any overrun targets on `gpu`.
        let mut next_overruns: Vec<OverrunEntry> = Vec::new();
        let mut oi: usize = 0;
        while oi < self.overruns.len()
            invariant
                0 <= oi <= self.overruns@.len(),
                spec_wf_overruns(self.live_procs@, self.overruns@),
                forall|ok: int, ti: int|
                    0 <= ok < self.overruns@.len() && 0 <= ti < self.overruns@[ok].targets@.len() ==> {
                        let tgt = #[trigger] self.overruns@[ok].targets@[ti];
                        demands_has(prev_demands, self.overruns@[ok].gpu, tgt.0, tgt.1)
                    },
                forall|a: int, b: int|
                    0 <= a < b < next_overruns@.len() ==>
                        (next_overruns@[a].owner, next_overruns@[a].gpu, next_overruns@[a].item)
                            != (next_overruns@[b].owner, next_overruns@[b].gpu, next_overruns@[b].item),
                forall|a: int| 0 <= a < next_overruns@.len() ==> {
                    let ov = #[trigger] next_overruns@[a];
                    &&& ov.bytes > 0
                    &&& owner_live(self.live_procs@, ov.owner)
                    &&& targets_unique(ov.targets@)
                    &&& overrun_targets_monotone(self.live_procs@, ov.owner, ov.targets@)
                    &&& (forall|ti: int| 0 <= ti < ov.targets@.len() ==> {
                        let tgt = #[trigger] ov.targets@[ti];
                        demands_has(prev_demands, ov.gpu, tgt.0, tgt.1)
                    })
                    &&& exists|s: int|
                        0 <= s < oi
                        && (self.overruns@[s].owner, self.overruns@[s].gpu, self.overruns@[s].item)
                            == (ov.owner, ov.gpu, ov.item)
                },
            decreases self.overruns@.len() - oi,
        {
            let ov_gpu = self.overruns[oi].gpu;
            let filtered = Self::filter_target_from_vec(
                &self.overruns[oi].targets,
                ov_gpu == gpu,
                deployment,
                epoch,
            );
            let ov = &self.overruns[oi];
            let ghost prev_no = next_overruns@;
            next_overruns.push(OverrunEntry {
                owner: ov.owner,
                gpu: ov.gpu,
                item: ov.item,
                bytes: ov.bytes,
                targets: filtered,
            });
            proof {
                let src_ov = self.overruns@[oi as int];
                assert forall|a: int| 0 <= a < next_overruns@.len() implies {
                    let kv = #[trigger] next_overruns@[a];
                    &&& kv.bytes > 0
                    &&& owner_live(self.live_procs@, kv.owner)
                    &&& targets_unique(kv.targets@)
                    &&& overrun_targets_monotone(self.live_procs@, kv.owner, kv.targets@)
                    &&& (forall|ti: int| 0 <= ti < kv.targets@.len() ==> {
                        let tgt = #[trigger] kv.targets@[ti];
                        demands_has(prev_demands, kv.gpu, tgt.0, tgt.1)
                    })
                    &&& exists|s: int|
                        0 <= s < oi + 1
                        && (self.overruns@[s].owner, self.overruns@[s].gpu, self.overruns@[s].item)
                            == (kv.owner, kv.gpu, kv.item)
                } by {
                    if a < prev_no.len() {
                        let s = choose|s: int|
                            0 <= s < oi
                            && (self.overruns@[s].owner, self.overruns@[s].gpu, self.overruns@[s].item)
                                == (prev_no[a].owner, prev_no[a].gpu, prev_no[a].item);
                        assert(self.overruns@[s].owner == next_overruns@[a].owner);
                    } else {
                        assert forall|ti: int| 0 <= ti < next_overruns@[a].targets@.len() implies {
                            let tgt = #[trigger] next_overruns@[a].targets@[ti];
                            demands_has(prev_demands, next_overruns@[a].gpu, tgt.0, tgt.1)
                        } by {
                            let f = next_overruns@[a].targets@[ti];
                            assert(Self::targets_prefix_has(src_ov.targets@, src_ov.targets@.len() as int, f));
                            let s = choose|s: int| 0 <= s < src_ov.targets@.len() && src_ov.targets@[s] == f;
                            let tgt = src_ov.targets@[s];
                            assert(demands_has(prev_demands, src_ov.gpu, tgt.0, tgt.1));
                        };
                        assert(overrun_targets_monotone(self.live_procs@, next_overruns@[a].owner, next_overruns@[a].targets@)) by {
                            assert forall|lpi: int|
                                0 <= lpi < self.live_procs@.len()
                                && next_overruns@[a].owner == WindowOwner::Proc(self.live_procs@[lpi].0) implies
                                    targets_monotone(
                                        next_overruns@[a].targets@,
                                        Some(self.live_procs@[lpi].1),
                                        Some(self.live_procs@[lpi].2),
                                        true,
                                    ) by {
                                assert(targets_monotone(
                                    src_ov.targets@,
                                    Some(self.live_procs@[lpi].1),
                                    Some(self.live_procs@[lpi].2),
                                    true,
                                ));
                                assert forall|ti: int| 0 <= ti < next_overruns@[a].targets@.len() implies
                                    target_monotone(
                                        Some(self.live_procs@[lpi].1),
                                        Some(self.live_procs@[lpi].2),
                                        true,
                                        #[trigger] next_overruns@[a].targets@[ti],
                                    ) by {
                                    let f = next_overruns@[a].targets@[ti];
                                    assert(Self::targets_prefix_has(src_ov.targets@, src_ov.targets@.len() as int, f));
                                    let s = choose|s: int| 0 <= s < src_ov.targets@.len() && src_ov.targets@[s] == f;
                                    assert(target_monotone(
                                        Some(self.live_procs@[lpi].1),
                                        Some(self.live_procs@[lpi].2),
                                        true,
                                        src_ov.targets@[s],
                                    ));
                                };
                            };
                        };
                        assert(self.overruns@[oi as int].owner == next_overruns@[a].owner);
                    }
                };
            }
            oi += 1;
        }
        self.overruns = next_overruns;
        self.rebuild_demands();
        proof {
            lemma_subset_preserves_no_self_demand(
                prev_demands,
                self.pending@,
                self.overruns@,
                self.demands@,
            );
        }
        if any_on_gpu {
            self.outputs.push_back(ReclaimOutput::RetryPending { gpu });
        }
    }

    fn do_resolve(&mut self, id: PendingId, granted: bool)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
    {
        let Some(idx) = self.find_pending(id) else {
            return;
        };
        if granted {
            let entry_id = self.pending[idx].id;
            let entry_requester = self.pending[idx].requester;
            let entry_gpu = self.pending[idx].gpu;
            self.outputs.push_back(ReclaimOutput::PendingGranted {
                id: entry_id,
                requester: entry_requester,
                gpu: entry_gpu,
            });
            let _ = self.remove_pending_and_rebuild(idx);
        } else if self.pending[idx].bytes > 0 && self.all_targets_exhausted(&self.pending[idx]) {
            let entry_id = self.pending[idx].id;
            let entry_requester = self.pending[idx].requester;
            let gpu = self.pending[idx].gpu;
            self.outputs.push_back(ReclaimOutput::PendingRefused {
                id: entry_id,
                requester: entry_requester,
                gpu,
                reason: ReclaimRefusal::Exhausted,
            });
            let _ = self.remove_pending_and_rebuild(idx);
            if self.has_pending_on(gpu) {
                self.outputs.push_back(ReclaimOutput::RetryPending { gpu });
            }
        }
    }

    fn do_expire(&mut self, deployment: DeploymentId, epoch: EpochId)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
    {
        let ghost prev_demands = self.demands@;
        let mut kept: Vec<PendingEntry> = Vec::new();
        let mut touched_gpus: Vec<LocationId> = Vec::new();
        let mut pi: usize = 0;
        while pi < self.pending.len()
            invariant
                0 <= pi <= self.pending@.len(),
                self.wf(),
                self.demands@ == prev_demands,
                forall|a: int, b: int| 0 <= a < b < kept@.len() ==> kept@[a].id != kept@[b].id,
                forall|a: int| 0 <= a < kept@.len() ==> {
                    let pe = #[trigger] kept@[a];
                    &&& (pe.targets@.len() > 0 ==> pe.bytes > 0)
                    &&& owner_live(self.live_procs@, pe.requester)
                    &&& targets_unique(pe.targets@)
                    &&& targets_monotone(pe.targets@, pe.deployment, pe.epoch, false)
                    &&& (match (pe.deployment, pe.epoch) {
                        (Some(pd), Some(pe_ep)) => !demands_has(prev_demands, pe.gpu, pd, pe_ep),
                        _ => true,
                    })
                    &&& (forall|ti: int| 0 <= ti < pe.targets@.len() ==> {
                        let tgt = #[trigger] pe.targets@[ti];
                        demands_has(prev_demands, pe.gpu, tgt.0, tgt.1)
                    })
                    &&& exists|s: int| 0 <= s < pi && self.pending@[s].id == pe.id
                },
            decreases self.pending@.len() - pi,
        {
            let entry = &self.pending[pi];
            if entry.deployment == Some(deployment) && entry.epoch == Some(epoch) {
                Self::push_unique_gpu(&mut touched_gpus, entry.gpu);
                self.outputs.push_back(ReclaimOutput::PendingRefused {
                    id: entry.id,
                    requester: entry.requester,
                    gpu: entry.gpu,
                    reason: ReclaimRefusal::Deadline,
                });
                proof {
                    assert forall|a: int| 0 <= a < kept@.len() implies {
                        let pe = #[trigger] kept@[a];
                        exists|s: int| 0 <= s < pi + 1 && self.pending@[s].id == pe.id
                    } by {
                        let s = choose|s: int| 0 <= s < pi && self.pending@[s].id == kept@[a].id;
                        assert(0 <= s < pi + 1 && self.pending@[s].id == kept@[a].id);
                    };
                }
            } else {
                let ghost prev_kept = kept@;
                proof {
                    let src_e = self.pending@[pi as int];
                    assert(src_e.targets@.len() > 0 ==> src_e.bytes > 0);
                    assert(owner_live(self.live_procs@, src_e.requester));
                    assert(targets_unique(src_e.targets@));
                    assert(targets_monotone(src_e.targets@, src_e.deployment, src_e.epoch, false));
                }
                kept.push(PendingEntry {
                    id: entry.id,
                    requester: entry.requester,
                    gpu: entry.gpu,
                    deployment: entry.deployment,
                    epoch: entry.epoch,
                    bytes: entry.bytes,
                    targets: Self::clone_targets(&entry.targets),
                });
                proof {
                    let src_e = self.pending@[pi as int];
                    assert forall|a: int| 0 <= a < kept@.len() implies {
                        let pe = #[trigger] kept@[a];
                        &&& (pe.targets@.len() > 0 ==> pe.bytes > 0)
                        &&& owner_live(self.live_procs@, pe.requester)
                        &&& targets_unique(pe.targets@)
                        &&& targets_monotone(pe.targets@, pe.deployment, pe.epoch, false)
                        &&& (match (pe.deployment, pe.epoch) {
                            (Some(pd), Some(pe_ep)) => !demands_has(prev_demands, pe.gpu, pd, pe_ep),
                            _ => true,
                        })
                        &&& (forall|ti: int| 0 <= ti < pe.targets@.len() ==> {
                            let tgt = #[trigger] pe.targets@[ti];
                            demands_has(prev_demands, pe.gpu, tgt.0, tgt.1)
                        })
                        &&& exists|s: int| 0 <= s < pi + 1 && self.pending@[s].id == pe.id
                    } by {
                        if a < prev_kept.len() {
                            let s = choose|s: int| 0 <= s < pi && self.pending@[s].id == prev_kept[a].id;
                            assert(self.pending@[s].id == kept@[a].id);
                        } else {
                            assert(kept@[a].targets@ =~= src_e.targets@);
                            assert(targets_unique(kept@[a].targets@));
                            assert(targets_monotone(
                                kept@[a].targets@,
                                kept@[a].deployment,
                                kept@[a].epoch,
                                false,
                            ));
                            if let (Some(pd), Some(pe_ep)) = (src_e.deployment, src_e.epoch) {
                                if demands_has(prev_demands, src_e.gpu, pd, pe_ep) {
                                    let di = choose|di: int|
                                        0 <= di < prev_demands.len()
                                        && prev_demands[di].gpu == src_e.gpu
                                        && prev_demands[di].deployment == pd
                                        && prev_demands[di].epoch == pe_ep;
                                    assert(self.demands@[di] == prev_demands[di]);
                                }
                            }
                            assert forall|ti: int| 0 <= ti < kept@[a].targets@.len() implies {
                                let tgt = #[trigger] kept@[a].targets@[ti];
                                demands_has(prev_demands, kept@[a].gpu, tgt.0, tgt.1)
                            } by {
                                let tgt = src_e.targets@[ti];
                                assert(demand_covers(prev_demands, src_e.gpu, tgt.0, tgt.1, src_e.bytes));
                            };
                            assert(self.pending@[pi as int].id == kept@[a].id);
                        }
                    };
                }
            }
            pi += 1;
        }
        self.pending = kept;
        self.rebuild_demands();
        proof {
            assert forall|oi: int, ti: int|
                0 <= oi < self.overruns@.len() && 0 <= ti < self.overruns@[oi].targets@.len() implies {
                    let tgt = #[trigger] self.overruns@[oi].targets@[ti];
                    demands_has(prev_demands, self.overruns@[oi].gpu, tgt.0, tgt.1)
                } by {
                let tgt = self.overruns@[oi].targets@[ti];
                assert(demand_covers(
                    prev_demands,
                    self.overruns@[oi].gpu,
                    tgt.0,
                    tgt.1,
                    self.overruns@[oi].bytes,
                ));
            };
            lemma_subset_preserves_no_self_demand(
                prev_demands,
                self.pending@,
                self.overruns@,
                self.demands@,
            );
        }
        self.emit_retry_for_nonempty(&touched_gpus);
    }

    fn do_expire_one(&mut self, id: PendingId)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
    {
        if let Some(idx) = self.find_pending(id) {
            let entry = self.remove_pending_and_rebuild(idx);
            let gpu = entry.gpu;
            self.outputs.push_back(ReclaimOutput::PendingRefused {
                id: entry.id,
                requester: entry.requester,
                gpu,
                reason: ReclaimRefusal::Deadline,
            });
            if self.has_pending_on(gpu) {
                self.outputs.push_back(ReclaimOutput::RetryPending { gpu });
            }
        }
    }
}

impl Default for ReclaimQueue {
    fn default() -> Self {
        Self::new()
    }
}

impl Machine for ReclaimQueue {
    type Input = ReclaimInput;
    type Output = ReclaimOutput;

    open spec fn inv(&self) -> bool {
        self.wf()
    }

    open spec fn spec_step(_pre: Self, post: Self, _input: Self::Input) -> bool {
        post.wf()
    }

    fn take(&mut self, input: ReclaimInput) {
        match input {
            ReclaimInput::ProcConnected {
                proc_id,
                deployment,
                epoch,
                reclaimable,
            } => {
                self.do_proc_connected(proc_id, deployment, epoch, reclaimable);
            }
            ReclaimInput::EpochRetired { deployment, epoch } => {
                self.do_epoch_retired(deployment, epoch);
            }
            ReclaimInput::ProcGone { proc_id } => {
                self.purge_owner(WindowOwner::Proc(proc_id), Some(proc_id));
            }
            ReclaimInput::TransferServerGone => {
                self.purge_owner(WindowOwner::TransferServer, None);
            }
            ReclaimInput::EnterWindow { owner, gpu, tag } => {
                self.do_enter_window(owner, gpu, tag);
            }
            ReclaimInput::ExitWindow { owner, gpu } => {
                self.do_exit_window(owner, gpu);
            }
            ReclaimInput::SetOverrun {
                owner,
                gpu,
                item,
                bytes,
                targets,
            } => {
                self.do_set_overrun(owner, gpu, item, bytes, targets);
            }
            ReclaimInput::Enqueue {
                id,
                requester,
                gpu,
                deployment,
                epoch,
                bytes,
                targets,
            } => {
                self.do_enqueue(id, requester, gpu, deployment, epoch, bytes, targets);
            }
            ReclaimInput::Promote { id, bytes, targets } => {
                self.do_promote(id, bytes, targets);
            }
            ReclaimInput::Reclaimed { proc_id, gpu, exhausted } => {
                self.do_reclaimed(proc_id, gpu, exhausted);
            }
            ReclaimInput::TargetReleased { gpu, deployment, epoch } => {
                self.do_target_released(gpu, deployment, epoch);
            }
            ReclaimInput::Resolve { id, granted } => {
                self.do_resolve(id, granted);
            }
            ReclaimInput::Expire { deployment, epoch } => {
                self.do_expire(deployment, epoch);
            }
            ReclaimInput::ExpireOne { id } => {
                self.do_expire_one(id);
            }
        }
    }

    fn next(&mut self) -> Option<ReclaimOutput> {
        self.outputs.pop_front()
    }
}

} // verus!

#[cfg(test)]
mod tests {
    use super::*;
    use crate::machine;

    fn connect(q: &mut ReclaimQueue, proc_id: ProcId, deployment: DeploymentId, epoch: EpochId) {
        q.take(ReclaimInput::ProcConnected {
            proc_id,
            deployment,
            epoch,
            reclaimable: true,
        });
    }

    #[test]
    fn device_window_serializes_fifo_and_releases_on_holder_exit_or_crash() {
        let mut q = ReclaimQueue::new();
        connect(&mut q, 10, 1, 1);
        connect(&mut q, 20, 1, 2);
        assert!(machine::drain(&mut q).is_empty());

        // Process 10 enters GPU 0 window immediately; process 20 and Transfer Server queue FIFO.
        q.take(ReclaimInput::EnterWindow {
            owner: WindowOwner::Proc(10),
            gpu: 0,
            tag: 1,
        });
        assert_eq!(
            machine::drain(&mut q),
            vec![ReclaimOutput::WindowGranted {
                owner: WindowOwner::Proc(10),
                gpu: 0,
                tag: 1,
            }]
        );
        q.take(ReclaimInput::EnterWindow {
            owner: WindowOwner::Proc(20),
            gpu: 0,
            tag: 2,
        });
        q.take(ReclaimInput::EnterWindow {
            owner: WindowOwner::TransferServer,
            gpu: 0,
            tag: 3,
        });
        assert_eq!(
            machine::drain(&mut q),
            vec![
                ReclaimOutput::WindowQueued {
                    owner: WindowOwner::Proc(20),
                    gpu: 0,
                    tag: 2,
                },
                ReclaimOutput::WindowQueued {
                    owner: WindowOwner::TransferServer,
                    gpu: 0,
                    tag: 3,
                },
            ]
        );

        // Process 10 crashes: window immediately passes to process 20 (FIFO).
        q.take(ReclaimInput::ProcGone { proc_id: 10 });
        assert_eq!(
            machine::drain(&mut q),
            vec![ReclaimOutput::WindowGranted {
                owner: WindowOwner::Proc(20),
                gpu: 0,
                tag: 2,
            }]
        );
        assert_eq!(q.window_holder(0), Some(WindowOwner::Proc(20)));

        // Process 20 exits cleanly: window passes to Transfer Server.
        q.take(ReclaimInput::ExitWindow {
            owner: WindowOwner::Proc(20),
            gpu: 0,
        });
        assert_eq!(
            machine::drain(&mut q),
            vec![
                ReclaimOutput::WindowExited {
                    owner: WindowOwner::Proc(20),
                    gpu: 0,
                },
                ReclaimOutput::WindowGranted {
                    owner: WindowOwner::TransferServer,
                    gpu: 0,
                    tag: 3,
                },
            ]
        );
        assert_eq!(q.window_holder(0), Some(WindowOwner::TransferServer));

        // Transfer Server dies: window is free again.
        q.take(ReclaimInput::TransferServerGone);
        assert!(machine::drain(&mut q).is_empty());
        assert_eq!(q.window_holder(0), None);
    }

    #[test]
    fn standing_reclaim_demand_survives_dead_predecessor_and_resends_on_relaunch() {
        let mut q = ReclaimQueue::new();
        connect(&mut q, 20, 1, 2);
        machine::drain(&mut q);

        // Epoch 1 has NO live process right now (restarting / crashed). Epoch 2 enqueues a 400-byte
        // shortfall targeting (1, 1): demand stays in state without refusing.
        q.take(ReclaimInput::Enqueue {
            id: 100,
            requester: WindowOwner::Proc(20),
            gpu: 0,
            deployment: Some(1),
            epoch: Some(2),
            bytes: 400,
            targets: vec![(1, 1)],
        });
        assert_eq!(
            machine::drain(&mut q),
            vec![ReclaimOutput::PendingQueued { id: 100, gpu: 0 }]
        );
        assert_eq!(q.demands().len(), 1);
        assert_eq!(q.demands()[0].bytes, 400);

        // Relaunched process 11 of epoch 1 connects: standing demand is immediately sent to it!
        connect(&mut q, 11, 1, 1);
        assert_eq!(
            machine::drain(&mut q),
            vec![ReclaimOutput::SendReclaim {
                proc_id: 11,
                gpu: 0,
                deployment: 1,
                epoch: 1,
                bytes: 400,
            }]
        );

        // Process 11 frees segments and reports more available -> server retries and grants 100,
        // lifting the reclaim bound on (1, 1).
        q.take(ReclaimInput::Reclaimed {
            proc_id: 11,
            gpu: 0,
            exhausted: false,
        });
        assert_eq!(
            machine::drain(&mut q),
            vec![ReclaimOutput::RetryPending { gpu: 0 }]
        );
        q.take(ReclaimInput::Resolve {
            id: 100,
            granted: true,
        });
        assert_eq!(
            machine::drain(&mut q),
            vec![
                ReclaimOutput::PendingGranted {
                    id: 100,
                    requester: WindowOwner::Proc(20),
                    gpu: 0,
                },
                ReclaimOutput::LiftReclaim {
                    gpu: 0,
                    deployment: 1,
                    epoch: 1,
                },
            ]
        );
        assert!(q.demands().is_empty());
        assert_eq!(q.pending_len(), 0);
    }

    #[test]
    fn exhaustion_and_deadline_refuse_pending_and_lift_reclaim_bounds() {
        let mut q = ReclaimQueue::new();
        connect(&mut q, 10, 1, 1);
        connect(&mut q, 20, 1, 2);
        machine::drain(&mut q);

        // Request 101 targets (1, 1); process 10 reports exhausted -> immediately refused + lifted.
        q.take(ReclaimInput::Enqueue {
            id: 101,
            requester: WindowOwner::Proc(20),
            gpu: 0,
            deployment: Some(1),
            epoch: Some(2),
            bytes: 200,
            targets: vec![(1, 1)],
        });
        let out = machine::drain(&mut q);
        assert!(out.contains(&ReclaimOutput::SendReclaim {
            proc_id: 10,
            gpu: 0,
            deployment: 1,
            epoch: 1,
            bytes: 200,
        }));
        q.take(ReclaimInput::Reclaimed {
            proc_id: 10,
            gpu: 0,
            exhausted: true,
        });
        assert_eq!(
            machine::drain(&mut q),
            vec![
                ReclaimOutput::PendingRefused {
                    id: 101,
                    requester: WindowOwner::Proc(20),
                    gpu: 0,
                    reason: ReclaimRefusal::Exhausted,
                },
                ReclaimOutput::LiftReclaim {
                    gpu: 0,
                    deployment: 1,
                    epoch: 1,
                },
            ]
        );

        // Request 102 waits on an unresponsive process 10; update deadline expires -> refused +
        // bound lifted for rollback!
        q.take(ReclaimInput::Enqueue {
            id: 102,
            requester: WindowOwner::Proc(20),
            gpu: 0,
            deployment: Some(1),
            epoch: Some(2),
            bytes: 300,
            targets: vec![(1, 1)],
        });
        machine::drain(&mut q);
        q.take(ReclaimInput::Expire {
            deployment: 1,
            epoch: 2,
        });
        assert_eq!(
            machine::drain(&mut q),
            vec![
                ReclaimOutput::PendingRefused {
                    id: 102,
                    requester: WindowOwner::Proc(20),
                    gpu: 0,
                    reason: ReclaimRefusal::Deadline,
                },
                ReclaimOutput::LiftReclaim {
                    gpu: 0,
                    deployment: 1,
                    epoch: 1,
                },
            ]
        );
        assert!(q.demands().is_empty());
    }

    #[test]
    fn zero_shortfall_fifo_waiter_survives_exhaustion_and_promotes_in_place() {
        let mut q = ReclaimQueue::new();
        connect(&mut q, 10, 1, 1);
        connect(&mut q, 20, 1, 2);
        connect(&mut q, 30, 1, 3);
        machine::drain(&mut q);

        // Invalid: zero shortfall with non-empty targets is rejected.
        q.take(ReclaimInput::Enqueue {
            id: 99,
            requester: WindowOwner::Proc(20),
            gpu: 0,
            deployment: Some(1),
            epoch: Some(2),
            bytes: 0,
            targets: vec![(1, 1)],
        });
        assert_eq!(
            machine::drain(&mut q),
            vec![ReclaimOutput::PendingRefused {
                id: 99,
                requester: WindowOwner::Proc(20),
                gpu: 0,
                reason: ReclaimRefusal::Invalid,
            }]
        );

        // Request 100 reclaims from epoch 1; request 101 queues behind it with shortfall 0;
        // request 102 queues behind 101 with shortfall 0.
        q.take(ReclaimInput::Enqueue {
            id: 100,
            requester: WindowOwner::Proc(20),
            gpu: 0,
            deployment: Some(1),
            epoch: Some(2),
            bytes: 500,
            targets: vec![(1, 1)],
        });
        machine::drain(&mut q);
        q.take(ReclaimInput::Enqueue {
            id: 101,
            requester: WindowOwner::Proc(30),
            gpu: 0,
            deployment: Some(1),
            epoch: Some(3),
            bytes: 0,
            targets: Vec::new(),
        });
        assert_eq!(
            machine::drain(&mut q),
            vec![ReclaimOutput::PendingQueued { id: 101, gpu: 0 }]
        );
        q.take(ReclaimInput::Enqueue {
            id: 102,
            requester: WindowOwner::TransferServer,
            gpu: 0,
            deployment: None,
            epoch: None,
            bytes: 0,
            targets: Vec::new(),
        });
        assert_eq!(
            machine::drain(&mut q),
            vec![ReclaimOutput::PendingQueued { id: 102, gpu: 0 }]
        );
        assert_eq!(q.pending_on(0), vec![100, 101, 102]);
        assert_eq!(q.pending_bytes(101), Some(0));

        // Epoch 1 reports exhausted: 100 is refused and its demand lifted, while FIFO waiters
        // 101 and 102 survive and receive `RetryPending` so 101 can advance immediately.
        q.take(ReclaimInput::Reclaimed {
            proc_id: 10,
            gpu: 0,
            exhausted: true,
        });
        assert_eq!(
            machine::drain(&mut q),
            vec![
                ReclaimOutput::PendingRefused {
                    id: 100,
                    requester: WindowOwner::Proc(20),
                    gpu: 0,
                    reason: ReclaimRefusal::Exhausted,
                },
                ReclaimOutput::LiftReclaim {
                    gpu: 0,
                    deployment: 1,
                    epoch: 1,
                },
                ReclaimOutput::RetryPending { gpu: 0 },
            ]
        );
        assert_eq!(q.pending_on(0), vec![101, 102]);

        // Promoting non-head 102 is a no-op; promoting head 101 keeps it ahead of 102 and emits
        // `SendReclaim` to epoch 1.
        q.take(ReclaimInput::Promote {
            id: 102,
            bytes: 100,
            targets: vec![(1, 1)],
        });
        assert!(machine::drain(&mut q).is_empty());
        assert_eq!(q.pending_bytes(102), Some(0));

        q.take(ReclaimInput::Promote {
            id: 101,
            bytes: 250,
            targets: vec![(1, 1)],
        });
        assert_eq!(
            machine::drain(&mut q),
            vec![ReclaimOutput::SendReclaim {
                proc_id: 10,
                gpu: 0,
                deployment: 1,
                epoch: 1,
                bytes: 250,
            }]
        );
        assert_eq!(q.pending_on(0), vec![101, 102]);
        assert_eq!(q.pending_bytes(101), Some(250));

        // Resolving 101 leaves 102 at head; promoting 102 with empty targets refuses it as
        // `NothingToReclaim`.
        q.take(ReclaimInput::Resolve {
            id: 101,
            granted: true,
        });
        let out = machine::drain(&mut q);
        assert!(out.contains(&ReclaimOutput::PendingGranted {
            id: 101,
            requester: WindowOwner::Proc(30),
            gpu: 0,
        }));
        q.take(ReclaimInput::Promote {
            id: 102,
            bytes: 64,
            targets: Vec::new(),
        });
        assert_eq!(
            machine::drain(&mut q),
            vec![ReclaimOutput::PendingRefused {
                id: 102,
                requester: WindowOwner::TransferServer,
                gpu: 0,
                reason: ReclaimRefusal::NothingToReclaim,
            }]
        );
        assert_eq!(q.pending_len(), 0);
    }

    #[test]
    fn promote_and_enqueue_immediately_refuse_when_all_targets_already_exhausted() {
        let mut q = ReclaimQueue::new();
        connect(&mut q, 10, 1, 1);
        connect(&mut q, 11, 2, 1);
        connect(&mut q, 20, 1, 2);
        connect(&mut q, 30, 1, 2);
        let _ = machine::drain(&mut q);

        // Zero-shortfall FIFO waiter 100 sits at head; multi-target waiter 101 behind it keeps
        // demand on `(1, 1)` alive at 500 bytes even after `(1, 1)` reports exhausted.
        q.take(ReclaimInput::Enqueue {
            id: 100,
            requester: WindowOwner::Proc(20),
            gpu: 0,
            deployment: Some(1),
            epoch: Some(2),
            bytes: 0,
            targets: Vec::new(),
        });
        q.take(ReclaimInput::Enqueue {
            id: 101,
            requester: WindowOwner::Proc(30),
            gpu: 0,
            deployment: Some(1),
            epoch: Some(2),
            bytes: 500,
            targets: vec![(1, 1), (2, 1)],
        });
        let _ = machine::drain(&mut q);

        // Target `(1, 1)` reports exhausted while `(2, 1)` is still non-exhausted, so 101 stays
        // queued and demand `(0, 1, 1)` stays `exhausted = true, bytes = 500`.
        q.take(ReclaimInput::Reclaimed {
            proc_id: 10,
            gpu: 0,
            exhausted: true,
        });
        let _ = machine::drain(&mut q);
        assert_eq!(q.pending_on(0), vec![100, 101]);

        // Enqueuing a new entry 102 that targets only already-exhausted `(1, 1)` at `<= 500` bytes
        // must immediately refuse with `Exhausted` (without queueing or hanging).
        q.take(ReclaimInput::Enqueue {
            id: 102,
            requester: WindowOwner::TransferServer,
            gpu: 0,
            deployment: None,
            epoch: None,
            bytes: 200,
            targets: vec![(1, 1)],
        });
        assert_eq!(
            machine::drain(&mut q),
            vec![ReclaimOutput::PendingRefused {
                id: 102,
                requester: WindowOwner::TransferServer,
                gpu: 0,
                reason: ReclaimRefusal::Exhausted,
            }]
        );
        assert_eq!(q.pending_on(0), vec![100, 101]);

        // Promoting FIFO head 100 against only already-exhausted `(1, 1)` at `<= 500` bytes must
        // immediately refuse 100 as `Exhausted` and emit `RetryPending { gpu: 0 }` so 101 is never
        // head-of-line blocked.
        q.take(ReclaimInput::Promote {
            id: 100,
            bytes: 200,
            targets: vec![(1, 1)],
        });
        assert_eq!(
            machine::drain(&mut q),
            vec![
                ReclaimOutput::PendingRefused {
                    id: 100,
                    requester: WindowOwner::Proc(20),
                    gpu: 0,
                    reason: ReclaimRefusal::Exhausted,
                },
                ReclaimOutput::RetryPending { gpu: 0 },
            ]
        );
        assert_eq!(q.pending_on(0), vec![101]);
    }

    #[test]
    fn overrun_demands_share_queue_survive_predecessor_death_and_lift_on_absorb() {
        let mut q = ReclaimQueue::new();
        connect(&mut q, 10, 1, 1);
        connect(&mut q, 20, 1, 2);
        assert!(q.is_reclaimable_epoch(1, 1));
        assert!(machine::drain(&mut q).is_empty());

        // Transfer Server records a 300-byte overrun targeting epoch (1, 1).
        q.take(ReclaimInput::SetOverrun {
            owner: WindowOwner::TransferServer,
            gpu: 0,
            item: 3,
            bytes: 300,
            targets: vec![(1, 1)],
        });
        assert_eq!(
            machine::drain(&mut q),
            vec![ReclaimOutput::SendReclaim {
                proc_id: 10,
                gpu: 0,
                deployment: 1,
                epoch: 1,
                bytes: 300,
            }]
        );
        assert_eq!(q.overrun_on(0), 300);
        assert!(q.has_demand_targeting(0, 1, 1));

        // Predecessor proc 10 dies: overrun demand against (1, 1) must survive and re-deliver the
        // instant a relaunched proc 11 of (1, 1) connects!
        q.take(ReclaimInput::ProcGone { proc_id: 10 });
        assert!(machine::drain(&mut q).is_empty());
        assert_eq!(q.overrun_on(0), 300);
        assert_eq!(q.demands().len(), 1);
        connect(&mut q, 11, 1, 1);
        assert_eq!(
            machine::drain(&mut q),
            vec![ReclaimOutput::SendReclaim {
                proc_id: 11,
                gpu: 0,
                deployment: 1,
                epoch: 1,
                bytes: 300,
            }]
        );

        // Epoch 2 queues a zero-shortfall waiter behind the overrun; clearing the overrun lifts
        // the demand and emits `RetryPending { gpu: 0 }`.
        q.take(ReclaimInput::Enqueue {
            id: 200,
            requester: WindowOwner::Proc(20),
            gpu: 0,
            deployment: Some(1),
            epoch: Some(2),
            bytes: 0,
            targets: Vec::new(),
        });
        assert_eq!(
            machine::drain(&mut q),
            vec![ReclaimOutput::PendingQueued { id: 200, gpu: 0 }]
        );
        q.take(ReclaimInput::SetOverrun {
            owner: WindowOwner::TransferServer,
            gpu: 0,
            item: 3,
            bytes: 0,
            targets: Vec::new(),
        });
        assert_eq!(
            machine::drain(&mut q),
            vec![
                ReclaimOutput::LiftReclaim {
                    gpu: 0,
                    deployment: 1,
                    epoch: 1,
                },
                ReclaimOutput::RetryPending { gpu: 0 },
            ]
        );
        assert_eq!(q.overrun_on(0), 0);
        assert!(q.demands().is_empty());

        q.take(ReclaimInput::EpochRetired {
            deployment: 1,
            epoch: 1,
        });
        assert!(!q.is_reclaimable_epoch(1, 1));
    }

    #[test]
    fn no_self_demand_evicts_zero_shortfall_waiter_when_targeted() {
        let mut q = ReclaimQueue::new();
        connect(&mut q, 10, 1, 1);
        connect(&mut q, 20, 1, 2);
        let _ = machine::drain(&mut q);

        // Transfer Server opens a transient window; epoch 1 queues a zero-shortfall FIFO waiter.
        q.take(ReclaimInput::EnterWindow {
            owner: WindowOwner::TransferServer,
            gpu: 0,
            tag: 1,
        });
        q.take(ReclaimInput::Enqueue {
            id: 300,
            requester: WindowOwner::Proc(10),
            gpu: 0,
            deployment: Some(1),
            epoch: Some(1),
            bytes: 0,
            targets: Vec::new(),
        });
        let _ = machine::drain(&mut q);
        assert_eq!(q.pending_on(0), vec![300]);

        // Epoch 2 enqueues a reclaim targeting epoch (1, 1): epoch 1's waiting entry 300 must be
        // evicted immediately (`NothingToReclaim`) so epoch 1 never deadlocks behind its own
        // reclaim demand!
        q.take(ReclaimInput::Enqueue {
            id: 301,
            requester: WindowOwner::Proc(20),
            gpu: 0,
            deployment: Some(1),
            epoch: Some(2),
            bytes: 256,
            targets: vec![(1, 1)],
        });
        let out = machine::drain(&mut q);
        assert!(out.contains(&ReclaimOutput::PendingRefused {
            id: 300,
            requester: WindowOwner::Proc(10),
            gpu: 0,
            reason: ReclaimRefusal::NothingToReclaim,
        }));
        assert!(out.contains(&ReclaimOutput::PendingQueued { id: 301, gpu: 0 }));
        assert_eq!(q.pending_on(0), vec![301]);

        // Any subsequent enqueue by epoch (1, 1) while targeted is refused immediately.
        q.take(ReclaimInput::Enqueue {
            id: 302,
            requester: WindowOwner::Proc(10),
            gpu: 0,
            deployment: Some(1),
            epoch: Some(1),
            bytes: 0,
            targets: Vec::new(),
        });
        assert_eq!(
            machine::drain(&mut q),
            vec![ReclaimOutput::PendingRefused {
                id: 302,
                requester: WindowOwner::Proc(10),
                gpu: 0,
                reason: ReclaimRefusal::NothingToReclaim,
            }]
        );
    }

    #[test]
    fn older_epoch_never_targets_newer_same_deployment_epoch() {
        let mut q = ReclaimQueue::new();
        connect(&mut q, 10, 1, 1);
        connect(&mut q, 20, 1, 2);
        connect(&mut q, 30, 2, 5);
        let _ = machine::drain(&mut q);

        // Epoch 2 queues a pending admission targeting older epoch (1, 1).
        q.take(ReclaimInput::Enqueue {
            id: 400,
            requester: WindowOwner::Proc(20),
            gpu: 0,
            deployment: Some(1),
            epoch: Some(2),
            bytes: 128,
            targets: vec![(1, 1)],
        });
        let _ = machine::drain(&mut q);
        assert_eq!(q.pending_on(0), vec![400]);

        // Epoch 1 settles an overrun whose raw targets include newer same-deployment epoch (1, 2)
        // plus itself (1, 1): `(1, 2)` must be stripped by same-deployment monotonicity while
        // `(1, 1)` self-absorption is preserved and epoch 2's pending entry 400 is NOT evicted.
        q.take(ReclaimInput::SetOverrun {
            owner: WindowOwner::Proc(10),
            gpu: 0,
            item: 7,
            bytes: 256,
            targets: vec![(1, 2), (1, 1)],
        });
        let out = machine::drain(&mut q);
        assert!(!q.has_demand_targeting(0, 1, 2));
        assert!(q.has_demand_targeting(0, 1, 1));
        assert_eq!(q.pending_on(0), vec![400]);
        assert!(out.contains(&ReclaimOutput::SendReclaim {
            proc_id: 10,
            gpu: 0,
            deployment: 1,
            epoch: 1,
            bytes: 256,
        }));
        assert!(
            !out.iter()
                .any(|o| matches!(o, ReclaimOutput::PendingRefused { id: 400, .. }))
        );

        // Clear overrun and lift epoch 2's demand so epoch 1 can try enqueuing directly.
        q.take(ReclaimInput::SetOverrun {
            owner: WindowOwner::Proc(10),
            gpu: 0,
            item: 7,
            bytes: 0,
            targets: Vec::new(),
        });
        q.take(ReclaimInput::Resolve {
            id: 400,
            granted: true,
        });
        let _ = machine::drain(&mut q);

        // Epoch 1 enqueue targeting newer same-deployment epoch (1, 2) is stripped -> refused
        // (`NothingToReclaim`) without creating any demand on (1, 2).
        q.take(ReclaimInput::Enqueue {
            id: 401,
            requester: WindowOwner::Proc(10),
            gpu: 0,
            deployment: Some(1),
            epoch: Some(1),
            bytes: 64,
            targets: vec![(1, 2)],
        });
        assert_eq!(
            machine::drain(&mut q),
            vec![ReclaimOutput::PendingRefused {
                id: 401,
                requester: WindowOwner::Proc(10),
                gpu: 0,
                reason: ReclaimRefusal::NothingToReclaim,
            }]
        );
        assert!(!q.has_demand_targeting(0, 1, 2));

        // Cross-deployment targeting `(2, 5)` from `(1, 1)` remains permitted.
        q.take(ReclaimInput::Enqueue {
            id: 402,
            requester: WindowOwner::Proc(10),
            gpu: 0,
            deployment: Some(1),
            epoch: Some(1),
            bytes: 64,
            targets: vec![(1, 2), (2, 5)],
        });
        let out = machine::drain(&mut q);
        assert!(out.contains(&ReclaimOutput::PendingQueued { id: 402, gpu: 0 }));
        assert!(!q.has_demand_targeting(0, 1, 2));
        assert!(q.has_demand_targeting(0, 2, 5));
    }
}

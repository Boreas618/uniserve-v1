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

use vstd::prelude::*;

use super::types::{DeploymentId, EpochId, ItemId, LocationId, ProcId};
use crate::collections::{FifoQueue, copy_vec};
use crate::machine::Machine;

verus! {

/// Unique identifier of one pending allocation/reclaim request.
pub type PendingId = u64;

/// Who holds or waits on a GPU's serial device measurement window, or owns a pending request.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), derive(serde::Serialize, serde::Deserialize))]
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
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), derive(serde::Serialize, serde::Deserialize))]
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
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), derive(serde::Serialize, serde::Deserialize))]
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
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), derive(serde::Serialize, serde::Deserialize))]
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

/// Everything a [`ReclaimQueue`] holds, as plain data: what crosses an `exec` handover of the
/// Storage Server's process ([`ReclaimQueue::image`], [`ReclaimQueue::restore`]) so active
/// windows, pending requests, physical driver overruns, and standing reclaim demands survive
/// restart without loss. Outputs not yet taken are excluded.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), derive(serde::Serialize, serde::Deserialize))]
pub struct ReclaimImage {
    pub live_procs: Vec<(ProcId, DeploymentId, EpochId)>,
    pub windows: Vec<(LocationId, WindowOwner, u64)>,
    pub window_waiters: Vec<(LocationId, Vec<(WindowOwner, u64)>)>,
    pub pending: Vec<PendingEntry>,
    pub overruns: Vec<OverrunEntry>,
    pub reclaimable_epochs: Vec<(DeploymentId, EpochId)>,
    pub demands: Vec<ReclaimDemand>,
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
    outputs: FifoQueue<ReclaimOutput>,
}

// ---------------------------------------------------------------------------
// Specification helpers
// ---------------------------------------------------------------------------

spec fn live_contains(live: Seq<(ProcId, DeploymentId, EpochId)>, p: ProcId) -> bool {
    exists|i: int| 0 <= i < live.len() && live[i].0 == p
}

spec fn owner_live(live: Seq<(ProcId, DeploymentId, EpochId)>, owner: WindowOwner) -> bool {
    match owner {
        WindowOwner::Proc(p) => live_contains(live, p),
        WindowOwner::TransferServer => true,
    }
}

spec fn windows_has(windows: Seq<(LocationId, WindowOwner, u64)>, gpu: LocationId) -> bool {
    exists|i: int| 0 <= i < windows.len() && windows[i].0 == gpu
}

spec fn targets_has(targets: Seq<(DeploymentId, EpochId)>, d: DeploymentId, e: EpochId) -> bool {
    exists|i: int| 0 <= i < targets.len() && targets[i] == (d, e)
}

spec fn targets_unique(targets: Seq<(DeploymentId, EpochId)>) -> bool {
    forall|i: int, j: int| 0 <= i < j < targets.len() ==> targets[i] != targets[j]
}

/// Same-deployment epoch monotonicity for one reclaim target:
/// - Pending admissions (`allow_self == false`) may only target strictly older epochs of the same
///   deployment when `e > 0` (`tgt.0 == d ==> tgt.1 < e`), and when `e == 0` may never target
///   `(d, 0)` (self-targeting is unconditionally forbidden even at epoch 0).
/// - Physical driver overruns (`allow_self == true`) may target self or older epochs of the same
///   deployment (`e > 0 && tgt.0 == d ==> tgt.1 <= e`), never a starting successor.
/// - Targets in other deployments (`tgt.0 != d`) are unrestricted.
spec fn target_monotone(
    self_dep: Option<DeploymentId>,
    self_ep: Option<EpochId>,
    allow_self: bool,
    tgt: (DeploymentId, EpochId),
) -> bool {
    match (self_dep, self_ep) {
        (Some(d), Some(e)) => {
            if tgt.0 == d {
                if e > 0 {
                    if allow_self {
                        tgt.1 <= e
                    } else {
                        tgt.1 < e
                    }
                } else {
                    allow_self || tgt.1 > 0
                }
            } else {
                true
            }
        }
        _ => true,
    }
}

spec fn targets_monotone(
    targets: Seq<(DeploymentId, EpochId)>,
    self_dep: Option<DeploymentId>,
    self_ep: Option<EpochId>,
    allow_self: bool,
) -> bool {
    forall|i: int|
        0 <= i < targets.len() ==> target_monotone(self_dep, self_ep, allow_self, #[trigger] targets[i])
}

/// Same-deployment epoch monotonicity for an overrun owned by `owner` against `live_procs`.
spec fn overrun_targets_monotone(
    live_procs: Seq<(ProcId, DeploymentId, EpochId)>,
    owner: WindowOwner,
    targets: Seq<(DeploymentId, EpochId)>,
) -> bool {
    forall|pi: int|
        0 <= pi < live_procs.len() && owner == WindowOwner::Proc(live_procs[pi].0) ==>
            targets_monotone(targets, Some(live_procs[pi].1), Some(live_procs[pi].2), true)
}

spec fn demands_has(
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

spec fn demand_covers(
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

spec fn demands_unique(demands: Seq<ReclaimDemand>) -> bool {
    forall|i: int, j: int|
        0 <= i < j < demands.len() ==>
            (demands[i].gpu, demands[i].deployment, demands[i].epoch)
                != (demands[j].gpu, demands[j].deployment, demands[j].epoch)
}

spec fn demand_backed_exact(
    pending: Seq<PendingEntry>,
    overruns: Seq<OverrunEntry>,
    gpu: LocationId,
    d: DeploymentId,
    e: EpochId,
    bytes: u64,
) -> bool {
    ||| (exists|pi: int|
        0 <= pi < pending.len()
        && pending[pi].gpu == gpu
        && pending[pi].bytes == bytes
        && targets_has(pending[pi].targets@, d, e))
    ||| (exists|oi: int|
        0 <= oi < overruns.len()
        && overruns[oi].gpu == gpu
        && overruns[oi].bytes == bytes
        && targets_has(overruns[oi].targets@, d, e))
}

spec fn demand_exhausted_preserved(
    prev_d: Seq<ReclaimDemand>,
    post_d: Seq<ReclaimDemand>,
) -> bool {
    forall|i: int| 0 <= i < post_d.len() ==> {
        let dem = #[trigger] post_d[i];
        dem.exhausted <==> (exists|oi: int|
            0 <= oi < prev_d.len()
            && (#[trigger] prev_d[oi]).gpu == dem.gpu
            && prev_d[oi].deployment == dem.deployment
            && prev_d[oi].epoch == dem.epoch
            && prev_d[oi].exhausted
            && dem.bytes <= prev_d[oi].bytes)
    }
}

spec fn target_already_exhausted(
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
        && demands[di].exhausted
        && bytes <= demands[di].bytes
}

spec fn all_targets_already_exhausted_spec(
    demands: Seq<ReclaimDemand>,
    gpu: LocationId,
    bytes: u64,
    targets: Seq<(DeploymentId, EpochId)>,
) -> bool {
    forall|ti: int| 0 <= ti < targets.len() ==> {
        let tgt = #[trigger] targets[ti];
        target_already_exhausted(demands, gpu, tgt.0, tgt.1, bytes)
    }
}

spec fn pending_targeted(demands: Seq<ReclaimDemand>, pe: PendingEntry) -> bool {
    match (pe.deployment, pe.epoch) {
        (Some(d), Some(e)) => demands_has(demands, pe.gpu, d, e),
        _ => false,
    }
}

spec fn pending_has(pending: Seq<PendingEntry>, id: PendingId) -> bool {
    exists|i: int| 0 <= i < pending.len() && pending[i].id == id
}

spec fn reclaimable_has(
    reclaimable: Seq<(DeploymentId, EpochId)>,
    d: DeploymentId,
    e: EpochId,
) -> bool {
    exists|i: int| 0 <= i < reclaimable.len() && reclaimable[i] == (d, e)
}

spec fn overruns_has(
    overruns: Seq<OverrunEntry>,
    owner: WindowOwner,
    gpu: LocationId,
    item: ItemId,
) -> bool {
    exists|i: int|
        0 <= i < overruns.len()
        && overruns[i].owner == owner
        && overruns[i].gpu == gpu
        && overruns[i].item == item
}

spec fn overruns_target(
    overruns: Seq<OverrunEntry>,
    gpu: LocationId,
    d: DeploymentId,
    e: EpochId,
) -> bool {
    exists|i: int|
        0 <= i < overruns.len()
        && overruns[i].gpu == gpu
        && targets_has(overruns[i].targets@, d, e)
}

spec fn outputs_grew(pre: Seq<ReclaimOutput>, post: Seq<ReclaimOutput>) -> bool {
    pre.len() <= post.len() && post.take(pre.len() as int) =~= pre
}

spec fn emitted_outputs(
    pre: Seq<ReclaimOutput>,
    post: Seq<ReclaimOutput>,
) -> Seq<ReclaimOutput> {
    post.subrange(pre.len() as int, post.len() as int)
}

proof fn lemma_outputs_grew_push(
    pre: Seq<ReclaimOutput>,
    mid: Seq<ReclaimOutput>,
    out: ReclaimOutput,
)
    requires
        outputs_grew(pre, mid),
    ensures
        outputs_grew(pre, mid.push(out)),
        emitted_outputs(pre, mid.push(out)) =~= emitted_outputs(pre, mid).push(out),
{
    let post = mid.push(out);
    assert(post.take(pre.len() as int) =~= pre);
    assert(emitted_outputs(pre, post) =~= emitted_outputs(pre, mid).push(out));
}

proof fn lemma_outputs_grew_trans(
    a: Seq<ReclaimOutput>,
    b: Seq<ReclaimOutput>,
    c: Seq<ReclaimOutput>,
)
    requires
        outputs_grew(a, b),
        outputs_grew(b, c),
    ensures
        outputs_grew(a, c),
        emitted_outputs(a, c) =~= emitted_outputs(a, b) + emitted_outputs(b, c),
        forall|x: ReclaimOutput| emitted_outputs(a, b).contains(x) ==> emitted_outputs(a, c).contains(x),
        forall|x: ReclaimOutput| emitted_outputs(b, c).contains(x) ==> emitted_outputs(a, c).contains(x),
{
    assert(c.take(a.len() as int) =~= a);
    let eab = emitted_outputs(a, b);
    let ebc = emitted_outputs(b, c);
    let eac = emitted_outputs(a, c);
    assert(eac =~= eab + ebc);
    assert forall|x: ReclaimOutput| eab.contains(x) implies eac.contains(x) by {
        let i = choose|i: int| 0 <= i < eab.len() && eab[i] == x;
        assert(eac[i] == x);
    };
    assert forall|x: ReclaimOutput| ebc.contains(x) implies eac.contains(x) by {
        let i = choose|i: int| 0 <= i < ebc.len() && ebc[i] == x;
        assert(eac[eab.len() + i] == x);
    };
}

proof fn lemma_lifted_demands_trans(
    pre_d: Seq<ReclaimDemand>,
    mid_d: Seq<ReclaimDemand>,
    post_d: Seq<ReclaimDemand>,
    em1: Seq<ReclaimOutput>,
    em2: Seq<ReclaimOutput>,
    em_all: Seq<ReclaimOutput>,
)
    requires
        lifted_demands_emitted(pre_d, mid_d, em1),
        lifted_demands_emitted(mid_d, post_d, em2),
        forall|x: ReclaimOutput| em1.contains(x) ==> em_all.contains(x),
        forall|x: ReclaimOutput| em2.contains(x) ==> em_all.contains(x),
    ensures
        lifted_demands_emitted(pre_d, post_d, em_all),
{
    assert forall|i: int|
        0 <= i < pre_d.len()
        && !demands_has(post_d, pre_d[i].gpu, pre_d[i].deployment, pre_d[i].epoch)
    implies em_all.contains(ReclaimOutput::LiftReclaim {
        gpu: pre_d[i].gpu,
        deployment: pre_d[i].deployment,
        epoch: pre_d[i].epoch,
    }) by {
        let g = pre_d[i].gpu;
        let d = pre_d[i].deployment;
        let e = pre_d[i].epoch;
        if !demands_has(mid_d, g, d, e) {
            assert(em1.contains(ReclaimOutput::LiftReclaim { gpu: g, deployment: d, epoch: e }));
        } else {
            let j = choose|j: int|
                0 <= j < mid_d.len()
                && mid_d[j].gpu == g
                && mid_d[j].deployment == d
                && mid_d[j].epoch == e;
            assert(!demands_has(post_d, mid_d[j].gpu, mid_d[j].deployment, mid_d[j].epoch));
            assert(em2.contains(ReclaimOutput::LiftReclaim { gpu: g, deployment: d, epoch: e }));
        }
    };
}

spec fn lifted_demands_emitted(
    prev_d: Seq<ReclaimDemand>,
    post_d: Seq<ReclaimDemand>,
    emitted: Seq<ReclaimOutput>,
) -> bool {
    forall|i: int|
        0 <= i < prev_d.len()
        && !demands_has(post_d, prev_d[i].gpu, prev_d[i].deployment, prev_d[i].epoch) ==>
            emitted.contains(ReclaimOutput::LiftReclaim {
                gpu: prev_d[i].gpu,
                deployment: prev_d[i].deployment,
                epoch: prev_d[i].epoch,
            })
}

spec fn demand_changed(prev_d: Seq<ReclaimDemand>, dem: ReclaimDemand) -> bool {
    !demands_has(prev_d, dem.gpu, dem.deployment, dem.epoch)
        || exists|oi: int|
            0 <= oi < prev_d.len()
            && (#[trigger] prev_d[oi]).gpu == dem.gpu
            && prev_d[oi].deployment == dem.deployment
            && prev_d[oi].epoch == dem.epoch
            && prev_d[oi].bytes != dem.bytes
}

spec fn changed_demands_notified(
    live: Seq<(ProcId, DeploymentId, EpochId)>,
    prev_d: Seq<ReclaimDemand>,
    post_d: Seq<ReclaimDemand>,
    emitted: Seq<ReclaimOutput>,
) -> bool {
    forall|di: int, li: int|
        0 <= di < post_d.len()
        && 0 <= li < live.len()
        && !post_d[di].exhausted
        && demand_changed(prev_d, post_d[di])
        && live[li].1 == post_d[di].deployment
        && live[li].2 == post_d[di].epoch ==>
            emitted.contains(ReclaimOutput::SendReclaim {
                proc_id: live[li].0,
                gpu: post_d[di].gpu,
                deployment: post_d[di].deployment,
                epoch: post_d[di].epoch,
                bytes: post_d[di].bytes,
            })
}

spec fn output_refuses_id(out: ReclaimOutput, id: PendingId) -> bool {
    match out {
        ReclaimOutput::PendingRefused { id: rid, .. } => rid == id,
        _ => false,
    }
}

spec fn pending_is_head(pending: Seq<PendingEntry>, idx: int) -> bool {
    0 <= idx < pending.len()
        && forall|k: int| 0 <= k < idx ==> pending[k].gpu != pending[idx].gpu
}

spec fn owner_purged(
    pre: ReclaimQueue,
    post: ReclaimQueue,
    owner: WindowOwner,
    emitted: Seq<ReclaimOutput>,
) -> bool {
    &&& post.reclaimable_epochs@ == pre.reclaimable_epochs@
    &&& (forall|w: int| 0 <= w < post.windows@.len() ==> post.windows@[w].1 != owner)
    &&& (forall|q: int, u: int|
        0 <= q < post.window_waiters@.len() && 0 <= u < post.window_waiters@[q].1@.len()
            ==> post.window_waiters@[q].1@[u].0 != owner)
    &&& (forall|p: int| 0 <= p < post.pending@.len() ==> post.pending@[p].requester != owner)
    &&& (forall|o: int| 0 <= o < post.overruns@.len() ==> post.overruns@[o].owner != owner)
    &&& (forall|p: int|
        0 <= p < pre.pending@.len() && pre.pending@[p].requester == owner ==>
            emitted.contains(ReclaimOutput::PendingRefused {
                id: pre.pending@[p].id,
                requester: owner,
                gpu: pre.pending@[p].gpu,
                reason: ReclaimRefusal::RequesterGone,
            }))
    &&& lifted_demands_emitted(pre.demands@, post.demands@, emitted)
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

spec fn spec_wf_windows(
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

spec fn spec_wf_core(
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

spec fn spec_wf_overruns(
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

spec fn spec_wf_reclaimable(reclaimable: Seq<(DeploymentId, EpochId)>) -> bool {
    forall|i: int, j: int| 0 <= i < j < reclaimable.len() ==> reclaimable[i] != reclaimable[j]
}

spec fn demand_backed(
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

spec fn spec_wf_demands(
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
spec fn spec_wf_no_self_demand(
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

impl ReclaimImage {
    /// Structural well-formedness of a [`ReclaimImage`], matching [`ReclaimQueue::wf`].
    pub closed spec fn spec_wf(self) -> bool {
        &&& spec_wf_core(
            self.live_procs@,
            self.windows@,
            self.window_waiters@,
            self.pending@,
        )
        &&& spec_wf_overruns(self.live_procs@, self.overruns@)
        &&& spec_wf_reclaimable(self.reclaimable_epochs@)
        &&& spec_wf_demands(self.pending@, self.overruns@, self.demands@)
        &&& spec_wf_no_self_demand(self.pending@, self.demands@)
    }
}

fn check_owner_live(
    live_procs: &Vec<(ProcId, DeploymentId, EpochId)>,
    owner: WindowOwner,
) -> (res: bool)
    ensures
        res == owner_live(live_procs@, owner),
{
    match owner {
        WindowOwner::TransferServer => true,
        WindowOwner::Proc(p) => {
            let mut i: usize = 0;
            while i < live_procs.len()
                invariant
                    owner == WindowOwner::Proc(p),
                    0 <= i <= live_procs@.len(),
                    forall|k: int| 0 <= k < i ==> live_procs@[k].0 != p,
                decreases live_procs@.len() - i,
            {
                if live_procs[i].0 == p {
                    proof {
                        assert(live_procs@[i as int].0 == p);
                    }
                    return true;
                }
                i += 1;
            }
            false
        }
    }
}

fn check_targets_has(
    targets: &Vec<(DeploymentId, EpochId)>,
    d: DeploymentId,
    e: EpochId,
) -> (res: bool)
    ensures
        res == targets_has(targets@, d, e),
{
    let mut i: usize = 0;
    while i < targets.len()
        invariant
            0 <= i <= targets@.len(),
            forall|k: int| 0 <= k < i ==> targets@[k] != (d, e),
        decreases targets@.len() - i,
    {
        if targets[i].0 == d && targets[i].1 == e {
            return true;
        }
        i += 1;
    }
    false
}

fn check_targets_unique(targets: &Vec<(DeploymentId, EpochId)>) -> (res: bool)
    ensures
        res == targets_unique(targets@),
{
    let mut i: usize = 0;
    while i < targets.len()
        invariant
            0 <= i <= targets@.len(),
            forall|a: int, b: int| 0 <= a < i && a < b < targets@.len() ==> targets@[a] != targets@[b],
        decreases targets@.len() - i,
    {
        let mut j: usize = i + 1;
        while j < targets.len()
            invariant
                0 <= i < targets@.len(),
                i < j <= targets@.len(),
                forall|a: int, b: int| 0 <= a < i && a < b < targets@.len() ==> targets@[a] != targets@[b],
                forall|b: int| i < b < j ==> targets@[i as int] != targets@[b],
            decreases targets@.len() - j,
        {
            if targets[i].0 == targets[j].0 && targets[i].1 == targets[j].1 {
                return false;
            }
            j += 1;
        }
        i += 1;
    }
    true
}

fn check_target_monotone(
    self_dep: Option<DeploymentId>,
    self_ep: Option<EpochId>,
    allow_self: bool,
    tgt: (DeploymentId, EpochId),
) -> (res: bool)
    ensures
        res == target_monotone(self_dep, self_ep, allow_self, tgt),
{
    match (self_dep, self_ep) {
        (Some(d), Some(e)) => {
            if tgt.0 == d {
                if e > 0 {
                    if allow_self {
                        tgt.1 <= e
                    } else {
                        tgt.1 < e
                    }
                } else {
                    allow_self || tgt.1 > 0
                }
            } else {
                true
            }
        }
        _ => true,
    }
}

fn check_targets_monotone(
    targets: &Vec<(DeploymentId, EpochId)>,
    self_dep: Option<DeploymentId>,
    self_ep: Option<EpochId>,
    allow_self: bool,
) -> (res: bool)
    ensures
        res == targets_monotone(targets@, self_dep, self_ep, allow_self),
{
    let mut i: usize = 0;
    while i < targets.len()
        invariant
            0 <= i <= targets@.len(),
            forall|k: int|
                0 <= k < i ==> target_monotone(self_dep, self_ep, allow_self, #[trigger] targets@[k]),
        decreases targets@.len() - i,
    {
        if !check_target_monotone(self_dep, self_ep, allow_self, targets[i]) {
            return false;
        }
        i += 1;
    }
    true
}

fn check_wf_windows(
    live_procs: &Vec<(ProcId, DeploymentId, EpochId)>,
    windows: &Vec<(LocationId, WindowOwner, u64)>,
    window_waiters: &Vec<(LocationId, Vec<(WindowOwner, u64)>)>,
) -> (res: bool)
    ensures
        res == spec_wf_windows(live_procs@, windows@, window_waiters@),
{
    // 1. Unique live ProcIds.
    let mut i: usize = 0;
    while i < live_procs.len()
        invariant
            0 <= i <= live_procs@.len(),
            forall|a: int, b: int| 0 <= a < i && a < b < live_procs@.len() ==> live_procs@[a].0 != live_procs@[b].0,
        decreases live_procs@.len() - i,
    {
        let mut j: usize = i + 1;
        while j < live_procs.len()
            invariant
                0 <= i < live_procs@.len(),
                i < j <= live_procs@.len(),
                forall|a: int, b: int| 0 <= a < i && a < b < live_procs@.len() ==> live_procs@[a].0 != live_procs@[b].0,
                forall|b: int| i < b < j ==> live_procs@[i as int].0 != live_procs@[b].0,
            decreases live_procs@.len() - j,
        {
            if live_procs[i].0 == live_procs[j].0 {
                return false;
            }
            j += 1;
        }
        i += 1;
    }

    // 2. Unique GPU window holders, each live.
    let mut i: usize = 0;
    while i < windows.len()
        invariant
            0 <= i <= windows@.len(),
            forall|a: int, b: int| 0 <= a < i && a < b < windows@.len() ==> windows@[a].0 != windows@[b].0,
            forall|a: int| 0 <= a < i ==> owner_live(live_procs@, windows@[a].1),
        decreases windows@.len() - i,
    {
        if !check_owner_live(live_procs, windows[i].1) {
            return false;
        }
        let mut j: usize = i + 1;
        while j < windows.len()
            invariant
                0 <= i < windows@.len(),
                i < j <= windows@.len(),
                forall|a: int, b: int| 0 <= a < i && a < b < windows@.len() ==> windows@[a].0 != windows@[b].0,
                forall|a: int| 0 <= a < i ==> owner_live(live_procs@, windows@[a].1),
                owner_live(live_procs@, windows@[i as int].1),
                forall|b: int| i < b < j ==> windows@[i as int].0 != windows@[b].0,
            decreases windows@.len() - j,
        {
            if windows[i].0 == windows[j].0 {
                return false;
            }
            j += 1;
        }
        i += 1;
    }

    // 3. Per-GPU window waiters: unique GPUs, non-empty, backed by active window, distinct live
    //    waiters never duplicating the active holder.
    let mut i: usize = 0;
    while i < window_waiters.len()
        invariant
            0 <= i <= window_waiters@.len(),
            forall|a: int, b: int| 0 <= a < live_procs@.len() && a < b < live_procs@.len() ==> live_procs@[a].0 != live_procs@[b].0,
            forall|a: int, b: int| 0 <= a < windows@.len() && a < b < windows@.len() ==> windows@[a].0 != windows@[b].0,
            forall|a: int| 0 <= a < windows@.len() ==> owner_live(live_procs@, windows@[a].1),
            forall|a: int, b: int|
                0 <= a < i && a < b < window_waiters@.len() ==> window_waiters@[a].0 != window_waiters@[b].0,
            forall|k: int| 0 <= k < i ==> {
                let entry = #[trigger] window_waiters@[k];
                let gpu = entry.0;
                let q = entry.1@;
                &&& q.len() > 0
                &&& windows_has(windows@, gpu)
                &&& (forall|a: int, b: int| 0 <= a < b < q.len() ==> q[a].0 != q[b].0)
                &&& (forall|a: int| 0 <= a < q.len() ==> owner_live(live_procs@, q[a].0))
                &&& (forall|w: int, a: int|
                    0 <= w < windows@.len() && windows@[w].0 == gpu && 0 <= a < q.len()
                        ==> windows@[w].1 != q[a].0)
            },
        decreases window_waiters@.len() - i,
    {
        let gpu = window_waiters[i].0;
        let q = &window_waiters[i].1;
        if q.len() == 0 {
            return false;
        }
        let mut j: usize = i + 1;
        while j < window_waiters.len()
            invariant
                0 <= i < window_waiters@.len(),
                i < j <= window_waiters@.len(),
                gpu == window_waiters@[i as int].0,
                forall|b: int| i < b < j ==> window_waiters@[i as int].0 != window_waiters@[b].0,
            decreases window_waiters@.len() - j,
        {
            if window_waiters[j].0 == gpu {
                return false;
            }
            j += 1;
        }
        // Locate active window holder on `gpu`.
        let mut w_found: Option<usize> = None;
        let mut w: usize = 0;
        while w < windows.len() && w_found.is_none()
            invariant
                0 <= w <= windows@.len(),
                match w_found {
                    Some(wi) => 0 <= wi < windows@.len() && windows@[wi as int].0 == gpu,
                    None => forall|k: int| 0 <= k < w ==> windows@[k].0 != gpu,
                },
            decreases windows@.len() - w,
        {
            if windows[w].0 == gpu {
                w_found = Some(w);
            }
            w += 1;
        }
        let w_idx = match w_found {
            Some(wi) => wi,
            None => {
                proof {
                    let _ = window_waiters@[i as int];
                    assert(!windows_has(windows@, gpu));
                }
                return false;
            }
        };
        let holder = windows[w_idx].1;
        let mut a: usize = 0;
        while a < q.len()
            invariant
                0 <= i < window_waiters@.len(),
                gpu == window_waiters@[i as int].0,
                q@ == window_waiters@[i as int].1@,
                0 <= w_idx < windows@.len(),
                windows@[w_idx as int].0 == gpu,
                holder == windows@[w_idx as int].1,
                0 <= a <= q@.len(),
                forall|x: int, y: int| 0 <= x < a && x < y < q@.len() ==> q@[x].0 != q@[y].0,
                forall|x: int| 0 <= x < a ==> owner_live(live_procs@, q@[x].0),
                forall|x: int| 0 <= x < a ==> holder != q@[x].0,
            decreases q@.len() - a,
        {
            if !check_owner_live(live_procs, q[a].0) || owner_eq(holder, q[a].0) {
                proof {
                    let _ = window_waiters@[i as int];
                    assert(window_waiters@[i as int].1@[a as int] == q@[a as int]);
                }
                return false;
            }
            let mut b: usize = a + 1;
            while b < q.len()
                invariant
                    0 <= i < window_waiters@.len(),
                    q@ == window_waiters@[i as int].1@,
                    0 <= a < q@.len(),
                    a < b <= q@.len(),
                    forall|x: int, y: int| 0 <= x < a && x < y < q@.len() ==> q@[x].0 != q@[y].0,
                    forall|y: int| a < y < b ==> q@[a as int].0 != q@[y].0,
                decreases q@.len() - b,
            {
                if owner_eq(q[a].0, q[b].0) {
                    proof {
                        let _ = window_waiters@[i as int];
                        assert(window_waiters@[i as int].1@[a as int].0 == window_waiters@[i as int].1@[b as int].0);
                    }
                    return false;
                }
                b += 1;
            }
            a += 1;
        }
        proof {
            assert(windows_has(windows@, gpu));
            assert forall|ww: int, qa: int|
                0 <= ww < windows@.len() && windows@[ww].0 == gpu && 0 <= qa < q@.len() implies
                    windows@[ww].1 != q@[qa].0 by {
                if ww < w_idx as int {
                    assert(windows@[ww].0 != windows@[w_idx as int].0);
                } else if ww > w_idx as int {
                    assert(windows@[w_idx as int].0 != windows@[ww].0);
                }
                assert(ww == w_idx as int);
            };
        }
        i += 1;
    }
    true
}

fn check_wf_pending(
    live_procs: &Vec<(ProcId, DeploymentId, EpochId)>,
    pending: &Vec<PendingEntry>,
) -> (res: bool)
    ensures
        res == (
            (forall|i: int, j: int| 0 <= i < j < pending@.len() ==> pending@[i].id != pending@[j].id)
            && (forall|i: int| 0 <= i < pending@.len() ==> {
                let entry = #[trigger] pending@[i];
                &&& (entry.targets@.len() > 0 ==> entry.bytes > 0)
                &&& owner_live(live_procs@, entry.requester)
                &&& targets_unique(entry.targets@)
                &&& targets_monotone(entry.targets@, entry.deployment, entry.epoch, false)
            })
        ),
{
    let mut i: usize = 0;
    while i < pending.len()
        invariant
            0 <= i <= pending@.len(),
            forall|a: int, b: int| 0 <= a < i && a < b < pending@.len() ==> pending@[a].id != pending@[b].id,
            forall|k: int| 0 <= k < i ==> {
                let entry = #[trigger] pending@[k];
                &&& (entry.targets@.len() > 0 ==> entry.bytes > 0)
                &&& owner_live(live_procs@, entry.requester)
                &&& targets_unique(entry.targets@)
                &&& targets_monotone(entry.targets@, entry.deployment, entry.epoch, false)
            },
        decreases pending@.len() - i,
    {
        let entry = &pending[i];
        if entry.targets.len() > 0 && entry.bytes == 0 {
            return false;
        }
        if !check_owner_live(live_procs, entry.requester)
            || !check_targets_unique(&entry.targets)
            || !check_targets_monotone(&entry.targets, entry.deployment, entry.epoch, false)
        {
            return false;
        }
        let mut j: usize = i + 1;
        while j < pending.len()
            invariant
                0 <= i < pending@.len(),
                i < j <= pending@.len(),
                forall|b: int| i < b < j ==> pending@[i as int].id != pending@[b].id,
            decreases pending@.len() - j,
        {
            if pending[i].id == pending[j].id {
                return false;
            }
            j += 1;
        }
        i += 1;
    }
    true
}

fn check_wf_overruns(
    live_procs: &Vec<(ProcId, DeploymentId, EpochId)>,
    overruns: &Vec<OverrunEntry>,
) -> (res: bool)
    ensures
        res == spec_wf_overruns(live_procs@, overruns@),
{
    let mut i: usize = 0;
    while i < overruns.len()
        invariant
            0 <= i <= overruns@.len(),
            forall|a: int, b: int|
                0 <= a < i && a < b < overruns@.len() ==>
                    (overruns@[a].owner, overruns@[a].gpu, overruns@[a].item)
                        != (overruns@[b].owner, overruns@[b].gpu, overruns@[b].item),
            forall|k: int| 0 <= k < i ==> {
                let ov = #[trigger] overruns@[k];
                &&& ov.bytes > 0
                &&& owner_live(live_procs@, ov.owner)
                &&& targets_unique(ov.targets@)
                &&& overrun_targets_monotone(live_procs@, ov.owner, ov.targets@)
            },
        decreases overruns@.len() - i,
    {
        let ov = &overruns[i];
        if ov.bytes == 0
            || !check_owner_live(live_procs, ov.owner)
            || !check_targets_unique(&ov.targets)
        {
            return false;
        }
        let mut pi: usize = 0;
        while pi < live_procs.len()
            invariant
                0 <= i < overruns@.len(),
                ov == overruns@[i as int],
                0 <= pi <= live_procs@.len(),
                forall|k: int|
                    0 <= k < pi && ov.owner == WindowOwner::Proc(live_procs@[k].0) ==>
                        targets_monotone(ov.targets@, Some(live_procs@[k].1), Some(live_procs@[k].2), true),
            decreases live_procs@.len() - pi,
        {
            if owner_eq(ov.owner, WindowOwner::Proc(live_procs[pi].0)) {
                if !check_targets_monotone(
                    &ov.targets,
                    Some(live_procs[pi].1),
                    Some(live_procs[pi].2),
                    true,
                ) {
                    proof {
                        let _ = overruns@[i as int];
                        assert(overruns@[i as int].owner == WindowOwner::Proc(live_procs@[pi as int].0));
                        assert(!overrun_targets_monotone(live_procs@, overruns@[i as int].owner, overruns@[i as int].targets@));
                    }
                    return false;
                }
            }
            pi += 1;
        }
        let mut j: usize = i + 1;
        while j < overruns.len()
            invariant
                0 <= i < overruns@.len(),
                i < j <= overruns@.len(),
                forall|b: int|
                    i < b < j ==>
                        (overruns@[i as int].owner, overruns@[i as int].gpu, overruns@[i as int].item)
                            != (overruns@[b].owner, overruns@[b].gpu, overruns@[b].item),
            decreases overruns@.len() - j,
        {
            if owner_eq(overruns[i].owner, overruns[j].owner)
                && overruns[i].gpu == overruns[j].gpu
                && overruns[i].item == overruns[j].item
            {
                return false;
            }
            j += 1;
        }
        i += 1;
    }
    true
}

fn check_wf_reclaimable(reclaimable: &Vec<(DeploymentId, EpochId)>) -> (res: bool)
    ensures
        res == spec_wf_reclaimable(reclaimable@),
{
    check_targets_unique(reclaimable)
}

fn check_demand_backed(
    pending: &Vec<PendingEntry>,
    overruns: &Vec<OverrunEntry>,
    gpu: LocationId,
    d: DeploymentId,
    e: EpochId,
) -> (res: bool)
    ensures
        res == demand_backed(pending@, overruns@, gpu, d, e),
{
    let mut pi: usize = 0;
    while pi < pending.len()
        invariant
            0 <= pi <= pending@.len(),
            forall|k: int|
                0 <= k < pi ==> !(pending@[k].gpu == gpu && targets_has(pending@[k].targets@, d, e)),
        decreases pending@.len() - pi,
    {
        if pending[pi].gpu == gpu && check_targets_has(&pending[pi].targets, d, e) {
            return true;
        }
        pi += 1;
    }
    let mut oi: usize = 0;
    while oi < overruns.len()
        invariant
            0 <= oi <= overruns@.len(),
            forall|k: int|
                0 <= k < pending@.len() ==> !(pending@[k].gpu == gpu && targets_has(pending@[k].targets@, d, e)),
            forall|k: int|
                0 <= k < oi ==> !(overruns@[k].gpu == gpu && targets_has(overruns@[k].targets@, d, e)),
        decreases overruns@.len() - oi,
    {
        if overruns[oi].gpu == gpu && check_targets_has(&overruns[oi].targets, d, e) {
            return true;
        }
        oi += 1;
    }
    false
}

fn check_demand_covers(
    demands: &Vec<ReclaimDemand>,
    gpu: LocationId,
    d: DeploymentId,
    e: EpochId,
    bytes: u64,
) -> (res: bool)
    ensures
        res == demand_covers(demands@, gpu, d, e, bytes),
{
    let mut di: usize = 0;
    while di < demands.len()
        invariant
            0 <= di <= demands@.len(),
            forall|k: int|
                0 <= k < di ==> !(demands@[k].gpu == gpu
                    && demands@[k].deployment == d
                    && demands@[k].epoch == e
                    && demands@[k].bytes >= bytes),
        decreases demands@.len() - di,
    {
        let dem = demands[di];
        if dem.gpu == gpu && dem.deployment == d && dem.epoch == e && dem.bytes >= bytes {
            return true;
        }
        di += 1;
    }
    false
}

fn check_wf_demands(
    pending: &Vec<PendingEntry>,
    overruns: &Vec<OverrunEntry>,
    demands: &Vec<ReclaimDemand>,
) -> (res: bool)
    ensures
        res == spec_wf_demands(pending@, overruns@, demands@),
{
    let mut i: usize = 0;
    while i < demands.len()
        invariant
            0 <= i <= demands@.len(),
            forall|a: int, b: int|
                0 <= a < i && a < b < demands@.len() ==>
                    (demands@[a].gpu, demands@[a].deployment, demands@[a].epoch)
                        != (demands@[b].gpu, demands@[b].deployment, demands@[b].epoch),
            forall|k: int| 0 <= k < i ==> {
                let dem = #[trigger] demands@[k];
                &&& dem.bytes > 0
                &&& demand_backed(pending@, overruns@, dem.gpu, dem.deployment, dem.epoch)
            },
        decreases demands@.len() - i,
    {
        let dem = demands[i];
        if dem.bytes == 0 || !check_demand_backed(pending, overruns, dem.gpu, dem.deployment, dem.epoch) {
            return false;
        }
        let mut j: usize = i + 1;
        while j < demands.len()
            invariant
                0 <= i < demands@.len(),
                i < j <= demands@.len(),
                forall|b: int|
                    i < b < j ==>
                        (demands@[i as int].gpu, demands@[i as int].deployment, demands@[i as int].epoch)
                            != (demands@[b].gpu, demands@[b].deployment, demands@[b].epoch),
            decreases demands@.len() - j,
        {
            if demands[i].gpu == demands[j].gpu
                && demands[i].deployment == demands[j].deployment
                && demands[i].epoch == demands[j].epoch
            {
                return false;
            }
            j += 1;
        }
        i += 1;
    }

    let mut pi: usize = 0;
    while pi < pending.len()
        invariant
            0 <= pi <= pending@.len(),
            forall|a: int, b: int|
                0 <= a < b < demands@.len() ==>
                    (demands@[a].gpu, demands@[a].deployment, demands@[a].epoch)
                        != (demands@[b].gpu, demands@[b].deployment, demands@[b].epoch),
            forall|k: int| 0 <= k < demands@.len() ==> {
                let dem = #[trigger] demands@[k];
                &&& dem.bytes > 0
                &&& demand_backed(pending@, overruns@, dem.gpu, dem.deployment, dem.epoch)
            },
            forall|p: int, ti: int|
                0 <= p < pi && 0 <= ti < pending@[p].targets@.len() ==> {
                    let tgt = #[trigger] pending@[p].targets@[ti];
                    demand_covers(demands@, pending@[p].gpu, tgt.0, tgt.1, pending@[p].bytes)
                },
        decreases pending@.len() - pi,
    {
        let mut ti: usize = 0;
        while ti < pending[pi].targets.len()
            invariant
                0 <= pi < pending@.len(),
                0 <= ti <= pending@[pi as int].targets@.len(),
                forall|k: int|
                    0 <= k < ti ==> {
                        let tgt = #[trigger] pending@[pi as int].targets@[k];
                        demand_covers(demands@, pending@[pi as int].gpu, tgt.0, tgt.1, pending@[pi as int].bytes)
                    },
            decreases pending@[pi as int].targets@.len() - ti,
        {
            let tgt = pending[pi].targets[ti];
            if !check_demand_covers(demands, pending[pi].gpu, tgt.0, tgt.1, pending[pi].bytes) {
                return false;
            }
            ti += 1;
        }
        pi += 1;
    }

    let mut oi: usize = 0;
    while oi < overruns.len()
        invariant
            0 <= oi <= overruns@.len(),
            forall|a: int, b: int|
                0 <= a < b < demands@.len() ==>
                    (demands@[a].gpu, demands@[a].deployment, demands@[a].epoch)
                        != (demands@[b].gpu, demands@[b].deployment, demands@[b].epoch),
            forall|k: int| 0 <= k < demands@.len() ==> {
                let dem = #[trigger] demands@[k];
                &&& dem.bytes > 0
                &&& demand_backed(pending@, overruns@, dem.gpu, dem.deployment, dem.epoch)
            },
            forall|p: int, ti: int|
                0 <= p < pending@.len() && 0 <= ti < pending@[p].targets@.len() ==> {
                    let tgt = #[trigger] pending@[p].targets@[ti];
                    demand_covers(demands@, pending@[p].gpu, tgt.0, tgt.1, pending@[p].bytes)
                },
            forall|o: int, ti: int|
                0 <= o < oi && 0 <= ti < overruns@[o].targets@.len() ==> {
                    let tgt = #[trigger] overruns@[o].targets@[ti];
                    demand_covers(demands@, overruns@[o].gpu, tgt.0, tgt.1, overruns@[o].bytes)
                },
        decreases overruns@.len() - oi,
    {
        let mut ti: usize = 0;
        while ti < overruns[oi].targets.len()
            invariant
                0 <= oi < overruns@.len(),
                0 <= ti <= overruns@[oi as int].targets@.len(),
                forall|k: int|
                    0 <= k < ti ==> {
                        let tgt = #[trigger] overruns@[oi as int].targets@[k];
                        demand_covers(demands@, overruns@[oi as int].gpu, tgt.0, tgt.1, overruns@[oi as int].bytes)
                    },
            decreases overruns@[oi as int].targets@.len() - ti,
        {
            let tgt = overruns[oi].targets[ti];
            if !check_demand_covers(demands, overruns[oi].gpu, tgt.0, tgt.1, overruns[oi].bytes) {
                return false;
            }
            ti += 1;
        }
        oi += 1;
    }
    true
}

fn check_wf_no_self_demand(
    pending: &Vec<PendingEntry>,
    demands: &Vec<ReclaimDemand>,
) -> (res: bool)
    ensures
        res == spec_wf_no_self_demand(pending@, demands@),
{
    let mut pi: usize = 0;
    while pi < pending.len()
        invariant
            0 <= pi <= pending@.len(),
            forall|p: int, di: int|
                0 <= p < pi && 0 <= di < demands@.len() ==>
                    !(pending@[p].gpu == demands@[di].gpu
                        && pending@[p].deployment == Some(demands@[di].deployment)
                        && pending@[p].epoch == Some(demands@[di].epoch)),
        decreases pending@.len() - pi,
    {
        if let (Some(d), Some(e)) = (pending[pi].deployment, pending[pi].epoch) {
            let gpu = pending[pi].gpu;
            let mut di: usize = 0;
            while di < demands.len()
                invariant
                    0 <= pi < pending@.len(),
                    pending@[pi as int].gpu == gpu,
                    pending@[pi as int].deployment == Some(d),
                    pending@[pi as int].epoch == Some(e),
                    0 <= di <= demands@.len(),
                    forall|k: int|
                        0 <= k < di ==> !(pending@[pi as int].gpu == demands@[k].gpu
                            && pending@[pi as int].deployment == Some(demands@[k].deployment)
                            && pending@[pi as int].epoch == Some(demands@[k].epoch)),
                decreases demands@.len() - di,
            {
                if demands[di].gpu == gpu && demands[di].deployment == d && demands[di].epoch == e {
                    return false;
                }
                di += 1;
            }
        }
        pi += 1;
    }
    true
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
        &&& self.outputs.wf()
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
            outputs: FifoQueue::new(),
        }
    }

    /// Whether no GPU window is held or waited on, and no pending request, overrun residual, or
    /// standing reclaim demand remains active.
    pub closed spec fn spec_quiescent(&self) -> bool {
        self.windows@.len() == 0
            && self.window_waiters@.len() == 0
            && self.pending@.len() == 0
            && self.overruns@.len() == 0
            && self.demands@.len() == 0
    }

    /// Whether no GPU window is held or waited on, and no pending request, overrun residual, or
    /// standing reclaim demand remains active (`Handover.tla` quiescence check).
    pub fn is_quiescent(&self) -> (res: bool)
        requires
            self.wf(),
        ensures
            res == self.spec_quiescent(),
    {
        self.windows.is_empty()
            && self.window_waiters.is_empty()
            && self.pending.is_empty()
            && self.overruns.is_empty()
            && self.demands.is_empty()
    }

    /// Whether `self` has the same live state tables as `image`.
    pub closed spec fn spec_matches_image(&self, image: ReclaimImage) -> bool {
        &&& image.live_procs@ == self.live_procs@
        &&& image.windows@ == self.windows@
        &&& image.window_waiters@.len() == self.window_waiters@.len()
        &&& (forall|i: int| 0 <= i < image.window_waiters@.len() ==>
            (#[trigger] image.window_waiters@[i]).0 == self.window_waiters@[i].0
            && image.window_waiters@[i].1@ == self.window_waiters@[i].1@)
        &&& image.pending@.len() == self.pending@.len()
        &&& (forall|i: int| 0 <= i < image.pending@.len() ==> {
            let a = #[trigger] image.pending@[i];
            let b = self.pending@[i];
            a.id == b.id
                && a.requester == b.requester
                && a.gpu == b.gpu
                && a.deployment == b.deployment
                && a.epoch == b.epoch
                && a.bytes == b.bytes
                && a.targets@ == b.targets@
        })
        &&& image.overruns@.len() == self.overruns@.len()
        &&& (forall|i: int| 0 <= i < image.overruns@.len() ==> {
            let a = #[trigger] image.overruns@[i];
            let b = self.overruns@[i];
            a.owner == b.owner
                && a.gpu == b.gpu
                && a.item == b.item
                && a.bytes == b.bytes
                && a.targets@ == b.targets@
        })
        &&& image.reclaimable_epochs@ == self.reclaimable_epochs@
        &&& image.demands@ == self.demands@
    }

    /// Snapshots all live state of `self` into a plain [`ReclaimImage`] for lossless `exec`
    /// handover (excluding queued outputs).
    pub fn image(&self) -> (res: ReclaimImage)
        requires
            self.wf(),
        ensures
            self.spec_matches_image(res),
            res.spec_wf(),
    {
        let live_procs = copy_vec(&self.live_procs);
        let windows = copy_vec(&self.windows);
        let mut window_waiters: Vec<(LocationId, Vec<(WindowOwner, u64)>)> = Vec::new();
        let mut wi: usize = 0;
        while wi < self.window_waiters.len()
            invariant
                0 <= wi <= self.window_waiters@.len(),
                window_waiters@.len() == wi,
                forall|k: int| 0 <= k < wi ==>
                    (#[trigger] window_waiters@[k]).0 == self.window_waiters@[k].0
                    && window_waiters@[k].1@ == self.window_waiters@[k].1@,
            decreases self.window_waiters@.len() - wi,
        {
            window_waiters.push((self.window_waiters[wi].0, copy_vec(&self.window_waiters[wi].1)));
            wi += 1;
        }
        let mut pending: Vec<PendingEntry> = Vec::new();
        let mut pi: usize = 0;
        while pi < self.pending.len()
            invariant
                0 <= pi <= self.pending@.len(),
                pending@.len() == pi,
                forall|k: int| 0 <= k < pi ==> {
                    let a = #[trigger] pending@[k];
                    let b = self.pending@[k];
                    a.id == b.id
                        && a.requester == b.requester
                        && a.gpu == b.gpu
                        && a.deployment == b.deployment
                        && a.epoch == b.epoch
                        && a.bytes == b.bytes
                        && a.targets@ == b.targets@
                },
            decreases self.pending@.len() - pi,
        {
            let e = &self.pending[pi];
            pending.push(PendingEntry {
                id: e.id,
                requester: e.requester,
                gpu: e.gpu,
                deployment: e.deployment,
                epoch: e.epoch,
                bytes: e.bytes,
                targets: copy_vec(&e.targets),
            });
            pi += 1;
        }
        let mut overruns: Vec<OverrunEntry> = Vec::new();
        let mut oi: usize = 0;
        while oi < self.overruns.len()
            invariant
                0 <= oi <= self.overruns@.len(),
                overruns@.len() == oi,
                forall|k: int| 0 <= k < oi ==> {
                    let a = #[trigger] overruns@[k];
                    let b = self.overruns@[k];
                    a.owner == b.owner
                        && a.gpu == b.gpu
                        && a.item == b.item
                        && a.bytes == b.bytes
                        && a.targets@ == b.targets@
                },
            decreases self.overruns@.len() - oi,
        {
            let o = &self.overruns[oi];
            overruns.push(OverrunEntry {
                owner: o.owner,
                gpu: o.gpu,
                item: o.item,
                bytes: o.bytes,
                targets: copy_vec(&o.targets),
            });
            oi += 1;
        }
        let reclaimable_epochs = copy_vec(&self.reclaimable_epochs);
        let demands = copy_vec(&self.demands);
        let res = ReclaimImage {
            live_procs,
            windows,
            window_waiters,
            pending,
            overruns,
            reclaimable_epochs,
            demands,
        };
        proof {
            assert(spec_wf_windows(res.live_procs@, res.windows@, res.window_waiters@)) by {
                assert forall|i: int| 0 <= i < res.window_waiters@.len() implies {
                    let entry = #[trigger] res.window_waiters@[i];
                    let gpu = entry.0;
                    let q = entry.1@;
                    &&& q.len() > 0
                    &&& windows_has(res.windows@, gpu)
                    &&& (forall|a: int, b: int| 0 <= a < b < q.len() ==> q[a].0 != q[b].0)
                    &&& (forall|a: int| 0 <= a < q.len() ==> owner_live(res.live_procs@, q[a].0))
                    &&& (forall|w: int, a: int|
                        0 <= w < res.windows@.len() && res.windows@[w].0 == gpu && 0 <= a < q.len()
                            ==> res.windows@[w].1 != q[a].0)
                } by {
                    let orig = self.window_waiters@[i];
                    assert(res.window_waiters@[i].0 == orig.0);
                    assert(res.window_waiters@[i].1@ == orig.1@);
                };
            };
            assert(spec_wf_core(res.live_procs@, res.windows@, res.window_waiters@, res.pending@)) by {
                assert forall|i: int| 0 <= i < res.pending@.len() implies {
                    let entry = #[trigger] res.pending@[i];
                    &&& (entry.targets@.len() > 0 ==> entry.bytes > 0)
                    &&& owner_live(res.live_procs@, entry.requester)
                    &&& targets_unique(entry.targets@)
                    &&& targets_monotone(entry.targets@, entry.deployment, entry.epoch, false)
                } by {
                    let orig = self.pending@[i];
                    assert(res.pending@[i].targets@ == orig.targets@);
                };
            };
            assert(spec_wf_overruns(res.live_procs@, res.overruns@)) by {
                assert forall|i: int| 0 <= i < res.overruns@.len() implies {
                    let ov = #[trigger] res.overruns@[i];
                    &&& ov.bytes > 0
                    &&& owner_live(res.live_procs@, ov.owner)
                    &&& targets_unique(ov.targets@)
                    &&& overrun_targets_monotone(res.live_procs@, ov.owner, ov.targets@)
                } by {
                    let orig = self.overruns@[i];
                    assert(res.overruns@[i].targets@ == orig.targets@);
                };
            };
            assert(spec_wf_demands(res.pending@, res.overruns@, res.demands@)) by {
                assert forall|i: int| 0 <= i < res.demands@.len() implies {
                    let dem = #[trigger] res.demands@[i];
                    &&& dem.bytes > 0
                    &&& demand_backed(res.pending@, res.overruns@, dem.gpu, dem.deployment, dem.epoch)
                } by {
                    let orig = self.demands@[i];
                    assert(demand_backed(self.pending@, self.overruns@, orig.gpu, orig.deployment, orig.epoch));
                    if exists|pi: int| 0 <= pi < self.pending@.len()
                        && self.pending@[pi].gpu == orig.gpu
                        && targets_has(self.pending@[pi].targets@, orig.deployment, orig.epoch)
                    {
                        let pi = choose|pi: int| 0 <= pi < self.pending@.len()
                            && self.pending@[pi].gpu == orig.gpu
                            && targets_has(self.pending@[pi].targets@, orig.deployment, orig.epoch);
                        assert(res.pending@[pi].targets@ == self.pending@[pi].targets@);
                    } else {
                        let oi = choose|oi: int| 0 <= oi < self.overruns@.len()
                            && self.overruns@[oi].gpu == orig.gpu
                            && targets_has(self.overruns@[oi].targets@, orig.deployment, orig.epoch);
                        assert(res.overruns@[oi].targets@ == self.overruns@[oi].targets@);
                    }
                };
                assert forall|pi: int, ti: int|
                    0 <= pi < res.pending@.len() && 0 <= ti < res.pending@[pi].targets@.len() implies {
                        let tgt = #[trigger] res.pending@[pi].targets@[ti];
                        demand_covers(res.demands@, res.pending@[pi].gpu, tgt.0, tgt.1, res.pending@[pi].bytes)
                    } by {
                    assert(res.pending@[pi].targets@ == self.pending@[pi].targets@);
                    let tgt = self.pending@[pi].targets@[ti];
                    assert(demand_covers(self.demands@, self.pending@[pi].gpu, tgt.0, tgt.1, self.pending@[pi].bytes));
                };
                assert forall|oi: int, ti: int|
                    0 <= oi < res.overruns@.len() && 0 <= ti < res.overruns@[oi].targets@.len() implies {
                        let tgt = #[trigger] res.overruns@[oi].targets@[ti];
                        demand_covers(res.demands@, res.overruns@[oi].gpu, tgt.0, tgt.1, res.overruns@[oi].bytes)
                    } by {
                    assert(res.overruns@[oi].targets@ == self.overruns@[oi].targets@);
                    let tgt = self.overruns@[oi].targets@[ti];
                    assert(demand_covers(self.demands@, self.overruns@[oi].gpu, tgt.0, tgt.1, self.overruns@[oi].bytes));
                };
            };
        }
        res
    }

    /// Restores a [`ReclaimQueue`] from a plain [`ReclaimImage`] after verifying every invariant
    /// of [`Self::wf`], failing closed (`None`) on any corrupted or inconsistent image.
    pub fn restore(image: ReclaimImage) -> (res: Option<Self>)
        ensures
            res.is_some() <==> image.spec_wf(),
            match res {
                Some(q) => q.wf() && q.spec_matches_image(image),
                None => true,
            },
    {
        if !check_wf_windows(&image.live_procs, &image.windows, &image.window_waiters) {
            return None;
        }
        if !check_wf_pending(&image.live_procs, &image.pending) {
            return None;
        }
        if !check_wf_overruns(&image.live_procs, &image.overruns) {
            return None;
        }
        if !check_wf_reclaimable(&image.reclaimable_epochs) {
            return None;
        }
        if !check_wf_demands(&image.pending, &image.overruns, &image.demands) {
            return None;
        }
        if !check_wf_no_self_demand(&image.pending, &image.demands) {
            return None;
        }
        Some(Self {
            live_procs: image.live_procs,
            windows: image.windows,
            window_waiters: image.window_waiters,
            pending: image.pending,
            overruns: image.overruns,
            reclaimable_epochs: image.reclaimable_epochs,
            demands: image.demands,
            outputs: FifoQueue::new(),
        })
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

    /// Admission requests in queue order, including the epochs each
    /// request can reclaim from.
    pub fn pending(&self) -> &[PendingEntry] {
        self.pending.as_slice()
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

    /// Whether no GPU window or pending request is active (what a handover boundary requires).
    pub(crate) closed spec fn spec_boundary_quiescent(&self) -> bool {
        self.windows@.len() == 0
            && self.window_waiters@.len() == 0
            && self.pending@.len() == 0
    }

    /// Whether no GPU window or pending request is active (overruns and demands may cross).
    pub(crate) fn is_boundary_quiescent(&self) -> (res: bool)
        requires
            self.wf(),
        ensures
            res == self.spec_boundary_quiescent(),
    {
        self.windows.is_empty() && self.window_waiters.is_empty() && self.pending.is_empty()
    }

    /// Connected live processes `(proc_id, deployment, epoch)`.
    pub(crate) fn live_procs(&self) -> &[(ProcId, DeploymentId, EpochId)] {
        self.live_procs.as_slice()
    }

    /// Looks up `(deployment, epoch)` for a connected `proc_id`, if registered.
    pub(crate) fn live_proc_epoch(&self, proc_id: ProcId) -> Option<(DeploymentId, EpochId)>
        requires
            self.wf(),
    {
        if let Some(li) = self.find_live(proc_id) {
            let (_, dep, epoch) = self.live_procs[li];
            Some((dep, epoch))
        } else {
            None
        }
    }

    /// Number of queued outputs waiting to be popped.
    pub closed spec fn spec_output_len(&self) -> nat {
        self.outputs.view().len()
    }

    /// Whether `self` and `other` have identical queue state (ignoring pending outputs).
    pub closed spec fn spec_same_state(&self, other: Self) -> bool {
        &&& self.live_procs@ == other.live_procs@
        &&& self.windows@ == other.windows@
        &&& self.window_waiters@ == other.window_waiters@
        &&& self.pending@ == other.pending@
        &&& self.overruns@ == other.overruns@
        &&& self.reclaimable_epochs@ == other.reclaimable_epochs@
        &&& self.demands@ == other.demands@
    }

    /// Reflexivity of [`Self::spec_same_state`].
    pub proof fn lemma_same_state_refl(self)
        ensures
            self.spec_same_state(self),
    {
    }

    /// Transitivity of [`Self::spec_same_state`].
    pub proof fn lemma_same_state_trans(a: Self, b: Self, c: Self)
        requires
            a.spec_same_state(b),
            b.spec_same_state(c),
        ensures
            a.spec_same_state(c),
    {
    }

    /// Pops one queued output, decreasing [`Self::spec_output_len`] by one when `Some`
    /// while leaving all non-output queue state unchanged.
    pub(crate) fn pop_output(&mut self) -> (res: Option<ReclaimOutput>)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            final(self).spec_same_state(*old(self)),
            match res {
                Some(_) => final(self).spec_output_len() < old(self).spec_output_len(),
                None => final(self).spec_output_len() == 0,
            },
    {
        self.outputs.pop_front()
    }

    fn has_pending_on(&self, gpu: LocationId) -> (res: bool)
        ensures
            res <==> exists|i: int| 0 <= i < self.pending@.len() && self.pending@[i].gpu == gpu,
    {
        let mut i: usize = 0;
        while i < self.pending.len()
            invariant
                0 <= i <= self.pending@.len(),
                forall|j: int| 0 <= j < i ==> self.pending@[j].gpu != gpu,
            decreases self.pending@.len() - i,
        {
            if self.pending[i].gpu == gpu {
                return true;
            }
            i += 1;
        }
        false
    }

    fn overrun_targets(&self, gpu: LocationId, d: DeploymentId, e: EpochId) -> (res: bool)
        ensures
            res == overruns_target(self.overruns@, gpu, d, e),
    {
        let mut oi: usize = 0;
        while oi < self.overruns.len()
            invariant
                0 <= oi <= self.overruns@.len(),
                forall|k: int|
                    0 <= k < oi ==> !(self.overruns@[k].gpu == gpu && targets_has(self.overruns@[k].targets@, d, e)),
            decreases self.overruns@.len() - oi,
        {
            if self.overruns[oi].gpu == gpu {
                let mut ti: usize = 0;
                while ti < self.overruns[oi].targets.len()
                    invariant
                        0 <= oi < self.overruns@.len(),
                        self.overruns@[oi as int].gpu == gpu,
                        0 <= ti <= self.overruns@[oi as int].targets@.len(),
                        forall|k: int| 0 <= k < ti ==> self.overruns@[oi as int].targets@[k] != (d, e),
                    decreases self.overruns@[oi as int].targets@.len() - ti,
                {
                    let pair = self.overruns[oi].targets[ti];
                    if pair.0 == d && pair.1 == e {
                        proof {
                            assert(targets_has(self.overruns@[oi as int].targets@, d, e));
                        }
                        return true;
                    }
                    ti += 1;
                }
            }
            oi += 1;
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
            outputs_grew(old(self).outputs.view(), final(self).outputs.view()),
            forall|k: int|
                0 <= k < emitted_outputs(old(self).outputs.view(), final(self).outputs.view()).len() ==>
                    emitted_outputs(old(self).outputs.view(), final(self).outputs.view())[k] is RetryPending,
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
                outputs_grew(old(self).outputs.view(), self.outputs.view()),
                forall|k: int|
                    0 <= k < emitted_outputs(old(self).outputs.view(), self.outputs.view()).len() ==>
                        emitted_outputs(old(self).outputs.view(), self.outputs.view())[k] is RetryPending,
            decreases gpus@.len() - i,
        {
            let gpu = gpus[i];
            if self.has_pending_on(gpu) {
                let ghost mid = self.outputs.view();
                let out = ReclaimOutput::RetryPending { gpu };
                self.outputs.push_back(out);
                proof {
                    lemma_outputs_grew_push(old(self).outputs.view(), mid, out);
                }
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
            outputs_grew(old(self).outputs.view(), final(self).outputs.view()),
            forall|k: int|
                0 <= k < emitted_outputs(old(self).outputs.view(), final(self).outputs.view()).len() ==>
                    emitted_outputs(old(self).outputs.view(), final(self).outputs.view())[k] is SendReclaim,
            forall|li: int|
                0 <= li < final(self).live_procs@.len()
                && final(self).live_procs@[li].1 == d
                && final(self).live_procs@[li].2 == e ==>
                    emitted_outputs(old(self).outputs.view(), final(self).outputs.view()).contains(
                        ReclaimOutput::SendReclaim {
                            proc_id: final(self).live_procs@[li].0,
                            gpu,
                            deployment: d,
                            epoch: e,
                            bytes,
                        },
                    ),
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
                outputs_grew(old(self).outputs.view(), self.outputs.view()),
                forall|k: int|
                    0 <= k < emitted_outputs(old(self).outputs.view(), self.outputs.view()).len() ==>
                        emitted_outputs(old(self).outputs.view(), self.outputs.view())[k] is SendReclaim,
                forall|li: int|
                    0 <= li < i
                    && self.live_procs@[li].1 == d
                    && self.live_procs@[li].2 == e ==>
                        emitted_outputs(old(self).outputs.view(), self.outputs.view()).contains(
                            ReclaimOutput::SendReclaim {
                                proc_id: self.live_procs@[li].0,
                                gpu,
                                deployment: d,
                                epoch: e,
                                bytes,
                            },
                        ),
            decreases self.live_procs@.len() - i,
        {
            let (p, pd, pe) = self.live_procs[i];
            if pd == d && pe == e {
                let ghost mid = self.outputs.view();
                let out = ReclaimOutput::SendReclaim {
                    proc_id: p,
                    gpu,
                    deployment: d,
                    epoch: e,
                    bytes,
                };
                self.outputs.push_back(out);
                proof {
                    lemma_outputs_grew_push(old(self).outputs.view(), mid, out);
                    let em = emitted_outputs(old(self).outputs.view(), self.outputs.view());
                    assert(em[em.len() - 1] == out);
                    assert forall|li: int|
                        0 <= li < i + 1
                        && self.live_procs@[li].1 == d
                        && self.live_procs@[li].2 == e
                    implies em.contains(ReclaimOutput::SendReclaim {
                        proc_id: self.live_procs@[li].0,
                        gpu,
                        deployment: d,
                        epoch: e,
                        bytes,
                    }) by {
                        if li < i {
                            let prev_em = emitted_outputs(old(self).outputs.view(), mid);
                            let idx = choose|idx: int|
                                0 <= idx < prev_em.len()
                                && prev_em[idx] == ReclaimOutput::SendReclaim {
                                    proc_id: self.live_procs@[li].0,
                                    gpu,
                                    deployment: d,
                                    epoch: e,
                                    bytes,
                                };
                            assert(em[idx] == prev_em[idx]);
                        }
                    };
                }
            }
            i += 1;
        }
    }

    /// Notifies live processes for every non-exhausted standing demand in `self.demands` that was
    /// newly created or whose required `bytes` changed relative to `prev_demands`.
    fn emit_changed_demands(&mut self, prev_demands: &Vec<ReclaimDemand>)
        requires
            old(self).wf(),
            demands_unique(prev_demands@),
        ensures
            final(self).wf(),
            final(self).live_procs@ == old(self).live_procs@,
            final(self).windows@ == old(self).windows@,
            final(self).window_waiters@ == old(self).window_waiters@,
            final(self).pending@ == old(self).pending@,
            final(self).overruns@ == old(self).overruns@,
            final(self).reclaimable_epochs@ == old(self).reclaimable_epochs@,
            final(self).demands@ == old(self).demands@,
            outputs_grew(old(self).outputs.view(), final(self).outputs.view()),
            forall|k: int|
                0 <= k < emitted_outputs(old(self).outputs.view(), final(self).outputs.view()).len() ==>
                    emitted_outputs(old(self).outputs.view(), final(self).outputs.view())[k] is SendReclaim,
            changed_demands_notified(
                final(self).live_procs@,
                prev_demands@,
                final(self).demands@,
                emitted_outputs(old(self).outputs.view(), final(self).outputs.view()),
            ),
    {
        let mut di: usize = 0;
        while di < self.demands.len()
            invariant
                0 <= di <= self.demands@.len(),
                self.wf(),
                demands_unique(prev_demands@),
                self.live_procs@ == old(self).live_procs@,
                self.windows@ == old(self).windows@,
                self.window_waiters@ == old(self).window_waiters@,
                self.pending@ == old(self).pending@,
                self.overruns@ == old(self).overruns@,
                self.reclaimable_epochs@ == old(self).reclaimable_epochs@,
                self.demands@ == old(self).demands@,
                outputs_grew(old(self).outputs.view(), self.outputs.view()),
                forall|k: int|
                    0 <= k < emitted_outputs(old(self).outputs.view(), self.outputs.view()).len() ==>
                        emitted_outputs(old(self).outputs.view(), self.outputs.view())[k] is SendReclaim,
                forall|dj: int, li: int|
                    0 <= dj < di
                    && 0 <= li < self.live_procs@.len()
                    && !self.demands@[dj].exhausted
                    && demand_changed(prev_demands@, self.demands@[dj])
                    && self.live_procs@[li].1 == self.demands@[dj].deployment
                    && self.live_procs@[li].2 == self.demands@[dj].epoch ==>
                        emitted_outputs(old(self).outputs.view(), self.outputs.view()).contains(
                            ReclaimOutput::SendReclaim {
                                proc_id: self.live_procs@[li].0,
                                gpu: self.demands@[dj].gpu,
                                deployment: self.demands@[dj].deployment,
                                epoch: self.demands@[dj].epoch,
                                bytes: self.demands@[dj].bytes,
                            },
                        ),
            decreases self.demands@.len() - di,
        {
            let dem = self.demands[di];
            if !dem.exhausted {
                let mut changed = true;
                let mut oi: usize = 0;
                while oi < prev_demands.len() && changed
                    invariant
                        0 <= oi <= prev_demands@.len(),
                        demands_unique(prev_demands@),
                        changed ==> forall|k: int|
                            0 <= k < oi ==> !(prev_demands@[k].gpu == dem.gpu
                                && prev_demands@[k].deployment == dem.deployment
                                && prev_demands@[k].epoch == dem.epoch
                                && prev_demands@[k].bytes == dem.bytes),
                        !changed ==> exists|k: int|
                            0 <= k < prev_demands@.len()
                            && prev_demands@[k].gpu == dem.gpu
                            && prev_demands@[k].deployment == dem.deployment
                            && prev_demands@[k].epoch == dem.epoch
                            && prev_demands@[k].bytes == dem.bytes,
                    decreases prev_demands@.len() - oi,
                {
                    let old_d = prev_demands[oi];
                    if old_d.gpu == dem.gpu
                        && old_d.deployment == dem.deployment
                        && old_d.epoch == dem.epoch
                        && old_d.bytes == dem.bytes
                    {
                        changed = false;
                    }
                    oi += 1;
                }
                if changed {
                    let ghost mid = self.outputs.view();
                    self.emit_reclaim_to_epoch(dem.gpu, dem.deployment, dem.epoch, dem.bytes);
                    proof {
                        lemma_outputs_grew_trans(old(self).outputs.view(), mid, self.outputs.view());
                        let em = emitted_outputs(old(self).outputs.view(), self.outputs.view());
                        let prev_em = emitted_outputs(old(self).outputs.view(), mid);
                        let step_em = emitted_outputs(mid, self.outputs.view());
                        assert forall|dj: int, li: int|
                            0 <= dj < di + 1
                            && 0 <= li < self.live_procs@.len()
                            && !self.demands@[dj].exhausted
                            && demand_changed(prev_demands@, self.demands@[dj])
                            && self.live_procs@[li].1 == self.demands@[dj].deployment
                            && self.live_procs@[li].2 == self.demands@[dj].epoch
                        implies em.contains(ReclaimOutput::SendReclaim {
                            proc_id: self.live_procs@[li].0,
                            gpu: self.demands@[dj].gpu,
                            deployment: self.demands@[dj].deployment,
                            epoch: self.demands@[dj].epoch,
                            bytes: self.demands@[dj].bytes,
                        }) by {
                            let target = ReclaimOutput::SendReclaim {
                                proc_id: self.live_procs@[li].0,
                                gpu: self.demands@[dj].gpu,
                                deployment: self.demands@[dj].deployment,
                                epoch: self.demands@[dj].epoch,
                                bytes: self.demands@[dj].bytes,
                            };
                            if dj < di {
                                let idx = choose|idx: int| 0 <= idx < prev_em.len() && prev_em[idx] == target;
                                assert(em[idx] == target);
                            } else {
                                let idx = choose|idx: int| 0 <= idx < step_em.len() && step_em[idx] == target;
                                assert(em[prev_em.len() + idx] == target);
                            }
                        };
                    }
                } else {
                    proof {
                        let k = choose|k: int|
                            0 <= k < prev_demands@.len()
                            && prev_demands@[k].gpu == dem.gpu
                            && prev_demands@[k].deployment == dem.deployment
                            && prev_demands@[k].epoch == dem.epoch
                            && prev_demands@[k].bytes == dem.bytes;
                        assert(demands_has(prev_demands@, dem.gpu, dem.deployment, dem.epoch));
                        assert(!demand_changed(prev_demands@, dem)) by {
                            if exists|oj: int|
                                0 <= oj < prev_demands@.len()
                                && (#[trigger] prev_demands@[oj]).gpu == dem.gpu
                                && prev_demands@[oj].deployment == dem.deployment
                                && prev_demands@[oj].epoch == dem.epoch
                                && prev_demands@[oj].bytes != dem.bytes
                            {
                                let oj = choose|oj: int|
                                    0 <= oj < prev_demands@.len()
                                    && prev_demands@[oj].gpu == dem.gpu
                                    && prev_demands@[oj].deployment == dem.deployment
                                    && prev_demands@[oj].epoch == dem.epoch
                                    && prev_demands@[oj].bytes != dem.bytes;
                                assert(oj == k);
                            }
                        };
                    }
                }
            }
            di += 1;
        }
    }

    /// Inserts or raises one `(gpu, td, te) -> bytes` demand in `next` (with `exhausted: false`;
    /// exhaustion preservation runs once exact maxima are known in `rebuild_demands`).
    fn upsert_demand(
        next: &mut Vec<ReclaimDemand>,
        gpu: LocationId,
        td: DeploymentId,
        te: EpochId,
        bytes: u64,
    )
        requires
            bytes > 0,
            demands_unique(old(next)@),
            forall|a: int| 0 <= a < old(next)@.len() ==> (#[trigger] old(next)@[a]).bytes > 0 && !old(next)@[a].exhausted,
        ensures
            demands_unique(final(next)@),
            forall|a: int| 0 <= a < final(next)@.len() ==> (#[trigger] final(next)@[a]).bytes > 0 && !final(next)@[a].exhausted,
            // Every prior demand stays at the same index with same key and either unchanged or raised to `bytes`.
            final(next)@.len() >= old(next)@.len(),
            forall|a: int| 0 <= a < old(next)@.len() ==> {
                &&& final(next)@[a].gpu == old(next)@[a].gpu
                &&& final(next)@[a].deployment == old(next)@[a].deployment
                &&& final(next)@[a].epoch == old(next)@[a].epoch
                &&& final(next)@[a].bytes >= old(next)@[a].bytes
                &&& (final(next)@[a].bytes == old(next)@[a].bytes
                    || (final(next)@[a].gpu == gpu
                        && final(next)@[a].deployment == td
                        && final(next)@[a].epoch == te
                        && final(next)@[a].bytes == bytes))
            },
            // Any newly pushed demand is `(gpu, td, te, bytes, false)`.
            forall|a: int| old(next)@.len() <= a < final(next)@.len() ==> {
                &&& final(next)@[a].gpu == gpu
                &&& final(next)@[a].deployment == td
                &&& final(next)@[a].epoch == te
                &&& final(next)@[a].bytes == bytes
                &&& !final(next)@[a].exhausted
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
                    next.set(idx, ReclaimDemand { bytes, exhausted: false, ..old_dem });
                }
                proof {
                    assert(next@[idx as int].gpu == gpu);
                    assert(next@[idx as int].deployment == td);
                    assert(next@[idx as int].epoch == te);
                    assert(next@[idx as int].bytes >= bytes);
                }
            }
            None => {
                next.push(ReclaimDemand {
                    gpu,
                    deployment: td,
                    epoch: te,
                    bytes,
                    exhausted: false,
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
        gpu: LocationId,
        bytes: u64,
        targets: &Vec<(DeploymentId, EpochId)>,
    )
        requires
            bytes > 0,
            demands_unique(old(next)@),
            forall|a: int| 0 <= a < old(next)@.len() ==> (#[trigger] old(next)@[a]).bytes > 0 && !old(next)@[a].exhausted,
        ensures
            demands_unique(final(next)@),
            forall|a: int| 0 <= a < final(next)@.len() ==> (#[trigger] final(next)@[a]).bytes > 0 && !final(next)@[a].exhausted,
            final(next)@.len() >= old(next)@.len(),
            forall|a: int| 0 <= a < old(next)@.len() ==> {
                &&& final(next)@[a].gpu == old(next)@[a].gpu
                &&& final(next)@[a].deployment == old(next)@[a].deployment
                &&& final(next)@[a].epoch == old(next)@[a].epoch
                &&& final(next)@[a].bytes >= old(next)@[a].bytes
                &&& (final(next)@[a].bytes == old(next)@[a].bytes
                    || (final(next)@[a].gpu == gpu
                        && targets_has(targets@, final(next)@[a].deployment, final(next)@[a].epoch)
                        && final(next)@[a].bytes == bytes))
            },
            forall|a: int| old(next)@.len() <= a < final(next)@.len() ==> {
                let dem = #[trigger] final(next)@[a];
                &&& dem.gpu == gpu
                &&& dem.bytes == bytes
                &&& !dem.exhausted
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
                demands_unique(next@),
                forall|a: int| 0 <= a < next@.len() ==> (#[trigger] next@[a]).bytes > 0 && !next@[a].exhausted,
                next@.len() >= old(next)@.len(),
                forall|a: int| 0 <= a < old(next)@.len() ==> {
                    &&& (#[trigger] next@[a]).gpu == old(next)@[a].gpu
                    &&& next@[a].deployment == old(next)@[a].deployment
                    &&& next@[a].epoch == old(next)@[a].epoch
                    &&& next@[a].bytes >= old(next)@[a].bytes
                    &&& (next@[a].bytes == old(next)@[a].bytes
                        || (next@[a].gpu == gpu
                            && targets_has(targets@, next@[a].deployment, next@[a].epoch)
                            && next@[a].bytes == bytes))
                },
                forall|a: int| old(next)@.len() <= a < next@.len() ==> {
                    let dem = #[trigger] next@[a];
                    &&& dem.gpu == gpu
                    &&& dem.bytes == bytes
                    &&& !dem.exhausted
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
            Self::upsert_demand(next, gpu, td, te, bytes);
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

    /// Recomputes `self.demands` from `self.pending` and `self.overruns`, preserving `exhausted`
    /// only when the finalized maximum byte demand did not grow past the previously exhausted
    /// bound, and emits `LiftReclaim` for every removed demand.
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
            demands_unique(old(self).demands@),
            old(self).outputs.wf(),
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
            final(self).outputs.wf(),
            final(self).live_procs@ == old(self).live_procs@,
            final(self).windows@ == old(self).windows@,
            final(self).window_waiters@ == old(self).window_waiters@,
            final(self).pending@ == old(self).pending@,
            final(self).overruns@ == old(self).overruns@,
            final(self).reclaimable_epochs@ == old(self).reclaimable_epochs@,
            outputs_grew(old(self).outputs.view(), final(self).outputs.view()),
            forall|k: int|
                0 <= k < emitted_outputs(old(self).outputs.view(), final(self).outputs.view()).len() ==>
                    emitted_outputs(old(self).outputs.view(), final(self).outputs.view())[k] is LiftReclaim,
            lifted_demands_emitted(
                old(self).demands@,
                final(self).demands@,
                emitted_outputs(old(self).outputs.view(), final(self).outputs.view()),
            ),
            demand_exhausted_preserved(old(self).demands@, final(self).demands@),
            forall|a: int| 0 <= a < final(self).demands@.len() ==> {
                let dem = #[trigger] final(self).demands@[a];
                demand_backed_exact(
                    final(self).pending@,
                    final(self).overruns@,
                    dem.gpu,
                    dem.deployment,
                    dem.epoch,
                    dem.bytes,
                )
            },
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
                demands_unique(self.demands@),
                self.outputs.wf(),
                self.live_procs@ == old(self).live_procs@,
                self.windows@ == old(self).windows@,
                self.window_waiters@ == old(self).window_waiters@,
                self.pending@ == old(self).pending@,
                self.overruns@ == old(self).overruns@,
                self.reclaimable_epochs@ == old(self).reclaimable_epochs@,
                self.demands@ == old(self).demands@,
                self.outputs.view() == old(self).outputs.view(),
                demands_unique(next@),
                forall|a: int| 0 <= a < next@.len() ==> {
                    let dem = #[trigger] next@[a];
                    &&& dem.bytes > 0
                    &&& !dem.exhausted
                    &&& exists|k: int|
                        0 <= k < pi
                        && self.pending@[k].gpu == dem.gpu
                        && self.pending@[k].bytes == dem.bytes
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
                    self.pending[pi].gpu,
                    self.pending[pi].bytes,
                    &self.pending[pi].targets,
                );
            }
            proof {
                assert forall|a: int| 0 <= a < next@.len() implies {
                    let dem = #[trigger] next@[a];
                    &&& dem.bytes > 0
                    &&& !dem.exhausted
                    &&& exists|k: int|
                        0 <= k < pi + 1
                        && self.pending@[k].gpu == dem.gpu
                        && self.pending@[k].bytes == dem.bytes
                        && targets_has(self.pending@[k].targets@, dem.deployment, dem.epoch)
                } by {
                    if a < prev_next.len() {
                        if next@[a].bytes == prev_next[a].bytes {
                            let old_d = prev_next[a];
                            let k = choose|k: int|
                                0 <= k < pi
                                && self.pending@[k].gpu == old_d.gpu
                                && self.pending@[k].bytes == old_d.bytes
                                && targets_has(self.pending@[k].targets@, old_d.deployment, old_d.epoch);
                            assert(self.pending@[k].gpu == next@[a].gpu);
                        } else {
                            assert(self.pending@[pi as int].gpu == next@[a].gpu);
                            assert(self.pending@[pi as int].bytes == next@[a].bytes);
                        }
                    } else {
                        let dem = next@[a];
                        assert(self.pending@[pi as int].gpu == dem.gpu);
                        assert(self.pending@[pi as int].bytes == dem.bytes);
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
                demands_unique(self.demands@),
                self.outputs.wf(),
                self.live_procs@ == old(self).live_procs@,
                self.windows@ == old(self).windows@,
                self.window_waiters@ == old(self).window_waiters@,
                self.pending@ == old(self).pending@,
                self.overruns@ == old(self).overruns@,
                self.reclaimable_epochs@ == old(self).reclaimable_epochs@,
                self.demands@ == old(self).demands@,
                self.outputs.view() == old(self).outputs.view(),
                demands_unique(next@),
                forall|a: int| 0 <= a < next@.len() ==> {
                    let dem = #[trigger] next@[a];
                    &&& dem.bytes > 0
                    &&& !dem.exhausted
                    &&& demand_backed(self.pending@, self.overruns@, dem.gpu, dem.deployment, dem.epoch)
                    &&& demand_backed_exact(
                        self.pending@,
                        self.overruns@,
                        dem.gpu,
                        dem.deployment,
                        dem.epoch,
                        dem.bytes,
                    )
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
                self.overruns[oi].gpu,
                self.overruns[oi].bytes,
                &self.overruns[oi].targets,
            );
            proof {
                assert forall|a: int| 0 <= a < next@.len() implies {
                    let dem = #[trigger] next@[a];
                    &&& dem.bytes > 0
                    &&& !dem.exhausted
                    &&& demand_backed(self.pending@, self.overruns@, dem.gpu, dem.deployment, dem.epoch)
                    &&& demand_backed_exact(
                        self.pending@,
                        self.overruns@,
                        dem.gpu,
                        dem.deployment,
                        dem.epoch,
                        dem.bytes,
                    )
                } by {
                    if a < prev_next.len() {
                        if next@[a].bytes == prev_next[a].bytes {
                            let old_d = prev_next[a];
                            assert(demand_backed(
                                self.pending@,
                                self.overruns@,
                                old_d.gpu,
                                old_d.deployment,
                                old_d.epoch,
                            ));
                            assert(demand_backed_exact(
                                self.pending@,
                                self.overruns@,
                                old_d.gpu,
                                old_d.deployment,
                                old_d.epoch,
                                old_d.bytes,
                            ));
                            assert(next@[a].gpu == old_d.gpu);
                            assert(next@[a].deployment == old_d.deployment);
                            assert(next@[a].epoch == old_d.epoch);
                        } else {
                            let dem = next@[a];
                            assert(self.overruns@[oi as int].gpu == dem.gpu);
                            assert(self.overruns@[oi as int].bytes == dem.bytes);
                            assert(targets_has(
                                self.overruns@[oi as int].targets@,
                                dem.deployment,
                                dem.epoch,
                            ));
                        }
                    } else {
                        let dem = next@[a];
                        assert(self.overruns@[oi as int].gpu == dem.gpu);
                        assert(self.overruns@[oi as int].bytes == dem.bytes);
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

        // Step 1c: preserve `exhausted` from `self.demands` strictly after final max `bytes` are
        // computed, clearing `exhausted` whenever the finalized demand grew past the old bound.
        let ghost pre_ex_next = next@;
        let mut ni: usize = 0;
        while ni < next.len()
            invariant
                0 <= ni <= next@.len(),
                next@.len() == pre_ex_next.len(),
                demands_unique(self.demands@),
                spec_wf_demands(self.pending@, self.overruns@, pre_ex_next),
                forall|a: int| 0 <= a < pre_ex_next.len() ==> {
                    let pd = #[trigger] pre_ex_next[a];
                    demand_backed_exact(
                        self.pending@,
                        self.overruns@,
                        pd.gpu,
                        pd.deployment,
                        pd.epoch,
                        pd.bytes,
                    )
                },
                forall|a: int| 0 <= a < pre_ex_next.len() ==> {
                    &&& (#[trigger] next@[a]).gpu == pre_ex_next[a].gpu
                    &&& next@[a].deployment == pre_ex_next[a].deployment
                    &&& next@[a].epoch == pre_ex_next[a].epoch
                    &&& next@[a].bytes == pre_ex_next[a].bytes
                },
                forall|a: int| ni <= a < next@.len() ==> !(#[trigger] next@[a]).exhausted,
                forall|a: int| 0 <= a < ni ==> {
                    let dem = #[trigger] next@[a];
                    dem.exhausted <==> (exists|oj: int|
                        0 <= oj < self.demands@.len()
                        && (#[trigger] self.demands@[oj]).gpu == dem.gpu
                        && self.demands@[oj].deployment == dem.deployment
                        && self.demands@[oj].epoch == dem.epoch
                        && self.demands@[oj].exhausted
                        && dem.bytes <= self.demands@[oj].bytes)
                },
            decreases next@.len() - ni,
        {
            let cur = next[ni];
            if let Some(oj) = self.find_demand(cur.gpu, cur.deployment, cur.epoch) {
                let old_d = self.demands[oj];
                if old_d.exhausted && cur.bytes <= old_d.bytes {
                    next.set(ni, ReclaimDemand { exhausted: true, ..cur });
                } else {
                    proof {
                        if exists|ok: int|
                            0 <= ok < self.demands@.len()
                            && (#[trigger] self.demands@[ok]).gpu == cur.gpu
                            && self.demands@[ok].deployment == cur.deployment
                            && self.demands@[ok].epoch == cur.epoch
                            && self.demands@[ok].exhausted
                            && cur.bytes <= self.demands@[ok].bytes
                        {
                            let ok = choose|ok: int|
                                0 <= ok < self.demands@.len()
                                && self.demands@[ok].gpu == cur.gpu
                                && self.demands@[ok].deployment == cur.deployment
                                && self.demands@[ok].epoch == cur.epoch
                                && self.demands@[ok].exhausted
                                && cur.bytes <= self.demands@[ok].bytes;
                            assert(ok == oj as int);
                        }
                    }
                }
            }
            ni += 1;
        }
        proof {
            assert forall|a: int, b: int| 0 <= a < b < next@.len() implies
                (next@[a].gpu, next@[a].deployment, next@[a].epoch)
                    != (next@[b].gpu, next@[b].deployment, next@[b].epoch) by {
                assert(next@[a].gpu == pre_ex_next[a].gpu);
                assert(next@[b].gpu == pre_ex_next[b].gpu);
            };
            assert forall|a: int| 0 <= a < next@.len() implies {
                let dem = #[trigger] next@[a];
                &&& dem.bytes > 0
                &&& demand_backed(self.pending@, self.overruns@, dem.gpu, dem.deployment, dem.epoch)
                &&& demand_backed_exact(
                    self.pending@,
                    self.overruns@,
                    dem.gpu,
                    dem.deployment,
                    dem.epoch,
                    dem.bytes,
                )
            } by {
                assert(next@[a].gpu == pre_ex_next[a].gpu);
                assert(next@[a].bytes == pre_ex_next[a].bytes);
            };
            assert forall|k: int, ti: int|
                0 <= k < self.pending@.len() && 0 <= ti < self.pending@[k].targets@.len() implies {
                    let tgt = #[trigger] self.pending@[k].targets@[ti];
                    demand_covers(next@, self.pending@[k].gpu, tgt.0, tgt.1, self.pending@[k].bytes)
                } by {
                let tgt = self.pending@[k].targets@[ti];
                lemma_demand_covers_monotone(
                    pre_ex_next,
                    next@,
                    self.pending@[k].gpu,
                    tgt.0,
                    tgt.1,
                    self.pending@[k].bytes,
                );
            };
            assert forall|k: int, ti: int|
                0 <= k < self.overruns@.len() && 0 <= ti < self.overruns@[k].targets@.len() implies {
                    let tgt = #[trigger] self.overruns@[k].targets@[ti];
                    demand_covers(next@, self.overruns@[k].gpu, tgt.0, tgt.1, self.overruns@[k].bytes)
                } by {
                let tgt = self.overruns@[k].targets@[ti];
                lemma_demand_covers_monotone(
                    pre_ex_next,
                    next@,
                    self.overruns@[k].gpu,
                    tgt.0,
                    tgt.1,
                    self.overruns@[k].bytes,
                );
            };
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
            old(self).outputs.wf(),
        ensures
            final(self).wf(),
            final(self).live_procs@ == old(self).live_procs@,
            final(self).windows@ == old(self).windows@,
            final(self).window_waiters@ == old(self).window_waiters@,
            final(self).overruns@ == old(self).overruns@,
            final(self).reclaimable_epochs@ == old(self).reclaimable_epochs@,
            outputs_grew(old(self).outputs.view(), final(self).outputs.view()),
            lifted_demands_emitted(
                old(self).demands@,
                final(self).demands@,
                emitted_outputs(old(self).outputs.view(), final(self).outputs.view()),
            ),
            forall|pi: int|
                0 <= pi < old(self).pending@.len()
                && !pending_targeted(old(self).demands@, old(self).pending@[pi]) ==>
                    exists|ki: int| 0 <= ki < final(self).pending@.len()
                        && final(self).pending@[ki].id == old(self).pending@[pi].id
                        && final(self).pending@[ki].bytes == old(self).pending@[pi].bytes,
            forall|k: int|
                0 <= k < emitted_outputs(old(self).outputs.view(), final(self).outputs.view()).len() ==>
                    match #[trigger] emitted_outputs(old(self).outputs.view(), final(self).outputs.view())[k] {
                        ReclaimOutput::PendingRefused { id, .. } => exists|s: int|
                            0 <= s < old(self).pending@.len()
                            && old(self).pending@[s].id == id
                            && pending_targeted(old(self).demands@, old(self).pending@[s]),
                        _ => true,
                    },
    {
        let ghost prev_pending = self.pending@;
        let ghost prev_demands = self.demands@;
        let ghost prev_out = self.outputs.view();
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
                self.outputs.wf(),
                self.live_procs@ == old(self).live_procs@,
                self.windows@ == old(self).windows@,
                self.window_waiters@ == old(self).window_waiters@,
                self.pending@ == prev_pending,
                self.overruns@ == old(self).overruns@,
                self.reclaimable_epochs@ == old(self).reclaimable_epochs@,
                self.demands@ == prev_demands,
                outputs_grew(prev_out, self.outputs.view()),
                forall|k: int|
                    0 <= k < emitted_outputs(prev_out, self.outputs.view()).len() ==>
                        match #[trigger] emitted_outputs(prev_out, self.outputs.view())[k] {
                            ReclaimOutput::PendingRefused { id, .. } => exists|s: int|
                                0 <= s < prev_pending.len()
                                && prev_pending[s].id == id
                                && pending_targeted(prev_demands, prev_pending[s]),
                            _ => true,
                        },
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
                forall|s: int|
                    0 <= s < pi && !pending_targeted(prev_demands, prev_pending[s]) ==>
                        exists|ki: int| 0 <= ki < kept@.len()
                            && kept@[ki].id == prev_pending[s].id
                            && kept@[ki].bytes == prev_pending[s].bytes,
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
                let ghost mid_out = self.outputs.view();
                let out = ReclaimOutput::PendingRefused {
                    id: entry.id,
                    requester: entry.requester,
                    gpu: entry.gpu,
                    reason: ReclaimRefusal::NothingToReclaim,
                };
                self.outputs.push_back(out);
                proof {
                    lemma_outputs_grew_push(prev_out, mid_out, out);
                    assert(pending_targeted(prev_demands, prev_pending[pi as int]));
                }
            } else {
                let ghost prev_kept = kept@;
                let entry_targets = copy_vec(&entry.targets);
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
                    assert forall|s: int|
                        0 <= s < pi + 1 && !pending_targeted(prev_demands, prev_pending[s])
                    implies exists|ki: int| 0 <= ki < kept@.len()
                        && kept@[ki].id == prev_pending[s].id
                        && kept@[ki].bytes == prev_pending[s].bytes
                    by {
                        if s < pi {
                            let ki = choose|ki: int|
                                0 <= ki < prev_kept.len()
                                && prev_kept[ki].id == prev_pending[s].id
                                && prev_kept[ki].bytes == prev_pending[s].bytes;
                            assert(kept@[ki].id == prev_pending[s].id);
                        } else {
                            let last = (kept@.len() - 1) as int;
                            assert(kept@[last].id == prev_pending[s].id);
                            assert(kept@[last].bytes == prev_pending[s].bytes);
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
                assert forall|s: int|
                    0 <= s < prev_pending.len() && !pending_targeted(prev_demands, prev_pending[s])
                implies exists|ki: int| 0 <= ki < self.pending@.len()
                    && self.pending@[ki].id == prev_pending[s].id
                    && self.pending@[ki].bytes == prev_pending[s].bytes
                by {
                    assert(self.pending@[s].id == prev_pending[s].id);
                };
            }
            return;
        }
        let ghost after_evict_out = self.outputs.view();
        self.pending = kept;
        self.rebuild_demands();
        let ghost after_rebuild_out = self.outputs.view();
        proof {
            lemma_outputs_grew_trans(prev_out, after_evict_out, after_rebuild_out);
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
        proof {
            lemma_outputs_grew_trans(prev_out, after_rebuild_out, self.outputs.view());
            let em_all = emitted_outputs(prev_out, self.outputs.view());
            let em_ev = emitted_outputs(prev_out, after_evict_out);
            let em_rb = emitted_outputs(after_evict_out, after_rebuild_out);
            let em_rt = emitted_outputs(after_rebuild_out, self.outputs.view());
            assert(em_all =~= (em_ev + em_rb) + em_rt);
            assert forall|i: int|
                0 <= i < prev_demands.len()
                && !demands_has(self.demands@, prev_demands[i].gpu, prev_demands[i].deployment, prev_demands[i].epoch)
            implies em_all.contains(ReclaimOutput::LiftReclaim {
                gpu: prev_demands[i].gpu,
                deployment: prev_demands[i].deployment,
                epoch: prev_demands[i].epoch,
            }) by {
                let target = ReclaimOutput::LiftReclaim {
                    gpu: prev_demands[i].gpu,
                    deployment: prev_demands[i].deployment,
                    epoch: prev_demands[i].epoch,
                };
                let idx = choose|idx: int| 0 <= idx < em_rb.len() && em_rb[idx] == target;
                assert(em_all[em_ev.len() + idx] == target);
            };
            assert forall|k: int| 0 <= k < em_all.len() implies
                match #[trigger] em_all[k] {
                    ReclaimOutput::PendingRefused { id, .. } => exists|s: int|
                        0 <= s < prev_pending.len()
                        && prev_pending[s].id == id
                        && pending_targeted(prev_demands, prev_pending[s]),
                    _ => true,
                }
            by {
                if k < em_ev.len() {
                    assert(em_all[k] == em_ev[k]);
                } else if k < em_ev.len() + em_rb.len() {
                    assert(em_all[k] == em_rb[k - em_ev.len()]);
                } else {
                    assert(em_all[k] == em_rt[k - em_ev.len() - em_rb.len()]);
                }
            };
        }
    }

    fn emit_lifted_demands(&mut self, next: &Vec<ReclaimDemand>)
        requires
            old(self).outputs.wf(),
        ensures
            final(self).outputs.wf(),
            final(self).live_procs@ == old(self).live_procs@,
            final(self).windows@ == old(self).windows@,
            final(self).window_waiters@ == old(self).window_waiters@,
            final(self).pending@ == old(self).pending@,
            final(self).overruns@ == old(self).overruns@,
            final(self).reclaimable_epochs@ == old(self).reclaimable_epochs@,
            final(self).demands@ == old(self).demands@,
            outputs_grew(old(self).outputs.view(), final(self).outputs.view()),
            forall|k: int|
                0 <= k < emitted_outputs(old(self).outputs.view(), final(self).outputs.view()).len() ==>
                    emitted_outputs(old(self).outputs.view(), final(self).outputs.view())[k] is LiftReclaim,
            lifted_demands_emitted(
                old(self).demands@,
                next@,
                emitted_outputs(old(self).outputs.view(), final(self).outputs.view()),
            ),
    {
        let mut oi: usize = 0;
        while oi < self.demands.len()
            invariant
                0 <= oi <= self.demands@.len(),
                self.outputs.wf(),
                self.live_procs@ == old(self).live_procs@,
                self.windows@ == old(self).windows@,
                self.window_waiters@ == old(self).window_waiters@,
                self.pending@ == old(self).pending@,
                self.overruns@ == old(self).overruns@,
                self.reclaimable_epochs@ == old(self).reclaimable_epochs@,
                self.demands@ == old(self).demands@,
                outputs_grew(old(self).outputs.view(), self.outputs.view()),
                forall|k: int|
                    0 <= k < emitted_outputs(old(self).outputs.view(), self.outputs.view()).len() ==>
                        emitted_outputs(old(self).outputs.view(), self.outputs.view())[k] is LiftReclaim,
                forall|i: int|
                    0 <= i < oi
                    && !demands_has(next@, self.demands@[i].gpu, self.demands@[i].deployment, self.demands@[i].epoch) ==>
                        emitted_outputs(old(self).outputs.view(), self.outputs.view()).contains(
                            ReclaimOutput::LiftReclaim {
                                gpu: self.demands@[i].gpu,
                                deployment: self.demands@[i].deployment,
                                epoch: self.demands@[i].epoch,
                            },
                        ),
            decreases self.demands@.len() - oi,
        {
            let old_d = self.demands[oi];
            let mut still = false;
            let mut ni: usize = 0;
            while ni < next.len() && !still
                invariant
                    0 <= ni <= next@.len(),
                    !still ==> forall|j: int| 0 <= j < ni ==>
                        !(next@[j].gpu == old_d.gpu
                            && next@[j].deployment == old_d.deployment
                            && next@[j].epoch == old_d.epoch),
                    still ==> demands_has(next@, old_d.gpu, old_d.deployment, old_d.epoch),
                decreases next@.len() - ni,
            {
                if next[ni].gpu == old_d.gpu
                    && next[ni].deployment == old_d.deployment
                    && next[ni].epoch == old_d.epoch
                {
                    still = true;
                }
                ni += 1;
            }
            if !still {
                let ghost mid = self.outputs.view();
                let out = ReclaimOutput::LiftReclaim {
                    gpu: old_d.gpu,
                    deployment: old_d.deployment,
                    epoch: old_d.epoch,
                };
                self.outputs.push_back(out);
                proof {
                    lemma_outputs_grew_push(old(self).outputs.view(), mid, out);
                    let em = emitted_outputs(old(self).outputs.view(), self.outputs.view());
                    let prev_em = emitted_outputs(old(self).outputs.view(), mid);
                    assert(em[em.len() - 1] == out);
                    assert forall|i: int|
                        0 <= i < oi + 1
                        && !demands_has(next@, self.demands@[i].gpu, self.demands@[i].deployment, self.demands@[i].epoch)
                    implies em.contains(ReclaimOutput::LiftReclaim {
                        gpu: self.demands@[i].gpu,
                        deployment: self.demands@[i].deployment,
                        epoch: self.demands@[i].epoch,
                    }) by {
                        if i < oi {
                            let target = ReclaimOutput::LiftReclaim {
                                gpu: self.demands@[i].gpu,
                                deployment: self.demands@[i].deployment,
                                epoch: self.demands@[i].epoch,
                            };
                            let idx = choose|idx: int| 0 <= idx < prev_em.len() && prev_em[idx] == target;
                            assert(em[idx] == target);
                        }
                    };
                }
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
            final(self).live_procs@ == old(self).live_procs@,
            final(self).pending@ == old(self).pending@,
            final(self).overruns@ == old(self).overruns@,
            final(self).reclaimable_epochs@ == old(self).reclaimable_epochs@,
            final(self).demands@ == old(self).demands@,
            outputs_grew(old(self).outputs.view(), final(self).outputs.view()),
            ({
                let em = emitted_outputs(old(self).outputs.view(), final(self).outputs.view());
                &&& em.len() == 1
                &&& if !owner_live(old(self).live_procs@, owner) {
                    final(self).windows@ == old(self).windows@
                        && final(self).window_waiters@ == old(self).window_waiters@
                        && em[0] == ReclaimOutput::WindowRefused { owner, gpu, tag }
                } else if !windows_has(old(self).windows@, gpu) {
                    windows_has(final(self).windows@, gpu)
                        && em[0] == ReclaimOutput::WindowGranted { owner, gpu, tag }
                } else {
                    em[0] == ReclaimOutput::WindowQueued { owner, gpu, tag }
                        || (final(self).windows@ == old(self).windows@
                            && final(self).window_waiters@ == old(self).window_waiters@
                            && em[0] == ReclaimOutput::WindowRefused { owner, gpu, tag })
                }
            }),
    {
        let ghost pre_out = self.outputs.view();
        if !self.is_owner_live(owner) {
            let out = ReclaimOutput::WindowRefused { owner, gpu, tag };
            self.outputs.push_back(out);
            proof { lemma_outputs_grew_push(pre_out, pre_out, out); }
            return;
        }
        match self.find_window(gpu) {
            None => {
                // `gpu` has no window holder; by `wf`, `window_waiters` cannot hold `gpu` either.
                let ghost prev_wins = self.windows@;
                self.windows.push((gpu, owner, tag));
                let out = ReclaimOutput::WindowGranted { owner, gpu, tag };
                self.outputs.push_back(out);
                proof {
                    lemma_outputs_grew_push(pre_out, pre_out, out);
                    assert(self.windows@[self.windows@.len() - 1].0 == gpu);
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
                proof {
                    assert(windows_has(old(self).windows@, gpu)) by {
                        assert(old(self).windows@[w_idx as int].0 == gpu);
                    };
                }
                if owner_eq(self.windows[w_idx].1, owner) {
                    let out = ReclaimOutput::WindowRefused { owner, gpu, tag };
                    self.outputs.push_back(out);
                    proof { lemma_outputs_grew_push(pre_out, pre_out, out); }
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
                            let out = ReclaimOutput::WindowRefused { owner, gpu, tag };
                            self.outputs.push_back(out);
                            proof { lemma_outputs_grew_push(pre_out, pre_out, out); }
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
                        let out = ReclaimOutput::WindowQueued { owner, gpu, tag };
                        self.outputs.push_back(out);
                        proof {
                            lemma_outputs_grew_push(pre_out, pre_out, out);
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
                        let out = ReclaimOutput::WindowQueued { owner, gpu, tag };
                        self.outputs.push_back(out);
                        proof {
                            lemma_outputs_grew_push(pre_out, pre_out, out);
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
    spec fn waiter_in_queues(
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
            old(self).outputs.wf(),
            w_idx < old(self).windows@.len(),
            q_idx < old(self).window_waiters@.len(),
            old(self).window_waiters@[q_idx as int].0 == old(self).windows@[w_idx as int].0,
        ensures
            spec_wf_windows(final(self).live_procs@, final(self).windows@, final(self).window_waiters@),
            final(self).outputs.wf(),
            final(self).live_procs@ == old(self).live_procs@,
            final(self).pending@ == old(self).pending@,
            final(self).overruns@ == old(self).overruns@,
            final(self).reclaimable_epochs@ == old(self).reclaimable_epochs@,
            final(self).demands@ == old(self).demands@,
            outputs_grew(old(self).outputs.view(), final(self).outputs.view()),
            emitted_outputs(old(self).outputs.view(), final(self).outputs.view()) =~= seq![
                ReclaimOutput::WindowGranted {
                    owner: old(self).window_waiters@[q_idx as int].1@[0].0,
                    gpu: old(self).windows@[w_idx as int].0,
                    tag: old(self).window_waiters@[q_idx as int].1@[0].1,
                }
            ],
            windows_has(final(self).windows@, old(self).windows@[w_idx as int].0),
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
        let ghost pre_out = self.outputs.view();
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
        let out = ReclaimOutput::WindowGranted {
            owner: next_owner,
            gpu,
            tag: next_tag,
        };
        self.outputs.push_back(out);
        proof {
            lemma_outputs_grew_push(pre_out, pre_out, out);
            assert(self.windows@[self.windows@.len() - 1].0 == gpu);
            assert(old_waiters[q_idx as int].1@[0].0 == next_owner);
            assert(old_waiters[q_idx as int].1@[0].1 == next_tag);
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
            old(self).outputs.wf(),
            w_idx < old(self).windows@.len(),
            forall|j: int| 0 <= j < old(self).window_waiters@.len()
                ==> old(self).window_waiters@[j].0 != old(self).windows@[w_idx as int].0,
        ensures
            spec_wf_windows(final(self).live_procs@, final(self).windows@, final(self).window_waiters@),
            final(self).outputs.wf(),
            final(self).outputs.view() == old(self).outputs.view(),
            final(self).live_procs@ == old(self).live_procs@,
            final(self).pending@ == old(self).pending@,
            final(self).overruns@ == old(self).overruns@,
            final(self).reclaimable_epochs@ == old(self).reclaimable_epochs@,
            final(self).demands@ == old(self).demands@,
            !windows_has(final(self).windows@, old(self).windows@[w_idx as int].0),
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
            assert(!windows_has(self.windows@, gpu)) by {
                if exists|k: int| 0 <= k < self.windows@.len() && self.windows@[k].0 == gpu {
                    let k = choose|k: int| 0 <= k < self.windows@.len() && self.windows@[k].0 == gpu;
                    let src = if k < w_idx { k } else { k + 1 };
                    assert(src != w_idx as int);
                    assert(old_wins[src].0 == old_wins[w_idx as int].0);
                }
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
            old(self).outputs.wf(),
            w_idx < old(self).windows@.len(),
        ensures
            spec_wf_windows(final(self).live_procs@, final(self).windows@, final(self).window_waiters@),
            final(self).outputs.wf(),
            final(self).live_procs@ == old(self).live_procs@,
            final(self).pending@ == old(self).pending@,
            final(self).overruns@ == old(self).overruns@,
            final(self).reclaimable_epochs@ == old(self).reclaimable_epochs@,
            final(self).demands@ == old(self).demands@,
            outputs_grew(old(self).outputs.view(), final(self).outputs.view()),
            final(self).windows@.len() <= old(self).windows@.len(),
            final(self).windows@.len() + 1 >= old(self).windows@.len(),
            forall|a: int| 0 <= a < w_idx ==> final(self).windows@[a] == old(self).windows@[a],
            forall|a: int| w_idx <= a < old(self).windows@.len() - 1
                ==> final(self).windows@[a] == old(self).windows@[a + 1],
            ({
                let gpu = old(self).windows@[w_idx as int].0;
                let em = emitted_outputs(old(self).outputs.view(), final(self).outputs.view());
                if exists|q: int| 0 <= q < old(self).window_waiters@.len() && old(self).window_waiters@[q].0 == gpu {
                    windows_has(final(self).windows@, gpu)
                        && em.len() == 1
                        && em[0] is WindowGranted
                } else {
                    !windows_has(final(self).windows@, gpu)
                        && em.len() == 0
                }
            }),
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
            final(self).live_procs@ == old(self).live_procs@,
            final(self).pending@ == old(self).pending@,
            final(self).overruns@ == old(self).overruns@,
            final(self).reclaimable_epochs@ == old(self).reclaimable_epochs@,
            final(self).demands@ == old(self).demands@,
            outputs_grew(old(self).outputs.view(), final(self).outputs.view()),
            ({
                let em = emitted_outputs(old(self).outputs.view(), final(self).outputs.view());
                if exists|w: int| 0 <= w < old(self).windows@.len()
                    && old(self).windows@[w].0 == gpu
                    && old(self).windows@[w].1 == owner
                {
                    &&& em.len() >= 1
                    &&& em[0] == ReclaimOutput::WindowExited { owner, gpu }
                    &&& if exists|q: int| 0 <= q < old(self).window_waiters@.len()
                        && old(self).window_waiters@[q].0 == gpu
                    {
                        windows_has(final(self).windows@, gpu)
                            && em.len() == 2
                            && em[1] is WindowGranted
                    } else {
                        !windows_has(final(self).windows@, gpu)
                    }
                } else {
                    final(self).windows@ == old(self).windows@
                        && final(self).window_waiters@ == old(self).window_waiters@
                        && em =~= seq![ReclaimOutput::WindowRefused { owner, gpu, tag: 0 }]
                }
            }),
    {
        let ghost pre_out = self.outputs.view();
        let win = self.find_window(gpu);
        match win {
            Some(w_idx) if owner_eq(self.windows[w_idx].1, owner) => {
                let exit_out = ReclaimOutput::WindowExited { owner, gpu };
                self.outputs.push_back(exit_out);
                let ghost mid_out = self.outputs.view();
                proof {
                    lemma_outputs_grew_push(pre_out, pre_out, exit_out);
                    assert(old(self).windows@[w_idx as int].0 == gpu);
                    assert(old(self).windows@[w_idx as int].1 == owner);
                }
                self.release_window_at(w_idx);
                let ghost after_rel_out = self.outputs.view();
                proof {
                    lemma_outputs_grew_trans(pre_out, mid_out, after_rel_out);
                    assert(emitted_outputs(pre_out, mid_out) =~= seq![exit_out]);
                    assert(emitted_outputs(pre_out, after_rel_out) =~= seq![exit_out] + emitted_outputs(mid_out, after_rel_out));
                    assert(emitted_outputs(pre_out, after_rel_out)[0] == exit_out);
                }
                if self.find_window(gpu).is_none() && self.has_pending_on(gpu) {
                    let retry_out = ReclaimOutput::RetryPending { gpu };
                    self.outputs.push_back(retry_out);
                    proof {
                        lemma_outputs_grew_push(pre_out, after_rel_out, retry_out);
                        assert(emitted_outputs(pre_out, self.outputs.view())[0] == exit_out);
                    }
                }
            }
            _ => {
                proof {
                    if exists|w: int| 0 <= w < old(self).windows@.len()
                        && old(self).windows@[w].0 == gpu
                        && old(self).windows@[w].1 == owner
                    {
                        let w = choose|w: int| 0 <= w < old(self).windows@.len()
                            && old(self).windows@[w].0 == gpu
                            && old(self).windows@[w].1 == owner;
                        assert(windows_has(old(self).windows@, gpu));
                        match win {
                            Some(wi) => {
                                assert(wi as int == w);
                            }
                            None => {}
                        }
                    }
                }
                let out = ReclaimOutput::WindowRefused { owner, gpu, tag: 0 };
                self.outputs.push_back(out);
                proof {
                    lemma_outputs_grew_push(pre_out, pre_out, out);
                }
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
            outputs_grew(old(self).outputs.view(), final(self).outputs.view()),
            match drop_live {
                Some(p) => !live_contains(final(self).live_procs@, p),
                None => final(self).live_procs@ == old(self).live_procs@,
            },
            owner_purged(
                *old(self),
                *final(self),
                owner,
                emitted_outputs(old(self).outputs.view(), final(self).outputs.view()),
            ),
    {
        let ghost pre_out = self.outputs.view();
        let ghost pre_pending = self.pending@;
        // Step 1: strip `owner` from every GPU's window wait queue first so promoting waiters
        // cannot promote the departed `owner`.
        let mut new_waiters: Vec<(LocationId, Vec<(WindowOwner, u64)>)> = Vec::new();
        let mut qi: usize = 0;
        while qi < self.window_waiters.len()
            invariant
                0 <= qi <= self.window_waiters@.len(),
                self.wf(),
                self.outputs.view() == pre_out,
                self.pending@ == pre_pending,
                self.demands@ == old(self).demands@,
                self.reclaimable_epochs@ == old(self).reclaimable_epochs@,
                self.live_procs@ == old(self).live_procs@,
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
                self.pending@ == pre_pending,
                self.demands@ == old(self).demands@,
                self.reclaimable_epochs@ == old(self).reclaimable_epochs@,
                self.live_procs@ == old(self).live_procs@,
                outputs_grew(pre_out, self.outputs.view()),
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
                let ghost mid_out = self.outputs.view();
                self.release_window_at(wi);
                remaining -= 1;
                proof {
                    lemma_outputs_grew_trans(pre_out, mid_out, self.outputs.view());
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
                self.pending@ == pre_pending,
                self.demands@ == prev_demands,
                self.reclaimable_epochs@ == old(self).reclaimable_epochs@,
                self.live_procs@ == old(self).live_procs@,
                outputs_grew(pre_out, self.outputs.view()),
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
                forall|s: int|
                    0 <= s < pi && pre_pending[s].requester == owner ==>
                        emitted_outputs(pre_out, self.outputs.view()).contains(
                            ReclaimOutput::PendingRefused {
                                id: pre_pending[s].id,
                                requester: owner,
                                gpu: pre_pending[s].gpu,
                                reason: ReclaimRefusal::RequesterGone,
                            },
                        ),
            decreases self.pending@.len() - pi,
        {
            let entry = &self.pending[pi];
            if owner_eq(entry.requester, owner) {
                Self::push_unique_gpu(&mut touched_gpus, entry.gpu);
                let ghost mid_out = self.outputs.view();
                let out = ReclaimOutput::PendingRefused {
                    id: entry.id,
                    requester: entry.requester,
                    gpu: entry.gpu,
                    reason: ReclaimRefusal::RequesterGone,
                };
                self.outputs.push_back(out);
                proof {
                    lemma_outputs_grew_push(pre_out, mid_out, out);
                    let em = emitted_outputs(pre_out, self.outputs.view());
                    let prev_em = emitted_outputs(pre_out, mid_out);
                    assert(em[em.len() - 1] == out);
                    assert forall|s: int|
                        0 <= s < pi + 1 && pre_pending[s].requester == owner
                    implies em.contains(ReclaimOutput::PendingRefused {
                        id: pre_pending[s].id,
                        requester: owner,
                        gpu: pre_pending[s].gpu,
                        reason: ReclaimRefusal::RequesterGone,
                    }) by {
                        if s < pi {
                            let target = ReclaimOutput::PendingRefused {
                                id: pre_pending[s].id,
                                requester: owner,
                                gpu: pre_pending[s].gpu,
                                reason: ReclaimRefusal::RequesterGone,
                            };
                            let idx = choose|idx: int| 0 <= idx < prev_em.len() && prev_em[idx] == target;
                            assert(em[idx] == target);
                        }
                    };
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
                    targets: copy_vec(&entry.targets),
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
                let src_targets = copy_vec(&ov.targets);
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
        let ghost before_rb_out = self.outputs.view();
        self.rebuild_demands();
        let ghost after_rb_out = self.outputs.view();
        proof {
            lemma_outputs_grew_trans(pre_out, before_rb_out, after_rb_out);
            lemma_subset_preserves_no_self_demand(
                prev_demands,
                self.pending@,
                self.overruns@,
                self.demands@,
            );
        }
        self.emit_retry_for_nonempty(&touched_gpus);
        proof {
            lemma_outputs_grew_trans(pre_out, after_rb_out, self.outputs.view());
            let em_all = emitted_outputs(pre_out, self.outputs.view());
            let em_before = emitted_outputs(pre_out, before_rb_out);
            let em_rb = emitted_outputs(before_rb_out, after_rb_out);
            let em_rt = emitted_outputs(after_rb_out, self.outputs.view());
            assert(em_all =~= (em_before + em_rb) + em_rt);
            assert forall|s: int|
                0 <= s < pre_pending.len() && pre_pending[s].requester == owner
            implies em_all.contains(ReclaimOutput::PendingRefused {
                id: pre_pending[s].id,
                requester: owner,
                gpu: pre_pending[s].gpu,
                reason: ReclaimRefusal::RequesterGone,
            }) by {
                let target = ReclaimOutput::PendingRefused {
                    id: pre_pending[s].id,
                    requester: owner,
                    gpu: pre_pending[s].gpu,
                    reason: ReclaimRefusal::RequesterGone,
                };
                let idx = choose|idx: int| 0 <= idx < em_before.len() && em_before[idx] == target;
                assert(em_all[idx] == target);
            };
            assert forall|i: int|
                0 <= i < prev_demands.len()
                && !demands_has(self.demands@, prev_demands[i].gpu, prev_demands[i].deployment, prev_demands[i].epoch)
            implies em_all.contains(ReclaimOutput::LiftReclaim {
                gpu: prev_demands[i].gpu,
                deployment: prev_demands[i].deployment,
                epoch: prev_demands[i].epoch,
            }) by {
                let target = ReclaimOutput::LiftReclaim {
                    gpu: prev_demands[i].gpu,
                    deployment: prev_demands[i].deployment,
                    epoch: prev_demands[i].epoch,
                };
                let idx = choose|idx: int| 0 <= idx < em_rb.len() && em_rb[idx] == target;
                assert(em_all[em_before.len() + idx] == target);
            };
        }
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
                    pair.0 == d
                        && if e > 0 {
                            if allow_self { pair.1 > e } else { pair.1 >= e }
                        } else {
                            !allow_self && pair.1 == 0
                        }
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
            reclaimable ==> reclaimable_has(final(self).reclaimable_epochs@, deployment, epoch),
            !reclaimable ==> final(self).reclaimable_epochs@ == old(self).reclaimable_epochs@,
            live_contains(final(self).live_procs@, proc_id),
            final(self).windows@ == old(self).windows@,
            final(self).window_waiters@ == old(self).window_waiters@,
            final(self).pending@ == old(self).pending@,
            final(self).overruns@ == old(self).overruns@,
            final(self).demands@ == old(self).demands@,
            outputs_grew(old(self).outputs.view(), final(self).outputs.view()),
            live_contains(old(self).live_procs@, proc_id) ==> (
                final(self).live_procs@ == old(self).live_procs@
                    && emitted_outputs(old(self).outputs.view(), final(self).outputs.view()).len() == 0
            ),
            !live_contains(old(self).live_procs@, proc_id) ==> forall|di: int|
                0 <= di < old(self).demands@.len()
                && old(self).demands@[di].deployment == deployment
                && old(self).demands@[di].epoch == epoch
                && !old(self).demands@[di].exhausted ==>
                    emitted_outputs(old(self).outputs.view(), final(self).outputs.view()).contains(
                        ReclaimOutput::SendReclaim {
                            proc_id,
                            gpu: old(self).demands@[di].gpu,
                            deployment,
                            epoch,
                            bytes: old(self).demands@[di].bytes,
                        },
                    ),
    {
        if reclaimable && self.find_reclaimable(deployment, epoch).is_none() {
            self.reclaimable_epochs.push((deployment, epoch));
            proof {
                assert(self.reclaimable_epochs@[self.reclaimable_epochs@.len() - 1] == (deployment, epoch));
            }
        }
        if self.find_live(proc_id).is_some() {
            return;
        }
        let ghost prev_live = self.live_procs@;
        let ghost pre_out = self.outputs.view();
        self.live_procs.push((proc_id, deployment, epoch));
        proof {
            assert(self.live_procs@[self.live_procs@.len() - 1].0 == proc_id);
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
                reclaimable ==> reclaimable_has(self.reclaimable_epochs@, deployment, epoch),
                !reclaimable ==> self.reclaimable_epochs@ == old(self).reclaimable_epochs@,
                live_contains(self.live_procs@, proc_id),
                self.windows@ == old(self).windows@,
                self.window_waiters@ == old(self).window_waiters@,
                self.pending@ == old(self).pending@,
                self.overruns@ == old(self).overruns@,
                self.demands@ == old(self).demands@,
                outputs_grew(pre_out, self.outputs.view()),
                forall|di: int|
                    0 <= di < i
                    && self.demands@[di].deployment == deployment
                    && self.demands@[di].epoch == epoch
                    && !self.demands@[di].exhausted ==>
                        emitted_outputs(pre_out, self.outputs.view()).contains(
                            ReclaimOutput::SendReclaim {
                                proc_id,
                                gpu: self.demands@[di].gpu,
                                deployment,
                                epoch,
                                bytes: self.demands@[di].bytes,
                            },
                        ),
            decreases self.demands@.len() - i,
        {
            let dem = self.demands[i];
            if dem.deployment == deployment && dem.epoch == epoch && !dem.exhausted {
                let ghost mid = self.outputs.view();
                let out = ReclaimOutput::SendReclaim {
                    proc_id,
                    gpu: dem.gpu,
                    deployment,
                    epoch,
                    bytes: dem.bytes,
                };
                self.outputs.push_back(out);
                proof {
                    lemma_outputs_grew_push(pre_out, mid, out);
                    let em = emitted_outputs(pre_out, self.outputs.view());
                    let prev_em = emitted_outputs(pre_out, mid);
                    assert(em[em.len() - 1] == out);
                    assert forall|di: int|
                        0 <= di < i + 1
                        && self.demands@[di].deployment == deployment
                        && self.demands@[di].epoch == epoch
                        && !self.demands@[di].exhausted
                    implies em.contains(ReclaimOutput::SendReclaim {
                        proc_id,
                        gpu: self.demands@[di].gpu,
                        deployment,
                        epoch,
                        bytes: self.demands@[di].bytes,
                    }) by {
                        if di < i {
                            let target = ReclaimOutput::SendReclaim {
                                proc_id,
                                gpu: self.demands@[di].gpu,
                                deployment,
                                epoch,
                                bytes: self.demands@[di].bytes,
                            };
                            let idx = choose|idx: int| 0 <= idx < prev_em.len() && prev_em[idx] == target;
                            assert(em[idx] == target);
                        }
                    };
                }
            }
            i += 1;
        }
    }

    fn do_epoch_retired(&mut self, deployment: DeploymentId, epoch: EpochId)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            !reclaimable_has(final(self).reclaimable_epochs@, deployment, epoch),
            final(self).live_procs@ == old(self).live_procs@,
            final(self).windows@ == old(self).windows@,
            final(self).window_waiters@ == old(self).window_waiters@,
            final(self).pending@ == old(self).pending@,
            final(self).overruns@ == old(self).overruns@,
            final(self).demands@ == old(self).demands@,
            final(self).outputs.view() == old(self).outputs.view(),
    {
        if let Some(idx) = self.find_reclaimable(deployment, epoch) {
            let ghost prev_rec = self.reclaimable_epochs@;
            let _ = self.reclaimable_epochs.remove(idx);
            proof {
                assert(!reclaimable_has(self.reclaimable_epochs@, deployment, epoch)) by {
                    if exists|j: int| 0 <= j < self.reclaimable_epochs@.len()
                        && self.reclaimable_epochs@[j] == (deployment, epoch)
                    {
                        let j = choose|j: int| 0 <= j < self.reclaimable_epochs@.len()
                            && self.reclaimable_epochs@[j] == (deployment, epoch);
                        let src = if j < idx { j } else { j + 1 };
                        assert(src != idx as int);
                        assert(prev_rec[src] == prev_rec[idx as int]);
                    }
                };
            }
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
            final(self).live_procs@ == old(self).live_procs@,
            final(self).windows@ == old(self).windows@,
            final(self).window_waiters@ == old(self).window_waiters@,
            final(self).reclaimable_epochs@ == old(self).reclaimable_epochs@,
            outputs_grew(old(self).outputs.view(), final(self).outputs.view()),
            bytes == 0 ==> (
                !overruns_has(final(self).overruns@, owner, gpu, item)
                    && final(self).pending@ == old(self).pending@
                    && lifted_demands_emitted(
                        old(self).demands@,
                        final(self).demands@,
                        emitted_outputs(old(self).outputs.view(), final(self).outputs.view()),
                    )
            ),
            bytes > 0 && !owner_live(old(self).live_procs@, owner) ==> (
                final(self).pending@ == old(self).pending@
                    && final(self).overruns@ == old(self).overruns@
                    && final(self).demands@ == old(self).demands@
                    && final(self).outputs.view() == old(self).outputs.view()
            ),
            bytes > 0 && owner_live(old(self).live_procs@, owner) ==> (
                overruns_has(final(self).overruns@, owner, gpu, item)
                    && lifted_demands_emitted(
                        old(self).demands@,
                        final(self).demands@,
                        emitted_outputs(old(self).outputs.view(), final(self).outputs.view()),
                    )
                    && changed_demands_notified(
                        final(self).live_procs@,
                        old(self).demands@,
                        final(self).demands@,
                        emitted_outputs(old(self).outputs.view(), final(self).outputs.view()),
                    )
            ),
    {
        let ghost pre_out = self.outputs.view();
        if bytes == 0 {
            let Some(oi) = self.find_overrun(owner, gpu, item) else {
                return;
            };
            let ghost prev_demands = self.demands@;
            let ghost prev_pending = self.pending@;
            let ghost prev_overruns = self.overruns@;
            let _ = self.overruns.remove(oi);
            self.rebuild_demands();
            let ghost after_rb_out = self.outputs.view();
            proof {
                assert(!overruns_has(self.overruns@, owner, gpu, item)) by {
                    if exists|j: int| 0 <= j < self.overruns@.len()
                        && self.overruns@[j].owner == owner
                        && self.overruns@[j].gpu == gpu
                        && self.overruns@[j].item == item
                    {
                        let j = choose|j: int| 0 <= j < self.overruns@.len()
                            && self.overruns@[j].owner == owner
                            && self.overruns@[j].gpu == gpu
                            && self.overruns@[j].item == item;
                        let src = if j < oi { j } else { j + 1 };
                        assert(src != oi as int);
                        assert((prev_overruns[src].owner, prev_overruns[src].gpu, prev_overruns[src].item)
                            == (prev_overruns[oi as int].owner, prev_overruns[oi as int].gpu, prev_overruns[oi as int].item));
                    }
                };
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
                let retry_out = ReclaimOutput::RetryPending { gpu };
                self.outputs.push_back(retry_out);
                proof {
                    lemma_outputs_grew_push(pre_out, after_rb_out, retry_out);
                    let em_all = emitted_outputs(pre_out, self.outputs.view());
                    let em_rb = emitted_outputs(pre_out, after_rb_out);
                    assert forall|i: int|
                        0 <= i < prev_demands.len()
                        && !demands_has(self.demands@, prev_demands[i].gpu, prev_demands[i].deployment, prev_demands[i].epoch)
                    implies em_all.contains(ReclaimOutput::LiftReclaim {
                        gpu: prev_demands[i].gpu,
                        deployment: prev_demands[i].deployment,
                        epoch: prev_demands[i].epoch,
                    }) by {
                        let target = ReclaimOutput::LiftReclaim {
                            gpu: prev_demands[i].gpu,
                            deployment: prev_demands[i].deployment,
                            epoch: prev_demands[i].epoch,
                        };
                        let idx = choose|idx: int| 0 <= idx < em_rb.len() && em_rb[idx] == target;
                        assert(em_all[idx] == target);
                    };
                }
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
        let prev_demands = copy_vec(&self.demands);
        match self.find_overrun(owner, gpu, item) {
            Some(oi) => {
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
                    assert(self.overruns@[oi as int].owner == owner
                        && self.overruns@[oi as int].gpu == gpu
                        && self.overruns@[oi as int].item == item);
                    assert forall|a: int, b: int| 0 <= a < b < self.overruns@.len() implies
                        (self.overruns@[a].owner, self.overruns@[a].gpu, self.overruns@[a].item)
                            != (self.overruns@[b].owner, self.overruns@[b].gpu, self.overruns@[b].item) by {
                        assert((self.overruns@[a].owner, self.overruns@[a].gpu, self.overruns@[a].item)
                            == (prev_ov[a].owner, prev_ov[a].gpu, prev_ov[a].item));
                        assert((self.overruns@[b].owner, self.overruns@[b].gpu, self.overruns@[b].item)
                            == (prev_ov[b].owner, prev_ov[b].gpu, prev_ov[b].item));
                    };
                }
            }
            None => {
                self.overruns.push(OverrunEntry {
                    owner,
                    gpu,
                    item,
                    bytes,
                    targets,
                });
                proof {
                    let last = (self.overruns@.len() - 1) as int;
                    assert(self.overruns@[last].owner == owner
                        && self.overruns@[last].gpu == gpu
                        && self.overruns@[last].item == item);
                }
            }
        }
        self.rebuild_demands();
        let ghost mid_demands = self.demands@;
        let ghost after_rb_out = self.outputs.view();
        self.evict_targeted_pending();
        let ghost after_ev_out = self.outputs.view();
        self.emit_changed_demands(&prev_demands);
        proof {
            lemma_outputs_grew_trans(pre_out, after_rb_out, after_ev_out);
            lemma_outputs_grew_trans(pre_out, after_ev_out, self.outputs.view());
            let em_rb = emitted_outputs(pre_out, after_rb_out);
            let em_ev = emitted_outputs(after_rb_out, after_ev_out);
            let em_ch = emitted_outputs(after_ev_out, self.outputs.view());
            let em_all = emitted_outputs(pre_out, self.outputs.view());
            lemma_lifted_demands_trans(prev_demands@, mid_demands, self.demands@, em_rb, em_ev, em_all);
            assert forall|di: int, li: int|
                0 <= di < self.demands@.len()
                && 0 <= li < self.live_procs@.len()
                && !self.demands@[di].exhausted
                && demand_changed(prev_demands@, self.demands@[di])
                && self.live_procs@[li].1 == self.demands@[di].deployment
                && self.live_procs@[li].2 == self.demands@[di].epoch
            implies em_all.contains(ReclaimOutput::SendReclaim {
                proc_id: self.live_procs@[li].0,
                gpu: self.demands@[di].gpu,
                deployment: self.demands@[di].deployment,
                epoch: self.demands@[di].epoch,
                bytes: self.demands@[di].bytes,
            }) by {
                let target = ReclaimOutput::SendReclaim {
                    proc_id: self.live_procs@[li].0,
                    gpu: self.demands@[di].gpu,
                    deployment: self.demands@[di].deployment,
                    epoch: self.demands@[di].epoch,
                    bytes: self.demands@[di].bytes,
                };
                assert(em_ch.contains(target));
            };
        }
    }

    fn do_enqueue_zero_shortfall(
        &mut self,
        id: PendingId,
        requester: WindowOwner,
        gpu: LocationId,
        deployment: Option<DeploymentId>,
        epoch: Option<EpochId>,
    )
        requires
            old(self).wf(),
            owner_live(old(self).live_procs@, requester),
            !pending_has(old(self).pending@, id),
            match (deployment, epoch) {
                (Some(d), Some(e)) => !demands_has(old(self).demands@, gpu, d, e),
                _ => true,
            },
        ensures
            final(self).wf(),
            final(self).live_procs@ == old(self).live_procs@,
            final(self).windows@ == old(self).windows@,
            final(self).window_waiters@ == old(self).window_waiters@,
            final(self).overruns@ == old(self).overruns@,
            final(self).reclaimable_epochs@ == old(self).reclaimable_epochs@,
            final(self).demands@ == old(self).demands@,
            pending_has(final(self).pending@, id),
            outputs_grew(old(self).outputs.view(), final(self).outputs.view()),
            emitted_outputs(old(self).outputs.view(), final(self).outputs.view())
                =~= seq![ReclaimOutput::PendingQueued { id, gpu }],
            lifted_demands_emitted(
                old(self).demands@,
                final(self).demands@,
                emitted_outputs(old(self).outputs.view(), final(self).outputs.view()),
            ),
            changed_demands_notified(
                final(self).live_procs@,
                old(self).demands@,
                final(self).demands@,
                emitted_outputs(old(self).outputs.view(), final(self).outputs.view()),
            ),
    {
        let ghost pre_out = self.outputs.view();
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
        let out = ReclaimOutput::PendingQueued { id, gpu };
        self.outputs.push_back(out);
        proof {
            lemma_outputs_grew_push(pre_out, pre_out, out);
            let em = emitted_outputs(pre_out, self.outputs.view());
            assert(em[0] == out);
            assert(self.pending@[self.pending@.len() - 1].id == id);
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
            assert forall|di: int| 0 <= di < self.demands@.len() implies
                !demand_changed(old(self).demands@, self.demands@[di]) by {
                assert(demands_has(old(self).demands@, self.demands@[di].gpu, self.demands@[di].deployment, self.demands@[di].epoch)) by {
                    assert(old(self).demands@[di] == self.demands@[di]);
                };
                if exists|oj: int|
                    0 <= oj < old(self).demands@.len()
                    && (#[trigger] old(self).demands@[oj]).gpu == self.demands@[di].gpu
                    && old(self).demands@[oj].deployment == self.demands@[di].deployment
                    && old(self).demands@[oj].epoch == self.demands@[di].epoch
                    && old(self).demands@[oj].bytes != self.demands@[di].bytes
                {
                    let oj = choose|oj: int|
                        0 <= oj < old(self).demands@.len()
                        && old(self).demands@[oj].gpu == self.demands@[di].gpu
                        && old(self).demands@[oj].deployment == self.demands@[di].deployment
                        && old(self).demands@[oj].epoch == self.demands@[di].epoch
                        && old(self).demands@[oj].bytes != self.demands@[di].bytes;
                    assert(oj == di);
                }
            };
        }
    }

    fn do_enqueue(
        &mut self,
        id: PendingId,
        requester: WindowOwner,
        gpu: LocationId,
        scope: (Option<DeploymentId>, Option<EpochId>),
        bytes: u64,
        raw_targets: Vec<(DeploymentId, EpochId)>,
    )
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            final(self).live_procs@ == old(self).live_procs@,
            final(self).windows@ == old(self).windows@,
            final(self).window_waiters@ == old(self).window_waiters@,
            final(self).overruns@ == old(self).overruns@,
            final(self).reclaimable_epochs@ == old(self).reclaimable_epochs@,
            outputs_grew(old(self).outputs.view(), final(self).outputs.view()),
            ({
                let em = emitted_outputs(old(self).outputs.view(), final(self).outputs.view());
                ||| (
                    pending_has(final(self).pending@, id)
                        && em.contains(ReclaimOutput::PendingQueued { id, gpu })
                        && (forall|k: int| 0 <= k < em.len() ==> !output_refuses_id(em[k], id))
                        && lifted_demands_emitted(old(self).demands@, final(self).demands@, em)
                        && changed_demands_notified(
                            final(self).live_procs@,
                            old(self).demands@,
                            final(self).demands@,
                            em,
                        )
                )
                ||| (
                    final(self).pending@ == old(self).pending@
                        && final(self).demands@ == old(self).demands@
                        && em.len() == 1
                        && exists|r: ReclaimRefusal|
                            em[0] == ReclaimOutput::PendingRefused { id, requester, gpu, reason: r }
                )
            }),
    {
        let (deployment, epoch) = scope;
        let ghost pre_out = self.outputs.view();
        if !self.is_owner_live(requester) || self.find_pending(id).is_some() {
            let out = ReclaimOutput::PendingRefused {
                id,
                requester,
                gpu,
                reason: ReclaimRefusal::Invalid,
            };
            self.outputs.push_back(out);
            proof { lemma_outputs_grew_push(pre_out, pre_out, out); }
            return;
        }
        // Prevent circular wait: never enqueue a caller whose `(deployment, epoch)` is already
        // targeted by an active standing reclaim demand on `gpu`.
        if let (Some(d), Some(e)) = (deployment, epoch) {
            if self.find_demand(gpu, d, e).is_some() {
                let out = ReclaimOutput::PendingRefused {
                    id,
                    requester,
                    gpu,
                    reason: ReclaimRefusal::NothingToReclaim,
                };
                self.outputs.push_back(out);
                proof { lemma_outputs_grew_push(pre_out, pre_out, out); }
                return;
            }
        }
        if bytes == 0 {
            if raw_targets.len() > 0 {
                let out = ReclaimOutput::PendingRefused {
                    id,
                    requester,
                    gpu,
                    reason: ReclaimRefusal::Invalid,
                };
                self.outputs.push_back(out);
                proof { lemma_outputs_grew_push(pre_out, pre_out, out); }
                return;
            }
            self.do_enqueue_zero_shortfall(id, requester, gpu, deployment, epoch);
            proof {
                let em = emitted_outputs(pre_out, self.outputs.view());
                assert(em[0] == ReclaimOutput::PendingQueued { id, gpu });
                assert(em.contains(ReclaimOutput::PendingQueued { id, gpu }));
            }
            return;
        }
        let targets = Self::dedup_targets(&raw_targets, deployment, epoch, false);
        if targets.len() == 0 {
            let out = ReclaimOutput::PendingRefused {
                id,
                requester,
                gpu,
                reason: ReclaimRefusal::NothingToReclaim,
            };
            self.outputs.push_back(out);
            proof { lemma_outputs_grew_push(pre_out, pre_out, out); }
            return;
        }
        if self.all_targets_already_exhausted(gpu, bytes, &targets) {
            let out = ReclaimOutput::PendingRefused {
                id,
                requester,
                gpu,
                reason: ReclaimRefusal::Exhausted,
            };
            self.outputs.push_back(out);
            proof { lemma_outputs_grew_push(pre_out, pre_out, out); }
            return;
        }
        let prev_demands = copy_vec(&self.demands);
        let ghost prev_pending = self.pending@;
        self.pending.push(PendingEntry {
            id,
            requester,
            gpu,
            deployment,
            epoch,
            bytes,
            targets,
        });
        let ghost pushed_pending = self.pending@;
        let ghost new_idx = (self.pending@.len() - 1) as int;
        self.rebuild_demands();
        let ghost mid_demands = self.demands@;
        let ghost after_rb_out = self.outputs.view();
        proof {
            // The newly pushed entry cannot be targeted by `mid_demands` because no prior entry
            // targeted `(gpu, d, e)` and `targets_monotone(..., false)` forbids self-targeting
            // even at epoch 0.
            assert(!pending_targeted(mid_demands, pushed_pending[new_idx])) by {
                if let (Some(d), Some(e)) = (deployment, epoch) {
                    if demands_has(mid_demands, gpu, d, e) {
                        let di = choose|di: int|
                            0 <= di < mid_demands.len()
                            && mid_demands[di].gpu == gpu
                            && mid_demands[di].deployment == d
                            && mid_demands[di].epoch == e;
                        assert(demand_backed(pushed_pending, self.overruns@, gpu, d, e));
                        if exists|pi: int|
                            0 <= pi < pushed_pending.len()
                            && pushed_pending[pi].gpu == gpu
                            && targets_has(pushed_pending[pi].targets@, d, e)
                        {
                            let pi = choose|pi: int|
                                0 <= pi < pushed_pending.len()
                                && pushed_pending[pi].gpu == gpu
                                && targets_has(pushed_pending[pi].targets@, d, e);
                            let ti = choose|ti: int|
                                0 <= ti < pushed_pending[pi].targets@.len()
                                && pushed_pending[pi].targets@[ti] == (d, e);
                            if pi < prev_pending.len() {
                                assert(prev_pending[pi].targets@[ti] == (d, e));
                                assert(demand_covers(prev_demands@, gpu, d, e, prev_pending[pi].bytes));
                                assert(demands_has(prev_demands@, gpu, d, e));
                            } else {
                                assert(target_monotone(Some(d), Some(e), false, pushed_pending[new_idx].targets@[ti]));
                            }
                        } else {
                            let oi = choose|oi: int|
                                0 <= oi < self.overruns@.len()
                                && self.overruns@[oi].gpu == gpu
                                && targets_has(self.overruns@[oi].targets@, d, e);
                            let ti = choose|ti: int|
                                0 <= ti < self.overruns@[oi].targets@.len()
                                && self.overruns@[oi].targets@[ti] == (d, e);
                            assert(self.overruns@[oi].targets@[ti] == (d, e));
                            assert(demand_covers(prev_demands@, gpu, d, e, self.overruns@[oi].bytes));
                            assert(demands_has(prev_demands@, gpu, d, e));
                        }
                    }
                }
            };
        }
        self.evict_targeted_pending();
        let ghost after_ev_out = self.outputs.view();
        let q_out = ReclaimOutput::PendingQueued { id, gpu };
        self.outputs.push_back(q_out);
        let ghost after_q_out = self.outputs.view();
        self.emit_changed_demands(&prev_demands);
        proof {
            lemma_outputs_grew_trans(pre_out, after_rb_out, after_ev_out);
            lemma_outputs_grew_push(pre_out, after_ev_out, q_out);
            lemma_outputs_grew_trans(pre_out, after_q_out, self.outputs.view());
            let em_rb = emitted_outputs(pre_out, after_rb_out);
            let em_ev = emitted_outputs(after_rb_out, after_ev_out);
            let em_pre_ev = emitted_outputs(pre_out, after_ev_out);
            let em_q = emitted_outputs(pre_out, after_q_out);
            let em_ch = emitted_outputs(after_q_out, self.outputs.view());
            let em_all = emitted_outputs(pre_out, self.outputs.view());
            assert(em_q[em_q.len() - 1] == q_out);
            assert(em_all.contains(q_out));
            assert forall|x: ReclaimOutput| em_rb.contains(x) implies em_all.contains(x) by {
                let idx = choose|idx: int| 0 <= idx < em_rb.len() && em_rb[idx] == x;
                assert(em_pre_ev[idx] == x);
                assert(em_q[idx] == x);
                assert(em_all[idx] == x);
            };
            assert forall|x: ReclaimOutput| em_ev.contains(x) implies em_all.contains(x) by {
                let idx = choose|idx: int| 0 <= idx < em_ev.len() && em_ev[idx] == x;
                assert(em_pre_ev[em_rb.len() + idx] == x);
                assert(em_q[em_rb.len() + idx] == x);
                assert(em_all[em_rb.len() + idx] == x);
            };
            assert(pending_has(self.pending@, id)) by {
                let ki = choose|ki: int| 0 <= ki < self.pending@.len()
                    && self.pending@[ki].id == pushed_pending[new_idx].id
                    && self.pending@[ki].bytes == pushed_pending[new_idx].bytes;
                assert(self.pending@[ki].id == id);
            };
            assert forall|k: int| 0 <= k < em_all.len() implies !output_refuses_id(em_all[k], id) by {
                if k < em_rb.len() {
                    assert(em_all[k] == em_rb[k]);
                } else if k < em_rb.len() + em_ev.len() {
                    let ev_i = k - em_rb.len();
                    assert(em_all[k] == em_ev[ev_i]);
                    if output_refuses_id(em_ev[ev_i], id) {
                        let s = choose|s: int|
                            0 <= s < pushed_pending.len()
                            && pushed_pending[s].id == id
                            && pending_targeted(mid_demands, pushed_pending[s]);
                        assert(s == new_idx);
                    }
                } else if k == em_rb.len() + em_ev.len() {
                    assert(em_all[k] == q_out);
                } else {
                    assert(em_all[k] == em_ch[k - em_q.len()]);
                }
            };
            lemma_lifted_demands_trans(prev_demands@, mid_demands, self.demands@, em_rb, em_ev, em_all);
            assert forall|di: int, li: int|
                0 <= di < self.demands@.len()
                && 0 <= li < self.live_procs@.len()
                && !self.demands@[di].exhausted
                && demand_changed(prev_demands@, self.demands@[di])
                && self.live_procs@[li].1 == self.demands@[di].deployment
                && self.live_procs@[li].2 == self.demands@[di].epoch
            implies em_all.contains(ReclaimOutput::SendReclaim {
                proc_id: self.live_procs@[li].0,
                gpu: self.demands@[di].gpu,
                deployment: self.demands@[di].deployment,
                epoch: self.demands@[di].epoch,
                bytes: self.demands@[di].bytes,
            }) by {
                let target = ReclaimOutput::SendReclaim {
                    proc_id: self.live_procs@[li].0,
                    gpu: self.demands@[di].gpu,
                    deployment: self.demands@[di].deployment,
                    epoch: self.demands@[di].epoch,
                    bytes: self.demands@[di].bytes,
                };
                assert(em_ch.contains(target));
            };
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
            final(self).live_procs@ == old(self).live_procs@,
            final(self).windows@ == old(self).windows@,
            final(self).window_waiters@ == old(self).window_waiters@,
            final(self).overruns@ == old(self).overruns@,
            final(self).reclaimable_epochs@ == old(self).reclaimable_epochs@,
            outputs_grew(old(self).outputs.view(), final(self).outputs.view()),
            ({
                let em = emitted_outputs(old(self).outputs.view(), final(self).outputs.view());
                &&& lifted_demands_emitted(old(self).demands@, final(self).demands@, em)
                &&& if bytes == 0
                    || !exists|i: int|
                        0 <= i < old(self).pending@.len()
                        && old(self).pending@[i].id == id
                        && old(self).pending@[i].bytes == 0
                        && pending_is_head(old(self).pending@, i)
                {
                    final(self).pending@ == old(self).pending@
                        && final(self).demands@ == old(self).demands@
                        && em.len() == 0
                } else {
                    ||| (
                        exists|ki: int| 0 <= ki < final(self).pending@.len()
                            && final(self).pending@[ki].id == id
                            && final(self).pending@[ki].bytes == bytes
                        && (forall|k: int| 0 <= k < em.len() ==> !output_refuses_id(em[k], id))
                        && changed_demands_notified(
                            final(self).live_procs@,
                            old(self).demands@,
                            final(self).demands@,
                            em,
                        )
                    )
                    ||| (
                        !pending_has(final(self).pending@, id)
                            && exists|req: WindowOwner, g: LocationId, r: ReclaimRefusal|
                                (r == ReclaimRefusal::NothingToReclaim || r == ReclaimRefusal::Exhausted)
                                && em.contains(ReclaimOutput::PendingRefused {
                                    id,
                                    requester: req,
                                    gpu: g,
                                    reason: r,
                                })
                    )
                }
            }),
    {
        let ghost pre_out = self.outputs.view();
        let Some(idx) = self.find_pending(id) else {
            return;
        };
        if bytes == 0 || self.pending[idx].bytes != 0 {
            proof {
                assert forall|i: int| 0 <= i < self.pending@.len() && self.pending@[i].id == id implies
                    i == idx as int by {};
            }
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
                self.pending@ == old(self).pending@,
                self.demands@ == old(self).demands@,
                self.live_procs@ == old(self).live_procs@,
                self.windows@ == old(self).windows@,
                self.window_waiters@ == old(self).window_waiters@,
                self.overruns@ == old(self).overruns@,
                self.reclaimable_epochs@ == old(self).reclaimable_epochs@,
                self.outputs.view() == pre_out,
                self.pending@[idx as int].id == id,
                self.pending@[idx as int].gpu == gpu,
                forall|k: int| 0 <= k < head_check ==> self.pending@[k].gpu != gpu,
            decreases idx - head_check,
        {
            if self.pending[head_check].gpu == gpu {
                proof {
                    assert forall|i: int| 0 <= i < self.pending@.len() && self.pending@[i].id == id implies
                        i == idx as int by {
                        if i < idx as int {
                            assert(self.pending@[i].id != self.pending@[idx as int].id);
                        } else if i > idx as int {
                            assert(self.pending@[idx as int].id != self.pending@[i].id);
                        }
                    };
                    assert(0 <= head_check < idx && self.pending@[head_check as int].gpu == self.pending@[idx as int].gpu);
                    assert(!pending_is_head(self.pending@, idx as int));
                }
                return;
            }
            head_check += 1;
        }
        proof {
            assert(pending_is_head(self.pending@, idx as int));
        }

        let ghost prev_pending = self.pending@;
        let targets = Self::dedup_targets(&raw_targets, deployment, epoch, false);
        if targets.len() == 0 {
            let entry = self.remove_pending_and_rebuild(idx);
            let ghost after_rm_out = self.outputs.view();
            let ref_out = ReclaimOutput::PendingRefused {
                id: entry.id,
                requester: entry.requester,
                gpu: entry.gpu,
                reason: ReclaimRefusal::NothingToReclaim,
            };
            self.outputs.push_back(ref_out);
            let ghost after_ref_out = self.outputs.view();
            proof {
                lemma_outputs_grew_push(pre_out, after_rm_out, ref_out);
            }
            if self.has_pending_on(gpu) {
                let retry_out = ReclaimOutput::RetryPending { gpu };
                self.outputs.push_back(retry_out);
                proof {
                    lemma_outputs_grew_push(pre_out, after_ref_out, retry_out);
                }
            }
            proof {
                let em_rm = emitted_outputs(pre_out, after_rm_out);
                let em_all = emitted_outputs(pre_out, self.outputs.view());
                assert(em_all[em_rm.len() as int] == ref_out);
                assert(em_all.contains(ref_out));
                assert forall|i: int|
                    0 <= i < old(self).demands@.len()
                    && !demands_has(self.demands@, old(self).demands@[i].gpu, old(self).demands@[i].deployment, old(self).demands@[i].epoch)
                implies em_all.contains(ReclaimOutput::LiftReclaim {
                    gpu: old(self).demands@[i].gpu,
                    deployment: old(self).demands@[i].deployment,
                    epoch: old(self).demands@[i].epoch,
                }) by {
                    let target = ReclaimOutput::LiftReclaim {
                        gpu: old(self).demands@[i].gpu,
                        deployment: old(self).demands@[i].deployment,
                        epoch: old(self).demands@[i].epoch,
                    };
                    let k = choose|k: int| 0 <= k < em_rm.len() && em_rm[k] == target;
                    assert(em_all[k] == target);
                };
            }
            return;
        }
        if self.all_targets_already_exhausted(gpu, bytes, &targets) {
            let entry = self.remove_pending_and_rebuild(idx);
            let ghost after_rm_out = self.outputs.view();
            let ref_out = ReclaimOutput::PendingRefused {
                id: entry.id,
                requester: entry.requester,
                gpu: entry.gpu,
                reason: ReclaimRefusal::Exhausted,
            };
            self.outputs.push_back(ref_out);
            let ghost after_ref_out = self.outputs.view();
            proof {
                lemma_outputs_grew_push(pre_out, after_rm_out, ref_out);
            }
            if self.has_pending_on(gpu) {
                let retry_out = ReclaimOutput::RetryPending { gpu };
                self.outputs.push_back(retry_out);
                proof {
                    lemma_outputs_grew_push(pre_out, after_ref_out, retry_out);
                }
            }
            proof {
                let em_rm = emitted_outputs(pre_out, after_rm_out);
                let em_all = emitted_outputs(pre_out, self.outputs.view());
                assert(em_all[em_rm.len() as int] == ref_out);
                assert(em_all.contains(ref_out));
                assert forall|i: int|
                    0 <= i < old(self).demands@.len()
                    && !demands_has(self.demands@, old(self).demands@[i].gpu, old(self).demands@[i].deployment, old(self).demands@[i].epoch)
                implies em_all.contains(ReclaimOutput::LiftReclaim {
                    gpu: old(self).demands@[i].gpu,
                    deployment: old(self).demands@[i].deployment,
                    epoch: old(self).demands@[i].epoch,
                }) by {
                    let target = ReclaimOutput::LiftReclaim {
                        gpu: old(self).demands@[i].gpu,
                        deployment: old(self).demands@[i].deployment,
                        epoch: old(self).demands@[i].epoch,
                    };
                    let k = choose|k: int| 0 <= k < em_rm.len() && em_rm[k] == target;
                    assert(em_all[k] == target);
                };
            }
            return;
        }

        let prev_demands = copy_vec(&self.demands);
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
        let ghost updated_pending = self.pending@;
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
        let ghost mid_demands = self.demands@;
        let ghost after_rb_out = self.outputs.view();
        proof {
            assert(!pending_targeted(mid_demands, updated_pending[idx as int])) by {
                if let (Some(d), Some(e)) = (deployment, epoch) {
                    if demands_has(mid_demands, gpu, d, e) {
                        let di = choose|di: int|
                            0 <= di < mid_demands.len()
                            && mid_demands[di].gpu == gpu
                            && mid_demands[di].deployment == d
                            && mid_demands[di].epoch == e;
                        assert(demand_backed(updated_pending, self.overruns@, gpu, d, e));
                        if exists|pi: int|
                            0 <= pi < updated_pending.len()
                            && updated_pending[pi].gpu == gpu
                            && targets_has(updated_pending[pi].targets@, d, e)
                        {
                            let pi = choose|pi: int|
                                0 <= pi < updated_pending.len()
                                && updated_pending[pi].gpu == gpu
                                && targets_has(updated_pending[pi].targets@, d, e);
                            let ti = choose|ti: int|
                                0 <= ti < updated_pending[pi].targets@.len()
                                && updated_pending[pi].targets@[ti] == (d, e);
                            if pi != idx as int {
                                assert(prev_pending[pi].targets@[ti] == (d, e));
                                assert(demand_covers(prev_demands@, gpu, d, e, prev_pending[pi].bytes));
                                let dj = choose|dj: int|
                                    0 <= dj < prev_demands@.len()
                                    && prev_demands@[dj].gpu == gpu
                                    && prev_demands@[dj].deployment == d
                                    && prev_demands@[dj].epoch == e;
                                assert(prev_pending[idx as int].gpu == prev_demands@[dj].gpu);
                            } else {
                                assert(target_monotone(Some(d), Some(e), false, updated_pending[idx as int].targets@[ti]));
                            }
                        } else {
                            let oi = choose|oi: int|
                                0 <= oi < self.overruns@.len()
                                && self.overruns@[oi].gpu == gpu
                                && targets_has(self.overruns@[oi].targets@, d, e);
                            let ti = choose|ti: int|
                                0 <= ti < self.overruns@[oi].targets@.len()
                                && self.overruns@[oi].targets@[ti] == (d, e);
                            assert(self.overruns@[oi].targets@[ti] == (d, e));
                            assert(demand_covers(prev_demands@, gpu, d, e, self.overruns@[oi].bytes));
                            let dj = choose|dj: int|
                                0 <= dj < prev_demands@.len()
                                && prev_demands@[dj].gpu == gpu
                                && prev_demands@[dj].deployment == d
                                && prev_demands@[dj].epoch == e;
                            assert(prev_pending[idx as int].gpu == prev_demands@[dj].gpu);
                        }
                    }
                }
            };
        }
        self.evict_targeted_pending();
        let ghost after_ev_out = self.outputs.view();
        self.emit_changed_demands(&prev_demands);
        proof {
            lemma_outputs_grew_trans(pre_out, after_rb_out, after_ev_out);
            lemma_outputs_grew_trans(pre_out, after_ev_out, self.outputs.view());
            let em_rb = emitted_outputs(pre_out, after_rb_out);
            let em_ev = emitted_outputs(after_rb_out, after_ev_out);
            let em_ch = emitted_outputs(after_ev_out, self.outputs.view());
            let em_all = emitted_outputs(pre_out, self.outputs.view());
            let ki = choose|ki: int| 0 <= ki < self.pending@.len()
                && self.pending@[ki].id == updated_pending[idx as int].id
                && self.pending@[ki].bytes == updated_pending[idx as int].bytes;
            assert(self.pending@[ki].id == id && self.pending@[ki].bytes == bytes);
            assert forall|k: int| 0 <= k < em_all.len() implies !output_refuses_id(em_all[k], id) by {
                if k < em_rb.len() {
                    assert(em_all[k] == em_rb[k]);
                } else if k < em_rb.len() + em_ev.len() {
                    let ev_i = k - em_rb.len();
                    assert(em_all[k] == em_ev[ev_i]);
                    if output_refuses_id(em_ev[ev_i], id) {
                        let s = choose|s: int|
                            0 <= s < updated_pending.len()
                            && updated_pending[s].id == id
                            && pending_targeted(mid_demands, updated_pending[s]);
                        assert(s == idx as int);
                    }
                } else {
                    assert(em_all[k] == em_ch[k - em_rb.len() - em_ev.len()]);
                }
            };
            lemma_lifted_demands_trans(prev_demands@, mid_demands, self.demands@, em_rb, em_ev, em_all);
            assert forall|di: int, li: int|
                0 <= di < self.demands@.len()
                && 0 <= li < self.live_procs@.len()
                && !self.demands@[di].exhausted
                && demand_changed(prev_demands@, self.demands@[di])
                && self.live_procs@[li].1 == self.demands@[di].deployment
                && self.live_procs@[li].2 == self.demands@[di].epoch
            implies em_all.contains(ReclaimOutput::SendReclaim {
                proc_id: self.live_procs@[li].0,
                gpu: self.demands@[di].gpu,
                deployment: self.demands@[di].deployment,
                epoch: self.demands@[di].epoch,
                bytes: self.demands@[di].bytes,
            }) by {
                let target = ReclaimOutput::SendReclaim {
                    proc_id: self.live_procs@[li].0,
                    gpu: self.demands@[di].gpu,
                    deployment: self.demands@[di].deployment,
                    epoch: self.demands@[di].epoch,
                    bytes: self.demands@[di].bytes,
                };
                assert(em_ch.contains(target));
            };
        }
    }

    /// Whether every target `(td, te)` in `targets` already has a standing exhausted demand on
    /// `gpu` of at least `bytes`, so enqueuing/promoting `bytes` against `targets` would remain
    /// fully exhausted.
    fn all_targets_already_exhausted(
        &self,
        gpu: LocationId,
        bytes: u64,
        targets: &Vec<(DeploymentId, EpochId)>,
    ) -> (res: bool)
        requires
            self.wf(),
        ensures
            res == all_targets_already_exhausted_spec(self.demands@, gpu, bytes, targets@),
    {
        let mut ti: usize = 0;
        while ti < targets.len()
            invariant
                0 <= ti <= targets@.len(),
                self.wf(),
                forall|k: int| 0 <= k < ti ==> {
                    let tgt = #[trigger] targets@[k];
                    target_already_exhausted(self.demands@, gpu, tgt.0, tgt.1, bytes)
                },
            decreases targets@.len() - ti,
        {
            let (td, te) = targets[ti];
            match self.find_demand(gpu, td, te) {
                Some(di) if self.demands[di].exhausted && bytes <= self.demands[di].bytes => {
                    proof {
                        let tgt = targets@[ti as int];
                        assert(self.demands@[di as int].gpu == gpu
                            && self.demands@[di as int].deployment == tgt.0
                            && self.demands@[di as int].epoch == tgt.1
                            && self.demands@[di as int].exhausted
                            && bytes <= self.demands@[di as int].bytes);
                    }
                }
                _opt => {
                    proof {
                        let tgt = targets@[ti as int];
                        if target_already_exhausted(self.demands@, gpu, tgt.0, tgt.1, bytes) {
                            let dj = choose|dj: int|
                                0 <= dj < self.demands@.len()
                                && self.demands@[dj].gpu == gpu
                                && self.demands@[dj].deployment == tgt.0
                                && self.demands@[dj].epoch == tgt.1
                                && self.demands@[dj].exhausted
                                && bytes <= self.demands@[dj].bytes;
                            assert(demands_has(self.demands@, gpu, td, te));
                            match _opt {
                                Some(di) => {
                                    assert(dj == di as int);
                                }
                                None => {
                                    assert(!demands_has(self.demands@, gpu, td, te));
                                }
                            }
                        }
                    }
                    return false;
                }
            }
            ti += 1;
        }
        true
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

    /// Whether `entry` is a reclaiming (`bytes > 0`) pending entry on `gpu` whose targets are all
    /// exhausted (zero-shortfall FIFO waiters are never refused on target exhaustion).
    fn pending_entry_exhausted(&self, entry: &PendingEntry, gpu: LocationId) -> (res: bool)
        ensures
            res ==> entry.gpu == gpu && entry.bytes > 0,
    {
        entry.gpu == gpu && entry.bytes > 0 && self.all_targets_exhausted(entry)
    }

    fn mark_demand_exhausted(&mut self, gpu: LocationId, d: DeploymentId, e: EpochId)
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
            final(self).outputs.view() == old(self).outputs.view(),
            final(self).demands@.len() == old(self).demands@.len(),
            forall|i: int| 0 <= i < final(self).demands@.len() ==> {
                &&& final(self).demands@[i].gpu == old(self).demands@[i].gpu
                &&& final(self).demands@[i].deployment == old(self).demands@[i].deployment
                &&& final(self).demands@[i].epoch == old(self).demands@[i].epoch
                &&& final(self).demands@[i].bytes == old(self).demands@[i].bytes
                &&& ((final(self).demands@[i].gpu == gpu
                    && final(self).demands@[i].deployment == d
                    && final(self).demands@[i].epoch == e) ==> final(self).demands@[i].exhausted)
            },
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
                assert forall|i: int|
                    0 <= i < self.demands@.len()
                    && self.demands@[i].gpu == gpu
                    && self.demands@[i].deployment == d
                    && self.demands@[i].epoch == e
                implies self.demands@[i].exhausted by {
                    assert(i == di as int);
                };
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
            final(self).live_procs@ == old(self).live_procs@,
            final(self).windows@ == old(self).windows@,
            final(self).window_waiters@ == old(self).window_waiters@,
            final(self).overruns@ == old(self).overruns@,
            final(self).reclaimable_epochs@ == old(self).reclaimable_epochs@,
            final(self).pending@ =~= old(self).pending@.remove(idx as int),
            !pending_has(final(self).pending@, entry.id),
            outputs_grew(old(self).outputs.view(), final(self).outputs.view()),
            forall|k: int|
                0 <= k < emitted_outputs(old(self).outputs.view(), final(self).outputs.view()).len() ==>
                    emitted_outputs(old(self).outputs.view(), final(self).outputs.view())[k] is LiftReclaim,
            lifted_demands_emitted(
                old(self).demands@,
                final(self).demands@,
                emitted_outputs(old(self).outputs.view(), final(self).outputs.view()),
            ),
    {
        let ghost prev_pending = self.pending@;
        let ghost prev_demands = self.demands@;
        let entry = self.pending.remove(idx);
        self.rebuild_demands();
        proof {
            assert(!pending_has(self.pending@, entry.id)) by {
                if exists|j: int| 0 <= j < self.pending@.len() && self.pending@[j].id == entry.id {
                    let j = choose|j: int| 0 <= j < self.pending@.len() && self.pending@[j].id == entry.id;
                    let src = if j < idx { j } else { j + 1 };
                    assert(src != idx as int);
                    assert(prev_pending[src].id == prev_pending[idx as int].id);
                }
            };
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
            strip ==> !targets_has(res@, deployment, epoch),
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
                strip ==> !targets_has(filtered@, deployment, epoch),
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
            final(self).live_procs@ == old(self).live_procs@,
            final(self).windows@ == old(self).windows@,
            final(self).window_waiters@ == old(self).window_waiters@,
            final(self).overruns@ == old(self).overruns@,
            final(self).reclaimable_epochs@ == old(self).reclaimable_epochs@,
            outputs_grew(old(self).outputs.view(), final(self).outputs.view()),
            ({
                let em = emitted_outputs(old(self).outputs.view(), final(self).outputs.view());
                if !live_contains(old(self).live_procs@, proc_id) {
                    final(self).pending@ == old(self).pending@
                        && final(self).demands@ == old(self).demands@
                        && em.len() == 0
                } else {
                    exists|li: int| 0 <= li < old(self).live_procs@.len()
                        && old(self).live_procs@[li].0 == proc_id
                        && ({
                            let d = old(self).live_procs@[li].1;
                            let e = old(self).live_procs@[li].2;
                            if !exhausted {
                                &&& final(self).pending@ == old(self).pending@
                                &&& final(self).demands@ == old(self).demands@
                                &&& if overruns_target(old(self).overruns@, gpu, d, e)
                                    && exists|di: int|
                                        0 <= di < old(self).demands@.len()
                                        && old(self).demands@[di].gpu == gpu
                                        && old(self).demands@[di].deployment == d
                                        && old(self).demands@[di].epoch == e
                                        && !old(self).demands@[di].exhausted
                                {
                                    exists|di: int|
                                        0 <= di < old(self).demands@.len()
                                        && old(self).demands@[di].gpu == gpu
                                        && old(self).demands@[di].deployment == d
                                        && old(self).demands@[di].epoch == e
                                        && !old(self).demands@[di].exhausted
                                        && em =~= seq![
                                            ReclaimOutput::RetryPending { gpu },
                                            ReclaimOutput::SendReclaim {
                                                proc_id,
                                                gpu,
                                                deployment: d,
                                                epoch: e,
                                                bytes: old(self).demands@[di].bytes,
                                            },
                                        ]
                                } else {
                                    em =~= seq![ReclaimOutput::RetryPending { gpu }]
                                }
                            } else {
                                &&& (forall|di: int|
                                    0 <= di < final(self).demands@.len()
                                    && final(self).demands@[di].gpu == gpu
                                    && final(self).demands@[di].deployment == d
                                    && final(self).demands@[di].epoch == e ==>
                                        final(self).demands@[di].exhausted)
                                &&& (forall|pi: int|
                                    0 <= pi < old(self).pending@.len()
                                    && old(self).pending@[pi].bytes == 0 ==>
                                        pending_has(final(self).pending@, old(self).pending@[pi].id))
                                &&& lifted_demands_emitted(old(self).demands@, final(self).demands@, em)
                            }
                        })
                }
            }),
    {
        let ghost pre_out = self.outputs.view();
        let Some(li) = self.find_live(proc_id) else {
            return;
        };
        let (_, d, e) = self.live_procs[li];
        if !exhausted {
            let retry_out = ReclaimOutput::RetryPending { gpu };
            self.outputs.push_back(retry_out);
            let ghost mid_out = self.outputs.view();
            proof { lemma_outputs_grew_push(pre_out, pre_out, retry_out); }
            if self.overrun_targets(gpu, d, e) {
                if let Some(di) = self.find_demand(gpu, d, e) {
                    let dem = self.demands[di];
                    if !dem.exhausted {
                        let send_out = ReclaimOutput::SendReclaim {
                            proc_id,
                            gpu,
                            deployment: d,
                            epoch: e,
                            bytes: dem.bytes,
                        };
                        self.outputs.push_back(send_out);
                        proof {
                            lemma_outputs_grew_push(pre_out, mid_out, send_out);
                            assert(old(self).live_procs@[li as int].0 == proc_id);
                            assert(old(self).demands@[di as int].gpu == gpu
                                && old(self).demands@[di as int].deployment == d
                                && old(self).demands@[di as int].epoch == e
                                && !old(self).demands@[di as int].exhausted);
                        }
                        return;
                    } else {
                        proof {
                            assert(old(self).live_procs@[li as int].0 == proc_id);
                            if exists|dj: int|
                                0 <= dj < old(self).demands@.len()
                                && old(self).demands@[dj].gpu == gpu
                                && old(self).demands@[dj].deployment == d
                                && old(self).demands@[dj].epoch == e
                                && !old(self).demands@[dj].exhausted
                            {
                                let dj = choose|dj: int|
                                    0 <= dj < old(self).demands@.len()
                                    && old(self).demands@[dj].gpu == gpu
                                    && old(self).demands@[dj].deployment == d
                                    && old(self).demands@[dj].epoch == e
                                    && !old(self).demands@[dj].exhausted;
                                assert(dj == di as int);
                            }
                        }
                    }
                }
            }
            proof {
                assert(old(self).live_procs@[li as int].0 == proc_id);
            }
            return;
        }
        self.mark_demand_exhausted(gpu, d, e);
        let ghost pre_demands = old(self).demands@;
        let ghost mid_demands = self.demands@;
        let ghost pre_pending = self.pending@;

        // Fast path: scan read-only first so reporting exhaustion when no reclaiming entry on
        // `gpu` is fully exhausted avoids cloning `self.pending` or rebuilding `self.demands`.
        let mut any_exhausted = false;
        let mut ci: usize = 0;
        while ci < self.pending.len() && !any_exhausted
            invariant
                0 <= ci <= self.pending@.len(),
                self.wf(),
            decreases self.pending@.len() - ci,
        {
            if self.pending_entry_exhausted(&self.pending[ci], gpu) {
                any_exhausted = true;
            }
            ci += 1;
        }
        if !any_exhausted {
            proof {
                assert(old(self).live_procs@[li as int].0 == proc_id);
                assert forall|pi: int|
                    0 <= pi < pre_pending.len() && pre_pending[pi].bytes == 0
                implies pending_has(self.pending@, pre_pending[pi].id) by {
                    assert(self.pending@[pi].id == pre_pending[pi].id);
                };
                assert forall|i: int| 0 <= i < pre_demands.len() implies
                    demands_has(self.demands@, pre_demands[i].gpu, pre_demands[i].deployment, pre_demands[i].epoch)
                by {
                    assert(self.demands@[i].gpu == pre_demands[i].gpu);
                };
            }
            return;
        }

        // Refuse any reclaiming pending entry on `gpu` whose every target is now exhausted
        // (FIFO-only waiters with `bytes == 0` are waiting on the window/queue, not on reclaim).
        let mut kept: Vec<PendingEntry> = Vec::new();
        let mut refused_any = false;
        let mut kept_on_gpu = false;
        let mut pi: usize = 0;
        while pi < self.pending.len()
            invariant
                0 <= pi <= self.pending@.len(),
                self.wf(),
                self.pending@ == pre_pending,
                self.demands@ == mid_demands,
                self.live_procs@ == old(self).live_procs@,
                self.windows@ == old(self).windows@,
                self.window_waiters@ == old(self).window_waiters@,
                self.overruns@ == old(self).overruns@,
                self.reclaimable_epochs@ == old(self).reclaimable_epochs@,
                outputs_grew(pre_out, self.outputs.view()),
                forall|a: int, b: int| 0 <= a < b < kept@.len() ==> kept@[a].id != kept@[b].id,
                forall|a: int| 0 <= a < kept@.len() ==> {
                    let pe = #[trigger] kept@[a];
                    &&& (pe.targets@.len() > 0 ==> pe.bytes > 0)
                    &&& owner_live(self.live_procs@, pe.requester)
                    &&& targets_unique(pe.targets@)
                    &&& targets_monotone(pe.targets@, pe.deployment, pe.epoch, false)
                    &&& (match (pe.deployment, pe.epoch) {
                        (Some(pd), Some(pe_ep)) => !demands_has(mid_demands, pe.gpu, pd, pe_ep),
                        _ => true,
                    })
                    &&& (forall|ti: int| 0 <= ti < pe.targets@.len() ==> {
                        let tgt = #[trigger] pe.targets@[ti];
                        demand_covers(mid_demands, pe.gpu, tgt.0, tgt.1, pe.bytes)
                    })
                    &&& exists|s: int| 0 <= s < pi && self.pending@[s].id == pe.id
                },
                forall|s: int| 0 <= s < pi && pre_pending[s].bytes == 0 ==> pending_has(kept@, pre_pending[s].id),
            decreases self.pending@.len() - pi,
        {
            let entry = &self.pending[pi];
            if self.pending_entry_exhausted(entry, gpu) {
                refused_any = true;
                let ghost mid_out = self.outputs.view();
                let out = ReclaimOutput::PendingRefused {
                    id: entry.id,
                    requester: entry.requester,
                    gpu,
                    reason: ReclaimRefusal::Exhausted,
                };
                self.outputs.push_back(out);
                proof {
                    lemma_outputs_grew_push(pre_out, mid_out, out);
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
                    targets: copy_vec(&entry.targets),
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
                            (Some(pd), Some(pe_ep)) => !demands_has(mid_demands, pe.gpu, pd, pe_ep),
                            _ => true,
                        })
                        &&& (forall|ti: int| 0 <= ti < pe.targets@.len() ==> {
                            let tgt = #[trigger] pe.targets@[ti];
                            demand_covers(mid_demands, pe.gpu, tgt.0, tgt.1, pe.bytes)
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
                                if demands_has(mid_demands, src_e.gpu, pd, pe_ep) {
                                    let di = choose|di: int|
                                        0 <= di < mid_demands.len()
                                        && mid_demands[di].gpu == src_e.gpu
                                        && mid_demands[di].deployment == pd
                                        && mid_demands[di].epoch == pe_ep;
                                    assert(self.demands@[di] == mid_demands[di]);
                                }
                            }
                            assert forall|ti: int| 0 <= ti < kept@[a].targets@.len() implies {
                                let tgt = #[trigger] kept@[a].targets@[ti];
                                demand_covers(mid_demands, kept@[a].gpu, tgt.0, tgt.1, kept@[a].bytes)
                            } by {
                                let tgt = src_e.targets@[ti];
                                assert(demand_covers(mid_demands, src_e.gpu, tgt.0, tgt.1, src_e.bytes));
                            };
                            assert(self.pending@[pi as int].id == kept@[a].id);
                        }
                    };
                    assert forall|s: int| 0 <= s < pi + 1 && pre_pending[s].bytes == 0
                    implies pending_has(kept@, pre_pending[s].id) by {
                        if s < pi {
                            let k = choose|k: int| 0 <= k < prev_kept.len() && prev_kept[k].id == pre_pending[s].id;
                            assert(kept@[k].id == pre_pending[s].id);
                        } else {
                            assert(kept@[kept@.len() - 1].id == pre_pending[s].id);
                        }
                    };
                }
            }
            pi += 1;
        }
        let ghost before_rb_out = self.outputs.view();
        self.pending = kept;
        self.rebuild_demands();
        let ghost after_rb_out = self.outputs.view();
        proof {
            lemma_outputs_grew_trans(pre_out, before_rb_out, after_rb_out);
            assert forall|pi2: int| 0 <= pi2 < self.pending@.len() implies {
                let pe = #[trigger] self.pending@[pi2];
                &&& (match (pe.deployment, pe.epoch) {
                    (Some(pd), Some(pe_ep)) => !demands_has(mid_demands, pe.gpu, pd, pe_ep),
                    _ => true,
                })
                &&& (forall|ti: int| 0 <= ti < pe.targets@.len() ==> {
                    let tgt = #[trigger] pe.targets@[ti];
                    demands_has(mid_demands, pe.gpu, tgt.0, tgt.1)
                })
            } by {
                let pe = self.pending@[pi2];
                assert forall|ti: int| 0 <= ti < pe.targets@.len() implies {
                    let tgt = #[trigger] pe.targets@[ti];
                    demands_has(mid_demands, pe.gpu, tgt.0, tgt.1)
                } by {
                    let tgt = pe.targets@[ti];
                    assert(demand_covers(mid_demands, pe.gpu, tgt.0, tgt.1, pe.bytes));
                };
            };
            assert forall|oi: int, ti: int|
                0 <= oi < self.overruns@.len() && 0 <= ti < self.overruns@[oi].targets@.len() implies {
                    let tgt = #[trigger] self.overruns@[oi].targets@[ti];
                    demands_has(mid_demands, self.overruns@[oi].gpu, tgt.0, tgt.1)
                } by {
                let tgt = self.overruns@[oi].targets@[ti];
                assert(demand_covers(
                    mid_demands,
                    self.overruns@[oi].gpu,
                    tgt.0,
                    tgt.1,
                    self.overruns@[oi].bytes,
                ));
            };
            lemma_subset_preserves_no_self_demand(
                mid_demands,
                self.pending@,
                self.overruns@,
                self.demands@,
            );
        }
        if refused_any && kept_on_gpu {
            let retry_out = ReclaimOutput::RetryPending { gpu };
            self.outputs.push_back(retry_out);
            proof { lemma_outputs_grew_push(pre_out, after_rb_out, retry_out); }
        }
        proof {
            assert(old(self).live_procs@[li as int].0 == proc_id);
            let em_rb = emitted_outputs(before_rb_out, after_rb_out);
            let em_all = emitted_outputs(pre_out, self.outputs.view());
            assert forall|di: int|
                0 <= di < self.demands@.len()
                && self.demands@[di].gpu == gpu
                && self.demands@[di].deployment == d
                && self.demands@[di].epoch == e
            implies self.demands@[di].exhausted by {
                let dem = self.demands@[di];
                assert(demand_backed_exact(self.pending@, self.overruns@, gpu, d, e, dem.bytes));
                if exists|pk: int|
                    0 <= pk < self.pending@.len()
                    && self.pending@[pk].gpu == gpu
                    && self.pending@[pk].bytes == dem.bytes
                    && targets_has(self.pending@[pk].targets@, d, e)
                {
                    let pk = choose|pk: int|
                        0 <= pk < self.pending@.len()
                        && self.pending@[pk].gpu == gpu
                        && self.pending@[pk].bytes == dem.bytes
                        && targets_has(self.pending@[pk].targets@, d, e);
                    let ti = choose|ti: int|
                        0 <= ti < self.pending@[pk].targets@.len()
                        && self.pending@[pk].targets@[ti] == (d, e);
                    let tgt = self.pending@[pk].targets@[ti];
                    assert(tgt == (d, e));
                    assert(demand_covers(mid_demands, gpu, d, e, dem.bytes));
                } else {
                    let ok = choose|ok: int|
                        0 <= ok < self.overruns@.len()
                        && self.overruns@[ok].gpu == gpu
                        && self.overruns@[ok].bytes == dem.bytes
                        && targets_has(self.overruns@[ok].targets@, d, e);
                    let ti = choose|ti: int|
                        0 <= ti < self.overruns@[ok].targets@.len()
                        && self.overruns@[ok].targets@[ti] == (d, e);
                    let tgt = self.overruns@[ok].targets@[ti];
                    assert(tgt == (d, e));
                    assert(demand_covers(mid_demands, gpu, d, e, dem.bytes));
                }
                let oj = choose|oj: int|
                    0 <= oj < mid_demands.len()
                    && mid_demands[oj].gpu == gpu
                    && mid_demands[oj].deployment == d
                    && mid_demands[oj].epoch == e
                    && mid_demands[oj].bytes >= dem.bytes;
                assert(mid_demands[oj].exhausted);
            };
            assert forall|i: int|
                0 <= i < pre_demands.len()
                && !demands_has(self.demands@, pre_demands[i].gpu, pre_demands[i].deployment, pre_demands[i].epoch)
            implies em_all.contains(ReclaimOutput::LiftReclaim {
                gpu: pre_demands[i].gpu,
                deployment: pre_demands[i].deployment,
                epoch: pre_demands[i].epoch,
            }) by {
                assert(mid_demands[i].gpu == pre_demands[i].gpu
                    && mid_demands[i].deployment == pre_demands[i].deployment
                    && mid_demands[i].epoch == pre_demands[i].epoch);
                let target = ReclaimOutput::LiftReclaim {
                    gpu: pre_demands[i].gpu,
                    deployment: pre_demands[i].deployment,
                    epoch: pre_demands[i].epoch,
                };
                assert(em_rb.contains(target));
                let k = choose|k: int| 0 <= k < em_rb.len() && em_rb[k] == target;
                assert(em_all[emitted_outputs(pre_out, before_rb_out).len() + k] == target);
            };
        }
    }

    fn do_target_released(&mut self, gpu: LocationId, deployment: DeploymentId, epoch: EpochId)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            final(self).live_procs@ == old(self).live_procs@,
            final(self).windows@ == old(self).windows@,
            final(self).window_waiters@ == old(self).window_waiters@,
            final(self).reclaimable_epochs@ == old(self).reclaimable_epochs@,
            final(self).pending@.len() == old(self).pending@.len(),
            forall|i: int| 0 <= i < final(self).pending@.len() ==> final(self).pending@[i].id == old(self).pending@[i].id,
            !demands_has(final(self).demands@, gpu, deployment, epoch),
            outputs_grew(old(self).outputs.view(), final(self).outputs.view()),
            lifted_demands_emitted(
                old(self).demands@,
                final(self).demands@,
                emitted_outputs(old(self).outputs.view(), final(self).outputs.view()),
            ),
    {
        let ghost pre_out = self.outputs.view();
        let ghost prev_demands = self.demands@;
        let ghost prev_pending = self.pending@;
        let mut next_pending: Vec<PendingEntry> = Vec::new();
        let mut any_on_gpu = false;
        let mut pi: usize = 0;
        while pi < self.pending.len()
            invariant
                0 <= pi <= self.pending@.len(),
                self.wf(),
                self.pending@ == prev_pending,
                self.demands@ == prev_demands,
                self.outputs.view() == pre_out,
                next_pending@.len() == pi,
                forall|a: int, b: int|
                    0 <= a < b < next_pending@.len() ==> next_pending@[a].id != next_pending@[b].id,
                forall|a: int| 0 <= a < next_pending@.len() ==> {
                    let pe = #[trigger] next_pending@[a];
                    &&& pe.id == prev_pending[a].id
                    &&& (pe.targets@.len() > 0 ==> pe.bytes > 0)
                    &&& owner_live(self.live_procs@, pe.requester)
                    &&& targets_unique(pe.targets@)
                    &&& targets_monotone(pe.targets@, pe.deployment, pe.epoch, false)
                    &&& (pe.gpu == gpu ==> !targets_has(pe.targets@, deployment, epoch))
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
                    &&& pe.id == prev_pending[a].id
                    &&& (pe.targets@.len() > 0 ==> pe.bytes > 0)
                    &&& owner_live(self.live_procs@, pe.requester)
                    &&& targets_unique(pe.targets@)
                    &&& targets_monotone(pe.targets@, pe.deployment, pe.epoch, false)
                    &&& (pe.gpu == gpu ==> !targets_has(pe.targets@, deployment, epoch))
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
                    &&& (ov.gpu == gpu ==> !targets_has(ov.targets@, deployment, epoch))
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
                    &&& (kv.gpu == gpu ==> !targets_has(kv.targets@, deployment, epoch))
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
        let ghost after_rb_out = self.outputs.view();
        proof {
            lemma_subset_preserves_no_self_demand(
                prev_demands,
                self.pending@,
                self.overruns@,
                self.demands@,
            );
            assert(!demands_has(self.demands@, gpu, deployment, epoch)) by {
                if demands_has(self.demands@, gpu, deployment, epoch) {
                    let di = choose|di: int|
                        0 <= di < self.demands@.len()
                        && self.demands@[di].gpu == gpu
                        && self.demands@[di].deployment == deployment
                        && self.demands@[di].epoch == epoch;
                    assert(demand_backed(self.pending@, self.overruns@, gpu, deployment, epoch));
                }
            };
        }
        if any_on_gpu {
            let retry_out = ReclaimOutput::RetryPending { gpu };
            self.outputs.push_back(retry_out);
            proof {
                lemma_outputs_grew_push(pre_out, after_rb_out, retry_out);
                let em_rb = emitted_outputs(pre_out, after_rb_out);
                let em_all = emitted_outputs(pre_out, self.outputs.view());
                assert forall|i: int|
                    0 <= i < prev_demands.len()
                    && !demands_has(self.demands@, prev_demands[i].gpu, prev_demands[i].deployment, prev_demands[i].epoch)
                implies em_all.contains(ReclaimOutput::LiftReclaim {
                    gpu: prev_demands[i].gpu,
                    deployment: prev_demands[i].deployment,
                    epoch: prev_demands[i].epoch,
                }) by {
                    let target = ReclaimOutput::LiftReclaim {
                        gpu: prev_demands[i].gpu,
                        deployment: prev_demands[i].deployment,
                        epoch: prev_demands[i].epoch,
                    };
                    let k = choose|k: int| 0 <= k < em_rb.len() && em_rb[k] == target;
                    assert(em_all[k] == target);
                };
            }
        }
    }

    fn do_resolve(&mut self, id: PendingId, granted: bool)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            final(self).live_procs@ == old(self).live_procs@,
            final(self).windows@ == old(self).windows@,
            final(self).window_waiters@ == old(self).window_waiters@,
            final(self).overruns@ == old(self).overruns@,
            final(self).reclaimable_epochs@ == old(self).reclaimable_epochs@,
            outputs_grew(old(self).outputs.view(), final(self).outputs.view()),
            ({
                let em = emitted_outputs(old(self).outputs.view(), final(self).outputs.view());
                if !pending_has(old(self).pending@, id) {
                    final(self).pending@ == old(self).pending@
                        && final(self).demands@ == old(self).demands@
                        && em.len() == 0
                } else if granted {
                    !pending_has(final(self).pending@, id)
                        && (exists|req: WindowOwner, g: LocationId|
                            em.contains(ReclaimOutput::PendingGranted { id, requester: req, gpu: g }))
                        && lifted_demands_emitted(old(self).demands@, final(self).demands@, em)
                } else {
                    ||| (
                        final(self).pending@ == old(self).pending@
                            && final(self).demands@ == old(self).demands@
                            && em.len() == 0
                    )
                    ||| (
                        !pending_has(final(self).pending@, id)
                            && (exists|req: WindowOwner, g: LocationId|
                                em.contains(ReclaimOutput::PendingRefused {
                                    id,
                                    requester: req,
                                    gpu: g,
                                    reason: ReclaimRefusal::Exhausted,
                                }))
                            && lifted_demands_emitted(old(self).demands@, final(self).demands@, em)
                    )
                }
            }),
    {
        let ghost pre_out = self.outputs.view();
        let Some(idx) = self.find_pending(id) else {
            return;
        };
        proof {
            assert(pending_has(old(self).pending@, id)) by {
                assert(old(self).pending@[idx as int].id == id);
            };
        }
        if granted {
            let entry_id = self.pending[idx].id;
            let entry_requester = self.pending[idx].requester;
            let entry_gpu = self.pending[idx].gpu;
            let grant_out = ReclaimOutput::PendingGranted {
                id: entry_id,
                requester: entry_requester,
                gpu: entry_gpu,
            };
            self.outputs.push_back(grant_out);
            let ghost after_g_out = self.outputs.view();
            proof { lemma_outputs_grew_push(pre_out, pre_out, grant_out); }
            let _ = self.remove_pending_and_rebuild(idx);
            proof {
                lemma_outputs_grew_trans(pre_out, after_g_out, self.outputs.view());
                let em_all = emitted_outputs(pre_out, self.outputs.view());
                assert(em_all[0] == grant_out);
                assert(em_all.contains(grant_out));
                let em_rb = emitted_outputs(after_g_out, self.outputs.view());
                assert forall|i: int|
                    0 <= i < old(self).demands@.len()
                    && !demands_has(self.demands@, old(self).demands@[i].gpu, old(self).demands@[i].deployment, old(self).demands@[i].epoch)
                implies em_all.contains(ReclaimOutput::LiftReclaim {
                    gpu: old(self).demands@[i].gpu,
                    deployment: old(self).demands@[i].deployment,
                    epoch: old(self).demands@[i].epoch,
                }) by {
                    let target = ReclaimOutput::LiftReclaim {
                        gpu: old(self).demands@[i].gpu,
                        deployment: old(self).demands@[i].deployment,
                        epoch: old(self).demands@[i].epoch,
                    };
                    assert(em_rb.contains(target));
                };
            }
        } else if self.pending[idx].bytes > 0 && self.all_targets_exhausted(&self.pending[idx]) {
            let entry_id = self.pending[idx].id;
            let entry_requester = self.pending[idx].requester;
            let gpu = self.pending[idx].gpu;
            let ref_out = ReclaimOutput::PendingRefused {
                id: entry_id,
                requester: entry_requester,
                gpu,
                reason: ReclaimRefusal::Exhausted,
            };
            self.outputs.push_back(ref_out);
            let ghost after_r_out = self.outputs.view();
            proof { lemma_outputs_grew_push(pre_out, pre_out, ref_out); }
            let _ = self.remove_pending_and_rebuild(idx);
            let ghost after_rb_out = self.outputs.view();
            proof { lemma_outputs_grew_trans(pre_out, after_r_out, after_rb_out); }
            if self.has_pending_on(gpu) {
                let retry_out = ReclaimOutput::RetryPending { gpu };
                self.outputs.push_back(retry_out);
                proof { lemma_outputs_grew_push(pre_out, after_rb_out, retry_out); }
            }
            proof {
                let em_all = emitted_outputs(pre_out, self.outputs.view());
                let em_rb = emitted_outputs(after_r_out, after_rb_out);
                assert(em_all[0] == ref_out);
                assert(em_all.contains(ref_out));
                assert forall|i: int|
                    0 <= i < old(self).demands@.len()
                    && !demands_has(self.demands@, old(self).demands@[i].gpu, old(self).demands@[i].deployment, old(self).demands@[i].epoch)
                implies em_all.contains(ReclaimOutput::LiftReclaim {
                    gpu: old(self).demands@[i].gpu,
                    deployment: old(self).demands@[i].deployment,
                    epoch: old(self).demands@[i].epoch,
                }) by {
                    let target = ReclaimOutput::LiftReclaim {
                        gpu: old(self).demands@[i].gpu,
                        deployment: old(self).demands@[i].deployment,
                        epoch: old(self).demands@[i].epoch,
                    };
                    let k = choose|k: int| 0 <= k < em_rb.len() && em_rb[k] == target;
                    assert(em_all[1 + k] == target);
                };
            }
        }
    }

    fn do_expire(&mut self, deployment: DeploymentId, epoch: EpochId)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            final(self).live_procs@ == old(self).live_procs@,
            final(self).windows@ == old(self).windows@,
            final(self).window_waiters@ == old(self).window_waiters@,
            final(self).overruns@ == old(self).overruns@,
            final(self).reclaimable_epochs@ == old(self).reclaimable_epochs@,
            forall|i: int| 0 <= i < final(self).pending@.len() ==>
                !(final(self).pending@[i].deployment == Some(deployment)
                    && final(self).pending@[i].epoch == Some(epoch)),
            outputs_grew(old(self).outputs.view(), final(self).outputs.view()),
            forall|p: int|
                0 <= p < old(self).pending@.len()
                && old(self).pending@[p].deployment == Some(deployment)
                && old(self).pending@[p].epoch == Some(epoch) ==>
                    emitted_outputs(old(self).outputs.view(), final(self).outputs.view()).contains(
                        ReclaimOutput::PendingRefused {
                            id: old(self).pending@[p].id,
                            requester: old(self).pending@[p].requester,
                            gpu: old(self).pending@[p].gpu,
                            reason: ReclaimRefusal::Deadline,
                        },
                    ),
            lifted_demands_emitted(
                old(self).demands@,
                final(self).demands@,
                emitted_outputs(old(self).outputs.view(), final(self).outputs.view()),
            ),
    {
        let ghost pre_out = self.outputs.view();
        let ghost pre_pending = self.pending@;
        let ghost prev_demands = self.demands@;
        let mut kept: Vec<PendingEntry> = Vec::new();
        let mut touched_gpus: Vec<LocationId> = Vec::new();
        let mut pi: usize = 0;
        while pi < self.pending.len()
            invariant
                0 <= pi <= self.pending@.len(),
                self.wf(),
                self.pending@ == pre_pending,
                self.demands@ == prev_demands,
                self.live_procs@ == old(self).live_procs@,
                self.windows@ == old(self).windows@,
                self.window_waiters@ == old(self).window_waiters@,
                self.overruns@ == old(self).overruns@,
                self.reclaimable_epochs@ == old(self).reclaimable_epochs@,
                outputs_grew(pre_out, self.outputs.view()),
                forall|a: int, b: int| 0 <= a < b < kept@.len() ==> kept@[a].id != kept@[b].id,
                forall|a: int| 0 <= a < kept@.len() ==> {
                    let pe = #[trigger] kept@[a];
                    &&& !(pe.deployment == Some(deployment) && pe.epoch == Some(epoch))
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
                forall|s: int|
                    0 <= s < pi
                    && pre_pending[s].deployment == Some(deployment)
                    && pre_pending[s].epoch == Some(epoch) ==>
                        emitted_outputs(pre_out, self.outputs.view()).contains(
                            ReclaimOutput::PendingRefused {
                                id: pre_pending[s].id,
                                requester: pre_pending[s].requester,
                                gpu: pre_pending[s].gpu,
                                reason: ReclaimRefusal::Deadline,
                            },
                        ),
            decreases self.pending@.len() - pi,
        {
            let entry = &self.pending[pi];
            if entry.deployment == Some(deployment) && entry.epoch == Some(epoch) {
                Self::push_unique_gpu(&mut touched_gpus, entry.gpu);
                let ghost mid_out = self.outputs.view();
                let out = ReclaimOutput::PendingRefused {
                    id: entry.id,
                    requester: entry.requester,
                    gpu: entry.gpu,
                    reason: ReclaimRefusal::Deadline,
                };
                self.outputs.push_back(out);
                proof {
                    lemma_outputs_grew_push(pre_out, mid_out, out);
                    let em = emitted_outputs(pre_out, self.outputs.view());
                    let prev_em = emitted_outputs(pre_out, mid_out);
                    assert(em[em.len() - 1] == out);
                    assert forall|s: int|
                        0 <= s < pi + 1
                        && pre_pending[s].deployment == Some(deployment)
                        && pre_pending[s].epoch == Some(epoch)
                    implies em.contains(ReclaimOutput::PendingRefused {
                        id: pre_pending[s].id,
                        requester: pre_pending[s].requester,
                        gpu: pre_pending[s].gpu,
                        reason: ReclaimRefusal::Deadline,
                    }) by {
                        if s < pi {
                            let target = ReclaimOutput::PendingRefused {
                                id: pre_pending[s].id,
                                requester: pre_pending[s].requester,
                                gpu: pre_pending[s].gpu,
                                reason: ReclaimRefusal::Deadline,
                            };
                            let k = choose|k: int| 0 <= k < prev_em.len() && prev_em[k] == target;
                            assert(em[k] == target);
                        }
                    };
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
                    targets: copy_vec(&entry.targets),
                });
                proof {
                    let src_e = self.pending@[pi as int];
                    assert forall|a: int| 0 <= a < kept@.len() implies {
                        let pe = #[trigger] kept@[a];
                        &&& !(pe.deployment == Some(deployment) && pe.epoch == Some(epoch))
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
        let ghost before_rb_out = self.outputs.view();
        self.pending = kept;
        self.rebuild_demands();
        let ghost after_rb_out = self.outputs.view();
        proof {
            lemma_outputs_grew_trans(pre_out, before_rb_out, after_rb_out);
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
        proof {
            lemma_outputs_grew_trans(pre_out, after_rb_out, self.outputs.view());
            let em_before = emitted_outputs(pre_out, before_rb_out);
            let em_rb = emitted_outputs(before_rb_out, after_rb_out);
            let em_all = emitted_outputs(pre_out, self.outputs.view());
            assert forall|s: int|
                0 <= s < pre_pending.len()
                && pre_pending[s].deployment == Some(deployment)
                && pre_pending[s].epoch == Some(epoch)
            implies em_all.contains(ReclaimOutput::PendingRefused {
                id: pre_pending[s].id,
                requester: pre_pending[s].requester,
                gpu: pre_pending[s].gpu,
                reason: ReclaimRefusal::Deadline,
            }) by {
                let target = ReclaimOutput::PendingRefused {
                    id: pre_pending[s].id,
                    requester: pre_pending[s].requester,
                    gpu: pre_pending[s].gpu,
                    reason: ReclaimRefusal::Deadline,
                };
                assert(em_before.contains(target));
            };
            assert forall|i: int|
                0 <= i < prev_demands.len()
                && !demands_has(self.demands@, prev_demands[i].gpu, prev_demands[i].deployment, prev_demands[i].epoch)
            implies em_all.contains(ReclaimOutput::LiftReclaim {
                gpu: prev_demands[i].gpu,
                deployment: prev_demands[i].deployment,
                epoch: prev_demands[i].epoch,
            }) by {
                let target = ReclaimOutput::LiftReclaim {
                    gpu: prev_demands[i].gpu,
                    deployment: prev_demands[i].deployment,
                    epoch: prev_demands[i].epoch,
                };
                assert(em_rb.contains(target));
            };
        }
    }

    fn do_expire_one(&mut self, id: PendingId)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            final(self).live_procs@ == old(self).live_procs@,
            final(self).windows@ == old(self).windows@,
            final(self).window_waiters@ == old(self).window_waiters@,
            final(self).overruns@ == old(self).overruns@,
            final(self).reclaimable_epochs@ == old(self).reclaimable_epochs@,
            !pending_has(final(self).pending@, id),
            outputs_grew(old(self).outputs.view(), final(self).outputs.view()),
            ({
                let em = emitted_outputs(old(self).outputs.view(), final(self).outputs.view());
                if pending_has(old(self).pending@, id) {
                    (exists|req: WindowOwner, g: LocationId|
                        em.contains(ReclaimOutput::PendingRefused {
                            id,
                            requester: req,
                            gpu: g,
                            reason: ReclaimRefusal::Deadline,
                        }))
                        && lifted_demands_emitted(old(self).demands@, final(self).demands@, em)
                } else {
                    final(self).pending@ == old(self).pending@
                        && final(self).demands@ == old(self).demands@
                        && em.len() == 0
                }
            }),
    {
        let ghost pre_out = self.outputs.view();
        if let Some(idx) = self.find_pending(id) {
            proof {
                assert(pending_has(old(self).pending@, id)) by {
                    assert(old(self).pending@[idx as int].id == id);
                };
            }
            let entry = self.remove_pending_and_rebuild(idx);
            let ghost after_rm_out = self.outputs.view();
            let gpu = entry.gpu;
            let ref_out = ReclaimOutput::PendingRefused {
                id: entry.id,
                requester: entry.requester,
                gpu,
                reason: ReclaimRefusal::Deadline,
            };
            self.outputs.push_back(ref_out);
            let ghost after_ref_out = self.outputs.view();
            proof { lemma_outputs_grew_push(pre_out, after_rm_out, ref_out); }
            if self.has_pending_on(gpu) {
                let retry_out = ReclaimOutput::RetryPending { gpu };
                self.outputs.push_back(retry_out);
                proof { lemma_outputs_grew_push(pre_out, after_ref_out, retry_out); }
            }
            proof {
                let em_rm = emitted_outputs(pre_out, after_rm_out);
                let em_all = emitted_outputs(pre_out, self.outputs.view());
                assert(em_all[em_rm.len() as int] == ref_out);
                assert(em_all.contains(ref_out));
                assert forall|i: int|
                    0 <= i < old(self).demands@.len()
                    && !demands_has(self.demands@, old(self).demands@[i].gpu, old(self).demands@[i].deployment, old(self).demands@[i].epoch)
                implies em_all.contains(ReclaimOutput::LiftReclaim {
                    gpu: old(self).demands@[i].gpu,
                    deployment: old(self).demands@[i].deployment,
                    epoch: old(self).demands@[i].epoch,
                }) by {
                    let target = ReclaimOutput::LiftReclaim {
                        gpu: old(self).demands@[i].gpu,
                        deployment: old(self).demands@[i].deployment,
                        epoch: old(self).demands@[i].epoch,
                    };
                    let k = choose|k: int| 0 <= k < em_rm.len() && em_rm[k] == target;
                    assert(em_all[k] == target);
                };
            }
        }
    }

    /// Behavioral step relation for `<ReclaimQueue as Machine>::spec_step` covering all 14
    /// `ReclaimInput` variants and their state and output guarantees.
    pub closed spec fn machine_step(pre: Self, post: Self, input: ReclaimInput) -> bool {
        let em = emitted_outputs(pre.outputs.view(), post.outputs.view());
        &&& post.wf()
        &&& outputs_grew(pre.outputs.view(), post.outputs.view())
        &&& match input {
            ReclaimInput::ProcConnected {
                proc_id,
                deployment,
                epoch,
                reclaimable,
            } => {
                &&& (reclaimable ==> reclaimable_has(post.reclaimable_epochs@, deployment, epoch))
                &&& (!reclaimable ==> post.reclaimable_epochs@ == pre.reclaimable_epochs@)
                &&& live_contains(post.live_procs@, proc_id)
                &&& post.windows@ == pre.windows@
                &&& post.window_waiters@ == pre.window_waiters@
                &&& post.pending@ == pre.pending@
                &&& post.overruns@ == pre.overruns@
                &&& post.demands@ == pre.demands@
                &&& (live_contains(pre.live_procs@, proc_id) ==> (
                    post.live_procs@ == pre.live_procs@ && em.len() == 0
                ))
                &&& (!live_contains(pre.live_procs@, proc_id) ==> forall|di: int|
                    0 <= di < pre.demands@.len()
                    && pre.demands@[di].deployment == deployment
                    && pre.demands@[di].epoch == epoch
                    && !pre.demands@[di].exhausted ==>
                        em.contains(ReclaimOutput::SendReclaim {
                            proc_id,
                            gpu: pre.demands@[di].gpu,
                            deployment,
                            epoch,
                            bytes: pre.demands@[di].bytes,
                        }))
            }
            ReclaimInput::EpochRetired { deployment, epoch } => {
                &&& !reclaimable_has(post.reclaimable_epochs@, deployment, epoch)
                &&& post.live_procs@ == pre.live_procs@
                &&& post.windows@ == pre.windows@
                &&& post.window_waiters@ == pre.window_waiters@
                &&& post.pending@ == pre.pending@
                &&& post.overruns@ == pre.overruns@
                &&& post.demands@ == pre.demands@
                &&& em.len() == 0
            }
            ReclaimInput::ProcGone { proc_id } => {
                &&& !live_contains(post.live_procs@, proc_id)
                &&& owner_purged(pre, post, WindowOwner::Proc(proc_id), em)
            }
            ReclaimInput::TransferServerGone => {
                &&& post.live_procs@ == pre.live_procs@
                &&& owner_purged(pre, post, WindowOwner::TransferServer, em)
            }
            ReclaimInput::EnterWindow { owner, gpu, tag } => {
                &&& post.live_procs@ == pre.live_procs@
                &&& post.pending@ == pre.pending@
                &&& post.overruns@ == pre.overruns@
                &&& post.reclaimable_epochs@ == pre.reclaimable_epochs@
                &&& post.demands@ == pre.demands@
                &&& em.len() == 1
                &&& if !owner_live(pre.live_procs@, owner) {
                    post.windows@ == pre.windows@
                        && post.window_waiters@ == pre.window_waiters@
                        && em[0] == ReclaimOutput::WindowRefused { owner, gpu, tag }
                } else if !windows_has(pre.windows@, gpu) {
                    windows_has(post.windows@, gpu)
                        && em[0] == ReclaimOutput::WindowGranted { owner, gpu, tag }
                } else {
                    em[0] == ReclaimOutput::WindowQueued { owner, gpu, tag }
                        || (post.windows@ == pre.windows@
                            && post.window_waiters@ == pre.window_waiters@
                            && em[0] == ReclaimOutput::WindowRefused { owner, gpu, tag })
                }
            }
            ReclaimInput::ExitWindow { owner, gpu } => {
                &&& post.live_procs@ == pre.live_procs@
                &&& post.pending@ == pre.pending@
                &&& post.overruns@ == pre.overruns@
                &&& post.reclaimable_epochs@ == pre.reclaimable_epochs@
                &&& post.demands@ == pre.demands@
                &&& if exists|w: int| 0 <= w < pre.windows@.len()
                    && pre.windows@[w].0 == gpu
                    && pre.windows@[w].1 == owner
                {
                    &&& em.len() >= 1
                    &&& em[0] == ReclaimOutput::WindowExited { owner, gpu }
                    &&& if exists|q: int| 0 <= q < pre.window_waiters@.len()
                        && pre.window_waiters@[q].0 == gpu
                    {
                        windows_has(post.windows@, gpu)
                            && em.len() == 2
                            && em[1] is WindowGranted
                    } else {
                        !windows_has(post.windows@, gpu)
                    }
                } else {
                    post.windows@ == pre.windows@
                        && post.window_waiters@ == pre.window_waiters@
                        && em =~= seq![ReclaimOutput::WindowRefused { owner, gpu, tag: 0 }]
                }
            }
            ReclaimInput::SetOverrun {
                owner,
                gpu,
                item,
                bytes,
                ..
            } => {
                &&& post.live_procs@ == pre.live_procs@
                &&& post.windows@ == pre.windows@
                &&& post.window_waiters@ == pre.window_waiters@
                &&& post.reclaimable_epochs@ == pre.reclaimable_epochs@
                &&& (bytes == 0 ==> (
                    !overruns_has(post.overruns@, owner, gpu, item)
                        && post.pending@ == pre.pending@
                        && lifted_demands_emitted(pre.demands@, post.demands@, em)
                ))
                &&& (bytes > 0 && !owner_live(pre.live_procs@, owner) ==> (
                    post.pending@ == pre.pending@
                        && post.overruns@ == pre.overruns@
                        && post.demands@ == pre.demands@
                        && em.len() == 0
                ))
                &&& (bytes > 0 && owner_live(pre.live_procs@, owner) ==> (
                    overruns_has(post.overruns@, owner, gpu, item)
                        && lifted_demands_emitted(pre.demands@, post.demands@, em)
                        && changed_demands_notified(post.live_procs@, pre.demands@, post.demands@, em)
                ))
            }
            ReclaimInput::Enqueue {
                id,
                requester,
                gpu,
                ..
            } => {
                &&& post.live_procs@ == pre.live_procs@
                &&& post.windows@ == pre.windows@
                &&& post.window_waiters@ == pre.window_waiters@
                &&& post.overruns@ == pre.overruns@
                &&& post.reclaimable_epochs@ == pre.reclaimable_epochs@
                &&& {
                    ||| (
                        pending_has(post.pending@, id)
                            && em.contains(ReclaimOutput::PendingQueued { id, gpu })
                            && (forall|k: int| 0 <= k < em.len() ==> !output_refuses_id(em[k], id))
                            && lifted_demands_emitted(pre.demands@, post.demands@, em)
                            && changed_demands_notified(post.live_procs@, pre.demands@, post.demands@, em)
                    )
                    ||| (
                        post.pending@ == pre.pending@
                            && post.demands@ == pre.demands@
                            && em.len() == 1
                            && exists|r: ReclaimRefusal|
                                em[0] == ReclaimOutput::PendingRefused { id, requester, gpu, reason: r }
                    )
                }
            }
            ReclaimInput::Promote { id, bytes, .. } => {
                &&& post.live_procs@ == pre.live_procs@
                &&& post.windows@ == pre.windows@
                &&& post.window_waiters@ == pre.window_waiters@
                &&& post.overruns@ == pre.overruns@
                &&& post.reclaimable_epochs@ == pre.reclaimable_epochs@
                &&& lifted_demands_emitted(pre.demands@, post.demands@, em)
                &&& if bytes == 0
                    || !exists|i: int|
                        0 <= i < pre.pending@.len()
                        && pre.pending@[i].id == id
                        && pre.pending@[i].bytes == 0
                        && pending_is_head(pre.pending@, i)
                {
                    post.pending@ == pre.pending@
                        && post.demands@ == pre.demands@
                        && em.len() == 0
                } else {
                    ||| (
                        exists|ki: int| 0 <= ki < post.pending@.len()
                            && post.pending@[ki].id == id
                            && post.pending@[ki].bytes == bytes
                        && (forall|k: int| 0 <= k < em.len() ==> !output_refuses_id(em[k], id))
                        && changed_demands_notified(post.live_procs@, pre.demands@, post.demands@, em)
                    )
                    ||| (
                        !pending_has(post.pending@, id)
                            && exists|req: WindowOwner, g: LocationId, r: ReclaimRefusal|
                                (r == ReclaimRefusal::NothingToReclaim || r == ReclaimRefusal::Exhausted)
                                && em.contains(ReclaimOutput::PendingRefused {
                                    id,
                                    requester: req,
                                    gpu: g,
                                    reason: r,
                                })
                    )
                }
            }
            ReclaimInput::Reclaimed { proc_id, gpu, exhausted } => {
                &&& post.live_procs@ == pre.live_procs@
                &&& post.windows@ == pre.windows@
                &&& post.window_waiters@ == pre.window_waiters@
                &&& post.overruns@ == pre.overruns@
                &&& post.reclaimable_epochs@ == pre.reclaimable_epochs@
                &&& if !live_contains(pre.live_procs@, proc_id) {
                    post.pending@ == pre.pending@
                        && post.demands@ == pre.demands@
                        && em.len() == 0
                } else {
                    exists|li: int| 0 <= li < pre.live_procs@.len()
                        && pre.live_procs@[li].0 == proc_id
                        && ({
                            let d = pre.live_procs@[li].1;
                            let e = pre.live_procs@[li].2;
                            if !exhausted {
                                &&& post.pending@ == pre.pending@
                                &&& post.demands@ == pre.demands@
                                &&& if overruns_target(pre.overruns@, gpu, d, e)
                                    && exists|di: int|
                                        0 <= di < pre.demands@.len()
                                        && pre.demands@[di].gpu == gpu
                                        && pre.demands@[di].deployment == d
                                        && pre.demands@[di].epoch == e
                                        && !pre.demands@[di].exhausted
                                {
                                    exists|di: int|
                                        0 <= di < pre.demands@.len()
                                        && pre.demands@[di].gpu == gpu
                                        && pre.demands@[di].deployment == d
                                        && pre.demands@[di].epoch == e
                                        && !pre.demands@[di].exhausted
                                        && em =~= seq![
                                            ReclaimOutput::RetryPending { gpu },
                                            ReclaimOutput::SendReclaim {
                                                proc_id,
                                                gpu,
                                                deployment: d,
                                                epoch: e,
                                                bytes: pre.demands@[di].bytes,
                                            },
                                        ]
                                } else {
                                    em =~= seq![ReclaimOutput::RetryPending { gpu }]
                                }
                            } else {
                                &&& (forall|di: int|
                                    0 <= di < post.demands@.len()
                                    && post.demands@[di].gpu == gpu
                                    && post.demands@[di].deployment == d
                                    && post.demands@[di].epoch == e ==>
                                        post.demands@[di].exhausted)
                                &&& (forall|pi: int|
                                    0 <= pi < pre.pending@.len()
                                    && pre.pending@[pi].bytes == 0 ==>
                                        pending_has(post.pending@, pre.pending@[pi].id))
                                &&& lifted_demands_emitted(pre.demands@, post.demands@, em)
                            }
                        })
                }
            }
            ReclaimInput::TargetReleased { gpu, deployment, epoch } => {
                &&& post.live_procs@ == pre.live_procs@
                &&& post.windows@ == pre.windows@
                &&& post.window_waiters@ == pre.window_waiters@
                &&& post.reclaimable_epochs@ == pre.reclaimable_epochs@
                &&& post.pending@.len() == pre.pending@.len()
                &&& (forall|i: int| 0 <= i < post.pending@.len() ==> post.pending@[i].id == pre.pending@[i].id)
                &&& !demands_has(post.demands@, gpu, deployment, epoch)
                &&& lifted_demands_emitted(pre.demands@, post.demands@, em)
            }
            ReclaimInput::Resolve { id, granted } => {
                &&& post.live_procs@ == pre.live_procs@
                &&& post.windows@ == pre.windows@
                &&& post.window_waiters@ == pre.window_waiters@
                &&& post.overruns@ == pre.overruns@
                &&& post.reclaimable_epochs@ == pre.reclaimable_epochs@
                &&& if !pending_has(pre.pending@, id) {
                    post.pending@ == pre.pending@
                        && post.demands@ == pre.demands@
                        && em.len() == 0
                } else if granted {
                    !pending_has(post.pending@, id)
                        && (exists|req: WindowOwner, g: LocationId|
                            em.contains(ReclaimOutput::PendingGranted { id, requester: req, gpu: g }))
                        && lifted_demands_emitted(pre.demands@, post.demands@, em)
                } else {
                    ||| (
                        post.pending@ == pre.pending@
                            && post.demands@ == pre.demands@
                            && em.len() == 0
                    )
                    ||| (
                        !pending_has(post.pending@, id)
                            && (exists|req: WindowOwner, g: LocationId|
                                em.contains(ReclaimOutput::PendingRefused {
                                    id,
                                    requester: req,
                                    gpu: g,
                                    reason: ReclaimRefusal::Exhausted,
                                }))
                            && lifted_demands_emitted(pre.demands@, post.demands@, em)
                    )
                }
            }
            ReclaimInput::Expire { deployment, epoch } => {
                &&& post.live_procs@ == pre.live_procs@
                &&& post.windows@ == pre.windows@
                &&& post.window_waiters@ == pre.window_waiters@
                &&& post.overruns@ == pre.overruns@
                &&& post.reclaimable_epochs@ == pre.reclaimable_epochs@
                &&& (forall|i: int| 0 <= i < post.pending@.len() ==>
                    !(post.pending@[i].deployment == Some(deployment)
                        && post.pending@[i].epoch == Some(epoch)))
                &&& (forall|p: int|
                    0 <= p < pre.pending@.len()
                    && pre.pending@[p].deployment == Some(deployment)
                    && pre.pending@[p].epoch == Some(epoch) ==>
                        em.contains(ReclaimOutput::PendingRefused {
                            id: pre.pending@[p].id,
                            requester: pre.pending@[p].requester,
                            gpu: pre.pending@[p].gpu,
                            reason: ReclaimRefusal::Deadline,
                        }))
                &&& lifted_demands_emitted(pre.demands@, post.demands@, em)
            }
            ReclaimInput::ExpireOne { id } => {
                &&& post.live_procs@ == pre.live_procs@
                &&& post.windows@ == pre.windows@
                &&& post.window_waiters@ == pre.window_waiters@
                &&& post.overruns@ == pre.overruns@
                &&& post.reclaimable_epochs@ == pre.reclaimable_epochs@
                &&& !pending_has(post.pending@, id)
                &&& if pending_has(pre.pending@, id) {
                    (exists|req: WindowOwner, g: LocationId|
                        em.contains(ReclaimOutput::PendingRefused {
                            id,
                            requester: req,
                            gpu: g,
                            reason: ReclaimRefusal::Deadline,
                        }))
                        && lifted_demands_emitted(pre.demands@, post.demands@, em)
                } else {
                    post.pending@ == pre.pending@
                        && post.demands@ == pre.demands@
                        && em.len() == 0
                }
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

    open spec fn spec_step(pre: Self, post: Self, input: Self::Input) -> bool {
        Self::machine_step(pre, post, input)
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
                self.do_enqueue(id, requester, gpu, (deployment, epoch), bytes, targets);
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

    #[test]
    fn epoch_zero_self_target_is_stripped_without_contradictory_outputs() {
        let mut q = ReclaimQueue::new();
        connect(&mut q, 10, 1, 0);
        connect(&mut q, 11, 1, 1);
        let _ = machine::drain(&mut q);

        // `epoch == Some(0)` targeting `(1, 0)` must strip self and refuse with `NothingToReclaim`
        // (never emitting both `PendingRefused` and `PendingQueued`).
        q.take(ReclaimInput::Enqueue {
            id: 500,
            requester: WindowOwner::Proc(10),
            gpu: 0,
            deployment: Some(1),
            epoch: Some(0),
            bytes: 128,
            targets: vec![(1, 0)],
        });
        assert_eq!(
            machine::drain(&mut q),
            vec![ReclaimOutput::PendingRefused {
                id: 500,
                requester: WindowOwner::Proc(10),
                gpu: 0,
                reason: ReclaimRefusal::NothingToReclaim,
            }]
        );
        assert!(q.pending_on(0).is_empty());
        assert!(q.demands().is_empty());

        // Daemon/non-epoch caller using `epoch: Some(0)` targeting live epoch `(1, 1)` still works
        // cleanly and survives `evict_targeted_pending`.
        q.take(ReclaimInput::Enqueue {
            id: 501,
            requester: WindowOwner::Proc(10),
            gpu: 0,
            deployment: Some(1),
            epoch: Some(0),
            bytes: 128,
            targets: vec![(1, 0), (1, 1)],
        });
        let out = machine::drain(&mut q);
        assert!(out.contains(&ReclaimOutput::PendingQueued { id: 501, gpu: 0 }));
        assert!(
            !out.iter()
                .any(|o| matches!(o, ReclaimOutput::PendingRefused { id: 501, .. }))
        );
        assert_eq!(q.pending_on(0), vec![501]);
        assert!(!q.has_demand_targeting(0, 1, 0));
        assert!(q.has_demand_targeting(0, 1, 1));
    }

    #[test]
    fn raising_demand_past_exhausted_bound_clears_exhausted_and_renotifies() {
        let mut q = ReclaimQueue::new();
        connect(&mut q, 10, 1, 1);
        connect(&mut q, 11, 2, 1);
        connect(&mut q, 20, 1, 2);
        connect(&mut q, 30, 1, 2);
        let _ = machine::drain(&mut q);

        // Request 600 targets `(1, 1)` and `(2, 1)` at 200 bytes; `(1, 1)` reports exhausted while
        // `(2, 1)` stays live, leaving demand `(0, 1, 1)` at `bytes = 200, exhausted = true`.
        q.take(ReclaimInput::Enqueue {
            id: 600,
            requester: WindowOwner::Proc(20),
            gpu: 0,
            deployment: Some(1),
            epoch: Some(2),
            bytes: 200,
            targets: vec![(1, 1), (2, 1)],
        });
        let _ = machine::drain(&mut q);
        q.take(ReclaimInput::Reclaimed {
            proc_id: 10,
            gpu: 0,
            exhausted: true,
        });
        let _ = machine::drain(&mut q);
        assert!(
            q.demands()
                .iter()
                .any(|d| d.deployment == 1 && d.epoch == 1 && d.bytes == 200 && d.exhausted)
        );

        // Request 601 targets ONLY `(1, 1)` at 400 bytes (> 200). Even though entry 600 (200 B) is
        // visited before 601 (400 B) during `rebuild_demands`, the finalized demand grows to 400 B
        // so `exhausted` MUST clear to `false` and `(1, 1)` must receive `SendReclaim(400)`.
        q.take(ReclaimInput::Enqueue {
            id: 601,
            requester: WindowOwner::Proc(30),
            gpu: 0,
            deployment: Some(1),
            epoch: Some(2),
            bytes: 400,
            targets: vec![(1, 1)],
        });
        let out = machine::drain(&mut q);
        assert_eq!(
            out,
            vec![
                ReclaimOutput::PendingQueued { id: 601, gpu: 0 },
                ReclaimOutput::SendReclaim {
                    proc_id: 10,
                    gpu: 0,
                    deployment: 1,
                    epoch: 1,
                    bytes: 400,
                },
            ]
        );
        assert_eq!(q.pending_on(0), vec![600, 601]);
        assert!(
            q.demands()
                .iter()
                .any(|d| d.deployment == 1 && d.epoch == 1 && d.bytes == 400 && !d.exhausted)
        );
    }

    #[test]
    fn set_overrun_notifies_new_targets_at_same_bytes_and_skips_idempotent_repeat() {
        let mut q = ReclaimQueue::new();
        connect(&mut q, 10, 1, 1);
        connect(&mut q, 11, 2, 1);
        let _ = machine::drain(&mut q);

        // Initial overrun targeting `(1, 1)` notifies proc 10.
        q.take(ReclaimInput::SetOverrun {
            owner: WindowOwner::TransferServer,
            gpu: 0,
            item: 1,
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

        // Updating overrun at the SAME `bytes = 300` with a new target `(2, 1)` notifies ONLY proc
        // 11 (without re-spamming proc 10).
        q.take(ReclaimInput::SetOverrun {
            owner: WindowOwner::TransferServer,
            gpu: 0,
            item: 1,
            bytes: 300,
            targets: vec![(1, 1), (2, 1)],
        });
        assert_eq!(
            machine::drain(&mut q),
            vec![ReclaimOutput::SendReclaim {
                proc_id: 11,
                gpu: 0,
                deployment: 2,
                epoch: 1,
                bytes: 300,
            }]
        );

        // Idempotent repeat emits nothing.
        q.take(ReclaimInput::SetOverrun {
            owner: WindowOwner::TransferServer,
            gpu: 0,
            item: 1,
            bytes: 300,
            targets: vec![(1, 1), (2, 1)],
        });
        assert!(machine::drain(&mut q).is_empty());
    }

    #[test]
    fn reclaimed_progress_notifies_only_responder_when_overrun_targeted() {
        let mut q = ReclaimQueue::new();
        connect(&mut q, 10, 1, 1);
        connect(&mut q, 11, 1, 1);
        connect(&mut q, 20, 2, 1);
        connect(&mut q, 30, 3, 2);
        let _ = machine::drain(&mut q);

        // Overrun targets `(1, 1)` only; pending entry targets `(2, 1)` only.
        q.take(ReclaimInput::SetOverrun {
            owner: WindowOwner::TransferServer,
            gpu: 0,
            item: 1,
            bytes: 300,
            targets: vec![(1, 1)],
        });
        q.take(ReclaimInput::Enqueue {
            id: 700,
            requester: WindowOwner::Proc(30),
            gpu: 0,
            deployment: Some(3),
            epoch: Some(2),
            bytes: 200,
            targets: vec![(2, 1)],
        });
        let _ = machine::drain(&mut q);

        // Proc 10 of overrun-targeted epoch `(1, 1)` reports progress: only proc 10 is re-notified
        // (sibling proc 11 of `(1, 1)` is NOT spammed).
        q.take(ReclaimInput::Reclaimed {
            proc_id: 10,
            gpu: 0,
            exhausted: false,
        });
        assert_eq!(
            machine::drain(&mut q),
            vec![
                ReclaimOutput::RetryPending { gpu: 0 },
                ReclaimOutput::SendReclaim {
                    proc_id: 10,
                    gpu: 0,
                    deployment: 1,
                    epoch: 1,
                    bytes: 300,
                },
            ]
        );

        // Proc 20 of pending-only epoch `(2, 1)` reports progress while GPU 0 has an unrelated
        // overrun on `(1, 1)`: emits only `RetryPending`, zero spurious `SendReclaim`.
        q.take(ReclaimInput::Reclaimed {
            proc_id: 20,
            gpu: 0,
            exhausted: false,
        });
        assert_eq!(
            machine::drain(&mut q),
            vec![ReclaimOutput::RetryPending { gpu: 0 }]
        );
    }

    #[test]
    fn is_quiescent_checks_windows_pending_overruns_and_demands() {
        let mut q = ReclaimQueue::new();
        assert!(q.is_quiescent());

        // Live processes and reclaimable epochs alone remain quiescent.
        connect(&mut q, 10, 1, 1);
        connect(&mut q, 20, 2, 1);
        let _ = machine::drain(&mut q);
        assert!(q.is_quiescent());

        // Active window -> non-quiescent until exited.
        q.take(ReclaimInput::EnterWindow {
            owner: WindowOwner::Proc(10),
            gpu: 0,
            tag: 1,
        });
        let _ = machine::drain(&mut q);
        assert!(!q.is_quiescent());

        q.take(ReclaimInput::ExitWindow {
            owner: WindowOwner::Proc(10),
            gpu: 0,
        });
        let _ = machine::drain(&mut q);
        assert!(q.is_quiescent());

        // Active driver overrun + standing demand -> non-quiescent until cleared.
        q.take(ReclaimInput::SetOverrun {
            owner: WindowOwner::TransferServer,
            gpu: 0,
            item: 1,
            bytes: 256,
            targets: vec![(1, 1)],
        });
        let _ = machine::drain(&mut q);
        assert!(!q.is_quiescent());

        q.take(ReclaimInput::SetOverrun {
            owner: WindowOwner::TransferServer,
            gpu: 0,
            item: 1,
            bytes: 0,
            targets: vec![],
        });
        let _ = machine::drain(&mut q);
        assert!(q.is_quiescent());

        // Pending request -> non-quiescent until resolved.
        q.take(ReclaimInput::Enqueue {
            id: 99,
            requester: WindowOwner::Proc(20),
            gpu: 0,
            deployment: Some(2),
            epoch: Some(1),
            bytes: 128,
            targets: vec![(1, 1)],
        });
        let _ = machine::drain(&mut q);
        assert!(!q.is_quiescent());

        q.take(ReclaimInput::Resolve {
            id: 99,
            granted: true,
        });
        let _ = machine::drain(&mut q);
        assert!(q.is_quiescent());
    }

    #[test]
    fn image_restore_round_trips_all_state_and_rejects_corrupted_images() {
        let mut q = ReclaimQueue::new();
        connect(&mut q, 10, 1, 1);
        connect(&mut q, 20, 1, 2);
        connect(&mut q, 30, 2, 1);
        q.take(ReclaimInput::EnterWindow {
            owner: WindowOwner::Proc(10),
            gpu: 0,
            tag: 11,
        });
        q.take(ReclaimInput::EnterWindow {
            owner: WindowOwner::Proc(20),
            gpu: 0,
            tag: 12,
        });
        q.take(ReclaimInput::SetOverrun {
            owner: WindowOwner::TransferServer,
            gpu: 0,
            item: 1,
            bytes: 300,
            targets: vec![(1, 1)],
        });
        q.take(ReclaimInput::Enqueue {
            id: 501,
            requester: WindowOwner::Proc(30),
            gpu: 0,
            deployment: Some(2),
            epoch: Some(1),
            bytes: 150,
            targets: vec![(1, 1)],
        });
        let _ = machine::drain(&mut q);

        // Lossless snapshot & restore preserves windows, waiters, overruns, pending, demands.
        let img = q.image();
        let mut restored = ReclaimQueue::restore(img.clone()).expect("valid image restores");
        assert_eq!(restored.image(), img);
        assert!(!restored.is_quiescent());
        assert_eq!(restored.window_holder(0), Some(WindowOwner::Proc(10)));
        assert_eq!(restored.overrun_on(0), 300);
        assert_eq!(restored.pending_on(0), vec![501]);
        assert!(restored.has_demand_targeting(0, 1, 1));

        // Restored machine continues operating seamlessly (new proc of `(1, 1)` receives standing demand).
        connect(&mut restored, 11, 1, 1);
        assert_eq!(
            machine::drain(&mut restored),
            vec![ReclaimOutput::SendReclaim {
                proc_id: 11,
                gpu: 0,
                deployment: 1,
                epoch: 1,
                bytes: 300,
            }]
        );

        // Fail-closed rejection on each violated invariant.
        let mut dup_proc = img.clone();
        dup_proc.live_procs.push((10, 1, 1));
        assert!(ReclaimQueue::restore(dup_proc).is_none());

        let mut dead_holder = img.clone();
        dead_holder.windows[0].1 = WindowOwner::Proc(999);
        assert!(ReclaimQueue::restore(dead_holder).is_none());

        let mut orphan_waiter = img.clone();
        orphan_waiter
            .window_waiters
            .push((7, vec![(WindowOwner::TransferServer, 1)]));
        assert!(ReclaimQueue::restore(orphan_waiter).is_none());

        let mut zero_overrun = img.clone();
        zero_overrun.overruns[0].bytes = 0;
        assert!(ReclaimQueue::restore(zero_overrun).is_none());

        let mut unbacked_demand = img.clone();
        unbacked_demand.demands.push(ReclaimDemand {
            gpu: 9,
            deployment: 9,
            epoch: 9,
            bytes: 10,
            exhausted: false,
        });
        assert!(ReclaimQueue::restore(unbacked_demand).is_none());

        let mut undercovered_demand = img.clone();
        undercovered_demand.demands[0].bytes = 299;
        assert!(ReclaimQueue::restore(undercovered_demand).is_none());

        let mut self_demand = img.clone();
        self_demand.pending[0].deployment = Some(1);
        self_demand.pending[0].epoch = Some(1);
        assert!(ReclaimQueue::restore(self_demand).is_none());
    }
}

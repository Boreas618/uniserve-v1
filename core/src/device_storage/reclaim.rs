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

use super::types::{DeploymentId, EpochId, LocationId, ProcId};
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

/// Inputs to [`ReclaimQueue`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ReclaimInput {
    /// Worker process `proc_id` of `(deployment, epoch)` connected.
    ProcConnected {
        proc_id: ProcId,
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
    /// Enqueue a pending request `id` on `gpu` needing `bytes`, targeting `targets`.
    Enqueue {
        id: PendingId,
        requester: WindowOwner,
        gpu: LocationId,
        deployment: Option<DeploymentId>,
        epoch: Option<EpochId>,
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
/// and standing reclaim demands.
pub struct ReclaimQueue {
    live_procs: Vec<(ProcId, DeploymentId, EpochId)>,
    windows: Vec<(LocationId, WindowOwner, u64)>,
    window_waiters: Vec<(LocationId, Vec<(WindowOwner, u64)>)>,
    pending: Vec<PendingEntry>,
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

pub open spec fn spec_wf_core(
    live_procs: Seq<(ProcId, DeploymentId, EpochId)>,
    windows: Seq<(LocationId, WindowOwner, u64)>,
    window_waiters: Seq<(LocationId, Vec<(WindowOwner, u64)>)>,
    pending: Seq<PendingEntry>,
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
    // 4. Pending entries: unique PendingIds, positive bytes, unique targets, live requesters.
    &&& (forall|i: int, j: int|
        0 <= i < j < pending.len() ==> pending[i].id != pending[j].id)
    &&& (forall|i: int| 0 <= i < pending.len() ==> {
        let entry = #[trigger] pending[i];
        &&& entry.bytes > 0
        &&& owner_live(live_procs, entry.requester)
        &&& targets_unique(entry.targets@)
    })
}

pub open spec fn spec_wf_demands(
    pending: Seq<PendingEntry>,
    demands: Seq<ReclaimDemand>,
) -> bool {
    // 5. Standing reclaim demands: unique `(gpu, d, e)`, positive bytes, every demand backed
    //    by at least one live pending entry on `gpu` (no orphan reclaim demands).
    &&& (forall|i: int, j: int|
        0 <= i < j < demands.len() ==>
            (demands[i].gpu, demands[i].deployment, demands[i].epoch)
                != (demands[j].gpu, demands[j].deployment, demands[j].epoch))
    &&& (forall|i: int| 0 <= i < demands.len() ==> {
        let dem = #[trigger] demands[i];
        &&& dem.bytes > 0
        &&& exists|pi: int|
            0 <= pi < pending.len()
            && pending[pi].gpu == dem.gpu
            && targets_has(pending[pi].targets@, dem.deployment, dem.epoch)
    })
    // 6. Every target of every pending entry has a standing demand of at least `entry.bytes`.
    &&& (forall|pi: int, ti: int|
        0 <= pi < pending.len() && 0 <= ti < pending[pi].targets@.len() ==> {
            let tgt = #[trigger] pending[pi].targets@[ti];
            demand_covers(demands, pending[pi].gpu, tgt.0, tgt.1, pending[pi].bytes)
        })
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
    prev_demands: Seq<ReclaimDemand>,
    new_demands: Seq<ReclaimDemand>,
    di: int,
)
    requires
        spec_wf_demands(pending, prev_demands),
        0 <= di < prev_demands.len(),
        new_demands.len() == prev_demands.len(),
        forall|i: int| 0 <= i < prev_demands.len() && i != di ==> new_demands[i] == prev_demands[i],
        new_demands[di].gpu == prev_demands[di].gpu,
        new_demands[di].deployment == prev_demands[di].deployment,
        new_demands[di].epoch == prev_demands[di].epoch,
        new_demands[di].bytes == prev_demands[di].bytes,
    ensures
        spec_wf_demands(pending, new_demands),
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
        &&& exists|pi: int|
            0 <= pi < pending.len()
            && pending[pi].gpu == dem.gpu
            && targets_has(pending[pi].targets@, dem.deployment, dem.epoch)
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
}

impl ReclaimQueue {
    /// Structural and safety invariant preserved across every transition.
    pub closed spec fn wf(&self) -> bool {
        &&& spec_wf_core(self.live_procs@, self.windows@, self.window_waiters@, self.pending@)
        &&& spec_wf_demands(self.pending@, self.demands@)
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

    /// Number of pending requests across all GPUs.
    pub fn pending_len(&self) -> usize {
        self.pending.len()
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
            self.wf(),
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

    fn find_demand(&self, gpu: LocationId, d: DeploymentId, e: EpochId) -> (res: Option<usize>)
        requires
            self.wf(),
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

    /// Merges every target of one pending entry `entry` into `next`.
    fn add_entry_demands(
        next: &mut Vec<ReclaimDemand>,
        prev_demands: &Vec<ReclaimDemand>,
        entry: &PendingEntry,
    )
        requires
            entry.bytes > 0,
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
                &&& dem.gpu == entry.gpu
                &&& targets_has(entry.targets@, dem.deployment, dem.epoch)
            },
            forall|tj: int| 0 <= tj < entry.targets@.len() ==> {
                let tgt = #[trigger] entry.targets@[tj];
                demand_covers(final(next)@, entry.gpu, tgt.0, tgt.1, entry.bytes)
            },
    {
        let gpu = entry.gpu;
        let bytes = entry.bytes;
        let mut ti: usize = 0;
        while ti < entry.targets.len()
            invariant
                0 <= ti <= entry.targets@.len(),
                gpu == entry.gpu,
                bytes == entry.bytes,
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
                    &&& targets_has(entry.targets@, dem.deployment, dem.epoch)
                },
                forall|tj: int| 0 <= tj < ti ==> {
                    let tgt = #[trigger] entry.targets@[tj];
                    demand_covers(next@, entry.gpu, tgt.0, tgt.1, entry.bytes)
                },
            decreases entry.targets@.len() - ti,
        {
            let (td, te) = entry.targets[ti];
            let ghost prev_next = next@;
            Self::upsert_demand(next, prev_demands, gpu, td, te, bytes);
            proof {
                assert(targets_has(entry.targets@, td, te)) by {
                    assert(entry.targets@[ti as int] == (td, te));
                };
                assert forall|tj: int| 0 <= tj <= ti implies {
                    let tgt = #[trigger] entry.targets@[tj];
                    demand_covers(next@, entry.gpu, tgt.0, tgt.1, entry.bytes)
                } by {
                    if tj < ti {
                        let tgt = entry.targets@[tj];
                        lemma_demand_covers_monotone(prev_next, next@, entry.gpu, tgt.0, tgt.1, entry.bytes);
                    } else {
                        assert(entry.targets@[tj] == (td, te));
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
        ensures
            final(self).wf(),
            final(self).live_procs@ == old(self).live_procs@,
            final(self).windows@ == old(self).windows@,
            final(self).window_waiters@ == old(self).window_waiters@,
            final(self).pending@ == old(self).pending@,
    {
        // Step 1: scan every pending entry's targets to compute exact max bytes per `(gpu, d, e)`.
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
                self.live_procs@ == old(self).live_procs@,
                self.windows@ == old(self).windows@,
                self.window_waiters@ == old(self).window_waiters@,
                self.pending@ == old(self).pending@,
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
            proof {
                let pe = self.pending@[pi as int];
                assert(pe.bytes > 0);
            }
            Self::add_entry_demands(&mut next, &self.demands, &self.pending[pi]);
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
                        assert(pe.targets@[ti] == tgt);
                    }
                };
            }
            pi += 1;
        }

        // Step 2: emit `LiftReclaim` for any prior demand no longer present in `next`.
        self.emit_lifted_demands(&next);
        self.demands = next;
    }

    fn emit_lifted_demands(&mut self, next: &Vec<ReclaimDemand>)
        ensures
            final(self).live_procs@ == old(self).live_procs@,
            final(self).windows@ == old(self).windows@,
            final(self).window_waiters@ == old(self).window_waiters@,
            final(self).pending@ == old(self).pending@,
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

    /// Releases GPU `gpu`'s window held at `w_idx` and promotes the front FIFO waiter if any.
    fn release_window_at(&mut self, w_idx: usize)
        requires
            old(self).wf(),
            w_idx < old(self).windows@.len(),
        ensures
            final(self).wf(),
            final(self).live_procs@ == old(self).live_procs@,
            final(self).pending@ == old(self).pending@,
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
                && 0 <= u < final(self).window_waiters@[q].1@.len() ==> {
                    let w = #[trigger] final(self).window_waiters@[q].1@[u];
                    exists|oq: int, ou: int|
                        0 <= oq < old(self).window_waiters@.len()
                        && 0 <= ou < old(self).window_waiters@[oq].1@.len()
                        && w == old(self).window_waiters@[oq].1@[ou]
                },
    {
        let ghost old_wins = self.windows@;
        let ghost old_waiters = self.window_waiters@;
        let gpu = self.windows[w_idx].0;
        let q_pos = self.find_waiters(gpu);
        let _ = self.windows.remove(w_idx);
        if let Some(q_idx) = q_pos {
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
                    && 0 <= u < self.window_waiters@[q].1@.len() implies {
                        let w = #[trigger] self.window_waiters@[q].1@[u];
                        exists|oq: int, ou: int|
                            0 <= oq < old_waiters.len()
                            && 0 <= ou < old_waiters[oq].1@.len()
                            && w == old_waiters[oq].1@[ou]
                    } by {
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
        } else {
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
                assert forall|q: int, u: int|
                    0 <= q < self.window_waiters@.len()
                    && 0 <= u < self.window_waiters@[q].1@.len() implies {
                        let w = #[trigger] self.window_waiters@[q].1@[u];
                        exists|oq: int, ou: int|
                            0 <= oq < old_waiters.len()
                            && 0 <= ou < old_waiters[oq].1@.len()
                            && w == old_waiters[oq].1@[ou]
                    } by {
                    assert(self.window_waiters@[q].1@[u] == old_waiters[q].1@[u]);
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
        let mut kept: Vec<PendingEntry> = Vec::new();
        let mut pi: usize = 0;
        while pi < self.pending.len()
            invariant
                0 <= pi <= self.pending@.len(),
                self.wf(),
                forall|a: int| 0 <= a < self.windows@.len() ==> self.windows@[a].1 != owner,
                forall|a: int, u: int|
                    0 <= a < self.window_waiters@.len() && 0 <= u < self.window_waiters@[a].1@.len()
                        ==> self.window_waiters@[a].1@[u].0 != owner,
                forall|a: int, b: int| 0 <= a < b < kept@.len() ==> kept@[a].id != kept@[b].id,
                forall|a: int| 0 <= a < kept@.len() ==> {
                    &&& kept@[a].bytes > 0
                    &&& kept@[a].requester != owner
                    &&& owner_live(self.live_procs@, kept@[a].requester)
                    &&& targets_unique(kept@[a].targets@)
                    &&& exists|s: int| 0 <= s < pi && self.pending@[s].id == kept@[a].id
                },
            decreases self.pending@.len() - pi,
        {
            let entry = &self.pending[pi];
            if owner_eq(entry.requester, owner) {
                self.outputs.push_back(ReclaimOutput::PendingRefused {
                    id: entry.id,
                    requester: entry.requester,
                    gpu: entry.gpu,
                    reason: ReclaimRefusal::RequesterGone,
                });
            } else {
                let ghost prev_kept = kept@;
                proof {
                    let pe = self.pending@[pi as int];
                    assert(pe.bytes > 0);
                    assert(owner_live(self.live_procs@, pe.requester));
                    assert(targets_unique(pe.targets@));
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
                        &&& kept@[a].bytes > 0
                        &&& kept@[a].requester != owner
                        &&& owner_live(self.live_procs@, kept@[a].requester)
                        &&& targets_unique(kept@[a].targets@)
                        &&& exists|s: int| 0 <= s < pi + 1 && self.pending@[s].id == kept@[a].id
                    } by {
                        if a < prev_kept.len() {
                            let s = choose|s: int| 0 <= s < pi && self.pending@[s].id == prev_kept[a].id;
                            assert(self.pending@[s].id == kept@[a].id);
                        } else {
                            assert(kept@[a].targets@ =~= pe.targets@);
                            assert(targets_unique(kept@[a].targets@));
                            assert(self.pending@[pi as int].id == kept@[a].id);
                        }
                    };
                }
            }
            pi += 1;
        }
        self.pending = kept;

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
            }
            self.live_procs = next_live;
        }

        // Step 5: rebuild standing demands from surviving pending entries (keeping demands against
        // this departed process's epoch alive as long as another epoch's pending entry still needs it!).
        self.rebuild_demands();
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
    ) -> (res: Vec<(DeploymentId, EpochId)>)
        ensures
            targets_unique(res@),
    {
        let mut out: Vec<(DeploymentId, EpochId)> = Vec::new();
        let mut i: usize = 0;
        while i < raw.len()
            invariant
                0 <= i <= raw@.len(),
                targets_unique(out@),
            decreases raw@.len() - i,
        {
            let pair = raw[i];
            let is_self = match (self_dep, self_ep) {
                (Some(d), Some(e)) => pair.0 == d && pair.1 == e,
                _ => false,
            };
            if !is_self {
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

    fn do_proc_connected(&mut self, proc_id: ProcId, deployment: DeploymentId, epoch: EpochId)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
    {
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
        }
        // Re-emit every standing non-exhausted reclaim demand for `(deployment, epoch)` so a
        // relaunched predecessor immediately learns what it must reclaim.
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
        if bytes == 0 || !self.is_owner_live(requester) || self.find_pending(id).is_some() {
            self.outputs.push_back(ReclaimOutput::PendingRefused {
                id,
                requester,
                gpu,
                reason: ReclaimRefusal::Invalid,
            });
            return;
        }
        let targets = Self::dedup_targets(&raw_targets, deployment, epoch);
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

    /// Whether every target of `entry` is either absent or marked `exhausted` in `self.demands`.
    fn all_targets_exhausted(&self, entry: &PendingEntry) -> bool
        requires
            self.wf(),
    {
        let mut ti: usize = 0;
        while ti < entry.targets.len()
            invariant
                0 <= ti <= entry.targets@.len(),
                self.wf(),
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
                    prev_demands,
                    self.demands@,
                    di as int,
                );
            }
        }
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
            return;
        }
        self.mark_demand_exhausted(gpu, d, e);
        // Refuse any pending entry on `gpu` whose every target is now exhausted.
        let mut kept: Vec<PendingEntry> = Vec::new();
        let mut pi: usize = 0;
        while pi < self.pending.len()
            invariant
                0 <= pi <= self.pending@.len(),
                self.wf(),
                forall|a: int, b: int| 0 <= a < b < kept@.len() ==> kept@[a].id != kept@[b].id,
                forall|a: int| 0 <= a < kept@.len() ==> {
                    &&& kept@[a].bytes > 0
                    &&& owner_live(self.live_procs@, kept@[a].requester)
                    &&& targets_unique(kept@[a].targets@)
                    &&& exists|s: int| 0 <= s < pi && self.pending@[s].id == kept@[a].id
                },
            decreases self.pending@.len() - pi,
        {
            let entry = &self.pending[pi];
            if entry.gpu == gpu && self.all_targets_exhausted(entry) {
                self.outputs.push_back(ReclaimOutput::PendingRefused {
                    id: entry.id,
                    requester: entry.requester,
                    gpu,
                    reason: ReclaimRefusal::Exhausted,
                });
            } else {
                let ghost prev_kept = kept@;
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
                    assert forall|a: int| 0 <= a < kept@.len() implies {
                        &&& kept@[a].bytes > 0
                        &&& owner_live(self.live_procs@, kept@[a].requester)
                        &&& targets_unique(kept@[a].targets@)
                        &&& exists|s: int| 0 <= s < pi + 1 && self.pending@[s].id == kept@[a].id
                    } by {
                        if a < prev_kept.len() {
                            let s = choose|s: int| 0 <= s < pi && self.pending@[s].id == prev_kept[a].id;
                            assert(self.pending@[s].id == kept@[a].id);
                        } else {
                            assert(self.pending@[pi as int].id == kept@[a].id);
                        }
                    };
                }
            }
            pi += 1;
        }
        self.pending = kept;
        self.rebuild_demands();
    }

    fn do_target_released(&mut self, gpu: LocationId, deployment: DeploymentId, epoch: EpochId)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
    {
        let mut next_pending: Vec<PendingEntry> = Vec::new();
        let mut any_on_gpu = false;
        let mut pi: usize = 0;
        while pi < self.pending.len()
            invariant
                0 <= pi <= self.pending@.len(),
                self.wf(),
                forall|a: int, b: int|
                    0 <= a < b < next_pending@.len() ==> next_pending@[a].id != next_pending@[b].id,
                forall|a: int| 0 <= a < next_pending@.len() ==> {
                    &&& next_pending@[a].bytes > 0
                    &&& owner_live(self.live_procs@, next_pending@[a].requester)
                    &&& targets_unique(next_pending@[a].targets@)
                    &&& exists|s: int| 0 <= s < pi && self.pending@[s].id == next_pending@[a].id
                },
            decreases self.pending@.len() - pi,
        {
            let entry_gpu = self.pending[pi].gpu;
            if entry_gpu == gpu {
                any_on_gpu = true;
            }
            let mut filtered: Vec<(DeploymentId, EpochId)> = Vec::new();
            let mut ti: usize = 0;
            while ti < self.pending[pi].targets.len()
                invariant
                    0 <= pi < self.pending@.len(),
                    0 <= ti <= self.pending@[pi as int].targets@.len(),
                    entry_gpu == self.pending@[pi as int].gpu,
                    self.wf(),
                    targets_unique(filtered@),
                    forall|u: int| 0 <= u < filtered@.len() ==> {
                        let f = #[trigger] filtered@[u];
                        exists|s: int| 0 <= s < ti && self.pending@[pi as int].targets@[s] == f
                    },
                decreases self.pending@[pi as int].targets@.len() - ti,
            {
                let pair = self.pending[pi].targets[ti];
                if !(entry_gpu == gpu && pair.0 == deployment && pair.1 == epoch) {
                    let ghost prev_f = filtered@;
                    proof {
                        assert forall|u: int| 0 <= u < filtered@.len() implies filtered@[u] != pair by {
                            let f = filtered@[u];
                            let s = choose|s: int| 0 <= s < ti && self.pending@[pi as int].targets@[s] == f;
                            assert(self.pending@[pi as int].targets@[s] != self.pending@[pi as int].targets@[ti as int]);
                        };
                    }
                    filtered.push(pair);
                    proof {
                        assert forall|u: int| 0 <= u < filtered@.len() implies {
                            let f = #[trigger] filtered@[u];
                            exists|s: int| 0 <= s < ti + 1 && self.pending@[pi as int].targets@[s] == f
                        } by {
                            if u < prev_f.len() {
                                let s = choose|s: int| 0 <= s < ti && self.pending@[pi as int].targets@[s] == prev_f[u];
                                assert(self.pending@[pi as int].targets@[s] == filtered@[u]);
                            } else {
                                assert(self.pending@[pi as int].targets@[ti as int] == filtered@[u]);
                            }
                        };
                    }
                }
                ti += 1;
            }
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
                assert forall|a: int| 0 <= a < next_pending@.len() implies {
                    &&& next_pending@[a].bytes > 0
                    &&& owner_live(self.live_procs@, next_pending@[a].requester)
                    &&& targets_unique(next_pending@[a].targets@)
                    &&& exists|s: int| 0 <= s < pi + 1 && self.pending@[s].id == next_pending@[a].id
                } by {
                    if a < prev_np.len() {
                        let s = choose|s: int| 0 <= s < pi && self.pending@[s].id == prev_np[a].id;
                        assert(self.pending@[s].id == next_pending@[a].id);
                    } else {
                        assert(self.pending@[pi as int].id == next_pending@[a].id);
                    }
                };
            }
            pi += 1;
        }
        self.pending = next_pending;
        self.rebuild_demands();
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
            let entry = self.pending.remove(idx);
            self.outputs.push_back(ReclaimOutput::PendingGranted {
                id: entry.id,
                requester: entry.requester,
                gpu: entry.gpu,
            });
            self.rebuild_demands();
        } else if self.all_targets_exhausted(&self.pending[idx]) {
            let entry = self.pending.remove(idx);
            self.outputs.push_back(ReclaimOutput::PendingRefused {
                id: entry.id,
                requester: entry.requester,
                gpu: entry.gpu,
                reason: ReclaimRefusal::Exhausted,
            });
            self.rebuild_demands();
        }
    }

    fn do_expire(&mut self, deployment: DeploymentId, epoch: EpochId)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
    {
        let mut kept: Vec<PendingEntry> = Vec::new();
        let mut pi: usize = 0;
        while pi < self.pending.len()
            invariant
                0 <= pi <= self.pending@.len(),
                self.wf(),
                forall|a: int, b: int| 0 <= a < b < kept@.len() ==> kept@[a].id != kept@[b].id,
                forall|a: int| 0 <= a < kept@.len() ==> {
                    &&& kept@[a].bytes > 0
                    &&& owner_live(self.live_procs@, kept@[a].requester)
                    &&& targets_unique(kept@[a].targets@)
                    &&& exists|s: int| 0 <= s < pi && self.pending@[s].id == kept@[a].id
                },
            decreases self.pending@.len() - pi,
        {
            let entry = &self.pending[pi];
            if entry.deployment == Some(deployment) && entry.epoch == Some(epoch) {
                self.outputs.push_back(ReclaimOutput::PendingRefused {
                    id: entry.id,
                    requester: entry.requester,
                    gpu: entry.gpu,
                    reason: ReclaimRefusal::Deadline,
                });
            } else {
                let ghost prev_kept = kept@;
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
                    assert forall|a: int| 0 <= a < kept@.len() implies {
                        &&& kept@[a].bytes > 0
                        &&& owner_live(self.live_procs@, kept@[a].requester)
                        &&& targets_unique(kept@[a].targets@)
                        &&& exists|s: int| 0 <= s < pi + 1 && self.pending@[s].id == kept@[a].id
                    } by {
                        if a < prev_kept.len() {
                            let s = choose|s: int| 0 <= s < pi && self.pending@[s].id == prev_kept[a].id;
                            assert(self.pending@[s].id == kept@[a].id);
                        } else {
                            assert(self.pending@[pi as int].id == kept@[a].id);
                        }
                    };
                }
            }
            pi += 1;
        }
        self.pending = kept;
        self.rebuild_demands();
    }

    fn do_expire_one(&mut self, id: PendingId)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
    {
        if let Some(idx) = self.find_pending(id) {
            let entry = self.pending.remove(idx);
            self.outputs.push_back(ReclaimOutput::PendingRefused {
                id: entry.id,
                requester: entry.requester,
                gpu: entry.gpu,
                reason: ReclaimRefusal::Deadline,
            });
            self.rebuild_demands();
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
            ReclaimInput::ProcConnected { proc_id, deployment, epoch } => {
                self.do_proc_connected(proc_id, deployment, epoch);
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

    #[test]
    fn device_window_serializes_fifo_and_releases_on_holder_exit_or_crash() {
        let mut q = ReclaimQueue::new();
        q.take(ReclaimInput::ProcConnected {
            proc_id: 10,
            deployment: 1,
            epoch: 1,
        });
        q.take(ReclaimInput::ProcConnected {
            proc_id: 20,
            deployment: 1,
            epoch: 2,
        });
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
        q.take(ReclaimInput::ProcConnected {
            proc_id: 20,
            deployment: 1,
            epoch: 2,
        });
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
        q.take(ReclaimInput::ProcConnected {
            proc_id: 11,
            deployment: 1,
            epoch: 1,
        });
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
        q.take(ReclaimInput::ProcConnected {
            proc_id: 10,
            deployment: 1,
            epoch: 1,
        });
        q.take(ReclaimInput::ProcConnected {
            proc_id: 20,
            deployment: 1,
            epoch: 2,
        });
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
}

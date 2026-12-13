//! Verified bipartite mutual-exclusion gates, total lock-order tracker, and proof-only composed
//! deadlock-freedom model for HLSE's CUDA driver and stream-capture locks.
//!
//! Runtime execution uses two independent [`BipartiteGate`] instances (`CAPTURE_PLAN_GATE` and
//! `GATE`) wrapped by thin OS shells (`Mutex` + `Condvar`) plus one thread-local
//! [`ThreadLockState`] (`backends/platform/src/driver_gate.rs`). Composed multi-lock state
//! ([`GateSystem`]) exists strictly in ghost/proof code so runtime threads never share a combined
//! mutex across tiers while Verus proves mutual exclusion and wait-for graph acyclicity across the
//! exact lock combination executed in production:
//!
//! `LaunchBarrier (0) < DeviceWindow (1) < CapturePlan (2) < GraphDriver (3) < DriverGate (4)`.
//!
//! Collective groups acquire a single non-Copy `GroupHold` in one of two [`GroupMode`] variants
//! (`GraphSubmit`: Tier 2 Side A; `Eager`: Tier 1 Side B then Tier 2 Side A) released by the last
//! finishing member; every participating thread records its mode in [`ThreadLockState`] so any
//! attempt to wait on a lock held by itself or its group is refused immediately.

use vstd::prelude::*;

use crate::machine::Machine;

verus! {

/// Strictly ordered lock hierarchy across the process-wide CUDA driver synchronization surface.
///
/// Every blocking lock acquisition must satisfy `can_wait_for(rank)`: all locks already held by
/// the calling thread (directly or via group participation) must have rank strictly less than
/// `rank`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LockRank {
    /// Local TP step rendezvous barrier (`LaunchBarrier`).
    LaunchBarrier,
    /// Per-GPU local measurement/VMM window (`private::lock_device_window`).
    DeviceWindow,
    /// Tier 1 bipartite gate (`CAPTURE_PLAN_GATE`: Capture vs Plan / GroupHold::Eager).
    CapturePlan,
    /// Process-wide heavy CUDA graph driver serializer (`GRAPH_DRIVER_LOCK`).
    GraphDriver,
    /// Tier 2 bipartite gate (`GATE`: CollectiveSubmit / GraphLaunch / GroupHold vs DriverOp).
    DriverGate,
}

impl LockRank {
    /// Numeric total-order rank in specification code.
    pub open spec fn spec_rank(self) -> nat {
        match self {
            Self::LaunchBarrier => 0,
            Self::DeviceWindow => 1,
            Self::CapturePlan => 2,
            Self::GraphDriver => 3,
            Self::DriverGate => 4,
        }
    }

    /// Numeric total-order rank in executable code.
    pub const fn rank(self) -> (res: u8)
        ensures
            res as nat == self.spec_rank(),
    {
        match self {
            Self::LaunchBarrier => 0,
            Self::DeviceWindow => 1,
            Self::CapturePlan => 2,
            Self::GraphDriver => 3,
            Self::DriverGate => 4,
        }
    }
}

/// Lock combination held jointly by a collective thread group (`GroupHold`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GroupMode {
    /// Collective CUDA graph launch: holds Tier 2 Side A (`GATE`) only so background stream
    /// capture (`CAPTURE_PLAN_GATE` Side A) can proceed concurrently.
    GraphSubmit,
    /// Collective eager execution: holds Tier 1 Side B (`CAPTURE_PLAN_GATE`) followed by
    /// Tier 2 Side A (`GATE`).
    Eager,
}

impl GroupMode {
    /// Lowest lock rank acquired when entering this group mode.
    pub open spec fn spec_min_rank(self) -> LockRank {
        match self {
            Self::GraphSubmit => LockRank::DriverGate,
            Self::Eager => LockRank::CapturePlan,
        }
    }

    /// Lowest lock rank acquired when entering this group mode.
    pub const fn min_rank(self) -> (res: LockRank)
        ensures
            res == self.spec_min_rank(),
    {
        match self {
            Self::GraphSubmit => LockRank::DriverGate,
            Self::Eager => LockRank::CapturePlan,
        }
    }
}

/// Refusal reason returned when a thread violates re-entrancy, mutual exclusion, or lock order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GateError {
    /// Attempted to enter stream capture while holding a plan or eager group guard.
    CaptureWhilePlan,
    /// Attempted to enter planning / library load while holding a capture guard.
    PlanWhileCapture,
    /// Attempted to acquire a lock whose rank is not strictly above all locks already held by this
    /// thread (directly or through an active group hold).
    LockOrderViolation,
    /// Attempted to enter collective submission / graph launch while holding a `driver_op` guard.
    SubmitWhileDriverOp,
    /// Attempted to enter `driver_op` while holding a graph-launch guard or participating in an
    /// active group hold.
    DriverOpWhileSubmit,
    /// Attempted to join a group mode incompatible with another group mode already held.
    IncompatibleGroupMode,
    /// Attempted to exit a guard with zero active depth on the current thread.
    Underflow,
    /// Active counter or re-entrancy depth would overflow `usize`.
    Overflow,
}

/// Inputs to [`BipartiteGate`] as a [`Machine`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GateInput {
    /// Register a strict-priority deferred side-B caller.
    BeginDeferB,
    /// Unregister a strict-priority deferred side-B caller.
    EndDeferB,
    /// Register a waiting side-A caller.
    BeginWaitA,
    /// Complete entry onto side A (decrementing `waiters_a` when `waited == true`).
    FinishEnterA { waited: bool },
    /// Release one side-A holder and compute whether waiters/deferred callers must be woken.
    ExitA,
    /// Register a waiting fair-turn side-B caller.
    BeginWaitB,
    /// Complete entry onto side B (decrementing `waiters_b` when `waited == true`).
    FinishEnterB { waited: bool },
    /// Release one side-B holder and compute whether waiters/deferred callers must be woken.
    ExitB,
}

/// Outputs emitted by [`BipartiteGate`] as a [`Machine`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GateOutput {
    /// Whether the state transition was accepted (`true`) or refused (`false`).
    Ok(bool),
    /// Whether releasing the holder must wake waiting or deferred callers.
    Notify(bool),
}

/// Phase-alternating bipartite gate state (Tier 1 or Tier 2) with verified strict-priority Side-B
/// deferral and wake-up decisions.
///
/// Side A (`active_a`) and side B (`active_b`) are strictly mutually exclusive:
/// `!(active_a > 0 && active_b > 0)`.
/// Fair-turn Side-B callers register in `waiters_b` and alternate turns via `prefer_a`; strict-
/// priority Side-B callers defer via `should_defer_b` / `begin_defer_b` / `end_defer_b` without
/// setting `waiters_b`, allowing Side A strict priority while guaranteeing wake-up when Side A
/// drains.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BipartiteGate {
    /// Active holders on side A (Capture on Tier 1; CollectiveSubmit / GraphLaunch on Tier 2).
    pub(crate) active_a: usize,
    /// Active holders on side B (Plan / GroupHold::Eager on Tier 1; DriverOp on Tier 2).
    pub(crate) active_b: usize,
    /// Waiting callers on side A.
    pub(crate) waiters_a: usize,
    /// Fair-turn waiting callers on side B.
    pub(crate) waiters_b: usize,
    /// Strict-priority side-B callers deferring until `active_a == 0 && waiters_a == 0`.
    pub(crate) deferred_b: usize,
    /// Fairness turn bit used when both sides have waiters: `true` prefers side A.
    pub(crate) prefer_a: bool,
    /// Single pending output slot for [`Machine::next`] (zero heap allocation on hot path).
    pub(crate) pending_output: Option<GateOutput>,
}

impl BipartiteGate {
    /// Inductive invariant: side A and side B never overlap.
    pub open(in crate::graph_lease) spec fn inv(&self) -> bool {
        !(self.active_a > 0 && self.active_b > 0)
    }

    /// Spec constructor for an idle gate.
    pub open(in crate::graph_lease) spec fn spec_new() -> Self {
        Self {
            active_a: 0,
            active_b: 0,
            waiters_a: 0,
            waiters_b: 0,
            deferred_b: 0,
            prefer_a: true,
            pending_output: None,
        }
    }

    /// Creates an idle gate preferring side A on initial contention.
    pub const fn new() -> (res: Self)
        ensures
            res == Self::spec_new(),
            res.inv(),
    {
        Self {
            active_a: 0,
            active_b: 0,
            waiters_a: 0,
            waiters_b: 0,
            deferred_b: 0,
            prefer_a: true,
            pending_output: None,
        }
    }

    /// Active holders on side A.
    pub const fn active_a(&self) -> usize {
        self.active_a
    }

    /// Active holders on side B.
    pub const fn active_b(&self) -> usize {
        self.active_b
    }

    /// Waiting callers on side A.
    pub const fn waiters_a(&self) -> usize {
        self.waiters_a
    }

    /// Fair-turn waiting callers on side B.
    pub const fn waiters_b(&self) -> usize {
        self.waiters_b
    }

    /// Strict-priority deferred side-B callers.
    pub const fn deferred_b(&self) -> usize {
        self.deferred_b
    }

    /// Fairness turn bit (`true` prefers side A).
    pub const fn prefer_a(&self) -> bool {
        self.prefer_a
    }

    /// Spec version of [`Self::can_enter_a`].
    pub open(in crate::graph_lease) spec fn spec_can_enter_a(&self) -> bool {
        self.active_b == 0 && !(self.waiters_b > 0 && !self.prefer_a)
    }

    /// Spec version of [`Self::can_enter_b`].
    pub open(in crate::graph_lease) spec fn spec_can_enter_b(&self) -> bool {
        self.active_a == 0 && !(self.waiters_a > 0 && self.prefer_a)
    }

    /// Spec version of [`Self::should_defer_b`].
    pub open(in crate::graph_lease) spec fn spec_should_defer_b(&self) -> bool {
        self.active_a > 0 || self.waiters_a > 0
    }

    /// Whether side A may enter immediately without blocking.
    pub const fn can_enter_a(&self) -> (res: bool)
        ensures
            res <==> self.spec_can_enter_a(),
    {
        self.active_b == 0 && !(self.waiters_b > 0 && !self.prefer_a)
    }

    /// Whether side B may enter immediately without blocking.
    pub const fn can_enter_b(&self) -> (res: bool)
        ensures
            res <==> self.spec_can_enter_b(),
    {
        self.active_a == 0 && !(self.waiters_a > 0 && self.prefer_a)
    }

    /// Whether a strict-priority side-B caller must defer until active and waiting side-A callers
    /// drain to zero.
    pub const fn should_defer_b(&self) -> (res: bool)
        ensures
            res <==> self.spec_should_defer_b(),
    {
        self.active_a > 0 || self.waiters_a > 0
    }

    /// Registers a strict-priority deferred side-B caller without altering `waiters_b` or
    /// `prefer_a`.
    pub(crate) fn begin_defer_b(&mut self) -> (ok: bool)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self).active_a == old(self).active_a,
            final(self).active_b == old(self).active_b,
            final(self).waiters_a == old(self).waiters_a,
            final(self).waiters_b == old(self).waiters_b,
            final(self).prefer_a == old(self).prefer_a,
            ok ==> final(self).deferred_b == old(self).deferred_b + 1,
            !ok ==> *final(self) == *old(self),
    {
        if self.deferred_b == usize::MAX {
            return false;
        }
        self.deferred_b = self.deferred_b + 1;
        true
    }

    /// Unregisters a strict-priority deferred side-B caller after side A drained.
    pub(crate) fn end_defer_b(&mut self) -> (ok: bool)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self).active_a == old(self).active_a,
            final(self).active_b == old(self).active_b,
            final(self).waiters_a == old(self).waiters_a,
            final(self).waiters_b == old(self).waiters_b,
            final(self).prefer_a == old(self).prefer_a,
            ok ==> old(self).deferred_b > 0 && final(self).deferred_b + 1 == old(self).deferred_b,
            !ok ==> *final(self) == *old(self),
    {
        if self.deferred_b == 0 {
            return false;
        }
        self.deferred_b = self.deferred_b - 1;
        true
    }

    /// Registers a waiting side-A caller. When side B is currently active, sets `prefer_a = true`
    /// so newly arriving side-B callers wait behind this side-A caller instead of daisy-chaining.
    pub(crate) fn begin_wait_a(&mut self) -> (ok: bool)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self).active_a == old(self).active_a,
            final(self).active_b == old(self).active_b,
            final(self).waiters_b == old(self).waiters_b,
            final(self).deferred_b == old(self).deferred_b,
            ok ==> final(self).waiters_a == old(self).waiters_a + 1,
            ok && old(self).active_b > 0 ==> (
                final(self).prefer_a == true && !final(self).spec_can_enter_b()
            ),
            ok && old(self).active_b == 0 ==> final(self).prefer_a == old(self).prefer_a,
            !ok ==> *final(self) == *old(self),
    {
        if self.waiters_a == usize::MAX {
            return false;
        }
        self.waiters_a = self.waiters_a + 1;
        if self.active_b > 0 {
            self.prefer_a = true;
        }
        true
    }

    /// Completes entry onto side A once [`Self::can_enter_a`] holds.
    ///
    /// Once the final queued side-A waiter of the current turn enters while side-B waiters are
    /// pending, yields `prefer_a = false` so newly arriving side-A threads cannot daisy-chain a
    /// second wave ahead of waiting side-B callers.
    pub(crate) fn finish_enter_a(&mut self, waited: bool) -> (ok: bool)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            ok ==> old(self).spec_can_enter_a(),
            ok ==> old(self).active_b == 0,
            ok ==> final(self).active_a == old(self).active_a + 1,
            ok ==> final(self).active_b == 0,
            ok && waited ==> final(self).waiters_a + 1 == old(self).waiters_a,
            ok && !waited ==> final(self).waiters_a == old(self).waiters_a,
            ok ==> final(self).waiters_b == old(self).waiters_b,
            ok ==> final(self).deferred_b == old(self).deferred_b,
            ok && final(self).waiters_a == 0 && final(self).waiters_b > 0 ==> (
                final(self).prefer_a == false && !final(self).spec_can_enter_a()
            ),
            ok && !(final(self).waiters_a == 0 && final(self).waiters_b > 0)
                ==> final(self).prefer_a == old(self).prefer_a,
            !ok ==> *final(self) == *old(self),
    {
        if !self.can_enter_a() {
            return false;
        }
        if waited && self.waiters_a == 0 {
            return false;
        }
        if self.active_a == usize::MAX {
            return false;
        }
        if waited {
            self.waiters_a = self.waiters_a - 1;
        }
        self.active_a = self.active_a + 1;
        if self.waiters_a == 0 && self.waiters_b > 0 {
            self.prefer_a = false;
        }
        true
    }

    /// Releases one side-A holder and returns whether waiting or deferred threads must be woken.
    pub(crate) fn exit_a(&mut self) -> (notify: bool)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            old(self).active_a > 0 ==> final(self).active_a + 1 == old(self).active_a,
            old(self).active_a > 0 ==> final(self).active_b == old(self).active_b,
            old(self).active_a > 0 ==> final(self).waiters_a == old(self).waiters_a,
            old(self).active_a > 0 ==> final(self).waiters_b == old(self).waiters_b,
            old(self).active_a > 0 ==> final(self).deferred_b == old(self).deferred_b,
            old(self).active_a == 0 ==> (*final(self) == *old(self) && !notify),
            old(self).active_a == 1 && old(self).waiters_b > 0 ==> (
                final(self).prefer_a == false && notify == true
            ),
            old(self).active_a == 1 && old(self).waiters_b == 0 && old(self).waiters_a > 0 ==> (
                final(self).prefer_a == true && notify == true
            ),
            old(self).active_a == 1
                && old(self).waiters_b == 0
                && old(self).waiters_a == 0
                && old(self).deferred_b > 0 ==> notify == true,
            old(self).active_a == 1
                && old(self).waiters_b == 0
                && old(self).waiters_a == 0
                && old(self).deferred_b == 0 ==> notify == false,
            old(self).active_a > 1 ==> notify == false,
    {
        if self.active_a == 0 {
            return false;
        }
        self.active_a = self.active_a - 1;
        if self.active_a == 0 {
            if self.waiters_b > 0 {
                self.prefer_a = false;
                return true;
            }
            if self.waiters_a > 0 {
                self.prefer_a = true;
                return true;
            }
            if self.deferred_b > 0 {
                return true;
            }
        }
        false
    }

    /// Registers a waiting fair-turn side-B caller. When side A is currently active, sets
    /// `prefer_a = false` so newly arriving side-A callers (such as concurrent multi-worker
    /// background captures starting their next bucket) yield at the bucket boundary instead of
    /// daisy-chaining ahead of this side-B caller.
    pub(crate) fn begin_wait_b(&mut self) -> (ok: bool)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self).active_a == old(self).active_a,
            final(self).active_b == old(self).active_b,
            final(self).waiters_a == old(self).waiters_a,
            final(self).deferred_b == old(self).deferred_b,
            ok ==> final(self).waiters_b == old(self).waiters_b + 1,
            ok && old(self).active_a > 0 ==> (
                final(self).prefer_a == false && !final(self).spec_can_enter_a()
            ),
            ok && old(self).active_a == 0 ==> final(self).prefer_a == old(self).prefer_a,
            !ok ==> *final(self) == *old(self),
    {
        if self.waiters_b == usize::MAX {
            return false;
        }
        self.waiters_b = self.waiters_b + 1;
        if self.active_a > 0 {
            self.prefer_a = false;
        }
        true
    }

    /// Completes entry onto side B once [`Self::can_enter_b`] holds.
    ///
    /// Once the final queued side-B waiter of the current turn enters while side-A waiters are
    /// pending, yields `prefer_a = true` so newly arriving side-B threads cannot daisy-chain a
    /// second wave ahead of waiting side-A callers.
    pub(crate) fn finish_enter_b(&mut self, waited: bool) -> (ok: bool)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            ok ==> old(self).spec_can_enter_b(),
            ok ==> old(self).active_a == 0,
            ok ==> final(self).active_b == old(self).active_b + 1,
            ok ==> final(self).active_a == 0,
            ok && waited ==> final(self).waiters_b + 1 == old(self).waiters_b,
            ok && !waited ==> final(self).waiters_b == old(self).waiters_b,
            ok ==> final(self).waiters_a == old(self).waiters_a,
            ok ==> final(self).deferred_b == old(self).deferred_b,
            ok && final(self).waiters_b == 0 && final(self).waiters_a > 0 ==> (
                final(self).prefer_a == true && !final(self).spec_can_enter_b()
            ),
            ok && !(final(self).waiters_b == 0 && final(self).waiters_a > 0)
                ==> final(self).prefer_a == old(self).prefer_a,
            !ok ==> *final(self) == *old(self),
    {
        if !self.can_enter_b() {
            return false;
        }
        if waited && self.waiters_b == 0 {
            return false;
        }
        if self.active_b == usize::MAX {
            return false;
        }
        if waited {
            self.waiters_b = self.waiters_b - 1;
        }
        self.active_b = self.active_b + 1;
        if self.waiters_b == 0 && self.waiters_a > 0 {
            self.prefer_a = true;
        }
        true
    }

    /// Releases one side-B holder and returns whether waiting or deferred threads must be woken.
    pub(crate) fn exit_b(&mut self) -> (notify: bool)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            old(self).active_b > 0 ==> final(self).active_b + 1 == old(self).active_b,
            old(self).active_b > 0 ==> final(self).active_a == old(self).active_a,
            old(self).active_b > 0 ==> final(self).waiters_a == old(self).waiters_a,
            old(self).active_b > 0 ==> final(self).waiters_b == old(self).waiters_b,
            old(self).active_b > 0 ==> final(self).deferred_b == old(self).deferred_b,
            old(self).active_b == 0 ==> (*final(self) == *old(self) && !notify),
            old(self).active_b == 1 && old(self).waiters_a > 0 ==> (
                final(self).prefer_a == true && notify == true
            ),
            old(self).active_b == 1
                && old(self).waiters_a == 0
                && (old(self).waiters_b > 0 || old(self).deferred_b > 0) ==> notify == true,
            old(self).active_b == 1
                && old(self).waiters_a == 0
                && old(self).waiters_b == 0
                && old(self).deferred_b == 0 ==> notify == false,
            old(self).active_b > 1 ==> notify == false,
    {
        if self.active_b == 0 {
            return false;
        }
        self.active_b = self.active_b - 1;
        if self.active_b == 0 {
            if self.waiters_a > 0 {
                self.prefer_a = true;
                return true;
            }
            if self.waiters_b > 0 || self.deferred_b > 0 {
                return true;
            }
        }
        false
    }

    /// Spec equality of all gate counters and turn state (ignoring `pending_output`).
    pub open(in crate::graph_lease) spec fn spec_same_state(a: Self, b: Self) -> bool {
        &&& a.active_a == b.active_a
        &&& a.active_b == b.active_b
        &&& a.waiters_a == b.waiters_a
        &&& a.waiters_b == b.waiters_b
        &&& a.deferred_b == b.deferred_b
        &&& a.prefer_a == b.prefer_a
    }

    /// Behavioral step relation for [`Self::step`] covering every [`GateInput`] variant.
    pub open(in crate::graph_lease) spec fn spec_step_out(
        pre: Self,
        post: Self,
        input: GateInput,
        out: GateOutput,
    ) -> bool {
        match input {
            GateInput::BeginDeferB => match out {
                GateOutput::Ok(ok) => {
                    &&& post.active_a == pre.active_a
                    &&& post.active_b == pre.active_b
                    &&& post.waiters_a == pre.waiters_a
                    &&& post.waiters_b == pre.waiters_b
                    &&& post.prefer_a == pre.prefer_a
                    &&& (ok ==> post.deferred_b == pre.deferred_b + 1)
                    &&& (!ok ==> Self::spec_same_state(pre, post))
                }
                _ => false,
            },
            GateInput::EndDeferB => match out {
                GateOutput::Ok(ok) => {
                    &&& post.active_a == pre.active_a
                    &&& post.active_b == pre.active_b
                    &&& post.waiters_a == pre.waiters_a
                    &&& post.waiters_b == pre.waiters_b
                    &&& post.prefer_a == pre.prefer_a
                    &&& (ok ==> pre.deferred_b > 0 && post.deferred_b + 1 == pre.deferred_b)
                    &&& (!ok ==> Self::spec_same_state(pre, post))
                }
                _ => false,
            },
            GateInput::BeginWaitA => match out {
                GateOutput::Ok(ok) => {
                    &&& post.active_a == pre.active_a
                    &&& post.active_b == pre.active_b
                    &&& post.waiters_b == pre.waiters_b
                    &&& post.deferred_b == pre.deferred_b
                    &&& (ok ==> post.waiters_a == pre.waiters_a + 1)
                    &&& (ok && pre.active_b > 0 ==> post.prefer_a == true && !post.spec_can_enter_b())
                    &&& (ok && pre.active_b == 0 ==> post.prefer_a == pre.prefer_a)
                    &&& (!ok ==> Self::spec_same_state(pre, post))
                }
                _ => false,
            },
            GateInput::FinishEnterA { waited } => match out {
                GateOutput::Ok(ok) => {
                    &&& (ok ==> pre.spec_can_enter_a() && pre.active_b == 0
                        && post.active_a == pre.active_a + 1
                        && post.active_b == 0
                        && post.waiters_b == pre.waiters_b
                        && post.deferred_b == pre.deferred_b)
                    &&& (ok && waited ==> post.waiters_a + 1 == pre.waiters_a)
                    &&& (ok && !waited ==> post.waiters_a == pre.waiters_a)
                    &&& (ok && post.waiters_a == 0 && post.waiters_b > 0
                        ==> post.prefer_a == false && !post.spec_can_enter_a())
                    &&& (ok && !(post.waiters_a == 0 && post.waiters_b > 0)
                        ==> post.prefer_a == pre.prefer_a)
                    &&& (!ok ==> Self::spec_same_state(pre, post))
                }
                _ => false,
            },
            GateInput::ExitA => match out {
                GateOutput::Notify(notify) => {
                    &&& (pre.active_a > 0 ==> post.active_a + 1 == pre.active_a
                        && post.active_b == pre.active_b
                        && post.waiters_a == pre.waiters_a
                        && post.waiters_b == pre.waiters_b
                        && post.deferred_b == pre.deferred_b)
                    &&& (pre.active_a == 0 ==> Self::spec_same_state(pre, post) && !notify)
                    &&& (pre.active_a == 1 && pre.waiters_b > 0
                        ==> post.prefer_a == false && notify == true)
                    &&& (pre.active_a == 1 && pre.waiters_b == 0 && pre.waiters_a > 0
                        ==> post.prefer_a == true && notify == true)
                    &&& (pre.active_a == 1 && pre.waiters_b == 0 && pre.waiters_a == 0
                        && pre.deferred_b > 0 ==> notify == true)
                    &&& (pre.active_a == 1 && pre.waiters_b == 0 && pre.waiters_a == 0
                        && pre.deferred_b == 0 ==> notify == false)
                    &&& (pre.active_a > 1 ==> notify == false)
                }
                _ => false,
            },
            GateInput::BeginWaitB => match out {
                GateOutput::Ok(ok) => {
                    &&& post.active_a == pre.active_a
                    &&& post.active_b == pre.active_b
                    &&& post.waiters_a == pre.waiters_a
                    &&& post.deferred_b == pre.deferred_b
                    &&& (ok ==> post.waiters_b == pre.waiters_b + 1)
                    &&& (ok && pre.active_a > 0 ==> post.prefer_a == false && !post.spec_can_enter_a())
                    &&& (ok && pre.active_a == 0 ==> post.prefer_a == pre.prefer_a)
                    &&& (!ok ==> Self::spec_same_state(pre, post))
                }
                _ => false,
            },
            GateInput::FinishEnterB { waited } => match out {
                GateOutput::Ok(ok) => {
                    &&& (ok ==> pre.spec_can_enter_b() && pre.active_a == 0
                        && post.active_b == pre.active_b + 1
                        && post.active_a == 0
                        && post.waiters_a == pre.waiters_a
                        && post.deferred_b == pre.deferred_b)
                    &&& (ok && waited ==> post.waiters_b + 1 == pre.waiters_b)
                    &&& (ok && !waited ==> post.waiters_b == pre.waiters_b)
                    &&& (ok && post.waiters_b == 0 && post.waiters_a > 0
                        ==> post.prefer_a == true && !post.spec_can_enter_b())
                    &&& (ok && !(post.waiters_b == 0 && post.waiters_a > 0)
                        ==> post.prefer_a == pre.prefer_a)
                    &&& (!ok ==> Self::spec_same_state(pre, post))
                }
                _ => false,
            },
            GateInput::ExitB => match out {
                GateOutput::Notify(notify) => {
                    &&& (pre.active_b > 0 ==> post.active_b + 1 == pre.active_b
                        && post.active_a == pre.active_a
                        && post.waiters_a == pre.waiters_a
                        && post.waiters_b == pre.waiters_b
                        && post.deferred_b == pre.deferred_b)
                    &&& (pre.active_b == 0 ==> Self::spec_same_state(pre, post) && !notify)
                    &&& (pre.active_b == 1 && pre.waiters_a > 0
                        ==> post.prefer_a == true && notify == true)
                    &&& (pre.active_b == 1 && pre.waiters_a == 0
                        && (pre.waiters_b > 0 || pre.deferred_b > 0) ==> notify == true)
                    &&& (pre.active_b == 1 && pre.waiters_a == 0
                        && pre.waiters_b == 0 && pre.deferred_b == 0 ==> notify == false)
                    &&& (pre.active_b > 1 ==> notify == false)
                }
                _ => false,
            },
        }
    }

    /// Steps one [`GateInput`] synchronously and returns its [`GateOutput`].
    pub(crate) fn step(&mut self, input: GateInput) -> (out: GateOutput)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            Self::spec_step_out(*old(self), *final(self), input, out),
    {
        match input {
            GateInput::BeginDeferB => GateOutput::Ok(self.begin_defer_b()),
            GateInput::EndDeferB => GateOutput::Ok(self.end_defer_b()),
            GateInput::BeginWaitA => GateOutput::Ok(self.begin_wait_a()),
            GateInput::FinishEnterA { waited } => GateOutput::Ok(self.finish_enter_a(waited)),
            GateInput::ExitA => GateOutput::Notify(self.exit_a()),
            GateInput::BeginWaitB => GateOutput::Ok(self.begin_wait_b()),
            GateInput::FinishEnterB { waited } => GateOutput::Ok(self.finish_enter_b(waited)),
            GateInput::ExitB => GateOutput::Notify(self.exit_b()),
        }
    }
}

impl Machine for BipartiteGate {
    type Input = GateInput;
    type Output = GateOutput;

    closed spec fn inv(&self) -> bool {
        BipartiteGate::inv(self)
    }

    closed spec fn spec_step(pre: Self, post: Self, input: Self::Input) -> bool {
        &&& BipartiteGate::inv(&pre)
        &&& BipartiteGate::inv(&post)
        &&& post.pending_output.is_some()
        &&& Self::spec_step_out(pre, post, input, post.pending_output.unwrap())
    }

    fn take(&mut self, input: Self::Input) {
        let out = self.step(input);
        self.pending_output = Some(out);
    }

    fn next(&mut self) -> Option<Self::Output> {
        let out = self.pending_output;
        self.pending_output = None;
        out
    }
}

/// Inputs to [`ThreadLockState`] as a [`Machine`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ThreadLockInput {
    EnterDeviceWindow,
    ExitDeviceWindow,
    EnterCapture,
    ExitCapture,
    EnterPlan,
    ExitPlan,
    EnterGraphDriver,
    ExitGraphDriver,
    EnterDriverOp,
    ExitDriverOp,
    EnterGraphLaunch,
    ExitGraphLaunch,
    JoinGroup(GroupMode),
    LeaveGroup(GroupMode),
}

/// Outputs emitted by [`ThreadLockState`] as a [`Machine`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ThreadLockOutput {
    /// Result of a non-reentrant enter/exit transition.
    Unit(Result<(), GateError>),
    /// Result of a re-entrant enter/exit transition (`Ok(true)` on outermost entry/exit).
    Flag(Result<bool, GateError>),
    /// Result of [`ThreadLockInput::EnterGraphLaunch`]: whether Tier 2 Side A must be acquired.
    Acquired(bool),
}

/// Per-thread held-lock record enforcing the single acyclic lock order across all five ranks:
/// `LaunchBarrier (0) < DeviceWindow (1) < CapturePlan (2) < GraphDriver (3) < DriverGate (4)`.
///
/// Tracks direct re-entrant guards, non-reentrant device-window and graph-driver guards, and
/// participation in a collective `GroupHold` (`GraphSubmit` or `Eager`). Every blocking wait checks
/// [`Self::can_wait_for`] so a thread can never wait on a lock at or below any rank held by itself
/// or its group.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ThreadLockState {
    /// Active per-device window lock depth (`0` or `1`, rank 1).
    pub(crate) device_window_depth: usize,
    /// Active stream-capture re-entrancy depth (Tier 1 Side A, rank 2).
    pub(crate) capture_depth: usize,
    /// Active planning / library-load re-entrancy depth (Tier 1 Side B, rank 2).
    pub(crate) plan_depth: usize,
    /// Active `GRAPH_DRIVER_LOCK` depth (`0` or `1`, rank 3).
    pub(crate) graph_driver_depth: usize,
    /// Active solo `GraphExec::launch` guard depth (Tier 2 Side A, rank 4).
    pub(crate) graph_launch_depth: usize,
    /// Active participation depth in a `GroupHold(GraphSubmit)` (Tier 2 Side A, rank 4).
    pub(crate) group_graph_depth: usize,
    /// Active participation depth in a `GroupHold(Eager)` (Tier 1 Side B + Tier 2 Side A,
    /// ranks 2 & 4).
    pub(crate) group_eager_depth: usize,
    /// Active driver-op re-entrancy depth (Tier 2 Side B, rank 4).
    pub(crate) driver_op_depth: usize,
    /// Single pending output slot for [`Machine::next`] (zero heap allocation on hot path).
    pub(crate) pending_output: Option<ThreadLockOutput>,
}

impl ThreadLockState {
    /// Inductive invariant: non-reentrant ranks stay in `0..=1`, opposite sides on the same tier
    /// never overlap on one thread, and group participation never mixes incompatible modes or
    /// solo guards.
    pub open(in crate::graph_lease) spec fn inv(&self) -> bool {
        &&& self.device_window_depth <= 1
        &&& self.graph_driver_depth <= 1
        &&& self.graph_launch_depth <= 1
        &&& !(self.capture_depth > 0 && self.plan_depth > 0)
        &&& !(self.capture_depth > 0 && self.group_eager_depth > 0)
        &&& !(self.plan_depth > 0 && self.group_eager_depth > 0)
        &&& !(self.group_graph_depth > 0 && self.group_eager_depth > 0)
        &&& !((self.group_graph_depth > 0
            || self.group_eager_depth > 0
            || self.graph_launch_depth > 0) && self.driver_op_depth > 0)
        &&& !(self.group_eager_depth > 0 && self.graph_driver_depth > 0)
        &&& !((self.group_graph_depth > 0 || self.group_eager_depth > 0)
            && self.graph_launch_depth > 0)
    }

    /// Spec constructor for an empty thread lock state.
    pub open(in crate::graph_lease) spec fn spec_new() -> Self {
        Self {
            device_window_depth: 0,
            capture_depth: 0,
            plan_depth: 0,
            graph_driver_depth: 0,
            graph_launch_depth: 0,
            group_graph_depth: 0,
            group_eager_depth: 0,
            driver_op_depth: 0,
            pending_output: None,
        }
    }

    /// Creates an empty thread lock state.
    pub const fn new() -> (res: Self)
        ensures
            res == Self::spec_new(),
            res.inv(),
    {
        Self {
            device_window_depth: 0,
            capture_depth: 0,
            plan_depth: 0,
            graph_driver_depth: 0,
            graph_launch_depth: 0,
            group_graph_depth: 0,
            group_eager_depth: 0,
            driver_op_depth: 0,
            pending_output: None,
        }
    }

    /// Active per-device window lock depth.
    pub const fn device_window_depth(&self) -> usize {
        self.device_window_depth
    }

    /// Active stream-capture re-entrancy depth.
    pub const fn capture_depth(&self) -> usize {
        self.capture_depth
    }

    /// Active planning / library-load re-entrancy depth.
    pub const fn plan_depth(&self) -> usize {
        self.plan_depth
    }

    /// Active `GRAPH_DRIVER_LOCK` depth.
    pub const fn graph_driver_depth(&self) -> usize {
        self.graph_driver_depth
    }

    /// Active solo `GraphExec::launch` guard depth.
    pub const fn graph_launch_depth(&self) -> usize {
        self.graph_launch_depth
    }

    /// Active participation depth in a `GroupHold(GraphSubmit)`.
    pub const fn group_graph_depth(&self) -> usize {
        self.group_graph_depth
    }

    /// Active participation depth in a `GroupHold(Eager)`.
    pub const fn group_eager_depth(&self) -> usize {
        self.group_eager_depth
    }

    /// Active driver-op re-entrancy depth.
    pub const fn driver_op_depth(&self) -> usize {
        self.driver_op_depth
    }

    /// Whether this thread holds any lock at rank `>= target` (directly or via group hold).
    pub open(in crate::graph_lease) spec fn spec_holds_at_or_above(&self, target: LockRank) -> bool {
        let holds_r4 = self.driver_op_depth > 0
            || self.graph_launch_depth > 0
            || self.group_graph_depth > 0
            || self.group_eager_depth > 0;
        let holds_r3 = self.graph_driver_depth > 0 || holds_r4;
        let holds_r2 = self.capture_depth > 0 || self.plan_depth > 0 || holds_r3;
        let holds_r1 = self.device_window_depth > 0 || holds_r2;
        match target {
            LockRank::DriverGate => holds_r4,
            LockRank::GraphDriver => holds_r3,
            LockRank::CapturePlan => holds_r2,
            LockRank::DeviceWindow => holds_r1,
            LockRank::LaunchBarrier => holds_r1,
        }
    }

    /// Executable check for [`Self::spec_holds_at_or_above`].
    pub const fn holds_at_or_above(&self, target: LockRank) -> (res: bool)
        ensures
            res <==> self.spec_holds_at_or_above(target),
    {
        let holds_r4 = self.driver_op_depth > 0
            || self.graph_launch_depth > 0
            || self.group_graph_depth > 0
            || self.group_eager_depth > 0;
        let holds_r3 = self.graph_driver_depth > 0 || holds_r4;
        let holds_r2 = self.capture_depth > 0 || self.plan_depth > 0 || holds_r3;
        let holds_r1 = self.device_window_depth > 0 || holds_r2;
        match target {
            LockRank::DriverGate => holds_r4,
            LockRank::GraphDriver => holds_r3,
            LockRank::CapturePlan => holds_r2,
            LockRank::DeviceWindow => holds_r1,
            LockRank::LaunchBarrier => holds_r1,
        }
    }

    /// Single verified lock-ordering rule: a thread may block waiting on a lock of rank `target`
    /// only when every lock it already holds (directly or via group participation) has rank
    /// strictly smaller than `target`.
    pub const fn can_wait_for(&self, target: LockRank) -> (res: bool)
        ensures
            res <==> !self.spec_holds_at_or_above(target),
    {
        !self.holds_at_or_above(target)
    }

    /// Spec predicate: whether this thread currently holds an active stream-capture guard.
    pub open(in crate::graph_lease) spec fn spec_in_capture(&self) -> bool {
        self.capture_depth > 0
    }

    /// Whether this thread currently holds an active stream-capture guard.
    pub const fn in_capture(&self) -> (res: bool)
        ensures
            res <==> self.spec_in_capture(),
    {
        self.capture_depth > 0
    }

    /// Spec predicate: whether this thread is participating in a `GroupHold` of `mode`.
    pub open(in crate::graph_lease) spec fn spec_in_group(&self, mode: GroupMode) -> bool {
        match mode {
            GroupMode::GraphSubmit => self.group_graph_depth > 0,
            GroupMode::Eager => self.group_eager_depth > 0,
        }
    }

    /// Whether this thread is currently participating in a `GroupHold` of `mode`.
    pub const fn in_group(&self, mode: GroupMode) -> (res: bool)
        ensures
            res <==> self.spec_in_group(mode),
    {
        match mode {
            GroupMode::GraphSubmit => self.group_graph_depth > 0,
            GroupMode::Eager => self.group_eager_depth > 0,
        }
    }

    /// Spec predicate: whether this thread is participating in any active `GroupHold`.
    pub open(in crate::graph_lease) spec fn spec_in_any_group(&self) -> bool {
        self.group_graph_depth > 0 || self.group_eager_depth > 0
    }

    /// Whether this thread is participating in any active `GroupHold`.
    pub const fn in_any_group(&self) -> (res: bool)
        ensures
            res <==> self.spec_in_any_group(),
    {
        self.group_graph_depth > 0 || self.group_eager_depth > 0
    }

    /// Spec predicate for [`Self::needs_graph_launch_lock`].
    pub open(in crate::graph_lease) spec fn spec_needs_graph_launch_lock(&self) -> bool {
        self.driver_op_depth == 0
            && self.capture_depth == 0
            && self.group_graph_depth == 0
            && self.group_eager_depth == 0
            && self.graph_launch_depth == 0
    }

    /// Verified decision for `GraphExec::launch`: whether the thread must acquire Tier 2 Side A,
    /// or can skip because its enclosing group, capture, driver op, or outer launch already covers
    /// it.
    pub const fn needs_graph_launch_lock(&self) -> (res: bool)
        ensures
            res <==> self.spec_needs_graph_launch_lock(),
            res ==> !self.spec_holds_at_or_above(LockRank::DriverGate),
    {
        self.driver_op_depth == 0
            && self.capture_depth == 0
            && self.group_graph_depth == 0
            && self.group_eager_depth == 0
            && self.graph_launch_depth == 0
    }

    /// Spec predicate for [`Self::needs_plan_gate_for_run_plan`].
    pub open(in crate::graph_lease) spec fn spec_needs_plan_gate_for_run_plan(
        &self,
        has_scratch: bool,
    ) -> bool {
        self.group_eager_depth == 0 && (has_scratch || self.capture_depth == 0)
    }

    /// Verified decision for `run_plan_gated`: whether the caller must acquire Tier 1 Side B and
    /// defer to active Tier 2 Side A, or can execute directly (either under an active eager group
    /// hold or as a scratchless query inside stream capture).
    pub const fn needs_plan_gate_for_run_plan(&self, has_scratch: bool) -> (res: bool)
        ensures
            res <==> self.spec_needs_plan_gate_for_run_plan(has_scratch),
    {
        self.group_eager_depth == 0 && (has_scratch || self.capture_depth == 0)
    }

    /// Checks whether this thread may enter `LaunchBarrier` (rank 0: must hold no locks).
    pub const fn check_enter_launch_barrier(&self) -> (res: Result<(), GateError>)
        ensures
            res.is_ok() <==> !self.spec_holds_at_or_above(LockRank::LaunchBarrier),
            res.is_err() ==> res == Err(GateError::LockOrderViolation),
    {
        if !self.can_wait_for(LockRank::LaunchBarrier) {
            return Err(GateError::LockOrderViolation);
        }
        Ok(())
    }

    /// Checks whether this thread may defer on Tier 2 Side A idle (`wait_side_a_idle`, rank 4).
    pub const fn check_defer_side_a_idle(&self) -> (res: Result<(), GateError>)
        ensures
            res.is_ok() <==> !self.spec_holds_at_or_above(LockRank::DriverGate),
    {
        if self.group_graph_depth > 0
            || self.group_eager_depth > 0
            || self.graph_launch_depth > 0
        {
            return Err(GateError::DriverOpWhileSubmit);
        }
        if !self.can_wait_for(LockRank::DriverGate) {
            return Err(GateError::LockOrderViolation);
        }
        Ok(())
    }

    /// Validates and records entering `private::lock_device_window` (rank 1, non-reentrant).
    pub(crate) fn try_enter_device_window(&mut self) -> (res: Result<(), GateError>)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            match res {
                Ok(()) => {
                    &&& !old(self).spec_holds_at_or_above(LockRank::DeviceWindow)
                    &&& old(self).device_window_depth == 0
                    &&& final(self).device_window_depth == 1
                    &&& final(self).capture_depth == old(self).capture_depth
                    &&& final(self).plan_depth == old(self).plan_depth
                    &&& final(self).graph_driver_depth == old(self).graph_driver_depth
                    &&& final(self).graph_launch_depth == old(self).graph_launch_depth
                    &&& final(self).group_graph_depth == old(self).group_graph_depth
                    &&& final(self).group_eager_depth == old(self).group_eager_depth
                    &&& final(self).driver_op_depth == old(self).driver_op_depth
                }
                Err(err) => err == GateError::LockOrderViolation && *final(self) == *old(self),
            },
    {
        if !self.can_wait_for(LockRank::DeviceWindow) {
            return Err(GateError::LockOrderViolation);
        }
        self.device_window_depth = 1;
        Ok(())
    }

    /// Exits `private::lock_device_window` (rank 1).
    pub(crate) fn exit_device_window(&mut self) -> (res: Result<(), GateError>)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            match res {
                Ok(()) => {
                    &&& old(self).device_window_depth == 1
                    &&& final(self).device_window_depth == 0
                    &&& final(self).capture_depth == old(self).capture_depth
                    &&& final(self).plan_depth == old(self).plan_depth
                    &&& final(self).graph_driver_depth == old(self).graph_driver_depth
                    &&& final(self).graph_launch_depth == old(self).graph_launch_depth
                    &&& final(self).group_graph_depth == old(self).group_graph_depth
                    &&& final(self).group_eager_depth == old(self).group_eager_depth
                    &&& final(self).driver_op_depth == old(self).driver_op_depth
                }
                Err(err) => err == GateError::Underflow
                    && old(self).device_window_depth == 0
                    && *final(self) == *old(self),
            },
    {
        if self.device_window_depth == 0 {
            return Err(GateError::Underflow);
        }
        self.device_window_depth = 0;
        Ok(())
    }

    /// Validates and records entering stream capture (Tier 1 Side A, rank 2, re-entrant).
    /// Returns `Ok(true)` when this is the outermost capture guard (`old.capture_depth == 0`) that
    /// must wait on Tier 1 Side A.
    pub(crate) fn try_enter_capture(&mut self) -> (res: Result<bool, GateError>)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            match res {
                Ok(outer) => {
                    &&& old(self).plan_depth == 0
                    &&& !old(self).spec_holds_at_or_above(LockRank::GraphDriver)
                    &&& (outer <==> old(self).capture_depth == 0)
                    &&& (outer ==> !old(self).spec_holds_at_or_above(LockRank::CapturePlan))
                    &&& final(self).capture_depth == old(self).capture_depth + 1
                    &&& final(self).device_window_depth == old(self).device_window_depth
                    &&& final(self).plan_depth == 0
                    &&& final(self).graph_driver_depth == 0
                    &&& final(self).graph_launch_depth == 0
                    &&& final(self).group_graph_depth == 0
                    &&& final(self).group_eager_depth == 0
                    &&& final(self).driver_op_depth == 0
                }
                Err(_) => *final(self) == *old(self),
            },
    {
        if self.plan_depth > 0 || self.group_eager_depth > 0 {
            return Err(GateError::CaptureWhilePlan);
        }
        if self.holds_at_or_above(LockRank::GraphDriver) {
            return Err(GateError::LockOrderViolation);
        }
        if self.capture_depth == usize::MAX {
            return Err(GateError::Overflow);
        }
        let outer = self.capture_depth == 0;
        self.capture_depth = self.capture_depth + 1;
        Ok(outer)
    }

    /// Exits one stream-capture guard. Returns `Ok(true)` when the outermost guard exits and must
    /// release Tier 1 Side A.
    pub(crate) fn exit_capture(&mut self) -> (res: Result<bool, GateError>)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            match res {
                Ok(release) => {
                    &&& old(self).capture_depth > 0
                    &&& final(self).capture_depth + 1 == old(self).capture_depth
                    &&& release <==> final(self).capture_depth == 0
                    &&& final(self).device_window_depth == old(self).device_window_depth
                    &&& final(self).plan_depth == old(self).plan_depth
                    &&& final(self).graph_driver_depth == old(self).graph_driver_depth
                    &&& final(self).graph_launch_depth == old(self).graph_launch_depth
                    &&& final(self).group_graph_depth == old(self).group_graph_depth
                    &&& final(self).group_eager_depth == old(self).group_eager_depth
                    &&& final(self).driver_op_depth == old(self).driver_op_depth
                }
                Err(err) => err == GateError::Underflow
                    && old(self).capture_depth == 0
                    && *final(self) == *old(self),
            },
    {
        if self.capture_depth == 0 {
            return Err(GateError::Underflow);
        }
        self.capture_depth = self.capture_depth - 1;
        Ok(self.capture_depth == 0)
    }

    /// Validates and records entering planning / library load (Tier 1 Side B, rank 2, re-entrant).
    /// Returns `Ok(true)` when this is the outermost plan guard that must wait on Tier 1 Side B.
    pub(crate) fn try_enter_plan(&mut self) -> (res: Result<bool, GateError>)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            match res {
                Ok(outer) => {
                    &&& old(self).capture_depth == 0
                    &&& !old(self).spec_holds_at_or_above(LockRank::GraphDriver)
                    &&& (outer <==> old(self).plan_depth == 0)
                    &&& (outer ==> !old(self).spec_holds_at_or_above(LockRank::CapturePlan))
                    &&& final(self).plan_depth == old(self).plan_depth + 1
                    &&& final(self).device_window_depth == old(self).device_window_depth
                    &&& final(self).capture_depth == 0
                    &&& final(self).graph_driver_depth == 0
                    &&& final(self).graph_launch_depth == 0
                    &&& final(self).group_graph_depth == 0
                    &&& final(self).group_eager_depth == 0
                    &&& final(self).driver_op_depth == 0
                }
                Err(_) => *final(self) == *old(self),
            },
    {
        if self.capture_depth > 0 {
            return Err(GateError::PlanWhileCapture);
        }
        if self.holds_at_or_above(LockRank::GraphDriver) {
            return Err(GateError::LockOrderViolation);
        }
        if self.plan_depth == usize::MAX {
            return Err(GateError::Overflow);
        }
        let outer = self.plan_depth == 0;
        self.plan_depth = self.plan_depth + 1;
        Ok(outer)
    }

    /// Exits one planning guard. Returns `Ok(true)` when the outermost guard exits and must
    /// release Tier 1 Side B.
    pub(crate) fn exit_plan(&mut self) -> (res: Result<bool, GateError>)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            match res {
                Ok(release) => {
                    &&& old(self).plan_depth > 0
                    &&& final(self).plan_depth + 1 == old(self).plan_depth
                    &&& release <==> final(self).plan_depth == 0
                    &&& final(self).device_window_depth == old(self).device_window_depth
                    &&& final(self).capture_depth == old(self).capture_depth
                    &&& final(self).graph_driver_depth == old(self).graph_driver_depth
                    &&& final(self).graph_launch_depth == old(self).graph_launch_depth
                    &&& final(self).group_graph_depth == old(self).group_graph_depth
                    &&& final(self).group_eager_depth == old(self).group_eager_depth
                    &&& final(self).driver_op_depth == old(self).driver_op_depth
                }
                Err(err) => err == GateError::Underflow
                    && old(self).plan_depth == 0
                    && *final(self) == *old(self),
            },
    {
        if self.plan_depth == 0 {
            return Err(GateError::Underflow);
        }
        self.plan_depth = self.plan_depth - 1;
        Ok(self.plan_depth == 0)
    }

    /// Validates and records entering `GRAPH_DRIVER_LOCK` (rank 3, non-reentrant).
    pub(crate) fn try_enter_graph_driver(&mut self) -> (res: Result<(), GateError>)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            match res {
                Ok(()) => {
                    &&& !old(self).spec_holds_at_or_above(LockRank::GraphDriver)
                    &&& old(self).graph_driver_depth == 0
                    &&& final(self).graph_driver_depth == 1
                    &&& final(self).device_window_depth == old(self).device_window_depth
                    &&& final(self).capture_depth == old(self).capture_depth
                    &&& final(self).plan_depth == old(self).plan_depth
                    &&& final(self).graph_launch_depth == 0
                    &&& final(self).group_graph_depth == 0
                    &&& final(self).group_eager_depth == 0
                    &&& final(self).driver_op_depth == 0
                }
                Err(err) => err == GateError::LockOrderViolation && *final(self) == *old(self),
            },
    {
        if !self.can_wait_for(LockRank::GraphDriver) {
            return Err(GateError::LockOrderViolation);
        }
        self.graph_driver_depth = 1;
        Ok(())
    }

    /// Exits `GRAPH_DRIVER_LOCK` (rank 3).
    pub(crate) fn exit_graph_driver(&mut self) -> (res: Result<(), GateError>)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            match res {
                Ok(()) => {
                    &&& old(self).graph_driver_depth == 1
                    &&& final(self).graph_driver_depth == 0
                    &&& final(self).device_window_depth == old(self).device_window_depth
                    &&& final(self).capture_depth == old(self).capture_depth
                    &&& final(self).plan_depth == old(self).plan_depth
                    &&& final(self).graph_launch_depth == old(self).graph_launch_depth
                    &&& final(self).group_graph_depth == old(self).group_graph_depth
                    &&& final(self).group_eager_depth == old(self).group_eager_depth
                    &&& final(self).driver_op_depth == old(self).driver_op_depth
                }
                Err(err) => err == GateError::Underflow
                    && old(self).graph_driver_depth == 0
                    && *final(self) == *old(self),
            },
    {
        if self.graph_driver_depth == 0 {
            return Err(GateError::Underflow);
        }
        self.graph_driver_depth = 0;
        Ok(())
    }

    /// Validates and records entering a driver-op guard (Tier 2 Side B, rank 4, re-entrant).
    /// Immediately refuses if this thread holds a solo graph-launch guard or participates in any
    /// `GroupHold`, preventing self- or group-deadlock.
    pub(crate) fn try_enter_driver_op(&mut self) -> (res: Result<bool, GateError>)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            match res {
                Ok(outer) => {
                    &&& old(self).graph_launch_depth == 0
                    &&& old(self).group_graph_depth == 0
                    &&& old(self).group_eager_depth == 0
                    &&& (outer <==> old(self).driver_op_depth == 0)
                    &&& (outer ==> !old(self).spec_holds_at_or_above(LockRank::DriverGate))
                    &&& final(self).driver_op_depth == old(self).driver_op_depth + 1
                    &&& final(self).device_window_depth == old(self).device_window_depth
                    &&& final(self).capture_depth == old(self).capture_depth
                    &&& final(self).plan_depth == old(self).plan_depth
                    &&& final(self).graph_driver_depth == old(self).graph_driver_depth
                    &&& final(self).graph_launch_depth == 0
                    &&& final(self).group_graph_depth == 0
                    &&& final(self).group_eager_depth == 0
                }
                Err(err) => {
                    &&& *final(self) == *old(self)
                    &&& ((old(self).graph_launch_depth > 0
                        || old(self).group_graph_depth > 0
                        || old(self).group_eager_depth > 0)
                        ==> err == GateError::DriverOpWhileSubmit)
                }
            },
    {
        if self.graph_launch_depth > 0
            || self.group_graph_depth > 0
            || self.group_eager_depth > 0
        {
            return Err(GateError::DriverOpWhileSubmit);
        }
        if self.driver_op_depth == usize::MAX {
            return Err(GateError::Overflow);
        }
        let outer = self.driver_op_depth == 0;
        self.driver_op_depth = self.driver_op_depth + 1;
        Ok(outer)
    }

    /// Exits one driver-op guard. Returns `Ok(true)` when the outermost guard exits and must
    /// release Tier 2 Side B.
    pub(crate) fn exit_driver_op(&mut self) -> (res: Result<bool, GateError>)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            match res {
                Ok(release) => {
                    &&& old(self).driver_op_depth > 0
                    &&& final(self).driver_op_depth + 1 == old(self).driver_op_depth
                    &&& release <==> final(self).driver_op_depth == 0
                    &&& final(self).device_window_depth == old(self).device_window_depth
                    &&& final(self).capture_depth == old(self).capture_depth
                    &&& final(self).plan_depth == old(self).plan_depth
                    &&& final(self).graph_driver_depth == old(self).graph_driver_depth
                    &&& final(self).graph_launch_depth == old(self).graph_launch_depth
                    &&& final(self).group_graph_depth == old(self).group_graph_depth
                    &&& final(self).group_eager_depth == old(self).group_eager_depth
                }
                Err(err) => err == GateError::Underflow
                    && old(self).driver_op_depth == 0
                    && *final(self) == *old(self),
            },
    {
        if self.driver_op_depth == 0 {
            return Err(GateError::Underflow);
        }
        self.driver_op_depth = self.driver_op_depth - 1;
        Ok(self.driver_op_depth == 0)
    }

    /// Records entering a CUDA graph launch. Returns `true` when the caller must acquire Tier 2
    /// Side A (solo launch), and `false` when the thread already participates in a `GroupHold` (or
    /// is inside capture / driver_op / an outer launch) so no redundant global lock is taken.
    pub(crate) fn try_enter_graph_launch(&mut self) -> (acquired: bool)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            acquired <==> (
                old(self).driver_op_depth == 0
                && old(self).capture_depth == 0
                && old(self).group_graph_depth == 0
                && old(self).group_eager_depth == 0
                && old(self).graph_launch_depth == 0
            ),
            acquired ==> !old(self).spec_holds_at_or_above(LockRank::DriverGate),
            acquired ==> final(self).graph_launch_depth == 1,
            acquired ==> final(self).device_window_depth == old(self).device_window_depth,
            acquired ==> final(self).capture_depth == old(self).capture_depth,
            acquired ==> final(self).plan_depth == old(self).plan_depth,
            acquired ==> final(self).graph_driver_depth == old(self).graph_driver_depth,
            acquired ==> final(self).group_graph_depth == old(self).group_graph_depth,
            acquired ==> final(self).group_eager_depth == old(self).group_eager_depth,
            acquired ==> final(self).driver_op_depth == old(self).driver_op_depth,
            !acquired ==> *final(self) == *old(self),
    {
        if !self.needs_graph_launch_lock() {
            return false;
        }
        self.graph_launch_depth = 1;
        true
    }

    /// Exits a solo graph-launch guard acquired via [`Self::try_enter_graph_launch`].
    pub(crate) fn exit_graph_launch(&mut self) -> (res: Result<(), GateError>)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            match res {
                Ok(()) => {
                    &&& old(self).graph_launch_depth == 1
                    &&& final(self).graph_launch_depth == 0
                    &&& final(self).device_window_depth == old(self).device_window_depth
                    &&& final(self).capture_depth == old(self).capture_depth
                    &&& final(self).plan_depth == old(self).plan_depth
                    &&& final(self).graph_driver_depth == old(self).graph_driver_depth
                    &&& final(self).group_graph_depth == old(self).group_graph_depth
                    &&& final(self).group_eager_depth == old(self).group_eager_depth
                    &&& final(self).driver_op_depth == old(self).driver_op_depth
                }
                Err(err) => err == GateError::Underflow
                    && old(self).graph_launch_depth == 0
                    && *final(self) == *old(self),
            },
    {
        if self.graph_launch_depth == 0 {
            return Err(GateError::Underflow);
        }
        self.graph_launch_depth = 0;
        Ok(())
    }

    /// Spec postcondition for [`Self::check_acquire_group`].
    pub open(in crate::graph_lease) spec fn spec_check_acquire_group_ok(
        &self,
        mode: GroupMode,
        res: Result<(), GateError>,
    ) -> bool {
        &&& (res.is_ok() <==> !self.spec_holds_at_or_above(mode.spec_min_rank()))
        &&& (mode == GroupMode::GraphSubmit && self.driver_op_depth > 0 ==> (
            res == Err(GateError::SubmitWhileDriverOp)
        ))
        &&& (mode == GroupMode::Eager && self.capture_depth > 0 ==> (
            res == Err(GateError::PlanWhileCapture)
        ))
        &&& (mode == GroupMode::Eager && self.capture_depth == 0 && self.driver_op_depth > 0 ==> (
            res == Err(GateError::SubmitWhileDriverOp)
        ))
    }

    /// Validates that the calling thread may acquire a new `GroupHold` in `mode`.
    pub const fn check_acquire_group(&self, mode: GroupMode) -> (res: Result<(), GateError>)
        ensures
            self.spec_check_acquire_group_ok(mode, res),
    {
        match mode {
            GroupMode::GraphSubmit => {
                if self.driver_op_depth > 0 {
                    return Err(GateError::SubmitWhileDriverOp);
                }
                if !self.can_wait_for(LockRank::DriverGate) {
                    return Err(GateError::LockOrderViolation);
                }
                Ok(())
            }
            GroupMode::Eager => {
                if self.capture_depth > 0 {
                    return Err(GateError::PlanWhileCapture);
                }
                if self.driver_op_depth > 0 {
                    return Err(GateError::SubmitWhileDriverOp);
                }
                if !self.can_wait_for(LockRank::CapturePlan) {
                    return Err(GateError::LockOrderViolation);
                }
                Ok(())
            }
        }
    }

    /// Records this thread's participation in an already-acquired `GroupHold(mode)`.
    /// Re-entrant for the same `mode`; returns `Ok(true)` on outermost entry for `mode`.
    pub(crate) fn try_join_group(&mut self, mode: GroupMode) -> (res: Result<bool, GateError>)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            match res {
                Ok(outer) => match mode {
                    GroupMode::GraphSubmit => {
                        &&& old(self).driver_op_depth == 0
                        &&& old(self).group_eager_depth == 0
                        &&& old(self).graph_launch_depth == 0
                        &&& (outer <==> old(self).group_graph_depth == 0)
                        &&& final(self).group_graph_depth == old(self).group_graph_depth + 1
                        &&& final(self).device_window_depth == old(self).device_window_depth
                        &&& final(self).capture_depth == old(self).capture_depth
                        &&& final(self).plan_depth == old(self).plan_depth
                        &&& final(self).graph_driver_depth == old(self).graph_driver_depth
                        &&& final(self).graph_launch_depth == 0
                        &&& final(self).group_eager_depth == 0
                        &&& final(self).driver_op_depth == 0
                    }
                    GroupMode::Eager => {
                        &&& old(self).capture_depth == 0
                        &&& old(self).plan_depth == 0
                        &&& old(self).graph_driver_depth == 0
                        &&& old(self).graph_launch_depth == 0
                        &&& old(self).group_graph_depth == 0
                        &&& old(self).driver_op_depth == 0
                        &&& (outer <==> old(self).group_eager_depth == 0)
                        &&& final(self).group_eager_depth == old(self).group_eager_depth + 1
                        &&& final(self).device_window_depth == old(self).device_window_depth
                        &&& final(self).capture_depth == 0
                        &&& final(self).plan_depth == 0
                        &&& final(self).graph_driver_depth == 0
                        &&& final(self).graph_launch_depth == 0
                        &&& final(self).group_graph_depth == 0
                        &&& final(self).driver_op_depth == 0
                    }
                },
                Err(_) => *final(self) == *old(self),
            },
    {
        match mode {
            GroupMode::GraphSubmit => {
                if self.driver_op_depth > 0 {
                    return Err(GateError::SubmitWhileDriverOp);
                }
                if self.group_eager_depth > 0 {
                    return Err(GateError::IncompatibleGroupMode);
                }
                if self.graph_launch_depth > 0 {
                    return Err(GateError::LockOrderViolation);
                }
                if self.group_graph_depth == usize::MAX {
                    return Err(GateError::Overflow);
                }
                let outer = self.group_graph_depth == 0;
                self.group_graph_depth = self.group_graph_depth + 1;
                Ok(outer)
            }
            GroupMode::Eager => {
                if self.capture_depth > 0 {
                    return Err(GateError::PlanWhileCapture);
                }
                if self.driver_op_depth > 0 {
                    return Err(GateError::SubmitWhileDriverOp);
                }
                if self.group_graph_depth > 0 {
                    return Err(GateError::IncompatibleGroupMode);
                }
                if self.plan_depth > 0
                    || self.graph_driver_depth > 0
                    || self.graph_launch_depth > 0
                {
                    return Err(GateError::LockOrderViolation);
                }
                if self.group_eager_depth == usize::MAX {
                    return Err(GateError::Overflow);
                }
                let outer = self.group_eager_depth == 0;
                self.group_eager_depth = self.group_eager_depth + 1;
                Ok(outer)
            }
        }
    }

    /// Clears one participation layer of `mode` on this thread. Returns `Ok(true)` when this
    /// thread's depth for `mode` reaches zero.
    pub(crate) fn leave_group(&mut self, mode: GroupMode) -> (res: Result<bool, GateError>)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            match res {
                Ok(left_all) => match mode {
                    GroupMode::GraphSubmit => {
                        &&& old(self).group_graph_depth > 0
                        &&& final(self).group_graph_depth + 1 == old(self).group_graph_depth
                        &&& (left_all <==> final(self).group_graph_depth == 0)
                        &&& final(self).device_window_depth == old(self).device_window_depth
                        &&& final(self).capture_depth == old(self).capture_depth
                        &&& final(self).plan_depth == old(self).plan_depth
                        &&& final(self).graph_driver_depth == old(self).graph_driver_depth
                        &&& final(self).graph_launch_depth == old(self).graph_launch_depth
                        &&& final(self).group_eager_depth == old(self).group_eager_depth
                        &&& final(self).driver_op_depth == old(self).driver_op_depth
                    }
                    GroupMode::Eager => {
                        &&& old(self).group_eager_depth > 0
                        &&& final(self).group_eager_depth + 1 == old(self).group_eager_depth
                        &&& (left_all <==> final(self).group_eager_depth == 0)
                        &&& final(self).device_window_depth == old(self).device_window_depth
                        &&& final(self).capture_depth == old(self).capture_depth
                        &&& final(self).plan_depth == old(self).plan_depth
                        &&& final(self).graph_driver_depth == old(self).graph_driver_depth
                        &&& final(self).graph_launch_depth == old(self).graph_launch_depth
                        &&& final(self).group_graph_depth == old(self).group_graph_depth
                        &&& final(self).driver_op_depth == old(self).driver_op_depth
                    }
                },
                Err(err) => {
                    &&& err == GateError::Underflow
                    &&& *final(self) == *old(self)
                    &&& match mode {
                        GroupMode::GraphSubmit => old(self).group_graph_depth == 0,
                        GroupMode::Eager => old(self).group_eager_depth == 0,
                    }
                }
            },
    {
        match mode {
            GroupMode::GraphSubmit => {
                if self.group_graph_depth == 0 {
                    return Err(GateError::Underflow);
                }
                self.group_graph_depth = self.group_graph_depth - 1;
                Ok(self.group_graph_depth == 0)
            }
            GroupMode::Eager => {
                if self.group_eager_depth == 0 {
                    return Err(GateError::Underflow);
                }
                self.group_eager_depth = self.group_eager_depth - 1;
                Ok(self.group_eager_depth == 0)
            }
        }
    }

    /// Spec equality of all held-lock depth fields (ignoring `pending_output`).
    pub open(in crate::graph_lease) spec fn spec_same_state(a: Self, b: Self) -> bool {
        &&& a.device_window_depth == b.device_window_depth
        &&& a.capture_depth == b.capture_depth
        &&& a.plan_depth == b.plan_depth
        &&& a.graph_driver_depth == b.graph_driver_depth
        &&& a.graph_launch_depth == b.graph_launch_depth
        &&& a.group_graph_depth == b.group_graph_depth
        &&& a.group_eager_depth == b.group_eager_depth
        &&& a.driver_op_depth == b.driver_op_depth
    }

    /// Behavioral step relation for [`Self::step`] covering every [`ThreadLockInput`] variant.
    pub open(in crate::graph_lease) spec fn spec_step_out(
        pre: Self,
        post: Self,
        input: ThreadLockInput,
        out: ThreadLockOutput,
    ) -> bool {
        match input {
            ThreadLockInput::EnterDeviceWindow => match out {
                ThreadLockOutput::Unit(Ok(())) => {
                    &&& !pre.spec_holds_at_or_above(LockRank::DeviceWindow)
                    &&& pre.device_window_depth == 0
                    &&& post.device_window_depth == 1
                    &&& post.capture_depth == pre.capture_depth
                    &&& post.plan_depth == pre.plan_depth
                    &&& post.graph_driver_depth == pre.graph_driver_depth
                    &&& post.graph_launch_depth == pre.graph_launch_depth
                    &&& post.group_graph_depth == pre.group_graph_depth
                    &&& post.group_eager_depth == pre.group_eager_depth
                    &&& post.driver_op_depth == pre.driver_op_depth
                }
                ThreadLockOutput::Unit(Err(err)) => {
                    err == GateError::LockOrderViolation && Self::spec_same_state(pre, post)
                }
                _ => false,
            },
            ThreadLockInput::ExitDeviceWindow => match out {
                ThreadLockOutput::Unit(Ok(())) => {
                    &&& pre.device_window_depth == 1
                    &&& post.device_window_depth == 0
                    &&& post.capture_depth == pre.capture_depth
                    &&& post.plan_depth == pre.plan_depth
                    &&& post.graph_driver_depth == pre.graph_driver_depth
                    &&& post.graph_launch_depth == pre.graph_launch_depth
                    &&& post.group_graph_depth == pre.group_graph_depth
                    &&& post.group_eager_depth == pre.group_eager_depth
                    &&& post.driver_op_depth == pre.driver_op_depth
                }
                ThreadLockOutput::Unit(Err(err)) => {
                    err == GateError::Underflow
                        && pre.device_window_depth == 0
                        && Self::spec_same_state(pre, post)
                }
                _ => false,
            },
            ThreadLockInput::EnterCapture => match out {
                ThreadLockOutput::Flag(Ok(outer)) => {
                    &&& pre.plan_depth == 0
                    &&& !pre.spec_holds_at_or_above(LockRank::GraphDriver)
                    &&& (outer <==> pre.capture_depth == 0)
                    &&& (outer ==> !pre.spec_holds_at_or_above(LockRank::CapturePlan))
                    &&& post.capture_depth == pre.capture_depth + 1
                    &&& post.device_window_depth == pre.device_window_depth
                    &&& post.plan_depth == 0
                    &&& post.graph_driver_depth == 0
                    &&& post.graph_launch_depth == 0
                    &&& post.group_graph_depth == 0
                    &&& post.group_eager_depth == 0
                    &&& post.driver_op_depth == 0
                }
                ThreadLockOutput::Flag(Err(_)) => Self::spec_same_state(pre, post),
                _ => false,
            },
            ThreadLockInput::ExitCapture => match out {
                ThreadLockOutput::Flag(Ok(release)) => {
                    &&& pre.capture_depth > 0
                    &&& post.capture_depth + 1 == pre.capture_depth
                    &&& (release <==> post.capture_depth == 0)
                    &&& post.device_window_depth == pre.device_window_depth
                    &&& post.plan_depth == pre.plan_depth
                    &&& post.graph_driver_depth == pre.graph_driver_depth
                    &&& post.graph_launch_depth == pre.graph_launch_depth
                    &&& post.group_graph_depth == pre.group_graph_depth
                    &&& post.group_eager_depth == pre.group_eager_depth
                    &&& post.driver_op_depth == pre.driver_op_depth
                }
                ThreadLockOutput::Flag(Err(err)) => {
                    err == GateError::Underflow
                        && pre.capture_depth == 0
                        && Self::spec_same_state(pre, post)
                }
                _ => false,
            },
            ThreadLockInput::EnterPlan => match out {
                ThreadLockOutput::Flag(Ok(outer)) => {
                    &&& pre.capture_depth == 0
                    &&& !pre.spec_holds_at_or_above(LockRank::GraphDriver)
                    &&& (outer <==> pre.plan_depth == 0)
                    &&& (outer ==> !pre.spec_holds_at_or_above(LockRank::CapturePlan))
                    &&& post.plan_depth == pre.plan_depth + 1
                    &&& post.device_window_depth == pre.device_window_depth
                    &&& post.capture_depth == 0
                    &&& post.graph_driver_depth == 0
                    &&& post.graph_launch_depth == 0
                    &&& post.group_graph_depth == 0
                    &&& post.group_eager_depth == 0
                    &&& post.driver_op_depth == 0
                }
                ThreadLockOutput::Flag(Err(_)) => Self::spec_same_state(pre, post),
                _ => false,
            },
            ThreadLockInput::ExitPlan => match out {
                ThreadLockOutput::Flag(Ok(release)) => {
                    &&& pre.plan_depth > 0
                    &&& post.plan_depth + 1 == pre.plan_depth
                    &&& (release <==> post.plan_depth == 0)
                    &&& post.device_window_depth == pre.device_window_depth
                    &&& post.capture_depth == pre.capture_depth
                    &&& post.graph_driver_depth == pre.graph_driver_depth
                    &&& post.graph_launch_depth == pre.graph_launch_depth
                    &&& post.group_graph_depth == pre.group_graph_depth
                    &&& post.group_eager_depth == pre.group_eager_depth
                    &&& post.driver_op_depth == pre.driver_op_depth
                }
                ThreadLockOutput::Flag(Err(err)) => {
                    err == GateError::Underflow
                        && pre.plan_depth == 0
                        && Self::spec_same_state(pre, post)
                }
                _ => false,
            },
            ThreadLockInput::EnterGraphDriver => match out {
                ThreadLockOutput::Unit(Ok(())) => {
                    &&& !pre.spec_holds_at_or_above(LockRank::GraphDriver)
                    &&& pre.graph_driver_depth == 0
                    &&& post.graph_driver_depth == 1
                    &&& post.device_window_depth == pre.device_window_depth
                    &&& post.capture_depth == pre.capture_depth
                    &&& post.plan_depth == pre.plan_depth
                    &&& post.graph_launch_depth == 0
                    &&& post.group_graph_depth == 0
                    &&& post.group_eager_depth == 0
                    &&& post.driver_op_depth == 0
                }
                ThreadLockOutput::Unit(Err(err)) => {
                    err == GateError::LockOrderViolation && Self::spec_same_state(pre, post)
                }
                _ => false,
            },
            ThreadLockInput::ExitGraphDriver => match out {
                ThreadLockOutput::Unit(Ok(())) => {
                    &&& pre.graph_driver_depth == 1
                    &&& post.graph_driver_depth == 0
                    &&& post.device_window_depth == pre.device_window_depth
                    &&& post.capture_depth == pre.capture_depth
                    &&& post.plan_depth == pre.plan_depth
                    &&& post.graph_launch_depth == pre.graph_launch_depth
                    &&& post.group_graph_depth == pre.group_graph_depth
                    &&& post.group_eager_depth == pre.group_eager_depth
                    &&& post.driver_op_depth == pre.driver_op_depth
                }
                ThreadLockOutput::Unit(Err(err)) => {
                    err == GateError::Underflow
                        && pre.graph_driver_depth == 0
                        && Self::spec_same_state(pre, post)
                }
                _ => false,
            },
            ThreadLockInput::EnterDriverOp => match out {
                ThreadLockOutput::Flag(Ok(outer)) => {
                    &&& pre.graph_launch_depth == 0
                    &&& pre.group_graph_depth == 0
                    &&& pre.group_eager_depth == 0
                    &&& (outer <==> pre.driver_op_depth == 0)
                    &&& (outer ==> !pre.spec_holds_at_or_above(LockRank::DriverGate))
                    &&& post.driver_op_depth == pre.driver_op_depth + 1
                    &&& post.device_window_depth == pre.device_window_depth
                    &&& post.capture_depth == pre.capture_depth
                    &&& post.plan_depth == pre.plan_depth
                    &&& post.graph_driver_depth == pre.graph_driver_depth
                    &&& post.graph_launch_depth == 0
                    &&& post.group_graph_depth == 0
                    &&& post.group_eager_depth == 0
                }
                ThreadLockOutput::Flag(Err(err)) => {
                    &&& Self::spec_same_state(pre, post)
                    &&& ((pre.graph_launch_depth > 0
                        || pre.group_graph_depth > 0
                        || pre.group_eager_depth > 0)
                        ==> err == GateError::DriverOpWhileSubmit)
                }
                _ => false,
            },
            ThreadLockInput::ExitDriverOp => match out {
                ThreadLockOutput::Flag(Ok(release)) => {
                    &&& pre.driver_op_depth > 0
                    &&& post.driver_op_depth + 1 == pre.driver_op_depth
                    &&& (release <==> post.driver_op_depth == 0)
                    &&& post.device_window_depth == pre.device_window_depth
                    &&& post.capture_depth == pre.capture_depth
                    &&& post.plan_depth == pre.plan_depth
                    &&& post.graph_driver_depth == pre.graph_driver_depth
                    &&& post.graph_launch_depth == pre.graph_launch_depth
                    &&& post.group_graph_depth == pre.group_graph_depth
                    &&& post.group_eager_depth == pre.group_eager_depth
                }
                ThreadLockOutput::Flag(Err(err)) => {
                    err == GateError::Underflow
                        && pre.driver_op_depth == 0
                        && Self::spec_same_state(pre, post)
                }
                _ => false,
            },
            ThreadLockInput::EnterGraphLaunch => match out {
                ThreadLockOutput::Acquired(acquired) => {
                    &&& (acquired <==> (
                        pre.driver_op_depth == 0
                        && pre.capture_depth == 0
                        && pre.group_graph_depth == 0
                        && pre.group_eager_depth == 0
                        && pre.graph_launch_depth == 0
                    ))
                    &&& (acquired ==> !pre.spec_holds_at_or_above(LockRank::DriverGate)
                        && post.graph_launch_depth == 1
                        && post.device_window_depth == pre.device_window_depth
                        && post.capture_depth == pre.capture_depth
                        && post.plan_depth == pre.plan_depth
                        && post.graph_driver_depth == pre.graph_driver_depth
                        && post.group_graph_depth == pre.group_graph_depth
                        && post.group_eager_depth == pre.group_eager_depth
                        && post.driver_op_depth == pre.driver_op_depth)
                    &&& (!acquired ==> Self::spec_same_state(pre, post))
                }
                _ => false,
            },
            ThreadLockInput::ExitGraphLaunch => match out {
                ThreadLockOutput::Unit(Ok(())) => {
                    &&& pre.graph_launch_depth == 1
                    &&& post.graph_launch_depth == 0
                    &&& post.device_window_depth == pre.device_window_depth
                    &&& post.capture_depth == pre.capture_depth
                    &&& post.plan_depth == pre.plan_depth
                    &&& post.graph_driver_depth == pre.graph_driver_depth
                    &&& post.group_graph_depth == pre.group_graph_depth
                    &&& post.group_eager_depth == pre.group_eager_depth
                    &&& post.driver_op_depth == pre.driver_op_depth
                }
                ThreadLockOutput::Unit(Err(err)) => {
                    err == GateError::Underflow
                        && pre.graph_launch_depth == 0
                        && Self::spec_same_state(pre, post)
                }
                _ => false,
            },
            ThreadLockInput::JoinGroup(mode) => match out {
                ThreadLockOutput::Flag(Ok(outer)) => match mode {
                    GroupMode::GraphSubmit => {
                        &&& pre.driver_op_depth == 0
                        &&& pre.group_eager_depth == 0
                        &&& pre.graph_launch_depth == 0
                        &&& (outer <==> pre.group_graph_depth == 0)
                        &&& post.group_graph_depth == pre.group_graph_depth + 1
                        &&& post.device_window_depth == pre.device_window_depth
                        &&& post.capture_depth == pre.capture_depth
                        &&& post.plan_depth == pre.plan_depth
                        &&& post.graph_driver_depth == pre.graph_driver_depth
                        &&& post.graph_launch_depth == 0
                        &&& post.group_eager_depth == 0
                        &&& post.driver_op_depth == 0
                    }
                    GroupMode::Eager => {
                        &&& pre.capture_depth == 0
                        &&& pre.plan_depth == 0
                        &&& pre.graph_driver_depth == 0
                        &&& pre.graph_launch_depth == 0
                        &&& pre.group_graph_depth == 0
                        &&& pre.driver_op_depth == 0
                        &&& (outer <==> pre.group_eager_depth == 0)
                        &&& post.group_eager_depth == pre.group_eager_depth + 1
                        &&& post.device_window_depth == pre.device_window_depth
                        &&& post.capture_depth == 0
                        &&& post.plan_depth == 0
                        &&& post.graph_driver_depth == 0
                        &&& post.graph_launch_depth == 0
                        &&& post.group_graph_depth == 0
                        &&& post.driver_op_depth == 0
                    }
                },
                ThreadLockOutput::Flag(Err(_)) => Self::spec_same_state(pre, post),
                _ => false,
            },
            ThreadLockInput::LeaveGroup(mode) => match out {
                ThreadLockOutput::Flag(Ok(left_all)) => match mode {
                    GroupMode::GraphSubmit => {
                        &&& pre.group_graph_depth > 0
                        &&& post.group_graph_depth + 1 == pre.group_graph_depth
                        &&& (left_all <==> post.group_graph_depth == 0)
                        &&& post.device_window_depth == pre.device_window_depth
                        &&& post.capture_depth == pre.capture_depth
                        &&& post.plan_depth == pre.plan_depth
                        &&& post.graph_driver_depth == pre.graph_driver_depth
                        &&& post.graph_launch_depth == pre.graph_launch_depth
                        &&& post.group_eager_depth == pre.group_eager_depth
                        &&& post.driver_op_depth == pre.driver_op_depth
                    }
                    GroupMode::Eager => {
                        &&& pre.group_eager_depth > 0
                        &&& post.group_eager_depth + 1 == pre.group_eager_depth
                        &&& (left_all <==> post.group_eager_depth == 0)
                        &&& post.device_window_depth == pre.device_window_depth
                        &&& post.capture_depth == pre.capture_depth
                        &&& post.plan_depth == pre.plan_depth
                        &&& post.graph_driver_depth == pre.graph_driver_depth
                        &&& post.graph_launch_depth == pre.graph_launch_depth
                        &&& post.group_graph_depth == pre.group_graph_depth
                        &&& post.driver_op_depth == pre.driver_op_depth
                    }
                },
                ThreadLockOutput::Flag(Err(err)) => {
                    &&& err == GateError::Underflow
                    &&& Self::spec_same_state(pre, post)
                    &&& match mode {
                        GroupMode::GraphSubmit => pre.group_graph_depth == 0,
                        GroupMode::Eager => pre.group_eager_depth == 0,
                    }
                }
                _ => false,
            },
        }
    }

    /// Steps one [`ThreadLockInput`] synchronously and returns its [`ThreadLockOutput`].
    pub(crate) fn step(&mut self, input: ThreadLockInput) -> (out: ThreadLockOutput)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            Self::spec_step_out(*old(self), *final(self), input, out),
    {
        match input {
            ThreadLockInput::EnterDeviceWindow => {
                ThreadLockOutput::Unit(self.try_enter_device_window())
            }
            ThreadLockInput::ExitDeviceWindow => {
                ThreadLockOutput::Unit(self.exit_device_window())
            }
            ThreadLockInput::EnterCapture => ThreadLockOutput::Flag(self.try_enter_capture()),
            ThreadLockInput::ExitCapture => ThreadLockOutput::Flag(self.exit_capture()),
            ThreadLockInput::EnterPlan => ThreadLockOutput::Flag(self.try_enter_plan()),
            ThreadLockInput::ExitPlan => ThreadLockOutput::Flag(self.exit_plan()),
            ThreadLockInput::EnterGraphDriver => {
                ThreadLockOutput::Unit(self.try_enter_graph_driver())
            }
            ThreadLockInput::ExitGraphDriver => {
                ThreadLockOutput::Unit(self.exit_graph_driver())
            }
            ThreadLockInput::EnterDriverOp => ThreadLockOutput::Flag(self.try_enter_driver_op()),
            ThreadLockInput::ExitDriverOp => ThreadLockOutput::Flag(self.exit_driver_op()),
            ThreadLockInput::EnterGraphLaunch => {
                ThreadLockOutput::Acquired(self.try_enter_graph_launch())
            }
            ThreadLockInput::ExitGraphLaunch => {
                ThreadLockOutput::Unit(self.exit_graph_launch())
            }
            ThreadLockInput::JoinGroup(mode) => ThreadLockOutput::Flag(self.try_join_group(mode)),
            ThreadLockInput::LeaveGroup(mode) => ThreadLockOutput::Flag(self.leave_group(mode)),
        }
    }
}

impl Machine for ThreadLockState {
    type Input = ThreadLockInput;
    type Output = ThreadLockOutput;

    closed spec fn inv(&self) -> bool {
        ThreadLockState::inv(self)
    }

    closed spec fn spec_step(pre: Self, post: Self, input: Self::Input) -> bool {
        &&& ThreadLockState::inv(&pre)
        &&& ThreadLockState::inv(&post)
        &&& post.pending_output.is_some()
        &&& Self::spec_step_out(pre, post, input, post.pending_output.unwrap())
    }

    fn take(&mut self, input: Self::Input) {
        let out = self.step(input);
        self.pending_output = Some(out);
    }

    fn next(&mut self) -> Option<Self::Output> {
        let out = self.pending_output;
        self.pending_output = None;
        out
    }
}

// ============================================================================
// Proof-only composed lock system (`GateSystem`) & deadlock-freedom theorems
// ============================================================================

/// Proof-only wait target representing the exact blocking wait points in production.
pub ghost enum WaitTarget {
    /// Parked at `LaunchBarrier` waiting for peer ranks (rank 0).
    LaunchBarrier,
    /// Blocked in `private::lock_device_window(device)` (rank 1).
    DeviceWindow(int),
    /// Blocked on Tier 1 `CAPTURE_PLAN_GATE` Side A (`Capture`) (rank 2).
    Tier1A,
    /// Blocked on Tier 1 `CAPTURE_PLAN_GATE` Side B (`Plan` / `GroupHold::Eager`) (rank 2).
    Tier1B,
    /// Blocked on `GRAPH_DRIVER_LOCK` (rank 3).
    GraphDriver,
    /// Blocked on Tier 2 `GATE` Side A (`GroupHold` / solo `GraphLaunch`) (rank 4).
    Tier2A,
    /// Blocked on Tier 2 `GATE` Side B (`DriverOp` or strict-priority `wait_side_a_idle`) (rank 4).
    Tier2B,
}

/// Lock rank of a [`WaitTarget`].
pub open spec fn wait_target_rank(w: WaitTarget) -> LockRank {
    match w {
        WaitTarget::LaunchBarrier => LockRank::LaunchBarrier,
        WaitTarget::DeviceWindow(_) => LockRank::DeviceWindow,
        WaitTarget::Tier1A | WaitTarget::Tier1B => LockRank::CapturePlan,
        WaitTarget::GraphDriver => LockRank::GraphDriver,
        WaitTarget::Tier2A | WaitTarget::Tier2B => LockRank::DriverGate,
    }
}

/// Proof-only composed system state uniting Tier 1 (`CAPTURE_PLAN_GATE`), Tier 2 (`GATE`),
/// per-device windows, `GRAPH_DRIVER_LOCK`, all threads' [`ThreadLockState`], explicit waiting
/// states, and active `GroupHold` instances.
///
/// Exists exclusively for Verus verification; runtime code never materializes this struct or
/// merges the runtime mutexes.
pub ghost struct GateSystem {
    /// Tier 1 bipartite gate (`CAPTURE_PLAN_GATE`).
    pub tier1: BipartiteGate,
    /// Tier 2 bipartite gate (`GATE`).
    pub tier2: BipartiteGate,
    /// Exclusive holder of each `private::lock_device_window(device)`.
    pub device_window_holder: Map<int, nat>,
    /// Exclusive holder of `GRAPH_DRIVER_LOCK`, if held.
    pub graph_driver_holder: Option<nat>,
    /// Per-thread [`ThreadLockState`] (threads absent from the map hold zero locks).
    pub threads: Map<nat, ThreadLockState>,
    /// Active blocking wait target for threads currently parked on a lock or barrier.
    pub waiting: Map<nat, WaitTarget>,
    /// Threads currently holding Tier 1 Side A (`Capture`).
    pub tier1_a_holders: Set<nat>,
    /// Threads currently holding direct Tier 1 Side B (`Plan`).
    pub tier1_b_plan_holders: Set<nat>,
    /// Threads mid-acquisition of `GroupHold(Eager)` (holding Tier 1 Side B, acquiring Tier 2 Side A).
    pub eager_acquiring: Set<nat>,
    /// Threads currently holding solo Tier 2 Side A (`GraphLaunch`).
    pub tier2_a_solo_holders: Set<nat>,
    /// Threads currently holding Tier 2 Side B (`DriverOp`).
    pub tier2_b_holders: Set<nat>,
    /// Active `GroupHold(GraphSubmit)` instances mapped to their participating threads.
    pub graph_groups: Map<nat, Set<nat>>,
    /// Active `GroupHold(Eager)` instances mapped to their participating threads.
    pub eager_groups: Map<nat, Set<nat>>,
}

/// Effective [`ThreadLockState`] of thread `t` in a thread map (absent threads hold zero locks).
pub open spec fn thread_of(threads: Map<nat, ThreadLockState>, t: nat) -> ThreadLockState {
    if threads.contains_key(t) {
        threads[t]
    } else {
        ThreadLockState::spec_new()
    }
}

/// Whether thread `t` holds any lock at rank `>= r` given `threads` and `eager_acquiring`.
pub open spec fn holds_at_or_above_of(
    threads: Map<nat, ThreadLockState>,
    eager_acquiring: Set<nat>,
    t: nat,
    r: LockRank,
) -> bool {
    thread_of(threads, t).spec_holds_at_or_above(r)
        || (eager_acquiring.contains(t) && r.spec_rank() <= LockRank::CapturePlan.spec_rank())
}

impl GateSystem {
    /// Initial idle system with zero locks held and zero waiting threads.
    pub open spec fn init() -> Self {
        Self {
            tier1: BipartiteGate::spec_new(),
            tier2: BipartiteGate::spec_new(),
            device_window_holder: Map::empty(),
            graph_driver_holder: None,
            threads: Map::empty(),
            waiting: Map::empty(),
            tier1_a_holders: Set::empty(),
            tier1_b_plan_holders: Set::empty(),
            eager_acquiring: Set::empty(),
            tier2_a_solo_holders: Set::empty(),
            tier2_b_holders: Set::empty(),
            graph_groups: Map::empty(),
            eager_groups: Map::empty(),
        }
    }

    /// Effective [`ThreadLockState`] of thread `t`.
    pub open spec fn thread(self, t: nat) -> ThreadLockState {
        thread_of(self.threads, t)
    }

    /// Whether thread `t` holds any lock at rank `>= r` (including via a `GroupHold` or an
    /// in-flight `GroupHold(Eager)` Tier 1 acquisition).
    pub open spec fn thread_holds_at_or_above(self, t: nat, r: LockRank) -> bool {
        holds_at_or_above_of(self.threads, self.eager_acquiring, t, r)
    }

    /// Inductive system invariant uniting tier mutual exclusion, group hold accounting, per-thread
    /// invariants, and the strict wait-order property across all five ranks.
    pub open(in crate::graph_lease) spec fn inv(self) -> bool {
        // 1. Both tiers satisfy bipartite mutual exclusion.
        &&& self.tier1.inv()
        &&& self.tier2.inv()
        // 2. Active holder sets match the runtime gate counters exactly.
        &&& self.tier1.active_a as nat == self.tier1_a_holders.len()
        &&& self.tier1.active_b as nat
            == self.tier1_b_plan_holders.len()
                + self.eager_acquiring.len()
                + self.eager_groups.dom().len()
        &&& self.tier2.active_a as nat
            == self.tier2_a_solo_holders.len()
                + self.graph_groups.dom().len()
                + self.eager_groups.dom().len()
        &&& self.tier2.active_b as nat == self.tier2_b_holders.len()
        // 3. Every thread satisfies its local invariant.
        &&& forall|t: nat| #[trigger] thread_of(self.threads, t).inv()
        // 4. Thread lock depths agree with holder sets and active group memberships.
        &&& forall|t: nat|
            #[trigger] self.tier1_a_holders.contains(t) <==> thread_of(self.threads, t).capture_depth > 0
        &&& forall|t: nat|
            #[trigger] self.tier1_b_plan_holders.contains(t) <==> thread_of(self.threads, t).plan_depth > 0
        &&& forall|t: nat|
            #[trigger] self.tier2_a_solo_holders.contains(t)
                <==> thread_of(self.threads, t).graph_launch_depth > 0
        &&& forall|t: nat|
            #[trigger] self.tier2_b_holders.contains(t) <==> thread_of(self.threads, t).driver_op_depth > 0
        &&& forall|t: nat| #[trigger] self.eager_acquiring.contains(t)
            ==> !thread_of(self.threads, t).spec_holds_at_or_above(LockRank::CapturePlan)
        // 5. Exclusive device windows and GRAPH_DRIVER_LOCK agree with ThreadLockState.
        &&& forall|d: int| #[trigger] self.device_window_holder.contains_key(d)
            ==> thread_of(self.threads, self.device_window_holder[d]).device_window_depth > 0
        &&& match self.graph_driver_holder {
            Some(h) => thread_of(self.threads, h).graph_driver_depth > 0,
            None => true,
        }
        // 6. Group participation implies an active group hold; every member records its mode in
        //    its own ThreadLockState.
        &&& forall|g: nat, t: nat|
            self.graph_groups.contains_key(g) && #[trigger] self.graph_groups[g].contains(t)
                ==> thread_of(self.threads, t).group_graph_depth > 0
        &&& forall|g: nat, t: nat|
            self.eager_groups.contains_key(g) && #[trigger] self.eager_groups[g].contains(t)
                ==> thread_of(self.threads, t).group_eager_depth > 0
        &&& forall|t: nat| #[trigger] thread_of(self.threads, t).group_graph_depth > 0
            ==> exists|g: nat| self.graph_groups.contains_key(g) && self.graph_groups[g].contains(t)
        &&& forall|t: nat| #[trigger] thread_of(self.threads, t).group_eager_depth > 0
            ==> exists|g: nat| self.eager_groups.contains_key(g) && self.eager_groups[g].contains(t)
        // 7. Strict wait-order invariant: every waiting thread holds NO lock at or above the rank
        //    it is waiting for.
        &&& forall|t: nat| #[trigger] self.waiting.contains_key(t)
            ==> !holds_at_or_above_of(self.threads, self.eager_acquiring, t, wait_target_rank(self.waiting[t]))
    }

    /// Wait-for relation: `waiter` is blocked on a lock/barrier held or blocked by `holder`.
    ///
    /// - Waiting on `LaunchBarrier` (rank 0) blocks only on peer ranks that have not arrived at
    ///   rank 0 (i.e. not waiting, or waiting on a lock at rank `> 0`).
    /// - Waiting on `DeviceWindow(d)` (rank 1) blocks on the current `device_window_holder[d]`.
    /// - Waiting on `Tier1A` or `Tier1B` (rank 2) blocks on any thread holding Tier 1 (capture,
    ///   plan, in-flight eager acquire, or member of an active `GroupHold(Eager)`).
    /// - Waiting on `GraphDriver` (rank 3) blocks on `graph_driver_holder`.
    /// - Waiting on `Tier2A` or `Tier2B` (rank 4) blocks on any thread holding Tier 2 (solo graph
    ///   launch, driver op, or member of an active `GroupHold`).
    pub open(in crate::graph_lease) spec fn waits_on(self, waiter: nat, holder: nat) -> bool {
        &&& self.waiting.contains_key(waiter)
        &&& match self.waiting[waiter] {
            WaitTarget::LaunchBarrier => {
                !self.waiting.contains_key(holder)
                    || wait_target_rank(self.waiting[holder]).spec_rank()
                        > LockRank::LaunchBarrier.spec_rank()
            }
            WaitTarget::DeviceWindow(d) => {
                self.device_window_holder.contains_key(d) && self.device_window_holder[d] == holder
            }
            WaitTarget::Tier1A | WaitTarget::Tier1B => {
                self.tier1_a_holders.contains(holder)
                    || self.tier1_b_plan_holders.contains(holder)
                    || self.eager_acquiring.contains(holder)
                    || self.thread(holder).group_eager_depth > 0
            }
            WaitTarget::GraphDriver => self.graph_driver_holder == Some(holder),
            WaitTarget::Tier2A | WaitTarget::Tier2B => {
                self.tier2_a_solo_holders.contains(holder)
                    || self.tier2_b_holders.contains(holder)
                    || self.thread(holder).group_graph_depth > 0
                    || self.thread(holder).group_eager_depth > 0
            }
        }
    }
}

/// Helper: monotonicity of `spec_holds_at_or_above` along `LockRank::spec_rank`.
pub proof fn lemma_holds_monotone(ts: ThreadLockState, r1: LockRank, r2: LockRank)
    requires
        r1.spec_rank() <= r2.spec_rank(),
        ts.spec_holds_at_or_above(r2),
    ensures
        ts.spec_holds_at_or_above(r1),
{
}

/// Helper: monotonicity of `GateSystem::thread_holds_at_or_above` along `LockRank::spec_rank`.
pub proof fn lemma_system_holds_monotone(s: GateSystem, t: nat, r1: LockRank, r2: LockRank)
    requires
        r1.spec_rank() <= r2.spec_rank(),
        s.thread_holds_at_or_above(t, r2),
    ensures
        s.thread_holds_at_or_above(t, r1),
{
}

/// Theorem 1: The initial composed state satisfies [`GateSystem::inv`].
pub proof fn lemma_init_inv()
    ensures
        GateSystem::init().inv(),
{
}

/// Theorem 2 (Same-tier mutual exclusion): Under [`GateSystem::inv`], no two threads can
/// simultaneously hold opposite sides of Tier 1 (`Capture` vs `Plan` / `GroupHold::Eager`) or
/// opposite sides of Tier 2 (`DriverOp` vs `GraphLaunch` / `GroupHold`).
pub(crate) proof fn lemma_same_tier_mutual_exclusion(s: GateSystem, t1: nat, t2: nat)
    requires
        s.inv(),
    ensures
        !(s.thread(t1).capture_depth > 0
            && (s.thread(t2).plan_depth > 0
                || s.thread(t2).group_eager_depth > 0
                || s.eager_acquiring.contains(t2))),
        !(s.thread(t1).driver_op_depth > 0
            && (s.thread(t2).graph_launch_depth > 0
                || s.thread(t2).group_graph_depth > 0
                || s.thread(t2).group_eager_depth > 0)),
{
    if s.thread(t1).capture_depth > 0 {
        assert(s.tier1_a_holders.contains(t1));
        assert(s.tier1_a_holders.len() > 0) by {
            assert(s.tier1_a_holders.remove(t1).len() + 1 == s.tier1_a_holders.len());
        }
        if s.thread(t2).plan_depth > 0 {
            assert(s.tier1_b_plan_holders.contains(t2));
            assert(s.tier1_b_plan_holders.len() > 0) by {
                assert(s.tier1_b_plan_holders.remove(t2).len() + 1 == s.tier1_b_plan_holders.len());
            }
        }
        if s.eager_acquiring.contains(t2) {
            assert(s.eager_acquiring.len() > 0) by {
                assert(s.eager_acquiring.remove(t2).len() + 1 == s.eager_acquiring.len());
            }
        }
        if s.thread(t2).group_eager_depth > 0 {
            let g = choose|g: nat| s.eager_groups.contains_key(g) && s.eager_groups[g].contains(t2);
            assert(s.eager_groups.dom().contains(g));
            assert(s.eager_groups.dom().len() > 0) by {
                assert(s.eager_groups.dom().remove(g).len() + 1 == s.eager_groups.dom().len());
            }
        }
    }
    if s.thread(t1).driver_op_depth > 0 {
        assert(s.tier2_b_holders.contains(t1));
        assert(s.tier2_b_holders.len() > 0) by {
            assert(s.tier2_b_holders.remove(t1).len() + 1 == s.tier2_b_holders.len());
        }
        if s.thread(t2).graph_launch_depth > 0 {
            assert(s.tier2_a_solo_holders.contains(t2));
            assert(s.tier2_a_solo_holders.len() > 0) by {
                assert(s.tier2_a_solo_holders.remove(t2).len() + 1 == s.tier2_a_solo_holders.len());
            }
        }
        if s.thread(t2).group_graph_depth > 0 {
            let g = choose|g: nat| s.graph_groups.contains_key(g) && s.graph_groups[g].contains(t2);
            assert(s.graph_groups.dom().contains(g));
            assert(s.graph_groups.dom().len() > 0) by {
                assert(s.graph_groups.dom().remove(g).len() + 1 == s.graph_groups.dom().len());
            }
        }
        if s.thread(t2).group_eager_depth > 0 {
            let g = choose|g: nat| s.eager_groups.contains_key(g) && s.eager_groups[g].contains(t2);
            assert(s.eager_groups.dom().contains(g));
            assert(s.eager_groups.dom().len() > 0) by {
                assert(s.eager_groups.dom().remove(g).len() + 1 == s.eager_groups.dom().len());
            }
        }
    }
}

/// Theorem 3 (Strict rank ascent along every wait-for edge): Whenever `waiter` waits on `holder`
/// and `holder` is itself waiting, `holder` must be waiting on a strictly higher lock rank.
pub proof fn lemma_waits_on_strict_rank_ascent(s: GateSystem, waiter: nat, holder: nat)
    requires
        s.inv(),
        s.waits_on(waiter, holder),
        s.waiting.contains_key(holder),
    ensures
        wait_target_rank(s.waiting[waiter]).spec_rank()
            < wait_target_rank(s.waiting[holder]).spec_rank(),
{
    let w1 = s.waiting[waiter];
    let r1 = wait_target_rank(w1);
    let r2 = wait_target_rank(s.waiting[holder]);
    match w1 {
        WaitTarget::LaunchBarrier => {}
        WaitTarget::DeviceWindow(d) => {
            assert(s.device_window_holder.contains_key(d));
            assert(s.thread(holder).device_window_depth > 0);
            assert(s.thread_holds_at_or_above(holder, r1));
            if r2.spec_rank() <= r1.spec_rank() {
                lemma_system_holds_monotone(s, holder, r2, r1);
                assert(false);
            }
        }
        WaitTarget::Tier1A | WaitTarget::Tier1B => {
            assert(s.thread_holds_at_or_above(holder, r1));
            if r2.spec_rank() <= r1.spec_rank() {
                lemma_system_holds_monotone(s, holder, r2, r1);
                assert(false);
            }
        }
        WaitTarget::GraphDriver => {
            assert(s.thread(holder).graph_driver_depth > 0);
            assert(s.thread_holds_at_or_above(holder, r1));
            if r2.spec_rank() <= r1.spec_rank() {
                lemma_system_holds_monotone(s, holder, r2, r1);
                assert(false);
            }
        }
        WaitTarget::Tier2A | WaitTarget::Tier2B => {
            assert(s.thread_holds_at_or_above(holder, r1));
            if r2.spec_rank() <= r1.spec_rank() {
                lemma_system_holds_monotone(s, holder, r2, r1);
                assert(false);
            }
        }
    }
}

/// Corollary: No thread can ever wait on itself (directly or through its own group).
pub proof fn lemma_no_self_wait(s: GateSystem, t: nat)
    requires
        s.inv(),
    ensures
        !s.waits_on(t, t),
{
    if s.waits_on(t, t) {
        lemma_waits_on_strict_rank_ascent(s, t, t);
    }
}

/// Helper induction for wait-for path rank ascent.
proof fn lemma_wait_path_rank_ascent(s: GateSystem, path: Seq<nat>, k: int)
    requires
        s.inv(),
        1 <= k < path.len(),
        forall|i: int| 0 <= i < path.len() - 1 ==> s.waits_on(#[trigger] path[i], path[i + 1]),
        s.waiting.contains_key(path[path.len() - 1]),
    ensures
        s.waiting.contains_key(path[0]),
        s.waiting.contains_key(path[k]),
        wait_target_rank(s.waiting[path[0]]).spec_rank()
            < wait_target_rank(s.waiting[path[k]]).spec_rank(),
    decreases k,
{
    assert(s.waits_on(path[0], path[1]));
    if k == 1 {
        if path.len() > 2 {
            assert(s.waits_on(path[1], path[2]));
        }
        lemma_waits_on_strict_rank_ascent(s, path[0], path[1]);
    } else {
        lemma_wait_path_rank_ascent(s, path, k - 1);
        assert(s.waits_on(path[k - 1], path[k]));
        if k + 1 < path.len() {
            assert(s.waits_on(path[k], path[k + 1]));
        }
        lemma_waits_on_strict_rank_ascent(s, path[k - 1], path[k]);
    }
}

/// Theorem 4 (Wait-for graph acyclicity / deadlock freedom): Under [`GateSystem::inv`], no finite
/// wait-for cycle `cycle[0] -> cycle[1] -> ... -> cycle[n - 1] == cycle[0]` can exist.
pub proof fn lemma_wait_graph_acyclic(s: GateSystem, cycle: Seq<nat>)
    requires
        s.inv(),
        cycle.len() >= 2,
        cycle[0] == cycle[cycle.len() - 1],
        forall|i: int| 0 <= i < cycle.len() - 1 ==> s.waits_on(#[trigger] cycle[i], cycle[i + 1]),
    ensures
        false,
{
    assert(s.waits_on(cycle[0], cycle[1]));
    assert(s.waiting.contains_key(cycle[0]));
    assert(s.waiting.contains_key(cycle[cycle.len() - 1]));
    lemma_wait_path_rank_ascent(s, cycle, cycle.len() - 1);
}

// ============================================================================
// Step-correspondence lemmas: every production contract preserves `GateSystem::inv`
// ============================================================================

/// Frame helper: when `threads` changes only at `t` (keeping `group_graph_depth` and
/// `group_eager_depth` unchanged at `t`) and the group maps are unchanged, group-membership
/// invariants in [`GateSystem::inv`] are preserved.
proof fn lemma_frame_groups(pre: GateSystem, post: GateSystem, t: nat)
    requires
        pre.inv(),
        post.graph_groups == pre.graph_groups,
        post.eager_groups == pre.eager_groups,
        forall|t2: nat| t2 != t ==> thread_of(post.threads, t2) == thread_of(pre.threads, t2),
        thread_of(post.threads, t).group_graph_depth
            == thread_of(pre.threads, t).group_graph_depth,
        thread_of(post.threads, t).group_eager_depth
            == thread_of(pre.threads, t).group_eager_depth,
    ensures
        forall|g: nat, t2: nat|
            post.graph_groups.contains_key(g) && #[trigger] post.graph_groups[g].contains(t2)
                ==> thread_of(post.threads, t2).group_graph_depth > 0,
        forall|g: nat, t2: nat|
            post.eager_groups.contains_key(g) && #[trigger] post.eager_groups[g].contains(t2)
                ==> thread_of(post.threads, t2).group_eager_depth > 0,
        forall|t2: nat| #[trigger] thread_of(post.threads, t2).group_graph_depth > 0
            ==> exists|g: nat| post.graph_groups.contains_key(g) && post.graph_groups[g].contains(t2),
        forall|t2: nat| #[trigger] thread_of(post.threads, t2).group_eager_depth > 0
            ==> exists|g: nat| post.eager_groups.contains_key(g) && post.eager_groups[g].contains(t2),
{
    assert forall|g: nat, t2: nat|
        post.graph_groups.contains_key(g) && #[trigger] post.graph_groups[g].contains(t2)
        implies thread_of(post.threads, t2).group_graph_depth > 0 by {
        assert(pre.graph_groups[g].contains(t2));
    }
    assert forall|g: nat, t2: nat|
        post.eager_groups.contains_key(g) && #[trigger] post.eager_groups[g].contains(t2)
        implies thread_of(post.threads, t2).group_eager_depth > 0 by {
        assert(pre.eager_groups[g].contains(t2));
    }
    assert forall|t2: nat| #[trigger] thread_of(post.threads, t2).group_graph_depth > 0
        implies exists|g: nat|
            post.graph_groups.contains_key(g) && post.graph_groups[g].contains(t2) by {
        assert(thread_of(pre.threads, t2).group_graph_depth > 0);
        let g = choose|g: nat|
            pre.graph_groups.contains_key(g) && pre.graph_groups[g].contains(t2);
        assert(post.graph_groups.contains_key(g) && post.graph_groups[g].contains(t2));
    }
    assert forall|t2: nat| #[trigger] thread_of(post.threads, t2).group_eager_depth > 0
        implies exists|g: nat|
            post.eager_groups.contains_key(g) && post.eager_groups[g].contains(t2) by {
        assert(thread_of(pre.threads, t2).group_eager_depth > 0);
        let g = choose|g: nat|
            pre.eager_groups.contains_key(g) && pre.eager_groups[g].contains(t2);
        assert(post.eager_groups.contains_key(g) && post.eager_groups[g].contains(t2));
    }
}

/// Frame helper: when `threads` changes only at `t`, `t` is not in `post.waiting`, and
/// `post.eager_acquiring == pre.eager_acquiring`, the wait-order invariant holds for all waiting
/// threads.
proof fn lemma_frame_waiting(pre: GateSystem, post: GateSystem, t: nat)
    requires
        pre.inv(),
        post.eager_acquiring == pre.eager_acquiring,
        !post.waiting.contains_key(t),
        forall|t2: nat| #[trigger] post.waiting.contains_key(t2)
            ==> pre.waiting.contains_key(t2) && post.waiting[t2] == pre.waiting[t2],
        forall|t2: nat| t2 != t ==> thread_of(post.threads, t2) == thread_of(pre.threads, t2),
    ensures
        forall|t2: nat| #[trigger] post.waiting.contains_key(t2)
            ==> !holds_at_or_above_of(
                post.threads,
                post.eager_acquiring,
                t2,
                wait_target_rank(post.waiting[t2]),
            ),
{
    assert forall|t2: nat| #[trigger] post.waiting.contains_key(t2)
        implies !holds_at_or_above_of(
            post.threads,
            post.eager_acquiring,
            t2,
            wait_target_rank(post.waiting[t2]),
        ) by {
        assert(t2 != t);
        assert(pre.waiting.contains_key(t2));
        assert(thread_of(post.threads, t2) == thread_of(pre.threads, t2));
    }
}

/// Frame helper: when `threads` changes only at `t` (without setting `ts_post` to hold rank >= 2
/// while `t` is in `eager_acquiring`), `device_window_depth` / `graph_driver_depth` / per-thread
/// `inv()` / `eager_acquiring` frame cleanly for all `t2 != t`.
proof fn lemma_frame_thread_basics(pre: GateSystem, post: GateSystem, t: nat)
    requires
        pre.inv(),
        post.eager_acquiring == pre.eager_acquiring,
        thread_of(post.threads, t).inv(),
        !pre.eager_acquiring.contains(t),
        forall|t2: nat| t2 != t ==> thread_of(post.threads, t2) == thread_of(pre.threads, t2),
    ensures
        forall|t2: nat| #[trigger] thread_of(post.threads, t2).inv(),
        forall|t2: nat| #[trigger] post.eager_acquiring.contains(t2)
            ==> !thread_of(post.threads, t2).spec_holds_at_or_above(LockRank::CapturePlan),
{
    assert forall|t2: nat| #[trigger] thread_of(post.threads, t2).inv() by {
        if t2 != t {
            assert(thread_of(post.threads, t2) == thread_of(pre.threads, t2));
        }
    }
    assert forall|t2: nat| #[trigger] post.eager_acquiring.contains(t2)
        implies !thread_of(post.threads, t2).spec_holds_at_or_above(LockRank::CapturePlan) by {
        assert(t2 != t);
        assert(pre.eager_acquiring.contains(t2));
        assert(thread_of(post.threads, t2) == thread_of(pre.threads, t2));
    }
}

/// Entering a blocking wait on `target` after verifying `can_wait_for(wait_target_rank(target))`
/// (and updating the corresponding `BipartiteGate` waiter/defer counter) preserves `inv()`.
pub(crate) proof fn lemma_step_begin_wait(
    pre: GateSystem,
    t: nat,
    target: WaitTarget,
    tier1_post: BipartiteGate,
    tier2_post: BipartiteGate,
)
    requires
        pre.inv(),
        !pre.thread_holds_at_or_above(t, wait_target_rank(target)),
        tier1_post.inv(),
        tier1_post.active_a == pre.tier1.active_a,
        tier1_post.active_b == pre.tier1.active_b,
        tier2_post.inv(),
        tier2_post.active_a == pre.tier2.active_a,
        tier2_post.active_b == pre.tier2.active_b,
    ensures
        (GateSystem {
            tier1: tier1_post,
            tier2: tier2_post,
            waiting: pre.waiting.insert(t, target),
            ..pre
        }).inv(),
{
    let post = GateSystem {
        tier1: tier1_post,
        tier2: tier2_post,
        waiting: pre.waiting.insert(t, target),
        ..pre
    };
    assert forall|t2: nat| #[trigger] post.waiting.contains_key(t2)
        implies !holds_at_or_above_of(
            post.threads,
            post.eager_acquiring,
            t2,
            wait_target_rank(post.waiting[t2]),
        ) by {
        if t2 != t {
            assert(pre.waiting.contains_key(t2));
        }
    }
}

/// Clearing a thread's wait status (e.g. waking from `LaunchBarrier` or `wait_side_a_idle`)
/// preserves `inv()`.
pub(crate) proof fn lemma_step_end_wait(
    pre: GateSystem,
    t: nat,
    tier1_post: BipartiteGate,
    tier2_post: BipartiteGate,
)
    requires
        pre.inv(),
        tier1_post.inv(),
        tier1_post.active_a == pre.tier1.active_a,
        tier1_post.active_b == pre.tier1.active_b,
        tier2_post.inv(),
        tier2_post.active_a == pre.tier2.active_a,
        tier2_post.active_b == pre.tier2.active_b,
    ensures
        (GateSystem {
            tier1: tier1_post,
            tier2: tier2_post,
            waiting: pre.waiting.remove(t),
            ..pre
        }).inv(),
{
    let post = GateSystem {
        tier1: tier1_post,
        tier2: tier2_post,
        waiting: pre.waiting.remove(t),
        ..pre
    };
    lemma_frame_waiting(pre, post, t);
}

/// Acquiring `DeviceWindow(d)` via [`ThreadLockState::try_enter_device_window`] preserves `inv()`.
pub(crate) proof fn lemma_step_acquire_device_window(
    pre: GateSystem,
    t: nat,
    d: int,
    ts_post: ThreadLockState,
)
    requires
        pre.inv(),
        !pre.device_window_holder.contains_key(d),
        !pre.thread(t).spec_holds_at_or_above(LockRank::DeviceWindow),
        !pre.eager_acquiring.contains(t),
        ts_post.inv(),
        ts_post.device_window_depth == 1,
        ts_post.capture_depth == pre.thread(t).capture_depth,
        ts_post.plan_depth == pre.thread(t).plan_depth,
        ts_post.graph_driver_depth == pre.thread(t).graph_driver_depth,
        ts_post.graph_launch_depth == pre.thread(t).graph_launch_depth,
        ts_post.group_graph_depth == pre.thread(t).group_graph_depth,
        ts_post.group_eager_depth == pre.thread(t).group_eager_depth,
        ts_post.driver_op_depth == pre.thread(t).driver_op_depth,
    ensures
        (GateSystem {
            device_window_holder: pre.device_window_holder.insert(d, t),
            threads: pre.threads.insert(t, ts_post),
            waiting: pre.waiting.remove(t),
            ..pre
        }).inv(),
{
    let post = GateSystem {
        device_window_holder: pre.device_window_holder.insert(d, t),
        threads: pre.threads.insert(t, ts_post),
        waiting: pre.waiting.remove(t),
        ..pre
    };
    lemma_frame_thread_basics(pre, post, t);
    lemma_frame_groups(pre, post, t);
    lemma_frame_waiting(pre, post, t);
    assert forall|d2: int| #[trigger] post.device_window_holder.contains_key(d2)
        implies thread_of(post.threads, post.device_window_holder[d2]).device_window_depth > 0 by {
        if d2 != d {
            assert(pre.device_window_holder.contains_key(d2));
        }
    }
}

/// Releasing `DeviceWindow(d)` via [`ThreadLockState::exit_device_window`] preserves `inv()`.
pub(crate) proof fn lemma_step_release_device_window(
    pre: GateSystem,
    t: nat,
    d: int,
    ts_post: ThreadLockState,
)
    requires
        pre.inv(),
        !pre.waiting.contains_key(t),
        !pre.eager_acquiring.contains(t),
        pre.device_window_holder.contains_key(d),
        pre.device_window_holder[d] == t,
        forall|d2: int| d2 != d && pre.device_window_holder.contains_key(d2)
            ==> pre.device_window_holder[d2] != t,
        ts_post.inv(),
        ts_post.device_window_depth == 0,
        ts_post.capture_depth == pre.thread(t).capture_depth,
        ts_post.plan_depth == pre.thread(t).plan_depth,
        ts_post.graph_driver_depth == pre.thread(t).graph_driver_depth,
        ts_post.graph_launch_depth == pre.thread(t).graph_launch_depth,
        ts_post.group_graph_depth == pre.thread(t).group_graph_depth,
        ts_post.group_eager_depth == pre.thread(t).group_eager_depth,
        ts_post.driver_op_depth == pre.thread(t).driver_op_depth,
    ensures
        (GateSystem {
            device_window_holder: pre.device_window_holder.remove(d),
            threads: pre.threads.insert(t, ts_post),
            ..pre
        }).inv(),
{
    let post = GateSystem {
        device_window_holder: pre.device_window_holder.remove(d),
        threads: pre.threads.insert(t, ts_post),
        ..pre
    };
    lemma_frame_thread_basics(pre, post, t);
    lemma_frame_groups(pre, post, t);
    lemma_frame_waiting(pre, post, t);
    assert forall|d2: int| #[trigger] post.device_window_holder.contains_key(d2)
        implies thread_of(post.threads, post.device_window_holder[d2]).device_window_depth > 0 by {
        assert(d2 != d);
        assert(pre.device_window_holder.contains_key(d2));
        assert(pre.device_window_holder[d2] != t);
    }
}

/// Entering Tier 1 Side A (`Capture`) via [`ThreadLockState::try_enter_capture`] +
/// [`BipartiteGate::finish_enter_a`] (when `outer`) preserves `inv()`.
pub(crate) proof fn lemma_step_enter_capture(
    pre: GateSystem,
    t: nat,
    outer: bool,
    ts_post: ThreadLockState,
    tier1_post: BipartiteGate,
)
    requires
        pre.inv(),
        !pre.eager_acquiring.contains(t),
        pre.thread(t).plan_depth == 0,
        !pre.thread(t).spec_holds_at_or_above(LockRank::GraphDriver),
        outer <==> pre.thread(t).capture_depth == 0,
        ts_post.inv(),
        ts_post.capture_depth == pre.thread(t).capture_depth + 1,
        ts_post.device_window_depth == pre.thread(t).device_window_depth,
        ts_post.plan_depth == 0,
        ts_post.graph_driver_depth == 0,
        ts_post.graph_launch_depth == 0,
        ts_post.group_graph_depth == 0,
        ts_post.group_eager_depth == 0,
        ts_post.driver_op_depth == 0,
        tier1_post.inv(),
        outer ==> (pre.tier1.active_b == 0 && tier1_post.active_a == pre.tier1.active_a + 1
            && tier1_post.active_b == 0),
        !outer ==> tier1_post == pre.tier1,
    ensures
        (GateSystem {
            tier1: tier1_post,
            threads: pre.threads.insert(t, ts_post),
            waiting: pre.waiting.remove(t),
            tier1_a_holders: pre.tier1_a_holders.insert(t),
            ..pre
        }).inv(),
{
    let post = GateSystem {
        tier1: tier1_post,
        threads: pre.threads.insert(t, ts_post),
        waiting: pre.waiting.remove(t),
        tier1_a_holders: pre.tier1_a_holders.insert(t),
        ..pre
    };
    if outer {
        assert(!pre.tier1_a_holders.contains(t));
    } else {
        assert(pre.tier1_a_holders.contains(t));
        assert(pre.tier1_a_holders.insert(t) =~= pre.tier1_a_holders);
    }
    lemma_frame_thread_basics(pre, post, t);
    lemma_frame_groups(pre, post, t);
    lemma_frame_waiting(pre, post, t);
}

/// Exiting Tier 1 Side A (`Capture`) via [`ThreadLockState::exit_capture`] +
/// [`BipartiteGate::exit_a`] (when `release`) preserves `inv()`.
pub(crate) proof fn lemma_step_exit_capture(
    pre: GateSystem,
    t: nat,
    release: bool,
    ts_post: ThreadLockState,
    tier1_post: BipartiteGate,
)
    requires
        pre.inv(),
        !pre.waiting.contains_key(t),
        !pre.eager_acquiring.contains(t),
        pre.thread(t).capture_depth > 0,
        release <==> ts_post.capture_depth == 0,
        ts_post.inv(),
        ts_post.capture_depth + 1 == pre.thread(t).capture_depth,
        ts_post.device_window_depth == pre.thread(t).device_window_depth,
        ts_post.plan_depth == pre.thread(t).plan_depth,
        ts_post.graph_driver_depth == pre.thread(t).graph_driver_depth,
        ts_post.graph_launch_depth == pre.thread(t).graph_launch_depth,
        ts_post.group_graph_depth == pre.thread(t).group_graph_depth,
        ts_post.group_eager_depth == pre.thread(t).group_eager_depth,
        ts_post.driver_op_depth == pre.thread(t).driver_op_depth,
        tier1_post.inv(),
        release ==> (tier1_post.active_a + 1 == pre.tier1.active_a
            && tier1_post.active_b == pre.tier1.active_b),
        !release ==> tier1_post == pre.tier1,
    ensures
        (GateSystem {
            tier1: tier1_post,
            threads: pre.threads.insert(t, ts_post),
            tier1_a_holders: if release {
                pre.tier1_a_holders.remove(t)
            } else {
                pre.tier1_a_holders
            },
            ..pre
        }).inv(),
{
    let post = GateSystem {
        tier1: tier1_post,
        threads: pre.threads.insert(t, ts_post),
        tier1_a_holders: if release {
            pre.tier1_a_holders.remove(t)
        } else {
            pre.tier1_a_holders
        },
        ..pre
    };
    assert(pre.tier1_a_holders.contains(t));
    lemma_frame_thread_basics(pre, post, t);
    lemma_frame_groups(pre, post, t);
    lemma_frame_waiting(pre, post, t);
}

/// Entering Tier 1 Side B (`Plan`) via [`ThreadLockState::try_enter_plan`] +
/// [`BipartiteGate::finish_enter_b`] (when `outer`) preserves `inv()`.
pub(crate) proof fn lemma_step_enter_plan(
    pre: GateSystem,
    t: nat,
    outer: bool,
    ts_post: ThreadLockState,
    tier1_post: BipartiteGate,
)
    requires
        pre.inv(),
        !pre.eager_acquiring.contains(t),
        pre.thread(t).capture_depth == 0,
        !pre.thread(t).spec_holds_at_or_above(LockRank::GraphDriver),
        outer <==> pre.thread(t).plan_depth == 0,
        ts_post.inv(),
        ts_post.plan_depth == pre.thread(t).plan_depth + 1,
        ts_post.device_window_depth == pre.thread(t).device_window_depth,
        ts_post.capture_depth == 0,
        ts_post.graph_driver_depth == 0,
        ts_post.graph_launch_depth == 0,
        ts_post.group_graph_depth == 0,
        ts_post.group_eager_depth == 0,
        ts_post.driver_op_depth == 0,
        tier1_post.inv(),
        outer ==> (pre.tier1.active_a == 0 && tier1_post.active_b == pre.tier1.active_b + 1
            && tier1_post.active_a == 0),
        !outer ==> tier1_post == pre.tier1,
    ensures
        (GateSystem {
            tier1: tier1_post,
            threads: pre.threads.insert(t, ts_post),
            waiting: pre.waiting.remove(t),
            tier1_b_plan_holders: pre.tier1_b_plan_holders.insert(t),
            ..pre
        }).inv(),
{
    let post = GateSystem {
        tier1: tier1_post,
        threads: pre.threads.insert(t, ts_post),
        waiting: pre.waiting.remove(t),
        tier1_b_plan_holders: pre.tier1_b_plan_holders.insert(t),
        ..pre
    };
    if outer {
        assert(!pre.tier1_b_plan_holders.contains(t));
    } else {
        assert(pre.tier1_b_plan_holders.contains(t));
        assert(pre.tier1_b_plan_holders.insert(t) =~= pre.tier1_b_plan_holders);
    }
    lemma_frame_thread_basics(pre, post, t);
    lemma_frame_groups(pre, post, t);
    lemma_frame_waiting(pre, post, t);
}

/// Exiting Tier 1 Side B (`Plan`) via [`ThreadLockState::exit_plan`] + [`BipartiteGate::exit_b`]
/// (when `release`) preserves `inv()`.
pub(crate) proof fn lemma_step_exit_plan(
    pre: GateSystem,
    t: nat,
    release: bool,
    ts_post: ThreadLockState,
    tier1_post: BipartiteGate,
)
    requires
        pre.inv(),
        !pre.waiting.contains_key(t),
        !pre.eager_acquiring.contains(t),
        pre.thread(t).plan_depth > 0,
        release <==> ts_post.plan_depth == 0,
        ts_post.inv(),
        ts_post.plan_depth + 1 == pre.thread(t).plan_depth,
        ts_post.device_window_depth == pre.thread(t).device_window_depth,
        ts_post.capture_depth == pre.thread(t).capture_depth,
        ts_post.graph_driver_depth == pre.thread(t).graph_driver_depth,
        ts_post.graph_launch_depth == pre.thread(t).graph_launch_depth,
        ts_post.group_graph_depth == pre.thread(t).group_graph_depth,
        ts_post.group_eager_depth == pre.thread(t).group_eager_depth,
        ts_post.driver_op_depth == pre.thread(t).driver_op_depth,
        tier1_post.inv(),
        release ==> (tier1_post.active_b + 1 == pre.tier1.active_b
            && tier1_post.active_a == pre.tier1.active_a),
        !release ==> tier1_post == pre.tier1,
    ensures
        (GateSystem {
            tier1: tier1_post,
            threads: pre.threads.insert(t, ts_post),
            tier1_b_plan_holders: if release {
                pre.tier1_b_plan_holders.remove(t)
            } else {
                pre.tier1_b_plan_holders
            },
            ..pre
        }).inv(),
{
    let post = GateSystem {
        tier1: tier1_post,
        threads: pre.threads.insert(t, ts_post),
        tier1_b_plan_holders: if release {
            pre.tier1_b_plan_holders.remove(t)
        } else {
            pre.tier1_b_plan_holders
        },
        ..pre
    };
    assert(pre.tier1_b_plan_holders.contains(t));
    lemma_frame_thread_basics(pre, post, t);
    lemma_frame_groups(pre, post, t);
    lemma_frame_waiting(pre, post, t);
}

/// Acquiring `GRAPH_DRIVER_LOCK` (rank 3) via [`ThreadLockState::try_enter_graph_driver`]
/// preserves `inv()`.
pub(crate) proof fn lemma_step_acquire_graph_driver(
    pre: GateSystem,
    t: nat,
    ts_post: ThreadLockState,
)
    requires
        pre.inv(),
        pre.graph_driver_holder is None,
        !pre.eager_acquiring.contains(t),
        !pre.thread(t).spec_holds_at_or_above(LockRank::GraphDriver),
        ts_post.inv(),
        ts_post.graph_driver_depth == 1,
        ts_post.device_window_depth == pre.thread(t).device_window_depth,
        ts_post.capture_depth == pre.thread(t).capture_depth,
        ts_post.plan_depth == pre.thread(t).plan_depth,
        ts_post.graph_launch_depth == 0,
        ts_post.group_graph_depth == 0,
        ts_post.group_eager_depth == 0,
        ts_post.driver_op_depth == 0,
    ensures
        (GateSystem {
            graph_driver_holder: Some(t),
            threads: pre.threads.insert(t, ts_post),
            waiting: pre.waiting.remove(t),
            ..pre
        }).inv(),
{
    let post = GateSystem {
        graph_driver_holder: Some(t),
        threads: pre.threads.insert(t, ts_post),
        waiting: pre.waiting.remove(t),
        ..pre
    };
    lemma_frame_thread_basics(pre, post, t);
    lemma_frame_groups(pre, post, t);
    lemma_frame_waiting(pre, post, t);
}

/// Releasing `GRAPH_DRIVER_LOCK` (rank 3) via [`ThreadLockState::exit_graph_driver`] preserves
/// `inv()`.
pub(crate) proof fn lemma_step_release_graph_driver(
    pre: GateSystem,
    t: nat,
    ts_post: ThreadLockState,
)
    requires
        pre.inv(),
        !pre.waiting.contains_key(t),
        !pre.eager_acquiring.contains(t),
        pre.graph_driver_holder == Some(t),
        ts_post.inv(),
        ts_post.graph_driver_depth == 0,
        ts_post.device_window_depth == pre.thread(t).device_window_depth,
        ts_post.capture_depth == pre.thread(t).capture_depth,
        ts_post.plan_depth == pre.thread(t).plan_depth,
        ts_post.graph_launch_depth == pre.thread(t).graph_launch_depth,
        ts_post.group_graph_depth == pre.thread(t).group_graph_depth,
        ts_post.group_eager_depth == pre.thread(t).group_eager_depth,
        ts_post.driver_op_depth == pre.thread(t).driver_op_depth,
    ensures
        (GateSystem {
            graph_driver_holder: None,
            threads: pre.threads.insert(t, ts_post),
            ..pre
        }).inv(),
{
    let post = GateSystem {
        graph_driver_holder: None,
        threads: pre.threads.insert(t, ts_post),
        ..pre
    };
    lemma_frame_thread_basics(pre, post, t);
    lemma_frame_groups(pre, post, t);
    lemma_frame_waiting(pre, post, t);
}

/// Entering Tier 2 Side B (`DriverOp`) via [`ThreadLockState::try_enter_driver_op`] +
/// [`BipartiteGate::finish_enter_b`] (when `outer`) preserves `inv()`.
pub(crate) proof fn lemma_step_enter_driver_op(
    pre: GateSystem,
    t: nat,
    outer: bool,
    ts_post: ThreadLockState,
    tier2_post: BipartiteGate,
)
    requires
        pre.inv(),
        !pre.eager_acquiring.contains(t),
        pre.thread(t).graph_launch_depth == 0,
        pre.thread(t).group_graph_depth == 0,
        pre.thread(t).group_eager_depth == 0,
        outer <==> pre.thread(t).driver_op_depth == 0,
        ts_post.inv(),
        ts_post.driver_op_depth == pre.thread(t).driver_op_depth + 1,
        ts_post.device_window_depth == pre.thread(t).device_window_depth,
        ts_post.capture_depth == pre.thread(t).capture_depth,
        ts_post.plan_depth == pre.thread(t).plan_depth,
        ts_post.graph_driver_depth == pre.thread(t).graph_driver_depth,
        ts_post.graph_launch_depth == 0,
        ts_post.group_graph_depth == 0,
        ts_post.group_eager_depth == 0,
        tier2_post.inv(),
        outer ==> (pre.tier2.active_a == 0 && tier2_post.active_b == pre.tier2.active_b + 1
            && tier2_post.active_a == 0),
        !outer ==> tier2_post == pre.tier2,
    ensures
        (GateSystem {
            tier2: tier2_post,
            threads: pre.threads.insert(t, ts_post),
            waiting: pre.waiting.remove(t),
            tier2_b_holders: pre.tier2_b_holders.insert(t),
            ..pre
        }).inv(),
{
    let post = GateSystem {
        tier2: tier2_post,
        threads: pre.threads.insert(t, ts_post),
        waiting: pre.waiting.remove(t),
        tier2_b_holders: pre.tier2_b_holders.insert(t),
        ..pre
    };
    if outer {
        assert(!pre.tier2_b_holders.contains(t));
    } else {
        assert(pre.tier2_b_holders.contains(t));
        assert(pre.tier2_b_holders.insert(t) =~= pre.tier2_b_holders);
    }
    lemma_frame_thread_basics(pre, post, t);
    lemma_frame_groups(pre, post, t);
    lemma_frame_waiting(pre, post, t);
}

/// Exiting Tier 2 Side B (`DriverOp`) via [`ThreadLockState::exit_driver_op`] +
/// [`BipartiteGate::exit_b`] (when `release`) preserves `inv()`.
pub(crate) proof fn lemma_step_exit_driver_op(
    pre: GateSystem,
    t: nat,
    release: bool,
    ts_post: ThreadLockState,
    tier2_post: BipartiteGate,
)
    requires
        pre.inv(),
        !pre.waiting.contains_key(t),
        !pre.eager_acquiring.contains(t),
        pre.thread(t).driver_op_depth > 0,
        release <==> ts_post.driver_op_depth == 0,
        ts_post.inv(),
        ts_post.driver_op_depth + 1 == pre.thread(t).driver_op_depth,
        ts_post.device_window_depth == pre.thread(t).device_window_depth,
        ts_post.capture_depth == pre.thread(t).capture_depth,
        ts_post.plan_depth == pre.thread(t).plan_depth,
        ts_post.graph_driver_depth == pre.thread(t).graph_driver_depth,
        ts_post.graph_launch_depth == pre.thread(t).graph_launch_depth,
        ts_post.group_graph_depth == pre.thread(t).group_graph_depth,
        ts_post.group_eager_depth == pre.thread(t).group_eager_depth,
        tier2_post.inv(),
        release ==> (tier2_post.active_b + 1 == pre.tier2.active_b
            && tier2_post.active_a == pre.tier2.active_a),
        !release ==> tier2_post == pre.tier2,
    ensures
        (GateSystem {
            tier2: tier2_post,
            threads: pre.threads.insert(t, ts_post),
            tier2_b_holders: if release {
                pre.tier2_b_holders.remove(t)
            } else {
                pre.tier2_b_holders
            },
            ..pre
        }).inv(),
{
    let post = GateSystem {
        tier2: tier2_post,
        threads: pre.threads.insert(t, ts_post),
        tier2_b_holders: if release {
            pre.tier2_b_holders.remove(t)
        } else {
            pre.tier2_b_holders
        },
        ..pre
    };
    assert(pre.tier2_b_holders.contains(t));
    lemma_frame_thread_basics(pre, post, t);
    lemma_frame_groups(pre, post, t);
    lemma_frame_waiting(pre, post, t);
}

/// Entering solo Tier 2 Side A (`GraphExec::launch`) via [`ThreadLockState::try_enter_graph_launch`]
/// + [`BipartiteGate::finish_enter_a`] preserves `inv()`.
pub(crate) proof fn lemma_step_enter_graph_launch(
    pre: GateSystem,
    t: nat,
    ts_post: ThreadLockState,
    tier2_post: BipartiteGate,
)
    requires
        pre.inv(),
        !pre.eager_acquiring.contains(t),
        !pre.thread(t).spec_holds_at_or_above(LockRank::DriverGate),
        ts_post.inv(),
        ts_post.graph_launch_depth == 1,
        ts_post.device_window_depth == pre.thread(t).device_window_depth,
        ts_post.capture_depth == pre.thread(t).capture_depth,
        ts_post.plan_depth == pre.thread(t).plan_depth,
        ts_post.graph_driver_depth == pre.thread(t).graph_driver_depth,
        ts_post.group_graph_depth == 0,
        ts_post.group_eager_depth == 0,
        ts_post.driver_op_depth == 0,
        tier2_post.inv(),
        pre.tier2.active_b == 0,
        tier2_post.active_a == pre.tier2.active_a + 1,
        tier2_post.active_b == 0,
    ensures
        (GateSystem {
            tier2: tier2_post,
            threads: pre.threads.insert(t, ts_post),
            waiting: pre.waiting.remove(t),
            tier2_a_solo_holders: pre.tier2_a_solo_holders.insert(t),
            ..pre
        }).inv(),
{
    let post = GateSystem {
        tier2: tier2_post,
        threads: pre.threads.insert(t, ts_post),
        waiting: pre.waiting.remove(t),
        tier2_a_solo_holders: pre.tier2_a_solo_holders.insert(t),
        ..pre
    };
    assert(!pre.tier2_a_solo_holders.contains(t));
    lemma_frame_thread_basics(pre, post, t);
    lemma_frame_groups(pre, post, t);
    lemma_frame_waiting(pre, post, t);
}

/// Exiting solo Tier 2 Side A (`GraphExec::launch`) via [`ThreadLockState::exit_graph_launch`] +
/// [`BipartiteGate::exit_a`] preserves `inv()`.
pub(crate) proof fn lemma_step_exit_graph_launch(
    pre: GateSystem,
    t: nat,
    ts_post: ThreadLockState,
    tier2_post: BipartiteGate,
)
    requires
        pre.inv(),
        !pre.waiting.contains_key(t),
        !pre.eager_acquiring.contains(t),
        pre.thread(t).graph_launch_depth == 1,
        ts_post.inv(),
        ts_post.graph_launch_depth == 0,
        ts_post.device_window_depth == pre.thread(t).device_window_depth,
        ts_post.capture_depth == pre.thread(t).capture_depth,
        ts_post.plan_depth == pre.thread(t).plan_depth,
        ts_post.graph_driver_depth == pre.thread(t).graph_driver_depth,
        ts_post.group_graph_depth == pre.thread(t).group_graph_depth,
        ts_post.group_eager_depth == pre.thread(t).group_eager_depth,
        ts_post.driver_op_depth == pre.thread(t).driver_op_depth,
        tier2_post.inv(),
        tier2_post.active_a + 1 == pre.tier2.active_a,
        tier2_post.active_b == pre.tier2.active_b,
    ensures
        (GateSystem {
            tier2: tier2_post,
            threads: pre.threads.insert(t, ts_post),
            tier2_a_solo_holders: pre.tier2_a_solo_holders.remove(t),
            ..pre
        }).inv(),
{
    let post = GateSystem {
        tier2: tier2_post,
        threads: pre.threads.insert(t, ts_post),
        tier2_a_solo_holders: pre.tier2_a_solo_holders.remove(t),
        ..pre
    };
    assert(pre.tier2_a_solo_holders.contains(t));
    lemma_frame_thread_basics(pre, post, t);
    lemma_frame_groups(pre, post, t);
    lemma_frame_waiting(pre, post, t);
}

/// Acquiring a `GroupHold(GraphSubmit)` (Tier 2 Side A) preserves `inv()`.
pub(crate) proof fn lemma_step_acquire_group_graph(
    pre: GateSystem,
    t: nat,
    group_id: nat,
    tier2_post: BipartiteGate,
)
    requires
        pre.inv(),
        !pre.graph_groups.contains_key(group_id),
        !pre.thread(t).spec_holds_at_or_above(LockRank::DriverGate),
        tier2_post.inv(),
        pre.tier2.active_b == 0,
        tier2_post.active_a == pre.tier2.active_a + 1,
        tier2_post.active_b == 0,
    ensures
        (GateSystem {
            tier2: tier2_post,
            waiting: pre.waiting.remove(t),
            graph_groups: pre.graph_groups.insert(group_id, Set::empty()),
            ..pre
        }).inv(),
{
    let post = GateSystem {
        tier2: tier2_post,
        waiting: pre.waiting.remove(t),
        graph_groups: pre.graph_groups.insert(group_id, Set::empty()),
        ..pre
    };
    assert(!pre.graph_groups.dom().contains(group_id));
    assert(post.graph_groups.dom() =~= pre.graph_groups.dom().insert(group_id));
    lemma_frame_waiting(pre, post, t);
    assert forall|g: nat, t2: nat|
        post.graph_groups.contains_key(g) && #[trigger] post.graph_groups[g].contains(t2)
        implies thread_of(post.threads, t2).group_graph_depth > 0 by {
        assert(g != group_id);
        assert(pre.graph_groups[g].contains(t2));
    }
    assert forall|t2: nat| #[trigger] thread_of(post.threads, t2).group_graph_depth > 0
        implies exists|g: nat|
            post.graph_groups.contains_key(g) && post.graph_groups[g].contains(t2) by {
        let g = choose|g: nat|
            pre.graph_groups.contains_key(g) && pre.graph_groups[g].contains(t2);
        assert(g != group_id);
        assert(post.graph_groups.contains_key(g) && post.graph_groups[g].contains(t2));
    }
}

/// Phase 1 of acquiring `GroupHold(Eager)`: acquiring Tier 1 Side B (`CAPTURE_PLAN_GATE`).
pub(crate) proof fn lemma_step_acquire_group_eager_tier1(
    pre: GateSystem,
    t: nat,
    tier1_post: BipartiteGate,
)
    requires
        pre.inv(),
        !pre.eager_acquiring.contains(t),
        !pre.thread(t).spec_holds_at_or_above(LockRank::CapturePlan),
        tier1_post.inv(),
        pre.tier1.active_a == 0,
        tier1_post.active_b == pre.tier1.active_b + 1,
        tier1_post.active_a == 0,
    ensures
        (GateSystem {
            tier1: tier1_post,
            waiting: pre.waiting.remove(t),
            eager_acquiring: pre.eager_acquiring.insert(t),
            ..pre
        }).inv(),
{
    let post = GateSystem {
        tier1: tier1_post,
        waiting: pre.waiting.remove(t),
        eager_acquiring: pre.eager_acquiring.insert(t),
        ..pre
    };
    assert forall|t2: nat| #[trigger] post.waiting.contains_key(t2)
        implies !holds_at_or_above_of(
            post.threads,
            post.eager_acquiring,
            t2,
            wait_target_rank(post.waiting[t2]),
        ) by {
        assert(t2 != t);
        assert(pre.waiting.contains_key(t2));
    }
}

/// Phase 2 of acquiring `GroupHold(Eager)`: acquiring Tier 2 Side A (`GATE`) and minting the
/// `GroupHold(Eager)` token.
pub(crate) proof fn lemma_step_acquire_group_eager_tier2(
    pre: GateSystem,
    t: nat,
    group_id: nat,
    tier2_post: BipartiteGate,
)
    requires
        pre.inv(),
        pre.eager_acquiring.contains(t),
        !pre.eager_groups.contains_key(group_id),
        tier2_post.inv(),
        pre.tier2.active_b == 0,
        tier2_post.active_a == pre.tier2.active_a + 1,
        tier2_post.active_b == 0,
    ensures
        (GateSystem {
            tier2: tier2_post,
            waiting: pre.waiting.remove(t),
            eager_acquiring: pre.eager_acquiring.remove(t),
            eager_groups: pre.eager_groups.insert(group_id, Set::empty()),
            ..pre
        }).inv(),
{
    let post = GateSystem {
        tier2: tier2_post,
        waiting: pre.waiting.remove(t),
        eager_acquiring: pre.eager_acquiring.remove(t),
        eager_groups: pre.eager_groups.insert(group_id, Set::empty()),
        ..pre
    };
    assert(pre.eager_acquiring.remove(t).len() + 1 == pre.eager_acquiring.len());
    assert(!pre.eager_groups.dom().contains(group_id));
    assert(post.eager_groups.dom() =~= pre.eager_groups.dom().insert(group_id));
    assert forall|t2: nat| #[trigger] post.waiting.contains_key(t2)
        implies !holds_at_or_above_of(
            post.threads,
            post.eager_acquiring,
            t2,
            wait_target_rank(post.waiting[t2]),
        ) by {
        assert(t2 != t);
        assert(pre.waiting.contains_key(t2));
    }
    assert forall|g: nat, t2: nat|
        post.eager_groups.contains_key(g) && #[trigger] post.eager_groups[g].contains(t2)
        implies thread_of(post.threads, t2).group_eager_depth > 0 by {
        assert(g != group_id);
        assert(pre.eager_groups[g].contains(t2));
    }
    assert forall|t2: nat| #[trigger] thread_of(post.threads, t2).group_eager_depth > 0
        implies exists|g: nat|
            post.eager_groups.contains_key(g) && post.eager_groups[g].contains(t2) by {
        let g = choose|g: nat|
            pre.eager_groups.contains_key(g) && pre.eager_groups[g].contains(t2);
        assert(g != group_id);
        assert(post.eager_groups.contains_key(g) && post.eager_groups[g].contains(t2));
    }
}

/// Participating thread joining an active `GroupHold(GraphSubmit)` via
/// [`ThreadLockState::try_join_group`] preserves `inv()`.
pub(crate) proof fn lemma_step_join_group_graph(
    pre: GateSystem,
    t: nat,
    group_id: nat,
    ts_post: ThreadLockState,
)
    requires
        pre.inv(),
        !pre.waiting.contains_key(t),
        !pre.eager_acquiring.contains(t),
        pre.graph_groups.contains_key(group_id),
        pre.thread(t).driver_op_depth == 0,
        pre.thread(t).group_eager_depth == 0,
        pre.thread(t).graph_launch_depth == 0,
        ts_post.inv(),
        ts_post.group_graph_depth == pre.thread(t).group_graph_depth + 1,
        ts_post.device_window_depth == pre.thread(t).device_window_depth,
        ts_post.capture_depth == pre.thread(t).capture_depth,
        ts_post.plan_depth == pre.thread(t).plan_depth,
        ts_post.graph_driver_depth == pre.thread(t).graph_driver_depth,
        ts_post.graph_launch_depth == 0,
        ts_post.group_eager_depth == 0,
        ts_post.driver_op_depth == 0,
    ensures
        (GateSystem {
            threads: pre.threads.insert(t, ts_post),
            graph_groups: pre.graph_groups.insert(group_id, pre.graph_groups[group_id].insert(t)),
            ..pre
        }).inv(),
{
    let post = GateSystem {
        threads: pre.threads.insert(t, ts_post),
        graph_groups: pre.graph_groups.insert(group_id, pre.graph_groups[group_id].insert(t)),
        ..pre
    };
    assert(post.graph_groups.dom() =~= pre.graph_groups.dom());
    lemma_frame_thread_basics(pre, post, t);
    lemma_frame_waiting(pre, post, t);
    assert forall|g: nat, t2: nat|
        post.graph_groups.contains_key(g) && #[trigger] post.graph_groups[g].contains(t2)
        implies thread_of(post.threads, t2).group_graph_depth > 0 by {
        if g == group_id && t2 == t {
        } else {
            assert(pre.graph_groups[g].contains(t2));
        }
    }
    assert forall|g: nat, t2: nat|
        post.eager_groups.contains_key(g) && #[trigger] post.eager_groups[g].contains(t2)
        implies thread_of(post.threads, t2).group_eager_depth > 0 by {
        assert(pre.eager_groups[g].contains(t2));
    }
    assert forall|t2: nat| #[trigger] thread_of(post.threads, t2).group_graph_depth > 0
        implies exists|g: nat|
            post.graph_groups.contains_key(g) && post.graph_groups[g].contains(t2) by {
        if t2 == t {
            assert(post.graph_groups.contains_key(group_id)
                && post.graph_groups[group_id].contains(t));
        } else {
            assert(thread_of(pre.threads, t2) == thread_of(post.threads, t2));
            let g = choose|g: nat|
                pre.graph_groups.contains_key(g) && pre.graph_groups[g].contains(t2);
            assert(post.graph_groups.contains_key(g) && post.graph_groups[g].contains(t2));
        }
    }
    assert forall|t2: nat| #[trigger] thread_of(post.threads, t2).group_eager_depth > 0
        implies exists|g: nat|
            post.eager_groups.contains_key(g) && post.eager_groups[g].contains(t2) by {
        assert(t2 != t);
        assert(thread_of(pre.threads, t2) == thread_of(post.threads, t2));
        let g = choose|g: nat|
            pre.eager_groups.contains_key(g) && pre.eager_groups[g].contains(t2);
        assert(post.eager_groups.contains_key(g) && post.eager_groups[g].contains(t2));
    }
}

/// Participating thread leaving `GroupHold(GraphSubmit)` via [`ThreadLockState::leave_group`]
/// preserves `inv()`.
pub(crate) proof fn lemma_step_leave_group_graph(
    pre: GateSystem,
    t: nat,
    group_id: nat,
    ts_post: ThreadLockState,
)
    requires
        pre.inv(),
        !pre.waiting.contains_key(t),
        !pre.eager_acquiring.contains(t),
        pre.graph_groups.contains_key(group_id),
        pre.graph_groups[group_id].contains(t),
        ts_post.inv(),
        ts_post.group_graph_depth + 1 == pre.thread(t).group_graph_depth,
        ts_post.device_window_depth == pre.thread(t).device_window_depth,
        ts_post.capture_depth == pre.thread(t).capture_depth,
        ts_post.plan_depth == pre.thread(t).plan_depth,
        ts_post.graph_driver_depth == pre.thread(t).graph_driver_depth,
        ts_post.graph_launch_depth == pre.thread(t).graph_launch_depth,
        ts_post.group_eager_depth == pre.thread(t).group_eager_depth,
        ts_post.driver_op_depth == pre.thread(t).driver_op_depth,
        ts_post.group_graph_depth > 0 ==> exists|g2: nat|
            g2 != group_id && pre.graph_groups.contains_key(g2) && pre.graph_groups[g2].contains(t),
        ts_post.group_graph_depth == 0 ==> forall|g2: nat|
            g2 != group_id && pre.graph_groups.contains_key(g2) ==> !pre.graph_groups[g2].contains(t),
    ensures
        (GateSystem {
            threads: pre.threads.insert(t, ts_post),
            graph_groups: pre.graph_groups.insert(group_id, pre.graph_groups[group_id].remove(t)),
            ..pre
        }).inv(),
{
    let post = GateSystem {
        threads: pre.threads.insert(t, ts_post),
        graph_groups: pre.graph_groups.insert(group_id, pre.graph_groups[group_id].remove(t)),
        ..pre
    };
    assert(post.graph_groups.dom() =~= pre.graph_groups.dom());
    lemma_frame_thread_basics(pre, post, t);
    lemma_frame_waiting(pre, post, t);
    assert forall|g: nat, t2: nat|
        post.graph_groups.contains_key(g) && #[trigger] post.graph_groups[g].contains(t2)
        implies thread_of(post.threads, t2).group_graph_depth > 0 by {
        assert(pre.graph_groups[g].contains(t2));
        if t2 == t {
            assert(g != group_id);
            assert(ts_post.group_graph_depth > 0);
        }
    }
    assert forall|g: nat, t2: nat|
        post.eager_groups.contains_key(g) && #[trigger] post.eager_groups[g].contains(t2)
        implies thread_of(post.threads, t2).group_eager_depth > 0 by {
        assert(pre.eager_groups[g].contains(t2));
    }
    assert forall|t2: nat| #[trigger] thread_of(post.threads, t2).group_graph_depth > 0
        implies exists|g: nat|
            post.graph_groups.contains_key(g) && post.graph_groups[g].contains(t2) by {
        if t2 == t {
            let g2 = choose|g2: nat|
                g2 != group_id && pre.graph_groups.contains_key(g2)
                    && pre.graph_groups[g2].contains(t);
            assert(post.graph_groups.contains_key(g2) && post.graph_groups[g2].contains(t));
        } else {
            assert(thread_of(pre.threads, t2) == thread_of(post.threads, t2));
            let g = choose|g: nat|
                pre.graph_groups.contains_key(g) && pre.graph_groups[g].contains(t2);
            assert(post.graph_groups.contains_key(g) && post.graph_groups[g].contains(t2));
        }
    }
    assert forall|t2: nat| #[trigger] thread_of(post.threads, t2).group_eager_depth > 0
        implies exists|g: nat|
            post.eager_groups.contains_key(g) && post.eager_groups[g].contains(t2) by {
        assert(thread_of(pre.threads, t2).group_eager_depth
            == thread_of(post.threads, t2).group_eager_depth);
        let g = choose|g: nat|
            pre.eager_groups.contains_key(g) && pre.eager_groups[g].contains(t2);
        assert(post.eager_groups.contains_key(g) && post.eager_groups[g].contains(t2));
    }
}

/// Participating thread joining an active `GroupHold(Eager)` via
/// [`ThreadLockState::try_join_group`] preserves `inv()`.
pub(crate) proof fn lemma_step_join_group_eager(
    pre: GateSystem,
    t: nat,
    group_id: nat,
    ts_post: ThreadLockState,
)
    requires
        pre.inv(),
        !pre.waiting.contains_key(t),
        !pre.eager_acquiring.contains(t),
        pre.eager_groups.contains_key(group_id),
        pre.thread(t).capture_depth == 0,
        pre.thread(t).plan_depth == 0,
        pre.thread(t).graph_driver_depth == 0,
        pre.thread(t).graph_launch_depth == 0,
        pre.thread(t).group_graph_depth == 0,
        pre.thread(t).driver_op_depth == 0,
        ts_post.inv(),
        ts_post.group_eager_depth == pre.thread(t).group_eager_depth + 1,
        ts_post.device_window_depth == pre.thread(t).device_window_depth,
        ts_post.capture_depth == 0,
        ts_post.plan_depth == 0,
        ts_post.graph_driver_depth == 0,
        ts_post.graph_launch_depth == 0,
        ts_post.group_graph_depth == 0,
        ts_post.driver_op_depth == 0,
    ensures
        (GateSystem {
            threads: pre.threads.insert(t, ts_post),
            eager_groups: pre.eager_groups.insert(group_id, pre.eager_groups[group_id].insert(t)),
            ..pre
        }).inv(),
{
    let post = GateSystem {
        threads: pre.threads.insert(t, ts_post),
        eager_groups: pre.eager_groups.insert(group_id, pre.eager_groups[group_id].insert(t)),
        ..pre
    };
    assert(post.eager_groups.dom() =~= pre.eager_groups.dom());
    lemma_frame_thread_basics(pre, post, t);
    lemma_frame_waiting(pre, post, t);
    assert forall|g: nat, t2: nat|
        post.eager_groups.contains_key(g) && #[trigger] post.eager_groups[g].contains(t2)
        implies thread_of(post.threads, t2).group_eager_depth > 0 by {
        if g == group_id && t2 == t {
        } else {
            assert(pre.eager_groups[g].contains(t2));
        }
    }
    assert forall|g: nat, t2: nat|
        post.graph_groups.contains_key(g) && #[trigger] post.graph_groups[g].contains(t2)
        implies thread_of(post.threads, t2).group_graph_depth > 0 by {
        assert(pre.graph_groups[g].contains(t2));
    }
    assert forall|t2: nat| #[trigger] thread_of(post.threads, t2).group_eager_depth > 0
        implies exists|g: nat|
            post.eager_groups.contains_key(g) && post.eager_groups[g].contains(t2) by {
        if t2 == t {
            assert(post.eager_groups.contains_key(group_id)
                && post.eager_groups[group_id].contains(t));
        } else {
            assert(thread_of(pre.threads, t2) == thread_of(post.threads, t2));
            let g = choose|g: nat|
                pre.eager_groups.contains_key(g) && pre.eager_groups[g].contains(t2);
            assert(post.eager_groups.contains_key(g) && post.eager_groups[g].contains(t2));
        }
    }
    assert forall|t2: nat| #[trigger] thread_of(post.threads, t2).group_graph_depth > 0
        implies exists|g: nat|
            post.graph_groups.contains_key(g) && post.graph_groups[g].contains(t2) by {
        assert(t2 != t);
        assert(thread_of(pre.threads, t2) == thread_of(post.threads, t2));
        let g = choose|g: nat|
            pre.graph_groups.contains_key(g) && pre.graph_groups[g].contains(t2);
        assert(post.graph_groups.contains_key(g) && post.graph_groups[g].contains(t2));
    }
}

/// Participating thread leaving `GroupHold(Eager)` via [`ThreadLockState::leave_group`] preserves
/// `inv()`.
pub(crate) proof fn lemma_step_leave_group_eager(
    pre: GateSystem,
    t: nat,
    group_id: nat,
    ts_post: ThreadLockState,
)
    requires
        pre.inv(),
        !pre.waiting.contains_key(t),
        !pre.eager_acquiring.contains(t),
        pre.eager_groups.contains_key(group_id),
        pre.eager_groups[group_id].contains(t),
        ts_post.inv(),
        ts_post.group_eager_depth + 1 == pre.thread(t).group_eager_depth,
        ts_post.device_window_depth == pre.thread(t).device_window_depth,
        ts_post.capture_depth == pre.thread(t).capture_depth,
        ts_post.plan_depth == pre.thread(t).plan_depth,
        ts_post.graph_driver_depth == pre.thread(t).graph_driver_depth,
        ts_post.graph_launch_depth == pre.thread(t).graph_launch_depth,
        ts_post.group_graph_depth == pre.thread(t).group_graph_depth,
        ts_post.driver_op_depth == pre.thread(t).driver_op_depth,
        ts_post.group_eager_depth > 0 ==> exists|g2: nat|
            g2 != group_id && pre.eager_groups.contains_key(g2) && pre.eager_groups[g2].contains(t),
        ts_post.group_eager_depth == 0 ==> forall|g2: nat|
            g2 != group_id && pre.eager_groups.contains_key(g2) ==> !pre.eager_groups[g2].contains(t),
    ensures
        (GateSystem {
            threads: pre.threads.insert(t, ts_post),
            eager_groups: pre.eager_groups.insert(group_id, pre.eager_groups[group_id].remove(t)),
            ..pre
        }).inv(),
{
    let post = GateSystem {
        threads: pre.threads.insert(t, ts_post),
        eager_groups: pre.eager_groups.insert(group_id, pre.eager_groups[group_id].remove(t)),
        ..pre
    };
    assert(post.eager_groups.dom() =~= pre.eager_groups.dom());
    lemma_frame_thread_basics(pre, post, t);
    lemma_frame_waiting(pre, post, t);
    assert forall|g: nat, t2: nat|
        post.eager_groups.contains_key(g) && #[trigger] post.eager_groups[g].contains(t2)
        implies thread_of(post.threads, t2).group_eager_depth > 0 by {
        assert(pre.eager_groups[g].contains(t2));
        if t2 == t {
            assert(g != group_id);
            assert(ts_post.group_eager_depth > 0);
        }
    }
    assert forall|g: nat, t2: nat|
        post.graph_groups.contains_key(g) && #[trigger] post.graph_groups[g].contains(t2)
        implies thread_of(post.threads, t2).group_graph_depth > 0 by {
        assert(pre.graph_groups[g].contains(t2));
    }
    assert forall|t2: nat| #[trigger] thread_of(post.threads, t2).group_eager_depth > 0
        implies exists|g: nat|
            post.eager_groups.contains_key(g) && post.eager_groups[g].contains(t2) by {
        if t2 == t {
            let g2 = choose|g2: nat|
                g2 != group_id && pre.eager_groups.contains_key(g2)
                    && pre.eager_groups[g2].contains(t);
            assert(post.eager_groups.contains_key(g2) && post.eager_groups[g2].contains(t));
        } else {
            assert(thread_of(pre.threads, t2) == thread_of(post.threads, t2));
            let g = choose|g: nat|
                pre.eager_groups.contains_key(g) && pre.eager_groups[g].contains(t2);
            assert(post.eager_groups.contains_key(g) && post.eager_groups[g].contains(t2));
        }
    }
    assert forall|t2: nat| #[trigger] thread_of(post.threads, t2).group_graph_depth > 0
        implies exists|g: nat|
            post.graph_groups.contains_key(g) && post.graph_groups[g].contains(t2) by {
        assert(thread_of(pre.threads, t2).group_graph_depth
            == thread_of(post.threads, t2).group_graph_depth);
        let g = choose|g: nat|
            pre.graph_groups.contains_key(g) && pre.graph_groups[g].contains(t2);
        assert(post.graph_groups.contains_key(g) && post.graph_groups[g].contains(t2));
    }
}

/// Releasing a `GroupHold(GraphSubmit)` once every participating thread has left (performed by
/// whichever thread drops the final permit, not necessarily the acquirer) preserves `inv()`.
pub(crate) proof fn lemma_step_release_group_graph(
    pre: GateSystem,
    group_id: nat,
    tier2_post: BipartiteGate,
)
    requires
        pre.inv(),
        pre.graph_groups.contains_key(group_id),
        pre.graph_groups[group_id] =~= Set::empty(),
        tier2_post.inv(),
        tier2_post.active_a + 1 == pre.tier2.active_a,
        tier2_post.active_b == pre.tier2.active_b,
    ensures
        (GateSystem {
            tier2: tier2_post,
            graph_groups: pre.graph_groups.remove(group_id),
            ..pre
        }).inv(),
{
    let post = GateSystem {
        tier2: tier2_post,
        graph_groups: pre.graph_groups.remove(group_id),
        ..pre
    };
    assert(pre.graph_groups.dom().contains(group_id));
    assert(post.graph_groups.dom() =~= pre.graph_groups.dom().remove(group_id));
    assert forall|g: nat, t2: nat|
        post.graph_groups.contains_key(g) && #[trigger] post.graph_groups[g].contains(t2)
        implies thread_of(post.threads, t2).group_graph_depth > 0 by {
        assert(pre.graph_groups[g].contains(t2));
    }
    assert forall|t2: nat| #[trigger] thread_of(post.threads, t2).group_graph_depth > 0
        implies exists|g: nat|
            post.graph_groups.contains_key(g) && post.graph_groups[g].contains(t2) by {
        let g = choose|g: nat|
            pre.graph_groups.contains_key(g) && pre.graph_groups[g].contains(t2);
        assert(g != group_id);
        assert(post.graph_groups.contains_key(g) && post.graph_groups[g].contains(t2));
    }
}

/// Releasing a `GroupHold(Eager)` once every participating thread has left (releasing Tier 2
/// Side A then Tier 1 Side B, performed by whichever thread drops the final permit) preserves
/// `inv()`.
pub(crate) proof fn lemma_step_release_group_eager(
    pre: GateSystem,
    group_id: nat,
    tier1_post: BipartiteGate,
    tier2_post: BipartiteGate,
)
    requires
        pre.inv(),
        pre.eager_groups.contains_key(group_id),
        pre.eager_groups[group_id] =~= Set::empty(),
        tier1_post.inv(),
        tier1_post.active_b + 1 == pre.tier1.active_b,
        tier1_post.active_a == pre.tier1.active_a,
        tier2_post.inv(),
        tier2_post.active_a + 1 == pre.tier2.active_a,
        tier2_post.active_b == pre.tier2.active_b,
    ensures
        (GateSystem {
            tier1: tier1_post,
            tier2: tier2_post,
            eager_groups: pre.eager_groups.remove(group_id),
            ..pre
        }).inv(),
{
    let post = GateSystem {
        tier1: tier1_post,
        tier2: tier2_post,
        eager_groups: pre.eager_groups.remove(group_id),
        ..pre
    };
    assert(pre.eager_groups.dom().contains(group_id));
    assert(post.eager_groups.dom() =~= pre.eager_groups.dom().remove(group_id));
    assert forall|g: nat, t2: nat|
        post.eager_groups.contains_key(g) && #[trigger] post.eager_groups[g].contains(t2)
        implies thread_of(post.threads, t2).group_eager_depth > 0 by {
        assert(pre.eager_groups[g].contains(t2));
    }
    assert forall|t2: nat| #[trigger] thread_of(post.threads, t2).group_eager_depth > 0
        implies exists|g: nat|
            post.eager_groups.contains_key(g) && post.eager_groups[g].contains(t2) by {
        let g = choose|g: nat|
            pre.eager_groups.contains_key(g) && pre.eager_groups[g].contains(t2);
        assert(g != group_id);
        assert(post.eager_groups.contains_key(g) && post.eager_groups[g].contains(t2));
    }
}

} // verus!

impl Default for BipartiteGate {
    fn default() -> Self {
        Self::new()
    }
}

impl Default for ThreadLockState {
    fn default() -> Self {
        Self::new()
    }
}

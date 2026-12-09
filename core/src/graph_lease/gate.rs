//! Two-tier bipartite mutual-exclusion and lock-ordering gate (`TwoTierGate`).
//!
//! Formally models and verifies the process-wide CUDA driver and stream-capture gates:
//! - Tier 1 (`capture_plan`): strict mutual exclusion and phase-alternating fairness between
//!   active CUDA stream captures (side A) and native planning / library-load entries (side B).
//! - Tier 2 (`driver`): strict mutual exclusion and phase-alternating fairness between
//!   multi-rank collective graph submission epochs (side A) and driver-syncing CUDA calls
//!   (side B).
//! - Per-thread re-entrancy and acyclic tier ordering (`ThreadLockState`): a thread never holds
//!   Capture and Plan simultaneously, never acquires Tier 1 while holding Tier 2 (`DriverOp`),
//!   and never enters collective submission while holding `DriverOp`.
//!
//! `backends/platform/src/driver_gate.rs` wraps these verified transitions in a thin OS shell
//! (`Mutex` + `Condvar` + `thread_local!`).

use vstd::prelude::*;

use crate::collections::{DenseMap, FifoQueue};
use crate::machine::Machine;

verus! {

/// Refusal reason returned when a thread violates re-entrancy, mutual exclusion, or tier order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GateError {
    /// Attempted to enter stream capture while holding a plan guard on the same thread.
    CaptureWhilePlan,
    /// Attempted to enter planning / library load while holding a capture guard on the same thread.
    PlanWhileCapture,
    /// Attempted to enter Tier 1 (`capture_plan`) while holding Tier 2 (`driver_op`).
    TierOrderInversion,
    /// Attempted to enter collective submission while holding a `driver_op` guard on the same thread.
    SubmitWhileDriverOp,
    /// Attempted to enter `driver_op` while holding a collective submission guard on the same thread.
    DriverOpWhileSubmit,
    /// Attempted to exit a guard with zero active depth on the current thread.
    Underflow,
    /// Active counter or re-entrancy depth would overflow `usize`.
    Overflow,
    /// Side A or side B cannot enter immediately because the opposite side is active or holds turn.
    Blocked,
}

/// Phase-alternating bipartite gate state (Tier 1 or Tier 2).
///
/// Side A (`active_a`) and side B (`active_b`) are strictly mutually exclusive:
/// `!(active_a > 0 && active_b > 0)`.
/// When active holders drain to zero and the opposite side has waiting callers, `prefer_a` flips
/// to prevent daisy-chaining starvation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BipartiteGate {
    /// Active holders on side A (Capture on Tier 1; CollectiveSubmit on Tier 2).
    pub active_a: usize,
    /// Active holders on side B (Plan on Tier 1; DriverOp on Tier 2).
    pub active_b: usize,
    /// Waiting callers on side A.
    pub waiters_a: usize,
    /// Waiting callers on side B.
    pub waiters_b: usize,
    /// Fairness turn bit used when both sides have waiters: `true` prefers side A.
    pub prefer_a: bool,
}

impl BipartiteGate {
    /// Inductive invariant: side A and side B never overlap.
    pub closed spec fn inv(&self) -> bool {
        !(self.active_a > 0 && self.active_b > 0)
    }

    /// Creates an idle gate preferring side A on initial contention.
    pub const fn new() -> (res: Self)
        ensures
            res.inv(),
            res.active_a == 0,
            res.active_b == 0,
            res.waiters_a == 0,
            res.waiters_b == 0,
            res.prefer_a == true,
    {
        Self {
            active_a: 0,
            active_b: 0,
            waiters_a: 0,
            waiters_b: 0,
            prefer_a: true,
        }
    }

    /// Spec version of [`Self::can_enter_a`].
    pub closed spec fn spec_can_enter_a(&self) -> bool {
        self.active_b == 0 && !(self.waiters_b > 0 && !self.prefer_a)
    }

    /// Spec version of [`Self::can_enter_b`].
    pub closed spec fn spec_can_enter_b(&self) -> bool {
        self.active_a == 0 && !(self.waiters_a > 0 && self.prefer_a)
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

    /// Registers a waiting side-A caller. When side B is currently active, sets `prefer_a = true`
    /// so newly arriving side-B callers wait behind this side-A caller instead of daisy-chaining.
    pub fn begin_wait_a(&mut self) -> (ok: bool)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self).active_a == old(self).active_a,
            final(self).active_b == old(self).active_b,
            final(self).waiters_b == old(self).waiters_b,
            ok ==> final(self).waiters_a == old(self).waiters_a + 1,
            ok && old(self).active_b > 0 ==> final(self).prefer_a == true,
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
    pub fn finish_enter_a(&mut self, waited: bool) -> (ok: bool)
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
        true
    }

    /// Releases one side-A holder and returns whether waiting threads should be notified.
    pub fn exit_a(&mut self) -> (notify: bool)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            old(self).active_a > 0 ==> final(self).active_a + 1 == old(self).active_a,
            old(self).active_a == 0 ==> *final(self) == *old(self),
            old(self).active_a == 1 && old(self).waiters_b > 0 ==> (
                final(self).prefer_a == false && notify == true
            ),
            old(self).active_a == 1 && old(self).waiters_b == 0 && old(self).waiters_a > 0 ==> (
                final(self).prefer_a == true && notify == true
            ),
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
        }
        false
    }

    /// Registers a waiting side-B caller.
    pub fn begin_wait_b(&mut self) -> (ok: bool)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self).active_a == old(self).active_a,
            final(self).active_b == old(self).active_b,
            final(self).waiters_a == old(self).waiters_a,
            ok ==> final(self).waiters_b == old(self).waiters_b + 1,
            !ok ==> *final(self) == *old(self),
    {
        if self.waiters_b == usize::MAX {
            return false;
        }
        self.waiters_b = self.waiters_b + 1;
        true
    }

    /// Completes entry onto side B once [`Self::can_enter_b`] holds.
    pub fn finish_enter_b(&mut self, waited: bool) -> (ok: bool)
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
        true
    }

    /// Releases one side-B holder and returns whether waiting threads should be notified.
    pub fn exit_b(&mut self) -> (notify: bool)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            old(self).active_b > 0 ==> final(self).active_b + 1 == old(self).active_b,
            old(self).active_b == 0 ==> *final(self) == *old(self),
            old(self).active_b == 1 && old(self).waiters_a > 0 ==> (
                final(self).prefer_a == true && notify == true
            ),
            old(self).active_b == 1 && old(self).waiters_a == 0 && old(self).waiters_b > 0 ==> (
                notify == true
            ),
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
            if self.waiters_b > 0 {
                return true;
            }
        }
        false
    }
}

/// Per-thread re-entrancy depths enforcing acyclic lock order:
/// `capture_plan (Tier 1) < driver (Tier 2)`, `Capture != Plan`, and
/// `CollectiveSubmit != DriverOp`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ThreadLockState {
    /// Active stream-capture re-entrancy depth on this thread.
    pub capture_depth: usize,
    /// Active planning / library-load re-entrancy depth on this thread.
    pub plan_depth: usize,
    /// Active driver-op re-entrancy depth on this thread.
    pub driver_op_depth: usize,
    /// Active collective-submission re-entrancy depth on this thread.
    pub collective_submit_depth: usize,
}

impl ThreadLockState {
    /// Inductive invariant: a thread never holds both sides of Tier 1 (`Capture` / `Plan`)
    /// or both sides of Tier 2 (`CollectiveSubmit` / `DriverOp`) simultaneously.
    pub closed spec fn inv(&self) -> bool {
        &&& !(self.capture_depth > 0 && self.plan_depth > 0)
        &&& !(self.collective_submit_depth > 0 && self.driver_op_depth > 0)
    }

    /// Creates a zero-depth thread lock state.
    pub const fn new() -> (res: Self)
        ensures
            res.inv(),
            res.capture_depth == 0,
            res.plan_depth == 0,
            res.driver_op_depth == 0,
            res.collective_submit_depth == 0,
    {
        Self {
            capture_depth: 0,
            plan_depth: 0,
            driver_op_depth: 0,
            collective_submit_depth: 0,
        }
    }

    /// Whether this thread currently holds an active stream-capture guard.
    pub const fn in_capture(&self) -> (res: bool)
        ensures
            res <==> self.capture_depth > 0,
    {
        self.capture_depth > 0
    }

    /// Validates and records entering stream capture on this thread.
    /// Returns `Ok(true)` when this is the outermost capture guard (`old_depth == 0`) that must
    /// acquire Tier 1 side A, or `Ok(false)` for a re-entrant entry.
    pub fn try_enter_capture(&mut self) -> (res: Result<bool, GateError>)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            match res {
                Ok(outer) => {
                    &&& old(self).plan_depth == 0
                    &&& old(self).driver_op_depth == 0
                    &&& old(self).collective_submit_depth == 0
                    &&& outer <==> old(self).capture_depth == 0
                    &&& final(self).capture_depth == old(self).capture_depth + 1
                    &&& final(self).plan_depth == 0
                    &&& final(self).driver_op_depth == 0
                    &&& final(self).collective_submit_depth == 0
                }
                Err(_) => *final(self) == *old(self),
            },
    {
        if self.plan_depth > 0 {
            return Err(GateError::CaptureWhilePlan);
        }
        if self.driver_op_depth > 0 {
            return Err(GateError::TierOrderInversion);
        }
        if self.collective_submit_depth > 0 {
            return Err(GateError::TierOrderInversion);
        }
        if self.capture_depth == usize::MAX {
            return Err(GateError::Overflow);
        }
        let outer = self.capture_depth == 0;
        self.capture_depth = self.capture_depth + 1;
        Ok(outer)
    }

    /// Exits one stream-capture guard on this thread. Returns `Ok(true)` when the outermost
    /// guard exits and must release Tier 1 side A.
    pub fn exit_capture(&mut self) -> (res: Result<bool, GateError>)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            match res {
                Ok(release) => {
                    &&& old(self).capture_depth > 0
                    &&& final(self).capture_depth + 1 == old(self).capture_depth
                    &&& release <==> final(self).capture_depth == 0
                    &&& final(self).plan_depth == old(self).plan_depth
                    &&& final(self).driver_op_depth == old(self).driver_op_depth
                    &&& final(self).collective_submit_depth == old(self).collective_submit_depth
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

    /// Validates and records entering planning / library load on this thread.
    /// Returns `Ok(true)` when this is the outermost plan guard that must acquire Tier 1 side B.
    pub fn try_enter_plan(&mut self) -> (res: Result<bool, GateError>)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            match res {
                Ok(outer) => {
                    &&& old(self).capture_depth == 0
                    &&& old(self).driver_op_depth == 0
                    &&& old(self).collective_submit_depth == 0
                    &&& outer <==> old(self).plan_depth == 0
                    &&& final(self).plan_depth == old(self).plan_depth + 1
                    &&& final(self).capture_depth == 0
                    &&& final(self).driver_op_depth == 0
                    &&& final(self).collective_submit_depth == 0
                }
                Err(_) => *final(self) == *old(self),
            },
    {
        if self.capture_depth > 0 {
            return Err(GateError::PlanWhileCapture);
        }
        if self.driver_op_depth > 0 {
            return Err(GateError::TierOrderInversion);
        }
        if self.collective_submit_depth > 0 {
            return Err(GateError::TierOrderInversion);
        }
        if self.plan_depth == usize::MAX {
            return Err(GateError::Overflow);
        }
        let outer = self.plan_depth == 0;
        self.plan_depth = self.plan_depth + 1;
        Ok(outer)
    }

    /// Exits one planning guard on this thread. Returns `Ok(true)` when the outermost guard exits.
    pub fn exit_plan(&mut self) -> (res: Result<bool, GateError>)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            match res {
                Ok(release) => {
                    &&& old(self).plan_depth > 0
                    &&& final(self).plan_depth + 1 == old(self).plan_depth
                    &&& release <==> final(self).plan_depth == 0
                    &&& final(self).capture_depth == old(self).capture_depth
                    &&& final(self).driver_op_depth == old(self).driver_op_depth
                    &&& final(self).collective_submit_depth == old(self).collective_submit_depth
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

    /// Records entering a driver-op guard (Tier 2 side B). Allowed inside Tier 1 (`Plan` or
    /// `Capture`), because `Tier 1 < Tier 2`, but refused when this thread already holds a
    /// `CollectiveSubmit` guard (Tier 2 side A), preventing same-thread condvar self-deadlock.
    pub fn try_enter_driver_op(&mut self) -> (res: Result<bool, GateError>)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            match res {
                Ok(outer) => {
                    &&& old(self).collective_submit_depth == 0
                    &&& outer <==> old(self).driver_op_depth == 0
                    &&& final(self).driver_op_depth == old(self).driver_op_depth + 1
                    &&& final(self).capture_depth == old(self).capture_depth
                    &&& final(self).plan_depth == old(self).plan_depth
                    &&& final(self).collective_submit_depth == 0
                }
                Err(err) => {
                    &&& *final(self) == *old(self)
                    &&& (old(self).collective_submit_depth > 0
                        ==> err == GateError::DriverOpWhileSubmit)
                }
            },
    {
        if self.collective_submit_depth > 0 {
            return Err(GateError::DriverOpWhileSubmit);
        }
        if self.driver_op_depth == usize::MAX {
            return Err(GateError::Overflow);
        }
        let outer = self.driver_op_depth == 0;
        self.driver_op_depth = self.driver_op_depth + 1;
        Ok(outer)
    }

    /// Exits one driver-op guard on this thread. Returns `Ok(true)` when the outermost guard exits.
    pub fn exit_driver_op(&mut self) -> (res: Result<bool, GateError>)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            match res {
                Ok(release) => {
                    &&& old(self).driver_op_depth > 0
                    &&& final(self).driver_op_depth + 1 == old(self).driver_op_depth
                    &&& release <==> final(self).driver_op_depth == 0
                    &&& final(self).capture_depth == old(self).capture_depth
                    &&& final(self).plan_depth == old(self).plan_depth
                    &&& final(self).collective_submit_depth == old(self).collective_submit_depth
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

    /// Validates and records entering collective submission (Tier 2 side A) on this thread.
    /// Returns `Ok(true)` when this is the outermost collective-submit guard that must acquire
    /// Tier 2 side A, or `Ok(false)` for a re-entrant entry. Refused when this thread already
    /// holds a `driver_op` guard (Tier 2 side B).
    pub fn try_enter_collective_submit(&mut self) -> (res: Result<bool, GateError>)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            match res {
                Ok(outer) => {
                    &&& old(self).driver_op_depth == 0
                    &&& outer <==> old(self).collective_submit_depth == 0
                    &&& final(self).collective_submit_depth
                        == old(self).collective_submit_depth + 1
                    &&& final(self).capture_depth == old(self).capture_depth
                    &&& final(self).plan_depth == old(self).plan_depth
                    &&& final(self).driver_op_depth == 0
                }
                Err(err) => {
                    &&& *final(self) == *old(self)
                    &&& (old(self).driver_op_depth > 0 ==> err == GateError::SubmitWhileDriverOp)
                }
            },
    {
        if self.driver_op_depth > 0 {
            return Err(GateError::SubmitWhileDriverOp);
        }
        if self.collective_submit_depth == usize::MAX {
            return Err(GateError::Overflow);
        }
        let outer = self.collective_submit_depth == 0;
        self.collective_submit_depth = self.collective_submit_depth + 1;
        Ok(outer)
    }

    /// Exits one collective-submission guard on this thread. Returns `Ok(true)` when the
    /// outermost guard exits and must release Tier 2 side A.
    pub fn exit_collective_submit(&mut self) -> (res: Result<bool, GateError>)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            match res {
                Ok(release) => {
                    &&& old(self).collective_submit_depth > 0
                    &&& final(self).collective_submit_depth + 1
                        == old(self).collective_submit_depth
                    &&& release <==> final(self).collective_submit_depth == 0
                    &&& final(self).capture_depth == old(self).capture_depth
                    &&& final(self).plan_depth == old(self).plan_depth
                    &&& final(self).driver_op_depth == old(self).driver_op_depth
                }
                Err(err) => err == GateError::Underflow
                    && old(self).collective_submit_depth == 0
                    && *final(self) == *old(self),
            },
    {
        if self.collective_submit_depth == 0 {
            return Err(GateError::Underflow);
        }
        self.collective_submit_depth = self.collective_submit_depth - 1;
        Ok(self.collective_submit_depth == 0)
    }

    /// Checks that collective submission (Tier 2 side A) is not entered while holding a
    /// `driver_op` guard on the same thread.
    pub const fn check_enter_collective_submit(&self) -> (res: Result<(), GateError>)
        ensures
            res.is_ok() <==> self.driver_op_depth == 0,
    {
        if self.driver_op_depth > 0 {
            return Err(GateError::SubmitWhileDriverOp);
        }
        Ok(())
    }
}

/// Inputs to the multi-thread [`TwoTierGate`] state machine.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GateInput {
    EnterCapture { thread: usize, waited: bool },
    WaitCapture,
    ExitCapture { thread: usize },
    EnterPlan { thread: usize, waited: bool },
    WaitPlan,
    ExitPlan { thread: usize },
    EnterCollectiveSubmit { thread: usize, waited: bool },
    WaitCollectiveSubmit,
    ExitCollectiveSubmit { thread: usize },
    EnterDriverOp { thread: usize, waited: bool },
    WaitDriverOp,
    ExitDriverOp { thread: usize },
}

/// Outputs emitted by [`TwoTierGate`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GateOutput {
    /// Entry succeeded (`reentrant == true` when an existing outer guard on the thread was reused).
    Entered { reentrant: bool },
    /// Caller registered as a waiter.
    Waiting,
    /// Exit completed (`notify == true` when sleeping opposite/same waiters should wake).
    Exited { notify: bool },
    /// Operation refused without mutating gate or thread state.
    Refused(GateError),
}

/// Combined two-tier gate machine uniting Tier 1 (`capture_plan`), Tier 2 (`driver`), and
/// per-thread lock-ordering depth state.
#[derive(Debug, PartialEq, Eq)]
pub struct TwoTierGate {
    /// Tier 1 gate: side A = stream capture, side B = native plan / library load.
    pub capture_plan: BipartiteGate,
    /// Tier 2 gate: side A = collective submission epoch, side B = driver-syncing op.
    pub driver: BipartiteGate,
    /// Per-thread lock depth tracking for lock-order acyclicity.
    pub threads: DenseMap<usize, ThreadLockState>,
    /// FIFO output queue for [`Machine::next`].
    pub outputs: FifoQueue<GateOutput>,
}

impl TwoTierGate {
    /// Creates an idle two-tier gate.
    pub fn new() -> (res: Self)
        ensures
            res.inv(),
    {
        Self {
            capture_plan: BipartiteGate::new(),
            driver: BipartiteGate::new(),
            threads: DenseMap::new(),
            outputs: FifoQueue::new(),
        }
    }

    /// Logical lock state for `thread`, defaulting to zero depths when absent.
    pub closed spec fn spec_thread(&self, thread: usize) -> ThreadLockState {
        if self.threads.dom_spec().contains(thread) {
            self.threads.map_view()[thread]
        } else {
            ThreadLockState {
                capture_depth: 0,
                plan_depth: 0,
                driver_op_depth: 0,
                collective_submit_depth: 0,
            }
        }
    }

    /// Reads the lock state for `thread` (defaulting to zero depths if unseen).
    pub fn thread_state(&self, thread: usize) -> (res: ThreadLockState)
        requires
            self.inv(),
        ensures
            res.inv(),
            res == self.spec_thread(thread),
    {
        match self.threads.get(&thread) {
            Some(st) => *st,
            None => ThreadLockState::new(),
        }
    }

    /// Checks whether a thread's `ThreadLockState` satisfies mutual exclusion of Capture and Plan.
    pub closed spec fn threads_inv(&self) -> bool {
        forall|t: usize|
            self.threads.dom_spec().contains(t) ==> (#[trigger] self.threads.map_view()[t]).inv()
    }

    fn save_thread(&mut self, thread: usize, state: ThreadLockState)
        requires
            old(self).threads.wf(),
            old(self).threads_inv(),
            state.inv(),
        ensures
            final(self).threads.wf(),
            final(self).threads_inv(),
            final(self).capture_plan == old(self).capture_plan,
            final(self).driver == old(self).driver,
            final(self).outputs == old(self).outputs,
            final(self).spec_thread(thread) == state,
            forall|t: usize| t != thread ==> final(self).spec_thread(t) == old(self).spec_thread(t),
            (state.capture_depth == 0
                && state.plan_depth == 0
                && state.driver_op_depth == 0
                && state.collective_submit_depth == 0)
                ==> !final(self).threads.dom_spec().contains(thread),
    {
        // Prune zero-depth thread entries so transient threads cannot leak `self.threads`.
        if state.capture_depth == 0
            && state.plan_depth == 0
            && state.driver_op_depth == 0
            && state.collective_submit_depth == 0
        {
            let _ = self.threads.remove(&thread);
        } else {
            let _ = self.threads.insert(thread, state);
        }
    }

    /// Behavioral step relation for [`Self::step`] covering every [`GateInput`] variant.
    pub closed spec fn spec_step_out(pre: Self, post: Self, input: GateInput, out: GateOutput) -> bool {
        match input {
            GateInput::EnterCapture { thread, .. } => match out {
                GateOutput::Entered { reentrant } => {
                    &&& pre.spec_thread(thread).plan_depth == 0
                    &&& pre.spec_thread(thread).driver_op_depth == 0
                    &&& pre.spec_thread(thread).collective_submit_depth == 0
                    &&& reentrant <==> pre.spec_thread(thread).capture_depth > 0
                    &&& post.spec_thread(thread).capture_depth == pre.spec_thread(thread).capture_depth + 1
                    &&& !reentrant ==> (post.capture_plan.active_b == 0
                        && post.capture_plan.active_a == pre.capture_plan.active_a + 1)
                    &&& reentrant ==> post.capture_plan == pre.capture_plan
                    &&& post.driver == pre.driver
                }
                GateOutput::Refused(_) => post.capture_plan == pre.capture_plan
                    && post.driver == pre.driver
                    && post.spec_thread(thread) == pre.spec_thread(thread),
                _ => false,
            },
            GateInput::WaitCapture => match out {
                GateOutput::Waiting => post.capture_plan.waiters_a == pre.capture_plan.waiters_a + 1
                    && post.driver == pre.driver,
                GateOutput::Refused(GateError::Overflow) => post.capture_plan == pre.capture_plan
                    && post.driver == pre.driver,
                _ => false,
            },
            GateInput::ExitCapture { thread } => match out {
                GateOutput::Exited { .. } => {
                    &&& pre.spec_thread(thread).capture_depth > 0
                    &&& post.spec_thread(thread).capture_depth + 1 == pre.spec_thread(thread).capture_depth
                    &&& post.driver == pre.driver
                }
                GateOutput::Refused(GateError::Underflow) => pre.spec_thread(thread).capture_depth == 0
                    && post.capture_plan == pre.capture_plan
                    && post.driver == pre.driver,
                _ => false,
            },
            GateInput::EnterPlan { thread, .. } => match out {
                GateOutput::Entered { reentrant } => {
                    &&& pre.spec_thread(thread).capture_depth == 0
                    &&& pre.spec_thread(thread).driver_op_depth == 0
                    &&& pre.spec_thread(thread).collective_submit_depth == 0
                    &&& reentrant <==> pre.spec_thread(thread).plan_depth > 0
                    &&& post.spec_thread(thread).plan_depth == pre.spec_thread(thread).plan_depth + 1
                    &&& !reentrant ==> (post.capture_plan.active_a == 0
                        && post.capture_plan.active_b == pre.capture_plan.active_b + 1)
                    &&& reentrant ==> post.capture_plan == pre.capture_plan
                    &&& post.driver == pre.driver
                }
                GateOutput::Refused(_) => post.capture_plan == pre.capture_plan
                    && post.driver == pre.driver
                    && post.spec_thread(thread) == pre.spec_thread(thread),
                _ => false,
            },
            GateInput::WaitPlan => match out {
                GateOutput::Waiting => post.capture_plan.waiters_b == pre.capture_plan.waiters_b + 1
                    && post.driver == pre.driver,
                GateOutput::Refused(GateError::Overflow) => post.capture_plan == pre.capture_plan
                    && post.driver == pre.driver,
                _ => false,
            },
            GateInput::ExitPlan { thread } => match out {
                GateOutput::Exited { .. } => {
                    &&& pre.spec_thread(thread).plan_depth > 0
                    &&& post.spec_thread(thread).plan_depth + 1 == pre.spec_thread(thread).plan_depth
                    &&& post.driver == pre.driver
                }
                GateOutput::Refused(GateError::Underflow) => pre.spec_thread(thread).plan_depth == 0
                    && post.capture_plan == pre.capture_plan
                    && post.driver == pre.driver,
                _ => false,
            },
            GateInput::EnterCollectiveSubmit { thread, .. } => match out {
                GateOutput::Entered { reentrant } => {
                    &&& pre.spec_thread(thread).driver_op_depth == 0
                    &&& reentrant <==> pre.spec_thread(thread).collective_submit_depth > 0
                    &&& post.spec_thread(thread).collective_submit_depth
                        == pre.spec_thread(thread).collective_submit_depth + 1
                    &&& !reentrant ==> (post.driver.active_b == 0
                        && post.driver.active_a == pre.driver.active_a + 1)
                    &&& reentrant ==> post.driver == pre.driver
                    &&& post.capture_plan == pre.capture_plan
                }
                GateOutput::Refused(err) => {
                    &&& post.driver == pre.driver
                    &&& post.capture_plan == pre.capture_plan
                    &&& post.spec_thread(thread) == pre.spec_thread(thread)
                    &&& (pre.spec_thread(thread).driver_op_depth > 0
                        ==> err == GateError::SubmitWhileDriverOp)
                }
                _ => false,
            },
            GateInput::WaitCollectiveSubmit => match out {
                GateOutput::Waiting => post.driver.waiters_a == pre.driver.waiters_a + 1
                    && post.capture_plan == pre.capture_plan,
                GateOutput::Refused(GateError::Overflow) => post.driver == pre.driver
                    && post.capture_plan == pre.capture_plan,
                _ => false,
            },
            GateInput::ExitCollectiveSubmit { thread } => match out {
                GateOutput::Exited { .. } => {
                    &&& pre.spec_thread(thread).collective_submit_depth > 0
                    &&& post.spec_thread(thread).collective_submit_depth + 1
                        == pre.spec_thread(thread).collective_submit_depth
                    &&& post.capture_plan == pre.capture_plan
                }
                GateOutput::Refused(GateError::Underflow) => {
                    &&& pre.spec_thread(thread).collective_submit_depth == 0
                    &&& post.driver == pre.driver
                    &&& post.capture_plan == pre.capture_plan
                }
                _ => false,
            },
            GateInput::EnterDriverOp { thread, .. } => match out {
                GateOutput::Entered { reentrant } => {
                    &&& pre.spec_thread(thread).collective_submit_depth == 0
                    &&& reentrant <==> pre.spec_thread(thread).driver_op_depth > 0
                    &&& post.spec_thread(thread).driver_op_depth == pre.spec_thread(thread).driver_op_depth + 1
                    &&& !reentrant ==> (post.driver.active_a == 0
                        && post.driver.active_b == pre.driver.active_b + 1)
                    &&& reentrant ==> post.driver == pre.driver
                    &&& post.capture_plan == pre.capture_plan
                }
                GateOutput::Refused(err) => {
                    &&& post.driver == pre.driver
                    &&& post.capture_plan == pre.capture_plan
                    &&& post.spec_thread(thread) == pre.spec_thread(thread)
                    &&& (pre.spec_thread(thread).collective_submit_depth > 0
                        ==> err == GateError::DriverOpWhileSubmit)
                }
                _ => false,
            },
            GateInput::WaitDriverOp => match out {
                GateOutput::Waiting => post.driver.waiters_b == pre.driver.waiters_b + 1
                    && post.capture_plan == pre.capture_plan,
                GateOutput::Refused(GateError::Overflow) => post.driver == pre.driver
                    && post.capture_plan == pre.capture_plan,
                _ => false,
            },
            GateInput::ExitDriverOp { thread } => match out {
                GateOutput::Exited { .. } => {
                    &&& pre.spec_thread(thread).driver_op_depth > 0
                    &&& post.spec_thread(thread).driver_op_depth + 1 == pre.spec_thread(thread).driver_op_depth
                    &&& post.capture_plan == pre.capture_plan
                }
                GateOutput::Refused(GateError::Underflow) => pre.spec_thread(thread).driver_op_depth == 0
                    && post.driver == pre.driver
                    && post.capture_plan == pre.capture_plan,
                _ => false,
            },
        }
    }

    /// Steps one [`GateInput`] synchronously and returns the single [`GateOutput`].
    pub fn step(&mut self, input: GateInput) -> (out: GateOutput)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self).outputs == old(self).outputs,
            Self::spec_step_out(*old(self), *final(self), input, out),
    {
        match input {
            GateInput::EnterCapture { thread, waited } => {
                let mut ts = self.thread_state(thread);
                match ts.try_enter_capture() {
                    Err(err) => GateOutput::Refused(err),
                    Ok(outer) => {
                        if outer {
                            if !self.capture_plan.finish_enter_a(waited) {
                                return GateOutput::Refused(GateError::Blocked);
                            }
                        }
                        self.save_thread(thread, ts);
                        GateOutput::Entered { reentrant: !outer }
                    }
                }
            }
            GateInput::WaitCapture => {
                if self.capture_plan.begin_wait_a() {
                    GateOutput::Waiting
                } else {
                    GateOutput::Refused(GateError::Overflow)
                }
            }
            GateInput::ExitCapture { thread } => {
                let mut ts = self.thread_state(thread);
                match ts.exit_capture() {
                    Err(err) => GateOutput::Refused(err),
                    Ok(release) => {
                        let notify = if release {
                            self.capture_plan.exit_a()
                        } else {
                            false
                        };
                        self.save_thread(thread, ts);
                        GateOutput::Exited { notify }
                    }
                }
            }
            GateInput::EnterPlan { thread, waited } => {
                let mut ts = self.thread_state(thread);
                match ts.try_enter_plan() {
                    Err(err) => GateOutput::Refused(err),
                    Ok(outer) => {
                        if outer {
                            if !self.capture_plan.finish_enter_b(waited) {
                                return GateOutput::Refused(GateError::Blocked);
                            }
                        }
                        self.save_thread(thread, ts);
                        GateOutput::Entered { reentrant: !outer }
                    }
                }
            }
            GateInput::WaitPlan => {
                if self.capture_plan.begin_wait_b() {
                    GateOutput::Waiting
                } else {
                    GateOutput::Refused(GateError::Overflow)
                }
            }
            GateInput::ExitPlan { thread } => {
                let mut ts = self.thread_state(thread);
                match ts.exit_plan() {
                    Err(err) => GateOutput::Refused(err),
                    Ok(release) => {
                        let notify = if release {
                            self.capture_plan.exit_b()
                        } else {
                            false
                        };
                        self.save_thread(thread, ts);
                        GateOutput::Exited { notify }
                    }
                }
            }
            GateInput::EnterCollectiveSubmit { thread, waited } => {
                let mut ts = self.thread_state(thread);
                match ts.try_enter_collective_submit() {
                    Err(err) => GateOutput::Refused(err),
                    Ok(outer) => {
                        if outer {
                            if !self.driver.finish_enter_a(waited) {
                                return GateOutput::Refused(GateError::Blocked);
                            }
                        }
                        self.save_thread(thread, ts);
                        GateOutput::Entered { reentrant: !outer }
                    }
                }
            }
            GateInput::WaitCollectiveSubmit => {
                if self.driver.begin_wait_a() {
                    GateOutput::Waiting
                } else {
                    GateOutput::Refused(GateError::Overflow)
                }
            }
            GateInput::ExitCollectiveSubmit { thread } => {
                let mut ts = self.thread_state(thread);
                match ts.exit_collective_submit() {
                    Err(err) => GateOutput::Refused(err),
                    Ok(release) => {
                        let notify = if release {
                            self.driver.exit_a()
                        } else {
                            false
                        };
                        self.save_thread(thread, ts);
                        GateOutput::Exited { notify }
                    }
                }
            }
            GateInput::EnterDriverOp { thread, waited } => {
                let mut ts = self.thread_state(thread);
                match ts.try_enter_driver_op() {
                    Err(err) => GateOutput::Refused(err),
                    Ok(outer) => {
                        if outer {
                            if !self.driver.finish_enter_b(waited) {
                                return GateOutput::Refused(GateError::Blocked);
                            }
                        }
                        self.save_thread(thread, ts);
                        GateOutput::Entered { reentrant: !outer }
                    }
                }
            }
            GateInput::WaitDriverOp => {
                if self.driver.begin_wait_b() {
                    GateOutput::Waiting
                } else {
                    GateOutput::Refused(GateError::Overflow)
                }
            }
            GateInput::ExitDriverOp { thread } => {
                let mut ts = self.thread_state(thread);
                match ts.exit_driver_op() {
                    Err(err) => GateOutput::Refused(err),
                    Ok(release) => {
                        let notify = if release {
                            self.driver.exit_b()
                        } else {
                            false
                        };
                        self.save_thread(thread, ts);
                        GateOutput::Exited { notify }
                    }
                }
            }
        }
    }
}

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

impl Default for TwoTierGate {
    fn default() -> Self {
        Self::new()
    }
}

impl Machine for TwoTierGate {
    type Input = GateInput;
    type Output = GateOutput;

    closed spec fn inv(&self) -> bool {
        &&& self.capture_plan.inv()
        &&& self.driver.inv()
        &&& self.threads.wf()
        &&& self.threads_inv()
        &&& self.outputs.wf()
    }

    closed spec fn spec_step(pre: Self, post: Self, input: Self::Input) -> bool {
        &&& pre.inv()
        &&& post.inv()
        &&& post.outputs.view().len() == pre.outputs.view().len() + 1
        &&& post.outputs.view().drop_last() =~= pre.outputs.view()
        &&& Self::spec_step_out(pre, post, input, post.outputs.view().last())
    }

    fn take(&mut self, input: Self::Input) {
        let out = self.step(input);
        self.outputs.push_back(out);
        proof {
            assert(self.outputs.view().drop_last() =~= old(self).outputs.view());
            assert(self.outputs.view().last() == out);
        }
    }

    fn next(&mut self) -> Option<Self::Output> {
        self.outputs.pop_front()
    }
}

} // verus!

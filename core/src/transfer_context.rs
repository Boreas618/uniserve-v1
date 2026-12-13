//! Verified per-GPU CUDA primary-context retention and release lifecycle machine for the Transfer
//! Server.
//!
//! Owns every protocol state transition for one GPU context slot in pure `hlse-core` (verified in
//! place with Verus, zero `assume`, `admit`, `external_body`, or `unsafe`):
//! - **Single-flight transitions**: at most one retain (`Phase::Retaining`) or release
//!   (`Phase::Releasing`) runs outside the slot lock at a time, and neither runs while a session
//!   is retained (`phase != Phase::Idle ==> !retained`).
//! - **Hold safety**: a retained context begins release (`Output::BeginRelease`) only when
//!   `holders == 0` and either an explicit release was requested (`Input::RequestRelease`) or
//!   shutdown began (`Input::Shutdown`).
//! - **No stale release poisoning**: `release_requested` holds only while a session is retained or
//!   retaining (`release_requested ==> retained || phase == Phase::Retaining`). A release request
//!   on an empty idle slot is a no-op, and a failed retain clears any pending release request.
//! - **Bounded release enqueue**: `queued_for_release` is set at most once per idle releasable
//!   session (`queued_for_release ==> retained && phase == Phase::Idle`), deduplicating
//!   asynchronous release worker wakeups.

use vstd::prelude::*;

use crate::collections::FifoQueue;
use crate::machine::Machine;

verus! {

/// Out-of-lock lifecycle transition currently in flight for a GPU context slot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Phase {
    /// No retain or release is currently running outside the slot lock.
    Idle,
    /// A caller holding an active hold is retaining and measuring the GPU primary context.
    Retaining,
    /// The release worker or shutdown path is closing the GPU session and settling its quota.
    Releasing,
}

/// Every input reaching [`TransferContext`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Input {
    /// Increment active execution holds (`Hold` created).
    AcquireHold,
    /// Decrement active execution holds (`Hold` dropped).
    ReleaseHold,
    /// Explicit release requested (Storage Server `Event::Reclaim` on empty GPU or pressure).
    RequestRelease,
    /// Transfer Server shutdown began; skip Storage Server window RPCs on teardown.
    Shutdown,
    /// A caller holding a `Hold` wants the GPU's retained session or permission to retain it.
    TryBeginRetain,
    /// The in-flight retain attempt finished with `succeeded`.
    FinishRetain { succeeded: bool },
    /// Release worker (or shutdown) checks whether to tear down an idle session.
    /// `dequeued` is true on the initial dequeue from the release queue and false on condvar
    /// re-checks after waiting for an in-flight phase to finish.
    TryBeginRelease { dequeued: bool },
    /// The in-flight release finished closing the session and settling quotas.
    FinishRelease,
}

/// Every output emitted by [`TransferContext`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Output {
    /// A retained session already exists; reuse it immediately.
    UseRetained,
    /// Caller owns the single-flight retain slot; retain the context outside the lock and finish
    /// with [`Input::FinishRetain`].
    BeginRetain,
    /// Caller owns the single-flight release slot; take and close the session outside the lock
    /// (skipping Storage Server window RPCs iff `stopping`) and finish with
    /// [`Input::FinishRelease`].
    BeginRelease { stopping: bool },
    /// Enqueue this slot onto the asynchronous release worker queue.
    EnqueueRelease,
    /// Another transition is in flight; wait on the slot condvar and retry.
    WaitPhaseChange,
    /// No release is required (slot is held, not requested to release, or has no session).
    ReleaseNotNeeded,
    /// Notify waiters on the slot condvar that an in-flight retain or release finished.
    NotifyChanged,
}

/// Pure, Verus-verified state machine governing one GPU's Transfer Server context lifecycle.
#[derive(Clone, Debug)]
pub struct TransferContext {
    holders: usize,
    phase: Phase,
    retained: bool,
    release_requested: bool,
    queued_for_release: bool,
    stopping: bool,
    outputs: FifoQueue<Output>,
}

impl TransferContext {
    /// Creates an idle [`TransferContext`] with zero holders and no retained session.
    pub fn new() -> (res: Self)
        ensures
            res.inv(),
            res.spec_holders() == 0,
            res.spec_phase() == Phase::Idle,
            !res.spec_retained(),
            !res.spec_release_requested(),
            !res.spec_queued_for_release(),
            !res.spec_stopping(),
    {
        Self {
            holders: 0,
            phase: Phase::Idle,
            retained: false,
            release_requested: false,
            queued_for_release: false,
            stopping: false,
            outputs: FifoQueue::new(),
        }
    }

    pub closed spec fn spec_holders(&self) -> usize {
        self.holders
    }

    pub closed spec fn spec_phase(&self) -> Phase {
        self.phase
    }

    pub closed spec fn spec_retained(&self) -> bool {
        self.retained
    }

    pub closed spec fn spec_release_requested(&self) -> bool {
        self.release_requested
    }

    pub closed spec fn spec_queued_for_release(&self) -> bool {
        self.queued_for_release
    }

    pub closed spec fn spec_stopping(&self) -> bool {
        self.stopping
    }

    /// Inductive safety invariant preserved across every [`Machine::take`] and [`Machine::next`].
    pub closed spec fn spec_inv(&self) -> bool {
        &&& self.outputs.wf()
        &&& (self.phase == Phase::Retaining ==> !self.retained)
        &&& (self.phase == Phase::Releasing
            ==> (!self.retained && !self.release_requested && !self.queued_for_release))
        &&& (self.release_requested ==> (self.retained || self.phase == Phase::Retaining))
        &&& (self.queued_for_release ==> (self.retained && self.phase == Phase::Idle))
    }

    /// Active execution hold count.
    pub fn holders(&self) -> (res: usize)
        ensures
            res == self.spec_holders(),
    {
        self.holders
    }

    /// Current out-of-lock lifecycle phase.
    pub fn phase(&self) -> (res: Phase)
        ensures
            res == self.spec_phase(),
    {
        self.phase
    }

    /// Whether a GPU primary-context session is currently retained.
    pub fn is_retained(&self) -> (res: bool)
        ensures
            res == self.spec_retained(),
    {
        self.retained
    }

    /// Whether an explicit release is pending for the current retained or retaining session.
    pub fn release_requested(&self) -> (res: bool)
        ensures
            res == self.spec_release_requested(),
    {
        self.release_requested
    }

    /// Whether this slot is currently queued on the asynchronous release worker.
    pub fn is_queued_for_release(&self) -> (res: bool)
        ensures
            res == self.spec_queued_for_release(),
    {
        self.queued_for_release
    }

    /// Whether Transfer Server shutdown has begun.
    pub fn is_stopping(&self) -> (res: bool)
        ensures
            res == self.spec_stopping(),
    {
        self.stopping
    }

    /// Whether an idle session on this slot should tear down now.
    pub fn should_release(&self) -> (res: bool)
        ensures
            res == (self.spec_holders() == 0
                && (self.spec_release_requested() || self.spec_stopping())),
    {
        self.holders == 0 && (self.release_requested || self.stopping)
    }

    /// 1-to-1 specification transition relation on `(pre, post, input)`.
    pub closed spec fn spec_transition(pre: Self, post: Self, input: Input) -> bool {
        &&& post.spec_inv()
        &&& match input {
            Input::AcquireHold => {
                &&& post.holders == if pre.holders < usize::MAX {
                    (pre.holders + 1) as usize
                } else {
                    pre.holders
                }
                &&& post.phase == pre.phase
                &&& post.retained == pre.retained
                &&& post.release_requested == pre.release_requested
                &&& post.queued_for_release == pre.queued_for_release
                &&& post.stopping == pre.stopping
            }
            Input::ReleaseHold => {
                let next_holders: usize = if pre.holders > 0 {
                    (pre.holders - 1) as usize
                } else {
                    0
                };
                let should_enq = next_holders == 0
                    && (pre.release_requested || pre.stopping)
                    && pre.retained
                    && pre.phase == Phase::Idle
                    && !pre.queued_for_release;
                &&& post.holders == next_holders
                &&& post.phase == pre.phase
                &&& post.retained == pre.retained
                &&& post.release_requested == pre.release_requested
                &&& post.queued_for_release == (pre.queued_for_release || should_enq)
                &&& post.stopping == pre.stopping
            }
            Input::RequestRelease => {
                let active = pre.retained || pre.phase == Phase::Retaining;
                let next_req = pre.release_requested || active;
                let should_enq = pre.holders == 0
                    && next_req
                    && pre.retained
                    && pre.phase == Phase::Idle
                    && !pre.queued_for_release;
                &&& post.holders == pre.holders
                &&& post.phase == pre.phase
                &&& post.retained == pre.retained
                &&& post.release_requested == next_req
                &&& post.queued_for_release == (pre.queued_for_release || should_enq)
                &&& post.stopping == pre.stopping
            }
            Input::Shutdown => {
                let should_enq = pre.holders == 0
                    && pre.retained
                    && pre.phase == Phase::Idle
                    && !pre.queued_for_release;
                &&& post.holders == pre.holders
                &&& post.phase == pre.phase
                &&& post.retained == pre.retained
                &&& post.release_requested == pre.release_requested
                &&& post.queued_for_release == (pre.queued_for_release || should_enq)
                &&& post.stopping
            }
            Input::TryBeginRetain => {
                &&& post.holders == pre.holders
                &&& post.retained == pre.retained
                &&& post.release_requested == pre.release_requested
                &&& post.queued_for_release == pre.queued_for_release
                &&& post.stopping == pre.stopping
                &&& post.phase == if !pre.retained && pre.phase == Phase::Idle {
                    Phase::Retaining
                } else {
                    pre.phase
                }
            }
            Input::FinishRetain { succeeded } => {
                if pre.phase == Phase::Retaining {
                    let next_req = succeeded && pre.release_requested;
                    let should_enq = succeeded
                        && pre.holders == 0
                        && (next_req || pre.stopping)
                        && !pre.queued_for_release;
                    &&& post.holders == pre.holders
                    &&& post.phase == Phase::Idle
                    &&& post.retained == succeeded
                    &&& post.release_requested == next_req
                    &&& post.queued_for_release == (pre.queued_for_release || should_enq)
                    &&& post.stopping == pre.stopping
                } else {
                    &&& post.holders == pre.holders
                    &&& post.phase == pre.phase
                    &&& post.retained == pre.retained
                    &&& post.release_requested == pre.release_requested
                    &&& post.queued_for_release == pre.queued_for_release
                    &&& post.stopping == pre.stopping
                }
            }
            Input::TryBeginRelease { dequeued } => {
                let cleared_q = if dequeued { false } else { pre.queued_for_release };
                let wants_release = pre.holders == 0 && (pre.release_requested || pre.stopping);
                if !wants_release || pre.phase != Phase::Idle {
                    &&& post.holders == pre.holders
                    &&& post.phase == pre.phase
                    &&& post.retained == pre.retained
                    &&& post.release_requested == pre.release_requested
                    &&& post.queued_for_release == cleared_q
                    &&& post.stopping == pre.stopping
                } else if !pre.retained {
                    &&& post.holders == pre.holders
                    &&& post.phase == Phase::Idle
                    &&& !post.retained
                    &&& !post.release_requested
                    &&& post.queued_for_release == cleared_q
                    &&& post.stopping == pre.stopping
                } else {
                    &&& post.holders == pre.holders
                    &&& post.phase == Phase::Releasing
                    &&& !post.retained
                    &&& !post.release_requested
                    &&& !post.queued_for_release
                    &&& post.stopping == pre.stopping
                }
            }
            Input::FinishRelease => {
                &&& post.holders == pre.holders
                &&& post.phase == if pre.phase == Phase::Releasing {
                    Phase::Idle
                } else {
                    pre.phase
                }
                &&& post.retained == pre.retained
                &&& post.release_requested == pre.release_requested
                &&& post.queued_for_release == pre.queued_for_release
                &&& post.stopping == pre.stopping
            }
        }
    }

    fn maybe_enqueue_release(&mut self)
        requires
            old(self).spec_inv(),
        ensures
            final(self).spec_inv(),
            final(self).holders == old(self).holders,
            final(self).phase == old(self).phase,
            final(self).retained == old(self).retained,
            final(self).release_requested == old(self).release_requested,
            final(self).stopping == old(self).stopping,
            final(self).queued_for_release == (old(self).queued_for_release
                || (old(self).holders == 0
                    && (old(self).release_requested || old(self).stopping)
                    && old(self).retained
                    && old(self).phase == Phase::Idle
                    && !old(self).queued_for_release)),
    {
        if self.holders == 0
            && (self.release_requested || self.stopping)
            && self.retained
            && matches!(self.phase, Phase::Idle)
            && !self.queued_for_release
        {
            self.queued_for_release = true;
            self.outputs.push_back(Output::EnqueueRelease);
        }
    }
}

impl Default for TransferContext {
    fn default() -> Self {
        Self::new()
    }
}

impl Machine for TransferContext {
    type Input = Input;
    type Output = Output;

    closed spec fn inv(&self) -> bool {
        self.spec_inv()
    }

    closed spec fn spec_step(pre: Self, post: Self, input: Self::Input) -> bool {
        Self::spec_transition(pre, post, input)
    }

    fn take(&mut self, input: Self::Input) {
        match input {
            Input::AcquireHold => {
                if self.holders < usize::MAX {
                    self.holders = self.holders + 1;
                }
            }
            Input::ReleaseHold => {
                if self.holders > 0 {
                    self.holders = self.holders - 1;
                }
                self.maybe_enqueue_release();
            }
            Input::RequestRelease => {
                if self.retained || matches!(self.phase, Phase::Retaining) {
                    self.release_requested = true;
                    self.maybe_enqueue_release();
                }
            }
            Input::Shutdown => {
                self.stopping = true;
                self.maybe_enqueue_release();
            }
            Input::TryBeginRetain => {
                if self.retained {
                    self.outputs.push_back(Output::UseRetained);
                } else if matches!(self.phase, Phase::Idle) {
                    self.phase = Phase::Retaining;
                    self.outputs.push_back(Output::BeginRetain);
                } else {
                    self.outputs.push_back(Output::WaitPhaseChange);
                }
            }
            Input::FinishRetain { succeeded } => {
                if matches!(self.phase, Phase::Retaining) {
                    self.phase = Phase::Idle;
                    if succeeded {
                        self.retained = true;
                        self.maybe_enqueue_release();
                    } else {
                        self.release_requested = false;
                    }
                    self.outputs.push_back(Output::NotifyChanged);
                }
            }
            Input::TryBeginRelease { dequeued } => {
                if dequeued {
                    self.queued_for_release = false;
                }
                if !(self.holders == 0 && (self.release_requested || self.stopping)) {
                    self.outputs.push_back(Output::ReleaseNotNeeded);
                } else if !matches!(self.phase, Phase::Idle) {
                    self.outputs.push_back(Output::WaitPhaseChange);
                } else if !self.retained {
                    self.release_requested = false;
                    self.outputs.push_back(Output::ReleaseNotNeeded);
                } else {
                    self.retained = false;
                    self.release_requested = false;
                    self.queued_for_release = false;
                    self.phase = Phase::Releasing;
                    self.outputs.push_back(Output::BeginRelease {
                        stopping: self.stopping,
                    });
                }
            }
            Input::FinishRelease => {
                if matches!(self.phase, Phase::Releasing) {
                    self.phase = Phase::Idle;
                    self.outputs.push_back(Output::NotifyChanged);
                }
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
    fn retain_reuse_and_explicit_release_lifecycle() {
        let mut ctx = TransferContext::new();

        // Stale release on empty idle slot is ignored and never poisons later sessions.
        ctx.take(Input::RequestRelease);
        assert!(drain(&mut ctx).is_empty());
        assert!(!ctx.release_requested());

        // Acquire hold and retain.
        ctx.take(Input::AcquireHold);
        ctx.take(Input::TryBeginRetain);
        assert_eq!(drain(&mut ctx), vec![Output::BeginRetain]);
        assert_eq!(ctx.phase(), Phase::Retaining);

        // Concurrent caller while retaining waits.
        ctx.take(Input::TryBeginRetain);
        assert_eq!(drain(&mut ctx), vec![Output::WaitPhaseChange]);

        // Retain completes.
        ctx.take(Input::FinishRetain { succeeded: true });
        assert_eq!(drain(&mut ctx), vec![Output::NotifyChanged]);
        assert!(ctx.is_retained());
        assert_eq!(ctx.phase(), Phase::Idle);

        // Subsequent caller reuses retained session.
        ctx.take(Input::TryBeginRetain);
        assert_eq!(drain(&mut ctx), vec![Output::UseRetained]);

        // Explicit release while held does not enqueue yet.
        ctx.take(Input::RequestRelease);
        assert!(drain(&mut ctx).is_empty());
        assert!(ctx.release_requested());
        assert!(!ctx.is_queued_for_release());

        // Dropping last hold enqueues release once.
        ctx.take(Input::ReleaseHold);
        assert_eq!(drain(&mut ctx), vec![Output::EnqueueRelease]);
        assert!(ctx.is_queued_for_release());

        // Duplicate request_release while already queued does not enqueue twice.
        ctx.take(Input::RequestRelease);
        assert!(drain(&mut ctx).is_empty());

        // Release worker begins teardown.
        ctx.take(Input::TryBeginRelease { dequeued: true });
        assert_eq!(
            drain(&mut ctx),
            vec![Output::BeginRelease { stopping: false }]
        );
        assert_eq!(ctx.phase(), Phase::Releasing);
        assert!(!ctx.is_retained());
        assert!(!ctx.release_requested());
        assert!(!ctx.is_queued_for_release());

        // Finish release returns to Idle and notifies waiters.
        ctx.take(Input::FinishRelease);
        assert_eq!(drain(&mut ctx), vec![Output::NotifyChanged]);
        assert_eq!(ctx.phase(), Phase::Idle);
    }

    #[test]
    fn failed_retain_clears_concurrent_release_request() {
        let mut ctx = TransferContext::new();
        ctx.take(Input::AcquireHold);
        ctx.take(Input::TryBeginRetain);
        assert_eq!(drain(&mut ctx), vec![Output::BeginRetain]);

        // Release requested while retain is in flight.
        ctx.take(Input::RequestRelease);
        assert!(ctx.release_requested());

        // Retain fails: release request is cleared so no later session is poisoned.
        ctx.take(Input::FinishRetain { succeeded: false });
        assert_eq!(drain(&mut ctx), vec![Output::NotifyChanged]);
        assert!(!ctx.is_retained());
        assert!(!ctx.release_requested());
    }

    #[test]
    fn shutdown_enqueues_idle_retained_session_and_marks_stopping() {
        let mut ctx = TransferContext::new();
        ctx.take(Input::AcquireHold);
        ctx.take(Input::TryBeginRetain);
        assert_eq!(drain(&mut ctx), vec![Output::BeginRetain]);
        ctx.take(Input::FinishRetain { succeeded: true });
        assert_eq!(drain(&mut ctx), vec![Output::NotifyChanged]);
        ctx.take(Input::ReleaseHold);
        assert!(drain(&mut ctx).is_empty());

        ctx.take(Input::Shutdown);
        assert_eq!(drain(&mut ctx), vec![Output::EnqueueRelease]);
        assert!(ctx.is_stopping());

        ctx.take(Input::TryBeginRelease { dequeued: true });
        assert_eq!(
            drain(&mut ctx),
            vec![Output::BeginRelease { stopping: true }]
        );
        ctx.take(Input::FinishRelease);
        assert_eq!(drain(&mut ctx), vec![Output::NotifyChanged]);
    }
}

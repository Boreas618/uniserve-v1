//! Verified engine-side lifecycle and admission-gate machine for the colocated sanitizer.
//!
//! Owns every sanitizer lifecycle invariant in pure `hlse-core` (verified in place with Verus):
//! - `ColdStartSpawnsSanitizer`: cold starts never spawn an early sanitizer.
//! - `EarlySanitizerUnpublishedWeights`: an early overlapped sanitizer never starts before all
//!   local ranks finish publishing weights (`WeightsPublished`).
//! - `EarlySanitizerPastSettle`: `settle_warm` and `Parked` never run while an early sanitizer
//!   child is still live (`EarlyStatus::Running` or `child_live()`).
//! - `PromoteUnsanitizedTarget`: an epoch target requiring comparison never enters `Parked`
//!   without a passing sanitizer judgement (`target_sanitized`).
//! - `ConcurrentSanitizerRuns`: at most one sanitizer child process runs at a time, and no run
//!   starts while a committed/discarded generation is still resolving.
//! - `SanitizerWhileHeld`: no sanitizer child may start while held (`Held` / `Holding`), and a
//!   hold completes only once any active child has finished orderly teardown.
//! - `LazySkipOnNonZeroDiff`: lazy `B/2` calibration skip (`may_skip_calibration`) is allowed iff
//!   every hard gate passed, rows > 0, no layout reordering occurred, zero token flips occurred,
//!   and `d_max == 0` and `d_mean == 0`.

use vstd::prelude::*;

use crate::collections::FifoQueue;
use crate::machine::Machine;

verus! {

/// Whether the engine is a cold start or an epoch-update target succeeding a predecessor.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StartKind {
    /// Initial deployment start: opens admission immediately with zero sanitizer spawn.
    ColdStart,
    /// Successor epoch target started beside a serving predecessor.
    EpochTarget {
        /// Whether single-host overlapped early sanitizer execution is eligible after weight load.
        early_eligible: bool,
        /// Whether cross-epoch sanitizer comparison must pass before parking/promotion.
        comparison_required: bool,
    },
}

/// Engine startup phase tracked relative to early sanitizer execution.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StartupPhase {
    /// Ranks are still loading and publishing weights into Storage Server.
    LoadingWeights,
    /// Local ranks published weights (`store.finish()`); overlapped early sanitizer may run.
    WeightsPublished,
    /// `epoch::settle_warm` has begun (graphs instantiated, KV cache settled).
    SettledWarm,
    /// Engine reported `Parked` (or opened admission on cold start).
    Parked,
}

/// Lifecycle of the optional overlapped early cross-epoch sanitizer during startup.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EarlyStatus {
    /// Not started (cold start, ineligible target, or before weight publication).
    None,
    /// Overlapped early sanitizer child is currently live.
    Running,
    /// Overlapped early sanitizer finished orderly teardown and admitted the target.
    Passed,
    /// Overlapped early sanitizer failed or refused the target (or was closed).
    Refused,
}

/// Kind of on-demand sanitizer child execution.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RunKind {
    /// Generation-update candidate verification against pinned Gen 0 `GoldenRef`.
    Verify,
    /// Cross-epoch successor comparison against predecessor's published `GoldenRef`.
    Succeed,
    /// One-shot Gen 0 `GoldenRef` publish pass prior to an epoch-switch hold.
    Publish,
}

/// Runtime state of the engine's on-demand sanitizer handle.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RuntimeState {
    /// Idle: zero child processes and zero GPU contexts held.
    Idle,
    /// Exactly one on-demand sanitizer child is currently active.
    Running { kind: RunKind, generation: u64 },
    /// A `HoldSanitizer` pause was requested while a child was active; waiting for teardown.
    Holding { kind: RunKind, generation: u64 },
    /// Held paused by the daemon updater (`HoldSanitizer { held: true }`): no child may start.
    Held,
    /// Permanently closed.
    Closed,
}

/// Reason a [`SanitizerInput`] was refused by [`SanitizerMachine`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SanitizerRefusal {
    /// Cold starts must never spawn an early sanitizer.
    ColdStartCannotSpawnEarly,
    /// Early sanitizer cannot spawn before target weights are published.
    WeightsNotPublished,
    /// Target is not eligible for overlapped early sanitizer execution.
    EarlyNotEligible,
    /// Early sanitizer was already started or finished for this startup.
    EarlyAlreadyStarted,
    /// `settle_warm` or `Parked` cannot proceed while an early sanitizer child is still running.
    EarlyStillRunning,
    /// Epoch target requiring comparison cannot enter `Parked` before passing sanitization.
    UnsanitizedTarget,
    /// Another sanitizer child process is already active.
    ConcurrentRunActive,
    /// Sanitizer is held paused (`HoldSanitizer`) or draining into a hold.
    SanitizerHeld,
    /// Sanitizer handle is permanently closed.
    SanitizerClosed,
    /// A committed/discarded generation is still resolving before the next verification may run.
    GenerationResolving,
    /// Input is invalid in the current phase or runtime state.
    InvalidTransition,
}

/// Discrete numerical summary of a candidate replay tally checked before skipping `B/2`
/// self-calibration (`LazySkipOnNonZeroDiff`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ReplayTallySummary {
    /// Number of scored logit rows.
    pub rows: u64,
    /// Whether `d_max == 0.0` (exact zero JSD on every scored row).
    pub d_max_zero: bool,
    /// Whether `d_mean == 0.0` (exact zero mean JSD).
    pub d_mean_zero: bool,
    /// Number of greedy argmax token flips relative to `GoldenRef`.
    pub flips: u64,
    /// Number of bystander poison bytes modified (`0x7FC0_0000` NaN guard).
    pub poison_tampered_bytes: u64,
    /// Number of rows with non-finite candidate logits.
    pub non_finite_rows: u64,
    /// Whether the candidate replay suite mismatched the reference suite.
    pub suite_mismatch: bool,
    /// Whether the target epoch changed parallel layout / reduction order relative to predecessor.
    pub reordered: bool,
}

/// Specification predicate for lazy `B/2` self-calibration skip: mathematically sound iff every
/// hard gate passed, scored rows are non-empty, layout was not reordered, zero flips occurred,
/// and both `d_max` and `d_mean` are exact zero.
pub open spec fn spec_may_skip_calibration(t: ReplayTallySummary) -> bool {
    &&& !t.reordered
    &&& t.d_max_zero
    &&& t.d_mean_zero
    &&& t.flips == 0
    &&& t.poison_tampered_bytes == 0
    &&& t.non_finite_rows == 0
    &&& !t.suite_mismatch
    &&& t.rows > 0
}

/// Executable admission check for skipping redundant `B/2` self-calibration.
pub fn may_skip_calibration(t: &ReplayTallySummary) -> (res: bool)
    ensures
        res == spec_may_skip_calibration(*t),
{
    !t.reordered
        && t.d_max_zero
        && t.d_mean_zero
        && t.flips == 0
        && t.poison_tampered_bytes == 0
        && t.non_finite_rows == 0
        && !t.suite_mismatch
        && t.rows > 0
}

/// Every input reaching [`SanitizerMachine`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SanitizerInput {
    /// All local ranks finished publishing weights (`store.finish()`).
    WeightsPublished,
    /// Attempt to start the overlapped early cross-epoch sanitizer after weight publication.
    BeginEarlySanitizer,
    /// Overlapped early sanitizer completed orderly teardown with judgement `passed` and optional
    /// reference publication `published`.
    FinishEarlySanitizer { passed: bool, published: bool },
    /// Attempt to enter `epoch::settle_warm`.
    BeginSettleWarm,
    /// Attempt to report `Parked` (making the target eligible for promotion).
    MarkParked,
    /// Attempt to launch an on-demand sanitizer child (`Verify`, `Succeed`, or `Publish`).
    BeginRun { kind: RunKind, generation: u64 },
    /// Active on-demand sanitizer child completed orderly teardown.
    FinishRun { passed: bool, published: bool },
    /// Daemon updater requested `HoldSanitizer { held: true }`.
    RequestHold,
    /// Daemon updater requested `HoldSanitizer { held: false }`.
    ReleaseHold,
    /// Mark candidate `generation` as resolving (commit/discard in flight).
    BeginResolve { generation: u64 },
    /// Mark candidate `generation` resolution complete.
    FinishResolve { generation: u64 },
    /// Permanently close the sanitizer handle.
    Close,
}

/// Every output emitted by [`SanitizerMachine`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SanitizerOutput {
    /// Overlapped early sanitizer child launch authorized.
    EarlyStarted,
    /// Overlapped early sanitizer completed teardown.
    EarlyFinished { passed: bool },
    /// `epoch::settle_warm` authorized (no early sanitizer child is live).
    SettleWarmAllowed,
    /// `Parked` transition authorized (target sanitized if comparison required).
    ParkedAllowed,
    /// On-demand sanitizer child launch authorized.
    RunStarted { kind: RunKind, generation: u64 },
    /// On-demand sanitizer child teardown recorded.
    RunFinished,
    /// `HoldSanitizer { held: true }` is complete (zero live child).
    HoldComplete,
    /// `HoldSanitizer { held: true }` recorded while a child is active; caller must await teardown.
    HoldWaitActiveRun,
    /// `HoldSanitizer { held: false }` released the hold back to `Idle`.
    HoldReleased,
    /// Handle closed.
    Closed,
    /// Input was refused without mutating invalid state.
    Refused(SanitizerRefusal),
}

/// Whether `runtime` currently holds a live sanitizer child process.
pub open spec fn spec_child_live(runtime: RuntimeState) -> bool {
    match runtime {
        RuntimeState::Running { .. } | RuntimeState::Holding { .. } => true,
        RuntimeState::Idle | RuntimeState::Held | RuntimeState::Closed => false,
    }
}

/// Pure, Verus-verified state machine governing engine-side sanitizer lifecycle and safety gates.
#[derive(Clone, Debug)]
pub struct SanitizerMachine {
    /// Startup mode (`None` once constructed directly for steady-state serving via `new_serving`).
    start_kind: Option<StartKind>,
    startup_phase: StartupPhase,
    early_status: EarlyStatus,
    target_sanitized: bool,
    runtime: RuntimeState,
    resolving: Option<u64>,
    published: bool,
    outputs: FifoQueue<SanitizerOutput>,
}

impl SanitizerMachine {
    /// Creates a new [`SanitizerMachine`] at `StartupPhase::LoadingWeights` for `start_kind`.
    pub fn new(start_kind: StartKind) -> (res: Self)
        ensures
            res.inv(),
            res.spec_start_kind() == Some(start_kind),
            res.spec_startup_phase() == StartupPhase::LoadingWeights,
            res.spec_early_status() == EarlyStatus::None,
            !res.spec_target_sanitized(),
            res.spec_runtime() == RuntimeState::Idle,
            res.spec_resolving().is_none(),
            !res.spec_published(),
    {
        Self {
            start_kind: Some(start_kind),
            startup_phase: StartupPhase::LoadingWeights,
            early_status: EarlyStatus::None,
            target_sanitized: false,
            runtime: RuntimeState::Idle,
            resolving: None,
            published: false,
            outputs: FifoQueue::new(),
        }
    }

    /// Creates a [`SanitizerMachine`] for an engine that has already entered steady-state serving
    /// (cold start or already-admitted standby/epoch target).
    pub fn new_serving() -> (res: Self)
        ensures
            res.inv(),
            res.spec_start_kind().is_none(),
            res.spec_startup_phase() == StartupPhase::Parked,
            res.spec_early_status() == EarlyStatus::None,
            res.spec_runtime() == RuntimeState::Idle,
            res.spec_resolving().is_none(),
            !res.spec_published(),
    {
        Self {
            start_kind: None,
            startup_phase: StartupPhase::Parked,
            early_status: EarlyStatus::None,
            target_sanitized: false,
            runtime: RuntimeState::Idle,
            resolving: None,
            published: false,
            outputs: FifoQueue::new(),
        }
    }

    pub closed spec fn spec_start_kind(&self) -> Option<StartKind> {
        self.start_kind
    }

    pub closed spec fn spec_startup_phase(&self) -> StartupPhase {
        self.startup_phase
    }

    pub closed spec fn spec_early_status(&self) -> EarlyStatus {
        self.early_status
    }

    pub closed spec fn spec_target_sanitized(&self) -> bool {
        self.target_sanitized
    }

    pub closed spec fn spec_runtime(&self) -> RuntimeState {
        self.runtime
    }

    pub closed spec fn spec_resolving(&self) -> Option<u64> {
        self.resolving
    }

    pub closed spec fn spec_published(&self) -> bool {
        self.published
    }

    #[cfg(any(test, feature = "verification"))]
    pub fn start_kind(&self) -> (res: Option<StartKind>)
        ensures
            res == self.spec_start_kind(),
    {
        self.start_kind
    }

    #[cfg(any(test, feature = "verification"))]
    pub fn startup_phase(&self) -> (res: StartupPhase)
        ensures
            res == self.spec_startup_phase(),
    {
        self.startup_phase
    }

    #[cfg(any(test, feature = "verification"))]
    pub fn early_status(&self) -> (res: EarlyStatus)
        ensures
            res == self.spec_early_status(),
    {
        self.early_status
    }

    #[cfg(any(test, feature = "verification"))]
    pub fn target_sanitized(&self) -> (res: bool)
        ensures
            res == self.spec_target_sanitized(),
    {
        self.target_sanitized
    }

    #[cfg(any(test, feature = "verification"))]
    pub fn runtime(&self) -> (res: RuntimeState)
        ensures
            res == self.spec_runtime(),
    {
        self.runtime
    }

    /// Whether an on-demand sanitizer child process is currently live.
    pub fn child_live(&self) -> (res: bool)
        ensures
            res == spec_child_live(self.spec_runtime()),
    {
        match self.runtime {
            RuntimeState::Running { .. } | RuntimeState::Holding { .. } => true,
            RuntimeState::Idle | RuntimeState::Held | RuntimeState::Closed => false,
        }
    }

    /// Whether the sanitizer is currently held paused (or draining into a hold).
    pub fn is_held(&self) -> (res: bool)
        ensures
            res == matches!(self.spec_runtime(), RuntimeState::Held | RuntimeState::Holding { .. }),
    {
        match self.runtime {
            RuntimeState::Held | RuntimeState::Holding { .. } => true,
            RuntimeState::Idle | RuntimeState::Running { .. } | RuntimeState::Closed => false,
        }
    }

    /// Whether the sanitizer handle is permanently closed.
    pub fn is_closed(&self) -> (res: bool)
        ensures
            res == matches!(self.spec_runtime(), RuntimeState::Closed),
    {
        match self.runtime {
            RuntimeState::Closed => true,
            _ => false,
        }
    }

    /// Whether Gen 0 `GoldenRef` has been published on host storage for this epoch.
    pub fn has_published(&self) -> (res: bool)
        ensures
            res == self.spec_published(),
    {
        self.published
    }

    /// Candidate generation currently resolving commit/discard, if any.
    pub fn resolving(&self) -> (res: Option<u64>)
        ensures
            res == self.spec_resolving(),
    {
        self.resolving
    }

    /// Inductive safety invariant of [`SanitizerMachine`], covering all startup, concurrency,
    /// hold, and promotion invariants.
    pub closed spec fn spec_inv(&self) -> bool {
        &&& self.outputs.wf()
        // 1. ColdStartSpawnsSanitizer: cold starts and already-serving engines never spawn an
        //    early sanitizer, and already-serving engines stay in steady-state `Parked`.
        &&& (match self.start_kind {
            None | Some(StartKind::ColdStart) => self.early_status == EarlyStatus::None,
            Some(StartKind::EpochTarget { early_eligible, .. }) =>
                !early_eligible ==> self.early_status == EarlyStatus::None,
        })
        &&& (self.start_kind.is_none() ==> self.startup_phase == StartupPhase::Parked)
        // 2. EarlySanitizerUnpublishedWeights: early sanitizer never runs before weights publish.
        &&& (self.early_status != EarlyStatus::None
            ==> self.startup_phase != StartupPhase::LoadingWeights)
        // 3. EarlySanitizerPastSettle: settle_warm and Parked never see a live early sanitizer.
        &&& ((self.startup_phase == StartupPhase::SettledWarm
            || self.startup_phase == StartupPhase::Parked)
            ==> self.early_status != EarlyStatus::Running)
        // 4. PromoteUnsanitizedTarget: required epoch target never parks unsanitized.
        &&& (match self.start_kind {
            Some(StartKind::EpochTarget { comparison_required: true, .. }) =>
                self.startup_phase == StartupPhase::Parked ==> self.target_sanitized,
            _ => true,
        })
        // 5. ConcurrentSanitizerRuns & Early/Runtime coupling: early running owns the single
        //    live child slot (`Running { Succeed }` or `Holding { Succeed }`).
        &&& (self.early_status == EarlyStatus::Running ==> match self.runtime {
            RuntimeState::Running { kind: RunKind::Succeed, .. }
            | RuntimeState::Holding { kind: RunKind::Succeed, .. } => true,
            _ => false,
        })
        // 6. SanitizerWhileHeld: `Held` or `Closed` implies no running early sanitizer.
        &&& ((self.runtime == RuntimeState::Held || self.runtime == RuntimeState::Closed)
            ==> self.early_status != EarlyStatus::Running)
    }

    fn emit(&mut self, output: SanitizerOutput)
        requires
            old(self).outputs.wf(),
        ensures
            final(self).outputs.wf(),
            final(self).start_kind == old(self).start_kind,
            final(self).startup_phase == old(self).startup_phase,
            final(self).early_status == old(self).early_status,
            final(self).target_sanitized == old(self).target_sanitized,
            final(self).runtime == old(self).runtime,
            final(self).resolving == old(self).resolving,
            final(self).published == old(self).published,
    {
        self.outputs.push_back(output);
    }

    /// 1-to-1 abstract step relation on `(pre, post, input)`.
    pub closed spec fn spec_transition(pre: Self, post: Self, input: SanitizerInput) -> bool {
        &&& post.spec_inv()
        &&& post.start_kind == pre.start_kind
        &&& match input {
            SanitizerInput::WeightsPublished =>
                pre.startup_phase == StartupPhase::LoadingWeights
                    ==> post.startup_phase == StartupPhase::WeightsPublished,
            SanitizerInput::BeginEarlySanitizer => {
                (post.early_status == EarlyStatus::Running
                    && pre.early_status != EarlyStatus::Running) ==> {
                    &&& match pre.start_kind {
                        Some(StartKind::EpochTarget { early_eligible: true, .. }) => true,
                        _ => false,
                    }
                    &&& pre.startup_phase == StartupPhase::WeightsPublished
                    &&& pre.early_status == EarlyStatus::None
                    &&& pre.runtime == RuntimeState::Idle
                    &&& post.runtime == (RuntimeState::Running { kind: RunKind::Succeed, generation: 0 })
                }
            }
            SanitizerInput::FinishEarlySanitizer { passed, published } =>
                pre.early_status == EarlyStatus::Running ==> {
                    &&& post.early_status == if passed { EarlyStatus::Passed } else { EarlyStatus::Refused }
                    &&& (passed ==> post.target_sanitized)
                    &&& (published ==> post.published)
                    &&& !spec_child_live(post.runtime)
                },
            SanitizerInput::BeginSettleWarm =>
                (post.startup_phase == StartupPhase::SettledWarm
                    && pre.startup_phase != StartupPhase::SettledWarm)
                    ==> (pre.startup_phase == StartupPhase::WeightsPublished
                        && pre.early_status != EarlyStatus::Running
                        && !spec_child_live(pre.runtime)),
            SanitizerInput::MarkParked =>
                (post.startup_phase == StartupPhase::Parked
                    && pre.startup_phase != StartupPhase::Parked) ==> {
                    &&& pre.startup_phase == StartupPhase::SettledWarm
                    &&& pre.early_status != EarlyStatus::Running
                    &&& !spec_child_live(pre.runtime)
                    &&& match pre.start_kind {
                        Some(StartKind::EpochTarget { comparison_required: true, .. }) => pre.target_sanitized,
                        _ => true,
                    }
                },
            SanitizerInput::BeginRun { kind, generation } =>
                (post.runtime == (RuntimeState::Running { kind, generation })
                    && pre.runtime != post.runtime)
                    ==> (pre.runtime == RuntimeState::Idle
                        && (kind != RunKind::Verify || pre.resolving.is_none())
                        && ((kind != RunKind::Succeed && kind != RunKind::Publish)
                            || pre.startup_phase != StartupPhase::LoadingWeights)
                        && (kind != RunKind::Succeed
                            || matches!(pre.start_kind, Some(StartKind::EpochTarget { .. })))),
            SanitizerInput::FinishRun { passed, published } =>
                (spec_child_live(pre.runtime) && pre.early_status != EarlyStatus::Running) ==> {
                    &&& !spec_child_live(post.runtime)
                    &&& (published ==> post.published)
                    &&& match pre.runtime {
                        RuntimeState::Running { kind: RunKind::Succeed, .. }
                        | RuntimeState::Holding { kind: RunKind::Succeed, .. } =>
                            passed ==> post.target_sanitized,
                        _ => true,
                    }
                },
            SanitizerInput::RequestHold =>
                match pre.runtime {
                    RuntimeState::Idle | RuntimeState::Held => post.runtime == RuntimeState::Held,
                    RuntimeState::Running { kind, generation }
                    | RuntimeState::Holding { kind, generation } =>
                        post.runtime == (RuntimeState::Holding { kind, generation }),
                    RuntimeState::Closed => post.runtime == RuntimeState::Closed,
                },
            SanitizerInput::ReleaseHold =>
                match pre.runtime {
                    RuntimeState::Held => post.runtime == RuntimeState::Idle,
                    RuntimeState::Holding { kind, generation } =>
                        post.runtime == (RuntimeState::Running { kind, generation }),
                    other => post.runtime == other,
                },
            SanitizerInput::BeginResolve { generation } =>
                post.resolving == if pre.runtime != RuntimeState::Closed && pre.resolving.is_none() {
                    Some(generation)
                } else {
                    pre.resolving
                },
            SanitizerInput::FinishResolve { generation } =>
                post.resolving == if pre.resolving == Some(generation) { None } else { pre.resolving },
            SanitizerInput::Close => post.runtime == RuntimeState::Closed,
        }
    }

    fn step_begin_early(&mut self)
        requires
            old(self).spec_inv(),
        ensures
            final(self).spec_inv(),
            Self::spec_transition(*old(self), *final(self), SanitizerInput::BeginEarlySanitizer),
    {
        match self.start_kind {
            None => {
                self.emit(SanitizerOutput::Refused(
                    SanitizerRefusal::InvalidTransition,
                ));
            }
            Some(StartKind::ColdStart) => {
                self.emit(SanitizerOutput::Refused(
                    SanitizerRefusal::ColdStartCannotSpawnEarly,
                ));
            }
            Some(StartKind::EpochTarget {
                early_eligible: false,
                ..
            }) => {
                self.emit(SanitizerOutput::Refused(SanitizerRefusal::EarlyNotEligible));
            }
            Some(StartKind::EpochTarget {
                early_eligible: true,
                ..
            }) => {
                if matches!(self.startup_phase, StartupPhase::LoadingWeights) {
                    self.emit(SanitizerOutput::Refused(
                        SanitizerRefusal::WeightsNotPublished,
                    ));
                } else if !matches!(self.startup_phase, StartupPhase::WeightsPublished) {
                    self.emit(SanitizerOutput::Refused(
                        SanitizerRefusal::InvalidTransition,
                    ));
                } else if !matches!(self.early_status, EarlyStatus::None) {
                    self.emit(SanitizerOutput::Refused(
                        SanitizerRefusal::EarlyAlreadyStarted,
                    ));
                } else {
                    match self.runtime {
                        RuntimeState::Idle => {
                            self.early_status = EarlyStatus::Running;
                            self.runtime = RuntimeState::Running {
                                kind: RunKind::Succeed,
                                generation: 0,
                            };
                            self.emit(SanitizerOutput::EarlyStarted);
                        }
                        RuntimeState::Running { .. } => {
                            self.emit(SanitizerOutput::Refused(
                                SanitizerRefusal::ConcurrentRunActive,
                            ));
                        }
                        RuntimeState::Holding { .. } | RuntimeState::Held => {
                            self.emit(SanitizerOutput::Refused(SanitizerRefusal::SanitizerHeld));
                        }
                        RuntimeState::Closed => {
                            self.emit(SanitizerOutput::Refused(SanitizerRefusal::SanitizerClosed));
                        }
                    }
                }
            }
        }
    }

    fn step_finish_early(&mut self, passed: bool, published: bool)
        requires
            old(self).spec_inv(),
        ensures
            final(self).spec_inv(),
            Self::spec_transition(
                *old(self),
                *final(self),
                SanitizerInput::FinishEarlySanitizer { passed, published },
            ),
    {
        if !matches!(self.early_status, EarlyStatus::Running) {
            self.emit(SanitizerOutput::Refused(
                SanitizerRefusal::InvalidTransition,
            ));
            return;
        }
        self.early_status = if passed {
            EarlyStatus::Passed
        } else {
            EarlyStatus::Refused
        };
        if passed {
            self.target_sanitized = true;
        }
        if published {
            self.published = true;
        }
        match self.runtime {
            RuntimeState::Running { .. } => {
                self.runtime = RuntimeState::Idle;
                self.emit(SanitizerOutput::EarlyFinished { passed });
            }
            RuntimeState::Holding { .. } => {
                self.runtime = RuntimeState::Held;
                self.emit(SanitizerOutput::EarlyFinished { passed });
                self.emit(SanitizerOutput::HoldComplete);
            }
            RuntimeState::Idle | RuntimeState::Held | RuntimeState::Closed => {
                // Unreachable by `spec_inv` clause 5: `EarlyStatus::Running` owns a live child.
                vstd::pervasive::unreached()
            }
        }
    }

    fn step_begin_settle_warm(&mut self)
        requires
            old(self).spec_inv(),
        ensures
            final(self).spec_inv(),
            Self::spec_transition(*old(self), *final(self), SanitizerInput::BeginSettleWarm),
    {
        if !matches!(self.startup_phase, StartupPhase::WeightsPublished) {
            self.emit(SanitizerOutput::Refused(
                SanitizerRefusal::InvalidTransition,
            ));
        } else if matches!(self.early_status, EarlyStatus::Running) || self.child_live() {
            self.emit(SanitizerOutput::Refused(
                SanitizerRefusal::EarlyStillRunning,
            ));
        } else {
            self.startup_phase = StartupPhase::SettledWarm;
            self.emit(SanitizerOutput::SettleWarmAllowed);
        }
    }

    fn step_mark_parked(&mut self)
        requires
            old(self).spec_inv(),
        ensures
            final(self).spec_inv(),
            Self::spec_transition(*old(self), *final(self), SanitizerInput::MarkParked),
    {
        if matches!(self.early_status, EarlyStatus::Running) {
            self.emit(SanitizerOutput::Refused(
                SanitizerRefusal::EarlyStillRunning,
            ));
            return;
        }
        if self.child_live() {
            self.emit(SanitizerOutput::Refused(
                SanitizerRefusal::ConcurrentRunActive,
            ));
            return;
        }
        let allowed_phase = matches!(
            self.startup_phase,
            StartupPhase::SettledWarm | StartupPhase::Parked
        );
        if !allowed_phase {
            self.emit(SanitizerOutput::Refused(
                SanitizerRefusal::InvalidTransition,
            ));
            return;
        }
        let requires_sanitized = match self.start_kind {
            Some(StartKind::EpochTarget {
                comparison_required: true,
                ..
            }) => true,
            _ => false,
        };
        if requires_sanitized && !self.target_sanitized {
            self.emit(SanitizerOutput::Refused(
                SanitizerRefusal::UnsanitizedTarget,
            ));
            return;
        }
        self.startup_phase = StartupPhase::Parked;
        self.emit(SanitizerOutput::ParkedAllowed);
    }

    fn step_begin_run(&mut self, kind: RunKind, generation: u64)
        requires
            old(self).spec_inv(),
        ensures
            final(self).spec_inv(),
            Self::spec_transition(
                *old(self),
                *final(self),
                SanitizerInput::BeginRun { kind, generation },
            ),
    {
        let resolving_blocks = matches!(kind, RunKind::Verify) && self.resolving.is_some();
        if resolving_blocks {
            self.emit(SanitizerOutput::Refused(
                SanitizerRefusal::GenerationResolving,
            ));
            return;
        }
        if matches!(kind, RunKind::Succeed | RunKind::Publish)
            && matches!(self.startup_phase, StartupPhase::LoadingWeights)
        {
            self.emit(SanitizerOutput::Refused(
                SanitizerRefusal::WeightsNotPublished,
            ));
            return;
        }
        if matches!(kind, RunKind::Succeed)
            && !matches!(self.start_kind, Some(StartKind::EpochTarget { .. }))
        {
            self.emit(SanitizerOutput::Refused(
                SanitizerRefusal::InvalidTransition,
            ));
            return;
        }
        match self.runtime {
            RuntimeState::Idle => {
                self.runtime = RuntimeState::Running { kind, generation };
                self.emit(SanitizerOutput::RunStarted { kind, generation });
            }
            RuntimeState::Running { .. } => {
                self.emit(SanitizerOutput::Refused(
                    SanitizerRefusal::ConcurrentRunActive,
                ));
            }
            RuntimeState::Holding { .. } | RuntimeState::Held => {
                self.emit(SanitizerOutput::Refused(SanitizerRefusal::SanitizerHeld));
            }
            RuntimeState::Closed => {
                self.emit(SanitizerOutput::Refused(SanitizerRefusal::SanitizerClosed));
            }
        }
    }

    fn step_finish_run(&mut self, passed: bool, published: bool)
        requires
            old(self).spec_inv(),
        ensures
            final(self).spec_inv(),
            Self::spec_transition(
                *old(self),
                *final(self),
                SanitizerInput::FinishRun { passed, published },
            ),
    {
        if matches!(self.early_status, EarlyStatus::Running) {
            self.emit(SanitizerOutput::Refused(
                SanitizerRefusal::InvalidTransition,
            ));
            return;
        }
        match self.runtime {
            RuntimeState::Running { kind, .. } => {
                if matches!(kind, RunKind::Succeed) && passed {
                    self.target_sanitized = true;
                }
                if published {
                    self.published = true;
                }
                self.runtime = RuntimeState::Idle;
                self.emit(SanitizerOutput::RunFinished);
            }
            RuntimeState::Holding { kind, .. } => {
                if matches!(kind, RunKind::Succeed) && passed {
                    self.target_sanitized = true;
                }
                if published {
                    self.published = true;
                }
                self.runtime = RuntimeState::Held;
                self.emit(SanitizerOutput::RunFinished);
                self.emit(SanitizerOutput::HoldComplete);
            }
            RuntimeState::Idle | RuntimeState::Held | RuntimeState::Closed => {
                self.emit(SanitizerOutput::Refused(
                    SanitizerRefusal::InvalidTransition,
                ));
            }
        }
    }

    fn step_request_hold(&mut self)
        requires
            old(self).spec_inv(),
        ensures
            final(self).spec_inv(),
            Self::spec_transition(*old(self), *final(self), SanitizerInput::RequestHold),
    {
        match self.runtime {
            RuntimeState::Idle | RuntimeState::Held => {
                self.runtime = RuntimeState::Held;
                self.emit(SanitizerOutput::HoldComplete);
            }
            RuntimeState::Running { kind, generation }
            | RuntimeState::Holding { kind, generation } => {
                self.runtime = RuntimeState::Holding { kind, generation };
                self.emit(SanitizerOutput::HoldWaitActiveRun);
            }
            RuntimeState::Closed => {
                self.emit(SanitizerOutput::HoldComplete);
            }
        }
    }

    fn step_release_hold(&mut self)
        requires
            old(self).spec_inv(),
        ensures
            final(self).spec_inv(),
            Self::spec_transition(*old(self), *final(self), SanitizerInput::ReleaseHold),
    {
        match self.runtime {
            RuntimeState::Held => {
                self.runtime = RuntimeState::Idle;
                self.emit(SanitizerOutput::HoldReleased);
            }
            RuntimeState::Holding { kind, generation } => {
                self.runtime = RuntimeState::Running { kind, generation };
                self.emit(SanitizerOutput::HoldReleased);
            }
            RuntimeState::Idle | RuntimeState::Running { .. } | RuntimeState::Closed => {
                self.emit(SanitizerOutput::HoldReleased);
            }
        }
    }
}

impl Machine for SanitizerMachine {
    type Input = SanitizerInput;
    type Output = SanitizerOutput;

    closed spec fn inv(&self) -> bool {
        self.spec_inv()
    }

    closed spec fn spec_step(pre: Self, post: Self, input: Self::Input) -> bool {
        Self::spec_transition(pre, post, input)
    }

    fn take(&mut self, input: Self::Input) {
        match input {
            SanitizerInput::WeightsPublished => {
                if matches!(self.startup_phase, StartupPhase::LoadingWeights) {
                    self.startup_phase = StartupPhase::WeightsPublished;
                } else {
                    self.emit(SanitizerOutput::Refused(
                        SanitizerRefusal::InvalidTransition,
                    ));
                }
            }
            SanitizerInput::BeginEarlySanitizer => self.step_begin_early(),
            SanitizerInput::FinishEarlySanitizer { passed, published } => {
                self.step_finish_early(passed, published);
            }
            SanitizerInput::BeginSettleWarm => self.step_begin_settle_warm(),
            SanitizerInput::MarkParked => self.step_mark_parked(),
            SanitizerInput::BeginRun { kind, generation } => {
                self.step_begin_run(kind, generation);
            }
            SanitizerInput::FinishRun { passed, published } => {
                self.step_finish_run(passed, published);
            }
            SanitizerInput::RequestHold => self.step_request_hold(),
            SanitizerInput::ReleaseHold => self.step_release_hold(),
            SanitizerInput::BeginResolve { generation } => {
                if matches!(self.runtime, RuntimeState::Closed) {
                    self.emit(SanitizerOutput::Refused(SanitizerRefusal::SanitizerClosed));
                } else if self.resolving.is_some() {
                    self.emit(SanitizerOutput::Refused(
                        SanitizerRefusal::GenerationResolving,
                    ));
                } else {
                    self.resolving = Some(generation);
                }
            }
            SanitizerInput::FinishResolve { generation } => {
                if self.resolving == Some(generation) {
                    self.resolving = None;
                }
            }
            SanitizerInput::Close => {
                if matches!(self.early_status, EarlyStatus::Running) {
                    self.early_status = EarlyStatus::Refused;
                }
                self.runtime = RuntimeState::Closed;
                self.emit(SanitizerOutput::Closed);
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
    fn cold_start_refuses_early_sanitizer_and_parks_without_comparison() {
        let mut m = SanitizerMachine::new(StartKind::ColdStart);
        m.take(SanitizerInput::WeightsPublished);
        assert_eq!(drain(&mut m), vec![]);

        m.take(SanitizerInput::BeginEarlySanitizer);
        assert_eq!(
            drain(&mut m),
            vec![SanitizerOutput::Refused(
                SanitizerRefusal::ColdStartCannotSpawnEarly
            )]
        );
        assert!(!m.child_live());

        m.take(SanitizerInput::BeginSettleWarm);
        assert_eq!(drain(&mut m), vec![SanitizerOutput::SettleWarmAllowed]);
        m.take(SanitizerInput::MarkParked);
        assert_eq!(drain(&mut m), vec![SanitizerOutput::ParkedAllowed]);
    }

    #[test]
    fn early_sanitizer_requires_published_weights_and_teardown_before_settle_warm() {
        let mut m = SanitizerMachine::new(StartKind::EpochTarget {
            early_eligible: true,
            comparison_required: true,
        });
        // Before weights publish: refused.
        m.take(SanitizerInput::BeginEarlySanitizer);
        assert_eq!(
            drain(&mut m),
            vec![SanitizerOutput::Refused(
                SanitizerRefusal::WeightsNotPublished
            )]
        );

        m.take(SanitizerInput::WeightsPublished);
        m.take(SanitizerInput::BeginEarlySanitizer);
        assert_eq!(drain(&mut m), vec![SanitizerOutput::EarlyStarted]);
        assert!(m.child_live());

        // Settle warm refused while early child is live.
        m.take(SanitizerInput::BeginSettleWarm);
        assert_eq!(
            drain(&mut m),
            vec![SanitizerOutput::Refused(
                SanitizerRefusal::EarlyStillRunning
            )]
        );

        // Concurrent run refused while early child is live.
        m.take(SanitizerInput::BeginRun {
            kind: RunKind::Verify,
            generation: 2,
        });
        assert_eq!(
            drain(&mut m),
            vec![SanitizerOutput::Refused(
                SanitizerRefusal::ConcurrentRunActive
            )]
        );

        // Finish early -> settle_warm -> park succeeds.
        m.take(SanitizerInput::FinishEarlySanitizer {
            passed: true,
            published: true,
        });
        assert_eq!(
            drain(&mut m),
            vec![SanitizerOutput::EarlyFinished { passed: true }]
        );
        assert!(!m.child_live());
        assert!(m.has_published());

        m.take(SanitizerInput::BeginSettleWarm);
        assert_eq!(drain(&mut m), vec![SanitizerOutput::SettleWarmAllowed]);
        m.take(SanitizerInput::MarkParked);
        assert_eq!(drain(&mut m), vec![SanitizerOutput::ParkedAllowed]);
    }

    #[test]
    fn unsanitized_epoch_target_cannot_park() {
        let mut m = SanitizerMachine::new(StartKind::EpochTarget {
            early_eligible: false,
            comparison_required: true,
        });
        m.take(SanitizerInput::WeightsPublished);
        m.take(SanitizerInput::BeginSettleWarm);
        assert_eq!(drain(&mut m), vec![SanitizerOutput::SettleWarmAllowed]);

        m.take(SanitizerInput::MarkParked);
        assert_eq!(
            drain(&mut m),
            vec![SanitizerOutput::Refused(
                SanitizerRefusal::UnsanitizedTarget
            )]
        );

        // Serial post-start succeed passes -> now MarkParked succeeds.
        m.take(SanitizerInput::BeginRun {
            kind: RunKind::Succeed,
            generation: 0,
        });
        assert_eq!(
            drain(&mut m),
            vec![SanitizerOutput::RunStarted {
                kind: RunKind::Succeed,
                generation: 0,
            }]
        );
        m.take(SanitizerInput::FinishRun {
            passed: true,
            published: true,
        });
        assert_eq!(drain(&mut m), vec![SanitizerOutput::RunFinished]);

        m.take(SanitizerInput::MarkParked);
        assert_eq!(drain(&mut m), vec![SanitizerOutput::ParkedAllowed]);
    }

    #[test]
    fn hold_blocks_new_runs_and_waits_for_active_child() {
        let mut m = SanitizerMachine::new_serving();
        m.take(SanitizerInput::BeginRun {
            kind: RunKind::Verify,
            generation: 2,
        });
        assert_eq!(
            drain(&mut m),
            vec![SanitizerOutput::RunStarted {
                kind: RunKind::Verify,
                generation: 2,
            }]
        );

        m.take(SanitizerInput::RequestHold);
        assert_eq!(drain(&mut m), vec![SanitizerOutput::HoldWaitActiveRun]);
        assert!(m.is_held());

        m.take(SanitizerInput::BeginRun {
            kind: RunKind::Verify,
            generation: 3,
        });
        assert_eq!(
            drain(&mut m),
            vec![SanitizerOutput::Refused(SanitizerRefusal::SanitizerHeld)]
        );

        m.take(SanitizerInput::FinishRun {
            passed: true,
            published: true,
        });
        assert_eq!(
            drain(&mut m),
            vec![SanitizerOutput::RunFinished, SanitizerOutput::HoldComplete]
        );
        assert!(!m.child_live());
        assert!(m.is_held());

        // Still held: new runs refused until ReleaseHold.
        m.take(SanitizerInput::BeginRun {
            kind: RunKind::Verify,
            generation: 3,
        });
        assert_eq!(
            drain(&mut m),
            vec![SanitizerOutput::Refused(SanitizerRefusal::SanitizerHeld)]
        );

        m.take(SanitizerInput::ReleaseHold);
        assert_eq!(drain(&mut m), vec![SanitizerOutput::HoldReleased]);
        assert!(!m.is_held());

        m.take(SanitizerInput::BeginRun {
            kind: RunKind::Verify,
            generation: 3,
        });
        assert_eq!(
            drain(&mut m),
            vec![SanitizerOutput::RunStarted {
                kind: RunKind::Verify,
                generation: 3,
            }]
        );
    }

    #[test]
    fn lazy_calibration_skip_requires_exact_zero_and_all_hard_gates() {
        let base = ReplayTallySummary {
            rows: 8,
            d_max_zero: true,
            d_mean_zero: true,
            flips: 0,
            poison_tampered_bytes: 0,
            non_finite_rows: 0,
            suite_mismatch: false,
            reordered: false,
        };
        assert!(may_skip_calibration(&base));
        assert!(!may_skip_calibration(&ReplayTallySummary {
            d_max_zero: false,
            ..base
        }));
        assert!(!may_skip_calibration(&ReplayTallySummary {
            d_mean_zero: false,
            ..base
        }));
        assert!(!may_skip_calibration(&ReplayTallySummary {
            flips: 1,
            ..base
        }));
        assert!(!may_skip_calibration(&ReplayTallySummary {
            poison_tampered_bytes: 4,
            ..base
        }));
        assert!(!may_skip_calibration(&ReplayTallySummary {
            non_finite_rows: 1,
            ..base
        }));
        assert!(!may_skip_calibration(&ReplayTallySummary {
            suite_mismatch: true,
            ..base
        }));
        assert!(!may_skip_calibration(&ReplayTallySummary {
            reordered: true,
            ..base
        }));
        assert!(!may_skip_calibration(&ReplayTallySummary {
            rows: 0,
            ..base
        }));
    }

    #[test]
    fn begin_run_mark_parked_and_resolve_enforce_startup_and_runtime_guards() {
        // LoadingWeights rejects Succeed and Publish; ColdStart rejects Succeed even after weights.
        let mut cold = SanitizerMachine::new(StartKind::ColdStart);
        cold.take(SanitizerInput::BeginRun {
            kind: RunKind::Publish,
            generation: 0,
        });
        assert_eq!(
            drain(&mut cold),
            vec![SanitizerOutput::Refused(
                SanitizerRefusal::WeightsNotPublished
            )]
        );
        cold.take(SanitizerInput::WeightsPublished);
        cold.take(SanitizerInput::BeginRun {
            kind: RunKind::Succeed,
            generation: 0,
        });
        assert_eq!(
            drain(&mut cold),
            vec![SanitizerOutput::Refused(
                SanitizerRefusal::InvalidTransition
            )]
        );

        // MarkParked rejects while an on-demand child is live.
        let mut target = SanitizerMachine::new(StartKind::EpochTarget {
            early_eligible: false,
            comparison_required: false,
        });
        target.take(SanitizerInput::WeightsPublished);
        target.take(SanitizerInput::BeginSettleWarm);
        assert_eq!(drain(&mut target), vec![SanitizerOutput::SettleWarmAllowed]);
        target.take(SanitizerInput::BeginRun {
            kind: RunKind::Verify,
            generation: 1,
        });
        assert_eq!(
            drain(&mut target),
            vec![SanitizerOutput::RunStarted {
                kind: RunKind::Verify,
                generation: 1,
            }]
        );
        target.take(SanitizerInput::MarkParked);
        assert_eq!(
            drain(&mut target),
            vec![SanitizerOutput::Refused(
                SanitizerRefusal::ConcurrentRunActive
            )]
        );
        target.take(SanitizerInput::FinishRun {
            passed: true,
            published: false,
        });
        assert_eq!(drain(&mut target), vec![SanitizerOutput::RunFinished]);
        target.take(SanitizerInput::MarkParked);
        assert_eq!(drain(&mut target), vec![SanitizerOutput::ParkedAllowed]);

        // Steady-state serving machine does not masquerade as ColdStart and rejects startup-only
        // early sanitizer and Succeed transitions.
        let mut serving = SanitizerMachine::new_serving();
        assert_eq!(serving.start_kind(), None);
        assert_eq!(serving.startup_phase(), StartupPhase::Parked);
        serving.take(SanitizerInput::BeginEarlySanitizer);
        assert_eq!(
            drain(&mut serving),
            vec![SanitizerOutput::Refused(
                SanitizerRefusal::InvalidTransition
            )]
        );
        serving.take(SanitizerInput::BeginRun {
            kind: RunKind::Succeed,
            generation: 0,
        });
        assert_eq!(
            drain(&mut serving),
            vec![SanitizerOutput::Refused(
                SanitizerRefusal::InvalidTransition
            )]
        );

        // BeginResolve rejects re-entry and Closed runtime.
        target.take(SanitizerInput::BeginResolve { generation: 2 });
        assert_eq!(drain(&mut target), vec![]);
        target.take(SanitizerInput::BeginResolve { generation: 3 });
        assert_eq!(
            drain(&mut target),
            vec![SanitizerOutput::Refused(
                SanitizerRefusal::GenerationResolving
            )]
        );
        target.take(SanitizerInput::FinishResolve { generation: 2 });
        target.take(SanitizerInput::Close);
        assert_eq!(drain(&mut target), vec![SanitizerOutput::Closed]);
        target.take(SanitizerInput::BeginResolve { generation: 4 });
        assert_eq!(
            drain(&mut target),
            vec![SanitizerOutput::Refused(SanitizerRefusal::SanitizerClosed)]
        );
    }
}

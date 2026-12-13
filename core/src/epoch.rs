//! Verified engine-process control state machine (`EpochControl`).
//!
//! Unifies an engine process's lifecycle, generation/program update transitions,
//! promotion/drain generation gating, KV cache growth coordination, predecessor
//! retirement relist tracking, and prepared-expert room accounting inside a
//! single formally verified [`Machine`] with private fields and private
//! mutation helpers.
//!
//! Every transition enters exclusively through [`Machine::take`], emits
//! deterministic directives through [`Machine::next`], preserves the inductive
//! invariant [`EpochControl::inv`], and refines its 1-to-1 specification
//! relation [`EpochControl::spec_step`].

use vstd::prelude::*;

use crate::collections::{DenseMap, FifoQueue};
use crate::machine::Machine;
use crate::updater::FIRST_GENERATION;

verus! {

/// Where an engine process is in its lifecycle.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Lifecycle {
    /// Loading ranks, opening storage sessions, resolving modules, and capturing graphs.
    Starting,
    /// Executing and admitting nothing, with storage mapped and graphs captured.
    Parked,
    /// Admitting and executing requests.
    Serving,
    /// Admitting nothing more, handing back new arrivals, and stepping in-flight requests until
    /// each finishes or migrates.
    Draining,
    /// Orderly shutdown completed or in teardown.
    Stopped,
    /// Failed and serves nothing more.
    Failed,
}

/// What an engine does with a submitted request in its current [`Lifecycle`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Admission {
    /// Admit the request for execution.
    Admit,
    /// Return the request unadmitted as a drain migration so the daemon routes it elsewhere.
    HandBack,
    /// Refuse because the engine is still starting and serves nothing yet.
    RefuseStarting,
    /// Refuse because the engine stopped or failed and serves nothing more.
    RefuseEnded,
}

/// Where a serving engine's generation or host-program update is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Update {
    /// One generation executes and no update is in flight.
    Steady,
    /// Generation `.0` is being verified, resolved, and staged beside serving.
    Preparing(u64),
    /// Generation `.0` is staged and ready to switch; the previous generation still executes.
    Prepared(u64),
    /// Generation `.0` executes (or its switch is queued) while the previous generation is kept.
    Trial(u64),
    /// Generation `.0` is committed and its commit job is releasing the kept generation.
    Committing(u64),
    /// A host-program hot swap is queued or running; no generation prepare or second swap may
    /// interleave until it finishes.
    Program,
}

/// Source trigger entering the unified KV-cache growth state machine.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GrowKind {
    /// `Command::Grow`, `Promote { grow }`, post-update, or kept growth: cancels active reclaim
    /// bounds and closes switch-time host regions before growing.
    Epoch,
    /// `Event::LiftReclaim` finished solo host check: joins growth without disturbing sibling GPUs.
    ReclaimLifted,
    /// Admin `ResizeCache { Grow }` expecting an `Operated` reply.
    Operated,
}

/// Why a `Prepare` command was refused.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PrepareRefusal {
    NotServing(Lifecycle),
    ProgramInFlight,
    UpdateInFlight(Update),
    GenerationNotAbove { given: u64, numbered: u64 },
    GenerationOverflow { numbered: u64 },
}

/// Why a `Switch` command was refused.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SwitchRefusal {
    NotServing { generation: u64, lifecycle: Lifecycle },
    WrongPrepared { generation: u64, prepared: u64 },
    StillPreparing { generation: u64, preparing: u64 },
    NothingPrepared { generation: u64 },
}

/// Why a `Commit` command did not start a commit job.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CommitRefusal {
    AlreadySteady,
    ProgramInFlight { executing: u64 },
    NotOnTrial { generation: u64, executing: u64 },
}

/// Why a `Rollback` command did not start a rollback or discard.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RollbackRefusal {
    DrainingTrial { generation: u64 },
    NothingToRollBack,
}

/// Why an `ApplyProgram` command was refused.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ProgramRefusal {
    Draining,
    ProgramInFlight,
    UpdateInFlight,
}

/// Every control input reaching [`EpochControl`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum EpochInput {
    /// Rank startup finished and installed the engine (with optional predecessor epoch to relist).
    EngineStarted { relist_predecessor: Option<u64> },
    /// Pre-park promotion readiness (`epoch::ready_promotion`) succeeded.
    MarkReadied,
    /// Startup ends parked beside a serving predecessor or as a standby.
    Park,
    /// Cold-start startup opens admission directly without parking.
    BeginOpenAdmission,
    /// `Command::Promote { grow }`.
    Promote { grow: bool },
    /// `open_admission` job for `promote_gen` finished on `Lane::Serial`.
    AdmissionOpened { promote_gen: u64, ok: bool },
    /// `Command::Drain { epoch }`.
    Drain { epoch: u64 },
    /// Drain `drain_gen` for `epoch` finished every scheduler wait and switch-host detach.
    Drained { epoch: u64, drain_gen: u64 },
    /// Orderly shutdown entered teardown.
    Stop,
    /// Process-fatal or epoch-fatal failure occurred.
    Fail,
    /// `Command::Prepare { update, generation }`.
    Prepare { update: u64, given_generation: u64 },
    /// Preparation of `(generation, update)` finished (`ok == true`) or failed (`ok == false`).
    PrepareFinished { generation: u64, update: u64, ok: bool },
    /// `Command::Switch { generation, update }`.
    Switch { generation: u64, update: u64 },
    /// Switch to `generation` finished (`ok == true`) or failed (`ok == false`).
    SwitchFinished { generation: u64, ok: bool },
    /// `Command::Commit { update }`.
    Commit { update: u64 },
    /// Commit job for `generation` finished (`ok == true`) or failed (`ok == false`).
    CommitFinished { generation: u64, ok: bool },
    /// `Command::Rollback { update }`.
    Rollback { update: u64 },
    /// Non-fatal fault during a trial (`generation == None` for batch/schedule faults,
    /// `Some(g)` for background bucket-switch failure of generation `g`).
    FaultOnTrial { generation: Option<u64> },
    /// Rollback job (or commit-turned-rollback job) finished.
    RollbackFinished { update: u64, ok: bool },
    /// `ApplyProgram` / `install_program` attempts to occupy `Update::Program`.
    BeginProgram,
    /// Host-program swap finished (installed, declined, or failed).
    EndProgram,
    /// Begins preparing a replaced host program for undo swap; bumps the change counter.
    BeginKeepProgram,
    /// Request to grow KV cache regions.
    RequestGrow {
        kind: GrowKind,
        reclaim_active: bool,
        has_session: bool,
    },
    /// Apply any deferred `growth_pending` after promotion or program update completion.
    ApplyKeptGrow {
        reclaim_active: bool,
        has_session: bool,
    },
    /// `Event::LiftReclaim` arrived on the control thread; decides whether to keep deferred grow
    /// or dispatch `operations::reclaim::lift_reclaim`.
    ReclaimLifted,
    /// Incremental grow round completed with more work pending.
    GrowRoundContinue {
        predecessor_retired: bool,
        consumed_retrigger_gen: u64,
        reclaim_active: bool,
    },
    /// Incremental grow chain finished or failed.
    GrowFinished {
        predecessor_retired: bool,
        ok: bool,
        reclaim_active: bool,
        has_session: bool,
    },
    /// Predecessor epoch storage was confirmed retired.
    PredecessorRetired { predecessor: u64 },
    /// Records per-GPU bytes reported by `PrepareExperts` (replaces previous table).
    RecordPreparedExperts(Vec<([u8; 16], u64)>),
    /// Takes and clears prepared expert bytes for `StartExperts`.
    TakePreparedExperts,
    /// Clears prepared expert bytes (`AbortExperts` / `CommitExperts`).
    ClearPreparedExperts,
}

/// Every directive emitted by [`EpochControl`] to the engine control loop.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum EpochOutput {
    /// Input was stale or a valid no-op in the current state.
    Ignored,
    /// `EngineStarted` was accepted while `Starting`.
    StartAccepted,
    /// Engine entered `Parked`.
    Parked { generation: u64 },
    /// Engine must dispatch `open_admission` on `Lane::Serial` with `(promote_gen, readied)`.
    OpenAdmission { promote_gen: u64, readied: bool },
    /// `Promote` arrived while already `Serving`; re-acknowledge `Serving`.
    AlreadyServing { generation: u64 },
    /// `Promote` was refused in `lifecycle`.
    PromoteRefused { lifecycle: Lifecycle },
    /// `open_admission` completed and the engine is now `Serving`.
    Serving {
        generation: u64,
        relist_predecessor: Option<u64>,
        has_kept_grow: bool,
    },
    /// `open_admission` failed (caller should fail the epoch with `FaultKind::Promote`).
    OpenAdmissionFailed,
    /// Engine entered `Draining` under `drain_gen`; discard `discarded_generation` if `Some`.
    StartDrain {
        epoch: u64,
        drain_gen: u64,
        discarded_generation: Option<u64>,
    },
    /// Duplicate `Drain` while already `Draining`; drain in flight responds.
    DrainAlreadyInFlight,
    /// `Drain` on an already `Parked` engine; respond `Drained(epoch)` at once.
    AlreadyDrained { epoch: u64 },
    /// `Drain` was refused in `lifecycle`.
    DrainRefused { lifecycle: Lifecycle },
    /// Active drain completed and engine is now `Parked`.
    Drained { epoch: u64 },
    /// Engine entered `Stopped`.
    Stopped,
    /// Engine entered `Failed`.
    Failed,
    /// Engine was already `Failed`.
    AlreadyFailed,
    /// Newer `Prepare` discarded a stale `Preparing`/`Prepared` generation from `old_update`.
    DiscardSuperseded {
        generation: u64,
        old_update: u64,
        next_update: u64,
    },
    /// Newer `Prepare` superseded a `Trial` from `update`; commit that trial first.
    CommitSupersededTrial {
        generation: u64,
        kept: u64,
        update: u64,
        next_update: u64,
    },
    /// `Prepare` waits for an in-flight `Committing(committing)`; store its payload.
    DeferPrepare {
        committing: u64,
        update: u64,
        replaced_update: Option<u64>,
    },
    /// `Prepare` accepted; begin preparing `(generation, update)` and drop any kept program.
    StartPrepare { generation: u64, update: u64 },
    /// `Prepare` refused with `reason`.
    PrepareRefused { update: u64, reason: PrepareRefusal },
    /// Preparation of `(generation, update)` succeeded and is now `Prepared(generation)`.
    Prepared { generation: u64, update: u64 },
    /// Preparation of `(generation, update)` failed; discard and report `PrepareFailed`.
    PrepareFailed { generation: u64, update: u64 },
    /// Preparation result is stale (update superseded, rolled back, or drained); discard silently.
    DiscardStalePrepare { generation: u64 },
    /// `Switch` accepted; engine is now `Trial(generation)`.
    StartSwitch { generation: u64, update: u64 },
    /// `Switch` refused with `reason`.
    SwitchRefused {
        generation: u64,
        update: u64,
        reason: SwitchRefusal,
    },
    /// Switch to `generation` succeeded.
    Switched {
        generation: u64,
        kept: u64,
        update: u64,
    },
    /// Switch to `generation` failed; discard and optionally report `RolledBack`.
    SwitchFailed {
        generation: u64,
        report_rollback: bool,
    },
    /// `Commit` accepted; engine is now `Committing(generation)`.
    StartCommit {
        generation: u64,
        kept: u64,
        update: u64,
    },
    /// Duplicate `Commit` while already `Committing`.
    CommitAlreadyInFlight,
    /// `Commit` did not start a commit job; respond immediately according to `reason`.
    CommitRefused { update: u64, reason: CommitRefusal },
    /// Commit ended and engine returned to `Steady`; resume waiting prepare if `Some`.
    CommitEnded {
        generation: u64,
        ok: bool,
        update: u64,
        resume_waiting_prepare: Option<u64>,
    },
    /// `Rollback` dropped the waiting `Prepare` for `update`.
    DropWaitingPrepare { update: u64 },
    /// `Rollback` or trial fault accepted; roll back or discard `generation`.
    StartRollback {
        generation: u64,
        kept: u64,
        executed: bool,
        update: u64,
    },
    /// `Rollback` did not start a rollback; respond immediately according to `reason`.
    RollbackRefused { update: u64, reason: RollbackRefusal },
    /// Rollback finished; if it ended a `Committing` trial, resume waiting prepare if `Some`.
    RollbackEnded {
        left: u64,
        kept: u64,
        update: u64,
        ok: bool,
        resume_waiting_prepare: Option<u64>,
    },
    /// `ApplyProgram` accepted; engine is now `Update::Program`.
    ProgramStarted,
    /// `ApplyProgram` refused with `reason`.
    ProgramRefused(ProgramRefusal),
    /// `Update::Program` ended and engine returned to `Update::Steady`.
    ProgramEnded { had_pending_grow: bool },
    /// Monotonic change token for an asynchronous `keep_program` task.
    KeepProgramToken { changes: u64 },
    /// Admin `ResizeCache { Grow }` refused because engine is draining.
    GrowRefusedDraining,
    /// Growth deferred (`growth_pending = true`); `reply_ok` tells whether an admin caller
    /// receives an immediate `Ok(None)` reply.
    GrowDeferred { reply_ok: bool },
    /// Growth requested while no storage session exists (still clears reclaim if `clear_reclaim`).
    GrowNoSession { clear_reclaim: bool },
    /// Growth requested while a grow chain is already in flight; update atomic retrigger token.
    RetriggerGrow {
        clear_reclaim: bool,
        retrigger_gen: u64,
    },
    /// Start a new incremental grow chain on `Lane::Serial`.
    StartGrow {
        clear_reclaim: bool,
        relist_predecessor: Option<u64>,
    },
    /// `Event::LiftReclaim` may dispatch `operations::reclaim::lift_reclaim` on `Lane::Serial`.
    DispatchLiftReclaim,
    /// Continue the active grow chain with the next round.
    ContinueGrow { relist_predecessor: Option<u64> },
    /// Stop the active grow chain early (lifecycle, update, or reclaim intervened).
    StopGrow { clear_growing: bool },
    /// Active grow chain finished (`failed == false`) or errored (`failed == true`).
    /// When `restart_grow` is `Some(relist)`, a retriggered chain starts immediately.
    GrowEnded {
        failed: bool,
        restart_grow: Option<Option<u64>>,
    },
    /// Prepared expert allocations table updated.
    PreparedExpertsUpdated,
    /// Prepared expert allocations taken and cleared.
    PreparedExpertsTaken(Vec<([u8; 16], u64)>),
}

/// Pure spec mapping [`Lifecycle`] to [`Admission`].
pub open spec fn spec_admission(lifecycle: Lifecycle) -> Admission {
    match lifecycle {
        Lifecycle::Serving => Admission::Admit,
        Lifecycle::Draining | Lifecycle::Parked => Admission::HandBack,
        Lifecycle::Starting => Admission::RefuseStarting,
        Lifecycle::Stopped | Lifecycle::Failed => Admission::RefuseEnded,
    }
}

/// Pure spec: whether `update` holds a generation number within `[FIRST_GENERATION, numbered]`.
pub open spec fn spec_update_gen_bounded(update: Update, numbered: u64) -> bool {
    match update {
        Update::Preparing(g)
        | Update::Prepared(g)
        | Update::Trial(g)
        | Update::Committing(g) => FIRST_GENERATION <= g && g <= numbered,
        Update::Steady | Update::Program => true,
    }
}

fn lifecycle_eq(a: Lifecycle, b: Lifecycle) -> (res: bool)
    ensures
        res <==> (a == b),
{
    match (a, b) {
        (Lifecycle::Starting, Lifecycle::Starting)
        | (Lifecycle::Parked, Lifecycle::Parked)
        | (Lifecycle::Serving, Lifecycle::Serving)
        | (Lifecycle::Draining, Lifecycle::Draining)
        | (Lifecycle::Stopped, Lifecycle::Stopped)
        | (Lifecycle::Failed, Lifecycle::Failed) => true,
        _ => false,
    }
}

fn update_eq(a: Update, b: Update) -> (res: bool)
    ensures
        res <==> (a == b),
{
    match (a, b) {
        (Update::Steady, Update::Steady) | (Update::Program, Update::Program) => true,
        (Update::Preparing(x), Update::Preparing(y))
        | (Update::Prepared(x), Update::Prepared(y))
        | (Update::Trial(x), Update::Trial(y))
        | (Update::Committing(x), Update::Committing(y)) => x == y,
        _ => false,
    }
}

/// Authoritative, Verus-verified control state machine for one engine process epoch.
#[derive(Clone, Debug)]
pub struct EpochControl {
    lifecycle: Lifecycle,
    promoting: bool,
    promote_gen: u64,
    drain_gen: u64,
    readied: bool,
    update: Update,
    generation: u64,
    numbered: u64,
    updating: u64,
    kept: Option<u64>,
    waiting_prepare: Option<u64>,
    changes: u64,
    growth_pending: bool,
    growth_in_flight: bool,
    growth_retrigger: bool,
    growth_retrigger_gen: u64,
    relist_predecessor: Option<u64>,
    prepared_experts: DenseMap<[u8; 16], u64>,
    outputs: FifoQueue<EpochOutput>,
}

impl Default for EpochControl {
    fn default() -> Self {
        Self::new()
    }
}

impl EpochControl {
    pub closed spec fn spec_lifecycle(&self) -> Lifecycle {
        self.lifecycle
    }

    pub closed spec fn spec_promoting(&self) -> bool {
        self.promoting
    }

    pub closed spec fn spec_promote_gen(&self) -> u64 {
        self.promote_gen
    }

    pub closed spec fn spec_drain_gen(&self) -> u64 {
        self.drain_gen
    }

    pub closed spec fn spec_readied(&self) -> bool {
        self.readied
    }

    pub closed spec fn spec_update(&self) -> Update {
        self.update
    }

    pub closed spec fn spec_generation(&self) -> u64 {
        self.generation
    }

    pub closed spec fn spec_numbered(&self) -> u64 {
        self.numbered
    }

    pub closed spec fn spec_updating(&self) -> u64 {
        self.updating
    }

    pub closed spec fn spec_kept(&self) -> Option<u64> {
        self.kept
    }

    pub closed spec fn spec_waiting_prepare(&self) -> Option<u64> {
        self.waiting_prepare
    }

    pub closed spec fn spec_changes(&self) -> u64 {
        self.changes
    }

    pub closed spec fn spec_growth_pending(&self) -> bool {
        self.growth_pending
    }

    pub closed spec fn spec_growth_in_flight(&self) -> bool {
        self.growth_in_flight
    }

    pub closed spec fn spec_relist_predecessor(&self) -> Option<u64> {
        self.relist_predecessor
    }

    pub closed spec fn spec_prepared_experts_len(&self) -> nat {
        self.prepared_experts.keys_spec().len()
    }

    pub closed spec fn spec_outputs(&self) -> Seq<EpochOutput> {
        self.outputs.view()
    }

    /// Creates a new [`EpochControl`] in `Lifecycle::Starting`, `Update::Steady`, at
    /// [`FIRST_GENERATION`].
    pub fn new() -> (res: Self)
        ensures
            res.inv(),
            res.spec_lifecycle() == Lifecycle::Starting,
            res.spec_update() == Update::Steady,
            res.spec_generation() == FIRST_GENERATION,
            res.spec_numbered() == FIRST_GENERATION,
            res.spec_outputs().len() == 0,
    {
        Self {
            lifecycle: Lifecycle::Starting,
            promoting: false,
            promote_gen: 0,
            drain_gen: 0,
            readied: false,
            update: Update::Steady,
            generation: FIRST_GENERATION,
            numbered: FIRST_GENERATION,
            updating: 0,
            kept: None,
            waiting_prepare: None,
            changes: 0,
            growth_pending: false,
            growth_in_flight: false,
            growth_retrigger: false,
            growth_retrigger_gen: 0,
            relist_predecessor: None,
            prepared_experts: DenseMap::new(),
            outputs: FifoQueue::new(),
        }
    }

    // ------------------------------------------------------------------------
    // Read-only queries (public contract)
    // ------------------------------------------------------------------------

    /// Current engine lifecycle state.
    pub fn lifecycle(&self) -> (res: Lifecycle)
        ensures
            res == self.spec_lifecycle(),
    {
        self.lifecycle
    }

    /// What the engine does with a submitted request in its current lifecycle state.
    pub fn admission(&self) -> (res: Admission)
        ensures
            res == spec_admission(self.spec_lifecycle()),
    {
        match self.lifecycle {
            Lifecycle::Serving => Admission::Admit,
            Lifecycle::Draining | Lifecycle::Parked => Admission::HandBack,
            Lifecycle::Starting => Admission::RefuseStarting,
            Lifecycle::Stopped | Lifecycle::Failed => Admission::RefuseEnded,
        }
    }

    /// Whether jobs that pause schedulers at a batch boundary are refused (the engine is draining).
    pub fn is_boundary_blocked(&self) -> (res: bool)
        ensures
            res == (self.spec_lifecycle() == Lifecycle::Draining),
    {
        lifecycle_eq(self.lifecycle, Lifecycle::Draining)
    }

    /// Current generation/program update state.
    pub fn update(&self) -> (res: Update)
        ensures
            res == self.spec_update(),
    {
        self.update
    }

    /// Currently executing generation number.
    pub fn generation(&self) -> (res: u64)
        ensures
            res == self.spec_generation(),
    {
        self.generation
    }

    /// Highest generation number prepared or executed by this engine.
    pub fn numbered(&self) -> (res: u64)
        ensures
            res == self.spec_numbered(),
    {
        self.numbered
    }

    /// Daemon update tag of the active or most recent generation update.
    pub fn updating(&self) -> (res: u64)
        ensures
            res == self.spec_updating(),
    {
        self.updating
    }

    /// Generation kept for rollback during an active trial, if any.
    pub fn kept(&self) -> (res: Option<u64>)
        ensures
            res == self.spec_kept(),
    {
        self.kept
    }

    /// Whether an `open_admission` job is currently in flight on `Lane::Serial`.
    pub fn is_promoting(&self) -> (res: bool)
        ensures
            res == self.spec_promoting(),
    {
        self.promoting
    }

    /// Current monotonic promotion generation.
    pub fn promote_gen(&self) -> (res: u64)
        ensures
            res == self.spec_promote_gen(),
    {
        self.promote_gen
    }

    /// Current monotonic drain generation.
    pub fn drain_gen(&self) -> (res: u64)
        ensures
            res == self.spec_drain_gen(),
    {
        self.drain_gen
    }

    /// Whether `drain_gen` is still the active drain generation while `Lifecycle::Draining`.
    pub fn is_draining_gen(&self, drain_gen: u64) -> (res: bool)
        ensures
            res == (self.spec_lifecycle() == Lifecycle::Draining
                && self.spec_drain_gen() == drain_gen),
    {
        lifecycle_eq(self.lifecycle, Lifecycle::Draining) && self.drain_gen == drain_gen
    }

    /// Whether the first promotion can reuse the pre-park readiness work.
    pub fn is_readied(&self) -> (res: bool)
        ensures
            res == self.spec_readied(),
    {
        self.readied
    }

    /// Whether `changes` still matches the current host-program/generation change counter.
    pub fn is_current_changes(&self, changes: u64) -> (res: bool)
        ensures
            res == (self.spec_changes() == changes),
    {
        self.changes == changes
    }

    /// Update tag of a `Prepare` waiting behind an active `Committing`, if any.
    pub fn waiting_prepare(&self) -> (res: Option<u64>)
        ensures
            res == self.spec_waiting_prepare(),
    {
        self.waiting_prepare
    }

    /// Whether a deferred KV growth is queued to run once serving and steady.
    pub fn growth_pending(&self) -> (res: bool)
        ensures
            res == self.spec_growth_pending(),
    {
        self.growth_pending
    }

    /// Whether an incremental KV growth chain is currently running on `Lane::Serial`.
    pub fn growth_in_flight(&self) -> (res: bool)
        ensures
            res == self.spec_growth_in_flight(),
    {
        self.growth_in_flight
    }

    /// Predecessor epoch whose retirement triggers `Message::Relist`, if any.
    pub fn relist_predecessor(&self) -> (res: Option<u64>)
        ensures
            res == self.spec_relist_predecessor(),
    {
        self.relist_predecessor
    }

    /// Whether any prepared expert bytes are currently recorded.
    pub fn has_prepared_experts(&self) -> (res: bool)
        requires
            self.inv(),
        ensures
            res <==> self.spec_prepared_experts_len() > 0,
    {
        !self.prepared_experts.is_empty()
    }

    // ------------------------------------------------------------------------
    // Private transition helpers (only callable via `Machine::take`)
    // ------------------------------------------------------------------------

    fn emit(&mut self, output: EpochOutput)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self).lifecycle == old(self).lifecycle,
            final(self).promoting == old(self).promoting,
            final(self).promote_gen == old(self).promote_gen,
            final(self).drain_gen == old(self).drain_gen,
            final(self).readied == old(self).readied,
            final(self).update == old(self).update,
            final(self).generation == old(self).generation,
            final(self).numbered == old(self).numbered,
            final(self).updating == old(self).updating,
            final(self).kept == old(self).kept,
            final(self).waiting_prepare == old(self).waiting_prepare,
            final(self).changes == old(self).changes,
            final(self).growth_pending == old(self).growth_pending,
            final(self).growth_in_flight == old(self).growth_in_flight,
            final(self).growth_retrigger == old(self).growth_retrigger,
            final(self).growth_retrigger_gen == old(self).growth_retrigger_gen,
            final(self).relist_predecessor == old(self).relist_predecessor,
            final(self).prepared_experts.keys_spec() == old(self).prepared_experts.keys_spec(),
            final(self).prepared_experts.map_view() == old(self).prepared_experts.map_view(),
    {
        self.outputs.push_back(output);
    }

    fn begin_open_admission(&mut self)
        requires
            old(self).inv(),
            old(self).lifecycle == Lifecycle::Starting
                || old(self).lifecycle == Lifecycle::Parked
                || old(self).lifecycle == Lifecycle::Draining,
        ensures
            final(self).inv(),
            final(self).lifecycle == old(self).lifecycle,
            final(self).promoting == true,
            final(self).promote_gen == old(self).promote_gen.wrapping_add(1),
            final(self).drain_gen == old(self).drain_gen.wrapping_add(1),
            final(self).readied == false,
            final(self).update == old(self).update,
            final(self).generation == old(self).generation,
            final(self).numbered == old(self).numbered,
            final(self).updating == old(self).updating,
            final(self).kept == old(self).kept,
            final(self).waiting_prepare == old(self).waiting_prepare,
            final(self).changes == old(self).changes,
            final(self).growth_pending == old(self).growth_pending,
            final(self).growth_in_flight == old(self).growth_in_flight,
            final(self).growth_retrigger == old(self).growth_retrigger,
            final(self).growth_retrigger_gen == old(self).growth_retrigger_gen,
            final(self).relist_predecessor == old(self).relist_predecessor,
            final(self).prepared_experts.map_view() == old(self).prepared_experts.map_view(),
    {
        self.drain_gen = self.drain_gen.wrapping_add(1);
        self.promote_gen = self.promote_gen.wrapping_add(1);
        self.promoting = true;
        let readied = self.readied;
        self.readied = false;
        self.outputs.push_back(EpochOutput::OpenAdmission {
            promote_gen: self.promote_gen,
            readied,
        });
    }

    fn handle_engine_started(&mut self, relist_predecessor: Option<u64>)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self).lifecycle == old(self).lifecycle,
            final(self).relist_predecessor == if old(self).lifecycle == Lifecycle::Starting {
                relist_predecessor
            } else {
                old(self).relist_predecessor
            },
            final(self).update == old(self).update,
            final(self).generation == old(self).generation,
            final(self).numbered == old(self).numbered,
            final(self).kept == old(self).kept,
            final(self).waiting_prepare == old(self).waiting_prepare,
    {
        if lifecycle_eq(self.lifecycle, Lifecycle::Starting) {
            self.relist_predecessor = relist_predecessor;
            self.emit(EpochOutput::StartAccepted);
        } else {
            self.emit(EpochOutput::Ignored);
        }
    }

    fn handle_mark_readied(&mut self)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self).lifecycle == old(self).lifecycle,
            final(self).readied == if old(self).lifecycle == Lifecycle::Starting {
                true
            } else {
                old(self).readied
            },
            final(self).update == old(self).update,
            final(self).generation == old(self).generation,
            final(self).numbered == old(self).numbered,
            final(self).kept == old(self).kept,
            final(self).waiting_prepare == old(self).waiting_prepare,
    {
        if lifecycle_eq(self.lifecycle, Lifecycle::Starting) {
            self.readied = true;
        }
    }

    fn handle_park(&mut self)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self).lifecycle == if old(self).lifecycle == Lifecycle::Starting {
                Lifecycle::Parked
            } else {
                old(self).lifecycle
            },
            final(self).update == old(self).update,
            final(self).generation == old(self).generation,
            final(self).numbered == old(self).numbered,
            final(self).kept == old(self).kept,
            final(self).waiting_prepare == old(self).waiting_prepare,
    {
        if lifecycle_eq(self.lifecycle, Lifecycle::Starting) {
            self.lifecycle = Lifecycle::Parked;
            let generation = self.generation;
            self.emit(EpochOutput::Parked { generation });
        } else {
            self.emit(EpochOutput::Ignored);
        }
    }

    fn handle_begin_open_admission(&mut self)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self).lifecycle == old(self).lifecycle,
            final(self).promoting == if old(self).lifecycle == Lifecycle::Starting {
                true
            } else {
                old(self).promoting
            },
            final(self).update == old(self).update,
            final(self).generation == old(self).generation,
            final(self).numbered == old(self).numbered,
            final(self).kept == old(self).kept,
            final(self).waiting_prepare == old(self).waiting_prepare,
    {
        if lifecycle_eq(self.lifecycle, Lifecycle::Starting) && !self.promoting {
            self.begin_open_admission();
        } else {
            self.emit(EpochOutput::Ignored);
        }
    }

    fn handle_promote(&mut self, grow: bool)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self).lifecycle == old(self).lifecycle,
            final(self).update == old(self).update,
            final(self).generation == old(self).generation,
            final(self).numbered == old(self).numbered,
            final(self).kept == old(self).kept,
            final(self).waiting_prepare == old(self).waiting_prepare,
    {
        match self.lifecycle {
            Lifecycle::Parked | Lifecycle::Draining => {
                if !self.promoting {
                    self.begin_open_admission();
                }
                if grow {
                    self.growth_pending = true;
                }
            }
            Lifecycle::Serving => {
                let generation = self.generation;
                self.emit(EpochOutput::AlreadyServing { generation });
            }
            Lifecycle::Starting | Lifecycle::Stopped | Lifecycle::Failed => {
                let lifecycle = self.lifecycle;
                self.emit(EpochOutput::PromoteRefused { lifecycle });
            }
        }
    }

    fn handle_admission_opened(&mut self, promote_gen: u64, ok: bool)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            old(self).lifecycle == Lifecycle::Failed ==> final(self).lifecycle == Lifecycle::Failed,
            final(self).update == old(self).update,
            final(self).generation == old(self).generation,
            final(self).numbered == old(self).numbered,
            final(self).kept == old(self).kept,
            final(self).waiting_prepare == old(self).waiting_prepare,
    {
        if self.promote_gen != promote_gen || !self.promoting {
            self.emit(EpochOutput::Ignored);
            return;
        }
        self.promoting = false;
        if !ok {
            self.emit(EpochOutput::OpenAdmissionFailed);
            return;
        }
        match self.lifecycle {
            Lifecycle::Starting | Lifecycle::Parked | Lifecycle::Draining => {
                self.lifecycle = Lifecycle::Serving;
                self.readied = false;
                let generation = self.generation;
                let relist_predecessor = self.relist_predecessor;
                let has_kept_grow = self.growth_pending;
                self.emit(EpochOutput::Serving {
                    generation,
                    relist_predecessor,
                    has_kept_grow,
                });
            }
            Lifecycle::Serving | Lifecycle::Stopped | Lifecycle::Failed => {
                self.emit(EpochOutput::Ignored);
            }
        }
    }

    fn handle_drain(&mut self, epoch: u64)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            old(self).lifecycle == Lifecycle::Failed ==> final(self).lifecycle == Lifecycle::Failed,
            final(self).generation == old(self).generation,
            final(self).numbered == old(self).numbered,
            final(self).kept == old(self).kept,
            final(self).waiting_prepare == old(self).waiting_prepare,
    {
        let overtaking_promote = self.promoting
            && match self.lifecycle {
                Lifecycle::Parked | Lifecycle::Draining => true,
                _ => false,
            };
        let begin = if overtaking_promote {
            true
        } else {
            match self.lifecycle {
                Lifecycle::Serving => true,
                Lifecycle::Draining => {
                    self.emit(EpochOutput::DrainAlreadyInFlight);
                    false
                }
                Lifecycle::Parked => {
                    self.emit(EpochOutput::AlreadyDrained { epoch });
                    false
                }
                Lifecycle::Starting | Lifecycle::Stopped | Lifecycle::Failed => {
                    let lifecycle = self.lifecycle;
                    self.emit(EpochOutput::DrainRefused { lifecycle });
                    false
                }
            }
        };
        if !begin {
            return;
        }
        self.lifecycle = Lifecycle::Draining;
        self.readied = false;
        self.promoting = false;
        self.promote_gen = self.promote_gen.wrapping_add(1);
        self.drain_gen = self.drain_gen.wrapping_add(1);
        let discarded_generation = match self.update {
            Update::Preparing(g) | Update::Prepared(g) => {
                self.update = Update::Steady;
                Some(g)
            }
            Update::Steady | Update::Program | Update::Trial(_) | Update::Committing(_) => None,
        };
        let drain_gen = self.drain_gen;
        self.emit(EpochOutput::StartDrain {
            epoch,
            drain_gen,
            discarded_generation,
        });
    }

    fn handle_drained(&mut self, epoch: u64, drain_gen: u64)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            old(self).lifecycle == Lifecycle::Failed ==> final(self).lifecycle == Lifecycle::Failed,
            final(self).update == old(self).update,
            final(self).generation == old(self).generation,
            final(self).numbered == old(self).numbered,
            final(self).kept == old(self).kept,
            final(self).waiting_prepare == old(self).waiting_prepare,
    {
        if lifecycle_eq(self.lifecycle, Lifecycle::Draining) && self.drain_gen == drain_gen {
            self.lifecycle = Lifecycle::Parked;
            self.growth_pending = false;
            self.emit(EpochOutput::Drained { epoch });
        } else {
            self.emit(EpochOutput::Ignored);
        }
    }

    fn handle_stop(&mut self)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self).lifecycle == if old(self).lifecycle == Lifecycle::Failed {
                Lifecycle::Failed
            } else {
                Lifecycle::Stopped
            },
            final(self).update == old(self).update,
            final(self).generation == old(self).generation,
            final(self).numbered == old(self).numbered,
            final(self).kept == old(self).kept,
            final(self).waiting_prepare == old(self).waiting_prepare,
    {
        if lifecycle_eq(self.lifecycle, Lifecycle::Failed) {
            self.emit(EpochOutput::Ignored);
        } else {
            self.lifecycle = Lifecycle::Stopped;
            self.promoting = false;
            self.readied = false;
            self.growth_pending = false;
            self.growth_in_flight = false;
            self.growth_retrigger = false;
            self.emit(EpochOutput::Stopped);
        }
    }

    fn handle_fail(&mut self)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self).lifecycle == Lifecycle::Failed,
            final(self).update == old(self).update,
            final(self).generation == old(self).generation,
            final(self).numbered == old(self).numbered,
            final(self).kept == old(self).kept,
            final(self).waiting_prepare == old(self).waiting_prepare,
    {
        if lifecycle_eq(self.lifecycle, Lifecycle::Failed) {
            self.emit(EpochOutput::AlreadyFailed);
        } else {
            self.lifecycle = Lifecycle::Failed;
            self.promoting = false;
            self.readied = false;
            self.growth_pending = false;
            self.growth_in_flight = false;
            self.growth_retrigger = false;
            self.emit(EpochOutput::Failed);
        }
    }

    fn handle_prepare(&mut self, update: u64, given_generation: u64)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self).lifecycle == old(self).lifecycle,
            final(self).generation == old(self).generation,
            final(self).numbered >= old(self).numbered,
            final(self).kept == old(self).kept,
    {
        // Step 1: Supersede any stale update left by an earlier update number.
        if update > self.updating {
            match self.update {
                Update::Preparing(stale) | Update::Prepared(stale) => {
                    let old_update = self.updating;
                    self.update = Update::Steady;
                    self.emit(EpochOutput::DiscardSuperseded {
                        generation: stale,
                        old_update,
                        next_update: update,
                    });
                }
                Update::Trial(trial_gen) => {
                    let old_update = self.updating;
                    let kept = match self.kept {
                        Some(k) => k,
                        None => self.generation,
                    };
                    self.update = Update::Committing(trial_gen);
                    let replaced_update = self.waiting_prepare;
                    self.waiting_prepare = Some(update);
                    self.emit(EpochOutput::CommitSupersededTrial {
                        generation: trial_gen,
                        kept,
                        update: old_update,
                        next_update: update,
                    });
                    self.emit(EpochOutput::DeferPrepare {
                        committing: trial_gen,
                        update,
                        replaced_update,
                    });
                    return;
                }
                Update::Steady | Update::Program | Update::Committing(_) => {}
            }
        }

        // Step 2: Defer behind an active commit.
        if let Update::Committing(committing) = self.update {
            let replaced_update = self.waiting_prepare;
            self.waiting_prepare = Some(update);
            self.emit(EpochOutput::DeferPrepare {
                committing,
                update,
                replaced_update,
            });
            return;
        }

        // Step 3: Validate lifecycle, steadiness, and monotonic generation numbering.
        if !lifecycle_eq(self.lifecycle, Lifecycle::Serving) {
            let lifecycle = self.lifecycle;
            self.emit(EpochOutput::PrepareRefused {
                update,
                reason: PrepareRefusal::NotServing(lifecycle),
            });
            return;
        }
        if !update_eq(self.update, Update::Steady) {
            let reason = match self.update {
                Update::Program => PrepareRefusal::ProgramInFlight,
                other => PrepareRefusal::UpdateInFlight(other),
            };
            self.emit(EpochOutput::PrepareRefused { update, reason });
            return;
        }
        let generation = if given_generation == 0 {
            if self.numbered == u64::MAX {
                let numbered = self.numbered;
                self.emit(EpochOutput::PrepareRefused {
                    update,
                    reason: PrepareRefusal::GenerationOverflow { numbered },
                });
                return;
            }
            self.numbered + 1
        } else if given_generation <= self.numbered {
            let numbered = self.numbered;
            self.emit(EpochOutput::PrepareRefused {
                update,
                reason: PrepareRefusal::GenerationNotAbove {
                    given: given_generation,
                    numbered,
                },
            });
            return;
        } else {
            given_generation
        };

        self.update = Update::Preparing(generation);
        self.numbered = generation;
        self.updating = update;
        self.changes = self.changes.wrapping_add(1);
        self.emit(EpochOutput::StartPrepare { generation, update });
    }

    fn handle_prepare_finished(&mut self, generation: u64, update: u64, ok: bool)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self).lifecycle == old(self).lifecycle,
            final(self).generation == old(self).generation,
            final(self).numbered == old(self).numbered,
            final(self).kept == old(self).kept,
            final(self).waiting_prepare == old(self).waiting_prepare,
    {
        if update != self.updating {
            self.emit(EpochOutput::DiscardStalePrepare { generation });
            return;
        }
        if ok {
            if update_eq(self.update, Update::Preparing(generation)) {
                self.update = Update::Prepared(generation);
                self.emit(EpochOutput::Prepared { generation, update });
            } else {
                self.emit(EpochOutput::DiscardStalePrepare { generation });
            }
        } else {
            if update_eq(self.update, Update::Preparing(generation)) {
                self.update = Update::Steady;
            }
            self.emit(EpochOutput::PrepareFailed { generation, update });
        }
    }

    fn handle_switch(&mut self, generation: u64, update: u64)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self).lifecycle == old(self).lifecycle,
            final(self).generation == old(self).generation,
            final(self).numbered == old(self).numbered,
            final(self).kept == old(self).kept,
            final(self).waiting_prepare == old(self).waiting_prepare,
    {
        match self.update {
            Update::Prepared(prepared)
                if prepared == generation && lifecycle_eq(self.lifecycle, Lifecycle::Serving) =>
            {
                self.update = Update::Trial(generation);
                self.emit(EpochOutput::StartSwitch { generation, update });
            }
            Update::Prepared(_) if !lifecycle_eq(self.lifecycle, Lifecycle::Serving) => {
                let lifecycle = self.lifecycle;
                self.emit(EpochOutput::SwitchRefused {
                    generation,
                    update,
                    reason: SwitchRefusal::NotServing {
                        generation,
                        lifecycle,
                    },
                });
            }
            Update::Prepared(prepared) => {
                self.emit(EpochOutput::SwitchRefused {
                    generation,
                    update,
                    reason: SwitchRefusal::WrongPrepared {
                        generation,
                        prepared,
                    },
                });
            }
            Update::Preparing(preparing) => {
                self.emit(EpochOutput::SwitchRefused {
                    generation,
                    update,
                    reason: SwitchRefusal::StillPreparing {
                        generation,
                        preparing,
                    },
                });
            }
            Update::Steady | Update::Program | Update::Trial(_) | Update::Committing(_) => {
                self.emit(EpochOutput::SwitchRefused {
                    generation,
                    update,
                    reason: SwitchRefusal::NothingPrepared { generation },
                });
            }
        }
    }

    fn handle_switch_finished(&mut self, generation: u64, ok: bool)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self).lifecycle == old(self).lifecycle,
            final(self).numbered == old(self).numbered,
            final(self).waiting_prepare == old(self).waiting_prepare,
    {
        if !ok {
            let report_rollback = if update_eq(self.update, Update::Trial(generation)) {
                self.update = Update::Steady;
                true
            } else {
                false
            };
            self.emit(EpochOutput::SwitchFailed {
                generation,
                report_rollback,
            });
            return;
        }
        if generation < FIRST_GENERATION || generation > self.numbered {
            self.emit(EpochOutput::Ignored);
            return;
        }
        let kept = self.generation;
        self.kept = Some(kept);
        self.generation = generation;
        let update = self.updating;
        self.emit(EpochOutput::Switched {
            generation,
            kept,
            update,
        });
    }

    fn handle_commit(&mut self, update: u64)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self).lifecycle == old(self).lifecycle,
            final(self).generation == old(self).generation,
            final(self).numbered == old(self).numbered,
            final(self).kept == old(self).kept,
            final(self).waiting_prepare == old(self).waiting_prepare,
    {
        match self.update {
            Update::Trial(generation) => {
                self.update = Update::Committing(generation);
                let kept = match self.kept {
                    Some(k) => k,
                    None => self.generation,
                };
                let updating = self.updating;
                self.emit(EpochOutput::StartCommit {
                    generation,
                    kept,
                    update: updating,
                });
            }
            Update::Committing(_) => {
                self.emit(EpochOutput::CommitAlreadyInFlight);
            }
            Update::Steady => {
                self.emit(EpochOutput::CommitRefused {
                    update,
                    reason: CommitRefusal::AlreadySteady,
                });
            }
            Update::Program => {
                let executing = self.generation;
                self.emit(EpochOutput::CommitRefused {
                    update,
                    reason: CommitRefusal::ProgramInFlight { executing },
                });
            }
            Update::Preparing(generation) | Update::Prepared(generation) => {
                let executing = self.generation;
                self.emit(EpochOutput::CommitRefused {
                    update,
                    reason: CommitRefusal::NotOnTrial {
                        generation,
                        executing,
                    },
                });
            }
        }
    }

    fn handle_commit_finished(&mut self, generation: u64, ok: bool)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self).lifecycle == old(self).lifecycle,
            final(self).generation == old(self).generation,
            final(self).numbered == old(self).numbered,
    {
        let is_committing = match self.update {
            Update::Committing(_) => true,
            _ => false,
        };
        if !is_committing {
            self.emit(EpochOutput::Ignored);
            return;
        }
        if ok {
            self.kept = None;
        }
        self.update = Update::Steady;
        let resume_waiting_prepare = self.waiting_prepare;
        self.waiting_prepare = None;
        let update = self.updating;
        self.emit(EpochOutput::CommitEnded {
            generation,
            ok,
            update,
            resume_waiting_prepare,
        });
    }

    fn handle_rollback(&mut self, update: u64)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self).lifecycle == old(self).lifecycle,
            final(self).generation == old(self).generation,
            final(self).numbered == old(self).numbered,
            final(self).kept == old(self).kept,
    {
        if let Some(waiting) = self.waiting_prepare {
            if waiting == update {
                self.waiting_prepare = None;
                self.emit(EpochOutput::DropWaitingPrepare { update });
                return;
            }
        }
        match self.update {
            Update::Trial(generation) => {
                if lifecycle_eq(self.lifecycle, Lifecycle::Draining) {
                    self.emit(EpochOutput::RollbackRefused {
                        update,
                        reason: RollbackRefusal::DrainingTrial { generation },
                    });
                    return;
                }
                self.update = Update::Steady;
                let kept = match self.kept {
                    Some(k) => k,
                    None => self.generation,
                };
                let updating = self.updating;
                self.emit(EpochOutput::StartRollback {
                    generation,
                    kept,
                    executed: true,
                    update: updating,
                });
            }
            Update::Preparing(generation) | Update::Prepared(generation) => {
                self.update = Update::Steady;
                let kept = self.generation;
                let updating = self.updating;
                self.emit(EpochOutput::StartRollback {
                    generation,
                    kept,
                    executed: false,
                    update: updating,
                });
            }
            Update::Steady | Update::Program | Update::Committing(_) => {
                self.emit(EpochOutput::RollbackRefused {
                    update,
                    reason: RollbackRefusal::NothingToRollBack,
                });
            }
        }
    }

    fn handle_fault_on_trial(&mut self, generation: Option<u64>)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self).lifecycle == old(self).lifecycle,
            final(self).generation == old(self).generation,
            final(self).numbered == old(self).numbered,
            final(self).kept == old(self).kept,
            final(self).waiting_prepare == old(self).waiting_prepare,
    {
        if let Update::Trial(trial_gen) = self.update {
            let matches_gen = match generation {
                Some(g) => g == trial_gen,
                None => true,
            };
            if matches_gen && !lifecycle_eq(self.lifecycle, Lifecycle::Draining) {
                self.update = Update::Steady;
                let kept = match self.kept {
                    Some(k) => k,
                    None => self.generation,
                };
                let update = self.updating;
                self.emit(EpochOutput::StartRollback {
                    generation: trial_gen,
                    kept,
                    executed: true,
                    update,
                });
                return;
            }
        }
        self.emit(EpochOutput::Ignored);
    }

    fn handle_rollback_finished(&mut self, update: u64, ok: bool)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self).lifecycle == old(self).lifecycle,
            final(self).numbered == old(self).numbered,
    {
        let left = self.generation;
        let kept = if ok {
            if let Some(k) = self.kept {
                self.kept = None;
                self.generation = k;
                k
            } else {
                self.generation
            }
        } else {
            match self.kept {
                Some(k) => k,
                None => self.generation,
            }
        };
        let is_committing = match self.update {
            Update::Committing(_) => true,
            _ => false,
        };
        let resume_waiting_prepare = if is_committing {
            self.update = Update::Steady;
            let waiting = self.waiting_prepare;
            self.waiting_prepare = None;
            waiting
        } else {
            None
        };
        self.emit(EpochOutput::RollbackEnded {
            left,
            kept,
            update,
            ok,
            resume_waiting_prepare,
        });
    }

    fn handle_begin_program(&mut self)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self).lifecycle == old(self).lifecycle,
            final(self).generation == old(self).generation,
            final(self).numbered == old(self).numbered,
            final(self).kept == old(self).kept,
            final(self).waiting_prepare == old(self).waiting_prepare,
    {
        if lifecycle_eq(self.lifecycle, Lifecycle::Draining) {
            self.emit(EpochOutput::ProgramRefused(ProgramRefusal::Draining));
            return;
        }
        match self.update {
            Update::Steady => {
                self.update = Update::Program;
                self.emit(EpochOutput::ProgramStarted);
            }
            Update::Program => {
                self.emit(EpochOutput::ProgramRefused(ProgramRefusal::ProgramInFlight));
            }
            Update::Preparing(_)
            | Update::Prepared(_)
            | Update::Trial(_)
            | Update::Committing(_) => {
                self.emit(EpochOutput::ProgramRefused(ProgramRefusal::UpdateInFlight));
            }
        }
    }

    fn handle_end_program(&mut self)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self).lifecycle == old(self).lifecycle,
            final(self).generation == old(self).generation,
            final(self).numbered == old(self).numbered,
            final(self).kept == old(self).kept,
            final(self).waiting_prepare == old(self).waiting_prepare,
    {
        if update_eq(self.update, Update::Program) {
            self.update = Update::Steady;
            let had_pending_grow = self.growth_pending;
            self.emit(EpochOutput::ProgramEnded { had_pending_grow });
        } else {
            self.emit(EpochOutput::Ignored);
        }
    }

    fn handle_begin_keep_program(&mut self)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self).lifecycle == old(self).lifecycle,
            final(self).update == old(self).update,
            final(self).generation == old(self).generation,
            final(self).numbered == old(self).numbered,
            final(self).kept == old(self).kept,
            final(self).waiting_prepare == old(self).waiting_prepare,
            final(self).changes == old(self).changes.wrapping_add(1),
    {
        self.changes = self.changes.wrapping_add(1);
        let changes = self.changes;
        self.emit(EpochOutput::KeepProgramToken { changes });
    }

    fn handle_request_grow(&mut self, kind: GrowKind, reclaim_active: bool, has_session: bool)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self).lifecycle == old(self).lifecycle,
            final(self).update == old(self).update,
            final(self).generation == old(self).generation,
            final(self).numbered == old(self).numbered,
            final(self).kept == old(self).kept,
            final(self).waiting_prepare == old(self).waiting_prepare,
    {
        let clear_reclaim = match kind {
            GrowKind::Operated => {
                if lifecycle_eq(self.lifecycle, Lifecycle::Draining) {
                    self.emit(EpochOutput::GrowRefusedDraining);
                    return;
                }
                let is_terminal = match self.lifecycle {
                    Lifecycle::Stopped | Lifecycle::Failed => true,
                    _ => false,
                };
                if is_terminal {
                    self.emit(EpochOutput::GrowNoSession {
                        clear_reclaim: false,
                    });
                    return;
                }
                if !update_eq(self.update, Update::Steady) || reclaim_active {
                    self.growth_pending = true;
                    self.emit(EpochOutput::GrowDeferred { reply_ok: true });
                    return;
                }
                false
            }
            GrowKind::Epoch => {
                match self.lifecycle {
                    Lifecycle::Serving => {}
                    Lifecycle::Starting | Lifecycle::Parked | Lifecycle::Draining => {
                        self.growth_pending = true;
                        self.emit(EpochOutput::GrowDeferred { reply_ok: false });
                        return;
                    }
                    Lifecycle::Stopped | Lifecycle::Failed => {
                        self.emit(EpochOutput::Ignored);
                        return;
                    }
                }
                if !update_eq(self.update, Update::Steady) {
                    self.growth_pending = true;
                    self.emit(EpochOutput::GrowDeferred { reply_ok: false });
                    return;
                }
                true
            }
            GrowKind::ReclaimLifted => {
                match self.lifecycle {
                    Lifecycle::Serving => {}
                    Lifecycle::Starting | Lifecycle::Parked | Lifecycle::Draining => {
                        self.growth_pending = true;
                        self.emit(EpochOutput::GrowDeferred { reply_ok: false });
                        return;
                    }
                    Lifecycle::Stopped | Lifecycle::Failed => {
                        self.emit(EpochOutput::Ignored);
                        return;
                    }
                }
                if !update_eq(self.update, Update::Steady) || reclaim_active {
                    self.growth_pending = true;
                    self.emit(EpochOutput::GrowDeferred { reply_ok: false });
                    return;
                }
                false
            }
        };

        if self.growth_in_flight {
            let next_gen = self.growth_retrigger_gen.wrapping_add(1);
            let next_gen = if next_gen == 0 { 1 } else { next_gen };
            self.growth_retrigger_gen = next_gen;
            self.growth_retrigger = true;
            self.emit(EpochOutput::RetriggerGrow {
                clear_reclaim,
                retrigger_gen: next_gen,
            });
            return;
        }
        if !has_session {
            self.emit(EpochOutput::GrowNoSession { clear_reclaim });
            return;
        }
        self.growth_in_flight = true;
        self.growth_pending = false;
        self.growth_retrigger = false;
        let relist_predecessor = self.relist_predecessor;
        self.emit(EpochOutput::StartGrow {
            clear_reclaim,
            relist_predecessor,
        });
    }

    fn handle_apply_kept_grow(&mut self, reclaim_active: bool, has_session: bool)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self).lifecycle == old(self).lifecycle,
            final(self).update == old(self).update,
            final(self).generation == old(self).generation,
            final(self).numbered == old(self).numbered,
            final(self).kept == old(self).kept,
            final(self).waiting_prepare == old(self).waiting_prepare,
    {
        if !self.growth_pending {
            self.emit(EpochOutput::Ignored);
            return;
        }
        self.growth_pending = false;
        self.handle_request_grow(GrowKind::Epoch, reclaim_active, has_session);
    }

    fn handle_reclaim_lifted(&mut self)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self).lifecycle == old(self).lifecycle,
            final(self).update == old(self).update,
            final(self).generation == old(self).generation,
            final(self).numbered == old(self).numbered,
            final(self).kept == old(self).kept,
            final(self).waiting_prepare == old(self).waiting_prepare,
    {
        match self.lifecycle {
            Lifecycle::Serving => {
                if update_eq(self.update, Update::Steady) {
                    self.emit(EpochOutput::DispatchLiftReclaim);
                } else {
                    self.emit(EpochOutput::Ignored);
                }
            }
            Lifecycle::Starting | Lifecycle::Parked | Lifecycle::Draining => {
                self.growth_pending = true;
                self.emit(EpochOutput::Ignored);
            }
            Lifecycle::Stopped | Lifecycle::Failed => {
                self.emit(EpochOutput::Ignored);
            }
        }
    }

    fn handle_grow_round_continue(
        &mut self,
        predecessor_retired: bool,
        consumed_retrigger_gen: u64,
        reclaim_active: bool,
    )
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self).lifecycle == old(self).lifecycle,
            final(self).update == old(self).update,
            final(self).generation == old(self).generation,
            final(self).numbered == old(self).numbered,
            final(self).kept == old(self).kept,
            final(self).waiting_prepare == old(self).waiting_prepare,
    {
        if !self.growth_in_flight {
            self.emit(EpochOutput::Ignored);
            return;
        }
        if predecessor_retired {
            self.relist_predecessor = None;
        }
        if consumed_retrigger_gen != 0 && consumed_retrigger_gen == self.growth_retrigger_gen {
            self.growth_retrigger = false;
        }
        if lifecycle_eq(self.lifecycle, Lifecycle::Serving)
            && update_eq(self.update, Update::Steady)
            && !reclaim_active
        {
            let relist_predecessor = self.relist_predecessor;
            self.emit(EpochOutput::ContinueGrow { relist_predecessor });
        } else {
            self.growth_in_flight = false;
            self.growth_retrigger = false;
            if lifecycle_eq(self.lifecycle, Lifecycle::Serving)
                && !update_eq(self.update, Update::Steady)
            {
                self.growth_pending = true;
            }
            self.emit(EpochOutput::StopGrow {
                clear_growing: true,
            });
        }
    }

    fn handle_grow_finished(
        &mut self,
        predecessor_retired: bool,
        ok: bool,
        reclaim_active: bool,
        has_session: bool,
    )
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self).lifecycle == old(self).lifecycle,
            final(self).update == old(self).update,
            final(self).generation == old(self).generation,
            final(self).numbered == old(self).numbered,
            final(self).kept == old(self).kept,
            final(self).waiting_prepare == old(self).waiting_prepare,
    {
        if !self.growth_in_flight {
            self.emit(EpochOutput::Ignored);
            return;
        }
        if !ok {
            self.growth_in_flight = false;
            self.growth_retrigger = false;
            self.emit(EpochOutput::GrowEnded {
                failed: true,
                restart_grow: None,
            });
            return;
        }
        if predecessor_retired {
            self.relist_predecessor = None;
        }
        self.growth_in_flight = false;
        let retrigger = self.growth_retrigger;
        self.growth_retrigger = false;
        if retrigger {
            let can_restart = lifecycle_eq(self.lifecycle, Lifecycle::Serving)
                && update_eq(self.update, Update::Steady)
                && !reclaim_active
                && has_session;
            if can_restart {
                self.growth_in_flight = true;
                self.growth_pending = false;
                let relist = self.relist_predecessor;
                self.emit(EpochOutput::GrowEnded {
                    failed: false,
                    restart_grow: Some(relist),
                });
            } else {
                let should_pend = match self.lifecycle {
                    Lifecycle::Starting | Lifecycle::Parked | Lifecycle::Draining => true,
                    Lifecycle::Serving => !update_eq(self.update, Update::Steady) || reclaim_active,
                    Lifecycle::Stopped | Lifecycle::Failed => false,
                };
                if should_pend {
                    self.growth_pending = true;
                }
                self.emit(EpochOutput::GrowEnded {
                    failed: false,
                    restart_grow: None,
                });
            }
        } else {
            self.emit(EpochOutput::GrowEnded {
                failed: false,
                restart_grow: None,
            });
        }
    }

    fn handle_predecessor_retired(&mut self, predecessor: u64)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self).lifecycle == old(self).lifecycle,
            final(self).update == old(self).update,
            final(self).generation == old(self).generation,
            final(self).numbered == old(self).numbered,
            final(self).kept == old(self).kept,
            final(self).waiting_prepare == old(self).waiting_prepare,
    {
        if self.relist_predecessor == Some(predecessor) {
            self.relist_predecessor = None;
        }
    }

    fn handle_record_prepared_experts(&mut self, entries: Vec<([u8; 16], u64)>)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self).lifecycle == old(self).lifecycle,
            final(self).update == old(self).update,
            final(self).generation == old(self).generation,
            final(self).numbered == old(self).numbered,
            final(self).kept == old(self).kept,
            final(self).waiting_prepare == old(self).waiting_prepare,
    {
        self.prepared_experts.clear();
        let mut i: usize = 0;
        while i < entries.len()
            invariant
                self.inv(),
                0 <= i <= entries@.len(),
            decreases entries@.len() - i,
        {
            let (gpu, bytes) = entries[i];
            let prev = match self.prepared_experts.get(&gpu) {
                Some(&v) => v,
                None => 0u64,
            };
            let next = prev.saturating_add(bytes);
            let _ = self.prepared_experts.insert(gpu, next);
            i = i + 1;
        }
        self.emit(EpochOutput::PreparedExpertsUpdated);
    }

    fn handle_take_prepared_experts(&mut self)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self).prepared_experts.keys_spec().len() == 0,
            final(self).lifecycle == old(self).lifecycle,
            final(self).update == old(self).update,
            final(self).generation == old(self).generation,
            final(self).numbered == old(self).numbered,
            final(self).kept == old(self).kept,
            final(self).waiting_prepare == old(self).waiting_prepare,
    {
        let mut taken: Vec<([u8; 16], u64)> = Vec::new();
        let len = self.prepared_experts.len();
        let mut i: usize = 0;
        while i < len
            invariant
                self.inv(),
                len == self.prepared_experts.keys_spec().len(),
                0 <= i <= len,
            decreases len - i,
        {
            let gpu = *self.prepared_experts.key_at(i);
            let bytes = *self.prepared_experts.val_at(i);
            taken.push((gpu, bytes));
            i = i + 1;
        }
        self.prepared_experts.clear();
        self.emit(EpochOutput::PreparedExpertsTaken(taken));
    }

    fn handle_clear_prepared_experts(&mut self)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self).prepared_experts.keys_spec().len() == 0,
            final(self).lifecycle == old(self).lifecycle,
            final(self).update == old(self).update,
            final(self).generation == old(self).generation,
            final(self).numbered == old(self).numbered,
            final(self).kept == old(self).kept,
            final(self).waiting_prepare == old(self).waiting_prepare,
    {
        self.prepared_experts.clear();
    }
}

impl Machine for EpochControl {
    type Input = EpochInput;
    type Output = EpochOutput;

    closed spec fn inv(&self) -> bool {
        &&& self.prepared_experts.wf()
        &&& self.outputs.wf()
        &&& FIRST_GENERATION <= self.generation
        &&& self.generation <= self.numbered
        &&& spec_update_gen_bounded(self.update, self.numbered)
        &&& match self.kept {
            Some(k) => FIRST_GENERATION <= k && k <= self.numbered,
            None => true,
        }
        &&& (self.waiting_prepare.is_some() ==> match self.update {
            Update::Committing(_) => true,
            _ => false,
        })
        &&& (self.promoting ==> match self.lifecycle {
            Lifecycle::Starting | Lifecycle::Parked | Lifecycle::Draining => true,
            _ => false,
        })
        &&& (self.readied ==> match self.lifecycle {
            Lifecycle::Starting | Lifecycle::Parked => true,
            _ => false,
        })
        &&& (match self.lifecycle {
            Lifecycle::Stopped | Lifecycle::Failed => {
                !self.promoting
                    && !self.readied
                    && !self.growth_pending
                    && !self.growth_in_flight
                    && !self.growth_retrigger
            }
            _ => true,
        })
        &&& (self.growth_retrigger ==> (self.growth_in_flight && self.growth_retrigger_gen > 0))
    }

    open spec fn spec_step(pre: Self, post: Self, input: Self::Input) -> bool {
        &&& post.inv()
        &&& post.spec_numbered() >= pre.spec_numbered()
        &&& (pre.spec_lifecycle() == Lifecycle::Failed
            ==> post.spec_lifecycle() == Lifecycle::Failed)
        &&& match input {
            EpochInput::Park => post.spec_lifecycle() == if pre.spec_lifecycle() == Lifecycle::Starting {
                Lifecycle::Parked
            } else {
                pre.spec_lifecycle()
            },
            EpochInput::Stop => post.spec_lifecycle() == if pre.spec_lifecycle() == Lifecycle::Failed {
                Lifecycle::Failed
            } else {
                Lifecycle::Stopped
            },
            EpochInput::Fail => post.spec_lifecycle() == Lifecycle::Failed,
            EpochInput::TakePreparedExperts | EpochInput::ClearPreparedExperts => {
                post.spec_prepared_experts_len() == 0
            }
            _ => true,
        }
    }

    fn take(&mut self, input: Self::Input) {
        match input {
            EpochInput::EngineStarted { relist_predecessor } => {
                self.handle_engine_started(relist_predecessor);
            }
            EpochInput::MarkReadied => self.handle_mark_readied(),
            EpochInput::Park => self.handle_park(),
            EpochInput::BeginOpenAdmission => self.handle_begin_open_admission(),
            EpochInput::Promote { grow } => self.handle_promote(grow),
            EpochInput::AdmissionOpened { promote_gen, ok } => {
                self.handle_admission_opened(promote_gen, ok);
            }
            EpochInput::Drain { epoch } => self.handle_drain(epoch),
            EpochInput::Drained { epoch, drain_gen } => self.handle_drained(epoch, drain_gen),
            EpochInput::Stop => self.handle_stop(),
            EpochInput::Fail => self.handle_fail(),
            EpochInput::Prepare {
                update,
                given_generation,
            } => self.handle_prepare(update, given_generation),
            EpochInput::PrepareFinished {
                generation,
                update,
                ok,
            } => self.handle_prepare_finished(generation, update, ok),
            EpochInput::Switch { generation, update } => self.handle_switch(generation, update),
            EpochInput::SwitchFinished { generation, ok } => {
                self.handle_switch_finished(generation, ok);
            }
            EpochInput::Commit { update } => self.handle_commit(update),
            EpochInput::CommitFinished { generation, ok } => {
                self.handle_commit_finished(generation, ok);
            }
            EpochInput::Rollback { update } => self.handle_rollback(update),
            EpochInput::FaultOnTrial { generation } => self.handle_fault_on_trial(generation),
            EpochInput::RollbackFinished { update, ok } => {
                self.handle_rollback_finished(update, ok);
            }
            EpochInput::BeginProgram => self.handle_begin_program(),
            EpochInput::EndProgram => self.handle_end_program(),
            EpochInput::BeginKeepProgram => self.handle_begin_keep_program(),
            EpochInput::RequestGrow {
                kind,
                reclaim_active,
                has_session,
            } => self.handle_request_grow(kind, reclaim_active, has_session),
            EpochInput::ApplyKeptGrow {
                reclaim_active,
                has_session,
            } => self.handle_apply_kept_grow(reclaim_active, has_session),
            EpochInput::ReclaimLifted => self.handle_reclaim_lifted(),
            EpochInput::GrowRoundContinue {
                predecessor_retired,
                consumed_retrigger_gen,
                reclaim_active,
            } => self.handle_grow_round_continue(
                predecessor_retired,
                consumed_retrigger_gen,
                reclaim_active,
            ),
            EpochInput::GrowFinished {
                predecessor_retired,
                ok,
                reclaim_active,
                has_session,
            } => self.handle_grow_finished(predecessor_retired, ok, reclaim_active, has_session),
            EpochInput::PredecessorRetired { predecessor } => {
                self.handle_predecessor_retired(predecessor);
            }
            EpochInput::RecordPreparedExperts(entries) => {
                self.handle_record_prepared_experts(entries);
            }
            EpochInput::TakePreparedExperts => self.handle_take_prepared_experts(),
            EpochInput::ClearPreparedExperts => self.handle_clear_prepared_experts(),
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

    fn serving_control() -> EpochControl {
        let mut ctrl = EpochControl::new();
        ctrl.take(EpochInput::BeginOpenAdmission);
        let promote_gen = match drain(&mut ctrl).as_slice() {
            [EpochOutput::OpenAdmission { promote_gen, .. }] => *promote_gen,
            other => panic!("unexpected outputs: {other:?}"),
        };
        ctrl.take(EpochInput::AdmissionOpened {
            promote_gen,
            ok: true,
        });
        assert!(matches!(
            drain(&mut ctrl).as_slice(),
            [EpochOutput::Serving { .. }]
        ));
        ctrl
    }

    fn on_trial() -> EpochControl {
        let mut ctrl = serving_control();
        ctrl.take(EpochInput::Prepare {
            update: 1,
            given_generation: 0,
        });
        assert_eq!(
            drain(&mut ctrl),
            vec![EpochOutput::StartPrepare {
                generation: 2,
                update: 1,
            }]
        );
        ctrl.take(EpochInput::PrepareFinished {
            generation: 2,
            update: 1,
            ok: true,
        });
        assert_eq!(
            drain(&mut ctrl),
            vec![EpochOutput::Prepared {
                generation: 2,
                update: 1,
            }]
        );
        ctrl.take(EpochInput::Switch {
            generation: 2,
            update: 1,
        });
        assert_eq!(
            drain(&mut ctrl),
            vec![EpochOutput::StartSwitch {
                generation: 2,
                update: 1,
            }]
        );
        ctrl.take(EpochInput::SwitchFinished {
            generation: 2,
            ok: true,
        });
        assert_eq!(
            drain(&mut ctrl),
            vec![EpochOutput::Switched {
                generation: 2,
                kept: 1,
                update: 1,
            }]
        );
        ctrl
    }

    #[test]
    fn lifecycle_start_park_promote_drain_and_overtake() {
        let mut ctrl = EpochControl::new();
        assert_eq!(ctrl.lifecycle(), Lifecycle::Starting);
        assert_eq!(ctrl.admission(), Admission::RefuseStarting);

        ctrl.take(EpochInput::MarkReadied);
        assert!(ctrl.is_readied());
        ctrl.take(EpochInput::Park);
        assert_eq!(ctrl.lifecycle(), Lifecycle::Parked);
        assert_eq!(ctrl.admission(), Admission::HandBack);
        assert_eq!(
            drain(&mut ctrl),
            vec![EpochOutput::Parked { generation: 1 }]
        );

        // Promote from Parked consumes readied once.
        ctrl.take(EpochInput::Promote { grow: true });
        let promote_gen = match drain(&mut ctrl).as_slice() {
            [
                EpochOutput::OpenAdmission {
                    promote_gen,
                    readied: true,
                },
            ] => *promote_gen,
            other => panic!("unexpected outputs: {other:?}"),
        };
        assert!(ctrl.is_promoting());
        assert!(!ctrl.is_readied());
        assert!(ctrl.growth_pending());

        // Drain overtaking Promote from Parked invalidates promote_gen and enters Draining.
        ctrl.take(EpochInput::Drain { epoch: 8 });
        let drain_gen = match drain(&mut ctrl).as_slice() {
            [
                EpochOutput::StartDrain {
                    epoch: 8,
                    drain_gen,
                    discarded_generation: None,
                },
            ] => *drain_gen,
            other => panic!("unexpected outputs: {other:?}"),
        };
        assert_eq!(ctrl.lifecycle(), Lifecycle::Draining);
        assert!(!ctrl.is_promoting());

        // Stale AdmissionOpened is ignored.
        ctrl.take(EpochInput::AdmissionOpened {
            promote_gen,
            ok: true,
        });
        assert_eq!(drain(&mut ctrl), vec![EpochOutput::Ignored]);
        assert_eq!(ctrl.lifecycle(), Lifecycle::Draining);

        // Drain completes -> Parked and drops kept grow.
        ctrl.take(EpochInput::Drained {
            epoch: 8,
            drain_gen,
        });
        assert_eq!(drain(&mut ctrl), vec![EpochOutput::Drained { epoch: 8 }]);
        assert_eq!(ctrl.lifecycle(), Lifecycle::Parked);
        assert!(!ctrl.growth_pending());
    }

    #[test]
    fn prepare_during_commit_defers_and_resumes_or_drops_on_rollback() {
        let mut ctrl = on_trial();
        ctrl.take(EpochInput::Commit { update: 1 });
        assert_eq!(
            drain(&mut ctrl),
            vec![EpochOutput::StartCommit {
                generation: 2,
                kept: 1,
                update: 1,
            }]
        );
        assert_eq!(ctrl.update(), Update::Committing(2));

        // Prepare of update 2 waits for commit.
        ctrl.take(EpochInput::Prepare {
            update: 2,
            given_generation: 3,
        });
        assert_eq!(
            drain(&mut ctrl),
            vec![EpochOutput::DeferPrepare {
                committing: 2,
                update: 2,
                replaced_update: None,
            }]
        );
        assert_eq!(ctrl.waiting_prepare(), Some(2));

        // Rollback of update 2 drops the waiting prepare without touching Committing(2).
        ctrl.take(EpochInput::Rollback { update: 2 });
        assert_eq!(
            drain(&mut ctrl),
            vec![EpochOutput::DropWaitingPrepare { update: 2 }]
        );
        assert_eq!(ctrl.waiting_prepare(), None);
        assert_eq!(ctrl.update(), Update::Committing(2));

        // Prepare of update 3 waits, then resumes on CommitFinished.
        ctrl.take(EpochInput::Prepare {
            update: 3,
            given_generation: 3,
        });
        let _ = drain(&mut ctrl);
        ctrl.take(EpochInput::CommitFinished {
            generation: 2,
            ok: true,
        });
        assert_eq!(
            drain(&mut ctrl),
            vec![EpochOutput::CommitEnded {
                generation: 2,
                ok: true,
                update: 1,
                resume_waiting_prepare: Some(3),
            }]
        );
        assert_eq!(ctrl.update(), Update::Steady);
        assert_eq!(ctrl.waiting_prepare(), None);
        assert_eq!(ctrl.kept(), None);
    }

    #[test]
    fn newer_prepare_supersedes_trial_atomically() {
        let mut ctrl = on_trial();
        ctrl.take(EpochInput::Prepare {
            update: 2,
            given_generation: 3,
        });
        assert_eq!(
            drain(&mut ctrl),
            vec![
                EpochOutput::CommitSupersededTrial {
                    generation: 2,
                    kept: 1,
                    update: 1,
                    next_update: 2,
                },
                EpochOutput::DeferPrepare {
                    committing: 2,
                    update: 2,
                    replaced_update: None,
                },
            ]
        );
        assert_eq!(ctrl.update(), Update::Committing(2));
        assert_eq!(ctrl.waiting_prepare(), Some(2));
    }

    #[test]
    fn growth_retrigger_and_prepared_experts_round_trip() {
        let mut ctrl = serving_control();
        ctrl.take(EpochInput::RequestGrow {
            kind: GrowKind::Epoch,
            reclaim_active: false,
            has_session: true,
        });
        assert_eq!(
            drain(&mut ctrl),
            vec![EpochOutput::StartGrow {
                clear_reclaim: true,
                relist_predecessor: None,
            }]
        );
        assert!(ctrl.growth_in_flight());

        // Retrigger while in flight bumps token.
        ctrl.take(EpochInput::RequestGrow {
            kind: GrowKind::Operated,
            reclaim_active: false,
            has_session: true,
        });
        let token = match drain(&mut ctrl).as_slice() {
            [
                EpochOutput::RetriggerGrow {
                    clear_reclaim: false,
                    retrigger_gen,
                },
            ] => *retrigger_gen,
            other => panic!("unexpected outputs: {other:?}"),
        };
        assert!(token > 0);

        // Finishing without consuming token immediately restarts grow.
        ctrl.take(EpochInput::GrowFinished {
            predecessor_retired: false,
            ok: true,
            reclaim_active: false,
            has_session: true,
        });
        assert_eq!(
            drain(&mut ctrl),
            vec![EpochOutput::GrowEnded {
                failed: false,
                restart_grow: Some(None),
            }]
        );
        assert!(ctrl.growth_in_flight());

        // Prepared experts saturating sum and take.
        let gpu = [7u8; 16];
        ctrl.take(EpochInput::RecordPreparedExperts(vec![
            (gpu, 100),
            (gpu, 50),
        ]));
        assert_eq!(drain(&mut ctrl), vec![EpochOutput::PreparedExpertsUpdated]);
        assert!(ctrl.has_prepared_experts());
        ctrl.take(EpochInput::TakePreparedExperts);
        assert_eq!(
            drain(&mut ctrl),
            vec![EpochOutput::PreparedExpertsTaken(vec![(gpu, 150)])]
        );
        assert!(!ctrl.has_prepared_experts());
    }

    #[test]
    fn program_update_occupies_state_machine_and_blocks_interleaving_until_released() {
        let mut ctrl = serving_control();
        ctrl.take(EpochInput::BeginProgram);
        assert_eq!(drain(&mut ctrl), vec![EpochOutput::ProgramStarted]);
        assert_eq!(ctrl.update(), Update::Program);

        // Concurrent ApplyProgram, Prepare, Switch, Commit, Rollback cannot disturb Program.
        ctrl.take(EpochInput::BeginProgram);
        assert_eq!(
            drain(&mut ctrl),
            vec![EpochOutput::ProgramRefused(ProgramRefusal::ProgramInFlight)]
        );
        ctrl.take(EpochInput::Prepare {
            update: 2,
            given_generation: 2,
        });
        assert_eq!(
            drain(&mut ctrl),
            vec![EpochOutput::PrepareRefused {
                update: 2,
                reason: PrepareRefusal::ProgramInFlight,
            }]
        );
        ctrl.take(EpochInput::Switch {
            generation: 2,
            update: 2,
        });
        assert_eq!(
            drain(&mut ctrl),
            vec![EpochOutput::SwitchRefused {
                generation: 2,
                update: 2,
                reason: SwitchRefusal::NothingPrepared { generation: 2 },
            }]
        );
        ctrl.take(EpochInput::Commit { update: 2 });
        assert_eq!(
            drain(&mut ctrl),
            vec![EpochOutput::CommitRefused {
                update: 2,
                reason: CommitRefusal::ProgramInFlight { executing: 1 },
            }]
        );
        ctrl.take(EpochInput::Rollback { update: 2 });
        assert_eq!(
            drain(&mut ctrl),
            vec![EpochOutput::RollbackRefused {
                update: 2,
                reason: RollbackRefusal::NothingToRollBack,
            }]
        );
        assert_eq!(ctrl.update(), Update::Program);

        // Deferred grow while Program is active is signaled when Program ends.
        ctrl.take(EpochInput::RequestGrow {
            kind: GrowKind::Epoch,
            reclaim_active: false,
            has_session: true,
        });
        assert_eq!(
            drain(&mut ctrl),
            vec![EpochOutput::GrowDeferred { reply_ok: false }]
        );
        ctrl.take(EpochInput::EndProgram);
        assert_eq!(
            drain(&mut ctrl),
            vec![EpochOutput::ProgramEnded {
                had_pending_grow: true,
            }]
        );
        assert_eq!(ctrl.update(), Update::Steady);
    }

    #[test]
    fn draining_refuses_trial_rollback_and_fault_but_discards_prepared() {
        let mut ctrl = on_trial();
        ctrl.take(EpochInput::Drain { epoch: 5 });
        let drain_gen = match drain(&mut ctrl).as_slice() {
            [
                EpochOutput::StartDrain {
                    epoch: 5,
                    drain_gen,
                    discarded_generation: None,
                },
            ] => *drain_gen,
            other => panic!("unexpected outputs: {other:?}"),
        };
        assert_eq!(ctrl.update(), Update::Trial(2));
        assert!(ctrl.is_boundary_blocked());

        ctrl.take(EpochInput::Rollback { update: 1 });
        assert_eq!(
            drain(&mut ctrl),
            vec![EpochOutput::RollbackRefused {
                update: 1,
                reason: RollbackRefusal::DrainingTrial { generation: 2 },
            }]
        );
        ctrl.take(EpochInput::FaultOnTrial { generation: None });
        assert_eq!(drain(&mut ctrl), vec![EpochOutput::Ignored]);
        assert_eq!(ctrl.update(), Update::Trial(2));

        // Once drained (Parked), trial rollback succeeds.
        ctrl.take(EpochInput::Drained {
            epoch: 5,
            drain_gen,
        });
        let _ = drain(&mut ctrl);
        ctrl.take(EpochInput::Rollback { update: 1 });
        assert_eq!(
            drain(&mut ctrl),
            vec![EpochOutput::StartRollback {
                generation: 2,
                kept: 1,
                executed: true,
                update: 1,
            }]
        );
        assert_eq!(ctrl.update(), Update::Steady);
    }

    #[test]
    fn monotonic_generation_numbering_and_superseded_prepare_discard() {
        let mut ctrl = serving_control();
        ctrl.take(EpochInput::Prepare {
            update: 1,
            given_generation: 5,
        });
        assert_eq!(
            drain(&mut ctrl),
            vec![EpochOutput::StartPrepare {
                generation: 5,
                update: 1,
            }]
        );
        assert_eq!(ctrl.numbered(), 5);

        // Newer update supersedes Preparing(5) and refuses given_generation <= 5.
        ctrl.take(EpochInput::Prepare {
            update: 2,
            given_generation: 5,
        });
        assert_eq!(
            drain(&mut ctrl),
            vec![
                EpochOutput::DiscardSuperseded {
                    generation: 5,
                    old_update: 1,
                    next_update: 2,
                },
                EpochOutput::PrepareRefused {
                    update: 2,
                    reason: PrepareRefusal::GenerationNotAbove {
                        given: 5,
                        numbered: 5,
                    },
                },
            ]
        );
        // Given 0 auto-increments past numbered (5 -> 6).
        ctrl.take(EpochInput::Prepare {
            update: 2,
            given_generation: 0,
        });
        assert_eq!(
            drain(&mut ctrl),
            vec![EpochOutput::StartPrepare {
                generation: 6,
                update: 2,
            }]
        );
        assert_eq!(ctrl.numbered(), 6);
    }
}

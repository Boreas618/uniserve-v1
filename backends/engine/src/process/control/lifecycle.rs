//! Where an engine is: its lifecycle and, while it serves, its generation update, as rules with no
//! I/O.
//!
//! [`Lifecycle`] is where the engine is in its life and [`Update`] where a serving engine's
//! generation update is. Both are moved only by messages: a command of the daemon's process
//! interface, the end of the work a command started, or a failure the engine observed. Each
//! function below states what one message does in each state: it moves the enums and returns
//! what the control thread does next, or the report that responds to the command at once (an
//! acknowledgement that needs no work, or a refusal). Nothing here touches a device, a scheduler
//! or a socket.
//!
//! | From | Message | To | Report |
//! | --- | --- | --- | --- |
//! | `Starting` | the start ended, launched beside a serving engine | `Parked` | `Parked` |
//! | `Starting` | the start ended | `Serving` | `Serving` |
//! | `Parked` | `Promote` | `Serving`, once its regions took the epoch's sizes and admission opened; a kept grow applies | `Serving` |
//! | `Serving` | `Promote` | `Serving` | `Serving` again |
//! | `Serving` | `Drain` | `Draining` | — |
//! | `Draining` | `Drain` | `Draining`, the drain in flight responds | — |
//! | `Draining` | every scheduler drained | `Parked` | `Drained` |
//! | `Draining` | `Promote` | `Serving`, once admission opens immediately (cancelling the drain); a kept grow applies | `Serving` |
//! | `Parked` | `Drain` | `Parked` | `Drained` at once |
//! | `Starting`, `Stopped`, `Failed` | `Drain`, `Promote` | unchanged | `Fault` |
//! | `Serving` | `Grow`, a promotion's `grow` | unchanged; the regions grow now | — |
//! | `Starting`, `Parked`, `Draining` | `Grow`, a promotion's `grow` | unchanged; the grow is kept | — |
//! | `Starting` | the start ended | `Parked`, a kept grow kept; or `Serving`, a kept grow applying | as above |
//! | `Draining` | every scheduler drained | `Parked`, a kept grow dropped | `Drained` |
//! | any | shutdown | `Stopped` | — |
//! | any | a process-fatal failure | `Failed` | the failure's own |
//!
//! | From | Message | To | Report |
//! | --- | --- | --- | --- |
//! | `Steady`, not draining | `ApplyProgram` / `install_program` | `Program`; refuses concurrent `Prepare` or `ApplyProgram` until installed, declined, or failed | — |
//! | `Program` | program swap ended (installed, declined, or failed) | `Steady` | — |
//! | `Steady`, serving | `Prepare` | `Preparing(n)`, `n` one past the generation that executes | — |
//! | `Committing(n)` | `Prepare` | unchanged; the prepare waits for the commit's end and is taken then | — |
//! | any other | `Prepare` | unchanged | `PrepareFailed` |
//! | `Preparing(n)` | the preparation ended | `Prepared(n)` | `Prepared` |
//! | `Preparing(n)` | the preparation failed | `Steady` | `PrepareFailed` |
//! | `Prepared(n)`, serving | `Switch(n)` | `Trial(n)`; the switch is queued at a batch boundary | `Switched` once it ran |
//! | any other | `Switch` | unchanged | `PrepareFailed` |
//! | `Trial(n)` | the switch failed | `Steady`, the previous generation executing | `RolledBack` |
//! | `Trial(n)` | `Commit` | `Committing(n)`; the commit is queued on the operations thread | — |
//! | `Committing(n)` | the commit ended | `Steady` | `Committed` |
//! | `Committing(n)` | `Commit` | unchanged | — : the commit in flight responds |
//! | `Steady` | `Commit` | `Steady` | `Committed` again |
//! | `Preparing(n)`, `Prepared(n)` | `Commit` | unchanged | `RolledBack`: nothing is on trial |
//! | `Trial(n)`, not draining | `Rollback`, or a failure that is not process-fatal | `Steady`, on the kept generation | `RolledBack` |
//! | `Trial(n)`, draining | `Rollback` | unchanged | `Fault` |
//! | `Trial(n)`, draining | a failure that is not process-fatal | unchanged | the failure's own |
//! | `Preparing(n)`, `Prepared(n)` | `Rollback`, `Drain` | `Steady`, the update discarded | `RolledBack` |
//! | `Steady`, `Committing(n)` | `Rollback` | unchanged | `RolledBack` again |
//!
//! A switch moves the update to `Trial` when it is accepted rather than when it ran: it runs on
//! the operations thread, which serializes every job that pauses the schedulers, so a commit or a
//! rollback accepted after it runs after it.
//!
//! A commit is `Committing` until its job on the operations thread ended: the job waits for the
//! trial's last buckets to switch, then releases the generation the trial kept on every worker
//! (its model, its graphs, its regions), and only its end makes the committed generation the
//! sandbox's baseline and the source of the next generation's kernels. A generation prepared
//! before that end would find the kept generation's model still held on every runner, so the
//! next update's `Prepare` waits for the commit's end and is taken then, whatever that end is
//! (`waits_for_commit`, `commit_ended`).
//!
//! A scheduler's `Resume` ends its drain as well as its pause, so no job that pauses the
//! schedulers starts while the engine drains ([`Lifecycle::boundary_refusal`]): the drain itself
//! begins on the operations thread, behind every such job accepted before it, and a trial's
//! switch back waits for the daemon once the engine is drained.

use proto::process::{Report, report};
use proto::request::wire::EngineState;

use crate::process::updates::CalibrationSample;

/// Where an engine is in its life.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Lifecycle {
    /// It loads its ranks, opens its session, resolves its modules and captures its graphs.
    Starting,
    /// It executes nothing and admits nothing, with its storage mapped and its graphs captured:
    /// started beside a serving engine (a switch's target, a standby), or drained.
    Parked,
    /// It admits and executes requests.
    Serving,
    /// It admits nothing more, handing every request it is sent back to the daemon
    /// ([`Admission::HandBack`]), and steps its requests in flight until each ends by itself or the
    /// drain's deadline ends it as migratable; parked once every scheduler drained, or returned
    /// immediately to `Serving` if a rollback `Promote` cancels the drain.
    Draining,
    /// It was shut down.
    Stopped,
    /// It failed and serves nothing more.
    Failed,
}

/// What an engine does with a submitted request ([`Lifecycle::admission`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Admission {
    /// The engine admits the request.
    Admit,
    /// The engine stopped admitting because the daemon drained it, and returns the request
    /// unadmitted as a drain's migration that stored nothing (`Migratable { Drain }`): the daemon
    /// submits it again, as it was, where the deployment serves now. The front read the drain's
    /// `Draining` before it, so the daemon does not send the request back to this engine unless
    /// a promotion makes it serve again.
    HandBack,
    /// The engine refuses the request with this reason: it serves nothing yet, or nothing more.
    Refuse(&'static str),
}

/// Where a serving engine's generation update is; each state names the generation it concerns.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Update {
    /// One generation executes and no update is in flight.
    Steady,
    /// The generation is being verified, resolved and installed, its changed buckets passed to
    /// the capture threads, beside the one that executes.
    Preparing(u64),
    /// The generation is ready for its switch; the previous one still executes.
    Prepared(u64),
    /// The generation executes, or its switch is queued, and the previous one is kept.
    Trial(u64),
    /// The generation executes and is committed; the commit's job, which releases the generation
    /// the trial kept, still runs on the operations thread.
    Committing(u64),
    /// A host-program hot swap (`ApplyProgram` / `install_program`) is queued or running on the
    /// work/serial lanes; no generation `Prepare` or second `ApplyProgram` may interleave until it
    /// finishes.
    Program,
}

impl Lifecycle {
    /// The state as every request front announces it.
    pub(crate) fn state(self) -> EngineState {
        match self {
            Self::Starting => EngineState::Starting,
            Self::Parked => EngineState::Parked,
            Self::Serving => EngineState::Serving,
            Self::Draining => EngineState::Draining,
            Self::Stopped => EngineState::Stopped,
            Self::Failed => EngineState::Failed,
        }
    }

    /// What the engine does with a submission in this state.
    ///
    /// The daemon routes a request only to an engine whose front stated `Serving`, so a request
    /// that finds the engine draining, or parked after its drain, was routed before the daemon
    /// read the drain's `Draining` on that front: the drain command and the request travel on
    /// different connections, which the engine reads in no order. Such a request belongs to the
    /// engine that serves now, and the engine hands it back unadmitted rather than failing it.
    pub(crate) fn admission(self) -> Admission {
        match self {
            Self::Serving => Admission::Admit,
            Self::Draining | Self::Parked => Admission::HandBack,
            Self::Starting => Admission::Refuse("the engine is starting and serves nothing yet"),
            Self::Stopped | Self::Failed => Admission::Refuse("the engine serves nothing more"),
        }
    }

    /// Why a job that pauses the schedulers at a batch boundary is refused in this state;
    /// `None` when it may run. A `Resume` ends a scheduler's drain in flight as well as its pause,
    /// so none starts while the engine drains.
    pub(crate) fn boundary_refusal(self) -> Option<&'static str> {
        matches!(self, Self::Draining).then_some(
            "the engine drains, and a pause of its schedulers would end the drain: the operation \
             runs once the engine is drained",
        )
    }

    /// The state in a refusal's words.
    fn name(self) -> &'static str {
        match self {
            Self::Starting => "starting",
            Self::Parked => "parked",
            Self::Serving => "serving",
            Self::Draining => "draining",
            Self::Stopped => "stopped",
            Self::Failed => "failed",
        }
    }
}

/// The lifecycle a start that ended reaches: parked when the launch names the engine it
/// succeeds, which opens admission only when promoted; otherwise serving, once admission opened.
pub(crate) fn started(parked: bool) -> Lifecycle {
    if parked {
        Lifecycle::Parked
    } else {
        Lifecycle::Serving
    }
}

/// `Drain { epoch }`: `Ok(true)` when the control thread begins a drain (the engine served and
/// drains now), `Ok(false)` when the drain in flight responds to it, and the report that responds to it at
/// once otherwise: a parked engine holds no request and is drained already.
pub(crate) fn drain(lifecycle: &mut Lifecycle, epoch: u64) -> Result<bool, Report> {
    match *lifecycle {
        Lifecycle::Serving => {
            *lifecycle = Lifecycle::Draining;
            Ok(true)
        }
        Lifecycle::Draining => Ok(false),
        Lifecycle::Parked => Err(drained_report(epoch)),
        state @ (Lifecycle::Starting | Lifecycle::Stopped | Lifecycle::Failed) => Err(fault(
            proto::process::FaultKind::Drain,
            format!("an engine that is {} cannot drain", state.name()),
            None,
        )),
    }
}

/// Every scheduler drained: the engine is parked and any grow `kept` during the drain is dropped,
/// because the memory the drain gave back now belongs to the serving epoch.
pub(crate) fn drained(lifecycle: &mut Lifecycle, kept: &mut bool) {
    *lifecycle = Lifecycle::Parked;
    *kept = false;
}

/// `Grow`, or a promotion's `grow`: `true` when the control thread
/// grows the regions now, the engine serving. Otherwise the grow is `kept` while the engine
/// starts, whose session and regions do not exist yet, while it is parked, whose regions keep
/// what the buffer pool holds until its promotion resizes them (`epoch::promote`; a target of the
/// serving epoch's layout shares them with the serving engine), and while it drains, whose
/// regions shrink; it applies once a promotion makes the engine serve, one that cancelled a drain
/// included, and a drain that parks the engine drops it ([`drained`]). A stopped or failed
/// engine grows nothing.
pub(crate) fn grow(lifecycle: Lifecycle, kept: &mut bool) -> bool {
    match lifecycle {
        Lifecycle::Serving => true,
        Lifecycle::Starting | Lifecycle::Parked | Lifecycle::Draining => {
            *kept = true;
            false
        }
        Lifecycle::Stopped | Lifecycle::Failed => false,
    }
}

/// `Promote`: `Ok(true)` when the control thread opens admission immediately (whether the engine
/// is parked or still draining — aligning with `Convergence.tla` so rollback promotions cancel an
/// in-flight or stuck drain without waiting for `Drained`), and the report that responds to it at
/// once otherwise: `serving`, the acknowledgement of an engine that serves already, or a refusal.
pub(crate) fn promote(lifecycle: &mut Lifecycle, serving: Report) -> Result<bool, Report> {
    match *lifecycle {
        Lifecycle::Parked | Lifecycle::Draining => Ok(true),
        Lifecycle::Serving => Err(serving),
        state @ (Lifecycle::Starting | Lifecycle::Stopped | Lifecycle::Failed) => Err(fault(
            proto::process::FaultKind::Promote,
            format!(
                "an engine that is {} cannot be promoted: only a parked or draining engine is",
                state.name()
            ),
            None,
        )),
    }
}

/// `Prepare`: the number of the generation to prepare, `given` (the daemon's number,
/// `proto::GENERATIONS`), or one past `numbered`, the highest number the engine prepared or
/// executes, when the daemon gives none (0, a connection of an earlier version); or the
/// `PrepareFailed` that refuses it, changing nothing. A given number not above `numbered` is
/// refused: it may name a generation the engine ran or rolled back, whose graphs and whose
/// record as rolled back would then be another generation's.
pub(crate) fn prepare(
    lifecycle: Lifecycle,
    update: &mut Update,
    numbered: u64,
    given: u64,
) -> Result<u64, Report> {
    if lifecycle != Lifecycle::Serving {
        return Err(prepare_failed(format!(
            "only a serving engine prepares a generation, and this one is {}",
            lifecycle.name()
        )));
    }
    if *update != Update::Steady {
        let reason = match *update {
            Update::Program => "a host-program update is already in flight".to_owned(),
            other => format!("a generation update is already in flight ({other:?})"),
        };
        return Err(prepare_failed(reason));
    }

    let generation = match given {
        0 => numbered + 1,
        given if given <= numbered => {
            return Err(prepare_failed(format!(
                "generation {given} is not above generation {numbered}, the highest the engine \
                 prepared or executes"
            )));
        }
        given => given,
    };
    *update = Update::Preparing(generation);
    Ok(generation)
}

/// `ApplyProgram` / `install_program`: occupies the update state machine (`Update::Program`)
/// before dispatching to `Lane::Detached("work")` or `Lane::Serial`, preventing concurrent
/// `Prepare` or `ApplyProgram` commands from interleaving while queued or in flight.
pub(crate) fn begin_program(lifecycle: Lifecycle, update: &mut Update) -> Result<(), String> {
    if let Some(refusal) = lifecycle.boundary_refusal() {
        return Err(refusal.to_owned());
    }
    match *update {
        Update::Steady => {
            *update = Update::Program;
            Ok(())
        }
        Update::Program => Err("a host-program update is already in progress".to_owned()),
        Update::Preparing(_) | Update::Prepared(_) | Update::Trial(_) | Update::Committing(_) => {
            Err("a generation update is already in progress".to_owned())
        }
    }
}

/// Completes an in-flight host-program update (`Update::Program`), deterministically restoring
/// `Update::Steady` on success, decline, or error. Returns `true` when `Update::Program` was
/// released.
pub(crate) fn end_program(update: &mut Update) -> bool {
    if *update != Update::Program {
        return false;
    }
    *update = Update::Steady;
    true
}

/// The generation whose commit a `Prepare` arriving now waits for: the update is `Committing`,
/// and its commit still releases the generation the trial kept, which a preparation would find
/// held. The caller keeps the prepare and takes it once the commit ended ([`commit_ended`]).
/// `None` when a prepare is taken at once.
pub(crate) fn waits_for_commit(update: Update) -> Option<u64> {
    match update {
        Update::Committing(generation) => Some(generation),
        Update::Steady
        | Update::Program
        | Update::Preparing(_)
        | Update::Prepared(_)
        | Update::Trial(_) => None,
    }
}

/// What a `Prepare` of a newer update does with what an ended update left on the engine.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Stale {
    /// The generation preparing or prepared is discarded, as a rollback discards it; the engine
    /// is steady again.
    Discard(u64),
    /// The generation on trial is committed, as a commit commits it.
    Commit,
}

/// A `Prepare` of update `next` while the engine still holds what update `in_flight` left: the
/// daemon numbers its updates in increasing order and runs one at a time, so a newer update's
/// prepare means the older update ended without this engine taking its last command (one that
/// did not reach it). A generation preparing or prepared is discarded (`Stale::Discard`, the
/// engine steady from here on). A generation on trial is committed (`Stale::Commit`, which the
/// caller carries out): an update ends rolled back only once every node rolled back, exited or
/// failed, and a node on trial whose rollback did not reach it is stopped, its rollback ending at
/// its exit; so a living engine on trial that takes a newer prepare had its update committed.
/// `None` when nothing is held, or the prepare is not of a newer update.
pub(crate) fn superseded(update: &mut Update, in_flight: u64, next: u64) -> Option<Stale> {
    if next <= in_flight {
        return None;
    }
    match *update {
        Update::Preparing(generation) | Update::Prepared(generation) => {
            *update = Update::Steady;
            Some(Stale::Discard(generation))
        }
        Update::Trial(_) => Some(Stale::Commit),
        // A commit or host-program swap in flight is never discarded by `superseded`.
        Update::Steady | Update::Program | Update::Committing(_) => None,
    }
}

/// The preparation of `generation` ended: true when the update still waits for it, which is then
/// prepared; false when a rollback or a drain discarded it meanwhile, and what it built is the
/// caller's to discard.
pub(crate) fn prepared(update: &mut Update, generation: u64) -> bool {
    if *update != Update::Preparing(generation) {
        return false;
    }
    *update = Update::Prepared(generation);
    true
}

/// The preparation of `generation` failed: nothing changed, and the update ends if it still
/// waited for it.
pub(crate) fn prepare_ended(update: &mut Update, generation: u64) {
    if *update == Update::Preparing(generation) {
        *update = Update::Steady;
    }
}

/// `Switch { generation }`: accepted when it names the prepared generation of a serving engine,
/// which goes on trial; otherwise the `PrepareFailed` that refuses it, changing nothing.
pub(crate) fn switch(
    lifecycle: Lifecycle,
    update: &mut Update,
    generation: u64,
) -> Result<(), Report> {
    // "Prepared nothing" and "prepared another" are one refusal to the daemon and two faults in
    // the log, so the reason names which.
    let refusal = match *update {
        Update::Prepared(prepared) if prepared == generation && lifecycle == Lifecycle::Serving => {
            *update = Update::Trial(generation);
            return Ok(());
        }
        Update::Prepared(_) if lifecycle != Lifecycle::Serving => format!(
            "a switch to generation {generation} of an engine that is {}: a generation is \
             switched to at a batch boundary of a serving engine",
            lifecycle.name()
        ),
        Update::Prepared(prepared) => format!(
            "a switch to generation {generation}, while this engine holds generation {prepared} \
             prepared"
        ),
        Update::Preparing(preparing) => format!(
            "a switch to generation {generation}, while generation {preparing} is still being \
             prepared"
        ),
        Update::Steady | Update::Program | Update::Trial(_) | Update::Committing(_) => format!(
            "a switch to generation {generation}, which this engine prepared nothing for: the \
             preparation failed or never arrived"
        ),
    };
    Err(prepare_failed(refusal))
}

/// The switch to `generation` failed: the previous generation executes again and the update
/// ends. False when the update had moved on, which then holds as it is.
pub(crate) fn switch_failed(update: &mut Update, generation: u64) -> bool {
    if *update != Update::Trial(generation) {
        return false;
    }
    *update = Update::Steady;
    true
}

/// `Commit`: the generation on trial, which is committing until its job ended ([`commit_ended`]);
/// `None` while that generation's commit is in flight already, whose end responds. Otherwise the
/// report that responds at once: `Committed` again when nothing is on trial and nothing is in
/// flight, and a `RolledBack` stating that nothing is on trial while a generation is prepared or
/// being prepared, which waits on for its switch.
pub(crate) fn commit(update: &mut Update, executing: u64) -> Result<Option<u64>, Report> {
    match *update {
        Update::Trial(generation) => {
            *update = Update::Committing(generation);
            Ok(Some(generation))
        }
        Update::Committing(_) => Ok(None),
        Update::Steady => Err(committed()),
        Update::Program => Err(rolled_back(format!(
            "a host-program update is in flight: generation {executing} executes"
        ))),
        Update::Preparing(generation) | Update::Prepared(generation) => Err(rolled_back(format!(
            "the commit names generation {generation}, which is not on trial: generation \
             {executing} executes"
        ))),
    }
}

/// The commit in flight ended, committed or turned into a rollback by a switch that failed before
/// it: the engine is steady again, and a prepare that waited for it is taken now. The generation
/// that was committing; `None` when no commit was in flight.
pub(crate) fn commit_ended(update: &mut Update) -> Option<u64> {
    let Update::Committing(generation) = *update else {
        return None;
    };
    *update = Update::Steady;
    Some(generation)
}

/// `Rollback` of an engine in `lifecycle`: the generation left, and whether it executed (a switch
/// back at a batch boundary) or was only prepared (a discard); otherwise the report that responds
/// at once: the `RolledBack` for `reason` when no update is in flight and what the command asks
/// for holds already, or the `Fault` that refuses the switch back of a trial while the engine
/// drains, which leaves the trial as it is.
pub(crate) fn rollback(
    lifecycle: Lifecycle,
    update: &mut Update,
    reason: &str,
) -> Result<(u64, bool), Report> {
    let left = match *update {
        Update::Trial(generation) => {
            if let Some(refusal) = lifecycle.boundary_refusal() {
                return Err(fault(
                    proto::process::FaultKind::Rollback,
                    format!("generation {generation} stays on trial: {refusal}"),
                    None,
                ));
            }
            (generation, true)
        }
        Update::Preparing(generation) | Update::Prepared(generation) => (generation, false),
        // A committed generation or in-flight host-program swap is not rolled back here.
        Update::Steady | Update::Program | Update::Committing(_) => {
            return Err(rolled_back(reason.to_owned()));
        }
    };
    *update = Update::Steady;
    Ok(left)
}

/// A failure that is not process-fatal (non-finite logits, a policy fault) in an engine in
/// `lifecycle`: the generation on trial, which rolls back by itself; `None` outside a trial, and
/// while the engine drains, where the failure is reported and changes nothing.
pub(crate) fn fault_on_trial(lifecycle: Lifecycle, update: &mut Update) -> Option<u64> {
    let Update::Trial(generation) = *update else {
        return None;
    };
    if lifecycle.boundary_refusal().is_some() {
        return None;
    }
    *update = Update::Steady;
    Some(generation)
}

/// A drain began: an update that no switch took any more is discarded, and its generation
/// returned; a generation on trial stays on trial.
pub(crate) fn discarded_by_drain(update: &mut Update) -> Option<u64> {
    match *update {
        Update::Preparing(generation) | Update::Prepared(generation) => {
            *update = Update::Steady;
            Some(generation)
        }
        Update::Steady | Update::Program | Update::Trial(_) | Update::Committing(_) => None,
    }
}

/// A report of `kind`.
pub(crate) fn report(kind: report::Kind) -> Report {
    Report { kind: Some(kind) }
}

/// `Serving` at `generation`, for an engine launched at `launch_generation`, with the key of every
/// module the process loaded, which the daemon adds to the revision's record.
pub(crate) fn serving(launch_generation: u64, generation: u64) -> Report {
    report(report::Kind::Serving(proto::process::Serving {
        launch_generation,
        generation,
        module_keys: crate::modules::kernels::loaded_keys(),
    }))
}

/// `Parked` at `generation`, for an engine launched at `launch_generation` whose start opened
/// regions another epoch created segments of (`shares_regions`; `None` for a peer, which opens
/// none), with the key of every module the process loaded, which the daemon adds to the
/// revision's record, and how its shadow sandbox compared an epoch update's target with its
/// predecessor: what it could not compare (`uncompared`, each with the reason) and the sample
/// it calibrated the bounds it admitted the target under on (`calibration`, `None` when it
/// calibrated none).
pub(crate) fn parked(
    launch_generation: u64,
    generation: u64,
    shares_regions: Option<bool>,
    (uncompared, calibration): (Vec<String>, Option<CalibrationSample>),
) -> Report {
    report(report::Kind::Parked(proto::process::Parked {
        launch_generation,
        generation,
        shares_regions,
        module_keys: crate::modules::kernels::loaded_keys(),
        uncompared,
        calibration_rows: calibration.map(|sample| sample.rows),
        calibration_placements: calibration.map(|sample| sample.placements),
    }))
}

/// `Drained` of `epoch`.
pub(crate) fn drained_report(epoch: u64) -> Report {
    report(report::Kind::Drained(proto::process::Drained { epoch }))
}

/// `PrepareFailed` for `reason`; the engine names its update when it sends it ([`tagged`]).
pub(crate) fn prepare_failed(reason: String) -> Report {
    report(report::Kind::PrepareFailed(proto::process::PrepareFailed {
        reason,
        update: 0,
    }))
}

/// `report` naming update `update` when it is a report a generation command causes (`Prepared`,
/// `PrepareFailed`, `Switched`, `Committed`, `RolledBack`) and names none yet
/// (`proto::UPDATE_TAGS`); any other report as it is.
pub(crate) fn tagged(mut report: Report, update: u64) -> Report {
    match report.kind.as_mut() {
        Some(report::Kind::Prepared(prepared)) if prepared.update == 0 => prepared.update = update,
        Some(report::Kind::PrepareFailed(failed)) if failed.update == 0 => failed.update = update,
        Some(report::Kind::Switched(switched)) if switched.update == 0 => switched.update = update,
        Some(report::Kind::Committed(committed)) if committed.update == 0 => {
            committed.update = update;
        }
        Some(report::Kind::RolledBack(rolled)) if rolled.update == 0 => rolled.update = update,
        _ => {}
    }
    report
}

/// `Committed`.
pub(crate) fn committed() -> Report {
    report(report::Kind::Committed(proto::process::Committed::default()))
}

/// `RolledBack` for `reason`.
pub(crate) fn rolled_back(reason: String) -> Report {
    report(report::Kind::RolledBack(proto::process::RolledBack {
        reason,
        update: 0,
    }))
}

/// A `Fault` of `kind`, on device `device` when it names one.
pub(crate) fn fault(
    kind: proto::process::FaultKind,
    reason: String,
    device: Option<u32>,
) -> Report {
    report(report::Kind::Fault(proto::process::Fault {
        kind: kind.into(),
        reason,
        device,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The launch generation and the generation of the engines of these tests.
    const LAUNCH: u64 = 7;

    fn kind(report: &Report) -> &report::Kind {
        report.kind.as_ref().expect("a report states its kind")
    }

    /// A serving engine whose generation 2 is on trial.
    fn on_trial() -> Update {
        let mut update = Update::Steady;
        assert_eq!(prepare(Lifecycle::Serving, &mut update, 1, 0), Ok(2));
        assert!(prepared(&mut update, 2));
        assert_eq!(switch(Lifecycle::Serving, &mut update, 2), Ok(()));
        update
    }

    #[test]
    fn a_start_ends_serving_or_parked_as_its_launch_states() {
        assert_eq!(started(false), Lifecycle::Serving);
        assert_eq!(started(false).state(), EngineState::Serving);
        assert_eq!(started(false).admission(), Admission::Admit);

        assert_eq!(started(true), Lifecycle::Parked);
        assert_eq!(started(true).state(), EngineState::Parked);
        assert_ne!(started(true).admission(), Admission::Admit);
    }

    /// Only a serving engine admits. A drained engine, draining or parked, hands a request it
    /// was sent back to the daemon to submit where the deployment serves; an engine that serves
    /// nothing yet or nothing more refuses it.
    #[test]
    fn only_a_serving_engine_admits_and_a_drained_one_hands_requests_back() {
        for drained in [Lifecycle::Draining, Lifecycle::Parked] {
            assert_eq!(drained.admission(), Admission::HandBack, "{drained:?}");
        }
        for refusing in [Lifecycle::Starting, Lifecycle::Stopped, Lifecycle::Failed] {
            assert!(
                matches!(refusing.admission(), Admission::Refuse(_)),
                "{refusing:?} did not refuse"
            );
        }
        assert_eq!(Lifecycle::Starting.state(), EngineState::Starting);
        assert_eq!(Lifecycle::Draining.state(), EngineState::Draining);
        assert_eq!(Lifecycle::Stopped.state(), EngineState::Stopped);
        assert_eq!(Lifecycle::Failed.state(), EngineState::Failed);
    }

    #[test]
    fn a_drain_of_a_serving_engine_drains_and_parks_it() {
        let mut lifecycle = Lifecycle::Serving;
        assert_eq!(drain(&mut lifecycle, 4), Ok(true));
        assert_eq!(lifecycle.state(), EngineState::Draining);
        assert_eq!(lifecycle.admission(), Admission::HandBack);

        drained(&mut lifecycle, &mut false);
        assert_eq!(lifecycle, Lifecycle::Parked);
    }

    #[test]
    fn a_second_drain_is_responded_to_by_the_drain_in_flight() {
        let mut lifecycle = Lifecycle::Serving;
        assert_eq!(drain(&mut lifecycle, 4), Ok(true));
        assert_eq!(drain(&mut lifecycle, 4), Ok(false));
        assert_eq!(lifecycle, Lifecycle::Draining);
    }

    #[test]
    fn a_parked_engine_responds_to_a_drain_at_once() {
        let mut lifecycle = Lifecycle::Parked;
        let report = drain(&mut lifecycle, 9).expect_err("nothing to drain");
        assert_eq!(
            kind(&report),
            &report::Kind::Drained(proto::process::Drained { epoch: 9 })
        );
        assert_eq!(lifecycle, Lifecycle::Parked);
    }

    #[test]
    fn a_promotion_of_a_parked_engine_opens_admission() {
        let mut lifecycle = Lifecycle::Parked;
        assert_eq!(promote(&mut lifecycle, serving(LAUNCH, 1)), Ok(true));
        // The engine serves once admission opened, which the control thread states.
        assert_eq!(lifecycle, Lifecycle::Parked);
    }

    #[test]
    fn a_promotion_of_a_serving_engine_is_acknowledged_again() {
        let mut lifecycle = Lifecycle::Serving;
        let report = promote(&mut lifecycle, serving(LAUNCH, 3)).expect_err("serves already");
        assert_eq!(
            kind(&report),
            &report::Kind::Serving(proto::process::Serving {
                launch_generation: LAUNCH,
                generation: 3,
                module_keys: Vec::new(),
            })
        );
        assert_eq!(lifecycle, Lifecycle::Serving);
    }

    #[test]
    fn a_promotion_during_a_drain_opens_admission_immediately() {
        let mut lifecycle = Lifecycle::Serving;
        assert_eq!(drain(&mut lifecycle, 4), Ok(true));
        assert_eq!(promote(&mut lifecycle, serving(LAUNCH, 1)), Ok(true));
        // Still Draining until the control thread's `opened()` completes and moves it to Serving.
        assert_eq!(lifecycle, Lifecycle::Draining);
    }

    #[test]
    fn a_grow_applies_at_once_to_an_engine_that_serves() {
        let mut kept = false;
        assert!(grow(Lifecycle::Serving, &mut kept));
        assert!(!kept);
        // A stopped or failed engine grows nothing, now or later.
        for state in [Lifecycle::Stopped, Lifecycle::Failed] {
            let mut kept = false;
            assert!(!grow(state, &mut kept));
            assert!(!kept);
        }
    }

    #[test]
    fn a_grow_during_the_start_or_while_parked_is_kept_until_the_engine_serves() {
        // The start's session and regions do not exist yet, and a parked engine's regions keep
        // their sizes until its promotion.
        for state in [Lifecycle::Starting, Lifecycle::Parked] {
            let mut kept = false;
            assert!(!grow(state, &mut kept));
            assert!(kept, "{state:?}");
        }
    }

    #[test]
    fn a_promotion_that_cancels_a_drain_keeps_its_grow_until_opened() {
        let mut lifecycle = Lifecycle::Serving;
        let mut kept = false;
        assert_eq!(drain(&mut lifecycle, 4), Ok(true));

        // Promote requests immediate admission opening; its grow is kept until `opened()` moves
        // the lifecycle to `Serving` and applies `grow_kept()`.
        assert_eq!(promote(&mut lifecycle, serving(LAUNCH, 1)), Ok(true));
        assert!(!grow(lifecycle, &mut kept));
        assert!(kept);
    }

    #[test]
    fn a_grow_kept_through_a_drain_that_parks_the_engine_is_dropped() {
        let mut lifecycle = Lifecycle::Serving;
        let mut kept = false;
        assert_eq!(drain(&mut lifecycle, 4), Ok(true));
        assert!(!grow(lifecycle, &mut kept));

        // No promotion: the memory the drain gave back is the serving epoch's.
        drained(&mut lifecycle, &mut kept);
        assert!(!kept);
    }

    #[test]
    fn an_engine_that_is_not_ready_refuses_drain_and_promote() {
        for state in [Lifecycle::Starting, Lifecycle::Stopped, Lifecycle::Failed] {
            let mut lifecycle = state;
            let report = drain(&mut lifecycle, 4).expect_err("a drain was taken");
            assert!(matches!(kind(&report), report::Kind::Fault(_)));
            let report = promote(&mut lifecycle, serving(LAUNCH, 1)).expect_err("promoted");
            assert!(matches!(kind(&report), report::Kind::Fault(_)));
            assert_eq!(lifecycle, state);
        }
    }

    #[test]
    fn a_generation_is_prepared_switched_to_and_committed() {
        let mut update = Update::Steady;
        assert_eq!(prepare(Lifecycle::Serving, &mut update, 1, 0), Ok(2));
        assert_eq!(update, Update::Preparing(2));

        assert!(prepared(&mut update, 2));
        assert_eq!(update, Update::Prepared(2));

        assert_eq!(switch(Lifecycle::Serving, &mut update, 2), Ok(()));
        assert_eq!(update, Update::Trial(2));

        assert_eq!(commit(&mut update, 2), Ok(Some(2)));
        assert_eq!(update, Update::Committing(2));
        assert_eq!(commit_ended(&mut update), Some(2));
        assert_eq!(update, Update::Steady);
    }

    /// The next update's prepare that arrives while the commit's job still releases the kept
    /// generation waits for that job: it neither prepares beside the kept generation nor is
    /// refused, and once the commit ended it prepares the generation after the committed one.
    #[test]
    fn a_prepare_during_a_commit_waits_for_the_commit_to_end() {
        let mut update = on_trial();
        assert_eq!(commit(&mut update, 2), Ok(Some(2)));

        // The prepare of update 2 neither supersedes the commit of update 1 nor begins.
        assert_eq!(superseded(&mut update, 1, 2), None);
        assert_eq!(waits_for_commit(update), Some(2));
        assert_eq!(update, Update::Committing(2));

        // The commit in flight answers a repeated commit, and nothing else changes it: no switch
        // finds a prepared generation, no rollback or fault returns to the released one, and a
        // drain keeps it.
        assert_eq!(commit(&mut update, 2), Ok(None));
        assert!(switch(Lifecycle::Serving, &mut update, 3).is_err());
        let report = rollback(Lifecycle::Serving, &mut update, "late").expect_err("rolled back");
        assert!(matches!(kind(&report), report::Kind::RolledBack(_)));
        assert_eq!(fault_on_trial(Lifecycle::Serving, &mut update), None);
        assert_eq!(discarded_by_drain(&mut update), None);
        assert_eq!(update, Update::Committing(2));

        // The commit's end takes the waiting prepare.
        assert_eq!(commit_ended(&mut update), Some(2));
        assert_eq!(waits_for_commit(update), None);
        assert_eq!(prepare(Lifecycle::Serving, &mut update, 2, 3), Ok(3));
        assert_eq!(update, Update::Preparing(3));

        // Only a commit in flight ends.
        assert_eq!(commit_ended(&mut update), None);
        assert_eq!(update, Update::Preparing(3));
    }

    #[test]
    fn a_prepare_is_refused_unless_a_serving_engine_is_steady() {
        let mut update = Update::Steady;
        for lifecycle in [
            Lifecycle::Starting,
            Lifecycle::Parked,
            Lifecycle::Draining,
            Lifecycle::Stopped,
            Lifecycle::Failed,
        ] {
            let report = prepare(lifecycle, &mut update, 1, 0).expect_err("prepared");
            assert!(matches!(kind(&report), report::Kind::PrepareFailed(_)));
            assert_eq!(update, Update::Steady);
        }

        for mut busy in [Update::Preparing(2), Update::Prepared(2), Update::Trial(2)] {
            let before = busy;
            let report = prepare(Lifecycle::Serving, &mut busy, 1, 0).expect_err("a second update");
            assert!(matches!(kind(&report), report::Kind::PrepareFailed(_)));
            assert_eq!(busy, before);
        }
    }

    /// An engine left prepared by an update that ended without its rollback reaching it (an
    /// undelivered switch or rollback) prepares the next update: the newer prepare discards the
    /// stale generation, and the engine prepares the newer update's.
    #[test]
    fn a_newer_update_discards_a_stale_preparation() {
        for stale in [Update::Preparing(2), Update::Prepared(2)] {
            let mut update = stale;
            assert_eq!(superseded(&mut update, 1, 2), Some(Stale::Discard(2)));
            assert_eq!(update, Update::Steady);
            // Update 2's generation is numbered past the discarded one.
            assert_eq!(prepare(Lifecycle::Serving, &mut update, 2, 3), Ok(3));
            assert_eq!(update, Update::Preparing(3));
        }

        // A prepare of the update in flight, or of an older one, keeps what is held and is
        // refused.
        for (held, next) in [
            (Update::Prepared(2), 1),
            (Update::Prepared(2), 0),
            (Update::Trial(2), 1),
        ] {
            let mut update = held;
            assert_eq!(superseded(&mut update, 1, next), None);
            assert_eq!(update, held);
            let report = prepare(Lifecycle::Serving, &mut update, 1, 0).expect_err("prepared");
            assert!(matches!(kind(&report), report::Kind::PrepareFailed(_)));
        }
    }

    /// An engine on trial whose commit did not reach it takes the next update's prepare: the
    /// trial is committed first, and the next generation prepares past it once that commit ended.
    #[test]
    fn a_newer_update_commits_a_trial_its_commit_did_not_reach() {
        let mut update = Update::Trial(2);
        assert_eq!(superseded(&mut update, 1, 2), Some(Stale::Commit));
        assert_eq!(update, Update::Trial(2));
        assert_eq!(commit(&mut update, 2), Ok(Some(2)));
        // The newer prepare waits for that commit's end.
        assert_eq!(waits_for_commit(update), Some(2));
        assert_eq!(commit_ended(&mut update), Some(2));
        assert_eq!(prepare(Lifecycle::Serving, &mut update, 2, 0), Ok(3));
        assert_eq!(update, Update::Preparing(3));
    }

    /// An engine prepares the number the daemon gives (`proto::GENERATIONS`), however far past
    /// the executing generation, and refuses one not above every number it prepared or executes:
    /// a generation it rolled back keeps its number to itself. With none given (a daemon of an
    /// earlier version) it numbers the generation one past every number it prepared or executes.
    #[test]
    fn an_engine_prepares_the_given_generation_and_refuses_one_it_numbered() {
        let mut update = Update::Steady;
        assert_eq!(prepare(Lifecycle::Serving, &mut update, 2, 5), Ok(5));
        assert_eq!(update, Update::Preparing(5));

        // Executing 2 after a rollback of 3 and 4: neither number, nor the executing one, is
        // prepared again.
        for given in [2, 3, 4] {
            let mut update = Update::Steady;
            let report = prepare(Lifecycle::Serving, &mut update, 4, given).expect_err("numbered");
            assert!(matches!(kind(&report), report::Kind::PrepareFailed(_)));
            assert_eq!(update, Update::Steady);
        }

        let mut update = Update::Steady;
        assert_eq!(prepare(Lifecycle::Serving, &mut update, 4, 0), Ok(5));
    }

    #[test]
    fn a_failed_preparation_ends_the_update_and_changes_nothing_else() {
        let mut update = Update::Steady;
        assert_eq!(prepare(Lifecycle::Serving, &mut update, 1, 0), Ok(2));
        prepare_ended(&mut update, 2);
        assert_eq!(update, Update::Steady);

        // The switch the daemon may still send finds nothing prepared.
        let report = switch(Lifecycle::Serving, &mut update, 2).expect_err("switched");
        assert!(matches!(kind(&report), report::Kind::PrepareFailed(_)));
    }

    #[test]
    fn a_preparation_discarded_meanwhile_is_not_prepared() {
        let mut update = Update::Steady;
        assert_eq!(prepare(Lifecycle::Serving, &mut update, 1, 0), Ok(2));
        assert_eq!(
            rollback(Lifecycle::Serving, &mut update, "abandoned"),
            Ok((2, false))
        );

        assert!(!prepared(&mut update, 2));
        assert_eq!(update, Update::Steady);
        // An end of the discarded preparation changes nothing either.
        prepare_ended(&mut update, 2);
        assert_eq!(update, Update::Steady);
    }

    #[test]
    fn a_switch_names_the_generation_a_serving_engine_prepared() {
        let mut update = Update::Steady;
        assert_eq!(prepare(Lifecycle::Serving, &mut update, 1, 0), Ok(2));
        // Still preparing.
        assert!(switch(Lifecycle::Serving, &mut update, 2).is_err());
        assert!(prepared(&mut update, 2));
        // Another generation than the one prepared.
        assert!(switch(Lifecycle::Serving, &mut update, 3).is_err());
        // A drained engine reaches no batch boundary.
        let draining = Lifecycle::Draining;
        assert!(switch(draining, &mut update, 2).is_err());
        assert_eq!(update, Update::Prepared(2));

        assert_eq!(switch(Lifecycle::Serving, &mut update, 2), Ok(()));
        // A second switch finds the generation on trial already.
        let report = switch(Lifecycle::Serving, &mut update, 2).expect_err("switched twice");
        assert!(matches!(kind(&report), report::Kind::PrepareFailed(_)));
        assert_eq!(update, Update::Trial(2));
    }

    #[test]
    fn a_failed_switch_ends_the_trial() {
        let mut update = on_trial();
        assert!(switch_failed(&mut update, 2));
        assert_eq!(update, Update::Steady);
        assert!(!switch_failed(&mut update, 2));
    }

    #[test]
    fn a_commit_with_nothing_on_trial_is_responded_to_at_once() {
        let mut update = Update::Steady;
        let report = commit(&mut update, 1).expect_err("committed nothing");
        assert!(matches!(kind(&report), report::Kind::Committed(_)));

        for mut waiting in [Update::Preparing(2), Update::Prepared(2)] {
            let before = waiting;
            let report = commit(&mut waiting, 1).expect_err("committed what never executed");
            assert!(matches!(kind(&report), report::Kind::RolledBack(_)));
            assert_eq!(waiting, before);
        }
    }

    #[test]
    fn a_rollback_on_trial_switches_back_and_one_before_the_switch_discards() {
        let mut update = on_trial();
        assert_eq!(
            rollback(Lifecycle::Serving, &mut update, "the operator decided"),
            Ok((2, true))
        );
        assert_eq!(update, Update::Steady);

        for mut before in [Update::Preparing(2), Update::Prepared(2)] {
            assert_eq!(
                rollback(Lifecycle::Serving, &mut before, "abandoned"),
                Ok((2, false))
            );
            assert_eq!(before, Update::Steady);
        }
    }

    #[test]
    fn a_rollback_with_no_update_in_flight_is_acknowledged_with_its_reason() {
        let mut update = Update::Steady;
        let report = rollback(Lifecycle::Serving, &mut update, "a peer failed")
            .expect_err("rolled back nothing");
        assert_eq!(
            kind(&report),
            &report::Kind::RolledBack(proto::process::RolledBack {
                reason: "a peer failed".to_owned(),
                update: 0,
            })
        );
        assert_eq!(update, Update::Steady);
    }

    #[test]
    fn a_fault_rolls_a_trial_back_and_changes_nothing_outside_one() {
        let mut update = on_trial();
        assert_eq!(fault_on_trial(Lifecycle::Serving, &mut update), Some(2));
        assert_eq!(update, Update::Steady);

        for mut outside in [Update::Steady, Update::Preparing(2), Update::Prepared(2)] {
            let before = outside;
            assert_eq!(fault_on_trial(Lifecycle::Serving, &mut outside), None);
            assert_eq!(outside, before);
        }
    }

    #[test]
    fn a_draining_engine_keeps_its_trial_until_it_is_drained() {
        let draining = Lifecycle::Draining;
        assert!(draining.boundary_refusal().is_some());
        for state in [Lifecycle::Serving, Lifecycle::Parked] {
            assert_eq!(state.boundary_refusal(), None, "{state:?}");
        }

        // A switch back would resume the schedulers mid-drain: the daemon's rollback is refused
        // and a fault rolls nothing back, the trial left as it is.
        let mut update = on_trial();
        let report = rollback(draining, &mut update, "the operator decided")
            .expect_err("switched back while draining");
        assert!(matches!(kind(&report), report::Kind::Fault(_)));
        assert_eq!(fault_on_trial(draining, &mut update), None);
        assert_eq!(update, Update::Trial(2));

        // What only a preparation built is discarded without a pause.
        let mut prepared = Update::Prepared(2);
        assert_eq!(
            rollback(draining, &mut prepared, "abandoned"),
            Ok((2, false))
        );

        // Once drained, the trial switches back.
        let parked = Lifecycle::Parked;
        assert_eq!(
            rollback(parked, &mut update, "the operator decided"),
            Ok((2, true))
        );
    }

    #[test]
    fn a_drain_discards_an_update_no_switch_took_and_keeps_a_trial() {
        for mut waiting in [Update::Preparing(2), Update::Prepared(2)] {
            assert_eq!(discarded_by_drain(&mut waiting), Some(2));
            assert_eq!(waiting, Update::Steady);
        }

        let mut update = on_trial();
        assert_eq!(discarded_by_drain(&mut update), None);
        assert_eq!(update, Update::Trial(2));

        let mut steady = Update::Steady;
        assert_eq!(discarded_by_drain(&mut steady), None);
    }

    #[test]
    fn program_update_occupies_state_machine_and_blocks_interleaving_until_released() {
        let mut update = Update::Steady;
        assert_eq!(begin_program(Lifecycle::Serving, &mut update), Ok(()));
        assert_eq!(update, Update::Program);

        // Concurrent `ApplyProgram`, `Prepare`, `Switch`, `Commit`, `Rollback`, `superseded`, and
        // `Drain` cannot interleave or clear `Update::Program` while queued/in flight.
        assert!(begin_program(Lifecycle::Serving, &mut update).is_err());
        assert_eq!(update, Update::Program);

        let prep = prepare(Lifecycle::Serving, &mut update, 1, 2).expect_err("prepare refused");
        assert!(matches!(kind(&prep), report::Kind::PrepareFailed(_)));
        assert_eq!(update, Update::Program);

        assert_eq!(waits_for_commit(update), None);
        assert_eq!(superseded(&mut update, 1, 2), None);
        assert_eq!(update, Update::Program);

        let sw = switch(Lifecycle::Serving, &mut update, 2).expect_err("switch refused");
        assert!(matches!(kind(&sw), report::Kind::PrepareFailed(_)));
        assert_eq!(update, Update::Program);

        let cm = commit(&mut update, 1).expect_err("commit refused");
        assert!(matches!(kind(&cm), report::Kind::RolledBack(_)));
        assert_eq!(update, Update::Program);

        assert_eq!(discarded_by_drain(&mut update), None);
        assert_eq!(update, Update::Program);

        // Deterministic release returns to `Update::Steady` and re-opens `Prepare`/`begin_program`.
        assert!(end_program(&mut update));
        assert_eq!(update, Update::Steady);
        assert!(!end_program(&mut update));
        assert_eq!(prepare(Lifecycle::Serving, &mut update, 1, 2), Ok(2));
        assert!(begin_program(Lifecycle::Serving, &mut update).is_err());
    }
}

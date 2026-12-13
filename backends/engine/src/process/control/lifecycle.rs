//! Wire-report builders and refusal formatters translating [`hlse_core::epoch::EpochControl`]
//! states and directives into daemon protocol frames.
//!
//! All engine lifecycle, generation-update, promotion/drain, and KV growth transitions live inside
//! the Verus-verified [`hlse_core::epoch::EpochControl`] state machine; this module performs pure
//! wire conversion and report construction with no state of its own.

pub(crate) use hlse_core::epoch::{
    Admission, CommitRefusal, Lifecycle, PrepareRefusal, ProgramRefusal, RollbackRefusal,
    SwitchRefusal, Update,
};
use proto::process::{Report, report};
use proto::request::wire::EngineState;

use crate::process::updates::CalibrationSample;

/// The lifecycle state as every request front announces it.
pub(crate) fn engine_state(lifecycle: Lifecycle) -> EngineState {
    match lifecycle {
        Lifecycle::Starting => EngineState::Starting,
        Lifecycle::Parked => EngineState::Parked,
        Lifecycle::Serving => EngineState::Serving,
        Lifecycle::Draining => EngineState::Draining,
        Lifecycle::Stopped => EngineState::Stopped,
        Lifecycle::Failed => EngineState::Failed,
    }
}

/// Human-readable lifecycle name used in protocol refusals.
pub(crate) fn lifecycle_name(lifecycle: Lifecycle) -> &'static str {
    match lifecycle {
        Lifecycle::Starting => "starting",
        Lifecycle::Parked => "parked",
        Lifecycle::Serving => "serving",
        Lifecycle::Draining => "draining",
        Lifecycle::Stopped => "stopped",
        Lifecycle::Failed => "failed",
    }
}

/// Refusal explanation when a batch-boundary operation is rejected while the engine drains.
pub(crate) const BOUNDARY_REFUSAL: &str = "the engine drains, and a pause of its schedulers would end the drain: the operation runs \
     once the engine is drained";

/// Formats a `Drain` refusal report from `EpochControl`.
pub(crate) fn drain_refused(lifecycle: Lifecycle) -> Report {
    fault(
        proto::process::FaultKind::Drain,
        format!(
            "an engine that is {} cannot drain",
            lifecycle_name(lifecycle)
        ),
        None,
    )
}

/// Formats a `Promote` refusal report from `EpochControl`.
pub(crate) fn promote_refused(lifecycle: Lifecycle) -> Report {
    fault(
        proto::process::FaultKind::Promote,
        format!(
            "an engine that is {} cannot be promoted: only a parked or draining engine is",
            lifecycle_name(lifecycle)
        ),
        None,
    )
}

/// Formats a `Prepare` refusal report from `EpochControl`.
pub(crate) fn prepare_refused(reason: PrepareRefusal) -> Report {
    let text = match reason {
        PrepareRefusal::NotServing(lifecycle) => format!(
            "only a serving engine prepares a generation, and this one is {}",
            lifecycle_name(lifecycle)
        ),
        PrepareRefusal::ProgramInFlight => "a host-program update is already in flight".to_owned(),
        PrepareRefusal::UpdateInFlight(other) => {
            format!("a generation update is already in flight ({other:?})")
        }
        PrepareRefusal::GenerationNotAbove { given, numbered } => format!(
            "generation {given} is not above generation {numbered}, the highest the engine \
             prepared or executes"
        ),
        PrepareRefusal::GenerationOverflow { numbered } => {
            format!("generation numbering exhausted at {numbered}")
        }
    };
    prepare_failed(text)
}

/// Formats a `Switch` refusal report from `EpochControl`.
pub(crate) fn switch_refused(reason: SwitchRefusal) -> Report {
    let text = match reason {
        SwitchRefusal::NotServing {
            generation,
            lifecycle,
        } => format!(
            "a switch to generation {generation} of an engine that is {}: a generation is \
             switched to at a batch boundary of a serving engine",
            lifecycle_name(lifecycle)
        ),
        SwitchRefusal::WrongPrepared {
            generation,
            prepared,
        } => format!(
            "a switch to generation {generation}, while this engine holds generation {prepared} \
             prepared"
        ),
        SwitchRefusal::StillPreparing {
            generation,
            preparing,
        } => format!(
            "a switch to generation {generation}, while generation {preparing} is still being \
             prepared"
        ),
        SwitchRefusal::NothingPrepared { generation } => format!(
            "a switch to generation {generation}, which this engine prepared nothing for: the \
             preparation failed or never arrived"
        ),
    };
    prepare_failed(text)
}

/// Formats a `Commit` refusal/immediate-acknowledgement report from `EpochControl`.
pub(crate) fn commit_refused(reason: CommitRefusal) -> Report {
    match reason {
        CommitRefusal::AlreadySteady => committed(),
        CommitRefusal::ProgramInFlight { executing } => rolled_back(format!(
            "a host-program update is in flight: generation {executing} executes"
        )),
        CommitRefusal::NotOnTrial {
            generation,
            executing,
        } => rolled_back(format!(
            "the commit names generation {generation}, which is not on trial: generation \
             {executing} executes"
        )),
    }
}

/// Formats a `Rollback` refusal/immediate-acknowledgement report from `EpochControl`.
pub(crate) fn rollback_refused(reason: RollbackRefusal, caller_reason: String) -> Report {
    match reason {
        RollbackRefusal::DrainingTrial { generation } => fault(
            proto::process::FaultKind::Rollback,
            format!("generation {generation} stays on trial: {BOUNDARY_REFUSAL}"),
            None,
        ),
        RollbackRefusal::NothingToRollBack => rolled_back(caller_reason),
    }
}

/// Formats an `ApplyProgram` refusal string from `EpochControl`.
pub(crate) fn program_refused(reason: ProgramRefusal) -> &'static str {
    match reason {
        ProgramRefusal::Draining => BOUNDARY_REFUSAL,
        ProgramRefusal::ProgramInFlight => "a host-program update is already in progress",
        ProgramRefusal::UpdateInFlight => "a generation update is already in progress",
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
/// predecessor.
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

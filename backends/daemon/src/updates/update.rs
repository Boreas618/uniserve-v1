//! Backend adapter between the daemon's protobuf/epoch types and the pure updater state machine
//! in [`hlse_core::updater`].
//!
//! Every transition, acknowledgement, claim sequence, rollback, and trial decision executes in
//! [`hlse_core::updater::Updater`]. This module only constructs [`core::UpdateConfig`] values
//! from daemon plans, translates protobuf engine events/commands to and from core types, projects
//! [`core::UpdateSnapshot`] into [`UpdateReport`], and bridges [`hlse_core::updater::model`] into
//! `serde_json::Value` for the convergence trace (`tools/verification/convergence`, `Updater.tla`).

use std::time::Duration;

use hlse_core::updater as core;
use proto::admin::{
    EngineCounts, EpochStatus, EpochSwitchReport, Failure, FailureKind, UpdateReport,
};
use proto::process::{self, Report, command, report};
use serde_json::{Value, json};

use crate::epoch::{Epoch, EpochId};
use crate::package::trace::{config_name, name_of};
use crate::supervision::processes::{Event, scope_to_core};

/// Constructs a [`core::Node`] for one engine process the update commands: a serving engine (a
/// scheduler node's main process or a peer's), or a target the epoch form starts.
///
/// The engine has launch generation `launch` on `host`, first rank `rank`, world head launch
/// generation `head`, storage scopes `scopes`, device layout `layout`, and executes epoch `epoch`.
pub(crate) fn node(
    host: String,
    rank: u32,
    launch: u64,
    head: u64,
    scopes: Vec<process::Scope>,
    layout: proto::config::Layout,
    epoch: u64,
) -> core::Node {
    core::Node::new(
        host,
        rank,
        launch,
        head,
        scopes.iter().map(scope_to_core).collect(),
        name_of(&layout),
        epoch,
    )
}

/// Non-core daemon payload retained while an update is in flight so backend effects
/// (`CopySource`, `Spawn`, `Prepare`, `EpochRecorded`) carry full protobuf and configuration
/// objects.
pub(crate) struct ActivePayload {
    pub(crate) target: Epoch,
    pub(crate) launches: Vec<(proto::config::EngineArgs, Vec<u64>)>,
    /// The target epoch of an epoch or recovery update, and its record, which the machine's
    /// records of the epoch write in the epoch table.
    pub(crate) target_epoch: Option<u64>,
    pub(crate) epoch_record: Option<EpochStatus>,
    /// MessagePack-encoded `Vec<proto::replay::ReplayBatch>` captured from the leader's
    /// real-traffic `ReplayBuffer` for pre-switch `Sanitizer` verification.
    pub(crate) replay_batches: Vec<u8>,
}

impl ActivePayload {
    /// Attaches MessagePack-encoded real `ReplayBatch` snapshots from `Leader::replay_buffer()`
    /// to carry on `Prepare` / `HoldSanitizer` commands for pre-switch `Sanitizer` verification.
    pub(crate) fn with_replay_batches(mut self, replay_batches: Vec<u8>) -> Self {
        self.replay_batches = replay_batches;
        self
    }
}

/// Builds a [`core::UpdateConfig`] and [`ActivePayload`] for a generation update: the serving
/// engines `nodes` prepare `target`'s root package's module and graphs and switch to them.
pub(crate) fn generation(
    number: u64,
    target: Epoch,
    serving: EpochId,
    group: String,
    nodes: Vec<core::Node>,
    trial: Duration,
) -> (core::UpdateConfig, ActivePayload) {
    build_spec(
        (number, serving.number(), group),
        target,
        nodes,
        trial,
        core::UpdateForm::Generation,
        Vec::new(),
        None,
    )
}

/// Builds a [`core::UpdateConfig`] and [`ActivePayload`] for a program update: the serving engines
/// `nodes` take `target`'s program at their next step, and once committed the parked standbys
/// `standbys` install it too.
pub(crate) fn program(
    number: u64,
    target: Epoch,
    serving: EpochId,
    group: String,
    nodes: Vec<core::Node>,
    standbys: Vec<(String, u64)>,
    trial: Duration,
) -> (core::UpdateConfig, ActivePayload) {
    build_spec(
        (number, serving.number(), group),
        target,
        nodes,
        trial,
        core::UpdateForm::Program { standbys },
        Vec::new(),
        None,
    )
}

/// Builds a [`core::UpdateConfig`] and [`ActivePayload`] for a recovery: the replicas whose engines
/// are gone start again directly at `record.epoch` (`target`'s configuration), which no engine
/// served before; `serving` is the epoch the deployment served last.
pub(crate) fn recovery(
    number: u64,
    target: Epoch,
    serving: u64,
    group: String,
    record: EpochStatus,
    replicas: Vec<(u64, String)>,
    hosts: Vec<String>,
) -> (core::UpdateConfig, ActivePayload) {
    let epoch = record.epoch;
    build_spec(
        (number, serving, group),
        target,
        Vec::new(),
        Duration::ZERO,
        core::UpdateForm::Recovery {
            epoch,
            replicas,
            hosts,
        },
        Vec::new(),
        Some(record),
    )
}

/// Builds a [`core::EpochPlan`] from daemon launch descriptors, layouts, bystanders, and switch
/// options `(recompute, complete, share, relaunch)`.
pub(crate) fn epoch_plan(
    record: &EpochStatus,
    launches: &[(proto::config::EngineArgs, Vec<u64>)],
    target_layouts: &[proto::config::Layout],
    bystanders: &[core::Node],
    (recompute, complete, share, relaunch): (bool, bool, u32, bool),
) -> core::EpochPlan {
    let target_launches: Vec<core::Node> = launches
        .iter()
        .map(|(args, _)| {
            let scopes = crate::engine::control::host_scopes(&args.engine_config, &args.host);
            core::Node::new(
                args.host.clone(),
                args.rank,
                args.engine,
                args.world
                    .as_ref()
                    .map_or(args.engine, |world| world.scheduler),
                scopes.iter().map(scope_to_core).collect(),
                name_of(&args.engine_config.layout()),
                args.epoch,
            )
        })
        .collect();
    core::EpochPlan {
        epoch: record.epoch,
        modules: config_name(&record.engine_config),
        launches: target_launches,
        recompute,
        complete,
        share,
        relaunch,
        target_layouts: target_layouts.iter().map(name_of).collect(),
        bystanders: bystanders.to_vec(),
    }
}

/// Builds a [`core::UpdateConfig`] and [`ActivePayload`] for an epoch update: `plan`'s target
/// engines start beside the serving engines `nodes`, and service moves to them.
pub(crate) fn epoch(
    (number, serving, group): (u64, EpochId, String),
    target: Epoch,
    nodes: Vec<core::Node>,
    trial: Duration,
    plan: core::EpochPlan,
    record: EpochStatus,
    launches: Vec<(proto::config::EngineArgs, Vec<u64>)>,
) -> (core::UpdateConfig, ActivePayload) {
    build_spec(
        (number, serving.number(), group),
        target,
        nodes,
        trial,
        core::UpdateForm::Epoch(Box::new(plan)),
        launches,
        Some(record),
    )
}

fn build_spec(
    (number, serving_epoch, group): (u64, u64, String),
    target: Epoch,
    nodes: Vec<core::Node>,
    trial: Duration,
    form: core::UpdateForm,
    launches: Vec<(proto::config::EngineArgs, Vec<u64>)>,
    epoch_record: Option<EpochStatus>,
) -> (core::UpdateConfig, ActivePayload) {
    let digest = super::target_digest(&target);
    let target_modules = config_name(&target.engine);
    let has_package_source = target.engine.package.is_some();
    let trial_ns = u64::try_from(trial.as_nanos()).unwrap_or(u64::MAX);
    let target_epoch = epoch_record.as_ref().map(|record| record.epoch);
    let spec = core::UpdateConfig {
        number,
        digest,
        serving_epoch,
        group,
        target_modules,
        has_package_source,
        nodes,
        trial_ns,
        form,
    };
    let payload = ActivePayload {
        target,
        launches,
        target_epoch,
        epoch_record,
        replay_batches: Vec::new(),
    };
    (spec, payload)
}

/// Formats `spec` and `queued_retire` as the convergence trace's `apply` input record.
pub(crate) fn apply_json(spec: &core::UpdateConfig, queued_retire: &[u64]) -> Value {
    let mut record = spec_model_json(spec, queued_retire);
    if let Some(fields) = record.as_object_mut() {
        fields.insert("k".to_owned(), json!("apply"));
    }
    record
}

/// The updater's kind of a failure of kind `kind`. A wrong value an engine computed (non-finite
/// logits, a device fault, corrupt weights) is [`core::FailureKind::Incorrect`], which leaves no
/// replica on a target of the update; every other engine fault is [`core::FailureKind::Fault`].
pub(crate) fn kind_to_core(kind: FailureKind) -> core::FailureKind {
    match kind {
        FailureKind::PrepareFailed => core::FailureKind::PrepareFailed,
        FailureKind::SpawnFailed => core::FailureKind::SpawnFailed,
        FailureKind::ClaimFailed => core::FailureKind::ClaimFailed,
        FailureKind::BuildMismatch => core::FailureKind::BuildMismatch,
        FailureKind::RolledBack => core::FailureKind::RolledBack,
        FailureKind::StaleModules => core::FailureKind::StaleModules,
        FailureKind::ProcessExit => core::FailureKind::ProcessExit,
        FailureKind::Decision => core::FailureKind::Decision,
        FailureKind::Deadline => core::FailureKind::Threshold,
        FailureKind::NonFiniteLogits
        | FailureKind::Fault(
            proto::process::FaultKind::Device | proto::process::FaultKind::Weights,
        ) => core::FailureKind::Incorrect,
        FailureKind::Fault(_) | FailureKind::Stalled | FailureKind::ScheduleRolledBack => {
            core::FailureKind::Fault
        }
    }
}

pub(crate) fn failure_to_core(failure: Failure) -> core::Failure {
    let tag = failure.kind.name();
    core::Failure::with_tag(kind_to_core(failure.kind), failure.reason, tag)
}

/// The admin failure of `failure`: the kind its tag names, which [`failure_to_core`] keeps, or
/// else the kind its updater kind stands for, which maps back to the same updater kind.
pub(crate) fn failure_from_core(failure: core::Failure) -> Failure {
    let kind = failure
        .tag
        .as_deref()
        .and_then(FailureKind::named)
        .unwrap_or(match failure.kind {
            core::FailureKind::PrepareFailed => FailureKind::PrepareFailed,
            core::FailureKind::SpawnFailed => FailureKind::SpawnFailed,
            core::FailureKind::ClaimFailed => FailureKind::ClaimFailed,
            core::FailureKind::BuildMismatch => FailureKind::BuildMismatch,
            core::FailureKind::RolledBack => FailureKind::RolledBack,
            core::FailureKind::StaleModules => FailureKind::StaleModules,
            core::FailureKind::ProcessExit => FailureKind::ProcessExit,
            core::FailureKind::Decision => FailureKind::Decision,
            // The daemon states a trial's thresholds through its controllers' decisions
            // (`Decision`): the deadline is the one failure it gives the updater as a threshold.
            core::FailureKind::Threshold => FailureKind::Deadline,
            core::FailureKind::Fault => FailureKind::Fault(proto::process::FaultKind::Unspecified),
            core::FailureKind::Incorrect => FailureKind::NonFiniteLogits,
        });
    Failure::new(kind, failure.reason)
}

/// Translates a supervised process event into a [`core::EngineEvent`], dropping non-update reports.
pub(crate) fn event_to_core(event: Event) -> Option<core::EngineEvent> {
    match event {
        Event::Hello {
            host,
            generation,
            build,
        } => Some(core::EngineEvent::Hello {
            host,
            launch: generation,
            build,
        }),
        // The supervisor's evidence of an engine's end is the one input that ends it.
        Event::Exit(reaped) => {
            let exit = reaped.into_exit();
            Some(core::EngineEvent::Exit {
                host: exit.host,
                launch: exit.generation,
                status: exit.status,
                reason: exit.reason,
            })
        }
        Event::Report {
            host,
            generation,
            report,
        } => report_to_core(&report).map(|report| core::EngineEvent::Report {
            host,
            launch: generation,
            report,
        }),
    }
}

fn report_to_core(report: &Report) -> Option<core::EngineReport> {
    match &report.kind {
        Some(report::Kind::Prepared(p)) => Some(core::EngineReport::Prepared {
            generation: p.generation,
            uncompared: p.uncompared.clone(),
            update: p.update,
        }),
        Some(report::Kind::PrepareFailed(f)) => Some(core::EngineReport::PrepareFailed {
            reason: f.reason.clone(),
            update: f.update,
        }),
        Some(report::Kind::Switched(s)) => Some(core::EngineReport::Switched {
            generation: s.generation,
            update: s.update,
        }),
        Some(report::Kind::RolledBack(r)) => Some(core::EngineReport::RolledBack {
            reason: r.reason.clone(),
            update: r.update,
        }),
        Some(report::Kind::Parked(p)) => Some(core::EngineReport::Parked {
            generation: p.generation,
            shares_regions: p.shares_regions,
        }),
        Some(report::Kind::Serving(s)) => Some(core::EngineReport::Serving {
            generation: s.generation,
        }),
        Some(report::Kind::Drained(d)) => Some(core::EngineReport::Drained { epoch: d.epoch }),
        Some(report::Kind::Shrunk(s)) => Some(core::EngineReport::Shrunk {
            host: s.host.clone(),
        }),
        Some(report::Kind::Committed(c)) => {
            Some(core::EngineReport::Committed { update: c.update })
        }
        Some(report::Kind::Fault(f))
            if proto::process::FaultKind::try_from(f.kind)
                == Ok(proto::process::FaultKind::Drain) =>
        {
            Some(core::EngineReport::DrainFailed {
                epoch: 0,
                reason: f.reason.clone(),
            })
        }
        _ => Failure::of_report(report).map(|f| core::EngineReport::Fault(failure_to_core(f))),
    }
}

/// Translates a [`core::EngineCommand`] into a protobuf [`process::Command`].
pub(crate) fn command_from_core(
    cmd: core::EngineCommand,
    target: Option<&Epoch>,
    replay_batches: &[u8],
) -> process::Command {
    let kind = match cmd {
        core::EngineCommand::Prepare { update, generation } => {
            command::Kind::Prepare(process::Prepare {
                graphs: target.map(|t| (&t.engine.graph_options()).into()),
                update,
                generation,
                replay_batches: replay_batches.to_vec(),
            })
        }
        core::EngineCommand::Switch { generation, update } => {
            command::Kind::Switch(process::Switch { generation, update })
        }
        core::EngineCommand::Commit { update } => command::Kind::Commit(process::Commit { update }),
        core::EngineCommand::Rollback {
            reason,
            update,
            untrusted,
        } => command::Kind::Rollback(process::Rollback {
            reason,
            update,
            untrusted,
        }),
        core::EngineCommand::Promote { recompute, grow } => {
            command::Kind::Promote(process::Promote { recompute, grow })
        }
        core::EngineCommand::Drain {
            epoch,
            shrink,
            lend,
            complete,
        } => command::Kind::Drain(process::Drain {
            epoch,
            shrink,
            complete,
            lend,
        }),
        core::EngineCommand::Grow { .. } => command::Kind::Grow(process::Grow {}),
    };
    process::Command { kind: Some(kind) }
}

/// Renders a [`core::UpdateSnapshot`] into an admin [`UpdateReport`] without trial/transfer stats.
pub(crate) fn snapshot_to_report(
    snap: &core::UpdateSnapshot,
    now_ns: u64,
    build_fallback: Option<String>,
) -> UpdateReport {
    let unserved = snap
        .unserved
        .iter()
        .map(|(engine, reason)| {
            if snap.form == core::ChangeForm::Recovery {
                format!("replica {engine}: {reason}")
            } else {
                format!("launch generation {engine}: {reason}")
            }
        })
        .collect();
    let on_target = snap
        .on_target
        .iter()
        .map(|(engine, reason)| format!("launch generation {engine}: {reason}"))
        .collect();
    let epoch_form = (snap.form == core::ChangeForm::Epoch).then(|| EpochSwitchReport {
        build: snap.build.clone().or(build_fallback).unwrap_or_default(),
        engines: EngineCounts {
            serving: snap.serving_count,
            target: snap.target_launch_count,
        },
        shrink: snap.shrink,
    });
    let deadline_s = (snap.stage == core::Stage::Trial)
        .then(|| {
            snap.trial_began_ns.map(|began| {
                began.saturating_add(snap.trial_ns).saturating_sub(now_ns) as f64 / 1_000_000_000.0
            })
        })
        .flatten();
    UpdateReport {
        change: snap.form,
        update: snap.number,
        phase: snap.stage,
        epoch: snap.target_epoch,
        rollback: snap.back,
        switch_ms: snap.switched_in_ns.map(|ns| ns / 1_000_000),
        trial_s: snap
            .trial_began_ns
            .map(|began| now_ns.saturating_sub(began) as f64 / 1_000_000_000.0),
        deadline_s,
        failure: snap.failure.clone().map(failure_from_core),
        uncompared: snap.uncompared.clone(),
        claim_failed: snap.claim_failed.clone(),
        generation: snap.generation,
        unserved,
        on_target,
        storage_kept: snap.storage_kept.clone(),
        publish_failed: snap.publish_failed.clone(),
        epoch_form,
        trial: None,
        transfers: None,
        opens: 0,
        calibration_rows: None,
        calibration_placements: None,
    }
}

// =============================================================================
// Convergence-model JSON projection (delegated directly to `hlse_core::updater::model`).
// =============================================================================

struct JsonVal(Value);

impl core::Json for JsonVal {
    fn null() -> Self {
        Self(Value::Null)
    }

    fn bool(value: bool) -> Self {
        Self(Value::Bool(value))
    }

    fn uint(value: u64) -> Self {
        Self(Value::from(value))
    }

    fn str(value: &str) -> Self {
        Self(Value::String(value.to_owned()))
    }

    fn arr(items: Vec<Self>) -> Self {
        Self(Value::Array(items.into_iter().map(|item| item.0).collect()))
    }

    fn obj(fields: Vec<(&'static str, Self)>) -> Self {
        let mut map = serde_json::Map::with_capacity(fields.len());
        for (key, value) in fields {
            map.insert(key.to_owned(), value.0);
        }
        Self(Value::Object(map))
    }

    fn map(fields: Vec<(String, Self)>) -> Self {
        let mut map = serde_json::Map::with_capacity(fields.len());
        for (key, value) in fields {
            map.insert(key, value.0);
        }
        Self(Value::Object(map))
    }
}

/// Projects an initial [`core::UpdateConfig`] into the `Updater.tla` `apply` input record.
pub(crate) fn spec_model_json(spec: &core::UpdateConfig, queued_retire: &[u64]) -> Value {
    core::model::spec_json::<JsonVal>(spec, queued_retire).0
}

/// Projects [`core::ActiveUpdate`] into the `Updater.tla` active update record `u`.
pub(crate) fn active_model_json(u: &core::ActiveUpdate) -> Value {
    core::model::active_json::<JsonVal>(u).0
}

/// The continuation of the update in flight (`cont`); `None` is the model's `NoCont`.
pub(crate) fn continuation_json(cont: Option<&core::Continuation>) -> Value {
    core::model::continuation_json::<JsonVal>(cont).0
}

/// The retention in flight (`retention`); `None` is the model's `NoRetention`.
pub(crate) fn retention_json(retention: Option<&core::Retention>) -> Value {
    core::model::retention_json::<JsonVal>(retention).0
}

/// The retirement in flight (`retirement`); `None` is the model's `NoRetirement`.
pub(crate) fn retirement_json(retirement: Option<&core::RetireClaims>) -> Value {
    core::model::retirement_json::<JsonVal>(retirement).0
}

/// The serving layout a retirement claims on, as the model's `retire` input states it.
pub(crate) fn retire_json(nodes: &[core::Node], hosts: &[String]) -> Value {
    core::model::retire_json::<JsonVal>(nodes, hosts).0
}

/// What the model's `out` states of `output`: each command and each effect, with its ticket,
/// the adoption of an engine a recovery started, and a retention's end; `None` for the records
/// and notices the backend keeps, and for the routed epoch, which the supervision states as it
/// routes to it.
pub(crate) fn output_json(output: &core::Output) -> Option<Value> {
    core::model::output_json::<JsonVal>(output, false).map(|value| value.0)
}

/// The end of an effect as the model's `done` input states it: its ticket, the effect it ends
/// and how it ended. Any other input is no end, and states only its kind.
pub(crate) fn done_json(input: &core::Input) -> Value {
    core::model::done_json::<JsonVal>(input).0
}

/// The epochs, unavailable marks and storage awaiting retirement an adoption takes, as the
/// model's `adopt` input states them.
pub(crate) fn adopt_json(
    records: &[(u64, core::EpochRecord)],
    marks: &[core::UnavailableMark],
    retire: &[u64],
    held: &[(u64, u64)],
) -> Value {
    core::model::adopt_json::<JsonVal>(records, marks, retire, held).0
}

/// The storage held for engines not proven ended, as the model's set `held` states it.
pub(crate) fn held_json(held: &[(u64, u64)]) -> Value {
    core::model::held_json::<JsonVal>(held).0
}

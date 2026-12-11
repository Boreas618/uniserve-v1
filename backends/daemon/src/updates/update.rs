//! Backend adapter between the daemon's protobuf/epoch types and the pure updater state machine
//! in [`hlse_core::updater`].
//!
//! Every transition, acknowledgement, claim sequence, rollback, and trial decision executes in
//! [`hlse_core::updater::Updater`]. This module only constructs [`core::UpdateSpec`] values
//! from daemon plans, translates protobuf engine events/commands to and from core types, projects
//! [`core::UpdateSnapshot`] into [`UpdateReport`], and formats [`core::ActiveModel`] for the
//! convergence trace (`tools/verification/convergence`, `Updater.tla`).

use std::collections::BTreeSet;
use std::time::Duration;

use hlse_core::updater as core;
use proto::admin::{
    ChangeForm, EngineCounts, EpochState, EpochSwitchReport, Failure, FailureKind, Phase,
    UpdateReport,
};
use proto::process::{self, Report, command, report};
use serde_json::{Value, json};

use crate::epoch::{Epoch, EpochId, EpochRecord};
use crate::package::trace::{config_name, name_of, scopes as trace_scopes};
use crate::supervision::processes::{Event, scope_from_core};

/// One engine process the update commands: a serving engine (a scheduler node's main process or a
/// peer's), or a target the epoch form started.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Node {
    pub(crate) host: String,
    pub(crate) rank: u32,
    pub(crate) launch: u64,
    pub(crate) head: u64,
    pub(crate) scopes: Vec<process::Scope>,
    pub(crate) layout: proto::config::Layout,
    pub(crate) epoch: u64,
}

impl Node {
    /// The engine of launch generation `launch` on `host`, whose first rank is group rank `rank`,
    /// of the world whose scheduler node's main process is of launch generation `head`, whose
    /// epoch's ranks on `host` have the storage scopes `scopes`, whose replica lays its device
    /// memory out in `layout`, and that executes epoch `epoch`.
    pub(crate) fn new(
        host: String,
        rank: u32,
        launch: u64,
        head: u64,
        scopes: Vec<process::Scope>,
        layout: proto::config::Layout,
        epoch: u64,
    ) -> Self {
        Self {
            host,
            rank,
            launch,
            head,
            scopes,
            layout,
            epoch,
        }
    }

    fn to_core(&self) -> core::Node {
        core::Node::new(
            self.host.clone(),
            self.rank,
            self.launch,
            self.head,
            self.scopes.iter().map(scope_to_core).collect(),
            name_of(&self.layout),
            self.epoch,
        )
    }
}

/// What the epoch form states of its target, beside the serving engines.
pub(crate) struct EpochSwitch {
    pub(crate) epoch: u64,
    pub(crate) record: EpochRecord,
    pub(crate) launches: Vec<(proto::config::EngineArgs, Vec<u64>)>,
    pub(crate) recompute: bool,
    pub(crate) complete: bool,
    /// The thousandths of new requests the targets take while the previous epoch serves the
    /// rest beside them ([`core::WHOLE`]: every one).
    pub(crate) share: u32,
    /// Whether a target lost once the switch began is started again in its place
    /// ([`core::EpochPlan::relaunch`]): what the serving engine's controllers state of a lost
    /// target (`hlse::controller::TargetLost::Relaunch`); otherwise the loss rolls the update
    /// back.
    pub(crate) relaunch: bool,
    pub(crate) target_layouts: Vec<proto::config::Layout>,
    pub(crate) bystanders: Vec<Node>,
}

/// What a recovery states: the replicas whose engines are gone, each started again at `epoch`,
/// whose record is `record`, and the hosts that publish the epoch.
pub(crate) struct Recovery {
    pub(crate) epoch: u64,
    pub(crate) record: EpochRecord,
    /// Each replica to start again, by its ordinal and the host of its engine's first rank.
    pub(crate) replicas: Vec<(u64, String)>,
    pub(crate) hosts: Vec<String>,
}

/// Non-core daemon payload retained while an update is in flight so backend effects
/// (`CopySource`, `Spawn`, `Prepare`, `EpochRecorded`, `EpochSwitched`) carry full protobuf and
/// configuration objects.
pub(crate) struct ActivePayload {
    pub(crate) target: Epoch,
    pub(crate) launches: Vec<(proto::config::EngineArgs, Vec<u64>)>,
    /// The target epoch of an epoch update, and its record, which the machine's records of the
    /// epoch write in the epoch table.
    pub(crate) target_epoch: Option<u64>,
    pub(crate) epoch_record: Option<EpochRecord>,
    /// MessagePack-encoded `Vec<proto::replay::ReplayBatch>` captured from the leader's
    /// real-traffic `ReplayBuffer` for pre-switch `Sanitizer` verification.
    pub(crate) replay_batches: Vec<u8>,
}

/// One update request prepared by the leader and handed to [`super::Updater::apply`].
pub(crate) struct Update {
    number: u64,
    target: Epoch,
    /// The number of the epoch the deployment serves.
    serving: u64,
    group: String,
    nodes: Vec<Node>,
    trial: Duration,
    switch: Option<Box<EpochSwitch>>,
    /// Whether the serving engines first try to take the target's modules as a program at their
    /// next step ([`core::UpdateForm::Program`]).
    program: bool,
    /// The parked standbys of a program update, each by the host and launch of its world's first
    /// rank, which install the target's program once the update committed.
    standbys: Vec<(String, u64)>,
    /// The recovery the update is ([`core::UpdateForm::Recovery`]), if it is one.
    recovery: Option<Box<Recovery>>,
    /// Encoded real `ReplayBuffer` batches to pass on `Prepare` commands.
    replay_batches: Vec<u8>,
}

impl Update {
    /// A generation update: the serving engines `nodes` prepare `target`'s root package's module
    /// and graphs and switch to them.
    pub(crate) fn generation(
        number: u64,
        target: Epoch,
        serving: EpochId,
        group: String,
        nodes: Vec<Node>,
        trial: Duration,
    ) -> Self {
        Self {
            number,
            target,
            serving: serving.number(),
            group,
            nodes,
            trial,
            switch: None,
            program: false,
            standbys: Vec::new(),
            recovery: None,
            replay_batches: Vec::new(),
        }
    }

    /// Attaches MessagePack-encoded real `ReplayBatch` snapshots from `Leader::replay_buffer()`
    /// to carry on `Prepare` commands for pre-switch `Sanitizer` verification.
    pub(crate) fn with_replay_batches(mut self, replay_batches: Vec<u8>) -> Self {
        self.replay_batches = replay_batches;
        self
    }

    /// A program update: a generation update whose target's modules differ from the serving
    /// ones in the program alone, as far as the daemon tells; the serving engines `nodes` take
    /// the target's program at their next step, and the update goes on as a generation's when
    /// the first replica's engine finds the modules computing otherwise on the devices. Once it
    /// committed, the parked standbys `standbys` install the target's program too.
    pub(crate) fn program(
        number: u64,
        target: Epoch,
        serving: EpochId,
        group: String,
        nodes: Vec<Node>,
        standbys: Vec<(String, u64)>,
        trial: Duration,
    ) -> Self {
        Self {
            number,
            target,
            serving: serving.number(),
            group,
            nodes,
            trial,
            switch: None,
            program: true,
            standbys,
            recovery: None,
            replay_batches: Vec::new(),
        }
    }

    /// A recovery: the replicas whose engines are gone, `recovery`'s, start again directly at its
    /// epoch, `target`'s configuration, which no engine served before; `serving` is the epoch the
    /// deployment served last.
    pub(crate) fn recovery(
        number: u64,
        target: Epoch,
        serving: u64,
        group: String,
        recovery: Recovery,
    ) -> Self {
        Self {
            number,
            target,
            serving,
            group,
            nodes: Vec::new(),
            trial: Duration::ZERO,
            switch: None,
            program: false,
            standbys: Vec::new(),
            recovery: Some(Box::new(recovery)),
            replay_batches: Vec::new(),
        }
    }

    /// An epoch update: `switch`'s target engines start beside the serving engines `nodes`, and
    /// service moves to them.
    pub(crate) fn epoch(
        number: u64,
        target: Epoch,
        serving: EpochId,
        group: String,
        nodes: Vec<Node>,
        switch: EpochSwitch,
        trial: Duration,
    ) -> Self {
        Self {
            number,
            target,
            serving: serving.number(),
            group,
            nodes,
            trial,
            switch: Some(Box::new(switch)),
            program: false,
            standbys: Vec::new(),
            recovery: None,
            replay_batches: Vec::new(),
        }
    }

    /// Converts this daemon update request into `(core::UpdateSpec, ActivePayload, apply_json)`.
    /// `queued_retire` holds epochs dropped by earlier updates that the epoch form folds into its
    /// first claim (matching `Updater.tla`'s `Apply` input record).
    pub(crate) fn into_core(
        self,
        queued_retire: &[u64],
    ) -> (core::UpdateSpec, ActivePayload, Value) {
        let digest = super::target_digest(&self.target);
        let target_modules = config_name(&self.target.engine);
        let has_package_source = self.target.engine.package.is_some();
        let trial_ns = u64::try_from(self.trial.as_nanos()).unwrap_or(u64::MAX);
        let core_nodes: Vec<core::Node> = self.nodes.iter().map(Node::to_core).collect();

        let (form, launches, target_epoch, epoch_record) = match self.switch {
            None if let Some(recovery) = self.recovery => {
                let Recovery {
                    epoch,
                    record,
                    replicas,
                    hosts,
                } = *recovery;
                (
                    core::UpdateForm::Recovery {
                        epoch,
                        replicas,
                        hosts,
                    },
                    Vec::new(),
                    Some(epoch),
                    Some(record),
                )
            }
            None if self.program => (
                core::UpdateForm::Program {
                    standbys: self.standbys,
                },
                Vec::new(),
                None,
                None,
            ),
            None => (core::UpdateForm::Generation, Vec::new(), None, None),
            Some(switch) => {
                let target_launches: Vec<core::TargetLaunch> = switch
                    .launches
                    .iter()
                    .map(|(args, _)| {
                        let scopes =
                            crate::engine::control::host_scopes(&args.engine_config, &args.host);
                        core::TargetLaunch {
                            host: args.host.clone(),
                            rank: args.rank,
                            launch: args.engine,
                            head: args
                                .world
                                .as_ref()
                                .map_or(args.engine, |world| world.scheduler),
                            scopes: scopes.iter().map(scope_to_core).collect(),
                            layout: name_of(&args.engine_config.layout()),
                            epoch: args.epoch,
                        }
                    })
                    .collect();
                let target_layouts: Vec<String> =
                    switch.target_layouts.iter().map(name_of).collect();
                let bystanders: Vec<core::Node> =
                    switch.bystanders.iter().map(Node::to_core).collect();
                let plan = core::EpochPlan {
                    epoch: switch.epoch,
                    modules: config_name(&switch.record.config),
                    launches: target_launches,
                    recompute: switch.recompute,
                    complete: switch.complete,
                    share: switch.share,
                    relaunch: switch.relaunch,
                    target_layouts,
                    bystanders,
                };
                (
                    core::UpdateForm::Epoch(Box::new(plan)),
                    switch.launches,
                    Some(switch.epoch),
                    Some(switch.record),
                )
            }
        };

        let spec = core::UpdateSpec {
            number: self.number,
            digest,
            serving_epoch: self.serving,
            group: self.group,
            target_modules,
            has_package_source,
            nodes: core_nodes,
            trial_ns,
            form,
        };
        let mut apply_json = spec_model_json(&spec, queued_retire);
        if let Some(fields) = apply_json.as_object_mut() {
            fields.insert("k".to_owned(), json!("apply"));
        }
        let payload = ActivePayload {
            target: self.target,
            launches,
            target_epoch,
            epoch_record,
            replay_batches: self.replay_batches,
        };
        (spec, payload, apply_json)
    }
}

pub(crate) fn stage_to_phase(stage: core::Stage) -> Phase {
    match stage {
        core::Stage::Preparing => Phase::Preparing,
        core::Stage::Switching => Phase::Switching,
        core::Stage::Trial => Phase::Trial,
        core::Stage::Committed => Phase::Committed,
        core::Stage::RolledBack => Phase::RolledBack,
        core::Stage::Abandoned => Phase::Abandoned,
    }
}

pub(crate) fn epoch_status_to_state(status: core::EpochStatus) -> EpochState {
    match status {
        core::EpochStatus::Preparing => EpochState::Preparing,
        core::EpochStatus::Serving => EpochState::Serving,
        core::EpochStatus::Trial => EpochState::Trial,
        core::EpochStatus::Released => EpochState::Released,
    }
}

pub(crate) fn epoch_state_to_status(state: EpochState) -> core::EpochStatus {
    match state {
        EpochState::Preparing => core::EpochStatus::Preparing,
        EpochState::Serving => core::EpochStatus::Serving,
        EpochState::Trial => core::EpochStatus::Trial,
        EpochState::Released => core::EpochStatus::Released,
    }
}

pub(crate) fn scope_to_core(scope: &process::Scope) -> core::Scope {
    core::Scope {
        group: scope.group.clone(),
        rank: scope.rank,
    }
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
        core::EngineCommand::Rollback { reason, update } => {
            command::Kind::Rollback(process::Rollback {
                reason,
                update,
                untrusted: false,
            })
        }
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
            if snap.recovery {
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
    let epoch_form = snap.is_epoch.then(|| EpochSwitchReport {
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
        change: if snap.is_epoch {
            ChangeForm::Epoch
        } else if snap.recovery {
            ChangeForm::Recovery
        } else if snap.program {
            ChangeForm::Program
        } else {
            ChangeForm::Generation
        },
        update: snap.number,
        phase: stage_to_phase(snap.stage),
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
    }
}

// =============================================================================
// The updater in the terms of the convergence model (`Updater.tla`). Hosts are named as the
// daemon names them (`scripts/steps.py` numbers them in their names' order), indices into the
// update's sequences are the model's (1-based), and lists the model holds as sets are sorted.
// =============================================================================

fn sorted<T: Ord + Clone>(items: &[T]) -> Vec<T> {
    let mut items = items.to_vec();
    items.sort();
    items.dedup();
    items
}

fn core_scopes_json(scopes: &[core::Scope]) -> Value {
    let proto_scopes: Vec<process::Scope> = scopes.iter().map(scope_from_core).collect();
    trace_scopes(&proto_scopes)
}

fn core_node_json(node: &core::Node) -> Value {
    json!({
        "launch": node.launch,
        "host": node.host,
        "head": node.head,
        "layout": node.layout,
        "epoch": node.epoch,
        "scopes": core_scopes_json(&node.scopes),
        "gen": node.generation.unwrap_or(0),
        "shares": match node.shares {
            None => "none",
            Some(true) => "yes",
            Some(false) => "no",
        },
    })
}

fn target_launch_json(launch: &core::TargetLaunch) -> Value {
    json!({
        "launch": launch.launch,
        "host": launch.host,
        "head": launch.head,
        "layout": launch.layout,
        "epoch": launch.epoch,
        "scopes": core_scopes_json(&launch.scopes),
    })
}

/// A recovery's replicas as the model names them: each by its ordinal and its engine's host.
fn recovery_replicas_json(replicas: &[(u64, String)]) -> Value {
    json!(
        replicas
            .iter()
            .map(|(replica, host)| json!({"replica": replica, "host": host}))
            .collect::<Vec<_>>()
    )
}

/// Engines named by the host and launch of their world's first rank (a program update's
/// replicas and standbys).
fn engines_json(engines: &[(String, u64)]) -> Value {
    json!(
        engines
            .iter()
            .map(|(host, launch)| json!({"host": host, "launch": launch}))
            .collect::<Vec<_>>()
    )
}

fn indices_json(set: &BTreeSet<usize>) -> Vec<usize> {
    set.iter().map(|i| i + 1).collect()
}

/// A program update's swap (`u.program`); `None` names no swap.
fn program_json(program: Option<&core::ProgramModel>) -> Value {
    match program {
        Some(swap) => json!({
            "on": true,
            "replicas": engines_json(&swap.replicas),
            "swapped": swap.swapped,
            "switched": swap.switched,
            "standbys": engines_json(&swap.standbys),
        }),
        None => json!({
            "on": false, "replicas": [], "swapped": [], "switched": false, "standbys": [],
        }),
    }
}

/// Projects an initial [`core::UpdateSpec`] into the `Updater.tla` `apply` input record.
pub(crate) fn spec_model_json(spec: &core::UpdateSpec, queued_retire: &[u64]) -> Value {
    let mut model = json!({
        "n": spec.number,
        "form": match spec.form {
            core::UpdateForm::Generation => "generation",
            core::UpdateForm::Epoch(_) => "epoch",
            core::UpdateForm::Program { .. } => "program",
            core::UpdateForm::Recovery { .. } => "recovery",
        },
        "digest": spec.digest,
        "se": spec.serving_epoch,
        "nodes": spec.nodes.iter().map(core_node_json).collect::<Vec<_>>(),
        "tmods": spec.target_modules,
        "source": spec.has_package_source,
        "te": 0, "launches": [], "recompute": false, "complete": false,
        "share": core::WHOLE, "relaunch": false,
        "tlayouts": [], "retire": sorted(queued_retire), "bystanders": [], "standbys": [],
        "replicas": [], "rhosts": [],
    });
    let Some(fields) = model.as_object_mut() else {
        return model;
    };
    match &spec.form {
        core::UpdateForm::Generation => {}
        core::UpdateForm::Program { standbys } => {
            fields.insert("standbys".to_owned(), engines_json(standbys));
        }
        core::UpdateForm::Recovery {
            epoch,
            replicas,
            hosts,
        } => {
            fields.insert("te".to_owned(), json!(epoch));
            fields.insert("replicas".to_owned(), recovery_replicas_json(replicas));
            fields.insert("rhosts".to_owned(), json!(hosts));
        }
        core::UpdateForm::Epoch(plan) => {
            let entries = [
                ("te", json!(plan.epoch)),
                ("tmods", json!(plan.modules)),
                (
                    "launches",
                    json!(
                        plan.launches
                            .iter()
                            .map(target_launch_json)
                            .collect::<Vec<_>>()
                    ),
                ),
                ("recompute", json!(plan.recompute)),
                ("complete", json!(plan.complete)),
                ("share", json!(plan.share)),
                ("relaunch", json!(plan.relaunch)),
                ("tlayouts", json!(sorted(&plan.target_layouts))),
                (
                    "bystanders",
                    json!(
                        plan.bystanders
                            .iter()
                            .map(core_node_json)
                            .collect::<Vec<_>>()
                    ),
                ),
            ];
            for (field, value) in entries {
                fields.insert(field.to_owned(), value);
            }
        }
    }
    model
}

/// Projects [`core::ActiveModel`] into the `Updater.tla` active update record `u`.
pub(crate) fn active_model_json(m: &core::ActiveModel) -> Value {
    let mut model = json!({
        "n": m.number,
        "form": if m.is_epoch {
            "epoch"
        } else if m.recovery.is_some() {
            "recovery"
        } else {
            "generation"
        },
        "digest": m.digest,
        "se": m.serving_epoch,
        "phase": m.stage.name(),
        "back": m.back,
        "failed": m.failed,
        "incorrect": m.incorrect,
        "commitAsked": m.commit_asked,
        "trialBegan": m.trial_began,
        "switchBegan": m.switch_began,
        "nodes": m.nodes.iter().map(core_node_json).collect::<Vec<_>>(),
        "acked": indices_json(&m.acknowledged),
        "tmods": m.target_modules,
        "source": m.has_package_source,
        "program": program_json(m.program.as_ref()),
    });
    let Some(fields) = model.as_object_mut() else {
        return model;
    };
    // The fields of the forms the update is not, as the model's `NoUpdate` states them.
    let unset = json!({
        "te": 0, "launches": [], "targets": [], "build": "", "parked": [], "tserving": [],
        "draining": false, "drained": [], "tdraining": false, "tleft": [], "texited": [],
        "prevExited": [], "relaunchDue": [], "sanHeld": [],
        "claimed": false, "recompute": false, "complete": false,
        "share": core::WHOLE, "relaunch": false, "tlost": [], "trelaunchDue": [],
        "tstaying": [], "tlayouts": [], "retire": [], "bystanders": [],
        "replicas": [], "rhosts": [], "started": [], "rfailed": false,
    });
    if let Value::Object(unset) = unset {
        fields.extend(unset);
    }
    if let Some(recovery) = &m.recovery {
        let mut started: Vec<(u64, u64)> = recovery.started.clone();
        started.sort_unstable();
        let entries = [
            ("te", json!(recovery.epoch)),
            ("replicas", recovery_replicas_json(&recovery.replicas)),
            ("rhosts", json!(recovery.hosts)),
            (
                "started",
                json!(
                    started
                        .iter()
                        .map(|(replica, launch)| json!({"replica": replica, "launch": launch}))
                        .collect::<Vec<_>>()
                ),
            ),
            ("rfailed", json!(!recovery.failed.is_empty())),
        ];
        for (field, value) in entries {
            fields.insert(field.to_owned(), value);
        }
    }
    if let Some(ep) = &m.epoch {
        let entries = [
            ("te", json!(ep.target_epoch)),
            ("tmods", json!(ep.modules)),
            (
                "launches",
                json!(
                    ep.launches
                        .iter()
                        .map(target_launch_json)
                        .collect::<Vec<_>>()
                ),
            ),
            (
                "targets",
                json!(ep.targets.iter().map(core_node_json).collect::<Vec<_>>()),
            ),
            ("build", json!(ep.build.clone().unwrap_or_default())),
            ("parked", json!(indices_json(&ep.parked))),
            ("tserving", json!(indices_json(&ep.serving))),
            ("draining", json!(ep.draining)),
            ("drained", json!(indices_json(&ep.drained))),
            ("tdraining", json!(ep.targets_draining)),
            ("tleft", json!(indices_json(&ep.target_left))),
            ("texited", json!(sorted(&ep.targets_exited))),
            ("prevExited", json!(indices_json(&ep.previous_exited))),
            ("relaunchDue", json!(indices_json(&ep.relaunch_due))),
            ("sanHeld", json!(indices_json(&ep.held_sanitizers))),
            ("claimed", json!(ep.claimed)),
            ("recompute", json!(ep.recompute)),
            ("complete", json!(ep.complete)),
            ("share", json!(ep.share)),
            ("relaunch", json!(ep.relaunch)),
            ("tlost", json!(indices_json(&ep.lost))),
            ("trelaunchDue", json!(indices_json(&ep.relaunching))),
            ("tstaying", json!(sorted(&ep.staying))),
            ("tlayouts", json!(sorted(&ep.target_layouts))),
            ("retire", json!(sorted(&ep.retire))),
            (
                "bystanders",
                json!(ep.bystanders.iter().map(core_node_json).collect::<Vec<_>>()),
            ),
        ];
        for (field, value) in entries {
            fields.insert(field.to_owned(), value);
        }
    }
    model
}

/// The continuation of the update in flight (`cont`); `None` is the model's `NoCont`.
pub(crate) fn continuation_json(cont: Option<&core::ContinuationModel>) -> Value {
    let none = core::ContinuationModel {
        kind: "none",
        ticket: 0,
        next: 0,
        hosts: Vec::new(),
        steps: Vec::new(),
        cursor: 0,
        err: false,
        finish: core::FinishModel {
            kind: "none",
            retire: Vec::new(),
            engines: Vec::new(),
            hosts: Vec::new(),
            epoch: 0,
            claimed: false,
        },
        stopped: Vec::new(),
        awaiting: Vec::new(),
        pending: Vec::new(),
    };
    let c = cont.unwrap_or(&none);
    json!({
        "k": c.kind,
        "ticket": c.ticket,
        "next": c.next,
        "hosts": c.hosts,
        "steps": c.steps.iter().map(|step| json!({
            "host": step.host,
            "epoch": step.epoch,
            "scopes": core_scopes_json(&step.scopes),
            "retire": sorted(&step.retire),
            "release": core_scopes_json(&step.release),
            "batch": step.batch,
        })).collect::<Vec<_>>(),
        "cursor": c.cursor,
        "err": c.err,
        "finish": {
            "k": c.finish.kind,
            "retire": sorted(&c.finish.retire),
            "engines": c.finish.engines.iter().map(core_node_json).collect::<Vec<_>>(),
            "growHosts": sorted(&c.finish.hosts),
            "epoch": c.finish.epoch,
            "claimed": c.finish.claimed,
        },
        "stopped": sorted(&c.stopped),
        "awaiting": sorted(&c.awaiting),
        "pending": c.pending.iter().map(|p| json!({
            "ticket": p.ticket, "index": p.index, "restore": p.restore, "replica": p.replica,
        })).collect::<Vec<_>>(),
    })
}

/// The retention in flight (`retention`); `None` is the model's `NoRetention`.
pub(crate) fn retention_json(retention: Option<&core::RetentionModel>) -> Value {
    match retention {
        Some(r) => json!({
            "on": true,
            "epochs": r.epochs,
            "hosts": r.hosts,
            "stopping": r.stopping.iter().map(|(ticket, launch)| json!({"ticket": ticket, "launch": launch}))
                .collect::<Vec<_>>(),
            "unproven": r.unproven,
            "began": r.began,
            "keeping": r.keeping,
            "failed": r.failed,
        }),
        None => json!({
            "on": false, "epochs": [], "hosts": [], "stopping": [], "unproven": false,
            "began": false, "keeping": [], "failed": false,
        }),
    }
}

/// A command to the engine of launch `launch` as the model states it.
fn engine_command_json(launch: u64, command: &core::EngineCommand) -> Value {
    match command {
        core::EngineCommand::Prepare { update, generation } => {
            json!({"k": "prepare", "to": launch, "n": update, "g": generation})
        }
        core::EngineCommand::Switch { generation, update } => {
            json!({"k": "switch", "to": launch, "g": generation, "n": update})
        }
        core::EngineCommand::Commit { update } => json!({"k": "commit", "to": launch, "n": update}),
        core::EngineCommand::Rollback { update, .. } => {
            json!({"k": "rollback", "to": launch, "n": update})
        }
        core::EngineCommand::Promote { recompute, grow } => json!({
            "k": "promote", "to": launch, "recompute": recompute, "grow": grow,
        }),
        core::EngineCommand::Drain {
            epoch,
            shrink,
            lend,
            complete,
        } => json!({
            "k": "drain", "to": launch, "epoch": epoch, "shrink": shrink, "lend": lend,
            "complete": complete,
        }),
        core::EngineCommand::Grow { update } => json!({"k": "grow", "to": launch, "n": update}),
    }
}

/// What the model's `out` states of `output`: each command and each effect, with its ticket,
/// the adoption of an engine a recovery started, and a retention's end; `None` for the records
/// and notices the backend keeps, and for the routed epoch, which the supervision states as it
/// routes to it.
pub(crate) fn output_json(output: &core::Output) -> Option<Value> {
    let value = match output {
        core::Output::Adopt {
            launch,
            epoch: Some(epoch),
            ..
        } => json!({"k": "adopt", "launch": launch, "epoch": epoch}),
        core::Output::CopySource(copy) => {
            json!({"k": "copy", "ticket": copy.ticket(), "host": copy.host()})
        }
        core::Output::Spawn(spawn) => {
            json!({"k": "spawn", "ticket": spawn.ticket(), "launch": spawn.launch()})
        }
        core::Output::Command(command) => engine_command_json(command.launch(), command.command()),
        core::Output::Stop(stop) => {
            json!({"k": "stop", "ticket": stop.ticket(), "launch": stop.launch()})
        }
        core::Output::Claim(claim) => json!({
            "k": "claim", "ticket": claim.ticket(), "host": claim.host(), "epoch": claim.epoch(),
            "scopes": core_scopes_json(claim.scopes()),
            "retire": sorted(claim.retire()),
            "release": core_scopes_json(claim.release()),
        }),
        core::Output::Publish(publish) => json!({
            "k": "publish", "ticket": publish.ticket(), "host": publish.host(),
            "epoch": publish.epoch(),
        }),
        core::Output::KeepWeights(keep) => json!({
            "k": "keep", "ticket": keep.ticket(), "host": keep.host(), "epoch": keep.epoch(),
            "toHost": false,
        }),
        core::Output::Relaunch(relaunch) => {
            json!({"k": "relaunch", "ticket": relaunch.ticket(), "launch": relaunch.launch()})
        }
        core::Output::Revoke(revoke) => json!({
            "k": "revoke", "ticket": revoke.ticket(), "launch": revoke.launch(),
            "epoch": revoke.epoch(),
        }),
        core::Output::Program(program) => json!({
            "k": "program", "ticket": program.ticket(), "launch": program.launch(),
            "build": program.builds(), "restore": program.restores(),
        }),
        core::Output::Restart(restart) => json!({
            "k": "restart", "ticket": restart.ticket(), "replica": restart.replica(),
            "epoch": restart.epoch(),
        }),
        core::Output::HoldSanitizer(hold) => json!({
            "k": "hold_sanitizer", "ticket": hold.ticket(), "launch": hold.launch(),
            "held": hold.held(),
        }),
        core::Output::Retained { kept, .. } => json!({"k": "retained", "kept": kept}),
        _ => return None,
    };
    Some(value)
}

/// The end of an effect as the model's `done` input states it: its ticket, the effect it ends
/// and how it ended. Any other input is no end, and states only its kind.
pub(crate) fn done_json(input: &core::Input) -> Value {
    let core::Input::Done { done, .. } = input else {
        return json!({"k": "other"});
    };
    let effect = match done.effect() {
        core::Effect::CopySource { host } => json!({"k": "copy", "host": host}),
        core::Effect::Spawn { launch, .. } => json!({"k": "spawn", "launch": launch}),
        // The update a generation command named, 0 for a command of no update's generation, as
        // the model's command end states it.
        core::Effect::Command {
            host,
            launch,
            update,
        } => {
            json!({"k": "command", "host": host, "launch": launch, "n": update.unwrap_or(0)})
        }
        core::Effect::Stop { launch } => json!({"k": "stop", "launch": launch}),
        core::Effect::Claim { host, epoch } => json!({"k": "claim", "host": host, "epoch": epoch}),
        core::Effect::Publish { host, epoch } => {
            json!({"k": "publish", "host": host, "epoch": epoch})
        }
        core::Effect::KeepWeights { host, epoch } => {
            json!({"k": "keep", "host": host, "epoch": epoch})
        }
        core::Effect::Relaunch { launch } => json!({"k": "relaunch", "launch": launch}),
        core::Effect::Revoke { launch } => json!({"k": "revoke", "launch": launch}),
        core::Effect::Program { launch, restore } => {
            json!({"k": "program", "launch": launch, "restore": restore})
        }
        core::Effect::Restart { replica } => json!({"k": "restart", "replica": replica}),
        core::Effect::HoldSanitizer { launch, held } => {
            json!({"k": "hold_sanitizer", "launch": launch, "held": held})
        }
    };
    // Every outcome names a launch, the one an engine started at or 0, and the targets that
    // still serve the replica of an engine that did not start again, or none, so that the
    // model's outcomes are one record shape.
    let (kind, launch, targets) = match done.outcome() {
        core::Outcome::Done => ("done", 0, Vec::new()),
        core::Outcome::Kept { .. } => ("kept", 0, Vec::new()),
        core::Outcome::Started(launch) => ("started", *launch, Vec::new()),
        core::Outcome::Failed(_) => ("failed", 0, Vec::new()),
        core::Outcome::FailedBeside { targets, .. } => ("failed", 0, sorted(targets)),
        core::Outcome::Unknown(_) => ("unknown", 0, Vec::new()),
        core::Outcome::Declined => ("declined", 0, Vec::new()),
    };
    let outcome = json!({"k": kind, "launch": launch, "beside": targets});
    json!({"k": "done", "ticket": done.ticket(), "effect": effect, "outcome": outcome})
}

/// The epochs and unavailable marks an adoption takes, as the model's `adopt` input states them.
pub(crate) fn adopt_json(
    records: &[(u64, core::EpochRecord)],
    marks: &[core::UnavailableMark],
) -> Value {
    let recs: serde_json::Map<String, Value> = records
        .iter()
        .map(|(epoch, record)| {
            let fields = json!({
                "status": record.status.name(),
                "mods": record.modules,
                "prev": record.previous.clone().unwrap_or_else(|| "none".to_owned()),
                "gen": record.generation.unwrap_or(0),
            });
            (epoch.to_string(), fields)
        })
        .collect();
    let digests: Vec<String> = marks.iter().map(|mark| mark.digest.clone()).collect();
    json!({"k": "adopt", "recs": recs, "unavailable": sorted(&digests)})
}

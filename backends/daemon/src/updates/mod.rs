//! The deployment's updates: moving it to another set of modules as a trial.
//!
//! All state transitions execute in [`evoserve_core::updater::Updater`]. This module is the thin
//! daemon backend over that machine: it owns the engine supervision client ([`Processes`]), the
//! monotonic clock, the tokio notification channels (`transitions`, `rooms`, `watch`), the active
//! trial threshold evaluator ([`trial::Trial`]), and the convergence trace ([`trace`]).

pub(crate) mod change;
pub(crate) mod interference;
pub(crate) mod observe;
pub(crate) mod update;

use std::collections::{BTreeMap, BTreeSet};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock};
use std::time::{Duration, Instant};

use proto::admin::{Failure, Phase, StepTime, Unavailable, UpdateReport};
use proto::process::{self, Spawn, report};
use serde_json::{Value, json};
use evoserve_core::Machine as _;
use evoserve_core::updater as core;

use crate::epoch::{Epoch, Epochs};
use crate::package::trace;
use crate::supervision::processes::{Event, Processes};
use observe::{Trial, TrialSample};
use update::{
    ActivePayload, RoomWanted, Update, active_model_json, command_from_core, epoch_state_to_status,
    epoch_status_to_state, event_to_core, failure_to_core, scope_from_core, snapshot_to_report,
    stage_to_phase,
};

/// Why applying a configuration change did not start an update.
#[derive(Debug, thiserror::Error)]
pub(crate) enum UpdateError {
    /// Another change is in progress.
    #[error("a change of the deployment is in progress")]
    InProgress,
    /// The configuration is invalid, or asks for a change the deployment does not make.
    #[error("{0}")]
    Refused(String),
    /// The leader runs no engine process of its own to update.
    #[error("this leader runs no engine process of its own")]
    NoEngine,
    /// The update failed; the message says whether the running engine still serves.
    #[error(transparent)]
    Failed(#[from] anyhow::Error),
}

/// One phase an update entered, for the admin event log.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Transition {
    pub(crate) update: u64,
    pub(crate) phase: Phase,
    /// The update as it stood when it entered the phase.
    pub(crate) report: UpdateReport,
}

/// The lowercase hexadecimal SHA-256 digest of `value`'s JSON encoding: what names a
/// configuration in the status, or a target in a rollback's mark.
pub(crate) fn digest_of(value: &impl serde::Serialize) -> String {
    trace::digest_of(value)
}

/// The digest of what `target` moves a deployment to: its build configuration and the options
/// its generation's graphs are captured with, the root package's module among them.
pub(crate) fn target_digest(target: &Epoch) -> String {
    let engine = &target.engine;
    digest_of(&(engine.build_part().identity(), engine.graph_options()))
}

/// One event of a wake as the model's `advance` input states it.
fn trace_event(event: &Event) -> Value {
    match event {
        Event::Hello {
            host,
            generation,
            build,
        } => json!({"k": "hello", "host": host, "launch": generation, "build": build}),
        Event::Report {
            host,
            generation,
            report,
        } => json!({"k": "report", "host": host, "launch": generation, "r": report_of(report)}),
        Event::Exit {
            host, generation, ..
        } => json!({"k": "exit", "host": host, "launch": generation}),
    }
}

/// A report as the model states it: what the update reads of it. Every report a failure is made
/// of (`Failure::of_report`) is a `fault`.
fn report_of(report: &process::Report) -> Value {
    match &report.kind {
        Some(report::Kind::Prepared(prepared)) => {
            json!({"k": "prepared", "g": prepared.generation})
        }
        Some(report::Kind::PrepareFailed(_)) => json!({"k": "prepare_failed"}),
        Some(report::Kind::Switched(switched)) => {
            json!({"k": "switched", "g": switched.generation})
        }
        Some(report::Kind::RolledBack(_)) => json!({"k": "rolled_back"}),
        Some(report::Kind::Parked(parked)) => json!({
            "k": "parked",
            "g": parked.generation,
            "shares": match parked.shares_regions {
                None => "none",
                Some(true) => "yes",
                Some(false) => "no",
            },
        }),
        Some(report::Kind::Serving(serving)) => json!({"k": "serving", "g": serving.generation}),
        Some(report::Kind::Drained(drained)) => json!({"k": "drained", "epoch": drained.epoch}),
        Some(report::Kind::Shrunk(shrunk)) => json!({"k": "shrunk", "host": shrunk.host}),
        Some(report::Kind::RoomWanted(wanted)) => json!({"k": "room_wanted", "id": wanted.id}),
        _ if Failure::of_report(report).is_some() => json!({"k": "fault"}),
        _ => json!({"k": "other"}),
    }
}

/// Starts the daemon thread that advances `updater` whenever the leader's service posts an
/// activity token on `awake`; ends once the service stops.
pub(crate) fn spawn_advancer(
    updater: Arc<Updater>,
    awake: std::sync::mpsc::Receiver<()>,
) -> anyhow::Result<()> {
    std::thread::Builder::new()
        .name("evoserve-updater".into())
        .spawn(move || {
            while awake.recv().is_ok() {
                while awake.try_recv().is_ok() {}
                updater.advance();
            }
        })?;
    Ok(())
}

/// The daemon's updater: thin backend driving [`evoserve_core::updater::Updater`].
pub(crate) struct Updater {
    epochs: Arc<Epochs>,
    deployment: String,
    origin: Instant,
    state: Mutex<State>,
    phase: tokio::sync::watch::Sender<Option<(u64, Phase)>>,
    transitions: tokio::sync::mpsc::UnboundedSender<Transition>,
    entered: Mutex<Option<tokio::sync::mpsc::UnboundedReceiver<Transition>>>,
    rooms: tokio::sync::mpsc::UnboundedSender<RoomWanted>,
    asked: Mutex<Option<tokio::sync::mpsc::UnboundedReceiver<RoomWanted>>>,
    trace: OnceLock<Arc<trace::Trace>>,
}

struct State {
    core: core::Updater,
    processes: Processes,
    payload: Option<ActivePayload>,
    trial: Option<Trial>,
    transfers: Option<Arc<Mutex<StepTime>>>,
    last: Option<UpdateReport>,
    unavailable: BTreeMap<String, Unavailable>,
}

/// Notifications accumulated during one [`Updater::drive`] call.
struct Driven {
    entered: Vec<(u64, Phase)>,
    rooms: Vec<RoomWanted>,
    ended: Option<(u64, UpdateReport)>,
    refused_in_progress: bool,
}

impl State {
    /// `report` with what the update's trial and transfers read.
    fn completed(&self, report: UpdateReport) -> UpdateReport {
        UpdateReport {
            trial: self.trial.as_ref().map(Trial::report),
            transfers: self.transfers.as_ref().map(|steps| *service::lock(steps)),
            ..report
        }
    }

    fn build_fallback(&self) -> Option<String> {
        self.payload
            .as_ref()
            .and_then(|p| p.epoch_record.as_ref())
            .map(|r| r.config.executable.clone())
    }
}

impl std::fmt::Debug for Updater {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Updater")
            .field("in_flight", &self.in_flight())
            .finish_non_exhaustive()
    }
}

impl Updater {
    /// The updater of the deployment whose engines `processes` commands.
    pub(crate) fn new(epochs: Arc<Epochs>, processes: Processes) -> Self {
        let (transitions, entered) = tokio::sync::mpsc::unbounded_channel();
        let (rooms, asked) = tokio::sync::mpsc::unbounded_channel();
        Self {
            epochs,
            deployment: processes.deployment().to_owned(),
            origin: Instant::now(),
            state: Mutex::new(State {
                core: core::Updater::new(),
                processes,
                payload: None,
                trial: None,
                transfers: None,
                last: None,
                unavailable: BTreeMap::new(),
            }),
            phase: tokio::sync::watch::Sender::new(None),
            transitions,
            entered: Mutex::new(Some(entered)),
            rooms,
            asked: Mutex::new(Some(asked)),
            trace: OnceLock::new(),
        }
    }

    /// Builds the leader's updater, shared epoch table, and service wake channel from `daemon`;
    /// returns `None` on a member or if the handles were already taken.
    pub(crate) fn from_daemon(
        daemon: &crate::supervision::Daemon,
        deployment: String,
        recorder: crate::observation::record::Recorder,
    ) -> Option<(Arc<Self>, Arc<Epochs>, std::sync::mpsc::Receiver<()>)> {
        let (link, awake, table) = daemon.take_leader_handles()?;
        let epochs = Arc::new(Epochs::new(table));
        let processes = Processes::new(Arc::clone(&epochs), deployment, link, recorder);
        let updater = Arc::new(Self::new(Arc::clone(&epochs), processes));
        Some((updater, epochs, awake))
    }

    fn now_ns(&self) -> u64 {
        u64::try_from(self.origin.elapsed().as_nanos()).unwrap_or(u64::MAX)
    }

    /// Syncs the daemon's [`Epochs`] table into `state.core` so generation updates know which
    /// epochs are recorded.
    fn sync_epochs(&self, state: &mut State) {
        for (epoch, record) in self.epochs.records() {
            state.core.record_epoch(
                epoch,
                core::EpochRecord {
                    status: epoch_state_to_status(record.status),
                    modules: trace::config_name(&record.config),
                    previous: record.previous.as_ref().map(trace::config_name),
                    generation: record.generation,
                },
            );
        }
    }

    /// Feeds `input` into [`evoserve_core::updater::Updater`] and executes every emitted output in
    /// order, feeding synchronous RPC replies back until the machine quiesces.
    fn drive(&self, state: &mut State, input: core::Input, now_ns: u64) -> Driven {
        let mut driven = Driven {
            entered: Vec::new(),
            rooms: Vec::new(),
            ended: None,
            refused_in_progress: false,
        };
        state.core.take(input);
        while let Some(output) = state.core.next() {
            match output {
                core::Output::Adopt {
                    host,
                    group,
                    rank,
                    launch,
                } => {
                    state.processes.adopt(&host, &group, rank, launch);
                }
                core::Output::CopySource { host } => {
                    let target = state.payload.as_ref().map(|p| &p.target.engine);
                    let reply = match target.map(|engine| (engine.package.as_ref(), &engine.builtins))
                    {
                        Some(packages) => match state.processes.copy_source(&host, packages) {
                            Ok(()) => core::EffectReply::SourceCopied {
                                ok: true,
                                reason: String::new(),
                            },
                            Err(reason) => core::EffectReply::SourceCopied { ok: false, reason },
                        },
                        None => core::EffectReply::SourceCopied {
                            ok: true,
                            reason: String::new(),
                        },
                    };
                    state.core.take(core::Input::EffectReply(reply));
                }
                core::Output::Spawn {
                    index,
                    host,
                    group,
                    rank,
                    launch,
                } => {
                    let reply = match state
                        .payload
                        .as_ref()
                        .and_then(|p| p.launches.get(index))
                    {
                        Some((args, inherit)) => {
                            let spawn = Spawn {
                                host,
                                group,
                                rank,
                                generation: launch,
                                inherit: inherit.clone(),
                                launch: Vec::new(),
                            };
                            match state.processes.spawn(spawn, args) {
                                Ok(_pid) => core::EffectReply::Spawned {
                                    ok: true,
                                    reason: String::new(),
                                },
                                Err(reason) => core::EffectReply::Spawned { ok: false, reason },
                            }
                        }
                        None => core::EffectReply::Spawned {
                            ok: false,
                            reason: format!("missing launch descriptor for index {index}"),
                        },
                    };
                    state.core.take(core::Input::EffectReply(reply));
                }
                core::Output::Command {
                    host,
                    launch,
                    command,
                } => {
                    let target = state.payload.as_ref().map(|p| &p.target);
                    let proto_cmd = command_from_core(command, target);
                    state.processes.command(&host, launch, proto_cmd);
                }
                core::Output::Stop { group, launch } => {
                    state.processes.stop(&group, Some(launch));
                }
                core::Output::Serve { epoch } => {
                    state.processes.serve(epoch);
                }
                core::Output::Claim {
                    host,
                    epoch,
                    scopes,
                    retire,
                    release,
                } => {
                    let proto_scopes: Vec<process::Scope> =
                        scopes.iter().map(scope_from_core).collect();
                    let proto_release: Vec<process::Scope> =
                        release.iter().map(scope_from_core).collect();
                    let reply = match state.processes.claim(
                        &host,
                        epoch,
                        &proto_scopes,
                        &retire,
                        &proto_release,
                    ) {
                        Ok(()) => core::EffectReply::Claimed {
                            ok: true,
                            reason: String::new(),
                        },
                        Err(reason) => core::EffectReply::Claimed { ok: false, reason },
                    };
                    state.core.take(core::Input::EffectReply(reply));
                }
                core::Output::Publish { host, epoch } => {
                    if let Err(reason) = state.processes.publish(&host, &[epoch]) {
                        tracing::error!(
                            epoch,
                            host,
                            %reason,
                            "a node that claimed the committed epoch did not publish it"
                        );
                    }
                }
                core::Output::KeepWeights {
                    host,
                    epoch,
                    to_host,
                } => {
                    let reply = match state.processes.keep_weights(&host, epoch, to_host) {
                        Ok(kept) => core::EffectReply::WeightsKept {
                            host,
                            moved_bytes: kept.moved_bytes,
                            refused: kept.refused,
                            error: None,
                        },
                        Err(reason) => core::EffectReply::WeightsKept {
                            host,
                            moved_bytes: 0,
                            refused: String::new(),
                            error: Some(reason),
                        },
                    };
                    state.core.take(core::Input::EffectReply(reply));
                }
                core::Output::AskRoom(req) => {
                    state.processes.note(|| {
                        json!({"k": "room_wanted", "launch": req.launch, "id": req.id})
                    });
                    driven.rooms.push(req.into());
                }
                core::Output::StageEntered { update, stage } => {
                    driven.entered.push((update, stage_to_phase(stage)));
                }
                core::Output::EpochSwitched { epoch } => {
                    if let Some(target_engine) =
                        state.payload.as_ref().map(|p| p.target.engine.clone())
                        && let Some(id) = self
                            .epochs
                            .recorded(epoch)
                            .or_else(|| state.payload.as_ref().map(|p| p.serving))
                    {
                        self.epochs.switched(id, target_engine);
                    }
                }
                core::Output::EpochCommitted { epoch } => {
                    if let Some(id) = self
                        .epochs
                        .recorded(epoch)
                        .or_else(|| state.payload.as_ref().map(|p| p.serving))
                    {
                        self.epochs.committed(id);
                    }
                }
                core::Output::EpochRolledBack { epoch } => {
                    if let Some(id) = self
                        .epochs
                        .recorded(epoch)
                        .or_else(|| state.payload.as_ref().map(|p| p.serving))
                    {
                        self.epochs.rolled_back(id);
                    }
                }
                core::Output::EpochRecorded {
                    epoch,
                    status,
                    generation,
                    build,
                } => {
                    if let Some(payload) = state.payload.as_mut()
                        && let Some(record) = payload.epoch_record.as_mut()
                    {
                        record.status = epoch_status_to_state(status);
                        if generation.is_some() {
                            record.generation = generation;
                        }
                        if let Some(executable) = build {
                            record.config.executable = executable;
                        }
                        self.epochs.record(epoch, record.clone());
                    }
                }
                core::Output::UpdateEnded {
                    number,
                    unavailable,
                    snapshot,
                    ..
                } => {
                    let base = snapshot_to_report(&snapshot, now_ns, state.build_fallback());
                    let report = state.completed(base);
                    if let Some(mark) = unavailable {
                        let at = std::time::SystemTime::now()
                            .duration_since(std::time::UNIX_EPOCH)
                            .map_or(0.0, |elapsed| elapsed.as_secs_f64());
                        state.unavailable.insert(
                            mark.digest.clone(),
                            Unavailable {
                                digest: mark.digest,
                                epoch: mark.epoch,
                                reason: mark.reason,
                                at,
                            },
                        );
                    }
                    state.last = Some(report.clone());
                    state.payload = None;
                    state.trial = None;
                    state.transfers = None;
                    driven.ended = Some((number, report));
                }
                core::Output::RefusedInProgress => {
                    driven.refused_in_progress = true;
                }
            }
        }
        driven
    }

    /// Publishes phase transitions, room requests, and watch updates collected by [`Self::drive`].
    fn publish(&self, state: &State, driven: Driven, now_ns: u64) {
        for wanted in driven.rooms {
            let _ = self.rooms.send(wanted);
        }
        if let Some((number, report)) = driven.ended {
            for (_, phase) in driven.entered {
                let _ = self.transitions.send(Transition {
                    update: number,
                    phase,
                    report: UpdateReport {
                        phase,
                        ..report.clone()
                    },
                });
            }
            self.phase.send_replace(None);
            return;
        }
        let Some(snap) = state.core.snapshot() else {
            return;
        };
        let report = state.completed(snapshot_to_report(&snap, now_ns, state.build_fallback()));
        for (update, phase) in driven.entered {
            let _ = self.transitions.send(Transition {
                update,
                phase,
                report: UpdateReport {
                    phase,
                    ..report.clone()
                },
            });
        }
        self.phase
            .send_replace(Some((snap.number, stage_to_phase(snap.stage))));
    }

    /// Records every input from now on in `trace`, starting with the state the updater is in; a
    /// trace attached already stays.
    pub(crate) fn trace_to(&self, trace: Arc<trace::Trace>) {
        let mut state = self.lock();
        if self.trace.set(trace).is_ok() {
            state.processes.journal();
            self.record(&mut state, json!({"k": "open"}));
        }
    }

    /// The updater in the terms of the convergence model (`tools/verification/convergence`, the
    /// state `d` of `Updater.tla` without the revisions).
    fn model(&self, state: &State) -> Value {
        let records: serde_json::Map<String, Value> = self
            .epochs
            .records()
            .into_iter()
            .map(|(epoch, record)| {
                let previous = record
                    .previous
                    .as_ref()
                    .map_or_else(|| "none".to_owned(), trace::config_name);
                let status = match record.status {
                    proto::admin::EpochState::Preparing => "preparing",
                    proto::admin::EpochState::Serving => "serving",
                    proto::admin::EpochState::Trial => "trial",
                    proto::admin::EpochState::Released => "released",
                };
                let fields = json!({
                    "status": status,
                    "mods": trace::config_name(&record.config),
                    "prev": previous,
                    "gen": record.generation.unwrap_or(0),
                });
                (epoch.to_string(), fields)
            })
            .collect();
        let mut retire = state.core.retiring().to_vec();
        retire.sort_unstable();
        retire.dedup();
        let u = state.core.active_model().as_ref().map(active_model_json);
        json!({
            "active": state.core.is_active(),
            "u": u,
            "ended": state
                .core
                .ended_updates()
                .iter()
                .map(|(number, stage)| json!([number, stage.name()]))
                .collect::<Vec<_>>(),
            "unavailable": state.core.unavailable_marks().keys().collect::<Vec<_>>(),
            "retire": retire,
            "recs": records,
            "trial": state.core.trial_observing(),
        })
    }

    /// Records `input` in the trace with what was sent since the last record and the state the
    /// updater is in, and goes on recording what is sent; nothing without a trace.
    fn record(&self, state: &mut State, input: Value) {
        let Some(trace) = self.trace.get() else {
            return;
        };
        let out = state.processes.sent();
        state.processes.journal();
        trace.record(&json!({"input": input, "out": out, "daemon": self.model(state)}));
    }

    /// Structural invariant check of the underlying core machine (used by verification enumeration).
    #[cfg(test)]
    pub(crate) fn check_invariants(&self) -> Result<(), String> {
        self.lock().core.check()
    }

    /// The deployment's name, which names it at every node's daemon and servers.
    pub(crate) fn deployment(&self) -> &str {
        &self.deployment
    }

    /// The phases updates enter, for the one reader that logs them; `None` once taken.
    pub(crate) fn transitions(&self) -> Option<tokio::sync::mpsc::UnboundedReceiver<Transition>> {
        service::lock(&self.entered).take()
    }

    /// The asks of epoch updates' targets for room in their GPUs' quotas, for the one reader that
    /// has the serving engines make it; `None` once taken.
    pub(crate) fn room_asks(&self) -> Option<tokio::sync::mpsc::UnboundedReceiver<RoomWanted>> {
        service::lock(&self.asked).take()
    }

    /// Responds with `wanted`: the serving engines made its room, or `made` states why they could
    /// not, which abandons the update.
    pub(crate) fn room_made(&self, wanted: &RoomWanted, made: Result<(), String>) {
        let mut state = self.lock();
        let now_ns = self.now_ns();
        let input_json = json!({
            "k": "room_made",
            "n": wanted.update,
            "host": wanted.host,
            "launch": wanted.launch,
            "id": wanted.id,
            "ok": made.is_ok(),
        });
        let devices_desc = wanted
            .devices
            .iter()
            .map(|(gpu, bytes)| format!("{bytes} bytes on {}", storage::protocol::gpu_name(gpu)))
            .collect::<Vec<_>>()
            .join(", ");
        let driven = self.drive(
            &mut state,
            core::Input::RoomMade {
                update: wanted.update,
                host: wanted.host.clone(),
                launch: wanted.launch,
                id: wanted.id,
                devices_desc,
                made,
                now_ns,
            },
            now_ns,
        );
        self.record(&mut state, input_json);
        self.publish(&state, driven, now_ns);
    }

    /// Stops a supervised engine launch directly through the process table (used when an epoch
    /// upgrade detects a predecessor engine whose operations thread is unresponsive and must
    /// recover the replica with retained weights).
    pub(crate) fn stop_launch(&self, group: &str, launch: u64) {
        self.lock().processes.stop(group, Some(launch));
    }

    /// The number and phase of the update in flight, as they change.
    pub(crate) fn watch(&self) -> tokio::sync::watch::Receiver<Option<(u64, Phase)>> {
        self.phase.subscribe()
    }

    /// The number and phase of the update in flight.
    pub(crate) fn in_flight(&self) -> Option<(u64, Phase)> {
        *self.phase.borrow()
    }

    /// The phase of update `number`: where it is while it is in flight, and how it ended
    /// afterwards; `None` for an update the updater never ran or no longer remembers.
    pub(crate) fn phase_of(&self, number: u64) -> Option<Phase> {
        self.lock().core.stage_of(number).map(stage_to_phase)
    }

    /// Starts `update`: its `Preparing` begins, and its acknowledgements arrive through
    /// [`Self::advance`].
    pub(crate) fn apply(&self, update: Update) -> Result<UpdateReport, UpdateError> {
        let mut state = self.lock();
        if state.core.is_active() {
            return Err(UpdateError::InProgress);
        }
        self.sync_epochs(&mut state);
        state.trial = None;
        state.transfers = None;
        let now_ns = self.now_ns();
        let (spec, payload, input_json) = update.into_core(state.core.retiring());
        state.payload = Some(payload);
        let driven = self.drive(&mut state, core::Input::Apply { spec, now_ns }, now_ns);
        if driven.refused_in_progress {
            state.payload = None;
            return Err(UpdateError::InProgress);
        }
        let report = driven
            .ended
            .as_ref()
            .map(|(_, r)| r.clone())
            .or_else(|| {
                state
                    .core
                    .snapshot()
                    .map(|s| snapshot_to_report(&s, now_ns, state.build_fallback()))
            })
            .ok_or(UpdateError::InProgress)?;
        self.record(&mut state, input_json);
        self.publish(&state, driven, now_ns);
        Ok(report)
    }

    /// Takes the engines' reports and advances the update in flight.
    pub(crate) fn advance(&self) {
        let mut state = self.lock();
        let now_ns = self.now_ns();
        let events = state.processes.events();
        let input_json = (!events.is_empty()).then(|| {
            json!({
                "k": "advance",
                "events": events.iter().map(trace_event).collect::<Vec<_>>(),
            })
        });
        let core_events: Vec<core::EngineEvent> =
            events.into_iter().filter_map(event_to_core).collect();
        let driven = self.drive(
            &mut state,
            core::Input::Events {
                events: core_events,
                now_ns,
            },
            now_ns,
        );
        if let Some(input_json) = input_json {
            self.record(&mut state, input_json);
        }
        self.publish(&state, driven, now_ns);
    }

    /// Commits the update in flight, and returns it as it stands; `None` when no update is there
    /// to commit.
    #[cfg(test)]
    pub(crate) fn commit(&self) -> Option<UpdateReport> {
        let mut state = self.lock();
        if !state.core.can_commit() {
            return None;
        }
        let now_ns = self.now_ns();
        let driven = self.drive(&mut state, core::Input::Commit { now_ns }, now_ns);
        let report = driven.ended.as_ref().map(|(_, r)| r.clone()).or_else(|| {
            state
                .core
                .snapshot()
                .map(|s| snapshot_to_report(&s, now_ns, state.build_fallback()))
        })?;
        self.record(&mut state, json!({"k": "commit"}));
        self.publish(&state, driven, now_ns);
        Some(report)
    }

    /// Rolls the update in flight back with `failure` as its reason, and returns it as it stands;
    /// `None` when no update is in flight.
    pub(crate) fn rollback(&self, failure: Failure) -> Option<UpdateReport> {
        let mut state = self.lock();
        if !state.core.is_active() {
            return None;
        }
        let now_ns = self.now_ns();
        let driven = self.drive(
            &mut state,
            core::Input::Rollback {
                failure: failure_to_core(failure),
                now_ns,
            },
            now_ns,
        );
        let report = driven.ended.as_ref().map(|(_, r)| r.clone()).or_else(|| {
            state
                .core
                .snapshot()
                .map(|s| snapshot_to_report(&s, now_ns, state.build_fallback()))
        })?;
        self.record(&mut state, json!({"k": "rollback"}));
        self.publish(&state, driven, now_ns);
        Some(report)
    }

    /// Samples the active trial's raw observations for update `number` to hand to the engine's
    /// wasm `ControllerHost`.
    pub(crate) fn sample_trial(&self, number: u64, counts: (u64, u64)) -> Option<TrialSample> {
        let mut state = self.lock();
        if state.core.in_flight() != Some((number, core::Stage::Trial)) {
            return None;
        }
        state.trial.as_mut()?.sample(counts)
    }

    /// Rolls back update `number` on trial when a controller returns the kept side's options.
    pub(crate) fn controller_rollback(
        &self,
        number: u64,
        controller: &str,
        reason: String,
    ) -> Option<Failure> {
        let mut state = self.lock();
        if state.core.in_flight() != Some((number, core::Stage::Trial)) {
            return None;
        }
        let failure = Failure::new(
            proto::admin::FailureKind::Decision,
            format!("controller `{controller}` selected kept options: {reason}"),
        );
        let now_ns = self.now_ns();
        let driven = self.drive(
            &mut state,
            core::Input::ThresholdFailed {
                update: number,
                failure: failure_to_core(failure.clone()),
                now_ns,
            },
            now_ns,
        );
        self.record(&mut state, json!({"k": "threshold"}));
        self.publish(&state, driven, now_ns);
        Some(failure)
    }

    /// When update `number`'s trial ends and it commits by itself, while it stands on trial.
    pub(crate) fn ends(&self, number: u64) -> Option<Instant> {
        let ends_ns = self.lock().core.trial_ends_ns(number)?;
        self.origin.checked_add(Duration::from_nanos(ends_ns))
    }

    /// Commits update `number` once its trial reached its end with nothing rolling it back.
    pub(crate) fn conclude(&self, number: u64) {
        let mut state = self.lock();
        let now_ns = self.now_ns();
        if !state
            .core
            .trial_ends_ns(number)
            .is_some_and(|ends_ns| ends_ns <= now_ns)
        {
            return;
        }
        let driven = self.drive(&mut state, core::Input::Tick { now_ns }, now_ns);
        self.record(&mut state, json!({"k": "commit"}));
        self.publish(&state, driven, now_ns);
    }

    /// The trial `begin` makes, given when the update's switch began, decides the update in flight
    /// from now on, and the status reports it.
    pub(crate) fn begin_trial(&self, begin: impl FnOnce(Instant) -> Trial) -> bool {
        let mut state = self.lock();
        let Some(switch_ns) = state.core.trial_switch_began_ns() else {
            return false;
        };
        let switch = self
            .origin
            .checked_add(Duration::from_nanos(switch_ns))
            .unwrap_or(self.origin);
        state.trial = Some(begin(switch));
        state.core.take(core::Input::BeginTrial);
        self.record(&mut state, json!({"k": "begin_trial"}));
        true
    }

    /// Takes `retire` as epochs earlier updates dropped, which the next epoch update's first claim
    /// retires.
    #[cfg(test)]
    pub(crate) fn seed_retire(&self, retire: &[u64]) {
        self.lock().core.seed_retire(retire);
    }

    /// The epochs earlier updates dropped whose storage the next epoch update's first claim
    /// retires.
    #[cfg(test)]
    pub(crate) fn retiring(&self) -> Vec<u64> {
        self.lock().core.retiring().to_vec()
    }

    /// `steps` holds the serving epoch's steps against their baseline while the target prepares,
    /// which the status reports.
    pub(crate) fn watch_transfers(&self, steps: Arc<Mutex<StepTime>>) {
        self.lock().transfers = Some(steps);
    }

    /// The launch generations of the previous epoch's engines that have to start again for the
    /// rollback in flight.
    pub(crate) fn relaunch_due(&self) -> BTreeSet<u64> {
        self.lock()
            .core
            .snapshot()
            .map(|s| s.relaunch_due)
            .unwrap_or_default()
    }

    /// The previous epoch's engine of launch generation `previous` serves again at launch
    /// generation `launch`, which its owner started it at.
    pub(crate) fn relaunched(&self, previous: u64, launch: u64) {
        let mut state = self.lock();
        let now_ns = self.now_ns();
        let driven = self.drive(
            &mut state,
            core::Input::Relaunched {
                previous,
                launch,
                now_ns,
            },
            now_ns,
        );
        self.record(
            &mut state,
            json!({"k": "relaunched", "previous": previous, "launch": launch}),
        );
        self.publish(&state, driven, now_ns);
    }

    /// Promotes the parked engine of launch generation `generation` on `host`, a standby whose
    /// failure domain was lost.
    pub(crate) fn promote(&self, host: &str, group: &str, rank: u32, generation: u64) {
        let mut state = self.lock();
        let now_ns = self.now_ns();
        let driven = self.drive(
            &mut state,
            core::Input::PromoteStandby {
                host: host.to_owned(),
                group: group.to_owned(),
                rank,
                launch: generation,
            },
            now_ns,
        );
        self.record(
            &mut state,
            json!({"k": "promote", "host": host, "launch": generation}),
        );
        self.publish(&state, driven, now_ns);
    }

    /// Why `target` may not be applied without `force`: a rollback marked it unavailable.
    pub(crate) fn unavailable(&self, target: &Epoch) -> Option<Unavailable> {
        self.lock().unavailable.get(&target_digest(target)).cloned()
    }

    /// Every target a rollback marked unavailable.
    pub(crate) fn unavailable_marks(&self) -> Vec<Unavailable> {
        self.lock().unavailable.values().cloned().collect()
    }

    /// Takes over the marks of the daemon a hot restart replaced.
    pub(crate) fn adopt_unavailable(&self, marks: Vec<Unavailable>) {
        let mut state = self.lock();
        let mut core_marks = Vec::with_capacity(marks.len());
        for mark in marks {
            core_marks.push(core::UnavailableMark {
                digest: mark.digest.clone(),
                epoch: mark.epoch,
                reason: mark.reason.clone(),
                at_ns: 0,
            });
            state.unavailable.insert(mark.digest.clone(), mark);
        }
        state.core.adopt_unavailable(core_marks);
    }

    /// The update as the status reports it: the one in flight, else the one that ended last.
    pub(crate) fn status(&self) -> Option<UpdateReport> {
        let state = self.lock();
        match state.core.snapshot() {
            Some(snap) => {
                let now_ns = self.now_ns();
                Some(state.completed(snapshot_to_report(
                    &snap,
                    now_ns,
                    state.build_fallback(),
                )))
            }
            None => state.last.clone(),
        }
    }

    /// The state.
    fn lock(&self) -> MutexGuard<'_, State> {
        ::service::lock(&self.state)
    }
}

#[cfg(test)]
mod enumeration;
#[cfg(test)]
mod tests;

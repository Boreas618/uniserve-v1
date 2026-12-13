//! The deployment's updates: moving it to another set of modules as a trial.
//!
//! All state transitions execute in [`hlse_core::updater::Updater`]. This module is the thin
//! daemon backend over that machine: it owns the engine supervision client ([`Processes`]), the
//! monotonic clock, the effects whose requests are at the nodes ([`effects`]), the tokio
//! notification channels (`transitions`, `rooms`, `watch`), the active trial's measurement
//! ([`observe::Trial`]), and the convergence trace ([`trace`]). The epoch table ([`Epochs`]) is
//! written from the machine's outputs alone.

pub(crate) mod change;
pub(crate) mod controllers;
pub(crate) mod effects;
pub(crate) mod interference;
pub(crate) mod observe;
pub(crate) mod steer;
pub(crate) mod update;

use std::collections::{BTreeMap, VecDeque};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock};
use std::time::{Duration, Instant};

use hlse_core::Machine as _;
use hlse_core::updater as core;
use proto::admin::{EpochStatus, Failure, Stage, StepTime, Unavailable, UpdateReport};
use proto::process::{self, report};
use serde_json::{Value, json};

use crate::epoch::{Epoch, Epochs};
use crate::package::trace;
use crate::supervision::processes::{Event, Launch, Processes};
use observe::{Trial, TrialSample};
use update::{
    ActivePayload, active_model_json, apply_json, command_from_core, event_to_core,
    failure_from_core, failure_to_core, snapshot_to_report,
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

/// One phase an update entered, or the loss of one of its targets on trial, for the admin event
/// log.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Transition {
    pub(crate) update: u64,
    /// The stage the update entered, or the one it is in when a target was `lost`.
    pub(crate) phase: Stage,
    /// The update as it stood then.
    pub(crate) report: UpdateReport,
    /// The launch of the update's target engine lost on trial, which starts again in its place
    /// (`None` for a stage entered).
    pub(crate) lost: Option<u64>,
}

/// One ordered request emitted by [`hlse_core::updater::Updater`] for the leader to execute and
/// report back by consuming its inner completion receipt.
pub(crate) enum LeaderRequest {
    /// Start an engine of the previous epoch (rollback) or a lost target again.
    Relaunch(core::Relaunch),
    /// Swap the host-side package program on a replica's engine or standby.
    Program(core::Program),
    /// Start a replica's engine directly at a recovery epoch.
    Restart(core::Restart),
    /// Detach a target whose stop ended without proof once no replica routes to its epoch.
    Revoke(core::Revoke),
    /// Hold or release a serving engine's sanitizer, carrying captured `ReplayBuffer` batches
    /// when `hold.held()` is true.
    HoldSanitizer {
        hold: core::HoldSanitizer,
        replay_batches: Vec<u8>,
    },
}

/// What the leader's next image takes over from this updater ([`Updater::carried`],
/// [`Updater::take_over`]): every launch it knows, so a retention of a closed epoch still proves
/// the engines this image saw end, and the storage awaiting retirement past the updates that
/// left it, so the next image retires the epochs this one left awaiting retirement and the exits
/// of the engines it held storage for still free that storage there.
#[derive(Debug, Default)]
pub(crate) struct Carried {
    pub(crate) launches: Vec<Launch>,
    /// The epochs awaiting retirement ([`core::Updater::retiring`]).
    pub(crate) retire: Vec<u64>,
    /// Each `(epoch, launch)` whose epoch's storage stays held until the engine of `launch` is
    /// proven ended ([`core::Updater::held`]).
    pub(crate) held: Vec<(u64, u64)>,
}

/// The digest of what `target` moves a deployment to: its build configuration and the options
/// its generation's graphs are captured with, the root package's module among them.
pub(crate) fn target_digest(target: &Epoch) -> String {
    let engine = &target.engine;
    trace::digest_of(&(engine.build_identity(), engine.graph_options()))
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
        Event::Exit(reaped) => {
            json!({"k": "exit", "host": reaped.exit().host, "launch": reaped.exit().generation})
        }
    }
}

/// A report as the model states it: what the update reads of it. Every report a failure is made
/// of (`Failure::of_report`) is an `incorrect` fault when it states a wrong value an engine
/// computed, else a `fault`.
fn report_of(report: &process::Report) -> Value {
    match &report.kind {
        Some(report::Kind::Prepared(prepared)) => {
            json!({"k": "prepared", "g": prepared.generation, "n": prepared.update})
        }
        Some(report::Kind::PrepareFailed(failed)) => {
            json!({"k": "prepare_failed", "n": failed.update})
        }
        Some(report::Kind::Switched(switched)) => {
            json!({"k": "switched", "g": switched.generation, "n": switched.update})
        }
        Some(report::Kind::RolledBack(rolled)) => json!({"k": "rolled_back", "n": rolled.update}),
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
        Some(report::Kind::Fault(fault))
            if process::FaultKind::try_from(fault.kind) == Ok(process::FaultKind::Drain) =>
        {
            json!({"k": "drain_failed", "epoch": 0})
        }
        // A wrong value an engine computed is the model's incorrect fault, every other one its
        // fault (`Convergence.tla` `Fault`).
        _ => match Failure::of_report(report) {
            Some(failure) if update::kind_to_core(failure.kind) == core::FailureKind::Incorrect => {
                json!({"k": "incorrect"})
            }
            Some(_) => json!({"k": "fault"}),
            None => json!({"k": "other"}),
        },
    }
}

/// Starts the daemon thread that advances `updater` whenever the leader's service posts an
/// activity token on `awake` (an engine's event or a node's reply), or an effect's deadline
/// passes; ends once the service stops.
pub(crate) fn spawn_advancer(
    updater: Arc<Updater>,
    awake: std::sync::mpsc::Receiver<()>,
) -> anyhow::Result<()> {
    std::thread::Builder::new()
        .name("hlse-updater".into())
        .spawn(move || {
            loop {
                let woken = match updater.next_deadline() {
                    Some(deadline) => {
                        let left = deadline.saturating_duration_since(Instant::now());
                        match awake.recv_timeout(left) {
                            Ok(()) | Err(std::sync::mpsc::RecvTimeoutError::Timeout) => true,
                            Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => false,
                        }
                    }
                    None => awake.recv().is_ok(),
                };
                if !woken {
                    return;
                }
                while awake.try_recv().is_ok() {}
                updater.advance();
            }
        })?;
    Ok(())
}

/// Serializes on-disk persistence of engine-reported `module_keys` strictly outside
/// [`Updater::state`] so concurrent `advance()` callers (the `hlse-updater` OS thread and async
/// Tokio callers via [`Updater::closed_engines`]) never race on `module_keys` read-modify-write
/// and Tokio worker threads never block on `fsync`.
struct ModuleKeysWriter {
    deployment: String,
    pending: Mutex<Vec<(u64, Vec<String>)>>,
    io: Mutex<()>,
}

impl ModuleKeysWriter {
    fn new(deployment: String) -> Self {
        Self {
            deployment,
            pending: Mutex::new(Vec::new()),
            io: Mutex::new(()),
        }
    }

    fn enqueue(&self, batch: Vec<(u64, Vec<String>)>) -> bool {
        if batch.is_empty() {
            return false;
        }
        service::lock(&self.pending).extend(batch);
        true
    }

    fn flush(&self) {
        let _io = service::lock(&self.io);
        let batch = std::mem::take(&mut *service::lock(&self.pending));
        if batch.is_empty() {
            return;
        }
        let mut merged = std::collections::BTreeSet::new();
        let mut last_generation = 0;
        for (generation, keys) in batch {
            last_generation = generation;
            merged.extend(keys);
        }
        let keys: Vec<String> = merged.into_iter().collect();
        if let Err(error) = crate::package::revision::record_module_keys(&self.deployment, &keys) {
            tracing::warn!(
                generation = last_generation,
                "the revision does not record the modules its engine loaded: {error:#}"
            );
        }
    }
}

/// The daemon's updater: the backend of [`hlse_core::updater::Updater`]. It carries out each
/// output and gives the machine each one's end, and holds the machine's lock only while the
/// machine takes an input and gives its outputs: every node's reply is awaited outside it.
pub(crate) struct Updater {
    epochs: Arc<Epochs>,
    module_keys: Arc<ModuleKeysWriter>,
    origin: Instant,
    state: Mutex<State>,
    phase: tokio::sync::watch::Sender<Option<(u64, Stage)>>,
    quiescent: tokio::sync::watch::Sender<bool>,
    /// Counts the notices that epochs joined those awaiting retirement outside an update's claims
    /// ([`core::Output::Retirable`], an update that ended leaving epochs to retire): the leader
    /// retires them once nothing is in flight ([`Self::retire`]).
    retirable: tokio::sync::watch::Sender<u64>,
    transitions: tokio::sync::mpsc::UnboundedSender<Transition>,
    entered: Mutex<Option<tokio::sync::mpsc::UnboundedReceiver<Transition>>>,
    /// Monotonic counter bumped whenever the machine appends a [`LeaderRequest`] to the single
    /// ordered leader request queue (`State::requests`).
    requests: tokio::sync::watch::Sender<u64>,
    /// Optional observation recorder used to mark stale package/probe gauges (such as
    /// `prefill_groups`) when a program/generation/epoch switch replaces the active schedule.
    recorder: Option<crate::observation::record::Recorder>,
    trace: OnceLock<Arc<trace::Trace>>,
}

struct State {
    core: core::Updater,
    processes: Processes,
    payload: Option<ActivePayload>,
    trial: Option<Trial>,
    transfers: Option<Arc<Mutex<StepTime>>>,
    last: Option<UpdateReport>,
    /// Final core snapshot and whether trial observation had begun for each ended update, by
    /// update number, so followers inspecting terminal updates read the state machine's exact
    /// decisions without duplicating state locally.
    ended: BTreeMap<u64, (core::UpdateSnapshot, bool)>,
    unavailable: BTreeMap<String, Unavailable>,
    /// The effects whose requests are at the nodes, awaiting their replies.
    awaiting: Vec<effects::Awaiting>,
    /// Single FIFO queue of pending [`LeaderRequest`]s emitted by the core machine in output
    /// order; consumers filter by request variant via [`Updater::take_requests`].
    requests: VecDeque<LeaderRequest>,
    /// The version of the engine interface each engine a recovery started agreed on, by launch,
    /// which the engine's row in the process table states once the machine adopts it.
    interfaces: BTreeMap<u64, Option<u32>>,
    /// Where the end of the retention in flight goes ([`Updater::retain`]).
    retained: Option<tokio::sync::oneshot::Sender<Result<(), String>>>,
    /// The update whose engines reported preparing its generation, and how many times they
    /// opened a model to prepare it, summed over their `Prepared` reports
    /// ([`UpdateReport::opens`]).
    opens: (u64, u64),
    /// The update whose engines' sanitizers stated the sample they calibrated its bounds on, and
    /// the sample with the fewest rows any of them stated, as `(rows, placements)`
    /// ([`UpdateReport::calibration_rows`], [`UpdateReport::calibration_placements`]): a
    /// generation update's engines state them in their `Prepared` reports, an epoch update's
    /// targets in their `Parked` reports.
    calibration: (u64, Option<(u64, u64)>),
    /// Engines that received a committed generation update's `Commit` and have not yet reported
    /// `Committed` or exited: `(update_number, {(host, launch)})`.
    releasing_commit: Option<(u64, std::collections::BTreeSet<(String, u64)>)>,
    /// The update whose target epoch the nodes were told it gave up
    /// ([`Updater::give_up_targets`]), and the requests of those tellings awaiting their replies,
    /// by request id, with the host each went to.
    giving_up: (u64, BTreeMap<u64, String>),
}

/// Notifications accumulated while the machine takes inputs.
#[derive(Default)]
struct Driven {
    entered: Vec<(u64, Stage)>,
    ended: Option<(u64, UpdateReport)>,
    /// The targets lost on trial, each by its update and launch.
    lost: Vec<(u64, u64)>,
    /// The previous engines, by launch, whose replicas the update keeps on its target epoch
    /// because they did not start again ([`core::Output::TargetServes`]).
    kept: Vec<u64>,
    refused_in_progress: bool,
    requests_added: bool,
    expire_probed_gauges: bool,
    /// Epochs joined those awaiting retirement outside an update's claims.
    retirable: bool,
    /// A retirement ended ([`core::Output::Retired`]).
    retired: bool,
}

impl State {
    /// `report` with what the update's trial and transfers read, and what its engines'
    /// preparations stated.
    fn completed(&self, report: UpdateReport) -> UpdateReport {
        let (opened, opens) = self.opens;
        let (calibrated, sample) = self.calibration;
        let sample = sample.filter(|_| calibrated == report.update);
        UpdateReport {
            trial: self.trial.as_ref().map(Trial::report),
            transfers: self.transfers.as_ref().map(|steps| *service::lock(steps)),
            opens: if opened == report.update { opens } else { 0 },
            calibration_rows: sample.map(|(rows, _)| rows),
            calibration_placements: sample.map(|(_, placements)| placements),
            ..report
        }
    }

    /// Takes what the engines' reports among `events` state of the preparation of the update
    /// they belong to: the opens of a model an engine's `Prepared` report states for the update
    /// it names ([`Self::opens`]), and the sample the sanitizer calibrated the update's bounds on
    /// that a `Prepared` report, or an epoch update's target's `Parked` report, states
    /// ([`Self::calibration`]). A `Parked` report belongs to the update in flight, whose target
    /// the engine is.
    fn take_preparations(&mut self, events: &[Event]) {
        for event in events {
            let Event::Report { report, .. } = event else {
                continue;
            };
            match &report.kind {
                Some(proto::process::report::Kind::Prepared(prepared)) => {
                    if self.opens.0 != prepared.update {
                        self.opens = (prepared.update, 0);
                    }
                    self.opens.1 += prepared.opens;
                    self.note_calibration(
                        prepared.update,
                        proto::admin::calibration_sample(
                            prepared.calibration_rows,
                            prepared.calibration_placements,
                        ),
                    );
                }
                Some(proto::process::report::Kind::Parked(parked)) => {
                    let sample = proto::admin::calibration_sample(
                        parked.calibration_rows,
                        parked.calibration_placements,
                    );
                    if let (Some((update, _)), Some(sample)) = (self.core.in_flight(), sample) {
                        self.note_calibration(update, Some(sample));
                    }
                }
                _ => {}
            }
        }
    }

    /// Notes that an engine of `update` stated its sanitizer calibrated the update's bounds on
    /// `sample`, `(rows, placements)`: the update's report states the sample with the fewest real
    /// rows any engine stated, the weakest calibration among them, and among samples of as few
    /// rows the one with the fewest placements.
    fn note_calibration(&mut self, update: u64, sample: Option<(u64, u64)>) {
        if self.calibration.0 != update {
            self.calibration = (update, None);
        }
        if let Some(sample) = sample {
            self.calibration.1 = Some(
                self.calibration
                    .1
                    .map_or(sample, |weakest| weakest.min(sample)),
            );
        }
    }

    /// The update in flight while no update is active in the machine: a committed generation
    /// update whose engines still release what it kept.
    fn releasing(&self) -> Option<(u64, Stage)> {
        self.releasing_commit
            .as_ref()
            .filter(|(_, engines)| !engines.is_empty())
            .map(|(update, _)| (*update, Stage::Committed))
    }

    /// Whether no update, effect, retention, retirement, continuation, or post-commit release is
    /// in flight.
    fn is_quiescent(&self) -> bool {
        self.core.in_flight().is_none()
            && self.core.asked().is_empty()
            && self.core.retention().is_none()
            && self.core.retirement().is_none()
            && self.core.continuation().is_none()
            && self.awaiting.is_empty()
            && self.releasing().is_none()
    }

    fn build_fallback(&self) -> Option<String> {
        self.payload
            .as_ref()
            .and_then(|p| p.epoch_record.as_ref())
            .map(|r| r.engine_config.executable.clone())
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
        Self {
            epochs,
            module_keys: Arc::new(ModuleKeysWriter::new(processes.deployment().to_owned())),
            origin: Instant::now(),
            state: Mutex::new(State {
                core: core::Updater::new(),
                processes,
                payload: None,
                trial: None,
                transfers: None,
                last: None,
                ended: BTreeMap::new(),
                unavailable: BTreeMap::new(),
                awaiting: Vec::new(),
                requests: VecDeque::new(),
                interfaces: BTreeMap::new(),
                retained: None,
                opens: (0, 0),
                calibration: (0, None),
                releasing_commit: None,
                giving_up: (0, BTreeMap::new()),
            }),
            phase: tokio::sync::watch::Sender::new(None),
            quiescent: tokio::sync::watch::Sender::new(true),
            retirable: tokio::sync::watch::Sender::new(0),
            transitions,
            entered: Mutex::new(Some(entered)),
            requests: tokio::sync::watch::Sender::new(0),
            recorder: None,
            trace: OnceLock::new(),
        }
    }

    /// Attaches the deployment's observation recorder so module/schedule switches mark stale
    /// probed gauges immediately in `/metrics`.
    pub(crate) fn with_recorder(mut self, recorder: crate::observation::record::Recorder) -> Self {
        self.recorder = Some(recorder);
        self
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
        let processes = Processes::new(Arc::clone(&epochs), deployment, link, recorder.clone());
        let updater = Arc::new(Self::new(Arc::clone(&epochs), processes).with_recorder(recorder));
        Some((updater, epochs, awake))
    }

    /// Runs post-transition side effects that may acquire external locks strictly after
    /// [`Self::state`] has been released (currently only the bounded history-channel overflow
    /// fallback from [`Store::expire_gauges_nonblocking`]).
    fn finish_publish(&self, deferred_expire: Option<(Vec<String>, i64)>) {
        if let Some((gauges, cutoff_ns)) = deferred_expire
            && let Some(recorder) = &self.recorder
        {
            recorder
                .store()
                .mark_stale_gauges_history(&gauges, cutoff_ns);
        }
    }

    fn now_ns(&self) -> u64 {
        u64::try_from(self.origin.elapsed().as_nanos()).unwrap_or(u64::MAX)
    }

    /// Has the machine take `input` and every input its outputs end at once, carrying out each
    /// output in order; the trace records `input` as `record`.
    fn drive(&self, state: &mut State, input: core::Input, record: Value) -> Driven {
        let mut driven = Driven::default();
        self.take(state, input, Some(record), &mut driven);
        driven
    }

    /// Has the machine take `input`, and carries out what it gives; an output whose end is known
    /// at once (a request that could not be sent, a command that reached no engine) gives its
    /// end to the machine in turn. The trace records each input as one transition once its
    /// outputs were carried out: `input` as `record` (with `None`, only when it changed the
    /// updater or gave an output), and each end known at once as the end it is.
    fn take(
        &self,
        state: &mut State,
        input: core::Input,
        record: Option<Value>,
        driven: &mut Driven,
    ) {
        let mut inputs = std::collections::VecDeque::from([(input, record)]);
        while let Some((input, record)) = inputs.pop_front() {
            let before =
                (record.is_none() && self.trace.get().is_some()).then(|| self.model(state));
            state.core.take(input);
            while let Some(output) = state.core.next() {
                if let Some(ended) = self.perform(state, output, driven) {
                    let ended_record = update::done_json(&ended);
                    inputs.push_back((ended, Some(ended_record)));
                }
            }
            match (record, before) {
                (Some(record), _) => self.record(state, record),
                (None, Some(before)) => {
                    if state.processes.journaled() || before != self.model(state) {
                        self.record(state, json!({"k": "advance", "events": []}));
                    }
                }
                (None, None) => {}
            }
        }
        Self::give_up_targets(state);
    }

    /// Once an epoch update rolls back (`back`) or is abandoned, tells each node that hosts a
    /// target that the update gave the target epoch up ([`process::GiveUpEpochs`]), once per
    /// update: the node's Storage Server returns what it booked to that epoch to the epochs that
    /// serve, and books to them what the target releases from then on, so the epoch that serves
    /// again is not held off memory a target the deployment gave up keeps booked until it stops.
    /// The tellings are not effects of the machine: their replies end nothing it awaits
    /// ([`Self::settle`] reads them).
    fn give_up_targets(state: &mut State) {
        let Some(active) = state.core.active() else {
            return;
        };
        let core::ActiveForm::Epoch(epoch_update) = &active.form else {
            return;
        };
        if !(active.back || active.stage == Stage::Abandoned) || state.giving_up.0 == active.number
        {
            return;
        }
        let number = active.number;
        let mut hosts: BTreeMap<String, Vec<u64>> = BTreeMap::new();
        for target in &epoch_update.targets {
            let epochs = hosts.entry(target.host.clone()).or_default();
            if !epochs.contains(&target.epoch) {
                epochs.push(target.epoch);
            }
        }
        state.giving_up = (number, BTreeMap::new());
        for (host, epochs) in hosts {
            match state.processes.send_give_up(&host, &epochs) {
                Ok(id) => {
                    state.giving_up.1.insert(id, host);
                }
                Err(error) => tracing::warn!(
                    update = number,
                    host = %host,
                    ?epochs,
                    %error,
                    "the node could not be told the update gave its target up"
                ),
            }
        }
    }

    /// Carries out one output; returns its end when it is known at once.
    fn perform(
        &self,
        state: &mut State,
        output: core::Output,
        driven: &mut Driven,
    ) -> Option<core::Input> {
        let (now, now_ns) = (Instant::now(), self.now_ns());
        // The trace states every effect as the updater gave it, with its ticket.
        if let Some(effect) = update::output_json(&output) {
            state.processes.note(|| effect);
        }
        let sent = match output {
            core::Output::Adopt {
                host,
                group,
                rank,
                launch,
                epoch,
            } => {
                // An engine a recovery started serves its epoch: its row states the epoch, the
                // build its configuration runs and the interface its links agreed on.
                let serving = epoch.map(|epoch| {
                    let build = self
                        .epochs
                        .get(epoch)
                        .map(|record| record.engine_config.executable)
                        .unwrap_or_default();
                    (epoch, build, state.interfaces.remove(&launch).flatten())
                });
                state.processes.adopt(&host, &group, rank, launch, serving);
                return None;
            }
            core::Output::CopySource(copy) => {
                let target = state.payload.as_ref().map(|p| &p.target.engine);
                match target.map(|engine| (engine.package.as_deref(), &*engine.builtins)) {
                    Some(packages) => {
                        effects::send_copy(&mut state.processes, copy, packages, now, now_ns)
                    }
                    None => effects::Sent::Ended(copy.failed(
                        "the update in flight states no packages to copy".to_owned(),
                        now_ns,
                    )),
                }
            }
            core::Output::Spawn(spawn) => {
                let launch = state
                    .payload
                    .as_ref()
                    .and_then(|p| p.launches.get(spawn.index()))
                    .cloned();
                match launch {
                    Some((launch, inherit)) => effects::send(
                        &mut state.processes,
                        effects::Awaited::Source {
                            spawn,
                            inherit,
                            launch: Box::new(launch),
                        },
                        now,
                        now_ns,
                    ),
                    None => {
                        let reason =
                            format!("missing launch descriptor for index {}", spawn.index());
                        effects::Sent::Ended(spawn.refused(reason, now_ns))
                    }
                }
            }
            core::Output::Command(command) => {
                let target = state.payload.as_ref().map(|p| &p.target);
                let replay_batches = state
                    .payload
                    .as_ref()
                    .map_or(&[][..], |p| p.replay_batches.as_slice());
                let kind = command_from_core(command.command().clone(), target, replay_batches);
                return match state.processes.command(&command, kind) {
                    Ok(()) => {
                        // Track engines releasing what a committed generation update kept until
                        // they report `Committed` or exit.
                        if let core::EngineCommand::Commit { update } = command.command() {
                            match &mut state.releasing_commit {
                                Some((active, engines)) if *active == *update => {
                                    engines.insert((command.host().to_owned(), command.launch()));
                                }
                                slot => {
                                    *slot = Some((
                                        *update,
                                        std::collections::BTreeSet::from([(
                                            command.host().to_owned(),
                                            command.launch(),
                                        )]),
                                    ));
                                }
                            }
                        }
                        None
                    }
                    Err(reason) => Some(command.undelivered(reason, now_ns)),
                };
            }
            core::Output::Stop(stop) => effects::send(
                &mut state.processes,
                effects::Awaited::Stop(stop),
                now,
                now_ns,
            ),
            core::Output::Route { epoch, share } => {
                state.processes.route(epoch, share);
                return None;
            }
            core::Output::Claim(claim) => effects::send(
                &mut state.processes,
                effects::Awaited::Claim(claim),
                now,
                now_ns,
            ),
            core::Output::Publish(publish) => effects::send(
                &mut state.processes,
                effects::Awaited::Publish(publish),
                now,
                now_ns,
            ),
            core::Output::KeepWeights(keep) => effects::send(
                &mut state.processes,
                effects::Awaited::Keep(keep),
                now,
                now_ns,
            ),
            core::Output::Relaunch(relaunch) => {
                state.requests.push_back(LeaderRequest::Relaunch(relaunch));
                driven.requests_added = true;
                return None;
            }
            core::Output::Program(program) => {
                state.requests.push_back(LeaderRequest::Program(program));
                driven.requests_added = true;
                return None;
            }
            core::Output::Restart(restart) => {
                state.requests.push_back(LeaderRequest::Restart(restart));
                driven.requests_added = true;
                return None;
            }
            core::Output::Revoke(revoke) => {
                state.requests.push_back(LeaderRequest::Revoke(revoke));
                driven.requests_added = true;
                return None;
            }
            core::Output::HoldSanitizer(hold) => {
                let replay_batches = if hold.held() {
                    state
                        .payload
                        .as_ref()
                        .map_or_else(Vec::new, |payload| payload.replay_batches.clone())
                } else {
                    Vec::new()
                };
                state.requests.push_back(LeaderRequest::HoldSanitizer {
                    hold,
                    replay_batches,
                });
                driven.requests_added = true;
                return None;
            }
            other => {
                self.record_output(state, other, driven, now_ns);
                return None;
            }
        };
        match sent {
            effects::Sent::Awaiting(awaiting) => {
                state.awaiting.push(awaiting);
                None
            }
            effects::Sent::Ended(ended) => Some(ended),
        }
    }

    /// Keeps what a notice output states: the phases entered, the epoch table, and the report of
    /// an update that ended.
    fn record_output(
        &self,
        state: &mut State,
        output: core::Output,
        driven: &mut Driven,
        now_ns: u64,
    ) {
        match output {
            core::Output::StageEntered { update, stage } => {
                driven.entered.push((update, stage));
            }
            core::Output::EpochRecorded {
                epoch,
                record,
                build,
            } => self.write_record(state, epoch, record, build, driven),
            core::Output::UpdateEnded {
                number,
                unavailable,
                retire,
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
                // The epochs the update left unretired await retirement, which the leader states
                // the layout for once nothing is in flight.
                driven.retirable |= !retire.is_empty();
                let trial_began = state.trial.is_some();
                state.ended.insert(number, (*snapshot, trial_began));
                state.last = Some(report.clone());
                state.payload = None;
                state.trial = None;
                state.transfers = None;
                driven.ended = Some((number, report));
            }
            core::Output::RefusedInProgress => {
                driven.refused_in_progress = true;
            }
            core::Output::TargetLost {
                update,
                launch,
                epoch,
            } => {
                tracing::warn!(
                    update,
                    launch,
                    epoch,
                    "a target engine was lost on trial and starts again in its place"
                );
                driven.lost.push((update, launch));
            }
            core::Output::TargetServes {
                update,
                previous,
                targets,
                epoch,
            } => {
                tracing::warn!(
                    update,
                    previous,
                    ?targets,
                    epoch,
                    "the previous engine did not start again; the replica stays on the target \
                     epoch, whose engines serve it"
                );
                driven.kept.push(previous);
            }
            core::Output::Retained { kept, reason, .. } => {
                if let Some(retained) = state.retained.take() {
                    let _ = retained.send(if kept { Ok(()) } else { Err(reason) });
                }
            }
            core::Output::Retirable { epochs } => {
                tracing::info!(
                    ?epochs,
                    "the engines of these epochs are proven ended: their storage awaits retirement"
                );
                driven.retirable = true;
            }
            core::Output::Retired {
                epochs,
                retired,
                reason,
            } => {
                driven.retired = true;
                if retired {
                    tracing::info!(?epochs, "the hosts retired the epochs' storage");
                } else {
                    tracing::warn!(
                        ?epochs,
                        %reason,
                        "the hosts did not retire the epochs' storage: the epochs keep awaiting \
                         retirement"
                    );
                }
            }
            // Effects are carried out by `perform`.
            _ => {}
        }
    }

    /// Writes epoch `epoch`'s record in the epoch table directly from the core machine's
    /// authoritative [`core::EpochRecord`].
    fn write_record(
        &self,
        state: &mut State,
        epoch: u64,
        core_record: core::EpochRecord,
        build: Option<String>,
        driven: &mut Driven,
    ) {
        let target = match state.payload.as_mut() {
            Some(payload) if payload.target_epoch == Some(epoch) => payload.epoch_record.as_mut(),
            _ => None,
        };
        let record = match target {
            Some(record) => {
                record.status = core_record.status;
                if core_record.generation.is_some() {
                    record.generation = core_record.generation;
                }
                if let Some(executable) = build {
                    record.engine_config.executable = executable;
                }
                record.clone()
            }
            None => {
                let Some(mut record) = self.epochs.get(epoch) else {
                    tracing::warn!(
                        epoch,
                        "the machine recorded an epoch of no known configuration"
                    );
                    return;
                };
                if core_record.previous.is_some() && record.previous.is_none() {
                    // Generation or program switch moved the epoch onto `payload.target.engine`,
                    // retaining its previous configuration for rollback.
                    if let Some(target_engine) =
                        state.payload.as_ref().map(|p| p.target.engine.clone())
                    {
                        record.previous =
                            Some(std::mem::replace(&mut record.engine_config, target_engine));
                    }
                    driven.expire_probed_gauges = true;
                } else if core_record.previous.is_none()
                    && let Some(previous) = record.previous.take()
                {
                    let rolled_back = match state.core.active() {
                        Some(active) => active.back,
                        None => state
                            .core
                            .ended_updates()
                            .last()
                            .is_some_and(|(_, stage)| *stage == core::Stage::RolledBack),
                    };
                    if rolled_back {
                        record.engine_config = previous;
                        driven.expire_probed_gauges = true;
                    }
                }
                record.status = core_record.status;
                if core_record.generation.is_some() {
                    record.generation = core_record.generation;
                }
                if let Some(executable) = build {
                    record.engine_config.executable = executable;
                }
                record
            }
        };
        self.epochs.record(epoch, record);
    }

    /// Takes the replies that arrived and the deadlines that passed, giving the machine the end
    /// of each effect they settle.
    fn settle(&self, state: &mut State, driven: &mut Driven) {
        let now = Instant::now();
        let mut ended = Vec::new();
        for reply in state.processes.replies() {
            if let Some(host) = state.giving_up.1.remove(&reply.id) {
                Self::given_up(state.giving_up.0, &host, &reply);
                continue;
            }
            let Some(at) = state
                .awaiting
                .iter()
                .position(|awaiting| awaiting.id == reply.id)
            else {
                // A reply after its deadline: the effect's end was taken as unknown already.
                tracing::debug!(id = reply.id, "a reply came after its effect's deadline");
                continue;
            };
            let awaiting = state.awaiting.swap_remove(at);
            ended.push((awaiting, Some(reply)));
        }
        let mut index = 0;
        while index < state.awaiting.len() {
            if state.awaiting[index].deadline <= now {
                ended.push((state.awaiting.swap_remove(index), None));
            } else {
                index += 1;
            }
        }
        for (awaiting, reply) in ended {
            let now_ns = self.now_ns();
            match effects::answer(&mut state.processes, awaiting, reply.as_ref(), now, now_ns) {
                effects::Sent::Awaiting(next) => state.awaiting.push(next),
                effects::Sent::Ended(input) => {
                    let record = update::done_json(&input);
                    self.take(state, input, Some(record), driven);
                }
            }
        }
    }

    /// Logs how the node `host` took the update `number`'s giving up of its target
    /// ([`Self::give_up_targets`]).
    fn given_up(number: u64, host: &str, reply: &process::Reply) {
        match &reply.kind {
            _ if !reply.error.is_empty() => tracing::warn!(
                update = number,
                host,
                error = %reply.error,
                "the node did not give the update's target up"
            ),
            Some(process::reply::Kind::EpochsGivenUp(given)) if !given.given_up => tracing::warn!(
                update = number,
                host,
                "the node's Storage Server predates giving an epoch up; the target's booking \
                 returns when the target stops"
            ),
            _ => tracing::info!(
                update = number,
                host,
                "the node gave the update's target up"
            ),
        }
    }

    /// When the next effect awaiting a reply is taken as of unknown end, if one awaits.
    pub(crate) fn next_deadline(&self) -> Option<Instant> {
        self.lock()
            .awaiting
            .iter()
            .map(|awaiting| awaiting.deadline)
            .min()
    }

    /// Publishes phase transitions, relaunches and watch updates collected by [`Self::drive`]
    /// in strict lockstep with [`Self::state`].
    ///
    /// When `driven.expire_probed_gauges` is set, live probed gauges are expired and a FIFO
    /// historical expiration op is enqueued **before** notifying `phase`/`transitions` via
    /// wait-free [`Store::expire_gauges_nonblocking`] (never locking the observation store's
    /// `stats` mutex under [`Self::state`] and never racing behind a newly activated schedule's
    /// fresh gauge writes). Returns any overflow `(gauges, cutoff_ns)` to finish after releasing
    /// [`Self::state`] via [`Self::finish_publish`].
    #[must_use]
    fn publish(&self, state: &State, driven: Driven, now_ns: u64) -> Option<(Vec<String>, i64)> {
        let deferred_expire = if driven.expire_probed_gauges {
            self.recorder.as_ref().and_then(|recorder| {
                let probed = recorder.probed();
                recorder.store().expire_gauges_nonblocking(&probed)
            })
        } else {
            None
        };
        if driven.requests_added {
            self.requests.send_modify(|seq| *seq = seq.wrapping_add(1));
        }
        if driven.retirable {
            self.retirable.send_modify(|seq| *seq = seq.wrapping_add(1));
        }
        let is_quiescent = state.is_quiescent();
        self.quiescent.send_if_modified(|current| {
            let changed = *current != is_quiescent;
            *current = is_quiescent;
            changed
        });
        if let Some((number, report)) = driven.ended {
            for (_, phase) in driven.entered {
                let _ = self.transitions.send(Transition {
                    update: number,
                    phase,
                    report: UpdateReport {
                        phase,
                        ..report.clone()
                    },
                    lost: None,
                });
            }
            self.phase.send_replace(state.releasing());
            return deferred_expire;
        }
        let Some(snap) = state.core.snapshot() else {
            // An update that ended stays in flight while its engines release what it kept, and
            // leaves the flight once the last one did.
            let releasing = state.releasing();
            self.phase.send_if_modified(|phase| {
                let changed = *phase != releasing;
                *phase = releasing;
                changed
            });
            return deferred_expire;
        };
        if !driven.entered.is_empty() || !driven.lost.is_empty() {
            let report = state.completed(snapshot_to_report(&snap, now_ns, state.build_fallback()));
            for (update, phase) in driven.entered {
                let _ = self.transitions.send(Transition {
                    update,
                    phase,
                    report: UpdateReport {
                        phase,
                        ..report.clone()
                    },
                    lost: None,
                });
            }
            for (update, launch) in driven.lost {
                let _ = self.transitions.send(Transition {
                    update,
                    phase: report.phase,
                    report: report.clone(),
                    lost: Some(launch),
                });
            }
        }
        self.phase.send_replace(Some((snap.number, snap.stage)));
        deferred_expire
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
        let records: serde_json::Map<String, Value> = state
            .core
            .epochs()
            .into_iter()
            .map(|(epoch, record)| {
                let fields = json!({
                    "status": record.status.name(),
                    "mods": record.modules,
                    "prev": record.previous.unwrap_or_else(|| "none".to_owned()),
                    "gen": record.generation.unwrap_or(0),
                });
                (epoch.to_string(), fields)
            })
            .collect();
        let mut retire = state.core.retiring().to_vec();
        retire.sort_unstable();
        retire.dedup();
        let u = state.core.active().map(active_model_json);
        json!({
            "active": state.core.is_active(),
            "u": u,
            "asked": state.core.asked(),
            "ticket": state.core.next_ticket(),
            "cont": update::continuation_json(state.core.continuation()),
            "retention": update::retention_json(state.core.retention()),
            "retirement": update::retirement_json(state.core.retirement()),
            "refusals": state.core.refusals(),
            "ended": state
                .core
                .ended_updates()
                .iter()
                .map(|(number, stage)| json!([number, stage.name()]))
                .collect::<Vec<_>>(),
            "unavailable": state.core.unavailable_marks().keys().collect::<Vec<_>>(),
            "retire": retire,
            "held": update::held_json(state.core.held()),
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
        &self.module_keys.deployment
    }

    /// The phases updates enter, for the one reader that logs them; `None` once taken.
    pub(crate) fn transitions(&self) -> Option<tokio::sync::mpsc::UnboundedReceiver<Transition>> {
        service::lock(&self.entered).take()
    }

    /// Gives the machine the end of an effect the leader carried out (an engine it started
    /// again), which `ended` makes by consuming the effect, at the updater's time.
    pub(crate) fn done(&self, ended: impl FnOnce(u64) -> core::Input) {
        let expire = {
            let mut state = self.lock();
            let now_ns = self.now_ns();
            let input = ended(now_ns);
            let record = update::done_json(&input);
            let driven = self.drive(&mut state, input, record);
            self.publish(&state, driven, now_ns)
        };
        self.finish_publish(expire);
    }

    /// Reports that the previous engine `relaunch` asked for did not start again, for `reason`,
    /// while the target engines of launches `targets` still serve its replica
    /// ([`core::Relaunch::failed_beside`]). Returns whether the update keeps those targets
    /// serving the replica on its target epoch; otherwise the replica serves nothing.
    pub(crate) fn relaunch_failed(
        &self,
        relaunch: core::Relaunch,
        reason: String,
        targets: Vec<u64>,
    ) -> bool {
        let (kept, expire) = {
            let mut state = self.lock();
            let now_ns = self.now_ns();
            let previous = relaunch.launch();
            let input = relaunch.failed_beside(reason, targets, now_ns);
            let record = update::done_json(&input);
            let driven = self.drive(&mut state, input, record);
            let kept = driven.kept.contains(&previous);
            let expire = self.publish(&state, driven, now_ns);
            (kept, expire)
        };
        self.finish_publish(expire);
        kept
    }

    /// Subscribes to the unified leader request queue notification sequence.
    ///
    /// Callers call `borrow_and_update()` before draining matching requests via
    /// [`Self::take_requests`] so concurrent pushes emitted while draining never miss a wake.
    pub(crate) fn watch_requests(&self) -> tokio::sync::watch::Receiver<u64> {
        self.requests.subscribe()
    }

    /// Drains every queued [`LeaderRequest`] accepted by `select` in FIFO order, leaving
    /// non-matching requests in their original relative order for their own consumers.
    pub(crate) fn take_requests<T>(
        &self,
        mut select: impl FnMut(LeaderRequest) -> Result<T, LeaderRequest>,
    ) -> Vec<T> {
        let mut state = self.lock();
        let mut taken = Vec::new();
        let mut kept = VecDeque::with_capacity(state.requests.len());
        for request in state.requests.drain(..) {
            match select(request) {
                Ok(item) => taken.push(item),
                Err(other) => kept.push_back(other),
            }
        }
        state.requests = kept;
        taken
    }

    /// The engines of the previous epoch the update in flight asks to start again, each of which
    /// the leader starts and reports by consuming it ([`core::Relaunch::started`],
    /// [`core::Relaunch::failed`], [`Self::relaunch_failed`]).
    pub(crate) fn relaunches(&self) -> Vec<core::Relaunch> {
        self.take_requests(|request| match request {
            LeaderRequest::Relaunch(relaunch) => Ok(relaunch),
            other => Err(other),
        })
    }

    /// The targets a rollback asks to revoke, each of which the leader revokes once no replica
    /// routes to its epoch and reports by consuming it ([`core::Revoke::revoked`]).
    pub(crate) fn revocations(&self) -> Vec<core::Revoke> {
        self.take_requests(|request| match request {
            LeaderRequest::Revoke(revoke) => Ok(revoke),
            other => Err(other),
        })
    }

    /// The serving engines whose sanitizers an epoch update asks to hold or release, paired with
    /// the update's captured real `ReplayBuffer` batches when `held == true` (empty on release).
    pub(crate) fn hold_sanitizers(&self) -> Vec<(core::HoldSanitizer, Vec<u8>)> {
        self.take_requests(|request| match request {
            LeaderRequest::HoldSanitizer {
                hold,
                replay_batches,
            } => Ok((hold, replay_batches)),
            other => Err(other),
        })
    }

    /// The programs the machine asks engines `takes` selects to take, each of which the leader
    /// has its engine take and reports by consuming it ([`core::Program::swapped`],
    /// [`core::Program::declined`], [`core::Program::failed`]): a program update's replicas and
    /// parked standbys, or a promoted standby. The others stay for their own taker.
    pub(crate) fn programs(&self, takes: impl Fn(&core::Program) -> bool) -> Vec<core::Program> {
        self.take_requests(|request| match request {
            LeaderRequest::Program(program) if takes(&program) => Ok(program),
            other => Err(other),
        })
    }

    /// The replicas' engines the recovery in flight asks to start, each of which the leader
    /// starts and reports by consuming it ([`Self::restarted`], [`core::Restart::failed`]).
    pub(crate) fn restarts(&self) -> Vec<core::Restart> {
        self.take_requests(|request| match request {
            LeaderRequest::Restart(restart) => Ok(restart),
            other => Err(other),
        })
    }

    /// Returns the core machine's snapshot for update `number`, whether active or ended.
    pub(crate) fn snapshot_of(&self, number: u64) -> Option<core::UpdateSnapshot> {
        let state = self.lock();
        if let Some(snap) = state.core.snapshot()
            && snap.number == number
        {
            return Some(snap);
        }
        state.ended.get(&number).map(|(snap, _)| snap.clone())
    }

    /// Whether trial observation began for update `number` (either while active or before it
    /// ended).
    pub(crate) fn trial_began(&self, number: u64) -> bool {
        let state = self.lock();
        if let Some(snap) = state.core.snapshot()
            && snap.number == number
        {
            return state.core.trial_observing();
        }
        state.ended.get(&number).is_some_and(|(_, began)| *began)
    }

    /// Gives the machine the end of `restart`: the replica's engine started at launch `launch`,
    /// its links agreeing on engine interface `interface`, which the engine's row states once
    /// the machine adopts it.
    pub(crate) fn restarted(&self, restart: core::Restart, launch: u64, interface: Option<u32>) {
        let expire = {
            let mut state = self.lock();
            state.interfaces.insert(launch, interface);
            let now_ns = self.now_ns();
            let input = restart.started(launch, now_ns);
            let record = update::done_json(&input);
            let driven = self.drive(&mut state, input, record);
            self.publish(&state, driven, now_ns)
        };
        self.finish_publish(expire);
    }

    /// Whether update `number` is in flight swapping the replicas' programs in place: a program
    /// update whose first replica did not decline the target's program as a generation's change.
    pub(crate) fn swaps_program(&self, number: u64) -> bool {
        self.lock().core.snapshot().is_some_and(|update| {
            update.number == number && update.form == core::ChangeForm::Program
        })
    }

    /// Steers the epoch update in flight while it has not ended or turned back (`Input::Steer`):
    /// how migrated requests continue, and the thousandths of new requests the targets take,
    /// which change until the previous epoch drains. Returns the update's number when it is such
    /// an update; any other update, and none, is left as it is and gives `None`.
    pub(crate) fn steer(&self, recompute: bool, share: u32) -> Option<u64> {
        let (steered, expire) = {
            let mut state = self.lock();
            let steered = state
                .core
                .snapshot()
                .filter(|update| {
                    update.form == core::ChangeForm::Epoch && !update.back && !update.stage.ended()
                })
                .map(|update| update.number)?;
            let now_ns = self.now_ns();
            let driven = self.drive(
                &mut state,
                core::Input::Steer {
                    recompute,
                    share,
                    now_ns,
                },
                json!({"k": "steer", "recompute": recompute, "share": share}),
            );
            let expire = self.publish(&state, driven, now_ns);
            (steered, expire)
        };
        self.finish_publish(expire);
        Some(steered)
    }

    /// The engines of the epochs `closed` this daemon started or adopted, the ended ones among
    /// them, and the closed epochs an engine of which is known: what a retention of the closed
    /// epochs names ([`Self::retain`]). The supervision's latest starts and exits are taken
    /// first.
    pub(crate) fn closed_engines(
        &self,
        closed: &std::collections::BTreeSet<u64>,
    ) -> crate::supervision::processes::ClosedEngines {
        self.advance_inner(false);
        self.lock().processes.closed_engines(closed)
    }

    /// What the leader's next image takes over ([`Self::take_over`]). The supervision's latest
    /// starts and exits are taken first, and the launches and the storage awaiting retirement
    /// are read together, so an exit this image took is in both or in neither.
    pub(crate) fn carried(&self) -> Carried {
        self.advance_inner(false);
        let state = self.lock();
        Carried {
            launches: state.processes.launch_records(),
            retire: state.core.retiring().to_vec(),
            held: state.core.held().to_vec(),
        }
    }

    /// Takes over what the leader's previous image carried ([`Self::carried`]), before this
    /// image's updater reads any event: a closed epoch whose engines that image saw end stays
    /// retainable here, and its storage returns at the next retention instead of staying held for
    /// good; the epochs it left awaiting retirement are retired here, and the storage it held for
    /// engines not proven ended is freed once their exits reach this image.
    pub(crate) fn take_over(&self, carried: Carried) {
        let Carried {
            launches,
            retire,
            held,
        } = carried;
        self.lock().processes.adopt_launches(launches);
        if !retire.is_empty() || !held.is_empty() {
            self.adopt(Vec::new(), Vec::new(), retire, held);
        }
    }

    /// Keeps the weights of `epochs`, which no replica serves, on `hosts` and releases the rest of
    /// their storage there once every engine of theirs, `engines` by group and launch, is proven
    /// ended: the machine stops each that is not among `ended`, which their nodes reaped
    /// already, and asks the hosts to keep the weights only after each stop proved its end.
    /// Resolves with the retention's end: `Err` says why the weights were not kept, or not on
    /// every host.
    pub(crate) fn retain(
        &self,
        engines: Vec<(String, u64)>,
        ended: Vec<u64>,
        epochs: Vec<u64>,
        hosts: Vec<String>,
    ) -> tokio::sync::oneshot::Receiver<Result<(), String>> {
        let (retained, end) = tokio::sync::oneshot::channel();
        let expire = {
            let mut state = self.lock();
            state.retained = Some(retained);
            let now_ns = self.now_ns();
            let record = json!({
                "k": "retain",
                "engines": engines.iter().map(|(_, launch)| launch).collect::<Vec<_>>(),
                "reaped": ended,
                "epochs": epochs,
                "hosts": hosts,
            });
            let driven = self.drive(
                &mut state,
                core::Input::Retain {
                    engines,
                    ended,
                    epochs,
                    hosts,
                },
                record,
            );
            self.publish(&state, driven, now_ns)
        };
        self.finish_publish(expire);
        end
    }

    /// The number and stage of the update in flight, as they change.
    pub(crate) fn watch(&self) -> tokio::sync::watch::Receiver<Option<(u64, Stage)>> {
        self.phase.subscribe()
    }

    /// The number and stage of the update in flight.
    pub(crate) fn in_flight(&self) -> Option<(u64, Stage)> {
        *self.phase.borrow()
    }

    /// Whether the updater satisfies `Handover.tla::Quiescent`: no update is active, no effect
    /// reply is awaited, no closed-epoch weight retention is running, and no continuation awaits
    /// synchronous RPCs.
    pub(crate) fn is_quiescent(&self) -> bool {
        self.lock().is_quiescent()
    }

    /// Waits until any update in a terminal phase (`Committed`, `RolledBack`, or `Abandoned`)
    /// finishes its post-update cleanup effects and [`Self::is_quiescent`] holds. Fails
    /// immediately when an active (non-terminal) update is in flight.
    ///
    /// The wait ends: every cleanup effect a terminal update awaits ends by its node's reply or
    /// its own deadline ([`effects`]), and a retention ends with its effects.
    pub(crate) async fn wait_quiescent(&self) -> anyhow::Result<()> {
        let mut phase = self.phase.subscribe();
        loop {
            match *phase.borrow_and_update() {
                None => break,
                Some((_, Stage::Committed | Stage::RolledBack | Stage::Abandoned)) => {}
                Some((number, active)) => {
                    anyhow::bail!(
                        "update {number} is {}: the operation waits until the update ends",
                        active.name()
                    );
                }
            }
            if phase.changed().await.is_err() {
                break;
            }
        }
        let mut quiescent = self.quiescent.subscribe();
        match quiescent.wait_for(|ready| *ready).await {
            Ok(_) => Ok(()),
            Err(_) if self.is_quiescent() => Ok(()),
            Err(_) => anyhow::bail!(
                "the updater ended while an update effect or retention was still in flight"
            ),
        }
    }

    /// Resolves once no committed update is in flight: a committed update awaits the ends of the
    /// effects that release what it kept (the previous epoch's stops, its storage's claims), each
    /// bounded by its own deadline, and a change waits for it to end before it begins (`Updater.tla`
    /// `EndAllowed`).
    ///
    /// # Errors
    ///
    /// [`UpdateError::InProgress`] at once while an update that has not committed is in flight.
    pub(crate) async fn committed_ended(&self) -> Result<(), UpdateError> {
        let mut phase = self.phase.subscribe();
        loop {
            match *phase.borrow_and_update() {
                None => return Ok(()),
                Some((_, Stage::Committed)) => {}
                Some(_) => return Err(UpdateError::InProgress),
            }
            if phase.changed().await.is_err() {
                return Err(UpdateError::InProgress);
            }
        }
    }

    /// How update `number` ended, once it ended and left the updater's flight: a committed
    /// update once the continuation and the cleanup of its committed phase ended too, which
    /// release what it kept, as a change that follows it converges then. `None` for a number the
    /// updater never ran an update of, or once the updater ended.
    pub(crate) async fn settled(&self, number: u64) -> Option<Stage> {
        let mut phases = self.phase.subscribe();
        loop {
            // The update in flight is read before the phase: an update that ends between the two
            // reads is seen still in flight, and its end changes `phases`, which wakes the wait.
            let flying = phases
                .borrow_and_update()
                .is_some_and(|(flying, _)| flying == number);
            match self.phase_of(number)? {
                ended @ (Stage::Committed | Stage::RolledBack | Stage::Abandoned) if !flying => {
                    return Some(ended);
                }
                _ => {}
            }
            phases.changed().await.ok()?;
        }
    }

    /// How update `number` ended, once it committed, rolled back or was abandoned: `Committed`
    /// as soon as it commits, while the effects that release what it kept may still be in
    /// flight. `None` for a number the updater never ran an update of, or once the updater
    /// ended.
    pub(crate) async fn ended(&self, number: u64) -> Option<Stage> {
        let mut phases = self.phase.subscribe();
        loop {
            phases.borrow_and_update();
            match self.phase_of(number)? {
                ended @ (Stage::Committed | Stage::RolledBack | Stage::Abandoned) => {
                    return Some(ended);
                }
                Stage::Preparing | Stage::Switching | Stage::Trial => {}
            }
            phases.changed().await.ok()?;
        }
    }

    /// The stage of update `number`: where it is while it is in flight, and how it ended
    /// afterwards, however many updates ended since (the updater keeps every end); `None` only
    /// for a number the updater never ran an update of.
    pub(crate) fn phase_of(&self, number: u64) -> Option<Stage> {
        self.lock().core.stage_of(number)
    }

    /// The failure that rolled back or abandoned update `number`, whether the update is still in
    /// flight (draining/cleaning up) or has already ended; `None` if no failure was recorded.
    pub(crate) fn failure_of(&self, number: u64) -> Option<Failure> {
        self.snapshot_of(number)
            .and_then(|snap| snap.failure)
            .map(failure_from_core)
    }

    /// Starts the update `(spec, payload)`: its `Preparing` begins, and its acknowledgements
    /// arrive through [`Self::advance`].
    pub(crate) fn apply(
        &self,
        (spec, payload): (core::UpdateSpec, ActivePayload),
    ) -> Result<UpdateReport, UpdateError> {
        let (report, expire) = {
            let mut state = self.lock();
            if state.core.is_active() {
                return Err(UpdateError::InProgress);
            }
            state.trial = None;
            state.transfers = None;
            let now_ns = self.now_ns();
            let input_json = apply_json(&spec, state.core.retiring());
            state.payload = Some(payload);
            let driven = self.drive(&mut state, core::Input::Apply { spec, now_ns }, input_json);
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
            let expire = self.publish(&state, driven, now_ns);
            (report, expire)
        };
        self.finish_publish(expire);
        Ok(report)
    }

    /// Takes the nodes' replies and the engines' reports, and advances the update in flight.
    ///
    /// The replies come first: a node replies to a spawn before the process it started can
    /// report or exit, so an engine's event always finds the launch its spawn's reply made a
    /// target.
    pub(crate) fn advance(&self) {
        self.advance_inner(true);
    }

    fn advance_inner(&self, flush_module_keys_sync: bool) {
        let (expire, module_keys) = {
            let mut state = self.lock();
            let now_ns = self.now_ns();
            let mut driven = Driven::default();
            self.settle(&mut state, &mut driven);
            let events = state.processes.events();
            let module_keys = state.processes.take_module_keys();
            state.take_preparations(&events);
            if let Some((update, engines)) = &mut state.releasing_commit {
                for event in &events {
                    match event {
                        Event::Report {
                            host,
                            generation,
                            report,
                        } => {
                            if let Some(report::Kind::Committed(committed)) = &report.kind
                                && (committed.update == *update || committed.update == 0)
                            {
                                engines.remove(&(host.clone(), *generation));
                            }
                        }
                        Event::Exit(reaped) => {
                            let exit = reaped.exit();
                            engines.remove(&(exit.host.clone(), exit.generation));
                        }
                        Event::Hello { .. } => {}
                    }
                }
                if engines.is_empty() {
                    state.releasing_commit = None;
                }
            }
            let input_json = (!events.is_empty()).then(|| {
                json!({
                    "k": "advance",
                    "events": events.iter().map(trace_event).collect::<Vec<_>>(),
                })
            });
            let core_events: Vec<core::EngineEvent> =
                events.into_iter().filter_map(event_to_core).collect();
            self.take(
                &mut state,
                core::Input::Events {
                    events: core_events,
                    now_ns,
                },
                input_json,
                &mut driven,
            );
            let expire = self.publish(&state, driven, now_ns);
            (expire, module_keys)
        };
        if self.module_keys.enqueue(module_keys) {
            if flush_module_keys_sync {
                self.module_keys.flush();
            } else if let Ok(handle) = tokio::runtime::Handle::try_current() {
                let writer = Arc::clone(&self.module_keys);
                handle.spawn_blocking(move || writer.flush());
            } else {
                self.module_keys.flush();
            }
        }
        self.finish_publish(expire);
    }

    /// Tells the update in flight that the engine `launch` on `host`, a target of an epoch update
    /// that rolls back, is of no use to any request any more ([`EngineClient::handed_back`]): the
    /// rollback stops it without waiting for its own `Drained` ([`core::EngineReport::HandedBack`]).
    ///
    /// [`EngineClient::handed_back`]: crate::engine::client::EngineClient::handed_back
    pub(crate) fn handed_back(&self, host: &str, launch: u64) {
        let expire = {
            let mut state = self.lock();
            let now_ns = self.now_ns();
            let mut driven = Driven::default();
            self.settle(&mut state, &mut driven);
            let input_json = Some(json!({
                "k": "advance",
                "events": [{
                    "k": "report",
                    "host": host,
                    "launch": launch,
                    "r": {"k": "handed_back"},
                }],
            }));
            self.take(
                &mut state,
                core::Input::Events {
                    events: vec![core::EngineEvent::Report {
                        host: host.to_owned(),
                        launch,
                        report: core::EngineReport::HandedBack,
                    }],
                    now_ns,
                },
                input_json,
                &mut driven,
            );
            self.publish(&state, driven, now_ns)
        };
        self.finish_publish(expire);
    }

    /// Whether an effect, or a telling that the update gave its target up, still awaits a node's
    /// reply.
    #[cfg(test)]
    pub(crate) fn awaits_replies(&self) -> bool {
        let state = self.lock();
        !state.awaiting.is_empty() || !state.giving_up.1.is_empty()
    }

    /// Commits the update in flight, and returns it as it stands; `None` when no update is there
    /// to commit.
    #[cfg(test)]
    pub(crate) fn commit(&self) -> Option<UpdateReport> {
        let (report, expire) = {
            let mut state = self.lock();
            if !state.core.can_commit() {
                return None;
            }
            let now_ns = self.now_ns();
            let driven = self.drive(
                &mut state,
                core::Input::Commit { now_ns },
                json!({"k": "commit"}),
            );
            let report = driven.ended.as_ref().map(|(_, r)| r.clone()).or_else(|| {
                state
                    .core
                    .snapshot()
                    .map(|s| snapshot_to_report(&s, now_ns, state.build_fallback()))
            })?;
            let expire = self.publish(&state, driven, now_ns);
            (report, expire)
        };
        self.finish_publish(expire);
        Some(report)
    }

    /// Rolls the update in flight back with `failure` as its reason, and returns it as it stands;
    /// `None` when no update is in flight.
    pub(crate) fn rollback(&self, failure: Failure) -> Option<UpdateReport> {
        let (report, expire) = {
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
                json!({"k": "rollback"}),
            );
            let report = driven.ended.as_ref().map(|(_, r)| r.clone()).or_else(|| {
                state
                    .core
                    .snapshot()
                    .map(|s| snapshot_to_report(&s, now_ns, state.build_fallback()))
            })?;
            let expire = self.publish(&state, driven, now_ns);
            (report, expire)
        };
        self.finish_publish(expire);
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

    /// The update on trial whose trial began ([`Self::begin_trial`]), with a receiver of each
    /// reading its trial reads: what the controllers are called at while it stands on trial.
    pub(crate) fn trial_readings(&self) -> Option<(u64, Vec<tokio::sync::watch::Receiver<u64>>)> {
        let state = self.lock();
        let (number, stage) = state.core.in_flight()?;
        if stage != core::Stage::Trial {
            return None;
        }
        Some((number, state.trial.as_ref()?.readings()))
    }

    /// Rolls back update `number` on trial when a controller returns the kept side's options.
    pub(crate) fn controller_rollback(
        &self,
        number: u64,
        controller: &str,
        reason: String,
    ) -> Option<Failure> {
        let (failure, expire) = {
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
                json!({"k": "threshold"}),
            );
            let expire = self.publish(&state, driven, now_ns);
            (failure, expire)
        };
        self.finish_publish(expire);
        Some(failure)
    }

    /// When update `number`'s trial ends and it commits by itself, while it stands on trial.
    pub(crate) fn ends(&self, number: u64) -> Option<Instant> {
        let ends_ns = self.lock().core.trial_ends_ns(number)?;
        self.origin.checked_add(Duration::from_nanos(ends_ns))
    }

    /// Commits update `number` once its trial reached its end with nothing rolling it back.
    pub(crate) fn conclude(&self, number: u64) {
        let expire = {
            let mut state = self.lock();
            let now_ns = self.now_ns();
            if !state
                .core
                .trial_ends_ns(number)
                .is_some_and(|ends_ns| ends_ns <= now_ns)
            {
                return;
            }
            let driven = self.drive(
                &mut state,
                core::Input::Tick { now_ns },
                json!({"k": "commit"}),
            );
            self.publish(&state, driven, now_ns)
        };
        self.finish_publish(expire);
    }

    /// The trial `begin` makes, given when the update's switch began, decides the update in flight
    /// from now on, and the status reports it.
    pub(crate) fn begin_trial(&self, begin: impl FnOnce(Instant) -> Trial) -> bool {
        let expire = {
            let mut state = self.lock();
            let Some(switch_ns) = state.core.trial_switch_began_ns() else {
                return false;
            };
            let switch = self
                .origin
                .checked_add(Duration::from_nanos(switch_ns))
                .unwrap_or(self.origin);
            state.trial = Some(begin(switch));
            let driven = self.drive(
                &mut state,
                core::Input::BeginTrial,
                json!({"k": "begin_trial"}),
            );
            self.publish(&state, driven, self.now_ns())
        };
        self.finish_publish(expire);
        true
    }

    /// The epochs awaiting retirement: an epoch update's first claim retires them, and with
    /// nothing in flight a retirement does ([`Self::retire`]).
    pub(crate) fn retiring(&self) -> Vec<u64> {
        self.lock().core.retiring().to_vec()
    }

    /// The count of the notices that epochs joined those awaiting retirement outside an update's
    /// claims, as it changes.
    pub(crate) fn watch_retirable(&self) -> tokio::sync::watch::Receiver<u64> {
        self.retirable.subscribe()
    }

    /// Resolves once nothing is in flight ([`Self::is_quiescent`]): no update, effect,
    /// retention, retirement, continuation or post-commit release.
    pub(crate) async fn idle(&self) {
        let mut quiescent = self.quiescent.subscribe();
        // The sender lives as long as this updater, which `self` borrows.
        let _ = quiescent.wait_for(|ready| *ready).await;
    }

    /// States `nodes`, the engines that serve, each executing the epoch its replica serves, as
    /// the layout on which the epochs awaiting retirement are retired ([`core::Input::Retire`]):
    /// each serving epoch claims every host keeping the scopes it executes there, each claim
    /// retiring those epochs. The hosts claimed on are those of `nodes` and those the engines of
    /// the epochs to retire ran on, which this daemon's process table states. Returns whether the
    /// updater took the statement; it takes it only while nothing is in flight, and changes
    /// nothing otherwise.
    pub(crate) fn retire(&self, nodes: Vec<core::Node>) -> bool {
        let (taken, expire) = {
            let mut state = self.lock();
            let retiring: std::collections::BTreeSet<u64> =
                state.core.retiring().iter().copied().collect();
            let mut hosts: std::collections::BTreeSet<String> =
                nodes.iter().map(|node| node.host.clone()).collect();
            hosts.extend(state.processes.hosts_of(&retiring));
            let hosts: Vec<String> = hosts.into_iter().collect();
            let now_ns = self.now_ns();
            let record = update::retire_json(&nodes, &hosts);
            let driven = self.drive(&mut state, core::Input::Retire { nodes, hosts }, record);
            let taken = driven.retired || state.core.retirement().is_some();
            (taken, self.publish(&state, driven, now_ns))
        };
        self.finish_publish(expire);
        taken
    }

    /// `steps` holds the serving epoch's steps against their baseline while the target prepares,
    /// which the status reports.
    pub(crate) fn watch_transfers(&self, steps: Arc<Mutex<StepTime>>) {
        self.lock().transfers = Some(steps);
    }

    /// Promotes the parked engine of launch generation `generation` on `host`, a standby whose
    /// failure domain was lost; with `program`, the machine asks it to execute the replica's
    /// serving program ([`Self::programs`]), which it was not started with.
    pub(crate) fn promote(
        &self,
        host: &str,
        group: &str,
        rank: u32,
        generation: u64,
        program: bool,
    ) {
        let expire = {
            let mut state = self.lock();
            let now_ns = self.now_ns();
            let driven = self.drive(
                &mut state,
                core::Input::PromoteStandby {
                    host: host.to_owned(),
                    group: group.to_owned(),
                    rank,
                    launch: generation,
                    program,
                },
                json!({"k": "promote", "host": host, "launch": generation, "program": program}),
            );
            self.publish(&state, driven, now_ns)
        };
        self.finish_publish(expire);
    }

    /// Records epoch `epoch` as serving `deployment`, as the deployment's first launch serves it:
    /// the machine takes the record, and the epoch table is written from its output.
    pub(crate) fn install(&self, epoch: u64, deployment: &Epoch) {
        let record = EpochStatus {
            epoch,
            engine_config: deployment.engine.clone(),
            previous: None,
            status: core::EpochStatus::Serving,
            generation: None,
        };
        self.adopt(vec![(epoch, record)], Vec::new(), Vec::new(), Vec::new());
    }

    /// Takes the epoch records the table holds and the unavailable marks `marks` a daemon's
    /// previous image carried across its exec: the machine records them, and the epoch table is
    /// written back from its outputs.
    pub(crate) fn adopt_records(&self, marks: Vec<Unavailable>) {
        let records = self.epochs.records().into_iter().collect();
        self.adopt(records, marks, Vec::new(), Vec::new());
    }

    /// Has the machine take `records`, `marks` and the storage awaiting retirement (`retire`
    /// queued, `held` for engines not proven ended) a deployment carries over.
    fn adopt(
        &self,
        records: Vec<(u64, EpochStatus)>,
        marks: Vec<Unavailable>,
        retire: Vec<u64>,
        held: Vec<(u64, u64)>,
    ) {
        let expire = {
            let mut state = self.lock();
            let now_ns = self.now_ns();
            let mut core_records = Vec::with_capacity(records.len());
            for (epoch, record) in records {
                core_records.push((
                    epoch,
                    core::EpochRecord {
                        status: record.status,
                        modules: trace::config_name(&record.engine_config),
                        previous: record.previous.as_ref().map(trace::config_name),
                        generation: record.generation,
                    },
                ));
                self.epochs.record(epoch, record);
            }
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
            let record = update::adopt_json(&core_records, &core_marks, &retire, &held);
            let driven = self.drive(
                &mut state,
                core::Input::Adopt {
                    records: core_records,
                    unavailable: core_marks,
                    retire,
                    held,
                },
                record,
            );
            self.publish(&state, driven, now_ns)
        };
        self.finish_publish(expire);
    }

    /// Why `target` may not be applied without `force`: a rollback marked it unavailable.
    pub(crate) fn unavailable(&self, target: &Epoch) -> Option<Unavailable> {
        self.lock().unavailable.get(&target_digest(target)).cloned()
    }

    /// Every target a rollback marked unavailable.
    pub(crate) fn unavailable_marks(&self) -> Vec<Unavailable> {
        self.lock().unavailable.values().cloned().collect()
    }

    /// The update as the status reports it: the one in flight, else the one that ended last.
    pub(crate) fn status(&self) -> Option<UpdateReport> {
        let state = self.lock();
        match state.core.snapshot() {
            Some(snap) => {
                let now_ns = self.now_ns();
                Some(state.completed(snapshot_to_report(&snap, now_ns, state.build_fallback())))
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

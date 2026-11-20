//! The deployment's updates: moving it to another set of modules as a trial.
//!
//! [`update`] holds the one phase machine ([`update::Update`]): `Preparing`,
//! `Switching`, `Trial`, and `Committed`, `RolledBack` or `Abandoned`, in its
//! two forms (a generation inside the serving engines, an epoch beside them).
//!
//! [`Updater`] is what the daemon keeps of updates: the engine processes it
//! commands ([`Processes`]), the update in flight, the trial that reads its
//! thresholds, what the last update reported and the configurations a
//! rollback marked unavailable. The update entry (`entry`: `Leader::apply`,
//! `commit`, `rollback`) starts and decides updates through it, and the
//! thread the leader service wakes advances the one in flight with the
//! engines' acknowledgements ([`Updater::advance`]). One update is in flight
//! at a time.
//!
//! [`change`] holds a configuration change's request and what applying it did;
//! [`trial`] the thresholds of `update_config.rollback`; [`trace`] the trace of every input the
//! updater acts on, in the terms of the convergence model (`update_config.trace`).

pub(crate) mod change;
pub(crate) mod interference;
pub(crate) mod observe;
pub(crate) mod trial;
pub(crate) mod update;

use std::collections::{BTreeMap, BTreeSet};
use std::sync::{Arc, Mutex, MutexGuard, OnceLock};
use std::time::Instant;

use proto::admin::{Failure, Phase, StepTime, Unavailable, UpdateReport};
use proto::process::{self, report};
use serde_json::{Value, json};

use crate::epoch::{Epoch, Epochs};
use crate::package::trace;
use crate::supervision::processes::{Event, Processes};
use trial::Trial;
use update::{FinishedUpdate, PendingUpdate, RoomWanted, Update};

/// Why applying a configuration change did not start an update.
#[derive(Debug, thiserror::Error)]
pub(crate) enum UpdateError {
    /// Another change is in progress.
    #[error("a change of the deployment is in progress")]
    InProgress,
    /// The configuration is invalid, or asks for a change the deployment
    /// does not make.
    #[error("{0}")]
    Refused(String),
    /// The leader runs no engine process of its own to update.
    #[error("this leader runs no engine process of its own")]
    NoEngine,
    /// The update failed; the message says whether the running engine
    /// still serves.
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

/// Starts the daemon thread that advances `updater` whenever the leader's service
/// posts an activity token on `awake`; ends once the service stops.
pub(crate) fn spawn_advancer(
    updater: Arc<Updater>,
    awake: std::sync::mpsc::Receiver<()>,
) -> anyhow::Result<()> {
    std::thread::Builder::new()
        .name("uniserve-updater".into())
        .spawn(move || {
            while awake.recv().is_ok() {
                while awake.try_recv().is_ok() {}
                updater.advance();
            }
        })?;
    Ok(())
}

/// The daemon's updater: the engine processes it commands and the update in
/// flight.
pub(crate) struct Updater {
    epochs: Arc<Epochs>,
    /// The deployment's name, which names it at every node's daemon and servers.
    deployment: String,
    state: Mutex<State>,
    /// The number and phase of the update in flight, `None` when none is:
    /// whoever waits for a phase waits here instead of reading on a clock.
    phase: tokio::sync::watch::Sender<Option<(u64, Phase)>>,
    /// Every phase an update entered, for the admin event log.
    transitions: tokio::sync::mpsc::UnboundedSender<Transition>,
    /// The log's end, taken once by its reader.
    entered: Mutex<Option<tokio::sync::mpsc::UnboundedReceiver<Transition>>>,
    /// Every ask of an epoch update's target for room in its GPUs' quotas, for the leader to have
    /// the serving engines make ([`Self::room_made`] responds to it).
    rooms: tokio::sync::mpsc::UnboundedSender<RoomWanted>,
    /// The asks' end, taken once by the leader.
    asked: Mutex<Option<tokio::sync::mpsc::UnboundedReceiver<RoomWanted>>>,
    /// The trace of convergence every input is recorded in, once one is attached
    /// ([`Self::trace_to`]).
    trace: OnceLock<Arc<trace::Trace>>,
}

struct State {
    processes: Processes,
    update: Option<Update>,
    /// The thresholds the update on trial is read against, from when it
    /// began its trial.
    trial: Option<Trial>,
    /// The serving epoch's steps against their baseline while an epoch
    /// update's target prepares.
    transfers: Option<Arc<Mutex<StepTime>>>,
    /// What the last update that ended reported, which the status keeps.
    last: Option<UpdateReport>,
    /// The targets a rollback marked unavailable, by their digest.
    unavailable: BTreeMap<String, Unavailable>,
    /// Epochs an update dropped whose storage the next claim retires.
    retire: Vec<u64>,
    /// How the last updates ended, by number, oldest first: what a follower
    /// of one reads once the slot is free, or taken by the next update.
    ended: std::collections::VecDeque<(u64, Phase)>,
}

/// How many ended updates the updater remembers the final phase of: more
/// than can end before the follower of the first reads it.
const ENDED_KEPT: usize = 16;

/// What is left to publish of an update that ended: its number, its report, the phases it
/// entered since they were last published and its targets' asks for room.
type Ended = (u64, UpdateReport, Vec<Phase>, Vec<RoomWanted>);

impl State {
    /// `report` with what the update's trial and transfers read.
    fn completed(&self, report: UpdateReport) -> UpdateReport {
        UpdateReport {
            trial: self.trial.as_ref().map(Trial::report),
            transfers: self.transfers.as_ref().map(|steps| *service::lock(steps)),
            ..report
        }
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
            state: Mutex::new(State {
                processes,
                update: None,
                trial: None,
                transfers: None,
                last: None,
                unavailable: BTreeMap::new(),
                retire: Vec::new(),
                ended: std::collections::VecDeque::new(),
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

    /// Records every input from now on in `trace`, starting with the state the updater is in; a
    /// trace attached already stays.
    pub(crate) fn trace_to(&self, trace: Arc<trace::Trace>) {
        let mut state = self.lock();
        if self.trace.set(trace).is_ok() {
            state.processes.journal();
            self.record(&mut state, serde_json::json!({"k": "open"}));
        }
    }

    /// The updater in the terms of the convergence model (`tools/verification/convergence`, the
    /// state `d` of `Updater.tla` without the revisions): the update in flight (`null` for
    /// none), how the last updates ended, the marks of rolled-back targets, the epochs waiting to
    /// be retired, whether a trial reads thresholds, and the epoch records.
    fn model(&self, state: &State) -> serde_json::Value {
        let records: serde_json::Map<String, serde_json::Value> = self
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
                let fields = serde_json::json!({
                    "status": status,
                    "mods": trace::config_name(&record.config),
                    "prev": previous,
                    "gen": record.generation.unwrap_or(0),
                });
                (epoch.to_string(), fields)
            })
            .collect();
        let mut retire = state.retire.clone();
        retire.sort_unstable();
        retire.dedup();
        serde_json::json!({
            "active": state.update.is_some(),
            "u": state.update.as_ref().map(Update::model),
            "ended": state
                .ended
                .iter()
                .map(|(number, phase)| serde_json::json!([number, phase.name()]))
                .collect::<Vec<_>>(),
            "unavailable": state.unavailable.keys().collect::<Vec<_>>(),
            "retire": retire,
            "recs": records,
            "trial": state.trial.is_some(),
        })
    }

    /// Records `input` in the trace with what was sent since the last record and the state the
    /// updater is in, and goes on recording what is sent; nothing without a trace.
    fn record(&self, state: &mut State, input: serde_json::Value) {
        let Some(trace) = self.trace.get() else {
            return;
        };
        let out = state.processes.sent();
        state.processes.journal();
        trace.record(&serde_json::json!({"input": input, "out": out, "daemon": self.model(state)}));
    }

    /// The deployment's name, which names it at every node's daemon and servers.
    pub(crate) fn deployment(&self) -> &str {
        &self.deployment
    }

    /// The phases updates enter, for the one reader that logs them; `None`
    /// once taken.
    pub(crate) fn transitions(&self) -> Option<tokio::sync::mpsc::UnboundedReceiver<Transition>> {
        service::lock(&self.entered).take()
    }

    /// The asks of epoch updates' targets for room in their GPUs' quotas, for the one reader that
    /// has the serving engines make it; `None` once taken.
    pub(crate) fn room_asks(&self) -> Option<tokio::sync::mpsc::UnboundedReceiver<RoomWanted>> {
        service::lock(&self.asked).take()
    }

    /// Responds with `wanted`: the serving engines made its room, or `made` states why they could not,
    /// which abandons the update. Nothing is responded to for an update that ended meanwhile, whose
    /// target was stopped.
    pub(crate) fn room_made(&self, wanted: &RoomWanted, made: Result<(), String>) {
        let mut state = self.lock();
        let input = serde_json::json!({
            "k": "room_made", "n": wanted.update, "host": wanted.host, "launch": wanted.launch,
            "id": wanted.id, "ok": made.is_ok(),
        });
        let State {
            processes, update, ..
        } = &mut *state;
        if let Some(update) = update
            .as_mut()
            .filter(|update| update.number() == wanted.update)
        {
            update.room_made(processes, wanted, made);
        }
        self.settle(&mut state, input);
    }

    /// The number and phase of the update in flight, as they change.
    pub(crate) fn watch(&self) -> tokio::sync::watch::Receiver<Option<(u64, Phase)>> {
        self.phase.subscribe()
    }

    /// The number and phase of the update in flight.
    pub(crate) fn in_flight(&self) -> Option<(u64, Phase)> {
        *self.phase.borrow()
    }

    /// The phase of update `number`: where it is while it is in flight, and
    /// how it ended afterwards; `None` for an update the updater never ran or
    /// no longer remembers.
    pub(crate) fn phase_of(&self, number: u64) -> Option<Phase> {
        let state = self.lock();
        match state.update.as_ref() {
            Some(update) if update.number() == number => Some(update.phase()),
            _ => state
                .ended
                .iter()
                .rev()
                .find(|(ended, _)| *ended == number)
                .map(|(_, phase)| *phase),
        }
    }

    /// Starts `update`: its `Preparing` begins, and its acknowledgements
    /// arrive through [`Self::advance`].
    ///
    /// # Errors
    ///
    /// `UpdateError::InProgress` while another update is in flight: one
    /// update runs at a time, so an effect has one cause.
    pub(crate) fn apply(&self, mut update: Update) -> Result<UpdateReport, UpdateError> {
        let mut state = self.lock();
        if state.update.is_some() {
            return Err(UpdateError::InProgress);
        }
        state.trial = None;
        state.transfers = None;
        // The epoch form retires with its first claim what earlier updates dropped.
        update.take_retire(&mut state.retire);
        let mut input = update.model();
        if let Some(fields) = input.as_object_mut() {
            fields.insert("k".to_owned(), serde_json::json!("apply"));
        }
        update.start(&mut state.processes);
        let report = update.report();
        state.update = Some(update);
        self.settle(&mut state, input);
        Ok(report)
    }

    /// Takes the engines' reports and advances the update in flight.
    ///
    /// Called by the thread the leader service wakes; with no update the
    /// reports are still drained, so they cannot grow.
    pub(crate) fn advance(&self) {
        let mut state = self.lock();
        let State {
            processes, update, ..
        } = &mut *state;
        let events = processes.events();
        let input = (!events.is_empty()).then(|| {
            serde_json::json!({
                "k": "advance",
                "events": events.iter().map(trace_event).collect::<Vec<_>>(),
            })
        });
        match update.as_mut() {
            Some(update) => update.advance(processes, events),
            // A start that asks for room with no update in flight is no target beside a serving
            // epoch: it is told no room is made, and fails as it would for want of room.
            None => {
                for event in events {
                    if let crate::supervision::processes::Event::Report {
                        host,
                        generation,
                        report,
                    } = &event
                    {
                        update::refuse_room(
                            processes,
                            (host, *generation, report),
                            "no epoch update prepares this engine",
                        );
                    }
                }
            }
        }
        match input {
            Some(input) => self.settle(&mut state, input),
            None => self.publish(&mut state),
        }
    }

    /// Frees the slot of an update that ended (its report stays as the last update's, a rollback
    /// marks its target unavailable, and the epochs it dropped wait for the next claim), records
    /// `input` in the trace, and publishes the phases the update entered.
    fn settle(&self, state: &mut State, input: serde_json::Value) {
        let ended = self.free(state);
        self.record(state, input);
        if let Some(ended) = ended {
            self.publish_ended(ended);
        } else {
            self.publish(state);
        }
    }

    /// Publishes the phases the update in flight entered.
    fn publish(&self, state: &mut State) {
        let Some(update) = state.update.as_mut() else {
            return;
        };
        let PendingUpdate { entered, rooms } = update.drain_pending();
        for wanted in rooms {
            // The leader's reader ends only with the daemon, whose updates end with it.
            let _ = self.rooms.send(wanted);
        }
        let (number, phase) = (update.number(), update.phase());
        let report = update.report();
        let report = state.completed(report);
        for phase in entered {
            let _ = self.transitions.send(Transition {
                update: number,
                phase,
                report: UpdateReport {
                    phase,
                    ..report.clone()
                },
            });
        }
        self.phase.send_replace(Some((number, phase)));
    }

    /// Publishes the phases an update entered up to its end, which `free` took from it.
    fn publish_ended(&self, (number, report, entered, rooms): Ended) {
        for wanted in rooms {
            let _ = self.rooms.send(wanted);
        }
        for phase in entered {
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
    }

    /// Frees the slot of the update in flight once it ended, and returns what is left to publish
    /// of it; `None` while it runs, or when none is in flight.
    fn free(&self, state: &mut State) -> Option<Ended> {
        let phase = state.update.as_ref()?.phase();
        if !phase.ended() {
            return None;
        }
        let FinishedUpdate {
            number,
            phase,
            report,
            entered,
            rooms,
            unavailable,
            retire,
        } = state.update.take()?.finish();
        let report = state.completed(report);
        if let Some(mark) = unavailable {
            state.unavailable.insert(mark.digest.clone(), mark);
        }
        state.retire.extend(retire);
        if state.ended.len() == ENDED_KEPT {
            state.ended.pop_front();
        }
        state.ended.push_back((number, phase));
        state.last = Some(report.clone());
        state.trial = None;
        state.transfers = None;
        Some((number, report, entered, rooms))
    }

    /// Commits the update in flight, and returns it as it stands; `None` when
    /// no update is there to commit.
    pub(crate) fn commit(&self) -> Option<UpdateReport> {
        let mut state = self.lock();
        let State {
            processes, update, ..
        } = &mut *state;
        let update = update.as_mut()?;
        if !update.commit(processes) {
            return None;
        }
        let report = update.report();
        self.settle(&mut state, serde_json::json!({"k": "commit"}));
        Some(report)
    }

    /// Rolls the update in flight back with `failure` as its reason, and returns it as it
    /// stands; `None` when no update is in flight.
    pub(crate) fn rollback(&self, failure: Failure) -> Option<UpdateReport> {
        let mut state = self.lock();
        let State {
            processes, update, ..
        } = &mut *state;
        let update = update.as_mut()?;
        update.rollback(processes, failure);
        let report = update.report();
        self.settle(&mut state, serde_json::json!({"k": "rollback"}));
        Some(report)
    }

    /// Reads the thresholds of update `number` once, `counts` being the
    /// requests counted now: a threshold passed rolls the update back, with
    /// the threshold as its failure, which this returns. Nothing is read
    /// unless the update stands on trial, so the status keeps the reading
    /// that decided a rollback, and a reading cannot decide an update that a
    /// commit or a rollback already ended.
    pub(crate) fn read_trial(&self, number: u64, counts: (u64, u64)) -> Option<Failure> {
        let mut state = self.lock();
        let State {
            processes,
            update,
            trial,
            ..
        } = &mut *state;
        let update = update
            .as_mut()
            .filter(|update| update.number() == number && update.phase() == Phase::Trial)?;
        let failure = trial.as_mut()?.read(counts)?;
        update.rollback(processes, failure.clone());
        self.settle(&mut state, serde_json::json!({"k": "threshold"}));
        Some(failure)
    }

    /// When update `number`'s trial ends and it commits by itself, while it stands on trial.
    pub(crate) fn ends(&self, number: u64) -> Option<Instant> {
        self.lock()
            .update
            .as_ref()
            .filter(|update| update.number() == number)
            .and_then(Update::ends)
    }

    /// Commits update `number` once its trial reached its end with nothing rolling it back: a
    /// fault and every threshold the operator set roll a trial back before its end, so a trial
    /// that reached it stands.
    pub(crate) fn conclude(&self, number: u64) {
        if self.ends(number).is_some_and(|ends| ends <= Instant::now()) {
            self.commit();
        }
    }

    /// The trial `begin` makes, given when the update's switch began (what
    /// its baselines end at), decides the update in flight from now on, and
    /// the status reports it. A trial begins when the switch ended
    /// (`specs/updates.md` §3.7): `false`, and nothing begins, unless the
    /// update in flight stands on trial, which its switch led to.
    pub(crate) fn begin_trial(&self, begin: impl FnOnce(Instant) -> Trial) -> bool {
        let mut state = self.lock();
        let Some(switch) = state
            .update
            .as_ref()
            .filter(|update| update.phase() == Phase::Trial)
            .and_then(Update::switch_began)
        else {
            return false;
        };
        state.trial = Some(begin(switch));
        self.record(&mut state, serde_json::json!({"k": "begin_trial"}));
        true
    }

    /// Takes `retire` as epochs earlier updates dropped, which the next epoch update's first
    /// claim retires.
    #[cfg(test)]
    pub(crate) fn seed_retire(&self, retire: &[u64]) {
        self.lock().retire.extend_from_slice(retire);
    }

    /// The epochs earlier updates dropped whose storage the next epoch update's first claim
    /// retires.
    #[cfg(test)]
    pub(crate) fn retiring(&self) -> Vec<u64> {
        self.lock().retire.clone()
    }

    /// `steps` holds the serving epoch's steps against their baseline while
    /// the target prepares, which the status reports.
    pub(crate) fn watch_transfers(&self, steps: Arc<Mutex<StepTime>>) {
        self.lock().transfers = Some(steps);
    }

    /// The launch generations of the previous epoch's engines that have to
    /// start again for the rollback in flight.
    pub(crate) fn relaunch_due(&self) -> BTreeSet<u64> {
        self.lock()
            .update
            .as_ref()
            .map(Update::relaunch_due)
            .unwrap_or_default()
    }

    /// The previous epoch's engine of launch generation `previous` serves
    /// again at launch generation `launch`, which its owner started it at.
    pub(crate) fn relaunched(&self, previous: u64, launch: u64) {
        let mut state = self.lock();
        let State {
            processes, update, ..
        } = &mut *state;
        if let Some(update) = update.as_mut() {
            update.relaunched(processes, previous, launch);
        }
        let input = serde_json::json!({"k": "relaunched", "previous": previous, "launch": launch});
        self.settle(&mut state, input);
    }

    /// Promotes the parked engine of launch generation `generation` on
    /// `host`, a standby whose failure domain was lost: no engine drains
    /// beside it, and its `Serving` arrives on its own links.
    pub(crate) fn promote(&self, host: &str, group: &str, rank: u32, generation: u64) {
        let mut state = self.lock();
        state.processes.adopt(host, group, rank, generation);
        // A standby's promotion keeps the requests' state and grows into no other layout.
        state
            .processes
            .command(host, generation, update::promote(false, false));
        let input = serde_json::json!({"k": "promote", "host": host, "launch": generation});
        self.record(&mut state, input);
    }

    /// Why `target` may not be applied without `force`: a rollback marked it
    /// unavailable.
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
        for mark in marks {
            state.unavailable.insert(mark.digest.clone(), mark);
        }
    }

    /// The update as the status reports it: the one in flight, else the one
    /// that ended last.
    pub(crate) fn status(&self) -> Option<UpdateReport> {
        let state = self.lock();
        match state.update.as_ref() {
            Some(update) => Some(state.completed(update.report())),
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

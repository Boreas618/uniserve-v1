//! Generation, program, epoch, and memory-reclaim update orchestration, controllers, and
//! candidate verification against the colocated sanitizer.

pub(in crate::process) mod controllers;
pub(in crate::process) mod epoch;
mod epoch_ctrl;
pub(in crate::process) mod generation;
mod jobs;
pub(in crate::process) mod operations;
pub(in crate::process) mod state;
mod verify;

pub(in crate::process) use epoch_ctrl::GrowTrigger;
pub(crate) use verify::format_succession_refusal;

/// The room maker of a sanitizer session of this epoch, which verifies one of its generations or
/// publishes its reference ([`crate::storage::client::RoomMaker`]): it asks the control thread to
/// give back the epoch's own KV cache tail until each device has the bytes free
/// (`EpochLoop::own_room` under `Bound::Device`), and waits for the outcome. No older epoch of
/// the deployment holds room for that storage, which the Storage Server would reclaim from.
pub(in crate::process) fn sanitizer_room(
    control: super::control::jobs::ControlHandle,
) -> crate::storage::client::RoomMaker {
    Arc::new(move |devices| {
        let (reply, replied) = crossbeam_channel::bounded(1);
        let devices_bound = (devices, crate::storage::capacity::Bound::Device);
        let answer = move |made| {
            let _ = reply.send(made);
        };
        if !control.post(move |proc, _| proc.own_room(devices_bound, answer)) {
            return Err("the control thread ended before making room for the sanitizer".into());
        }
        replied
            .recv()
            .map_err(|_| "the engine ended before making room for the sanitizer".to_owned())?
            .map_err(|error| format!("{error:#}"))
    })
}

use std::sync::Arc;

use anyhow::Result;
use crossbeam_channel::Sender;
use hlse_core::epoch::{EpochInput, EpochOutput};
use proto::process::command;
use proto::request::wire;

use self::jobs::{
    CommitOutcome, PrepareInputs, ProgramSwap, apply_program_swap, prepare_generation,
};
pub(crate) use self::verify::CalibrationSample;
use self::verify::Verifier;
use super::control::EpochLoop;
use super::control::jobs::{FnJob, Lane, OperatedJob, SilentJob};
use super::control::lifecycle::{self, Update};
use super::control::reports::{self, starting};
use super::topology::shapes;
use crate::batch::Numerics;

/// A prepared generation's graph options where they differ from the serving ones, with the
/// bounds they hold the engine to ([`shapes::Bounds`]), and whether its runners compute it in
/// shapes of their own (`generation::kernels`): its options shape them otherwise, or its model
/// does not compute in the serving shapes. Only such a generation switches whole, with the
/// schedulers' limits.
pub(in crate::process) struct Shaped {
    pub(super) options: proto::config::GraphOptions,
    pub(super) bounds: shapes::Bounds,
    pub(super) reshapes: bool,
}

/// What a preparation made ready: the modules the generation's schedulers serve, its built-in
/// packages' module and its deployment's module (none for the built-in schedule alone), and its
/// graph options where they differ from the serving ones.
pub(in crate::process) struct Prepared {
    pub(super) schedule: (registry::Module, Option<registry::Module>),
    pub(super) shaped: Option<Shaped>,
    /// The kernel sources of the generation's packages, for a generation of other graph options.
    pub(super) sources: Option<Arc<ops::compute::Sources>>,
    /// What the generation's kernels compute with ([`crate::modules::numerics`]).
    pub(super) numerics: Numerics,
    /// How many times a model was opened to prepare the generation: by the shadow sandbox to
    /// verify it and by this process's ranks to stage it.
    pub(super) opens: u64,
    /// The sample the shadow sandbox calibrated the bounds it admitted the generation under on;
    /// `None` when it calibrated none.
    pub(super) calibration: Option<CalibrationSample>,
}

/// Builds and opens a fresh [`controllers::ControllerHost`] over `builtins` and optional
/// deployment `package` without holding any controller lock.
///
/// # Errors
///
/// When a module does not build or the runtime does not open.
pub(super) fn build_controllers(
    builtins: &proto::config::Package,
    package: Option<&proto::config::Package>,
    store: &Arc<crate::stats::Store>,
    egress: &Arc<dyn registry::Egress>,
) -> Result<controllers::ControllerHost> {
    let built = crate::package::module(builtins)
        .map_err(|error| anyhow::anyhow!("building builtins module: {error}"))?;
    let pkg = package
        .map(crate::package::module)
        .transpose()
        .map_err(|error| anyhow::anyhow!("building deployment module: {error}"))?;
    controllers::ControllerHost::open_with(&built, pkg.as_ref(), store, Arc::clone(egress))
        .map_err(anyhow::Error::msg)
}

impl EpochLoop {
    /// One command of the process interface.
    pub(in crate::process) fn command(&mut self, command: proto::process::Command) {
        let Some(kind) = command.kind else {
            return;
        };
        tracing::info!(
            command = ?kind,
            lifecycle = ?self.control.lifecycle(),
            update = ?self.control.update(),
            "a command of the process interface"
        );
        match kind {
            command::Kind::Prepare(prepare) => self.prepare(prepare),
            command::Kind::Switch(switch) => self.switch(switch.generation, switch.update),
            command::Kind::Commit(commit) => self.commit(commit.update),
            command::Kind::Rollback(rollback) => {
                let reason = if rollback.reason.is_empty() {
                    "the daemon rolled the update back".to_owned()
                } else {
                    rollback.reason
                };
                for output in self.step_control(EpochInput::Rollback {
                    update: rollback.update,
                }) {
                    match output {
                        EpochOutput::DropWaitingPrepare { update } => {
                            self.generations.waiting_prepare_payload = None;
                            let report =
                                lifecycle::tagged(lifecycle::rolled_back(reason.clone()), update);
                            self.report(report);
                        }
                        EpochOutput::StartRollback {
                            generation,
                            kept,
                            executed,
                            update,
                        } => {
                            self.roll_back(
                                generation,
                                kept,
                                update,
                                executed,
                                rollback.untrusted,
                                reason.clone(),
                            );
                        }
                        EpochOutput::RollbackRefused {
                            update,
                            reason: refusal,
                        } => {
                            let report = lifecycle::rollback_refused(refusal, reason.clone());
                            self.report(lifecycle::tagged(report, update));
                        }
                        _ => {}
                    }
                }
            }
            command::Kind::Drain(drain) => self.drain(drain),
            command::Kind::Promote(promote) => {
                self.requests.recompute = promote.recompute;
                for output in self.step_control(EpochInput::Promote { grow: promote.grow }) {
                    match output {
                        EpochOutput::OpenAdmission {
                            promote_gen,
                            readied,
                        } => {
                            self.dispatch_open_admission(promote_gen, readied);
                        }
                        EpochOutput::AlreadyServing { generation } => {
                            self.report(lifecycle::serving(self.launch.engine, generation));
                        }
                        EpochOutput::PromoteRefused { lifecycle } => {
                            self.report(lifecycle::promote_refused(lifecycle));
                        }
                        _ => {}
                    }
                }
            }
            command::Kind::Pause(pause) => {
                self.requests.paused = pause.paused;
                self.release();
            }
            command::Kind::Grow(_) => self.grow(),
            // The interface's reader hands each answer to the ask that waits for it
            // (`egress::Relay::answer`): one here answers an ask that stopped waiting.
            command::Kind::Dialed(_)
            | command::Kind::Sent(_)
            | command::Kind::Received(_)
            | command::Kind::HungUp(_)
            | command::Kind::Listened(_)
            | command::Kind::Accepted(_)
            | command::Kind::Unlistened(_) => {
                tracing::debug!("an outbound connection answer no ask waits for");
            }
        }
    }

    /// `Prepare`: the next generation is made ready beside the one that executes, on a thread
    /// of its own: verified in the resident shadow sandbox when its kernels change, its kernels
    /// selected, installed and prepared on every worker, and the deployment's module its
    /// schedulers serve built and registered once. A generation of other graph options prepares every runner's shape
    /// under them, and the bounds they hold the engine to.
    fn prepare(&mut self, prepare: proto::process::Prepare) {
        let mut started: Option<(u64, u64)> = None;
        let outputs = self.step_control(EpochInput::Prepare {
            update: prepare.update,
            given_generation: prepare.generation,
        });
        for output in outputs {
            match output {
                EpochOutput::DiscardSuperseded {
                    generation: stale,
                    old_update,
                    next_update,
                } => {
                    tracing::warn!(
                        generation = stale,
                        update = old_update,
                        next = next_update,
                        "a newer update's prepare discards the generation an ended update left"
                    );
                    self.discard(stale);
                }
                EpochOutput::CommitSupersededTrial {
                    generation,
                    kept,
                    update,
                    next_update,
                } => {
                    tracing::warn!(
                        generation,
                        update,
                        next = next_update,
                        "a newer update's prepare commits the trial an ended update left"
                    );
                    self.dispatch_commit(generation, kept, update);
                }
                EpochOutput::DeferPrepare {
                    committing,
                    update,
                    replaced_update,
                } => {
                    tracing::info!(
                        committing,
                        update,
                        "a prepare waits for the commit in flight"
                    );
                    if let Some(older) = replaced_update {
                        tracing::warn!(
                            update = older,
                            "a newer update's prepare replaces the one that waited for the commit"
                        );
                    }
                    self.generations.waiting_prepare_payload = Some(prepare);
                    return;
                }
                EpochOutput::StartPrepare { generation, update } => {
                    started = Some((generation, update));
                }
                EpochOutput::PrepareRefused { update, reason } => {
                    return self.report(lifecycle::tagged(
                        lifecycle::prepare_refused(reason),
                        update,
                    ));
                }
                _ => {}
            }
        }
        let Some((generation, updating)) = started else {
            return;
        };
        // A generation changes what the devices compute: a program kept for a swap back may no
        // longer compute alike with what serves.
        self.generations.kept_program = None;
        let stated_graphs = match prepare
            .graphs
            .clone()
            .map(proto::config::GraphOptions::try_from)
            .transpose()
            .map_err(|error| format!("the generation's graph options: {error}"))
        {
            Ok(Some(stated)) if stated != self.generations.options => Some(stated),
            Ok(_) => None,
            Err(reason) => {
                if let Some(engine) = self.engine.as_ref() {
                    if let Some(peer_modules) = engine.peers.peer_modules.as_ref() {
                        peer_modules.finish_early(generation, Err(reason.clone()));
                    } else {
                        engine
                            .execution
                            .binding
                            .cancel_peer_prepare(generation, &reason);
                    }
                }
                return self.finish_prepare_failed(generation, updating, reason);
            }
        };
        let Some(engine) = self.engine.as_ref() else {
            return self.finish_prepare_failed(
                generation,
                updating,
                "the engine has not started".to_owned(),
            );
        };
        // The schedulers serve the modules of the generation's packages: the ones its graph
        // options state, or the serving ones.
        let stated = stated_graphs.as_ref().unwrap_or(&self.generations.options);
        let (builtins, package) = (Arc::clone(&stated.builtins), stated.package.clone());
        let (next_drafts, next_drafter) = (stated.num_speculative_tokens, stated.drafter.clone());
        let serving_options = self.generations.options.clone();
        let serving_numerics = engine.schedulers.numerics;
        let engine_config = self.launch.engine_config.clone();
        let engine_bounds = engine.bounds();

        let workers = engine.execution.workers.clone();
        // The scheduler node's sandbox verifies the generation over every rank, a peer's
        // through the member it holds: a peer verifies nothing itself.
        let sandbox = match engine.peers.upstream {
            None => Verifier::Here(self.sanitizer.handle.clone()),
            Some(_) => Verifier::SchedulerNode,
        };
        // The scheduler node waits, before it states the generation prepared, until every rank
        // installed the buckets the switch moves first; a peer's ranks are waited for through it.
        let route = engine
            .peers
            .upstream
            .is_none()
            .then(|| engine.execution.groups.clone())
            .flatten();
        let binding = Arc::clone(&engine.execution.binding);
        let peer_modules = engine.peers.peer_modules.clone();
        let probing = engine.observability.probing.clone();
        let markers = engine.observability.markers.clone();
        let store = Arc::clone(&self.telemetry.store);
        let egress: Arc<dyn registry::Egress> =
            Arc::clone(&self.links.egress_relay) as Arc<dyn registry::Egress>;
        let control = self.jobs.control();
        // A process of one device and no peer computes no collective: nothing it launches waits
        // on another device, so a module loads into its context while it serves, and serving
        // never stops for it.
        let alone = !binding.has_peers() && peer_modules.is_none() && workers.len() == 1;
        let replay_batches: Vec<proto::replay::ReplayBatch> = if prepare.replay_batches.is_empty() {
            Vec::new()
        } else {
            match service::msgpack::decode(&prepare.replay_batches) {
                Ok(batches) => batches,
                Err(error) => {
                    let reason = format!("decoding Prepare.replay_batches failed: {error}");
                    if let Some(peer_modules) = peer_modules.as_ref() {
                        peer_modules.finish_early(generation, Err(reason.clone()));
                    } else {
                        binding.cancel_peer_prepare(generation, &reason);
                    }
                    return self.finish_prepare_failed(generation, updating, reason);
                }
            }
        };
        let inputs = PrepareInputs {
            generation,
            stated_graphs,
            builtins: Arc::unwrap_or_clone(builtins),
            package: package.map(Arc::unwrap_or_clone),
            next_drafts,
            next_drafter,
            serving_options,
            serving_numerics,
            engine_config,
            engine_bounds,
            workers,
            sandbox,
            route,
            binding,
            peer_modules,
            control,
            alone,
            replay_batches,
            store,
            egress,
            probing,
            markers,
        };
        self.dispatch(FnJob::new(
            Lane::Detached("work"),
            move |background| prepare_generation(background, inputs),
            move |result, proc: &mut EpochLoop, _| proc.prepared(generation, updating, result),
        ));
    }

    /// Runs `job` (CUDA module loading for generation `generation`) on the operations thread at
    /// one batch boundary of every scheduler, provided the engine is still preparing `generation`
    /// and is not draining.
    fn load_modules(
        &mut self,
        generation: u64,
        job: generation::BoundaryJob,
        reply: Sender<Result<()>>,
    ) {
        if self.control.is_boundary_blocked() {
            let _ = reply.send(Err(anyhow::anyhow!("{}", lifecycle::BOUNDARY_REFUSAL)));
            return;
        }
        if self.control.update() != Update::Preparing(generation) {
            let _ = reply.send(Err(anyhow::anyhow!(
                "generation {generation} is no longer being prepared"
            )));
            return;
        }
        let Some(engine) = self.engine.as_ref() else {
            let _ = reply.send(Err(anyhow::anyhow!("the engine has not started")));
            return;
        };
        // The load runs on the operations thread, whose capability its module loads use, at one
        // batch boundary of every scheduler (none to pause when the engine has none).
        let schedulers = engine.inboxes();
        self.dispatch(SilentJob::serial(move |background| {
            let result = epoch::at_boundary(&schedulers, || job(background));
            let _ = reply.send(result);
        }));
    }

    /// Releases [`Update::Program`] back to [`Update::Steady`] and resumes any KV-cache growth
    /// deferred while the host-program update occupied the state machine.
    pub(in crate::process) fn end_program_update(&mut self) {
        for output in self.step_control(EpochInput::EndProgram) {
            if let EpochOutput::ProgramEnded { had_pending_grow } = output
                && had_pending_grow
            {
                self.grow_kept();
            }
        }
    }

    /// Runs the step-boundary schedule swap for an [`proto::reload::UpdateKind::Program`] update on
    /// the operations thread so it serializes cleanly with `Drain`, `Switch`, and `Flush`.
    /// The caller holds the program reservation from the time it accepted the request.
    pub(in crate::process) fn install_program(
        &mut self,
        front: usize,
        id: u64,
        program: Box<reports::ProgramReady>,
    ) {
        debug_assert_eq!(self.control.update(), Update::Program);
        if self.control.is_boundary_blocked() {
            self.end_program_update();
            return self.operated(
                front,
                id,
                Err(anyhow::anyhow!("{}", lifecycle::BOUNDARY_REFUSAL)),
            );
        }
        let Some(engine) = self.engine.as_ref() else {
            self.end_program_update();
            return self.operated(front, id, Err(starting()));
        };
        let schedulers = engine.inboxes();
        let chat = Arc::clone(&self.services.chat);
        let router = Arc::clone(&self.services.router);
        let handlers = Arc::clone(&self.services.handlers);
        let queued = std::time::Instant::now();
        self.dispatch(FnJob::new(
            Lane::Serial,
            move |_| apply_program_swap(&schedulers, &chat, &router, &handlers, *program, queued),
            move |ProgramSwap {
                      target,
                      built,
                      result,
                  },
                  proc: &mut EpochLoop,
                  _| {
                proc.program_installed(front, id, target, built, result);
            },
        ));
    }

    /// Finalizes an [`proto::reload::UpdateKind::Program`] swap once every scheduler switched cleanly:
    /// the generation serves the program's packages `target` from here on, so every host program
    /// opened after this point (the handlers, the router's schedule, the probes, each new
    /// request's processor) is the target's, while the devices keep computing with the modules
    /// they hold, whose device slices are the target's.
    pub(super) fn program_installed(
        &mut self,
        front: usize,
        id: u64,
        (builtins, package): (proto::config::Package, Option<proto::config::Package>),
        built: (crate::modules::Built, Option<crate::modules::Built>),
        result: Result<()>,
    ) {
        // When the control thread took the swap's end from the operations thread.
        service::logging::phase("installed", std::time::Instant::now());
        if let Err(error) = result {
            self.end_program_update();
            return self.operated(front, id, Err(error));
        }
        // The generation's options and the launch configuration share the program's packages.
        let (builtins, package) = (Arc::new(builtins), package.map(Arc::new));
        let replaced = (
            Arc::unwrap_or_clone(std::mem::replace(
                &mut self.generations.options.builtins,
                Arc::clone(&builtins),
            )),
            std::mem::replace(&mut self.generations.options.package, package.clone())
                .map(Arc::unwrap_or_clone),
        );
        self.launch.engine_config.builtins = builtins;
        self.launch.engine_config.package = package;
        self.sync_engine_config();
        if let Some(probing) = self
            .engine
            .as_ref()
            .and_then(|engine| engine.observability.probing.as_ref())
        {
            probing.serve(
                &self.generations.options.builtins,
                self.generations.options.package.as_deref(),
            );
        }
        let _ = self.services.controller.invalidate();
        self.announce(true);
        self.end_program_update();
        self.operated(front, id, Ok(Some(reports::program_applied(true, built))));
        // When the reply left: the daemon's `program` phase ends once its updater takes it.
        service::logging::phase("replied", std::time::Instant::now());
        self.keep_program(replaced);
    }

    /// `ReadTargetLost`: what the registered wasm `Controller` packages state of a target lost
    /// once an epoch update's switch began (`Controller::target_lost`), responding with
    /// `TargetLostStated`.
    pub(in crate::process) fn read_target_lost(&mut self, front: usize, id: u64) {
        let builtins = Arc::clone(&self.generations.options.builtins);
        let package = self.generations.options.package.clone();
        let slot = Arc::clone(&self.services.controller);
        let version = slot.version();
        let store = Arc::clone(&self.telemetry.store);
        let egress: Arc<dyn registry::Egress> =
            Arc::clone(&self.links.egress_relay) as Arc<dyn registry::Egress>;
        let launch_states = self.launch.policy_states.clone();
        self.dispatch(OperatedJob::new(Lane::AdminPool, front, id, move |_| {
            let target_lost = slot.with_host(
                version,
                || build_controllers(&builtins, package.as_deref(), &store, &egress),
                |host, fresh| {
                    if fresh && !launch_states.is_empty() {
                        host.restore_policies(&launch_states);
                    }
                    match host.target_lost() {
                        hlse::controller::TargetLost::Rollback => wire::TargetLost::Rollback,
                        hlse::controller::TargetLost::Relaunch => wire::TargetLost::Relaunch,
                    }
                },
            )?;
            Ok(Some(wire::operated::Reports::TargetLostStated(
                wire::TargetLostStated {
                    target_lost: target_lost as i32,
                },
            )))
        }));
    }

    /// `TuneControllers`: runs registered wasm `Controller` packages against `req.options`,
    /// optional `req.trial`, `req.events`, and daemon-owned `req.policy_states`, responding with
    /// `ControllerDecision` (including updated `Controller`, `Schedule`, and `Allocator` soft
    /// state). When `req.snapshot_only` is set, captures policy soft state without invoking
    /// `Controller::tune` or advancing periodic timers.
    pub(in crate::process) fn tune_controllers(
        &mut self,
        front: usize,
        req: wire::TuneControllers,
    ) {
        let id = req.id;
        let builtins = Arc::clone(&self.generations.options.builtins);
        let package = self.generations.options.package.clone();
        let slot = Arc::clone(&self.services.controller);
        let version = slot.version();
        let store = Arc::clone(&self.telemetry.store);
        let egress: Arc<dyn registry::Egress> =
            Arc::clone(&self.links.egress_relay) as Arc<dyn registry::Egress>;
        let schedulers = self
            .engine
            .as_ref()
            .map(crate::process::topology::start::Engine::inboxes)
            .unwrap_or_default();
        let launch_states = self.launch.policy_states.clone();
        self.dispatch(OperatedJob::new(Lane::AdminPool, front, id, move |_| {
            let snapshot_scheduler = || -> Result<Vec<proto::config::PolicyState>> {
                let Some(scheduler) = schedulers.first() else {
                    return Ok(Vec::new());
                };
                let (tx, rx) = crossbeam_channel::bounded(1);
                if scheduler
                    .send(crate::scheduler::Message::SavePolicies(tx))
                    .is_err()
                {
                    return Ok(Vec::new());
                }
                Ok(epoch::receive(rx)?.unwrap_or_default())
            };

            if req.snapshot_only {
                let mut states = slot
                    .with_loaded(version, controllers::ControllerHost::save_synced_policies)
                    .unwrap_or_default();
                states.extend(snapshot_scheduler()?);
                let decision = wire::ControllerDecision {
                    policy_states: states.into_iter().map(Into::into).collect(),
                    ..Default::default()
                };
                return Ok(Some(wire::operated::Reports::ControllerDecision(decision)));
            }

            let options: hlse::options::Options = hlse::abi::decode(&req.options)
                .map_err(|error| anyhow::anyhow!("decoding controller options: {error}"))?;
            let trial: Option<hlse::controller::Trial> = req
                .trial
                .as_deref()
                .map(hlse::abi::decode)
                .transpose()
                .map_err(|error| anyhow::anyhow!("decoding controller trial: {error}"))?;
            let events = req
                .events
                .into_iter()
                .map(|event| hlse::controller::Event {
                    at: hlse::time::Instant::from_nanos(event.at_ns),
                    source: event.source,
                    kind: event.kind,
                    labels: event.labels.into_iter().collect(),
                })
                .collect();
            let incoming_states: Vec<proto::config::PolicyState> = if req.policy_states.is_empty() {
                launch_states
            } else {
                req.policy_states.into_iter().map(Into::into).collect()
            };
            // A trial's readings reach the controllers as the deployment's series, which the
            // leader daemon publishes and hands every engine (`EngineCommand::series`).
            let ctx = controllers::ControllerContext {
                trial,
                now_ns: req.now_ns,
                events,
                ..controllers::ControllerContext::default()
            };
            let asked = controllers::Asked::of(&ctx);
            let tuned = slot.with_host(
                version,
                || build_controllers(&builtins, package.as_deref(), &store, &egress),
                |host, _| host.tune_with_policies(&options, ctx, asked, &incoming_states),
            )?;

            let mut policy_states = tuned.policy_states;
            policy_states.extend(snapshot_scheduler()?);
            let policy_states: Vec<wire::PolicyState> =
                policy_states.into_iter().map(Into::into).collect();

            let mut answers = Vec::with_capacity(tuned.answers.len());
            for answer in tuned.answers {
                let proposed = answer
                    .proposed
                    .map(|options| hlse::abi::encode(&options))
                    .transpose()
                    .map_err(|error| anyhow::anyhow!("encoding controller options: {error}"))?;
                answers.push(wire::ControllerAnswer {
                    controller: answer.controller,
                    proposed,
                });
            }
            let decision = wire::ControllerDecision {
                answers,
                next_ns: tuned.next_ns,
                policy_states,
                ..Default::default()
            };
            Ok(Some(wire::operated::Reports::ControllerDecision(decision)))
        }));
    }

    pub(super) fn prepared(
        &mut self,
        generation: u64,
        update: u64,
        prepared: Result<(Prepared, Vec<String>)>,
    ) {
        let ok = prepared.is_ok();
        let outputs = self.step_control(EpochInput::PrepareFinished {
            generation,
            update,
            ok,
        });
        for output in outputs {
            match output {
                EpochOutput::Prepared { generation, update } => {
                    if let Ok((prepared, uncompared)) = prepared {
                        let (opens, calibration) = (prepared.opens, prepared.calibration);
                        self.generations.prepared = Some(prepared);
                        self.report(lifecycle::report(proto::process::report::Kind::Prepared(
                            proto::process::Prepared {
                                generation,
                                uncompared,
                                // The generation's modules are loaded: the daemon adds every key to
                                // the record of the revision that converges.
                                module_keys: crate::modules::kernels::loaded_keys(),
                                update,
                                opens,
                                calibration_rows: calibration.map(|sample| sample.rows),
                                calibration_placements: calibration.map(|sample| sample.placements),
                            },
                        )));
                        return;
                    }
                }
                EpochOutput::PrepareFailed {
                    generation, update, ..
                } => {
                    self.discard(generation);
                    if let Err(error) = prepared {
                        self.report(lifecycle::tagged(
                            lifecycle::prepare_failed(format!("{error:#}")),
                            update,
                        ));
                    }
                    return;
                }
                EpochOutput::DiscardStalePrepare { generation } => {
                    self.discard(generation);
                    return;
                }
                _ => {}
            }
        }
    }

    /// Drives an early `Prepare` failure strictly through [`EpochControl`]'s `PrepareFinished`
    /// outputs so every failure report carries the machine's authoritative `update` tag and stale
    /// preparations never emit spurious failure reports.
    fn finish_prepare_failed(&mut self, generation: u64, update: u64, reason: String) {
        let outputs = self.step_control(EpochInput::PrepareFinished {
            generation,
            update,
            ok: false,
        });
        for output in outputs {
            match output {
                EpochOutput::PrepareFailed { update, .. } => {
                    self.report(lifecycle::tagged(lifecycle::prepare_failed(reason), update));
                    return;
                }
                EpochOutput::DiscardStalePrepare { generation } => {
                    self.discard(generation);
                    return;
                }
                _ => {}
            }
        }
    }

    /// Discards `generation`, prepared or being prepared, on the operations thread, and grows the
    /// KV cache back into the room its preparation took and its reclaim gives back.
    pub(super) fn discard(&mut self, generation: u64) {
        self.generations.prepared = None;
        if let Some(sanitizer) = &self.sanitizer.handle {
            sanitizer.discard(generation);
        }
        let Some(engine) = self.engine.as_ref() else {
            return;
        };
        if let Some(peer_modules) = &engine.peers.peer_modules {
            peer_modules.cancel(generation, "generation discarded on peer");
        } else {
            engine
                .execution
                .binding
                .cancel_peer_prepare(generation, "generation discarded on scheduler node");
        }
        let schedulers = engine.inboxes();
        let workers = engine.execution.workers.clone();
        let binding = Arc::clone(&engine.execution.binding);
        self.dispatch(SilentJob::serial(move |background| {
            if let Err(error) = generation::discard(background, &workers, &binding, generation) {
                tracing::warn!(generation, %error, "a discarded generation was not released");
            }
            if let Err(error) =
                generation::reclaim_at_boundary(background, &schedulers, &workers, &binding)
            {
                tracing::warn!(generation, %error, "boundary reclamation after discard failed");
            }
        }));
        self.grow_after_update();
        self.state_ledger(format!("the discard of generation {generation}"));
    }

    /// `Switch`: the prepared generation's schedule serves from one batch boundary of every
    /// scheduler, its hottest group of buckets as every rank captured them, then its kernels
    /// whole, the previous generation kept; `Switched` is reported then, which begins the trial,
    /// and the other groups switch during the trial ([`generation::Switching`]).
    fn switch(&mut self, generation: u64, update: u64) {
        for output in self.step_control(EpochInput::Switch { generation, update }) {
            if let EpochOutput::SwitchRefused { update, reason, .. } = output {
                return self.report(lifecycle::tagged(lifecycle::switch_refused(reason), update));
            }
        }
        let (Some(engine), Some(prepared)) =
            (self.engine.as_ref(), self.generations.prepared.take())
        else {
            let outputs = self.step_control(EpochInput::SwitchFinished {
                generation,
                ok: false,
            });
            let reason = format!("generation {generation} holds nothing prepared to switch to");
            for output in outputs {
                if let EpochOutput::SwitchFailed {
                    report_rollback: true,
                    ..
                } = output
                {
                    self.report(lifecycle::tagged(lifecycle::rolled_back(reason), update));
                    return;
                }
            }
            return;
        };

        // A peer's ranks switch between the scheduler node's batches, on its frame: its own
        // daemon's command is acknowledged at once.
        let Prepared {
            schedule,
            shaped,
            sources,
            numerics,
            ..
        } = prepared;
        self.generations.trial_sources = sources;
        if engine.peers.upstream.is_some() {
            return self.switched(generation, (shaped, numerics), Ok(None));
        }
        let kept_numerics = engine.schedulers.numerics;
        let schedulers = engine.inboxes();
        let route = engine.execution.groups.clone();
        let served = Arc::clone(&engine.schedulers.served);
        let workers = engine.execution.workers.clone();
        // Only a generation whose runners compute it in shapes of their own switches whole, the
        // schedulers taking its limits at the boundary its ranks switch at.
        let limits = shaped
            .as_ref()
            .filter(|shaped| shaped.reshapes)
            .map(|shaped| {
                (
                    Arc::clone(&shaped.bounds.scheduling),
                    Arc::clone(&engine.schedulers.bounds.scheduling),
                )
            });
        // A switch of the trial's buckets that fails ends the trial in a rollback.
        let control = self.jobs.control();
        let failed: generation::Failed = Box::new(move |reason| {
            let _ = control.post(move |proc, _| proc.switching_failed(generation, reason));
        });
        let shaped = shaped.map(Box::new);
        self.dispatch(FnJob::new(
            Lane::Serial,
            move |_| {
                generation::switch(
                    &schedulers,
                    route.as_ref(),
                    &workers,
                    &served,
                    (generation, failed),
                    &schedule,
                    limits.as_ref().map(|(next, kept)| (next, kept)),
                    (kept_numerics, numerics),
                )
            },
            move |result, proc: &mut EpochLoop, _| {
                proc.switched(generation, (shaped.map(|s| *s), numerics), result);
            },
        ));
    }

    /// The switch to `generation`, of graph options `shaped` where they differ from the serving
    /// ones and of kernels that compute with `numerics`, ended: on trial once it switched.
    pub(super) fn switched(
        &mut self,
        generation: u64,
        (shaped, numerics): (Option<Shaped>, Numerics),
        switched: Result<Option<generation::Switching>>,
    ) {
        let ok = switched.is_ok();
        let outputs = self.step_control(EpochInput::SwitchFinished { generation, ok });
        let switching = match switched {
            Ok(switching) => switching,
            Err(error) => {
                for output in outputs {
                    if let EpochOutput::SwitchFailed {
                        generation,
                        report_rollback: true,
                    } = output
                    {
                        let reason =
                            format!("the switch to generation {generation} failed: {error:#}");
                        self.report(lifecycle::rolled_back(reason));
                    }
                }
                return self.discard(generation);
            }
        };
        let update = outputs
            .into_iter()
            .find_map(|out| match out {
                EpochOutput::Switched { update, .. } => Some(update),
                _ => None,
            })
            .unwrap_or_else(|| self.control.updating());

        self.generations.switching = switching;
        // The generation's numerics are the engine's, the kept ones what a rollback serves again.
        if let Some(engine) = self.engine.as_mut() {
            self.generations.kept_numerics =
                Some(std::mem::replace(&mut engine.schedulers.numerics, numerics));
        }
        // The engine holds its requests to the generation's graphs from its switch on, and
        // states them to its daemons.
        if let (Some(shaped), Some(engine)) = (shaped, self.engine.as_mut()) {
            let packages_changed = shaped.options.builtins != self.generations.options.builtins
                || shaped.options.package != self.generations.options.package;
            let kept = Shaped {
                options: std::mem::replace(&mut self.generations.options, shaped.options),
                bounds: engine.bounds(),
                reshapes: shaped.reshapes,
            };
            engine.set_bounds(shaped.bounds);
            self.generations.kept_options = Some(kept);
            // The probes, handlers, and routing schedule of the packages that serve from now on.
            if let Some(probing) = engine.observability.probing.as_ref() {
                probing.serve(
                    &self.generations.options.builtins,
                    self.generations.options.package.as_deref(),
                );
            }
            self.services.reset_packages();
            if packages_changed {
                let _ = self.services.controller.invalidate();
            }
        }
        // What the engine serves from its switch on, to its daemons: the page seeds follow the
        // generation's numerics, whose blocks the schedulers key from now on, and the bounds its
        // graphs.
        self.announce(true);
        self.report(lifecycle::report(proto::process::report::Kind::Switched(
            proto::process::Switched { generation, update },
        )));
    }

    /// `Commit`: the generation on trial stays, and the kept one is released after its last
    /// batch; the engine is committing until that job ended ([`Self::committed`]).
    fn commit(&mut self, update: u64) {
        for output in self.step_control(EpochInput::Commit { update }) {
            match output {
                EpochOutput::StartCommit {
                    generation,
                    kept,
                    update,
                } => self.dispatch_commit(generation, kept, update),
                EpochOutput::CommitAlreadyInFlight => return,
                EpochOutput::CommitRefused { update, reason } => {
                    return self
                        .report(lifecycle::tagged(lifecycle::commit_refused(reason), update));
                }
                _ => {}
            }
        }
    }

    /// Dispatches the serial commit job once [`EpochControl`] moved `Trial(generation)` to
    /// `Committing(generation)` (from either `Command::Commit` or a superseding `Prepare`).
    fn dispatch_commit(&mut self, generation: u64, kept: u64, updating: u64) {
        let Some(engine) = self.engine.as_ref() else {
            // An engine that has not started keeps no generation to release.
            for output in self.step_control(EpochInput::CommitFinished {
                generation,
                ok: true,
            }) {
                if let EpochOutput::CommitEnded {
                    resume_waiting_prepare: Some(_),
                    ..
                } = output
                    && let Some(prepare) = self.generations.waiting_prepare_payload.take()
                {
                    self.prepare(prepare);
                }
            }
            return;
        };
        // The engine serves the generation from here on; the sandbox learns it when the job
        // below ends (`committed`, `rolled_back`), and verifies nothing before.
        if let Some(sanitizer) = &self.sanitizer.handle {
            sanitizer.committing(generation);
        }
        // A peer's ranks commit on the scheduler node's frame, which switched them before the
        // trial began: the regions the generation replaced on its devices are given back.
        let binding = Arc::clone(&engine.execution.binding);
        if engine.peers.upstream.is_some() {
            return self.dispatch(FnJob::new(
                Lane::Serial,
                move |background| {
                    binding
                        .commit_regions(background, generation)
                        .and_then(|()| binding.commit_models(background, generation))
                        .map_err(anyhow::Error::from)
                },
                move |result, proc: &mut EpochLoop, _| proc.committed(generation, result),
            ));
        }
        let schedulers = engine.inboxes();
        let route = engine.execution.groups.clone();
        let workers = engine.execution.workers.clone();
        let served = Arc::clone(&engine.schedulers.served);
        let switching = self.generations.switching.take();
        let limits = self
            .generations
            .kept_options
            .as_ref()
            .filter(|kept| kept.reshapes)
            .map(|kept| Arc::clone(&kept.bounds.scheduling));
        // The trial keyed its blocks by numerics of its own when the two generations compute
        // otherwise: the generation's own key them from its commit on.
        let numerics = engine.schedulers.numerics;
        let kept_numerics = self.generations.kept_numerics.unwrap_or(numerics);
        let renumbered = (kept_numerics != numerics).then_some(numerics);
        self.dispatch(FnJob::new(
            Lane::Serial,
            move |background| {
                // The trial's buckets after its hottest group switch before the commit; a switch
                // that failed ends the trial in a rollback instead.
                if let Some(Err(error)) = switching.map(generation::Switching::finish) {
                    let reason = format!(
                        "generation {generation}'s buckets did not switch before its commit: {error:#}"
                    );
                    let rolled = generation::rollback(
                        background,
                        &schedulers,
                        route.as_deref(),
                        (&workers, &binding),
                        &served,
                        (generation, true),
                        (kept, kept_numerics, limits.as_ref()),
                    );
                    return CommitOutcome::RolledBack {
                        update: updating,
                        reason,
                        result: rolled,
                    };
                }
                let committed = generation::commit(
                    background,
                    &schedulers,
                    route.as_deref(),
                    (&workers, &binding),
                    generation,
                    renumbered,
                );
                CommitOutcome::Committed {
                    generation,
                    result: committed,
                }
            },
            move |outcome, proc: &mut EpochLoop, _| match outcome {
                CommitOutcome::Committed { generation, result } => {
                    proc.committed(generation, result)
                }
                CommitOutcome::RolledBack {
                    update,
                    reason,
                    result,
                } => proc.rolled_back(update, reason, result),
            },
        ));
    }

    /// The switch of generation `generation`'s buckets during its trial failed for `reason`: a
    /// generation still on trial rolls back by itself, as one whose batches fault does.
    pub(super) fn switching_failed(&mut self, generation: u64, reason: String) {
        for output in self.step_control(EpochInput::FaultOnTrial {
            generation: Some(generation),
        }) {
            if let EpochOutput::StartRollback {
                generation,
                kept,
                update,
                ..
            } = output
            {
                let reason = format!("generation {generation}'s buckets did not switch: {reason}");
                self.roll_back(generation, kept, update, true, true, reason);
            }
        }
    }

    /// The commit's job ended: the generation the trial kept is released, the committed one is
    /// the sandbox's baseline and the source of the next generation's kernels, and `Committed`
    /// tells the daemon so; a failed commit fails the process. Either way the commit ended, and a
    /// prepare that waited for it is taken.
    pub(super) fn committed(&mut self, generation: u64, committed: Result<()>) {
        let ok = committed.is_ok();
        let outputs = self.step_control(EpochInput::CommitFinished { generation, ok });
        let mut resume_waiting = false;
        let mut commit_update = self.control.updating();
        for output in outputs {
            if let EpochOutput::CommitEnded {
                update,
                resume_waiting_prepare,
                ..
            } = output
            {
                commit_update = update;
                resume_waiting = resume_waiting_prepare.is_some();
            }
        }
        match committed {
            Ok(()) => self.commit_released(generation, commit_update, resume_waiting),
            Err(error) => {
                if let Some(sanitizer) = &self.sanitizer.handle {
                    sanitizer.settled(generation);
                }
                let reason = format!("the commit of generation {generation} failed: {error:#}");
                self.fail(
                    reason.clone(),
                    lifecycle::fault(proto::process::FaultKind::Commit, reason, None),
                );
                if resume_waiting
                    && let Some(prepare) = self.generations.waiting_prepare_payload.take()
                {
                    self.prepare(prepare);
                }
            }
        }
    }

    /// What a commit whose job released the kept generation leaves ([`Self::committed`]).
    fn commit_released(&mut self, generation: u64, update: u64, resume_waiting: bool) {
        self.generations.kept_options = None;
        self.generations.kept_numerics = None;
        if let Some(markers) = self
            .engine
            .as_ref()
            .and_then(|engine| engine.observability.markers.as_ref())
        {
            markers.retire_before(generation);
        }
        // Every generation made from now on keys its packages' kernels by the committed sources.
        if let Some(sources) = self.generations.trial_sources.take() {
            crate::modules::kernels::set_slot_sources(sources);
        }
        // The shadow sandbox's baseline is the generation that serves.
        if let Some(sanitizer) = &self.sanitizer.handle {
            sanitizer.commit(generation);
        }
        self.state_ledger(format!("the commit of generation {generation}"));
        // Report `Committed` tagged with the committed update before taking any waiting prepare.
        self.report(lifecycle::tagged(lifecycle::committed(), update));
        if resume_waiting && let Some(prepare) = self.generations.waiting_prepare_payload.take() {
            self.prepare(prepare);
        }
        self.grow_after_update();
    }

    /// Leaves `generation` for `reason`: switched back at a batch boundary when it `executed`,
    /// discarded otherwise; acknowledged with `RolledBack` either way. When `untrusted` is set,
    /// running requests are preempted and resumed from pre-trial trusted blocks even if the kept
    /// generation shares the trial's numerics.
    pub(in crate::process) fn roll_back(
        &mut self,
        generation: u64,
        kept: u64,
        updating: u64,
        executed: bool,
        untrusted: bool,
        reason: String,
    ) {
        if !executed {
            self.discard(generation);
            return self.report(lifecycle::rolled_back(reason));
        }
        let Some(engine) = self.engine.as_ref() else {
            return;
        };
        // A peer's ranks roll back between the scheduler node's batches, on its frame; the
        // regions the generation mapped on its devices are given back at its next preparation,
        // once those ranks no longer address them.
        if engine.peers.upstream.is_some() {
            return self.rolled_back(updating, reason, Ok(()));
        }
        let schedulers = engine.inboxes();
        let route = engine.execution.groups.clone();
        let workers = engine.execution.workers.clone();
        let binding = Arc::clone(&engine.execution.binding);
        let served = Arc::clone(&engine.schedulers.served);
        // Only a generation whose runners compute it in shapes of their own gave the schedulers
        // other limits.
        let limits = self
            .generations
            .kept_options
            .as_ref()
            .filter(|kept| kept.reshapes)
            .map(|kept| Arc::clone(&kept.bounds.scheduling));
        // The kept generation's numerics key the schedulers' blocks again; a switch that never
        // took effect kept none, and the serving ones stay.
        let kept_numerics = self
            .generations
            .kept_numerics
            .unwrap_or(engine.schedulers.numerics);
        // The trial's buckets switch no further: the rollback fails the readiness the switch
        // waits on, and the switch's thread ends behind it.
        let switching = self.generations.switching.take();
        if let Some(switching) = &switching {
            switching.stop();
        }
        self.dispatch(FnJob::new(
            Lane::Serial,
            move |background| {
                let rolled = generation::rollback(
                    background,
                    &schedulers,
                    route.as_deref(),
                    (&workers, &binding),
                    &served,
                    (generation, untrusted),
                    (kept, kept_numerics, limits.as_ref()),
                );
                if let Some(Err(error)) = switching.map(generation::Switching::finish) {
                    tracing::info!(
                        generation,
                        %error,
                        "the trial's buckets stopped switching"
                    );
                }
                rolled
            },
            move |result, proc: &mut EpochLoop, _| proc.rolled_back(updating, reason, result),
        ));
    }

    /// Grows the KV cache into what the update's reclaim gave back of the processes'
    /// reservations, once the update committed, rolled back or was discarded and one
    /// generation's graphs remain: the reservations fall to what the processes measure with the
    /// growth part of the standing update room once the superseded storages are released
    /// (`WeightBinding::settle_process`). Every update's end grows. The grow waits as any grow
    /// does while the engine cannot apply it ([`Self::grow`]).
    fn grow_after_update(&mut self) {
        self.grow_back();
    }

    /// Grows the KV cache back into what the epoch's own reclaim pass gave back to its
    /// sanitizer while it published its reference for an epoch update (`sanitizer_room`), once
    /// the daemon released the hold: the epoch update was abandoned or rolled back, and this
    /// epoch serves on.
    pub(in crate::process) fn grow_after_hold(&mut self) {
        self.grow_back();
    }

    /// Closes the switch-time host regions an own reclaim pass attached and grows the KV cache.
    fn grow_back(&mut self) {
        // A generation that made room in the epoch's own KV cache (`EpochLoop::own_room`) may
        // have stored the unheld blocks of the tail in switch-time host regions: they close
        // once the requests that hit them loaded them back.
        self.close_switch_hosts();
        self.grow();
    }

    /// A switch back ended.
    pub(super) fn rolled_back(&mut self, update: u64, reason: String, rolled: Result<()>) {
        let ok = rolled.is_ok();
        let outputs = self.step_control(EpochInput::RollbackFinished { update, ok });
        let (left, kept, resume_waiting) = outputs
            .into_iter()
            .find_map(|out| match out {
                EpochOutput::RollbackEnded {
                    left,
                    kept,
                    resume_waiting_prepare,
                    ..
                } => Some((left, kept, resume_waiting_prepare.is_some())),
                _ => None,
            })
            .unwrap_or((self.control.generation(), self.control.generation(), false));
        if let Err(error) = rolled {
            if let Some(sanitizer) = &self.sanitizer.handle {
                sanitizer.settled(left);
            }
            let reason = format!("the rollback to generation {kept} failed: {error:#}");
            self.fail(
                reason.clone(),
                lifecycle::fault(proto::process::FaultKind::Rollback, reason, None),
            );
            if resume_waiting && let Some(prepare) = self.generations.waiting_prepare_payload.take()
            {
                self.prepare(prepare);
            }
            return;
        }
        // The shadow sandbox keeps the kept generation as its baseline.
        if let Some(sanitizer) = &self.sanitizer.handle {
            sanitizer.discard(left);
        }
        if let (Some(numerics), Some(engine)) =
            (self.generations.kept_numerics.take(), self.engine.as_mut())
        {
            engine.schedulers.numerics = numerics;
        }
        self.generations.trial_sources = None;
        if let (Some(kept_shaped), Some(engine)) =
            (self.generations.kept_options.take(), self.engine.as_mut())
        {
            let packages_changed = kept_shaped.options.builtins
                != self.generations.options.builtins
                || kept_shaped.options.package != self.generations.options.package;
            self.generations.options = kept_shaped.options;
            engine.set_bounds(kept_shaped.bounds);
            if let Some(probing) = engine.observability.probing.as_ref() {
                probing.serve(
                    &self.generations.options.builtins,
                    self.generations.options.package.as_deref(),
                );
            }
            self.services.reset_packages();
            if packages_changed {
                let _ = self.services.controller.invalidate();
            }
        }
        // What the engine serves again, to its daemons: the kept generation's page seeds and
        // bounds.
        self.announce(true);
        self.state_ledger(format!("the rollback of generation {left} to {kept}"));
        self.report(lifecycle::tagged(lifecycle::rolled_back(reason), update));
        if resume_waiting && let Some(prepare) = self.generations.waiting_prepare_payload.take() {
            self.prepare(prepare);
        }
        self.grow_after_update();
    }
}

#[cfg(test)]
mod program_occupancy_tests {
    use std::collections::BTreeMap;
    use std::num::NonZeroU32;
    use std::sync::Arc;

    use proto::process::{Command, Upstream, command, report, upstream};
    use proto::request::wire::{self, from_engine};
    use service::Connection;
    use testkit::LONG;

    use super::*;
    use crate::process::topology::binding::{Target as LoadTarget, WeightBinding};
    use crate::process::topology::shapes::Bounds;
    use crate::process::topology::start::{
        Engine, EpochTransition, ExecutionPlane, Observability, PeerLinks, SchedulerPlane,
    };

    /// A CPU deployment with no worker group, over the tracked Qwen3-MoE fixture checkpoint.
    ///
    /// The control thread loads the chat engine of the checkpoint the deployment's model reads
    /// before it serves anything (`telemetry::HostServices::load`), and that load fails when the
    /// checkpoint does not open, so the configuration must name a checkpoint that exists.
    pub(super) fn test_engine_config() -> proto::config::EngineConfig {
        proto::config::EngineConfig {
            executable: proto::BUILD.to_owned(),
            model: proto::config::ModelConfig {
                model: testkit::fixtures::qwen3_moe_bf16()
                    .to_string_lossy()
                    .into_owned(),
                root: None,
                locks: proto::checkpoint::Locks::default(),
                base: None,
                lora_path: None,
                max_model_len: 64,
                dtype: proto::request::ModelDtype::BFloat16,
                generation_limits: Default::default(),
                bos: 1,
                eos: vec![2],
            },
            parallel: proto::config::ParallelConfig {
                tensor_parallel_size: std::num::NonZeroUsize::MIN,
                data_parallel_size: std::num::NonZeroUsize::MIN,
                engine_host: "test-host".to_owned(),
                worker_groups: Vec::new(),
                role: proto::config::ReplicaRole::Unified,
                replicas: Vec::new(),
            },
            max_running_requests: std::num::NonZeroUsize::MIN,
            max_num_batched_tokens: None,
            max_logprobs: 1,
            device: proto::config::DeviceConfig {
                device: proto::config::DeviceKind::Cpu,
                ..Default::default()
            },
            scheduler: Default::default(),
            media: Default::default(),
            mem_fraction_static: 0.9,
            load: Default::default(),
            kv_cache: Default::default(),
            moe: Default::default(),
            cuda_graph: Default::default(),
            builder: Default::default(),
            worker: Default::default(),
            sanitizer: Default::default(),
            speculative: Default::default(),
            video: Default::default(),
            processor_options: Default::default(),
            chat: Default::default(),
            profiling: Default::default(),
            kv_events: Default::default(),
            package: None,
            builtins: Default::default(),
        }
    }

    fn test_epoch_loop() -> (EpochLoop, Connection, Connection) {
        let (engine_requests, daemon_requests) = std::os::unix::net::UnixStream::pair().unwrap();
        let (engine_process, daemon_process) = std::os::unix::net::UnixStream::pair().unwrap();
        let launch = proto::config::EngineArgs::new(test_engine_config());
        let config = &launch.engine_config;
        let mut main = EpochLoop::new(
            Connection::new(engine_requests).unwrap(),
            NonZeroU32::MIN,
            proto::Version(proto::ENGINE_INTERFACE.newest()),
            Connection::new(engine_process).unwrap(),
            launch.clone(),
        )
        .unwrap();
        let scheduling = proto::config::SchedulerConfig::of(
            config,
            config.scheduler.max_batch.get(),
            config
                .max_num_batched_tokens
                .map_or(1024, std::num::NonZeroUsize::get),
        );
        main.engine = Some(Engine {
            schedulers: SchedulerPlane {
                threads: Vec::new(),
                bounds: Bounds::of(
                    Vec::new(),
                    crate::scheduler::ceilings(std::iter::empty::<&crate::batch::Capacity>()),
                    config.model.generation_limits.clone(),
                    (scheduling, None),
                ),
                tuning: Arc::new(arc_swap::ArcSwap::from_pointee(proto::config::Tuning::of(
                    config, 0,
                ))),
                max_running_requests: config.scheduler.max_batch.get(),
                served: Arc::new(crate::batch::Generations::new(0, 0)),
                numerics: crate::batch::Numerics(storage::Key([0_u8; 32])),
                storage_endpoint: None,
            },
            execution: ExecutionPlane {
                workers: Vec::new(),
                groups: None,
                binding: Arc::new(WeightBinding::new(
                    Vec::new(),
                    LoadTarget::of(config, BTreeMap::new()),
                    Vec::new(),
                )),
                head: None,
                session: Box::new(|| Ok(())),
            },
            peers: PeerLinks::standalone(),
            transition: EpochTransition::none(),
            observability: Observability::for_config(config, None),
        });
        main.enter_serving_for_test();
        main.requests.warmed = true;
        (
            main,
            Connection::new(daemon_requests).unwrap(),
            Connection::new(daemon_process).unwrap(),
        )
    }

    // Installing a program also announces serving state to the front. Those notifications
    // are independent of the operation reply and can arrive before it.
    fn operation(connection: &mut Connection) -> wire::Operated {
        loop {
            let frame: wire::FromEngine = connection.recv(LONG).unwrap().expect("reply frame");
            match frame.kind {
                Some(from_engine::Kind::State(_)) => continue,
                Some(from_engine::Kind::Operated(reply)) => return reply,
                other => panic!("unexpected reply kind: {other:?}"),
            }
        }
    }

    fn minimal_program_ready(
        main: &EpochLoop,
        target: (proto::config::Package, Option<proto::config::Package>),
    ) -> Box<reports::ProgramReady> {
        let text = format!(
            r#"(module
            (@custom "hlse_abi" "{}")
            (memory (export "memory") 1)
            (func (export "hlse_alloc") (param i32) (result i32) i32.const 0)
            (func (export "hlse_free") (param i32 i32))
            (func (export "hlse_invoke") (param i32 i32 i32 i32 i32) (result i64) i64.const 0)
            (func (export "main") (param i32 i32) (result i32) i32.const 0))"#,
            hlse::abi::IDENTITY,
        );
        let module = registry::Module::new(&wat::parse_str(&text).unwrap()).unwrap();
        let built = (
            crate::modules::Built::of(&module),
            None::<crate::modules::Built>,
        );
        let egress: Arc<dyn registry::Egress> =
            Arc::clone(&main.links.egress_relay) as Arc<dyn registry::Egress>;
        let instances = reports::Instances::prepare(
            (&[], 1),
            (&target.0, target.1.as_ref()),
            (&module, None),
            (&main.telemetry.store, &egress, None),
        )
        .expect("prepare empty wasm instances");
        Box::new(reports::ProgramReady {
            target,
            schedule: (module, None),
            built,
            instances,
        })
    }

    #[test]
    fn a_queued_program_refuses_competing_updates_and_releases_after_success_or_failure() {
        let (mut main, mut daemon_requests, mut daemon_process) = test_epoch_loop();
        let done = main.jobs.completions();

        // Hold `Lane::Serial` behind a deterministic gate so `install_program` remains queued.
        let (entered_tx, entered_rx) = crossbeam_channel::bounded(1);
        let (release_tx, release_rx) = crossbeam_channel::bounded(1);
        main.dispatch(SilentJob::serial(move |_| {
            let _ = entered_tx.send(());
            let _ = release_rx.recv();
        }));
        entered_rx
            .recv_timeout(LONG)
            .expect("serial gate job started");

        let target = (
            proto::config::Package {
                directory: "/nonexistent/program-builtins".to_owned(),
                digest: "digest-program".to_owned(),
                kernels: BTreeMap::new(),
            },
            None,
        );
        main.generations.kept_program = Some(minimal_program_ready(&main, target.clone()));
        main.apply_program(
            0,
            wire::ApplyProgram {
                id: 41,
                builtins: target.0.directory.clone(),
                builtins_digest: target.0.digest.clone(),
                ..Default::default()
            },
        );

        // Both competing commands must receive a refusal before the first swap runs.
        main.command(Command {
            kind: Some(command::Kind::Prepare(proto::process::Prepare {
                generation: 2,
                update: 10,
                ..Default::default()
            })),
        });
        let frame: Upstream = daemon_process
            .recv(LONG)
            .expect("read PrepareFailed")
            .expect("report frame");
        assert!(
            matches!(
                frame.kind,
                Some(upstream::Kind::Report(proto::process::Report {
                    kind: Some(report::Kind::PrepareFailed(_)),
                    ..
                }))
            ),
            "expected PrepareFailed while Update::Program queued, got {:?}",
            frame.kind
        );

        main.apply_program(
            0,
            wire::ApplyProgram {
                id: 42,
                builtins: target.0.directory.clone(),
                builtins_digest: target.0.digest.clone(),
                ..Default::default()
            },
        );
        let second = operation(&mut daemon_requests);
        assert_eq!(second.id, 42);
        assert!(!second.error.is_empty());

        release_tx.send(()).unwrap();
        while main.control.update() != Update::Steady {
            let finish = done
                .recv_timeout(LONG)
                .expect("program_installed completion");
            platform::background::run(platform::Admission::Immediate, |bg| {
                finish.apply(&mut main, bg)
            });
        }

        let first = operation(&mut daemon_requests);
        assert_eq!(first.id, 41);
        assert!(first.error.is_empty(), "{}", first.error);

        main.apply_program(
            0,
            wire::ApplyProgram {
                id: 43,
                builtins: "/nonexistent/missing-builtins".to_owned(),
                builtins_digest: "digest-missing".to_owned(),
                ..Default::default()
            },
        );
        while main.control.update() != Update::Steady {
            let finish = done
                .recv_timeout(LONG)
                .expect("failed apply_program completion");
            platform::background::run(platform::Admission::Immediate, |bg| {
                finish.apply(&mut main, bg)
            });
        }
        let missing = operation(&mut daemon_requests);
        assert_eq!(missing.id, 43);
        assert!(!missing.error.is_empty());
        assert_ne!(missing.error, second.error);
    }

    /// Regression for rollback `Promote` vs stale drain `Output::Shrunk` /
    /// `Output::VacantStepChunks` (`commit.rs:1250` `a page table entry names a page past the
    /// arena's held extent`):
    /// 1. `dispatch_open_admission` on `Lane::Serial` MUST wait on `scheduler_barriers()` so any
    ///    pre-Promote `Lane::Scheduler` release completes before `epoch::promote` opens admission.
    /// 2. Stale `Output::Shrunk` and `Output::VacantStepChunks` arriving once `Promote` begins
    ///    (`is_promoting()`) or while `Serving` MUST be ignored rather than unmapping segments
    ///    from the promoted epoch.
    #[test]
    fn promote_drains_queued_scheduler_releases_and_ignores_stale_drain_shrinks() {
        let (mut main, _daemon_requests, _daemon_process) = test_epoch_loop();
        let done = main.jobs.completions();

        // Enter `Lifecycle::Draining` directly via `EpochControl` (without schedulers, a full
        // `Command::Drain` would complete immediately to `Parked`).
        let drain_outputs = main.step_control(hlse_core::epoch::EpochInput::Drain { epoch: 122 });
        assert!(matches!(
            drain_outputs.as_slice(),
            [hlse_core::epoch::EpochOutput::StartDrain { .. }]
        ));
        assert_eq!(
            main.control.lifecycle(),
            hlse_core::epoch::Lifecycle::Draining
        );
        assert!(!main.control.is_promoting());

        // Hold `Lane::Scheduler(0)` behind a deterministic gate simulating an in-flight
        // pre-Promote `epoch::release`.
        let (entered_tx, entered_rx) = crossbeam_channel::bounded(1);
        let (release_tx, release_rx) = crossbeam_channel::bounded(1);
        main.dispatch(SilentJob::on(Lane::Scheduler(0), move |_| {
            let _ = entered_tx.send(());
            let _ = release_rx.recv();
        }));
        entered_rx
            .recv_timeout(LONG)
            .expect("pre-promote scheduler-lane release started");

        // Rollback `Promote` arrives while `Lane::Scheduler(0)` is still executing the pre-Promote
        // release.
        main.command(Command {
            kind: Some(command::Kind::Promote(proto::process::Promote {
                recompute: true,
                grow: false,
            })),
        });
        assert!(main.control.is_promoting());

        // `dispatch_open_admission` on `Lane::Serial` must remain blocked on
        // `scheduler_barriers()` until the pre-Promote `Lane::Scheduler(0)` release completes.
        assert!(
            done.recv_timeout(std::time::Duration::from_millis(50))
                .is_err(),
            "Promote must wait for pre-Promote Lane::Scheduler releases before opening admission"
        );

        // Connect a live StorageServer head (with no open session) so any dispatched
        // `epoch::release(region=99)` would immediately fault with `FaultKind::Release`.
        let server = testkit::serving::StorageServer::start();
        let head = crate::storage::client::StorageClient::connect_head(
            &server.socket,
            testkit::serving::DEPLOYMENT,
            1,
            1,
            server.claim(1),
            crate::storage::client::StorageContext::default(),
        )
        .expect("connect test head");
        main.engine.as_mut().unwrap().execution.head = Some(head);

        // Stale drain `Output::Shrunk` and `Output::VacantStepChunks` arriving while
        // `is_promoting()` is true must be ignored (zero `epoch::release` dispatched).
        main.shrunk(0, 99, 0);
        main.release_vacant_chunks(0, storage::runtime::GroupId(0), vec![0]);

        // Unblock the pre-Promote `Lane::Scheduler(0)` release: `Promote` must now complete and
        // transition to `Lifecycle::Serving`.
        release_tx.send(()).unwrap();
        let opened = done
            .recv_timeout(LONG)
            .expect("Promote completes after scheduler barrier clears");
        platform::background::run(platform::Admission::Immediate, |bg| {
            opened.apply(&mut main, bg)
        });
        assert_eq!(
            main.control.lifecycle(),
            hlse_core::epoch::Lifecycle::Serving
        );
        assert!(!main.control.is_promoting());

        // Stale drain `Output::Shrunk` and `Output::VacantStepChunks` arriving while `Serving`
        // must also be ignored.
        main.shrunk(0, 99, 0);
        main.release_vacant_chunks(0, storage::runtime::GroupId(0), vec![0]);
        for barrier in main.jobs.scheduler_barriers() {
            barrier
                .recv_timeout(LONG)
                .expect("scheduler lane barrier drains");
        }
        assert!(
            done.try_recv().is_err(),
            "stale shrunk/vacant-chunk outputs must not dispatch release jobs"
        );
        assert_eq!(
            main.control.lifecycle(),
            hlse_core::epoch::Lifecycle::Serving
        );

        // Positive control: during an active drain (`Lifecycle::Draining && !is_promoting()`),
        // `shrunk` DOES dispatch `epoch::release` onto `Lane::Scheduler(0)` (which fails on the
        // unopened test session and transitions `EpochControl` to `Failed`).
        let _ = main.step_control(hlse_core::epoch::EpochInput::Drain { epoch: 123 });
        assert_eq!(
            main.control.lifecycle(),
            hlse_core::epoch::Lifecycle::Draining
        );
        main.shrunk(0, 99, 0);
        let release_done = done
            .recv_timeout(LONG)
            .expect("active drain shrunk dispatches epoch::release");
        platform::background::run(platform::Admission::Immediate, |bg| {
            release_done.apply(&mut main, bg)
        });
        assert_eq!(
            main.control.lifecycle(),
            hlse_core::epoch::Lifecycle::Failed
        );
    }

    /// Regression for `#1259 (A)`: while an epoch is `Starting`, `Parked`, or `is_promoting()`,
    /// `EpochLoop::expand_arena` must NOT dispatch asynchronous `Lane::Scheduler` `ExpandArena`
    /// jobs (which previously blocked on `ready_promotion` for 6s and then queued 4×16-segment
    /// growths ahead of `Promote`'s `scheduler_barriers()`, turning promotion into a 2.5s stall).
    /// Instead it must cancel the flight immediately with `donor_pinned: false` and leave
    /// `scheduler_barriers()` completely clear.
    #[test]
    fn expand_arena_while_starting_or_parked_cancels_without_blocking_promote() {
        let (mut main, _daemon_requests, _daemon_process) = test_epoch_loop();
        // Reset from `test_epoch_loop()`'s `Serving` helper state back to the initial `Starting`
        // lifecycle so we exercise `Starting`, `Parked`, and `is_promoting()` transitions.
        main.control = hlse_core::epoch::EpochControl::new();
        let done = main.jobs.completions();

        let (inbox_tx, inbox_rx) = crossbeam_channel::unbounded();
        let (_out_tx, out_rx) = crossbeam_channel::unbounded();
        let thread = std::thread::spawn(|| {});
        main.engine.as_mut().unwrap().schedulers.threads.push(
            crate::process::topology::start::SchedulerThread {
                inbox: inbox_tx,
                outputs: out_rx,
                thread,
            },
        );

        // Connect a live StorageServer head (with no open session) so any dispatched
        // `epoch::expand_arena` job would immediately execute and emit a completion on `done`.
        let server = testkit::serving::StorageServer::start();
        let head = crate::storage::client::StorageClient::connect_head(
            &server.socket,
            testkit::serving::DEPLOYMENT,
            1,
            1,
            server.claim(1),
            crate::storage::client::StorageContext::default(),
        )
        .expect("connect test head");
        main.engine.as_mut().unwrap().execution.head = Some(head);

        // 1. In `Lifecycle::Starting`, `expand_arena` cancels immediately with `donor_pinned=false`.
        assert_eq!(
            main.control.lifecycle(),
            hlse_core::epoch::Lifecycle::Starting
        );
        let fid_start = crate::scheduler::ExpandFlightId::Policy(1);
        main.expand_arena(0, 15, 16, 16, fid_start);
        assert!(matches!(
            inbox_rx.try_recv(),
            Ok(crate::scheduler::Message::CancelExpand {
                target: 15,
                flight_id,
                free_units: None,
                donor_pinned: false,
            }) if flight_id == fid_start
        ));
        assert!(
            done.try_recv().is_err(),
            "Starting expand_arena must not dispatch a Lane::Scheduler job"
        );

        // 2. In `Lifecycle::Parked`, `expand_arena` also cancels immediately without queueing work.
        let _ = main.step_control(hlse_core::epoch::EpochInput::Park);
        assert_eq!(
            main.control.lifecycle(),
            hlse_core::epoch::Lifecycle::Parked
        );
        let fid_parked = crate::scheduler::ExpandFlightId::Policy(2);
        main.expand_arena(0, 15, 16, 16, fid_parked);
        assert!(matches!(
            inbox_rx.try_recv(),
            Ok(crate::scheduler::Message::CancelExpand {
                target: 15,
                flight_id,
                free_units: None,
                donor_pinned: false,
            }) if flight_id == fid_parked
        ));
        for barrier in main.jobs.scheduler_barriers() {
            barrier
                .recv_timeout(LONG)
                .expect("scheduler barriers must stay immediately clear for Promote");
        }
        assert!(
            done.try_recv().is_err(),
            "Parked expand_arena must not dispatch a Lane::Scheduler job"
        );
    }

    /// Regression for `#1282` (`L80934` `epoch_ctrl.rs:1233`): when `epoch::expand_arena` returns
    /// a non-partial-unmap error, `finish_expand_arena` must emit `Message::CancelExpand` to clear
    /// `DualExpandPolicy::in_flight` (preventing permanent expansion deadlock on the pair), while
    /// a partial-unmap divergence fails the epoch without cancelling.
    #[test]
    fn expand_arena_error_sends_cancel_expand_to_unblock_policy() {
        let (mut main, _daemon_requests, _daemon_process) = test_epoch_loop();
        let (inbox_tx, inbox_rx) = crossbeam_channel::unbounded();
        let (_out_tx, out_rx) = crossbeam_channel::unbounded();
        let thread = std::thread::spawn(|| {});
        main.engine.as_mut().unwrap().schedulers.threads.push(
            crate::process::topology::start::SchedulerThread {
                inbox: inbox_tx,
                outputs: out_rx,
                thread,
            },
        );

        let fid = crate::scheduler::ExpandFlightId::Policy(2311);
        main.finish_expand_arena(
            0,
            4,
            3,
            1,
            fid,
            Err(anyhow::anyhow!("simulated non-fatal expand error")),
        );
        assert_eq!(
            main.control.lifecycle(),
            hlse_core::epoch::Lifecycle::Serving,
            "non-partial-unmap expand error must keep the epoch serving"
        );
        assert!(matches!(
            inbox_rx.try_recv(),
            Ok(crate::scheduler::Message::CancelExpand {
                target: 4,
                flight_id,
                free_units: None,
                donor_pinned: false,
            }) if flight_id == fid
        ));

        // Partial unmap divergence must fail the epoch and NOT emit CancelExpand.
        let fid_fatal = crate::scheduler::ExpandFlightId::Policy(2312);
        main.finish_expand_arena(
            0,
            4,
            3,
            1,
            fid_fatal,
            Err(anyhow::Error::from(crate::error::rollback_error(
                true,
                "simulated partial unmap divergence".to_owned(),
            ))),
        );
        assert_eq!(
            main.control.lifecycle(),
            hlse_core::epoch::Lifecycle::Failed,
            "partial unmap divergence must fail the epoch"
        );
        assert!(
            inbox_rx.try_recv().is_err(),
            "partial unmap divergence must not resume expansion via CancelExpand"
        );
    }
}

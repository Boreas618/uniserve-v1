//! Background [`Job`] implementations for generation preparation, switch, commit, rollback,
//! epoch drain/promotion/growth, and expert room reclamation.

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use anyhow::{Context as _, Result, bail};
use crossbeam_channel::{Receiver, Sender};
use service::lock;

use super::verify::{Verification, Verifier, effective_generation_numerics, verify};
use super::{Prepared, Shaped, epoch, generation, operations};
use crate::batch::Numerics;
use crate::executor::messages::RankOperation;
use crate::process::control::MainProcess;
use crate::process::control::jobs::{ControlHandle, Job, Lane, SilentJob};
use crate::process::control::lifecycle::{self, Lifecycle, Update};
use crate::process::control::reports;
use crate::process::ingress::{HandlerPool, chat, router};
use crate::process::sanitizer;
use crate::process::topology::{binding, ranks, shapes};

/// Builds candidate runner options and scheduling bounds for a generation's `stated` graph options
/// when they differ from `serving`. Runs on the preparation worker thread because
/// [`shapes::runner_options`] queries `Runner::buckets` and may compile the deployment's wasm
/// module, which must never block the engine's control loop.
fn shape_generation(
    config: &proto::config::EngineConfig,
    engine_bounds: &shapes::Bounds,
    serving: &proto::config::GraphOptions,
    stated: proto::config::GraphOptions,
) -> Result<(Option<generation::Options>, Shaped)> {
    // Only the buckets, the candidates, the drafts and the acceptance rule the model opens with
    // shape the runners: options that differ in their modules alone keep every runner's shape and
    // graphs, and capture again only the buckets whose launches the generation's model changes.
    let reshapes = stated.reshapes(serving);
    let runners = shapes::runner_options(config, &stated)
        .map_err(|error| anyhow::anyhow!("the generation's graph options: {error:#}"))?;
    let bounds = engine_bounds.under(config, &runners, stated.max_logprobs);
    Ok((
        Some(generation::Options {
            stated: stated.clone(),
            runners,
            reshapes,
            recapture: false,
            serving: serving.clone(),
        }),
        Shaped {
            options: stated,
            bounds,
            reshapes,
        },
    ))
}

/// Has `shaped`, a generation's graph options and bounds, name the checkpoint its schedulers ask
/// what each request computes next ([`crate::scheduler::GraphLimits::model`]) when its options
/// state another drafter than `serving`'s: the checkpoint of a deployment of `config` with the
/// generation's drafter composed, the one its ranks' model reads. A generation of the serving
/// drafter keeps the serving checkpoint, and an engine whose schedulers ask no model asks none.
///
/// # Errors
///
/// The generation's checkpoint does not open or its drafter does not compose.
fn asked_model(
    shaped: &mut Shaped,
    serving: &proto::config::GraphOptions,
    config: &proto::config::EngineConfig,
) -> Result<()> {
    if shaped.options.drafter == serving.drafter || shaped.bounds.scheduling.model.is_none() {
        return Ok(());
    }

    let mut drafting = config.clone();
    drafting.speculative.model_dir = shaped.options.drafter.as_ref().map(PathBuf::from);
    let checkpoint = ranks::read_checkpoint(&drafting)
        .context("opening the checkpoint the generation's schedulers ask")?;
    let mut limits = (*shaped.bounds.scheduling).clone();
    limits.model = Some(crate::scheduler::ModelCheckpoint(Arc::new(checkpoint)));
    shaped.bounds.scheduling = Arc::new(limits);
    Ok(())
}

/// Runs cross-epoch sanitizer verification against the predecessor's published Gen 0 `GoldenRef`
/// on the serialized operations thread before parking or opening admission.
pub(super) struct SanitizeSuccessionJob {
    pub(super) sanitizer: Arc<sanitizer::Sanitizer>,
    pub(super) predecessor: u64,
    pub(super) compile_timeout: Duration,
}

impl Job for SanitizeSuccessionJob {
    type Output = Result<Option<sanitizer::Succession>>;

    fn lane(&self) -> Lane {
        Lane::Serial
    }

    fn run(self) -> Self::Output {
        self.sanitizer
            .succeed(self.predecessor, self.compile_timeout)
            .map(Some)
    }

    fn finish(sanitized: Self::Output, proc: &mut MainProcess) {
        proc.sanitized(sanitized);
    }
}

/// Suspends graph pool storage for a parked standby on the serialized operations thread.
pub(super) struct SuspendGraphsJob {
    pub(super) binding: Arc<binding::WeightBinding>,
}

impl Job for SuspendGraphsJob {
    type Output = std::result::Result<(), crate::worker::Error>;

    fn lane(&self) -> Lane {
        Lane::Serial
    }

    fn run(self) -> Self::Output {
        self.binding.suspend_graphs()
    }

    fn finish(suspended: Self::Output, proc: &mut MainProcess) {
        match suspended {
            Ok(()) => proc.park(),
            Err(error) => {
                let reason = format!("suspending the graph storage: {error}");
                proc.fail(
                    reason.clone(),
                    lifecycle::fault(proto::process::FaultKind::Start, reason, None),
                );
            }
        }
    }
}

/// Readies an epoch update's target for promotion before it parks.
pub(super) struct ReadyPromotionJob {
    pub(super) schedulers: Vec<Sender<crate::scheduler::Message>>,
    pub(super) head: crate::storage::client::StorageClient,
    pub(super) binding: Arc<binding::WeightBinding>,
    pub(super) epoch: u64,
    pub(super) shares_regions: Option<bool>,
    pub(super) switch_host: Arc<std::sync::Mutex<operations::reclaim::SwitchHostState>>,
    pub(super) config: proto::config::EngineConfig,
}

impl Job for ReadyPromotionJob {
    type Output = Result<epoch::Opening>;

    fn lane(&self) -> Lane {
        Lane::Serial
    }

    fn run(self) -> Self::Output {
        if self.shares_regions == Some(true)
            && let Err(error) = operations::reclaim::adopt_existing_switch_host(
                &self.schedulers,
                &self.head,
                &self.binding,
                &self.switch_host,
                &self.config,
            )
        {
            tracing::warn!(
                epoch = self.epoch,
                error = %format!("{error:#}"),
                "adopting predecessor temporary switch host regions before parking failed"
            );
        }
        epoch::ready_promotion(&self.schedulers, &self.head, &self.binding, self.epoch)
    }

    fn finish(readied: Self::Output, proc: &mut MainProcess) {
        proc.readied(readied);
    }
}

/// Opens admission on the serialized operations thread by resizing regions and resuming
/// schedulers.
pub(super) struct OpenAdmissionJob {
    pub(super) schedulers: Vec<Sender<crate::scheduler::Message>>,
    pub(super) head: Option<crate::storage::client::StorageClient>,
    pub(super) binding: Arc<binding::WeightBinding>,
    pub(super) readied: bool,
    pub(super) promoted: Instant,
}

impl Job for OpenAdmissionJob {
    type Output = Result<epoch::Opening>;

    fn lane(&self) -> Lane {
        Lane::Serial
    }

    fn run(self) -> Self::Output {
        // The operations thread takes the opening after the jobs queued before it.
        let queued_ms = self.promoted.elapsed().as_secs_f64() * 1e3;
        let opened = epoch::promote(
            &self.schedulers,
            self.head.as_ref(),
            &self.binding,
            self.readied,
        );
        if let Ok(opening) = &opened {
            tracing::info!(
                queued_ms,
                readied = self.readied,
                restore_ms = opening.restore_ms,
                reserve_ms = opening.reserve_ms,
                resize_ms = opening.resize_ms,
                growth_ms = opening.growth_ms,
                resized_ms = opening.resized_ms,
                "the promotion's opening, part by part"
            );
        }
        opened
    }

    fn finish(opened: Self::Output, proc: &mut MainProcess) {
        proc.opened(opened);
    }
}

/// Builds, verifies, compiles, and stages a candidate generation beside live serving.
pub(super) struct PrepareJob {
    pub(super) generation: u64,
    pub(super) updating: u64,
    pub(super) stated_graphs: Option<proto::config::GraphOptions>,
    pub(super) builtins: proto::config::Package,
    pub(super) package: Option<proto::config::Package>,
    pub(super) next_drafts: u32,
    pub(super) next_drafter: Option<String>,
    pub(super) serving_options: proto::config::GraphOptions,
    pub(super) serving_numerics: Numerics,
    pub(super) engine_config: proto::config::EngineConfig,
    pub(super) engine_bounds: shapes::Bounds,
    pub(super) workers: Vec<Arc<crate::worker::Worker>>,
    pub(super) sandbox: Verifier,
    pub(super) route: Option<Arc<crate::executor::Route>>,
    pub(super) binding: Arc<binding::WeightBinding>,
    pub(super) peer_modules: Option<Arc<generation::PeerModules>>,
    pub(super) control: ControlHandle,
    pub(super) alone: bool,
    pub(super) bound: Duration,
    pub(super) replay_batches: Vec<proto::replay::ReplayBatch>,
    pub(super) store: Arc<crate::stats::Store>,
    pub(super) egress: Arc<dyn registry::Egress>,
    pub(super) probing: Option<Arc<crate::probes::Probing>>,
    pub(super) markers: Option<Arc<crate::profiling::markers::Markers>>,
}

impl Job for PrepareJob {
    type Output = (u64, u64, Result<(Prepared, Vec<String>)>);

    fn lane(&self) -> Lane {
        Lane::Detached("work")
    }

    fn run(self) -> Self::Output {
        let Self {
            generation,
            updating,
            stated_graphs,
            builtins,
            package,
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
            bound,
            replay_batches,
            store,
            egress,
            probing,
            markers,
        } = self;

        // Loads staged CUDA modules on the operations thread inside a single batch boundary so no
        // NCCL collective is in flight on any rank during `cuLibraryLoadData` /
        // `cuKernelGetFunction`. Routing through the control thread serializes the boundary with
        // `Drain` and refuses to pause if the engine began draining or discarded the update.
        let boundary = move |job: Box<dyn FnOnce() -> Result<()> + Send>| -> Result<()> {
            if alone {
                return service::logging::timed("load", job);
            }
            let (reply, replied) = crossbeam_channel::bounded(1);
            if !control.post(move |proc| proc.load_modules(generation, job, reply)) {
                bail!("the control thread ended before loading modules");
            }
            replied
                .recv()
                .map_err(|_| anyhow::anyhow!("the engine ended before loading modules"))?
        };

        // Build candidate runner options (which may compile the deployment's wasm module) and
        // resolve package probes on the preparation worker thread rather than the control loop
        // so building wasm modules never stalls HTTP intake, streaming output, or `/v1/models`.
        let shaped = match stated_graphs
            .map(|stated| {
                shape_generation(&engine_config, &engine_bounds, &serving_options, stated)
            })
            .transpose()
        {
            Ok(shaped) => shaped,
            Err(error) => {
                if let Some(peer_modules) = peer_modules.as_ref() {
                    peer_modules.finish_early(generation, Err(format!("{error:#}")));
                }
                return (generation, updating, Err(error));
            }
        };
        let mut options = shaped.as_ref().and_then(|(options, _)| options.clone());
        let mut shaped = shaped.map(|(_, shaped)| shaped);
        let device_probes = |builtins, pkg| {
            probing.as_ref().map_or_else(
                || crate::probes::Probing::device_points(builtins, pkg, &store, &egress),
                |probing| probing.device(builtins, pkg),
            )
        };
        let next_probes = device_probes(&builtins, package.as_ref());
        if let Some(markers) = markers.as_ref() {
            markers.place(generation, Arc::clone(&next_probes));
        }
        let mut resolve = || -> Result<Verification> {
            if let Some(options) = options.as_mut() {
                let serving_probes =
                    device_probes(&serving_options.builtins, serving_options.package.as_ref());
                options.recapture = next_probes != serving_probes;
            }
            // The generation is verified in the sanitizer before anything of it reaches the
            // engine.
            verify(
                &sandbox,
                (generation, options.as_ref()),
                replay_batches.clone(),
                bound,
                (&serving_options, &engine_config),
                (probing.as_deref(), &store, &egress),
            )
        };
        let Verification {
            admitted,
            uncompared,
            opens: verified_opens,
        } = match resolve() {
            Ok(verification) => verification,
            Err(error) => {
                if let Some(peer_modules) = peer_modules.as_ref() {
                    peer_modules.finish_early(generation, Err(format!("{error:#}")));
                }
                return (generation, updating, Err(error));
            }
        };

        // The models this process opens for the generation: its binding counts every open of a
        // rank's model, and the preparation is the only one that opens any while it runs.
        let opened_before = binding.opens();
        let prepared = generation::kernels(
            &workers,
            (generation, options.as_ref()),
            &binding,
            peer_modules.as_ref(),
            markers.as_deref(),
            &boundary,
        )
        .and_then(|sources| {
            // A generation that composes another drafter has the schedulers ask the model of its
            // checkpoint, as its ranks' model reads it; opened here, beside serving, so its
            // switch reads no file.
            if let Some(shaped) = shaped.as_mut() {
                asked_model(shaped, &serving_options, &engine_config)?;
            }
            let schedule = generation::schedule(&builtins, package.as_ref())?;
            let slices = crate::modules::slices(&builtins, package.as_ref())
                .context("building the generation's device slices")?;
            let drafter = ranks::drafter_identity(
                next_drafts,
                next_drafter.as_deref().map(std::path::Path::new),
                &engine_config.load.format,
            )?;
            let drafter_unchanged = if (
                serving_options.num_draft_tokens,
                serving_options.drafter.as_deref(),
            ) == (next_drafts, next_drafter.as_deref())
            {
                true
            } else {
                let serving_drafter = ranks::drafter_identity(
                    serving_options.num_draft_tokens,
                    serving_options.drafter.as_deref().map(std::path::Path::new),
                    &engine_config.load.format,
                )?;
                drafter == serving_drafter
            };
            let reshapes = shaped.as_ref().is_some_and(|shaped| shaped.reshapes);
            let candidate_numerics =
                crate::modules::numerics((&builtins, package.as_ref()), &slices, drafter.as_ref());
            let numerics = effective_generation_numerics(
                serving_numerics,
                candidate_numerics,
                admitted,
                &uncompared,
                drafter_unchanged,
                reshapes,
            );
            if numerics == serving_numerics && candidate_numerics != serving_numerics {
                tracing::info!(
                    generation,
                    "sanitizer-admitted kernel generation inherits serving numerics; in-flight \
                     requests and shared prefix cache continue without recomputation"
                );
            }
            generation::ready_first(route.as_ref(), &workers, generation)?;
            let opens = verified_opens + (binding.opens() - opened_before);
            let prepared = Prepared {
                schedule,
                shaped,
                sources,
                numerics,
                opens,
            };
            Ok((prepared, uncompared))
        });
        (generation, updating, prepared)
    }

    fn finish((generation, update, result): Self::Output, proc: &mut MainProcess) {
        proc.prepared(generation, update, result);
    }
}

/// Swaps host schedule, router, handler pool, and processor instances at a step boundary on the
/// serialized operations thread.
pub(super) struct InstallProgramJob {
    pub(super) front: usize,
    pub(super) id: u64,
    pub(super) schedulers: Vec<Sender<crate::scheduler::Message>>,
    pub(super) chat: Arc<chat::ChatEngine>,
    pub(super) router: Arc<std::sync::Mutex<router::Router>>,
    pub(super) handlers: Arc<HandlerPool>,
    pub(super) program: Box<reports::ProgramReady>,
    pub(super) queued: Instant,
}

impl Job for InstallProgramJob {
    type Output = (
        usize,
        u64,
        (proto::config::Package, Option<proto::config::Package>),
        (crate::modules::Built, Option<crate::modules::Built>),
        Result<()>,
    );

    fn lane(&self) -> Lane {
        Lane::Serial
    }

    fn run(self) -> Self::Output {
        service::logging::phase("queued", self.queued);
        let reports::ProgramReady {
            target,
            schedule,
            built,
            instances,
        } = *self.program;
        let reports::Instances {
            schedules,
            router: routed,
            handlers: hosts,
        } = instances;
        let result = generation::swap_schedule(&self.schedulers, schedules);
        if result.is_ok() {
            // The requests that arrive from here on are routed and handled by the program's
            // instances, prepared beside serving.
            service::logging::timed("adopt", || {
                let replaced = service::lock(&self.router).install(routed);
                crate::reaper::reap(replaced);
                self.handlers.install(hosts);
                self.chat.adopt_processor(
                    &crate::package::processor::Modules::of(&target.0, target.1.as_ref()),
                    schedule,
                );
            });
        }
        (self.front, self.id, target, built, result)
    }

    fn finish((front, id, target, built, result): Self::Output, proc: &mut MainProcess) {
        proc.program_installed(front, id, target, built, result);
    }
}

/// Switches all schedulers and workers to a prepared generation on the serialized operations
/// thread.
pub(super) struct SwitchJob {
    pub(super) generation: u64,
    pub(super) schedulers: Vec<Sender<crate::scheduler::Message>>,
    pub(super) route: Option<Arc<crate::executor::Route>>,
    pub(super) workers: Vec<Arc<crate::worker::Worker>>,
    pub(super) served: Arc<crate::batch::Generations>,
    pub(super) failed: generation::Failed,
    pub(super) schedule: (registry::Module, Option<registry::Module>),
    pub(super) limits: Option<(
        Arc<crate::scheduler::GraphLimits>,
        Arc<crate::scheduler::GraphLimits>,
    )>,
    pub(super) kept_numerics: Numerics,
    pub(super) numerics: Numerics,
    pub(super) shaped: Option<Box<Shaped>>,
}

impl Job for SwitchJob {
    type Output = (
        u64,
        Option<Box<Shaped>>,
        Numerics,
        Result<Option<generation::Switching>>,
    );

    fn lane(&self) -> Lane {
        Lane::Serial
    }

    fn run(self) -> Self::Output {
        let switched = generation::switch(
            &self.schedulers,
            self.route.as_ref(),
            &self.workers,
            &self.served,
            (self.generation, self.failed),
            &self.schedule,
            self.limits.as_ref().map(|(next, kept)| (next, kept)),
            (self.kept_numerics, self.numerics),
        );
        (self.generation, self.shaped, self.numerics, switched)
    }

    fn finish((generation, shaped, numerics, result): Self::Output, proc: &mut MainProcess) {
        proc.switched(generation, (shaped.map(|s| *s), numerics), result);
    }
}

/// Commits regions and models on a peer process after a trial switch.
pub(super) struct CommitPeerJob {
    pub(super) binding: Arc<binding::WeightBinding>,
    pub(super) generation: u64,
}

impl Job for CommitPeerJob {
    type Output = (u64, Result<()>);

    fn lane(&self) -> Lane {
        Lane::Serial
    }

    fn run(self) -> Self::Output {
        let committed = self
            .binding
            .commit_regions(self.generation)
            .and_then(|()| self.binding.commit_models(self.generation))
            .map_err(anyhow::Error::from);
        (self.generation, committed)
    }

    fn finish((generation, result): Self::Output, proc: &mut MainProcess) {
        proc.committed(generation, result);
    }
}

/// Outcome of [`CommitJob`]: either the generation committed or a late bucket switch failure
/// forced an immediate rollback on the operations thread.
pub(super) enum CommitOutcome {
    Committed {
        generation: u64,
        result: Result<()>,
    },
    RolledBack {
        kept: u64,
        update: u64,
        reason: String,
        result: Result<()>,
    },
}

/// Finalizes a trial generation commit (or rolls back if remaining bucket switches failed) on the
/// serialized operations thread.
pub(super) struct CommitJob {
    pub(super) generation: u64,
    pub(super) kept: u64,
    pub(super) updating: u64,
    pub(super) schedulers: Vec<Sender<crate::scheduler::Message>>,
    pub(super) route: Option<Arc<crate::executor::Route>>,
    pub(super) workers: Vec<Arc<crate::worker::Worker>>,
    pub(super) binding: Arc<binding::WeightBinding>,
    pub(super) served: Arc<crate::batch::Generations>,
    pub(super) switching: Option<generation::Switching>,
    pub(super) limits: Option<Arc<crate::scheduler::GraphLimits>>,
    pub(super) kept_numerics: Numerics,
    pub(super) renumbered: Option<Numerics>,
}

impl Job for CommitJob {
    type Output = CommitOutcome;

    fn lane(&self) -> Lane {
        Lane::Serial
    }

    fn run(self) -> Self::Output {
        // The trial's buckets after its hottest group switch before the commit; a switch that
        // failed ends the trial in a rollback instead.
        if let Some(Err(error)) = self.switching.map(generation::Switching::finish) {
            let reason = format!(
                "generation {}'s buckets did not switch before its commit: {error:#}",
                self.generation
            );
            let rolled = generation::rollback(
                &self.schedulers,
                self.route.as_deref(),
                (&self.workers, &self.binding),
                &self.served,
                ((self.generation, self.kept), self.kept_numerics),
                self.limits.as_ref(),
            );
            return CommitOutcome::RolledBack {
                update: self.updating,
                kept: self.kept,
                reason,
                result: rolled,
            };
        }
        let committed = generation::commit(
            &self.schedulers,
            self.route.as_deref(),
            (&self.workers, &self.binding),
            self.generation,
            self.renumbered,
        );
        CommitOutcome::Committed {
            generation: self.generation,
            result: committed,
        }
    }

    fn finish(outcome: Self::Output, proc: &mut MainProcess) {
        match outcome {
            CommitOutcome::Committed { generation, result } => proc.committed(generation, result),
            CommitOutcome::RolledBack {
                kept,
                update,
                reason,
                result,
            } => proc.rolled_back(kept, update, reason, result),
        }
    }
}

/// Rolls back an executing trial generation to `kept` on the serialized operations thread.
pub(super) struct RollbackJob {
    pub(super) generation: u64,
    pub(super) kept: u64,
    pub(super) updating: u64,
    pub(super) reason: String,
    pub(super) schedulers: Vec<Sender<crate::scheduler::Message>>,
    pub(super) route: Option<Arc<crate::executor::Route>>,
    pub(super) workers: Vec<Arc<crate::worker::Worker>>,
    pub(super) binding: Arc<binding::WeightBinding>,
    pub(super) served: Arc<crate::batch::Generations>,
    pub(super) limits: Option<Arc<crate::scheduler::GraphLimits>>,
    pub(super) kept_numerics: Numerics,
    pub(super) switching: Option<generation::Switching>,
}

impl Job for RollbackJob {
    type Output = (u64, u64, String, Result<()>);

    fn lane(&self) -> Lane {
        Lane::Serial
    }

    fn run(self) -> Self::Output {
        let rolled = generation::rollback(
            &self.schedulers,
            self.route.as_deref(),
            (&self.workers, &self.binding),
            &self.served,
            ((self.generation, self.kept), self.kept_numerics),
            self.limits.as_ref(),
        );
        if let Some(Err(error)) = self.switching.map(generation::Switching::finish) {
            tracing::info!(
                generation = self.generation,
                %error,
                "the trial's buckets stopped switching"
            );
        }
        (self.kept, self.updating, self.reason, rolled)
    }

    fn finish((kept, update, reason, result): Self::Output, proc: &mut MainProcess) {
        proc.rolled_back(kept, update, reason, result);
    }
}

/// Sends `Drain` to every scheduler on the serialized operations thread so it orders behind any
/// in-flight scheduler pause.
pub(super) struct DrainStartJob {
    pub(super) epoch: u64,
    pub(super) schedulers: Vec<Sender<crate::scheduler::Message>>,
    pub(super) head: Option<crate::storage::client::StorageClient>,
    pub(super) binding: Arc<binding::WeightBinding>,
    pub(super) deadline: Option<Instant>,
    pub(super) shrink: bool,
    pub(super) lend: bool,
}

impl Job for DrainStartJob {
    type Output = (
        u64,
        Result<Vec<Receiver<()>>>,
        Vec<(binding::Released, u64)>,
    );

    fn lane(&self) -> Lane {
        Lane::Serial
    }

    fn run(self) -> Self::Output {
        let replies = epoch::drain(&self.schedulers, self.deadline, self.shrink, self.lend);
        let parked_freed = if self.shrink
            && let Some(head) = self.head.as_ref()
        {
            match epoch::release_parked_dual_segments(head, &self.binding) {
                Ok(freed) => freed,
                Err(error) => {
                    tracing::warn!(
                        error = %format!("{error:#}"),
                        "releasing parked dual-arena segments at drain start failed"
                    );
                    Vec::new()
                }
            }
        } else {
            Vec::new()
        };
        (self.epoch, replies, parked_freed)
    }

    fn finish((epoch, replies, parked_freed): Self::Output, proc: &mut MainProcess) {
        for (devices, bytes) in parked_freed {
            let launch = &proc.launch;
            let hosts = epoch::by_host(&launch.engine_config.parallel, &launch.host, devices);
            for (host, devices) in hosts {
                let shrunk = proto::process::Shrunk {
                    devices,
                    bytes,
                    host,
                };
                proc.report(lifecycle::report(proto::process::report::Kind::Shrunk(
                    shrunk,
                )));
            }
        }
        proc.draining(epoch, replies);
    }
}

/// Awaits every scheduler's drain completion beside the control thread, then fences behind
/// queued `Shrunk` releases via [`DrainFinishJob`].
pub(super) struct DrainWaitJob {
    pub(super) epoch: u64,
    pub(super) replies: Vec<Receiver<()>>,
}

impl Job for DrainWaitJob {
    type Output = u64;

    fn lane(&self) -> Lane {
        Lane::Detached("work")
    }

    fn run(self) -> Self::Output {
        // A scheduler that stopped drops its reply; its `Failed` output says why.
        for reply in self.replies {
            let _ = reply.recv();
        }
        self.epoch
    }

    fn finish(epoch: Self::Output, proc: &mut MainProcess) {
        proc.outputs_sent();
        proc.dispatch(DrainFinishJob { epoch });
    }
}

/// Fence job queued on the serialized operations thread behind any `Shrunk` release jobs emitted
/// before a drain finished.
pub(super) struct DrainFinishJob {
    pub(super) epoch: u64,
}

impl Job for DrainFinishJob {
    type Output = u64;

    fn lane(&self) -> Lane {
        Lane::Serial
    }

    fn run(self) -> Self::Output {
        self.epoch
    }

    fn finish(epoch: Self::Output, proc: &mut MainProcess) {
        proc.drained(epoch);
    }
}

/// Checks whether the co-resident predecessor epoch's device storage has retired; once gone,
/// clears `relist`, refreshes every scheduler's catalogue (`Message::Relist`), re-settles this
/// epoch's exact solo `Item::Process` reservation across local and peer ranks (releasing any
/// co-resident same-PID over-charge before KV growth), refreshes the unaccounted-memory baseline,
/// and releases deferred background cold bucket captures.
pub(in crate::process) fn settle_retired_predecessor(
    schedulers: &[Sender<crate::scheduler::Message>],
    binding: &binding::WeightBinding,
    relist: &std::sync::Mutex<Option<u64>>,
) -> bool {
    let Some(predecessor) = *lock(relist) else {
        return false;
    };
    match binding.holds_storage_of(predecessor) {
        Ok(false) => {
            *lock(relist) = None;
            for scheduler in schedulers {
                let _ = scheduler.send(crate::scheduler::Message::Relist);
            }
            if let Err(error) = binding.settle_process_all() {
                tracing::warn!(
                    predecessor,
                    error = %format!("{error:#}"),
                    "settling exact process storage after predecessor retirement failed"
                );
            }
            binding.refresh_ledger_baseline(&format!(
                "the retirement of predecessor epoch {predecessor}"
            ));
            // Predecessor storage has retired and this epoch now owns the GPUs exclusively;
            // release any deferred background cold bucket captures.
            binding.warm_up_cold();
            true
        }
        Ok(true) => false,
        Err(error) => {
            tracing::warn!(
                predecessor,
                error = %format!("{error:#}"),
                "checking whether the predecessor's storage retired failed; will retry on the \
                 next grow"
            );
            false
        }
    }
}

/// Incremental self-requeueing cache grow job on `Lane::Serial`: runs ONE grow round (at most
/// `round` segments per region, prioritizing live `kv_rw` demand before `kv_ro`) and yields back
/// to the serial operations queue between rounds so `ExpandArena`, `Reclaim`, `ReleaseShrunk`,
/// and `Drain` jobs never stall behind a multi-second grow loop.
pub(super) struct GrowRoundJob {
    pub(super) schedulers: Vec<Sender<crate::scheduler::Message>>,
    pub(super) head: crate::storage::client::StorageClient,
    pub(super) binding: Arc<binding::WeightBinding>,
    pub(super) relist: Arc<std::sync::Mutex<Option<u64>>>,
    pub(super) switch_host: Arc<std::sync::Mutex<operations::reclaim::SwitchHostState>>,
    pub(super) grow_retrigger: Arc<AtomicBool>,
    pub(super) transfers: Option<Arc<std::sync::Mutex<Option<epoch::Transfers>>>>,
    pub(super) round: u32,
    pub(super) first_round: bool,
    pub(super) blocked_grants: std::collections::BTreeSet<usize>,
}

pub(super) enum GrowRoundOutcome {
    Continue(Box<GrowRoundJob>),
    Done,
}

impl Job for GrowRoundJob {
    type Output = GrowRoundOutcome;

    fn lane(&self) -> Lane {
        Lane::Serial
    }

    fn run(mut self) -> Self::Output {
        if self.first_round {
            settle_retired_predecessor(&self.schedulers, &self.binding, &self.relist);
            if let Some(ref transfers) = self.transfers {
                let held = *lock(transfers);
                if let Some(held) = held {
                    match epoch::end_transfers(&self.head, &self.binding, held) {
                        Ok(true) => *lock(transfers) = None,
                        Ok(false) => {}
                        Err(error) => tracing::warn!(
                            error = %format!("{error:#}"),
                            "the target keeps its transfer session, and the next grow closes it"
                        ),
                    }
                }
            }
            if let Err(error) =
                epoch::state_growth(&self.schedulers, &self.head, &self.binding, true)
            {
                tracing::warn!(error = %format!("{error:#}"), "stating cache growth failed");
                return GrowRoundOutcome::Done;
            }
            self.first_round = false;
        }

        if lock(&self.switch_host).has_active_reclaim() {
            let _ = epoch::state_growth(&self.schedulers, &self.head, &self.binding, false);
            return GrowRoundOutcome::Done;
        }

        let result = epoch::grow_round(
            &self.schedulers,
            &self.head,
            &self.binding,
            self.round,
            &mut self.blocked_grants,
        );

        match result {
            Ok((0, _)) => {
                // Close two post-switch seams before clearing `Message::Growing`:
                // 1. Another `Grow` arrived while this round was running (`grow_retrigger`);
                // 2. The co-resident predecessor retired during this round, releasing GPU quota
                //    after `grow_round` already returned `created == 0`.
                // In either case, continue immediately from round 1 while keeping `self.growth`
                // continuously asserted so `kv_ro` never flickers into steady-state eviction.
                let retriggered = self.grow_retrigger.swap(false, Ordering::AcqRel);
                let predecessor_retired =
                    settle_retired_predecessor(&self.schedulers, &self.binding, &self.relist);
                if retriggered || predecessor_retired {
                    self.round = 1;
                    self.first_round = true;
                    return GrowRoundOutcome::Continue(Box::new(self));
                }
                if let Err(error) =
                    epoch::state_growth(&self.schedulers, &self.head, &self.binding, false)
                {
                    tracing::warn!(error = %format!("{error:#}"), "clearing cache growth failed");
                }
                // Only detach temporary switch host regions once any predecessor's storage has
                // retired (`self.relist` cleared) and `kv_ro` has regrown into the freed room so
                // adopted host prefixes are reloaded onto GPU instead of dropped early.
                if lock(&self.relist).is_none()
                    && lock(&self.switch_host).ready_to_detach()
                    && let Err(error) = operations::reclaim::detach_switch_host(
                        &self.schedulers,
                        &self.head,
                        &self.binding,
                        &self.switch_host,
                        false,
                    )
                {
                    tracing::warn!(
                        error = %format!("{error:#}"),
                        "detaching temporary switch host regions after grow failed"
                    );
                }
                GrowRoundOutcome::Done
            }
            Ok((_, _)) => {
                self.round = self.round.saturating_mul(2).min(epoch::MAX_GROW_ROUND);
                GrowRoundOutcome::Continue(Box::new(self))
            }
            Err(error) => {
                tracing::warn!(error = %format!("{error:#}"), "growing the cache failed");
                let _ = epoch::state_growth(&self.schedulers, &self.head, &self.binding, false);
                GrowRoundOutcome::Done
            }
        }
    }

    fn finish(outcome: Self::Output, proc: &mut MainProcess) {
        match outcome {
            GrowRoundOutcome::Continue(next) => {
                let update_steady = matches!(proc.generations.update, Update::Steady);
                if proc.lifecycle == Lifecycle::Serving
                    && update_steady
                    && !lock(&proc.storage.switch_host).has_active_reclaim()
                {
                    proc.dispatch(*next);
                    return;
                }
                let schedulers = next.schedulers;
                let head = next.head;
                let binding = next.binding;
                proc.dispatch(SilentJob::serial(move || {
                    let _ = epoch::state_growth(&schedulers, &head, &binding, false);
                }));
                proc.storage.grow_in_flight = false;
                proc.storage.grow_retrigger.store(false, Ordering::Release);
                if proc.lifecycle == Lifecycle::Serving && !update_steady {
                    proc.storage.grow = true;
                }
            }
            GrowRoundOutcome::Done => {
                proc.storage.grow_in_flight = false;
                if proc.storage.grow_retrigger.swap(false, Ordering::AcqRel) {
                    proc.grow();
                }
            }
        }
    }
}

/// Releases shrunk KV region segments on the serialized operations thread and reports freed
/// device memory per host.
pub(super) struct ReleaseShrunkJob {
    pub(super) schedulers: Vec<Sender<crate::scheduler::Message>>,
    pub(super) head: crate::storage::client::StorageClient,
    pub(super) binding: Arc<binding::WeightBinding>,
    pub(super) region: u8,
    pub(super) units: u32,
}

impl Job for ReleaseShrunkJob {
    type Output = (u8, u32, Result<(binding::Released, u64)>);

    fn lane(&self) -> Lane {
        Lane::Serial
    }

    fn run(self) -> Self::Output {
        let released = epoch::release(
            &self.schedulers,
            &self.head,
            &self.binding,
            self.region,
            self.units,
        );
        (self.region, self.units, released)
    }

    fn finish((region, units, released): Self::Output, proc: &mut MainProcess) {
        match released {
            // One report per host whose quotas the release freed memory in: the daemon has the
            // target engines with ranks there grow into it.
            Ok((devices, bytes)) => {
                let launch = &proc.launch;
                let hosts = epoch::by_host(&launch.engine_config.parallel, &launch.host, devices);
                for (host, devices) in hosts {
                    let shrunk = proto::process::Shrunk {
                        devices,
                        bytes,
                        host,
                    };
                    proc.report(lifecycle::report(proto::process::report::Kind::Shrunk(
                        shrunk,
                    )));
                }
            }
            Err(error) => {
                let reason = format!("releasing region {region} past unit {units}: {error:#}");
                proc.fail(
                    reason.clone(),
                    lifecycle::fault(proto::process::FaultKind::Release, reason, None),
                );
            }
        }
    }
}

/// Shrinks KV tail segments on the serialized operations thread to make room before
/// `StartExperts`, then starts experts on all ranks or reports the shrink failure.
pub(super) struct ExpertsRoomJob {
    pub(super) front: usize,
    pub(super) id: u64,
    pub(super) schedulers: Vec<Sender<crate::scheduler::Message>>,
    pub(super) head: crate::storage::client::StorageClient,
    pub(super) binding: Arc<binding::WeightBinding>,
    pub(super) devices: BTreeMap<[u8; 16], u64>,
    pub(super) wait: Duration,
}

impl Job for ExpertsRoomJob {
    type Output = (usize, u64, Result<()>);

    fn lane(&self) -> Lane {
        Lane::Serial
    }

    fn run(self) -> Self::Output {
        let result = operations::shrink_for_limits(
            &self.schedulers,
            &self.head,
            &self.binding,
            &self.devices,
            false,
            self.wait,
        );
        (self.front, self.id, result)
    }

    fn finish((front, id, result): Self::Output, proc: &mut MainProcess) {
        match result {
            Ok(()) => proc.on_ranks(front, id, Ok(RankOperation::StartExperts)),
            Err(error) => proc.operated(front, id, Err(error)),
        }
    }
}

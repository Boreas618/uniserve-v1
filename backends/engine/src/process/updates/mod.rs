//! Generation, program, epoch, and memory-reclaim update orchestration, controllers, and
//! candidate verification against the colocated sanitizer.

pub(in crate::process) mod controllers;
pub(in crate::process) mod epoch;
pub(in crate::process) mod generation;
pub(in crate::process) mod operations;

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use anyhow::{Context as _, Result, bail};
use crossbeam_channel::{Receiver, Sender};
use proto::process::command;
use proto::request::wire;
use service::lock;

use crate::batch::Numerics;
use crate::executor::messages::RankOperation;

use super::control::jobs::{ControlHandle, Job, Lane, OperatedJob, SilentJob};
use super::control::lifecycle::{self, Lifecycle, Update};
use super::control::reports::{self, starting};
use super::control::{Input, MainProcess, state_shared_memory};
use super::ingress::{HandlerPool, chat, router};
use super::sanitizer;
use super::topology::start::Engine;
use super::topology::{binding, ranks, shapes};

/// A prepared generation's graph options where they differ from the serving ones, with the
/// bounds they hold the engine to ([`shapes::Bounds`]), and whether they shape the runners
/// otherwise (`generation::Options::reshapes`): only such options switch the schedulers' limits.
pub(in crate::process) struct Shaped {
    options: proto::config::GraphOptions,
    bounds: shapes::Bounds,
    reshapes: bool,
}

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

/// What a preparation made ready: the modules the generation's schedulers serve, its built-in
/// packages' module and its deployment's module (none for the built-in schedule alone), and its
/// graph options where they differ from the serving ones.
pub(in crate::process) struct Prepared {
    schedule: (registry::Module, Option<registry::Module>),
    shaped: Option<Shaped>,
    /// The kernel sources of the generation's packages, for a generation of other graph options.
    sources: Option<Arc<ops::compute::Sources>>,
    /// What the generation's kernels compute with ([`crate::modules::numerics`]).
    numerics: Numerics,
    /// How many times a model was opened to prepare the generation: by the shadow sandbox to
    /// verify it and by this process's ranks to stage it.
    opens: u64,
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

/// The engine's controller runtime in `slot`, opened over `builtins` and the deployment's
/// `package` when it holds none yet (the first `TuneControllers` or `ReadTargetLost`, and the
/// first after a program swap emptied it).
///
/// # Errors
///
/// When a module does not build or the runtime does not open.
fn open_controllers<'slot>(
    slot: &'slot mut Option<controllers::ControllerHost>,
    builtins: &proto::config::Package,
    package: Option<&proto::config::Package>,
    store: &Arc<crate::stats::Store>,
    egress: &Arc<dyn registry::Egress>,
) -> Result<&'slot mut controllers::ControllerHost> {
    if slot.is_none() {
        let built = crate::package::module(builtins)
            .map_err(|error| anyhow::anyhow!("building builtins module: {error}"))?;
        let pkg = package
            .map(crate::package::module)
            .transpose()
            .map_err(|error| anyhow::anyhow!("building deployment module: {error}"))?;
        let host =
            controllers::ControllerHost::open_with(&built, pkg.as_ref(), store, Arc::clone(egress))
                .map_err(anyhow::Error::msg)?;
        *slot = Some(host);
    }
    slot.as_mut()
        .ok_or_else(|| anyhow::anyhow!("controller host unavailable"))
}

impl MainProcess {
    /// Handles an unsolicited Storage Server `Event::Reclaim { gpu, bytes }` on the serial
    /// operations thread without blocking the control thread.
    fn on_reclaim(&mut self, gpu: [u8; 16], bytes: u64) {
        let Some(engine) = self.engine.as_ref() else {
            return;
        };
        let Some(head) = engine.head.clone() else {
            return;
        };
        if !lock(&self.switch_host).enqueue_reclaim(gpu, bytes) {
            return;
        }
        let schedulers = engine.inboxes();
        let binding = Arc::clone(&engine.binding);
        let switch_host = Arc::clone(&self.switch_host);
        let config = self.launch.engine_config.clone();
        self.dispatch(SilentJob::serial(move || {
            if let Err(error) = operations::reclaim::reclaim_queued_gpu(
                &schedulers,
                &head,
                &binding,
                &switch_host,
                &config,
                gpu,
            ) {
                tracing::warn!(
                    gpu = %platform::DeviceUuid(gpu),
                    bytes,
                    %error,
                    "handling Storage Server GPU reclaim failed"
                );
                let _ = operations::reclaim::report_reclaimed(&head, &binding, gpu, true);
            }
        }));
    }

    /// Handles an unsolicited Storage Server `Event::LiftReclaim { gpu }`: cancels any active
    /// scheduler bound immediately on the control thread (`Message::LiftBound`) so a waiting
    /// `reclaim_gpu` unblocks at once, then queues KV regrow and temporary host detach on the
    /// serial operations thread.
    fn on_lift_reclaim(&mut self, gpu: [u8; 16]) {
        let lift_gen = lock(&self.switch_host).clear_pending(gpu);
        let Some(engine) = self.engine.as_ref() else {
            return;
        };
        for scheduler in &engine.schedulers {
            let _ = scheduler
                .inbox
                .send(crate::scheduler::Message::LiftBound(None));
        }
        // While a generation update is in flight (`Prepare`/`Prepared`/`Trial`/`Committing`),
        // old and new generation graphs coexist and `grow_after_update()` will regrow the KV
        // cache and detach temporary host regions once the superseded generation actually drops.
        if self.update != Update::Steady {
            return;
        }
        let Some(head) = engine.head.clone() else {
            return;
        };
        let schedulers = engine.inboxes();
        let binding = Arc::clone(&engine.binding);
        let switch_host = Arc::clone(&self.switch_host);
        self.dispatch(SilentJob::serial(move || {
            if let Err(error) = operations::reclaim::lift_reclaim(
                &schedulers,
                &head,
                &binding,
                &switch_host,
                gpu,
                lift_gen,
            ) {
                tracing::warn!(
                    gpu = %platform::DeviceUuid(gpu),
                    %error,
                    "lifting GPU reclaim failed"
                );
            }
        }));
    }

    /// The start ended: the engine is installed, and parks or opens admission.
    pub(in crate::process) fn started(&mut self, started: Result<Engine>) {
        let mut engine = match started {
            Ok(engine) => engine,
            Err(error) => {
                let reason = format!("{error:#}");
                let fault =
                    lifecycle::fault(proto::process::FaultKind::Start, reason.clone(), None);
                return self.fail(format!("the start failed: {reason}"), fault);
            }
        };
        // Each worker states its device's fault as it finds one, at once for a fault found
        // during the start, and the control thread fails the epoch then.
        for (rank, worker) in engine.workers.iter().enumerate() {
            let inbox = self.inbox.0.clone();
            let faulted: crate::worker::completion::Waker = Arc::new(move || {
                let _ = inbox.send(Input::Faulted(rank));
            });
            worker.on_fault(&faulted);
        }
        *lock(&self.relist_predecessor) = lock(&engine.relist_predecessor).take();
        if let Some(head) = engine.head.as_ref() {
            let control = self.jobs.control();
            match operations::reclaim::ReclaimWatch::start(head, move |signal| {
                let _ = control.post(move |proc| match signal {
                    operations::reclaim::ReclaimSignal::Reclaim { gpu, bytes } => {
                        proc.on_reclaim(gpu, bytes);
                    }
                    operations::reclaim::ReclaimSignal::LiftReclaim { gpu } => {
                        proc.on_lift_reclaim(gpu);
                    }
                });
            }) {
                Ok(watch) => self.reclaim_watch = Some(watch),
                Err(error) => {
                    tracing::warn!(%error, "starting head reclaim watcher failed");
                }
            }
            // Subscribe to unsolicited `Event::Reclaim` / `Event::LiftReclaim` signals relayed
            // from each peer host's local Storage Server over its peer link. Hold a `Weak`
            // reference to `engine.binding` because `WeightBinding` owns `Arc<Remote>` — a strong
            // `Arc` here would form a permanent `WeightBinding <-> Remote` reference cycle and
            // leak every retired multi-host epoch's GPU storage inside a shared `EngineHost`.
            for remote in &engine.remotes {
                let control = self.jobs.control();
                let binding = Arc::downgrade(&engine.binding);
                let remote_rank = remote.rank();
                remote.on_reclaim(move |signal| match signal {
                    crate::executor::messages::PeerReclaim::Reclaim { gpu, bytes } => {
                        if let Some(binding) = binding.upgrade() {
                            binding.record_peer_gpu(remote_rank, gpu);
                        }
                        let _ = control.post(move |proc| proc.on_reclaim(gpu, bytes));
                    }
                    crate::executor::messages::PeerReclaim::LiftReclaim { gpu } => {
                        if let Some(binding) = binding.upgrade() {
                            binding.record_peer_gpu(remote_rank, gpu);
                        }
                        let _ = control.post(move |proc| proc.on_lift_reclaim(gpu));
                    }
                });
            }
        } else if let (Some(peer_hosts), Some(upstream)) =
            (engine.peer_hosts.as_ref(), engine.upstream.as_ref())
        {
            // On a multi-host peer, watch this host's local Storage Server head connection and
            // forward every GPU reclaim/lift signal to the scheduler node over the peer link.
            let notify = upstream.reclaim_notifier();
            match operations::reclaim::ReclaimWatch::start(peer_hosts, move |signal| {
                let peer_signal = match signal {
                    operations::reclaim::ReclaimSignal::Reclaim { gpu, bytes } => {
                        crate::executor::messages::PeerReclaim::Reclaim { gpu, bytes }
                    }
                    operations::reclaim::ReclaimSignal::LiftReclaim { gpu } => {
                        crate::executor::messages::PeerReclaim::LiftReclaim { gpu }
                    }
                };
                notify(peer_signal);
            }) {
                Ok(watch) => self.reclaim_watch = Some(watch),
                Err(error) => {
                    tracing::warn!(%error, "starting peer head reclaim watcher failed");
                }
            }
        }
        let early_sanitized = engine.early_sanitizer.take();
        self.handlers.set_probing(engine.probing.clone());
        self.engine = Some(engine);
        self.sync_cold_capture_idle();
        // The start formed every communicator of the epoch, those the packages open included.
        state_shared_memory();
        // An engine that failed while it started is left as it is when the control thread ends.
        if self.lifecycle != Lifecycle::Starting {
            if let Some((sanitizer, _)) = early_sanitized {
                sanitizer.close();
            }
            return;
        }

        // If `start()` already ran the single-host epoch-update sanitizer overlapped with
        // `plan_load + open_ranks + warm_up` and joined its orderly teardown before `settle_warm`,
        // reuse its handle (`published = true`) and handle its verdict immediately without a
        // second serial sanitizer pass.
        if let Some((sanitizer, succession)) = early_sanitized {
            self.sanitizer = Some(sanitizer);
            return self.sanitized(Ok(Some(succession)));
        }

        // Create the lightweight on-demand sanitizer handle pinned to Gen 0 `self.options`.
        // Unlike the legacy resident shadow sandbox, no child process or GPU context is spawned at
        // startup (zero idle HBM, zero teardown stall). Cold starts open admission immediately;
        // epoch update targets run on-demand cross-epoch verification against their predecessor's
        // published `GoldenRef` reference.
        let suspends = self.launch.parked()
            && self.launch.standby_storage == proto::request::StandbyStorage::Suspended;
        if !suspends {
            self.spawn_sanitizer();
        }
        let predecessor = ranks::beside(&self.launch);
        let compile_timeout = self.launch.engine_config.builder.timeout;
        if let (Some(predecessor), Some(sanitizer)) = (predecessor, self.sanitizer.clone()) {
            return self.dispatch(SanitizeSuccessionJob {
                sanitizer,
                predecessor,
                compile_timeout,
            });
        }
        if let Some(predecessor) = predecessor
            && self
                .engine
                .as_ref()
                .is_some_and(|engine| engine.upstream.is_none())
        {
            self.succession_uncompared = vec![format!(
                "epoch {predecessor}: the engine runs no sanitizer to compare with it in"
            )];
        }
        self.start_ended();
    }

    /// Handles the outcome of an epoch update target's sanitizer comparison against its
    /// predecessor (`sanitizer::Sanitizer::succeed`). A target whose sanitizer fails or refuses
    /// fails its start so the predecessor keeps serving; a target whose predecessor reference does
    /// not apply parks with the reason in `uncompared`. Any subsequent generation update runs
    /// [`sanitizer::Sanitizer::verify`] on demand.
    fn sanitized(&mut self, sanitized: Result<Option<sanitizer::Succession>>) {
        let target = ranks::beside(&self.launch).filter(|_| self.lifecycle == Lifecycle::Starting);
        match (sanitized, target) {
            (Err(error), Some(predecessor)) => {
                let reason = format!(
                    "the epoch update target's sanitizer did not judge it against epoch \
                     {predecessor}: {error:#}"
                );
                return self.fail(
                    reason.clone(),
                    lifecycle::fault(proto::process::FaultKind::Start, reason, None),
                );
            }
            (Err(error), None) => tracing::warn!(
                error = %format!("{error:#}"),
                "the sanitizer did not initialize at the engine's start"
            ),
            (Ok(Some(succession)), Some(predecessor)) => {
                if let Err(reason) = self.succeeded(predecessor, succession) {
                    return self.fail(
                        reason.clone(),
                        lifecycle::fault(proto::process::FaultKind::Start, reason, None),
                    );
                }
            }
            (Ok(_), _) => {}
        }
        if self.lifecycle == Lifecycle::Starting {
            if let Some(sanitizer) = &self.sanitizer
                && let Err(error) = sanitizer.mark_parked()
            {
                let reason = format!("{error:#}");
                return self.fail(
                    reason.clone(),
                    lifecycle::fault(proto::process::FaultKind::Start, reason, None),
                );
            }
            self.start_ended();
        }
    }

    /// States how an epoch update's target compared with its predecessor, the epoch
    /// `predecessor` (the verdict line), and keeps what went uncompared for its `Parked` report.
    ///
    /// # Errors
    ///
    /// The reason of a refused comparison, naming the bounds it failed and the probe step that
    /// differed most: the target fails its start.
    fn succeeded(
        &mut self,
        predecessor: u64,
        succession: sanitizer::Succession,
    ) -> std::result::Result<(), String> {
        let (metrics, verdict, reordered) = match succession {
            sanitizer::Succession::Uncompared(reason) => {
                tracing::warn!(
                    predecessor,
                    reason,
                    "the sanitizer did not compare the epoch update's target with its predecessor"
                );
                self.succession_uncompared = vec![format!("epoch {predecessor}: {reason}")];
                return Ok(());
            }
            sanitizer::Succession::Judged {
                metrics,
                verdict,
                reordered,
            } => (metrics, verdict, reordered),
        };
        let (worst_step, step_difference) = metrics
            .worst_step
            .as_ref()
            .map_or(("", 0.0), |(_, label, difference)| {
                (label.as_str(), *difference)
            });
        tracing::info!(
            predecessor,
            verdict = ?verdict,
            d_max = metrics.d_max,
            d_mean = metrics.d_mean,
            eps_nat_max = metrics.eps_nat_max,
            eps_nat_mean = metrics.eps_nat_mean,
            max_bound = metrics.max_bound,
            mean_bound = metrics.mean_bound,
            poison_tampered_bytes = metrics.poison_tampered_bytes,
            non_finite_rows = metrics.non_finite_rows,
            l_inf = metrics.l_inf,
            l1_mean = metrics.l1_mean,
            rows = metrics.rows,
            flips = metrics.flips,
            draft_mismatches = metrics.draft_mismatches,
            worst_step,
            step_difference,
            reordered = reordered.as_deref().unwrap_or(""),
            "the sanitizer judged the epoch update's target against its predecessor"
        );
        // A refusal across parallel layouts names the order of the reductions beside the bounds
        // it failed, the cause its record states.
        match verdict {
            sanitizer::Verdict::Refused(reason) => Err(format_succession_refusal(
                predecessor,
                &metrics,
                &reason,
                reordered.as_deref(),
            )),
            sanitizer::Verdict::Admitted => Ok(()),
        }
    }

    /// The start ended, the shadow sandbox with it: the engine parks, or opens admission.
    fn start_ended(&mut self) {
        if !self.launch.parked() {
            return self.open_admission();
        }
        // A standby gives its graph pools' storage back while it parks, as its failure domain
        // resolved.
        if self.launch.standby_storage == proto::request::StandbyStorage::Suspended
            && let Some(engine) = self.engine.as_ref()
        {
            return self.dispatch(SuspendGraphsJob {
                binding: Arc::clone(&engine.binding),
            });
        }
        // An epoch update's target is readied before it parks: everything its promotion would
        // do that does not wait for its predecessor's drain, so the promotion only resizes its
        // regions and admits. On the session's head only; a peer's ranks are readied over their
        // links.
        if ranks::beside(&self.launch).is_some()
            && let Some(engine) = self.engine.as_ref()
            && let Some(head) = engine.head.clone()
        {
            return self.dispatch(ReadyPromotionJob {
                schedulers: engine.inboxes(),
                head,
                binding: Arc::clone(&engine.binding),
                epoch: self.launch.epoch,
                shares_regions: engine.shares_regions,
                switch_host: Arc::clone(&self.switch_host),
                config: self.launch.engine_config.clone(),
            });
        }
        self.park();
    }

    /// The target was readied for its promotion ([`epoch::ready_promotion`]): it parks. A failure
    /// to ready it fails the start, as a failure of its settle does.
    fn readied(&mut self, readied: Result<epoch::Opening>) {
        match readied {
            Ok(opening) => {
                tracing::info!(
                    reserve_ms = opening.reserve_ms,
                    growth_ms = opening.growth_ms,
                    precopy_ms = opening.precopy_ms,
                    "the target was readied for its promotion before it parks"
                );
                self.readied = Some(opening);
                self.park();
            }
            Err(error) => {
                let reason = format!("readying the start for its promotion: {error:#}");
                self.fail(
                    reason.clone(),
                    lifecycle::fault(proto::process::FaultKind::Start, reason, None),
                );
            }
        }
    }

    /// The start ends parked. A grow kept during the start waits for the promotion.
    fn park(&mut self) {
        self.lifecycle = lifecycle::started(true);
        self.sync_cold_capture_idle();
        self.announce(true);
        let shares = self
            .engine
            .as_ref()
            .and_then(|engine| engine.shares_regions);
        let uncompared = std::mem::take(&mut self.succession_uncompared);
        self.report(lifecycle::parked(
            self.launch.engine,
            self.generation,
            shares,
            uncompared,
        ));
    }

    /// Opens admission on the operations thread ([`epoch::promote`]): a target readied before it
    /// parked has its regions resized to what the epoch states of them and every scheduler
    /// resumed; any other engine first has its graph storage restored and what serving holds
    /// reserved. Then the warm-up on the first opening, and `Serving`. Every start settled its
    /// memory before it parked (`epoch::settle_warm`), an epoch update's target beside its
    /// serving predecessor, so nothing here waits for another epoch: the time from the promotion
    /// to the admission is the opening's alone, which `opened` states part by part.
    fn open_admission(&mut self) {
        let Some(engine) = self.engine.as_ref() else {
            return;
        };
        let schedulers = engine.inboxes();
        let head = engine.head.clone();
        let binding = Arc::clone(&engine.binding);
        // A start readied before it parked is promoted once with what readying did; any later
        // promotion (a rollback's, of the engine a drain parked) does all of it again.
        let readied = self.readied.take().is_some();
        let promoted = Instant::now();
        self.promoted = Some(promoted);
        self.dispatch(OpenAdmissionJob {
            schedulers,
            head,
            binding,
            readied,
            promoted,
        });
    }

    fn opened(&mut self, opened: Result<epoch::Opening>) {
        let opening = match opened {
            Ok(opening) => opening,
            Err(error) => {
                let reason = format!("opening admission: {error:#}");
                return self.fail(
                    reason.clone(),
                    lifecycle::fault(proto::process::FaultKind::Promote, reason, None),
                );
            }
        };
        if !matches!(self.lifecycle, Lifecycle::Starting | Lifecycle::Parked) {
            return;
        }

        if !self.warmed {
            self.warm_up();
            self.warmed = true;
        }
        // Admission opened over the epoch's communicators, whose first collectives may have
        // connected more of NCCL's transports since the start ended.
        state_shared_memory();
        self.lifecycle = Lifecycle::Serving;
        self.sync_cold_capture_idle();
        self.announce(true);
        // The admission pause: from the promotion to the moment every scheduler was sent
        // `Resume`, after which each admits at its next step; the opening alone, as every start
        // settled its memory before it parked.
        if let Some(promoted) = self.promoted.take() {
            let resumed = opening.resumed.unwrap_or_else(Instant::now);
            tracing::info!(
                engine = self.launch.engine,
                epoch = self.launch.epoch,
                admission_pause_ms =
                    resumed.saturating_duration_since(promoted).as_secs_f64() * 1e3,
                opened_ms = promoted.elapsed().as_secs_f64() * 1e3,
                realtime_ms = crate::profiling::markers::realtime() / 1_000_000,
                "the engine admits from its promotion"
            );
        }
        self.report(lifecycle::serving(self.launch.engine, self.generation));
        // An epoch update ends for this engine once it serves; its predecessor's release follows
        // on the daemon's side, which the next update's line counts.
        self.state_ledger(format!("the start of engine {}", self.launch.engine));
        self.release();
        // Probe for any incremental switch-host growth after admission is open (outside the
        // admission-pause critical section). Already-adopted regions that did not grow skip both
        // `attach_host` and `Relist`.
        if self
            .engine
            .as_ref()
            .and_then(|engine| engine.shares_regions)
            == Some(true)
            && let Ok((schedulers, head, binding)) = self.segment_parts()
        {
            let switch_host = Arc::clone(&self.switch_host);
            let config = self.launch.engine_config.clone();
            self.dispatch(SilentJob::serial(move || {
                if let Err(error) = operations::reclaim::adopt_existing_switch_host(
                    &schedulers,
                    &head,
                    &binding,
                    &switch_host,
                    &config,
                ) {
                    tracing::warn!(
                        error = %format!("{error:#}"),
                        "adopting predecessor temporary switch host regions after promotion failed"
                    );
                }
            }));
        }
        self.grow_kept();
        // When the predecessor lived on another host or already exited before promotion (so no
        // local Storage Server `Grow` notification will fire for its retirement), settle exact
        // solo process storage and start deferred background cold bucket captures right away.
        if lock(&self.relist_predecessor).is_some()
            && let Ok((schedulers, head, binding)) = self.segment_parts()
        {
            let relist = Arc::clone(&self.relist_predecessor);
            let switch_host = Arc::clone(&self.switch_host);
            self.dispatch(SilentJob::serial(move || {
                if settle_retired_predecessor(&schedulers, &binding, &relist)
                    && lock(&switch_host).ready_to_detach()
                {
                    if let Err(error) = epoch::grow(&schedulers, &head, &binding) {
                        tracing::warn!(
                            error = %format!("{error:#}"),
                            "growing KV cache after predecessor retirement failed"
                        );
                    }
                    if lock(&switch_host).ready_to_detach()
                        && let Err(error) = operations::reclaim::detach_switch_host(
                            &schedulers,
                            &head,
                            &binding,
                            &switch_host,
                            false,
                        )
                    {
                        tracing::warn!(
                            error = %format!("{error:#}"),
                            "detaching adopted switch host regions after predecessor exit failed"
                        );
                    }
                }
            }));
        }

        // A standby that parked without its device memory starts its sandbox now, beside the
        // requests it serves: its baseline suite waits until no request runs or waits, or
        // until an update needs it.
        self.spawn_sanitizer();
    }

    /// Creates the lightweight on-demand sanitizer handle, where every later generation update is
    /// verified before it reaches the engine (`sanitizer`), when none is held: for an engine that
    /// schedules its own token-step ranks. Media-only deployments have no causal token buckets
    /// for the sanitizer to replay.
    pub(in crate::process) fn spawn_sanitizer(&mut self) {
        if self.sanitizer.is_none()
            && self.engine.as_ref().is_some_and(|engine| {
                engine.upstream.is_none()
                    && engine
                        .capacities
                        .iter()
                        .any(|(_, capacity)| capacity.serves_tokens())
            })
            && sanitizer::Sanitizer::supported(&self.launch)
            && let Some(storage) = self.storage.clone()
        {
            // An engine whose ranks span hosts starts each sanitizer's members through its peers.
            let members = self
                .engine
                .as_ref()
                .filter(|engine| engine.binding.has_peers())
                .map(|engine| Arc::clone(&engine.binding) as Arc<dyn sanitizer::MemberHosts>);
            let sanitizer =
                if self.lifecycle == Lifecycle::Starting && ranks::beside(&self.launch).is_some() {
                    let handle = sanitizer::Sanitizer::for_start(
                        self.launch.clone(),
                        storage,
                        self.options.clone(),
                        members,
                        hlse_core::updater::sanitizer::StartKind::EpochTarget {
                            early_eligible: false,
                            comparison_required: self.launch.engine_config.sanitizer.enabled,
                        },
                    );
                    handle.weights_published();
                    let _ = handle.begin_settle_warm();
                    handle
                } else {
                    sanitizer::Sanitizer::spawn(
                        self.launch.clone(),
                        storage,
                        self.options.clone(),
                        members,
                    )
                };
            self.sanitizer = Some(sanitizer);
        }
    }

    /// One command of the process interface.
    pub(in crate::process) fn command(&mut self, command: proto::process::Command) {
        let Some(kind) = command.kind else {
            return;
        };
        tracing::info!(
            command = ?kind,
            lifecycle = ?self.lifecycle,
            update = ?self.update,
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
                // A prepare waiting for the commit in flight began nothing: the rollback of its
                // update drops it.
                if self
                    .waiting_prepare
                    .as_ref()
                    .is_some_and(|waiting| waiting.update == rollback.update)
                {
                    self.waiting_prepare = None;
                    let report = lifecycle::tagged(lifecycle::rolled_back(reason), rollback.update);
                    return self.report(report);
                }
                match lifecycle::rollback(self.lifecycle, &mut self.update, &reason) {
                    Ok((generation, executed)) => self.roll_back(generation, executed, reason),
                    // A refusal answers the command's own update.
                    Err(report) => self.report(lifecycle::tagged(report, rollback.update)),
                }
            }
            command::Kind::Drain(drain) => self.drain(drain),
            command::Kind::Promote(promote) => {
                self.recompute = promote.recompute;
                let serving = lifecycle::serving(self.launch.engine, self.generation);
                match lifecycle::promote(&mut self.lifecycle, serving) {
                    // The grow is kept until the engine serves: behind the opening when it is
                    // parked, once it serves again when it drains.
                    Ok(admits) => {
                        if admits {
                            self.open_admission();
                        }
                        if promote.grow {
                            self.grow();
                        }
                    }
                    Err(report) => self.report(report),
                }
            }
            command::Kind::Pause(pause) => {
                self.paused = pause.paused;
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
        // What an earlier update left on this engine, its last command never having reached it,
        // gives way to the newer update: a stale preparation is discarded as a rollback discards
        // it, a trial is committed as a commit commits it (`lifecycle::superseded`).
        match lifecycle::superseded(&mut self.update, self.updating, prepare.update) {
            Some(lifecycle::Stale::Discard(stale)) => {
                tracing::warn!(
                    generation = stale,
                    update = self.updating,
                    next = prepare.update,
                    "a newer update's prepare discards the generation an ended update left"
                );
                self.discard(stale);
            }
            Some(lifecycle::Stale::Commit) => {
                tracing::warn!(
                    generation = self.generation,
                    update = self.updating,
                    next = prepare.update,
                    "a newer update's prepare commits the trial an ended update left"
                );
                self.commit(self.updating);
            }
            None => {}
        }
        // The commit in flight still releases the generation its trial kept on every worker: a
        // preparation now would find that generation's model held, and the committed one not yet
        // the sandbox's baseline nor its kernels' source. The prepare is taken once the commit
        // ended ([`Self::end_commit`]); a newer update's prepare takes the place of an older
        // one's, whose update ended without it.
        if let Some(committing) = lifecycle::waits_for_commit(self.update) {
            tracing::info!(
                committing,
                update = prepare.update,
                "a prepare waits for the commit in flight"
            );
            if let Some(older) = self.waiting_prepare.replace(prepare) {
                tracing::warn!(
                    update = older.update,
                    "a newer update's prepare replaces the one that waited for the commit"
                );
            }
            return;
        }
        // A generation changes what the devices compute: a program kept for a swap back may no
        // longer compute alike with what serves.
        self.changes += 1;
        self.kept_program = None;
        let generation = match lifecycle::prepare(
            self.lifecycle,
            &mut self.update,
            self.numbered,
            prepare.generation,
        ) {
            Ok(generation) => generation,
            Err(report) => return self.report(lifecycle::tagged(report, prepare.update)),
        };
        self.numbered = self.numbered.max(generation);
        // The generation update in flight is the prepare's update's from here on.
        self.updating = prepare.update;
        let updating = self.updating;
        let stated_graphs = match prepare
            .graphs
            .clone()
            .map(proto::config::GraphOptions::try_from)
            .transpose()
            .map_err(|error| format!("the generation's graph options: {error}"))
        {
            Ok(Some(stated)) if stated != self.options => Some(stated),
            Ok(_) => None,
            Err(reason) => {
                if let Some(peer_modules) = self
                    .engine
                    .as_ref()
                    .and_then(|engine| engine.peer_modules.as_ref())
                {
                    peer_modules.finish_early(generation, Err(reason.clone()));
                }
                lifecycle::prepare_ended(&mut self.update, generation);
                return self.report(lifecycle::tagged(
                    lifecycle::prepare_failed(reason),
                    updating,
                ));
            }
        };
        let Some(engine) = self.engine.as_ref() else {
            lifecycle::prepare_ended(&mut self.update, generation);
            let reason = "the engine has not started".to_owned();
            return self.report(lifecycle::tagged(
                lifecycle::prepare_failed(reason),
                updating,
            ));
        };
        // The schedulers serve the modules of the generation's packages: the ones its graph
        // options state, or the serving ones.
        let stated = stated_graphs.as_ref().unwrap_or(&self.options);
        let (builtins, package) = (stated.builtins.clone(), stated.package.clone());
        let (next_drafts, next_drafter) = (stated.num_draft_tokens, stated.drafter.clone());
        let serving_options = self.options.clone();
        let serving_numerics = engine.numerics;
        let engine_config = self.launch.engine_config.clone();
        let engine_bounds = engine.bounds();

        let workers = engine.workers.clone();
        // The scheduler node's sandbox verifies the generation over every rank, a peer's
        // through the member it holds: a peer verifies nothing itself.
        let sandbox = match engine.upstream {
            None => Verifier::Here(self.sanitizer.clone()),
            Some(_) => Verifier::SchedulerNode,
        };
        // The scheduler node waits, before it states the generation prepared, until every rank
        // installed the buckets the switch moves first; a peer's ranks are waited for through it.
        let route = engine
            .upstream
            .is_none()
            .then(|| engine.groups.clone())
            .flatten();
        let binding = Arc::clone(&engine.binding);
        let peer_modules = engine.peer_modules.clone();
        let probing = engine.probing.clone();
        let markers = engine.markers.clone();
        let store = Arc::clone(&self.store);
        let egress: Arc<dyn registry::Egress> =
            Arc::clone(&self.egress_relay) as Arc<dyn registry::Egress>;
        let control = self.jobs.control();
        // A process of one device and no peer computes no collective: nothing it launches waits
        // on another device, so a module loads into its context while it serves, and serving
        // never stops for it.
        let alone = peer_modules.is_none() && workers.len() == 1;
        // The sanitizer's candidate kernel build uses `builder_config.timeout` while its execution
        // step budget uses `sanitizer_config.timeout` (read from live `Tuning`).
        let bound = self.launch.engine_config.builder.timeout;
        let replay_batches: Vec<proto::replay::ReplayBatch> = if prepare.replay_batches.is_empty() {
            Vec::new()
        } else {
            match service::msgpack::decode(&prepare.replay_batches) {
                Ok(batches) => batches,
                Err(error) => {
                    let reason = format!("decoding Prepare.replay_batches failed: {error}");
                    if let Some(peer_modules) = peer_modules.as_ref() {
                        peer_modules.finish_early(generation, Err(reason.clone()));
                    }
                    lifecycle::prepare_ended(&mut self.update, generation);
                    return self.report(lifecycle::tagged(
                        lifecycle::prepare_failed(reason),
                        updating,
                    ));
                }
            }
        };
        self.dispatch(PrepareJob {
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
        });
    }

    /// Runs `job` (CUDA module loading for generation `generation`) on the operations thread at
    /// one batch boundary of every scheduler, provided the engine is still preparing `generation`
    /// and is not draining.
    fn load_modules(
        &mut self,
        generation: u64,
        job: Box<dyn FnOnce() -> Result<()> + Send>,
        reply: Sender<Result<()>>,
    ) {
        if let Some(reason) = self.lifecycle.boundary_refusal() {
            let _ = reply.send(Err(anyhow::anyhow!("{reason}")));
            return;
        }
        if self.update != Update::Preparing(generation) {
            let _ = reply.send(Err(anyhow::anyhow!(
                "generation {generation} is no longer being prepared"
            )));
            return;
        }
        let Some(engine) = self.engine.as_ref() else {
            let _ = reply.send(Err(anyhow::anyhow!("the engine has not started")));
            return;
        };
        let schedulers = engine.inboxes();
        if schedulers.is_empty() {
            let _ = reply.send(job());
            return;
        }
        self.dispatch(SilentJob::serial(move || {
            let result = epoch::at_boundary(&schedulers, job);
            let _ = reply.send(result);
        }));
    }

    /// Runs the step-boundary schedule swap for an [`proto::reload::Effect::Program`] update on
    /// the operations thread so it serializes cleanly with `Drain`, `Switch`, and `Flush`.
    pub(in crate::process) fn install_program(
        &mut self,
        front: usize,
        id: u64,
        program: Box<reports::ProgramReady>,
    ) {
        if let Some(refusal) = self.lifecycle.boundary_refusal() {
            return self.operated(front, id, Err(anyhow::anyhow!("{refusal}")));
        }
        if self.update != Update::Steady {
            return self.operated(
                front,
                id,
                Err(anyhow::anyhow!(
                    "a generation update is already in progress"
                )),
            );
        }
        let Some(engine) = self.engine.as_ref() else {
            return self.operated(front, id, Err(starting()));
        };
        self.dispatch(InstallProgramJob {
            front,
            id,
            schedulers: engine.inboxes(),
            chat: Arc::clone(&self.chat),
            router: Arc::clone(&self.router),
            handlers: Arc::clone(&self.handlers),
            program,
            queued: std::time::Instant::now(),
        });
    }

    /// Finalizes an [`proto::reload::Effect::Program`] swap once every scheduler switched cleanly:
    /// the generation serves the program's packages `target` from here on, so every host program
    /// opened after this point (the handlers, the router's schedule, the probes, each new
    /// request's processor) is the target's, while the devices keep computing with the modules
    /// they hold, whose device slices are the target's.
    fn program_installed(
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
            return self.operated(front, id, Err(error));
        }
        let replaced = (
            std::mem::replace(&mut self.options.builtins, builtins.clone()),
            std::mem::replace(&mut self.options.package, package.clone()),
        );
        self.launch.engine_config.builtins = builtins;
        self.launch.engine_config.package = package;
        if let Some(probing) = self
            .engine
            .as_ref()
            .and_then(|engine| engine.probing.as_ref())
        {
            probing.serve(&self.options.builtins, self.options.package.as_ref());
        }
        *service::lock(&self.controller) = None;
        self.operated(front, id, Ok(Some(reports::program_applied(true, built))));
        // When the reply left: the daemon's `program` phase ends once its updater takes it.
        service::logging::phase("replied", std::time::Instant::now());
        self.keep_program(replaced);
    }

    /// `ReadTargetLost`: what the registered wasm `Controller` packages state of a target lost
    /// once an epoch update's switch began (`Controller::target_lost`), responding with
    /// `TargetLostStated`.
    pub(in crate::process) fn read_target_lost(&mut self, front: usize, id: u64) {
        let builtins = self.options.builtins.clone();
        let package = self.options.package.clone();
        let slot = Arc::clone(&self.controller);
        let store = Arc::clone(&self.store);
        let egress: Arc<dyn registry::Egress> =
            Arc::clone(&self.egress_relay) as Arc<dyn registry::Egress>;
        self.dispatch(OperatedJob::new(Lane::AdminPool, front, id, move || {
            let mut guard = service::lock(&slot);
            let host = open_controllers(&mut guard, &builtins, package.as_ref(), &store, &egress)?;
            let target_lost = match host.target_lost() {
                hlse::controller::TargetLost::Rollback => wire::TargetLost::Rollback,
                hlse::controller::TargetLost::Relaunch => wire::TargetLost::Relaunch,
            };
            Ok(Some(wire::operated::Reports::TargetLostStated(
                wire::TargetLostStated {
                    target_lost: target_lost as i32,
                },
            )))
        }));
    }

    /// `TuneControllers`: runs registered wasm `Controller` packages against `req.options`,
    /// optional `req.trial` and `req.events`, responding with `ControllerDecision`.
    pub(in crate::process) fn tune_controllers(
        &mut self,
        front: usize,
        req: wire::TuneControllers,
    ) {
        let id = req.id;
        let agreed = self.agreed;
        let builtins = self.options.builtins.clone();
        let package = self.options.package.clone();
        let slot = Arc::clone(&self.controller);
        let store = Arc::clone(&self.store);
        let egress: Arc<dyn registry::Egress> =
            Arc::clone(&self.egress_relay) as Arc<dyn registry::Egress>;
        self.dispatch(OperatedJob::new(Lane::AdminPool, front, id, move || {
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
            // A trial's readings reach the controllers as the deployment's series, which the
            // leader daemon publishes and hands every engine (`EngineCommand::series`).
            let ctx = controllers::ControllerContext {
                trial,
                now_ns: req.now_ns,
                events,
                ..controllers::ControllerContext::default()
            };
            let mut guard = service::lock(&slot);
            let host = open_controllers(&mut guard, &builtins, package.as_ref(), &store, &egress)?;
            // A daemon of a version before `CONTROLLER_ANSWERS` asks every controller every
            // call and reads the first options one returned.
            let answering = agreed.0 >= proto::CONTROLLER_ANSWERS;
            let asked = controllers::Asked::of(&ctx, answering);
            let tuned = host.tune(&options, ctx, asked);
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
            let decision = if answering {
                wire::ControllerDecision {
                    answers,
                    next_ns: tuned.next_ns,
                    ..Default::default()
                }
            } else {
                let first = answers.into_iter().find(|answer| answer.proposed.is_some());
                wire::ControllerDecision {
                    controller: first
                        .as_ref()
                        .map(|answer| answer.controller.clone())
                        .unwrap_or_default(),
                    proposed: first.and_then(|answer| answer.proposed),
                    ..Default::default()
                }
            };
            Ok(Some(wire::operated::Reports::ControllerDecision(decision)))
        }));
    }

    fn prepared(
        &mut self,
        generation: u64,
        update: u64,
        prepared: Result<(Prepared, Vec<String>)>,
    ) {
        // A preparation of an update the engine no longer prepares for (rolled back, and the
        // same generation number prepared again for another) answers nothing.
        if update != self.updating {
            return self.discard(generation);
        }
        match prepared {
            Ok((prepared, uncompared)) => {
                if !lifecycle::prepared(&mut self.update, generation) {
                    // A rollback or a drain discarded the update while it was prepared.
                    return self.discard(generation);
                }
                let opens = prepared.opens;
                self.prepared = Some(prepared);
                self.report(lifecycle::report(proto::process::report::Kind::Prepared(
                    proto::process::Prepared {
                        generation,
                        uncompared,
                        // The generation's modules are loaded: the daemon adds every key to
                        // the record of the revision that converges.
                        module_keys: crate::modules::kernels::loaded_keys(),
                        update,
                        opens,
                    },
                )));
            }
            Err(error) => {
                lifecycle::prepare_ended(&mut self.update, generation);
                self.discard(generation);
                self.report(lifecycle::prepare_failed(format!("{error:#}")));
            }
        }
    }

    /// Discards `generation`, prepared or being prepared, on the operations thread, and grows the
    /// KV cache back into the room its preparation took and its reclaim gives back.
    fn discard(&mut self, generation: u64) {
        self.prepared = None;
        if let Some(sanitizer) = &self.sanitizer {
            sanitizer.discard(generation);
        }
        let Some(engine) = self.engine.as_ref() else {
            return;
        };
        if let Some(peer_modules) = &engine.peer_modules {
            peer_modules.cancel(generation);
        }
        let schedulers = engine.inboxes();
        let workers = engine.workers.clone();
        let binding = Arc::clone(&engine.binding);
        self.dispatch(SilentJob::serial(move || {
            if let Err(error) = generation::discard(&workers, &binding, generation) {
                tracing::warn!(generation, %error, "a discarded generation was not released");
            }
            if let Err(error) = generation::reclaim_at_boundary(&schedulers, &workers, &binding) {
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
        if let Err(report) = lifecycle::switch(self.lifecycle, &mut self.update, generation) {
            return self.report(lifecycle::tagged(report, update));
        }
        let (Some(engine), Some(prepared)) = (self.engine.as_ref(), self.prepared.take()) else {
            lifecycle::switch_failed(&mut self.update, generation);
            let reason = format!("generation {generation} holds nothing prepared to switch to");
            return self.report(lifecycle::prepare_failed(reason));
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
        self.trial_sources = sources;
        if engine.upstream.is_some() {
            return self.switched(generation, (shaped, numerics), Ok(None));
        }
        let kept_numerics = engine.numerics;
        let schedulers = engine.inboxes();
        let route = engine.groups.clone();
        let served = Arc::clone(&engine.served);
        let workers = engine.workers.clone();
        // Only options that shape the runners otherwise hold the schedulers to other limits.
        let limits = shaped
            .as_ref()
            .filter(|shaped| shaped.reshapes)
            .map(|shaped| {
                (
                    Arc::clone(&shaped.bounds.scheduling),
                    Arc::clone(&engine.graphs),
                )
            });
        // A switch of the trial's buckets that fails ends the trial in a rollback.
        let control = self.jobs.control();
        let failed: generation::Failed = Box::new(move |reason| {
            let _ = control.post(move |proc| proc.switching_failed(generation, reason));
        });
        self.dispatch(SwitchJob {
            generation,
            schedulers,
            route,
            workers,
            served,
            failed,
            schedule,
            limits,
            kept_numerics,
            numerics,
            shaped: shaped.map(Box::new),
        });
    }

    /// The switch to `generation`, of graph options `shaped` where they differ from the serving
    /// ones and of kernels that compute with `numerics`, ended: on trial once it switched.
    fn switched(
        &mut self,
        generation: u64,
        (shaped, numerics): (Option<Shaped>, Numerics),
        switched: Result<Option<generation::Switching>>,
    ) {
        let switching = match switched {
            Ok(switching) => switching,
            Err(error) => {
                if lifecycle::switch_failed(&mut self.update, generation) {
                    let reason = format!("the switch to generation {generation} failed: {error:#}");
                    self.report(lifecycle::rolled_back(reason));
                }
                return self.discard(generation);
            }
        };

        self.switching = switching;
        self.kept = Some(self.generation);
        self.generation = generation;
        // The generation's numerics are the engine's, the kept ones what a rollback serves again.
        if let Some(engine) = self.engine.as_mut() {
            self.kept_numerics = Some(std::mem::replace(&mut engine.numerics, numerics));
        }
        // The engine holds its requests to the generation's graphs from its switch on, and
        // states them to its daemons.
        if let (Some(shaped), Some(engine)) = (shaped, self.engine.as_mut()) {
            let kept = Shaped {
                options: std::mem::replace(&mut self.options, shaped.options),
                bounds: engine.bounds(),
                reshapes: shaped.reshapes,
            };
            engine.set_bounds(shaped.bounds);
            self.kept_options = Some(kept);
            // The probes, handlers, and routing schedule of the packages that serve from now on.
            if let Some(probing) = engine.probing.as_ref() {
                probing.serve(&self.options.builtins, self.options.package.as_ref());
            }
            self.handlers.reset();
            service::lock(&self.router).clear();
        }
        // What the engine serves from its switch on, to its daemons: the page seeds follow the
        // generation's numerics, whose blocks the schedulers key from now on, and the bounds its
        // graphs.
        self.announce(true);
        self.report(lifecycle::report(proto::process::report::Kind::Switched(
            proto::process::Switched {
                generation,
                update: self.updating,
            },
        )));
    }

    /// `Commit`: the generation on trial stays, and the kept one is released after its last
    /// batch; the engine is committing until that job ended ([`Self::committed`]).
    fn commit(&mut self, update: u64) {
        let generation = match lifecycle::commit(&mut self.update, self.generation) {
            Ok(Some(generation)) => generation,
            // The commit of this trial is in flight already, and its end responds.
            Ok(None) => return,
            Err(report) => return self.report(lifecycle::tagged(report, update)),
        };
        let Some(engine) = self.engine.as_ref() else {
            // An engine that has not started keeps no generation to release.
            return self.end_commit();
        };
        // The engine serves the generation from here on; the sandbox learns it when the job
        // below ends (`committed`, `rolled_back`), and verifies nothing before.
        if let Some(sanitizer) = &self.sanitizer {
            sanitizer.committing(generation);
        }
        // A peer's ranks commit on the scheduler node's frame, which switched them before the
        // trial began: the regions the generation replaced on its devices are given back.
        let binding = Arc::clone(&engine.binding);
        if engine.upstream.is_some() {
            return self.dispatch(CommitPeerJob {
                binding,
                generation,
            });
        }
        let schedulers = engine.inboxes();
        let route = engine.groups.clone();
        let workers = engine.workers.clone();
        let served = Arc::clone(&engine.served);
        let switching = self.switching.take();
        let limits = self
            .kept_options
            .as_ref()
            .filter(|kept| kept.reshapes)
            .map(|kept| Arc::clone(&kept.bounds.scheduling));
        // The trial keyed its blocks by numerics of its own when the two generations compute
        // otherwise: the generation's own key them from its commit on.
        let numerics = engine.numerics;
        let kept_numerics = self.kept_numerics.unwrap_or(numerics);
        let renumbered = (kept_numerics != numerics).then_some(numerics);
        // The generation the trial kept, which its switch recorded: a switch whose buckets are
        // still switching took effect, so it is recorded whenever the rollback below runs.
        // Generation numbers are the daemon's, so it is not the trial's number less one.
        let kept = self.kept.unwrap_or(self.generation);
        let updating = self.updating;
        self.dispatch(CommitJob {
            generation,
            kept,
            updating,
            schedulers,
            route,
            workers,
            binding,
            served,
            switching,
            limits,
            kept_numerics,
            renumbered,
        });
    }

    /// The switch of generation `generation`'s buckets during its trial failed for `reason`: a
    /// generation still on trial rolls back by itself, as one whose batches fault does.
    fn switching_failed(&mut self, generation: u64, reason: String) {
        if self.update != Update::Trial(generation) {
            return;
        }
        if let Some(generation) = lifecycle::fault_on_trial(self.lifecycle, &mut self.update) {
            let reason = format!("generation {generation}'s buckets did not switch: {reason}");
            self.roll_back(generation, true, reason);
        }
    }

    /// The commit's job ended: the generation the trial kept is released, the committed one is
    /// the sandbox's baseline and the source of the next generation's kernels, and `Committed`
    /// tells the daemon so; a failed commit fails the process. Either way the commit ended, and a
    /// prepare that waited for it is taken.
    fn committed(&mut self, generation: u64, committed: Result<()>) {
        match committed {
            Ok(()) => self.commit_released(generation),
            Err(error) => {
                if let Some(sanitizer) = &self.sanitizer {
                    sanitizer.settled(generation);
                }
                let reason = format!("the commit of generation {generation} failed: {error:#}");
                self.fail(
                    reason.clone(),
                    lifecycle::fault(proto::process::FaultKind::Commit, reason, None),
                );
            }
        }
        self.end_commit();
    }

    /// What a commit whose job released the kept generation leaves ([`Self::committed`]).
    fn commit_released(&mut self, generation: u64) {
        self.kept = None;
        self.kept_options = None;
        self.kept_numerics = None;
        if let Some(markers) = self
            .engine
            .as_ref()
            .and_then(|engine| engine.markers.as_ref())
        {
            markers.retire_before(generation);
        }
        // Every generation made from now on keys its packages' kernels by the committed sources.
        if let Some(sources) = self.trial_sources.take() {
            crate::modules::kernels::set_slot_sources(sources);
        }
        // The shadow sandbox's baseline is the generation that serves.
        if let Some(sanitizer) = &self.sanitizer {
            sanitizer.commit(generation, self.options.clone());
        }
        self.grow_after_update();
        self.state_ledger(format!("the commit of generation {generation}"));
        // No prepare began since the commit: the update in flight is still the commit's.
        self.report(lifecycle::tagged(lifecycle::committed(), self.updating));
    }

    /// The commit in flight ended, however it ended: the engine is steady again, and the
    /// prepare that waited for it is taken now, under the engine's state from here on (a failed
    /// commit refuses it).
    fn end_commit(&mut self) {
        if lifecycle::commit_ended(&mut self.update).is_none() {
            return;
        }
        if let Some(prepare) = self.waiting_prepare.take() {
            self.prepare(prepare);
        }
    }

    /// Handles a scheduler's proactive `Output::ExpandArena { target, donor, units }` on the
    /// operations thread (off the scheduler and worker step loops): maps parked free-pool segments
    /// or migrates freed tail segments across the dual-arena frontier in one batched VMM call.
    pub(in crate::process) fn expand_arena(
        &mut self,
        scheduler: usize,
        target: u8,
        donor: u8,
        units: u32,
    ) {
        let Some((engine, head)) = self
            .engine
            .as_ref()
            .and_then(|engine| Some((engine, engine.head.clone()?)))
        else {
            return;
        };
        let Some(inbox) = engine.schedulers.get(scheduler).map(|s| s.inbox.clone()) else {
            return;
        };
        let binding = Arc::clone(&engine.binding);
        let switch_host = Arc::clone(&self.switch_host);
        self.dispatch(SilentJob::serial(move || {
            let reclaim_active = lock(&switch_host).has_active_reclaim();
            if let Err(error) = epoch::expand_arena(
                &inbox,
                &head,
                &binding,
                reclaim_active,
                target,
                donor,
                units,
            ) {
                tracing::warn!(
                    scheduler,
                    target,
                    donor,
                    units,
                    error = %format!("{error:#}"),
                    "dual-arena expansion failed"
                );
            }
        }));
    }

    /// Leaves `generation` for `reason`: switched back at a batch boundary when it `executed`,
    /// discarded otherwise; acknowledged with `RolledBack` either way.
    pub(in crate::process) fn roll_back(
        &mut self,
        generation: u64,
        executed: bool,
        reason: String,
    ) {
        if !executed {
            self.discard(generation);
            return self.report(lifecycle::rolled_back(reason));
        }
        let Some(engine) = self.engine.as_ref() else {
            return;
        };
        // The trial kept the generation that executed before its switch took effect; until then
        // that generation still executes. Generation numbers are the daemon's, so the kept one is
        // not the trial's number less one.
        let kept = self.kept.unwrap_or(self.generation);
        // A peer's ranks roll back between the scheduler node's batches, on its frame; the
        // regions the generation mapped on its devices are given back at its next preparation,
        // once those ranks no longer address them.
        if engine.upstream.is_some() {
            let updating = self.updating;
            return self.rolled_back(kept, updating, reason, Ok(()));
        }
        let schedulers = engine.inboxes();
        let route = engine.groups.clone();
        let workers = engine.workers.clone();
        let binding = Arc::clone(&engine.binding);
        let served = Arc::clone(&engine.served);
        // Only options that shaped the runners otherwise held the schedulers to other limits.
        let limits = self
            .kept_options
            .as_ref()
            .filter(|kept| kept.reshapes)
            .map(|kept| Arc::clone(&kept.bounds.scheduling));
        // The kept generation's numerics key the schedulers' blocks again; a switch that never
        // took effect kept none, and the serving ones stay.
        let kept_numerics = self.kept_numerics.unwrap_or(engine.numerics);
        // The trial's buckets switch no further: the rollback fails the readiness the switch
        // waits on, and the switch's thread ends behind it.
        let switching = self.switching.take();
        if let Some(switching) = &switching {
            switching.stop();
        }
        let updating = self.updating;
        self.dispatch(RollbackJob {
            generation,
            kept,
            updating,
            reason,
            schedulers,
            route,
            workers,
            binding,
            served,
            limits,
            kept_numerics,
            switching,
        });
    }

    /// Grows the KV cache into what the update's reclaim gave back of the processes'
    /// reservations, once the update committed, rolled back or was discarded and one
    /// generation's graphs remain: the reservations fall to what the processes measure with the
    /// growth part of the standing update room once the superseded storages are released
    /// (`WeightBinding::settle_process`). Every update's end grows. The grow waits as any grow
    /// does while the engine cannot apply it ([`Self::grow`]).
    fn grow_after_update(&mut self) {
        self.grow();
    }

    /// A switch back to `kept` ended.
    fn rolled_back(&mut self, kept: u64, update: u64, reason: String, rolled: Result<()>) {
        if let Err(error) = rolled {
            if let Some(sanitizer) = &self.sanitizer {
                sanitizer.settled(self.generation);
            }
            let reason = format!("the rollback to generation {kept} failed: {error:#}");
            self.fail(
                reason.clone(),
                lifecycle::fault(proto::process::FaultKind::Rollback, reason, None),
            );
            return self.end_commit();
        }
        // A switch that never took effect kept nothing, and nothing returns.
        let left = self.generation;
        if self.kept.take().is_some() {
            self.generation = kept;
        }
        // The shadow sandbox keeps the kept generation as its baseline.
        if let Some(sanitizer) = &self.sanitizer {
            sanitizer.discard(left);
        }
        if let (Some(numerics), Some(engine)) = (self.kept_numerics.take(), self.engine.as_mut()) {
            engine.numerics = numerics;
        }
        self.trial_sources = None;
        if let (Some(kept), Some(engine)) = (self.kept_options.take(), self.engine.as_mut()) {
            self.options = kept.options;
            engine.set_bounds(kept.bounds);
            if let Some(probing) = engine.probing.as_ref() {
                probing.serve(&self.options.builtins, self.options.package.as_ref());
            }
            self.handlers.reset();
            service::lock(&self.router).clear();
        }
        // What the engine serves again, to its daemons: the kept generation's page seeds and
        // bounds.
        self.announce(true);
        self.grow_after_update();
        self.state_ledger(format!("the rollback of generation {left} to {kept}"));
        self.report(lifecycle::tagged(lifecycle::rolled_back(reason), update));
        // A commit whose trial's last buckets did not switch ended in this rollback.
        self.end_commit();
    }

    /// `Drain`: every scheduler admits nothing more and steps its requests in flight until each
    /// ends by itself or the deadline ends it as migratable; an update no switch took is
    /// discarded. The drain begins on the operations thread, behind every job accepted before it
    /// that pauses the schedulers, whose `Resume` would end it; a thread of its own then awaits
    /// every scheduler's reply and queues the drain's end on the operations thread, behind the
    /// releases of the `Shrunk`s that preceded it.
    fn drain(&mut self, drain: proto::process::Drain) {
        match lifecycle::drain(&mut self.lifecycle, drain.epoch) {
            Ok(true) => {}
            Ok(false) => return,
            Err(report) => return self.report(report),
        }
        self.sync_cold_capture_idle();
        if let Some(generation) = lifecycle::discarded_by_drain(&mut self.update) {
            self.discard(generation);
            let reason =
                format!("the engine drained before generation {generation} was switched to");
            self.report(lifecycle::rolled_back(reason));
        }
        // The daemon's client reads this before the first request ends migratable, on the same
        // connection, so a request that moves never finds this engine serving.
        self.announce(false);
        self.refuse_held("the engine drains and admits nothing");

        let Some(engine) = self.engine.as_ref() else {
            return;
        };
        // The drain stops the requests at the next step boundary; a complete drain has no
        // deadline, its requests continuing nowhere else.
        let deadline = (!drain.complete).then(Instant::now);
        // A complete drain lends nothing: its requests continue nowhere else.
        let lend = drain.lend && !drain.complete;
        tracing::info!(
            epoch = drain.epoch,
            lend,
            shrink = drain.shrink,
            complete = drain.complete,
            realtime_ms = crate::profiling::markers::realtime() / 1_000_000,
            "the engine drains at its next step boundary"
        );
        let schedulers = engine.inboxes();
        let head = engine.head.clone();
        let binding = Arc::clone(&engine.binding);
        let (epoch, shrink) = (drain.epoch, drain.shrink);
        self.dispatch(DrainStartJob {
            epoch,
            schedulers,
            head,
            binding,
            deadline,
            shrink,
            lend,
        });
    }

    /// Every scheduler was told to drain, and `replies` arrive once each drained.
    fn draining(&mut self, epoch: u64, replies: Result<Vec<Receiver<()>>>) {
        let replies = match replies {
            Ok(replies) => replies,
            Err(error) => {
                let reason = format!("draining: {error:#}");
                return self.fail(
                    reason.clone(),
                    lifecycle::fault(proto::process::FaultKind::Drain, reason, None),
                );
            }
        };
        self.dispatch(DrainWaitJob { epoch, replies });
    }

    fn drained(&mut self, epoch: u64) {
        if !matches!(self.lifecycle, Lifecycle::Draining { .. }) {
            return;
        }
        let serves_again = lifecycle::drained(&mut self.lifecycle, &mut self.grow);
        self.sync_cold_capture_idle();
        self.metrics();
        self.report(lifecycle::drained_report(epoch));
        self.announce(false);
        if serves_again {
            self.open_admission();
        }
    }

    /// A scheduler's region `region` shrank to `units`: the segments it no longer covers are
    /// withdrawn and released on the operations thread on every rank that maps it, the peers'
    /// included, and the daemon is told once per host whose devices gave memory back.
    pub(in crate::process) fn shrunk(&mut self, region: u8, units: u32) {
        // An engine with no session head of its own holds no segment to release.
        let Some((engine, head)) = self
            .engine
            .as_ref()
            .and_then(|engine| Some((engine, engine.head.clone()?)))
        else {
            return;
        };
        let schedulers = engine.inboxes();
        let binding = Arc::clone(&engine.binding);
        self.dispatch(ReleaseShrunkJob {
            schedulers,
            head,
            binding,
            region,
            units,
        });
    }

    /// `Grow`, or a promotion with `grow`: the ranks create the segments their quotas now hold,
    /// the head grants them, and the schedulers grow their regions into them. While the engine
    /// starts, is parked or drains the grow is kept instead ([`lifecycle::grow`]).
    fn grow(&mut self) {
        if !lifecycle::grow(self.lifecycle, &mut self.grow) {
            return;
        }
        if !matches!(self.update, Update::Steady) {
            // Defer live KV growth while a generation update or sanitizer is active so VMM
            // allocations do not contend with co-resident graph capture or replay; `grow_after_update`
            // resumes automatically once `self.update` returns to `Update::Steady`.
            self.grow = true;
            return;
        }
        if self.grow_in_flight {
            self.grow_retrigger.store(true, Ordering::Release);
            return;
        }
        let (schedulers, head, binding) = match self.segment_parts() {
            Ok(parts) => parts,
            Err(error) => {
                tracing::warn!(error = %format!("{error:#}"), "a grow changes nothing");
                return;
            }
        };
        self.grow_in_flight = true;
        self.grow_retrigger.store(false, Ordering::Release);
        let relist = Arc::clone(&self.relist_predecessor);
        let switch_host = Arc::clone(&self.switch_host);
        let grow_retrigger = Arc::clone(&self.grow_retrigger);
        let transfers = self
            .engine
            .as_ref()
            .map(|engine| Arc::clone(&engine.transfers));
        self.dispatch(GrowRoundJob {
            schedulers,
            head,
            binding,
            relist,
            switch_host,
            grow_retrigger,
            transfers,
            round: 1,
            first_round: true,
            blocked_grants: std::collections::BTreeSet::new(),
        });
    }

    /// Applies the grow kept while the engine could not grow, once it serves.
    fn grow_kept(&mut self) {
        if std::mem::take(&mut self.grow) {
            self.grow();
        }
    }

    /// Shrinks KV tail segments if `PrepareExperts` reported pending allocations, then starts
    /// experts on every rank.
    pub(in crate::process) fn start_experts(&mut self, front: usize, id: u64) {
        let devices = std::mem::take(&mut self.prepared_experts);
        if devices.values().any(|&bytes| bytes > 0)
            && let Ok((schedulers, head, binding)) = self.segment_parts()
        {
            let wait = self.launch.engine_config.worker.join_timeout;
            self.dispatch(ExpertsRoomJob {
                front,
                id,
                schedulers,
                head,
                binding,
                devices,
                wait,
            });
        } else {
            self.on_ranks(front, id, Ok(RankOperation::StartExperts));
        }
    }
}

/// Runs cross-epoch sanitizer verification against the predecessor's published Gen 0 `GoldenRef`
/// on the serialized operations thread before parking or opening admission.
struct SanitizeSuccessionJob {
    sanitizer: Arc<sanitizer::Sanitizer>,
    predecessor: u64,
    compile_timeout: Duration,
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
struct SuspendGraphsJob {
    binding: Arc<binding::WeightBinding>,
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
struct ReadyPromotionJob {
    schedulers: Vec<Sender<crate::scheduler::Message>>,
    head: crate::storage::client::StorageClient,
    binding: Arc<binding::WeightBinding>,
    epoch: u64,
    shares_regions: Option<bool>,
    switch_host: Arc<std::sync::Mutex<operations::reclaim::SwitchHostState>>,
    config: proto::config::EngineConfig,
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
struct OpenAdmissionJob {
    schedulers: Vec<Sender<crate::scheduler::Message>>,
    head: Option<crate::storage::client::StorageClient>,
    binding: Arc<binding::WeightBinding>,
    readied: bool,
    promoted: Instant,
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
struct PrepareJob {
    generation: u64,
    updating: u64,
    stated_graphs: Option<proto::config::GraphOptions>,
    builtins: proto::config::Package,
    package: Option<proto::config::Package>,
    next_drafts: u32,
    next_drafter: Option<String>,
    serving_options: proto::config::GraphOptions,
    serving_numerics: Numerics,
    engine_config: proto::config::EngineConfig,
    engine_bounds: shapes::Bounds,
    workers: Vec<Arc<crate::worker::Worker>>,
    sandbox: Verifier,
    route: Option<Arc<crate::executor::Route>>,
    binding: Arc<binding::WeightBinding>,
    peer_modules: Option<Arc<generation::PeerModules>>,
    control: ControlHandle,
    alone: bool,
    bound: Duration,
    replay_batches: Vec<proto::replay::ReplayBatch>,
    store: Arc<crate::stats::Store>,
    egress: Arc<dyn registry::Egress>,
    probing: Option<Arc<crate::probes::Probing>>,
    markers: Option<Arc<crate::profiling::markers::Markers>>,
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
struct InstallProgramJob {
    front: usize,
    id: u64,
    schedulers: Vec<Sender<crate::scheduler::Message>>,
    chat: Arc<chat::ChatEngine>,
    router: Arc<std::sync::Mutex<router::Router>>,
    handlers: Arc<HandlerPool>,
    program: Box<reports::ProgramReady>,
    queued: Instant,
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
struct SwitchJob {
    generation: u64,
    schedulers: Vec<Sender<crate::scheduler::Message>>,
    route: Option<Arc<crate::executor::Route>>,
    workers: Vec<Arc<crate::worker::Worker>>,
    served: Arc<crate::batch::Generations>,
    failed: generation::Failed,
    schedule: (registry::Module, Option<registry::Module>),
    limits: Option<(
        Arc<crate::scheduler::GraphLimits>,
        Arc<crate::scheduler::GraphLimits>,
    )>,
    kept_numerics: Numerics,
    numerics: Numerics,
    shaped: Option<Box<Shaped>>,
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
struct CommitPeerJob {
    binding: Arc<binding::WeightBinding>,
    generation: u64,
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
enum CommitOutcome {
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
struct CommitJob {
    generation: u64,
    kept: u64,
    updating: u64,
    schedulers: Vec<Sender<crate::scheduler::Message>>,
    route: Option<Arc<crate::executor::Route>>,
    workers: Vec<Arc<crate::worker::Worker>>,
    binding: Arc<binding::WeightBinding>,
    served: Arc<crate::batch::Generations>,
    switching: Option<generation::Switching>,
    limits: Option<Arc<crate::scheduler::GraphLimits>>,
    kept_numerics: Numerics,
    renumbered: Option<Numerics>,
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
struct RollbackJob {
    generation: u64,
    kept: u64,
    updating: u64,
    reason: String,
    schedulers: Vec<Sender<crate::scheduler::Message>>,
    route: Option<Arc<crate::executor::Route>>,
    workers: Vec<Arc<crate::worker::Worker>>,
    binding: Arc<binding::WeightBinding>,
    served: Arc<crate::batch::Generations>,
    limits: Option<Arc<crate::scheduler::GraphLimits>>,
    kept_numerics: Numerics,
    switching: Option<generation::Switching>,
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
struct DrainStartJob {
    epoch: u64,
    schedulers: Vec<Sender<crate::scheduler::Message>>,
    head: Option<crate::storage::client::StorageClient>,
    binding: Arc<binding::WeightBinding>,
    deadline: Option<Instant>,
    shrink: bool,
    lend: bool,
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
struct DrainWaitJob {
    epoch: u64,
    replies: Vec<Receiver<()>>,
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
struct DrainFinishJob {
    epoch: u64,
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
struct GrowRoundJob {
    schedulers: Vec<Sender<crate::scheduler::Message>>,
    head: crate::storage::client::StorageClient,
    binding: Arc<binding::WeightBinding>,
    relist: Arc<std::sync::Mutex<Option<u64>>>,
    switch_host: Arc<std::sync::Mutex<operations::reclaim::SwitchHostState>>,
    grow_retrigger: Arc<AtomicBool>,
    transfers: Option<Arc<std::sync::Mutex<Option<epoch::Transfers>>>>,
    round: u32,
    first_round: bool,
    blocked_grants: std::collections::BTreeSet<usize>,
}

enum GrowRoundOutcome {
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
                let update_steady = matches!(proc.update, Update::Steady);
                if proc.lifecycle == Lifecycle::Serving
                    && update_steady
                    && !lock(&proc.switch_host).has_active_reclaim()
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
                proc.grow_in_flight = false;
                proc.grow_retrigger.store(false, Ordering::Release);
                if proc.lifecycle == Lifecycle::Serving && !update_steady {
                    proc.grow = true;
                }
            }
            GrowRoundOutcome::Done => {
                proc.grow_in_flight = false;
                if proc.grow_retrigger.swap(false, Ordering::AcqRel) {
                    proc.grow();
                }
            }
        }
    }
}

/// Releases shrunk KV region segments on the serialized operations thread and reports freed
/// device memory per host.
struct ReleaseShrunkJob {
    schedulers: Vec<Sender<crate::scheduler::Message>>,
    head: crate::storage::client::StorageClient,
    binding: Arc<binding::WeightBinding>,
    region: u8,
    units: u32,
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
struct ExpertsRoomJob {
    front: usize,
    id: u64,
    schedulers: Vec<Sender<crate::scheduler::Message>>,
    head: crate::storage::client::StorageClient,
    binding: Arc<binding::WeightBinding>,
    devices: BTreeMap<[u8; 16], u64>,
    wait: Duration,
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

/// Verifies generation `generation` of graph options `options` in the engine's shadow
/// `sandbox` before the engine prepares it: the sandbox runs its probe suite with the generation
/// within `bound` and judges it under `config`'s bounds (`worker_config.shadow`); a generation it
/// passes is then judged by the controllers of the serving generation's packages, which read the
/// sandbox's metrics as series (the kept side judges the candidate), and its `Model::forward`
/// probe compares the tokens each side chose. Nothing to verify for a generation of the serving
/// options (other probes alone), nor on a peer, whose ranks the scheduler node's sandbox
/// verifies through the member the peer holds. Returns what of the generation went unverified,
/// with the reason: the whole generation for an engine that runs no sandbox (its weights are no
/// checkpoint's, or it computes on no device), which the `Prepared` report states, and the opens
/// of a model the sandbox took to verify it.
///
/// # Errors
///
/// A sandbox that does not start, a candidate it refuses (naming the bounds it failed, the step
/// whose logits differed most and the operator that differed most), faults on or does not
/// compute within its bounds, or one a controller answers the kept side's options for.
fn verify(
    verifier: &Verifier,
    (generation, options): (u64, Option<&generation::Options>),
    replay_batches: Vec<proto::replay::ReplayBatch>,
    bound: Duration,
    (serving, config): (&proto::config::GraphOptions, &proto::config::EngineConfig),
    (probing, store, egress): (
        Option<&crate::probes::Probing>,
        &Arc<crate::stats::Store>,
        &Arc<dyn registry::Egress>,
    ),
) -> Result<Verification> {
    let Some(options) = options else {
        return Ok(Verification::default());
    };
    let sandbox = match verifier {
        Verifier::SchedulerNode => return Ok(Verification::default()),
        Verifier::Here(sandbox) => sandbox.as_ref(),
    };
    let Some(sanitizer) = sandbox else {
        return Ok(Verification {
            admitted: false,
            uncompared: vec![format!(
                "generation {generation}: the engine runs no sanitizer to verify it in"
            )],
            opens: 0,
        });
    };
    if !config.sanitizer.enabled {
        return Ok(Verification {
            admitted: false,
            uncompared: vec![format!(
                "generation {generation}: sanitizer disabled (`sanitizer_config.enabled = false`)"
            )],
            opens: 0,
        });
    }
    let outcome = sanitizer.verify(generation, options.stated.clone(), replay_batches, bound)?;
    let metrics = &outcome.metrics;
    let (worst_step, step_difference) = metrics
        .worst_step
        .as_ref()
        .map_or(("", 0.0), |(_, label, difference)| {
            (label.as_str(), *difference)
        });
    let operator = outcome.operator.as_ref();
    tracing::info!(
        generation,
        verdict = ?outcome.verdict,
        d_max = metrics.d_max,
        d_mean = metrics.d_mean,
        eps_nat_max = metrics.eps_nat_max,
        eps_nat_mean = metrics.eps_nat_mean,
        max_bound = metrics.max_bound,
        mean_bound = metrics.mean_bound,
        poison_tampered_bytes = metrics.poison_tampered_bytes,
        non_finite_rows = metrics.non_finite_rows,
        l_inf = metrics.l_inf,
        l1_mean = metrics.l1_mean,
        rows = metrics.rows,
        flips = metrics.flips,
        draft_mismatches = metrics.draft_mismatches,
        worst_step,
        step_difference,
        operator_calls = operator.map(|check| check.calls),
        operator_max_diff = operator.map(|check| check.largest),
        worst_operator = operator.and_then(|check| check.worst.as_deref()),
        operator_refused = operator.and_then(|check| check.refused.as_deref()),
        forward_ms = outcome.forward_ms,
        "the sanitizer evaluated the candidate generation on real ReplayBuffer traffic"
    );
    agreement(probing, &outcome);

    if let sanitizer::Verdict::Refused(reason) = &outcome.verdict {
        sanitizer.discard(generation);
        let operator = match operator {
            Some(check) => match (&check.refused, &check.worst) {
                (Some(refused), _) => format!(
                    "; offline per-operator diagnostic of {:?} on step {} was refused: {refused}",
                    check.changed, check.step
                ),
                (None, Some(worst)) => format!(
                    "; offline diagnostic: operator {worst} differed most on step {}, by {} over \
                     {} calls",
                    check.step, check.largest, check.calls
                ),
                (None, None) => String::new(),
            },
            None => String::new(),
        };
        bail!(
            "the sanitizer refused generation {generation}: {reason}; replay step {worst_step} \
             differed most, by {step_difference} (d_max={}, max_bound={}, d_mean={}, \
             mean_bound={}, eps_nat_max={}, eps_nat_mean={}, poison_tampered_bytes={}, \
             non_finite_rows={}){operator}",
            metrics.d_max,
            metrics.max_bound,
            metrics.d_mean,
            metrics.mean_bound,
            metrics.eps_nat_max,
            metrics.eps_nat_mean,
            metrics.poison_tampered_bytes,
            metrics.non_finite_rows
        );
    }
    if let Err(error) = judge(serving, config, &outcome, store, egress) {
        sanitizer.discard(generation);
        return Err(error);
    }
    Ok(Verification {
        admitted: matches!(outcome.verdict, sanitizer::Verdict::Admitted),
        uncompared: Vec::new(),
        opens: outcome.opens,
    })
}

/// Resolves the effective [`Numerics`] of a prepared generation.
///
/// When a same-epoch kernel update leaves graph options, KV layout, and the independent drafter
/// weight identity unchanged (`!reshapes && drafter_unchanged`) and the `Sanitizer` actually ran
/// and explicitly admitted numerical equivalence (`admitted && uncompared.is_empty()`), the
/// candidate inherits `serving_numerics` so `Numerics::trial(kept, next) == kept` and neither
/// `Switch` nor `Commit` triggers `Input::Replace` preemptive KV recomputation. Unverified
/// generations, drafter swaps, and reshaped graph options retain `candidate_numerics` for strict
/// trial and prefix-cache isolation.
fn effective_generation_numerics(
    serving_numerics: Numerics,
    candidate_numerics: Numerics,
    admitted: bool,
    uncompared: &[String],
    drafter_unchanged: bool,
    reshapes: bool,
) -> Numerics {
    if admitted && uncompared.is_empty() && drafter_unchanged && !reshapes {
        serving_numerics
    } else {
        candidate_numerics
    }
}

/// Where an engine's generations are verified ([`verify`]).
enum Verifier {
    /// In the engine's own sanitizer: the scheduler node's, which holds every rank of the engine
    /// through its members on the peers' hosts; `None` for an engine that runs none
    /// ([`sanitizer::Sanitizer::supported`]).
    Here(Option<Arc<sanitizer::Sanitizer>>),
    /// By the scheduler node: this engine is a peer.
    SchedulerNode,
}

/// What [`verify`] found of a generation the shadow sandbox did not refuse.
#[derive(Default)]
struct Verification {
    /// Whether the sanitizer actually ran and explicitly returned [`sanitizer::Verdict::Admitted`].
    admitted: bool,
    /// What of the generation went unverified, each with the reason; empty when the sandbox
    /// verified it, or it had nothing to verify.
    uncompared: Vec<String>,
    /// How many times the sanitizer opened a model to verify the generation
    /// ([`sanitizer::VerifyOutcome::opens`]).
    opens: u64,
}

/// Formats a cross-epoch sanitizer refusal identically for both overlapped (`start::start`) and
/// post-start (`MainProcess::succeeded`) epoch update verification paths.
pub(crate) fn format_succession_refusal(
    predecessor: u64,
    metrics: &sanitizer::GateMetrics,
    reason: &str,
    reordered: Option<&str>,
) -> String {
    let (worst_step, step_difference) = metrics
        .worst_step
        .as_ref()
        .map_or(("", 0.0), |(_, label, difference)| {
            (label.as_str(), *difference)
        });
    let layouts = reordered.map_or_else(String::new, |reordered| format!("; {reordered}"));
    format!(
        "the sanitizer refused the epoch update's target against epoch {predecessor}: \
         {reason}; replay step {worst_step} differed most, by {step_difference} \
         (d_max={}, max_bound={}, d_mean={}, mean_bound={}, eps_nat_max={}, \
         eps_nat_mean={}, poison_tampered_bytes={}, non_finite_rows={}){layouts}",
        metrics.d_max,
        metrics.max_bound,
        metrics.d_mean,
        metrics.mean_bound,
        metrics.eps_nat_max,
        metrics.eps_nat_mean,
        metrics.poison_tampered_bytes,
        metrics.non_finite_rows
    )
}

/// Judges a generation the sanitizer passed by the controllers the serving generation's
/// packages of `serving` register, asked as the update prepares with the sanitizer's metrics of
/// `outcome` lent as the series `comparison.*` ([`COMPARISON_SERIES`]): one that answers the
/// kept side's options abandons the generation.
///
/// # Errors
///
/// A module that does not build, a controller runtime that does not open, or a controller that
/// keeps the kept side.
fn judge(
    serving: &proto::config::GraphOptions,
    config: &proto::config::EngineConfig,
    outcome: &sanitizer::VerifyOutcome,
    store: &Arc<crate::stats::Store>,
    egress: &Arc<dyn registry::Egress>,
) -> Result<()> {
    let built = crate::package::module(&serving.builtins)
        .map_err(|error| anyhow::anyhow!("building builtins for controller: {error}"))?;
    let package = serving
        .package
        .as_ref()
        .map(crate::package::module)
        .transpose()
        .map_err(|error| anyhow::anyhow!("building package for controller: {error}"))?;
    let mut host =
        controllers::ControllerHost::open_with(&built, package.as_ref(), store, Arc::clone(egress))
            .map_err(anyhow::Error::msg)?;
    let target = controllers::engine_options(config);
    let mut kept = target.clone();
    kept.extra
        .insert("trial.side".to_owned(), "kept".to_owned());
    let series: BTreeMap<String, controllers::SeriesReadings> = comparison_series(outcome)
        .into_iter()
        .map(|(name, value)| {
            (
                name.to_owned(),
                controllers::SeriesReadings::from_samples(&[value]),
            )
        })
        .collect();
    // The readings are lent as observed now: the phase the controllers judge begins and is
    // read at this instant of the base's clock.
    let now_ns = registry::clock::now();
    let context = controllers::ControllerContext {
        trial: Some(hlse::controller::Trial {
            kept: kept.clone(),
            since: hlse::time::Instant::from_nanos(now_ns),
            phase: hlse::controller::TrialPhase::Preparing,
        }),
        now_ns,
        series,
        ..controllers::ControllerContext::default()
    };
    // Any controller that answers the kept side's options abandons the generation.
    let tuned = host.tune(&target, context, controllers::Asked::Every);
    if let Some(name) = tuned.keeping(&kept) {
        bail!(
            "controller `{name}` abandoned preparation: comparison.max_relative_diff={}",
            outcome.metrics.l_inf
        );
    }
    Ok(())
}

/// The series a preparation's controllers read of the sanitizer's outcome, by name.
const COMPARISON_SERIES: [&str; 8] = [
    "comparison.max_relative_diff",
    "comparison.js_mean",
    "comparison.js_max",
    "comparison.l1_mean",
    "comparison.eps_nat_mean",
    "comparison.eps_nat_max",
    "comparison.max_op_diff",
    "comparison.draft_mismatches",
];

/// The readings of [`COMPARISON_SERIES`] in `outcome`, in order; `comparison.max_op_diff` is
/// zero when no post-rejection offline per-operator diagnostic ran.
fn comparison_series(outcome: &sanitizer::VerifyOutcome) -> [(&'static str, f64); 8] {
    let metrics = &outcome.metrics;
    let values = [
        metrics.l_inf,
        metrics.d_mean,
        metrics.d_max,
        metrics.l1_mean,
        metrics.eps_nat_mean,
        metrics.eps_nat_max,
        outcome.operator.as_ref().map_or(0.0, |check| check.largest),
        metrics.draft_mismatches as f64,
    ];
    std::array::from_fn(|index| (COMPARISON_SERIES[index], values[index]))
}

/// Closes a `Model::forward` probe span of each side of a verified generation, when a probe
/// attaches to it: the tokens the candidate chose at each probe row, with the reference the
/// serving generation chose, which the probe compares (`agreement`).
fn agreement(probing: Option<&crate::probes::Probing>, outcome: &sanitizer::VerifyOutcome) {
    const MODEL_FORWARD: &str = "Model::forward";
    let Some(probing) = probing else {
        return;
    };
    if !probing.attached(MODEL_FORWARD) {
        return;
    }
    let end = registry::clock::now();
    let start = end.saturating_sub(outcome.forward_ms.saturating_mul(1_000_000));
    let function = || hlse::probe::Function::new(MODEL_FORWARD, false);

    let mut reference = registry::Closed::new(function(), start, end, 0);
    reference.tokens = outcome.baseline_chosen.clone();
    reference.candidates = outcome.baseline_candidates.clone();
    let mut candidate = registry::Closed::new(function(), start, end, 0);
    candidate.tokens = outcome.chosen.clone();
    candidate.candidates = outcome.candidates.clone();
    candidate.reference = Some(Box::new(reference));
    probing.close(candidate);
}

#[cfg(test)]
mod tests {
    use super::*;

    fn distinct_numerics(tag: &str) -> Numerics {
        let build = builder::Build::new(tag, "sm_100a", "NVIDIA GB200");
        let kernels = BTreeMap::new();
        Numerics::with_drafter(&build, ("slice", &kernels), None, None)
    }

    #[test]
    fn sanitizer_admitted_same_drafter_kernel_update_inherits_serving_numerics() {
        let serving = distinct_numerics("serving");
        let candidate = distinct_numerics("candidate");
        assert_ne!(serving, candidate);

        // Sanitizer explicitly admitted, empty uncompared, same drafter, no reshape: inherits
        // `serving` so `Numerics::trial(serving, effective) == serving` (zero `Input::Replace`).
        let effective = effective_generation_numerics(serving, candidate, true, &[], true, false);
        assert_eq!(effective, serving);
        assert_eq!(Numerics::trial(serving, effective), serving);

        // Unverified (sanitizer disabled/skipped) keeps strict isolation.
        let unverified = effective_generation_numerics(serving, candidate, false, &[], true, false);
        assert_eq!(unverified, candidate);
        assert_ne!(Numerics::trial(serving, unverified), serving);

        // Any non-empty `uncompared` reason keeps strict isolation.
        let skipped = effective_generation_numerics(
            serving,
            candidate,
            true,
            &["generation 2: skipped".to_owned()],
            true,
            false,
        );
        assert_eq!(skipped, candidate);

        // Independent drafter change keeps strict isolation even if admitted.
        let new_drafter =
            effective_generation_numerics(serving, candidate, true, &[], false, false);
        assert_eq!(new_drafter, candidate);
        assert_ne!(Numerics::trial(serving, new_drafter), serving);

        // Reshaped graph options / layout keeps strict isolation even if admitted.
        let reshaped = effective_generation_numerics(serving, candidate, true, &[], true, true);
        assert_eq!(reshaped, candidate);
        assert_ne!(Numerics::trial(serving, reshaped), serving);
    }
}

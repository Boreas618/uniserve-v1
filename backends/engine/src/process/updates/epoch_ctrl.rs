//! Control-thread handlers for epoch startup, parking, promotion, drain, shrink, KV growth,
//! Storage Server reclaim signals, dual-arena expansion, and expert room reclamation.

use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::time::Instant;

use anyhow::Result;
use crossbeam_channel::Receiver;
use service::lock;

use super::jobs::{
    DrainStartJob, DrainWaitJob, ExpertsRoomJob, GrowRoundJob, OpenAdmissionJob, ReadyPromotionJob,
    ReleaseShrunkJob, SanitizeSuccessionJob, SuspendGraphsJob, settle_retired_predecessor,
};
use super::verify::format_succession_refusal;
use super::{epoch, operations};
use crate::executor::messages::RankOperation;
use crate::process::control::jobs::{Job, Lane, SilentJob};
use crate::process::control::lifecycle::{self, Lifecycle, Update};
use crate::process::control::{Input, MainProcess, state_shared_memory};
use crate::process::sanitizer;
use crate::process::topology::ranks;
use crate::process::topology::start::Engine;

/// Outcome of a refused cross-epoch sanitizer succession check.
///
/// Numerical or functional refusals (`poison_tampered_bytes == 0`) are non-sticky so only the
/// candidate slot tears down while the serving predecessor continues inside `EngineHost`.
/// Bystander poison memory tampering (`poison_tampered_bytes > 0`) escalates to a sticky fault.
pub(super) struct SuccessionRefusal {
    pub(super) reason: String,
    pub(super) sticky_fault: bool,
}

/// Fire-and-forget detached job executing GPU switch reclaim off `Lane::Serial` so disjoint
/// GPU/region groups reclaim concurrently without blocking serial storage jobs or each other.
struct ReclaimJob<F>(F);

impl<F: FnOnce() + Send + 'static> Job for ReclaimJob<F> {
    type Output = ();
    const NOTIFY: bool = false;

    fn lane(&self) -> Lane {
        Lane::Detached("reclaim")
    }

    fn run(self) {
        (self.0)();
    }

    fn finish((): (), _proc: &mut MainProcess) {}
}

impl MainProcess {
    /// Handles an unsolicited Storage Server `Event::Reclaim { gpu, bytes }` on a detached
    /// reclaim worker without blocking the control thread or `Lane::Serial`.
    fn on_reclaim(&mut self, gpu: [u8; 16], bytes: u64) {
        let Some(engine) = self.engine.as_ref() else {
            return;
        };
        let Some(head) = engine.execution.head.clone() else {
            return;
        };
        if !lock(&self.storage.switch_host).enqueue_reclaim(gpu, bytes) {
            return;
        }
        let schedulers = engine.inboxes();
        let binding = Arc::clone(&engine.execution.binding);
        let switch_host = Arc::clone(&self.storage.switch_host);
        let config = self.launch.engine_config.clone();
        self.dispatch(ReclaimJob(move || {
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

    /// Handles an unsolicited Storage Server `Event::LiftReclaim { gpu }`: cancels only the
    /// scheduler bounds whose owning GPUs are all lifted (never disturbing sibling GPUs still
    /// actively reclaiming disjoint regions), then queues KV regrow and temporary host detach on
    /// the serial operations thread.
    fn on_lift_reclaim(&mut self, gpu: [u8; 16]) {
        let (lift_gen, cancelled_regions, all_clear) =
            lock(&self.storage.switch_host).clear_pending_with_regions(gpu);
        let Some(engine) = self.engine.as_ref() else {
            return;
        };
        if all_clear {
            for scheduler in &engine.schedulers.threads {
                let _ = scheduler
                    .inbox
                    .send(crate::scheduler::Message::LiftBound(None));
            }
        } else {
            for region in cancelled_regions {
                for scheduler in &engine.schedulers.threads {
                    let _ = scheduler
                        .inbox
                        .send(crate::scheduler::Message::LiftBound(Some(region)));
                }
            }
        }
        // While a generation update is in flight (`Prepare`/`Prepared`/`Trial`/`Committing`),
        // old and new generation graphs coexist and `grow_after_update()` will regrow the KV
        // cache and detach temporary host regions once the superseded generation actually drops.
        if self.generations.update != Update::Steady {
            return;
        }
        let Some(head) = engine.execution.head.clone() else {
            return;
        };
        let schedulers = engine.inboxes();
        let binding = Arc::clone(&engine.execution.binding);
        let switch_host = Arc::clone(&self.storage.switch_host);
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
        for (rank, worker) in engine.execution.workers.iter().enumerate() {
            let inbox = self.inbox.0.clone();
            let faulted: crate::worker::completion::Waker = Arc::new(move || {
                let _ = inbox.send(Input::Faulted(rank));
            });
            worker.on_fault(&faulted);
        }
        *lock(&self.storage.relist_predecessor) =
            lock(&engine.transition.relist_predecessor).take();
        if let Some(head) = engine.execution.head.as_ref() {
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
                Ok(watch) => self.storage.reclaim_watch = Some(watch),
                Err(error) => {
                    tracing::warn!(%error, "starting head reclaim watcher failed");
                }
            }
            // Subscribe to unsolicited `Event::Reclaim` / `Event::LiftReclaim` signals relayed
            // from each peer host's local Storage Server over its peer link. Hold a `Weak`
            // reference to `engine.execution.binding` because `WeightBinding` owns `Arc<Remote>` — a strong
            // `Arc` here would form a permanent `WeightBinding <-> Remote` reference cycle and
            // leak every retired multi-host epoch's GPU storage inside a shared `EngineHost`.
            for remote in &engine.peers.remotes {
                let control = self.jobs.control();
                let binding = Arc::downgrade(&engine.execution.binding);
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
        } else if let (Some(peer_hosts), Some(upstream)) = (
            engine.peers.peer_hosts.as_ref(),
            engine.peers.upstream.as_ref(),
        ) {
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
                Ok(watch) => self.storage.reclaim_watch = Some(watch),
                Err(error) => {
                    tracing::warn!(%error, "starting peer head reclaim watcher failed");
                }
            }
        }
        let early_sanitized = engine.transition.early_sanitizer.take();
        self.services
            .handlers
            .set_probing(engine.observability.probing.clone());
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
            self.sanitizer.handle = Some(sanitizer);
            return self.sanitized(Ok(Some(succession)));
        }

        // Create the lightweight on-demand sanitizer handle pinned to Gen 0 `self.generations.options`.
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
        if let (Some(predecessor), Some(sanitizer)) = (predecessor, self.sanitizer.handle.clone()) {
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
                .is_some_and(|engine| engine.peers.upstream.is_none())
        {
            self.sanitizer.succession_uncompared = vec![format!(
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
    pub(in crate::process) fn sanitized(
        &mut self,
        sanitized: Result<Option<sanitizer::Succession>>,
    ) {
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
                if let Err(refusal) = self.succeeded(predecessor, succession) {
                    let fault = lifecycle::fault(
                        proto::process::FaultKind::Start,
                        refusal.reason.clone(),
                        None,
                    );
                    if refusal.sticky_fault {
                        return self.fail_sticky(refusal.reason, fault);
                    }
                    return self.fail(refusal.reason, fault);
                }
            }
            (Ok(_), _) => {}
        }
        if self.lifecycle == Lifecycle::Starting {
            if let Some(sanitizer) = &self.sanitizer.handle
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
    /// Returns [`SuccessionRefusal`] when the sanitizer refuses the candidate target. Numerical
    /// or functional refusals (`poison_tampered_bytes == 0`) are non-sticky so only the candidate
    /// slot tears down while the serving predecessor continues uninterrupted inside `EngineHost`;
    /// bystander poison memory tampering (`poison_tampered_bytes > 0`) escalates to a sticky fault
    /// because the candidate already ran warmup kernels inside the same host process.
    pub(super) fn succeeded(
        &mut self,
        predecessor: u64,
        succession: sanitizer::Succession,
    ) -> std::result::Result<(), SuccessionRefusal> {
        let (metrics, verdict, reordered) = match succession {
            sanitizer::Succession::Uncompared(reason) => {
                tracing::warn!(
                    predecessor,
                    reason,
                    "the sanitizer did not compare the epoch update's target with its predecessor"
                );
                self.sanitizer.succession_uncompared =
                    vec![format!("epoch {predecessor}: {reason}")];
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
            sanitizer::Verdict::Refused(reason) => Err(SuccessionRefusal {
                reason: format_succession_refusal(
                    predecessor,
                    &metrics,
                    &reason,
                    reordered.as_deref(),
                ),
                sticky_fault: metrics.poison_tampered_bytes > 0,
            }),
            sanitizer::Verdict::Admitted => Ok(()),
        }
    }

    /// The start ended, the shadow sandbox with it: the engine parks, or opens admission.
    pub(super) fn start_ended(&mut self) {
        if !self.launch.parked() {
            return self.open_admission();
        }
        // A standby gives its graph pools' storage back while it parks, as its failure domain
        // resolved.
        if self.launch.standby_storage == proto::request::StandbyStorage::Suspended
            && let Some(engine) = self.engine.as_ref()
        {
            return self.dispatch(SuspendGraphsJob {
                binding: Arc::clone(&engine.execution.binding),
            });
        }
        // An epoch update's target is readied before it parks: everything its promotion would
        // do that does not wait for its predecessor's drain, so the promotion only resizes its
        // regions and admits. On the session's head only; a peer's ranks are readied over their
        // links.
        if ranks::beside(&self.launch).is_some()
            && let Some(engine) = self.engine.as_ref()
            && let Some(head) = engine.execution.head.clone()
        {
            return self.dispatch(ReadyPromotionJob {
                schedulers: engine.inboxes(),
                head,
                binding: Arc::clone(&engine.execution.binding),
                epoch: self.launch.epoch,
                shares_regions: engine.transition.shares_regions,
                switch_host: Arc::clone(&self.storage.switch_host),
                config: self.launch.engine_config.clone(),
            });
        }
        self.park();
    }

    /// The target was readied for its promotion ([`epoch::ready_promotion`]): it parks. A failure
    /// to ready it fails the start, as a failure of its settle does.
    pub(super) fn readied(&mut self, readied: Result<epoch::Opening>) {
        match readied {
            Ok(opening) => {
                tracing::info!(
                    reserve_ms = opening.reserve_ms,
                    growth_ms = opening.growth_ms,
                    precopy_ms = opening.precopy_ms,
                    "the target was readied for its promotion before it parks"
                );
                self.storage.readied = Some(opening);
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
    pub(super) fn park(&mut self) {
        self.lifecycle = lifecycle::started(true);
        self.sync_cold_capture_idle();
        self.announce(true);
        let shares = self
            .engine
            .as_ref()
            .and_then(|engine| engine.transition.shares_regions);
        let uncompared = std::mem::take(&mut self.sanitizer.succession_uncompared);
        self.report(lifecycle::parked(
            self.launch.engine,
            self.generations.generation,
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
    pub(super) fn open_admission(&mut self) {
        let Some(engine) = self.engine.as_ref() else {
            return;
        };
        let schedulers = engine.inboxes();
        let head = engine.execution.head.clone();
        let binding = Arc::clone(&engine.execution.binding);
        // A start readied before it parked is promoted once with what readying did; any later
        // promotion (a rollback's, of the engine a drain parked) does all of it again.
        let readied = self.storage.readied.take().is_some();
        let promoted = Instant::now();
        self.storage.promoted = Some(promoted);
        self.dispatch(OpenAdmissionJob {
            schedulers,
            head,
            binding,
            readied,
            promoted,
        });
    }

    pub(super) fn opened(&mut self, opened: Result<epoch::Opening>) {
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

        if !self.requests.warmed {
            self.warm_up();
            self.requests.warmed = true;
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
        if let Some(promoted) = self.storage.promoted.take() {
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
        self.report(lifecycle::serving(
            self.launch.engine,
            self.generations.generation,
        ));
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
            .and_then(|engine| engine.transition.shares_regions)
            == Some(true)
            && let Ok((schedulers, head, binding)) = self.segment_parts()
        {
            let switch_host = Arc::clone(&self.storage.switch_host);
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
        if lock(&self.storage.relist_predecessor).is_some()
            && let Ok((schedulers, head, binding)) = self.segment_parts()
        {
            let relist = Arc::clone(&self.storage.relist_predecessor);
            let switch_host = Arc::clone(&self.storage.switch_host);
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
        if self.sanitizer.handle.is_none()
            && self.engine.as_ref().is_some_and(|engine| {
                engine.peers.upstream.is_none()
                    && engine
                        .schedulers
                        .bounds
                        .capacities
                        .iter()
                        .any(|(_, capacity)| capacity.serves_tokens())
            })
            && sanitizer::Sanitizer::supported(&self.launch)
            && let Some(storage) = self.storage.launch.clone()
        {
            // An engine whose ranks span hosts starts each sanitizer's members through its peers.
            let members = self
                .engine
                .as_ref()
                .filter(|engine| engine.execution.binding.has_peers())
                .map(|engine| {
                    Arc::clone(&engine.execution.binding) as Arc<dyn sanitizer::MemberHosts>
                });
            let sanitizer =
                if self.lifecycle == Lifecycle::Starting && ranks::beside(&self.launch).is_some() {
                    let handle = sanitizer::Sanitizer::for_start(
                        self.launch.clone(),
                        storage,
                        self.generations.options.clone(),
                        members,
                        hlse_core::sanitizer::StartKind::EpochTarget {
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
                        self.generations.options.clone(),
                        members,
                    )
                };
            self.sanitizer.handle = Some(sanitizer);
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
            .and_then(|engine| Some((engine, engine.execution.head.clone()?)))
        else {
            return;
        };
        let Some(inbox) = engine
            .schedulers
            .threads
            .get(scheduler)
            .map(|s| s.inbox.clone())
        else {
            return;
        };
        let binding = Arc::clone(&engine.execution.binding);
        let switch_host = Arc::clone(&self.storage.switch_host);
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

    /// `Drain`: every scheduler admits nothing more and steps its requests in flight until each
    /// ends by itself or the deadline ends it as migratable; an update no switch took is
    /// discarded. The drain begins on the operations thread, behind every job accepted before it
    /// that pauses the schedulers, whose `Resume` would end it; a thread of its own then awaits
    /// every scheduler's reply and queues the drain's end on the operations thread, behind the
    /// releases of the `Shrunk`s that preceded it.
    pub(super) fn drain(&mut self, drain: proto::process::Drain) {
        match lifecycle::drain(&mut self.lifecycle, drain.epoch) {
            Ok(true) => {}
            Ok(false) => return,
            Err(report) => return self.report(report),
        }
        self.sync_cold_capture_idle();
        if let Some(generation) = lifecycle::discarded_by_drain(&mut self.generations.update) {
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
        if lock(&self.storage.switch_host).clear_all_pending() {
            for scheduler in &engine.schedulers.threads {
                let _ = scheduler
                    .inbox
                    .send(crate::scheduler::Message::LiftBound(None));
            }
        }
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
        let head = engine.execution.head.clone();
        let binding = Arc::clone(&engine.execution.binding);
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
    pub(super) fn draining(&mut self, epoch: u64, replies: Result<Vec<Receiver<()>>>) {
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

    pub(super) fn drained(&mut self, epoch: u64) {
        if !matches!(self.lifecycle, Lifecycle::Draining { .. }) {
            return;
        }
        let serves_again = lifecycle::drained(&mut self.lifecycle, &mut self.storage.grow);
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
            .and_then(|engine| Some((engine, engine.execution.head.clone()?)))
        else {
            return;
        };
        let schedulers = engine.inboxes();
        let binding = Arc::clone(&engine.execution.binding);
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
    pub(super) fn grow(&mut self) {
        if !lifecycle::grow(self.lifecycle, &mut self.storage.grow) {
            return;
        }
        if !matches!(self.generations.update, Update::Steady) {
            // Defer live KV growth while a generation update or sanitizer is active so VMM
            // allocations do not contend with co-resident graph capture or replay; `grow_after_update`
            // resumes automatically once `self.generations.update` returns to `Update::Steady`.
            self.storage.grow = true;
            return;
        }
        // `Command::Grow` arrives when a failed target epoch rolls back or a predecessor retires
        // and the serving epoch reclaims full GPU headroom. Cancel any active/queued SwitchReclaim
        // immediately on the control thread and lift scheduler bounds so an in-flight `reclaim_gpu`
        // aborts before attaching temporary host storage, offloading, or blocking Pass 2 — and so
        // `GrowRoundJob` sees `active_gpus` empty and detaches any temporary switch host regions.
        if lock(&self.storage.switch_host).clear_all_pending()
            && let Some(engine) = self.engine.as_ref()
        {
            for scheduler in &engine.schedulers.threads {
                let _ = scheduler
                    .inbox
                    .send(crate::scheduler::Message::LiftBound(None));
            }
        }
        if self.storage.grow_in_flight {
            self.storage.grow_retrigger.store(true, Ordering::Release);
            return;
        }
        let (schedulers, head, binding) = match self.segment_parts() {
            Ok(parts) => parts,
            Err(error) => {
                tracing::warn!(error = %format!("{error:#}"), "a grow changes nothing");
                return;
            }
        };
        self.storage.grow_in_flight = true;
        self.storage.grow_retrigger.store(false, Ordering::Release);
        let relist = Arc::clone(&self.storage.relist_predecessor);
        let switch_host = Arc::clone(&self.storage.switch_host);
        let grow_retrigger = Arc::clone(&self.storage.grow_retrigger);
        let transfers = self
            .engine
            .as_ref()
            .map(|engine| Arc::clone(&engine.transition.transfers));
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
    pub(super) fn grow_kept(&mut self) {
        if std::mem::take(&mut self.storage.grow) {
            self.grow();
        }
    }

    /// Shrinks KV tail segments if `PrepareExperts` reported pending allocations, then starts
    /// experts on every rank.
    pub(in crate::process) fn start_experts(&mut self, front: usize, id: u64) {
        let devices = std::mem::take(&mut self.storage.prepared_experts);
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

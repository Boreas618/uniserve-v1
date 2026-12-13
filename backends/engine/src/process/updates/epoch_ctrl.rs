//! Control-thread handlers for epoch startup, parking, promotion, drain, shrink, KV growth,
//! Storage Server reclaim signals, dual-arena expansion, and expert room reclamation.

use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::time::Instant;

use anyhow::Result;
use crossbeam_channel::Receiver;
use hlse_core::epoch::{EpochInput, EpochOutput, GrowKind};
use service::lock;

use super::jobs::{GrowState, dispatch_grow_round, settle_retired_predecessor};

/// Trigger entering the single incremental KV-cache growth state machine ([`EpochLoop::request_grow`]).
pub(in crate::process) enum GrowTrigger {
    /// `Command::Grow`, `Promote { grow }`, post-update, or kept growth: cancels stale reclaim
    /// bounds and detaches switch-time host regions before growing.
    Epoch,
    /// `Event::LiftReclaim` finished detaching switch-time host regions on a solo GPU: joins the
    /// growth state machine without disturbing sibling GPUs.
    ReclaimLifted,
    /// Admin `ResizeCache { Grow }` expecting an `Operated` reply on `(front, id)` once growth
    /// completes; respects active update and reclaim isolation.
    Operated { front: usize, id: u64 },
}
use super::verify::format_succession_refusal;
use super::{epoch, operations};
use crate::executor::messages::RankOperation;
use crate::process::control::jobs::{FnJob, Lane, SilentJob};
use crate::process::control::lifecycle::{self, Lifecycle};
use crate::process::control::{EpochLoop, Input, state_shared_memory};
use crate::process::sanitizer;
use crate::process::topology::ranks;
use crate::process::topology::start::Engine;

/// Outcome of a refused cross-epoch sanitizer succession check.
///
/// Numerical or functional refusals (`poison_tampered_bytes == 0`) are non-sticky so only the
/// candidate epoch tears down while the serving predecessor continues inside the resident process.
/// Bystander poison memory tampering (`poison_tampered_bytes > 0`) escalates to a sticky fault.
pub(super) struct SuccessionRefusal {
    pub(super) reason: String,
    pub(super) sticky_fault: bool,
}

/// An idle scheduler can give back step pages even while its lent KV blocks
/// are still in use. Only the final acknowledgement permits parking the epoch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DrainPoint {
    Idle,
    Finished,
}

impl EpochLoop {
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
        self.dispatch(FnJob::new(
            Lane::Detached("reclaim"),
            move |background| {
                let result = operations::reclaim::reclaim_queued_gpu(
                    background,
                    &schedulers,
                    &head,
                    &binding,
                    &switch_host,
                    &config,
                    gpu,
                );
                if let Err(error) = &result
                    && !crate::error::has_partial_unmap(error)
                {
                    if crate::process::control::host::epoch_shutting_down() {
                        tracing::debug!(
                            gpu = %platform::DeviceUuid(gpu),
                            bytes,
                            error = %format!("{error:#}"),
                            "Storage Server GPU reclaim unwound during epoch shutdown"
                        );
                        return Ok(());
                    }
                    // A failed pass says nothing about what the epoch could still give back, so
                    // it is reported as a failure with its cause, never as an exhausted epoch.
                    let reason = format!("{error:#}");
                    tracing::error!(
                        gpu = %platform::DeviceUuid(gpu),
                        bytes,
                        %reason,
                        "handling Storage Server GPU reclaim failed"
                    );
                    if let Err(report) =
                        operations::reclaim::report_reclaim_failed(&head, &binding, gpu, &reason)
                    {
                        tracing::warn!(
                            gpu = %platform::DeviceUuid(gpu),
                            error = %report,
                            "reporting the failed GPU reclaim to the Storage Server failed"
                        );
                    }
                }
                result
            },
            move |result, proc: &mut EpochLoop, _| {
                if let Err(error) = result
                    && crate::error::has_partial_unmap(&error)
                {
                    let reason = format!(
                        "partial VMM unmap divergence during GPU reclaim on {}: {error:#}",
                        platform::DeviceUuid(gpu)
                    );
                    tracing::error!(gpu = %platform::DeviceUuid(gpu), bytes, %reason);
                    proc.fail(
                        reason.clone(),
                        lifecycle::fault(proto::process::FaultKind::Release, reason, None),
                    );
                }
            },
        ));
    }

    /// Ends the switch for the switch-time host regions this epoch attached, while it keeps
    /// serving: they take no more stores and are detached once the requests that hit their
    /// blocks loaded them back (`operations::reclaim::close_switch_hosts`). The close waits for
    /// the schedulers' answers, so it runs on a detached worker.
    pub(super) fn close_switch_hosts(&mut self) {
        if !lock(&self.storage.switch_host).has_attached_hosts() {
            return;
        }
        let Ok((schedulers, head, binding)) = self.segment_parts() else {
            return;
        };
        let switch_host = Arc::clone(&self.storage.switch_host);

        self.dispatch(FnJob::new(
            Lane::Detached("close-host"),
            move |_| {
                operations::reclaim::close_switch_hosts(&schedulers, &head, &binding, &switch_host)
            },
            |result, _proc: &mut EpochLoop, _| {
                if let Err(error) = result {
                    tracing::warn!(
                        %error,
                        "closing switch-time host regions after the switch failed"
                    );
                }
            },
        ));
    }

    /// Handles an unsolicited Storage Server `Event::LiftReclaim { gpu }`: cancels only the
    /// scheduler bounds whose owning GPUs are all lifted (never disturbing sibling GPUs still
    /// actively reclaiming disjoint regions), then, for an engine that serves, queues KV regrow
    /// and temporary host detach on the serial operations thread. An engine that starts, is
    /// parked or drains keeps the growth for its promotion.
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
        // An engine that does not serve regrows nothing. A draining engine's regions shrink and
        // its request slots' step pages go to the epoch that takes its requests: mapping them
        // again takes back what the drain gave, and raises this process's storage on GPUs the
        // other epoch fills, a raise that waits on the operations thread for memory only this
        // engine's own release frees, with a rollback's promotion queued behind it. The growth
        // is kept for the promotion that makes the engine serve again, which closes the
        // switch-time host regions too.
        if !matches!(
            self.step_control(EpochInput::ReclaimLifted).as_slice(),
            [EpochOutput::DispatchLiftReclaim]
        ) {
            return;
        }
        let Some(engine) = self.engine.as_ref() else {
            return;
        };
        let Some(head) = engine.execution.head.clone() else {
            return;
        };
        let schedulers = engine.inboxes();
        let binding = Arc::clone(&engine.execution.binding);
        let switch_host = Arc::clone(&self.storage.switch_host);
        self.dispatch(FnJob::new(
            Lane::Serial,
            move |background| match operations::reclaim::lift_reclaim(
                background,
                &schedulers,
                &head,
                &binding,
                &switch_host,
                gpu,
                lift_gen,
            ) {
                Ok(should_grow) => should_grow,
                Err(error) => {
                    tracing::warn!(
                        gpu = %platform::DeviceUuid(gpu),
                        %error,
                        "lifting GPU reclaim failed"
                    );
                    false
                }
            },
            |should_grow, proc, _| {
                if should_grow {
                    proc.close_switch_hosts();
                    proc.request_grow(GrowTrigger::ReclaimLifted);
                }
            },
        ));
    }

    /// The start ended: the engine is installed, and parks or opens admission.
    pub(in crate::process) fn started(&mut self, started: Result<Engine>) {
        self.start_cancel_tx = None;
        self.telemetry.next_start_progress = None;
        let mut engine = match started {
            Ok(engine) => engine,
            Err(error) => {
                if error
                    .downcast_ref::<crate::process::topology::start::StartupCleanupError>()
                    .is_some()
                {
                    self.sticky_fault = true;
                }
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
        let relist_predecessor = engine.transition.relist_predecessor.take();
        if let Some(head) = engine.execution.head.as_ref() {
            let control = self.jobs.control();
            match operations::reclaim::ReclaimWatch::start(head, move |_, signal| {
                let _ = control.post(move |proc, _| match signal {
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
            // reference to `engine.execution.binding` because `WeightBinding` owns `Arc<Remote>` —
            // a strong `Arc` here would form a permanent `WeightBinding <-> Remote` reference cycle
            // and leak every retired multi-host epoch's GPU storage inside a resident process.
            for remote in &engine.peers.remotes {
                let control = self.jobs.control();
                let binding = Arc::downgrade(&engine.execution.binding);
                let remote_rank = remote.rank();
                remote.on_reclaim(move |signal| match signal {
                    crate::executor::messages::PeerReclaim::Reclaim { gpu, bytes } => {
                        if let Some(binding) = binding.upgrade() {
                            binding.record_peer_gpu(remote_rank, gpu);
                        }
                        let _ = control.post(move |proc, _| proc.on_reclaim(gpu, bytes));
                    }
                    crate::executor::messages::PeerReclaim::LiftReclaim { gpu } => {
                        if let Some(binding) = binding.upgrade() {
                            binding.record_peer_gpu(remote_rank, gpu);
                        }
                        let _ = control.post(move |proc, _| proc.on_lift_reclaim(gpu));
                    }
                });
                // The member a peer holds of this epoch's sanitizer books storage outside every
                // quota that its host's free bytes hold only once the epoch's KV cache gives
                // back its tail, and only this node releases the epoch's segments. The peer asks
                // over its link; the epoch's own reclaim pass makes the room among the devices'
                // free bytes, as for this node's sanitizer (`sanitizer_room`), and the ask is
                // answered with the outcome. An ask the control thread no longer takes is
                // dropped, which refuses it.
                let control = self.jobs.control();
                remote.on_room_ask(move |ask| {
                    let _ = control.post(move |proc, _| {
                        let needed = ask.needed.clone();
                        proc.own_room(
                            (needed, crate::storage::capacity::Bound::Device),
                            move |made| ask.answer(made.map_err(|error| format!("{error:#}"))),
                        );
                    });
                });
            }
        } else if let (Some(peer_hosts), Some(upstream)) = (
            engine.peers.peer_hosts.as_ref(),
            engine.peers.upstream.as_ref(),
        ) {
            // On a multi-host peer, watch this host's local Storage Server head connection. On
            // `Event::Reclaim`, release parked local `SlabPool` free slabs on `gpu` FIRST (zero
            // KV eviction when parked slabs cover `bytes`) and only forward any residual shortfall
            // to the scheduler node over the peer link. Hold a `Weak` reference to `binding` so
            // the reclaim watcher thread never retains a retired epoch's storage.
            let notify = upstream.reclaim_notifier();
            let peer_binding = Arc::downgrade(&engine.execution.binding);
            let peer_head = peer_hosts.clone();
            match operations::reclaim::ReclaimWatch::start(peer_hosts, move |background, signal| {
                let peer_signal = match signal {
                    operations::reclaim::ReclaimSignal::Reclaim { gpu, bytes } => {
                        let freed = peer_binding.upgrade().map_or(0, |binding| {
                            binding.release_free_slabs_for_gpu(background, gpu, bytes)
                        });
                        if bytes > 0 && freed >= bytes {
                            if let Err(error) = peer_head.reclaimed(gpu, false) {
                                tracing::warn!(
                                    gpu = %platform::DeviceUuid(gpu),
                                    %error,
                                    "reporting peer SlabPool-only reclaim outcome failed"
                                );
                            }
                            return;
                        }
                        crate::executor::messages::PeerReclaim::Reclaim {
                            gpu,
                            bytes: bytes.saturating_sub(freed),
                        }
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
        // Restore daemon-persisted `Schedule` and `Allocator` soft state into every scheduler
        // before the new epoch announces `Parked` or `Serving` and before any request steps.
        if !self.launch.policy_states.is_empty() {
            let scheduler_states: Vec<proto::config::PolicyState> = self
                .launch
                .policy_states
                .iter()
                .filter(|policy| {
                    matches!(
                        registry::PolicyKind::from_interface(&policy.interface),
                        Some(registry::PolicyKind::Schedule | registry::PolicyKind::Allocator)
                    ) && !policy.state.is_empty()
                })
                .cloned()
                .collect();
            if !scheduler_states.is_empty()
                && let Err(error) = epoch::ask(&engine.inboxes(), |reply| {
                    crate::scheduler::Message::RestorePolicies(scheduler_states.clone(), reply)
                })
            {
                // The engine owns running workers. Leave it with the epoch so
                // the normal failed-start teardown can retire them.
                self.engine = Some(engine);
                if let Some((sanitizer, _)) = early_sanitized {
                    sanitizer.close();
                }
                let reason = format!("restoring scheduler policies: {error:#}");
                let fault =
                    lifecycle::fault(proto::process::FaultKind::Start, reason.clone(), None);
                return self.fail(reason, fault);
            }
        }
        // Multi-scheduler deployments route by the leader's cache view, which the schedulers'
        // per-step cache deltas feed from their first step on.
        if self.cache_reporting {
            for inbox in engine.inboxes() {
                let _ = inbox.send(crate::scheduler::Message::SetCacheReporting(true));
            }
        }
        self.engine = Some(engine);
        // The start formed every communicator of the epoch, those the packages open included.
        state_shared_memory();
        // An engine that failed while it started is left as it is when the control thread ends.
        if !matches!(
            self.step_control(EpochInput::EngineStarted { relist_predecessor })
                .as_slice(),
            [EpochOutput::StartAccepted]
        ) {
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
        if let (Some(predecessor), Some(sanitizer)) = (predecessor, self.sanitizer.handle.clone()) {
            return self.dispatch(FnJob::new(
                Lane::Serial,
                move |_| sanitizer.succeed(predecessor).map(Some),
                |sanitized, proc: &mut EpochLoop, _| proc.sanitized(sanitized),
            ));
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
        let target =
            ranks::beside(&self.launch).filter(|_| self.control.lifecycle() == Lifecycle::Starting);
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
        if self.control.lifecycle() == Lifecycle::Starting {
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
    /// epoch tears down while the serving predecessor continues uninterrupted inside the resident
    /// process; bystander poison memory tampering (`poison_tampered_bytes > 0`) escalates to a
    /// sticky fault because the candidate already ran warmup kernels inside the same host process.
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
            calibration = metrics.calibration().as_deref().unwrap_or("no bound calibrated"),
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
            sanitizer::Verdict::Refused(reason) => {
                metrics.log_refusal_diagnostics(&format!("epoch succession against {predecessor}"));
                Err(SuccessionRefusal {
                    reason: format_succession_refusal(
                        predecessor,
                        &metrics,
                        &reason,
                        reordered.as_deref(),
                    ),
                    sticky_fault: metrics.poison_tampered_bytes > 0,
                })
            }
            sanitizer::Verdict::Admitted => {
                self.sanitizer.succession_calibration = super::verify::calibration_sample(&metrics);
                Ok(())
            }
        }
    }

    /// The start ended, the shadow sandbox with it: the engine parks, or opens admission.
    pub(super) fn start_ended(&mut self) {
        if !self.launch.parked() {
            for output in self.step_control(EpochInput::BeginOpenAdmission) {
                if let EpochOutput::OpenAdmission {
                    promote_gen,
                    readied,
                } = output
                {
                    self.dispatch_open_admission(promote_gen, readied);
                }
            }
            return;
        }
        // A standby gives its graph pools' storage back while it parks, as its failure domain
        // resolved.
        if self.launch.standby_storage == proto::request::StandbyStorage::Suspended
            && let Some(engine) = self.engine.as_ref()
        {
            let binding = Arc::clone(&engine.execution.binding);
            return self.dispatch(FnJob::new(
                Lane::Serial,
                move |_| binding.suspend_graphs(),
                |suspended, proc: &mut EpochLoop, _| match suspended {
                    Ok(()) => proc.park(),
                    Err(error) => {
                        let reason = format!("suspending the graph storage: {error}");
                        proc.fail(
                            reason.clone(),
                            lifecycle::fault(proto::process::FaultKind::Start, reason, None),
                        );
                    }
                },
            ));
        }
        // An epoch update's target is readied before it parks: everything its promotion would
        // do that does not wait for its predecessor's drain, so the promotion only resizes its
        // regions and admits. On the session's head only; a peer's ranks are readied over their
        // links.
        if ranks::beside(&self.launch).is_some()
            && let Some(engine) = self.engine.as_ref()
            && let Some(head) = engine.execution.head.clone()
        {
            let schedulers = engine.inboxes();
            let binding = Arc::clone(&engine.execution.binding);
            let epoch = self.launch.epoch;
            return self.dispatch(FnJob::new(
                Lane::Serial,
                move |background| {
                    epoch::ready_promotion(background, &schedulers, &head, &binding, epoch)
                },
                |readied, proc: &mut EpochLoop, _| proc.readied(readied),
            ));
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
                let _ = self.step_control(EpochInput::MarkReadied);
                if !opening.precopied.is_empty()
                    && let Some(source) = &self.launch.predecessor
                {
                    self.storage.precopy = Some(proto::request::wire::Precopy {
                        endpoint: self
                            .storage
                            .launch
                            .as_ref()
                            .and_then(|launch| launch.tcp.clone()),
                        targets: source.precopy_targets.clone(),
                        sources: opening.precopied,
                    });
                }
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
        let generation = match self.step_control(EpochInput::Park).as_slice() {
            [EpochOutput::Parked { generation }] => *generation,
            _ => return,
        };
        self.announce(true);
        let shares = self
            .engine
            .as_ref()
            .and_then(|engine| engine.transition.shares_regions);
        let uncompared = std::mem::take(&mut self.sanitizer.succession_uncompared);
        let calibration = self.sanitizer.succession_calibration.take();
        self.report(lifecycle::parked(
            self.launch.engine,
            generation,
            shares,
            (uncompared, calibration),
        ));
    }

    /// Dispatches `epoch::promote` on the operations thread once [`EpochControl`] authorized
    /// `EpochOutput::OpenAdmission { promote_gen, readied }`.
    pub(super) fn dispatch_open_admission(&mut self, promote_gen: u64, readied: bool) {
        let Some(engine) = self.engine.as_ref() else {
            return;
        };
        let schedulers = engine.inboxes();
        let head = engine.execution.head.clone();
        let binding = Arc::clone(&engine.execution.binding);
        let route = engine.execution.groups.clone();
        let cancel = Arc::clone(&self.cancel);
        let promoted = Instant::now();
        self.storage.promoted = Some(promoted);
        self.dispatch(FnJob::new(
            Lane::Serial,
            move |background| {
                // The operations thread takes the opening after the jobs queued before it.
                let queued_ms = promoted.elapsed().as_secs_f64() * 1e3;
                // Register this epoch's multi-GPU collective leases with the leader daemon before
                // opening scheduler admission so any co-resident draining epoch yields Exclusive
                // mode before the first batch of this epoch enters CUDA submission.
                if let Some(route) = route.as_ref() {
                    route.activate_collective_leases(Some(&cancel))?;
                }
                let opened =
                    epoch::promote(background, &schedulers, head.as_ref(), &binding, readied);
                if let Ok(opening) = &opened {
                    tracing::info!(
                        queued_ms,
                        readied,
                        restore_ms = opening.restore_ms,
                        reserve_ms = opening.reserve_ms,
                        resize_ms = opening.resize_ms,
                        growth_ms = opening.growth_ms,
                        resized_ms = opening.resized_ms,
                        "the promotion's opening, part by part"
                    );
                }
                opened
            },
            move |opened, proc: &mut EpochLoop, _| proc.opened(promote_gen, opened),
        ));
    }

    pub(super) fn opened(&mut self, promote_gen: u64, opened: Result<epoch::Opening>) {
        let ok = opened.is_ok();
        let outputs = self.step_control(EpochInput::AdmissionOpened { promote_gen, ok });
        let (generation, relist_predecessor, has_kept_grow) = match outputs.as_slice() {
            [
                EpochOutput::Serving {
                    generation,
                    relist_predecessor,
                    has_kept_grow,
                },
            ] => (*generation, *relist_predecessor, *has_kept_grow),
            [EpochOutput::OpenAdmissionFailed] => {
                if let Err(error) = opened {
                    let reason = format!("opening admission: {error:#}");
                    self.fail(
                        reason.clone(),
                        lifecycle::fault(proto::process::FaultKind::Promote, reason, None),
                    );
                }
                return;
            }
            _ => return,
        };
        let Ok(opening) = opened else {
            return;
        };

        // A replacement has warmed its runners for the predecessor's workload.
        // A synthetic prefill here would compete with the arriving continuations
        // for pages and could evict the blocks already copied on their behalf.
        if self.launch.predecessor.is_none() && !self.requests.warmed {
            self.warm_up();
            self.requests.warmed = true;
        }
        // Admission opened over the epoch's communicators, whose first collectives may have
        // connected more of NCCL's transports since the start ended.
        state_shared_memory();
        // The epoch launches the online steps from here on: its threads' driver calls no longer
        // wait for a predecessor's.
        if let Some(slack) = crate::process::control::host::EpochContext::current().step_slack {
            slack.stop();
        }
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
        self.report(lifecycle::serving(self.launch.engine, generation));
        // An epoch update ends for this engine once it serves; its predecessor's release follows
        // on the daemon's side, which the next update's line counts.
        self.state_ledger(format!("the start of engine {}", self.launch.engine));
        self.release();
        if has_kept_grow {
            self.grow_kept();
        }
        // When the predecessor lived on another host or already exited before promotion (so no
        // local Storage Server `Grow` notification will fire for its retirement), settle exact
        // solo process storage right away.
        if let Some(predecessor) = relist_predecessor
            && let Ok((schedulers, _head, binding)) = self.segment_parts()
        {
            self.dispatch(FnJob::new(
                Lane::Serial,
                move |background| {
                    settle_retired_predecessor(background, &schedulers, &binding, predecessor)
                },
                move |retired, proc, _| {
                    if retired {
                        let _ = proc.step_control(EpochInput::PredecessorRetired { predecessor });
                    }
                },
            ));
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
            let sanitizer = if self.control.lifecycle() == Lifecycle::Starting
                && ranks::beside(&self.launch).is_some()
            {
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

    /// Handles a scheduler's proactive `Output::ExpandArena { target, donor, units, flight_id }`
    /// on the operations thread (off the scheduler and worker step loops): maps parked free-pool
    /// segments or migrates freed tail segments across the dual-arena frontier in one batched VMM
    /// call.
    pub(in crate::process) fn expand_arena(
        &mut self,
        scheduler: usize,
        target: u8,
        donor: u8,
        units: u32,
        flight_id: crate::scheduler::ExpandFlightId,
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
        self.dispatch(FnJob::new(
            Lane::Serial,
            move |background| {
                let reclaim_active = lock(&switch_host).has_active_reclaim();
                epoch::expand_arena(
                    background,
                    &inbox,
                    &head,
                    &binding,
                    reclaim_active,
                    epoch::ExpandRequest {
                        target,
                        donor,
                        units,
                        flight_id,
                    },
                )
            },
            move |result, proc: &mut EpochLoop, _| {
                if let Err(error) = result {
                    if crate::error::has_partial_unmap(&error) {
                        let reason = format!(
                            "partial VMM unmap divergence during dual-arena expansion \
                             (target={target}, donor={donor}): {error:#}"
                        );
                        tracing::error!(scheduler, target, donor, units, ?flight_id, %reason);
                        proc.fail(
                            reason.clone(),
                            lifecycle::fault(proto::process::FaultKind::Release, reason, None),
                        );
                    } else {
                        tracing::warn!(
                            scheduler,
                            target,
                            donor,
                            units,
                            ?flight_id,
                            error = %format!("{error:#}"),
                            "dual-arena expansion failed"
                        );
                    }
                }
            },
        ));
    }

    /// `Drain`: every scheduler admits nothing more and steps its requests in flight until each
    /// ends by itself or the deadline ends it as migratable; an update no switch took is
    /// discarded. The drain begins on the operations thread, behind every job accepted before it
    /// that pauses the schedulers, whose `Resume` would end it; a thread of its own then awaits
    /// every scheduler's reply and queues the drain's end on the operations thread, behind the
    /// releases of the `Shrunk`s that preceded it.
    pub(super) fn drain(&mut self, drain: proto::process::Drain) {
        let (drain_gen, discarded_generation) = match self
            .step_control(EpochInput::Drain { epoch: drain.epoch })
            .as_slice()
        {
            [
                EpochOutput::StartDrain {
                    drain_gen,
                    discarded_generation,
                    ..
                },
            ] => (*drain_gen, *discarded_generation),
            [EpochOutput::DrainAlreadyInFlight] => return,
            [EpochOutput::AlreadyDrained { epoch }] => {
                return self.report(lifecycle::drained_report(*epoch));
            }
            [EpochOutput::DrainRefused { lifecycle }] => {
                return self.report(lifecycle::drain_refused(*lifecycle));
            }
            _ => return,
        };
        if let Some(generation) = discarded_generation {
            self.discard(generation);
            let reason =
                format!("the engine drained before generation {generation} was switched to");
            self.report(lifecycle::rolled_back(reason));
        }
        // The daemon's client reads this before the first request ends migratable, on the same
        // connection, so a request that moves never finds this engine serving. The requests the
        // gate holds were never admitted, and go back to the daemon for the engine that serves.
        self.announce(false);
        self.hand_back_held();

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
        // The request slots' step pages are private to the epoch and follow its requests: every
        // drain releases them once every scheduler runs nothing, so the epoch that serves next
        // maps its own for the requests it takes over or recomputes, whether or not it shares
        // this epoch's KV regions. An idle scheduler holds no running, waiting or queued request
        // and no batch in flight, so no step addresses the pages again unless a promotion makes
        // the engine serve, and the promotion maps them first. A lent request's state is in its
        // live block by then: the lend settles the slot's ring before the pool takes it, and a
        // scheduler is idle only once every lend it asked was answered. Only the process that
        // owns the epoch's schedulers releases, on every peer too
        // (`DataOperation::ReleaseStepPages`): a peer has no scheduler and would unmap step pages
        // the leader's steps still address.
        let (epoch, shrink) = (drain.epoch, drain.shrink);
        self.dispatch(FnJob::new(
            Lane::Serial,
            move |background| {
                let replies = epoch::drain(&schedulers, deadline, shrink, lend);
                let idle_replies = if replies.is_ok() {
                    let mut waiters = Vec::with_capacity(schedulers.len());
                    let mut ok = true;
                    for inbox in &schedulers {
                        let (reply, replied) = crossbeam_channel::bounded(1);
                        if inbox
                            .send(crate::scheduler::Message::AwaitDrainIdle(reply))
                            .is_err()
                        {
                            ok = false;
                            break;
                        }
                        waiters.push(replied);
                    }
                    ok.then_some(waiters)
                } else {
                    None
                };
                let parked_result = if shrink && let Some(head) = head.as_ref() {
                    epoch::release_parked_dual_segments(background, head, &binding)
                } else {
                    Ok(Vec::new())
                };
                (replies, idle_replies, parked_result)
            },
            move |(replies, idle_replies, parked_result), proc: &mut EpochLoop, _| {
                match parked_result {
                    Ok(parked_freed) => {
                        for (devices, bytes) in parked_freed {
                            proc.report_shrunk(devices, bytes);
                        }
                    }
                    Err(error) if crate::error::has_partial_unmap(&error) => {
                        let reason = format!(
                            "releasing parked dual-arena segments at drain start left partially \
                             unmapped VMM slots: {error:#}"
                        );
                        return proc.fail(
                            reason.clone(),
                            lifecycle::fault(proto::process::FaultKind::Release, reason, None),
                        );
                    }
                    Err(error) => {
                        tracing::warn!(
                            error = %format!("{error:#}"),
                            "releasing parked dual-arena segments at drain start failed"
                        );
                    }
                }
                proc.draining(epoch, drain_gen, replies, idle_replies);
            },
        ));
    }

    /// Reports released device bytes per host (`proto::process::Shrunk`) to the daemon, which has
    /// the engines of the update's other side with ranks on those hosts grow into the freed
    /// quota.
    fn report_shrunk(&mut self, devices: crate::process::topology::binding::Released, bytes: u64) {
        if bytes == 0 {
            return;
        }
        let launch = &self.launch;
        let hosts = epoch::by_host(&launch.engine_config.parallel, &launch.host, devices);
        for (host, devices) in hosts {
            let shrunk = proto::process::Shrunk {
                devices,
                bytes,
                host,
            };
            self.report(lifecycle::report(proto::process::report::Kind::Shrunk(
                shrunk,
            )));
        }
    }

    /// Every scheduler was told to drain, and `replies` arrive once each drained.
    ///
    /// A detached waiter on `idle_replies` fires as soon as every scheduler reaches `running == 0
    /// && in_flight == 0` (even while lent KV blocks still await successor import) and
    /// immediately releases all idle `StepPages` chunks on `Lane::Serial`, settling Storage
    /// Server `Item::Private` and telling the daemon of the bytes each host got back (`Shrunk`),
    /// which the engines of the update's other side on that host grow their own step pages into.
    /// The drain's end releases whatever a failed first release left, before `Drained`. An engine
    /// without schedulers (a peer) releases nothing here.
    pub(super) fn draining(
        &mut self,
        epoch: u64,
        drain_gen: u64,
        replies: Result<Vec<Receiver<()>>>,
        idle_replies: Option<Vec<Receiver<()>>>,
    ) {
        if !self.draining_now(drain_gen) {
            return;
        }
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
        if let Some(idle) = idle_replies.filter(|waiters| !waiters.is_empty()) {
            self.await_drain(epoch, drain_gen, DrainPoint::Idle, idle);
        }
        self.await_drain(epoch, drain_gen, DrainPoint::Finished, replies);
    }

    fn draining_now(&self, generation: u64) -> bool {
        self.control.is_draining_gen(generation) && !self.cancel.is_cancelled()
    }

    fn await_drain(
        &mut self,
        epoch: u64,
        drain_gen: u64,
        point: DrainPoint,
        replies: Vec<Receiver<()>>,
    ) {
        let has_schedulers = !replies.is_empty();
        self.dispatch(FnJob::new(
            Lane::Detached("work"),
            // A resume drops the senders without acknowledging. A stopped scheduler
            // reports its failure through its outputs. Neither event confirms idle.
            move |_| replies.into_iter().all(|reply| matches!(epoch::receive(reply), Ok(Some(())))),
            move |confirmed, proc: &mut EpochLoop, _| {
                if !proc.draining_now(drain_gen) {
                    return;
                }
                if point == DrainPoint::Finished {
                    proc.outputs_sent();
                }
                if !confirmed || !proc.draining_now(drain_gen) {
                    return;
                }
                if !has_schedulers {
                    proc.drained(epoch, drain_gen);
                    return;
                }
                let Some(engine) = proc.engine.as_ref() else {
                    return;
                };
                let binding = Arc::clone(&engine.execution.binding);
                let route = engine.execution.groups.clone();
                let cancel = Arc::clone(&proc.cancel);
                // A rollback queues Resume on this same serial lane, so any release
                // already dispatched finishes before the first resumed step.
                proc.dispatch(FnJob::new(
                    Lane::Serial,
                    move |background| {
                        if cancel.is_cancelled() {
                            return None;
                        }
                        // All schedulers are idle (`running == 0 && in_flight == 0`): release
                        // cluster-wide collective leases immediately so the promoted successor
                        // returns to zero-overhead Exclusive mode.
                        if let Some(route) = route.as_ref() {
                            route.deactivate_collective_leases();
                        }
                        Some(binding.release_step_pages(background))
                    },
                    move |released, proc: &mut EpochLoop, _| {
                        match released {
                            Some(Ok((devices, bytes))) if bytes > 0 && proc.draining_now(drain_gen) => {
                                tracing::info!(
                                    epoch,
                                    drain_gen,
                                    ?point,
                                    bytes,
                                    realtime_ms = crate::profiling::markers::realtime() / 1_000_000,
                                    "released idle step pages during drain"
                                );
                                proc.report_shrunk(devices, bytes);
                            }
                            Some(Err(error)) if error.is_partial_unmap() => {
                                // The mappings have diverged even if a rollback raced
                                // with the release. No subsequent step is safe.
                                let reason = format!(
                                    "partial VMM unmap divergence releasing idle step pages during drain: {error:#}"
                                );
                                tracing::error!(epoch, drain_gen, ?point, %reason);
                                proc.fail(
                                    reason.clone(),
                                    lifecycle::fault(proto::process::FaultKind::Release, reason, None),
                                );
                                return;
                            }
                            Some(Err(error)) => {
                                tracing::warn!(
                                    epoch,
                                    drain_gen,
                                    ?point,
                                    error = %format!("{error:#}"),
                                    "releasing idle step pages during drain failed"
                                );
                            }
                            _ => {}
                        }
                        if point == DrainPoint::Finished {
                            proc.drained(epoch, drain_gen);
                        }
                    },
                ));
            },
        ));
    }

    /// The epoch drained (`drain_gen`): every request left its schedulers. The switch-time host
    /// regions the epoch attached are detached first, and only then is the daemon told: the
    /// daemon answers a drained epoch by retiring it and closing its buffer-pool session, after
    /// which the Storage Server retires the regions itself and refuses a detach that names the
    /// closed session. With no region attached the daemon is told at once.
    pub(super) fn drained(&mut self, epoch: u64, drain_gen: u64) {
        if !self.draining_now(drain_gen) {
            return;
        }
        if let Ok((schedulers, head, binding)) = self.segment_parts() {
            let detach_hosts = lock(&self.storage.switch_host).has_attached_hosts();
            let switch_host = Arc::clone(&self.storage.switch_host);
            self.dispatch(FnJob::new(
                Lane::Serial,
                move |background| {
                    let overflow =
                        epoch::release_overflow_dual_rw(background, &schedulers, &head, &binding);
                    let detached = if detach_hosts {
                        Some(operations::reclaim::detach_switch_hosts(
                            &schedulers,
                            &head,
                            &binding,
                            &switch_host,
                        ))
                    } else {
                        None
                    };
                    (overflow, detached)
                },
                move |(overflow, detached), proc: &mut EpochLoop, _| {
                    match overflow {
                        Ok(releases) => {
                            for (devices, bytes) in releases {
                                proc.report_shrunk(devices, bytes);
                            }
                        }
                        Err(error) => {
                            tracing::warn!(
                                epoch,
                                error = %format!("{error:#}"),
                                "releasing overflow epoch-private kv_rw segments on drain \
                                 completion failed"
                            );
                        }
                    }
                    // The session is still open here, so a refusal is a failure of the detach
                    // itself; the regions it left attached retire with the session.
                    if let Some(Err(error)) = detached {
                        tracing::warn!(
                            epoch,
                            error = %format!("{error:#}"),
                            "detaching switch-time host regions on drain completion failed"
                        );
                    }
                    proc.report_drained(epoch, drain_gen);
                },
            ));
            return;
        }
        self.report_drained(epoch, drain_gen);
    }

    /// Tells the daemon the epoch drained (`drain_gen`), unless a later drain, a promotion or a
    /// cancellation superseded it while its switch-time host regions were detached.
    fn report_drained(&mut self, epoch: u64, drain_gen: u64) {
        if !self.draining_now(drain_gen) {
            return;
        }
        if !matches!(
            self.step_control(EpochInput::Drained { epoch, drain_gen })
                .as_slice(),
            [EpochOutput::Drained { .. }]
        ) {
            return;
        }
        self.metrics();
        self.report(lifecycle::drained_report(epoch));
        self.announce(false);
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
        self.dispatch(FnJob::new(
            Lane::Serial,
            move |background| {
                epoch::release(background, &schedulers, &head, &binding, region, units)
            },
            move |released, proc: &mut EpochLoop, _| match released {
                // One report per host whose quotas the release freed memory in: the daemon has the
                // target engines with ranks there grow into it.
                Ok((devices, bytes)) => {
                    proc.report_shrunk(devices, bytes);
                }
                Err(error) => {
                    let reason = format!("releasing region {region} past unit {units}: {error:#}");
                    proc.fail(
                        reason.clone(),
                        lifecycle::fault(proto::process::FaultKind::Release, reason, None),
                    );
                }
            },
        ));
    }

    /// `Grow`, or a promotion with `grow`: enters the unified growth state machine under
    /// [`GrowTrigger::Epoch`].
    pub(super) fn grow(&mut self) {
        self.request_grow(GrowTrigger::Epoch);
    }

    /// Single entry point into the incremental KV-cache growth state machine for every trigger
    /// (`Command::Grow`, `Promote { grow }`, `Event::LiftReclaim`, and `ResizeCache { Grow }`),
    /// serializing rounds on `Lane::Serial` and preventing concurrent growth paths from
    /// interleaving or bypassing update/reclaim guards.
    pub(in crate::process) fn request_grow(&mut self, trigger: GrowTrigger) {
        let (kind, waiter) = match trigger {
            GrowTrigger::Epoch => (GrowKind::Epoch, None),
            GrowTrigger::ReclaimLifted => (GrowKind::ReclaimLifted, None),
            GrowTrigger::Operated { front, id } => (GrowKind::Operated, Some((front, id))),
        };
        let reclaim_active = lock(&self.storage.switch_host).has_active_reclaim();
        let has_session = self.segment_parts().is_ok();
        let outputs = self.step_control(EpochInput::RequestGrow {
            kind,
            reclaim_active,
            has_session,
        });
        self.apply_grow_outputs(outputs, waiter);
    }

    fn clear_reclaim_for_grow(&mut self) {
        // `Command::Grow` arrives when a failed target epoch rolls back or a predecessor
        // retires and the serving epoch reclaims full GPU headroom. Cancel any active/queued
        // reclaim immediately on the control thread and lift scheduler bounds so an in-flight
        // reclaim aborts before blocking Pass 2.
        if lock(&self.storage.switch_host).clear_all_pending()
            && let Some(engine) = self.engine.as_ref()
        {
            for scheduler in &engine.schedulers.threads {
                let _ = scheduler
                    .inbox
                    .send(crate::scheduler::Message::LiftBound(None));
            }
        }
        self.close_switch_hosts();
    }

    fn apply_grow_outputs(&mut self, outputs: Vec<EpochOutput>, waiter: Option<(usize, u64)>) {
        for output in outputs {
            match output {
                EpochOutput::GrowRefusedDraining => {
                    if let Some((front, id)) = waiter {
                        self.operated(front, id, Err(anyhow::anyhow!(lifecycle::BOUNDARY_REFUSAL)));
                    }
                    return;
                }
                EpochOutput::GrowDeferred { reply_ok } => {
                    if reply_ok && let Some((front, id)) = waiter {
                        self.operated(front, id, Ok(None));
                    }
                    return;
                }
                EpochOutput::GrowNoSession { clear_reclaim } => {
                    if clear_reclaim {
                        self.clear_reclaim_for_grow();
                    }
                    if let Err(error) = self.segment_parts() {
                        if let Some((front, id)) = waiter {
                            self.operated(front, id, Err(error));
                        } else {
                            tracing::warn!(error = %format!("{error:#}"), "a grow changes nothing");
                        }
                    }
                    return;
                }
                EpochOutput::RetriggerGrow {
                    clear_reclaim,
                    retrigger_gen,
                } => {
                    if clear_reclaim {
                        self.clear_reclaim_for_grow();
                    }
                    if let Some(waiter) = waiter {
                        self.storage.growth.next_waiters.push(waiter);
                    }
                    self.storage
                        .growth
                        .retrigger_signal
                        .store(retrigger_gen, Ordering::Release);
                    return;
                }
                EpochOutput::StartGrow {
                    clear_reclaim,
                    relist_predecessor,
                } => {
                    if clear_reclaim {
                        self.clear_reclaim_for_grow();
                    }
                    let Ok((schedulers, head, binding)) = self.segment_parts() else {
                        return;
                    };
                    if let Some(waiter) = waiter {
                        self.storage.growth.waiters.push(waiter);
                    }
                    self.storage
                        .growth
                        .retrigger_signal
                        .store(0, Ordering::Release);
                    let switch_host = Arc::clone(&self.storage.switch_host);
                    let grow_retrigger = Arc::clone(&self.storage.growth.retrigger_signal);
                    let transfers = self
                        .engine
                        .as_ref()
                        .map(|engine| Arc::clone(&engine.transition.transfers));
                    dispatch_grow_round(
                        self,
                        GrowState {
                            schedulers,
                            head,
                            binding,
                            relist: relist_predecessor,
                            switch_host,
                            grow_retrigger,
                            transfers,
                            round: 1,
                            first_round: true,
                            blocked_grants: std::collections::BTreeSet::new(),
                        },
                    );
                    return;
                }
                _ => {}
            }
        }
    }

    /// Applies the grow kept while the engine could not grow, once it serves.
    pub(super) fn grow_kept(&mut self) {
        let reclaim_active = lock(&self.storage.switch_host).has_active_reclaim();
        let has_session = self.segment_parts().is_ok();
        let outputs = self.step_control(EpochInput::ApplyKeptGrow {
            reclaim_active,
            has_session,
        });
        self.apply_grow_outputs(outputs, None);
    }

    /// Gives back the KV cache tail of this epoch until every device of `devices` (by GPU UUID)
    /// has room under `bound` for the bytes there, and calls `answer` with the outcome: in its
    /// quota for what a kernel generation of the epoch maps of its own (its shapes' step pages
    /// and regions, `generation::kernels`) before it raises the quota for them, or among its free
    /// bytes for what the epoch's sanitizer books outside every quota to verify that generation
    /// ([`operations::make_own_room`]).
    ///
    /// It runs on `Lane::Serial`, where the epoch's segments change, while the schedulers serve.
    /// The tail returns to the KV cache, and the switch-time host regions the release attached
    /// close, when the update ends (`grow_after_update`). `devices` may name the GPUs of peer
    /// processes, whose segments the release gives back through the binding: a peer holds no
    /// Storage Server session over the epoch's KV cache and asks the scheduler node for its room
    /// (`generation::make_room`), so an engine with no such session is refused here. The same
    /// holds for the member a peer holds of this epoch's sanitizer, whose room the peer asks for
    /// over its link (`executor::peers::RoomAsk`).
    ///
    /// `answer` is called once, on the operations thread or here when the epoch holds no
    /// session, so a caller that must not block (a peer link's thread) answers from it.
    pub(in crate::process) fn own_room(
        &mut self,
        (devices, bound): (
            std::collections::BTreeMap<[u8; 16], u64>,
            crate::storage::capacity::Bound,
        ),
        answer: impl FnOnce(Result<()>) + Send + 'static,
    ) {
        let (schedulers, head, binding) = match self.segment_parts() {
            Ok(parts) => parts,
            Err(error) => {
                answer(Err(error));
                return;
            }
        };
        let switch_host = Arc::clone(&self.storage.switch_host);
        let config = self.launch.engine_config.clone();
        self.dispatch(SilentJob::serial(move |background| {
            let made = operations::make_own_room(
                background,
                &schedulers,
                &head,
                &binding,
                (&switch_host, &config),
                &devices,
                bound,
            );
            answer(made);
        }));
    }

    /// Shrinks KV tail segments if `PrepareExperts` reported pending allocations, then starts
    /// experts on every rank.
    pub(in crate::process) fn start_experts(&mut self, front: usize, id: u64) {
        let mut devices = std::collections::BTreeMap::new();
        for output in self.step_control(EpochInput::TakePreparedExperts) {
            if let EpochOutput::PreparedExpertsTaken(entries) = output {
                for (gpu, bytes) in entries {
                    devices.insert(gpu, bytes);
                }
            }
        }
        if devices.values().any(|&bytes| bytes > 0)
            && let Ok((schedulers, head, binding)) = self.segment_parts()
        {
            let wait = self.launch.engine_config.worker.join_timeout;
            self.dispatch(FnJob::new(
                Lane::Serial,
                move |background| {
                    operations::shrink_for_limits(
                        background,
                        &schedulers,
                        &head,
                        &binding,
                        &devices,
                        false,
                        wait,
                    )
                },
                move |result, proc: &mut EpochLoop, _| match result {
                    Ok(()) => proc.on_ranks(front, id, Ok(RankOperation::StartExperts)),
                    Err(error) => proc.operated(front, id, Err(error)),
                },
            ));
        } else {
            self.on_ranks(front, id, Ok(RankOperation::StartExperts));
        }
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;
    use std::num::NonZeroU32;
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use crossbeam_channel::Sender;
    use service::Connection;
    use storage::runtime::GroupId;
    use testkit::LONG;

    use super::*;
    use crate::executor::messages::{
        DataOperation, FromPeer, MainProcessRequest, MainProcessResponse, OperatedReply, ToPeer,
    };
    use crate::executor::peers::{Liveness, Remote, accept, register};
    use crate::process::topology::binding::{Target as LoadTarget, WeightBinding};
    use crate::process::topology::shapes::Bounds;
    use crate::process::topology::start::{
        EpochTransition, ExecutionPlane, Observability, PeerLinks, SchedulerPlane, SchedulerThread,
    };

    /// Regression for Defect 4a: a late `idle_replies` completion from a rolled-back earlier
    /// `Drain #1` (`drain_gen = 1`) arriving while `Drain #2` (`drain_gen = 2`) is actively
    /// draining requests must be ignored by `drain_gen` mismatch and NEVER release `Drain #2`'s
    /// active `column = 1` step pages, whereas `Drain #2`'s own `idle_replies` releases them
    /// immediately once its schedulers reach `running == 0 && in_flight == 0`.
    #[test]
    fn stale_drain_idle_reply_ignored_during_subsequent_drain() {
        let release_calls = Arc::new(AtomicUsize::new(0));
        let release_calls_bg = Arc::clone(&release_calls);

        let listener = service::Listener::bind(&"127.0.0.1:0".parse().unwrap()).unwrap();
        let address = listener.endpoint().to_string();
        let peer_thread = std::thread::spawn(move || {
            let mut channel = register(&address, 1, 1, LONG).expect("register peer");
            loop {
                let Some(ToPeer { id, request }) = channel.recv::<ToPeer>(LONG).unwrap() else {
                    continue;
                };
                match request {
                    MainProcessRequest::Data {
                        operation: DataOperation::ReleaseStepPages,
                    } => {
                        release_calls_bg.fetch_add(1, Ordering::AcqRel);
                        channel
                            .deliver(&FromPeer {
                                id,
                                response: MainProcessResponse::Operated {
                                    reply: OperatedReply::StepReleased {
                                        devices: vec![0],
                                        bytes: 1 << 20,
                                    },
                                },
                            })
                            .expect("deliver StepReleased");
                    }
                    MainProcessRequest::Close => return,
                    other => panic!("unexpected peer request: {other:?}"),
                }
            }
        });

        let (accepted, channel) = accept(&listener, 1, 1, LONG).unwrap().pop().unwrap();
        let remote = Remote::spawn(accepted, channel, Liveness::new(Arc::new(|| {}))).unwrap();

        let (engine_requests, _daemon_requests) = std::os::unix::net::UnixStream::pair().unwrap();
        let (engine_process, _daemon_process) = std::os::unix::net::UnixStream::pair().unwrap();
        let launch = testkit::serving::launch();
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
                    vec![(vec![GroupId(0)], Arc::clone(&remote))],
                )),
                head: None,
                session: Box::new(|| Ok(())),
            },
            peers: PeerLinks::standalone(),
            transition: EpochTransition::none(),
            observability: Observability::for_config(config, None),
        });
        main.requests.warmed = true;
        let done = main.jobs.completions();

        // Drain #1 starts from Serving, and a rollback `Promote` cancels it immediately while
        // both `drain1_tx` and `idle1_tx` are still stuck open.
        main.enter_serving_for_test();
        let gen1 = main.enter_draining_for_test(1);
        assert_eq!(gen1, main.control.drain_gen());

        let (drain1_tx, drain1_rx) = crossbeam_channel::bounded(1);
        let (idle1_tx, idle1_rx) = crossbeam_channel::bounded(1);
        main.draining(1, gen1, Ok(vec![drain1_rx]), Some(vec![idle1_rx]));

        // Rollback `Promote` arrives while Drain #1 is still stuck (neither `drain1_tx` nor
        // `idle1_tx` has fired): `Promote` bumps `drain_gen` and immediately transitions
        // `Draining -> Serving` without waiting for `drain1_tx`!
        main.command(proto::process::Command {
            kind: Some(proto::process::command::Kind::Promote(
                proto::process::Promote::default(),
            )),
        });
        assert_eq!(main.control.drain_gen(), gen1 + 1);
        while main.control.lifecycle() != Lifecycle::Serving {
            let finish = done
                .recv_timeout(LONG)
                .expect("immediate Promote completion");
            platform::background::run(platform::Admission::Immediate, |bg| {
                finish.apply(&mut main, bg)
            });
        }
        assert_eq!(
            release_calls.load(Ordering::Acquire),
            0,
            "cancelled Drain #1 must not have released step pages"
        );

        // Drain #2 begins from Serving, bumping `drain_gen` again with active requests in flight
        // (`drain2_tx` and `idle2_tx` both held open).
        let gen2 = main.enter_draining_for_test(2);
        assert_eq!(gen2, gen1 + 2);
        let (drain2_tx, drain2_rx) = crossbeam_channel::bounded(1);
        let (idle2_tx, idle2_rx) = crossbeam_channel::bounded(1);
        main.draining(2, gen2, Ok(vec![drain2_rx]), Some(vec![idle2_rx]));

        // Stale `idle1_tx` and `drain1_tx` from cancelled Drain #1 now fire while Drain #2 is
        // actively `Lifecycle::Draining`. Both detached callbacks must be dropped by
        // `drain_gen != gen2` and MUST NOT release step pages or park Drain #2.
        idle1_tx.send(()).unwrap();
        drain1_tx.send(()).unwrap();
        for _ in 0..2 {
            let stale_finish = done.recv_timeout(LONG).expect("stale Drain #1 completion");
            platform::background::run(platform::Admission::Immediate, |bg| {
                stale_finish.apply(&mut main, bg)
            });
        }

        // Flush `Lane::Serial` with a deterministic barrier job so any wrongly enqueued
        // `release_step_pages()` would have executed before we assert.
        let (flushed_tx, flushed_rx) = crossbeam_channel::bounded(1);
        main.dispatch(FnJob::new(
            Lane::Serial,
            |_| (),
            move |(), _, _| {
                let _ = flushed_tx.send(());
            },
        ));
        while flushed_rx.try_recv().is_err() {
            let finish = done.recv_timeout(LONG).expect("serial flush completion");
            platform::background::run(platform::Admission::Immediate, |bg| {
                finish.apply(&mut main, bg)
            });
        }
        assert_eq!(
            release_calls.load(Ordering::Acquire),
            0,
            "stale Drain #1 callbacks must never release step pages during active Drain #2"
        );
        assert_eq!(main.control.lifecycle(), Lifecycle::Draining);

        // Now Drain #2's own `idle_replies` fires while `serves_again = false`: must release step
        // pages immediately.
        idle2_tx.send(()).unwrap();
        while release_calls.load(Ordering::Acquire) < 1 {
            let finish = done.recv_timeout(LONG).expect("Drain #2 idle completion");
            platform::background::run(platform::Admission::Immediate, |bg| {
                finish.apply(&mut main, bg)
            });
        }
        assert_eq!(release_calls.load(Ordering::Acquire), 1);

        // Complete Drain #2 cleanly and verify that the next `EpochLoop::drain` bumps
        // `drain_gen` again.
        drain2_tx.send(()).unwrap();
        while main.control.lifecycle() != Lifecycle::Parked {
            let finish = done.recv_timeout(LONG).expect("Drain #2 finish");
            platform::background::run(platform::Admission::Immediate, |bg| {
                finish.apply(&mut main, bg)
            });
        }
        main.command(proto::process::Command {
            kind: Some(proto::process::command::Kind::Promote(
                proto::process::Promote::default(),
            )),
        });
        while main.control.lifecycle() != Lifecycle::Serving {
            let finish = done.recv_timeout(LONG).expect("Promote before Drain #3");
            platform::background::run(platform::Admission::Immediate, |bg| {
                finish.apply(&mut main, bg)
            });
        }
        let gen_before_3 = main.control.drain_gen();
        main.drain(proto::process::Drain {
            epoch: 3,
            shrink: false,
            lend: true,
            complete: false,
        });
        assert_eq!(
            main.control.drain_gen(),
            gen_before_3 + 1,
            "EpochLoop::drain must monotonically increment drain_gen"
        );
        while main.control.lifecycle() != Lifecycle::Parked {
            let finish = done.recv_timeout(LONG).expect("Drain #3 finish");
            platform::background::run(platform::Admission::Immediate, |bg| {
                finish.apply(&mut main, bg)
            });
        }

        drop(main);
        remote.close();
        peer_thread.join().unwrap();
    }

    /// Regression for MNNVL `E02`/`E04`/`E06` 3/3 `CUDA_ERROR_ILLEGAL_ADDRESS (700)`:
    /// a multi-node peer engine (`schedulers.threads.is_empty()`) receiving `Drain` MUST NEVER
    /// unilaterally call `binding.release_step_pages()` on its empty scheduler list; only the
    /// leader owning schedulers may fan out `DataOperation::ReleaseStepPages` once every
    /// scheduler actually reaches `running == 0 && in_flight == 0`.
    #[test]
    fn peer_drain_never_unilaterally_releases_step_pages() {
        let release_calls = Arc::new(AtomicUsize::new(0));
        let release_calls_bg = Arc::clone(&release_calls);

        let listener = service::Listener::bind(&"127.0.0.1:0".parse().unwrap()).unwrap();
        let address = listener.endpoint().to_string();
        let peer_thread = std::thread::spawn(move || {
            let mut channel = register(&address, 1, 1, LONG).expect("register peer");
            loop {
                let Some(ToPeer { id, request }) = channel.recv::<ToPeer>(LONG).unwrap() else {
                    continue;
                };
                match request {
                    MainProcessRequest::Data {
                        operation: DataOperation::ReleaseStepPages,
                    } => {
                        release_calls_bg.fetch_add(1, Ordering::AcqRel);
                        channel
                            .deliver(&FromPeer {
                                id,
                                response: MainProcessResponse::Operated {
                                    reply: OperatedReply::StepReleased {
                                        devices: vec![0],
                                        bytes: 1 << 20,
                                    },
                                },
                            })
                            .expect("deliver StepReleased");
                    }
                    MainProcessRequest::Close => return,
                    other => panic!("unexpected peer request: {other:?}"),
                }
            }
        });

        let (accepted, channel) = accept(&listener, 1, 1, LONG).unwrap().pop().unwrap();
        let remote = Remote::spawn(accepted, channel, Liveness::new(Arc::new(|| {}))).unwrap();

        let (engine_requests, _daemon_requests) = std::os::unix::net::UnixStream::pair().unwrap();
        let (engine_process, _daemon_process) = std::os::unix::net::UnixStream::pair().unwrap();
        let launch = testkit::serving::launch();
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
                    vec![(vec![GroupId(0)], Arc::clone(&remote))],
                )),
                head: None,
                session: Box::new(|| Ok(())),
            },
            peers: PeerLinks::standalone(),
            transition: EpochTransition::none(),
            observability: Observability::for_config(config, None),
        });
        main.requests.warmed = true;
        main.enter_serving_for_test();
        let done = main.jobs.completions();

        // Peer node receives `Drain { shrink: true, lend: true, complete: false }` while
        // `schedulers.threads` is empty.
        main.drain(proto::process::Drain {
            epoch: 1,
            shrink: true,
            lend: true,
            complete: false,
        });
        while main.control.lifecycle() != Lifecycle::Parked {
            let finish = done.recv_timeout(LONG).expect("peer drain completion");
            platform::background::run(platform::Admission::Immediate, |bg| {
                finish.apply(&mut main, bg)
            });
        }

        // Flush `Lane::Serial` to guarantee no delayed `release_step_pages` job was queued.
        let (flushed_tx, flushed_rx) = crossbeam_channel::bounded(1);
        main.dispatch(FnJob::new(
            Lane::Serial,
            |_| (),
            move |(), _, _| {
                let _ = flushed_tx.send(());
            },
        ));
        while flushed_rx.try_recv().is_err() {
            let finish = done.recv_timeout(LONG).expect("serial flush completion");
            platform::background::run(platform::Admission::Immediate, |bg| {
                finish.apply(&mut main, bg)
            });
        }
        assert_eq!(
            release_calls.load(Ordering::Acquire),
            0,
            "peer engine with empty scheduler list must never unilaterally release step pages"
        );

        drop(main);
        remote.close();
        peer_thread.join().unwrap();
    }

    /// A scheduler's end of its inbox on a thread of the test's: it answers
    /// `Message::AwaitDrainIdle` at once, as a scheduler that runs nothing and has nothing in
    /// flight does while the lends it made still stand, and hands the reply of each
    /// `Message::Drain` to the test, which ends the drain by sending on it.
    fn idle_scheduler() -> (SchedulerThread, Receiver<Sender<()>>) {
        let (inbox, messages) = crossbeam_channel::unbounded::<crate::scheduler::Message>();
        let (outputs_open, outputs) = crossbeam_channel::unbounded();
        let (drains, draining) = crossbeam_channel::unbounded();
        let thread = std::thread::spawn(move || {
            // The scheduler's outputs stay open for as long as it takes messages.
            let _outputs_open = outputs_open;
            for message in messages {
                match message {
                    crate::scheduler::Message::Drain(.., reply) => {
                        let _ = drains.send(reply);
                    }
                    crate::scheduler::Message::AwaitDrainIdle(reply) => {
                        let _ = reply.send(());
                    }
                    _ => {}
                }
            }
        });

        (
            SchedulerThread {
                inbox,
                outputs,
                thread,
            },
            draining,
        )
    }

    /// The host of the peer process of [`serving_over_a_peer`].
    const PEER_HOST: &str = "peer-host";

    /// An engine that serves with `scheduler` and one peer process, `remote`, which holds the
    /// group's second rank on a host of its own, and with `head` as the head of its session with
    /// the buffer pool. Returns the engine's loop and the daemon's end of its process connection.
    fn serving_with(
        scheduler: SchedulerThread,
        remote: &Arc<Remote>,
        head: Option<crate::storage::client::StorageClient>,
    ) -> (EpochLoop, Connection) {
        let (engine_requests, _daemon_requests) = std::os::unix::net::UnixStream::pair().unwrap();
        let (engine_process, daemon_process) = std::os::unix::net::UnixStream::pair().unwrap();
        // The peer process holds the group's second rank, on a host of its own.
        let mut launch = testkit::serving::launch();
        let mut peer_rank = launch.engine_config.parallel.worker_groups[0].ranks[0].clone();
        peer_rank.host = PEER_HOST.to_owned();
        launch.engine_config.parallel.worker_groups[0]
            .ranks
            .push(peer_rank);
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
                threads: vec![scheduler],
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
                    vec![(vec![GroupId(0)], Arc::clone(remote))],
                )),
                head,
                session: Box::new(|| Ok(())),
            },
            peers: PeerLinks::standalone(),
            transition: EpochTransition::none(),
            observability: Observability::for_config(config, None),
        });
        main.requests.warmed = true;
        main.enter_serving_for_test();

        (main, Connection::new(daemon_process).unwrap())
    }

    /// An engine that serves with one scheduler ([`idle_scheduler`]) and one peer process,
    /// which counts in `released` the `ReleaseStepPages` it is asked and answers each with one
    /// mebibyte released on its device 0. Returns the engine's loop, the daemon's end of its
    /// process connection, the replies of the drains its scheduler takes, and what closes the
    /// peer.
    fn serving_over_a_peer(
        released: &Arc<AtomicUsize>,
    ) -> (EpochLoop, Connection, Receiver<Sender<()>>, impl FnOnce()) {
        let released = Arc::clone(released);
        let listener = service::Listener::bind(&"127.0.0.1:0".parse().unwrap()).unwrap();
        let address = listener.endpoint().to_string();
        let peer_thread = std::thread::spawn(move || {
            let mut channel = register(&address, 1, 1, LONG).expect("register peer");
            loop {
                let Some(ToPeer { id, request }) = channel.recv::<ToPeer>(LONG).unwrap() else {
                    continue;
                };
                match request {
                    MainProcessRequest::Data {
                        operation: DataOperation::ReleaseStepPages,
                    } => {
                        released.fetch_add(1, Ordering::AcqRel);
                        channel
                            .deliver(&FromPeer {
                                id,
                                response: MainProcessResponse::Operated {
                                    reply: OperatedReply::StepReleased {
                                        devices: vec![0],
                                        bytes: 1 << 20,
                                    },
                                },
                            })
                            .expect("deliver StepReleased");
                    }
                    MainProcessRequest::Close => return,
                    other => panic!("unexpected peer request: {other:?}"),
                }
            }
        });
        let (accepted, channel) = accept(&listener, 1, 1, LONG).unwrap().pop().unwrap();
        let remote = Remote::spawn(accepted, channel, Liveness::new(Arc::new(|| {}))).unwrap();

        let (scheduler, draining) = idle_scheduler();
        let (main, daemon) = serving_with(scheduler, &remote, None);

        let close = move || {
            remote.close();
            peer_thread.join().unwrap();
        };
        (main, daemon, draining, close)
    }

    /// The reports the engine sent the daemon so far, in order.
    fn reports(daemon: &mut Connection) -> Vec<proto::process::report::Kind> {
        let mut kinds = Vec::new();
        while let Ok(Some(upstream)) =
            daemon.recv::<proto::process::Upstream>(std::time::Duration::from_millis(200))
        {
            if let Some(proto::process::upstream::Kind::Report(proto::process::Report {
                kind: Some(kind),
            })) = upstream.kind
            {
                kinds.push(kind);
            }
        }
        kinds
    }

    /// A draining engine gave its request slots' step pages to the epoch that takes its requests.
    /// When the Storage Server lifts a reclaim on one of its GPUs meanwhile, the engine maps no
    /// step page again on any rank, its peers' included: the operations thread stays free for
    /// the promotion a rollback sends, and the growth waits for that promotion.
    #[test]
    fn a_draining_engine_maps_no_step_pages_when_a_reclaim_is_lifted() {
        use storage::runtime::{self, Class, Group, Medium, Open, Region};
        use testkit::serving::{DEPLOYMENT, StorageServer};

        use crate::process::updates::operations::tests::{SEGMENT_UNITS, UNIT_BYTES};
        use crate::storage::client::StorageClient;

        const GPU: [u8; 16] = [7; 16];

        // The engine's session: one KV region and the slots region of its one group, whose
        // step pages a peer process maps.
        let server = StorageServer::start();
        let head = StorageClient::connect_head(
            &server.socket,
            DEPLOYMENT,
            1,
            1,
            server.claim(1),
            crate::storage::client::StorageContext::default(),
        )
        .expect("connect head");
        head.open(Open {
            oldest: runtime::VERSIONS.oldest(),
            newest: Some(runtime::VERSIONS.newest()),
            epoch: 1,
            trial: false,
            regions: vec![
                Region {
                    name: "kv".to_owned(),
                    tier: Medium::Device,
                    space: "kv".to_owned(),
                    unit_bytes: UNIT_BYTES,
                    part_bytes: UNIT_BYTES,
                    reserved: 0,
                    units: SEGMENT_UNITS,
                    limit: SEGMENT_UNITS,
                    segments: vec![(
                        storage::Segment {
                            epoch: 1,
                            ordinal: 0,
                        },
                        0,
                        SEGMENT_UNITS,
                    )],
                    memory: String::new(),
                },
                Region {
                    name: "slots".to_owned(),
                    tier: Medium::Device,
                    space: "slots".to_owned(),
                    unit_bytes: 256,
                    part_bytes: 256,
                    reserved: 1,
                    units: 64,
                    limit: 65,
                    segments: Vec::new(),
                    memory: String::new(),
                },
            ],
            classes: vec![Class {
                units: 1,
                host: None,
                tensors: [0; 32],
                encoding: [0; 32],
                context: None,
                pages: Vec::new(),
            }],
            trajectory: 0,
            groups: vec![Group {
                id: GroupId(0),
                memory: "node-b/0".to_owned(),
                slots: 1,
                regions: vec![vec![0]],
                receives: Vec::new(),
                parts: Vec::new(),
            }],
            schedulers: vec![vec![GroupId(0)]],
        })
        .expect("open session");

        // The peer holds no mapped step page, as after the drain's release, and counts the
        // `GrowStepPages` it is asked.
        let grown = Arc::new(AtomicUsize::new(0));
        let grown_by_peer = Arc::clone(&grown);
        let listener = service::Listener::bind(&"127.0.0.1:0".parse().unwrap()).unwrap();
        let address = listener.endpoint().to_string();
        let peer_thread = std::thread::spawn(move || {
            let mut channel = register(&address, 1, 1, LONG).expect("register peer");
            loop {
                let Some(ToPeer { id, request }) = channel.recv::<ToPeer>(LONG).unwrap() else {
                    continue;
                };
                let reply = match request {
                    MainProcessRequest::Data {
                        operation: DataOperation::MappedStepSlots { .. },
                    } => OperatedReply::Count(0),
                    MainProcessRequest::Data {
                        operation: DataOperation::GrowStepPages,
                    } => {
                        grown_by_peer.fetch_add(1, Ordering::AcqRel);
                        OperatedReply::Count(1)
                    }
                    MainProcessRequest::Close => return,
                    other => panic!("unexpected peer request: {other:?}"),
                };
                channel
                    .deliver(&FromPeer {
                        id,
                        response: MainProcessResponse::Operated { reply },
                    })
                    .expect("deliver the peer's reply");
            }
        });
        let (accepted, channel) = accept(&listener, 1, 1, LONG).unwrap().pop().unwrap();
        let remote = Remote::spawn(accepted, channel, Liveness::new(Arc::new(|| {}))).unwrap();

        // A scheduler that answers every resize with the units it is asked for.
        let (inbox, messages) = crossbeam_channel::unbounded::<crate::scheduler::Message>();
        let (outputs_open, outputs) = crossbeam_channel::unbounded();
        let thread = std::thread::spawn(move || {
            let _outputs_open = outputs_open;
            for message in messages {
                if let crate::scheduler::Message::Resize(_, units, reply) = message {
                    let _ = reply.send(units);
                }
            }
        });
        let scheduler = SchedulerThread {
            inbox,
            outputs,
            thread,
        };

        let (mut main, _daemon) = serving_with(scheduler, &remote, Some(head));
        let done = main.jobs.completions();
        let _ = main.enter_draining_for_test(1);

        main.on_lift_reclaim(GPU);

        // Whatever the lift queued on the operations thread has run once a job queued behind it
        // has.
        let (flushed, flush) = crossbeam_channel::bounded(1);
        main.dispatch(FnJob::new(
            Lane::Serial,
            |_| (),
            move |(), _, _| {
                let _ = flushed.send(());
            },
        ));
        while flush.try_recv().is_err() {
            let finish = done
                .recv_timeout(LONG)
                .expect("the operations thread is free");
            platform::background::run(platform::Admission::Immediate, |bg| {
                finish.apply(&mut main, bg)
            });
        }

        assert_eq!(
            grown.load(Ordering::Acquire),
            0,
            "a draining engine maps no step page again"
        );
        assert_eq!(main.control.lifecycle(), Lifecycle::Draining);

        drop(main);
        remote.close();
        peer_thread.join().unwrap();
        drop(server);
    }

    #[test]
    fn shutdown_abandons_both_drain_waits_without_releasing_active_pages() {
        let released = Arc::new(AtomicUsize::new(0));
        let (mut main, mut daemon, _draining, close) = serving_over_a_peer(&released);
        let drain_gen = main.enter_draining_for_test(1);
        // The scheduler is still busy. The engine must drop both reply receivers
        // on shutdown even if the scheduler stays connected without answering.
        // One scheduler never acknowledges. A second scheduler must be able
        // to observe shutdown without unblocking the first scheduler's wait.
        let (_busy_idle, waiting_idle) = crossbeam_channel::bounded(0);
        let (_busy_done, waiting_done) = crossbeam_channel::bounded(0);
        let (idle, idle_reply) = crossbeam_channel::bounded(0);
        let (drained, drain_reply) = crossbeam_channel::bounded(0);
        main.draining(
            1,
            drain_gen,
            Ok(vec![waiting_done, drain_reply]),
            Some(vec![waiting_idle, idle_reply]),
        );
        main.request_orderly();
        for sender in [idle, drained] {
            assert_eq!(
                sender.send_timeout((), LONG),
                Err(crossbeam_channel::SendTimeoutError::Disconnected(()))
            );
        }
        assert_eq!(released.load(Ordering::Acquire), 0);
        assert!(!reports(&mut daemon).iter().any(|kind| matches!(
            kind,
            proto::process::report::Kind::Shrunk(_) | proto::process::report::Kind::Drained(_)
        )));
        drop(main);
        close();
    }

    /// The request slots' step pages follow the requests, whatever the drain does with them: a
    /// drain that lends them to a successor, one whose requests are recomputed elsewhere and one
    /// whose requests end on this engine each release the step pages on every process as soon as
    /// the schedulers run nothing, before the drain itself ends, and tell the daemon of the
    /// release (`Shrunk`), so the epoch that serves next grows its own step pages then.
    #[test]
    fn every_drain_releases_its_step_pages_once_idle_and_reports_the_release() {
        let drains = [
            ("lending", true, false),
            ("recomputing", false, false),
            ("complete", false, true),
        ];
        for (what, lend, complete) in drains {
            let released = Arc::new(AtomicUsize::new(0));
            let (mut main, mut daemon, draining, close) = serving_over_a_peer(&released);
            let done = main.jobs.completions();

            main.drain(proto::process::Drain {
                epoch: 1,
                shrink: false,
                lend,
                complete,
            });
            while released.load(Ordering::Acquire) == 0 {
                let finish = done.recv_timeout(LONG).expect("the idle drain's release");
                platform::background::run(platform::Admission::Immediate, |bg| {
                    finish.apply(&mut main, bg)
                });
            }
            // The release's report follows its answer on the control thread.
            let (flushed, flush) = crossbeam_channel::bounded(1);
            main.dispatch(FnJob::new(
                Lane::Serial,
                |_| (),
                move |(), _, _| {
                    let _ = flushed.send(());
                },
            ));
            while flush.try_recv().is_err() {
                let finish = done.recv_timeout(LONG).expect("the release's report");
                platform::background::run(platform::Admission::Immediate, |bg| {
                    finish.apply(&mut main, bg)
                });
            }

            assert_eq!(
                main.control.lifecycle(),
                Lifecycle::Draining,
                "the {what} drain has not ended yet"
            );
            let shrunk: Vec<proto::process::Shrunk> = reports(&mut daemon)
                .into_iter()
                .filter_map(|kind| match kind {
                    proto::process::report::Kind::Shrunk(shrunk) => Some(shrunk),
                    _ => None,
                })
                .collect();
            assert_eq!(
                shrunk.len(),
                1,
                "one release on the peer's host by the {what} drain: {shrunk:?}"
            );
            assert_eq!(shrunk[0].host, PEER_HOST);
            assert_eq!(shrunk[0].bytes, 1 << 20);
            assert_eq!(shrunk[0].devices, [0]);

            // The scheduler's drain ends, and the engine's with it.
            let reply = draining.recv_timeout(LONG).expect("the scheduler's drain");
            reply.send(()).unwrap();
            while main.control.lifecycle() != Lifecycle::Parked {
                let finish = done.recv_timeout(LONG).expect("the drain's end");
                platform::background::run(platform::Admission::Immediate, |bg| {
                    finish.apply(&mut main, bg)
                });
            }
            assert!(
                reports(&mut daemon)
                    .iter()
                    .any(|kind| matches!(kind, proto::process::report::Kind::Drained(_))),
                "the {what} drain reports its end"
            );

            drop(main);
            close();
        }
    }

    /// Regression for `#2156` Item 1: a fatal partial-unmap error reported by a peer during
    /// `release_step_pages` MUST immediately fail the `EpochLoop` (`Lifecycle::Failed`) rather
    /// than logging a warning and continuing.
    #[test]
    fn partial_unmap_during_drain_step_release_fails_epoch_immediately() {
        use crate::executor::messages::MainProcessResponseError;

        let listener = service::Listener::bind(&"127.0.0.1:0".parse().unwrap()).unwrap();
        let address = listener.endpoint().to_string();
        let peer_thread = std::thread::spawn(move || {
            let mut channel = register(&address, 1, 1, LONG).expect("register peer");
            loop {
                let Some(ToPeer { id, request }) = channel.recv::<ToPeer>(LONG).unwrap() else {
                    continue;
                };
                match request {
                    MainProcessRequest::Data {
                        operation: DataOperation::ReleaseStepPages,
                    } => {
                        channel
                            .deliver(&FromPeer {
                                id,
                                response: MainProcessResponse::failed_error(
                                    MainProcessResponseError::fatal(
                                        "partial VMM unmap divergence (detached 1, partial 1)",
                                    ),
                                    &[],
                                    0,
                                ),
                            })
                            .expect("deliver fatal error");
                    }
                    MainProcessRequest::Close => return,
                    other => panic!("unexpected peer request: {other:?}"),
                }
            }
        });

        let (accepted, channel) = accept(&listener, 1, 1, LONG).unwrap().pop().unwrap();
        let remote = Remote::spawn(accepted, channel, Liveness::new(Arc::new(|| {}))).unwrap();

        let (engine_requests, _daemon_requests) = std::os::unix::net::UnixStream::pair().unwrap();
        let (engine_process, _daemon_process) = std::os::unix::net::UnixStream::pair().unwrap();
        let launch = testkit::serving::launch();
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
                    vec![(vec![GroupId(0)], Arc::clone(&remote))],
                )),
                head: None,
                session: Box::new(|| Ok(())),
            },
            peers: PeerLinks::standalone(),
            transition: EpochTransition::none(),
            observability: Observability::for_config(config, None),
        });
        main.requests.warmed = true;
        let drain_gen = main.enter_draining_for_test(1);
        let done = main.jobs.completions();

        let (_drain_tx, drain_rx) = crossbeam_channel::bounded(1);
        let (idle_tx, idle_rx) = crossbeam_channel::bounded(1);
        main.draining(1, drain_gen, Ok(vec![drain_rx]), Some(vec![idle_rx]));
        idle_tx.send(()).unwrap();

        while main.control.lifecycle() != Lifecycle::Failed {
            let finish = done
                .recv_timeout(LONG)
                .expect("fatal partial-unmap failure");
            platform::background::run(platform::Admission::Immediate, |bg| {
                finish.apply(&mut main, bg)
            });
        }
        assert_eq!(main.control.lifecycle(), Lifecycle::Failed);

        drop(main);
        remote.close();
        peer_thread.join().unwrap();
    }

    /// Regression for `#2211` P0-3d: a fatal partial-unmap error returned by
    /// `release_parked_dual_segments` at `EpochLoop::drain` start MUST immediately fail the
    /// `EpochLoop` (`Lifecycle::Failed`) rather than being logged and swallowed as `Vec::new()`.
    #[test]
    fn partial_unmap_during_drain_parked_dual_release_fails_epoch_immediately() {
        use crate::executor::messages::MainProcessResponseError;
        use crate::storage::client::StorageClient;
        use crate::storage::pool::info::DualLayout;
        use storage::runtime::{Class, Group, Medium, Open, Region};
        use testkit::serving::{DEPLOYMENT, StorageServer};

        let server = StorageServer::start();
        let head = StorageClient::connect_head(
            &server.socket,
            DEPLOYMENT,
            1,
            1,
            server.claim(1),
            crate::storage::client::StorageContext::default(),
        )
        .unwrap();
        let unit_bytes = 64u64;
        let seg_units = 16u32;
        let kv_units = 64u32;
        let ro_segments: Vec<_> = (0..kv_units / seg_units)
            .map(|ordinal| {
                (
                    storage::Segment { epoch: 1, ordinal },
                    ordinal * seg_units,
                    seg_units,
                )
            })
            .collect();
        let open = Open {
            oldest: storage::runtime::VERSIONS.oldest(),
            newest: Some(storage::runtime::VERSIONS.newest()),
            epoch: 1,
            trial: false,
            regions: vec![
                Region {
                    name: "kv-rw-drain-fatal".to_owned(),
                    tier: Medium::Device,
                    space: "kv-rw-drain-fatal".to_owned(),
                    unit_bytes,
                    part_bytes: unit_bytes,
                    reserved: 1,
                    units: kv_units - 1,
                    limit: kv_units,
                    segments: Vec::new(),
                    memory: String::new(),
                },
                Region {
                    name: "kv-ro-drain-fatal".to_owned(),
                    tier: Medium::Device,
                    space: "kv-ro-drain-fatal".to_owned(),
                    unit_bytes,
                    part_bytes: unit_bytes,
                    reserved: 1,
                    units: kv_units - 1,
                    limit: kv_units,
                    segments: ro_segments,
                    memory: String::new(),
                },
                Region {
                    name: "slots 1".to_owned(),
                    tier: Medium::Device,
                    space: "slots 1".to_owned(),
                    unit_bytes: 256,
                    part_bytes: 256,
                    reserved: 1,
                    units: 4,
                    limit: 5,
                    segments: Vec::new(),
                    memory: String::new(),
                },
            ],
            classes: vec![Class {
                units: 1,
                host: None,
                tensors: [0; 32],
                encoding: [0; 32],
                context: None,
                pages: Vec::new(),
            }],
            trajectory: 0,
            groups: vec![Group {
                id: GroupId(0),
                memory: "memory".to_owned(),
                slots: 2,
                regions: vec![vec![0, 1]],
                receives: Vec::new(),
                parts: Vec::new(),
            }],
            schedulers: vec![vec![GroupId(0)]],
        };
        let _pairs = head.open(open).unwrap();

        let listener = service::Listener::bind(&"127.0.0.1:0".parse().unwrap()).unwrap();
        let address = listener.endpoint().to_string();
        let peer_thread = std::thread::spawn(move || {
            let mut channel = register(&address, 1, 1, LONG).expect("register peer");
            loop {
                let Some(ToPeer { id, request }) = channel.recv::<ToPeer>(LONG).unwrap() else {
                    continue;
                };
                match request {
                    MainProcessRequest::Data {
                        operation: DataOperation::DualLayout { region, .. },
                    } => {
                        // Report 1 parked owned handle on `kv_rw` (region 0) so
                        // `release_parked_dual_segments` invokes `release_segments_bounded`.
                        let info = DualLayout {
                            peer_region: u8::from(region == 0),
                            mapped: 2,
                            peer_mapped: 2,
                            peer_borrowed: 0,
                            peer_borrowed_floor: 2,
                            parked_owned: u32::from(region == 0),
                            peer_parked_owned: 0,
                            borrowed_tail: 0,
                            owned: if region == 0 { 3 } else { 2 },
                            seg_units,
                        };
                        channel
                            .deliver(&FromPeer {
                                id,
                                response: MainProcessResponse::Operated {
                                    reply: OperatedReply::DualLayout(Some(info)),
                                },
                            })
                            .expect("deliver DualLayout");
                    }
                    MainProcessRequest::Data {
                        operation: DataOperation::ReleaseSegments { .. },
                    } => {
                        channel
                            .deliver(&FromPeer {
                                id,
                                response: MainProcessResponse::failed_error(
                                    MainProcessResponseError::fatal(
                                        "partial VMM unmap during drain parked release",
                                    ),
                                    &[],
                                    0,
                                ),
                            })
                            .expect("deliver fatal ReleaseSegments error");
                    }
                    MainProcessRequest::Close => return,
                    other => panic!("unexpected peer request: {other:?}"),
                }
            }
        });

        let (accepted, channel) = accept(&listener, 1, 1, LONG).unwrap().pop().unwrap();
        let remote = Remote::spawn(accepted, channel, Liveness::new(Arc::new(|| {}))).unwrap();

        let (engine_requests, _daemon_requests) = std::os::unix::net::UnixStream::pair().unwrap();
        let (engine_process, _daemon_process) = std::os::unix::net::UnixStream::pair().unwrap();
        let launch = testkit::serving::launch();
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
                    vec![(vec![GroupId(0)], Arc::clone(&remote))],
                )),
                head: Some(head),
                session: Box::new(|| Ok(())),
            },
            peers: PeerLinks::standalone(),
            transition: EpochTransition::none(),
            observability: Observability::for_config(config, None),
        });
        main.requests.warmed = true;
        main.enter_serving_for_test();
        let done = main.jobs.completions();

        main.drain(proto::process::Drain {
            epoch: 1,
            shrink: true,
            lend: false,
            complete: false,
        });

        while main.control.lifecycle() != Lifecycle::Failed {
            let finish = done
                .recv_timeout(LONG)
                .expect("fatal partial-unmap failure from drain parked release");
            platform::background::run(platform::Admission::Immediate, |bg| {
                finish.apply(&mut main, bg)
            });
        }
        assert_eq!(main.control.lifecycle(), Lifecycle::Failed);

        drop(main);
        remote.close();
        peer_thread.join().unwrap();
        drop(server);
    }

    /// A `Drain` arriving while an immediate `Promote` (`open_admission`) is still queued on
    /// `Lane::Serial` must invalidate the stale `opened()` callback (`promote_gen`), keep the
    /// engine in `Lifecycle::Draining`, and run the new drain behind `epoch::promote` on
    /// `Lane::Serial`.
    #[test]
    fn drain_overtaking_in_flight_promote_re_drains_and_ignores_stale_opened() {
        let (engine_requests, _daemon_requests) = std::os::unix::net::UnixStream::pair().unwrap();
        let (engine_process, _daemon_process) = std::os::unix::net::UnixStream::pair().unwrap();
        let launch = testkit::serving::launch();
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
        main.requests.warmed = true;
        let _ = main.enter_draining_for_test(6);
        let done = main.jobs.completions();

        // Start immediate Promote from Draining, then before `opened()` applies on the control
        // thread, issue a fresh Drain that overtakes it.
        main.command(proto::process::Command {
            kind: Some(proto::process::command::Kind::Promote(
                proto::process::Promote::default(),
            )),
        });
        assert!(main.control.is_promoting());
        let stale_promote_gen = main.control.promote_gen();
        main.drain(proto::process::Drain {
            epoch: 7,
            shrink: false,
            lend: false,
            complete: true,
        });
        assert!(!main.control.is_promoting());
        assert_ne!(main.control.promote_gen(), stale_promote_gen);

        // Process all queued jobs (stale `opened(stale_promote_gen)` must be ignored, and the
        // overtaking Drain #7 must complete and park the engine).
        while main.control.lifecycle() != Lifecycle::Parked {
            let finish = done
                .recv_timeout(LONG)
                .expect("overtaking drain completion");
            platform::background::run(platform::Admission::Immediate, |bg| {
                finish.apply(&mut main, bg)
            });
        }
        assert_eq!(main.control.lifecycle(), Lifecycle::Parked);
    }

    /// `Drain` arriving while `Lifecycle::Parked && promoting` (overtaking an in-flight
    /// `epoch::promote` queued on `Lane::Serial` from a freshly parked epoch) must NOT immediately
    /// report `Drained` and let `epoch::promote` resume schedulers behind its back; it must
    /// transition to `Draining`, invalidate `promote_gen`, enqueue `epoch::drain` behind
    /// `epoch::promote`, ignore the stale `opened()` callback, and report `Drained` only once the
    /// overtaking drain finishes.
    #[test]
    fn drain_overtaking_in_flight_promote_from_parked_re_drains_and_ignores_stale_opened() {
        let (engine_requests, _daemon_requests) = std::os::unix::net::UnixStream::pair().unwrap();
        let (engine_process, daemon_process) = std::os::unix::net::UnixStream::pair().unwrap();
        let launch = testkit::serving::launch();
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
        main.requests.warmed = true;
        main.enter_parked_for_test();
        let done = main.jobs.completions();

        // Start Promote from Parked, then issue Drain before `opened()` lands on the control
        // thread.
        main.command(proto::process::Command {
            kind: Some(proto::process::command::Kind::Promote(
                proto::process::Promote::default(),
            )),
        });
        assert!(main.control.is_promoting());
        assert_eq!(main.control.lifecycle(), Lifecycle::Parked);
        let stale_promote_gen = main.control.promote_gen();

        main.drain(proto::process::Drain {
            epoch: 8,
            shrink: false,
            lend: false,
            complete: true,
        });
        assert_eq!(
            main.control.lifecycle(),
            Lifecycle::Draining,
            "Drain overtaking Promote from Parked must enter Draining rather than staying Parked"
        );
        assert!(!main.control.is_promoting());
        assert_ne!(main.control.promote_gen(), stale_promote_gen);

        // Process queued jobs in order: stale `opened(stale_promote_gen)` must be ignored and
        // Drain #8 must run behind Promote and park the engine before reporting `Drained(8)`.
        while main.control.lifecycle() != Lifecycle::Parked {
            let finish = done
                .recv_timeout(LONG)
                .expect("overtaking drain completion from Parked");
            platform::background::run(platform::Admission::Immediate, |bg| {
                finish.apply(&mut main, bg)
            });
        }
        assert_eq!(main.control.lifecycle(), Lifecycle::Parked);

        let mut daemon = Connection::new(daemon_process).unwrap();
        let mut saw_drained = false;
        while let Ok(Some(upstream)) =
            daemon.recv::<proto::process::Upstream>(std::time::Duration::from_millis(200))
        {
            if let Some(proto::process::upstream::Kind::Report(proto::process::Report {
                kind: Some(proto::process::report::Kind::Drained(drained)),
            })) = upstream.kind
                && drained.epoch == 8
            {
                saw_drained = true;
                break;
            }
        }
        assert!(
            saw_drained,
            "overtaking drain from Parked must report Drained(8) once finished"
        );
    }

    /// `Output::DrainFailed` from a scheduler must report a non-fatal `FaultKind::Drain` to the
    /// daemon without killing or ending the epoch so the daemon's `Updater` can roll back and
    /// promote the previous engine cleanly.
    #[test]
    fn scheduler_drain_failed_output_reports_non_fatal_fault_kind_drain() {
        let (engine_requests, _daemon_requests) = std::os::unix::net::UnixStream::pair().unwrap();
        let (engine_process, daemon_process) = std::os::unix::net::UnixStream::pair().unwrap();
        let launch = testkit::serving::launch();
        let mut main = EpochLoop::new(
            Connection::new(engine_requests).unwrap(),
            NonZeroU32::MIN,
            proto::Version(proto::ENGINE_INTERFACE.newest()),
            Connection::new(engine_process).unwrap(),
            launch,
        )
        .unwrap();
        main.enter_serving_for_test();

        main.output(
            0,
            crate::scheduler::Output::DrainFailed("target cannot fit migrated cache".to_owned()),
        );
        assert!(
            main.ending.is_none(),
            "Output::DrainFailed must not terminate the epoch"
        );
        assert_eq!(main.control.lifecycle(), Lifecycle::Serving);

        let mut daemon = Connection::new(daemon_process).unwrap();
        let upstream = daemon
            .recv::<proto::process::Upstream>(LONG)
            .expect("read upstream frame")
            .expect("FaultKind::Drain upstream frame");
        match upstream.kind {
            Some(proto::process::upstream::Kind::Report(proto::process::Report {
                kind: Some(proto::process::report::Kind::Fault(fault)),
            })) => {
                assert_eq!(
                    proto::process::FaultKind::try_from(fault.kind),
                    Ok(proto::process::FaultKind::Drain)
                );
                assert!(fault.reason.contains("target cannot fit migrated cache"));
            }
            other => panic!("expected FaultKind::Drain report, got {other:?}"),
        }
    }
}

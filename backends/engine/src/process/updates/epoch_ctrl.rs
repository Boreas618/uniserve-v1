//! Control-thread handlers for epoch startup, parking, promotion, drain, shrink, KV growth,
//! Storage Server reclaim signals, dual-arena expansion, and expert room reclamation.

use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::time::Instant;

use anyhow::Result;
use crossbeam_channel::Receiver;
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
use crate::process::control::jobs::{FnJob, Lane};
use crate::process::control::lifecycle::{self, Lifecycle, Update};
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
            move || {
                let result = operations::reclaim::reclaim_queued_gpu(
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
            move |result, proc: &mut EpochLoop| {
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

    /// Handles a Storage Server hand over command (`Event::DescribeRelease`,
    /// `Event::Release`, `Event::Hand`) on a detached worker: each waits for schedulers and the
    /// pool, never for the control thread or `Lane::Serial`. A command that fails is reported as
    /// failed, so the demands waiting on this epoch are refused with its cause.
    fn on_handover(&mut self, signal: operations::reclaim::ReclaimSignal) {
        let Some(engine) = self.engine.as_ref() else {
            return;
        };
        let Some(head) = engine.execution.head.clone() else {
            return;
        };
        let schedulers = engine.inboxes();
        let binding = Arc::clone(&engine.execution.binding);
        let switch_host = Arc::clone(&self.storage.switch_host);
        let plans = Arc::clone(&self.storage.plans);
        let config = self.launch.engine_config.clone();
        self.dispatch(FnJob::new(
            Lane::Detached("handover"),
            move || {
                let parts = operations::handover::Parts {
                    schedulers: &schedulers,
                    head: &head,
                    binding: &binding,
                    switch_host: &switch_host,
                    config: &config,
                    plans: &plans,
                };
                use operations::reclaim::ReclaimSignal as Signal;
                let (gpu, result) = match signal {
                    Signal::DescribeRelease { gpu, need } => (
                        gpu,
                        operations::handover::describe_release(&parts, gpu, need),
                    ),
                    Signal::Release {
                        gpu,
                        command,
                        objects,
                    } => (
                        gpu,
                        operations::handover::release(&parts, gpu, command, &objects),
                    ),
                    Signal::Hand {
                        gpu,
                        command,
                        request,
                    } => (
                        gpu,
                        operations::handover::hand(&parts, gpu, command, request),
                    ),
                    Signal::Reclaim { .. } | Signal::LiftReclaim { .. } => return Ok(()),
                };
                if let Err(error) = &result
                    && !crate::error::has_partial_unmap(error)
                {
                    operations::handover::report_failed(&parts, gpu, error);
                }
                result.map_err(|error| (gpu, error))
            },
            move |result, proc: &mut EpochLoop| {
                if let Err((gpu, error)) = result
                    && crate::error::has_partial_unmap(&error)
                {
                    let reason = format!(
                        "partial VMM unmap divergence while releasing a planned KV tail on {}: \
                         {error:#}",
                        platform::DeviceUuid(gpu)
                    );
                    tracing::error!(gpu = %platform::DeviceUuid(gpu), %reason);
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
    fn close_switch_hosts(&mut self) {
        if !lock(&self.storage.switch_host).has_attached_hosts() {
            return;
        }
        let Ok((schedulers, head, binding)) = self.segment_parts() else {
            return;
        };
        let switch_host = Arc::clone(&self.storage.switch_host);

        self.dispatch(FnJob::new(
            Lane::Detached("close-host"),
            move || {
                operations::reclaim::close_switch_hosts(&schedulers, &head, &binding, &switch_host)
            },
            |result, _proc: &mut EpochLoop| {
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
        // The Storage Server ended the release plan of `gpu`: drop it and lift arena fences once
        // no GPU has a standing plan, keeping handed requests' terminals held until the switch
        // itself ends (`end_switch`) or this epoch drains.
        operations::handover::lift(&engine.inboxes(), &self.storage.plans, gpu);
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
        // switch-time host regions too (`lifecycle::grow`).
        if !lifecycle::grow(self.lifecycle, &mut self.storage.growth.pending) {
            return;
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
        self.dispatch(FnJob::new(
            Lane::Serial,
            move || match operations::reclaim::lift_reclaim(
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
            |should_grow, proc| {
                if should_grow {
                    if let Some(engine) = proc.engine.as_ref() {
                        operations::handover::end_switch(&engine.inboxes(), &proc.storage.plans);
                    }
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
        self.storage.relist_predecessor = engine.transition.relist_predecessor.take();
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
                    signal => proc.on_handover(signal),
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
                        let _ = control.post(move |proc| proc.on_reclaim(gpu, bytes));
                    }
                    crate::executor::messages::PeerReclaim::LiftReclaim { gpu } => {
                        if let Some(binding) = binding.upgrade() {
                            binding.record_peer_gpu(remote_rank, gpu);
                        }
                        let _ = control.post(move |proc| proc.on_lift_reclaim(gpu));
                    }
                    crate::executor::messages::PeerReclaim::DescribeRelease { gpu, need } => {
                        if let Some(binding) = binding.upgrade() {
                            binding.record_peer_gpu(remote_rank, gpu);
                        }
                        let _ = control.post(move |proc| {
                            proc.on_handover(operations::reclaim::ReclaimSignal::DescribeRelease {
                                gpu,
                                need,
                            });
                        });
                    }
                    crate::executor::messages::PeerReclaim::Release {
                        gpu,
                        command,
                        objects,
                    } => {
                        if let Some(binding) = binding.upgrade() {
                            binding.record_peer_gpu(remote_rank, gpu);
                        }
                        let _ = control.post(move |proc| {
                            proc.on_handover(operations::reclaim::ReclaimSignal::Release {
                                gpu,
                                command,
                                objects,
                            });
                        });
                    }
                    crate::executor::messages::PeerReclaim::Hand {
                        gpu,
                        command,
                        request,
                    } => {
                        if let Some(binding) = binding.upgrade() {
                            binding.record_peer_gpu(remote_rank, gpu);
                        }
                        let _ = control.post(move |proc| {
                            proc.on_handover(operations::reclaim::ReclaimSignal::Hand {
                                gpu,
                                command,
                                request,
                            });
                        });
                    }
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
            match operations::reclaim::ReclaimWatch::start(peer_hosts, move |signal| {
                let peer_signal = match signal {
                    operations::reclaim::ReclaimSignal::Reclaim { gpu, bytes } => {
                        let freed = peer_binding
                            .upgrade()
                            .map_or(0, |binding| binding.release_free_slabs_for_gpu(gpu, bytes));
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
                    // The scheduler node states the plan of a peer's GPU, whose regions its
                    // schedulers own; the memory this process parks for reuse goes back to the
                    // driver first, since it holds no object of any plan.
                    operations::reclaim::ReclaimSignal::DescribeRelease { gpu, need } => {
                        if let Some(binding) = peer_binding.upgrade() {
                            binding.release_free_slabs_for_gpu(gpu, u64::MAX);
                        }
                        crate::executor::messages::PeerReclaim::DescribeRelease { gpu, need }
                    }
                    operations::reclaim::ReclaimSignal::Release {
                        gpu,
                        command,
                        objects,
                    } => crate::executor::messages::PeerReclaim::Release {
                        gpu,
                        command,
                        objects,
                    },
                    operations::reclaim::ReclaimSignal::Hand {
                        gpu,
                        command,
                        request,
                    } => crate::executor::messages::PeerReclaim::Hand {
                        gpu,
                        command,
                        request,
                    },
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
        if let (Some(predecessor), Some(sanitizer)) = (predecessor, self.sanitizer.handle.clone()) {
            return self.dispatch(FnJob::new(
                Lane::Serial,
                move || sanitizer.succeed(predecessor).map(Some),
                |sanitized, proc: &mut EpochLoop| proc.sanitized(sanitized),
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
            let binding = Arc::clone(&engine.execution.binding);
            return self.dispatch(FnJob::new(
                Lane::Serial,
                move || binding.suspend_graphs(),
                |suspended, proc: &mut EpochLoop| match suspended {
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
                move || epoch::ready_promotion(&schedulers, &head, &binding, epoch),
                |readied, proc: &mut EpochLoop| proc.readied(readied),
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
                self.storage.readied = true;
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
        self.lifecycle = lifecycle::started(true);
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
    /// reserved. A cold start warms the request path on its first opening. Every start settled its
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
        // Cancel any in-flight drain callbacks (`draining`, `drained`) before
        // queuing `epoch::promote` (`Message::Resume`) on `Lane::Serial`.
        self.storage.drain_gen = self.storage.drain_gen.wrapping_add(1);
        self.storage.promote_gen = self.storage.promote_gen.wrapping_add(1);
        self.storage.promoting = true;
        let promote_gen = self.storage.promote_gen;
        // A start readied before it parked is promoted once with what readying did; any later
        // promotion (a rollback's, of an engine a drain parked or aborted) does all of it again.
        let readied = std::mem::take(&mut self.storage.readied);
        let promoted = Instant::now();
        self.storage.promoted = Some(promoted);
        self.dispatch(FnJob::new(
            Lane::Serial,
            move || {
                // The operations thread takes the opening after the jobs queued before it.
                let queued_ms = promoted.elapsed().as_secs_f64() * 1e3;
                let opened = epoch::promote(&schedulers, head.as_ref(), &binding, readied);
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
            move |opened, proc: &mut EpochLoop| proc.opened(promote_gen, opened),
        ));
    }

    pub(super) fn opened(&mut self, promote_gen: u64, opened: Result<epoch::Opening>) {
        if self.storage.promote_gen != promote_gen {
            return;
        }
        self.storage.promoting = false;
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
        if !matches!(
            self.lifecycle,
            Lifecycle::Starting | Lifecycle::Parked | Lifecycle::Draining
        ) {
            return;
        }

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
        self.lifecycle = Lifecycle::Serving;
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
        self.report(lifecycle::serving(
            self.launch.engine,
            self.generations.generation,
        ));
        // An epoch update ends for this engine once it serves; its predecessor's release follows
        // on the daemon's side, which the next update's line counts.
        self.state_ledger(format!("the start of engine {}", self.launch.engine));
        self.release();
        self.grow_kept();
        // When the predecessor lived on another host or already exited before promotion (so no
        // local Storage Server `Grow` notification will fire for its retirement), settle exact
        // solo process storage right away.
        if let Some(predecessor) = self.storage.relist_predecessor
            && let Ok((schedulers, _head, binding)) = self.segment_parts()
        {
            self.dispatch(FnJob::new(
                Lane::Serial,
                move || settle_retired_predecessor(&schedulers, &binding, predecessor),
                move |retired, proc| {
                    if retired && proc.storage.relist_predecessor == Some(predecessor) {
                        proc.storage.relist_predecessor = None;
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
            move || {
                let reclaim_active = lock(&switch_host).has_active_reclaim();
                epoch::expand_arena(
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
            move |result, proc: &mut EpochLoop| {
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

    /// Handles a scheduler's `Output::Demand { region, bytes }` on the operations thread's serial
    /// lane, off the scheduler and worker step loops: creates the region's next segments that
    /// cover the bytes, which the Storage Server grants from the leaving epoch's release plan,
    /// has every scheduler resize to them, and answers the demanding scheduler
    /// (`Message::Answered`) after those resizes ([`epoch::answer_demand`]). Every demand is
    /// answered: a failure of the work answers it refused with the whole demand as the
    /// shortfall, since no growth is known then, and a partial unmap divergence also fails the
    /// engine.
    pub(in crate::process) fn demand(&mut self, scheduler: usize, region: u8, bytes: u64) {
        let Some(engine) = self.engine.as_ref() else {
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
        let Some(head) = engine.execution.head.clone() else {
            let _ = inbox.send(crate::scheduler::Message::Answered {
                region,
                refusal: Some(crate::scheduler::Refusal {
                    shortfall: bytes,
                    cause: "this engine process holds no session with the buffer pool".to_owned(),
                }),
            });
            return;
        };
        let schedulers = engine.inboxes();
        let binding = Arc::clone(&engine.execution.binding);
        self.dispatch(FnJob::new(
            Lane::Serial,
            move || {
                let answer = epoch::answer_demand(&schedulers, &head, &binding, region, bytes);
                let refusal = match &answer {
                    Ok(refusal) => refusal.clone(),
                    Err(error) => Some(crate::scheduler::Refusal {
                        shortfall: bytes,
                        cause: format!("{error:#}"),
                    }),
                };
                // Sent after `answer_demand`'s resizes on the same inbox, so the scheduler reads
                // the region's new room before the answer.
                let _ = inbox.send(crate::scheduler::Message::Answered { region, refusal });
                answer.map(drop)
            },
            move |result, proc: &mut EpochLoop| {
                let Err(error) = result else {
                    return;
                };
                if crate::error::has_partial_unmap(&error) {
                    let reason = format!(
                        "partial VMM unmap divergence while growing region {region} for a \
                         demand of {bytes} bytes: {error:#}"
                    );
                    tracing::error!(scheduler, region, bytes, %reason);
                    proc.fail(
                        reason.clone(),
                        lifecycle::fault(proto::process::FaultKind::Release, reason, None),
                    );
                } else {
                    tracing::warn!(
                        scheduler,
                        region,
                        bytes,
                        error = %format!("{error:#}"),
                        "growing a region for a demand of the taking epoch failed"
                    );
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
        let overtaking_promote = self.storage.promoting
            && matches!(self.lifecycle, Lifecycle::Parked | Lifecycle::Draining);
        if overtaking_promote {
            self.lifecycle = Lifecycle::Draining;
        } else {
            match lifecycle::drain(&mut self.lifecycle, drain.epoch) {
                Ok(true) => {}
                Ok(false) => return,
                Err(report) => return self.report(report),
            }
        }
        self.storage.promoting = false;
        self.storage.promote_gen = self.storage.promote_gen.wrapping_add(1);
        self.storage.drain_gen = self.storage.drain_gen.wrapping_add(1);
        let drain_gen = self.storage.drain_gen;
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
        // The request slots' step pages are not the drain's to release: each chunk of them
        // follows the requests whose rows lie in it, and the Storage Server's release command
        // names a chunk once the last of those requests left this epoch, so the epoch taking the
        // requests receives the chunk's bytes as the handover goes rather than once every
        // scheduler ran dry.
        let (epoch, shrink) = (drain.epoch, drain.shrink);
        self.dispatch(FnJob::new(
            Lane::Serial,
            move || {
                let replies = epoch::drain(&schedulers, deadline, shrink, lend);
                let parked_result = if shrink && let Some(head) = head.as_ref() {
                    epoch::release_parked_dual_segments(head, &binding)
                } else {
                    Ok(Vec::new())
                };
                (replies, parked_result)
            },
            move |(replies, parked_result), proc: &mut EpochLoop| {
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
                proc.draining(epoch, drain_gen, replies);
            },
        ));
    }

    /// Reports released device bytes per host (`proto::process::Shrunk`) to the daemon, which has
    /// the engines of the update's other side with ranks on those hosts grow into the freed
    /// quota.
    pub(in crate::process) fn report_shrunk(
        &mut self,
        devices: crate::process::topology::binding::Released,
        bytes: u64,
    ) {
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
    pub(super) fn draining(
        &mut self,
        epoch: u64,
        drain_gen: u64,
        replies: Result<Vec<Receiver<()>>>,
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
        self.await_drain(epoch, drain_gen, replies);
    }

    fn draining_now(&self, generation: u64) -> bool {
        self.storage.drain_gen == generation
            && self.lifecycle == Lifecycle::Draining
            && !self.cancel.is_cancelled()
    }

    /// Awaits every scheduler's drain reply on a thread of its own, then ends the drain
    /// (`Self::drained`) on the control thread once each confirmed it.
    ///
    /// An engine with schedulers queues the end on the operations thread, behind the releases of
    /// the `Shrunk`s its schedulers sent before their replies ([`Self::outputs_sent`] takes those
    /// outputs first), so the daemon learns the drain ended only after the memory they gave back
    /// is released. An engine without schedulers (a peer) has no such release to wait for.
    fn await_drain(&mut self, epoch: u64, drain_gen: u64, replies: Vec<Receiver<()>>) {
        let has_schedulers = !replies.is_empty();
        self.dispatch(FnJob::new(
            Lane::Detached("work"),
            // A resume drops the senders without acknowledging. A stopped scheduler
            // reports its failure through its outputs. Neither event confirms the drain.
            move || {
                replies
                    .into_iter()
                    .all(|reply| matches!(epoch::receive(reply), Ok(Some(()))))
            },
            move |confirmed, proc: &mut EpochLoop| {
                if !proc.draining_now(drain_gen) {
                    return;
                }
                proc.outputs_sent();
                if !confirmed || !proc.draining_now(drain_gen) {
                    return;
                }
                if !has_schedulers {
                    proc.drained(epoch, drain_gen);
                    return;
                }
                proc.dispatch(FnJob::new(
                    Lane::Serial,
                    || (),
                    move |(), proc: &mut EpochLoop| proc.drained(epoch, drain_gen),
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
        if lock(&self.storage.switch_host).has_attached_hosts()
            && let Ok((schedulers, head, binding)) = self.segment_parts()
        {
            let switch_host = Arc::clone(&self.storage.switch_host);
            self.dispatch(FnJob::new(
                Lane::Serial,
                move || {
                    operations::reclaim::detach_switch_hosts(
                        &schedulers,
                        &head,
                        &binding,
                        &switch_host,
                    )
                },
                move |detached: Result<()>, proc: &mut EpochLoop| {
                    // The session is still open here, so a refusal is a failure of the detach
                    // itself; the regions it left attached retire with the session.
                    if let Err(error) = detached {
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
        lifecycle::drained(&mut self.lifecycle, &mut self.storage.growth.pending);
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
            move || epoch::release(&schedulers, &head, &binding, region, units),
            move |released, proc: &mut EpochLoop| match released {
                // One report per host whose quotas the release freed memory in: the daemon has the
                // target engines with ranks there grow into it.
                Ok((devices, bytes)) => {
                    let launch = &proc.launch;
                    let hosts =
                        epoch::by_host(&launch.engine_config.parallel, &launch.host, devices);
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
        let waiter = match trigger {
            GrowTrigger::Operated { front, id } => {
                if let Some(refusal) = self.lifecycle.boundary_refusal() {
                    return self.operated(front, id, Err(anyhow::anyhow!(refusal)));
                }
                if !matches!(self.generations.update, Update::Steady)
                    || lock(&self.storage.switch_host).has_active_reclaim()
                {
                    // Defer VMM growth until the active generation update or reclaim ends rather
                    // than bypassing isolation or failing an already-committed expert operation.
                    self.storage.growth.pending = true;
                    return self.operated(front, id, Ok(None));
                }
                Some((front, id))
            }
            GrowTrigger::Epoch | GrowTrigger::ReclaimLifted => {
                if !lifecycle::grow(self.lifecycle, &mut self.storage.growth.pending) {
                    return;
                }
                if !matches!(self.generations.update, Update::Steady) {
                    // Defer live KV growth while a generation update or sanitizer is active so VMM
                    // allocations do not contend with co-resident graph capture or replay;
                    // `grow_after_update` resumes automatically once `self.generations.update`
                    // returns to `Update::Steady`.
                    self.storage.growth.pending = true;
                    return;
                }
                None
            }
        };

        if matches!(trigger, GrowTrigger::Epoch) {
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
            if let Some(engine) = self.engine.as_ref() {
                operations::handover::end_switch(&engine.inboxes(), &self.storage.plans);
            }
            self.close_switch_hosts();
        } else if matches!(trigger, GrowTrigger::ReclaimLifted)
            && lock(&self.storage.switch_host).has_active_reclaim()
        {
            self.storage.growth.pending = true;
            return;
        }

        if self.storage.growth.in_flight {
            if let Some(waiter) = waiter {
                self.storage.growth.next_waiters.push(waiter);
            }
            self.storage.growth.retrigger.store(true, Ordering::Release);
            return;
        }

        let (schedulers, head, binding) = match self.segment_parts() {
            Ok(parts) => parts,
            Err(error) => {
                if let Some((front, id)) = waiter {
                    self.operated(front, id, Err(error));
                } else {
                    tracing::warn!(error = %format!("{error:#}"), "a grow changes nothing");
                }
                return;
            }
        };

        if let Some(waiter) = waiter {
            self.storage.growth.waiters.push(waiter);
        }
        self.storage.growth.in_flight = true;
        self.storage.growth.pending = false;
        self.storage
            .growth
            .retrigger
            .store(false, Ordering::Release);
        let relist = self.storage.relist_predecessor;
        let switch_host = Arc::clone(&self.storage.switch_host);
        let grow_retrigger = Arc::clone(&self.storage.growth.retrigger);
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
                relist,
                switch_host,
                grow_retrigger,
                transfers,
                round: 1,
                first_round: true,
                blocked_grants: std::collections::BTreeSet::new(),
            },
        );
    }

    /// Applies the grow kept while the engine could not grow, once it serves.
    pub(super) fn grow_kept(&mut self) {
        if std::mem::take(&mut self.storage.growth.pending) {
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
            self.dispatch(FnJob::new(
                Lane::Serial,
                move || {
                    operations::shrink_for_limits(
                        &schedulers,
                        &head,
                        &binding,
                        &devices,
                        false,
                        wait,
                    )
                },
                move |result, proc: &mut EpochLoop| match result {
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

    /// A drain's reply that arrives after a promotion cancelled that drain does not end the drain
    /// that follows it: only the replies of the current drain park the engine.
    #[test]
    fn a_cancelled_drain_s_late_reply_does_not_end_the_next_drain() {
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
        let done = main.jobs.completions();

        // The first drain starts from serving, and a rollback's promotion cancels it while its
        // scheduler's reply is still outstanding.
        main.lifecycle = Lifecycle::Serving;
        assert_eq!(lifecycle::drain(&mut main.lifecycle, 1), Ok(true));
        main.storage.drain_gen = main.storage.drain_gen.wrapping_add(1);
        let first = main.storage.drain_gen;
        let (first_reply, first_replied) = crossbeam_channel::bounded(1);
        main.draining(1, first, Ok(vec![first_replied]));

        let serving = lifecycle::serving(main.launch.engine, main.generations.generation);
        assert_eq!(lifecycle::promote(&mut main.lifecycle, serving), Ok(true));
        main.open_admission();
        while main.lifecycle != Lifecycle::Serving {
            let finish = done.recv_timeout(LONG).expect("the promotion's completion");
            finish.apply(&mut main);
        }

        // The second drain starts while its scheduler still runs requests.
        assert_eq!(lifecycle::drain(&mut main.lifecycle, 2), Ok(true));
        main.storage.drain_gen = main.storage.drain_gen.wrapping_add(1);
        let second = main.storage.drain_gen;
        let (second_reply, second_replied) = crossbeam_channel::bounded(1);
        main.draining(2, second, Ok(vec![second_replied]));

        // The cancelled drain's reply arrives now; whatever it queued has run once a job queued
        // on the operations thread behind it has.
        first_reply.send(()).unwrap();
        let stale = done
            .recv_timeout(LONG)
            .expect("the cancelled drain's completion");
        stale.apply(&mut main);
        let (flushed, flush) = crossbeam_channel::bounded(1);
        main.dispatch(FnJob::new(
            Lane::Serial,
            || (),
            move |(), _| {
                let _ = flushed.send(());
            },
        ));
        while flush.try_recv().is_err() {
            let finish = done
                .recv_timeout(LONG)
                .expect("the operations thread's flush");
            finish.apply(&mut main);
        }
        assert_eq!(
            main.lifecycle,
            Lifecycle::Draining,
            "a cancelled drain's reply does not end the drain that follows it"
        );

        // The second drain's own reply ends it.
        second_reply.send(()).unwrap();
        while main.lifecycle != Lifecycle::Parked {
            let finish = done.recv_timeout(LONG).expect("the second drain's end");
            finish.apply(&mut main);
        }
    }

    /// A scheduler's end of its inbox on a thread of the test's: it hands the reply of each
    /// `Message::Drain` to the test, which ends the drain by sending on it.
    fn idle_scheduler() -> (SchedulerThread, Receiver<Sender<()>>) {
        let (inbox, messages) = crossbeam_channel::unbounded::<crate::scheduler::Message>();
        let (outputs_open, outputs) = crossbeam_channel::unbounded();
        let (drains, draining) = crossbeam_channel::unbounded();
        let thread = std::thread::spawn(move || {
            // The scheduler's outputs stay open for as long as it takes messages.
            let _outputs_open = outputs_open;
            for message in messages {
                if let crate::scheduler::Message::Drain(.., reply) = message {
                    let _ = drains.send(reply);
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
        main.lifecycle = Lifecycle::Serving;

        (main, Connection::new(daemon_process).unwrap())
    }

    /// An engine that serves with one scheduler ([`idle_scheduler`]) and one peer process,
    /// which expects no operation of the data plane. Returns the engine's loop, the daemon's end
    /// of its process connection, the replies of the drains its scheduler takes, and what closes
    /// the peer.
    fn serving_over_a_peer() -> (EpochLoop, Connection, Receiver<Sender<()>>, impl FnOnce()) {
        let listener = service::Listener::bind(&"127.0.0.1:0".parse().unwrap()).unwrap();
        let address = listener.endpoint().to_string();
        let peer_thread = std::thread::spawn(move || {
            let mut channel = register(&address, 1, 1, LONG).expect("register peer");
            loop {
                let Some(ToPeer { request, .. }) = channel.recv::<ToPeer>(LONG).unwrap() else {
                    continue;
                };
                match request {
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

        // The peer maps no step-page chunk, as once the epoch gave every chunk back to the
        // update's other side, and counts the `GrowStepPages` it is asked.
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
                        operation: DataOperation::StepChunks { .. },
                    } => OperatedReply::StepChunks(crate::storage::pool::StepChunks {
                        slots_per_chunk: 8,
                        total: 8,
                        mapped: std::collections::BTreeSet::new(),
                    }),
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
        main.lifecycle = Lifecycle::Draining;

        main.on_lift_reclaim(GPU);

        // Whatever the lift queued on the operations thread has run once a job queued behind it
        // has.
        let (flushed, flush) = crossbeam_channel::bounded(1);
        main.dispatch(FnJob::new(
            Lane::Serial,
            || (),
            move |(), _| {
                let _ = flushed.send(());
            },
        ));
        while flush.try_recv().is_err() {
            let finish = done
                .recv_timeout(LONG)
                .expect("the operations thread is free");
            finish.apply(&mut main);
        }

        assert_eq!(
            grown.load(Ordering::Acquire),
            0,
            "a draining engine maps no step page again"
        );
        assert_eq!(main.lifecycle, Lifecycle::Draining);

        drop(main);
        remote.close();
        peer_thread.join().unwrap();
        drop(server);
    }

    /// An orderly shutdown abandons a drain's wait for its schedulers: the engine drops every
    /// reply receiver even while a scheduler stays connected without answering, and tells the
    /// daemon of no drain end.
    #[test]
    fn shutdown_abandons_the_drain_wait() {
        let (mut main, mut daemon, _draining, close) = serving_over_a_peer();
        main.lifecycle = Lifecycle::Draining;
        // One scheduler never acknowledges; a second one must still observe the shutdown,
        // which the first one's outstanding wait does not hold back.
        let (_busy, waiting) = crossbeam_channel::bounded(0);
        let (drained, drain_reply) = crossbeam_channel::bounded(0);
        main.draining(1, main.storage.drain_gen, Ok(vec![waiting, drain_reply]));
        main.request_orderly();
        assert_eq!(
            drained.send_timeout((), LONG),
            Err(crossbeam_channel::SendTimeoutError::Disconnected(()))
        );
        assert!(
            !reports(&mut daemon)
                .iter()
                .any(|kind| matches!(kind, proto::process::report::Kind::Drained(_)))
        );
        drop(main);
        close();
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
                            peer_borrowed_slots: Vec::new(),
                            peer_relocation_aliases: Vec::new(),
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
        main.lifecycle = Lifecycle::Serving;
        let done = main.jobs.completions();

        main.drain(proto::process::Drain {
            epoch: 1,
            shrink: true,
            lend: false,
            complete: false,
        });

        while main.lifecycle != Lifecycle::Failed {
            let finish = done
                .recv_timeout(LONG)
                .expect("fatal partial-unmap failure from drain parked release");
            finish.apply(&mut main);
        }
        assert_eq!(main.lifecycle, Lifecycle::Failed);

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
        main.lifecycle = Lifecycle::Draining;
        let done = main.jobs.completions();

        // Start immediate Promote from Draining, then before `opened()` applies on the control
        // thread, issue a fresh Drain that overtakes it.
        main.open_admission();
        assert!(main.storage.promoting);
        let stale_promote_gen = main.storage.promote_gen;
        main.drain(proto::process::Drain {
            epoch: 7,
            shrink: false,
            lend: false,
            complete: true,
        });
        assert!(!main.storage.promoting);
        assert_ne!(main.storage.promote_gen, stale_promote_gen);

        // Process all queued jobs (stale `opened(stale_promote_gen)` must be ignored, and the
        // overtaking Drain #7 must complete and park the engine).
        while main.lifecycle != Lifecycle::Parked {
            let finish = done
                .recv_timeout(LONG)
                .expect("overtaking drain completion");
            finish.apply(&mut main);
        }
        assert_eq!(main.lifecycle, Lifecycle::Parked);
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
        main.lifecycle = Lifecycle::Parked;
        let done = main.jobs.completions();

        // Start Promote from Parked, then issue Drain before `opened()` lands on the control
        // thread.
        main.open_admission();
        assert!(main.storage.promoting);
        assert_eq!(main.lifecycle, Lifecycle::Parked);
        let stale_promote_gen = main.storage.promote_gen;

        main.drain(proto::process::Drain {
            epoch: 8,
            shrink: false,
            lend: false,
            complete: true,
        });
        assert_eq!(
            main.lifecycle,
            Lifecycle::Draining,
            "Drain overtaking Promote from Parked must enter Draining rather than staying Parked"
        );
        assert!(!main.storage.promoting);
        assert_ne!(main.storage.promote_gen, stale_promote_gen);

        // Process queued jobs in order: stale `opened(stale_promote_gen)` must be ignored and
        // Drain #8 must run behind Promote and park the engine before reporting `Drained(8)`.
        while main.lifecycle != Lifecycle::Parked {
            let finish = done
                .recv_timeout(LONG)
                .expect("overtaking drain completion from Parked");
            finish.apply(&mut main);
        }
        assert_eq!(main.lifecycle, Lifecycle::Parked);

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
        main.lifecycle = Lifecycle::Serving;

        main.output(
            0,
            crate::scheduler::Output::DrainFailed("target cannot fit migrated cache".to_owned()),
        );
        assert!(
            main.ending.is_none(),
            "Output::DrainFailed must not terminate the epoch"
        );
        assert_eq!(main.lifecycle, Lifecycle::Serving);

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

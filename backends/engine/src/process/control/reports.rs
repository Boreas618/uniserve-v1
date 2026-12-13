//! What the process states to its daemon: its lifecycle state and what it serves on every
//! request front, the schedulers' statistics and the process's metrics once a report period, the
//! watchdog's stalls and sticky errors, and the failures and faults it observed on the process
//! interface.

use std::time::Instant;

use crate::batch::BatchId;
use proto::process::report;
use proto::report::SchedulerStats;
use proto::request::RequestId;
use proto::request::wire::{self, from_engine};

use std::collections::BTreeMap;
use std::num::NonZeroU32;
use std::sync::Arc;

use anyhow::{Context as _, Result};
use crossbeam_channel::Sender;
use hlse_core::epoch::{EpochInput, EpochOutput};
use proto::config::Tuning;
use service::Connection;

use super::EpochLoop;
use super::jobs::{FnJob, Lane, OperatedJob};
use super::lifecycle::{self, Lifecycle};
pub(in crate::process) use super::program::{Instances, ProgramReady, program_applied};
use crate::executor::messages::{RankOperation, RankReports};
use crate::process::topology::binding::{WeightBinding, WeightsUpdated};
use crate::process::updates::operations;
use crate::process::updates::state::parse_prepared_experts;
use crate::scheduler::Message;
use crate::storage::client::StorageClient;

impl EpochLoop {
    /// States the lifecycle state the engine is in on every live front, `described` with what it
    /// serves ([`Self::engine_info`]), which the daemon records from the state a start or a
    /// promotion ends in. A state that changes nothing the engine serves (`Draining`, a drained
    /// `Parked`, `Stopped`) is stated without it.
    pub(in crate::process) fn announce(&mut self, described: bool) {
        let info = if described {
            self.links.announced = self.engine_info();
            self.announced_handler_metadata = self.services.handlers.metadata_version();
            self.links.announced.clone()
        } else {
            None
        };
        let current = self.control.lifecycle();
        let state = wire::State {
            state: lifecycle::engine_state(current) as i32,
            info,
            error: String::new(),
            stage: if current == Lifecycle::Starting {
                self.start_stage.to_owned()
            } else {
                String::new()
            },
            fault: None,
        };
        tracing::info!(state = ?lifecycle::engine_state(current), "stating what this engine is");
        let kind = from_engine::Kind::State(state);
        if described {
            let pages = self
                .engine
                .as_ref()
                .map(|engine| engine.observability.live_pages.clone())
                .unwrap_or_default();
            let fds: Vec<std::os::fd::BorrowedFd<'_>> =
                pages.iter().filter_map(|page| page.descriptor()).collect();
            if fds.len() == pages.len() && !fds.is_empty() {
                self.links.broadcast_with_descriptors(&kind, &fds);
                return;
            }
        }
        self.broadcast(&kind);
    }

    /// What the daemon records of this engine: the limits every request is checked against, its
    /// schedulers, the batch its workers were started for and the page seeds of its cache
    /// groups. `None` before the start ended.
    ///
    /// A process with no scheduler (a peer) states its limits and no scheduler. It states no KV
    /// cache segments: nothing of the cache is passed to another epoch, which learns the buffer
    /// pool's cache by `List`.
    pub(in crate::process) fn engine_info(&self) -> Option<wire::EngineInfo> {
        let engine = self.engine.as_ref()?;

        // The seeds of every cache group the rank computes, bound to the numerics the serving
        // generation computes with, as the schedulers root the chains of its blocks at them: two
        // epochs state equal seeds only where their weights, page layouts and numerics agree.
        let prefix_seeds = engine
            .schedulers
            .bounds
            .capacities
            .iter()
            .map(|(_, capacity)| capacity)
            .find(|capacity| !capacity.seeds.is_empty())
            .map(|capacity| {
                capacity
                    .seeds
                    .iter()
                    .map(|seed| engine.schedulers.numerics.key(seed).0.to_vec())
                    .collect()
            })
            .unwrap_or_default();

        // A bound no captured bucket states binds nothing, which the wire states as zero.
        let max_batch = u32::try_from(engine.schedulers.bounds.ceilings.rows).unwrap_or(0);
        let max_num_batched_tokens = match engine.schedulers.bounds.ceilings.tokens {
            u32::MAX => 0,
            tokens => u64::from(tokens),
        };
        let host_responses = self.services.handlers.host_responses_bytes(
            &self.launch.engine_config.builtins,
            self.launch.engine_config.package.as_deref(),
        );
        Some(wire::EngineInfo {
            precopy: self.storage.precopy.clone(),
            limits: Some((&engine.schedulers.bounds.limits).into()),
            schedulers: u32::try_from(engine.schedulers.threads.len()).unwrap_or(u32::MAX),
            capacity: Some(wire::BatchCapacity {
                max_batch,
                max_num_batched_tokens,
                max_running_requests: u32::try_from(engine.schedulers.max_running_requests)
                    .unwrap_or(u32::MAX),
            }),
            segments: Vec::new(),
            prefix_seeds,
            stats_period_ms: u32::try_from(
                self.launch
                    .engine_config
                    .worker
                    .report_period
                    .unwrap_or(crate::scheduler::STATS_PERIOD)
                    .as_millis(),
            )
            .unwrap_or(u32::MAX),
            host_responses,
        })
    }

    /// One scheduler's statistics of the last second: forwarded to every front, and counted into
    /// the metrics. The scheduler's step, batch and policy counts are lifetime values, of which
    /// the metrics state the sum over the schedulers; its tokens are the interval's, which the
    /// metrics sum since the start.
    pub(in crate::process) fn stats(&mut self, scheduler: usize, mut stats: SchedulerStats) {
        self.telemetry.record_scheduler_stats(scheduler, &stats);
        // The control thread's own account leaves with the next scheduler report it forwards.
        stats.samples.extend(self.telemetry.control.samples());

        let rank = u32::try_from(scheduler).unwrap_or(u32::MAX);
        self.broadcast(&from_engine::Kind::Stats(wire::Stats {
            scheduler: rank,
            snapshot: Some((&stats).into()),
        }));
    }

    /// States the process's metrics on every front: the schedulers' sums since the start; the
    /// device time the workers spent in forwards and the kernels their serving forwards
    /// launched (`Worker::counters`); and what each device maps now, against the limit of its
    /// GPU's quota: each pool of its allocators and its KV regions' planes
    /// (`WeightBinding::memory`), which the daemon records as `hlse_memory_budget_bytes` and
    /// `hlse_memory_mapped_bytes`; where each rank's loads took its weights from
    /// (`WeightBinding::weights`), which the daemon records as
    /// `hlse_weights_checkpoint_bytes` and `hlse_weights_derived_bytes`; and the routing
    /// answers of the deployment's schedule the interface refused since the previous metrics,
    /// which the daemon counts into `hlse_schedule_refusals_total`; and what each checker of the
    /// device interface the process runs checked and refused since it started
    /// (`platform::trace::conformance`), which the daemon records per epoch as
    /// `hlse_conformance_inputs`, `hlse_conformance_refusals` and a `conformance` log event per
    /// refused operation kept.
    pub(in crate::process) fn metrics(&mut self) {
        let Some(engine) = self.engine.as_ref() else {
            return;
        };
        let (mut device_ns, mut kernel_launches) = (0, 0);
        for worker in &engine.execution.workers {
            let (_, forward_ns, launches) = worker.counters();
            device_ns += forward_ns;
            kernel_launches += launches;
        }
        self.telemetry.metrics.device_ns = device_ns;
        self.telemetry.metrics.kernel_launches = kernel_launches;
        self.telemetry.metrics.memory = engine.execution.binding.memory();
        self.telemetry.metrics.weights = engine.execution.binding.weights();
        self.telemetry.metrics.schedule_refusals = self.services.router.take_refusals();
        self.telemetry.metrics.conformance = platform::trace::conformance()
            .into_iter()
            .map(|checked| wire::Conformance {
                checker: checked.checker.to_owned(),
                inputs: checked.inputs,
                refusals: checked.refusals,
                refused: checked
                    .refused
                    .into_iter()
                    .map(|refused| wire::ConformanceRefusal {
                        operation: refused.operation.to_owned(),
                        rule: refused.rule,
                        input: refused.input,
                    })
                    .collect(),
            })
            .collect();

        let metrics = self.telemetry.metrics.clone();
        self.broadcast(&from_engine::Kind::Metrics(metrics));
    }

    /// Emits an `EngineState::Starting` progress frame carrying [`Self::start_stage`] on every
    /// live request front and schedules the next periodic startup heartbeat.
    pub(in crate::process) fn report_start_progress(&mut self, now: Instant) {
        if self.control.lifecycle() != Lifecycle::Starting {
            self.telemetry.next_start_progress = None;
            return;
        }
        self.broadcast(&from_engine::Kind::State(wire::State {
            state: wire::EngineState::Starting as i32,
            info: None,
            error: String::new(),
            stage: self.start_stage.to_owned(),
            fault: None,
        }));
        self.telemetry.next_start_progress = Some(now + self.telemetry.start_progress_period);
    }

    /// The watchdog's rule at `now`, periodic startup progress while starting, and the metrics'
    /// second: a job a worker has been inside for the stall bound is a stall, which fails the
    /// epoch. A change of the ranks' weights that failed part of the way fails it too.
    pub(in crate::process) fn watch(
        &mut self,
        now: Instant,
        in_flight: &mut Vec<Option<(Instant, Option<BatchId>)>>,
    ) {
        if self.control.lifecycle() == Lifecycle::Starting
            && self
                .telemetry
                .next_start_progress
                .is_some_and(|due| now >= due)
        {
            self.report_start_progress(now);
        }
        if now >= self.telemetry.next_metrics_at() {
            self.metrics();
            self.telemetry.record_metrics_sent(now);
        }
        if self.engine.is_none() {
            return;
        }

        self.fill_in_flight(in_flight);
        let Some(engine) = self.engine.as_ref() else {
            return;
        };
        let mut failure = None;
        if let Some((rank, stall)) = self
            .telemetry
            .watchdog
            .stalls(now, in_flight)
            .into_iter()
            .next()
        {
            let job = engine
                .execution
                .workers
                .get(rank)
                .and_then(|worker| worker.performing())
                .unwrap_or_default();
            let reason = format!(
                "a job of rank {rank} ({job}) ran {} ms, past the stall bound",
                stall.running_ms
            );
            let stalled = lifecycle::report(report::Kind::Stalled(proto::process::Stalled {
                generation: self.control.generation(),
                batch: stall
                    .batch_id
                    .map(|batch| batch.to_string())
                    .unwrap_or_default(),
                job,
                elapsed_ms: stall.running_ms,
            }));
            failure = Some((reason, stalled));
        }

        self.telemetry.watchdog.settled(in_flight);

        if failure.is_none()
            && let Some(reason) = engine.execution.binding.poisoned()
        {
            let reason = format!("a change of the ranks' weights failed part of the way: {reason}");
            failure = Some((
                reason.clone(),
                lifecycle::fault(proto::process::FaultKind::Weights, reason, None),
            ));
        }
        if let Some((reason, report)) = failure {
            self.fail(reason, report);
        }
    }

    /// The worker of rank `rank` found a sticky error on its device's context
    /// ([`Worker::on_fault`](crate::worker::Worker::on_fault)): no later launch on the device
    /// survives it, so the epoch fails at once, whatever job of another device waits behind it.
    pub(in crate::process) fn faulted(&mut self, rank: usize) {
        let Some(worker) = self
            .engine
            .as_ref()
            .and_then(|engine| engine.execution.workers.get(rank))
        else {
            return;
        };
        let Some(error) = worker.fault() else {
            return;
        };

        let device = worker
            .device()
            .and_then(|device| u32::try_from(device.0).ok());
        let reason = match device {
            Some(device) => format!("device {device} reports a sticky error: {error}"),
            None => format!("the rank's device reports a sticky error: {error}"),
        };
        let fault = lifecycle::fault(proto::process::FaultKind::Device, error.to_string(), device);
        self.fail_sticky(reason, fault);
    }

    /// Fills `buf` with what each worker of the process has in flight, in rank order, reusing
    /// `buf`'s allocation across control-loop iterations.
    pub(in crate::process) fn fill_in_flight(
        &self,
        buf: &mut Vec<Option<(Instant, Option<BatchId>)>>,
    ) {
        buf.clear();
        if let Some(engine) = self.engine.as_ref() {
            buf.extend(
                engine
                    .execution
                    .workers
                    .iter()
                    .map(|worker| worker.in_flight()),
            );
        }
    }

    /// Fails the epoch and marks the fault as sticky, forcing immediate process termination
    /// without attempting in-process `Engine::close` teardown.
    ///
    /// Escalates `sticky_fault` even if a non-sticky failure already transitioned the lifecycle to
    /// `Failed`, so a sticky device fault arriving right behind a clean candidate rejection can
    /// never be downgraded.
    pub(in crate::process) fn fail_sticky(
        &mut self,
        reason: String,
        report: proto::process::Report,
    ) {
        self.sticky_fault = true;
        self.fail(reason, report);
    }

    /// The epoch fails for `reason`: every front is told why, then every request this engine
    /// holds ends as migratable, the daemon receives `report`, and the control loop ends.
    ///
    /// Failures classified as sticky (`report_requires_sticky_fault` or [`Self::fail_sticky`])
    /// unwind without blocking on teardown and terminate the process; non-sticky failures (such as
    /// candidate sanitizer numerical rejections or recoverable start/promotion failures) close
    /// only this epoch cleanly so co-resident serving epochs continue uninterrupted. A failure
    /// after the first changes nothing more except escalating `sticky_fault` if a sticky report
    /// arrives.
    pub(in crate::process) fn fail(&mut self, reason: String, report: proto::process::Report) {
        if report_requires_sticky_fault(&report) {
            self.sticky_fault = true;
        }
        if matches!(
            self.step_control(EpochInput::Fail).as_slice(),
            [EpochOutput::AlreadyFailed]
        ) {
            return;
        }
        tracing::error!(%reason, sticky_fault = self.sticky_fault, "the epoch fails");
        self.start_cancel_tx = None;
        self.telemetry.next_start_progress = None;
        // A front reads its frames in order: told first that this engine failed, a daemon holds
        // the requests that then leave it until another engine serves. Told after, it would
        // submit them again to this engine, which still reads as serving, and lose them with it.
        let fault = match &report.kind {
            Some(proto::process::report::Kind::Fault(fault)) => Some(fault.clone()),
            _ => None,
        };
        self.broadcast(&from_engine::Kind::State(wire::State {
            state: wire::EngineState::Failed as i32,
            info: None,
            error: reason.clone(),
            stage: String::new(),
            fault,
        }));
        self.lose();
        self.report(report);
        self.ending = Some(Err(anyhow::anyhow!(reason)));
    }

    /// A batch computed non-finite logits for `requests`: each is reported, and a generation on
    /// trial rolls back by itself; outside a trial the daemon decides.
    pub(in crate::process) fn numerical_fault(&mut self, batch: BatchId, requests: Vec<RequestId>) {
        tracing::warn!(
            batch = batch.0,
            ?requests,
            "a batch computed non-finite logits"
        );
        for request in &requests {
            self.report(lifecycle::report(report::Kind::NonFiniteLogits(
                proto::process::NonFiniteLogits {
                    request: request.0.to_string(),
                },
            )));
        }
        for output in self.step_control(EpochInput::FaultOnTrial { generation: None }) {
            if let EpochOutput::StartRollback {
                generation,
                kept,
                update,
                ..
            } = output
            {
                let reason = format!(
                    "batch {} of generation {generation} computed non-finite logits",
                    batch.0
                );
                self.roll_back(generation, kept, update, true, true, reason);
            }
        }
    }

    /// The schedule of scheduler `scheduler` faulted and the previous one serves again; a
    /// generation on trial rolls back by itself.
    pub(in crate::process) fn schedule_rolled_back(&mut self, scheduler: usize, reason: String) {
        let report = lifecycle::report(report::Kind::ScheduleRolledBack(
            proto::process::ScheduleRolledBack {
                scheduler: u32::try_from(scheduler).unwrap_or(u32::MAX),
                reason: reason.clone(),
            },
        ));
        self.report(report);

        for output in self.step_control(EpochInput::FaultOnTrial { generation: None }) {
            if let EpochOutput::StartRollback {
                generation,
                kept,
                update,
                ..
            } = output
            {
                let reason = format!("the schedule of generation {generation} faulted: {reason}");
                self.roll_back(generation, kept, update, true, true, reason);
            }
        }
    }

    /// Sends one report on the process interface. A report is unasked, so one the daemon cannot
    /// read costs its record and not the engine's service.
    pub(in crate::process) fn report(&mut self, report: proto::process::Report) {
        // A report of the generation update in flight names it, unless its sender named the
        // update another command of which caused it.
        let report = super::lifecycle::tagged(report, self.control.updating());
        tracing::info!(report = ?report.kind, "reporting to the daemon");
        self.links.process.send_report(report);
    }

    /// Sends one frame to every live front: every daemon keeps its own record of the engine.
    pub(in crate::process) fn broadcast(&mut self, kind: &from_engine::Kind) {
        self.links.broadcast(kind);
    }
}

impl EpochLoop {
    /// Runs `operation`, an operation the daemon commands on every rank, beside the batches, and
    /// responds command `id` of front `front` with every rank's reports; an operation the command
    /// could not state is refused, and so is one while the engine starts.
    pub(in crate::process) fn on_ranks(
        &mut self,
        front: usize,
        id: u64,
        operation: std::result::Result<RankOperation, String>,
    ) {
        let operation = match operation {
            Ok(operation) => operation,
            Err(refusal) => return self.operated(front, id, Err(anyhow::anyhow!(refusal))),
        };
        let Some(binding) = self
            .engine
            .as_ref()
            .map(|engine| Arc::clone(&engine.execution.binding))
        else {
            return self.operated(front, id, Err(starting()));
        };
        self.dispatch(OperatedJob::new(
            Lane::Detached("work"),
            front,
            id,
            move |background| {
                operations::on_ranks(background, &binding, &operation).map(rank_reports)
            },
        ));
    }

    /// `ReadSpans`: one page of every process's spans, this one's and its peers', that ended at
    /// or after `since` (`service::span::SpanCursor`), with the epoch that qualifies their batch ids.
    /// Pages are bounded by `proto::SPAN_PAGE_BYTES` and served from a bounded snapshot captured
    /// once on the first page so live token events on the shared front socket are not blocked
    /// behind repeated ring scans.
    pub(in crate::process) fn read_spans(&mut self, front: usize, id: u64, since: u64) {
        let Some(binding) = self
            .engine
            .as_ref()
            .map(|engine| Arc::clone(&engine.execution.binding))
        else {
            return self.operated(front, id, Err(starting()));
        };
        let epoch = self.launch.epoch;
        let pager = Arc::clone(&self.telemetry.span_pager);
        let page_bytes = proto::SPAN_PAGE_BYTES;
        self.dispatch(OperatedJob::new(
            Lane::Detached("work"),
            front,
            id,
            move |background| {
                let cached = service::lock(&pager).take_page(since, page_bytes);
                match cached {
                    Some(result) => result.map_err(anyhow::Error::from),
                    None => {
                        let cutoff = service::span::now();
                        operations::on_ranks(
                            background,
                            &binding,
                            &RankOperation::ReadSpans { since },
                        )
                        .and_then(|reports| {
                            let RankReports::Spans(processes) = reports else {
                                anyhow::bail!(
                                    "the processes responded to a read of their spans with \
                                         {reports:?}"
                                );
                            };
                            let spans = processes
                                .into_iter()
                                .flatten()
                                .filter(|span| span.end <= cutoff)
                                .collect();
                            Ok(service::lock(&pager)
                                .start_snapshot(spans, since, cutoff, page_bytes)?)
                        })
                    }
                }
                .map(|(spans, next)| {
                    Some(wire::operated::Reports::Spans(wire::Spans {
                        spans,
                        epoch,
                        next,
                    }))
                })
            },
        ));
    }

    /// What a job that changes the KV planes' segments reads: each scheduler's inbox, the head of
    /// the session, which states each change of them, and the weight binding.
    ///
    /// # Errors
    ///
    /// While the engine starts, or for an engine that holds no session head of its own.
    pub(in crate::process) fn segment_parts(
        &self,
    ) -> Result<(Vec<Sender<Message>>, StorageClient, Arc<WeightBinding>)> {
        let engine = self.engine.as_ref().ok_or_else(starting)?;
        let head = engine.execution.head.clone().context(
            "this engine holds no session with a Storage Server of its own, whose segments an \
             operation would change",
        )?;
        Ok((
            engine.inboxes(),
            head,
            Arc::clone(&engine.execution.binding),
        ))
    }

    /// Responds to the engine command `id` of front `front` with `Operated`: each rank's result,
    /// or why the command failed.
    pub(in crate::process) fn operated(
        &mut self,
        front: usize,
        id: u64,
        reports: Result<Option<wire::operated::Reports>>,
    ) {
        // Re-announce updated `HostResponses` whenever a pooled deployment handler faulted and
        // fell back to built-ins during the completed call.
        if self.engine.is_some()
            && self.services.handlers.metadata_version() != self.announced_handler_metadata
        {
            self.announce(true);
        }
        if let Ok(Some(wire::operated::Reports::ExpertAllocations(ref allocs))) = reports {
            let entries = parse_prepared_experts(allocs);
            let _ = self.step_control(EpochInput::RecordPreparedExperts(entries));
        }
        let mut fatal_unmap: Option<String> = None;
        let operated = match reports {
            // A program's modules are named by their digests: no module's bytes share the link
            // that carries the token events.
            Ok(Some(wire::operated::Reports::ProgramApplied(mut applied))) => {
                for module in applied
                    .builtins
                    .iter_mut()
                    .chain(applied.package.iter_mut())
                {
                    module.wasm = Vec::new();
                }
                wire::Operated {
                    id,
                    error: String::new(),
                    reports: Some(wire::operated::Reports::ProgramApplied(applied)),
                }
            }
            Ok(Some(wire::operated::Reports::HandledBytes(mut handled)))
                if handled.response.len() > proto::FETCH_MAX_BYTES =>
            {
                // A response longer than a message crosses in parts, each written whole before
                // the next, its last part within the `Operated` itself.
                let tail =
                    (handled.response.len() - 1) / proto::FETCH_MAX_BYTES * proto::FETCH_MAX_BYTES;
                let rest = handled.response.split_off(tail);
                for data in handled.response.chunks(proto::FETCH_MAX_BYTES) {
                    let part = wire::ResponsePart {
                        id,
                        data: data.to_vec(),
                    };
                    self.send(front, from_engine::Kind::ResponsePart(part), None);
                }
                handled.response = rest;
                wire::Operated {
                    id,
                    error: String::new(),
                    reports: Some(wire::operated::Reports::HandledBytes(handled)),
                }
            }
            Ok(reports) => wire::Operated {
                id,
                error: String::new(),
                reports,
            },
            Err(error) => {
                let message = format!("{error:#}");
                if crate::error::has_partial_unmap(&error) {
                    fatal_unmap = Some(format!(
                        "partial VMM unmap divergence during engine operation {id}: {message}"
                    ));
                }
                wire::Operated {
                    id,
                    error: message,
                    reports: None,
                }
            }
        };
        // A response too long for a message is refused at the sender and the connection carries
        // the next frame, so the daemon is told why instead of waiting for it.
        self.links.send_operated(front, id, operated);
        if let Some(reason) = fatal_unmap {
            tracing::error!(id, %reason);
            self.fail(
                reason.clone(),
                lifecycle::fault(proto::process::FaultKind::Release, reason, None),
            );
        }
    }

    /// `Tune`: the step values of a configuration revision. Every peer holds them before any
    /// scheduler of this process reads them, so a batch that names their revision reaches no
    /// rank that lacks them: they are relayed to the peers first, on a thread of their own, and
    /// then stored as the snapshot the schedulers share, which a step that runs does not see.
    /// Every scheduler inbox receives [`Message::Retune`] so even idle schedulers apply the new
    /// snapshot immediately. The control threads take what they read themselves at their next turn
    /// ([`EpochLoop::retune`]).
    pub(in crate::process) fn tune(&mut self, front: usize, tune: &proto::request::wire::Tune) {
        let ((binding, snapshot, schedulers), tuning) =
            match (self.engine.as_ref(), Tuning::of_command(tune)) {
                (None, _) => return self.operated(front, tune.id, Err(starting())),
                (_, None) => {
                    return self.operated(
                        front,
                        tune.id,
                        Err(anyhow::anyhow!("a step of no call")),
                    );
                }
                (Some(engine), Some(tuning)) => (
                    (
                        Arc::clone(&engine.execution.binding),
                        Arc::clone(&engine.schedulers.tuning),
                        engine.inboxes(),
                    ),
                    tuning,
                ),
            };
        let id = tune.id;
        self.dispatch(OperatedJob::new(
            Lane::Detached("work"),
            front,
            id,
            move |_| {
                binding
                    .on_peers(&RankOperation::Tune(Box::new(tuning.clone())))
                    .map(|_| {
                        snapshot.store(Arc::new(tuning));
                        for inbox in &schedulers {
                            let _ = inbox.send(Message::Retune);
                        }
                        None
                    })
                    .map_err(anyhow::Error::from)
            },
        ));
    }

    /// `HoldSanitizer`: pauses on-demand sanitizer launches while an epoch update prepares
    /// (`hold.held`), publishing the epoch's Gen 0 `GoldenRef` on the update's real
    /// `replay_batches` first when the epoch has none, or releases an existing hold
    /// (`!hold.held`). The sanitizer computes nothing outside an update.
    pub(in crate::process) fn hold_sanitizer(&mut self, front: usize, hold: &wire::HoldSanitizer) {
        let id = hold.id;
        let replay_batches: Vec<proto::replay::ReplayBatch> = if hold.replay_batches.is_empty() {
            Vec::new()
        } else {
            match service::msgpack::decode(&hold.replay_batches) {
                Ok(batches) => batches,
                Err(error) => {
                    return self.operated(
                        front,
                        id,
                        Err(anyhow::anyhow!(
                            "decoding HoldSanitizer replay_batches failed: {error}"
                        )),
                    );
                }
            }
        };

        if !hold.held {
            if let Some(sanitizer) = &self.sanitizer.handle {
                sanitizer.release_hold();
                self.grow_after_hold();
            } else {
                self.spawn_sanitizer();
            }
            return self.operated(front, id, Ok(None));
        }

        let Some(sanitizer) = self.sanitizer.handle.clone() else {
            return self.operated(front, id, Ok(None));
        };
        // The reference is published by the serving epoch itself, whose own KV cache gives the
        // room a raise of the publishing session lacks.
        let room = crate::process::updates::sanitizer_room(self.jobs.control());
        self.dispatch(OperatedJob::new(
            Lane::Detached("work"),
            front,
            id,
            move |_| {
                sanitizer.hold(replay_batches, Some(room));
                Ok(None)
            },
        ));
    }

    /// An attach `predecessor`'s front asked for ended: the daemon at `address` is a further
    /// front, told what this engine is, and the successor that may take `predecessor`'s streams
    /// over; a failed attach leaves `predecessor` without it. When `process` is present
    /// (cross-host leader handover), the new leader's process link replaces the previous one
    /// before announcing `State` on the new request front.
    pub(in crate::process) fn attached(
        &mut self,
        predecessor: usize,
        address: &str,
        attached: Result<(Connection, NonZeroU32)>,
        process: Option<Result<Connection>>,
    ) {
        if let Some(process) = process {
            match process
                .and_then(|connection| self.links.attach_process(connection, self.inbox.0.clone()))
            {
                Ok(next_link) => {
                    tracing::info!(
                        link = next_link,
                        "switched this engine's process interface to the attaching daemon"
                    );
                }
                Err(error) => {
                    tracing::warn!(
                        daemon = address,
                        error = %format!("{error:#}"),
                        "attaching the new process interface failed"
                    );
                    self.attach_ended(predecessor, None);
                    return;
                }
            }
        }
        let (connection, window) = match attached {
            Ok(attached) => attached,
            Err(error) => {
                // A failed hot restart, not this engine's end: the fronts it has serve on.
                tracing::warn!(daemon = address, error = %format!("{error:#}"), "an attach failed");
                self.attach_ended(predecessor, None);
                return;
            }
        };
        let front = match self
            .links
            .attach_front(connection, window, self.inbox.0.clone())
        {
            Ok(front) => front,
            Err(error) => {
                tracing::warn!(daemon = address, error = %format!("{error:#}"), "an attach failed");
                self.attach_ended(predecessor, None);
                return;
            }
        };
        self.attach_ended(predecessor, Some(front));
        let current = self.control.lifecycle();
        let state = wire::State {
            state: lifecycle::engine_state(current) as i32,
            info: self.links.announced.clone(),
            error: String::new(),
            stage: if current == Lifecycle::Starting {
                self.start_stage.to_owned()
            } else {
                String::new()
            },
            fault: None,
        };
        let kind = from_engine::Kind::State(state);
        let pages = if self.links.announced.is_some() {
            self.engine
                .as_ref()
                .map(|engine| engine.observability.live_pages.clone())
                .unwrap_or_default()
        } else {
            Vec::new()
        };
        let fds: Vec<std::os::fd::BorrowedFd<'_>> =
            pages.iter().filter_map(|page| page.descriptor()).collect();
        if fds.len() == pages.len() && !fds.is_empty() {
            self.links.send_with_descriptors(front, kind, &fds);
        } else {
            self.send(front, kind, None);
        }
        tracing::info!(daemon = address, front, "a daemon attached to this engine");
    }

    /// `ResizeCache`: a sleep, a wake, a growth or room made in the devices' quotas, each on the
    /// operations thread, responded with `Operated`.
    pub(in crate::process) fn resize_cache(&mut self, front: usize, resize: &wire::ResizeCache) {
        let id = resize.id;
        let change = wire::CacheChange::try_from(resize.change);
        if matches!(
            change,
            Ok(wire::CacheChange::Sleep | wire::CacheChange::Wake)
        ) && self.control.is_boundary_blocked()
        {
            return self.operated(front, id, Err(anyhow::anyhow!(lifecycle::BOUNDARY_REFUSAL)));
        }
        let (schedulers, head, binding) = match self.segment_parts() {
            Ok(parts) => parts,
            Err(error) => return self.operated(front, id, Err(error)),
        };

        let route = self
            .engine
            .as_ref()
            .and_then(|engine| engine.execution.groups.clone());
        let cancel = Arc::clone(&self.cancel);

        // A change of the cache reports nothing beyond its success.
        match change {
            Ok(wire::CacheChange::Sleep) => {
                self.dispatch(OperatedJob::new(
                    Lane::Serial,
                    front,
                    id,
                    move |background| {
                        let slept = operations::sleep(background, &schedulers, &head, &binding);
                        if slept.is_ok()
                            && let Some(route) = route.as_ref()
                        {
                            route.deactivate_collective_leases();
                        }
                        slept.map(|()| None)
                    },
                ));
            }
            Ok(wire::CacheChange::Wake) => {
                self.dispatch(OperatedJob::new(
                    Lane::Serial,
                    front,
                    id,
                    move |background| {
                        if let Some(route) = route.as_ref() {
                            route.activate_collective_leases(Some(&cancel))?;
                        }
                        operations::wake(background, &schedulers, &head, &binding).map(|_| None)
                    },
                ));
            }
            Ok(wire::CacheChange::Grow) => {
                self.request_grow(super::super::updates::GrowTrigger::Operated { front, id });
            }
            Ok(wire::CacheChange::Fraction) => {
                let (config, fractions) = match lowered_shares(&self.launch.engine_config, resize) {
                    Ok(lowered) => lowered,
                    Err(error) => return self.operated(front, id, Err(error)),
                };
                let wait = self.launch.engine_config.worker.join_timeout;
                let config = Box::new(config);
                self.dispatch(FnJob::new(
                    Lane::Serial,
                    move |background| {
                        let lowered = operations::set_shares(
                            background,
                            &schedulers,
                            &head,
                            &binding,
                            &fractions,
                            true,
                            wait,
                        );
                        (config, lowered)
                    },
                    move |(config, result), proc, _| {
                        // A relaunch of this process's ranks divides the shares it serves with.
                        if result.is_ok() {
                            proc.launch.engine_config = *config;
                            proc.sync_engine_config();
                        }
                        proc.operated(front, id, result.map(|()| None));
                    },
                ));
            }
            Ok(wire::CacheChange::Unspecified) | Err(_) => {
                let error = anyhow::anyhow!("a cache change that states no change");
                self.operated(front, id, Err(error));
            }
        }
    }
}

/// The engine configuration `resize` sets the shares of the GPUs of, and every deployment rank's
/// share of its GPU under it, by the rank's number (`WorkerGroupConfig::device_fraction`).
///
/// # Errors
///
/// A limit that is no fraction of a GPU in `(0, 1]`, or a rank the configuration's groups do not
/// place.
pub(in crate::process) fn lowered_shares(
    config: &proto::config::EngineConfig,
    resize: &wire::ResizeCache,
) -> Result<(proto::config::EngineConfig, BTreeMap<u32, f64>)> {
    let limit = |fraction: f64| fraction.is_finite() && fraction > 0.0 && fraction <= 1.0;
    anyhow::ensure!(
        limit(resize.deployment_fraction) && resize.group_fractions.values().copied().all(limit),
        "the GPUs' limits must be fractions in (0, 1]"
    );
    let mut lowered = config.clone();
    lowered.mem_fraction_static = resize.deployment_fraction;
    for group in &mut lowered.parallel.worker_groups {
        if let Some(&fraction) = resize.group_fractions.get(group.id.0.as_str()) {
            group.mem_fraction_static = Some(fraction);
        }
    }
    let fractions = device_fractions(&lowered)?;
    Ok((lowered, fractions))
}

/// The fraction of its GPU each rank of `config` states as its quota limit, by rank: its group's
/// `mem_fraction_static`, or the deployment's where the group states none.
///
/// # Errors
///
/// A rank the configuration's groups do not place.
pub(in crate::process) fn device_fractions(
    config: &proto::config::EngineConfig,
) -> Result<BTreeMap<u32, f64>> {
    let groups = &config.parallel.worker_groups;
    let ranks: usize = groups.iter().map(|group| group.ranks.len()).sum();
    let mut fractions = BTreeMap::new();
    for rank in 0..ranks {
        let (group, position) = proto::config::WorkerGroupConfig::member_rank(groups, rank)
            .with_context(|| format!("the deployment's worker groups place no rank {rank}"))?;
        let placed = &groups[group].ranks[position];
        let fraction = proto::config::WorkerGroupConfig::device_fraction(
            groups,
            placed,
            config.mem_fraction_static,
        );
        fractions.insert(u32::try_from(rank)?, fraction);
    }
    Ok(fractions)
}

/// Why an operation is refused while the engine starts.
pub(in crate::process) fn starting() -> anyhow::Error {
    anyhow::anyhow!("the engine is starting and holds nothing to operate on yet")
}

/// Each rank's report of an expert commit, as an `Operated` response states them.
pub(in crate::process) fn weight_reports(reports: Vec<WeightsUpdated>) -> wire::operated::Reports {
    wire::operated::Reports::WeightReports(wire::WeightReports {
        ranks: reports
            .into_iter()
            .map(|report| wire::WeightReport {
                group: report.group,
                rank: report.rank,
                moved: report.moved as u64,
            })
            .collect(),
    })
}

/// Every rank's reports of an operation the daemon commands on every rank, as an `Operated`
/// response states them: none for an operation that reports nothing.
fn rank_reports(reports: RankReports) -> Option<wire::operated::Reports> {
    use wire::operated::Reports;

    Some(match reports {
        RankReports::None => return None,
        RankReports::ExpertAllocations(ranks) => {
            Reports::ExpertAllocations(wire::ExpertAllocations {
                ranks: ranks
                    .into_iter()
                    .map(|allocation| wire::ExpertAllocation {
                        order: allocation
                            .orders
                            .into_iter()
                            .map(|(module, experts)| (module, wire::ExpertOrder { experts }))
                            .collect(),
                        gpu: allocation.gpu.to_vec(),
                        bytes: allocation.bytes,
                    })
                    .collect(),
            })
        }
        RankReports::Adapters(ranks) => Reports::AdapterReports(wire::AdapterReports {
            ranks: ranks
                .into_iter()
                .map(|report| wire::AdapterReport {
                    slot: report.slot,
                    tensors: report.tensors,
                })
                .collect(),
        }),
        // A read of the spans responds with its own message ([`EpochLoop::read_spans`]).
        RankReports::Spans(_) => return None,
    })
}

/// Returns whether `report` indicates a fault that may have poisoned a GPU context or left
/// workers, collectives, or the operations lane wedged, requiring immediate process exit without
/// attempting in-process epoch teardown.
///
/// Candidate-epoch rejections and recoverable failures (`FaultKind::Start`, `Promote`, `Drain`,
/// `Commit`, `Rollback`, `Release`, `Scheduler`, `Weights`, `Work`, and orderly `ProcessExit`)
/// remain non-sticky by default; `EpochLoop::end` still escalates to sticky if a worker fault,
/// unhealthy `DeviceRuntime`, or failed `Engine::close` teardown is observed.
pub(in crate::process) fn report_requires_sticky_fault(report: &proto::process::Report) -> bool {
    match &report.kind {
        Some(report::Kind::Stalled(_)) => true,
        Some(report::Kind::Fault(fault)) => matches!(
            proto::process::FaultKind::try_from(fault.kind),
            Ok(proto::process::FaultKind::Device | proto::process::FaultKind::Operations)
        ),
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    use std::os::unix::net::UnixStream;
    use std::time::Duration;

    use proto::request::RequestId;
    use proto::request::wire::{self, event, from_engine};
    use service::Connection;

    use super::super::EpochLoop;
    use super::super::lifecycle;
    use crate::process::ingress::requests::RequestStream;

    /// An engine whose epoch fails tells its daemon front that it failed before any request it
    /// holds leaves it as migratable: a daemon that read the migration first would submit the
    /// request again to this engine, which it still read as serving, and lose it with the
    /// process.
    #[test]
    fn a_failing_engine_tells_its_daemon_before_its_requests_leave_as_migratable() {
        let (engine_requests, daemon_requests) = UnixStream::pair().unwrap();
        let (engine_process, _daemon_process) = UnixStream::pair().unwrap();
        let mut main = EpochLoop::new(
            Connection::new(engine_requests).unwrap(),
            std::num::NonZeroU32::MIN,
            proto::Version(proto::ENGINE_INTERFACE.newest()),
            Connection::new(engine_process).unwrap(),
            testkit::serving::launch(),
        )
        .unwrap();
        main.requests
            .streams
            .insert(RequestId(7), RequestStream::new(0, RequestId(7), 0));

        let reason = "a main process of this epoch was lost: rank 1's engine process".to_owned();
        main.fail(
            reason.clone(),
            lifecycle::fault(proto::process::FaultKind::ProcessExit, reason, None),
        );

        let mut daemon = Connection::new(daemon_requests).unwrap();
        let mut frames = Vec::new();
        while let Some(frame) = daemon
            .recv::<wire::FromEngine>(Duration::from_secs(1))
            .unwrap()
        {
            frames.push(match frame.kind {
                Some(from_engine::Kind::State(state))
                    if state.state == wire::EngineState::Failed as i32 =>
                {
                    "failed"
                }
                Some(from_engine::Kind::Event(wire::Event {
                    kind: Some(event::Kind::Migratable(_)),
                    ..
                })) => "migratable",
                _ => "other",
            });
        }
        assert_eq!(frames, ["failed", "migratable"]);
    }

    /// A fraction change sets each GPU's share directly and rejects fractions outside `(0, 1]`.
    #[test]
    fn a_resize_validates_and_lowers_shares() {
        let config = testkit::serving::launch().engine_config;
        let resize = |deployment_fraction: f64| wire::ResizeCache {
            change: wire::CacheChange::Fraction as i32,
            deployment_fraction,
            ..wire::ResizeCache::default()
        };

        let (lowered, fractions) =
            super::lowered_shares(&config, &resize(0.85)).expect("a valid GPU share");
        assert!((lowered.mem_fraction_static - 0.85).abs() < 1e-12);
        assert!(!fractions.is_empty());
        assert!(
            fractions.values().all(|share| (share - 0.85).abs() < 1e-12),
            "{fractions:?}"
        );

        assert!(super::lowered_shares(&config, &resize(0.0)).is_err());
        assert!(super::lowered_shares(&config, &resize(1.5)).is_err());
    }

    #[test]
    fn hold_sanitizer_rejects_corrupt_replay_batches() {
        let (engine_requests, daemon_requests) = UnixStream::pair().unwrap();
        let (engine_process, _daemon_process) = UnixStream::pair().unwrap();
        let mut main = EpochLoop::new(
            Connection::new(engine_requests).unwrap(),
            std::num::NonZeroU32::MIN,
            proto::Version(proto::ENGINE_INTERFACE.newest()),
            Connection::new(engine_process).unwrap(),
            testkit::serving::launch(),
        )
        .unwrap();

        main.hold_sanitizer(
            0,
            &wire::HoldSanitizer {
                id: 99,
                held: true,
                replay_batches: vec![0xc1, 0xff, 0x00],
            },
        );

        let mut daemon = Connection::new(daemon_requests).unwrap();
        let frame = daemon
            .recv::<wire::FromEngine>(Duration::from_secs(1))
            .unwrap()
            .expect("Operated error reply");
        match frame.kind {
            Some(from_engine::Kind::Operated(operated)) => {
                assert_eq!(operated.id, 99);
                assert!(
                    operated
                        .error
                        .contains("decoding HoldSanitizer replay_batches failed"),
                    "unexpected error: {}",
                    operated.error
                );
            }
            other => panic!("expected Operated error frame, got {other:?}"),
        }
    }

    #[test]
    fn report_sticky_classification_isolates_candidate_and_recoverable_faults() {
        use proto::process::{FaultKind, Stalled, report};

        assert!(super::report_requires_sticky_fault(&lifecycle::fault(
            FaultKind::Device,
            "CUDA_ERROR_ILLEGAL_ADDRESS".to_owned(),
            Some(0),
        )));
        assert!(super::report_requires_sticky_fault(&lifecycle::fault(
            FaultKind::Operations,
            "operations lane exited".to_owned(),
            None,
        )));
        assert!(super::report_requires_sticky_fault(&lifecycle::report(
            report::Kind::Stalled(Stalled {
                generation: 0,
                batch: "1".to_owned(),
                job: "step".to_owned(),
                elapsed_ms: 30_000,
            }),
        )));

        for non_sticky in [
            FaultKind::Start,
            FaultKind::Promote,
            FaultKind::Drain,
            FaultKind::Commit,
            FaultKind::Rollback,
            FaultKind::Release,
            FaultKind::Scheduler,
            FaultKind::Weights,
            FaultKind::Work,
            FaultKind::ProcessExit,
            FaultKind::Unspecified,
        ] {
            assert!(
                !super::report_requires_sticky_fault(&lifecycle::fault(
                    non_sticky,
                    "recoverable failure".to_owned(),
                    None,
                )),
                "{non_sticky:?} must not force sticky_fault unconditionally"
            );
        }
    }
}

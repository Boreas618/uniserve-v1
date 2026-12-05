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
use std::sync::{Arc, Mutex};

use anyhow::{Context as _, Result};
use crossbeam_channel::Sender;
use proto::config::Tuning;
use service::Connection;

use super::lifecycle::{self, Lifecycle, Update};
use super::{Completed, Job, MainProcess, daemon, epoch, generation, operations, shapes};
use crate::executor::messages::{RankOperation, RankReports};
use crate::memory::client::StorageClient;
use crate::process::binding::WeightsUpdated;
use crate::scheduler::Message;

impl MainProcess {
    /// States the lifecycle state the engine is in on every live front, `described` with what it
    /// serves ([`Self::engine_info`]), which the daemon records from the state a start or a
    /// promotion ends in. A state that changes nothing the engine serves (`Draining`, a drained
    /// `Parked`, `Stopped`) is stated without it.
    pub(super) fn announce(&mut self, described: bool) {
        let info = if described {
            self.announced = self.engine_info();
            self.announced.clone()
        } else {
            None
        };
        let state = wire::State {
            state: self.lifecycle.state() as i32,
            info,
            error: String::new(),
        };
        tracing::info!(state = ?self.lifecycle.state(), "stating what this engine is");
        self.broadcast(&from_engine::Kind::State(state));
    }

    /// What the daemon records of this engine: the limits every request is checked against, its
    /// schedulers, the batch its workers were started for and the page seeds of its cache
    /// groups. `None` before the start ended.
    ///
    /// A process with no scheduler (a peer) states its limits and no scheduler. It states no KV
    /// cache segments: nothing of the cache is passed to another epoch, which learns the buffer
    /// pool's cache by `List`.
    pub(super) fn engine_info(&self) -> Option<wire::EngineInfo> {
        let engine = self.engine.as_ref()?;

        // The seeds of every cache group the rank computes, bound to the numerics the serving
        // generation computes with, as the schedulers root the chains of its blocks at them: two
        // epochs state equal seeds only where their weights, page layouts and numerics agree.
        let prefix_seeds = engine
            .capacities
            .iter()
            .map(|(_, capacity)| capacity)
            .find(|capacity| !capacity.seeds.is_empty())
            .map(|capacity| {
                capacity
                    .seeds
                    .iter()
                    .map(|seed| engine.numerics.key(seed).0.to_vec())
                    .collect()
            })
            .unwrap_or_default();

        // A bound no captured bucket states binds nothing, which the wire states as zero.
        let max_batch = u32::try_from(engine.ceilings.rows).unwrap_or(0);
        let max_num_batched_tokens = match engine.ceilings.tokens {
            u32::MAX => 0,
            tokens => u64::from(tokens),
        };
        Some(wire::EngineInfo {
            limits: Some((&engine.limits).into()),
            schedulers: u32::try_from(engine.schedulers.len()).unwrap_or(u32::MAX),
            capacity: Some(wire::BatchCapacity {
                max_batch,
                max_num_batched_tokens,
                max_running_requests: u32::try_from(engine.max_running_requests)
                    .unwrap_or(u32::MAX),
            }),
            segments: Vec::new(),
            prefix_seeds,
            stats_period_ms: u32::try_from(crate::scheduler::STATS_PERIOD.as_millis())
                .unwrap_or(u32::MAX),
        })
    }

    /// One scheduler's statistics of the last second: forwarded to every front, and counted into
    /// the metrics. The scheduler's step, batch and policy counts are lifetime values, of which
    /// the metrics state the sum over the schedulers; its tokens are the interval's, which the
    /// metrics sum since the start.
    pub(super) fn stats(&mut self, scheduler: usize, stats: SchedulerStats) {
        let lifetime = [stats.steps, stats.step_counter, stats.schedule_calls];
        if self.lifetime.len() <= scheduler {
            self.lifetime.resize(scheduler + 1, [0; 3]);
        }
        let before = std::mem::replace(&mut self.lifetime[scheduler], lifetime);
        let grown = |index: usize| lifetime[index].saturating_sub(before[index]);
        self.metrics.steps += grown(0);
        self.metrics.batches += grown(1);
        self.metrics.schedule_calls += grown(2);
        self.metrics.tokens += stats.batch_tokens;

        let rank = u32::try_from(scheduler).unwrap_or(u32::MAX);
        let depth = u32::try_from(stats.num_waiting_reqs).unwrap_or(u32::MAX);
        match self
            .metrics
            .queue
            .iter_mut()
            .find(|queue| queue.rank == rank)
        {
            Some(queue) => queue.depth = depth,
            None => self.metrics.queue.push(wire::QueueDepth { rank, depth }),
        }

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
    /// device interface the process runs (`worker_config.device_check`) checked and refused since
    /// the previous metrics (`platform::trace::take_conformance`), which the daemon records as
    /// `hlse_conformance_inputs_total`, `hlse_conformance_refusals_total` and a `conformance` log
    /// event per refused operation kept.
    pub(super) fn metrics(&mut self) {
        let Some(engine) = self.engine.as_ref() else {
            return;
        };
        let (mut device_ns, mut kernel_launches) = (0, 0);
        for worker in &engine.workers {
            let (_, forward_ns, launches) = worker.counters();
            device_ns += forward_ns;
            kernel_launches += launches;
        }
        self.metrics.device_ns = device_ns;
        self.metrics.kernel_launches = kernel_launches;
        self.metrics.memory = engine.binding.memory();
        self.metrics.weights = engine.binding.weights();
        self.metrics.schedule_refusals = service::lock(&self.router).take_refusals();
        self.metrics.conformance = platform::trace::take_conformance()
            .into_iter()
            .map(|checked| wire::Conformance {
                checker: checked.checker.to_owned(),
                inputs: checked.inputs,
                refusals: checked.refusals,
                refused: checked
                    .refused
                    .into_iter()
                    .map(|refused| wire::ConformanceRefusal {
                        operation: refused.refusal.op.to_owned(),
                        rule: format!("{:?}", refused.refusal.rule),
                        input: refused.input,
                    })
                    .collect(),
            })
            .collect();

        let metrics = self.metrics.clone();
        self.broadcast(&from_engine::Kind::Metrics(metrics));
    }

    /// The watchdog's rule at `now` and the metrics' second: a job a worker has been inside
    /// for the stall bound is a stall, which fails the epoch. A change of the ranks' weights that
    /// failed part of the way fails it too.
    pub(super) fn watch(&mut self, now: Instant) {
        if now >= self.next_metrics {
            self.metrics();
            self.next_metrics = now + self.launch.engine_config.worker.report_period;
        }
        let Some(engine) = self.engine.as_ref() else {
            return;
        };

        let in_flight = self.in_flight();
        let mut failure = None;
        if let Some((rank, stall)) = self.watchdog.stalls(now, &in_flight).into_iter().next() {
            let job = engine
                .workers
                .get(rank)
                .and_then(|worker| worker.performing())
                .unwrap_or_default();
            let reason = format!(
                "a job of rank {rank} ({job}) ran {} ms, past the stall bound",
                stall.running_ms
            );
            let stalled = lifecycle::report(report::Kind::Stalled(proto::process::Stalled {
                generation: self.generation,
                batch: stall
                    .batch_id
                    .map(|batch| batch.to_string())
                    .unwrap_or_default(),
                job,
                elapsed_ms: stall.running_ms,
            }));
            failure = Some((reason, stalled));
        }

        self.watchdog.settled(&in_flight);

        if failure.is_none()
            && let Some(reason) = engine.binding.poisoned()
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
    pub(super) fn faulted(&mut self, rank: usize) {
        let Some(worker) = self
            .engine
            .as_ref()
            .and_then(|engine| engine.workers.get(rank))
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
        self.fail(reason, fault);
    }

    /// What each worker of the process has in flight, in rank order, as the watchdog reads it.
    pub(super) fn in_flight(&self) -> Vec<Option<(Instant, Option<BatchId>)>> {
        self.engine.as_ref().map_or_else(Vec::new, |engine| {
            engine
                .workers
                .iter()
                .map(|worker| worker.in_flight())
                .collect()
        })
    }

    /// The epoch fails for `reason`: every front is told why, then every request this engine
    /// holds ends as migratable, the daemon receives `report`, and the process ends without its
    /// orderly close. A failure after the first changes nothing more.
    pub(super) fn fail(&mut self, reason: String, report: proto::process::Report) {
        if self.lifecycle == Lifecycle::Failed {
            return;
        }
        tracing::error!(%reason, "the epoch fails");
        self.lifecycle = Lifecycle::Failed;
        // A front reads its frames in order: told first that this engine failed, a daemon holds
        // the requests that then leave it until another engine serves. Told after, it would
        // submit them again to this engine, which still reads as serving, and lose them with it.
        self.broadcast(&from_engine::Kind::State(wire::State {
            state: wire::EngineState::Failed as i32,
            info: None,
            error: reason.clone(),
        }));
        self.lose();
        self.report(report);
        self.ending = Some(Err(anyhow::anyhow!(reason)));
    }

    /// A batch computed non-finite logits for `requests`: each is reported, and a generation on
    /// trial rolls back by itself; outside a trial the daemon decides.
    pub(super) fn numerical_fault(&mut self, batch: BatchId, requests: Vec<RequestId>) {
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
        if let Some(generation) = lifecycle::fault_on_trial(self.lifecycle, &mut self.update) {
            let reason = format!(
                "batch {} of generation {generation} computed non-finite logits",
                batch.0
            );
            self.roll_back(generation, true, reason);
        }
    }

    /// The schedule of scheduler `scheduler` faulted and the previous one serves again; a
    /// generation on trial rolls back by itself.
    pub(super) fn schedule_rolled_back(&mut self, scheduler: usize, reason: String) {
        let report = lifecycle::report(report::Kind::ScheduleRolledBack(
            proto::process::ScheduleRolledBack {
                scheduler: u32::try_from(scheduler).unwrap_or(u32::MAX),
                reason: reason.clone(),
            },
        ));
        self.report(report);

        if let Some(generation) = lifecycle::fault_on_trial(self.lifecycle, &mut self.update) {
            let reason = format!("the schedule of generation {generation} faulted: {reason}");
            self.roll_back(generation, true, reason);
        }
    }

    /// Sends one report on the process interface. A report is unasked, so one the daemon cannot
    /// read costs its record and not the engine's service.
    pub(super) fn report(&mut self, report: proto::process::Report) {
        // A report of the generation update in flight names it, unless its sender named the
        // update another command of which caused it.
        let report = super::lifecycle::tagged(report, self.updating);
        tracing::info!(report = ?report.kind, "reporting to the daemon");
        let mut link = service::lock(&self.process);
        let Some(process) = link.as_mut() else {
            tracing::debug!("the process interface closed; a report goes nowhere");
            return;
        };
        if let Err(error) = super::daemon::report(process, report) {
            tracing::warn!(%error, "reporting to the daemon failed");
        }
    }

    /// Sends one frame to every live front: every daemon keeps its own record of the engine.
    pub(super) fn broadcast(&mut self, kind: &from_engine::Kind) {
        for front in 0..self.fronts.len() {
            self.send(front, kind.clone(), None);
        }
    }
}

impl MainProcess {
    /// Runs `operation`, an operation the daemon commands on every rank, beside the batches, and
    /// responds command `id` of front `front` with every rank's reports; an operation the command
    /// could not state is refused, and so is one while the engine starts.
    pub(super) fn on_ranks(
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
            .map(|engine| Arc::clone(&engine.binding))
        else {
            return self.operated(front, id, Err(starting()));
        };
        self.work(Box::new(move || {
            let reports = operations::on_ranks(&binding, &operation).map(rank_reports);
            Completed::Operated {
                front,
                id,
                result: Box::new(reports),
            }
        }));
    }

    /// `ReadSpans`: one page of every process's spans, this one's and its peers', that ended at
    /// or after `since` (`service::span::Pager`), with the epoch that qualifies their batch ids.
    /// Pages are capped well below `proto::SPAN_PAGE_BYTES` (1 MiB) and served from a bounded
    /// snapshot captured once on the first page so live token events on the shared front socket
    /// are not blocked behind multi-megabyte synchronous writes or repeated ring scans.
    pub(super) fn read_spans(&mut self, front: usize, id: u64, since: u64) {
        /// Page budget for `ReadSpans` responses on the shared request socket so live token
        /// frames interleave with sub-millisecond jitter.
        const STREAM_SPAN_PAGE_BYTES: usize = 1 << 20;

        let Some(binding) = self
            .engine
            .as_ref()
            .map(|engine| Arc::clone(&engine.binding))
        else {
            return self.operated(front, id, Err(starting()));
        };
        let epoch = self.launch.epoch;
        // A daemon of an interface before `proto::HANDLER_SPANS` decodes no span of the
        // `handler` process: its pages leave them out.
        let handler_spans = self.agreed.0 >= proto::HANDLER_SPANS;
        let pager = Arc::clone(&self.span_pager);
        let page_bytes = STREAM_SPAN_PAGE_BYTES.min(proto::SPAN_PAGE_BYTES);
        self.work(Box::new(move || {
            let cached = service::lock(&pager).take_page(since, page_bytes);
            let read = match cached {
                Some(result) => result.map_err(anyhow::Error::from),
                None => {
                    let cutoff = service::span::now();
                    operations::on_ranks(&binding, &RankOperation::ReadSpans { since }).and_then(
                        |reports| {
                            let RankReports::Spans(processes) = reports else {
                                anyhow::bail!(
                                    "the processes responded to a read of their spans with \
                                     {reports:?}"
                                );
                            };
                            let spans = processes
                                .into_iter()
                                .flatten()
                                .filter(|span| {
                                    (handler_spans
                                        || span.process != service::span::Process::Handler)
                                        && span.end <= cutoff
                                })
                                .collect();
                            Ok(service::lock(&pager)
                                .start_snapshot(spans, since, cutoff, page_bytes)?)
                        },
                    )
                }
            }
            .map(|(spans, next)| {
                Some(wire::operated::Reports::Spans(wire::Spans {
                    spans,
                    epoch,
                    next,
                }))
            });
            Completed::Operated {
                front,
                id,
                result: Box::new(read),
            }
        }));
    }

    /// What a job that changes the KV planes' segments reads: each scheduler's inbox, the head of
    /// the session, which states each change of them, and the weight binding.
    ///
    /// # Errors
    ///
    /// While the engine starts, or for an engine that holds no session head of its own.
    #[expect(
        clippy::type_complexity,
        reason = "the three parts a segment job takes, each its own owner's type"
    )]
    pub(super) fn segment_parts(
        &self,
    ) -> Result<(
        Vec<Sender<Message>>,
        Arc<Mutex<StorageClient>>,
        Arc<crate::process::binding::WeightBinding>,
    )> {
        let engine = self.engine.as_ref().ok_or_else(starting)?;
        let head = engine.head.clone().context(
            "this engine holds no session with a Storage Server of its own, whose segments an \
             operation would change",
        )?;
        Ok((engine.inboxes(), head, Arc::clone(&engine.binding)))
    }

    /// Responds to the engine command `id` of front `front` with `Hooked`: each rank's result, or why
    /// the command failed.
    pub(super) fn operated(
        &mut self,
        front: usize,
        id: u64,
        reports: Result<Option<wire::operated::Reports>>,
    ) {
        let operated = match reports {
            // A program's modules are named by their digests: no module's bytes share the link
            // that carries the token events (`proto::MODULES_BY_DIGEST`).
            Ok(Some(wire::operated::Reports::ProgramApplied(mut applied)))
                if self.agreed.0 >= proto::MODULES_BY_DIGEST =>
            {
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
            Err(error) => wire::Operated {
                id,
                error: format!("{error:#}"),
                reports: None,
            },
        };
        // A response too long for a message is refused at the sender and the connection carries
        // the next frame, so the daemon is told why instead of waiting for it.
        let Some(Some(connection)) = self.fronts.get_mut(front) else {
            return;
        };
        let sent = daemon::send(connection, from_engine::Kind::Operated(operated), None);
        let refused = match sent {
            Ok(()) => return,
            Err(error) if error.kind() == std::io::ErrorKind::InvalidInput => error,
            Err(error) => {
                tracing::warn!(%error, front, "writing to a daemon front failed");
                return;
            }
        };
        let operated = wire::Operated {
            id,
            error: format!("the response cannot be sent: {refused}"),
            reports: None,
        };
        self.send(front, from_engine::Kind::Operated(operated), None);
    }

    /// `Tune`: the step values of a configuration revision. Every peer holds them before any
    /// scheduler of this process reads them, so a batch that names their revision reaches no
    /// rank that lacks them: they are relayed to the peers first, on a thread of their own, and
    /// then stored as the snapshot the schedulers share, which a step that runs does not see.
    /// Every scheduler inbox receives [`Message::Retune`] so even idle schedulers apply the new
    /// snapshot immediately. The control threads take what they read themselves at their next turn
    /// ([`MainProcess::retune`]).
    pub(super) fn tune(&mut self, front: usize, tune: &proto::request::wire::Tune) {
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
                        Arc::clone(&engine.binding),
                        Arc::clone(&engine.tuning),
                        engine.inboxes(),
                    ),
                    tuning,
                ),
            };
        let id = tune.id;
        self.work(Box::new(move || {
            let relayed = binding
                .on_peers(&RankOperation::Tune(Box::new(tuning.clone())))
                .map(|_| {
                    snapshot.store(Arc::new(tuning));
                    for inbox in &schedulers {
                        let _ = inbox.send(Message::Retune);
                    }
                    None
                })
                .map_err(anyhow::Error::from);
            Completed::Operated {
                front,
                id,
                result: Box::new(relayed),
            }
        }));
    }

    /// `HoldShadow`: holds the resident shadow sandbox ended while an epoch update prepares, or
    /// releases the hold. A hold ends the sandbox on a thread of its own, its members on the
    /// peers' hosts included, and responds once every process of it was reaped: the leader starts
    /// the update's targets only then, so their sandboxes and starts take the device memory this
    /// one held. A release starts the sandbox again, which computes its baseline in the
    /// background, and responds at once. An engine that runs no sandbox only responds.
    pub(super) fn hold_shadow(&mut self, front: usize, hold: &wire::HoldShadow) {
        self.shadow_held = hold.held;
        if !hold.held {
            self.spawn_shadow();
            return self.operated(front, hold.id, Ok(None));
        }

        let Some(sandbox) = self.shadow.take() else {
            return self.operated(front, hold.id, Ok(None));
        };
        let id = hold.id;
        self.work(Box::new(move || {
            sandbox.close();
            Completed::Operated {
                front,
                id,
                result: Box::new(Ok(None)),
            }
        }));
    }

    /// `ApplyProgram`: replaces the serving generation's packages (the built-in packages and the
    /// deployment's) with `req`'s at the next step boundary (`Effect::Program`) when their modules
    /// compute on the devices as the serving ones do (`modules::computes_alike`: every layer's
    /// device slice and the device probe attachments are the same), so only host code differs;
    /// the models, kernels, graphs and contexts keep serving untouched.
    ///
    /// The target's modules are built here, or installed from the bytes a sibling replica built
    /// (`req.built_builtins`, `req.built`), and validated (its schedule, its handler) before any
    /// serving state changes. A target that computes otherwise replies
    /// `ProgramApplied { swapped: false }` with nothing changed, its modules kept for the
    /// generation that follows. Either reply hands back the target's modules for the siblings.
    pub(super) fn apply_program(&mut self, front: usize, req: wire::ApplyProgram) {
        let id = req.id;
        if let Some(refusal) = self.lifecycle.boundary_refusal() {
            return self.operated(front, id, Err(anyhow::anyhow!("{refusal}")));
        }
        if self.update != super::lifecycle::Update::Steady {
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
        let binding = Arc::clone(&engine.binding);
        let schedulers = engine.inboxes();
        let router = Arc::clone(&self.router);
        let pooled = self.handlers.idle();
        let chat = Arc::clone(&self.chat);
        let serving = (self.options.builtins.clone(), self.options.package.clone());
        let target = (
            proto::config::Package {
                directory: req.builtins,
                digest: req.builtins_digest,
                kernels: proto::config::Package::kernels_of(req.builtins_kernels),
            },
            req.directory.map(|directory| proto::config::Package {
                directory,
                digest: req.digest,
                kernels: proto::config::Package::kernels_of(req.kernels),
            }),
        );
        let handed = (
            req.built_builtins.map(crate::modules::Built::from),
            req.built.map(crate::modules::Built::from),
        );

        // The program a swap replaced, kept ready since: it swaps at the next step, nothing
        // built, compared or instantiated. Any other program drops it.
        if let Some(kept) = self.kept_program.take()
            && kept.target == target
        {
            return self.install_program(front, id, kept);
        }

        self.work(Box::new(move || {
            let prepared = (|| -> Result<Program> {
                let installing = std::time::Instant::now();
                let builtins = crate::modules::installed(&target.0, handed.0.as_ref())?;
                let module = target
                    .1
                    .as_ref()
                    .map(|package| crate::modules::installed(package, handed.1.as_ref()))
                    .transpose()?;
                service::logging::phase("install", installing);
                let alike = service::logging::timed("alike", || -> nn::Result<bool> {
                    if crate::probes::device(&serving.0, serving.1.as_ref())
                        != crate::probes::device(&target.0, target.1.as_ref())
                    {
                        return Ok(false);
                    }
                    crate::modules::computes_alike(
                        (&serving.0, serving.1.as_ref()),
                        (&target.0, target.1.as_ref()),
                    )
                })?;
                // Read the modules back after `computes_alike` so any on-demand slice digest is
                // carried in `Built` when handing the compiled module to sibling processes.
                let built = (
                    crate::modules::module(&target.0)
                        .map(|cached| crate::modules::Built::of(&cached))
                        .unwrap_or_else(|_| crate::modules::Built::of(&builtins)),
                    match (&target.1, &module) {
                        (Some(package), Some(loaded)) => Some(
                            crate::modules::module(package)
                                .map(|cached| crate::modules::Built::of(&cached))
                                .unwrap_or_else(|_| crate::modules::Built::of(loaded)),
                        ),
                        _ => None,
                    },
                );
                if !alike {
                    return Ok(Program::Generation(built));
                }

                // The target's host programs are instantiated, and so validated, before any
                // serving state changes: every scheduler's schedule, the router's registry and
                // the handlers the next calls take.
                let checking = std::time::Instant::now();
                if schedulers.is_empty() {
                    crate::scheduler::Scheduler::check_schedule(&builtins, module.as_ref())
                        .map_err(|fault| anyhow::anyhow!("the program's schedule: {fault}"))?;
                }
                let instances = Instances::prepare(
                    (&schedulers, &router, pooled),
                    (&target.0, target.1.as_ref()),
                    (&builtins, module.as_ref()),
                )?;
                chat.check_processor(&builtins, module.as_ref())
                    .map_err(|error| anyhow::anyhow!("the program's processor: {error}"))?;
                service::logging::phase("check", checking);
                service::logging::timed("peers", || {
                    binding.on_peers(&RankOperation::ServeProbes {
                        builtins: target.0.clone(),
                        package: target.1.clone(),
                        built: Box::new(built.clone()),
                    })
                })?;
                Ok(Program::Swap(Box::new(ProgramReady {
                    target: target.clone(),
                    schedule: (builtins, module),
                    built,
                    instances,
                })))
            })();
            match prepared {
                Ok(Program::Swap(program)) => Completed::InstallProgram { front, id, program },
                Ok(Program::Generation(built)) => Completed::Operated {
                    front,
                    id,
                    result: Box::new(Ok(Some(program_applied(false, built)))),
                },
                Err(error) => Completed::Operated {
                    front,
                    id,
                    result: Box::new(Err(error)),
                },
            }
        }));
    }

    /// `MeasureRoom`: what a generation update that captures the graphs again (`recapture`) or
    /// of the command's graph options would take on every rank's device beside the serving
    /// graphs, measured on a thread of its own ([`generation::room`]); nothing is loaded.
    pub(super) fn measure_room(
        &mut self,
        front: usize,
        measure: proto::request::wire::MeasureRoom,
    ) {
        let Some(engine) = self.engine.as_ref() else {
            return self.operated(front, measure.id, Err(starting()));
        };
        let workers = engine.workers.clone();
        let binding = Arc::clone(&engine.binding);
        let (id, recapture) = (measure.id, measure.recapture);
        let stated = measure
            .graphs
            .map(proto::config::GraphOptions::try_from)
            .transpose()
            .map_err(|error| anyhow::anyhow!("the generation's graph options: {error}"));
        let options = stated.and_then(|stated| match stated {
            Some(stated) if stated != self.options => {
                // A generation whose packages' probes attach to other device functions captures
                // every graph again, with the stamps moved.
                let recapture = crate::probes::device(&stated.builtins, stated.package.as_ref())
                    != crate::probes::device(&self.options.builtins, self.options.package.as_ref());
                let runners = shapes::runner_options(&self.launch.engine_config, &stated)?;
                let reshapes = stated.reshapes(&self.options);
                Ok(Some(generation::Options {
                    stated,
                    runners,
                    reshapes,
                    recapture,
                    serving: self.options.clone(),
                }))
            }
            _ => Ok(None),
        });
        let options = match options {
            Ok(options) => options,
            Err(error) => return self.operated(front, id, Err(error)),
        };
        self.work(Box::new(move || {
            let rooms =
                generation::room(&workers, &binding, (recapture, options.as_ref())).map(|rooms| {
                    let devices = rooms
                        .into_iter()
                        .map(|room| wire::DeviceRoom {
                            gpu: room.gpu.to_vec(),
                            extra: room.extra,
                            room: room.room,
                        })
                        .collect();
                    Some(wire::operated::Reports::Rooms(wire::Rooms { devices }))
                });
            Completed::Operated {
                front,
                id,
                result: Box::new(rooms),
            }
        }));
    }

    /// An attach ended: the daemon at `address` is a further front, told what this engine is.
    /// When `process` is present (cross-host leader handover), the new leader's process link
    /// replaces the previous one before announcing `State` on the new request front.
    pub(super) fn attached(
        &mut self,
        address: &str,
        attached: Result<(Connection, NonZeroU32)>,
        process: Option<Result<Connection>>,
    ) {
        if let Some(process) = process {
            match process {
                Ok(connection) => {
                    let next_link = self.process_link + 1;
                    let started =
                        connection
                            .writer()
                            .map_err(anyhow::Error::from)
                            .and_then(|writer| {
                                daemon::read_commands(
                                    next_link,
                                    connection,
                                    self.inbox.0.clone(),
                                    Arc::clone(&self.egress_relay),
                                )?;
                                Ok(writer)
                            });
                    match started {
                        Ok(writer) => {
                            self.process_link = next_link;
                            let previous = service::lock(&self.process).replace(writer);
                            if let Some(previous) = previous {
                                previous.shutdown();
                            }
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
                            return;
                        }
                    }
                }
                Err(error) => {
                    tracing::warn!(
                        daemon = address,
                        error = %format!("{error:#}"),
                        "attaching the new process interface failed"
                    );
                    return;
                }
            }
        }
        let (connection, window) = match attached {
            Ok(attached) => attached,
            Err(error) => {
                // A failed hot restart, not this engine's end: the fronts it has serve on.
                tracing::warn!(daemon = address, error = %format!("{error:#}"), "an attach failed");
                return;
            }
        };
        let front = self.fronts.len();
        let started = connection
            .writer()
            .map_err(anyhow::Error::from)
            .and_then(|writer| {
                daemon::read_requests(front, connection, self.inbox.0.clone())?;
                Ok(writer)
            });
        match started {
            Ok(writer) => {
                self.fronts.push(Some(writer));
                self.windows.push(window);
            }
            Err(error) => {
                tracing::warn!(daemon = address, error = %format!("{error:#}"), "an attach failed");
                return;
            }
        }
        let state = wire::State {
            state: self.lifecycle.state() as i32,
            info: self.announced.clone(),
            error: String::new(),
        };
        self.send(front, from_engine::Kind::State(state), None);
        tracing::info!(daemon = address, front, "a daemon attached to this engine");
    }

    /// `ResizeCache`: a sleep, a wake, a growth or room made in the devices' quotas, each on the
    /// operations thread, responded with `Hooked`.
    pub(super) fn resize_cache(&mut self, front: usize, resize: &wire::ResizeCache) {
        let id = resize.id;
        let change = wire::CacheChange::try_from(resize.change);
        if matches!(
            change,
            Ok(wire::CacheChange::Sleep | wire::CacheChange::Wake)
        ) && let Some(refusal) = self.lifecycle.boundary_refusal()
        {
            return self.operated(front, id, Err(anyhow::anyhow!(refusal)));
        }
        let (schedulers, head, binding) = match self.segment_parts() {
            Ok(parts) => parts,
            Err(error) => return self.operated(front, id, Err(error)),
        };

        // A change of the cache reports nothing beyond its success.
        let job: Job = match change {
            Ok(wire::CacheChange::Sleep) => Box::new(move || {
                let slept = operations::sleep(&schedulers, &head, &binding);
                Completed::Operated {
                    front,
                    id,
                    result: Box::new(slept.map(|()| None)),
                }
            }),
            Ok(wire::CacheChange::Wake) => Box::new(move || {
                let woken = operations::wake(&schedulers, &head, &binding);
                Completed::Operated {
                    front,
                    id,
                    result: Box::new(woken.map(|_| None)),
                }
            }),
            Ok(wire::CacheChange::Grow) => Box::new(move || {
                let grown = epoch::grow(&schedulers, &head, &binding);
                Completed::Operated {
                    front,
                    id,
                    result: Box::new(grown.map(|_| None)),
                }
            }),
            Ok(wire::CacheChange::MakeRoom) => {
                let room = resize.room_bytes;
                let devices = match device_bytes(&resize.device_bytes) {
                    Ok(devices) => devices,
                    Err(error) => return self.operated(front, id, Err(error)),
                };
                // A device-targeted `MakeRoom` (`room == 0`) is a no-op for engines with no rank
                // on any listed GPU; answer immediately instead of queuing behind an in-flight
                // KV drain on this engine's own GPUs.
                if room == 0 && !binding.touches_devices(&devices) {
                    return self.operated(front, id, Ok(None));
                }
                // The KV cache gives no room while this engine prepares a generation: the
                // segments it would give back would lie under the generation's instantiations.
                if let Update::Preparing(generation) = self.update {
                    return self.operated(
                        front,
                        id,
                        Err(anyhow::anyhow!(
                            "the engine prepares generation {generation}, and its KV cache gives \
                             no room while a generation prepares"
                        )),
                    );
                }
                let wait = self.launch.engine_config.worker.compare_timeout;
                Box::new(move || {
                    let made = operations::make_room(
                        &schedulers,
                        &head,
                        &binding,
                        (room, &devices),
                        false,
                        wait,
                    );
                    Completed::Operated {
                        front,
                        id,
                        result: Box::new(made.map(|()| None)),
                    }
                })
            }
            Ok(wire::CacheChange::Fraction) => {
                let (config, fractions, lent) =
                    match lowered_shares(&self.launch.engine_config, resize) {
                        Ok(lowered) => lowered,
                        Err(error) => return self.operated(front, id, Err(error)),
                    };
                let wait = self.launch.engine_config.worker.compare_timeout;
                Box::new(move || {
                    let lowered = operations::set_shares(
                        &schedulers,
                        &head,
                        &binding,
                        (&fractions, lent),
                        true,
                        wait,
                    );
                    Completed::FractionsLowered {
                        front,
                        id,
                        config: Box::new(config),
                        result: lowered,
                    }
                })
            }
            Ok(wire::CacheChange::Unspecified) | Err(_) => {
                let error = anyhow::anyhow!("a cache change that states no change");
                return self.operated(front, id, Err(error));
            }
        };
        self.serial(job);
    }
}

/// The engine configuration `resize` sets the shares of the GPUs of, every deployment rank's
/// share of its GPU under it, by the rank's number (`WorkerGroupConfig::device_fraction`), and
/// the fraction of each GPU an epoch update lends the quota beside the shares
/// (`ResizeCache::lent`). The command states each limit whole, the deployment's and each
/// group's, with the lend inside it, so an engine that knows no lend reads them as its shares;
/// each share is the limit less the lend. The configuration states the shares alone, which a
/// relaunch divides by: the lend is the update's, never the deployment's.
///
/// # Errors
///
/// A limit that is no fraction of a GPU, a lend that is none or leaves a limit no share, or a
/// rank the configuration's groups do not place.
pub(super) fn lowered_shares(
    config: &proto::config::EngineConfig,
    resize: &wire::ResizeCache,
) -> Result<(proto::config::EngineConfig, BTreeMap<u32, f64>, f64)> {
    let lent = resize.lent;
    anyhow::ensure!(
        lent.is_finite() && (0.0..1.0).contains(&lent),
        "the fraction an update lends must lie in [0, 1), not {lent}"
    );
    let limit = |fraction: f64| fraction.is_finite() && fraction > lent && fraction <= 1.0;
    anyhow::ensure!(
        limit(resize.deployment_fraction) && resize.group_fractions.values().copied().all(limit),
        "the GPUs' limits must be fractions in ({lent}, 1], the lend {lent} within each"
    );
    let mut lowered = config.clone();
    lowered.mem_fraction_static = resize.deployment_fraction - lent;
    for group in &mut lowered.parallel.worker_groups {
        if let Some(&fraction) = resize.group_fractions.get(group.id.0.as_str()) {
            group.mem_fraction_static = Some(fraction - lent);
        }
    }
    let fractions = device_fractions(&lowered)?;
    Ok((lowered, fractions, resize.lent))
}

/// The fraction of its GPU each rank of `config` states as its quota limit, by rank: its group's
/// `mem_fraction_static`, or the deployment's where the group states none.
///
/// # Errors
///
/// A rank the configuration's groups do not place.
pub(super) fn device_fractions(config: &proto::config::EngineConfig) -> Result<BTreeMap<u32, f64>> {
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

/// What a program's modules take, as `MainProcess::apply_program` classifies them: a swap at the
/// next step boundary of the program prepared beside serving, or a generation with the modules
/// built, as the reply hands them to the siblings.
enum Program {
    Swap(Box<ProgramReady>),
    Generation((crate::modules::Built, Option<crate::modules::Built>)),
}

/// A program ready to swap to at the next step: its packages, its modules, the same modules as
/// the reply hands them to the siblings, and its host programs instantiated beside serving.
pub(super) struct ProgramReady {
    /// The program's packages, the built-in packages and the deployment's.
    pub(super) target: (proto::config::Package, Option<proto::config::Package>),
    /// The program's modules, the built-in packages' and the deployment's.
    pub(super) schedule: (registry::Module, Option<registry::Module>),
    pub(super) built: (crate::modules::Built, Option<crate::modules::Built>),
    pub(super) instances: Instances,
}

/// A program's host programs instantiated beside serving, which a swap hands over instead of
/// instantiating on a serving path: every scheduler's schedule over its own records, the
/// router's registry, and the handler instances the next calls take.
pub(super) struct Instances {
    pub(super) schedules: Vec<crate::scheduler::Prepared>,
    pub(super) router: super::router::Served,
    pub(super) handlers: Vec<super::handlers::HandlerHost>,
}

impl Instances {
    /// The instances of the program of `packages`, whose modules are `modules`: one schedule
    /// for each of `schedulers` over its own records, the router's registry over the host of
    /// `router`, and `handlers` handler instances (at least one).
    ///
    /// # Errors
    ///
    /// A scheduler that stopped, or a module whose `main` fails or registers what does not link.
    pub(super) fn prepare(
        (schedulers, router, handlers): (
            &[crossbeam_channel::Sender<crate::scheduler::Message>],
            &std::sync::Mutex<super::router::Router>,
            usize,
        ),
        packages: (&proto::config::Package, Option<&proto::config::Package>),
        modules: (&registry::Module, Option<&registry::Module>),
    ) -> Result<Self> {
        let schedule = (modules.0.clone(), modules.1.cloned());
        let schedules = generation::prepare_schedules(schedulers, &schedule)
            .map_err(|error| anyhow::anyhow!("the program's schedule: {error:#}"))?;
        let host = service::lock(router).preparation();
        let router = super::router::Served::prepare(
            host,
            (packages.0.clone(), packages.1.cloned()),
            modules,
        )
        .map_err(|error| anyhow::anyhow!("the program's router: {error}"))?;
        let handlers = (0..handlers.max(1))
            .map(|_| {
                super::handlers::HandlerHost::new(
                    modules.0,
                    modules.1,
                    "/",
                    super::handlers::HandlerContext::default(),
                )
                .map_err(|error| anyhow::anyhow!("the program's handler: {error}"))
            })
            .collect::<Result<_>>()?;
        Ok(Self {
            schedules,
            router,
            handlers,
        })
    }
}

impl MainProcess {
    /// Prepares `replaced`, the program a swap just replaced, again beside serving, and keeps it
    /// once ready ([`MainProcess::kept_program`]): a swap back to it then takes it at the next
    /// step. Its modules are this process's already, so nothing builds or compiles; its
    /// instances are new, as a swap to it would instantiate them.
    pub(super) fn keep_program(
        &mut self,
        replaced: (proto::config::Package, Option<proto::config::Package>),
    ) {
        self.changes += 1;
        let changes = self.changes;
        let Some(engine) = self.engine.as_ref() else {
            return;
        };
        let schedulers = engine.inboxes();
        let router = Arc::clone(&self.router);
        let pooled = self.handlers.idle();
        self.work(Box::new(move || {
            let kept = (|| -> Result<ProgramReady> {
                let builtins = crate::modules::module(&replaced.0)?;
                let module = replaced
                    .1
                    .as_ref()
                    .map(crate::modules::module)
                    .transpose()?;
                let built = (
                    crate::modules::Built::of(&builtins),
                    module.as_ref().map(crate::modules::Built::of),
                );
                let instances = Instances::prepare(
                    (&schedulers, &router, pooled),
                    (&replaced.0, replaced.1.as_ref()),
                    (&builtins, module.as_ref()),
                )?;
                Ok(ProgramReady {
                    target: replaced,
                    schedule: (builtins, module),
                    built,
                    instances,
                })
            })();
            match kept {
                Ok(kept) => Completed::ProgramKept(changes, Some(Box::new(kept))),
                Err(error) => {
                    tracing::warn!("the replaced program is not kept for a swap back: {error:#}");
                    Completed::ProgramKept(changes, None)
                }
            }
        }));
    }
}

/// The reply to `ApplyProgram`: whether the program `swapped`, and the modules it was of, the
/// built-in packages' and the deployment's.
pub(super) fn program_applied(
    swapped: bool,
    (builtins, package): (crate::modules::Built, Option<crate::modules::Built>),
) -> wire::operated::Reports {
    wire::operated::Reports::ProgramApplied(wire::ProgramApplied {
        swapped,
        builtins: Some(builtins.into()),
        package: package.map(Into::into),
    })
}

/// Why an operation is refused while the engine starts.
pub(super) fn starting() -> anyhow::Error {
    anyhow::anyhow!("the engine is starting and holds nothing to operate on yet")
}

/// Each rank's report of an expert commit, as an `Operated` response states them.
pub(super) fn weight_reports(reports: Vec<WeightsUpdated>) -> wire::operated::Reports {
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
        // A read of the spans responds with its own message ([`Main::read_spans`]).
        RankReports::Spans(_) => return None,
    })
}

/// The bytes a `MakeRoom` states for each GPU it names, by the GPU's identity.
///
/// # Errors
///
/// An identity that is not the sixteen bytes of a GPU's UUID.
pub(super) fn device_bytes(devices: &[wire::DeviceBytes]) -> Result<BTreeMap<[u8; 16], u64>> {
    devices
        .iter()
        .map(|device| {
            let gpu: [u8; 16] = device.gpu.as_slice().try_into().map_err(|_| {
                anyhow::anyhow!(
                    "a GPU's identity is 16 bytes, and a room names one of {}",
                    device.gpu.len()
                )
            })?;
            Ok((gpu, device.bytes))
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use std::os::unix::net::UnixStream;
    use std::time::Duration;

    use proto::request::RequestId;
    use proto::request::wire::{self, event, from_engine};
    use service::Connection;

    use super::super::MainProcess;
    use super::super::lifecycle;
    use super::super::requests::RequestStream;

    /// An engine whose epoch fails tells its daemon front that it failed before any request it
    /// holds leaves it as migratable: a daemon that read the migration first would submit the
    /// request again to this engine, which it still read as serving, and lose it with the
    /// process.
    #[test]
    fn a_failing_engine_tells_its_daemon_before_its_requests_leave_as_migratable() {
        let (engine_requests, daemon_requests) = UnixStream::pair().unwrap();
        let (engine_process, _daemon_process) = UnixStream::pair().unwrap();
        let mut main = MainProcess::new(
            Connection::new(engine_requests).unwrap(),
            std::num::NonZeroU32::MIN,
            proto::Version(proto::ENGINE_INTERFACE.newest()),
            Connection::new(engine_process).unwrap(),
            testkit::serving::launch(),
        )
        .unwrap();
        main.streams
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

    /// A fraction change states each GPU's limit whole with an epoch update's lend inside it: the
    /// share every rank keeps its KV cache to, and the configuration a relaunch divides by, is the
    /// limit less the lend, and a lend that leaves a limit no share is refused.
    #[test]
    fn a_resize_states_each_share_as_its_limit_less_the_lend() {
        let config = testkit::serving::launch().engine_config;
        let resize = |deployment_fraction: f64, lent: f64| wire::ResizeCache {
            change: wire::CacheChange::Fraction as i32,
            deployment_fraction,
            lent,
            ..wire::ResizeCache::default()
        };

        let (lowered, fractions, lent) = super::lowered_shares(&config, &resize(0.975, 0.125))
            .expect("a limit that holds its lend");
        assert!((lowered.mem_fraction_static - 0.85).abs() < 1e-12);
        assert!(!fractions.is_empty());
        assert!(
            fractions.values().all(|share| (share - 0.85).abs() < 1e-12),
            "{fractions:?}"
        );
        assert!((lent - 0.125).abs() < 1e-12);

        assert!(super::lowered_shares(&config, &resize(0.1, 0.125)).is_err());
    }
}

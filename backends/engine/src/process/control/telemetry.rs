//! Control-loop telemetry, hosted Wasm/processor services, and shutdown status owned by
//! [`MainProcess`](super::MainProcess).

use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use anyhow::Result;
use proto::config::{EngineArgs, Tuning};
use proto::report::SchedulerStats;
use proto::request::wire;

use crate::batch::BatchId;
use crate::process::ingress::{HandlerPool, chat, router};
use crate::process::updates::controllers;
use crate::worker::watchdog::Watchdog;

/// Periodic metrics aggregation, stall watchdog, applied tuning snapshot, stats store, and
/// `ReadSpans` snapshot pager.
pub(in crate::process) struct Telemetry {
    pub(in crate::process) store: Arc<crate::stats::Store>,
    pub(in crate::process) watchdog: Watchdog,
    /// Running metrics sums since start and per-scheduler queue depths.
    pub(in crate::process) metrics: wire::Metrics,
    /// Each scheduler's last reported lifetime counts `(steps, batches, schedule_calls)`.
    pub(in crate::process) lifetime: Vec<[u64; 3]>,
    /// Next wall-clock deadline to emit periodic process metrics.
    pub(in crate::process) next_metrics: Instant,
    /// Last `Tuning` snapshot applied to the control thread (`MainProcess::retune`).
    pub(in crate::process) tuned: Option<Arc<Tuning>>,
    /// Cached end-sorted span snapshots so multi-page `ReadSpans` queries do not re-scan rings.
    pub(in crate::process) span_pager: Arc<Mutex<service::span::Pager>>,
}

impl Telemetry {
    pub(in crate::process) fn new(
        store: Arc<crate::stats::Store>,
        watchdog_timeout: Duration,
        report_period: Duration,
    ) -> Result<Self> {
        Ok(Self {
            store,
            watchdog: Watchdog::new(watchdog_timeout)?,
            metrics: wire::Metrics::default(),
            lifetime: Vec::new(),
            next_metrics: Instant::now() + report_period,
            tuned: None,
            span_pager: Arc::new(Mutex::new(service::span::Pager::new())),
        })
    }

    /// Accumulates one scheduler's periodic stats delta into the process-wide metrics sums and
    /// updates its queue depth.
    pub(in crate::process) fn record_scheduler_stats(
        &mut self,
        scheduler: usize,
        stats: &SchedulerStats,
    ) {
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
    }

    /// Next wakeup deadline for the control loop (earliest of stall watchdog and metrics report).
    pub(in crate::process) fn deadline(
        &self,
        in_flight: &[Option<(Instant, Option<BatchId>)>],
    ) -> Instant {
        self.watchdog
            .deadline(in_flight)
            .unwrap_or(self.next_metrics)
            .min(self.next_metrics)
    }

    /// Whether `tuning` is already the last snapshot applied on this control thread.
    pub(in crate::process) fn is_tuned_to(&self, tuning: &Arc<Tuning>) -> bool {
        self.tuned
            .as_ref()
            .is_some_and(|tuned| Arc::ptr_eq(tuned, tuning))
    }

    /// Records `tuning` as applied and tightens the next metrics deadline if `report_period`
    /// shrank.
    pub(in crate::process) fn record_tuning(&mut self, tuning: Arc<Tuning>, now: Instant) {
        if let Err(error) = self.watchdog.set_bound(tuning.watchdog_timeout) {
            tracing::warn!(%error, "the watchdog keeps its bound");
        }
        self.next_metrics = self.next_metrics.min(now + tuning.report_period);
        self.tuned = Some(tuning);
    }
}

/// Engine-hosted Wasm and checkpoint-processor runtimes (protocol handlers, adaptive controller,
/// replica router, chat/tokenizer engine, and predecessor ABI compatibility record).
pub(in crate::process) struct HostServices {
    /// Engine-hosted wasm protocol `Handler` pool (inference pool + isolated `/metrics`/`/admin`
    /// host).
    pub(in crate::process) handlers: Arc<HandlerPool>,
    /// Engine-hosted wasm `Controller` runtime, lazily opened on `TuneControllers`.
    pub(in crate::process) controller: Arc<Mutex<Option<controllers::ControllerHost>>>,
    /// Engine-hosted wasm `Schedule::pick` replica router.
    pub(in crate::process) router: Arc<Mutex<router::Router>>,
    /// Checkpoint tokenizer, chat template renderer, image processor, and output parser.
    pub(in crate::process) chat: Arc<chat::ChatEngine>,
    /// Predecessor processor modules whose SDK ABI identity did not match this engine's, used by
    /// `FormatEvents` to migrate legacy continuation sessions onto this engine's processor.
    pub(in crate::process) incompatible_predecessor: Option<crate::package::processor::Modules>,
}

impl HostServices {
    /// Loads the chat engine and initializes lazy Wasm service pools before the control loop
    /// accepts requests.
    pub(in crate::process) fn load(
        launch: &EngineArgs,
        store: Arc<crate::stats::Store>,
        egress: Arc<dyn registry::Egress>,
    ) -> Self {
        // The chat engine is loaded before the control thread serves anything, so no request's
        // handling reads the tokenizer: the first response an epoch update's target formats is a
        // migrated request's, on the client's stream.
        let chat = Arc::new(chat::ChatEngine::of(
            &launch.engine_config,
            Arc::clone(&store),
            Arc::clone(&egress),
        ));
        let incompatible_predecessor = match launch
            .predecessor
            .as_ref()
            .and_then(crate::package::processor::Modules::classify_predecessor)
        {
            Some(crate::package::processor::PredecessorModules::Incompatible(modules)) => {
                Some(modules)
            }
            Some(crate::package::processor::PredecessorModules::Compatible(_)) | None => None,
        };
        Self {
            handlers: Arc::new(HandlerPool::new(Arc::clone(&store), Arc::clone(&egress))),
            controller: Arc::new(Mutex::new(None)),
            router: Arc::new(Mutex::new(router::Router::new(store, egress))),
            chat,
            incompatible_predecessor,
        }
    }

    /// Resets pooled protocol handlers and clears cached router instances after a generation
    /// switch or rollback changes the active packages.
    pub(in crate::process) fn reset_packages(&self) {
        self.handlers.reset();
        service::lock(&self.router).clear();
    }
}

/// Termination and sticky-fault status of the control loop.
#[derive(Default)]
pub(in crate::process) struct ShutdownState {
    /// Why the control thread ends: a shutdown or the daemon gone (`Ok`), or a failure.
    pub(in crate::process) ending: Option<Result<()>>,
    /// Whether the supervising daemon ended this process with `SIGTERM`: its requests leave as
    /// lost so the daemon continues them elsewhere.
    pub(in crate::process) terminated: bool,
    /// Whether this slot observed a sticky fault (unrecoverable CUDA device error, stalled
    /// worker/collective, dead operations lane, unexpected peer crash while active, or sanitizer
    /// memory tampering) that requires immediate `EngineHost` exit without in-process teardown.
    pub(in crate::process) sticky_fault: bool,
}

impl ShutdownState {
    /// Requests an orderly shutdown if no failure is already recorded.
    pub(in crate::process) fn request_orderly(&mut self) {
        self.ending.get_or_insert(Ok(()));
    }

    /// Marks `SIGTERM` termination so active requests leave as lost during orderly close.
    pub(in crate::process) fn request_terminate(&mut self) {
        self.terminated = true;
        self.ending.get_or_insert(Ok(()));
    }

    /// Records a fatal epoch failure reason.
    pub(in crate::process) fn fail(&mut self, reason: String) {
        self.ending = Some(Err(anyhow::anyhow!(reason)));
    }

    /// Whether shutdown or termination has already begun.
    pub(in crate::process) fn is_ending(&self) -> bool {
        self.terminated || self.ending.is_some()
    }

    /// Takes the pending exit outcome if shutdown has been triggered.
    pub(in crate::process) fn take_ending(&mut self) -> Option<Result<()>> {
        self.ending.take()
    }
}

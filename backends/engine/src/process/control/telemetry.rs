//! Control-loop telemetry and hosted Wasm/processor services owned by
//! [`EpochLoop`](super::EpochLoop).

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
    /// Last wall-clock instant when periodic process metrics were emitted (or loop startup).
    last_metrics: Instant,
    /// Configured default metrics reporting period before any live [`Tuning`] overrides it.
    default_report_period: Duration,
    /// Interval between periodic `EngineState::Starting` progress reports while starting, derived
    /// strictly from `worker_config.report_period` or `worker_config.join_timeout / 4`.
    pub(in crate::process) start_progress_period: Duration,
    /// Next wall-clock deadline to emit a periodic `EngineState::Starting` progress report while
    /// `Lifecycle::Starting` (`None` once the engine finishes starting or fails).
    pub(in crate::process) next_start_progress: Option<Instant>,
    /// Last `Tuning` snapshot applied to the control thread (`EpochLoop::retune`).
    pub(in crate::process) tuned: Option<Arc<Tuning>>,
    /// Cached end-sorted span snapshots so multi-page `ReadSpans` queries do not re-scan rings.
    pub(in crate::process) span_pager: Arc<Mutex<service::span::SpanCursor>>,
    /// The control thread's account of its own time (`account`), which leaves with the next
    /// scheduler report the thread forwards.
    pub(in crate::process) control: super::account::ControlAccount,
}

impl Telemetry {
    pub(in crate::process) fn new(
        store: Arc<crate::stats::Store>,
        watchdog_timeout: Option<Duration>,
        report_period: Option<Duration>,
        join_timeout: Duration,
    ) -> Result<Self> {
        let quarter_join = join_timeout
            .checked_div(4)
            .filter(|period| !period.is_zero())
            .unwrap_or(join_timeout);
        let start_progress_period = report_period
            .filter(|period| !period.is_zero())
            .map_or(quarter_join, |period| period.min(quarter_join));
        let now = Instant::now();
        let default_report_period = report_period.unwrap_or(crate::scheduler::STATS_PERIOD);
        Ok(Self {
            store,
            watchdog: Watchdog::new(watchdog_timeout)?,
            metrics: wire::Metrics::default(),
            lifetime: Vec::new(),
            last_metrics: now,
            default_report_period,
            start_progress_period,
            next_start_progress: Some(now + start_progress_period),
            tuned: None,
            span_pager: Arc::new(Mutex::new(service::span::SpanCursor::new())),
            control: super::account::ControlAccount::default(),
        })
    }

    /// Next wall-clock deadline to emit periodic process metrics, derived from the single
    /// `(last_metrics, active report period)` truth source.
    pub(in crate::process) fn next_metrics_at(&self) -> Instant {
        let period = self
            .tuned
            .as_ref()
            .and_then(|tuning| tuning.report_period)
            .unwrap_or(self.default_report_period);
        self.last_metrics + period
    }

    /// Marks periodic process metrics as emitted at `now`.
    pub(in crate::process) fn record_metrics_sent(&mut self, now: Instant) {
        self.last_metrics = now;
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

    /// Next wakeup deadline for the control loop (earliest of stall watchdog, metrics report, and
    /// startup progress heartbeat while starting).
    pub(in crate::process) fn deadline(
        &self,
        in_flight: &[Option<(Instant, Option<BatchId>)>],
    ) -> Instant {
        [self.watchdog.deadline(in_flight), self.next_start_progress]
            .into_iter()
            .flatten()
            .fold(self.next_metrics_at(), Instant::min)
    }

    /// Whether `tuning` is already the last snapshot applied on this control thread.
    pub(in crate::process) fn is_tuned_to(&self, tuning: &Arc<Tuning>) -> bool {
        self.tuned
            .as_ref()
            .is_some_and(|tuned| Arc::ptr_eq(tuned, tuning))
    }

    /// Records `tuning` as applied; [`Self::next_metrics_at`] automatically reflects any updated
    /// `report_period`.
    pub(in crate::process) fn record_tuning(&mut self, tuning: Arc<Tuning>) {
        if let Err(error) = self.watchdog.set_bound(tuning.watchdog_timeout) {
            tracing::warn!(%error, "the watchdog keeps its bound");
        }
        self.tuned = Some(tuning);
    }
}

/// Engine-hosted Wasm and checkpoint-processor runtimes (protocol handlers, adaptive controller,
/// replica router, chat/tokenizer engine, and predecessor ABI compatibility record).
pub(in crate::process) struct HostServices {
    /// Engine-hosted wasm protocol `Handler` pool (inference pool + isolated `/metrics`/`/admin`
    /// host).
    pub(in crate::process) handlers: Arc<HandlerPool>,
    /// Engine-hosted wasm `Controller` runtime, lazily opened off-lock and atomically swapped.
    pub(in crate::process) controller: Arc<controllers::ControllerSlot>,
    /// Engine-hosted wasm `Schedule::pick` replica router.
    pub(in crate::process) router: Arc<router::Router>,
    /// Checkpoint tokenizer, chat template renderer, image processor, and output parser.
    pub(in crate::process) chat: Arc<chat::ChatEngine>,
    /// Predecessor processor modules whose SDK ABI identity did not match this engine's, used by
    /// `FormatEvents` to migrate legacy continuation sessions onto this engine's processor.
    pub(in crate::process) incompatible_predecessor: Option<crate::package::processor::Modules>,
}

impl HostServices {
    /// Loads the chat engine and initializes lazy Wasm service pools before the control loop
    /// accepts requests.
    ///
    /// # Errors
    ///
    /// A chat engine that does not load ([`chat::ChatEngine::of`]): the checkpoint the
    /// deployment's model reads does not open, or its weight adapter is refused.
    pub(in crate::process) fn load(
        launch: &EngineArgs,
        store: Arc<crate::stats::Store>,
        egress: Arc<dyn registry::Egress>,
        work_threads: usize,
        query_threads: usize,
    ) -> anyhow::Result<Self> {
        // The chat engine is loaded before the control thread serves anything, so no request's
        // handling reads the tokenizer: the first response an epoch update's target formats is a
        // migrated request's, on the client's stream.
        let chat = Arc::new(chat::ChatEngine::of(
            &launch.engine_config,
            Arc::clone(&store),
            Arc::clone(&egress),
        )?);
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
        Ok(Self {
            handlers: Arc::new(HandlerPool::with_threads(
                Arc::clone(&store),
                Arc::clone(&egress),
                work_threads,
                query_threads,
            )),
            controller: Arc::new(controllers::ControllerSlot::new()),
            router: Arc::new(router::Router::with_pool_cap(store, egress, work_threads)),
            chat,
            incompatible_predecessor,
        })
    }

    /// Resets pooled protocol handlers and clears cached router instances after a generation
    /// switch or rollback changes the active packages.
    pub(in crate::process) fn reset_packages(&self) {
        self.handlers.reset();
        self.router.clear();
    }
}

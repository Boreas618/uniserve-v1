//! Periodic logging of generation throughput and scheduler occupancy.
//!
//! Reads active scheduler occupancy directly from the observation [`Store`]'s single-source live
//! target partitions (no parallel occupancy map) while accumulating interval token and prefix-cache
//! deltas in four lock-free atomics.

use std::fmt;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, Instant};

use proto::report::SchedulerStats;
use tokio_util::task::AbortOnDropHandle;
use tracing::{debug, info};

use super::Store;

/// What the statistics sources feed the statistics log.
pub(crate) struct StatsLog {
    store: Store,
    /// Prompt tokens of the requests that finished in the current interval.
    prompt_tokens: AtomicU64,
    /// Generated tokens of the requests that finished in the current interval.
    generation_tokens: AtomicU64,
    /// Prefix-cache query tokens the schedulers reported in the current interval.
    prefix_cache_queries: AtomicU64,
    /// Prefix-cache hit tokens the schedulers reported in the current interval.
    prefix_cache_hits: AtomicU64,
}

impl fmt::Debug for StatsLog {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("StatsLog").finish_non_exhaustive()
    }
}

impl StatsLog {
    /// Creates a statistics log backed by `store`'s single-source live scheduler partitions.
    pub(crate) fn new(store: Store) -> Arc<Self> {
        Arc::new(Self {
            store,
            prompt_tokens: AtomicU64::new(0),
            generation_tokens: AtomicU64::new(0),
            prefix_cache_queries: AtomicU64::new(0),
            prefix_cache_hits: AtomicU64::new(0),
        })
    }

    /// Adds a finished request's tokens: `prompt_tokens` of its prompt and `generation_tokens`
    /// it generated.
    pub(crate) fn usage(&self, prompt_tokens: u64, generation_tokens: u64) {
        self.prompt_tokens
            .fetch_add(prompt_tokens, Ordering::Relaxed);
        self.generation_tokens
            .fetch_add(generation_tokens, Ordering::Relaxed);
    }

    /// Accumulates one scheduler's interval prefix-cache hit/query deltas; live occupancy
    /// (`running`, `waiting`, `cache_usage`) is read directly from `store`'s active target
    /// partitions when draining the interval line.
    pub(crate) fn scheduler(&self, stats: &SchedulerStats) {
        self.prefix_cache_queries
            .fetch_add(stats.prefix_cache_stats.base.queries, Ordering::Relaxed);
        self.prefix_cache_hits
            .fetch_add(stats.prefix_cache_stats.base.hits, Ordering::Relaxed);
    }

    /// Resets the interval's delta sums so the next interval starts empty.
    fn reset(&self) {
        let _ = self.take_line(1.0);
    }

    /// Takes the interval that lasted `seconds` and states its line, starting the next interval
    /// from none.
    pub(crate) fn take_line(&self, seconds: f64) -> Line {
        let prompt_tokens = self.prompt_tokens.swap(0, Ordering::Relaxed);
        let generation_tokens = self.generation_tokens.swap(0, Ordering::Relaxed);
        let prefix_cache_queries = self.prefix_cache_queries.swap(0, Ordering::Relaxed);
        let prefix_cache_hits = self.prefix_cache_hits.swap(0, Ordering::Relaxed);
        let (running, waiting, cache_usage) = self.store.scheduler_occupancy_summary();

        let prefix_cache_hit_rate = if prefix_cache_queries > 0 {
            prefix_cache_hits as f64 / prefix_cache_queries as f64
        } else {
            0.0
        };

        Line {
            prompt_tokens,
            generation_tokens,
            prompt_throughput: prompt_tokens as f64 / seconds,
            generation_throughput: generation_tokens as f64 / seconds,
            running,
            waiting,
            cache_usage,
            prefix_cache_hit_rate,
        }
    }
}

/// What one line of the statistics log states of an interval.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Line {
    /// Prompt tokens of the requests that finished in the interval.
    pub(crate) prompt_tokens: u64,
    /// Generated tokens of the requests that finished in the interval.
    pub(crate) generation_tokens: u64,
    /// `prompt_tokens` per second of the interval.
    pub(crate) prompt_throughput: f64,
    /// `generation_tokens` per second of the interval.
    pub(crate) generation_throughput: f64,
    /// Running requests over every active scheduler target.
    pub(crate) running: u64,
    /// Waiting requests over every active scheduler target.
    pub(crate) waiting: u64,
    /// Each active scheduler's cache usage fraction, averaged over the active schedulers.
    pub(crate) cache_usage: f64,
    /// Prefix-cache hit tokens over query tokens; 0 without a query.
    pub(crate) prefix_cache_hit_rate: f64,
}

impl Line {
    /// Whether no request finished in the interval.
    fn idle(&self) -> bool {
        self.prompt_tokens == 0 && self.generation_tokens == 0
    }
}

/// Periodic logger for throughput and scheduler state.
///
/// Spawns a background task that logs one line per interval. When idle (both current and
/// previous throughputs are zero), it logs at DEBUG level; when load drops to zero, it emits one
/// final INFO-level line before going quiet. Dropping the logger aborts the task.
pub(crate) struct StatsLogger {
    _task: AbortOnDropHandle<()>,
}

impl StatsLogger {
    /// Starts the background task that logs `log` every `period`.
    ///
    /// Must be called within a Tokio runtime, since it spawns onto the current one.
    pub(crate) fn start(log: Arc<StatsLog>, period: Duration) -> Self {
        let task = AbortOnDropHandle::new(tokio::spawn(run(log, period)));
        Self { _task: task }
    }
}

/// Logs `log` every `period` until its task is aborted.
async fn run(log: Arc<StatsLog>, period: Duration) {
    let mut ticks = tokio::time::interval(period);
    ticks.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
    // The first tick fires at once and starts the first interval.
    ticks.tick().await;
    log.reset();
    let mut started = Instant::now();
    let mut was_idle = true;
    loop {
        ticks.tick().await;
        let now = Instant::now();
        let seconds = now.duration_since(started).as_secs_f64();
        started = now;
        let line = log.take_line(seconds);
        let Line {
            prompt_tokens,
            generation_tokens,
            prompt_throughput,
            generation_throughput,
            running,
            waiting,
            cache_usage,
            prefix_cache_hit_rate,
        } = line;
        let idle = line.idle();

        // An idle interval after an idle one logs at DEBUG; the first idle
        // interval after load still logs at INFO.
        if idle && was_idle {
            debug!(
                prompt_tokens,
                generation_tokens,
                prompt_throughput,
                generation_throughput,
                running,
                waiting,
                cache_usage,
                prefix_cache_hit_rate,
                "engine statistics"
            );
        } else {
            info!(
                prompt_tokens,
                generation_tokens,
                prompt_throughput,
                generation_throughput,
                running,
                waiting,
                cache_usage,
                prefix_cache_hit_rate,
                "engine statistics"
            );
        }
        was_idle = idle;
    }
}

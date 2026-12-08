//! Periodic logging of generation throughput and scheduler occupancy.
//!
//! The deployment's [`super::record::Recorder`] feeds the log as it writes the observation store:
//! every finished request's token usage ([`StatsLog::usage`]) and every scheduler's interval
//! report ([`StatsLog::scheduler`]). The log keeps one
//! interval's sums and each scheduler's latest occupancy; the logger takes them once per
//! `logging_config.stats_interval` and logs one line of structured fields. It reads no row
//! back.
//!
//! An interval's throughput counts the tokens of the requests that finished in it, so a request
//! whose stream ended before its usage report adds none. Occupancy is the latest report of every
//! scheduler that reported in the interval: a retired scheduler stops reporting and leaves the
//! next interval's line.

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use tokio_util::task::AbortOnDropHandle;
use tracing::{debug, info};

use proto::report::SchedulerStats;

/// The sums of one interval of the statistics log.
#[derive(Debug, Default)]
struct Interval {
    /// Prompt tokens of the requests that finished.
    prompt_tokens: u64,
    /// Generated tokens of the requests that finished.
    generation_tokens: u64,
    /// Prefix-cache query tokens the schedulers reported.
    prefix_cache_queries: u64,
    /// Prefix-cache hit tokens the schedulers reported.
    prefix_cache_hits: u64,
    /// Each scheduler's latest occupancy: running and waiting requests, and
    /// its cache usage.
    occupancy: BTreeMap<(u32, u32), (u64, u64, f64)>,
}

/// What the statistics sources feed the statistics log.
#[derive(Clone, Debug, Default)]
pub(crate) struct StatsLog {
    interval: Arc<Mutex<Interval>>,
}

impl StatsLog {
    /// Adds a finished request's tokens: `prompt_tokens` of its prompt and `generation_tokens`
    /// it generated.
    pub(crate) fn usage(&self, prompt_tokens: u64, generation_tokens: u64) {
        let mut interval = service::lock(&self.interval);
        interval.prompt_tokens += prompt_tokens;
        interval.generation_tokens += generation_tokens;
    }

    /// Adds one scheduler's interval report using the aggregated `(running, waiting)` occupancy
    /// across any overlapping engine targets sharing `(replica, scheduler)`.
    pub(crate) fn scheduler(
        &self,
        replica: u32,
        scheduler: u32,
        running: u64,
        waiting: u64,
        stats: &SchedulerStats,
    ) {
        let mut interval = service::lock(&self.interval);
        interval.prefix_cache_queries += stats.prefix_cache_stats.base.queries;
        interval.prefix_cache_hits += stats.prefix_cache_stats.base.hits;
        interval.occupancy.insert(
            (replica, scheduler),
            (running, waiting, stats.prefix_cache_usage),
        );
    }

    /// Takes the interval's sums, starting the next interval from none.
    fn take(&self) -> Interval {
        std::mem::take(&mut *service::lock(&self.interval))
    }

    /// Takes the interval that lasted `seconds` and states its line, starting the next interval
    /// from none.
    pub(crate) fn take_line(&self, seconds: f64) -> Line {
        Line::of(&self.take(), seconds)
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
    /// Running requests over every scheduler's latest report.
    pub(crate) running: u64,
    /// Waiting requests over every scheduler's latest report.
    pub(crate) waiting: u64,
    /// Each scheduler's cache usage fraction, averaged over the schedulers.
    pub(crate) cache_usage: f64,
    /// Prefix-cache hit tokens over query tokens; 0 without a query.
    pub(crate) prefix_cache_hit_rate: f64,
}

impl Line {
    /// The line of `interval`, which lasted `seconds`.
    fn of(interval: &Interval, seconds: f64) -> Self {
        let (running, waiting, usage) = interval.occupancy.values().fold(
            (0, 0, 0.0),
            |(running, waiting, usage), &(more_running, more_waiting, more_usage)| {
                (
                    running + more_running,
                    waiting + more_waiting,
                    usage + more_usage,
                )
            },
        );
        let cache_usage = if interval.occupancy.is_empty() {
            0.0
        } else {
            usage / interval.occupancy.len() as f64
        };
        let prefix_cache_hit_rate = if interval.prefix_cache_queries > 0 {
            interval.prefix_cache_hits as f64 / interval.prefix_cache_queries as f64
        } else {
            0.0
        };
        Self {
            prompt_tokens: interval.prompt_tokens,
            generation_tokens: interval.generation_tokens,
            prompt_throughput: interval.prompt_tokens as f64 / seconds,
            generation_throughput: interval.generation_tokens as f64 / seconds,
            running,
            waiting,
            cache_usage,
            prefix_cache_hit_rate,
        }
    }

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
    pub(crate) fn start(log: StatsLog, period: Duration) -> Self {
        let task = AbortOnDropHandle::new(tokio::spawn(run(log, period)));
        Self { _task: task }
    }
}

/// Logs `log` every `period` until its task is aborted.
async fn run(log: StatsLog, period: Duration) {
    let mut ticks = tokio::time::interval(period);
    ticks.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
    // The first tick fires at once and starts the first interval.
    ticks.tick().await;
    drop(log.take());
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

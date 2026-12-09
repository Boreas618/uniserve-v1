//! Periodic logging of generation throughput and scheduler occupancy.
//!
//! The deployment's [`super::record::Recorder`] feeds the log as it writes the observation store:
//! every finished request's token usage ([`StatsLog::usage`]) and every scheduler's interval
//! report ([`StatsLog::scheduler`]). The log keeps one interval's sums and each scheduler's latest
//! occupancy; the logger takes them once per `logging_config.stats_interval` and logs one line of
//! structured fields. It reads no row back.
//!
//! All hot-path writes (`usage`, `scheduler` for known schedulers) and interval drains
//! (`take_line`) are lock-free: counters use `AtomicU64`, and per-`(replica, scheduler)` occupancy
//! slots sit behind an `ArcSwap` map tagged with the active logging generation so retired
//! schedulers leave the next interval's line without taking a mutex.

use std::collections::BTreeMap;
use std::fmt;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use arc_swap::ArcSwap;
use tokio_util::task::AbortOnDropHandle;
use tracing::{debug, info};

use proto::report::SchedulerStats;

/// Atomic occupancy cell for one `(replica, scheduler)` pair.
#[derive(Debug)]
struct OccupancySlot {
    running: AtomicU64,
    waiting: AtomicU64,
    usage_bits: AtomicU64,
    /// Logging generation (`StatsLogInner::generation`) when this slot was last written. Only
    /// slots stamped with the drained generation contribute to that interval's log line, so a
    /// retired scheduler stops appearing in the next interval without clearing the slot map.
    epoch: AtomicU64,
}

impl OccupancySlot {
    fn new(running: u64, waiting: u64, usage: f64, epoch: u64) -> Self {
        Self {
            running: AtomicU64::new(running),
            waiting: AtomicU64::new(waiting),
            usage_bits: AtomicU64::new(usage.to_bits()),
            epoch: AtomicU64::new(epoch),
        }
    }

    fn store(&self, running: u64, waiting: u64, usage: f64, epoch: u64) {
        self.running.store(running, Ordering::Relaxed);
        self.waiting.store(waiting, Ordering::Relaxed);
        self.usage_bits.store(usage.to_bits(), Ordering::Relaxed);
        self.epoch.store(epoch, Ordering::Release);
    }
}

type OccupancyMap = BTreeMap<(u32, u32), Arc<OccupancySlot>>;

struct StatsLogInner {
    /// Prompt tokens of the requests that finished in the current interval.
    prompt_tokens: AtomicU64,
    /// Generated tokens of the requests that finished in the current interval.
    generation_tokens: AtomicU64,
    /// Prefix-cache query tokens the schedulers reported in the current interval.
    prefix_cache_queries: AtomicU64,
    /// Prefix-cache hit tokens the schedulers reported in the current interval.
    prefix_cache_hits: AtomicU64,
    /// Active logging interval generation (starts at `1` so uninitialized slots never match).
    generation: AtomicU64,
    /// Per-`(replica, scheduler)` atomic occupancy slots read wait-free on updates and drains.
    occupancy: ArcSwap<OccupancyMap>,
    /// Cold-path lock taken only when inserting a previously unseen `(replica, scheduler)` key.
    insert_lock: Mutex<()>,
}

impl Default for StatsLogInner {
    fn default() -> Self {
        Self {
            prompt_tokens: AtomicU64::new(0),
            generation_tokens: AtomicU64::new(0),
            prefix_cache_queries: AtomicU64::new(0),
            prefix_cache_hits: AtomicU64::new(0),
            generation: AtomicU64::new(1),
            occupancy: ArcSwap::from_pointee(BTreeMap::new()),
            insert_lock: Mutex::new(()),
        }
    }
}

/// What the statistics sources feed the statistics log.
#[derive(Clone, Default)]
pub(crate) struct StatsLog {
    inner: Arc<StatsLogInner>,
}

impl fmt::Debug for StatsLog {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("StatsLog")
            .field("generation", &self.inner.generation.load(Ordering::Relaxed))
            .finish_non_exhaustive()
    }
}

impl StatsLog {
    /// Adds a finished request's tokens: `prompt_tokens` of its prompt and `generation_tokens`
    /// it generated.
    pub(crate) fn usage(&self, prompt_tokens: u64, generation_tokens: u64) {
        self.inner
            .prompt_tokens
            .fetch_add(prompt_tokens, Ordering::Relaxed);
        self.inner
            .generation_tokens
            .fetch_add(generation_tokens, Ordering::Relaxed);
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
        self.inner
            .prefix_cache_queries
            .fetch_add(stats.prefix_cache_stats.base.queries, Ordering::Relaxed);
        self.inner
            .prefix_cache_hits
            .fetch_add(stats.prefix_cache_stats.base.hits, Ordering::Relaxed);

        let key = (replica, scheduler);
        let epoch = self.inner.generation.load(Ordering::Acquire);
        let usage = stats.prefix_cache_usage;
        let current = self.inner.occupancy.load();
        if let Some(slot) = current.get(&key) {
            slot.store(running, waiting, usage, epoch);
            return;
        }
        drop(current);

        // Cold path: first report for this `(replica, scheduler)` pair.
        let _guard = service::lock(&self.inner.insert_lock);
        let current = self.inner.occupancy.load();
        let epoch = self.inner.generation.load(Ordering::Acquire);
        if let Some(slot) = current.get(&key) {
            slot.store(running, waiting, usage, epoch);
            return;
        }
        let mut next = (**current).clone();
        next.insert(
            key,
            Arc::new(OccupancySlot::new(running, waiting, usage, epoch)),
        );
        self.inner.occupancy.store(Arc::new(next));
    }

    /// Resets the interval's sums and advances the occupancy generation so the next interval
    /// starts empty.
    fn reset(&self) {
        let _ = self.take_line(1.0);
    }

    /// Takes the interval that lasted `seconds` and states its line, starting the next interval
    /// from none.
    pub(crate) fn take_line(&self, seconds: f64) -> Line {
        let prompt_tokens = self.inner.prompt_tokens.swap(0, Ordering::Relaxed);
        let generation_tokens = self.inner.generation_tokens.swap(0, Ordering::Relaxed);
        let prefix_cache_queries = self.inner.prefix_cache_queries.swap(0, Ordering::Relaxed);
        let prefix_cache_hits = self.inner.prefix_cache_hits.swap(0, Ordering::Relaxed);
        let drained_epoch = self.inner.generation.fetch_add(1, Ordering::AcqRel);

        let occupancy = self.inner.occupancy.load();
        let mut running = 0_u64;
        let mut waiting = 0_u64;
        let mut usage_sum = 0.0_f64;
        let mut active = 0_usize;
        for slot in occupancy.values() {
            if slot.epoch.load(Ordering::Acquire) == drained_epoch {
                running = running.saturating_add(slot.running.load(Ordering::Relaxed));
                waiting = waiting.saturating_add(slot.waiting.load(Ordering::Relaxed));
                usage_sum += f64::from_bits(slot.usage_bits.load(Ordering::Relaxed));
                active += 1;
            }
        }

        let cache_usage = if active == 0 {
            0.0
        } else {
            usage_sum / active as f64
        };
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

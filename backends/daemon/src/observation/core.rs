//! Shared storage core of the observation store, held behind `Arc` by [`super::Store`], its
//! cursors ([`super::cursor`]), and the lazy read views ([`super::view`]).
//!
//! Single-source architecture:
//! - Every engine target (`TargetId > 0`) and the deployment root (`ROOT_TARGET = 0`) owns its
//!   own lock-free [`TargetState`] partition inside [`ArcSwap<BTreeMap<u64, Arc<TargetState>>>`].
//!   Each target's engine metrics carry its `epoch` label and its own local scheduler
//!   [`service::AtomicPage`] bindings directly — eliminating cross-epoch label collisions,
//!   counter inheritance, retired carries, remote gauge carries, and `+1ns` timestamp staleness
//!   hacks. Retiring a target is a single O(1) map removal while preserving all historical
//!   buckets in `stats::Table`.
//! - Metric export semantics (`Standard`, `HistoryOnly`, `ActiveRevisionOnly`) are declared via
//!   [`ExportPolicy`] at registration time rather than hardcoded by metric name.
//! - Historical fine/coarse bucketing flows through a bounded `crossbeam_channel` sized from
//!   [`Retention`]; when full under write-only load, writers flush a batch cleanly without
//!   dropping samples or using ad-hoc try-drain threshold/budget magic constants.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fmt;
use std::sync::atomic::{AtomicI64, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::{Duration, SystemTime};

use arc_swap::{ArcSwap, ArcSwapOption};
use crossbeam_channel::{Receiver, Sender, TrySendError};
use proto::report::live;
use service::AtomicPage;
use tokio::sync::watch;

use super::events::{self, Event, Fields, Kind};
use super::spans;
use super::stats::{self, Bucket, Error, Instrument, Labels, Retention, Value};

/// The label of a `log` event's writer: the part of the daemon or the process that wrote it.
pub const WRITER: &str = "writer";

/// The label of a `revision` event's submitter: `start`, `operator`, a controller's name, or
/// `dynamo` for the Dynamo sidecar's planner.
pub const SUBMITTER: &str = "submitter";

/// Target partition ID for deployment-level metrics not owned by a single engine process.
pub(super) const ROOT_TARGET: u64 = 0;

/// Number of live monotonic counter slots tracked per local scheduler [`AtomicPage`].
pub(super) const LIVE_COUNTER_COUNT: usize = 10;

/// Monotonic counters backed by a local scheduler's [`AtomicPage`], indexed `0..LIVE_COUNTER_COUNT`.
pub(super) const LIVE_COUNTERS: [(usize, &str); LIVE_COUNTER_COUNT] = [
    (live::GENERATION_TOKENS, "generation_tokens_total"),
    (live::PROMPT_TOKENS, "prompt_tokens_total"),
    (live::STEPS, "hlse_scheduler_steps_total"),
    (
        live::PREFIX_CACHE_HIT_TOKENS,
        "hlse_prefix_cache_hit_tokens_total",
    ),
    (
        live::PREFIX_CACHE_QUERIED_TOKENS,
        "hlse_prefix_cache_queried_tokens_total",
    ),
    (
        live::PREEMPTED_REQUESTS,
        "hlse_scheduler_preempted_requests_total",
    ),
    (
        live::SPEC_VERIFY_COMMITTED_TOKENS,
        "hlse_spec_verify_committed_tokens_total",
    ),
    (live::SPEC_VERIFY_ROWS, "hlse_spec_verify_rows_total"),
    (
        live::SPEC_VERIFY_ACCEPTED_TOKENS,
        "hlse_spec_verify_accepted_tokens_total",
    ),
    (
        live::SPEC_VERIFY_DRAFT_TOKENS,
        "hlse_spec_verify_draft_tokens_total",
    ),
];

/// Gauge metrics backed by a local scheduler's [`AtomicPage`]: `(page_slot, name)`.
const LIVE_GAUGES: [(usize, &str); 5] = [
    (live::NUM_RUNNING_REQS, "num_requests_running"),
    (live::NUM_RUNNING_REQS, "hlse_scheduler_running_requests"),
    (live::NUM_WAITING_REQS, "num_requests_waiting"),
    (live::NUM_WAITING_REQS, "hlse_scheduler_waiting_requests"),
    (live::BATCHES_IN_FLIGHT, "hlse_scheduler_batches_in_flight"),
];

/// Declarative `/metrics` exposition policy for a registered metric.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ExportPolicy {
    /// Exported in both SQL `stats` and Prometheus `/metrics` across active targets.
    #[default]
    Standard,
    /// Recorded in historical SQL `stats` only; omitted from live `/metrics` tables (used for
    /// high-cardinality per-expert breakdowns).
    HistoryOnly,
    /// Exported on `/metrics` only for the highest active configuration revision (used for
    /// high-cardinality per-kernel profiling histograms).
    ActiveRevisionOnly,
}

#[derive(Clone, Copy, Debug)]
struct MetricConfig {
    instrument: Instrument,
    export: ExportPolicy,
}

/// Returns the index in [`LIVE_COUNTERS`] if `name` is one of the live-page counter metrics.
pub(super) fn live_counter_index(name: &str) -> Option<usize> {
    LIVE_COUNTERS.iter().position(|&(_, metric)| metric == name)
}

fn is_live_gauge(name: &str) -> bool {
    LIVE_GAUGES.iter().any(|&(_, metric)| metric == name)
}

/// Validates a Prometheus metric name: ASCII letters, digits, and `_`, not starting with a digit.
fn validate_name(name: &str) -> Result<(), Error> {
    let valid = name
        .bytes()
        .next()
        .is_some_and(|first| !first.is_ascii_digit())
        && name
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || byte == b'_');
    if valid {
        Ok(())
    } else {
        Err(Error::Name(name.to_owned()))
    }
}

/// Parses exact `{replica, scheduler, epoch}` labels into `(replica, scheduler, epoch)`.
fn scheduler_epoch_key(labels: &Labels) -> Option<(u32, u32, u64)> {
    if labels.len() != 3 {
        return None;
    }
    let replica = labels.get("replica")?.parse::<u32>().ok()?;
    let scheduler = labels.get("scheduler")?.parse::<u32>().ok()?;
    let epoch = labels.get("epoch")?.parse::<u64>().ok()?;
    Some((replica, scheduler, epoch))
}

/// The source of the times the store records and reads windows against.
pub trait Clock: Send + Sync {
    fn now(&self) -> SystemTime;
}

/// The host's wall clock.
#[derive(Clone, Copy, Debug, Default)]
pub struct System;

impl Clock for System {
    fn now(&self) -> SystemTime {
        SystemTime::now()
    }
}

/// Nanoseconds since the Unix epoch; earlier times are the epoch.
pub(super) fn nanos(time: SystemTime) -> i64 {
    i64::try_from(crate::clock::unix_nanos(time)).unwrap_or(i64::MAX)
}

struct LiveHistogram {
    start: i64,
    histogram: proto::histogram::Histogram,
}

/// Reader-lock-free, zero-`Mutex` atomic SeqLock holding one scalar series' `(value, last_ns,
/// stale_before)` state so `/metrics` scrapes and steady-state `Counter`/`Gauge` updates never
/// contend on a `Mutex` and never tear `(value, last_ns)` across `record`, `expire`, or
/// `mark_stale`.
///
/// Memory-ordering proof (C++20 `[atomics.fences]` §31.11/2):
/// - Writers claim an even `seq` via CAS `s -> s + 1` (`Acquire`), issue `fence(Release)`, update
///   the relaxed atomic payload fields, and publish `s + 2` (`Release`) via RAII drop guard.
/// - Readers load `s1 = seq.load(Acquire)` (retrying if odd), load relaxed atomic payload fields
///   (no data race because every payload field is atomic), issue `fence(Acquire)`, and re-check
///   `s2 = seq.load(Relaxed)`. If a reader observed any store from epoch `s + 1`, the writer's
///   `fence(Release)` synchronizes with the reader's `fence(Acquire)`, guaranteeing `s2 != s1`.
struct AtomicScalar {
    seq: AtomicU64,
    value_bits: AtomicU64,
    /// Latest observation timestamp in Unix nanoseconds, or `i64::MIN` when unwritten/expired.
    last_ns: AtomicI64,
    /// Observations with `now < stale_before` are ignored so late writers cannot resurrect a
    /// stale series.
    stale_before: AtomicI64,
}

struct ScalarWriteGuard<'a> {
    scalar: &'a AtomicScalar,
    start_seq: u64,
}

impl Drop for ScalarWriteGuard<'_> {
    fn drop(&mut self) {
        self.scalar
            .seq
            .store(self.start_seq.wrapping_add(2), Ordering::Release);
    }
}

impl AtomicScalar {
    const fn new() -> Self {
        Self {
            seq: AtomicU64::new(0),
            value_bits: AtomicU64::new(0.0_f64.to_bits()),
            last_ns: AtomicI64::new(i64::MIN),
            stale_before: AtomicI64::new(i64::MIN),
        }
    }

    #[inline]
    fn write_guard(&self) -> ScalarWriteGuard<'_> {
        loop {
            let s = self.seq.load(Ordering::Relaxed);
            if s & 1 != 0 {
                std::hint::spin_loop();
                continue;
            }
            if self
                .seq
                .compare_exchange_weak(s, s.wrapping_add(1), Ordering::Acquire, Ordering::Relaxed)
                .is_ok()
            {
                std::sync::atomic::fence(Ordering::Release);
                return ScalarWriteGuard {
                    scalar: self,
                    start_seq: s,
                };
            }
        }
    }

    fn record_counter(&self, delta: f64, now: i64) {
        let _guard = self.write_guard();
        if now < self.stale_before.load(Ordering::Relaxed) {
            return;
        }
        let prev_ns = self.last_ns.load(Ordering::Relaxed);
        let (next_val, next_ns) = if prev_ns == i64::MIN {
            (delta, now)
        } else {
            (
                f64::from_bits(self.value_bits.load(Ordering::Relaxed)) + delta,
                prev_ns.max(now),
            )
        };
        self.value_bits.store(next_val.to_bits(), Ordering::Relaxed);
        self.last_ns.store(next_ns, Ordering::Relaxed);
    }

    fn record_gauge(&self, reading: f64, now: i64) {
        let _guard = self.write_guard();
        if now < self.stale_before.load(Ordering::Relaxed) {
            return;
        }
        let prev_ns = self.last_ns.load(Ordering::Relaxed);
        if prev_ns != i64::MIN && now < prev_ns {
            return;
        }
        self.value_bits.store(reading.to_bits(), Ordering::Relaxed);
        self.last_ns.store(now, Ordering::Relaxed);
    }

    fn expire(&self) {
        let _guard = self.write_guard();
        self.last_ns.store(i64::MIN, Ordering::Relaxed);
    }

    fn mark_stale(&self, before: i64) {
        let _guard = self.write_guard();
        let next_stale = self.stale_before.load(Ordering::Relaxed).max(before);
        self.stale_before.store(next_stale, Ordering::Relaxed);
        let current_ns = self.last_ns.load(Ordering::Relaxed);
        if current_ns != i64::MIN && current_ns < next_stale {
            self.last_ns.store(i64::MIN, Ordering::Relaxed);
        }
    }

    fn snapshot(&self) -> Option<(f64, i64)> {
        loop {
            let s1 = self.seq.load(Ordering::Acquire);
            if s1 & 1 != 0 {
                std::hint::spin_loop();
                continue;
            }
            let bits = self.value_bits.load(Ordering::Relaxed);
            let last_ns = self.last_ns.load(Ordering::Relaxed);
            let stale_before = self.stale_before.load(Ordering::Relaxed);
            std::sync::atomic::fence(Ordering::Acquire);
            let s2 = self.seq.load(Ordering::Relaxed);
            if s1 == s2 {
                return (last_ns != i64::MIN && last_ns >= stale_before)
                    .then_some((f64::from_bits(bits), last_ns));
            }
        }
    }
}

enum SeriesStorage {
    Counter(AtomicScalar),
    Gauge(AtomicScalar),
    Histogram {
        current: ArcSwapOption<LiveHistogram>,
        /// Serializes histogram bucket merges and holds `stale_before` so older samples cannot
        /// resurrect a marked-stale histogram; readers stay wait-free via `ArcSwapOption`.
        stale_before: Mutex<i64>,
    },
}

/// Live summary of one `(name, labels, revision)` series read lock-free by `/metrics`.
struct AtomicSeries {
    storage: SeriesStorage,
}

impl AtomicSeries {
    fn new(instrument: Instrument) -> Self {
        let storage = match instrument {
            Instrument::Counter => SeriesStorage::Counter(AtomicScalar::new()),
            Instrument::Gauge => SeriesStorage::Gauge(AtomicScalar::new()),
            Instrument::Histogram => SeriesStorage::Histogram {
                current: ArcSwapOption::empty(),
                stale_before: Mutex::new(i64::MIN),
            },
        };
        Self { storage }
    }

    fn from_bucket(instrument: Instrument, bucket: Option<&Bucket>) -> Self {
        let series = Self::new(instrument);
        if let Some(bucket) = bucket {
            series.record(&bucket.value, bucket.start);
        }
        series
    }

    fn record(&self, value: &Value, now: i64) {
        match (&self.storage, value) {
            (SeriesStorage::Counter(state), Value::Number(delta)) => {
                state.record_counter(*delta, now);
            }
            (SeriesStorage::Gauge(state), Value::Number(reading)) => {
                state.record_gauge(*reading, now);
            }
            (
                SeriesStorage::Histogram {
                    current,
                    stale_before,
                },
                Value::Histogram(incoming),
            ) => {
                let stale = stale_before.lock().unwrap_or_else(PoisonError::into_inner);
                if now < *stale {
                    return;
                }
                let next = match current.load().as_deref() {
                    Some(existing) => {
                        let mut merged = existing.histogram.clone();
                        merged.merge(incoming);
                        LiveHistogram {
                            start: existing.start.max(now),
                            histogram: merged,
                        }
                    }
                    None => LiveHistogram {
                        start: now,
                        histogram: incoming.clone(),
                    },
                };
                current.store(Some(Arc::new(next)));
            }
            _ => {}
        }
    }

    fn expire(&self) {
        match &self.storage {
            SeriesStorage::Counter(state) | SeriesStorage::Gauge(state) => state.expire(),
            SeriesStorage::Histogram {
                current,
                stale_before,
            } => {
                let _guard = stale_before.lock().unwrap_or_else(PoisonError::into_inner);
                current.store(None);
            }
        }
    }

    fn mark_stale(&self, before: i64) {
        match &self.storage {
            SeriesStorage::Counter(state) | SeriesStorage::Gauge(state) => state.mark_stale(before),
            SeriesStorage::Histogram {
                current,
                stale_before,
            } => {
                let mut stale = stale_before.lock().unwrap_or_else(PoisonError::into_inner);
                *stale = (*stale).max(before);
                if current
                    .load()
                    .as_deref()
                    .is_some_and(|existing| existing.start < *stale)
                {
                    current.store(None);
                }
            }
        }
    }

    /// Lock-free snapshot of this series' current value (`None` when stale, expired, or unwritten).
    fn read(&self) -> Option<Bucket> {
        match &self.storage {
            SeriesStorage::Counter(state) | SeriesStorage::Gauge(state) => {
                state.snapshot().map(|(value, start)| Bucket {
                    start,
                    value: Value::Number(value),
                })
            }
            SeriesStorage::Histogram { current, .. } => {
                let snap = current.load_full()?;
                Some(Bucket {
                    start: snap.start,
                    value: Value::Histogram(snap.histogram.clone()),
                })
            }
        }
    }
}

#[derive(Clone)]
struct LiveMetric {
    instrument: Instrument,
    series: HashMap<Labels, Vec<(u64, Arc<AtomicSeries>)>>,
}

#[derive(Clone, Default)]
struct LiveTable {
    metrics: HashMap<String, Arc<LiveMetric>>,
}

impl LiveTable {
    fn get_series(&self, name: &str, labels: &Labels, revision: u64) -> Option<Arc<AtomicSeries>> {
        let metric = self.metrics.get(name)?;
        let revisions = metric.series.get(labels)?;
        revisions
            .iter()
            .find(|(rev, _)| *rev == revision)
            .map(|(_, series)| Arc::clone(series))
    }

    fn insert_series(
        &mut self,
        name: &str,
        labels: &Labels,
        revision: u64,
        instrument: Instrument,
    ) -> Arc<AtomicSeries> {
        let metric = match self.metrics.get_mut(name) {
            Some(existing) => Arc::make_mut(existing),
            None => Arc::make_mut(self.metrics.entry(name.to_owned()).or_insert_with(|| {
                Arc::new(LiveMetric {
                    instrument,
                    series: HashMap::new(),
                })
            })),
        };
        let revisions = metric.series.entry(labels.clone()).or_default();
        if let Some((_, existing)) = revisions.iter().find(|(rev, _)| *rev == revision) {
            return Arc::clone(existing);
        }
        let series = Arc::new(AtomicSeries::new(instrument));
        revisions.push((revision, Arc::clone(&series)));
        series
    }
}

/// One local scheduler's shared-memory [`AtomicPage`] bound directly to its owning engine target.
struct LivePageBinding {
    page: Arc<AtomicPage>,
    revision: AtomicU64,
}

/// Snapshot of live occupancy and step count reported by one scheduler interval.
#[derive(Clone, Copy, Debug)]
pub(super) struct SchedulerReading {
    pub(super) running: u64,
    pub(super) waiting: u64,
    pub(super) cache_usage: f64,
    pub(super) steps: u64,
    pub(super) revision: u64,
}

/// Lock-free per-scheduler live occupancy and step-delta bookkeeping owned by one engine target.
struct LiveSchedulerState {
    running: AtomicU64,
    waiting: AtomicU64,
    cache_usage_bits: AtomicU64,
    last_steps: AtomicU64,
}

impl Default for LiveSchedulerState {
    fn default() -> Self {
        Self {
            running: AtomicU64::new(0),
            waiting: AtomicU64::new(0),
            cache_usage_bits: AtomicU64::new(0.0_f64.to_bits()),
            last_steps: AtomicU64::new(0),
        }
    }
}

/// Live telemetry partition owned by one engine target (`target_id > 0`) or by the deployment root
/// (`ROOT_TARGET = 0`). Retiring an engine target simply removes its `TargetState` from
/// `Core::targets` in O(1), atomically clearing all of its live series, `AtomicPage`s, and
/// scheduler occupancy without touching any other epoch's state.
struct TargetState {
    live: ArcSwap<LiveTable>,
    live_insert_lock: Mutex<()>,
    pages: ArcSwap<BTreeMap<(u32, u32, u64), Arc<LivePageBinding>>>,
    pages_lock: Mutex<()>,
    schedulers: ArcSwap<BTreeMap<(u32, u32, u64), Arc<LiveSchedulerState>>>,
    schedulers_lock: Mutex<()>,
}

impl Default for TargetState {
    fn default() -> Self {
        Self {
            live: ArcSwap::from_pointee(LiveTable::default()),
            live_insert_lock: Mutex::new(()),
            pages: ArcSwap::from_pointee(BTreeMap::new()),
            pages_lock: Mutex::new(()),
            schedulers: ArcSwap::from_pointee(BTreeMap::new()),
            schedulers_lock: Mutex::new(()),
        }
    }
}

impl TargetState {
    fn get_or_insert_series(
        &self,
        name: &str,
        labels: &Labels,
        revision: u64,
        instrument: Instrument,
    ) -> Arc<AtomicSeries> {
        let table = self.live.load();
        if let Some(series) = table.get_series(name, labels, revision) {
            return series;
        }
        drop(table);

        let _guard = self
            .live_insert_lock
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        let current = self.live.load();
        if let Some(series) = current.get_series(name, labels, revision) {
            return series;
        }
        let mut next = (**current).clone();
        let series = next.insert_series(name, labels, revision, instrument);
        self.live.store(Arc::new(next));
        series
    }

    fn scheduler_state(&self, key: (u32, u32, u64)) -> Arc<LiveSchedulerState> {
        let current = self.schedulers.load();
        if let Some(state) = current.get(&key) {
            return Arc::clone(state);
        }
        drop(current);

        let _guard = self
            .schedulers_lock
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        let current = self.schedulers.load();
        if let Some(state) = current.get(&key) {
            return Arc::clone(state);
        }
        let mut next = (**current).clone();
        let state = Arc::new(LiveSchedulerState::default());
        next.insert(key, Arc::clone(&state));
        self.schedulers.store(Arc::new(next));
        state
    }
}

/// Deferred historical time-bucket operation sent lock-free from writers to `stats::Table`.
enum HistoryOp {
    Record {
        name: String,
        labels: Labels,
        revision: u64,
        instrument: Instrument,
        value: Value,
        now: i64,
    },
    CountersBatch {
        name: String,
        revision: u64,
        entries: Vec<(Labels, f64)>,
        now: i64,
    },
    Batch {
        revision: u64,
        entries: Vec<(String, Labels, Instrument, Value)>,
        now: i64,
    },
    ExpireGauges {
        names: Vec<String>,
    },
}

/// Compact tombstone set for retired engine targets: collapses contiguous retired IDs `1..=N`
/// into one watermark while also tracking out-of-order retirements exactly so late writes can
/// never recreate a retired target partition in `/metrics`.
#[derive(Default)]
struct RetiredTargets {
    contiguous: u64,
    above: BTreeSet<u64>,
}

impl RetiredTargets {
    fn insert(&mut self, id: u64) {
        if id == ROOT_TARGET || id <= self.contiguous {
            return;
        }
        self.above.insert(id);
        while self.above.first().copied() == Some(self.contiguous + 1) {
            self.above.pop_first();
            self.contiguous += 1;
        }
    }

    fn contains(&self, id: u64) -> bool {
        id != ROOT_TARGET && (id <= self.contiguous || self.above.contains(&id))
    }
}

/// Atomically published live target partitions together with deployment-owned cumulative counter
/// offsets folded from retired engine targets. Offsets belong to the deployment (the lifetime of
/// this [`Core`]), never to whether an engine target is currently live, so single-replica crashes,
/// zero-engine gaps, and restarts never reset cumulative totals. Bundling both in one [`ArcSwap`]
/// ensures concurrent `/metrics` scrapes never observe a torn drop between removing a retiring
/// target and publishing its cumulative counter total.
#[derive(Clone, Default)]
struct LiveSnapshot {
    targets: BTreeMap<u64, Arc<TargetState>>,
    /// Deployment-owned cumulative `Instrument::Counter` totals folded from retired engine
    /// targets, keyed by `(metric_name, labels_without_epoch)` for O(1) Prometheus cardinality
    /// across arbitrarily many epoch switches and restarts. Persists for the life of the
    /// deployment regardless of live engine count.
    retired_counters: BTreeMap<(String, Labels), (u64, Bucket)>,
}

/// Removes the `"epoch"` label when folding a retired target's counters into
/// [`LiveSnapshot::retired_counters`], keeping Prometheus cardinality bounded across epoch
/// switches while letting live epochs continue reporting their own `epoch="..."` series.
fn retired_counter_labels(labels: &Labels) -> Labels {
    labels
        .iter()
        .filter(|(k, _)| k.as_str() != "epoch")
        .map(|(k, v)| (k.clone(), v.clone()))
        .collect()
}

/// Folds `bucket` at `revision` into `retired_counters` under `(name, labels)`.
fn fold_retired_counter(
    retired_counters: &mut BTreeMap<(String, Labels), (u64, Bucket)>,
    name: String,
    labels: Labels,
    revision: u64,
    bucket: Bucket,
) {
    match retired_counters.entry((name, labels)) {
        std::collections::btree_map::Entry::Vacant(slot) => {
            slot.insert((revision, bucket));
        }
        std::collections::btree_map::Entry::Occupied(mut slot) => {
            let (best_rev, acc) = slot.get_mut();
            *best_rev = (*best_rev).max(revision);
            acc.start = acc.start.max(bucket.start);
            acc.value.fold(&bucket.value, Instrument::Counter);
        }
    }
}

/// Shared state of one observation store, independent of the read views and cursors that project
/// it.
pub(super) struct Core {
    clock: Arc<dyn Clock>,
    limits: stats::Limits,
    /// Declared metric instruments and export policies, read wait-free on every write and scrape.
    registry: ArcSwap<HashMap<String, MetricConfig>>,
    registry_lock: Mutex<()>,
    /// Atomically published live telemetry partitions (`0` = deployment root, `1..` = engine
    /// targets) plus deployment-owned cumulative retired counter offsets, read wait-free on
    /// writes, `/metrics` scrapes, and `StatsLog` lines.
    snapshot: ArcSwap<LiveSnapshot>,
    /// Serializes target map updates and holds tombstones for retired `target_id`s.
    retired_targets: Mutex<RetiredTargets>,
    /// Highest configuration revision written (for `ExportPolicy::ActiveRevisionOnly`).
    latest_revision: AtomicU64,
    /// Count of [`HistoryOp`] batches submitted to `history_tx` (bumped before send).
    enqueued_ops: AtomicU64,
    /// Count of [`HistoryOp`] batches applied to `stats` (bumped after updating `drained_gen`).
    drained_ops: AtomicU64,
    /// Latest `stats::Table::generation()` observed under `self.stats` lock.
    drained_gen: AtomicU64,
    /// Bounded channel offloading historical fine/coarse bucketing to `stats`.
    history_tx: Sender<HistoryOp>,
    history_rx: Receiver<HistoryOp>,
    /// Historical time-bucketed table drained on demand by SQL / window queries.
    stats: Mutex<stats::Table>,
    events: Mutex<events::Table>,
    /// The id of the last appended event, which subscriptions wait on.
    appended: watch::Sender<u64>,
    /// What reads the deployment's spans for a query of `span` events ([`spans`]).
    spans: Mutex<Option<spans::Reader>>,
    /// Exact logical expert count per routed layer (`layer -> num_experts`) observed from
    /// `ForwardStats::expert_tokens` vectors, even when trailing experts had zero tokens.
    expert_layer_widths: std::sync::RwLock<BTreeMap<String, usize>>,
}

impl fmt::Debug for Core {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Core")
            .field("limits", &self.limits)
            .finish_non_exhaustive()
    }
}

impl Core {
    pub(super) fn new(clock: Arc<dyn Clock>, retention: Retention) -> Result<Self, Error> {
        let limits = stats::Limits::new(&retention)?;
        let first = u64::try_from(nanos(clock.now())).unwrap_or(0) + 1;
        let events = events::Table::starting(first);
        let appended = watch::Sender::new(events.last());
        let (history_tx, history_rx) = crossbeam_channel::bounded(limits.capacity);

        let mut initial_targets = BTreeMap::new();
        initial_targets.insert(ROOT_TARGET, Arc::new(TargetState::default()));
        let initial_snapshot = LiveSnapshot {
            targets: initial_targets,
            retired_counters: BTreeMap::new(),
        };

        Ok(Self {
            clock,
            limits,
            registry: ArcSwap::from_pointee(HashMap::new()),
            registry_lock: Mutex::new(()),
            snapshot: ArcSwap::from_pointee(initial_snapshot),
            retired_targets: Mutex::new(RetiredTargets::default()),
            latest_revision: AtomicU64::new(0),
            enqueued_ops: AtomicU64::new(0),
            drained_ops: AtomicU64::new(0),
            drained_gen: AtomicU64::new(0),
            history_tx,
            history_rx,
            stats: Mutex::new(stats::Table::new(limits)),
            events: Mutex::new(events),
            appended,
            spans: Mutex::new(None),
            expert_layer_widths: std::sync::RwLock::new(BTreeMap::new()),
        })
    }

    pub(super) fn note_expert_layer_width(&self, layer: &str, width: usize) {
        if width == 0 {
            return;
        }
        if let Ok(read) = self.expert_layer_widths.read()
            && read.get(layer).copied() == Some(width)
        {
            return;
        }
        if let Ok(mut write) = self.expert_layer_widths.write() {
            write.insert(layer.to_owned(), width);
        }
    }

    pub(super) fn expert_layer_widths(&self) -> BTreeMap<String, usize> {
        self.expert_layer_widths
            .read()
            .map(|guard| guard.clone())
            .unwrap_or_default()
    }

    pub(super) fn appended(&self) -> watch::Receiver<u64> {
        self.appended.subscribe()
    }

    pub(super) fn now(&self) -> SystemTime {
        self.clock.now()
    }

    pub(super) fn fine_width(&self) -> i64 {
        self.limits.fine_width
    }

    /// Declares a metric's `instrument` and [`ExportPolicy`]. Idempotent when the same instrument
    /// is re-registered (upgrading export policy if explicitly specified).
    pub(super) fn register_metric(
        &self,
        name: &str,
        instrument: Instrument,
        export: ExportPolicy,
    ) -> Result<(), Error> {
        validate_name(name)?;
        let _guard = self
            .registry_lock
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        let current = self.registry.load();
        if let Some(existing) = current.get(name) {
            if existing.instrument != instrument {
                return Err(Error::Instrument {
                    name: name.to_owned(),
                    existing: existing.instrument,
                    requested: instrument,
                });
            }
            if existing.export == export {
                return Ok(());
            }
        }
        let mut next = (**current).clone();
        next.insert(name.to_owned(), MetricConfig { instrument, export });
        self.registry.store(Arc::new(next));
        Ok(())
    }

    /// Ensures `name` is registered with `instrument` and returns its [`ExportPolicy`].
    fn ensure_metric(&self, name: &str, instrument: Instrument) -> Result<ExportPolicy, Error> {
        let current = self.registry.load();
        if let Some(spec) = current.get(name) {
            if spec.instrument != instrument {
                return Err(Error::Instrument {
                    name: name.to_owned(),
                    existing: spec.instrument,
                    requested: instrument,
                });
            }
            return Ok(spec.export);
        }
        drop(current);

        let _guard = self
            .registry_lock
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        let current = self.registry.load();
        if let Some(spec) = current.get(name) {
            if spec.instrument != instrument {
                return Err(Error::Instrument {
                    name: name.to_owned(),
                    existing: spec.instrument,
                    requested: instrument,
                });
            }
            return Ok(spec.export);
        }
        let mut next = (**current).clone();
        next.insert(
            name.to_owned(),
            MetricConfig {
                instrument,
                export: ExportPolicy::Standard,
            },
        );
        self.registry.store(Arc::new(next));
        Ok(ExportPolicy::Standard)
    }

    /// Resolves the live [`TargetState`] for `target_id`, returning `None` if `target_id` has
    /// already been retired so late reports can never recreate a retired target in `/metrics`.
    fn target_state(&self, target_id: u64) -> Option<Arc<TargetState>> {
        let current = self.snapshot.load();
        if let Some(state) = current.targets.get(&target_id) {
            return Some(Arc::clone(state));
        }
        drop(current);

        let retired = self
            .retired_targets
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        if retired.contains(target_id) {
            return None;
        }
        let current = self.snapshot.load();
        if let Some(state) = current.targets.get(&target_id) {
            return Some(Arc::clone(state));
        }
        let mut next = (**current).clone();
        let state = Arc::new(TargetState::default());
        next.targets.insert(target_id, Arc::clone(&state));
        self.snapshot.store(Arc::new(next));
        Some(state)
    }

    /// Atomically removes an engine target partition and tombstones `target_id` so late writes
    /// can never resurrect it. All gauges, histograms, attached `AtomicPage`s, and scheduler
    /// occupancy of `target_id` leave `/metrics` and `StatsLog` immediately; `target_id`'s
    /// exported `Instrument::Counter` totals (both `TargetState::live` counters and `AtomicPage`
    /// `LIVE_COUNTERS`) always fold atomically into the deployment-owned
    /// [`LiveSnapshot::retired_counters`], independent of whether another engine target is live,
    /// so deployment-wide `/metrics` counter sums stay strictly monotonic across epoch switches,
    /// topology shrinks, and crash/restart gaps.
    pub(super) fn retire_target(&self, target_id: u64) {
        if target_id == ROOT_TARGET {
            return;
        }
        let mut retired = self
            .retired_targets
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        retired.insert(target_id);
        let current = self.snapshot.load();
        let mut next = (**current).clone();
        let Some(target) = next.targets.remove(&target_id) else {
            return;
        };

        let registry = self.registry.load();
        let live = target.live.load();
        let pages = target.pages.load();

        for (name, metric) in &live.metrics {
            if metric.instrument != Instrument::Counter {
                continue;
            }
            let policy = registry
                .get(name.as_str())
                .map_or(ExportPolicy::Standard, |spec| spec.export);
            if policy == ExportPolicy::HistoryOnly {
                continue;
            }
            let live_backed = !pages.is_empty() && live_counter_index(name).is_some();
            for (labels, revisions) in &metric.series {
                if live_backed
                    && scheduler_epoch_key(labels).is_some_and(|key| pages.contains_key(&key))
                {
                    continue;
                }
                let mut combined: Option<(u64, Bucket)> = None;
                for &(revision, ref series) in revisions {
                    let Some(total) = series.read() else {
                        continue;
                    };
                    match &mut combined {
                        None => combined = Some((revision, total)),
                        Some((best_rev, acc)) => {
                            *best_rev = (*best_rev).max(revision);
                            acc.start = acc.start.max(total.start);
                            acc.value.fold(&total.value, Instrument::Counter);
                        }
                    }
                }
                if let Some((revision, bucket)) = combined {
                    fold_retired_counter(
                        &mut next.retired_counters,
                        name.clone(),
                        retired_counter_labels(labels),
                        revision,
                        bucket,
                    );
                }
            }
        }

        if !pages.is_empty() {
            let now = nanos(self.now());
            for (&(replica, scheduler, _epoch), binding) in pages.iter() {
                let labels: Labels = [
                    ("replica".to_owned(), replica.to_string()),
                    ("scheduler".to_owned(), scheduler.to_string()),
                ]
                .into();
                let rev = binding.revision.load(Ordering::Relaxed);
                for &(slot, name) in &LIVE_COUNTERS {
                    let count = binding.page.load(slot, Ordering::Acquire);
                    if count > 0 {
                        let bucket = Bucket {
                            start: now,
                            value: Value::Number(count as f64),
                        };
                        fold_retired_counter(
                            &mut next.retired_counters,
                            name.to_owned(),
                            labels.clone(),
                            rev,
                            bucket,
                        );
                    }
                }
            }
        }
        self.snapshot.store(Arc::new(next));
    }

    fn apply_history_op(table: &mut stats::Table, op: HistoryOp) {
        match op {
            HistoryOp::Record {
                name,
                labels,
                revision,
                instrument,
                value,
                now,
            } => {
                let _ = table.record(&name, &labels, revision, instrument, &value, now);
            }
            HistoryOp::CountersBatch {
                name,
                revision,
                entries,
                now,
            } => {
                for (labels, value) in entries {
                    let _ = table.record(
                        &name,
                        &labels,
                        revision,
                        Instrument::Counter,
                        &Value::Number(value),
                        now,
                    );
                }
            }
            HistoryOp::Batch {
                revision,
                entries,
                now,
            } => {
                for (name, labels, instrument, value) in entries {
                    let _ = table.record(&name, &labels, revision, instrument, &value, now);
                }
            }
            HistoryOp::ExpireGauges { names } => {
                for name in &names {
                    table.expire(name, |_| true);
                }
            }
        }
    }

    fn drain_history_all(&self, table: &mut stats::Table) {
        let mut drained = 0u64;
        while let Ok(op) = self.history_rx.try_recv() {
            Self::apply_history_op(table, op);
            drained += 1;
        }
        // Publish `drained_gen` BEFORE advancing `drained_ops` so a lock-free reader that
        // observes `drained_ops == enqueued_ops` with Acquire ordering is guaranteed to observe
        // the resulting `table.generation()`.
        self.drained_gen
            .store(table.generation(), Ordering::Release);
        if drained > 0 {
            self.drained_ops.fetch_add(drained, Ordering::Release);
        }
    }

    fn enqueue_history(&self, op: HistoryOp) {
        // Advance `enqueued_ops` BEFORE pushing so no reader can observe `enqueued == drained`
        // while an undrained op is already queued or in flight.
        self.enqueued_ops.fetch_add(1, Ordering::Release);
        match self.history_tx.try_send(op) {
            Ok(()) => {}
            Err(TrySendError::Full(overflow)) => {
                let mut table = self.stats.lock().unwrap_or_else(PoisonError::into_inner);
                let mut drained = 0u64;
                while let Ok(queued) = self.history_rx.try_recv() {
                    Self::apply_history_op(&mut table, queued);
                    drained += 1;
                }
                Self::apply_history_op(&mut table, overflow);
                drained += 1;
                self.drained_gen
                    .store(table.generation(), Ordering::Release);
                self.drained_ops.fetch_add(drained, Ordering::Release);
            }
            Err(TrySendError::Disconnected(_)) => {
                self.drained_ops.fetch_add(1, Ordering::Release);
            }
        }
    }

    pub(super) fn record_for(
        &self,
        target_id: u64,
        name: &str,
        labels: &Labels,
        revision: u64,
        instrument: Instrument,
        value: Value,
    ) -> Result<(), Error> {
        validate_name(name)?;
        let export = self.ensure_metric(name, instrument)?;
        let now = nanos(self.now());

        if export != ExportPolicy::HistoryOnly
            && let Some(target) = self.target_state(target_id)
        {
            let series = target.get_or_insert_series(name, labels, revision, instrument);
            series.record(&value, now);
        }
        self.latest_revision.fetch_max(revision, Ordering::Release);
        self.enqueue_history(HistoryOp::Record {
            name: name.to_owned(),
            labels: labels.clone(),
            revision,
            instrument,
            value,
            now,
        });
        Ok(())
    }

    /// Records a counter delta into historical time buckets only (when a local engine's
    /// [`AtomicPage`] is already the live `/metrics` source of truth).
    pub(super) fn record_history_counter(
        &self,
        name: &str,
        labels: &Labels,
        revision: u64,
        delta: f64,
    ) -> Result<(), Error> {
        validate_name(name)?;
        self.ensure_metric(name, Instrument::Counter)?;
        let now = nanos(self.now());
        self.latest_revision.fetch_max(revision, Ordering::Release);
        self.enqueue_history(HistoryOp::Record {
            name: name.to_owned(),
            labels: labels.clone(),
            revision,
            instrument: Instrument::Counter,
            value: Value::Number(delta),
            now,
        });
        Ok(())
    }

    /// Records a batch of counter updates on `target_id` using a single wall-clock read and a
    /// single historical channel send. Steady-state series updates use per-series atomic SeqLocks
    /// (zero `Mutex`); first-time series registration serializes under `live_insert_lock`.
    pub(super) fn record_counters_batch_for(
        &self,
        target_id: u64,
        name: &str,
        revision: u64,
        entries: &[(Labels, f64)],
    ) -> Result<(), Error> {
        if entries.is_empty() {
            return Ok(());
        }
        validate_name(name)?;
        for (_, value) in entries {
            if !value.is_finite() || *value < 0.0 {
                return Err(Error::Value {
                    name: name.to_owned(),
                    value: *value,
                });
            }
        }
        let export = self.ensure_metric(name, Instrument::Counter)?;
        let now = nanos(self.now());

        if export != ExportPolicy::HistoryOnly
            && let Some(target) = self.target_state(target_id)
        {
            let table = target.live.load();
            let missing = entries
                .iter()
                .any(|(labels, _)| table.get_series(name, labels, revision).is_none());
            if !missing {
                for (labels, value) in entries {
                    if let Some(series) = table.get_series(name, labels, revision) {
                        series.record(&Value::Number(*value), now);
                    }
                }
            } else {
                drop(table);
                let resolved = {
                    let _guard = target
                        .live_insert_lock
                        .lock()
                        .unwrap_or_else(PoisonError::into_inner);
                    let current = target.live.load();
                    let mut next = (**current).clone();
                    let mut out = Vec::with_capacity(entries.len());
                    for (labels, _) in entries {
                        out.push(next.insert_series(name, labels, revision, Instrument::Counter));
                    }
                    target.live.store(Arc::new(next));
                    out
                };
                for (series, (_, value)) in resolved.iter().zip(entries) {
                    series.record(&Value::Number(*value), now);
                }
            }
        }
        self.latest_revision.fetch_max(revision, Ordering::Release);
        self.enqueue_history(HistoryOp::CountersBatch {
            name: name.to_owned(),
            revision,
            entries: entries.to_vec(),
            now,
        });
        Ok(())
    }

    /// Records a heterogeneous batch of observations on `target_id`: steady-state `Counter`/`Gauge`
    /// updates use per-series atomic SeqLocks (zero `Mutex`), while `Histogram` merges serialize
    /// per-series and publish wait-free to readers via `ArcSwapOption` (first-time series
    /// registration takes `live_insert_lock`).
    pub(super) fn record_batch_for<'a>(
        &self,
        target_id: u64,
        revision: u64,
        entries: impl IntoIterator<Item = (&'a str, Labels, Instrument, Value)>,
    ) -> Result<(), Error> {
        let collected: Vec<(String, Labels, Instrument, Value)> = entries
            .into_iter()
            .map(|(name, labels, instrument, value)| (name.to_owned(), labels, instrument, value))
            .collect();
        if collected.is_empty() {
            return Ok(());
        }
        let mut policies = Vec::with_capacity(collected.len());
        for (name, _, instrument, _) in &collected {
            validate_name(name)?;
            policies.push(self.ensure_metric(name, *instrument)?);
        }
        let now = nanos(self.now());

        let has_live = policies.iter().any(|&p| p != ExportPolicy::HistoryOnly);
        if has_live && let Some(target) = self.target_state(target_id) {
            let table = target.live.load();
            let missing = collected
                .iter()
                .zip(&policies)
                .any(|((name, labels, _, _), &policy)| {
                    policy != ExportPolicy::HistoryOnly
                        && table.get_series(name, labels, revision).is_none()
                });
            if !missing {
                for ((name, labels, _, value), &policy) in collected.iter().zip(&policies) {
                    if policy != ExportPolicy::HistoryOnly
                        && let Some(series) = table.get_series(name, labels, revision)
                    {
                        series.record(value, now);
                    }
                }
            } else {
                drop(table);
                let resolved = {
                    let _guard = target
                        .live_insert_lock
                        .lock()
                        .unwrap_or_else(PoisonError::into_inner);
                    let current = target.live.load();
                    let mut next = (**current).clone();
                    let mut out = Vec::with_capacity(collected.len());
                    for ((name, labels, instrument, _), &policy) in collected.iter().zip(&policies)
                    {
                        if policy == ExportPolicy::HistoryOnly {
                            out.push(None);
                        } else {
                            out.push(Some(next.insert_series(
                                name,
                                labels,
                                revision,
                                *instrument,
                            )));
                        }
                    }
                    target.live.store(Arc::new(next));
                    out
                };
                for (series, (_, _, _, value)) in resolved.iter().zip(&collected) {
                    if let Some(series) = series {
                        series.record(value, now);
                    }
                }
            }
        }

        self.latest_revision.fetch_max(revision, Ordering::Release);
        self.enqueue_history(HistoryOp::Batch {
            revision,
            entries: collected,
            now,
        });
        Ok(())
    }

    /// Attaches a local scheduler's [`AtomicPage`] directly to `target_id` under
    /// `(replica, scheduler, epoch)`. Idempotent across repeated `State(info)` announcements.
    pub(super) fn attach_live_page(
        &self,
        target_id: u64,
        key: (u32, u32, u64),
        page: Arc<AtomicPage>,
        revision: u64,
    ) {
        for &(_, name) in &LIVE_COUNTERS {
            let _ = self.ensure_metric(name, Instrument::Counter);
        }
        for &(_, name) in &LIVE_GAUGES {
            let _ = self.ensure_metric(name, Instrument::Gauge);
        }
        let Some(target) = self.target_state(target_id) else {
            return;
        };
        let _guard = target
            .pages_lock
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        let current = target.pages.load();
        if let Some(existing) = current.get(&key) {
            existing.revision.fetch_max(revision, Ordering::Relaxed);
            return;
        }
        let mut next = (**current).clone();
        next.insert(
            key,
            Arc::new(LivePageBinding {
                page,
                revision: AtomicU64::new(revision),
            }),
        );
        target.pages.store(Arc::new(next));
        self.latest_revision.fetch_max(revision, Ordering::Release);
    }

    /// Updates live scheduler occupancy for `target_id` on `(replica, scheduler, epoch)`, returns
    /// `(has_live_page, delta_steps)` lock-free on steady-state reports.
    pub(super) fn update_scheduler_state(
        &self,
        target_id: u64,
        key: (u32, u32, u64),
        reading: SchedulerReading,
    ) -> (bool, u64) {
        let Some(target) = self.target_state(target_id) else {
            return (false, 0);
        };
        let pages = target.pages.load();
        let is_live = if let Some(binding) = pages.get(&key) {
            binding
                .revision
                .fetch_max(reading.revision, Ordering::Relaxed);
            true
        } else {
            false
        };
        drop(pages);

        let state = target.scheduler_state(key);
        state.running.store(reading.running, Ordering::Relaxed);
        state.waiting.store(reading.waiting, Ordering::Relaxed);
        state
            .cache_usage_bits
            .store(reading.cache_usage.to_bits(), Ordering::Relaxed);
        let prev_steps = state.last_steps.fetch_max(reading.steps, Ordering::Relaxed);
        let delta_steps = reading.steps.saturating_sub(prev_steps);
        (is_live, delta_steps)
    }

    /// Wait-free snapshot of active scheduler occupancy across all live targets for `StatsLog`:
    /// `(running_sum, waiting_sum, average_cache_usage)`.
    pub(super) fn scheduler_occupancy_summary(&self) -> (u64, u64, f64) {
        let snapshot = self.snapshot.load();
        let mut running = 0_u64;
        let mut waiting = 0_u64;
        let mut usage_sum = 0.0_f64;
        let mut usage_count = 0_usize;

        for target in snapshot.targets.values() {
            let schedulers = target.schedulers.load();
            let pages = target.pages.load();
            for (key, state) in schedulers.iter() {
                if let Some(binding) = pages.get(key) {
                    running = running.saturating_add(
                        binding.page.load(live::NUM_RUNNING_REQS, Ordering::Relaxed),
                    );
                    waiting = waiting.saturating_add(
                        binding.page.load(live::NUM_WAITING_REQS, Ordering::Relaxed),
                    );
                } else {
                    running = running.saturating_add(state.running.load(Ordering::Relaxed));
                    waiting = waiting.saturating_add(state.waiting.load(Ordering::Relaxed));
                }
                usage_sum += f64::from_bits(state.cache_usage_bits.load(Ordering::Relaxed));
                usage_count += 1;
            }
            for (key, binding) in pages.iter() {
                if !schedulers.contains_key(key) {
                    running = running.saturating_add(
                        binding.page.load(live::NUM_RUNNING_REQS, Ordering::Relaxed),
                    );
                    waiting = waiting.saturating_add(
                        binding.page.load(live::NUM_WAITING_REQS, Ordering::Relaxed),
                    );
                }
            }
        }
        let cache_usage = if usage_count == 0 {
            0.0
        } else {
            usage_sum / usage_count as f64
        };
        (running, waiting, cache_usage)
    }

    /// Lock-free `/metrics` visit across all live target partitions and their attached
    /// [`AtomicPage`]s (zero `Mutex` acquired: reads `ArcSwap` snapshots, wait-free `AtomicPage`s,
    /// reader-lock-free SeqLock scalars, and wait-free `ArcSwapOption` histograms). Each row is
    /// passed with its exact bucket `end_ns`.
    pub(super) fn visit_prometheus_rows(
        &self,
        mut visit: impl FnMut(&str, Instrument, &Labels, u64, &Bucket, i64),
    ) {
        let registry = self.registry.load();
        let snapshot = self.snapshot.load();
        let latest_revision = self.latest_revision.load(Ordering::Acquire);
        let fine_width = self.limits.fine_width;
        let has_retired = !snapshot.retired_counters.is_empty();
        // Track retired counter keys merged directly into a matching epoch-less live series so
        // `/metrics` never emits duplicate identical label sets.
        let mut merged_retired: BTreeSet<(String, Labels)> = BTreeSet::new();

        for target in snapshot.targets.values() {
            let live = target.live.load();
            let pages = target.pages.load();

            for (name, metric) in &live.metrics {
                let policy = registry
                    .get(name.as_str())
                    .map_or(ExportPolicy::Standard, |spec| spec.export);
                if policy == ExportPolicy::HistoryOnly {
                    continue;
                }
                let active_revision_only = policy == ExportPolicy::ActiveRevisionOnly;
                let instrument = metric.instrument;
                let live_backed = !pages.is_empty()
                    && ((instrument == Instrument::Gauge && is_live_gauge(name))
                        || (instrument == Instrument::Counter
                            && live_counter_index(name).is_some()));

                for (labels, revisions) in &metric.series {
                    if live_backed
                        && scheduler_epoch_key(labels).is_some_and(|key| pages.contains_key(&key))
                    {
                        continue;
                    }
                    if active_revision_only
                        && !revisions.iter().any(|(rev, _)| *rev == latest_revision)
                    {
                        continue;
                    }
                    let mut combined: Option<(u64, Bucket)> = None;
                    for &(revision, ref series) in revisions {
                        if active_revision_only && revision != latest_revision {
                            continue;
                        }
                        let Some(total) = series.read() else {
                            continue;
                        };
                        match &mut combined {
                            None => combined = Some((revision, total)),
                            Some((best_rev, acc)) => {
                                if instrument == Instrument::Gauge {
                                    if (total.start, revision) >= (acc.start, *best_rev) {
                                        *best_rev = revision;
                                        *acc = total;
                                    }
                                } else {
                                    *best_rev = (*best_rev).max(revision);
                                    acc.start = acc.start.max(total.start);
                                    acc.value.fold(&total.value, instrument);
                                }
                            }
                        }
                    }
                    if let Some((mut revision, mut bucket)) = combined {
                        if has_retired
                            && instrument == Instrument::Counter
                            && !labels.contains_key("epoch")
                        {
                            let key = (name.clone(), labels.clone());
                            if let Some((retired_rev, retired_bucket)) =
                                snapshot.retired_counters.get(&key)
                                && merged_retired.insert(key)
                            {
                                revision = revision.max(*retired_rev);
                                bucket.start = bucket.start.max(retired_bucket.start);
                                bucket
                                    .value
                                    .fold(&retired_bucket.value, Instrument::Counter);
                            }
                        }
                        let end_ns = bucket.start.saturating_add(fine_width);
                        visit(name.as_str(), instrument, labels, revision, &bucket, end_ns);
                    }
                }
            }

            if !pages.is_empty() {
                let now = nanos(self.now());
                let end_ns = now.saturating_add(fine_width);
                for (&(replica, scheduler, epoch), binding) in pages.iter() {
                    let labels: Labels = [
                        ("replica".to_owned(), replica.to_string()),
                        ("scheduler".to_owned(), scheduler.to_string()),
                        ("epoch".to_owned(), epoch.to_string()),
                    ]
                    .into();
                    let rev = binding.revision.load(Ordering::Relaxed);
                    for &(slot, name) in &LIVE_GAUGES {
                        let value = binding.page.load(slot, Ordering::Relaxed) as f64;
                        let bucket = Bucket {
                            start: now,
                            value: Value::Number(value),
                        };
                        visit(name, Instrument::Gauge, &labels, rev, &bucket, end_ns);
                    }
                    for &(slot, name) in &LIVE_COUNTERS {
                        let count = binding.page.load(slot, Ordering::Relaxed);
                        if count > 0 {
                            let bucket = Bucket {
                                start: now,
                                value: Value::Number(count as f64),
                            };
                            visit(name, Instrument::Counter, &labels, rev, &bucket, end_ns);
                        }
                    }
                }
            }
        }

        for ((name, labels), (revision, bucket)) in &snapshot.retired_counters {
            if !merged_retired.is_empty()
                && merged_retired.contains(&(name.clone(), labels.clone()))
            {
                continue;
            }
            let end_ns = bucket.start.saturating_add(fine_width);
            visit(
                name.as_str(),
                Instrument::Counter,
                labels,
                *revision,
                bucket,
                end_ns,
            );
        }
    }

    pub(super) fn append(&self, kind: Kind, labels: Labels, fields: Fields, revision: u64) -> u64 {
        let now = self.now();
        let id = {
            let mut table = self.events.lock().unwrap_or_else(PoisonError::into_inner);
            table.append(now, kind, labels, fields, revision, &self.limits)
        };
        self.appended.send_replace(id);
        id
    }

    pub(super) fn last_event(&self) -> u64 {
        *self.appended.borrow()
    }

    pub(super) fn expire(&self, name: &str, matches: impl Fn(&Labels) -> bool) {
        let snapshot = self.snapshot.load();
        for target in snapshot.targets.values() {
            let live = target.live.load();
            if let Some(metric) = live.metrics.get(name) {
                for (labels, revisions) in &metric.series {
                    if !matches(labels) {
                        continue;
                    }
                    for (_, series) in revisions {
                        series.expire();
                    }
                }
            }
        }
        drop(snapshot);

        {
            let _retired = self
                .retired_targets
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            let current = self.snapshot.load();
            if current
                .retired_counters
                .keys()
                .any(|(metric, labels)| metric == name && matches(labels))
            {
                let mut next = (**current).clone();
                next.retired_counters
                    .retain(|(metric, labels), _| !(metric == name && matches(labels)));
                self.snapshot.store(Arc::new(next));
            }
        }

        let mut table = self.stats.lock().unwrap_or_else(PoisonError::into_inner);
        self.drain_history_all(&mut table);
        table.expire(name, matches);
    }

    /// Filters `names` to metrics registered as [`Instrument::Gauge`] and expires their live
    /// atomic series via wait-free [`ArcSwap`] snapshots (zero `stats` lock).
    fn expire_live_gauges(&self, names: &[String]) -> Vec<String> {
        if names.is_empty() {
            return Vec::new();
        }
        let registry = self.registry.load();
        let gauges: Vec<String> = names
            .iter()
            .filter(|name| {
                registry
                    .get(name.as_str())
                    .is_some_and(|spec| spec.instrument == Instrument::Gauge)
            })
            .cloned()
            .collect();
        if gauges.is_empty() {
            return Vec::new();
        }
        drop(registry);

        let snapshot = self.snapshot.load();
        for target in snapshot.targets.values() {
            let live = target.live.load();
            for name in &gauges {
                if let Some(metric) = live.metrics.get(name.as_str()) {
                    for revisions in metric.series.values() {
                        for (_, series) in revisions {
                            series.expire();
                        }
                    }
                }
            }
        }
        gauges
    }

    /// Non-blocking gauge expiration for callers holding an outer mutex (such as `Updater::state`):
    /// expires live atomic series and enqueues [`HistoryOp::ExpireGauges`] onto the FIFO history
    /// channel without ever locking `self.stats`.
    ///
    /// Returns `None` on the normal non-blocking fast path (strictly linearizable before any
    /// subsequent notification or write). Only if the bounded history channel is full does it
    /// return `Some((gauges, cutoff_ns))` so the caller can complete historical staleness marking
    /// via [`Self::mark_stale_gauges_history`] after dropping its outer lock, bounded by
    /// `cutoff_ns` so writes arriving after the transition are never erased.
    pub(super) fn expire_gauges_nonblocking(&self, names: &[String]) -> Option<(Vec<String>, i64)> {
        let gauges = self.expire_live_gauges(names);
        if gauges.is_empty() {
            return None;
        }
        self.enqueued_ops.fetch_add(1, Ordering::Release);
        match self
            .history_tx
            .try_send(HistoryOp::ExpireGauges { names: gauges })
        {
            Ok(()) => None,
            Err(TrySendError::Full(HistoryOp::ExpireGauges { names })) => {
                // Cancel our enqueued_ops slot without waiting on `self.stats`; caller drains
                // history outside its outer lock with a timestamp cutoff.
                self.drained_ops.fetch_add(1, Ordering::Release);
                Some((names, nanos(self.now())))
            }
            Err(TrySendError::Full(_)) | Err(TrySendError::Disconnected(_)) => {
                self.drained_ops.fetch_add(1, Ordering::Release);
                None
            }
        }
    }

    /// Completes deferred historical gauge expiration from [`Self::expire_gauges_nonblocking`]
    /// overflow using `before` so any post-transition sample is preserved.
    pub(super) fn mark_stale_gauges_history(&self, names: &[String], before: i64) {
        if names.is_empty() {
            return;
        }
        let mut table = self.stats.lock().unwrap_or_else(PoisonError::into_inner);
        self.drain_history_all(&mut table);
        for name in names {
            table.mark_stale(name, before, |_| true);
        }
    }

    pub(super) fn mark_stale(&self, name: &str, before: i64, matches: impl Fn(&Labels) -> bool) {
        let snapshot = self.snapshot.load();
        for target in snapshot.targets.values() {
            let live = target.live.load();
            if let Some(metric) = live.metrics.get(name) {
                for (labels, revisions) in &metric.series {
                    if !matches(labels) {
                        continue;
                    }
                    for (_, series) in revisions {
                        series.mark_stale(before);
                    }
                }
            }
        }
        drop(snapshot);

        let mut table = self.stats.lock().unwrap_or_else(PoisonError::into_inner);
        self.drain_history_all(&mut table);
        table.mark_stale(name, before, matches);
    }

    pub(super) fn forget(&self, revision: u64) {
        let (remaining, new_latest) = {
            let mut table = self.stats.lock().unwrap_or_else(PoisonError::into_inner);
            self.drain_history_all(&mut table);
            table.forget(revision);
            (table.revision_totals(revision), table.latest_revision())
        };

        let snapshot = self.snapshot.load();
        for target in snapshot.targets.values() {
            let _guard = target
                .live_insert_lock
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            let current = target.live.load();
            let mut next = (**current).clone();
            next.metrics.retain(|name, metric_arc| {
                let instrument = metric_arc.instrument;
                let metric = Arc::make_mut(metric_arc);
                metric.series.retain(|labels, revisions| {
                    if let Some(pos) = revisions.iter().position(|(rev, _)| *rev == revision) {
                        match remaining.get(&(name.clone(), labels.clone())) {
                            Some(bucket) => {
                                revisions[pos].1 = Arc::new(AtomicSeries::from_bucket(
                                    instrument,
                                    bucket.as_ref(),
                                ));
                            }
                            None => {
                                revisions.swap_remove(pos);
                            }
                        }
                    }
                    !revisions.is_empty()
                });
                !metric.series.is_empty()
            });
            target.live.store(Arc::new(next));
        }
        self.latest_revision.store(new_latest, Ordering::Release);
    }

    pub(super) fn read_spans(&self, reader: Option<spans::Reader>) {
        *self.spans.lock().unwrap_or_else(PoisonError::into_inner) = reader;
    }

    pub(super) async fn spans(&self) -> Vec<Event> {
        let reader = self
            .spans
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone();
        match reader {
            Some(reader) => reader().await,
            None => Vec::new(),
        }
    }

    /// Reads the `stats` table as of time `now`, with every write up to now applied and every
    /// series aged to it. `read` runs under the table's lock: several readings taken in one
    /// call are of one state of the table.
    pub(super) fn read_stats<T>(&self, now: i64, read: impl FnOnce(&stats::Table) -> T) -> T {
        let mut table = self.stats.lock().unwrap_or_else(PoisonError::into_inner);
        self.drain_history_all(&mut table);
        table.prune(now);
        read(&table)
    }

    pub(super) fn stats_series(&self, names: Option<&[String]>) -> Vec<(String, Labels, u64)> {
        let mut table = self.stats.lock().unwrap_or_else(PoisonError::into_inner);
        self.drain_history_all(&mut table);
        table.series(names)
    }

    pub(super) fn read_series(
        &self,
        series: (&str, &Labels, u64),
        visit: impl FnMut(Instrument, &Bucket, i64),
    ) {
        let now = nanos(self.now());
        let mut table = self.stats.lock().unwrap_or_else(PoisonError::into_inner);
        self.drain_history_all(&mut table);
        table.read_series(series, now, visit);
    }

    /// Returns `(current_generation, dirty_metrics)` for fine buckets within `span` written
    /// strictly after `since_generation` ([`stats::Table::dirty_recent`]). Lock-free early exit
    /// only when every enqueued history op has been drained and the table generation has not
    /// advanced past `since_generation`.
    pub(super) fn dirty_series_since(
        &self,
        span: Duration,
        since_generation: u64,
    ) -> (u64, Vec<proto::request::wire::SeriesMetric>) {
        if since_generation > 0 {
            // Load `drained_ops` before `drained_gen` (paired with Release store of `drained_gen`
            // before `drained_ops` in `drain_history_all`), then `enqueued_ops` last so any op
            // enqueued before this call forces a lock + drain even after multi-entry batches.
            let drained = self.drained_ops.load(Ordering::Acquire);
            let current_gen = self.drained_gen.load(Ordering::Acquire);
            let enqueued = self.enqueued_ops.load(Ordering::Acquire);
            if enqueued == drained && current_gen <= since_generation {
                return (since_generation, Vec::new());
            }
        }
        let now = nanos(self.now());
        let span_ns = i64::try_from(span.as_nanos()).unwrap_or(i64::MAX);
        let mut table = self.stats.lock().unwrap_or_else(PoisonError::into_inner);
        self.drain_history_all(&mut table);
        let current_gen = table.generation();
        if current_gen <= since_generation {
            return (current_gen, Vec::new());
        }
        let metrics = table.dirty_recent(now, span_ns, since_generation);
        (current_gen, metrics)
    }

    pub(super) fn read_events<T>(&self, read: impl FnOnce(&events::Table) -> T) -> T {
        let now = self.now();
        let mut table = self.events.lock().unwrap_or_else(PoisonError::into_inner);
        table.prune(now, &self.limits);
        read(&table)
    }
}

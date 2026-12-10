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

use std::collections::{BTreeMap, HashMap};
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

/// Sentinel bit pattern in `AtomicU64` representing an absent / stale scalar series (`Store::check`
/// rejects all non-finite values, so `NaN` can never collide with a valid reading).
const STALE_BITS: u64 = f64::NAN.to_bits();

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
struct MetricSpec {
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

enum SeriesStorage {
    Counter {
        value_bits: AtomicU64,
        last_ns: AtomicI64,
        stale_before: AtomicI64,
    },
    Gauge {
        value_bits: AtomicU64,
        last_ns: AtomicI64,
        stale_before: AtomicI64,
    },
    Histogram {
        current: ArcSwapOption<LiveHistogram>,
        write_lock: Mutex<()>,
    },
}

/// Lock-free live summary of one `(name, labels, revision)` series read wait-free by `/metrics`.
struct AtomicSeries {
    storage: SeriesStorage,
}

impl AtomicSeries {
    fn new(instrument: Instrument) -> Self {
        let storage = match instrument {
            Instrument::Counter => SeriesStorage::Counter {
                value_bits: AtomicU64::new(STALE_BITS),
                last_ns: AtomicI64::new(i64::MIN),
                stale_before: AtomicI64::new(i64::MIN),
            },
            Instrument::Gauge => SeriesStorage::Gauge {
                value_bits: AtomicU64::new(STALE_BITS),
                last_ns: AtomicI64::new(i64::MIN),
                stale_before: AtomicI64::new(i64::MIN),
            },
            Instrument::Histogram => SeriesStorage::Histogram {
                current: ArcSwapOption::empty(),
                write_lock: Mutex::new(()),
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
            (
                SeriesStorage::Counter {
                    value_bits,
                    last_ns,
                    ..
                },
                Value::Number(delta),
            ) => {
                let delta = *delta;
                loop {
                    let cur = value_bits.load(Ordering::Acquire);
                    let next = if cur == STALE_BITS {
                        delta
                    } else {
                        f64::from_bits(cur) + delta
                    };
                    if value_bits
                        .compare_exchange_weak(
                            cur,
                            next.to_bits(),
                            Ordering::AcqRel,
                            Ordering::Acquire,
                        )
                        .is_ok()
                    {
                        if cur == STALE_BITS {
                            last_ns.store(now, Ordering::Release);
                        } else {
                            last_ns.fetch_max(now, Ordering::Release);
                        }
                        break;
                    }
                }
            }
            (
                SeriesStorage::Gauge {
                    value_bits,
                    last_ns,
                    stale_before,
                },
                Value::Number(reading),
            ) => {
                let bits = reading.to_bits();
                loop {
                    let prev_ns = last_ns.load(Ordering::Acquire);
                    let stale = stale_before.load(Ordering::Acquire);
                    let is_stale = prev_ns == i64::MIN || prev_ns < stale;
                    if !is_stale && now < prev_ns {
                        return;
                    }
                    value_bits.store(bits, Ordering::Release);
                    if prev_ns == now {
                        break;
                    }
                    if last_ns
                        .compare_exchange_weak(prev_ns, now, Ordering::AcqRel, Ordering::Acquire)
                        .is_ok()
                    {
                        if last_ns.load(Ordering::Acquire) == now {
                            value_bits.store(bits, Ordering::Release);
                        }
                        break;
                    }
                }
            }
            (
                SeriesStorage::Histogram {
                    current,
                    write_lock,
                },
                Value::Histogram(incoming),
            ) => {
                let _guard = write_lock.lock().unwrap_or_else(PoisonError::into_inner);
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
            SeriesStorage::Counter {
                value_bits,
                last_ns,
                ..
            } => {
                value_bits.store(STALE_BITS, Ordering::Release);
                last_ns.store(i64::MIN, Ordering::Release);
            }
            SeriesStorage::Gauge { last_ns, .. } => {
                last_ns.store(i64::MIN, Ordering::Release);
            }
            SeriesStorage::Histogram {
                current,
                write_lock,
            } => {
                let _guard = write_lock.lock().unwrap_or_else(PoisonError::into_inner);
                current.store(None);
            }
        }
    }

    fn mark_stale(&self, before: i64) {
        match &self.storage {
            SeriesStorage::Counter {
                value_bits,
                last_ns,
                stale_before,
            } => {
                if last_ns.load(Ordering::Acquire) < before {
                    stale_before.fetch_max(before, Ordering::AcqRel);
                    loop {
                        let cur = value_bits.load(Ordering::Acquire);
                        if cur == STALE_BITS || last_ns.load(Ordering::Acquire) >= before {
                            break;
                        }
                        if value_bits
                            .compare_exchange_weak(
                                cur,
                                STALE_BITS,
                                Ordering::AcqRel,
                                Ordering::Acquire,
                            )
                            .is_ok()
                        {
                            break;
                        }
                    }
                }
            }
            SeriesStorage::Gauge {
                last_ns,
                stale_before,
                ..
            } => {
                if last_ns.load(Ordering::Acquire) < before {
                    stale_before.fetch_max(before, Ordering::Release);
                }
            }
            SeriesStorage::Histogram {
                current,
                write_lock,
            } => {
                let _guard = write_lock.lock().unwrap_or_else(PoisonError::into_inner);
                if current
                    .load()
                    .as_deref()
                    .is_some_and(|existing| existing.start < before)
                {
                    current.store(None);
                }
            }
        }
    }

    /// Wait-free snapshot of this series' current value (`None` when stale or unwritten).
    fn read(&self) -> Option<Bucket> {
        match &self.storage {
            SeriesStorage::Counter {
                value_bits,
                last_ns,
                stale_before,
            } => {
                let bits = value_bits.load(Ordering::Acquire);
                let ns = last_ns.load(Ordering::Acquire);
                if bits == STALE_BITS || ns == i64::MIN || ns < stale_before.load(Ordering::Acquire)
                {
                    return None;
                }
                Some(Bucket {
                    start: ns,
                    value: Value::Number(f64::from_bits(bits)),
                    generation: 0,
                })
            }
            SeriesStorage::Gauge {
                value_bits,
                last_ns,
                stale_before,
            } => {
                let ns = last_ns.load(Ordering::Acquire);
                if ns == i64::MIN || ns < stale_before.load(Ordering::Acquire) {
                    return None;
                }
                let bits = value_bits.load(Ordering::Acquire);
                if bits == STALE_BITS {
                    return None;
                }
                Some(Bucket {
                    start: ns,
                    value: Value::Number(f64::from_bits(bits)),
                    generation: 0,
                })
            }
            SeriesStorage::Histogram { current, .. } => {
                let snap = current.load_full()?;
                Some(Bucket {
                    start: snap.start,
                    value: Value::Histogram(snap.histogram.clone()),
                    generation: 0,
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
}

/// Shared state of one observation store, independent of the read views and cursors that project
/// it.
pub(super) struct Core {
    clock: Arc<dyn Clock>,
    limits: stats::Limits,
    /// Declared metric instruments and export policies, read wait-free on every write and scrape.
    registry: ArcSwap<HashMap<String, MetricSpec>>,
    registry_lock: Mutex<()>,
    /// Live telemetry partitions keyed by `target_id` (`0` = deployment root, `1..` = engine
    /// targets), read wait-free on writes, `/metrics` scrapes, and `StatsLog` lines.
    targets: ArcSwap<BTreeMap<u64, Arc<TargetState>>>,
    targets_lock: Mutex<()>,
    /// Highest configuration revision written (for `ExportPolicy::ActiveRevisionOnly`).
    latest_revision: AtomicU64,
    /// Monotonic write sequence bumped on every stats write so idle series ticks avoid locking.
    write_seq: AtomicU64,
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
        let (history_tx, history_rx) = crossbeam_channel::bounded(limits.history_capacity);

        let mut initial_targets = BTreeMap::new();
        initial_targets.insert(ROOT_TARGET, Arc::new(TargetState::default()));

        Ok(Self {
            clock,
            limits,
            registry: ArcSwap::from_pointee(HashMap::new()),
            registry_lock: Mutex::new(()),
            targets: ArcSwap::from_pointee(initial_targets),
            targets_lock: Mutex::new(()),
            latest_revision: AtomicU64::new(0),
            write_seq: AtomicU64::new(0),
            history_tx,
            history_rx,
            stats: Mutex::new(stats::Table::new(limits)),
            events: Mutex::new(events),
            appended,
            spans: Mutex::new(None),
        })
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
        next.insert(name.to_owned(), MetricSpec { instrument, export });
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
            MetricSpec {
                instrument,
                export: ExportPolicy::Standard,
            },
        );
        self.registry.store(Arc::new(next));
        Ok(ExportPolicy::Standard)
    }

    fn target_state(&self, target_id: u64) -> Arc<TargetState> {
        let current = self.targets.load();
        if let Some(state) = current.get(&target_id) {
            return Arc::clone(state);
        }
        drop(current);

        let _guard = self
            .targets_lock
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        let current = self.targets.load();
        if let Some(state) = current.get(&target_id) {
            return Arc::clone(state);
        }
        let mut next = (**current).clone();
        let state = Arc::new(TargetState::default());
        next.insert(target_id, Arc::clone(&state));
        self.targets.store(Arc::new(next));
        state
    }

    /// Atomically removes an engine target partition in O(1). All live series, attached
    /// `AtomicPage`s, and scheduler occupancy of `target_id` leave `/metrics` and `StatsLog`
    /// immediately while historical buckets in `stats::Table` stay intact.
    pub(super) fn retire_target(&self, target_id: u64) {
        if target_id == ROOT_TARGET {
            return;
        }
        let _guard = self
            .targets_lock
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        let current = self.targets.load();
        if !current.contains_key(&target_id) {
            return;
        }
        let mut next = (**current).clone();
        next.remove(&target_id);
        self.targets.store(Arc::new(next));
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
        }
    }

    fn drain_history_all(&self, table: &mut stats::Table) {
        while let Ok(op) = self.history_rx.try_recv() {
            Self::apply_history_op(table, op);
        }
    }

    fn enqueue_history(&self, op: HistoryOp) {
        self.write_seq.fetch_add(1, Ordering::Release);
        match self.history_tx.try_send(op) {
            Ok(()) => {}
            Err(TrySendError::Full(overflow)) => {
                let mut table = self.stats.lock().unwrap_or_else(PoisonError::into_inner);
                self.drain_history_all(&mut table);
                Self::apply_history_op(&mut table, overflow);
            }
            Err(TrySendError::Disconnected(_)) => {}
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

        if export != ExportPolicy::HistoryOnly {
            let target = self.target_state(target_id);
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

    /// Records a batch of counter updates lock-free using a single wall-clock read and a single
    /// historical channel send.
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

        if export != ExportPolicy::HistoryOnly {
            let target = self.target_state(target_id);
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

    /// Records a heterogeneous batch of observations lock-free on `target_id`.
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
        if has_live {
            let target = self.target_state(target_id);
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
        let target = self.target_state(target_id);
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
        let target = self.target_state(target_id);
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
        let targets = self.targets.load();
        let mut running = 0_u64;
        let mut waiting = 0_u64;
        let mut usage_sum = 0.0_f64;
        let mut usage_count = 0_usize;

        for target in targets.values() {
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

    /// Wait-free `/metrics` visit across all live target partitions and their attached
    /// [`AtomicPage`]s. Each row is passed with its exact bucket `end_ns`.
    pub(super) fn visit_prometheus_rows(
        &self,
        mut visit: impl FnMut(&str, Instrument, &Labels, u64, &Bucket, i64),
    ) {
        let registry = self.registry.load();
        let targets = self.targets.load();
        let latest_revision = self.latest_revision.load(Ordering::Acquire);
        let fine_width = self.limits.fine_width;

        for target in targets.values() {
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
                    if let Some((revision, bucket)) = combined {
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
                            generation: 0,
                        };
                        visit(name, Instrument::Gauge, &labels, rev, &bucket, end_ns);
                    }
                    for &(slot, name) in &LIVE_COUNTERS {
                        let count = binding.page.load(slot, Ordering::Relaxed);
                        if count > 0 {
                            let bucket = Bucket {
                                start: now,
                                value: Value::Number(count as f64),
                                generation: 0,
                            };
                            visit(name, Instrument::Counter, &labels, rev, &bucket, end_ns);
                        }
                    }
                }
            }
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
        let targets = self.targets.load();
        for target in targets.values() {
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
        drop(targets);

        let mut table = self.stats.lock().unwrap_or_else(PoisonError::into_inner);
        self.drain_history_all(&mut table);
        table.expire(name, matches);
    }

    pub(super) fn mark_stale(&self, name: &str, before: i64, matches: impl Fn(&Labels) -> bool) {
        let targets = self.targets.load();
        for target in targets.values() {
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
        drop(targets);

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

        let targets = self.targets.load();
        for target in targets.values() {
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

    #[cfg(test)]
    pub(super) fn read_stats<T>(&self, now: i64, read: impl FnOnce(&stats::Table) -> T) -> T {
        let mut table = self.stats.lock().unwrap_or_else(PoisonError::into_inner);
        self.drain_history_all(&mut table);
        table.prune(now);
        read(&table)
    }

    pub(super) fn read_stats_named<T>(
        &self,
        names: Option<&[String]>,
        now: i64,
        read: impl FnOnce(&stats::Table) -> T,
    ) -> T {
        let mut table = self.stats.lock().unwrap_or_else(PoisonError::into_inner);
        self.drain_history_all(&mut table);
        table.prune_names(names, now);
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
    /// strictly after `since_generation`. Lock-free early exit when no stats writes occurred.
    pub(super) fn dirty_series_since(
        &self,
        span: Duration,
        since_generation: u64,
    ) -> (u64, Vec<proto::request::wire::SeriesMetric>) {
        if since_generation > 0 && self.write_seq.load(Ordering::Acquire) <= since_generation {
            return (since_generation, Vec::new());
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

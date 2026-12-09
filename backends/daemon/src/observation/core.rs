//! Shared storage core of the observation store, held behind `Arc` by [`super::Store`], its
//! cursors ([`super::cursor`]), and the lazy read views ([`super::view`]).
//!
//! Hot-path scalar metric writes (`Counter` / `Gauge`) and `/metrics` scrapes are lock-free:
//! - Live series state sits behind [`ArcSwap<LiveTable>`] with per-series atomic cells
//!   (`AtomicU64` storing `f64::to_bits`, `AtomicI64` timestamps, wait-free `ArcSwapOption` for
//!   histograms), so steady-state writes and `/metrics` scrapes never acquire the historical
//!   `stats::Table` mutex.
//! - Local engine schedulers attach size-sealed [`service::AtomicPage`] shared-memory counters
//!   into [`ArcSwap<LivePages>`]; `/metrics` folds live atomic values directly without waiting
//!   for periodic `Output::Stats` flushes and without double-counting when those reports fold
//!   into historical time buckets.
//! - Historical fine/coarse bucketing is offloaded through a lock-free MPSC `crossbeam_channel`
//!   and drained on demand by SQL / window queries (plus non-blocking `try_lock` bounded drains
//!   under sustained write-only traffic to bound memory without ever blocking hot writers).

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fmt;
use std::sync::atomic::{AtomicI64, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::SystemTime;

use arc_swap::{ArcSwap, ArcSwapOption};
use crossbeam_channel::{Receiver, Sender};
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

/// Gauge metrics backed by a local scheduler's [`AtomicPage`]: `(gauge_idx_0_to_2, page_slot, name)`.
const LIVE_GAUGES: [(usize, usize, &str); 5] = [
    (0, live::NUM_RUNNING_REQS, "num_requests_running"),
    (0, live::NUM_RUNNING_REQS, "hlse_scheduler_running_requests"),
    (1, live::NUM_WAITING_REQS, "num_requests_waiting"),
    (1, live::NUM_WAITING_REQS, "hlse_scheduler_waiting_requests"),
    (
        2,
        live::BATCHES_IN_FLIGHT,
        "hlse_scheduler_batches_in_flight",
    ),
];

/// High-cardinality per-expert counter omitted from `/metrics` (`stats` SQL table only), so its
/// thousands of `(layer, expert)` label sets never inflate `LiveTable`.
const EXPERT_TOKENS_METRIC: &str = "hlse_expert_tokens_total";

/// Backlog threshold at which a hot writer attempts a non-blocking `try_lock` drain of the
/// historical folding channel so write-only deployments never accumulate unbounded queued ops.
const HISTORY_TRY_DRAIN_THRESHOLD: usize = 4096;

/// Maximum ops drained during one non-blocking hot-writer `try_lock` pass.
const HISTORY_TRY_DRAIN_BUDGET: usize = 512;

/// Returns the index in [`LIVE_COUNTERS`] if `name` is one of the live-page counter metrics.
pub(super) fn live_counter_index(name: &str) -> Option<usize> {
    LIVE_COUNTERS.iter().position(|&(_, metric)| metric == name)
}

fn live_gauge_index(name: &str) -> Option<usize> {
    LIVE_GAUGES
        .iter()
        .find(|&&(_, _, metric)| metric == name)
        .map(|&(idx, _, _)| idx)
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

/// Parses exact `{replica, scheduler}` labels into `(replica, scheduler)` for live-page overlays.
fn scheduler_key(labels: &Labels) -> Option<(u32, u32)> {
    if labels.len() != 2 {
        return None;
    }
    let replica = labels.get("replica")?.parse::<u32>().ok()?;
    let scheduler = labels.get("scheduler")?.parse::<u32>().ok()?;
    Some((replica, scheduler))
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
    fn get_series(
        &self,
        name: &str,
        labels: &Labels,
        revision: u64,
        instrument: Instrument,
    ) -> Result<Option<Arc<AtomicSeries>>, Error> {
        let Some(metric) = self.metrics.get(name) else {
            return Ok(None);
        };
        if metric.instrument != instrument {
            return Err(Error::Instrument {
                name: name.to_owned(),
                existing: metric.instrument,
                requested: instrument,
            });
        }
        let Some(revisions) = metric.series.get(labels) else {
            return Ok(None);
        };
        Ok(revisions
            .iter()
            .find(|(rev, _)| *rev == revision)
            .map(|(_, series)| Arc::clone(series)))
    }

    fn check_metric_instrument(&self, name: &str, instrument: Instrument) -> Result<bool, Error> {
        match self.metrics.get(name) {
            Some(metric) if metric.instrument != instrument => Err(Error::Instrument {
                name: name.to_owned(),
                existing: metric.instrument,
                requested: instrument,
            }),
            Some(_) => Ok(true),
            None => Ok(false),
        }
    }

    fn insert_series(
        &mut self,
        name: &str,
        labels: &Labels,
        revision: u64,
        instrument: Instrument,
    ) -> Result<Arc<AtomicSeries>, Error> {
        if let Some(metric) = self.metrics.get(name)
            && metric.instrument != instrument
        {
            return Err(Error::Instrument {
                name: name.to_owned(),
                existing: metric.instrument,
                requested: instrument,
            });
        }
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
            return Ok(Arc::clone(existing));
        }
        let series = Arc::new(AtomicSeries::new(instrument));
        revisions.push((revision, Arc::clone(&series)));
        Ok(series)
    }

    fn ensure_metric(&mut self, name: &str, instrument: Instrument) -> Result<(), Error> {
        if let Some(metric) = self.metrics.get(name) {
            if metric.instrument != instrument {
                return Err(Error::Instrument {
                    name: name.to_owned(),
                    existing: metric.instrument,
                    requested: instrument,
                });
            }
            return Ok(());
        }
        self.metrics.insert(
            name.to_owned(),
            Arc::new(LiveMetric {
                instrument,
                series: HashMap::new(),
            }),
        );
        Ok(())
    }
}

/// One active local engine target's shared-memory [`AtomicPage`] bound to `(replica, scheduler)`.
struct LiveTarget {
    page: Arc<AtomicPage>,
    /// Counter values already folded into `LiveTable` by this target *before* its `AtomicPage`
    /// attached (zero on normal startup where `State(info)` precedes `Output::Stats`).
    offset: [u64; LIVE_COUNTER_COUNT],
    /// Highest configuration revision observed on this target.
    revision: AtomicU64,
}

/// Active remote-peer gauge contributions on a `(replica, scheduler)` that also hosts a local
/// `AtomicPage` (only populated during cross-host switchovers).
#[derive(Default)]
struct RemoteGaugeCarry {
    running: AtomicU64,
    waiting: AtomicU64,
    in_flight: AtomicU64,
}

/// Registry of active local [`AtomicPage`]s and retired switchover counter carries, published via
/// [`ArcSwap`] so `/metrics` scrapes linearize wait-free across `Output::Stats` folds and epoch
/// handovers with zero double-counting.
#[derive(Clone, Default)]
struct LivePages {
    by_scheduler: BTreeMap<(u32, u32), BTreeMap<u64, Arc<LiveTarget>>>,
    /// Accumulated final counter values of targets retired while another target survived on the
    /// same `(replica, scheduler)`. Cleared once the last target on `(replica, scheduler)` retires.
    retired_counters: BTreeMap<(u32, u32), ([u64; LIVE_COUNTER_COUNT], u64)>,
    /// Remote-peer gauge carry per `(replica, scheduler)` for mixed local+remote overlap.
    remote_gauges: BTreeMap<(u32, u32), Arc<RemoteGaugeCarry>>,
}

impl LivePages {
    fn is_empty(&self) -> bool {
        self.by_scheduler.is_empty() && self.retired_counters.is_empty()
    }
}

/// Precomputed overlay for one `(replica, scheduler)` during a single wait-free `/metrics` pass.
struct SchedulerOverlay {
    /// Live summed `[running, waiting, batches_in_flight]` + max revision when at least one local
    /// `AtomicPage` is active on this scheduler.
    active_gauges: Option<([u64; 3], u64)>,
    /// Live + retired-carry values for the 6 monotonic counters + max revision.
    counters: ([u64; LIVE_COUNTER_COUNT], u64),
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

/// Shared state of one observation store, independent of the DataFusion tables and read views
/// that project it.
pub(super) struct Core {
    clock: Arc<dyn Clock>,
    limits: stats::Limits,
    /// Wait-free live series map for scalar hot-path writes and `/metrics` scrapes.
    live: ArcSwap<LiveTable>,
    /// Cold-path lock taken only when inserting a brand-new `(name, labels, revision)` series or
    /// reconciling `LiveTable` after `forget(revision)`.
    live_insert_lock: Mutex<()>,
    /// Highest configuration revision written (for `kernel_seconds` active-revision filtering).
    latest_revision: AtomicU64,
    /// Active local scheduler [`AtomicPage`] overlays read wait-free on `/metrics`.
    live_pages: ArcSwap<LivePages>,
    /// Cold-path lock taken only when attaching/detaching an engine's [`AtomicPage`].
    live_pages_lock: Mutex<()>,
    /// Lock-free channel offloading historical fine/coarse bucketing to `stats`.
    history_tx: Sender<HistoryOp>,
    history_rx: Receiver<HistoryOp>,
    pending_history: AtomicUsize,
    /// Historical time-bucketed table drained on demand by SQL / window queries.
    stats: Mutex<stats::Table>,
    events: Mutex<events::Table>,
    /// The id of the last appended event, which subscriptions wait on.
    appended: watch::Sender<u64>,
    /// What reads the deployment's spans for a query of `span` events ([`spans`]).
    spans: Mutex<Option<Arc<dyn spans::Source>>>,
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
        // Each store, which is each image of the daemon's, numbers its events from its start
        // time in nanoseconds since the Unix epoch: above every id an earlier image issued (an
        // image appends far fewer than one event a nanosecond), so an id a reader names from an
        // earlier image reads from the oldest event this store keeps, never from the middle of
        // its events. This holds while the host's clock does not step back across the images.
        let first = u64::try_from(nanos(clock.now())).unwrap_or(0) + 1;
        let events = events::Table::starting(first);
        let appended = watch::Sender::new(events.last());
        let (history_tx, history_rx) = crossbeam_channel::unbounded();

        Ok(Self {
            clock,
            limits,
            live: ArcSwap::from_pointee(LiveTable::default()),
            live_insert_lock: Mutex::new(()),
            latest_revision: AtomicU64::new(0),
            live_pages: ArcSwap::from_pointee(LivePages::default()),
            live_pages_lock: Mutex::new(()),
            history_tx,
            history_rx,
            pending_history: AtomicUsize::new(0),
            stats: Mutex::new(stats::Table::new(limits)),
            events: Mutex::new(events),
            appended,
            spans: Mutex::new(None),
        })
    }

    /// The id of the last appended event, which changes with each append.
    pub(super) fn appended(&self) -> watch::Receiver<u64> {
        self.appended.subscribe()
    }

    pub(super) fn now(&self) -> SystemTime {
        self.clock.now()
    }

    /// The fine tier's bucket width, in nanoseconds.
    pub(super) fn fine_width(&self) -> i64 {
        self.limits.fine_width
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
        let mut drained = 0_usize;
        while let Ok(op) = self.history_rx.try_recv() {
            Self::apply_history_op(table, op);
            drained += 1;
        }
        if drained > 0 {
            let _ = self
                .pending_history
                .try_update(Ordering::Relaxed, Ordering::Relaxed, |cur| {
                    Some(cur.saturating_sub(drained))
                });
        }
    }

    fn enqueue_history(&self, op: HistoryOp) {
        let _ = self.history_tx.send(op);
        let pending = self.pending_history.fetch_add(1, Ordering::Relaxed) + 1;
        if pending >= HISTORY_TRY_DRAIN_THRESHOLD
            && let Ok(mut table) = self.stats.try_lock()
        {
            let mut drained = 0_usize;
            while drained < HISTORY_TRY_DRAIN_BUDGET {
                match self.history_rx.try_recv() {
                    Ok(queued) => {
                        Self::apply_history_op(&mut table, queued);
                        drained += 1;
                    }
                    Err(_) => break,
                }
            }
            if drained > 0 {
                let _ =
                    self.pending_history
                        .try_update(Ordering::Relaxed, Ordering::Relaxed, |cur| {
                            Some(cur.saturating_sub(drained))
                        });
            }
        }
    }

    /// Resolves `(name, labels, revision)` in `LiveTable` wait-free on the hot path, falling back
    /// to a copy-on-write insert under `live_insert_lock` only on first sight of a series.
    fn get_or_insert_series(
        &self,
        name: &str,
        labels: &Labels,
        revision: u64,
        instrument: Instrument,
    ) -> Result<Arc<AtomicSeries>, Error> {
        let table = self.live.load();
        if let Some(series) = table.get_series(name, labels, revision, instrument)? {
            return Ok(series);
        }
        drop(table);

        let _guard = self
            .live_insert_lock
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        let current = self.live.load();
        if let Some(series) = current.get_series(name, labels, revision, instrument)? {
            return Ok(series);
        }
        let mut next = (**current).clone();
        let series = next.insert_series(name, labels, revision, instrument)?;
        self.live.store(Arc::new(next));
        Ok(series)
    }

    fn ensure_metric_instrument(&self, name: &str, instrument: Instrument) -> Result<(), Error> {
        let table = self.live.load();
        if table.check_metric_instrument(name, instrument)? {
            return Ok(());
        }
        drop(table);

        let _guard = self
            .live_insert_lock
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        let current = self.live.load();
        if current.check_metric_instrument(name, instrument)? {
            return Ok(());
        }
        let mut next = (**current).clone();
        next.ensure_metric(name, instrument)?;
        self.live.store(Arc::new(next));
        Ok(())
    }

    pub(super) fn record(
        &self,
        name: &str,
        labels: &Labels,
        revision: u64,
        instrument: Instrument,
        value: Value,
    ) -> Result<(), Error> {
        validate_name(name)?;
        let now = nanos(self.now());

        if name == EXPERT_TOKENS_METRIC {
            self.ensure_metric_instrument(name, instrument)?;
        } else {
            let series = self.get_or_insert_series(name, labels, revision, instrument)?;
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

    /// Records a counter delta into historical time buckets only (without modifying `AtomicSeries`),
    /// used when a local engine's [`AtomicPage`] is already the live `/metrics` source of truth so
    /// periodic `Output::Stats` folds never race or double-count.
    pub(super) fn record_history_counter(
        &self,
        name: &str,
        labels: &Labels,
        revision: u64,
        delta: f64,
    ) -> Result<(), Error> {
        validate_name(name)?;
        self.ensure_metric_instrument(name, Instrument::Counter)?;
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
    pub(super) fn record_counters_batch(
        &self,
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
        let now = nanos(self.now());
        if name == EXPERT_TOKENS_METRIC {
            self.ensure_metric_instrument(name, Instrument::Counter)?;
        } else {
            // Fast path: check whether all entries already exist in `LiveTable`.
            let table = self.live.load();
            let mut missing = false;
            for (labels, _) in entries {
                if table
                    .get_series(name, labels, revision, Instrument::Counter)?
                    .is_none()
                {
                    missing = true;
                    break;
                }
            }
            if !missing {
                for (labels, value) in entries {
                    if let Some(series) =
                        table.get_series(name, labels, revision, Instrument::Counter)?
                    {
                        series.record(&Value::Number(*value), now);
                    }
                }
            } else {
                drop(table);
                let resolved = {
                    let _guard = self
                        .live_insert_lock
                        .lock()
                        .unwrap_or_else(PoisonError::into_inner);
                    let current = self.live.load();
                    let mut next = (**current).clone();
                    let mut out = Vec::with_capacity(entries.len());
                    for (labels, _) in entries {
                        out.push(next.insert_series(
                            name,
                            labels,
                            revision,
                            Instrument::Counter,
                        )?);
                    }
                    self.live.store(Arc::new(next));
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

    /// Records a heterogeneous batch of probe samples lock-free on the hot path using a single
    /// wall-clock read and a single historical channel send.
    pub(super) fn record_batch<'a>(
        &self,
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
        for (name, _, _, _) in &collected {
            validate_name(name)?;
        }
        let now = nanos(self.now());

        let table = self.live.load();
        let mut missing = false;
        for (name, labels, instrument, _) in &collected {
            if name == EXPERT_TOKENS_METRIC {
                if !table.check_metric_instrument(name, *instrument)? {
                    missing = true;
                    break;
                }
            } else if table
                .get_series(name, labels, revision, *instrument)?
                .is_none()
            {
                missing = true;
                break;
            }
        }

        if !missing {
            for (name, labels, instrument, value) in &collected {
                if name != EXPERT_TOKENS_METRIC
                    && let Some(series) = table.get_series(name, labels, revision, *instrument)?
                {
                    series.record(value, now);
                }
            }
        } else {
            drop(table);
            let resolved = {
                let _guard = self
                    .live_insert_lock
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner);
                let current = self.live.load();
                let mut next = (**current).clone();
                let mut out = Vec::with_capacity(collected.len());
                for (name, labels, instrument, _) in &collected {
                    if name == EXPERT_TOKENS_METRIC {
                        next.ensure_metric(name, *instrument)?;
                        out.push(None);
                    } else {
                        out.push(Some(next.insert_series(
                            name,
                            labels,
                            revision,
                            *instrument,
                        )?));
                    }
                }
                self.live.store(Arc::new(next));
                out
            };
            for (series, (_, _, _, value)) in resolved.iter().zip(&collected) {
                if let Some(series) = series {
                    series.record(value, now);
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

    /// Registers a local scheduler's [`AtomicPage`] for `target_id` on `(replica, scheduler)`.
    /// Idempotent across repeated `State(info)` announcements (e.g., `Parked` -> `Serving`).
    pub(super) fn attach_live_page(
        &self,
        target_id: u64,
        at: (u32, u32),
        page: Arc<AtomicPage>,
        pre_attach: [u64; LIVE_COUNTER_COUNT],
        revision: u64,
    ) {
        for &(_, name) in &LIVE_COUNTERS {
            let _ = self.ensure_metric_instrument(name, Instrument::Counter);
        }
        for &(_, _, name) in &LIVE_GAUGES {
            let _ = self.ensure_metric_instrument(name, Instrument::Gauge);
        }
        let _guard = self
            .live_pages_lock
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        let current = self.live_pages.load();
        if let Some(existing) = current
            .by_scheduler
            .get(&at)
            .and_then(|targets| targets.get(&target_id))
        {
            existing.revision.fetch_max(revision, Ordering::Relaxed);
            return;
        }
        let mut next = (**current).clone();
        next.by_scheduler.entry(at).or_default().insert(
            target_id,
            Arc::new(LiveTarget {
                page,
                offset: pre_attach,
                revision: AtomicU64::new(revision),
            }),
        );
        self.live_pages.store(Arc::new(next));
        self.latest_revision.fetch_max(revision, Ordering::Release);
    }

    /// Wait-free check whether `target_id` has an attached live [`AtomicPage`] on `at`, updating
    /// its observed `revision` when present.
    pub(super) fn touch_live_page(&self, target_id: u64, at: (u32, u32), revision: u64) -> bool {
        let pages = self.live_pages.load();
        if let Some(target) = pages
            .by_scheduler
            .get(&at)
            .and_then(|targets| targets.get(&target_id))
        {
            target.revision.fetch_max(revision, Ordering::Relaxed);
            return true;
        }
        false
    }

    /// Updates remote-peer gauge contributions for `(replica, scheduler)` when remote targets
    /// coexist with a local [`AtomicPage`] on the same scheduler slot.
    pub(super) fn set_remote_gauges(
        &self,
        at: (u32, u32),
        running: u64,
        waiting: u64,
        in_flight: u64,
    ) {
        let pages = self.live_pages.load();
        if let Some(carry) = pages.remote_gauges.get(&at) {
            carry.running.store(running, Ordering::Relaxed);
            carry.waiting.store(waiting, Ordering::Relaxed);
            carry.in_flight.store(in_flight, Ordering::Relaxed);
            return;
        }
        if running == 0 && waiting == 0 && in_flight == 0 {
            return;
        }
        if !pages.by_scheduler.contains_key(&at) {
            return;
        }
        drop(pages);

        let _guard = self
            .live_pages_lock
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        let current = self.live_pages.load();
        if let Some(carry) = current.remote_gauges.get(&at) {
            carry.running.store(running, Ordering::Relaxed);
            carry.waiting.store(waiting, Ordering::Relaxed);
            carry.in_flight.store(in_flight, Ordering::Relaxed);
            return;
        }
        let mut next = (**current).clone();
        next.remote_gauges.insert(
            at,
            Arc::new(RemoteGaugeCarry {
                running: AtomicU64::new(running),
                waiting: AtomicU64::new(waiting),
                in_flight: AtomicU64::new(in_flight),
            }),
        );
        self.live_pages.store(Arc::new(next));
    }

    /// Atomically detaches all [`AtomicPage`]s owned by `target_id`.
    ///
    /// For any `(replica, scheduler)` in `surviving` (where a successor target remains active),
    /// the retiring target's final live counter totals are transferred into `retired_counters` in
    /// the same `ArcSwap` store so `/metrics` counters never step backward during epoch switchover.
    /// When no target survives on `(replica, scheduler)`, both active and retired entries are
    /// removed cleanly so the series leaves `/metrics`.
    pub(super) fn detach_live_pages(&self, target_id: u64, surviving: &BTreeSet<(u32, u32)>) {
        let _guard = self
            .live_pages_lock
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        let current = self.live_pages.load();
        let has_target = current
            .by_scheduler
            .values()
            .any(|targets| targets.contains_key(&target_id));
        if !has_target {
            return;
        }
        let mut next = (**current).clone();
        let keys: Vec<(u32, u32)> = next.by_scheduler.keys().copied().collect();
        for at in keys {
            let mut remove_slot = false;
            if let Some(targets) = next.by_scheduler.get_mut(&at)
                && let Some(retired) = targets.remove(&target_id)
            {
                let still_live = !targets.is_empty() || surviving.contains(&at);
                if still_live {
                    let entry = next
                        .retired_counters
                        .entry(at)
                        .or_insert(([0; LIVE_COUNTER_COUNT], 0));
                    for (idx, &(slot, _)) in LIVE_COUNTERS.iter().enumerate() {
                        let live_val = retired
                            .page
                            .load(slot, Ordering::Acquire)
                            .saturating_sub(retired.offset[idx]);
                        entry.0[idx] = entry.0[idx].saturating_add(live_val);
                    }
                    entry.1 = entry.1.max(retired.revision.load(Ordering::Relaxed));
                } else {
                    next.retired_counters.remove(&at);
                    next.remote_gauges.remove(&at);
                }
                if targets.is_empty() {
                    remove_slot = true;
                }
            }
            if remove_slot {
                next.by_scheduler.remove(&at);
            }
        }
        self.live_pages.store(Arc::new(next));
    }

    /// Drops retired counter carries on `at` once the last target (local or remote) on `at`
    /// retires.
    pub(super) fn clear_retired_live_counters(&self, at: (u32, u32)) {
        let current = self.live_pages.load();
        if !current.retired_counters.contains_key(&at) && !current.remote_gauges.contains_key(&at) {
            return;
        }
        drop(current);

        let _guard = self
            .live_pages_lock
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        let current = self.live_pages.load();
        if current.by_scheduler.contains_key(&at) {
            return;
        }
        if !current.retired_counters.contains_key(&at) && !current.remote_gauges.contains_key(&at) {
            return;
        }
        let mut next = (**current).clone();
        next.retired_counters.remove(&at);
        next.remote_gauges.remove(&at);
        self.live_pages.store(Arc::new(next));
    }

    /// Wait-free `/metrics` visit combining `LiveTable` with active local [`AtomicPage`] overlays,
    /// matching `stats::Table::prometheus_rows` semantics in O(series) time with zero mutexes.
    pub(super) fn visit_prometheus_rows(
        &self,
        mut visit: impl FnMut(&str, Instrument, &Labels, u64, &Bucket),
    ) {
        let live = self.live.load();
        let pages = self.live_pages.load();
        let latest_revision = self.latest_revision.load(Ordering::Acquire);

        let (overlay_now, overlays) = if pages.is_empty() {
            (0_i64, BTreeMap::new())
        } else {
            let now = nanos(self.now());
            let mut map: BTreeMap<(u32, u32), SchedulerOverlay> = BTreeMap::new();
            let mut schedulers: BTreeSet<(u32, u32)> = pages.by_scheduler.keys().copied().collect();
            schedulers.extend(pages.retired_counters.keys().copied());

            for at in schedulers {
                let mut counters = pages
                    .retired_counters
                    .get(&at)
                    .copied()
                    .unwrap_or(([0; LIVE_COUNTER_COUNT], 0));
                let active_gauges = pages.by_scheduler.get(&at).and_then(|targets| {
                    if targets.is_empty() {
                        return None;
                    }
                    let (mut running, mut waiting, mut in_flight) = pages
                        .remote_gauges
                        .get(&at)
                        .map_or((0_u64, 0_u64, 0_u64), |carry| {
                            (
                                carry.running.load(Ordering::Relaxed),
                                carry.waiting.load(Ordering::Relaxed),
                                carry.in_flight.load(Ordering::Relaxed),
                            )
                        });
                    let mut rev = 0_u64;
                    for target in targets.values() {
                        running = running.saturating_add(
                            target.page.load(live::NUM_RUNNING_REQS, Ordering::Relaxed),
                        );
                        waiting = waiting.saturating_add(
                            target.page.load(live::NUM_WAITING_REQS, Ordering::Relaxed),
                        );
                        in_flight = in_flight.saturating_add(
                            target.page.load(live::BATCHES_IN_FLIGHT, Ordering::Relaxed),
                        );
                        let target_rev = target.revision.load(Ordering::Relaxed);
                        rev = rev.max(target_rev);
                        counters.1 = counters.1.max(target_rev);
                        for (idx, &(slot, _)) in LIVE_COUNTERS.iter().enumerate() {
                            let val = target
                                .page
                                .load(slot, Ordering::Relaxed)
                                .saturating_sub(target.offset[idx]);
                            counters.0[idx] = counters.0[idx].saturating_add(val);
                        }
                    }
                    Some(([running, waiting, in_flight], rev))
                });
                map.insert(
                    at,
                    SchedulerOverlay {
                        active_gauges,
                        counters,
                    },
                );
            }
            (now, map)
        };

        let mut emitted: BTreeSet<(&str, (u32, u32))> = BTreeSet::new();

        for (name, metric) in &live.metrics {
            if name == EXPERT_TOKENS_METRIC {
                continue;
            }
            // High-cardinality per-kernel profiling histograms (`kernel_seconds`) are exported on
            // `/metrics` only while recorded on the active revision.
            let active_revision_only = name == "kernel_seconds";
            let instrument = metric.instrument;
            let gauge_slot = (!overlays.is_empty() && instrument == Instrument::Gauge)
                .then(|| live_gauge_index(name))
                .flatten();
            let counter_slot = (!overlays.is_empty() && instrument == Instrument::Counter)
                .then(|| live_counter_index(name))
                .flatten();

            for (labels, revisions) in &metric.series {
                if active_revision_only && !revisions.iter().any(|(rev, _)| *rev == latest_revision)
                {
                    continue;
                }
                let mut combined: Option<(u64, Bucket)> = None;
                for (revision, series) in revisions {
                    let revision = *revision;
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

                if let Some(at) = scheduler_key(labels)
                    && let Some(ov) = overlays.get(&at)
                {
                    if let Some(slot_idx) = gauge_slot
                        && let Some((gauges, ov_rev)) = ov.active_gauges
                    {
                        emitted.insert((name.as_str(), at));
                        let (rev, start) =
                            combined.as_ref().map_or((ov_rev, overlay_now), |(r, b)| {
                                ((*r).max(ov_rev), b.start.max(overlay_now))
                            });
                        combined = Some((
                            rev,
                            Bucket {
                                start,
                                value: Value::Number(gauges[slot_idx] as f64),
                            },
                        ));
                    } else if let Some(slot_idx) = counter_slot {
                        let delta = ov.counters.0[slot_idx];
                        if delta > 0 {
                            emitted.insert((name.as_str(), at));
                            let ov_rev = ov.counters.1;
                            combined = Some(match combined {
                                Some((rev, mut acc)) => {
                                    acc.start = acc.start.max(overlay_now);
                                    acc.value = Value::Number(acc.value.number() + delta as f64);
                                    (rev.max(ov_rev), acc)
                                }
                                None => (
                                    ov_rev,
                                    Bucket {
                                        start: overlay_now,
                                        value: Value::Number(delta as f64),
                                    },
                                ),
                            });
                        }
                    }
                }

                if let Some((revision, bucket)) = combined {
                    visit(name.as_str(), instrument, labels, revision, &bucket);
                }
            }
        }

        // Emit active live-page metrics whose series have not yet appeared in `LiveTable`
        // (e.g., before the first periodic `Output::Stats` flush arrives).
        for (&at, ov) in &overlays {
            let labels: Labels = [
                ("replica".to_owned(), at.0.to_string()),
                ("scheduler".to_owned(), at.1.to_string()),
            ]
            .into();
            if let Some((gauges, ov_rev)) = ov.active_gauges {
                for &(slot_idx, _, name) in &LIVE_GAUGES {
                    if !emitted.contains(&(name, at)) {
                        let bucket = Bucket {
                            start: overlay_now,
                            value: Value::Number(gauges[slot_idx] as f64),
                        };
                        visit(name, Instrument::Gauge, &labels, ov_rev, &bucket);
                    }
                }
            }
            for (slot_idx, &(_, name)) in LIVE_COUNTERS.iter().enumerate() {
                let delta = ov.counters.0[slot_idx];
                if delta > 0 && !emitted.contains(&(name, at)) {
                    let bucket = Bucket {
                        start: overlay_now,
                        value: Value::Number(delta as f64),
                    };
                    visit(name, Instrument::Counter, &labels, ov.counters.1, &bucket);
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

    /// Wait-free lookup of a metric's registered [`Instrument`] (`None` before its first write).
    pub(super) fn instrument(&self, name: &str) -> Option<Instrument> {
        self.live
            .load()
            .metrics
            .get(name)
            .map(|metric| metric.instrument)
    }

    /// The id of the last event appended, `0` before the first.
    pub(super) fn last_event(&self) -> u64 {
        *self.appended.borrow()
    }

    pub(super) fn mark_stale(&self, name: &str, before: i64, matches: impl Fn(&Labels) -> bool) {
        let live = self.live.load();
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
        drop(live);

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

        let _guard = self
            .live_insert_lock
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        let current = self.live.load();
        let mut next = (**current).clone();
        next.metrics.retain(|name, metric_arc| {
            let instrument = metric_arc.instrument;
            let metric = Arc::make_mut(metric_arc);
            metric.series.retain(|labels, revisions| {
                if let Some(pos) = revisions.iter().position(|(rev, _)| *rev == revision) {
                    match remaining.get(&(name.clone(), labels.clone())) {
                        Some(bucket) => {
                            revisions[pos].1 =
                                Arc::new(AtomicSeries::from_bucket(instrument, bucket.as_ref()));
                        }
                        None => {
                            revisions.swap_remove(pos);
                        }
                    }
                }
                !revisions.is_empty()
            });
            !metric.series.is_empty() || name == EXPERT_TOKENS_METRIC
        });
        self.live.store(Arc::new(next));
        self.latest_revision.store(new_latest, Ordering::Release);
    }

    pub(super) fn read_spans(&self, source: Option<Arc<dyn spans::Source>>) {
        *self.spans.lock().unwrap_or_else(PoisonError::into_inner) = source;
    }

    /// The spans the source reads, as events; none without a source.
    pub(super) async fn spans(&self) -> Vec<Event> {
        let source = self
            .spans
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone();
        match source {
            Some(source) => source.read().await,
            None => Vec::new(),
        }
    }

    /// Ages the `stats` table to `now` and reads it.
    #[cfg(test)]
    pub(super) fn read_stats<T>(&self, now: i64, read: impl FnOnce(&stats::Table) -> T) -> T {
        let mut table = self.stats.lock().unwrap_or_else(PoisonError::into_inner);
        self.drain_history_all(&mut table);
        table.prune(now);
        read(&table)
    }

    /// Ages only `names` (or every metric when `None`) to `now` and reads the `stats` table.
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

    /// The series of the metrics `names` selects (every metric when `None`) in the `stats` table
    /// now, each by its name, label set and revision.
    pub(super) fn stats_series(&self, names: Option<&[String]>) -> Vec<(String, Labels, u64)> {
        let mut table = self.stats.lock().unwrap_or_else(PoisonError::into_inner);
        self.drain_history_all(&mut table);
        table.series(names)
    }

    /// Ages one series of the `stats` table to now and visits its rows, under one hold of the
    /// table's lock: a series reads at one instant, as one timeline without overlap.
    pub(super) fn read_series(
        &self,
        series: (&str, &Labels, u64),
        visit: impl FnMut(Instrument, &Bucket),
    ) {
        let now = nanos(self.now());
        let mut table = self.stats.lock().unwrap_or_else(PoisonError::into_inner);
        self.drain_history_all(&mut table);
        table.read_series(series, now, visit);
    }

    /// Ages the `events` table to now and reads it.
    pub(super) fn read_events<T>(&self, read: impl FnOnce(&events::Table) -> T) -> T {
        let now = self.now();
        let mut table = self.events.lock().unwrap_or_else(PoisonError::into_inner);
        table.prune(now, &self.limits);
        read(&table)
    }
}

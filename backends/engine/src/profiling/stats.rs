//! What every package of the engine process reads and writes of the deployment's metrics
//! (`hlse::stats`): the deployment's time series, which the leader daemon hands the process
//! ([`feed`]), and the metrics its packages write, which leave with the next statistics of a
//! scheduler ([`take`]) for the daemon's observation store.
//!
//! Every host of the process lends a package the same services through one object table
//! ([`objects`]): the base's clock, the log, outbound connections, and these.

use std::collections::{BTreeMap, HashMap};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock, RwLock, RwLockReadGuard, RwLockWriteGuard};
use std::time::{Duration, Instant};

use proto::request::wire;
use proto::series::{Instrument, Value, Window};
use registry::{Objects, Sample};
use service::lock;

/// How long the process keeps a bucket of a series after it began: a reading of a longer window
/// reads the buckets of its last `RETENTION`.
pub(crate) const RETENTION: Duration = Duration::from_secs(15 * 60);

/// The most step-loop metric values a store holds for the daemon between two reports: a value
/// written beyond it is dropped and counted in the log, so a slot whose schedulers report nothing
/// holds bounded memory.
const WRITTEN: usize = 1 << 16;

/// Bounded capacity for request-lane probe samples so request observations are never starved by
/// step-loop traffic while still preventing unbounded memory growth if reporting stalls.
const REQUEST_WRITTEN: usize = WRITTEN;

/// One metric's buckets, by start (nanoseconds since the UNIX epoch).
struct Metric {
    instrument: Instrument,
    buckets: BTreeMap<i64, Value>,
}

/// Per-slot store of deployment time series, buffered package/probe metric samples, and drop
/// counters. Can be owned explicitly per `EpochSlot` / `Engine` or accessed through the
/// process-default [`store`] singleton during staged migration.
pub(crate) struct Store {
    metrics: RwLock<HashMap<String, Metric>>,
    written: Mutex<Vec<Sample>>,
    request_written: Mutex<Vec<Sample>>,
    spans_dropped: Arc<Dropped>,
    values_dropped: Dropped,
    last_gpu_warn_ns: AtomicU64,
    suppressed_gpu_warns: AtomicU64,
}

impl Default for Store {
    fn default() -> Self {
        Self::new()
    }
}

impl Store {
    /// Creates an isolated stats store with empty series, bounded sample queues, and zeroed drop
    /// counters.
    pub(crate) fn new() -> Self {
        Self {
            metrics: RwLock::new(HashMap::new()),
            written: Mutex::new(Vec::new()),
            request_written: Mutex::new(Vec::new()),
            spans_dropped: Arc::new(Dropped::new(
                "hlse_probe_spans_dropped_total",
                "the probe thread is behind: probe spans were dropped",
            )),
            values_dropped: Dropped::new(
                "hlse_metric_values_dropped_total",
                "no report took the packages' metrics: metric values were dropped",
            ),
            last_gpu_warn_ns: AtomicU64::new(0),
            suppressed_gpu_warns: AtomicU64::new(0),
        }
    }

    /// Acquires the metrics map for reading, matching [`service::lock`]'s poison-panic contract.
    fn read_metrics(&self) -> RwLockReadGuard<'_, HashMap<String, Metric>> {
        self.metrics
            .read()
            .unwrap_or_else(|_| panic!("a lock is poisoned"))
    }

    /// Acquires the metrics map for writing, matching [`service::lock`]'s poison-panic contract.
    fn write_metrics(&self) -> RwLockWriteGuard<'_, HashMap<String, Metric>> {
        self.metrics
            .write()
            .unwrap_or_else(|_| panic!("a lock is poisoned"))
    }

    /// Returns the shared probe-span drop counter owned by this store.
    pub(crate) fn spans_dropped(&self) -> Arc<Dropped> {
        Arc::clone(&self.spans_dropped)
    }

    /// Takes the buckets of `series`, each replacing the one held of its metric and start, and
    /// drops every bucket that began more than [`RETENTION`] before `now` (nanoseconds since the
    /// UNIX epoch).
    pub(crate) fn feed(&self, series: wire::Series, now: u64) {
        let horizon = nanos(now).saturating_sub(nanos_of(RETENTION));
        let mut metrics = self.write_metrics();

        for metric in series.metrics {
            let instrument = Instrument::from(metric.instrument());
            let held = metrics.entry(metric.name).or_insert_with(|| Metric {
                instrument,
                buckets: BTreeMap::new(),
            });
            // A metric's instrument is fixed by its first write in the store; a change of it
            // restarts its buckets as the store states them now.
            if held.instrument != instrument {
                held.instrument = instrument;
                held.buckets.clear();
            }
            for bucket in metric.buckets {
                if let Some(value) = bucket.value {
                    held.buckets.insert(bucket.start_ns, Value::from(value));
                }
            }
        }

        for metric in metrics.values_mut() {
            metric.buckets = metric.buckets.split_off(&horizon);
        }
        metrics.retain(|_, metric| !metric.buckets.is_empty());
    }

    /// Buffers `samples` written by packages or step probes for the next report, dropping values
    /// past [`WRITTEN`] and recording them in `values_dropped`.
    pub(crate) fn write(&self, samples: impl IntoIterator<Item = Sample>) {
        self.push_bounded(&self.written, WRITTEN, samples);
    }

    /// Buffers request-lane probe `samples` in a dedicated queue bounded by [`REQUEST_WRITTEN`]
    /// so step-loop traffic cannot starve request observations while reporting stalls still stay
    /// memory-bounded.
    pub(crate) fn write_requests(&self, samples: impl IntoIterator<Item = Sample>) {
        self.push_bounded(&self.request_written, REQUEST_WRITTEN, samples);
    }

    fn push_bounded(
        &self,
        queue: &Mutex<Vec<Sample>>,
        limit: usize,
        samples: impl IntoIterator<Item = Sample>,
    ) {
        let mut held = lock(queue);
        let mut dropped = 0u64;
        for sample in samples {
            if held.len() < limit {
                held.push(sample);
            } else {
                dropped += 1;
            }
        }
        drop(held);
        self.values_dropped.add(dropped);
    }

    /// Drains all buffered request and step metric samples along with any non-zero drop counters.
    pub(crate) fn take(&self) -> Vec<Sample> {
        let mut taken = std::mem::take(&mut *lock(&self.request_written));
        taken.extend(std::mem::take(&mut *lock(&self.written)));
        taken.extend(
            [self.spans_dropped.as_ref(), &self.values_dropped]
                .into_iter()
                .filter_map(Dropped::sample),
        );
        taken
    }

    /// Records one landed batch's per-step GPU 3-stage timings (`queue_delay`, `gpu_exec`,
    /// `inter_step_gap`) into this store as Prometheus histograms and emits a rate-limited
    /// warning if any stage breaches its stall threshold.
    pub(crate) fn record_gpu_step(
        &self,
        queue_delay_s: f64,
        gpu_exec_s: f64,
        inter_step_gap_s: Option<f64>,
        is_progress: bool,
        batch_id: u64,
    ) {
        static QUEUE_THRESH: OnceLock<u64> = OnceLock::new();
        static EXEC_THRESH: OnceLock<u64> = OnceLock::new();
        static GAP_THRESH: OnceLock<u64> = OnceLock::new();

        let samples = gpu_step_samples(queue_delay_s, gpu_exec_s, inter_step_gap_s, is_progress);
        if !samples.is_empty() {
            self.write(samples);
        }

        let to_us = |secs: f64| -> u64 {
            if !secs.is_finite() || secs <= 0.0 {
                0
            } else {
                (secs * 1e6).round() as u64
            }
        };
        let queue_us = to_us(queue_delay_s);
        let exec_us = to_us(gpu_exec_s);
        let gap_us = inter_step_gap_s
            .filter(|&gap| is_active_inter_step_gap(gap, is_progress))
            .map(to_us)
            .unwrap_or(0);

        let q_thresh = *QUEUE_THRESH
            .get_or_init(|| gpu_threshold_us("HLSE_STALL_GPU_QUEUE_US", DEFAULT_GPU_QUEUE_WARN_US));
        let e_thresh = *EXEC_THRESH
            .get_or_init(|| gpu_threshold_us("HLSE_STALL_GPU_EXEC_US", DEFAULT_GPU_EXEC_WARN_US));
        let g_thresh = *GAP_THRESH
            .get_or_init(|| gpu_threshold_us("HLSE_STALL_GPU_GAP_US", DEFAULT_GPU_GAP_WARN_US));

        let worst = if gap_us >= g_thresh {
            Some(("gpu_inter_step_gap", gap_us))
        } else if queue_us >= q_thresh {
            Some(("gpu_queue_delay", queue_us))
        } else if exec_us >= e_thresh {
            Some(("gpu_exec", exec_us))
        } else {
            None
        };
        if let Some((stage, wall_us)) = worst
            && let Some(suppressed) = service::allow_slow_warn(
                &self.last_gpu_warn_ns,
                &self.suppressed_gpu_warns,
                wall_us,
            )
        {
            tracing::warn!(
                target: "hlse::stall",
                component = "worker",
                op = stage,
                batch = batch_id,
                progress = is_progress,
                queue_delay_us = queue_us,
                gpu_exec_us = exec_us,
                inter_step_gap_us = gap_us,
                suppressed,
                "slow GPU step stage"
            );
        }
    }

    /// Returns this store as a [`registry::Sink`] handle for explicit WASM host assembly.
    pub(crate) fn sink(self: &Arc<Self>) -> Arc<dyn registry::Sink> {
        Arc::clone(self) as Arc<dyn registry::Sink>
    }

    /// Builds a WASM host [`Objects`] table backed explicitly by this store and `egress` without
    /// consulting process-global singletons.
    pub(crate) fn objects(self: &Arc<Self>, egress: Arc<dyn registry::Egress>) -> Objects {
        Objects::new(
            Arc::clone(self) as Arc<dyn registry::Series>,
            self.sink(),
            egress,
        )
    }

    /// The buckets of `name` that began within the last `span` before `now` (nanoseconds since
    /// the UNIX epoch): the empty window of no instrument when the store holds none.
    fn window(&self, name: &str, span: Duration, now: u64) -> Window {
        let start = nanos(now).saturating_sub(nanos_of(span));
        let metrics = self.read_metrics();
        let Some(metric) = metrics.get(name) else {
            return Window::new(None, span);
        };

        let mut window = Window::new(Some(metric.instrument), span);
        for (at, value) in metric.buckets.range(start..) {
            window.merge_bucket(*at, value, metric.instrument);
        }
        window
    }
}

impl registry::Sink for Store {
    fn write(&self, sample: Sample) {
        Store::write(self, [sample]);
    }
}

/// A store's readings over the window ending at the base's clock now.
impl registry::Series for Store {
    fn quantile(&self, name: &str, window: Duration, quantile: f64) -> f64 {
        let now = registry::clock::now();
        self.window(name, window, now)
            .quantile(quantile)
            .unwrap_or(f64::NAN)
    }

    fn rate(&self, name: &str, window: Duration) -> f64 {
        let now = registry::clock::now();
        self.window(name, window, now).rate().unwrap_or(f64::NAN)
    }

    fn sum(&self, name: &str, window: Duration) -> f64 {
        let now = registry::clock::now();
        self.window(name, window, now).sum().unwrap_or(0.0)
    }

    fn max(&self, name: &str, window: Duration) -> f64 {
        let now = registry::clock::now();
        self.window(name, window, now).max().unwrap_or(f64::NAN)
    }

    fn count(&self, name: &str, window: Duration) -> u64 {
        let now = registry::clock::now();
        // A count is whole: observations of a histogram, buckets of a counter or a gauge.
        self.window(name, window, now)
            .count()
            .map_or(0, |count| count as u64)
    }
}

/// Nanoseconds since the UNIX epoch as the observation store states a bucket's start.
fn nanos(at: u64) -> i64 {
    i64::try_from(at).unwrap_or(i64::MAX)
}

fn nanos_of(span: Duration) -> i64 {
    i64::try_from(span.as_nanos()).unwrap_or(i64::MAX)
}

/// Monotonic nanoseconds since process start (1-based so `0` unambiguously means "never logged"),
/// immune to wall-clock / NTP backward jumps.
fn monotonic_now_ns() -> u64 {
    static EPOCH: OnceLock<Instant> = OnceLock::new();
    let elapsed =
        u64::try_from(EPOCH.get_or_init(Instant::now).elapsed().as_nanos()).unwrap_or(u64::MAX - 1);
    elapsed.saturating_add(1)
}

/// The process's default store of deployment series and buffered samples.
pub(crate) fn store() -> &'static Arc<Store> {
    static STORE: OnceLock<Arc<Store>> = OnceLock::new();
    STORE.get_or_init(|| Arc::new(Store::new()))
}

/// Takes the buckets the leader daemon handed the process (`EngineCommand::series`).
pub(crate) fn feed(series: wire::Series) {
    store().feed(series, registry::clock::now());
}

/// Default thresholds (`us`) for GPU 3-stage slow-step warnings (`HLSE_STALL_GPU_*_US`).
const DEFAULT_GPU_QUEUE_WARN_US: u64 = 50_000;
const DEFAULT_GPU_EXEC_WARN_US: u64 = 500_000;
const DEFAULT_GPU_GAP_WARN_US: u64 = 20_000;

/// Non-progress (prefill) inter-step gaps at or above `5 s` reflect idle time between arrivals
/// rather than an active GPU bubble.
const IDLE_INTER_STEP_GAP_S: f64 = 5.0;

fn gpu_threshold_us(var: &str, default: u64) -> u64 {
    std::env::var(var)
        .ok()
        .and_then(|v| v.trim().parse::<u64>().ok())
        .unwrap_or(default)
}

/// Returns whether `gap_s` represents an active serving inter-step GPU gap rather than server idle.
#[inline]
fn is_active_inter_step_gap(gap_s: f64, is_progress: bool) -> bool {
    gap_s.is_finite() && gap_s >= 0.0 && (is_progress || gap_s < IDLE_INTER_STEP_GAP_S)
}

/// Records one landed batch's per-step GPU 3-stage timings (`queue_delay`, `gpu_exec`,
/// `inter_step_gap`) into the process-default store as Prometheus histograms and emits a
/// rate-limited warning if any stage breaches its stall threshold.
pub(crate) fn record_gpu_step(
    queue_delay_s: f64,
    gpu_exec_s: f64,
    inter_step_gap_s: Option<f64>,
    is_progress: bool,
    batch_id: u64,
) {
    store().record_gpu_step(
        queue_delay_s,
        gpu_exec_s,
        inter_step_gap_s,
        is_progress,
        batch_id,
    );
}

fn gpu_step_samples(
    queue_delay_s: f64,
    gpu_exec_s: f64,
    inter_step_gap_s: Option<f64>,
    is_progress: bool,
) -> Vec<Sample> {
    let mut samples = Vec::with_capacity(3);
    if queue_delay_s.is_finite() && queue_delay_s >= 0.0 {
        samples.push(Sample {
            kind: registry::Kind::Histogram,
            name: "hlse_step_gpu_queue_delay_seconds".to_owned(),
            labels: Vec::new(),
            value: queue_delay_s,
        });
    }
    if gpu_exec_s.is_finite() && gpu_exec_s >= 0.0 {
        samples.push(Sample {
            kind: registry::Kind::Histogram,
            name: "hlse_step_gpu_exec_seconds".to_owned(),
            labels: Vec::new(),
            value: gpu_exec_s,
        });
    }
    if let Some(gap_s) = inter_step_gap_s.filter(|&gap| is_active_inter_step_gap(gap, is_progress))
    {
        samples.push(Sample {
            kind: registry::Kind::Histogram,
            name: "hlse_step_gpu_inter_step_gap_seconds".to_owned(),
            labels: Vec::new(),
            value: gap_s,
        });
    }
    samples
}

/// The metric values the process's packages wrote since the last take, with what the process
/// dropped of its observations since then ([`Dropped`]), as counters.
pub(crate) fn take() -> Vec<Sample> {
    store().take()
}

/// How long the log goes without a line about a kind of drop: one line states every drop of its
/// period.
const DROPS_LOGGED: Duration = Duration::from_secs(10);

/// Observations dropped by design, which nothing loses silently: each is counted, leaves as a
/// counter with the next report ([`Store::take`]), and is stated in the log as a warning, one
/// line per [`DROPS_LOGGED`] monotonic interval at most.
pub(crate) struct Dropped {
    /// The counter's name.
    name: &'static str,
    /// The log line's message.
    message: &'static str,
    /// Dropped since the last report took them.
    unreported: AtomicU64,
    /// Dropped since the last log line.
    unlogged: AtomicU64,
    /// When the last line was logged, monotonic nanoseconds from [`monotonic_now_ns`]; `0` before
    /// the first log line.
    logged_at: AtomicU64,
}

impl Dropped {
    pub(crate) const fn new(name: &'static str, message: &'static str) -> Self {
        Self {
            name,
            message,
            unreported: AtomicU64::new(0),
            unlogged: AtomicU64::new(0),
            logged_at: AtomicU64::new(0),
        }
    }

    /// Counts `count` more dropped, and logs every drop not yet logged once the last line is
    /// [`DROPS_LOGGED`] monotonic time old.
    pub(crate) fn add(&self, count: u64) {
        if count == 0 {
            return;
        }
        self.unreported.fetch_add(count, Ordering::Relaxed);
        self.unlogged.fetch_add(count, Ordering::Relaxed);

        let now = monotonic_now_ns();
        let last = self.logged_at.load(Ordering::Relaxed);
        let period = u64::try_from(DROPS_LOGGED.as_nanos()).unwrap_or(u64::MAX);
        let due = last == 0 || now.saturating_sub(last) >= period;
        // One caller logs a period's line: the one that moves the stamp.
        if due
            && self
                .logged_at
                .compare_exchange(last, now, Ordering::Relaxed, Ordering::Relaxed)
                .is_ok()
        {
            let dropped = self.unlogged.swap(0, Ordering::Relaxed);
            tracing::warn!(dropped, "{}", self.message);
        }
    }

    /// The counter of the drops since the last report, `None` when there were none.
    pub(crate) fn sample(&self) -> Option<Sample> {
        let dropped = self.unreported.swap(0, Ordering::Relaxed);
        (dropped > 0).then(|| Sample {
            kind: registry::Kind::Counter,
            name: self.name.to_owned(),
            labels: Vec::new(),
            value: dropped as f64,
        })
    }
}

/// The sink of every host of the process using the process-default store.
pub(crate) struct Written;

impl registry::Sink for Written {
    fn write(&self, sample: Sample) {
        store().write([sample]);
    }
}

/// The process's egress, once its control thread started ([`install_egress`]).
static EGRESS: OnceLock<Arc<dyn registry::Egress>> = OnceLock::new();

/// What the hosts of this process dial through: the relay of its process interface, or, in a
/// process no daemon link serves (a worker, a test), the egress that dials nothing.
pub(crate) fn egress() -> Arc<dyn registry::Egress> {
    EGRESS
        .get()
        .cloned()
        .unwrap_or_else(|| Arc::new(registry::Unreachable))
}

/// Makes `relay` the egress of every host this process builds from now on.
pub(crate) fn install_egress(relay: Arc<dyn registry::Egress>) {
    let _ = EGRESS.set(relay);
}

/// The object table every host of the process builds on ([`Store::objects`]): its packages read
/// the series of [`store`], write their metrics for the next report, and dial through the
/// process's link to its daemon ([`egress`]).
pub(crate) fn objects() -> Objects {
    store().objects(egress())
}

#[cfg(test)]
mod tests {
    use registry::Series as _;

    use super::*;

    const SECOND: i64 = 1_000_000_000;

    fn counter(name: &str, buckets: &[(i64, f64)]) -> wire::SeriesMetric {
        wire::SeriesMetric {
            name: name.to_owned(),
            instrument: wire::Instrument::Counter.into(),
            buckets: buckets
                .iter()
                .map(|(start, value)| wire::SeriesBucket {
                    start_ns: *start,
                    value: Some(wire::series_bucket::Value::Number(*value)),
                })
                .collect(),
        }
    }

    fn histogram(name: &str, start: i64, values: &[f64]) -> wire::SeriesMetric {
        let mut observed = proto::histogram::Histogram::new();
        for value in values {
            observed.observe(*value);
        }
        wire::SeriesMetric {
            name: name.to_owned(),
            instrument: wire::Instrument::Histogram.into(),
            buckets: vec![wire::SeriesBucket {
                start_ns: start,
                value: Some(wire::series_bucket::Value::Histogram((&observed).into())),
            }],
        }
    }

    /// A reading covers the buckets that began within its window and no other, and a bucket
    /// handed again replaces the one held.
    #[test]
    fn a_reading_honors_its_window() {
        let store = Store::default();
        let now = registry::clock::now();
        let at = |ago: i64| nanos(now) - ago * SECOND;

        store.feed(
            wire::Series {
                id: 0,
                metrics: vec![counter(
                    "tokens",
                    &[(at(30), 100.0), (at(5), 10.0), (at(2), 7.0)],
                )],
            },
            now,
        );
        assert_eq!(store.sum("tokens", Duration::from_secs(10)), 17.0);
        assert_eq!(store.sum("tokens", Duration::from_secs(60)), 117.0);
        assert!((store.rate("tokens", Duration::from_secs(10)) - 1.7).abs() < 0.01);
        assert_eq!(store.count("tokens", Duration::from_secs(10)), 2);

        store.feed(
            wire::Series {
                id: 0,
                metrics: vec![counter("tokens", &[(at(2), 9.0)])],
            },
            now,
        );
        assert_eq!(store.sum("tokens", Duration::from_secs(10)), 19.0);
    }

    /// A histogram's quantiles are of its observations in the window; a series the store
    /// holds none of reads empty.
    #[test]
    fn quantiles_of_a_histogram_and_the_empty_reading() {
        let store = Store::default();
        let now = registry::clock::now();
        store.feed(
            wire::Series {
                id: 0,
                metrics: vec![histogram(
                    "ttft",
                    nanos(now) - SECOND,
                    &[0.1, 0.1, 0.1, 2.0],
                )],
            },
            now,
        );
        let window = Duration::from_secs(10);
        assert_eq!(store.count("ttft", window), 4);
        assert_eq!(store.max("ttft", window), 2.0);
        assert!(store.quantile("ttft", window, 0.5) < 0.2);

        assert!(store.quantile("missing", window, 0.99).is_nan());
        assert_eq!(store.sum("missing", window), 0.0);
        assert_eq!(store.count("missing", window), 0);
    }

    /// A bucket older than the retention is dropped when the store takes the next buckets.
    #[test]
    fn buckets_beyond_the_retention_are_dropped() {
        let store = Store::default();
        let now = registry::clock::now();
        let old = nanos(now) - nanos_of(RETENTION) - SECOND;
        store.feed(
            wire::Series {
                id: 0,
                metrics: vec![counter("tokens", &[(old, 5.0), (nanos(now) - SECOND, 1.0)])],
            },
            now,
        );
        assert_eq!(store.sum("tokens", RETENTION * 2), 1.0);
    }

    #[test]
    fn gpu_step_samples_filter_idle_prefill_gaps_and_keep_decode_bubbles() {
        let prefill = gpu_step_samples(0.001, 0.008, Some(12.0), false);
        assert_eq!(prefill.len(), 2);
        assert!(
            !prefill
                .iter()
                .any(|s| s.name == "hlse_step_gpu_inter_step_gap_seconds")
        );

        let decode = gpu_step_samples(0.002, 0.010, Some(0.035), true);
        assert_eq!(decode.len(), 3);
        let names: Vec<&str> = decode.iter().map(|s| s.name.as_str()).collect();
        assert_eq!(
            names,
            vec![
                "hlse_step_gpu_queue_delay_seconds",
                "hlse_step_gpu_exec_seconds",
                "hlse_step_gpu_inter_step_gap_seconds",
            ]
        );
    }

    #[test]
    fn stores_isolate_samples_and_bound_request_writes() {
        let store_a = Arc::new(Store::new());
        let store_b = Arc::new(Store::new());

        let sample = |name: &str, value: f64| Sample {
            kind: registry::Kind::Counter,
            name: name.to_owned(),
            labels: Vec::new(),
            value,
        };

        store_a.write([sample("step_metric", 1.0)]);
        store_b.write_requests([sample("req_metric", 2.0)]);

        let taken_a = store_a.take();
        assert_eq!(taken_a.len(), 1);
        assert_eq!(taken_a[0].name, "step_metric");

        let taken_b = store_b.take();
        assert_eq!(taken_b.len(), 1);
        assert_eq!(taken_b[0].name, "req_metric");

        // Request-lane queue is bounded rather than growing unboundedly if reporting stalls.
        store_a.write_requests((0..REQUEST_WRITTEN + 5).map(|i| sample("req_overflow", i as f64)));
        let drained = store_a.take();
        let req_count = drained.iter().filter(|s| s.name == "req_overflow").count();
        let drop_sample = drained
            .iter()
            .find(|s| s.name == "hlse_metric_values_dropped_total")
            .expect("request overflow must be counted in values_dropped");
        assert_eq!(req_count, REQUEST_WRITTEN);
        assert_eq!(drop_sample.value, 5.0);
    }

    #[test]
    fn dropped_counter_uses_monotonic_clock_and_reports_once() {
        let dropped = Dropped::new("test_dropped_total", "test drop");
        dropped.add(3);
        dropped.add(4);
        assert!(dropped.logged_at.load(Ordering::Relaxed) > 0);
        let sample = dropped.sample().expect("accumulated drops reported");
        assert_eq!(sample.value, 7.0);
        assert!(dropped.sample().is_none());
    }
}

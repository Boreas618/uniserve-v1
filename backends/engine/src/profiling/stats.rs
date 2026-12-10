//! What every package of the engine process reads and writes of the deployment's metrics
//! (`hlse::stats`): the deployment's time series, which the leader daemon hands each epoch
//! ([`Store::feed`]), and the metrics its packages write, which leave with the next statistics of
//! a scheduler ([`Store::take`]) for the daemon's observation store.
//!
//! Every host of an epoch lends its packages the same services through one object table
//! ([`Store::objects`]): the base's clock, the log, outbound connections, and these.

use std::collections::{BTreeMap, HashMap};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant};

use arc_swap::ArcSwap;
use crossbeam_channel::{Receiver, Sender};
use proto::request::wire;
use proto::series::{Instrument, Value, Window};
use registry::{Objects, Sample};

/// How long the process keeps a bucket of a series after it began: a reading of a longer window
/// reads the buckets of its last `RETENTION`.
pub(crate) const RETENTION: Duration = Duration::from_secs(15 * 60);

/// The most metric values each bounded sample queue (step-loop or request-lane) holds for the
/// daemon between two reports: values written beyond it are dropped and counted in the log, so a
/// slot whose schedulers report nothing holds bounded memory.
const WRITTEN: usize = 1 << 16;

/// Explicit thresholds controlling GPU step slow-stage warnings and non-progress idle-gap
/// classification in [`Store::record_gpu_step`].
///
/// Every field is opt-in (`Option<Duration>`): [`Default`] disables ad-hoc slow-stage warnings
/// and records inter-step GPU gaps strictly on progress (decode/verify) steps without inventing a
/// heuristic idle cutoff for non-progress arrivals.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct GpuStepThresholds {
    /// Emit a rate-limited stall warning when host-to-GPU queue delay meets or exceeds this bound.
    pub(crate) gpu_queue_warn: Option<Duration>,
    /// Emit a rate-limited stall warning when GPU execution time meets or exceeds this bound.
    pub(crate) gpu_exec_warn: Option<Duration>,
    /// Emit a rate-limited stall warning when an active inter-step GPU gap meets or exceeds this
    /// bound.
    pub(crate) gpu_gap_warn: Option<Duration>,
    /// Optional upper bound below which a non-progress (prefill) inter-step gap is classified as
    /// an active GPU bubble rather than idle time between arrivals. When `None`, only progress
    /// steps emit inter-step gap observations.
    pub(crate) idle_inter_step_gap: Option<Duration>,
}

/// One metric's buckets, by start (nanoseconds since the UNIX epoch).
#[derive(Clone)]
struct Metric {
    instrument: Instrument,
    buckets: BTreeMap<i64, Value>,
}

/// Lock-free bounded MPMC ring buffer (`crossbeam_channel::bounded`) keeping diagnostic metric
/// writes strictly outside the control path: online workers (`worker.execute`),
/// `scheduler::apply`, and the `probes` thread never acquire a mutex or block behind a preempted
/// holder or slow caller iterator.
struct SampleQueue {
    tx: Sender<Sample>,
    rx: Receiver<Sample>,
}

impl SampleQueue {
    fn new(limit: usize) -> Self {
        let (tx, rx) = crossbeam_channel::bounded(limit);
        Self { tx, rx }
    }

    /// Enqueues samples non-blockingly via `try_send` and returns the count dropped when full.
    fn push_all(&self, samples: impl IntoIterator<Item = Sample>) -> u64 {
        let mut dropped = 0u64;
        for sample in samples {
            if self.tx.try_send(sample).is_err() {
                dropped += 1;
            }
        }
        dropped
    }

    /// Drains up to one ring capacity of queued samples into `out` without blocking writers or
    /// allowing a high-rate producer to livelock [`Store::take`].
    fn drain_into(&self, out: &mut Vec<Sample>) {
        let limit = self.rx.capacity().unwrap_or(WRITTEN);
        for _ in 0..limit {
            let Ok(sample) = self.rx.try_recv() else {
                break;
            };
            out.push(sample);
        }
    }
}

/// Per-slot lock-free store of deployment time series (`ArcSwap` wait-free reads / RCU updates),
/// bounded MPMC sample rings (`crossbeam_channel::bounded`), and atomic drop counters owned
/// explicitly by each `MainProcess` / epoch slot.
pub(crate) struct Store {
    metrics: ArcSwap<HashMap<String, Metric>>,
    written: SampleQueue,
    request_written: SampleQueue,
    spans_dropped: Arc<Dropped>,
    values_dropped: Dropped,
    thresholds: GpuStepThresholds,
    last_gpu_warn_ns: AtomicU64,
    suppressed_gpu_warns: AtomicU64,
}

impl Default for Store {
    fn default() -> Self {
        Self::new()
    }
}

impl Store {
    /// Creates an isolated stats store with empty series, bounded sample queues, zeroed drop
    /// counters, and default [`GpuStepThresholds`] (no undocumented stall-warning thresholds).
    pub(crate) fn new() -> Self {
        Self::with_thresholds(GpuStepThresholds::default())
    }

    /// Creates an isolated stats store configured with explicit [`GpuStepThresholds`].
    pub(crate) fn with_thresholds(thresholds: GpuStepThresholds) -> Self {
        Self {
            metrics: ArcSwap::from_pointee(HashMap::new()),
            written: SampleQueue::new(WRITTEN),
            request_written: SampleQueue::new(WRITTEN),
            spans_dropped: Arc::new(Dropped::new(
                "hlse_probe_spans_dropped_total",
                "the probe thread is behind: probe spans were dropped",
            )),
            values_dropped: Dropped::new(
                "hlse_metric_values_dropped_total",
                "no report took the packages' metrics: metric values were dropped",
            ),
            thresholds,
            last_gpu_warn_ns: AtomicU64::new(0),
            suppressed_gpu_warns: AtomicU64::new(0),
        }
    }

    /// Returns the shared probe-span drop counter owned by this store.
    pub(crate) fn spans_dropped(&self) -> Arc<Dropped> {
        Arc::clone(&self.spans_dropped)
    }

    /// Takes the buckets of `series`, each replacing the one held of its metric and start, and
    /// drops every bucket that began more than [`RETENTION`] before `now` (nanoseconds since the
    /// UNIX epoch), publishing the new snapshot lock-free via RCU swap.
    pub(crate) fn feed(&self, series: wire::Series, now: u64) {
        let horizon = nanos(now).saturating_sub(nanos_of(RETENTION));
        self.metrics.rcu(|current| {
            let mut next = (**current).clone();

            for metric in &series.metrics {
                let instrument = Instrument::from(metric.instrument());
                let held = next.entry(metric.name.clone()).or_insert_with(|| Metric {
                    instrument,
                    buckets: BTreeMap::new(),
                });
                // A metric's instrument is fixed by its first write in the store; a change of it
                // restarts its buckets as the store states them now.
                if held.instrument != instrument {
                    held.instrument = instrument;
                    held.buckets.clear();
                }
                for bucket in &metric.buckets {
                    if let Some(value) = bucket.value.clone() {
                        held.buckets.insert(bucket.start_ns, Value::from(value));
                    }
                }
            }

            for metric in next.values_mut() {
                metric.buckets = metric.buckets.split_off(&horizon);
            }
            next.retain(|_, metric| !metric.buckets.is_empty());
            next
        });
    }

    /// Buffers `samples` written by packages or step probes for the next report, dropping values
    /// past [`WRITTEN`] and recording them in `values_dropped`.
    pub(crate) fn write(&self, samples: impl IntoIterator<Item = Sample>) {
        self.push_bounded(&self.written, samples);
    }

    /// Buffers request-lane probe `samples` in a dedicated queue bounded by [`WRITTEN`] so
    /// step-loop traffic cannot starve request observations while reporting stalls still stay
    /// memory-bounded.
    pub(crate) fn write_requests(&self, samples: impl IntoIterator<Item = Sample>) {
        self.push_bounded(&self.request_written, samples);
    }

    fn push_bounded(&self, queue: &SampleQueue, samples: impl IntoIterator<Item = Sample>) {
        let dropped = queue.push_all(samples);
        self.values_dropped.add(dropped);
    }

    /// Drains all buffered request and step metric samples along with any non-zero drop counters.
    pub(crate) fn take(&self) -> Vec<Sample> {
        let mut taken = Vec::new();
        self.request_written.drain_into(&mut taken);
        self.written.drain_into(&mut taken);
        taken.extend(
            [self.spans_dropped.as_ref(), &self.values_dropped]
                .into_iter()
                .filter_map(Dropped::sample),
        );
        taken
    }

    /// Records one landed batch's per-step GPU 3-stage timings (`queue_delay`, `gpu_exec`,
    /// `inter_step_gap`) into this store as Prometheus histograms and emits a rate-limited
    /// warning if any stage breaches an explicitly configured [`GpuStepThresholds`] bound.
    pub(crate) fn record_gpu_step(
        &self,
        queue_delay_s: f64,
        gpu_exec_s: f64,
        inter_step_gap_s: Option<f64>,
        is_progress: bool,
        batch_id: u64,
    ) {
        let samples = gpu_step_samples(
            queue_delay_s,
            gpu_exec_s,
            inter_step_gap_s,
            is_progress,
            self.thresholds.idle_inter_step_gap,
        );
        if !samples.is_empty() {
            self.write(samples);
        }

        let to_us = |secs: f64| -> Option<u64> {
            (secs.is_finite() && secs >= 0.0).then(|| (secs * 1e6).round() as u64)
        };
        let queue_us = to_us(queue_delay_s);
        let exec_us = to_us(gpu_exec_s);
        let active_gap_us = inter_step_gap_s
            .filter(|&gap| {
                is_active_inter_step_gap(gap, is_progress, self.thresholds.idle_inter_step_gap)
            })
            .and_then(to_us);

        let exceeds = |observed: Option<u64>, limit: Option<Duration>| -> Option<u64> {
            let observed = observed?;
            let limit_us = u64::try_from(limit?.as_micros()).unwrap_or(u64::MAX);
            (observed >= limit_us).then_some(observed)
        };

        let worst = exceeds(active_gap_us, self.thresholds.gpu_gap_warn)
            .map(|us| ("gpu_inter_step_gap", us))
            .or_else(|| {
                exceeds(queue_us, self.thresholds.gpu_queue_warn).map(|us| ("gpu_queue_delay", us))
            })
            .or_else(|| exceeds(exec_us, self.thresholds.gpu_exec_warn).map(|us| ("gpu_exec", us)));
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
                queue_delay_us = queue_us.unwrap_or(0),
                gpu_exec_us = exec_us.unwrap_or(0),
                inter_step_gap_us = active_gap_us.unwrap_or(0),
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
        let metrics = self.metrics.load();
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

/// Returns whether `gap_s` represents an active serving inter-step GPU gap rather than server idle.
#[inline]
fn is_active_inter_step_gap(gap_s: f64, is_progress: bool, idle_cutoff: Option<Duration>) -> bool {
    if !gap_s.is_finite() || gap_s < 0.0 {
        return false;
    }
    if is_progress {
        return true;
    }
    idle_cutoff.is_some_and(|limit| gap_s < limit.as_secs_f64())
}

fn gpu_step_samples(
    queue_delay_s: f64,
    gpu_exec_s: f64,
    inter_step_gap_s: Option<f64>,
    is_progress: bool,
    idle_cutoff: Option<Duration>,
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
    if let Some(gap_s) =
        inter_step_gap_s.filter(|&gap| is_active_inter_step_gap(gap, is_progress, idle_cutoff))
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
    fn gpu_step_samples_respect_explicit_profiling_config_and_keep_decode_bubbles() {
        // Without an explicit idle-gap cutoff, non-progress steps do not guess idle vs bubble,
        // while progress steps always record their inter-step gap.
        let prefill_default = gpu_step_samples(0.001, 0.008, Some(0.02), false, None);
        assert_eq!(prefill_default.len(), 2);
        assert!(
            !prefill_default
                .iter()
                .any(|s| s.name == "hlse_step_gpu_inter_step_gap_seconds")
        );

        let cutoff = Some(Duration::from_secs(2));
        let prefill_idle = gpu_step_samples(0.001, 0.008, Some(3.0), false, cutoff);
        assert_eq!(prefill_idle.len(), 2);
        let prefill_active = gpu_step_samples(0.001, 0.008, Some(0.5), false, cutoff);
        assert_eq!(prefill_active.len(), 3);

        let decode = gpu_step_samples(0.002, 0.010, Some(0.035), true, None);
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

        // Explicit thresholds in `GpuStepThresholds` drive slow-step warning tracking without env vars.
        let silent = Store::new();
        silent.record_gpu_step(1.0, 2.0, Some(0.5), true, 1);
        assert_eq!(silent.last_gpu_warn_ns.load(Ordering::Acquire), 0);

        let alerting = Store::with_thresholds(GpuStepThresholds {
            gpu_queue_warn: Some(Duration::from_millis(10)),
            gpu_exec_warn: Some(Duration::from_millis(50)),
            gpu_gap_warn: Some(Duration::from_millis(5)),
            idle_inter_step_gap: Some(Duration::from_secs(1)),
        });
        alerting.record_gpu_step(0.020, 0.001, None, true, 2);
        assert!(alerting.last_gpu_warn_ns.load(Ordering::Acquire) > 0);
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
        store_a.write_requests((0..WRITTEN + 5).map(|i| sample("req_overflow", i as f64)));
        let drained = store_a.take();
        let req_count = drained.iter().filter(|s| s.name == "req_overflow").count();
        let drop_sample = drained
            .iter()
            .find(|s| s.name == "hlse_metric_values_dropped_total")
            .expect("request overflow must be counted in values_dropped");
        assert_eq!(req_count, WRITTEN);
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

    /// Concurrent writers and `take()` never block behind another thread's slow or preempted
    /// sample iterator, and exact counts + overflow drops are preserved across threads.
    #[test]
    fn concurrent_writers_and_take_never_block_behind_slow_iterator() {
        struct BlockingIter {
            stage: u8,
            entered_tx: Option<std::sync::mpsc::SyncSender<()>>,
            release_rx: Option<std::sync::mpsc::Receiver<()>>,
        }

        impl Iterator for BlockingIter {
            type Item = Sample;

            fn next(&mut self) -> Option<Self::Item> {
                match self.stage {
                    0 => {
                        self.stage = 1;
                        Some(Sample {
                            kind: registry::Kind::Counter,
                            name: "slow_before".to_owned(),
                            labels: Vec::new(),
                            value: 1.0,
                        })
                    }
                    1 => {
                        self.stage = 2;
                        if let Some(tx) = self.entered_tx.take() {
                            let _ = tx.send(());
                        }
                        if let Some(rx) = self.release_rx.take() {
                            let _ = rx.recv();
                        }
                        Some(Sample {
                            kind: registry::Kind::Counter,
                            name: "slow_after".to_owned(),
                            labels: Vec::new(),
                            value: 2.0,
                        })
                    }
                    _ => None,
                }
            }
        }

        let store = Arc::new(Store::new());
        let (entered_tx, entered_rx) = std::sync::mpsc::sync_channel(1);
        let (release_tx, release_rx) = std::sync::mpsc::sync_channel(1);

        let slow_store = Arc::clone(&store);
        let slow_writer = std::thread::spawn(move || {
            slow_store.write(BlockingIter {
                stage: 0,
                entered_tx: Some(entered_tx),
                release_rx: Some(release_rx),
            });
        });
        // Wait until the slow writer has pushed one sample and is parked inside `Iterator::next`.
        entered_rx.recv().unwrap();

        // Foreground writer and `take()` must complete immediately while the slow writer is parked.
        let fast_store = Arc::clone(&store);
        let (fast_tx, fast_rx) = std::sync::mpsc::sync_channel(1);
        let fast_thread = std::thread::spawn(move || {
            fast_store.write([Sample {
                kind: registry::Kind::Counter,
                name: "fast_step".to_owned(),
                labels: Vec::new(),
                value: 3.0,
            }]);
            let drained = fast_store.take();
            fast_tx.send(drained).unwrap();
        });
        let first_batch = fast_rx
            .recv_timeout(Duration::from_secs(2))
            .expect("foreground Store::write and Store::take must never block on another writer");
        fast_thread.join().unwrap();

        let first_names: Vec<&str> = first_batch.iter().map(|s| s.name.as_str()).collect();
        assert!(first_names.contains(&"slow_before"));
        assert!(first_names.contains(&"fast_step"));

        // Release the slow writer and verify its trailing sample lands cleanly on the next `take()`.
        release_tx.send(()).unwrap();
        slow_writer.join().unwrap();
        let second_batch = store.take();
        assert_eq!(second_batch.len(), 1);
        assert_eq!(second_batch[0].name, "slow_after");
    }

    /// Concurrent `Store::feed` RCU updates and wait-free `Series` reads observe consistent
    /// snapshots without blocking or losing earlier buckets.
    #[test]
    fn concurrent_feed_and_window_reads_stay_wait_free_and_consistent() {
        let store = Arc::new(Store::new());
        let now = registry::clock::now();
        let base_ts = nanos(now) - 5 * SECOND;

        let writers: Vec<_> = (0..4)
            .map(|w| {
                let store = Arc::clone(&store);
                std::thread::spawn(move || {
                    for i in 0..16_i64 {
                        let name = format!("series_{w}");
                        store.feed(
                            wire::Series {
                                id: 0,
                                metrics: vec![counter(&name, &[(base_ts + i * 1_000, 1.0)])],
                            },
                            now,
                        );
                    }
                })
            })
            .collect();

        let reader_store = Arc::clone(&store);
        let reader = std::thread::spawn(move || {
            for _ in 0..64 {
                for w in 0..4 {
                    let sum = reader_store.sum(&format!("series_{w}"), Duration::from_secs(60));
                    assert!(sum.is_finite() && sum >= 0.0);
                }
            }
        });

        for handle in writers {
            handle.join().unwrap();
        }
        reader.join().unwrap();

        for w in 0..4 {
            assert_eq!(
                store.sum(&format!("series_{w}"), Duration::from_secs(60)),
                16.0
            );
        }
    }
}

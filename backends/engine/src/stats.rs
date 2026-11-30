//! What every package of the engine process reads and writes of the deployment's metrics
//! (`evoserve::stats`): the deployment's time series, which the leader daemon hands the process
//! ([`feed`]), and the metrics its packages write, which leave with the next statistics of a
//! scheduler ([`take`]) for the daemon's observation store.
//!
//! Every host of the process lends a package the same services through one object table
//! ([`objects`]): the base's clock, the log, outbound connections, and these.

use std::collections::{BTreeMap, HashMap};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock, RwLock};
use std::time::Duration;

use proto::request::wire;
use proto::series::{Instrument, Value, Window};
use registry::{Objects, Sample};
use service::lock;

/// How long the process keeps a bucket of a series after it began: a reading of a longer window
/// reads the buckets of its last `RETENTION`.
pub(crate) const RETENTION: Duration = Duration::from_secs(15 * 60);

/// The most metric values the process holds for the daemon between two reports: a value written
/// beyond it is dropped and counted in the log, so a process whose schedulers report nothing
/// holds bounded memory.
const WRITTEN: usize = 1 << 16;

/// One metric's buckets, by start (nanoseconds since the UNIX epoch).
struct Metric {
    instrument: Instrument,
    buckets: BTreeMap<i64, Value>,
}

/// The deployment's time series as the leader daemon last handed them: each metric's buckets,
/// every label set and revision combined, as the observation store's `Series::window` combines
/// them.
#[derive(Default)]
pub(crate) struct Store {
    metrics: RwLock<HashMap<String, Metric>>,
}

impl Store {
    /// Takes the buckets of `series`, each replacing the one held of its metric and start, and
    /// drops every bucket that began more than [`RETENTION`] before `now` (nanoseconds since the
    /// UNIX epoch).
    pub(crate) fn feed(&self, series: wire::Series, now: u64) {
        let horizon = nanos(now).saturating_sub(nanos_of(RETENTION));
        let mut metrics = self
            .metrics
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);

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

    /// The buckets of `name` that began within the last `span` before `now` (nanoseconds since
    /// the UNIX epoch): the empty window of no instrument when the store holds none.
    fn window(&self, name: &str, span: Duration, now: u64) -> Window {
        let start = nanos(now).saturating_sub(nanos_of(span));
        let metrics = self
            .metrics
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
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

/// The process's store of the deployment's series.
pub(crate) fn store() -> &'static Arc<Store> {
    static STORE: OnceLock<Arc<Store>> = OnceLock::new();
    STORE.get_or_init(Arc::default)
}

/// Takes the buckets the leader daemon handed the process (`EngineCommand::series`).
pub(crate) fn feed(series: wire::Series) {
    store().feed(series, registry::clock::now());
}

/// The metric values the process's packages wrote since the last [`take`], in the order written.
fn written() -> &'static Mutex<Vec<Sample>> {
    static WRITTEN: OnceLock<Mutex<Vec<Sample>>> = OnceLock::new();
    WRITTEN.get_or_init(Mutex::default)
}

/// Holds `samples`, written by the process's packages, for the next report; a value beyond
/// [`WRITTEN`] is dropped, counted ([`VALUES_DROPPED`]).
pub(crate) fn write(samples: impl IntoIterator<Item = Sample>) {
    let mut written = lock(written());
    let mut dropped = 0u64;
    for sample in samples {
        if written.len() < WRITTEN {
            written.push(sample);
        } else {
            dropped += 1;
        }
    }
    drop(written);
    VALUES_DROPPED.add(dropped);
}

/// Holds `samples`, what the probes wrote observing requests' spans (`Handler::respond`), for the
/// next report, beyond [`WRITTEN`] too: each request's observations reach the daemon once. They
/// are bounded by the requests a scheduler serves, whose reports take them every period.
pub(crate) fn write_requests(samples: impl IntoIterator<Item = Sample>) {
    lock(written()).extend(samples);
}

/// The metric values the process's packages wrote since the last take, with what the process
/// dropped of its observations since then ([`Dropped`]), as counters.
pub(crate) fn take() -> Vec<Sample> {
    let mut taken = std::mem::take(&mut *lock(written()));
    taken.extend(
        [&SPANS_DROPPED, &VALUES_DROPPED]
            .into_iter()
            .filter_map(Dropped::sample),
    );
    taken
}

/// How long the log goes without a line about a kind of drop: one line states every drop of its
/// period.
const DROPS_LOGGED: Duration = Duration::from_secs(10);

/// The probe spans the process dropped: step spans beyond the probe thread's step lane
/// (`crate::probes`), and spans closed before a probe runtime loaded.
pub(crate) static SPANS_DROPPED: Dropped = Dropped::new(
    "evoserve_probe_spans_dropped_total",
    "the probe thread is behind: probe spans were dropped",
);

/// The metric values the process dropped: values written beyond [`WRITTEN`] while no report
/// took them.
pub(crate) static VALUES_DROPPED: Dropped = Dropped::new(
    "evoserve_metric_values_dropped_total",
    "no report took the packages' metrics: metric values were dropped",
);

/// Observations the process dropped by design, which nothing loses silently: each is counted,
/// leaves as a counter with the next report ([`take`]), and is stated in the log as a warning, one
/// line per [`DROPS_LOGGED`] at most.
pub(crate) struct Dropped {
    /// The counter's name.
    name: &'static str,
    /// The log line's message.
    message: &'static str,
    /// Dropped since the last report took them.
    unreported: AtomicU64,
    /// Dropped since the last log line.
    unlogged: AtomicU64,
    /// When the last line was logged, nanoseconds since the UNIX epoch; 0 before the first.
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
    /// [`DROPS_LOGGED`] old.
    pub(crate) fn add(&self, count: u64) {
        if count == 0 {
            return;
        }
        self.unreported.fetch_add(count, Ordering::Relaxed);
        self.unlogged.fetch_add(count, Ordering::Relaxed);

        let now = registry::clock::now();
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

/// The sink of every host of the process but the probes', whose values [`write`] holds.
pub(crate) struct Written;

impl registry::Sink for Written {
    fn write(&self, sample: Sample) {
        write([sample]);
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

/// The object table every host of the process builds on ([`registry::Objects::new`]): its
/// packages read the series of [`store`], write their metrics for the next report, and dial
/// through the process's link to its daemon ([`egress`]).
pub(crate) fn objects() -> Objects {
    Objects::new(
        Arc::clone(store()) as Arc<dyn registry::Series>,
        Arc::new(Written),
        egress(),
    )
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
}

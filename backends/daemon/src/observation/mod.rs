//! The observation store of a deployment: the leader daemon's in-memory time-series and event
//! backend.
//!
//! - `stats`: time-bucketed counters, gauges, and histograms keyed by `(name, labels, revision)`,
//!   aged through fine buckets, coarse buckets, and per-revision retired summaries.
//! - `events`: bounded ring of structured events (`request`, `revision`, `process`, `span`,
//!   `log`).
//!
//! SQL querying (`/admin/query`), Prometheus exposition (`/metrics`), and OTLP pushing live in
//! external wasm packages (`packages/sql-query`, `packages/telemetry`) reading snapshots from
//! this store; the daemon itself links no DataFusion, Arrow, OpenTelemetry, or wasm runtime.

mod core;
mod cursor;
mod events;
pub(crate) mod format;
pub(crate) mod log;
pub(crate) mod record;
pub(crate) mod spans;
mod stats;
mod view;

#[cfg(test)]
mod tests;

use std::fmt;
use std::sync::Arc;
use std::time::SystemTime;

use serde::Serialize;

pub use self::core::{Clock, SUBMITTER, System, WRITER};
pub use self::cursor::Cursor;
pub use self::events::{Event, Fields, Kind};
pub use self::stats::{Error, Instrument, Labels, Retention, Tier};
pub use self::view::{Events, Series, Stats, Window};
pub use proto::histogram::Histogram;

use self::core::{Core, nanos};

/// The observation store: a handle that clones to share one store.
#[derive(Clone)]
pub struct Store {
    core: Arc<Core>,
}

impl fmt::Debug for Store {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Store")
            .field("core", &self.core)
            .finish_non_exhaustive()
    }
}

impl Store {
    /// An empty store reading time from `clock`; fails if the retention is inconsistent.
    pub fn new(clock: Arc<dyn Clock>, retention: Retention) -> Result<Self, Error> {
        Ok(Self {
            core: Arc::new(Core::new(clock, retention)?),
        })
    }

    /// The store's current time.
    pub fn now(&self) -> SystemTime {
        self.core.now()
    }

    fn check(name: &str, value: f64) -> Result<(), Error> {
        if value.is_finite() {
            Ok(())
        } else {
            Err(Error::Value {
                name: name.to_owned(),
                value,
            })
        }
    }

    /// Adds `delta` (finite, not negative) to a counter.
    pub fn add(&self, name: &str, labels: &Labels, revision: u64, delta: f64) -> Result<(), Error> {
        Self::check(name, delta)?;
        if delta < 0.0 {
            return Err(Error::Value {
                name: name.to_owned(),
                value: delta,
            });
        }
        self.core.record(
            name,
            labels,
            revision,
            Instrument::Counter,
            stats::Value::Number(delta),
        )
    }

    /// Records a gauge's reading.
    pub fn set(&self, name: &str, labels: &Labels, revision: u64, value: f64) -> Result<(), Error> {
        Self::check(name, value)?;
        self.core.record(
            name,
            labels,
            revision,
            Instrument::Gauge,
            stats::Value::Number(value),
        )
    }

    /// Records one observation of a histogram.
    pub fn observe(
        &self,
        name: &str,
        labels: &Labels,
        revision: u64,
        value: f64,
    ) -> Result<(), Error> {
        Self::check(name, value)?;
        let mut histogram = Histogram::new();
        histogram.observe(value);
        self.core.record(
            name,
            labels,
            revision,
            Instrument::Histogram,
            stats::Value::Histogram(histogram),
        )
    }

    /// Records the observations of a histogram a report aggregated.
    pub fn merge(
        &self,
        name: &str,
        labels: &Labels,
        revision: u64,
        histogram: &Histogram,
    ) -> Result<(), Error> {
        Self::check(name, histogram.sum())?;
        if histogram.count() == 0 {
            return Ok(());
        }
        self.core.record(
            name,
            labels,
            revision,
            Instrument::Histogram,
            stats::Value::Histogram(histogram.clone()),
        )
    }

    /// Records a batch of counter observations lock-free with a single timestamp read.
    pub fn record_counters_batch(
        &self,
        name: &str,
        revision: u64,
        entries: &[(Labels, f64)],
    ) -> Result<(), Error> {
        self.core.record_counters_batch(name, revision, entries)
    }

    /// Records a batch of mixed-instrument observations lock-free with a single timestamp read.
    pub(crate) fn record_batch<'a>(
        &self,
        revision: u64,
        entries: impl IntoIterator<Item = (&'a str, Labels, Instrument, stats::Value)>,
    ) -> Result<(), Error> {
        self.core.record_batch(revision, entries)
    }

    /// Records a counter delta into historical time buckets only (when a local engine's
    /// [`service::AtomicPage`] is already the live `/metrics` source of truth).
    pub(super) fn record_history_counter(
        &self,
        name: &str,
        labels: &Labels,
        revision: u64,
        delta: f64,
    ) -> Result<(), Error> {
        Self::check(name, delta)?;
        if delta < 0.0 {
            return Err(Error::Value {
                name: name.to_owned(),
                value: delta,
            });
        }
        self.core
            .record_history_counter(name, labels, revision, delta)
    }

    /// Attaches a local scheduler's shared-memory [`service::AtomicPage`] for wait-free `/metrics`
    /// overlays.
    pub(super) fn attach_live_page(
        &self,
        target_id: u64,
        at: (u32, u32),
        page: Arc<service::AtomicPage>,
        pre_attach: [u64; core::LIVE_COUNTER_COUNT],
        revision: u64,
    ) {
        self.core
            .attach_live_page(target_id, at, page, pre_attach, revision);
    }

    /// Returns whether `target_id` currently owns an attached [`service::AtomicPage`] on `at`,
    /// advancing its tracked revision when present.
    pub(super) fn touch_live_page(&self, target_id: u64, at: (u32, u32), revision: u64) -> bool {
        self.core.touch_live_page(target_id, at, revision)
    }

    /// Updates remote-peer gauge contributions on `at` for mixed local+remote switchovers.
    pub(super) fn set_remote_gauges(
        &self,
        at: (u32, u32),
        running: u64,
        waiting: u64,
        in_flight: u64,
    ) {
        self.core.set_remote_gauges(at, running, waiting, in_flight);
    }

    /// Atomically detaches all [`service::AtomicPage`]s owned by `target_id`, carrying final
    /// counter totals forward on any scheduler in `surviving`.
    pub(super) fn detach_live_pages(
        &self,
        target_id: u64,
        surviving: &std::collections::BTreeSet<(u32, u32)>,
    ) {
        self.core.detach_live_pages(target_id, surviving);
    }

    /// Wait-free lookup of a metric's registered [`Instrument`] (`None` before its first write).
    pub(super) fn instrument(&self, name: &str) -> Option<Instrument> {
        self.core.instrument(name)
    }

    /// Drops retired counter carries on `at` once the last target on `at` retires.
    pub(super) fn clear_retired_live_counters(&self, at: (u32, u32)) {
        self.core.clear_retired_live_counters(at);
    }

    /// Appends an event recorded now and returns its id.
    pub fn append(&self, kind: Kind, labels: Labels, fields: Fields, revision: u64) -> u64 {
        self.core.append(kind, labels, fields, revision)
    }

    /// Marks stale every series of the metric `name` whose labels `matches` admits and that was
    /// last written before `before`: it leaves the Prometheus exposition
    /// ([`Self::prometheus_snapshot_json`]) until it is written again, and its history stays.
    /// What ended, a gauge's series a sample no longer states or the series of an engine that
    /// ended, is marked stale so that `/metrics` states only what stands.
    pub fn mark_stale(&self, name: &str, before: SystemTime, matches: impl Fn(&Labels) -> bool) {
        self.core.mark_stale(name, nanos(before), matches);
    }

    /// Drops the per-revision summaries of `revision`.
    pub fn forget(&self, revision: u64) {
        self.core.forget(revision);
    }

    /// Sets the span source for reading distributed spans from serving processes.
    pub(crate) fn read_spans(&self, source: Option<Arc<dyn spans::Source>>) {
        self.core.read_spans(source);
    }

    /// The `stats` view.
    pub fn stats(&self) -> Stats {
        Stats::new(Arc::clone(&self.core))
    }

    /// The `events` view.
    pub fn events(&self) -> Events {
        Events::new(Arc::clone(&self.core))
    }

    /// The width of the fine buckets, in nanoseconds.
    #[cfg(test)]
    pub(crate) fn fine_width(&self) -> i64 {
        self.core.fine_width()
    }

    /// The fine buckets of every series lying within `[from, to)` (nanoseconds since Unix epoch).
    #[cfg(test)]
    pub(crate) fn points(&self, from: i64, to: i64) -> Vec<stats::Point> {
        let now = nanos(self.now());
        self.core.read_stats(now, |table| table.fine(from, to))
    }

    /// The events appended after `after`, oldest first, at most `limit` of them.
    pub fn events_after(&self, after: u64, limit: usize) -> Vec<Event> {
        self.events_of(&[], after, limit)
    }

    /// The events of `kinds` (every kind when empty) appended after `after`, oldest first, at
    /// most `limit` of them: the bound counts the kinds read alone, so events of other kinds never
    /// crowd out the ones read.
    pub(crate) fn events_of(&self, kinds: &[String], after: u64, limit: usize) -> Vec<Event> {
        self.core.read_events(|table| {
            table
                .after(after)
                .filter(|event| kinds.is_empty() || kinds.iter().any(|k| k == event.kind.as_str()))
                .take(limit)
                .cloned()
                .collect()
        })
    }

    /// The id of the last appended event, which changes with each append: what a subscription
    /// to the events waits on between two batches.
    pub fn subscribe(&self) -> tokio::sync::watch::Receiver<u64> {
        self.core.appended()
    }

    /// Where a subscription that resumes after the event `after` (`Last-Event-ID`) reads from:
    /// after it when this store issued it; else, for an id another image of the daemon issued or
    /// none at all, from the oldest event the store keeps (0).
    pub fn position(&self, after: u64) -> u64 {
        self.core.read_events(|table| table.position(after))
    }

    /// The next batch of a subscription to the events of the kinds `kinds` (every kind when
    /// empty): the events appended after `after`, at most `limit` of them, oldest first. `None`
    /// when none was appended after `after`.
    pub fn batch_after(&self, kinds: &[String], after: u64, limit: usize) -> Option<Batch> {
        let events = self.events_after(after, limit.max(1));
        let last = events.last()?.id;
        let events: Vec<Event> = events
            .into_iter()
            .filter(|event| kinds.is_empty() || kinds.iter().any(|k| k == event.kind.as_str()))
            .collect();
        let rows = (!events.is_empty()).then(|| Self::encode_event_rows(events));

        Some(Batch { last, rows })
    }

    /// Serializes a compact Prometheus snapshot of `stats` with one pre-folded row per
    /// `(name, labels)` series wait-free in O(series) time, combining lock-free live series with
    /// active local scheduler [`service::AtomicPage`] counters while matching
    /// `packages/telemetry`'s JSON schema identically.
    pub fn prometheus_snapshot_json(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(64 * 1024);
        out.push(b'[');
        let mut first = true;
        self.core
            .visit_prometheus_rows(|name, inst, labels, revision, bucket| {
                write_stat_row_json(&mut out, &mut first, name, inst, labels, revision, bucket);
            });
        out.push(b']');
        out
    }

    /// A cursor over the rows of `table` that `filter` admits, which reads them a bounded batch
    /// at a time ([`Cursor::fetch`]): over `stats`, the rows of the series the metrics `filter`
    /// names (every metric when empty) hold now, as [`write_stat_row_json`] writes a row; over
    /// `events`, the events of the kinds `filter` names (every kind when empty) appended up to now
    /// and the spans the deployment's processes hold now when those kinds admit spans, as
    /// [`event_row`] states a row; over `metrics`, the series the deployment
    /// exports at `/metrics`, as [`Self::prometheus_snapshot_json`] states them (`filter` unread).
    ///
    /// # Errors
    ///
    /// For a table the store does not hold.
    pub async fn cursor(&self, table: &str, filter: &[String]) -> Result<Cursor, String> {
        match table {
            "stats" => {
                let names = (!filter.is_empty()).then_some(filter);
                Ok(Cursor::stats(
                    Arc::clone(&self.core),
                    self.core.stats_series(names),
                ))
            }
            "events" => {
                let until = self.core.last_event();
                let spans = if filter.is_empty() || filter.iter().any(|kind| kind == "span") {
                    self.core.spans().await
                } else {
                    Vec::new()
                };
                Ok(Cursor::events(
                    Arc::clone(&self.core),
                    filter.to_vec(),
                    until,
                    spans,
                ))
            }
            "metrics" => Ok(Cursor::metrics(Arc::clone(&self.core))),
            other => Err(format!(
                "the observation store holds no table `{other}` (`stats`, `events` or `metrics`)"
            )),
        }
    }

    /// The JSON array of `events`' rows ([`event_row`]); `events` holds only rows to read.
    fn encode_event_rows(events: Vec<Event>) -> Vec<u8> {
        let rows: Vec<serde_json::Value> = events.into_iter().map(event_row).collect();
        serde_json::to_vec(&rows).unwrap_or_else(|_| b"[]".to_vec())
    }
}

/// One batch of the events a subscription reads ([`Store::batch_after`]).
#[derive(Clone, Debug, PartialEq)]
pub struct Batch {
    /// The id of the batch's last event, whatever its kind: the next batch reads after it.
    pub last: u64,
    /// The JSON rows of the batch's events of the subscription's kinds, as
    /// [`event_row`] states each; `None` when none is of them.
    pub rows: Option<Vec<u8>>,
}

/// One `events` row as the store's readers take it (`sql_query::EventRow`): every field as text,
/// as `admin.py`'s JSON-decoded field convention reads it (a value that is not a string is its
/// JSON text).
pub(super) fn event_row(event: Event) -> serde_json::Value {
    let fields: std::collections::BTreeMap<String, String> = event
        .fields
        .into_iter()
        .map(|(key, value)| {
            let text = match value {
                serde_json::Value::String(s) => s,
                other => other.to_string(),
            };
            (key, text)
        })
        .collect();
    serde_json::json!({
        "id": event.id,
        "time": nanos(event.time),
        "kind": event.kind.as_str(),
        "labels": event.labels,
        "fields": fields,
        "revision": event.revision,
    })
}

#[derive(Serialize)]
struct StatBucketJson {
    lower: f64,
    upper: f64,
    count: u64,
}

#[derive(Serialize)]
struct StatHistogramJson {
    count: u64,
    sum: f64,
    min: Option<f64>,
    max: Option<f64>,
    scale: i32,
    zero_count: u64,
    positive_offset: i32,
    positive_counts: Vec<u64>,
    negative_offset: i32,
    negative_counts: Vec<u64>,
    buckets: Vec<StatBucketJson>,
}

#[derive(Serialize)]
struct StatRowJson<'a> {
    time: i64,
    end_ns: i64,
    name: &'a str,
    instrument: &'static str,
    labels: &'a Labels,
    value: f64,
    histogram: Option<StatHistogramJson>,
    revision: u64,
}

/// Streams one observation stat row directly as JSON without building intermediate
/// `serde_json::Value` trees while holding the stats table lock.
pub(super) fn write_stat_row_json(
    out: &mut Vec<u8>,
    first: &mut bool,
    name: &str,
    inst: Instrument,
    labels: &Labels,
    revision: u64,
    bucket: &stats::Bucket,
) {
    let instrument = match inst {
        Instrument::Counter => "counter",
        Instrument::Gauge => "gauge",
        Instrument::Histogram => "histogram",
    };
    let histogram = bucket.value.histogram().map(|h| {
        let exp = h.exponential();
        let buckets = h
            .buckets()
            .map(|(lower, upper, count)| StatBucketJson {
                lower,
                upper,
                count,
            })
            .collect();
        StatHistogramJson {
            count: h.count(),
            sum: h.sum(),
            min: h.min(),
            max: h.max(),
            scale: proto::histogram::EXPONENTIAL_SCALE,
            zero_count: exp.zero_count,
            positive_offset: exp.positive.0,
            positive_counts: exp.positive.1,
            negative_offset: exp.negative.0,
            negative_counts: exp.negative.1,
            buckets,
        }
    });
    let row = StatRowJson {
        time: bucket.start,
        end_ns: bucket.start.saturating_add(1_000_000_000),
        name,
        instrument,
        labels,
        value: bucket.value.number(),
        histogram,
        revision,
    };
    if !*first {
        out.push(b',');
    }
    *first = false;
    let _ = serde_json::to_writer(out, &row);
}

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
use std::time::{Duration, SystemTime};

use serde::Serialize;

pub use self::core::{Clock, ExportPolicy, SUBMITTER, System, WRITER};
pub use self::cursor::Cursor;
pub use self::events::{Event, Fields, Kind};
pub use self::stats::{Error, Instrument, Labels, Retention, Tier};
pub use self::view::{Events, Series, Stats, Window};
pub use proto::histogram::Histogram;

use self::core::{Core, ROOT_TARGET, nanos};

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

    /// Declares a metric's instrument and `/metrics` [`ExportPolicy`].
    pub fn register_metric(
        &self,
        name: &str,
        instrument: Instrument,
        export: ExportPolicy,
    ) -> Result<(), Error> {
        self.core.register_metric(name, instrument, export)
    }

    /// Adds `delta` (finite, not negative) to a counter on the deployment root target.
    pub fn add(&self, name: &str, labels: &Labels, revision: u64, delta: f64) -> Result<(), Error> {
        self.add_for(ROOT_TARGET, name, labels, revision, delta)
    }

    pub(super) fn add_for(
        &self,
        target_id: u64,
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
        self.core.record_for(
            target_id,
            name,
            labels,
            revision,
            Instrument::Counter,
            stats::Value::Number(delta),
        )
    }

    /// Records a gauge's reading on the deployment root target.
    pub fn set(&self, name: &str, labels: &Labels, revision: u64, value: f64) -> Result<(), Error> {
        self.set_for(ROOT_TARGET, name, labels, revision, value)
    }

    pub(super) fn set_for(
        &self,
        target_id: u64,
        name: &str,
        labels: &Labels,
        revision: u64,
        value: f64,
    ) -> Result<(), Error> {
        Self::check(name, value)?;
        self.core.record_for(
            target_id,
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
        self.core.record_for(
            ROOT_TARGET,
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
        self.core.record_for(
            ROOT_TARGET,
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
        self.record_counters_batch_for(ROOT_TARGET, name, revision, entries)
    }

    pub(super) fn record_counters_batch_for(
        &self,
        target_id: u64,
        name: &str,
        revision: u64,
        entries: &[(Labels, f64)],
    ) -> Result<(), Error> {
        self.core
            .record_counters_batch_for(target_id, name, revision, entries)
    }

    pub(super) fn note_expert_layer_width(&self, layer: &str, width: usize) {
        self.core.note_expert_layer_width(layer, width);
    }

    /// Records a batch of mixed-instrument observations lock-free with a single timestamp read.
    pub(crate) fn record_batch_for<'a>(
        &self,
        target_id: u64,
        revision: u64,
        entries: impl IntoIterator<Item = (&'a str, Labels, Instrument, stats::Value)>,
    ) -> Result<(), Error> {
        self.core.record_batch_for(target_id, revision, entries)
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

    /// Attaches a local scheduler's shared-memory [`service::AtomicPage`] to `target_id` under
    /// `(replica, scheduler, epoch)`.
    pub(super) fn attach_live_page(
        &self,
        target_id: u64,
        key: (u32, u32, u64),
        page: Arc<service::AtomicPage>,
        revision: u64,
    ) {
        self.core.attach_live_page(target_id, key, page, revision);
    }

    /// Updates live scheduler occupancy and returns `(has_live_page, delta_steps)`.
    fn update_scheduler_state(
        &self,
        target_id: u64,
        key: (u32, u32, u64),
        reading: core::SchedulerReading,
    ) -> (bool, u64) {
        self.core.update_scheduler_state(target_id, key, reading)
    }

    /// Wait-free snapshot of active scheduler occupancy `(running, waiting, average_cache_usage)`.
    pub(super) fn scheduler_occupancy_summary(&self) -> (u64, u64, f64) {
        self.core.scheduler_occupancy_summary()
    }

    /// Atomically retires an engine target partition, removing its gauges, attached `AtomicPage`s,
    /// and scheduler occupancy immediately while folding its cumulative counters into the
    /// deployment-owned offsets regardless of whether any other engine target remains live.
    pub(super) fn retire_target(&self, target_id: u64) {
        self.core.retire_target(target_id);
    }

    /// Appends an event recorded now and returns its id.
    pub fn append(&self, kind: Kind, labels: Labels, fields: Fields, revision: u64) -> u64 {
        self.core.append(kind, labels, fields, revision)
    }

    /// Clears the current value of every series of `name` whose labels satisfy `matches` until it
    /// is written again, keeping historical buckets intact.
    pub fn expire(&self, name: &str, matches: impl Fn(&Labels) -> bool) {
        self.core.expire(name, matches);
    }

    /// Non-blocking gauge expiration for lock-held callers: expires live series and enqueues
    /// historical expiration without locking `stats`, returning overflow `(gauges, cutoff_ns)` only
    /// when the bounded history channel is full so callers can finish outside their lock via
    /// [`Self::mark_stale_gauges_history`].
    pub(crate) fn expire_gauges_nonblocking(&self, names: &[String]) -> Option<(Vec<String>, i64)> {
        self.core.expire_gauges_nonblocking(names)
    }

    /// Completes an overflow fallback returned by [`Self::expire_gauges_nonblocking`].
    pub(crate) fn mark_stale_gauges_history(&self, names: &[String], before: i64) {
        self.core.mark_stale_gauges_history(names, before);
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

    /// Sets the span reader for collecting distributed spans from serving processes.
    pub(crate) fn read_spans(&self, reader: Option<spans::Reader>) {
        self.core.read_spans(reader);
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

    /// The width of the fine buckets as a [`Duration`].
    pub(crate) fn fine_width_duration(&self) -> Duration {
        Duration::from_nanos(u64::try_from(self.core.fine_width()).unwrap_or(1_000_000_000))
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
        let mut writer = StatJsonWriter::new(&mut out);
        self.core
            .visit_prometheus_rows(|name, inst, labels, revision, bucket, end_ns| {
                writer.push(name, inst, labels, revision, bucket, end_ns);
            });
        out.push(b']');
        out
    }

    /// A cursor over the rows of `table` that `filter` admits, which reads them a bounded batch
    /// at a time ([`Cursor::fetch`]): over `stats`, the rows of the series the metrics `filter`
    /// names (every metric when empty) hold now, as [`StatJsonWriter::push`] writes a row; over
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

/// Streaming JSON writer for observation stat rows, avoiding intermediate `serde_json::Value`
/// trees while holding table locks.
pub(super) struct StatJsonWriter<'a> {
    out: &'a mut Vec<u8>,
    first: bool,
}

impl<'a> StatJsonWriter<'a> {
    pub(super) fn new(out: &'a mut Vec<u8>) -> Self {
        Self { out, first: true }
    }

    pub(super) fn push(
        &mut self,
        name: &str,
        inst: Instrument,
        labels: &Labels,
        revision: u64,
        bucket: &stats::Bucket,
        end_ns: i64,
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
            end_ns,
            name,
            instrument,
            labels,
            value: bucket.value.number(),
            histogram,
            revision,
        };
        if !self.first {
            self.out.push(b',');
        }
        self.first = false;
        let _ = serde_json::to_writer(&mut *self.out, &row);
    }
}

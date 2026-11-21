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

pub use self::core::{Clock, SUBMITTER, System, WRITER};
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

    /// Appends an event recorded now and returns its id.
    pub fn append(&self, kind: Kind, labels: Labels, fields: Fields, revision: u64) -> u64 {
        self.core.append(kind, labels, fields, revision)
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
        self.core
            .read_events(|table| table.after(after).take(limit).cloned().collect())
    }

    /// Serializes a compact Prometheus snapshot of `stats` with one pre-folded row per
    /// `(name, labels)` series in O(series) time, avoiding scanning historical time buckets
    /// on `/metrics` scrapes while matching `packages/telemetry`'s JSON schema identically.
    pub fn prometheus_snapshot_json(&self) -> Vec<u8> {
        let now = nanos(self.now());
        let mut rows = Vec::new();
        self.core.read_stats(now, |table| {
            table.prometheus_rows(|name, inst, labels, revision, bucket| {
                let instrument = match inst {
                    Instrument::Counter => "counter",
                    Instrument::Gauge => "gauge",
                    Instrument::Histogram => "histogram",
                };
                let histogram = bucket.value.histogram().map(|h| {
                    let exp = h.exponential();
                    let buckets: Vec<serde_json::Value> = h
                        .buckets()
                        .map(|(lower, upper, count)| {
                            serde_json::json!({ "lower": lower, "upper": upper, "count": count })
                        })
                        .collect();
                    serde_json::json!({
                        "count": h.count(),
                        "sum": h.sum(),
                        "min": h.min(),
                        "max": h.max(),
                        "scale": proto::histogram::EXPONENTIAL_SCALE,
                        "zero_count": exp.zero_count,
                        "positive_offset": exp.positive.0,
                        "positive_counts": exp.positive.1,
                        "negative_offset": exp.negative.0,
                        "negative_counts": exp.negative.1,
                        "buckets": buckets,
                    })
                });
                rows.push(serde_json::json!({
                    "time": bucket.start,
                    "end_ns": bucket.start.saturating_add(1_000_000_000),
                    "name": name,
                    "instrument": instrument,
                    "labels": labels,
                    "value": bucket.value.number(),
                    "histogram": histogram,
                    "revision": revision,
                }));
            });
        });
        serde_json::to_vec(&rows).unwrap_or_else(|_| b"[]".to_vec())
    }

    /// Serializes a JSON array snapshot of `stats` rows (optionally filtered by metric `names`)
    /// matching the schema consumed by `packages/sql-query` and `packages/telemetry`.
    pub fn stats_snapshot_json(&self, names: &[String]) -> Vec<u8> {
        let now = nanos(self.now());
        let filter = (!names.is_empty()).then_some(names);
        let mut rows = Vec::new();
        self.core.read_stats(now, |table| {
            table.rows(filter, now, |row| {
                let instrument = table
                    .instrument(row.name)
                    .map_or("gauge", |inst| match inst {
                        Instrument::Counter => "counter",
                        Instrument::Gauge => "gauge",
                        Instrument::Histogram => "histogram",
                    });
                let histogram = row.bucket.value.histogram().map(|h| {
                    let exp = h.exponential();
                    let buckets: Vec<serde_json::Value> = h
                        .buckets()
                        .map(|(lower, upper, count)| {
                            serde_json::json!({ "lower": lower, "upper": upper, "count": count })
                        })
                        .collect();
                    serde_json::json!({
                        "count": h.count(),
                        "sum": h.sum(),
                        "min": h.min(),
                        "max": h.max(),
                        "scale": proto::histogram::EXPONENTIAL_SCALE,
                        "zero_count": exp.zero_count,
                        "positive_offset": exp.positive.0,
                        "positive_counts": exp.positive.1,
                        "negative_offset": exp.negative.0,
                        "negative_counts": exp.negative.1,
                        "buckets": buckets,
                    })
                });
                rows.push(serde_json::json!({
                    "time": row.bucket.start,
                    "end_ns": row.bucket.start.saturating_add(1_000_000_000),
                    "name": row.name,
                    "instrument": instrument,
                    "labels": row.labels,
                    "value": row.bucket.value.number(),
                    "histogram": histogram,
                    "revision": row.revision,
                }));
            });
        });
        serde_json::to_vec(&rows).unwrap_or_else(|_| b"[]".to_vec())
    }

    /// Serializes a JSON array snapshot of `events` appended after `after` (optionally filtered
    /// by event `kinds`), up to `limit` rows, matching `packages/sql-query` and
    /// `packages/telemetry`.
    pub fn events_snapshot_json(&self, kinds: &[String], after: u64, limit: usize) -> Vec<u8> {
        let events = self.events_after(after, limit.max(1));
        Self::encode_event_rows(events, kinds)
    }

    /// Serializes a JSON array snapshot of `events` plus on-demand distributed `span` events
    /// (fetched from the configured span source only when `kinds` is empty or includes `"span"`).
    pub async fn events_with_spans_snapshot_json(
        &self,
        kinds: &[String],
        after: u64,
        limit: usize,
    ) -> Vec<u8> {
        let mut events = self.events_after(after, limit.max(1));
        let wants_spans = kinds.is_empty() || kinds.iter().any(|k| k == "span");
        if wants_spans {
            events.extend(self.core.spans().await);
        }
        Self::encode_event_rows(events, kinds)
    }

    fn encode_event_rows(events: Vec<Event>, kinds: &[String]) -> Vec<u8> {
        let rows: Vec<serde_json::Value> = events
            .into_iter()
            .filter(|event| kinds.is_empty() || kinds.iter().any(|k| k == event.kind.as_str()))
            .map(|event| {
                // Serialize every event field as text so the schema matches `sql_query::EventRow`
                // and `admin.py`'s JSON-decoded field convention (non-string values become their
                // JSON text representation).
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
            })
            .collect();
        serde_json::to_vec(&rows).unwrap_or_else(|_| b"[]".to_vec())
    }
}

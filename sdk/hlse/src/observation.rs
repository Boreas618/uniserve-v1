//! The rows of the deployment's observation store, as the base lends them to packages
//! ([`crate::base::observation_stats`], [`crate::base::fetch_stats`],
//! [`crate::base::observation_events`]): JSON arrays of the two tables' rows, which the leader
//! daemon writes (`backends/daemon/src/observation`, `write_stat_row_json` and `event_row` for
//! every table and cursor). Every field without a default here is one the daemon states in every
//! row, so a row without it is malformed and refused. Times are nanoseconds since the UNIX epoch.

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

/// What kind of metric a `stats` row's series is (Prometheus' types).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Instrument {
    Counter,
    Gauge,
    Histogram,
}

impl std::fmt::Display for Instrument {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::Counter => "counter",
            Self::Gauge => "gauge",
            Self::Histogram => "histogram",
        })
    }
}

/// One bucket of a histogram: the observations in `[lower, upper)`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Bucket {
    pub lower: f64,
    pub upper: f64,
    pub count: u64,
}

/// The observations of a histogram row: their count, sum and extremes, its exponential
/// buckets (OpenTelemetry's `ExponentialHistogram`, base `2^(2^-scale)`) and the same counts at
/// the store's explicit bounds.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Histogram {
    pub count: u64,
    pub sum: f64,
    /// The extremes, absent while the row holds no observation.
    pub min: Option<f64>,
    pub max: Option<f64>,
    #[serde(default)]
    pub scale: i32,
    #[serde(default)]
    pub zero_count: u64,
    #[serde(default)]
    pub positive_offset: i32,
    #[serde(default)]
    pub positive_counts: Vec<u64>,
    #[serde(default)]
    pub negative_offset: i32,
    #[serde(default)]
    pub negative_counts: Vec<u64>,
    #[serde(default)]
    pub buckets: Vec<Bucket>,
}

/// One row of the `stats` table: a series' reading over one interval.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct StatRow {
    /// The start of the interval.
    pub time: i64,
    /// The end of the interval.
    pub end_ns: i64,
    pub name: String,
    pub instrument: Instrument,
    pub labels: BTreeMap<String, String>,
    /// A counter's increase, a gauge's reading, a histogram's sum.
    pub value: f64,
    #[serde(default)]
    pub histogram: Option<Histogram>,
    /// The configuration revision the reading was made under.
    pub revision: u64,
}

/// One row of the `events` table, every field as text (a value that is not a string as its
/// JSON).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct EventRow {
    /// The event's identity, increasing in the order the store appended the events.
    pub id: u64,
    pub time: i64,
    pub kind: String,
    pub labels: BTreeMap<String, String>,
    pub fields: BTreeMap<String, String>,
    pub revision: u64,
}

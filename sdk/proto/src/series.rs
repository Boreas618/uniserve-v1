//! The values of a time series and their readings over a window, as the daemon's observation
//! store keeps them (the `stats` table) and an engine keeps the deployment's series the daemon
//! hands it (`request::wire::Series`): one implementation of the readings a program, the admin
//! API and a package (`evoserve::stats::Window`) read.

use std::collections::BTreeMap;
use std::fmt;
use std::time::Duration;

use crate::histogram::Histogram;
use crate::request::wire;

/// How a metric's writes combine within a time bucket.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Instrument {
    /// Increments: a bucket holds their sum.
    Counter,
    /// Readings of a level: a bucket holds the latest.
    Gauge,
    /// Observations: a bucket holds their distribution.
    Histogram,
}

impl fmt::Display for Instrument {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Counter => "counter",
            Self::Gauge => "gauge",
            Self::Histogram => "histogram",
        })
    }
}

/// The value of a series in one bucket.
#[derive(Clone, Debug, PartialEq)]
pub enum Value {
    Number(f64),
    Histogram(Histogram),
}

impl Value {
    /// Folds a later value of the same series into this one by the
    /// instrument's rule: counters add, gauges keep the later reading,
    /// histograms merge.
    pub fn fold(&mut self, later: &Value, instrument: Instrument) {
        match (self, later) {
            (Self::Number(value), Self::Number(later)) => match instrument {
                Instrument::Gauge => *value = *later,
                Instrument::Counter | Instrument::Histogram => *value += *later,
            },
            (Self::Histogram(histogram), Self::Histogram(later)) => histogram.merge(later),
            // A series holds one instrument's values (`Table::record`).
            (this, later) => *this = later.clone(),
        }
    }

    /// The row's `value` column: the number, or a histogram's mean
    /// observation.
    pub fn number(&self) -> f64 {
        match self {
            Self::Number(value) => *value,
            Self::Histogram(histogram) => histogram.mean().unwrap_or(0.0),
        }
    }

    pub fn histogram(&self) -> Option<&Histogram> {
        match self {
            Self::Number(_) => None,
            Self::Histogram(histogram) => Some(histogram),
        }
    }
}

/// The selected series over one window, combined bucket by bucket. Every
/// reading is `None` when the window holds no row.
#[derive(Clone, Debug)]
pub struct Window {
    instrument: Option<Instrument>,
    span: Duration,

    /// The combined value of each bucket, by start time.
    buckets: BTreeMap<i64, Value>,

    /// The sum over the series of each one's newest reading: the current
    /// total of a gauge.
    latest: f64,
}

impl Window {
    /// The window of no row over `span` of a metric of `instrument`.
    pub fn new(instrument: Option<Instrument>, span: Duration) -> Self {
        Self {
            instrument,
            span,
            buckets: BTreeMap::new(),
            latest: 0.0,
        }
    }

    /// Accumulates one series' newest reading into the window's latest gauge total.
    pub fn add_latest(&mut self, value: f64) {
        self.latest += value;
    }

    /// Combines `value` into the bucket starting at `start` under `fold`.
    pub fn merge_bucket(&mut self, start: i64, value: &Value, fold: Instrument) {
        match self.buckets.get_mut(&start) {
            Some(existing) => existing.fold(value, fold),
            None => {
                self.buckets.insert(start, value.clone());
            }
        }
    }

    /// The kind of the metric the window reads; `None` for a name the store holds no row of.
    pub fn instrument(&self) -> Option<Instrument> {
        self.instrument
    }

    /// The window's buckets that start before `at` (nanoseconds since the UNIX epoch) and those
    /// that start at or after it: the same series read before and after an instant, as an
    /// update's comparison reads them on either side of its switch. Each part's span is the
    /// time it covers of the window.
    pub fn split(&self, at: i64) -> (Window, Window) {
        let after = self
            .buckets
            .range(at..)
            .map(|(start, value)| (*start, value.clone()));
        let after: BTreeMap<i64, Value> = after.collect();
        let before: BTreeMap<i64, Value> = self
            .buckets
            .range(..at)
            .map(|(start, value)| (*start, value.clone()))
            .collect();
        let covered = |buckets: &BTreeMap<i64, Value>| match (
            buckets.first_key_value(),
            buckets.last_key_value(),
        ) {
            (Some((first, _)), Some((last, _))) => {
                Duration::from_nanos(u64::try_from(last - first).unwrap_or(0))
                    + Duration::from_secs(1)
            }
            _ => Duration::from_secs(1),
        };
        let part = |buckets: BTreeMap<i64, Value>| Window {
            instrument: self.instrument,
            span: covered(&buckets),
            latest: buckets
                .last_key_value()
                .map_or(0.0, |(_, value)| value.number()),
            buckets,
        };
        (part(before), part(after))
    }

    /// The window cut into consecutive intervals of `every`, aligned to the UNIX epoch, from
    /// the interval of its oldest bucket to that of its newest: each interval's start
    /// (nanoseconds since the UNIX epoch) and the window of its buckets, empty for an interval
    /// that holds none. A window of no bucket has no interval.
    pub fn intervals(&self, every: Duration) -> Vec<(i64, Window)> {
        let step = i64::try_from(every.as_nanos()).unwrap_or(i64::MAX).max(1);
        let (Some((first, _)), Some((last, _))) = (
            self.buckets.first_key_value(),
            self.buckets.last_key_value(),
        ) else {
            return Vec::new();
        };

        let mut intervals = Vec::new();
        let mut start = first - first.rem_euclid(step);
        while start <= *last {
            let buckets: BTreeMap<i64, Value> = self
                .buckets
                .range(start..start.saturating_add(step))
                .map(|(at, value)| (*at, value.clone()))
                .collect();
            intervals.push((
                start,
                Window {
                    instrument: self.instrument,
                    span: every,
                    latest: buckets
                        .last_key_value()
                        .map_or(0.0, |(_, value)| value.number()),
                    buckets,
                },
            ));
            start = start.saturating_add(step);
        }
        intervals
    }

    fn numbers(&self) -> impl Iterator<Item = f64> + '_ {
        self.buckets.values().map(Value::number)
    }

    /// The distribution of every observation in the window.
    fn histogram(&self) -> Histogram {
        let mut merged = Histogram::new();
        for histogram in self.buckets.values().filter_map(Value::histogram) {
            merged.merge(histogram);
        }

        merged
    }

    /// The sum: a counter's increase, a histogram's sum of observations, or
    /// a gauge's sum of bucket readings.
    pub fn sum(&self) -> Option<f64> {
        match self.instrument? {
            _ if self.buckets.is_empty() => None,
            Instrument::Histogram => Some(self.histogram().sum()),
            Instrument::Counter | Instrument::Gauge => Some(self.numbers().sum()),
        }
    }

    /// The mean: a histogram's mean observation, or the mean bucket value of
    /// a counter (increase per bucket) or gauge.
    pub fn mean(&self) -> Option<f64> {
        match self.instrument? {
            _ if self.buckets.is_empty() => None,
            Instrument::Histogram => self.histogram().mean(),
            Instrument::Counter | Instrument::Gauge => {
                Some(self.numbers().sum::<f64>() / self.buckets.len() as f64)
            }
        }
    }

    /// The `q` quantile (`q` in `[0, 1]`): of a histogram's observations,
    /// estimated from its buckets; of a counter's or gauge's bucket values,
    /// interpolated linearly between the nearest ranks as SQL's
    /// `percentile_cont` does.
    pub fn quantile(&self, q: f64) -> Option<f64> {
        match self.instrument? {
            _ if self.buckets.is_empty() => None,
            Instrument::Histogram => self.histogram().quantile(q),
            Instrument::Counter | Instrument::Gauge => {
                let mut values: Vec<f64> = self.numbers().collect();
                values.sort_by(f64::total_cmp);

                let rank = q.clamp(0.0, 1.0) * (values.len() - 1) as f64;
                let (below, above) = (rank.floor() as usize, rank.ceil() as usize);
                Some(values[below] + (values[above] - values[below]) * (rank - rank.floor()))
            }
        }
    }

    /// The smallest value: a histogram's smallest observation, or the smallest bucket value of
    /// a counter or gauge.
    pub fn min(&self) -> Option<f64> {
        match self.instrument? {
            _ if self.buckets.is_empty() => None,
            Instrument::Histogram => self.histogram().min(),
            Instrument::Counter | Instrument::Gauge => self.numbers().reduce(f64::min),
        }
    }

    /// The largest value: a histogram's largest observation, or the largest bucket value of a
    /// counter or gauge.
    pub fn max(&self) -> Option<f64> {
        match self.instrument? {
            _ if self.buckets.is_empty() => None,
            Instrument::Histogram => self.histogram().max(),
            Instrument::Counter | Instrument::Gauge => self.numbers().reduce(f64::max),
        }
    }

    /// The number of values: a histogram's observations, or the buckets of a counter or gauge
    /// that hold a value.
    pub fn count(&self) -> Option<f64> {
        match self.instrument? {
            _ if self.buckets.is_empty() => None,
            Instrument::Histogram => Some(self.histogram().count() as f64),
            Instrument::Counter | Instrument::Gauge => Some(self.buckets.len() as f64),
        }
    }

    /// The median.
    pub fn p50(&self) -> Option<f64> {
        self.quantile(0.5)
    }

    /// The 99th percentile.
    pub fn p99(&self) -> Option<f64> {
        self.quantile(0.99)
    }

    /// The change per second: a counter's increase or a histogram's
    /// observation count over the window's span; a gauge's change from its
    /// first to its last bucket over the time between them (`None` with
    /// fewer than two buckets).
    pub fn rate(&self) -> Option<f64> {
        let seconds = self.span.as_secs_f64();

        match self.instrument? {
            _ if self.buckets.is_empty() => None,
            Instrument::Counter => Some(self.numbers().sum::<f64>() / seconds),
            Instrument::Histogram => Some(self.histogram().count() as f64 / seconds),
            Instrument::Gauge => {
                let (first, first_value) = self.buckets.first_key_value()?;
                let (last, last_value) = self.buckets.last_key_value()?;
                (last > first).then(|| {
                    (last_value.number() - first_value.number()) / ((last - first) as f64 / 1e9)
                })
            }
        }
    }

    /// The latest value: a gauge's current total over the series (each
    /// series' newest reading); the newest bucket's increase of a counter,
    /// or mean observation of a histogram.
    pub fn last(&self) -> Option<f64> {
        match self.instrument? {
            _ if self.buckets.is_empty() => None,
            Instrument::Gauge => Some(self.latest),
            Instrument::Counter | Instrument::Histogram => self
                .buckets
                .last_key_value()
                .map(|(_, value)| value.number()),
        }
    }
}

impl Window {
    /// The buckets of the window, by start time (nanoseconds since the UNIX epoch).
    pub fn buckets(&self) -> &BTreeMap<i64, Value> {
        &self.buckets
    }
}

impl From<Instrument> for wire::Instrument {
    fn from(instrument: Instrument) -> Self {
        match instrument {
            Instrument::Counter => Self::Counter,
            Instrument::Gauge => Self::Gauge,
            Instrument::Histogram => Self::Histogram,
        }
    }
}

impl From<wire::Instrument> for Instrument {
    fn from(instrument: wire::Instrument) -> Self {
        match instrument {
            wire::Instrument::Counter => Self::Counter,
            wire::Instrument::Gauge => Self::Gauge,
            wire::Instrument::Histogram => Self::Histogram,
        }
    }
}

impl From<&Value> for wire::series_bucket::Value {
    fn from(value: &Value) -> Self {
        match value {
            Value::Number(number) => Self::Number(*number),
            Value::Histogram(histogram) => Self::Histogram(histogram.into()),
        }
    }
}

impl From<wire::series_bucket::Value> for Value {
    fn from(value: wire::series_bucket::Value) -> Self {
        match value {
            wire::series_bucket::Value::Number(number) => Self::Number(number),
            wire::series_bucket::Value::Histogram(histogram) => Self::Histogram(histogram.into()),
        }
    }
}

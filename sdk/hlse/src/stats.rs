//! `stats`: the metrics a package writes and the time series it reads.
//!
//! A package writes counters, gauges and histograms. The base keeps each as a time series, prints
//! it on the serving command's output, exports it at `/metrics`, and lends it to every package,
//! whatever interface it implements, which reads a window of it by name: every host of a package
//! lends the same `Stats` and `Series` objects, as it lends the clock and the log.

use crate::base;
use crate::time::Duration;

/// A time series the base keeps.
#[derive(Debug)]
pub struct Series {
    pub(crate) id: u32,
}

impl Series {
    /// The last `span` of the series.
    pub fn window(self, span: Duration) -> Window {
        Window { series: self, span }
    }
}

/// A span of a time series.
#[derive(Debug)]
pub struct Window {
    series: Series,
    span: Duration,
}

impl Window {
    /// The 99th percentile of the values recorded in the span.
    pub fn p99(&self) -> f64 {
        base::series_quantile(self.series.id, self.span.as_nanos() as u64, 0.99)
    }

    /// The median of the values recorded in the span.
    pub fn p50(&self) -> f64 {
        base::series_quantile(self.series.id, self.span.as_nanos() as u64, 0.5)
    }

    /// The increase per second of a counter over the span.
    pub fn rate(&self) -> f64 {
        base::series_rate(self.series.id, self.span.as_nanos() as u64)
    }

    /// The sum of values recorded in the span (`0.0` when empty).
    pub fn sum(&self) -> f64 {
        base::series_sum(self.series.id, self.span.as_nanos() as u64)
    }

    /// The maximum value recorded in the span (`NaN` when empty).
    pub fn max(&self) -> f64 {
        base::series_max(self.series.id, self.span.as_nanos() as u64)
    }

    /// The number of observations recorded in the span.
    pub fn count(&self) -> u64 {
        base::series_count(self.series.id, self.span.as_nanos() as u64)
    }
}

/// The time series named `name`.
pub fn stats(name: &str) -> Series {
    Series {
        id: base::series(name),
    }
}

/// One observation of a metric: a number, or a duration in seconds.
#[derive(Clone, Copy, Debug)]
pub struct Sample(pub f64);

impl From<f64> for Sample {
    fn from(value: f64) -> Self {
        Self(value)
    }
}

impl From<usize> for Sample {
    fn from(value: usize) -> Self {
        Self(value as f64)
    }
}

impl From<Duration> for Sample {
    fn from(span: Duration) -> Self {
        Self(span.as_secs_f64())
    }
}

/// A metric named at its use, with its labels.
#[derive(Clone, Copy, Debug)]
pub struct Metric<'a> {
    pub name: &'a str,
    pub labels: &'a [(&'a str, &'a str)],
}

impl Metric<'_> {
    /// Adds `by` to a counter.
    pub fn increment(&self, by: u64) {
        base::metric(base::MetricKind::Counter, self.name, self.labels, by as f64);
    }

    /// Sets a gauge.
    pub fn set(&self, value: impl Into<Sample>) {
        base::metric(
            base::MetricKind::Gauge,
            self.name,
            self.labels,
            value.into().0,
        );
    }

    /// Records one observation of a histogram.
    pub fn record(&self, value: impl Into<Sample>) {
        base::metric(
            base::MetricKind::Histogram,
            self.name,
            self.labels,
            value.into().0,
        );
    }
}

/// A counter: `counter!("generation_tokens").increment(n)`.
#[macro_export]
macro_rules! counter {
    ($name:expr $(, $label:expr => $value:expr)* $(,)?) => {
        $crate::stats::Metric { name: $name, labels: &[$(($label, $value)),*] }
    };
}

/// A gauge: `gauge!("num_requests_waiting").set(n)`.
#[macro_export]
macro_rules! gauge {
    ($name:expr $(, $label:expr => $value:expr)* $(,)?) => {
        $crate::stats::Metric { name: $name, labels: &[$(($label, $value)),*] }
    };
}

/// A histogram: `histogram!("kernel_seconds", "kernel" => name).record(seconds)`.
#[macro_export]
macro_rules! histogram {
    ($name:expr $(, $label:expr => $value:expr)* $(,)?) => {
        $crate::stats::Metric { name: $name, labels: &[$(($label, $value)),*] }
    };
}

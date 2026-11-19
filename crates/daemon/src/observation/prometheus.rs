//! The `stats` table in Prometheus' text exposition format (version 0.0.4), which `/metrics`
//! responds (`specs/design.md` §9): every metric the store keeps, the base's and the probes'.
//!
//! The store keeps each series in buckets of a second; a scrape reads every bucket the store
//! still holds and states each series as one sample, its revisions combined:
//!
//! - a counter as the sum of its increases, a cumulative total as Prometheus counts one;
//! - a gauge as its latest reading;
//! - a histogram as Prometheus' cumulative `_bucket{le}` counts at the upper bounds of the
//!   store's buckets (each `2^(1/8)` wide), with `_sum` and `_count`.
//!
//! Names are written as the store holds them; a character Prometheus does not admit in a name
//! becomes `_`, and a label's value is escaped as the format states.

use std::collections::BTreeMap;
use std::fmt::Write as _;

use proto::histogram::Histogram;

use super::stats::{Instrument, Value};
use super::{Labels, Store};

/// One series as a scrape states it: its revisions' rows combined.
enum Combined {
    Number(f64),
    Distribution(Histogram),
}

/// The store's metrics in Prometheus' text exposition format.
pub(crate) fn exposition(store: &Store) -> String {
    let now = super::nanos(store.now());
    let mut metrics: BTreeMap<String, (Instrument, BTreeMap<Labels, Combined>)> = BTreeMap::new();

    store.read_stats(now, |table| {
        table.rows(None, now, |row| {
            let Some(instrument) = table.instrument(row.name) else {
                return;
            };
            let (_, series) = metrics
                .entry(row.name.to_owned())
                .or_insert_with(|| (instrument, BTreeMap::new()));
            let combined = series
                .entry(row.labels.clone())
                .or_insert_with(|| match instrument {
                    Instrument::Histogram => Combined::Distribution(Histogram::new()),
                    Instrument::Counter | Instrument::Gauge => Combined::Number(0.0),
                });
            match (combined, &row.bucket.value) {
                (Combined::Distribution(merged), value) => {
                    if let Some(histogram) = value.histogram() {
                        merged.merge(histogram);
                    }
                }
                // Rows arrive in time order within a series: a gauge's latest bucket is its
                // reading, a counter's buckets add.
                (Combined::Number(total), value) => match instrument {
                    Instrument::Gauge => *total = value.number(),
                    _ => *total += number(value),
                },
            }
        });
    });

    let mut text = String::new();
    for (name, (instrument, series)) in metrics {
        let name = metric_name(&name);
        let kind = match instrument {
            Instrument::Counter => "counter",
            Instrument::Gauge => "gauge",
            Instrument::Histogram => "histogram",
        };
        let _ = writeln!(text, "# TYPE {name} {kind}");
        for (labels, combined) in series {
            match combined {
                Combined::Number(value) => {
                    let _ = writeln!(
                        text,
                        "{name}{} {}",
                        labels_text(&labels, None),
                        float(value)
                    );
                }
                Combined::Distribution(histogram) => {
                    let mut cumulative = 0;
                    for (_, upper, count) in histogram.buckets() {
                        cumulative += count;
                        let le = float(upper);
                        let _ = writeln!(
                            text,
                            "{name}_bucket{} {cumulative}",
                            labels_text(&labels, Some(&le))
                        );
                    }
                    let _ = writeln!(
                        text,
                        "{name}_bucket{} {}",
                        labels_text(&labels, Some("+Inf")),
                        histogram.count()
                    );
                    let _ = writeln!(
                        text,
                        "{name}_sum{} {}",
                        labels_text(&labels, None),
                        float(histogram.sum())
                    );
                    let _ = writeln!(
                        text,
                        "{name}_count{} {}",
                        labels_text(&labels, None),
                        histogram.count()
                    );
                }
            }
        }
    }
    text
}

/// A bucket's value as a number to add: a counter's increase.
fn number(value: &Value) -> f64 {
    value.number()
}

/// `name` with every character outside `[a-zA-Z0-9_:]` written as `_`.
fn metric_name(name: &str) -> String {
    name.chars()
        .map(|character| match character {
            'a'..='z' | 'A'..='Z' | '0'..='9' | '_' | ':' => character,
            _ => '_',
        })
        .collect()
}

/// `{key="value",...}` of `labels`, with `le` last when it is given; empty for no label.
fn labels_text(labels: &Labels, le: Option<&str>) -> String {
    let mut pairs: Vec<String> = labels
        .iter()
        .map(|(key, value)| format!("{}=\"{}\"", metric_name(key), escape(value)))
        .collect();
    if let Some(le) = le {
        pairs.push(format!("le=\"{le}\""));
    }
    match pairs.is_empty() {
        true => String::new(),
        false => format!("{{{}}}", pairs.join(",")),
    }
}

/// A label value escaped as the format states: backslash, double quote and line feed.
fn escape(value: &str) -> String {
    value
        .replace('\\', "\\\\")
        .replace('"', "\\\"")
        .replace('\n', "\\n")
}

/// A sample value as the format writes it.
fn float(value: f64) -> String {
    match value {
        value if value.is_nan() => "NaN".to_owned(),
        value if value == f64::INFINITY => "+Inf".to_owned(),
        value if value == f64::NEG_INFINITY => "-Inf".to_owned(),
        value => format!("{value}"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A counter is its increases' total, a gauge its latest reading, and a histogram its
    /// cumulative buckets with its sum and count, each under its labels.
    #[test]
    fn every_kind_is_written_as_prometheus_counts_it() {
        let store = Store::new(
            std::sync::Arc::new(super::super::System),
            super::super::Retention::default(),
        )
        .unwrap();
        let labels: Labels = [("kernel".to_owned(), "kernel::gemm".to_owned())].into();
        store
            .add("generation_tokens_total", &Labels::new(), 1, 3.0)
            .unwrap();
        store
            .add("generation_tokens_total", &Labels::new(), 1, 4.0)
            .unwrap();
        store
            .set("num_requests_running", &Labels::new(), 1, 2.0)
            .unwrap();
        store
            .set("num_requests_running", &Labels::new(), 1, 5.0)
            .unwrap();
        store.observe("kernel_seconds", &labels, 1, 0.002).unwrap();
        store.observe("kernel_seconds", &labels, 1, 0.004).unwrap();

        let text = exposition(&store);
        assert!(
            text.contains("# TYPE generation_tokens_total counter\ngeneration_tokens_total 7\n"),
            "{text}"
        );
        assert!(
            text.contains("# TYPE num_requests_running gauge\nnum_requests_running 5\n"),
            "{text}"
        );
        assert!(text.contains("# TYPE kernel_seconds histogram\n"), "{text}");
        assert!(
            text.contains("kernel_seconds_bucket{kernel=\"kernel::gemm\",le=\"+Inf\"} 2\n"),
            "{text}"
        );
        assert!(
            text.contains("kernel_seconds_sum{kernel=\"kernel::gemm\"} 0.006\n"),
            "{text}"
        );
        assert!(
            text.contains("kernel_seconds_count{kernel=\"kernel::gemm\"} 2\n"),
            "{text}"
        );
        // The buckets count cumulatively, the second at least the first.
        let counts: Vec<u64> = text
            .lines()
            .filter(|line| line.starts_with("kernel_seconds_bucket") && !line.contains("+Inf"))
            .filter_map(|line| line.rsplit(' ').next()?.parse().ok())
            .collect();
        assert_eq!(counts, [1, 2]);
    }
}

//! Prometheus 0.0.4 text exposition formatter.

use std::collections::BTreeMap;
use std::fmt::Write as _;

use crate::{Bucket, Instrument, MetricPoint};

enum Combined {
    Number(f64),
    Histogram {
        count: u64,
        sum: f64,
        buckets: BTreeMap<u64, (f64, u64)>,
    },
}

type MetricSeries = BTreeMap<BTreeMap<String, String>, Combined>;

/// Formats `points` in Prometheus text exposition format (version 0.0.4).
pub fn exposition(points: &[MetricPoint]) -> String {
    let mut metrics: BTreeMap<String, (Instrument, MetricSeries)> = BTreeMap::new();

    for point in points {
        let (_, series) = metrics
            .entry(point.name.clone())
            .or_insert_with(|| (point.instrument, BTreeMap::new()));
        let combined = series
            .entry(point.labels.clone())
            .or_insert_with(|| match point.instrument {
                Instrument::Histogram => Combined::Histogram {
                    count: 0,
                    sum: 0.0,
                    buckets: BTreeMap::new(),
                },
                Instrument::Counter | Instrument::Gauge => Combined::Number(0.0),
            });
        match (combined, point.instrument) {
            (
                Combined::Histogram {
                    count,
                    sum,
                    buckets,
                },
                Instrument::Histogram,
            ) => {
                if let Some(hist) = &point.histogram {
                    *count += hist.count;
                    *sum += hist.sum;
                    for Bucket { upper, count: c, .. } in &hist.buckets {
                        let key = upper.to_bits();
                        let entry = buckets.entry(key).or_insert((*upper, 0));
                        entry.1 += *c;
                    }
                }
            }
            (Combined::Number(total), Instrument::Gauge) => *total = point.value,
            (Combined::Number(total), _) => *total += point.value,
            _ => {}
        }
    }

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
                    let _ = writeln!(text, "{name}{} {}", labels_text(&labels, None), float(value));
                }
                Combined::Histogram {
                    count,
                    sum,
                    buckets,
                } => {
                    let mut ordered: Vec<(f64, u64)> = buckets.into_values().collect();
                    ordered.sort_by(|a, b| a.0.total_cmp(&b.0));
                    let mut cumulative = 0u64;
                    for (upper, c) in ordered {
                        cumulative += c;
                        let le = float(upper);
                        let _ = writeln!(
                            text,
                            "{name}_bucket{} {cumulative}",
                            labels_text(&labels, Some(&le))
                        );
                    }
                    let _ = writeln!(
                        text,
                        "{name}_bucket{} {count}",
                        labels_text(&labels, Some("+Inf"))
                    );
                    let _ = writeln!(text, "{name}_sum{} {}", labels_text(&labels, None), float(sum));
                    let _ = writeln!(text, "{name}_count{} {count}", labels_text(&labels, None));
                }
            }
        }
    }
    text
}

fn metric_name(name: &str) -> String {
    name.chars()
        .map(|character| match character {
            'a'..='z' | 'A'..='Z' | '0'..='9' | '_' | ':' => character,
            _ => '_',
        })
        .collect()
}

fn labels_text(labels: &BTreeMap<String, String>, le: Option<&str>) -> String {
    let mut pairs: Vec<String> = labels
        .iter()
        .map(|(key, value)| format!("{}=\"{}\"", metric_name(key), escape(value)))
        .collect();
    if let Some(le) = le {
        pairs.push(format!("le=\"{le}\""));
    }
    if pairs.is_empty() {
        String::new()
    } else {
        format!("{{{}}}", pairs.join(","))
    }
}

fn escape(value: &str) -> String {
    value
        .replace('\\', "\\\\")
        .replace('"', "\\\"")
        .replace('\n', "\\n")
}

fn float(value: f64) -> String {
    if value.is_nan() {
        "NaN".to_owned()
    } else if value == f64::INFINITY {
        "+Inf".to_owned()
    } else if value == f64::NEG_INFINITY {
        "-Inf".to_owned()
    } else {
        format!("{value}")
    }
}

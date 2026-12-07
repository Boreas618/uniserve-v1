//! Prometheus 0.0.4 text exposition formatter.

use std::collections::BTreeMap;
use std::fmt::Write as _;

use crate::{Bucket, Instrument, StatRow};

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
pub fn exposition(points: &[StatRow]) -> String {
    let mut metrics: BTreeMap<String, (Instrument, MetricSeries)> = BTreeMap::new();

    for point in points {
        let (_, series) = metrics
            .entry(point.name.clone())
            .or_insert_with(|| (point.instrument, BTreeMap::new()));
        let combined =
            series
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
                    for Bucket {
                        upper, count: c, ..
                    } in &hist.buckets
                    {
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

    let mut text = String::with_capacity(points.len().saturating_mul(64));
    for (name, (instrument, series)) in metrics {
        let kind = match instrument {
            Instrument::Counter => "counter",
            Instrument::Gauge => "gauge",
            Instrument::Histogram => "histogram",
        };
        text.push_str("# TYPE ");
        write_metric_name(&mut text, &name);
        text.push(' ');
        text.push_str(kind);
        text.push('\n');
        for (labels, combined) in series {
            match combined {
                Combined::Number(value) => {
                    write_metric_name(&mut text, &name);
                    write_labels(&mut text, &labels, None);
                    text.push(' ');
                    write_float(&mut text, value);
                    text.push('\n');
                }
                Combined::Histogram {
                    count,
                    sum,
                    buckets,
                } => {
                    let mut ordered: Vec<(f64, u64)> = buckets.into_values().collect();
                    ordered.sort_by(|a, b| a.0.total_cmp(&b.0));
                    let mut cumulative = 0u64;
                    let mut le_buf = String::with_capacity(32);
                    for (upper, c) in ordered {
                        cumulative += c;
                        le_buf.clear();
                        write_float(&mut le_buf, upper);
                        write_metric_name(&mut text, &name);
                        text.push_str("_bucket");
                        write_labels(&mut text, &labels, Some(&le_buf));
                        let _ = writeln!(text, " {cumulative}");
                    }
                    write_metric_name(&mut text, &name);
                    text.push_str("_bucket");
                    write_labels(&mut text, &labels, Some("+Inf"));
                    let _ = writeln!(text, " {count}");
                    write_metric_name(&mut text, &name);
                    text.push_str("_sum");
                    write_labels(&mut text, &labels, None);
                    text.push(' ');
                    write_float(&mut text, sum);
                    text.push('\n');
                    write_metric_name(&mut text, &name);
                    text.push_str("_count");
                    write_labels(&mut text, &labels, None);
                    let _ = writeln!(text, " {count}");
                }
            }
        }
    }
    text
}

fn write_metric_name(out: &mut String, name: &str) {
    if name
        .bytes()
        .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b':')
    {
        out.push_str(name);
        return;
    }
    for character in name.chars() {
        match character {
            'a'..='z' | 'A'..='Z' | '0'..='9' | '_' | ':' => out.push(character),
            _ => out.push('_'),
        }
    }
}

fn write_escaped(out: &mut String, value: &str) {
    if !value.bytes().any(|b| matches!(b, b'\\' | b'"' | b'\n')) {
        out.push_str(value);
        return;
    }
    for ch in value.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' => out.push_str("\\n"),
            _ => out.push(ch),
        }
    }
}

fn write_labels(out: &mut String, labels: &BTreeMap<String, String>, le: Option<&str>) {
    if labels.is_empty() && le.is_none() {
        return;
    }
    out.push('{');
    let mut first = true;
    for (key, value) in labels {
        if !first {
            out.push(',');
        }
        first = false;
        write_metric_name(out, key);
        out.push_str("=\"");
        write_escaped(out, value);
        out.push('"');
    }
    if let Some(le) = le {
        if !first {
            out.push(',');
        }
        out.push_str("le=\"");
        out.push_str(le);
        out.push('"');
    }
    out.push('}');
}

fn write_float(out: &mut String, value: f64) {
    if value.is_nan() {
        out.push_str("NaN");
    } else if value == f64::INFINITY {
        out.push_str("+Inf");
    } else if value == f64::NEG_INFINITY {
        out.push_str("-Inf");
    } else {
        let _ = write!(out, "{value}");
    }
}

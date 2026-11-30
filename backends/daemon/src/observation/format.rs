//! Pure text formatters for `evoserve stats` and update metric comparisons over the observation
//! store's time series (zero wasm/registry dependencies).

use super::{Instrument, Stats, Window};

/// How one window of a metric reads in a line: a histogram's median, 99th percentile and count,
/// a counter's increase, or a gauge's latest reading; `None` for an empty window.
fn reading(window: &Window) -> Option<String> {
    let short = |value: f64| match value.abs() {
        value if value != 0.0 && value < 1e-3 => format!("{:.1}us", value * 1e6),
        value if value != 0.0 && value < 1.0 => format!("{:.2}ms", value * 1e3),
        _ => format!("{value:.3}"),
    };
    match window.instrument()? {
        Instrument::Histogram => Some(format!(
            "p50 {} p99 {} n {}",
            short(window.p50()?),
            short(window.p99()?),
            window.count()?
        )),
        Instrument::Counter => Some(format!("+{}", window.sum()?)),
        Instrument::Gauge => Some(format!("{}", window.last()?)),
    }
}

fn format_line(
    stats: &Stats,
    names: &[String],
    read: impl Fn(super::Series) -> Window,
) -> Option<String> {
    let readings: Vec<String> = names
        .iter()
        .filter_map(|name| {
            let window = read(stats.series(name));
            Some(format!("{name} {}", reading(&window)?))
        })
        .collect();
    (!readings.is_empty()).then(|| readings.join(" | "))
}

/// One summary line of `names` over the last `span`, joined by ` | `; `None` when empty.
pub(crate) fn line(stats: &Stats, names: &[String], span: std::time::Duration) -> Option<String> {
    format_line(stats, names, |series| series.window(span))
}

/// One summary line of `names` over the last `span` of completed fine buckets, joined by ` | `;
/// `None` when empty. Used by periodic tickers so tick phase within the second neither drops the
/// just-finished bucket nor overlaps two consecutive buckets.
pub(crate) fn completed_line(
    stats: &Stats,
    names: &[String],
    span: std::time::Duration,
) -> Option<String> {
    format_line(stats, names, |series| series.completed(span))
}

/// Before/after comparison lines of `names` around `switched` (UNIX ns) over `span`.
pub(crate) fn comparison(
    stats: &Stats,
    names: &[String],
    switched: i64,
    span: std::time::Duration,
) -> Vec<String> {
    names
        .iter()
        .filter_map(|name| {
            let (before, after) = stats.series(name).window(span).split(switched);
            let (before, after) = (reading(&before), reading(&after));
            if before.is_none() && after.is_none() {
                return None;
            }
            let none = || "-".to_owned();
            Some(format!(
                "{name}: before {} | after {}",
                before.unwrap_or_else(none),
                after.unwrap_or_else(none)
            ))
        })
        .collect()
}

/// Time-series lines for `evoserve stats`: for each metric and label set in `last`, a heading
/// followed by per-`every` UTC intervals.
pub(crate) fn series(
    stats: &Stats,
    names: &[String],
    last: std::time::Duration,
    every: std::time::Duration,
) -> Vec<String> {
    let mut lines = Vec::new();
    for name in names {
        let windows = stats.series(name).each(last);
        let mut any = false;
        for (labels, window) in &windows {
            let Some(whole) = reading(window) else {
                continue;
            };
            any = true;
            lines.push(format!("{name}{labels}: {whole}"));
            for (start, interval) in window.intervals(every) {
                let at = start.div_euclid(1_000_000_000).rem_euclid(86_400);
                let reading = reading(&interval).unwrap_or_else(|| "-".to_owned());
                lines.push(format!(
                    "  {:02}:{:02}:{:02} {reading}",
                    at / 3_600,
                    at % 3_600 / 60,
                    at % 60
                ));
            }
        }
        if !any {
            lines.push(format!("{name}: -"));
        }
    }
    lines
}

//! `check-case`: the bar under every case study of the architecture documentation, for
//! one timeline run of any serving system against its control run.
//!
//! The run is a bundle that kept every request's chunks, token ids, top
//! logprobs and times: a timeline load, or a plain load of a prompt set (which
//! has no changes and no mixes); the control is a bundle of the same prompt set
//! served by the reference implementation the case's protocol names.
//! The items, each over every request a cancel change did not disconnect:
//!
//! 1. no failed request: each request responded 200 and its stream completed
//!    (any classifier but `ok` that is not a closed connection);
//! 2. no closed connection: none ended in a transport failure or in a stream
//!    without its terminal event;
//! 3. no truncated request: each stream ended for a reason the chat API
//!    defines (`stop`, `length`, `tool_calls`), carried as many tokens as the
//!    server counted, and ended at `length` only at its requested limit; under
//!    `ignore_eos` it ended at `length` with exactly its requested tokens;
//! 4. agreement with the control: each request's token ids agree with its row's
//!    first successful output in the control of a configuration it may have
//!    ended on, by vLLM's near-tie rule ([`crate::check::near_tie_mismatch`]);
//! 5. with a check metric named: the buffer pool's check-failure total reads 0
//!    in every server's store after the run.
//!
//! Reported beside the items, with no pass line: per stream, the longest gap
//! between two of its tokens; per change window, the requests submitted in it
//! with their failures, the requests in flight at its start and how many of
//! them it cut, their times to first token, and the longest gap
//! between two tokens of any stream that meets it (a time to first token counts
//! from the request's arrival, its wait for a slot of the load's concurrency
//! included); per mix of a shifting load,
//! the same; and, with latency targets, the goodput of the run, of each window
//! and of each mix: the requests per second that met both targets.
//!
//! A change window is a change the run applied (from its issue to its end),
//! or a marked interval from a file of JSON lines `{"name", "start", "end"}` in
//! wall-clock seconds since the Unix epoch, which a process outside the driver
//! writes around an action it takes (a restart, a rolling restart).

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, ensure};
use serde_json::{Map, Value, json};

use super::check::{
    Request, bundle, change_list, changes_of, control_label, display, ended_on, first_outputs,
    item, metric_total, moves, near_tie_mismatch, number,
};
use crate::metrics::percentile;
use crate::record::CANCELLED;

/// The finish reasons with which the chat API ends a complete stream.
const COMPLETE: &[&str] = &["stop", "length", "tool_calls"];

/// The classifiers of a request whose connection closed before its stream
/// ended.
const CLOSED: &[&str] = &["transport_failure", "response_missing_terminal"];

/// What `check-case` reads beside the run.
#[derive(Debug, Clone, Default)]
pub struct Options {
    /// The control run of the configuration the run starts in.
    pub control: PathBuf,
    /// Per configuration a change moves the deployment to, its control.
    pub controls: BTreeMap<String, PathBuf>,
    /// Marked intervals, as JSON lines in wall-clock seconds.
    pub windows: Option<PathBuf>,
    /// The buffer pool's check-failure counter, read from the run's
    /// `server_metrics.json`.
    pub check_metric: Option<String>,
    /// The time-to-first-token target of goodput, in milliseconds.
    pub ttft_ms: Option<f64>,
    /// The time-per-output-token target of goodput, in milliseconds.
    pub tpot_ms: Option<f64>,
}

/// An interval of the run, in seconds from the load's start.
#[derive(Debug, Clone, PartialEq)]
pub struct Window {
    pub name: String,
    pub start_s: f64,
    pub end_s: f64,
}

/// How a request failed, short of a closed connection: any classification but
/// `ok`.
fn failure(record: &Request) -> Option<String> {
    if record.success() || CLOSED.contains(&record.classifier()) {
        return None;
    }
    Some(format!(
        "{}, status {}: {}",
        record.classifier(),
        display(record.field("status_code")),
        display(record.field("error"))
    ))
}

fn closed(record: &Request) -> Option<String> {
    CLOSED.contains(&record.classifier()).then(|| {
        format!(
            "{}: {}",
            record.classifier(),
            display(record.field("error"))
        )
    })
}

/// How a successful request's stream was cut short. `fixed` is the run's
/// `ignore_eos`: every stream then ends at its requested limit.
fn truncation(record: &Request, fixed: bool) -> Option<String> {
    if !record.success() {
        return None;
    }
    let finish = record.field("finish_reason").as_str().unwrap_or_default();
    let streamed = record.token_ids().len() as u64;
    let requested = record.requested();
    let counted = (record.field("output_len_source").as_str() == Some("server_usage"))
        .then(|| record.field("output_len").as_u64())
        .flatten();
    if !COMPLETE.contains(&finish) {
        return Some(format!("finish {}", display(record.field("finish_reason"))));
    }
    if let Some(counted) = counted
        && counted != streamed
    {
        return Some(format!("{streamed} tokens streamed of {counted} counted"));
    }
    if finish == "length" && requested > 0 && streamed < requested {
        return Some(format!("length after {streamed} of {requested} tokens"));
    }
    if fixed && (finish != "length" || streamed != requested) {
        return Some(format!(
            "finish {finish} after {streamed} tokens under ignore_eos, {requested} requested"
        ));
    }
    None
}

/// How a request's tokens disagree with every control it may have ended on;
/// `None` when it agrees with one of them.
fn disagreement(
    record: &Request,
    references: &[(String, &BTreeMap<String, Request>)],
) -> Option<String> {
    if !record.success() {
        return None;
    }
    let mut faults = Vec::new();
    for (label, outputs) in references {
        match outputs.get(&record.row) {
            None => faults.push(format!("{label} has no output of its row")),
            Some(reference) => {
                // Agreeing with one control is no disagreement: `?` returns then.
                let position = near_tie_mismatch(record, reference)?;
                faults.push(format!("disagrees with {label} at token {position}"));
            }
        }
    }
    Some(faults.join("; "))
}

/// The longest gap between two consecutive tokens of a stream, in seconds; 0
/// for a stream of fewer than two tokens.
pub fn longest_gap(record: &Request) -> f64 {
    record
        .token_s
        .windows(2)
        .map(|pair| pair[1] - pair[0])
        .fold(0.0, f64::max)
}

/// Marked intervals from a file of JSON lines `{"name", "start", "end"}` in
/// wall-clock seconds, placed on the run's clock: `wall_start` is the wall
/// clock at the load's start.
///
/// # Errors
///
/// When the file cannot be read, a line is not such an object, or an interval
/// ends before it starts.
pub fn marked(path: &Path, wall_start: f64) -> Result<Vec<Window>> {
    let text =
        std::fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
    let mut windows = Vec::new();
    for (number, line) in text.lines().enumerate() {
        if line.trim().is_empty() {
            continue;
        }
        let mark: Map<String, Value> = serde_json::from_str(line)
            .with_context(|| format!("{} line {}", path.display(), number + 1))?;
        let field = |key: &str| {
            mark.get(key)
                .and_then(Value::as_f64)
                .with_context(|| format!("{} line {}: {key}", path.display(), number + 1))
        };
        let (start, end) = (field("start")?, field("end")?);
        ensure!(
            end >= start,
            "{} line {}: the interval ends before it starts",
            path.display(),
            number + 1
        );
        windows.push(Window {
            name: mark
                .get("name")
                .and_then(Value::as_str)
                .unwrap_or("marked")
                .to_owned(),
            start_s: start - wall_start,
            end_s: end - wall_start,
        });
    }
    Ok(windows)
}

/// Each change the run applied as a window, from its issue to its end.
fn change_windows(timeline: &Map<String, Value>) -> Vec<Window> {
    changes_of(timeline)
        .into_iter()
        .filter_map(|change| {
            Some(Window {
                name: change.get("name")?.as_str()?.to_owned(),
                start_s: number(change, "issued_s")?,
                end_s: number(change, "ended_s")?,
            })
        })
        .collect()
}

/// Each interval of a shifting load's mixes.
fn mix_windows(timeline: &Map<String, Value>) -> Vec<Window> {
    timeline
        .get("mixes")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter_map(Value::as_object)
        .filter_map(|mix| {
            Some(Window {
                name: mix.get("name")?.as_str()?.to_owned(),
                start_s: number(mix, "start_s")?,
                end_s: number(mix, "end_s")?,
            })
        })
        .collect()
}

/// Whether a request met both latency targets: its time to first token, from
/// its arrival (time it waited in the client for a slot of the load's
/// concurrency included, as it waits in any queue of the system), and its mean
/// time per output token after the first.
fn on_target(record: &Request, ttft_ms: f64, tpot_ms: f64) -> bool {
    let Some(first) = record.first_s else {
        return false;
    };
    let ttft = (first - record.submit_s) * 1000.0;
    let tokens = record.token_s.len();
    let tpot = if tokens > 1 {
        (record.end_s - first) / (tokens - 1) as f64 * 1000.0
    } else {
        0.0
    };
    record.success() && ttft <= ttft_ms && tpot <= tpot_ms
}

/// The measures of the requests submitted in a window and of the streams that
/// meet it.
fn window_measures(
    requests: &[&Request],
    window: &Window,
    fixed: bool,
    targets: Option<(f64, f64)>,
) -> Value {
    let submitted: Vec<&&Request> = requests
        .iter()
        .filter(|record| (window.start_s..=window.end_s).contains(&record.submit_s))
        .collect();
    let in_flight: Vec<&&Request> = requests
        .iter()
        .filter(|record| record.submit_s < window.start_s && record.end_s > window.start_s)
        .collect();
    let ttfts: Vec<f64> = submitted
        .iter()
        .filter_map(|record| Some((record.first_s? - record.submit_s) * 1000.0))
        .collect();
    let mut gap = 0.0f64;
    for record in requests {
        for pair in record.token_s.windows(2) {
            if pair[1] >= window.start_s && pair[0] <= window.end_s {
                gap = gap.max(pair[1] - pair[0]);
            }
        }
    }
    let without_response = |records: &[&&Request]| {
        records
            .iter()
            .filter(|record| {
                failure(record).is_some()
                    || closed(record).is_some()
                    || truncation(record, fixed).is_some()
            })
            .count()
    };
    let mut measures = json!({
        "name": window.name,
        "start_s": window.start_s,
        "end_s": window.end_s,
        "submitted": submitted.len(),
        "in_flight_at_start": in_flight.len(),
        // The streams the window's action cut: in flight at its start and not responded to whole.
        "in_flight_cut": without_response(&in_flight),
        "failed_closed_or_truncated": without_response(&submitted),
        "ttft_p50_ms": percentile(&ttfts, 50.0),
        "ttft_p99_ms": percentile(&ttfts, 99.0),
        "ttft_max_ms": ttfts.iter().copied().fold(0.0, f64::max),
        "longest_gap_ms": gap * 1000.0,
    });
    if let Some((ttft_ms, tpot_ms)) = targets {
        let met = submitted
            .iter()
            .filter(|record| on_target(record, ttft_ms, tpot_ms))
            .count();
        let duration = window.end_s - window.start_s;
        measures["on_target"] = met.into();
        measures["goodput_rps"] = if duration > 0.0 {
            (met as f64 / duration).into()
        } else {
            Value::Null
        };
    }
    measures
}

/// `check-case`'s report of `run`: `pass`, each item, the streams' longest
/// gaps, and the measures of every window and mix.
///
/// # Errors
///
/// When a bundle cannot be read or is not of a timeline load, the windows file
/// cannot be read, or a change moves the deployment to a configuration without
/// a control.
pub fn case_report(run: &Path, options: &Options) -> Result<Value> {
    // A plain load has no timeline: its requests are timed from the run's clock.
    let (all, timeline) = match bundle(run) {
        Ok(loaded) => loaded,
        Err(_) if !run.join("timeline.json").exists() => {
            (super::check::records(run, 0.0)?, Map::new())
        }
        Err(error) => return Err(error),
    };
    let state: Value = serde_json::from_slice(&std::fs::read(run.join("run.json"))?)?;
    let fixed = state["workload"]["sampling"]["ignore_eos"] == true;
    let cancelled = all
        .iter()
        .filter(|record| record.classifier() == CANCELLED)
        .count();
    let requests: Vec<&Request> = all
        .iter()
        .filter(|record| record.classifier() != CANCELLED)
        .collect();

    let mut items = Map::new();
    items.insert(
        "no_failed_request".into(),
        Value::Object(item(&requests, failure)),
    );
    items.insert(
        "no_closed_connection".into(),
        Value::Object(item(&requests, closed)),
    );
    items.insert(
        "no_truncated_request".into(),
        Value::Object(item(&requests, |record| truncation(record, fixed))),
    );

    // Per configuration (`None` for the run's own), each row's reference.
    let mut references: BTreeMap<Option<String>, BTreeMap<String, Request>> = BTreeMap::new();
    references.insert(None, first_outputs(&bundle_records(&options.control)?));
    for (name, path) in &options.controls {
        references.insert(Some(name.clone()), first_outputs(&bundle_records(path)?));
    }
    let moves = moves(&timeline);
    let unknown: BTreeSet<&String> = moves
        .iter()
        .map(|(_, _, name, _)| name)
        .filter(|name| !references.contains_key(&Some((*name).clone())))
        .collect();
    ensure!(
        unknown.is_empty(),
        "the run's changes move the deployment to {unknown:?}, of which no control is given"
    );
    items.insert(
        "agrees_with_control".into(),
        Value::Object(item(&requests, |record| {
            let labelled: Vec<(String, &BTreeMap<String, Request>)> = ended_on(record, &moves)
                .into_iter()
                .map(|name| (control_label(name.as_deref()), &references[&name]))
                .collect();
            disagreement(record, &labelled)
        })),
    );
    if let Some(metric) = &options.check_metric {
        items.insert(
            "invariants_hold".into(),
            Value::Object(invariants(run, metric)?),
        );
    }

    let wall_start = timeline
        .get("load_start")
        .and_then(Value::as_f64)
        .unwrap_or(0.0)
        + timeline
            .get("clock_offset")
            .and_then(Value::as_f64)
            .unwrap_or(0.0);
    let mut windows = change_windows(&timeline);
    if let Some(path) = &options.windows {
        windows.extend(marked(path, wall_start)?);
    }
    windows.sort_by(|a, b| a.start_s.total_cmp(&b.start_s));
    let targets = options.ttft_ms.zip(options.tpot_ms);

    let mut gaps: Vec<(f64, &Request)> = requests
        .iter()
        .map(|record| (longest_gap(record), *record))
        .collect();
    gaps.sort_by(|a, b| b.0.total_cmp(&a.0));
    let gap_ms: Vec<f64> = gaps.iter().map(|(gap, _)| gap * 1000.0).collect();
    let streams: Vec<Value> = requests
        .iter()
        .map(|record| {
            json!({
                "index": record.index,
                "row": record.row,
                "submit_s": record.submit_s,
                "tokens": record.token_s.len(),
                "longest_gap_ms": longest_gap(record) * 1000.0,
            })
        })
        .collect();
    let longest = gaps.first().map(|(gap, record)| {
        json!({"ms": gap * 1000.0, "index": record.index, "row": record.row, "submit_s": record.submit_s})
    });

    let end = requests
        .iter()
        .map(|record| record.end_s)
        .fold(0.0, f64::max);
    let whole = Window {
        name: "run".into(),
        start_s: 0.0,
        end_s: timeline
            .get("issue_end_s")
            .and_then(Value::as_f64)
            .unwrap_or(end),
    };
    let pass = items
        .values()
        .all(|item| item["pass"].as_bool() == Some(true));
    Ok(json!({
        "run": run.display().to_string(),
        "control": options.control.display().to_string(),
        "controls": options.controls.iter().map(|(name, path)| (name.clone(), Value::String(path.display().to_string()))).collect::<Map<_, _>>(),
        "pass": pass,
        "ignore_eos": fixed,
        "cancelled": cancelled,
        "items": items,
        "targets_ms": targets.map(|(ttft, tpot)| json!({"ttft": ttft, "tpot": tpot})),
        "run_measures": window_measures(&requests, &whole, fixed, targets),
        "longest_gap": {
            "max": longest,
            "p50_ms": percentile(&gap_ms, 50.0),
            "p99_ms": percentile(&gap_ms, 99.0),
        },
        "windows": windows.iter().map(|window| window_measures(&requests, window, fixed, targets)).collect::<Vec<_>>(),
        "mixes": mix_windows(&timeline).iter().map(|window| window_measures(&requests, window, fixed, targets)).collect::<Vec<_>>(),
        "changes": change_list(&timeline),
        "streams": streams,
    }))
}

/// A bundle's records, of a timeline load or not: a control may be a plain
/// load of its prompt set.
fn bundle_records(path: &Path) -> Result<Vec<Request>> {
    match bundle(path) {
        Ok((records, _)) => Ok(records),
        Err(_) => super::check::records(path, 0.0),
    }
}

/// Item 5: the check-failure total 0 in every server's store after the run,
/// one store at least read.
fn invariants(run: &Path, metric: &str) -> Result<Map<String, Value>> {
    let metrics: Value = serde_json::from_slice(
        &std::fs::read(run.join("server_metrics.json"))
            .with_context(|| format!("reading {}/server_metrics.json", run.display()))?,
    )?;
    let failures: Map<String, Value> = metrics["after"]
        .as_object()
        .into_iter()
        .flatten()
        .map(|(origin, totals)| (origin.clone(), metric_total(totals, metric).into()))
        .collect();
    let mut item = Map::new();
    item.insert(
        "pass".into(),
        (!failures.is_empty() && failures.values().all(|count| count.as_f64() == Some(0.0))).into(),
    );
    item.insert("check_failures".into(), Value::Object(failures));
    Ok(item)
}

fn milliseconds(value: &Value) -> String {
    value
        .as_f64()
        .map_or_else(|| "-".into(), |value| format!("{value:.1}"))
}

/// The table of windows or mixes of a report.
fn window_rows(windows: &Value, goodput: bool) -> Vec<String> {
    let mut lines = vec![
        format!(
            "| Window | Start (s) | End (s) | Submitted | In flight at start | In flight cut | Submitted and failed, closed or truncated | TTFT p50 (ms) | TTFT p99 (ms) | TTFT max (ms) | Longest gap (ms){} |",
            if goodput {
                " | On target | Goodput (req/s)"
            } else {
                ""
            }
        ),
        format!(
            "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | ---{} |",
            if goodput { " | --- | ---" } else { "" }
        ),
    ];
    for window in windows.as_array().into_iter().flatten() {
        let mut line = format!(
            "| `{}` | {:.3} | {:.3} | {} | {} | {} | {} | {} | {} | {} | {}",
            window["name"].as_str().unwrap_or_default(),
            window["start_s"].as_f64().unwrap_or(0.0),
            window["end_s"].as_f64().unwrap_or(0.0),
            window["submitted"],
            window["in_flight_at_start"],
            window["in_flight_cut"],
            window["failed_closed_or_truncated"],
            milliseconds(&window["ttft_p50_ms"]),
            milliseconds(&window["ttft_p99_ms"]),
            milliseconds(&window["ttft_max_ms"]),
            milliseconds(&window["longest_gap_ms"]),
        );
        if goodput {
            line.push_str(&format!(
                " | {} | {}",
                window["on_target"],
                window["goodput_rps"]
                    .as_f64()
                    .map_or_else(|| "-".into(), |rate| format!("{rate:.3}"))
            ));
        }
        line.push_str(" |");
        lines.push(line);
    }
    lines
}

/// A `check-case` report as the run's `result.md`.
pub fn render(report: &Value) -> String {
    let run = report["run"].as_str().unwrap_or_default();
    let name = Path::new(run)
        .file_name()
        .map(|name| name.to_string_lossy().into_owned())
        .unwrap_or_default();
    let mut lines = vec![
        format!("# The bar under every case: {name}"),
        String::new(),
        format!(
            "Run `{run}` against the control `{}`. Verdict: **{}**.",
            report["control"].as_str().unwrap_or_default(),
            super::check::verdict(report["pass"].as_bool() == Some(true))
        ),
        String::new(),
    ];
    for (configuration, path) in report["controls"].as_object().into_iter().flatten() {
        lines.push(format!(
            "- The control of configuration `{configuration}`: `{}`.",
            path.as_str().unwrap_or_default()
        ));
    }
    lines.push(format!(
        "- Requests a change cancelled, left out of the items: {}.",
        report["cancelled"]
    ));
    if let Some(targets) = report["targets_ms"].as_object() {
        lines.push(format!(
            "- Goodput targets: time to first token {} ms, time per output token {} ms.",
            targets["ttft"], targets["tpot"]
        ));
    }
    lines.extend([
        String::new(),
        "| Item | Verdict | Detail |".to_owned(),
        "| --- | --- | --- |".to_owned(),
    ]);
    for (key, title) in [
        ("no_failed_request", "1. No failed request"),
        ("no_closed_connection", "2. No closed connection"),
        ("no_truncated_request", "3. No truncated request"),
        (
            "agrees_with_control",
            "4. Agreement with the control (near-tie rule)",
        ),
        (
            "invariants_hold",
            "5. The buffer pool's check reports no failure",
        ),
    ] {
        let Some(item) = report["items"].get(key) else {
            continue;
        };
        let detail = if key == "invariants_hold" {
            format!("check failures {}", item["check_failures"])
        } else {
            let mut detail = format!("{} of {} requests fail", item["count"], item["of"]);
            if let Some(first) = item["first"].as_str().filter(|first| !first.is_empty()) {
                detail.push_str(&format!("; first: {first}"));
            }
            detail
        };
        lines.push(format!(
            "| {title} | {} | {detail} |",
            super::check::verdict(item["pass"].as_bool() == Some(true))
        ));
    }
    let goodput = report["targets_ms"].is_object();
    let longest = &report["longest_gap"];
    lines.extend([
        String::new(),
        format!(
            "Longest gap between two tokens of a stream: p50 {} ms, p99 {} ms, longest {} ms (request {}, row {}, submitted at {:.3} s); every stream's is in `case.json`.",
            milliseconds(&longest["p50_ms"]),
            milliseconds(&longest["p99_ms"]),
            milliseconds(&longest["max"]["ms"]),
            longest["max"]["index"],
            longest["max"]["row"].as_str().unwrap_or("-"),
            longest["max"]["submit_s"].as_f64().unwrap_or(0.0),
        ),
        String::new(),
        "The whole run:".to_owned(),
        String::new(),
    ]);
    lines.extend(window_rows(
        &Value::Array(vec![report["run_measures"].clone()]),
        goodput,
    ));
    if report["windows"]
        .as_array()
        .is_some_and(|windows| !windows.is_empty())
    {
        lines.extend([
            String::new(),
            "Change windows (requests submitted in each):".to_owned(),
            String::new(),
        ]);
        lines.extend(window_rows(&report["windows"], goodput));
    }
    if report["mixes"]
        .as_array()
        .is_some_and(|mixes| !mixes.is_empty())
    {
        lines.extend([
            String::new(),
            "Mixes of the shifting load:".to_owned(),
            String::new(),
        ]);
        lines.extend(window_rows(&report["mixes"], goodput));
    }
    lines.push(String::new());
    lines.extend(super::check::change_lines(&report["changes"]));
    lines.join("\n") + "\n"
}

//! `check-case`'s pass and measures over recorded bundles: the bar under every
//! case study (`specs/design.md` §13) computed from a run and its control as
//! the driver writes them.

#![cfg(test)]

use std::path::Path;

use eval::reports::case::{Options, case_report};
use serde_json::{Value, json};

/// The wall clock at a bundle's load start; the run's clock starts at 100 s.
const WALL_START: f64 = 1_000_000.0;
const LOAD_START: f64 = 100.0;

/// One request record as the driver writes it: `row`, submitted at `submit`
/// seconds after the load's start, its tokens `(id, time, candidates)`.
fn request(row: &str, submit: f64, tokens: &[(u64, f64, &[u64])]) -> Value {
    let times: Vec<f64> = tokens
        .iter()
        .map(|(_, time, _)| LOAD_START + time)
        .collect();
    let last = times.last().copied().unwrap_or(LOAD_START + submit);
    json!({
        "example": {"id": row},
        "success": true,
        "classifier": "ok",
        "status_code": 200,
        "finish_reason": "stop",
        "scheduled_time": LOAD_START + submit,
        "client_send_time": LOAD_START + submit,
        "final_event_time": last,
        "token_ids": tokens.iter().map(|(id, _, _)| *id).collect::<Vec<_>>(),
        "token_times": times,
        "top_logprobs": tokens.iter().map(|(id, _, others)| {
            let mut candidates = vec![json!([id, -0.1])];
            candidates.extend(others.iter().map(|other| json!([other, -0.2])));
            candidates
        }).collect::<Vec<_>>(),
        "output_len": tokens.len(),
        "output_len_source": "server_usage",
        "requested_output_len": 8,
    })
}

/// Writes a timeline bundle of `records` with `changes` and the run's
/// `ignore_eos`.
fn write_bundle(directory: &Path, records: &[Value], changes: Value, ignore_eos: bool) {
    std::fs::create_dir_all(directory).expect("the bundle's directory");
    let lines: Vec<String> = records.iter().map(Value::to_string).collect();
    std::fs::write(directory.join("requests.jsonl"), lines.join("\n") + "\n").expect("records");
    let timeline = json!({
        "load_start": LOAD_START,
        "clock_offset": WALL_START - LOAD_START,
        "changes": changes,
        "events": [],
        "issue_end_s": 10.0,
    });
    std::fs::write(directory.join("timeline.json"), timeline.to_string()).expect("timeline");
    let run = json!({"status": "completed", "workload": {"sampling": {"ignore_eos": ignore_eos}}});
    std::fs::write(directory.join("run.json"), run.to_string()).expect("run.json");
}

/// The control: rows `a` and `b` with tokens 1 2 3 and 4 5 6, and 9 a near
/// tie of 2 in `a`.
fn control(directory: &Path) -> std::path::PathBuf {
    let path = directory.join("control");
    write_bundle(
        &path,
        &[
            request("a", 0.0, &[(1, 0.1, &[]), (2, 0.2, &[9]), (3, 0.3, &[])]),
            request("b", 0.0, &[(4, 0.1, &[]), (5, 0.2, &[]), (6, 0.3, &[])]),
        ],
        json!([]),
        false,
    );
    path
}

fn report(run: &Path, control: &Path, options: Options) -> Value {
    case_report(
        run,
        &Options {
            control: control.to_owned(),
            ..options
        },
    )
    .expect("a report")
}

fn verdict(report: &Value, item: &str) -> (bool, u64) {
    (
        report["items"][item]["pass"].as_bool().expect("a verdict"),
        report["items"][item]["count"].as_u64().unwrap_or(0),
    )
}

#[test]
fn a_run_whose_streams_agree_with_the_control_up_to_a_near_tie_passes() {
    let directory = tempfile::tempdir().expect("a directory");
    let control = control(directory.path());
    let run = directory.path().join("run");
    write_bundle(
        &run,
        &[
            // Equal to the control.
            request("a", 1.0, &[(1, 1.1, &[]), (2, 1.2, &[9]), (3, 1.3, &[])]),
            // Differs at the second token, where each side's token is among the
            // other's candidates; what follows is not compared.
            request("a", 2.0, &[(1, 2.1, &[]), (9, 2.2, &[2]), (7, 2.3, &[])]),
            // Ends early: positions past the shorter output are not compared.
            request("b", 3.0, &[(4, 3.1, &[]), (5, 3.2, &[])]),
        ],
        json!([]),
        false,
    );
    let report = report(&run, &control, Options::default());
    assert_eq!(report["pass"], true, "{report:#}");
    assert_eq!(verdict(&report, "agrees_with_control"), (true, 0));
}

#[test]
fn a_token_outside_the_controls_candidates_fails_agreement_at_its_position() {
    let directory = tempfile::tempdir().expect("a directory");
    let control = control(directory.path());
    let run = directory.path().join("run");
    write_bundle(
        &run,
        &[request(
            "a",
            1.0,
            &[(1, 1.1, &[]), (8, 1.2, &[2]), (3, 1.3, &[])],
        )],
        json!([]),
        false,
    );
    let report = report(&run, &control, Options::default());
    assert_eq!(report["pass"], false);
    assert_eq!(verdict(&report, "agrees_with_control"), (false, 1));
    let first = report["items"]["agrees_with_control"]["first"]
        .as_str()
        .expect("the first disagreement");
    assert!(first.contains("at token 1"), "{first}");
}

#[test]
fn failed_closed_and_truncated_requests_are_counted_apart() {
    let directory = tempfile::tempdir().expect("a directory");
    let control = control(directory.path());
    let run = directory.path().join("run");
    let mut refused = request("a", 1.0, &[]);
    refused["success"] = json!(false);
    refused["classifier"] = json!("http_error");
    refused["status_code"] = json!(503);
    let mut cut = request("a", 2.0, &[(1, 2.1, &[])]);
    cut["success"] = json!(false);
    cut["classifier"] = json!("transport_failure");
    // The server counted three tokens; the stream carried two.
    let mut short = request("b", 3.0, &[(4, 3.1, &[]), (5, 3.2, &[])]);
    short["output_len"] = json!(3);
    // Ended at its limit before reaching it.
    let mut early = request("b", 4.0, &[(4, 4.1, &[]), (5, 4.2, &[])]);
    early["finish_reason"] = json!("length");
    let mut cancelled = request("b", 5.0, &[]);
    cancelled["success"] = json!(false);
    cancelled["classifier"] = json!("cancelled");
    write_bundle(
        &run,
        &[refused, cut, short, early, cancelled],
        json!([]),
        false,
    );
    let report = report(&run, &control, Options::default());
    assert_eq!(report["pass"], false);
    assert_eq!(verdict(&report, "no_failed_request"), (false, 1));
    assert_eq!(verdict(&report, "no_closed_connection"), (false, 1));
    assert_eq!(verdict(&report, "no_truncated_request"), (false, 2));
    assert_eq!(report["cancelled"], 1);
    assert_eq!(report["items"]["no_failed_request"]["of"], 4);
}

#[test]
fn under_ignore_eos_a_stream_must_end_at_its_requested_length() {
    let directory = tempfile::tempdir().expect("a directory");
    let control = control(directory.path());
    let run = directory.path().join("run");
    let mut stopped = request("a", 1.0, &[(1, 1.1, &[]), (2, 1.2, &[])]);
    stopped["requested_output_len"] = json!(2);
    let mut complete = request("a", 2.0, &[(1, 2.1, &[]), (2, 2.2, &[])]);
    complete["requested_output_len"] = json!(2);
    complete["finish_reason"] = json!("length");
    write_bundle(&run, &[stopped, complete], json!([]), true);
    let report = report(&run, &control, Options::default());
    assert_eq!(verdict(&report, "no_truncated_request"), (false, 1));
}

#[test]
fn windows_report_the_requests_submitted_in_them_and_the_gaps_that_meet_them() {
    let directory = tempfile::tempdir().expect("a directory");
    let control = control(directory.path());
    let run = directory.path().join("run");
    write_bundle(
        &run,
        &[
            // In flight across the restart: a gap of 2.5 s between its tokens.
            request("a", 1.0, &[(1, 1.5, &[]), (2, 4.0, &[9]), (3, 4.1, &[])]),
            // In flight across the restart and cut by it.
            {
                let mut cut = request("a", 1.8, &[(1, 1.9, &[])]);
                cut["success"] = json!(false);
                cut["classifier"] = json!("transport_failure");
                cut["final_event_time"] = json!(LOAD_START + 2.5);
                cut
            },
            // Submitted in the restart's window; first token 2 s after it.
            request("b", 3.0, &[(4, 5.0, &[]), (5, 5.1, &[]), (6, 5.2, &[])]),
            // After every window.
            request("b", 8.0, &[(4, 8.1, &[]), (5, 8.2, &[]), (6, 8.3, &[])]),
        ],
        json!([{"name": "apply", "issued_s": 7.9, "ended_s": 8.05}]),
        false,
    );
    let marks = directory.path().join("windows.jsonl");
    std::fs::write(
        &marks,
        format!(
            "{}\n",
            json!({"name": "restart", "start": WALL_START + 2.0, "end": WALL_START + 4.5})
        ),
    )
    .expect("the marks");
    let report = report(
        &run,
        &control,
        Options {
            windows: Some(marks),
            ttft_ms: Some(1000.0),
            tpot_ms: Some(1000.0),
            ..Options::default()
        },
    );
    // The cut stream fails the run; the window counts it.
    assert_eq!(verdict(&report, "no_closed_connection"), (false, 1));
    let windows = report["windows"].as_array().expect("the windows");
    let restart = windows
        .iter()
        .find(|window| window["name"] == "restart")
        .expect("the marked window");
    assert_eq!(restart["submitted"], 1);
    assert_eq!(restart["in_flight_at_start"], 2);
    assert_eq!(restart["in_flight_cut"], 1);
    assert!((restart["ttft_max_ms"].as_f64().unwrap() - 2000.0).abs() < 1e-6);
    assert!((restart["longest_gap_ms"].as_f64().unwrap() - 2500.0).abs() < 1e-6);
    // The request submitted in it missed the 1 s first-token target.
    assert_eq!(restart["on_target"], 0);
    let apply = windows
        .iter()
        .find(|window| window["name"] == "apply")
        .expect("the change's window");
    assert_eq!(apply["submitted"], 1);
    assert_eq!(apply["on_target"], 1);
    assert!((report["longest_gap"]["max"]["ms"].as_f64().unwrap() - 2500.0).abs() < 1e-6);
    assert_eq!(report["streams"].as_array().map(Vec::len), Some(4));
}

#[test]
fn a_change_to_a_configuration_without_a_control_is_refused() {
    let directory = tempfile::tempdir().expect("a directory");
    let control = control(directory.path());
    let run = directory.path().join("run");
    write_bundle(
        &run,
        &[request("a", 1.0, &[(1, 1.1, &[])])],
        json!([{"name": "weights", "issued_s": 0.5, "ended_s": 0.9, "configuration": "nvfp4"}]),
        false,
    );
    let refused = case_report(
        &run,
        &Options {
            control,
            ..Options::default()
        },
    );
    assert!(refused.is_err());
}

#[test]
fn a_plain_load_is_checked_against_its_control_without_windows() {
    let directory = tempfile::tempdir().expect("a directory");
    let control = control(directory.path());
    let run = directory.path().join("plain");
    write_bundle(
        &run,
        &[request(
            "b",
            0.0,
            &[(4, 0.1, &[]), (5, 0.2, &[]), (7, 0.3, &[])],
        )],
        json!([]),
        false,
    );
    std::fs::remove_file(run.join("timeline.json")).expect("no timeline");
    let report = report(&run, &control, Options::default());
    // Token 7 is not among the control's candidates at position 2.
    assert_eq!(verdict(&report, "agrees_with_control"), (false, 1));
    assert_eq!(report["windows"], json!([]));
}

#[test]
fn time_to_first_token_counts_from_arrival_including_the_wait_for_a_slot() {
    let directory = tempfile::tempdir().expect("a directory");
    let control = control(directory.path());
    let run = directory.path().join("run");
    // Arrived at 1.0 s, sent at 3.0 s once a slot freed, first token at 3.1 s.
    let mut queued = request("a", 1.0, &[(1, 3.1, &[]), (2, 3.2, &[9]), (3, 3.3, &[])]);
    queued["client_send_time"] = json!(LOAD_START + 3.0);
    write_bundle(&run, &[queued], json!([]), false);
    let report = report(
        &run,
        &control,
        Options {
            ttft_ms: Some(1000.0),
            tpot_ms: Some(1000.0),
            ..Options::default()
        },
    );
    // 2.1 s from its arrival: over the 1 s target, though 0.1 s from its send.
    assert_eq!(report["run_measures"]["on_target"], 0);
    assert!((report["run_measures"]["ttft_max_ms"].as_f64().unwrap() - 2100.0).abs() < 1e-6);
}

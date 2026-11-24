//! `evoserve-eval run` over its public command line, against a stand-in of the
//! OpenAI chat completions API and a deployment's Prometheus exposition
//! (`/metrics`) served in this process, and a stand-in of a deployment's admin
//! socket (`/admin/policy`, `/admin/query`).
//!
//! The evaluator starts each server a profile names and waits for its address to
//! response `ready_path`, or for the readiness record a `ready_fd` server writes;
//! the stand-ins response on the address and the socket, and the profile's command
//! is a process that only reports its record and stays alive until the evaluator
//! stops it.

#![cfg(test)]

use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;
use std::sync::atomic::{AtomicU32, Ordering};

use axum::Router;
use axum::body::{Body, Bytes};
use axum::extract::State;
use axum::http::{HeaderMap, StatusCode, header};
use axum::response::{IntoResponse as _, Response};
use axum::routing::{get, post};
use serde_json::{Value, json};

/// The stand-in's response to one streamed chat completion: one token of content
/// per event, as many as the request's `max_completion_tokens`, the first one
/// naming the request's `cache_salt` when it states one, then the usage the request
/// asked for with `stream_options.include_usage`, then `[DONE]`. A request that
/// offers `tools` is responded to with a call of its first function alone, its
/// arguments in two deltas, ending at `tool_calls`.
async fn chat(axum::Json(request): axum::Json<Value>) -> Response {
    if let Some(name) = request["tools"][0]["function"]["name"].as_str() {
        let mut events = String::new();
        for (index, delta) in [
            json!({"tool_calls": [{"index": 0, "id": "call-1", "type": "function", "function": {"name": name, "arguments": "{\"city\": "}}]}),
            json!({"tool_calls": [{"index": 0, "function": {"arguments": "\"Paris\"}"}}]}),
        ]
        .into_iter()
        .enumerate()
        {
            let chunk = json!({
                "id": "chat-1",
                "object": "chat.completion.chunk",
                "choices": [{"index": 0, "delta": delta, "finish_reason": null,
                             "logprobs": {"content": [{"token": format!("token_id:{index}"), "logprob": -0.1, "top_logprobs": []}]}}],
            });
            events.push_str(&format!("data: {chunk}\n\n"));
        }
        let end = json!({
            "id": "chat-1",
            "object": "chat.completion.chunk",
            "choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}],
            "usage": {"prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 7},
        });
        events.push_str(&format!("data: {end}\n\ndata: [DONE]\n\n"));
        return Response::builder()
            .header(header::CONTENT_TYPE, "text/event-stream")
            .body(Body::from(events))
            .unwrap_or_default();
    }
    let tokens = request["max_completion_tokens"].as_u64().unwrap_or(1);
    let salt = request["cache_salt"].as_str().map(str::to_owned);
    let mut events = String::new();
    for index in 0..tokens {
        let content = match (&salt, index) {
            (Some(salt), 0) => format!("salt:{salt} "),
            _ => format!("t{index} "),
        };
        let chunk = json!({
            "id": "chat-1",
            "object": "chat.completion.chunk",
            "choices": [{"index": 0, "delta": {"content": content}, "finish_reason": null}],
        });
        events.push_str(&format!("data: {chunk}\n\n"));
    }
    let end = json!({
        "id": "chat-1",
        "object": "chat.completion.chunk",
        "choices": [{"index": 0, "delta": {}, "finish_reason": "length"}],
        "usage": {"prompt_tokens": 5, "completion_tokens": tokens, "total_tokens": 5 + tokens},
    });
    events.push_str(&format!("data: {end}\n\ndata: [DONE]\n\n"));
    Response::builder()
        .header(header::CONTENT_TYPE, "text/event-stream")
        .body(Body::from(events))
        .unwrap_or_default()
}

/// `GET /metrics`: the deployment's totals as a Prometheus exposition, which
/// advance by three requests and two observations after the first reading. A
/// gauge and a histogram's buckets are exposed beside them.
async fn metrics(State(reads): State<Arc<AtomicU32>>) -> Response {
    let read = reads.fetch_add(1, Ordering::SeqCst) + 1;
    let (requests, count, sum) = if read == 1 {
        (5.0, 2, 0.25)
    } else {
        (8.0, 4, 0.75)
    };
    format!(
        "# TYPE evoserve_requests_total counter\n\
         evoserve_requests_total{{replica=\"0\",finish_reason=\"length\"}} {requests}\n\
         # TYPE evoserve_requests_running gauge\n\
         evoserve_requests_running {requests}\n\
         # TYPE evoserve_ttft_seconds histogram\n\
         evoserve_ttft_seconds_bucket{{le=\"+Inf\"}} {count}\n\
         evoserve_ttft_seconds_sum {sum}\n\
         evoserve_ttft_seconds_count {count}\n"
    )
    .into_response()
}

/// Serves `app` on a free local port from a thread of its own, and returns its
/// address.
fn serve_app(app: Router) -> SocketAddr {
    let runtime = tokio::runtime::Runtime::new().expect("a runtime");
    let listener = runtime
        .block_on(tokio::net::TcpListener::bind("127.0.0.1:0"))
        .expect("a free port");
    let address = listener.local_addr().expect("the listener's address");
    std::thread::spawn(move || runtime.block_on(async move { axum::serve(listener, app).await }));
    address
}

/// The stand-in's chat completions and readiness routes.
fn chat_routes() -> Router {
    Router::new()
        .route("/health", get(|| async { "ok" }))
        .route("/v1/chat/completions", post(chat))
}

/// Serves the stand-in, its exposition counting its own reads, and returns its
/// address.
fn serve() -> SocketAddr {
    let reads = Arc::new(AtomicU32::new(0));
    serve_app(chat_routes().route("/metrics", get(metrics).with_state(reads)))
}

/// What the admin stand-in responds from: the file the stand-in executable
/// records an applied package in, and the phase the update ends in right after
/// its trial, if it does.
#[derive(Default)]
struct Admin {
    applied: PathBuf,
    ends: Option<&'static str>,
}

/// The wall clock in nanoseconds since the Unix epoch.
fn now_ns() -> i64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|elapsed| elapsed.as_nanos() as i64)
        .unwrap_or_default()
}

/// `POST /admin/query`: the store's buckets.
async fn query(body: Bytes) -> Response {
    let form: Vec<(String, String)> = serde_urlencoded::from_bytes(&body).expect("a form");
    assert!(form.iter().any(|(key, _)| key == "q"), "a statement");
    axum::Json(json!([
        {"time": now_ns(), "name": "evoserve_requests_total",
         "labels": {"finish_reason": "length", "replica": "0"}, "value": 3.0, "revision": 2},
    ]))
    .into_response()
}

/// `GET /admin/query` as server-sent events: once a package was applied, the
/// update's event reporting its trial, and with it the event of the phase it
/// ended in a millisecond later when it ends at once.
async fn subscribe(State(admin): State<Arc<Admin>>, headers: HeaderMap) -> Response {
    assert_eq!(headers[header::ACCEPT], "text/event-stream");
    let stream = futures::stream::unfold(Some(admin), |admin| async move {
        let admin = admin?;
        while !admin.applied.exists() {
            tokio::time::sleep(std::time::Duration::from_millis(10)).await;
        }
        let trial = now_ns();
        let mut rows = vec![json!({
            "time": trial, "kind": "log", "labels": {"source": "update", "update": "2"},
            "fields": {"phase": "trial", "message": "update 2 serves on trial"}, "revision": 2,
        })];
        if let Some(phase) = admin.ends {
            rows.push(json!({
                "time": trial + 1_000_000, "kind": "log",
                "labels": {"source": "update", "update": "2"},
                "fields": {"phase": phase, "message": "update 2 ended"}, "revision": 2,
            }));
        }
        let rows = Value::Array(rows);
        let message = format!("id: 7\ndata: {rows}\n\n");
        Some((Ok::<_, std::io::Error>(Bytes::from(message)), None))
    });
    // The stream stays open after its message, as the store's does.
    let open = futures::StreamExt::chain(stream, futures::stream::pending());
    Response::builder()
        .header(header::CONTENT_TYPE, "text/event-stream")
        .body(Body::from_stream(open))
        .unwrap_or_default()
}

/// Serves the admin stand-in on a Unix socket at `socket` from a thread of its
/// own; `applied` is where the stand-in executable records an applied package,
/// and `ends` the phase its update ends in right after its trial, if any.
fn serve_admin(socket: &Path, applied: &Path, ends: Option<&'static str>) -> Arc<Admin> {
    let admin = Arc::new(Admin {
        applied: applied.to_owned(),
        ends,
    });
    let runtime = tokio::runtime::Runtime::new().expect("a runtime");
    let listener = runtime
        .block_on(async { tokio::net::UnixListener::bind(socket) })
        .expect("the admin socket");
    let app = Router::new()
        .route("/admin/query", post(query).get(subscribe))
        .with_state(Arc::clone(&admin));
    std::thread::spawn(move || runtime.block_on(async move { axum::serve(listener, app).await }));
    admin
}

/// A profile of one text point over `rows`, sent to the stand-in at `address`.
fn profile(directory: &Path, address: SocketAddr, rows: &Path) -> std::path::PathBuf {
    let path = directory.join("profile.toml");
    let text = format!(
        r#"[servers.standin]
host = "127.0.0.1"
port = {port}
ready_path = "/health"
command = ["sleep", "600"]

[benchmarks.text-standin]
server = "standin"
task = "text"
model = "standin"
dataset = "jsonl"
dataset_path = "{rows}"
load = {{ num_prompts = 3, request_rate = inf, max_concurrency = 2, warmup_requests = 1, seed = 42 }}
sampling = {{ temperature = 0.0, max_tokens = 8, ignore_eos = true, stream = true }}
metrics = {{ output_throughput = "higher" }}
"#,
        port = address.port(),
        rows = rows.display(),
    );
    std::fs::write(&path, text).expect("the profile is written");
    path
}

/// A run measures every row once, each stream carrying the tokens its request
/// asked for with the server's usage, and writes a valid bundle that records
/// the point it measured.
#[test]
fn a_text_point_measures_every_row_and_writes_its_bundle() {
    let directory = tempfile::tempdir().expect("a scratch directory");
    let rows = directory.path().join("rows.jsonl");
    let lines: Vec<String> = (0..3)
        .map(|index| {
            json!({"id": format!("row-{index}"), "prompt": format!("question {index}")}).to_string()
        })
        .collect();
    std::fs::write(&rows, lines.join("\n") + "\n").expect("the rows are written");
    let config = profile(directory.path(), serve(), &rows);
    let output = directory.path().join("results");

    let status = Command::new(env!("CARGO_BIN_EXE_evoserve-eval"))
        .args(["run", "--config"])
        .arg(&config)
        .arg("text-standin")
        .arg("--output-root")
        .arg(&output)
        .env("TMPDIR", directory.path())
        .env(
            "EVOSERVE_MEASURE_LOCK",
            directory.path().join("measure.lock"),
        )
        .status()
        .expect("the evaluator runs");
    let bundle = output.join("text-standin");
    let summary = std::fs::read_to_string(bundle.join("summary.json")).unwrap_or_default();
    assert!(
        status.success(),
        "evoserve-eval run exited with {status}: {summary}"
    );

    let records: Vec<Value> = std::fs::read_to_string(bundle.join("requests.jsonl"))
        .expect("the requests are recorded")
        .lines()
        .map(|line| serde_json::from_str(line).expect("a JSON record"))
        .collect();
    assert_eq!(records.len(), 3);
    for record in &records {
        assert_eq!(record["success"], true, "{record}");
        assert_eq!(record["output_len"], 8, "{record}");
        assert_eq!(record["output_len_source"], "server_usage", "{record}");
    }
    let mut rows: Vec<&str> = records
        .iter()
        .filter_map(|record| record["example"]["id"].as_str())
        .collect();
    rows.sort_unstable();
    assert_eq!(rows, ["row-0", "row-1", "row-2"]);

    let summary: Value = serde_json::from_str(&summary).expect("a JSON summary");
    assert_eq!(summary["validation"]["valid"], true, "{summary}");
    let run: Value = serde_json::from_str(
        &std::fs::read_to_string(bundle.join("run.json")).expect("a run state"),
    )
    .expect("JSON");
    assert_eq!(run["status"], "completed", "{run}");
}

/// What a timeline run of one package change and one change testing its
/// update's trial left: the evaluator's exit status, the bundle's summary and
/// timeline, the packages the stand-in applied, whether the trial's action ran,
/// and the stand-in's origin.
struct PhaseRun {
    success: bool,
    summary: Value,
    timeline: Value,
    applied: String,
    acted: bool,
    origin: String,
    /// The store's rows the bundle kept (`stats.jsonl`).
    buckets: Vec<Value>,
}

/// Runs a timeline point on a server that reports its readiness record: its
/// first change applies a package by running the server's executable again as
/// `serve <package>`, which stays on trial until the trial's action ran (or 10 s
/// passed) when `ends` is `None`; the second acts on the update's trial, which
/// it learns of among the deployment's events read through the admin socket the
/// record names. With `ends`, the update reports that phase a millisecond after
/// its trial began and its command returns at once.
fn phase_run(ends: Option<&'static str>) -> PhaseRun {
    let directory = tempfile::tempdir().expect("a scratch directory");
    let rows = directory.path().join("rows.jsonl");
    std::fs::write(
        &rows,
        json!({"id": "row-0", "prompt": "question"}).to_string() + "\n",
    )
    .expect("the rows are written");
    let package = directory.path().join("next");
    std::fs::create_dir_all(&package).expect("the package's directory");
    // The stand-in executable: served with `--ready-fd N` it writes the serving
    // record there and serves; run again as `serve <package>` it records the
    // package it was given and ends as a converged change does, after the
    // trial's action when its update stays on trial.
    let applied = directory.path().join("applied");
    let acted = directory.path().join("acted");
    let wait = if ends.is_none() {
        format!(
            "for _ in $(seq 1000); do [ -e {acted} ] && break; sleep 0.01; done\n",
            acted = acted.display()
        )
    } else {
        String::new()
    };
    let executable = directory.path().join("standin");
    std::fs::write(
        &executable,
        format!(
            "#!/bin/bash\nif [ \"$3\" = --ready-fd ]; then printf '%s\\n' \"$RECORD\" >&\"$4\"; \
             exec sleep 600; fi\nprintf '%s\\n' \"$2\" >> {applied}\n{wait}\
             echo 'evoserve: revision 2 converged (effect step, 0.1 s)'\n",
            applied = applied.display()
        ),
    )
    .expect("the stand-in is written");
    std::fs::set_permissions(
        &executable,
        std::os::unix::fs::PermissionsExt::from_mode(0o755),
    )
    .expect("the stand-in is executable");
    let socket: PathBuf = directory.path().join("admin.sock");
    let _admin = serve_admin(&socket, &applied, ends);
    let address = serve();

    // The server's command writes its serving record on the descriptor the
    // evaluator appends as `--ready-fd N` ($2 to the script).
    let record = json!({
        "state": "serving", "pid": 1, "instance": null,
        "endpoints": {"admin": format!("unix:{}", socket.display())}, "settings": null,
    });
    let config = directory.path().join("profile.toml");
    let text = format!(
        r#"[servers.standin]
host = "127.0.0.1"
port = {port}
ready_fd = true
command = ["{executable}", "serve", "start"]
environment = {{ RECORD = '{record}' }}

[benchmarks.timeline-standin]
server = "standin"
task = "text"
model = "standin"
dataset = "jsonl"
dataset_path = "{rows}"
load = {{ num_prompts = 1, request_rate = inf, max_concurrency = 1, warmup_requests = 0, seed = 42, duration_s = 0.5 }}
sampling = {{ temperature = 0.0, max_tokens = 4, ignore_eos = true, stream = true }}
metrics = {{ output_throughput = "higher" }}

[[benchmarks.timeline-standin.changes]]
name = "pause"
at_s = 0.1
package = "next"

[[benchmarks.timeline-standin.changes]]
name = "after-trial"
after = "pause"
phase = "trial"
command = ["touch", "{acted}"]
"#,
        port = address.port(),
        rows = rows.display(),
        executable = executable.display(),
        acted = acted.display(),
    );
    std::fs::write(&config, text).expect("the profile is written");
    let output = directory.path().join("results");

    let status = Command::new(env!("CARGO_BIN_EXE_evoserve-eval"))
        .args(["run", "--config"])
        .arg(&config)
        .arg("timeline-standin")
        .arg("--output-root")
        .arg(&output)
        .env("TMPDIR", directory.path())
        .env(
            "EVOSERVE_MEASURE_LOCK",
            directory.path().join("measure.lock"),
        )
        .status()
        .expect("the evaluator runs");
    let bundle = output.join("timeline-standin");
    let read = |name: &str| -> Value {
        std::fs::read_to_string(bundle.join(name))
            .ok()
            .and_then(|text| serde_json::from_str(&text).ok())
            .unwrap_or_default()
    };
    PhaseRun {
        success: status.success(),
        summary: read("summary.json"),
        timeline: read("timeline.json"),
        applied: std::fs::read_to_string(&applied)
            .unwrap_or_default()
            .replace(&package.display().to_string(), "<package>"),
        acted: acted.exists(),
        origin: format!("http://127.0.0.1:{}", address.port()),
        buckets: std::fs::read_to_string(bundle.join("stats.jsonl"))
            .unwrap_or_default()
            .lines()
            .map(|line| serde_json::from_str(line).expect("a JSON row"))
            .collect(),
    }
}

/// A change that tests an update's trial acts while the trial is active: after
/// the trial's event and before the command that began the update returned; the
/// trace records the phase's time and marks the change in its phase, and the
/// run reports how far the store's counters advanced in its window.
#[test]
fn a_change_on_an_update_phase_acts_while_the_phase_is_active() {
    let PhaseRun {
        success,
        summary,
        timeline,
        applied,
        acted,
        origin,
        buckets,
    } = phase_run(None);
    assert!(success, "evoserve-eval run failed: {summary} {timeline}");

    assert_eq!(applied, "<package>\n");
    assert!(acted, "{timeline}");
    let changes = timeline["changes"].as_array().expect("the changes");
    assert_eq!(changes[0]["returncode"], 0, "{timeline}");
    assert!(changes[0].get("error").is_none(), "{timeline}");
    assert!(changes[1].get("error").is_none(), "{timeline}");
    let phase_at = timeline["events"]
        .as_array()
        .expect("the events")
        .iter()
        .find(|event| event["fields"]["phase"] == "trial")
        .and_then(|event| event["at_s"].as_f64())
        .expect("the update's trial among the events");
    let issued = changes[1]["issued_s"]
        .as_f64()
        .expect("the second change's issue");
    let update_ended = changes[0]["ended_s"].as_f64().expect("the update's end");
    assert_eq!(
        changes[1]["phase_at_s"].as_f64(),
        Some(phase_at),
        "{timeline}"
    );
    assert!(phase_at <= issued && issued < update_ended, "{timeline}");
    assert_eq!(changes[1]["in_phase"], true, "{timeline}");

    assert_eq!(summary["validation"]["valid"], true, "{summary}");
    assert_eq!(
        summary["validation"]["checks"]["changes_in_phase"], true,
        "{summary}"
    );
    let observed = &summary["server_metrics"][&origin];
    assert_eq!(observed["available"], true, "{summary}");
    assert_eq!(
        observed["counter_deltas"],
        json!({
            r#"evoserve_requests_total{finish_reason="length",replica="0"}"#: 3.0,
            "evoserve_ttft_seconds_count": 2.0,
            "evoserve_ttft_seconds_sum": 0.5,
        }),
        "{summary}"
    );
    assert_eq!(buckets.len(), 1);
    assert_eq!(buckets[0]["origin"], origin.as_str());
    assert_eq!(buckets[0]["name"], "evoserve_requests_total");
}

/// An update that leaves its trial before the change testing it could act (it
/// commits a millisecond after the trial began and its command returns) leaves
/// that change unapplied, its action not run: the run is not a valid run of its
/// point.
#[test]
fn a_change_on_a_phase_that_ended_is_not_applied_and_invalidates_the_run() {
    let PhaseRun {
        success,
        summary,
        timeline,
        acted,
        ..
    } = phase_run(Some("committed"));
    assert!(!success, "{summary} {timeline}");
    assert!(!acted, "{timeline}");
    let changes = timeline["changes"].as_array().expect("the changes");
    assert!(changes[0].get("error").is_none(), "{timeline}");
    assert!(changes[1].get("error").is_some(), "{timeline}");
    assert!(changes[1].get("issued_s").is_none(), "{timeline}");
    assert_eq!(summary["validation"]["valid"], false, "{summary}");
    assert_eq!(
        summary["validation"]["checks"]["changes_applied"], false,
        "{summary}"
    );
}

/// A deployment whose store's exposition takes the reading and never responds
/// fails the point once the point's response bound (`request_timeout_s`) has
/// passed, its run state naming the store that did not respond: the point
/// neither waits for the reading without end nor completes without it.
#[test]
fn a_point_whose_store_does_not_respond_fails_within_its_response_bound() {
    let directory = tempfile::tempdir().expect("a scratch directory");
    let rows = directory.path().join("rows.jsonl");
    std::fs::write(
        &rows,
        json!({"id": "row-0", "prompt": "question"}).to_string() + "\n",
    )
    .expect("the rows are written");
    // The deployment states an admin socket, and its exposition holds every
    // reading unanswered.
    let socket = directory.path().join("admin.sock");
    let _listener = std::os::unix::net::UnixListener::bind(&socket).expect("the admin socket");
    let address = serve_app(chat_routes().route(
        "/metrics",
        get(|| async {
            std::future::pending::<()>().await;
            "never"
        }),
    ));
    let executable = directory.path().join("standin");
    std::fs::write(
        &executable,
        "#!/bin/bash\nprintf '%s\\n' \"$RECORD\" >&\"$4\"\nexec sleep 600\n",
    )
    .expect("the stand-in is written");
    std::fs::set_permissions(
        &executable,
        std::os::unix::fs::PermissionsExt::from_mode(0o755),
    )
    .expect("the stand-in is executable");
    let record = json!({
        "state": "serving", "pid": 1, "instance": null,
        "endpoints": {"admin": format!("unix:{}", socket.display())}, "settings": null,
    });
    let config = directory.path().join("profile.toml");
    let text = format!(
        r#"[servers.standin]
host = "127.0.0.1"
port = {port}
ready_fd = true
command = ["{executable}", "serve", "start"]
environment = {{ RECORD = '{record}' }}

[benchmarks.text-standin]
server = "standin"
task = "text"
model = "standin"
dataset = "jsonl"
dataset_path = "{rows}"
load = {{ num_prompts = 1, request_rate = inf, max_concurrency = 1, warmup_requests = 0, seed = 42, request_timeout_s = 1.0 }}
sampling = {{ temperature = 0.0, max_tokens = 4, ignore_eos = true, stream = true }}
metrics = {{ output_throughput = "higher" }}
"#,
        port = address.port(),
        rows = rows.display(),
        executable = executable.display(),
    );
    std::fs::write(&config, text).expect("the profile is written");
    let output = directory.path().join("results");

    let mut run = Command::new(env!("CARGO_BIN_EXE_evoserve-eval"))
        .args(["run", "--config"])
        .arg(&config)
        .arg("text-standin")
        .arg("--output-root")
        .arg(&output)
        .env("TMPDIR", directory.path())
        .env(
            "EVOSERVE_MEASURE_LOCK",
            directory.path().join("measure.lock"),
        )
        .spawn()
        .expect("the evaluator runs");
    // Far longer than the point's one-second bound and the server's start.
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(60);
    let status = loop {
        if let Some(status) = run.try_wait().expect("the evaluator's status") {
            break status;
        }
        if std::time::Instant::now() > deadline {
            let _ = run.kill();
            panic!("the evaluator still waits for the store after a minute");
        }
        std::thread::sleep(std::time::Duration::from_millis(100));
    };
    assert!(!status.success(), "the point fails without its reading");

    let state: Value = serde_json::from_str(
        &std::fs::read_to_string(output.join("text-standin").join("run.json"))
            .expect("a run state"),
    )
    .expect("JSON");
    assert_eq!(state["status"], "failed", "{state}");
    let message = state["error"]["message"].as_str().unwrap_or_default();
    assert!(
        message.contains(&format!("127.0.0.1:{}/metrics", address.port()))
            && message.contains("did not respond"),
        "{state}"
    );
}

/// A shifting timeline load sends, in each interval of its mixes, only the
/// rows of the mix in force, records the intervals, and sends a row's `tools`,
/// recording the function call a stream responds with as a complete response.
#[test]
fn a_shifting_load_sends_each_mixs_rows_in_its_interval() {
    let directory = tempfile::tempdir().expect("a scratch directory");
    let rows = directory.path().join("rows.jsonl");
    let tools = json!([{"type": "function", "function": {"name": "weather", "parameters": {"type": "object"}}}]);
    let lines = [
        json!({"id": "long-0", "prompt": "a long prompt", "metadata": {"mix": "prompts"}}),
        json!({"id": "long-1", "prompt": "another long prompt", "metadata": {"mix": "prompts"}}),
        json!({"id": "call-0", "prompt": "the weather in Paris?", "tools": tools, "metadata": {"mix": "generations"}}),
    ];
    let text: Vec<String> = lines.iter().map(Value::to_string).collect();
    std::fs::write(&rows, text.join("\n") + "\n").expect("the rows are written");
    let address = serve();
    let config = directory.path().join("profile.toml");
    std::fs::write(
        &config,
        format!(
            r#"[servers.standin]
host = "127.0.0.1"
port = {port}
ready_path = "/health"
command = ["sleep", "600"]

[benchmarks.shifting]
server = "standin"
task = "text"
model = "standin"
dataset = "jsonl"
dataset_path = "{rows}"
sampling = {{ temperature = 0.0, max_tokens = 4, ignore_eos = false, stream = true }}
metrics = {{ output_throughput = "higher" }}

[benchmarks.shifting.load]
num_prompts = 3
request_rate = 40.0
warmup_requests = 0
seed = 42
duration_s = 2.0

[[benchmarks.shifting.load.mix]]
name = "prompts"
duration_s = 0.5
request_rate = 40.0

[[benchmarks.shifting.load.mix]]
name = "generations"
duration_s = 0.5
request_rate = 20.0
"#,
            port = address.port(),
            rows = rows.display(),
        ),
    )
    .expect("the profile is written");
    let output = directory.path().join("results");
    let status = Command::new(env!("CARGO_BIN_EXE_evoserve-eval"))
        .args(["run", "--config"])
        .arg(&config)
        .arg("shifting")
        .arg("--output-root")
        .arg(&output)
        .env("TMPDIR", directory.path())
        .env(
            "EVOSERVE_MEASURE_LOCK",
            directory.path().join("measure.lock"),
        )
        .status()
        .expect("the evaluator runs");
    let bundle = output.join("shifting");
    let summary = std::fs::read_to_string(bundle.join("summary.json")).unwrap_or_default();
    assert!(
        status.success(),
        "evoserve-eval run exited with {status}: {summary}"
    );

    let timeline: Value = serde_json::from_str(
        &std::fs::read_to_string(bundle.join("timeline.json")).expect("a timeline"),
    )
    .expect("JSON");
    let start = timeline["load_start"].as_f64().expect("the load's start");
    let mixes = timeline["mixes"].as_array().expect("the mixes' intervals");
    let names: Vec<&str> = mixes
        .iter()
        .filter_map(|mix| mix["name"].as_str())
        .collect();
    assert_eq!(names, ["prompts", "generations", "prompts", "generations"]);

    let records: Vec<Value> = std::fs::read_to_string(bundle.join("requests.jsonl"))
        .expect("the requests are recorded")
        .lines()
        .map(|line| serde_json::from_str(line).expect("a JSON record"))
        .collect();
    assert!(records.len() > 8, "{} requests", records.len());
    for record in &records {
        let submitted = record["scheduled_time"].as_f64().expect("a submission") - start;
        let mix = mixes
            .iter()
            .find(|mix| {
                mix["start_s"].as_f64().unwrap_or(f64::MAX) <= submitted
                    && submitted < mix["end_s"].as_f64().unwrap_or(f64::MAX)
            })
            .expect("a mix in force at every submission");
        let row = record["example"]["id"].as_str().expect("a row");
        let expected = if mix["name"] == "prompts" {
            "long-"
        } else {
            "call-"
        };
        assert!(row.starts_with(expected), "{row} submitted in {mix}");
        assert_eq!(record["success"], true, "{record}");
        if row == "call-0" {
            assert_eq!(record["finish_reason"], "tool_calls", "{record}");
            assert_eq!(record["tool_calls"][0]["name"], "weather", "{record}");
            assert_eq!(
                record["tool_calls"][0]["arguments"], "{\"city\": \"Paris\"}",
                "{record}"
            );
            assert_eq!(record["token_ids"], json!([0, 1]), "{record}");
        }
    }
}

/// A timeline load with `quiet_s` leaves the deployment without a request for
/// that long after its warm-up and again after its last stream ended, recording
/// both intervals, and a row's `cache_salt` reaches its request.
#[test]
fn a_quiet_load_records_its_rests_and_sends_each_rows_salt() {
    let directory = tempfile::tempdir().expect("a scratch directory");
    let rows = directory.path().join("rows.jsonl");
    let lines = [
        json!({"id": "a-0", "prompt": "a tenant's prompt", "cache_salt": "tenant-a"}),
        json!({"id": "b-0", "prompt": "another tenant's prompt"}),
    ];
    let text: Vec<String> = lines.iter().map(Value::to_string).collect();
    std::fs::write(&rows, text.join("\n") + "\n").expect("the rows are written");
    let address = serve();
    let config = directory.path().join("profile.toml");
    std::fs::write(
        &config,
        format!(
            r#"[servers.standin]
host = "127.0.0.1"
port = {port}
ready_path = "/health"
command = ["sleep", "600"]

[benchmarks.quiet]
server = "standin"
task = "text"
model = "standin"
dataset = "jsonl"
dataset_path = "{rows}"
sampling = {{ temperature = 0.0, max_tokens = 2, ignore_eos = false, stream = true }}
metrics = {{ output_throughput = "higher" }}
load = {{ num_prompts = 2, request_rate = inf, max_concurrency = 2, warmup_requests = 1, seed = 42, duration_s = 0.5, quiet_s = 0.4 }}
"#,
            port = address.port(),
            rows = rows.display(),
        ),
    )
    .expect("the profile is written");
    let output = directory.path().join("results");
    let status = Command::new(env!("CARGO_BIN_EXE_evoserve-eval"))
        .args(["run", "--config"])
        .arg(&config)
        .arg("quiet")
        .arg("--output-root")
        .arg(&output)
        .env("TMPDIR", directory.path())
        .env(
            "EVOSERVE_MEASURE_LOCK",
            directory.path().join("measure.lock"),
        )
        .status()
        .expect("the evaluator runs");
    let bundle = output.join("quiet");
    let summary = std::fs::read_to_string(bundle.join("summary.json")).unwrap_or_default();
    assert!(
        status.success(),
        "evoserve-eval run exited with {status}: {summary}"
    );

    let timeline: Value = serde_json::from_str(
        &std::fs::read_to_string(bundle.join("timeline.json")).expect("a timeline"),
    )
    .expect("JSON");
    let quiet: Vec<(f64, f64)> = timeline["quiet"]
        .as_array()
        .expect("the quiet intervals")
        .iter()
        .map(|interval| {
            (
                interval["start"].as_f64().expect("a start"),
                interval["end"].as_f64().expect("an end"),
            )
        })
        .collect();
    assert_eq!(quiet.len(), 2, "{timeline}");
    for (start, end) in &quiet {
        assert!(end - start >= 0.4, "{start}..{end}");
    }

    let records: Vec<Value> = std::fs::read_to_string(bundle.join("requests.jsonl"))
        .expect("the requests are recorded")
        .lines()
        .map(|line| serde_json::from_str(line).expect("a JSON record"))
        .collect();
    assert!(!records.is_empty());
    let offset = timeline["clock_offset"]
        .as_f64()
        .expect("the clock's offset");
    for record in &records {
        // Every measured request ran between the two rests.
        let sent = record["client_send_time"].as_f64().expect("a send time") + offset;
        let ended = record["final_event_time"].as_f64().expect("an end") + offset;
        assert!(quiet[0].1 <= sent && ended <= quiet[1].0, "{record}");
        let salted = record["generated_text"]
            .as_str()
            .is_some_and(|text| text.starts_with("salt:tenant-a "));
        assert_eq!(salted, record["example"]["id"] == "a-0", "{record}");
    }
}

/// A closed loop's stream waits `failure_delay_s` after a request that failed
/// before it issues its next, so a server that refuses every request is offered
/// a bounded number of them; each record is on disk in `requests.jsonl`.
#[test]
fn a_closed_loop_waits_after_a_failed_request() {
    let runtime = tokio::runtime::Runtime::new().expect("a runtime");
    let listener = runtime
        .block_on(tokio::net::TcpListener::bind("127.0.0.1:0"))
        .expect("a free port");
    let address = listener.local_addr().expect("the listener's address");
    let app = Router::new()
        .route("/health", get(|| async { "ok" }))
        .route(
            "/v1/chat/completions",
            post(|| async { (StatusCode::SERVICE_UNAVAILABLE, "restarting").into_response() }),
        );
    std::thread::spawn(move || runtime.block_on(async move { axum::serve(listener, app).await }));

    let directory = tempfile::tempdir().expect("a scratch directory");
    let rows = directory.path().join("rows.jsonl");
    std::fs::write(
        &rows,
        json!({"id": "row-0", "prompt": "question"}).to_string() + "\n",
    )
    .expect("the rows are written");
    let config = directory.path().join("profile.toml");
    std::fs::write(
        &config,
        format!(
            r#"[servers.refusing]
host = "127.0.0.1"
port = {port}
ready_path = "/health"
command = ["sleep", "600"]

[benchmarks.refused]
server = "refusing"
task = "text"
model = "standin"
dataset = "jsonl"
dataset_path = "{rows}"
sampling = {{ temperature = 0.0, max_tokens = 4, ignore_eos = false, stream = true }}
metrics = {{ output_throughput = "higher" }}
load = {{ num_prompts = 1, request_rate = inf, max_concurrency = 2, warmup_requests = 0, seed = 42, duration_s = 1.0, failure_delay_s = 0.4 }}
"#,
            port = address.port(),
            rows = rows.display(),
        ),
    )
    .expect("the profile is written");
    let output = directory.path().join("results");
    Command::new(env!("CARGO_BIN_EXE_evoserve-eval"))
        .args(["run", "--config"])
        .arg(&config)
        .arg("refused")
        .arg("--output-root")
        .arg(&output)
        .env("TMPDIR", directory.path())
        .env(
            "EVOSERVE_MEASURE_LOCK",
            directory.path().join("measure.lock"),
        )
        .status()
        .expect("the evaluator runs");
    let records: Vec<Value> =
        std::fs::read_to_string(output.join("refused").join("requests.jsonl"))
            .expect("the requests are recorded")
            .lines()
            .map(|line| serde_json::from_str(line).expect("a JSON record"))
            .collect();
    // Two streams for 1 s, each issuing at t = 0 and then every 0.4 s at most.
    assert!(
        !records.is_empty() && records.len() <= 8,
        "{} requests",
        records.len()
    );
    assert!(records.iter().all(|record| record["success"] == false));
}

/// Runs `evoserve-eval run` on `config`'s point `point` into `output`, with the
/// measurement lock `lock` and the further variables `environment`; its exit
/// status and its standard error.
fn run_point(
    config: &Path,
    point: &str,
    output: &Path,
    lock: Option<&Path>,
    environment: &[(&str, &str)],
) -> (std::process::ExitStatus, String) {
    let mut command = Command::new(env!("CARGO_BIN_EXE_evoserve-eval"));
    command
        .args(["run", "--config"])
        .arg(config)
        .arg(point)
        .arg("--output-root")
        .arg(output)
        .env_remove("EVOSERVE_MEASURE_LOCK")
        .envs(environment.iter().copied());
    if let Some(lock) = lock {
        command.env("EVOSERVE_MEASURE_LOCK", lock);
    }
    let result = command.output().expect("the evaluator runs");
    (
        result.status,
        String::from_utf8_lossy(&result.stderr).into_owned(),
    )
}

/// One row of text, written as `rows.jsonl` under `directory`.
fn one_row(directory: &Path) -> PathBuf {
    let rows = directory.join("rows.jsonl");
    std::fs::write(
        &rows,
        json!({"id": "row-0", "prompt": "question"}).to_string() + "\n",
    )
    .expect("the rows are written");
    rows
}

/// Every file under `directory`, read as text (lossily).
fn every_file(directory: &Path) -> Vec<(PathBuf, String)> {
    let mut files = Vec::new();
    let mut pending = vec![directory.to_owned()];
    while let Some(current) = pending.pop() {
        for entry in std::fs::read_dir(&current).into_iter().flatten().flatten() {
            let path = entry.path();
            if path.is_dir() {
                pending.push(path);
            } else {
                let bytes = std::fs::read(&path).unwrap_or_default();
                files.push((path, String::from_utf8_lossy(&bytes).into_owned()));
            }
        }
    }
    files
}

/// A credential given to the server, through the profile's environment, a
/// reference in its command, or the evaluator's own environment, reaches the
/// server but no file of the result, nor the plan: the bundle names the
/// withheld variables, keeps a withheld reference as written, and records the
/// value of a variable the profile publishes.
#[test]
fn shareable_provenance_holds_no_credential_the_launch_passes() {
    let directory = tempfile::tempdir().expect("a scratch directory");
    let rows = one_row(directory.path());
    let address = serve();
    let received = directory.path().join("received");
    let config = directory.path().join("profile.toml");
    std::fs::write(
        &config,
        format!(
            r#"[servers.standin]
host = "127.0.0.1"
port = {port}
ready_path = "/health"
publish_environment = ["EVAL_PUBLIC_SETTING"]
command = ["sh", "-c", 'printf "%s|%s|%s" "$1" "$PROFILE_TOKEN" "$INHERITED_TOKEN" > {received}; exec sleep 600', "standin", "--token=${{EVAL_SYNTHETIC_SECRET}}"]
environment = {{ PROFILE_TOKEN = "synthetic-profile-literal-5d1c", EVAL_PUBLIC_SETTING = "${{EVAL_SYNTHETIC_PUBLIC}}" }}

[benchmarks.text-standin]
server = "standin"
task = "text"
model = "standin"
dataset = "jsonl"
dataset_path = "{rows}"
load = {{ num_prompts = 1, request_rate = inf, max_concurrency = 1, warmup_requests = 0, seed = 42 }}
sampling = {{ temperature = 0.0, max_tokens = 2, ignore_eos = true, stream = true }}
metrics = {{ output_throughput = "higher" }}
"#,
            port = address.port(),
            received = received.display(),
            rows = rows.display(),
        ),
    )
    .expect("the profile is written");
    let secrets = [
        ("EVAL_SYNTHETIC_SECRET", "synthetic-secret-9f3e"),
        ("INHERITED_TOKEN", "synthetic-inherited-77ab"),
        ("EVAL_SYNTHETIC_PUBLIC", "public-value-1"),
    ];
    let output = directory.path().join("results");
    let (status, stderr) = run_point(
        &config,
        "text-standin",
        &output,
        Some(&directory.path().join("measure.lock")),
        &secrets,
    );
    assert!(status.success(), "{stderr}");

    // The launch configuration reached the server whole.
    assert_eq!(
        std::fs::read_to_string(&received).expect("the server recorded its inputs"),
        "--token=synthetic-secret-9f3e|synthetic-profile-literal-5d1c|synthetic-inherited-77ab"
    );
    let withheld = [
        "synthetic-secret-9f3e",
        "synthetic-profile-literal-5d1c",
        "synthetic-inherited-77ab",
    ];
    let files = every_file(&output);
    assert!(!files.is_empty());
    for (path, text) in &files {
        for secret in withheld {
            assert!(!text.contains(secret), "{} holds {secret}", path.display());
        }
    }
    let plan = Command::new(env!("CARGO_BIN_EXE_evoserve-eval"))
        .args(["plan", "--config"])
        .arg(&config)
        .arg("text-standin")
        .envs(secrets)
        .output()
        .expect("the plan runs");
    let plan = String::from_utf8_lossy(&plan.stdout).into_owned();
    assert!(plan.contains("--token=${EVAL_SYNTHETIC_SECRET}"), "{plan}");
    for secret in withheld {
        assert!(!plan.contains(secret), "the plan holds {secret}: {plan}");
    }

    let summary: Value = serde_json::from_str(
        &std::fs::read_to_string(output.join("text-standin/summary.json")).expect("a summary"),
    )
    .expect("JSON");
    let launch = &summary["launch"];
    assert_eq!(
        launch["command"][4], "--token=${EVAL_SYNTHETIC_SECRET}",
        "{launch}"
    );
    assert_eq!(
        launch["environment"]["EVAL_PUBLIC_SETTING"],
        "public-value-1"
    );
    let names = |key: &str| -> Vec<String> {
        launch[key]
            .as_array()
            .expect("a list of names")
            .iter()
            .filter_map(|name| name.as_str().map(str::to_owned))
            .collect()
    };
    let (withheld, inherited) = (
        names("environment_withheld"),
        names("environment_inherited"),
    );
    for name in ["PROFILE_TOKEN", "INHERITED_TOKEN", "EVAL_SYNTHETIC_SECRET"] {
        assert!(withheld.iter().any(|known| known == name), "{launch}");
    }
    assert!(
        inherited.iter().any(|name| name == "INHERITED_TOKEN"),
        "{launch}"
    );
    assert!(
        !inherited.iter().any(|name| name == "PROFILE_TOKEN"),
        "{launch}"
    );
}

/// A server that reports its client endpoint in its readiness record receives
/// the point's requests there, whatever port the profile states.
#[test]
fn requests_go_to_the_client_endpoint_the_readiness_record_reports() {
    let directory = tempfile::tempdir().expect("a scratch directory");
    let rows = one_row(directory.path());
    let address = serve();
    // A port nothing listens on, which the profile states.
    let stated = std::net::TcpListener::bind("127.0.0.1:0")
        .and_then(|listener| listener.local_addr())
        .expect("a free port")
        .port();
    let record = json!({
        "state": "serving", "pid": 1, "instance": null,
        "endpoints": {"client": format!("127.0.0.1:{}", address.port())}, "settings": null,
    });
    let config = directory.path().join("profile.toml");
    std::fs::write(
        &config,
        format!(
            r#"[servers.standin]
host = "127.0.0.1"
port = {stated}
ready_fd = true
command = ["sh", "-c", 'printf "%s\n" "$RECORD" >&$2; exec sleep 600', "standin"]
environment = {{ RECORD = '{record}' }}

[benchmarks.text-standin]
server = "standin"
task = "text"
model = "standin"
dataset = "jsonl"
dataset_path = "{rows}"
load = {{ num_prompts = 1, request_rate = inf, max_concurrency = 1, warmup_requests = 1, seed = 42 }}
sampling = {{ temperature = 0.0, max_tokens = 2, ignore_eos = true, stream = true }}
metrics = {{ output_throughput = "higher" }}
"#,
            rows = rows.display(),
        ),
    )
    .expect("the profile is written");
    let output = directory.path().join("results");
    let (status, stderr) = run_point(
        &config,
        "text-standin",
        &output,
        Some(&directory.path().join("measure.lock")),
        &[],
    );
    let summary: Value = serde_json::from_str(
        &std::fs::read_to_string(output.join("text-standin/summary.json")).unwrap_or_default(),
    )
    .unwrap_or_default();
    assert!(status.success(), "{stderr} {summary}");
    assert_eq!(
        summary["base_urls"],
        json!([format!("http://127.0.0.1:{}", address.port())])
    );
    assert_eq!(summary["ok_count"], 1, "{summary}");
}

/// The evaluator takes the host's measurement lock that `EVOSERVE_MEASURE_LOCK`
/// names: through the descriptor of a launcher that holds it and runs the
/// evaluator under it; it refuses to run while another process holds it, or
/// when no lock is named.
#[test]
fn the_measurement_lock_is_one_domain_with_the_launchers() {
    let directory = tempfile::tempdir().expect("a scratch directory");
    let rows = directory.path().join("rows.jsonl");
    let lines: Vec<String> = (0..3)
        .map(|index| json!({"id": format!("row-{index}"), "prompt": "question"}).to_string())
        .collect();
    std::fs::write(&rows, lines.join("\n") + "\n").expect("the rows are written");
    let config = profile(directory.path(), serve(), &rows);
    let lock = directory.path().join("measure.lock");

    // A launcher holding the lock (flock(1) passes its descriptor down).
    let launched = Command::new("flock")
        .arg("-x")
        .arg(&lock)
        .arg(env!("CARGO_BIN_EXE_evoserve-eval"))
        .args(["run", "--config"])
        .arg(&config)
        .arg("text-standin")
        .arg("--output-root")
        .arg(directory.path().join("under-launcher"))
        .env("EVOSERVE_MEASURE_LOCK", &lock)
        .output()
        .expect("flock runs the evaluator");
    assert!(
        launched.status.success(),
        "{}",
        String::from_utf8_lossy(&launched.stderr)
    );

    // Another process holds it: this one's descriptor is not inherited.
    let holder = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(&lock)
        .expect("the lock opens");
    // SAFETY: flock(2) on a descriptor this test owns.
    let held = unsafe {
        libc::flock(
            std::os::fd::AsRawFd::as_raw_fd(&holder),
            libc::LOCK_EX | libc::LOCK_NB,
        )
    };
    assert_eq!(held, 0);
    let (status, stderr) = run_point(
        &config,
        "text-standin",
        &directory.path().join("while-held"),
        Some(&lock),
        &[],
    );
    assert_eq!(status.code(), Some(1), "{stderr}");
    assert!(stderr.contains("holds the measurement lock"), "{stderr}");
    assert!(!directory.path().join("while-held/text-standin").exists());
    drop(holder);

    let (status, stderr) = run_point(
        &config,
        "text-standin",
        &directory.path().join("unnamed"),
        None,
        &[],
    );
    assert_eq!(status.code(), Some(1), "{stderr}");
    assert!(stderr.contains("EVOSERVE_MEASURE_LOCK"), "{stderr}");
}

/// A GSM8K run records the identity of the checkpoint its server's package
/// states, read once the server serves: each file's SHA-256 (a dot-named
/// download state excluded) and their digest.
#[test]
fn a_gsm8k_run_records_the_content_of_the_checkpoint_it_served() {
    let directory = tempfile::tempdir().expect("a scratch directory");
    let checkpoint = directory.path().join("checkpoint");
    std::fs::create_dir_all(checkpoint.join(".cache")).expect("the checkpoint's directory");
    std::fs::write(checkpoint.join("config.json"), "{\"layers\": 2}\n").expect("config");
    std::fs::write(checkpoint.join("model.safetensors"), [7_u8; 4096]).expect("weights");
    std::fs::write(checkpoint.join(".cache/download.lock"), "state").expect("tool state");
    let package = directory.path().join("cell");
    std::fs::create_dir_all(&package).expect("the package's directory");
    std::fs::write(
        package.join("Cargo.toml"),
        format!(
            "[package]\nname = \"cell\"\nversion = \"0.1.0\"\nedition = \"2024\"\n\n\
             [package.metadata.evoserve]\nmodel_dir = \"{}\"\n",
            checkpoint.display()
        ),
    )
    .expect("the package's manifest");
    let rows = directory.path().join("gsm8k.jsonl");
    std::fs::write(
        &rows,
        json!({"question": "1 + 1?", "answer": "two\n#### 2"}).to_string() + "\n",
    )
    .expect("the rows are written");
    let address = serve();
    let config = directory.path().join("profile.toml");
    std::fs::write(
        &config,
        format!(
            r#"[servers.cell]
host = "127.0.0.1"
port = {port}
ready_path = "/health"
command = ["sh", "-c", "exec sleep 600", "standin", "serve", "{package}"]

[benchmarks.gsm8k-cell]
server = "cell"
task = "gsm8k"
model = "standin"
dataset = "gsm8k"
dataset_path = "{rows}"
load = {{ num_prompts = 1, request_rate = inf, max_concurrency = 1, warmup_requests = 0, seed = 42 }}
sampling = {{ temperature = 0.0, max_tokens = 2 }}
metrics = {{ accuracy = "higher" }}
"#,
            port = address.port(),
            package = package.display(),
            rows = rows.display(),
        ),
    )
    .expect("the profile is written");
    let output = directory.path().join("results");
    let (_, stderr) = run_point(
        &config,
        "gsm8k-cell",
        &output,
        Some(&directory.path().join("measure.lock")),
        &[],
    );
    let summary: Value = serde_json::from_str(
        &std::fs::read_to_string(output.join("gsm8k-cell/summary.json")).unwrap_or_default(),
    )
    .unwrap_or_default();

    let digest = |bytes: &[u8]| -> String {
        use sha2::Digest as _;
        sha2::Sha256::digest(bytes)
            .iter()
            .map(|byte| format!("{byte:02x}"))
            .collect()
    };
    let (config_digest, weights_digest) = (digest(b"{\"layers\": 2}\n"), digest(&[7_u8; 4096]));
    let identity = &summary["launch"]["checkpoint"];
    assert_eq!(
        identity["files"],
        json!({"config.json": config_digest, "model.safetensors": weights_digest}),
        "{stderr} {summary}"
    );
    assert_eq!(
        identity["sha256"],
        digest(
            format!("config.json\0{config_digest}\nmodel.safetensors\0{weights_digest}\n")
                .as_bytes()
        )
    );
    assert_eq!(
        identity["locator"]["model_dir"],
        checkpoint.display().to_string()
    );
}

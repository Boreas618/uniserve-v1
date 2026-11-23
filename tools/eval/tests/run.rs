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
/// records an applied package in.
#[derive(Default)]
struct Admin {
    applied: PathBuf,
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
/// update's event reporting its trial.
async fn subscribe(State(admin): State<Arc<Admin>>, headers: HeaderMap) -> Response {
    assert_eq!(headers[header::ACCEPT], "text/event-stream");
    let stream = futures::stream::unfold(Some(admin), |admin| async move {
        let admin = admin?;
        while !admin.applied.exists() {
            tokio::time::sleep(std::time::Duration::from_millis(10)).await;
        }
        let rows = json!([{
            "time": now_ns(), "kind": "log", "labels": {"source": "update", "update": "2"},
            "fields": {"phase": "trial", "message": "update 2 serves on trial"}, "revision": 2,
        }]);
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
/// own; `applied` is where the stand-in executable records an applied package.
fn serve_admin(socket: &Path, applied: &Path) -> Arc<Admin> {
    let admin = Arc::new(Admin {
        applied: applied.to_owned(),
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

/// A timeline point on a server that reports its readiness record applies its
/// change's package by running the server's executable again as `serve
/// <package>`, waits for the update's phase among the deployment's events read
/// through the admin socket the record names, and reports how far the store's
/// counters advanced in its window.
#[test]
fn a_timeline_point_changes_and_observes_the_deployment_through_its_admin_socket() {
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
    // package it was given and ends as a converged change does.
    let applied = directory.path().join("applied");
    let executable = directory.path().join("standin");
    std::fs::write(
        &executable,
        format!(
            "#!/bin/bash\nif [ \"$3\" = --ready-fd ]; then printf '%s\\n' \"$RECORD\" >&\"$4\"; \
             exec sleep 600; fi\nprintf '%s\\n' \"$2\" >> {applied}\n\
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
    let _admin = serve_admin(&socket, &applied);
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
command = ["true"]
"#,
        port = address.port(),
        rows = rows.display(),
        executable = executable.display(),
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
        .status()
        .expect("the evaluator runs");
    let bundle = output.join("timeline-standin");
    let summary = std::fs::read_to_string(bundle.join("summary.json")).unwrap_or_default();
    let timeline = std::fs::read_to_string(bundle.join("timeline.json")).unwrap_or_default();
    assert!(
        status.success(),
        "evoserve-eval run exited with {status}: {summary} {timeline}"
    );

    assert_eq!(
        std::fs::read_to_string(&applied).expect("the package was applied"),
        format!("{}\n", package.display())
    );
    let timeline: Value = serde_json::from_str(&timeline).expect("a JSON timeline");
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
    assert!(
        changes[1]["issued_s"]
            .as_f64()
            .expect("the second change's issue")
            >= phase_at,
        "{timeline}"
    );

    let summary: Value = serde_json::from_str(&summary).expect("a JSON summary");
    assert_eq!(summary["validation"]["valid"], true, "{summary}");
    let origin = format!("http://127.0.0.1:{}", address.port());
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
    let buckets: Vec<Value> = std::fs::read_to_string(bundle.join("stats.jsonl"))
        .expect("the store's buckets are kept")
        .lines()
        .map(|line| serde_json::from_str(line).expect("a JSON row"))
        .collect();
    assert_eq!(buckets.len(), 1);
    assert_eq!(buckets[0]["origin"], origin.as_str());
    assert_eq!(buckets[0]["name"], "evoserve_requests_total");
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

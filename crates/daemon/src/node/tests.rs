//! End-to-end node server tests: admin query/command refusal, graceful shutdown drain,
//! and backlog serving across exec adoption.

use std::sync::Arc;
use std::time::Duration;

use anyhow::Result;
use axum::http::StatusCode;
use serde_json::{Value, json};
use tokio::io::{AsyncRead, AsyncReadExt as _, AsyncWrite, AsyncWriteExt as _};
use tokio::net::TcpStream;
use tokio_util::sync::CancellationToken;

use super::serve::{Deployment, First, START, Start, run};
use crate::config::{AdminConfig, Config, Stated};
use crate::http::Ready;
use crate::http::admin;
use crate::http::command;
use crate::http::handlers::video_jobs::VideoJobs;
use crate::http::listener::Listener;
use crate::leader::Leader;
use crate::package::Package;
use crate::package::revision::{KEPT, Revisions};
use crate::test_support::{SERVED_MODEL, served_engine};

async fn exchange(
    mut stream: impl AsyncRead + AsyncWrite + Unpin,
    head: &str,
    body: &[u8],
) -> (String, Vec<u8>) {
    stream.write_all(head.as_bytes()).await.unwrap();
    stream.write_all(body).await.unwrap();
    let mut response = Vec::new();
    stream.read_to_end(&mut response).await.unwrap();
    let split = response
        .windows(4)
        .position(|window| window == b"\r\n\r\n")
        .unwrap();
    let head = String::from_utf8(response[..split].to_vec()).unwrap();
    (head, response[split + 4..].to_vec())
}

fn chat_body(tokens: u32, stream: bool) -> Value {
    json!({
        "model": SERVED_MODEL,
        "messages": [{"role": "user", "content": "prompt"}],
        "max_completion_tokens": tokens,
        "temperature": 0,
        "allowed_token_ids": [u32::from(b'a')],
        "stream": stream,
    })
}

async fn loopback() -> (Listener, String) {
    loopback_at("127.0.0.1").await
}

async fn loopback_at(host: &str) -> (Listener, String) {
    let listener = Listener::bind(&AdminConfig {
        host: host.to_owned(),
        port: 0,
        ..AdminConfig::default()
    })
    .await
    .unwrap();
    let address = listener.endpoint().unwrap().to_string();
    (listener, address)
}

fn spawn_server(
    engine: &Arc<Leader>,
    listener: Listener,
    config: Config,
    runtime: &std::path::Path,
    shutdown: &CancellationToken,
) -> tokio::task::JoinHandle<Result<()>> {
    let engine = Arc::clone(engine);
    let shutdown = shutdown.clone();
    let runtime = service::RuntimeDirectory::within(runtime).unwrap();
    tokio::spawn(async move {
        let instance = service::Instance::create(&runtime, "daemon")?;
        let admin = admin::Listener::bind(instance.path())?;
        let ready = Ready::new(None, instance.path());
        let token = shutdown.clone();
        let jobs = Arc::new(VideoJobs::new(
            config.video_job_config.clone(),
            token.child_token(),
        ));
        let recorder = engine.recorder().clone();
        let brought = Deployment {
            config: config.clone(),
            stated: Stated::default(),
            leader: engine,
            jobs,
            adopted: Vec::new(),
            idle: Vec::new(),
            daemon: None,
            token,
            change: None,
            refused: None,
            commanded: None,
            previous: None,
        };
        let state = tempfile::tempdir()?;
        let revisions = Arc::new(Revisions::open(state.path().join("sim"))?);
        let start = Start {
            options: config,
            deployment: "sim".to_owned(),
            revisions,
            recorder,
            instance,
            ready,
            shutdown,
        };
        let command = command::Listener::bind(&crate::test_support::unique_deployment())?;
        run(
            start,
            listener,
            admin,
            command,
            First::Serving(Box::new(brought)),
        )
        .await
    })
}

#[tokio::test(flavor = "multi_thread")]
async fn a_node_refuses_what_a_start_refuses() {
    let leader = Arc::new(served_engine(crate::test_support::CHAT));
    let config = leader.serving_config();
    let package = Package::of("sim", config.clone()).unwrap();

    let state = tempfile::tempdir().unwrap();
    let revisions = Arc::new(Revisions::open(state.path().join("sim")).unwrap());
    let changes = proto::reload::changes(None, &package.config);
    let first = revisions
        .begin(&package, START, None, &changes, false)
        .unwrap();
    revisions.converged(first, 0.0, KEPT).unwrap();

    let runtime = tempfile::tempdir().unwrap();
    let runtime = service::RuntimeDirectory::within(runtime.path()).unwrap();
    let instance = service::Instance::create(&runtime, "daemon").unwrap();
    let listener = Listener::bind(&AdminConfig::default()).await.unwrap();
    let admin = admin::Listener::bind(instance.path()).unwrap();
    let socket = instance.path().join("admin.sock");
    let shutdown = CancellationToken::new();
    let jobs = Arc::new(VideoJobs::new(
        config.video_job_config.clone(),
        shutdown.child_token(),
    ));
    let recorder = leader.recorder().clone();
    let brought = Deployment {
        config: config.clone(),
        stated: package.stated.clone(),
        leader,
        jobs,
        adopted: Vec::new(),
        idle: Vec::new(),
        daemon: None,
        token: shutdown.clone(),
        change: None,
        refused: None,
        commanded: None,
        previous: None,
    };
    let start = Start {
        options: config.clone(),
        deployment: "sim".to_owned(),
        revisions: Arc::clone(&revisions),
        recorder,
        ready: Ready::new(None, instance.path()),
        instance,
        shutdown: shutdown.clone(),
    };
    let deployment = crate::test_support::unique_deployment();
    let command = command::Listener::bind(&deployment).unwrap();
    let node = tokio::spawn(run(
        start,
        listener,
        admin,
        command,
        First::Serving(Box::new(brought)),
    ));
    let connect = || async {
        loop {
            if let Ok(stream) = tokio::net::UnixStream::connect(&socket).await {
                break stream;
            }
            tokio::task::yield_now().await;
        }
    };

    loop {
        let (head, body) = exchange(
            connect().await,
            "GET /admin/query?q=SELECT%20fields%5B'state'%5D%20AS%20state%20FROM%20events%20\
             WHERE%20kind%20%3D%20'log'%20AND%20labels%5B'source'%5D%20%3D%20'node' \
             HTTP/1.1\r\nhost: node\r\nconnection: close\r\n\r\n",
            b"",
        )
        .await;
        assert!(head.starts_with("HTTP/1.1 200"), "{head}");
        let rows: serde_json::Value = serde_json::from_slice(&body).unwrap();
        if rows == serde_json::json!([{ "state": "serving" }]) {
            break;
        }
        assert_eq!(rows, serde_json::json!([]), "{rows}");
        tokio::time::sleep(Duration::from_millis(10)).await;
    }

    let mut invalid = config.clone();
    invalid.mem_fraction_static = 2.0;
    let crates = tempfile::tempdir().unwrap();
    for (name, options) in [("sim", &invalid), ("other", &config)] {
        let directory = crates.path().join(name);
        let pkg = Package::of(name, options.clone()).unwrap();
        crate::package::write(&pkg, &directory).unwrap();
        std::fs::create_dir_all(directory.join("src")).unwrap();
        std::fs::write(directory.join("src/main.rs"), "fn main() {}\n").unwrap();
        let mut manifest = std::fs::read_to_string(directory.join("Cargo.toml")).unwrap();
        manifest.push_str("\n[workspace]\n");
        std::fs::write(directory.join("Cargo.toml"), manifest).unwrap();

        let stream = tokio::net::UnixStream::connect(command::socket(&deployment).unwrap())
            .await
            .unwrap();
        let (reader, mut writer) = stream.into_split();
        let submit = command::Submit::Package {
            address: directory.to_string_lossy().into_owned(),
            image: std::path::PathBuf::from("/proc/self/exe"),
        };
        let mut line = serde_json::to_vec(&submit).unwrap();
        line.push(b'\n');
        writer.write_all(&line).await.unwrap();
        let mut response = String::new();
        tokio::io::AsyncBufReadExt::read_line(
            &mut tokio::io::BufReader::new(reader),
            &mut response,
        )
        .await
        .unwrap();
        let report: command::Report = serde_json::from_str(&response).unwrap();
        let command::Report::Ended {
            record: None,
            refused: Some(refused),
        } = report
        else {
            panic!("{name}: {report:?}");
        };
        let named = if name == "sim" {
            "mem_fraction_static"
        } else {
            "named other"
        };
        assert!(refused.contains(named), "{name}: {refused}");
    }
    assert_eq!(revisions.current().unwrap(), Some(1));

    let form = b"q=SELECT+name+FROM+stats";
    let (head, _) = exchange(
        connect().await,
        &format!(
            "POST /admin/query HTTP/1.1\r\nhost: node\r\nconnection: close\r\n\
             content-type: application/x-www-form-urlencoded\r\ncontent-length: {}\r\n\r\n",
            form.len()
        ),
        form,
    )
    .await;
    assert!(head.starts_with("HTTP/1.1 200"), "{head}");
    let (head, _) = exchange(
        connect().await,
        "GET /admin/query?q=SELECT%20nothing%20FROM%20nowhere HTTP/1.1\r\n\
         host: node\r\nconnection: close\r\n\r\n",
        b"",
    )
    .await;
    assert!(head.starts_with("HTTP/1.1 400"), "{head}");

    for route in [
        "GET /admin/status",
        "GET /admin/events",
        "POST /admin/pause_generation",
        "POST /admin/restart",
        "POST /admin/profile",
        "GET /metrics",
    ] {
        let (head, _) = exchange(
            connect().await,
            &format!("{route} HTTP/1.1\r\nhost: node\r\nconnection: close\r\n\r\n"),
            b"",
        )
        .await;
        assert!(head.starts_with("HTTP/1.1 404"), "{route}: {head}");
    }

    shutdown.cancel();
    node.await.unwrap().unwrap();
}

#[tokio::test]
async fn shutdown_drains_requests_in_flight_and_refuses_new_connections() {
    let engine = Arc::new(served_engine(crate::test_support::CHAT));
    let (listener, address) = loopback_at("127.84.0.1").await;
    let runtime = tempfile::tempdir().unwrap();
    let shutdown = CancellationToken::new();
    let server = spawn_server(
        &engine,
        listener,
        Config::default(),
        runtime.path(),
        &shutdown,
    );

    let response = reqwest::Client::new()
        .post(format!("http://{address}/v1/chat/completions"))
        .header("content-type", "application/json")
        .body(chat_body(16, true).to_string())
        .send()
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    shutdown.cancel();

    let body = response.text().await.unwrap();
    assert!(body.trim_end().ends_with("data: [DONE]"), "{body}");
    tokio::time::timeout(Duration::from_secs(10), server)
        .await
        .unwrap()
        .unwrap()
        .unwrap();
    assert!(TcpStream::connect(&address).await.is_err());
}

#[tokio::test(flavor = "multi_thread")]
async fn an_adopted_deployment_responds_to_the_requests_its_listener_held() {
    let engine = Arc::new(served_engine(crate::test_support::CHAT));
    let (listener, address) = loopback().await;

    let mut waiting = Vec::new();
    for _ in 0..8 {
        let body = chat_body(1, false).to_string();
        let mut connection = TcpStream::connect(&address).await.unwrap();
        connection
            .write_all(
                format!(
                    "POST /v1/chat/completions HTTP/1.1\r\nhost: test\r\n\
                     content-type: application/json\r\ncontent-length: {}\r\n\
                     connection: close\r\n\r\n{body}",
                    body.len()
                )
                .as_bytes(),
            )
            .await
            .unwrap();
        waiting.push(connection);
    }

    let runtime = tempfile::tempdir().unwrap();
    let shutdown = CancellationToken::new();
    let server = spawn_server(
        &engine,
        listener,
        Config::default(),
        runtime.path(),
        &shutdown,
    );
    for mut connection in waiting {
        let mut response = Vec::new();
        connection.read_to_end(&mut response).await.unwrap();
        let response = String::from_utf8_lossy(&response);
        assert!(response.starts_with("HTTP/1.1 200"), "{response}");
    }

    shutdown.cancel();
    tokio::time::timeout(Duration::from_secs(10), server)
        .await
        .unwrap()
        .unwrap()
        .unwrap();
}

#[tokio::test(start_paused = true)]
async fn shutdown_stops_waiting_when_its_budget_runs_out() {
    let engine = Arc::new(served_engine(crate::test_support::CHAT));
    let (listener, address) = loopback().await;
    let runtime = tempfile::tempdir().unwrap();
    let budget = Duration::from_secs(30);
    let mut config = Config::default();
    config.server_config.shutdown_timeout = budget;
    let shutdown = CancellationToken::new();
    let server = spawn_server(&engine, listener, config, runtime.path(), &shutdown);

    let mut connection = TcpStream::connect(&address).await.unwrap();
    connection
        .write_all(
            b"POST /v1/chat/completions HTTP/1.1\r\nhost: test\r\n\
              content-type: application/json\r\ncontent-length: 64\r\n\
              expect: 100-continue\r\n\r\n",
        )
        .await
        .unwrap();
    let mut head = [0_u8; 25];
    connection.read_exact(&mut head).await.unwrap();
    assert!(head.starts_with(b"HTTP/1.1 100 Continue"));

    shutdown.cancel();
    let cancelled = tokio::time::Instant::now();
    tokio::time::sleep(budget - Duration::from_millis(1)).await;
    assert!(
        !server.is_finished(),
        "the server stopped waiting before its budget ran out"
    );
    tokio::time::timeout(budget, server)
        .await
        .expect("the server stops waiting once its budget ran out")
        .unwrap()
        .unwrap();
    assert!(tokio::time::Instant::now() >= cancelled + budget);
}

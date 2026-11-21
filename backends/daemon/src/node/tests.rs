//! End-to-end node server tests: command refusal, observation events, and connection-layer
//! loopback + graceful shutdown without Axum or HTTP frameworks in the daemon.

use std::sync::Arc;
use std::time::Duration;

use tokio::io::{AsyncBufReadExt as _, AsyncReadExt as _, AsyncWriteExt as _};
use tokio::net::TcpStream;
use tokio_util::sync::CancellationToken;

use super::serve::{Deployment, First, START, Start, run};
use crate::config::{AdminConfig, Config};
use crate::connections::command;
use crate::connections::listener::Listener;
use crate::connections::ready::Ready;
use crate::connections::{ByteDecision, ConnectionManager};
use crate::observation::Kind;
use crate::package::Package;
use crate::package::revision::{KEPT, Revisions};
use crate::test_support::scripted_leader;

#[tokio::test(flavor = "multi_thread")]
async fn a_node_refuses_invalid_or_mismatched_package_submissions() {
    let leader = Arc::new(scripted_leader());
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
    let shutdown = CancellationToken::new();
    let recorder = leader.recorder().clone();
    let connections = ConnectionManager::new(64 * 1024);
    let brought = Deployment {
        config: config.clone(),
        stated: package.stated.clone(),
        leader,
        daemon: None,
        streams: Vec::new(),
        token: shutdown.clone(),
        next: super::handoff::Next::Serve,
        refused: None,
        commanded: None,
        previous: None,
    };
    let start = Start {
        options: config.clone(),
        deployment: "sim".to_owned(),
        revisions: Arc::clone(&revisions),
        recorder: recorder.clone(),
        ready: Ready::new(None, instance.path()),
        instance,
        connections,
        shutdown: shutdown.clone(),
    };
    let deployment = crate::test_support::unique_deployment();
    let command = command::Listener::bind(&deployment).unwrap();
    let node = tokio::spawn(run(
        start,
        listener,
        command,
        First::Serving(Box::new(brought)),
    ));

    // Wait until the node records that it entered `serving`.
    let deadline = tokio::time::Instant::now() + Duration::from_secs(5);
    loop {
        let serving = recorder.store().events_after(0, 64).into_iter().any(|e| {
            e.kind == Kind::Log
                && e.labels.get("source").map(String::as_str) == Some("node")
                && e.fields.get("state").and_then(|v| v.as_str()) == Some("serving")
        });
        if serving {
            break;
        }
        assert!(tokio::time::Instant::now() < deadline, "node did not enter serving");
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
        tokio::io::BufReader::new(reader)
            .read_line(&mut response)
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

    shutdown.cancel();
    node.await.unwrap().unwrap();
}

#[tokio::test(flavor = "multi_thread")]
async fn node_accepts_connections_through_shm_manager_and_stops_cleanly() {
    let leader = Arc::new(scripted_leader());
    let config = Config::default();
    let listener = Listener::bind(&AdminConfig {
        host: "127.0.0.1".to_owned(),
        port: 0,
        ..AdminConfig::default()
    })
    .await
    .unwrap();
    let address = listener.endpoint().unwrap().to_string();

    let connections = ConnectionManager::new(64 * 1024);
    connections.set_consumer(Some(Arc::new(|_id, _gen, bytes| {
        let Some(end) = bytes.windows(4).position(|w| w == b"\r\n\r\n") else {
            return ByteDecision::NeedMore;
        };
        ByteDecision::Commit {
            consumed: end + 4,
            response: b"HTTP/1.1 200 OK\r\ncontent-length: 2\r\nconnection: close\r\n\r\nok".to_vec(),
            close_after: true,
        }
    })));

    let runtime = tempfile::tempdir().unwrap();
    let runtime = service::RuntimeDirectory::within(runtime.path()).unwrap();
    let instance = service::Instance::create(&runtime, "daemon").unwrap();
    let state = tempfile::tempdir().unwrap();
    let revisions = Arc::new(Revisions::open(state.path().join("sim")).unwrap());
    let shutdown = CancellationToken::new();
    let recorder = leader.recorder().clone();
    let brought = Deployment {
        config: config.clone(),
        stated: crate::config::Stated::default(),
        leader,
        daemon: None,
        streams: Vec::new(),
        token: shutdown.clone(),
        next: super::handoff::Next::Serve,
        refused: None,
        commanded: None,
        previous: None,
    };
    let start = Start {
        options: config,
        deployment: "sim".to_owned(),
        revisions,
        recorder,
        ready: Ready::new(None, instance.path()),
        instance,
        connections,
        shutdown: shutdown.clone(),
    };
    let command = command::Listener::bind(&crate::test_support::unique_deployment()).unwrap();
    let server = tokio::spawn(run(
        start,
        listener,
        command,
        First::Serving(Box::new(brought)),
    ));

    let mut client = TcpStream::connect(&address).await.unwrap();
    client
        .write_all(b"GET /health HTTP/1.1\r\nhost: localhost\r\n\r\n")
        .await
        .unwrap();
    let mut response = Vec::new();
    client.read_to_end(&mut response).await.unwrap();
    assert!(
        String::from_utf8_lossy(&response).starts_with("HTTP/1.1 200 OK"),
        "{}",
        String::from_utf8_lossy(&response)
    );

    shutdown.cancel();
    tokio::time::timeout(Duration::from_secs(10), server)
        .await
        .unwrap()
        .unwrap()
        .unwrap();
    assert!(TcpStream::connect(&address).await.is_err());
}

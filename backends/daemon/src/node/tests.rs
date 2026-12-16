//! End-to-end node server tests: command refusal, observation events, and connection-layer
//! loopback + graceful shutdown without Axum or HTTP frameworks in the daemon.

use std::sync::Arc;
use std::time::Duration;

use tokio::io::{AsyncBufReadExt as _, AsyncReadExt as _, AsyncWriteExt as _};
use tokio::net::TcpStream;
use tokio_util::sync::CancellationToken;

use super::serve::{Deployment, First, START, Start, run};
use crate::config::{AdminConfig, Config};
use crate::connections::ConnectionManager;
use crate::connections::command;
use crate::connections::listener::Listener;
use crate::connections::ready::Ready;
use crate::observation::Kind;
use crate::package::Package;
use crate::package::revision::Revisions;
use crate::test_support::{SERVED_MODEL, leader_over, scripted_client, scripted_leader};

#[tokio::test(flavor = "multi_thread")]
async fn a_node_refuses_invalid_or_mismatched_package_submissions() {
    let leader = Arc::new(scripted_leader());
    let config = leader.serving_config();
    let package = Package::of("sim", config.clone()).unwrap();

    let state = tempfile::tempdir().unwrap();
    let revisions = Arc::new(Revisions::open(state.path().join("sim")).unwrap());
    let changes = proto::reload::changes(None, &package.config);
    let first = revisions
        .begin(
            &package,
            START,
            None,
            &changes,
            false,
            &proto::checkpoint::Locks::default(),
        )
        .unwrap();
    revisions.converged(first, 0.0, (None, None)).unwrap();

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
        next: super::checkpoint::Next::Serve,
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
        assert!(
            tokio::time::Instant::now() < deadline,
            "node did not enter serving"
        );
        tokio::time::sleep(Duration::from_millis(10)).await;
    }

    let mut invalid = config.clone();
    invalid.engine.mem_fraction_static = Some(2.0);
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

    let runtime = tempfile::tempdir().unwrap();
    let runtime = service::RuntimeDirectory::within(runtime.path()).unwrap();
    let instance = service::Instance::create(&runtime, "daemon").unwrap();
    let state = tempfile::tempdir().unwrap();
    let revisions = Arc::new(Revisions::open(state.path().join("sim")).unwrap());
    let shutdown = CancellationToken::new();
    let recorder = leader.recorder().clone();
    let brought = Deployment {
        config: config.clone(),
        stated: crate::config::ExplicitKeys::default(),
        leader,
        daemon: None,
        streams: Vec::new(),
        token: shutdown.clone(),
        next: super::checkpoint::Next::Serve,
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

/// A node serving `leader`'s deployment on a listener of the loopback interface, until
/// `shutdown`: its client endpoint and its task.
async fn serve_node(
    leader: Arc<crate::leader::Leader>,
    shutdown: &CancellationToken,
) -> (String, tokio::task::JoinHandle<anyhow::Result<()>>) {
    let config = Config::default();
    let listener = Listener::bind(&AdminConfig {
        host: "127.0.0.1".to_owned(),
        port: 0,
        ..AdminConfig::default()
    })
    .await
    .unwrap();
    let address = listener.endpoint().unwrap().to_string();
    let directory = tempfile::tempdir().unwrap();
    let runtime = service::RuntimeDirectory::within(directory.path()).unwrap();
    let instance = service::Instance::create(&runtime, "daemon").unwrap();
    let state = tempfile::tempdir().unwrap();
    let revisions = Arc::new(Revisions::open(state.path().join("sim")).unwrap());
    let recorder = leader.recorder().clone();
    let brought = Deployment {
        config: config.clone(),
        stated: crate::config::ExplicitKeys::default(),
        leader,
        daemon: None,
        streams: Vec::new(),
        token: shutdown.clone(),
        next: super::checkpoint::Next::Serve,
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
        connections: ConnectionManager::new(64 * 1024),
        shutdown: shutdown.clone(),
    };
    let command = command::Listener::bind(&crate::test_support::unique_deployment()).unwrap();
    let node = tokio::spawn(async move {
        // The runtime and state directories live as long as the node.
        let _kept = (directory, runtime, state);
        run(start, listener, command, First::Serving(Box::new(brought))).await
    });
    (address, node)
}

/// A node coming down lends its controllers the node's `stopping` event before it stops its
/// engines, so a controller can leave what it registered the deployment in (a discovery service).
#[tokio::test(flavor = "multi_thread")]
async fn a_node_coming_down_lends_its_controllers_the_stopping_event() {
    let (client, engine) = scripted_client(1, |_| Vec::new());
    let leader = Arc::new(leader_over(SERVED_MODEL.to_owned(), vec![Arc::new(client)]));
    let shutdown = CancellationToken::new();
    let (_, node) = serve_node(leader, &shutdown).await;

    // The controllers are called as the deployment serves; then the node comes down.
    let deadline = std::time::Instant::now() + Duration::from_secs(10);
    while engine.tuned.try_recv().is_err() {
        assert!(
            std::time::Instant::now() < deadline,
            "the controllers are called as the node serves"
        );
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    shutdown.cancel();
    tokio::time::timeout(Duration::from_secs(10), node)
        .await
        .unwrap()
        .unwrap()
        .unwrap();

    let lent: Vec<(String, String)> = engine
        .tuned
        .try_iter()
        .flat_map(|call| call.events)
        .map(|event| (event.source, event.kind))
        .collect();
    assert!(
        lent.contains(&("node".to_owned(), "stopping".to_owned())),
        "{lent:?}"
    );
}

/// Options a controller proposes that the deployment refuses write no revision: the controllers
/// are lent a `revision` event of kind `refused` naming the controller as its submitter and the
/// refusal's reason.
#[tokio::test(flavor = "multi_thread")]
async fn a_refused_proposal_is_lent_to_the_controllers() {
    // The scripted controller proposes other options at every call that lends events (the
    // node's `serving` event first); this node runs no daemon, so their package cannot start.
    let (client, engine) = scripted_client(1, |_| Vec::new());
    let leader = Arc::new(leader_over(SERVED_MODEL.to_owned(), vec![Arc::new(client)]));
    let shutdown = CancellationToken::new();
    let (_, node) = serve_node(leader, &shutdown).await;

    let deadline = std::time::Instant::now() + Duration::from_secs(10);
    let refused = loop {
        let lent = engine
            .tuned
            .try_iter()
            .flat_map(|call| call.events)
            .find(|event| event.source == "revision" && event.kind == "refused");
        if let Some(event) = lent {
            break event;
        }
        assert!(
            std::time::Instant::now() < deadline,
            "no refusal was lent to the controllers"
        );
        tokio::time::sleep(Duration::from_millis(10)).await;
    };
    assert_eq!(
        refused.labels.get("submitter").map(String::as_str),
        Some("stepping")
    );
    assert!(
        refused
            .labels
            .get("reason")
            .is_some_and(|reason| !reason.is_empty()),
        "{refused:?}"
    );

    shutdown.cancel();
    tokio::time::timeout(Duration::from_secs(10), node)
        .await
        .unwrap()
        .unwrap()
        .unwrap();
}

/// A compute request whose handler delivers its response elsewhere (`Request::reply_to`): its
/// connection receives the acknowledgement alone and takes the next request at once, while each
/// response goes, after its preamble, to a connection the node dials to the address the handler
/// named, which closes once the response finished.
#[tokio::test(flavor = "multi_thread")]
async fn a_response_delivered_elsewhere_goes_to_a_dialed_connection() {
    use tokio::net::TcpListener;

    let home = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let home_address = home.local_addr().unwrap().to_string();
    let (client, _engine) = scripted_client(1, |_| {
        vec![proto::request::Event::Finished {
            reason: proto::request::FinishReason::Stop,
            stop_reason: None,
            prompt_tokens: 4,
            completion_tokens: 1,
        }]
    });
    let mut config = Config::default();
    config.checkpoint.model = Some(SERVED_MODEL.to_owned());
    config.service.server.egress = vec![home_address.clone()];
    let leader = Arc::new(crate::test_support::leader_serving(
        config,
        crate::config::ModelKind::Chat,
        vec![Arc::new(client)],
    ));
    let shutdown = CancellationToken::new();
    let (address, node) = serve_node(leader, &shutdown).await;

    // Two requests back to back on one connection: each is acknowledged there.
    let mut requests = TcpStream::connect(&address).await.unwrap();
    let line = format!("REPLY {home_address}\n");
    requests
        .write_all(format!("{line}{line}").as_bytes())
        .await
        .unwrap();
    let mut read = Vec::new();
    let acknowledged = tokio::time::timeout(Duration::from_secs(10), async {
        while read.len() < b"ACK\nACK\n".len() {
            let mut chunk = [0u8; 64];
            let n = requests.read(&mut chunk).await.unwrap();
            assert!(n > 0, "the request connection closed");
            read.extend_from_slice(&chunk[..n]);
        }
    })
    .await;
    assert!(acknowledged.is_ok(), "{:?}", String::from_utf8_lossy(&read));
    assert_eq!(read, b"ACK\nACK\n");

    // Each response arrives on a connection of its own, which closes after it.
    for _ in 0..2 {
        let (mut delivered, _) = tokio::time::timeout(Duration::from_secs(10), home.accept())
            .await
            .unwrap()
            .unwrap();
        let mut response = Vec::new();
        tokio::time::timeout(
            Duration::from_secs(10),
            delivered.read_to_end(&mut response),
        )
        .await
        .unwrap()
        .unwrap();
        assert_eq!(
            String::from_utf8_lossy(&response),
            "PREAMBLE\nEVENT\nDONE\n"
        );
    }

    shutdown.cancel();
    tokio::time::timeout(Duration::from_secs(10), node)
        .await
        .unwrap()
        .unwrap()
        .unwrap();
}

/// A streamed response that waits `server_config.stream_keep_alive` for its next event, once it
/// wrote its first bytes, has its handler format a keep-alive, and again after each further wait.
#[tokio::test(flavor = "multi_thread")]
async fn a_stream_waiting_for_its_next_event_is_kept_alive() {
    // One token, then nothing: the request runs on without another event.
    let (client, _engine) = scripted_client(1, |_| {
        vec![proto::request::Event::TextToken {
            id: 7,
            logprob: None,
        }]
    });
    let mut config = Config::default();
    config.checkpoint.model = Some(SERVED_MODEL.to_owned());
    config.service.server.stream_keep_alive = Duration::from_millis(50);
    let leader = Arc::new(crate::test_support::leader_serving(
        config,
        crate::config::ModelKind::Chat,
        vec![Arc::new(client)],
    ));
    let shutdown = CancellationToken::new();
    let (address, _node) = serve_node(leader, &shutdown).await;

    let mut connection = TcpStream::connect(&address).await.unwrap();
    connection
        .write_all(crate::test_support::STREAM)
        .await
        .unwrap();
    let response = tokio::time::timeout(
        Duration::from_secs(10),
        read_until(&mut connection, &mut Vec::new(), b"IDLE\nIDLE\n"),
    )
    .await
    .unwrap();
    assert_eq!(String::from_utf8_lossy(&response), "EVENT\nIDLE\nIDLE\n");
    shutdown.cancel();
}

/// A request through the client listener is traced under one trace id, which the daemon gives
/// it as it receives it and hands its engine with its bytes: the daemon's stages of it
/// (`receive`, `route`, `submit`, `send`), read through the observation store's `events` table
/// as SQL reads them, name that id, and so does its `request` event, which joins the two.
#[tokio::test(flavor = "multi_thread")]
async fn a_request_s_spans_and_event_name_its_trace_id() {
    let (client, engine) = scripted_client(1, |_| {
        vec![proto::request::Event::Finished {
            reason: proto::request::FinishReason::Stop,
            stop_reason: None,
            prompt_tokens: 4,
            completion_tokens: 1,
        }]
    });
    let mut config = Config::default();
    config.checkpoint.model = Some(SERVED_MODEL.to_owned());
    let leader = Arc::new(crate::test_support::leader_serving(
        config,
        crate::config::ModelKind::Chat,
        vec![Arc::new(client)],
    ));
    let store = leader.recorder().store().clone();
    let shutdown = CancellationToken::new();
    let (address, node) = serve_node(leader, &shutdown).await;

    let mut connection = TcpStream::connect(&address).await.unwrap();
    connection
        .write_all(crate::test_support::COMPUTE)
        .await
        .unwrap();
    let response = tokio::time::timeout(
        Duration::from_secs(10),
        read_until(&mut connection, &mut Vec::new(), b"DONE\n"),
    )
    .await
    .unwrap();
    assert_eq!(String::from_utf8_lossy(&response), "EVENT\nDONE\n");

    // The engine was handed the trace id with the bytes, and its request carries it.
    let trace = engine
        .submitted
        .recv_timeout(Duration::from_secs(10))
        .unwrap()
        .trace();
    assert_ne!(trace, 0);

    // The request's spans and its event, as a statement over `events` reads them.
    let named = |rows: &[serde_json::Value], kind: &str| -> Vec<serde_json::Value> {
        rows.iter()
            .filter(|row| row["kind"] == kind)
            .filter(|row| row["fields"]["request"].as_str() == Some(&trace.to_string()))
            .cloned()
            .collect()
    };
    let read = || async {
        let filter = ["span".to_owned(), "request".to_owned()];
        let mut cursor = store.cursor("events", &filter).await.unwrap();
        let rows: serde_json::Value =
            serde_json::from_slice(&cursor.fetch(usize::MAX, usize::MAX)).unwrap();
        rows.as_array().unwrap().clone()
    };
    // The response's last write ends its `send` and the request's record follows its end: both
    // are read once the response is.
    let rows = tokio::time::timeout(Duration::from_secs(10), async {
        loop {
            let rows = read().await;
            if named(&rows, "request").len() == 1 && named(&rows, "span").len() >= 4 {
                return rows;
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
    })
    .await
    .unwrap();

    let spans = named(&rows, "span");
    let mut stages: Vec<&str> = spans
        .iter()
        .map(|row| row["fields"]["stage"].as_str().unwrap())
        .collect();
    stages.sort_unstable();
    assert_eq!(stages, ["receive", "route", "send", "submit"]);
    for span in &spans {
        assert_eq!(span["labels"]["process"], "daemon", "{span}");
        let time = |field: &str| {
            span["fields"][field]
                .as_str()
                .unwrap()
                .parse::<u64>()
                .unwrap()
        };
        assert!(time("start") <= time("end"), "{span}");
    }
    // The stages follow the request's path: received, routed, submitted, then sent.
    let start = |stage: &str| {
        spans
            .iter()
            .find(|row| row["fields"]["stage"] == stage)
            .and_then(|row| row["fields"]["start"].as_str())
            .unwrap()
            .parse::<u64>()
            .unwrap()
    };
    assert!(start("receive") <= start("route"));
    assert!(start("route") <= start("submit"));
    assert!(start("submit") <= start("send"));

    shutdown.cancel();
    tokio::time::timeout(Duration::from_secs(10), node)
        .await
        .unwrap()
        .unwrap()
        .unwrap();
}

/// The peer of a response delivered elsewhere asks to end it by sending on the dialed
/// connection (Dynamo's response plane sends `stop` or `kill` there): the response's request is
/// cancelled in its engine and the dialed connection closes.
#[tokio::test(flavor = "multi_thread")]
async fn a_peer_that_speaks_on_a_delivered_response_cancels_its_request() {
    use tokio::net::TcpListener;

    let home = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let home_address = home.local_addr().unwrap().to_string();
    // The request generates one token and goes on generating.
    let (client, engine) = scripted_client(1, |_| {
        vec![proto::request::Event::TextToken {
            id: 7,
            logprob: None,
        }]
    });
    let mut config = Config::default();
    config.checkpoint.model = Some(SERVED_MODEL.to_owned());
    config.service.server.egress = vec![home_address.clone()];
    let leader = Arc::new(crate::test_support::leader_serving(
        config,
        crate::config::ModelKind::Chat,
        vec![Arc::new(client)],
    ));
    let shutdown = CancellationToken::new();
    let (address, node) = serve_node(leader, &shutdown).await;

    let mut requests = TcpStream::connect(&address).await.unwrap();
    requests
        .write_all(format!("REPLY {home_address}\n").as_bytes())
        .await
        .unwrap();
    let (mut delivered, _) = tokio::time::timeout(Duration::from_secs(10), home.accept())
        .await
        .unwrap()
        .unwrap();
    let mut response = Vec::new();
    while !response.ends_with(b"EVENT\n") {
        let mut chunk = [0u8; 64];
        let n = tokio::time::timeout(Duration::from_secs(10), delivered.read(&mut chunk))
            .await
            .unwrap()
            .unwrap();
        assert!(n > 0, "{:?}", String::from_utf8_lossy(&response));
        response.extend_from_slice(&chunk[..n]);
    }
    assert_eq!(String::from_utf8_lossy(&response), "PREAMBLE\nEVENT\n");

    // The peer asks to end the response: its request is cancelled and the connection closes.
    delivered.write_all(b"stop").await.unwrap();
    let mut rest = Vec::new();
    tokio::time::timeout(Duration::from_secs(10), delivered.read_to_end(&mut rest))
        .await
        .unwrap()
        .unwrap();
    assert!(rest.is_empty(), "{:?}", String::from_utf8_lossy(&rest));
    let deadline = std::time::Instant::now() + Duration::from_secs(10);
    loop {
        let cancelled = engine.commands.try_iter().any(|command| {
            matches!(
                command.kind,
                Some(proto::request::wire::command::Kind::Cancel(_))
            )
        });
        if cancelled {
            break;
        }
        assert!(
            std::time::Instant::now() < deadline,
            "the engine was not told to cancel the request"
        );
        tokio::time::sleep(Duration::from_millis(10)).await;
    }

    shutdown.cancel();
    tokio::time::timeout(Duration::from_secs(10), node)
        .await
        .unwrap()
        .unwrap()
        .unwrap();
}

/// A client that closes its connection while its request computes ends the request in its
/// engine, though the engine sent no event since the request was submitted: a response that is
/// one document (a prompt's long prefill, `max_tokens = 1`) and a stream whose head has not
/// left alike.
#[tokio::test(flavor = "multi_thread")]
async fn a_client_that_closes_its_connection_cancels_its_silent_request() {
    for request in [crate::test_support::COMPUTE, crate::test_support::STREAM] {
        // The request computes and sends nothing.
        let (client, engine) = scripted_client(1, |_| Vec::new());
        let mut config = Config::default();
        config.checkpoint.model = Some(SERVED_MODEL.to_owned());
        let leader = Arc::new(crate::test_support::leader_serving(
            config,
            crate::config::ModelKind::Chat,
            vec![Arc::new(client)],
        ));
        let shutdown = CancellationToken::new();
        let (address, node) = serve_node(leader, &shutdown).await;

        let mut connection = TcpStream::connect(&address).await.unwrap();
        connection.write_all(request).await.unwrap();
        engine
            .submitted
            .recv_timeout(Duration::from_secs(10))
            .expect("the request reaches its engine");
        // The response waits for its first event once its submission returns: closing only then
        // leaves the request silent in that wait, rather than ending it before the wait began
        // (a close the response finds at once).
        tokio::time::sleep(Duration::from_millis(200)).await;
        drop(connection);

        let label = String::from_utf8_lossy(request);
        let deadline = std::time::Instant::now() + Duration::from_secs(10);
        loop {
            let cancelled = engine.commands.try_iter().any(|command| {
                matches!(
                    command.kind,
                    Some(proto::request::wire::command::Kind::Cancel(_))
                )
            });
            if cancelled {
                break;
            }
            assert!(
                std::time::Instant::now() < deadline,
                "the engine was not told to cancel the {label:?} request its client left"
            );
            tokio::time::sleep(Duration::from_millis(10)).await;
        }

        shutdown.cancel();
        tokio::time::timeout(Duration::from_secs(10), node)
            .await
            .unwrap()
            .unwrap()
            .unwrap();
    }
}

/// Reads from `client` into `read` until it holds `delimiter`; returns the bytes through it.
async fn read_until(client: &mut TcpStream, read: &mut Vec<u8>, delimiter: &[u8]) -> Vec<u8> {
    loop {
        if let Some(at) = read
            .windows(delimiter.len())
            .position(|window| window == delimiter)
        {
            return read.drain(..at + delimiter.len()).collect();
        }
        let mut chunk = [0u8; 4096];
        let count = tokio::time::timeout(Duration::from_secs(10), client.read(&mut chunk))
            .await
            .expect("the subscription's next bytes arrive")
            .unwrap();
        assert!(count > 0, "the subscription's connection closed");
        read.extend_from_slice(&chunk[..count]);
    }
}

/// Opens a subscription to every event on `address`, after the event `last_event_id` when it
/// names one, and reads its head; returns the client and what arrived after the head.
async fn subscribe(address: &str, last_event_id: Option<u64>) -> (TcpStream, Vec<u8>) {
    let mut client = TcpStream::connect(address).await.unwrap();
    let resume = last_event_id
        .map(|id| format!("last-event-id: {id}\r\n"))
        .unwrap_or_default();
    let request = format!(
        "GET /admin/query?q=SELECT%20*%20FROM%20events HTTP/1.1\r\nhost: admin\r\n\
         accept: text/event-stream\r\n{resume}\r\n"
    );
    client.write_all(request.as_bytes()).await.unwrap();

    let mut read = Vec::new();
    let head = read_until(&mut client, &mut read, b"\r\n\r\n").await;
    let head = String::from_utf8(head).unwrap();
    assert!(head.starts_with("HTTP/1.1 200 OK"), "{head}");
    (client, read)
}

/// The next server-sent event of a subscription: its `id:` and the rows of its `data:`.
async fn next_message(client: &mut TcpStream, read: &mut Vec<u8>) -> (u64, Vec<serde_json::Value>) {
    let message = String::from_utf8(read_until(client, read, b"\n\n").await).unwrap();
    let field = |name: &str| {
        message
            .lines()
            .find_map(|line| line.strip_prefix(name))
            .unwrap_or_else(|| panic!("a message without its {name} {message:?}"))
    };
    (
        field("id: ").parse().unwrap(),
        serde_json::from_str(field("data: ")).unwrap(),
    )
}

/// The ids of the rows of `rows` whose `marker` field is `marker`.
fn marked(rows: &[serde_json::Value], marker: &str) -> Vec<u64> {
    rows.iter()
        .filter(|row| row["fields"]["marker"] == marker)
        .map(|row| row["id"].as_u64().unwrap())
        .collect()
}

/// A subscription to the events streams on one connection: each batch of events appended after
/// a message is a message of its own, every event is delivered once and in append order, and
/// each message is named by its last event; a client that reconnects naming an event reads from
/// the event after it.
#[tokio::test(flavor = "multi_thread")]
async fn a_subscription_streams_each_batch_of_events_and_resumes_after_the_last_read() {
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

    let runtime = tempfile::tempdir().unwrap();
    let runtime = service::RuntimeDirectory::within(runtime.path()).unwrap();
    let instance = service::Instance::create(&runtime, "daemon").unwrap();
    let state = tempfile::tempdir().unwrap();
    let revisions = Arc::new(Revisions::open(state.path().join("sim")).unwrap());
    let shutdown = CancellationToken::new();
    let recorder = leader.recorder().clone();
    let store = recorder.store().clone();
    let brought = Deployment {
        config: config.clone(),
        stated: crate::config::ExplicitKeys::default(),
        leader,
        daemon: None,
        streams: Vec::new(),
        token: shutdown.clone(),
        next: super::checkpoint::Next::Serve,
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
        connections: ConnectionManager::new(64 * 1024),
        shutdown: shutdown.clone(),
    };
    let command = command::Listener::bind(&crate::test_support::unique_deployment()).unwrap();
    let server = tokio::spawn(run(
        start,
        listener,
        command,
        First::Serving(Box::new(brought)),
    ));

    let append = |marker: &str| {
        let mut fields = crate::observation::Fields::new();
        fields.insert("marker".to_owned(), marker.into());
        store.append(Kind::Log, crate::observation::Labels::new(), fields, 1)
    };
    let mut rows: Vec<serde_json::Value> = Vec::new();
    // Reads messages until the event `marker` arrived, each message named by its last event.
    let read_through = async |client: &mut TcpStream,
                              read: &mut Vec<u8>,
                              rows: &mut Vec<serde_json::Value>,
                              marker: &str| {
        while marked(rows, marker).is_empty() {
            let (id, batch) = next_message(client, read).await;
            assert_eq!(
                batch.last().and_then(|row| row["id"].as_u64()),
                Some(id),
                "a message is named by its last event"
            );
            rows.extend(batch);
        }
    };

    // Each event is appended once the message of the one before it arrived, so it arrives in a
    // later message on the same connection. The node may append events of its own meanwhile:
    // every one arrives too.
    let first = append("a");
    let (mut client, mut read) = subscribe(&address, None).await;
    read_through(&mut client, &mut read, &mut rows, "a").await;
    let second = append("b");
    read_through(&mut client, &mut read, &mut rows, "b").await;
    let third = append("c");
    read_through(&mut client, &mut read, &mut rows, "c").await;

    assert_eq!(marked(&rows, "a"), vec![first]);
    assert_eq!(marked(&rows, "b"), vec![second]);
    assert_eq!(marked(&rows, "c"), vec![third]);
    let ids: Vec<u64> = rows.iter().map(|row| row["id"].as_u64().unwrap()).collect();
    assert!(
        ids.windows(2).all(|pair| pair[1] == pair[0] + 1),
        "every event arrives once, in append order: {ids:?}"
    );

    // A reconnecting client names the last event it read and reads from the one after it.
    drop(client);
    let (mut resumed, mut read) = subscribe(&address, Some(second)).await;
    let (_, batch) = next_message(&mut resumed, &mut read).await;
    assert_eq!(batch[0]["id"].as_u64(), Some(second + 1));
    assert!(marked(&batch, "b").is_empty());
    assert_eq!(marked(&batch, "c"), vec![third]);

    shutdown.cancel();
    tokio::time::timeout(Duration::from_secs(10), server)
        .await
        .unwrap()
        .unwrap()
        .unwrap();
}

/// One HTTP/1.1 exchange on a connection of its own: the response's status, head and body (as
/// long as its `content-length` states).
async fn exchange(address: &str, method: &str, path: &str) -> (u16, String, Vec<u8>) {
    let mut client = TcpStream::connect(address).await.unwrap();
    let request =
        format!("{method} {path} HTTP/1.1\r\nhost: localhost\r\ncontent-length: 0\r\n\r\n");
    client.write_all(request.as_bytes()).await.unwrap();

    let mut read = Vec::new();
    let head = String::from_utf8(read_until(&mut client, &mut read, b"\r\n\r\n").await).unwrap();
    let status = head[9..12].parse().unwrap();
    let length: usize = head
        .lines()
        .find_map(|line| line.strip_prefix("content-length: "))
        .map_or(0, |length| length.trim().parse().unwrap());
    while read.len() < length {
        let mut chunk = vec![0u8; 1 << 16];
        let count = tokio::time::timeout(Duration::from_secs(10), client.read(&mut chunk))
            .await
            .expect("the body's next bytes arrive")
            .unwrap();
        assert!(count > 0, "the connection closed within the body");
        read.extend_from_slice(&chunk[..count]);
    }
    assert_eq!(read.len(), length, "bytes beyond the response's body");
    (status, head, read)
}

/// The JSON document of an exchange that succeeded.
async fn document(address: &str, method: &str, path: &str) -> serde_json::Value {
    let (status, head, body) = exchange(address, method, path).await;
    assert_eq!(status, 200, "{head}{}", String::from_utf8_lossy(&body));
    serde_json::from_slice(&body).unwrap()
}

/// The video job API through a node whose engine's handler asks the leader's job records for
/// each operation (`test_support::video_jobs`): a created job is returned queued at once,
/// completes apart from its connection, is listed and retrieved by its identifier on other
/// connections, and its video is downloaded whole, twice alike; the records refuse a creation
/// beyond `max_jobs`, which the capabilities state with the records' other bounds; a cancelled
/// job's record and video are gone. Of these requests, the deployment counts as its inference
/// requests, which an update's trial reads, only the creations: a refused one as failed, and
/// none of the capabilities, retrievals, downloads, listings or cancellations.
#[tokio::test(flavor = "multi_thread")]
async fn video_jobs_are_created_retrieved_downloaded_and_cancelled_over_http() {
    use crate::test_support::{SERVED_MODEL, leader_serving, scripted_client, video_jobs};

    // Larger than one part of the engine's media and than a socket's buffer.
    let video: Vec<u8> = (0..(3 << 20) + 17)
        .map(|at: usize| (at % 253) as u8)
        .collect();
    let made = video.clone();
    let (client, _engine) = scripted_client(1, move |_| {
        vec![
            proto::request::Event::MediaProgress {
                phase: "denoising".to_owned(),
                completed_steps: video_jobs::TOTAL_STEPS,
                elapsed: Some(proto::request::Elapsed {
                    queued_s: 0.5,
                    phase_s: 2.0,
                }),
            },
            video_jobs::artifact(made.clone()),
            proto::request::Event::Finished {
                reason: proto::request::FinishReason::Completed,
                stop_reason: None,
                prompt_tokens: 4,
                completion_tokens: 0,
            },
        ]
    });
    // A video deployment whose records hold one job at once.
    let mut options = Config::default();
    options.checkpoint.model = Some(SERVED_MODEL.to_owned());
    options.checkpoint.video.max_seconds = Some(5.0);
    options.service.server.video_jobs.max_jobs = 1;
    let leader = Arc::new(leader_serving(
        options,
        crate::config::ModelKind::Video,
        vec![Arc::new(client)],
    ));
    let config = leader.serving_config();
    let listener = Listener::bind(&AdminConfig {
        host: "127.0.0.1".to_owned(),
        port: 0,
        ..AdminConfig::default()
    })
    .await
    .unwrap();
    let address = listener.endpoint().unwrap().to_string();
    let runtime = tempfile::tempdir().unwrap();
    let runtime = service::RuntimeDirectory::within(runtime.path()).unwrap();
    let instance = service::Instance::create(&runtime, "daemon").unwrap();
    let state = tempfile::tempdir().unwrap();
    let revisions = Arc::new(Revisions::open(state.path().join("sim")).unwrap());
    let shutdown = CancellationToken::new();
    let recorder = leader.recorder().clone();
    let counted = recorder.clone();
    let brought = Deployment {
        config: config.clone(),
        stated: crate::config::ExplicitKeys::default(),
        leader,
        daemon: None,
        streams: Vec::new(),
        token: shutdown.clone(),
        next: super::checkpoint::Next::Serve,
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
        connections: ConnectionManager::new(64 * 1024),
        shutdown: shutdown.clone(),
    };
    let command = command::Listener::bind(&crate::test_support::unique_deployment()).unwrap();
    let server = tokio::spawn(run(
        start,
        listener,
        command,
        First::Serving(Box::new(brought)),
    ));

    // The capabilities state the records' bounds as the deployment states them.
    let capabilities = document(&address, "GET", "/v1/capabilities").await;
    assert_eq!(
        capabilities["video_jobs"],
        serde_json::json!({
            "max_jobs": 1,
            "max_retained_bytes": 1_u64 << 30,
            "retention_seconds": 3600,
        })
    );

    let created = document(&address, "POST", "/v1/videos").await;
    assert_eq!(created["status"], "queued");
    assert_eq!(created["size"], video_jobs::SIZE);
    let id = created["id"].as_str().unwrap().to_owned();
    let (status, _, refused) = exchange(&address, "POST", "/v1/videos").await;
    assert_eq!(status, 429, "{}", String::from_utf8_lossy(&refused));

    let deadline = tokio::time::Instant::now() + Duration::from_secs(10);
    let job = loop {
        let job = document(&address, "GET", &format!("/v1/videos/{id}")).await;
        if job["status"] == "completed" {
            break job;
        }
        assert!(tokio::time::Instant::now() < deadline, "{job}");
        tokio::time::sleep(Duration::from_millis(10)).await;
    };
    assert_eq!(job["completed_steps"], video_jobs::TOTAL_STEPS);
    assert!(job["expires_at"].as_u64() > job["completed_at"].as_u64());
    let listed = document(&address, "GET", "/v1/videos").await;
    assert_eq!(listed["data"][0]["id"], id.as_str());

    for _ in 0..2 {
        let (status, head, body) =
            exchange(&address, "GET", &format!("/v1/videos/{id}/content")).await;
        assert_eq!(status, 200, "{head}");
        assert!(head.contains("content-type: video/mp4"), "{head}");
        assert!(
            body == video,
            "the downloaded video differs from the generated one"
        );
    }

    let cancelled = document(&address, "DELETE", &format!("/v1/videos/{id}")).await;
    assert_eq!(cancelled["id"], id.as_str());
    for path in [
        format!("/v1/videos/{id}"),
        format!("/v1/videos/{id}/content"),
    ] {
        let (status, head, _) = exchange(&address, "GET", &path).await;
        assert_eq!(status, 404, "{head}");
    }
    // The cancelled record's place is free again.
    document(&address, "POST", "/v1/videos").await;

    // Three creations ended, the refused one failed; a creation is counted once its response
    // was written, which its client may read first.
    let deadline = tokio::time::Instant::now() + Duration::from_secs(10);
    while counted.requests().counts() != (3, 1) && tokio::time::Instant::now() < deadline {
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    assert_eq!(counted.requests().counts(), (3, 1));

    shutdown.cancel();
    tokio::time::timeout(Duration::from_secs(10), server)
        .await
        .unwrap()
        .unwrap()
        .unwrap();
}

/// Serving the committed package again recovers a replica that serves no engine (its engine
/// exited, or a rollback's previous epoch did not start again): the node applies the package once
/// more instead of reporting it converged, and the leader starts the replica's engine onto it, a
/// cold start at the launch number the replica continues from.
#[tokio::test(flavor = "multi_thread")]
async fn serving_the_committed_package_again_starts_a_replica_that_serves_no_engine() {
    use crate::engine::control::{EngineControl, WorldControls};
    use crate::node::switchover::{ReplicaSnapshot, adopt_replicas, build_adopted_leader};

    let supervision = crate::test_support::Supervision::serve(|_| Ok(()));
    let checkpoint = tempfile::tempdir().unwrap();
    std::fs::write(
        checkpoint.path().join("config.json"),
        r#"{"architectures": ["Qwen3ForCausalLM"], "max_position_embeddings": 32768}"#,
    )
    .unwrap();
    let mut config = crate::test_support::default_config();
    config.checkpoint.model = Some(checkpoint.path().to_string_lossy().into_owned());
    // The stated device places the recovery's rank where the options say, so the test's process
    // socket is asked for no description.
    config.placement.device.devices = vec![0];
    // The submission's connection is a request in flight that the node's drain waits for.
    config.service.server.shutdown_timeout = Duration::from_secs(1);

    // The replica the leader adopts launched engines 1 to 5 and serves none now.
    let directory = tempfile::tempdir().unwrap();
    let deployment = crate::test_support::unique_deployment();
    let control = Arc::new(
        EngineControl::new(
            &directory.path().join("requests.sock"),
            supervision.endpoint.to_string(),
            crate::config::leader_host(&config),
            deployment.clone(),
        )
        .unwrap(),
    );
    let replica = ReplicaSnapshot {
        control: None,
        peer_controls: Vec::new(),
        engine: 0,
        next_engine: 6,
        processes: Vec::new(),
        served: proto::config::EngineArgs::new(crate::config::engine_config(&config).unwrap()),
        config: crate::config::printed(&config).unwrap(),
        paused: false,
        asleep: false,
        sleep_paused: false,
        unavailable: Vec::new(),
        relaunch: false,
    };
    let recorder = crate::test_support::recorder();
    let adopted = adopt_replicas(
        &control,
        vec![(replica, WorldControls::default())],
        &config,
        &recorder,
    )
    .await
    .unwrap();
    let (updates, epochs) = crate::test_support::test_updater_with_epochs();
    let leader = build_adopted_leader(
        &config,
        &control,
        adopted,
        &std::collections::BTreeMap::new(),
        updates,
        &epochs,
        &recorder,
        Vec::new(),
        std::collections::BTreeMap::new(),
        false,
        true,
    )
    .unwrap();

    // The package on disk is the one the deployment committed, read as a submission reads it.
    let crates = tempfile::tempdir().unwrap();
    let address = crates.path().join("sim");
    crate::package::write(&Package::of("sim", config.clone()).unwrap(), &address).unwrap();
    std::fs::create_dir_all(address.join("src")).unwrap();
    std::fs::write(address.join("src/main.rs"), "fn main() {}\n").unwrap();
    let mut manifest = std::fs::read_to_string(address.join("Cargo.toml")).unwrap();
    manifest.push_str("\n[workspace]\n");
    std::fs::write(address.join("Cargo.toml"), manifest).unwrap();
    let address = address.to_string_lossy().into_owned();
    let package = Package::read(&address).unwrap();

    let state = tempfile::tempdir().unwrap();
    let revisions = Arc::new(Revisions::open(state.path().join("sim")).unwrap());
    let changes = proto::reload::changes(None, &package.config);
    let first = revisions
        .begin(
            &package,
            START,
            None,
            &changes,
            false,
            &proto::checkpoint::Locks::default(),
        )
        .unwrap();
    revisions.converged(first, 0.0, (None, None)).unwrap();

    let runtime = tempfile::tempdir().unwrap();
    let runtime = service::RuntimeDirectory::within(runtime.path()).unwrap();
    let instance = service::Instance::create(&runtime, "daemon").unwrap();
    let listener = Listener::bind(&AdminConfig::default()).await.unwrap();
    let shutdown = CancellationToken::new();
    let brought = Deployment {
        config: package.config.clone(),
        stated: package.stated.clone(),
        leader,
        daemon: None,
        streams: Vec::new(),
        token: shutdown.clone(),
        next: super::checkpoint::Next::Serve,
        commanded: None,
        previous: None,
    };
    let start = Start {
        options: package.config.clone(),
        deployment: "sim".to_owned(),
        revisions: Arc::clone(&revisions),
        recorder: recorder.clone(),
        ready: Ready::new(None, instance.path()),
        instance,
        connections: ConnectionManager::new(64 * 1024),
        shutdown: shutdown.clone(),
    };
    let command = command::Listener::bind(&deployment).unwrap();
    let node = tokio::spawn(run(
        start,
        listener,
        command,
        First::Serving(Box::new(brought)),
    ));

    let serving = || {
        recorder
            .store()
            .events_after(0, 64)
            .into_iter()
            .any(|event| {
                event.kind == Kind::Log
                    && event.labels.get("source").map(String::as_str) == Some("node")
                    && event.fields.get("state").and_then(|state| state.as_str()) == Some("serving")
            })
    };
    let deadline = tokio::time::Instant::now() + Duration::from_secs(5);
    while !serving() {
        assert!(
            tokio::time::Instant::now() < deadline,
            "node did not enter serving"
        );
        tokio::time::sleep(Duration::from_millis(10)).await;
    }

    // The submission stays connected while the replica's engine is asked to start: closing it
    // would cancel the change.
    let stream = tokio::net::UnixStream::connect(command::socket(&deployment).unwrap())
        .await
        .unwrap();
    let (reader, mut writer) = stream.into_split();
    // What the node reports of the submission, which a failure names.
    let reports = Arc::new(std::sync::Mutex::new(Vec::new()));
    let reported = Arc::clone(&reports);
    tokio::spawn(async move {
        let mut lines = tokio::io::BufReader::new(reader).lines();
        while let Ok(Some(line)) = lines.next_line().await {
            service::lock(&reported).push(line);
        }
    });
    let submit = command::Submit::Package {
        address,
        image: std::path::PathBuf::from("/proc/self/exe"),
    };
    let mut line = serde_json::to_vec(&submit).unwrap();
    line.push(b'\n');
    writer.write_all(&line).await.unwrap();

    let deadline = tokio::time::Instant::now() + Duration::from_secs(30);
    while supervision.spawns().is_empty() {
        assert!(
            tokio::time::Instant::now() < deadline,
            "serving the committed package again started no engine for the replica: {:?}",
            service::lock(&reports)
        );
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    assert_eq!(supervision.spawns(), vec![6]);

    // The test's process socket refuses the start, so the submission ends refused with it.
    let deadline = tokio::time::Instant::now() + Duration::from_secs(60);
    while !service::lock(&reports)
        .iter()
        .any(|report| report.contains("\"ended\""))
    {
        assert!(
            tokio::time::Instant::now() < deadline,
            "the submission did not end: {:?}",
            service::lock(&reports)
        );
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    let ended = service::lock(&reports).clone();
    assert!(
        ended
            .iter()
            .any(|report| report.contains("replica 0 did not start")),
        "{ended:?}"
    );

    drop(writer);
    shutdown.cancel();
    tokio::time::timeout(Duration::from_secs(30), node)
        .await
        .unwrap()
        .unwrap()
        .unwrap();
}

/// Verifies `service_unavailable` and `end_unfinished` format responses strictly from the
/// protocol-declared `HostResponses` installed on `ConnectionManager` (custom admin routes,
/// custom client codes, and non-HTTP binary error framing).
#[tokio::test]
async fn unavailable_and_restarting_responses_follow_declared_host_responses() {
    use tokio::io::AsyncReadExt;

    let shutdown = CancellationToken::new();
    let manager = ConnectionManager::new(1024);

    let mut custom = hlse::handler::HostResponses::http_json_default();
    custom.no_deployment_code = "custom_offline".to_owned();
    custom.no_deployment_message = "custom protocol offline".to_owned();
    custom.restarting_code = "custom_restart".to_owned();
    custom.restarting_message = "custom restart message".to_owned();
    custom.add_unavailable_route(hlse::handler::UnavailableRoute {
        path: "/ops/sql".to_owned(),
        message: "custom ops-sql package unavailable".to_owned(),
    });
    manager.set_host_responses(Arc::new(custom));

    let (admin_srv, _admin_cli) = tokio::net::UnixStream::pair().unwrap();
    let admin_conn = manager
        .accept_stream_on(
            crate::connections::ADMIN_LISTENER,
            tokio_util::either::Either::Right(admin_srv),
            shutdown.clone(),
        )
        .unwrap();
    let (client_srv, mut client_cli) = tokio::net::UnixStream::pair().unwrap();
    let client_conn = manager
        .accept_stream_on(
            crate::connections::CLIENT_LISTENER,
            tokio_util::either::Either::Right(client_srv),
            shutdown.clone(),
        )
        .unwrap();

    let weak = Arc::downgrade(&manager);
    match super::bridge::service_unavailable(
        &weak,
        admin_conn,
        b"GET /ops/sql HTTP/1.1\r\nHost: local\r\n\r\n",
        None,
    ) {
        crate::connections::ByteDecision::Commit {
            consumed,
            response,
            close_after,
        } => {
            assert!(close_after);
            assert_eq!(
                consumed,
                b"GET /ops/sql HTTP/1.1\r\nHost: local\r\n\r\n".len()
            );
            let text = String::from_utf8(response).unwrap();
            assert!(
                text.contains("custom ops-sql package unavailable"),
                "{text}"
            );
        }
        other => panic!("expected Commit for declared admin route, got {other:?}"),
    }
    match super::bridge::service_unavailable(
        &weak,
        client_conn,
        b"GET /health HTTP/1.1\r\nHost: local\r\n\r\n",
        None,
    ) {
        crate::connections::ByteDecision::Commit { response, .. } => {
            let text = String::from_utf8(response).unwrap();
            assert!(text.contains("custom_offline"), "{text}");
            assert!(text.contains("custom protocol offline"), "{text}");
        }
        other => panic!("expected Commit for client listener, got {other:?}"),
    }

    // A replica that closed for good: the admin answer states why after its declared message.
    let closed = "replica 0 is closed: GPU 0 on host-a (GPU reset required)";
    let (admin_srv, _admin_cli) = tokio::net::UnixStream::pair().unwrap();
    let admin_conn = manager
        .accept_stream_on(
            crate::connections::ADMIN_LISTENER,
            tokio_util::either::Either::Right(admin_srv),
            shutdown.clone(),
        )
        .unwrap();
    match super::bridge::service_unavailable(
        &weak,
        admin_conn,
        b"GET /ops/sql HTTP/1.1\r\nHost: local\r\n\r\n",
        Some(closed),
    ) {
        crate::connections::ByteDecision::Commit { response, .. } => {
            let text = String::from_utf8(response).unwrap();
            assert!(
                text.contains(&format!("custom ops-sql package unavailable: {closed}")),
                "{text}"
            );
        }
        other => panic!("expected Commit for a closed replica's admin answer, got {other:?}"),
    }

    // `end_unfinished` writes the declared restarting response and closes the connection.
    super::responses::end_unfinished(&manager, client_conn, false);
    let mut wire = Vec::new();
    client_cli.read_to_end(&mut wire).await.unwrap();
    let text = String::from_utf8(wire).unwrap();
    assert!(text.contains("custom_restart"), "{text}");
    assert!(text.contains("custom restart message"), "{text}");

    shutdown.cancel();
}

/// When a live serving engine re-announces `wire::State` with updated `EngineInfo.host_responses`
/// (e.g., after `program_installed` or `learn_disabled`) while remaining in
/// `EngineState::Serving`, `EngineClient::host_responses_changes()` wakes and
/// `Bridge::watch_serving` updates `ConnectionManager`'s cached `HostResponses` automatically
/// without any per-request lock or clone in `Bridge::handle`.
#[tokio::test(flavor = "multi_thread")]
async fn serving_reannouncement_propagates_updated_host_responses_without_request_traffic() {
    use std::os::unix::net::UnixStream;
    use std::time::Duration;

    use crate::engine::client::{EngineClient, EngineState};
    use proto::request::wire::{self, from_engine};

    let (daemon_end, engine_end) = UnixStream::pair().unwrap();
    let mut engine_conn = service::Connection::new(engine_end).unwrap();
    let client = Arc::new(
        EngineClient::new(
            service::Connection::new(daemon_end.try_clone().unwrap()).unwrap(),
            service::Connection::new(daemon_end).unwrap(),
            1,
            crate::test_support::engine_info(),
            EngineState::Serving,
            Box::new(|_| {}),
            crate::test_support::unsupervised(1),
        )
        .unwrap(),
    );

    let config = crate::test_support::default_config();
    let leader = Arc::new(crate::test_support::leader_serving(
        config,
        crate::config::ModelKind::Chat,
        vec![Arc::clone(&client)],
    ));
    let manager = crate::connections::ConnectionManager::new(1024);
    let recorder = crate::test_support::recorder();
    let shutdown = CancellationToken::new();
    let bridge = super::bridge::Bridge::new(
        Arc::clone(&leader),
        recorder,
        &manager,
        Arc::new(super::responses::ActiveStreams::default()),
        shutdown.clone(),
        Arc::new(crate::media::Connector::new(&crate::config::MediaConfig::default()).unwrap()),
    );
    let _watcher = bridge.follow_engines(shutdown.clone());

    let mut updated = hlse::handler::HostResponses::http_json_default();
    updated.no_deployment_code = "hot_swapped_offline".to_owned();
    updated.no_deployment_message = "updated via program swap".to_owned();
    let encoded = serde_json::to_vec(&updated).unwrap();

    // Engine pushes a `Serving` state re-announcement carrying the new `host_responses`.
    engine_conn
        .deliver(&wire::FromEngine {
            kind: Some(from_engine::Kind::State(wire::State {
                state: wire::EngineState::Serving as i32,
                info: Some(wire::EngineInfo {
                    limits: Some(wire::GenerationLimits::default()),
                    schedulers: 1,
                    capacity: Some(wire::BatchCapacity {
                        max_batch: 4,
                        max_num_batched_tokens: 1024,
                        max_running_requests: 4,
                    }),
                    segments: Vec::new(),
                    prefix_seeds: Vec::new(),
                    stats_period_ms: 1000,
                    host_responses: encoded,
                    precopy: None,
                }),
                error: String::new(),
                stage: String::new(),
                fault: None,
            })),
        })
        .unwrap();

    tokio::time::timeout(Duration::from_secs(2), async {
        while manager.host_responses().no_deployment_code != "hot_swapped_offline" {
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    })
    .await
    .expect("Bridge::watch_serving must propagate refreshed HostResponses automatically");
    assert_eq!(
        manager.host_responses().no_deployment_message,
        "updated via program swap"
    );

    shutdown.cancel();
    client.detach();
}

/// When `Connections` refuses a `reply_elsewhere` commit (because `restart_engine` superseded the
/// call's generation before commit), `Bridge::reply_elsewhere` performs zero outbound dials and
/// zero compute submissions for the refused call, then dials and delivers strictly once when the
/// replacement generation commits.
#[tokio::test(flavor = "multi_thread")]
async fn reply_elsewhere_defers_dial_and_execution_until_connections_commits() {
    use tokio::net::TcpListener;

    let home = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let home_address = home.local_addr().unwrap().to_string();
    let (client, _engine) = scripted_client(1, |_| {
        vec![proto::request::Event::Finished {
            reason: proto::request::FinishReason::Stop,
            stop_reason: None,
            prompt_tokens: 4,
            completion_tokens: 1,
        }]
    });
    let mut config = Config::default();
    config.checkpoint.model = Some(SERVED_MODEL.to_owned());
    config.service.server.egress = vec![home_address.clone()];
    let leader = Arc::new(crate::test_support::leader_serving(
        config,
        crate::config::ModelKind::Chat,
        vec![Arc::new(client)],
    ));
    let conns = crate::connections::ConnectionManager::new(64 * 1024);
    let streams = Arc::new(super::responses::ActiveStreams::default());
    let shutdown = CancellationToken::new();
    let media =
        Arc::new(crate::media::Connector::new(&crate::config::MediaConfig::default()).unwrap());
    let recorder = crate::test_support::recorder();
    let bridge = super::bridge::Bridge::new(
        Arc::clone(&leader),
        recorder,
        &conns,
        streams,
        shutdown.clone(),
        media,
    );

    // Wrap the bridge consumer so the first generation's `reply_elsewhere` decision returns only
    // after `restart_engine()` has invalidated that generation in `Connections`.
    let inner = bridge.consumer();
    let conns_for_cb = Arc::clone(&conns);
    let restarted = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let calls_cb = Arc::clone(&calls);
    conns.set_consumer(crate::connections::Consumer::Async(Arc::new(
        move |conn_id, generation, bytes| {
            let inner = inner.clone();
            let conns_for_cb = Arc::clone(&conns_for_cb);
            let restarted = Arc::clone(&restarted);
            let calls_cb = Arc::clone(&calls_cb);
            Box::pin(async move {
                let decision = match inner {
                    crate::connections::Consumer::Async(f) => f(conn_id, generation, bytes).await,
                    crate::connections::Consumer::Sync(f) => f(conn_id, generation, &bytes),
                };
                calls_cb.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                if !restarted.swap(true, std::sync::atomic::Ordering::SeqCst) {
                    // Supersede the call's generation before `Connections` commits it.
                    conns_for_cb.restart_engine();
                }
                decision
            })
        },
    )));

    let (srv, mut req_conn) = tokio::net::UnixStream::pair().unwrap();
    conns
        .accept_stream_on(
            crate::connections::CLIENT_LISTENER,
            tokio_util::either::Either::Right(srv),
            shutdown.clone(),
        )
        .unwrap();
    req_conn
        .write_all(format!("REPLY {home_address}\n").as_bytes())
        .await
        .unwrap();

    // Exactly one acknowledgement arrives on the request connection.
    let mut ack = [0u8; 4];
    tokio::time::timeout(Duration::from_secs(5), req_conn.read_exact(&mut ack))
        .await
        .expect("committed generation acknowledges request")
        .unwrap();
    assert_eq!(&ack, b"ACK\n");

    // Exactly one outbound dial delivers the response to `home`.
    let (mut delivered, _) = tokio::time::timeout(Duration::from_secs(5), home.accept())
        .await
        .expect("committed generation dials home once")
        .unwrap();
    let mut body = Vec::new();
    tokio::time::timeout(Duration::from_secs(5), delivered.read_to_end(&mut body))
        .await
        .unwrap()
        .unwrap();
    assert_eq!(String::from_utf8_lossy(&body), "PREAMBLE\nEVENT\nDONE\n");

    // Both generations ran `HandleBytes`, yet no second dial ever arrives at `home`.
    assert!(
        calls.load(std::sync::atomic::Ordering::SeqCst) >= 2,
        "expected both stale and replacement generations to run HandleBytes"
    );
    assert!(
        tokio::time::timeout(Duration::from_millis(150), home.accept())
            .await
            .is_err(),
        "refused generation must never dial reply_to.address"
    );
    shutdown.cancel();
}

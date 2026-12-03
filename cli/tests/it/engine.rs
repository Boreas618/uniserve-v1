//! The engine process started as a daemon starts it, the `engine` command of the `evoserve`
//! executable, end to end on the meta device.
//!
//! The test plays the daemon on two Unix sockets (the request interface and the process
//! interface) and runs a Storage Server on a thread of its own process. It starts the built
//! `evoserve engine` with a launch of the Qwen3-MoE fixture on one rank of one group, `device = "meta"`: the
//! engine says hello and `Starting`, claims the node's Storage Server, starts its rank, opens
//! its session, opens its schedule and serves, building no module (the host holds the built-in
//! packages' module under their source digest, `testkit::builtins`); it states its metrics, takes a request while
//! asleep, which it holds (a meta engine computes nothing, so no request may run on it), and
//! exits with status 0 once shut down, its session closed. The others start an epoch of two
//! processes of this host standing for two hosts, each with a Storage Server of its own: a text
//! group with a rank on each; and released media checkpoints (which the repository does not
//! hold, so those cases are ignored by default) as the two-host layouts of `testkit::layouts`
//! place them, a replica on each host, and one replica across both whose blocks' groups span the
//! two processes.
//!
//! No GPU is touched, but by the ignored cases: engines of the released Qwen3-30B-A3B on two GPUs
//! of this host, with the kernels the executable holds, that sleep and are shut down asleep or
//! release their expert exchange.
use std::net::TcpListener;
use std::os::fd::{AsFd as _, AsRawFd as _, BorrowedFd, OwnedFd};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, ExitStatus};
use std::time::{Duration, Instant};

use proto::config::{EngineArgs, Sockets, WorkerGroupConfig, World};
use proto::process::{downstream, report, upstream};
use proto::request::wire::{self, from_engine};
use rustix::event::{PollFd, PollFlags, Timespec};
use rustix::process::{Pid, PidfdFlags, pidfd_open};
use service::{Connection, Listener};
use testkit::LONG;
use testkit::serving::{DEPLOYMENT, START_TIMEOUT, StorageServer};

/// The launch of epoch 1's one main process, serving the Qwen3-MoE fixture on one rank of one
/// group on the meta device, with one scheduler, as engine 1 of the scheduler node; its daemon's
/// sockets are in `directory`.
fn launch(directory: &Path) -> EngineArgs {
    let mut launch = testkit::serving::launch();
    launch.engine_config.device.device = proto::config::DeviceKind::Meta;
    launch.engine = 1;
    launch.scheduler_node = true;
    launch.requests = format!("unix:{}", directory.join("requests.sock").display());
    launch.processes = format!("unix:{}", directory.join("processes.sock").display());
    launch
}

/// The engine process, killed when the test ends before it exited, with its pidfd, which is
/// readable once the process exited, and the shared memory file it inherited, as its daemon
/// holds it (`service::shared_memory`).
struct Engine {
    child: Child,
    exit: OwnedFd,
    shared: OwnedFd,
}

impl Engine {
    /// Starts `command` as the engine process, which inherits a shared memory file of its own.
    fn spawn(command: &mut Command) -> Self {
        let shared = service::shared_memory::create().unwrap();
        service::shared_memory::inherit(command, &shared);
        let child = command.spawn().unwrap();
        let exit = pidfd_open(Pid::from_child(&child), PidfdFlags::empty()).unwrap();
        Self {
            child,
            exit,
            shared,
        }
    }

    /// The process's exit status, once it exited within `bound`.
    fn exited(&mut self, bound: Duration) -> ExitStatus {
        let [exited] = readable([self.exit.as_fd()], bound);
        assert!(exited, "the engine did not exit");
        self.child.wait().unwrap()
    }
}

impl Drop for Engine {
    /// Ends the process as its daemon reaps it: killed when it has not exited, and the shared
    /// memory files it stated removed once no process maps them, so a test that ends with its
    /// engine running, or fails, leaves none of NCCL's files in `/dev/shm`.
    fn drop(&mut self) {
        if self.child.try_wait().ok().flatten().is_none() {
            let _ = self.child.kill();
            let _ = self.child.wait();
        }
        service::shared_memory::release(&self.shared);
    }
}

/// Which of `descriptors` became readable within `bound`, waiting until one does.
fn readable<const N: usize>(descriptors: [BorrowedFd<'_>; N], bound: Duration) -> [bool; N] {
    let mut polled =
        descriptors.map(|descriptor| PollFd::from_borrowed_fd(descriptor, PollFlags::IN));
    let timeout = Timespec::try_from(bound).unwrap();
    // A signal that interrupts the wait ends it early; the callers' assertions report what is
    // still not readable.
    match rustix::event::poll(&mut polled, Some(&timeout)) {
        Ok(_) | Err(rustix::io::Errno::INTR) => {}
        Err(error) => panic!("polling the engine's descriptors: {error}"),
    }
    polled.map(|descriptor| !descriptor.revents().is_empty())
}

/// The first connection to `listener` within `bound`, which the engine makes unless it exits.
fn accept(listener: &Listener, engine: &mut Engine, bound: Duration) -> Connection {
    let [connected, exited] = readable([listener.as_fd(), engine.exit.as_fd()], bound);
    if let Some(connection) = listener.try_accept().unwrap() {
        return connection;
    }
    assert!(
        !exited,
        "the engine exited with {} before it connected",
        engine.child.wait().unwrap()
    );
    panic!("the engine did not connect (a connection waits: {connected})");
}

/// The next frame of the request interface the engine sends within `bound`.
fn next(requests: &mut Connection, bound: Duration) -> from_engine::Kind {
    let frame: wire::FromEngine = requests
        .recv(bound)
        .unwrap()
        .expect("the engine sent no frame in time");
    frame.kind.expect("a frame states its kind")
}

/// The frames of the request interface until one `wanted` takes, within `bound`.
fn until<T>(
    requests: &mut Connection,
    bound: Duration,
    mut wanted: impl FnMut(from_engine::Kind) -> Option<T>,
) -> T {
    let deadline = Instant::now() + bound;
    loop {
        let left = deadline.saturating_duration_since(Instant::now());
        assert!(!left.is_zero(), "the engine did not send the frame in time");
        match next(requests, left) {
            from_engine::Kind::State(state) if state.state == wire::EngineState::Failed as i32 => {
                panic!("the engine failed: {}", state.error)
            }
            kind => {
                if let Some(found) = wanted(kind) {
                    return found;
                }
            }
        }
    }
}

/// An engine process the test plays the daemon of: its two interfaces, after the handshake and
/// the claim, and the daemon's connection the claim lasts for.
struct Daemon {
    engine: Engine,
    requests: Connection,
    processes: Connection,
    _claim: storage::ClaimClient,
    /// The claim's token, which a head of the engine's epoch states to open a session.
    token: storage::Claim,
}

/// A stub of cargo in `directory`, which an engine started there builds with (`CARGO`): every run
/// of it fails, so an engine that builds a module fails its start, stating the run.
fn cargo_stub(directory: &Path) -> PathBuf {
    use std::os::unix::fs::PermissionsExt as _;

    let stub = directory.join("cargo");
    let script = "#!/bin/sh\necho \"cargo $*: a warm start builds no module\" >&2\nexit 1\n";
    std::fs::write(&stub, script).unwrap();
    std::fs::set_permissions(&stub, std::fs::Permissions::from_mode(0o755)).unwrap();
    stub
}

/// Starts the built `evoserve engine` with `launch`, written into `directory` and passed as the
/// inherited descriptor of that file (`proto::LAUNCH_OPTION`), and plays its daemon up to the
/// claim, which it makes at `storage` for the engine and responds with: the engine says hello and
/// `Starting` on its request interface, says hello on its process interface and claims. The process also inherits the
/// descriptors `inherited` open, as the daemon's supervisor places the sockets it reserved for a
/// scheduler node.
///
/// The engine's start is a warm one: the host holds the module and device slice of every package
/// a test's launch names under its source digest (`testkit::builtins::package`), so the engine
/// builds none, and it builds with the [`cargo_stub`] of `directory`, which fails the start of an
/// engine that would.
fn started(
    directory: &Path,
    launch: &EngineArgs,
    storage: &StorageServer,
    inherited: &[BorrowedFd<'_>],
) -> Daemon {
    let claim_client = storage::ClaimClient::connect(&storage.socket, DEPLOYMENT).unwrap();
    started_under(directory, launch, storage, inherited, claim_client)
}

/// [`started`] under the deployment's claim `claim_client` holds, as a daemon claims every epoch
/// of its node over one connection: the claim of the engine's epoch is made over it.
fn started_under(
    directory: &Path,
    launch: &EngineArgs,
    storage: &StorageServer,
    inherited: &[BorrowedFd<'_>],
    mut claim_client: storage::ClaimClient,
) -> Daemon {
    let requests_socket = Listener::bind(&launch.requests.parse().unwrap()).unwrap();
    let processes_socket = Listener::bind(&launch.processes.parse().unwrap()).unwrap();
    let launch_file = directory.join("launch.json");
    std::fs::write(&launch_file, serde_json::to_vec(launch).unwrap()).unwrap();
    // The engine reads its launch whole from the descriptor it inherits; the test's copy closes
    // once the child is spawned.
    let launch_file = std::fs::File::open(&launch_file).unwrap();

    let mut command = Command::new(env!("CARGO_BIN_EXE_evoserve"));
    command
        .arg(proto::ENGINE_COMMAND)
        .arg(proto::LAUNCH_OPTION)
        .arg(launch_file.as_raw_fd().to_string())
        // The environment a daemon gives every engine it spawns: among it, NCCL connects every
        // transport of a communicator as it forms.
        .envs(proto::ENGINE_RUNTIME_ENV)
        .env("CARGO", cargo_stub(directory));
    service::inherit(
        &mut command,
        inherited.iter().copied().chain([launch_file.as_fd()]),
    );
    let mut engine = Engine::spawn(&mut command);
    drop(launch_file);

    // The request interface: hello, welcome, `Starting`.
    let mut requests = accept(&requests_socket, &mut engine, LONG);
    let hello: wire::Hello = requests.recv(LONG).unwrap().unwrap();
    assert_eq!(hello.engine, launch.engine);
    assert_eq!(hello.interface, proto::process::Interface::Requests as i32);
    // The first hello offers every version of the engine interface the build speaks.
    assert_eq!(
        (hello.oldest, hello.newest),
        (
            proto::ENGINE_INTERFACE.oldest(),
            proto::ENGINE_INTERFACE.newest()
        )
    );
    requests
        .deliver(&wire::Welcome {
            build: proto::BUILD.to_owned(),
            refusal: None,
            event_window: 64,
            version: proto::ENGINE_INTERFACE.newest(),
        })
        .unwrap();
    let from_engine::Kind::State(starting) = next(&mut requests, LONG) else {
        panic!("the engine's first frame states no state");
    };
    assert_eq!(starting.state, wire::EngineState::Starting as i32);

    // The process interface: hello, welcome, the claim responded with the Storage Server.
    let mut processes = accept(&processes_socket, &mut engine, LONG);
    let hello: proto::process::Hello = processes.recv(LONG).unwrap().unwrap();
    // Every later link offers the one version the request link agreed on.
    assert_eq!(
        (hello.oldest, hello.newest),
        (
            proto::ENGINE_INTERFACE.newest(),
            proto::ENGINE_INTERFACE.newest()
        )
    );
    assert!(matches!(
        hello.peer,
        Some(proto::process::hello::Peer::Engine(proto::process::Engine { engine, .. }))
            if engine == launch.engine
    ));
    processes
        .deliver(&proto::process::Welcome {
            build: proto::BUILD.to_owned(),
            refusal: None,
            nodes: vec![proto::process::Node {
                node_rank: 0,
                host: "localhost".to_owned(),
                address: String::new(),
                storage_tcp: String::new(),
            }],
            version: proto::ENGINE_INTERFACE.newest(),
            // An engine holds no node lease; only a member daemon is granted one.
            lease_ms: 0,
            handover_status: None,
        })
        .unwrap();
    let claim: proto::process::Upstream = processes.recv(LONG).unwrap().unwrap();
    let Some(upstream::Kind::Request(request)) = claim.kind else {
        panic!("the engine's first frame on its process interface is no request");
    };
    let Some(proto::process::request::Kind::Claim(claim)) = &request.kind else {
        panic!("the engine's first request is no claim");
    };

    // The claim is the daemon's, at the node's Storage Server, for as long as its connection
    // lasts: what the server holds the storage the engine's processes publish to.
    let scopes = claim
        .scopes
        .iter()
        .map(|scope| storage::Scope {
            deployment: claim.deployment.clone(),
            group: scope.group.clone(),
            rank: scope.rank,
        })
        .collect();
    assert_eq!(claim.deployment, DEPLOYMENT);
    let token = claim_client
        .claim(
            storage::Claimant::Engine(launch.engine),
            claim.epoch,
            scopes,
            claim.retire.clone(),
        )
        .unwrap();
    processes
        .deliver(&proto::process::Downstream {
            kind: Some(downstream::Kind::Reply(proto::process::Reply {
                id: request.id,
                error: String::new(),
                kind: Some(proto::process::reply::Kind::Claimed(
                    proto::process::Claimed {
                        socket: storage.socket.to_string_lossy().into_owned(),
                        claim: token.0.to_vec(),
                        tcp: String::new(),
                    },
                )),
                lost: false,
            })),
        })
        .unwrap();

    Daemon {
        engine,
        requests,
        processes,
        _claim: claim_client,
        token,
    }
}

/// Whether `storage` holds the session of the engine of launch `generation` of `epoch`: a head of
/// that engine cannot open one again while it is open, or while its processes have not left.
fn holds_session(
    storage: &StorageServer,
    epoch: u64,
    generation: u64,
    claim: storage::Claim,
) -> bool {
    let mut head = engine::memory::client::StorageClient::connect_head(
        &storage.socket,
        DEPLOYMENT,
        epoch,
        generation,
        claim.0,
    )
    .unwrap();
    let empty = storage::runtime::Open {
        oldest: storage::runtime::VERSIONS.oldest(),
        newest: Some(storage::runtime::VERSIONS.newest()),
        epoch,
        trial: false,
        regions: Vec::new(),
        classes: Vec::new(),
        trajectory: 0,
        groups: Vec::new(),
        schedulers: Vec::new(),
    };
    match head.open(empty) {
        Ok(_) => false,
        Err(error) => format!("{error:#}").contains("is open"),
    }
}

/// Sends the engine command `kind` on `requests` and returns its `Operated` response's error, empty
/// when every rank ran it.
fn operated(requests: &mut Connection, id: u64, kind: wire::engine_command::Kind) -> String {
    requests
        .deliver(&wire::ToEngine {
            kind: Some(wire::to_engine::Kind::Engine(wire::EngineCommand {
                kind: Some(kind),
            })),
        })
        .unwrap();
    until(requests, LONG, |kind| match kind {
        from_engine::Kind::Operated(operated) if operated.id == id => Some(operated.error),
        _ => None,
    })
}

#[test]
fn an_engine_started_on_the_meta_device_serves_and_shuts_down() {
    let directory = tempfile::tempdir().unwrap();
    let storage = StorageServer::start();
    let launch = launch(directory.path());
    let Daemon {
        mut engine,
        mut requests,
        mut processes,
        _claim: _held,
        token,
    } = started(directory.path(), &launch, &storage, &[]);

    // The start ends serving: `Serving` with what it serves on the request interface, and the
    // first generation on the process interface. It is a warm start, which builds no module: its
    // cargo fails every run (`cargo_stub`).
    let info = until(&mut requests, LONG, |kind| match kind {
        from_engine::Kind::State(state) if state.state == wire::EngineState::Serving as i32 => {
            Some(state.info.expect("a serving engine states what it serves"))
        }
        _ => None,
    });
    assert_eq!(info.schedulers, 1);
    let serving: proto::process::Upstream = processes.recv(LONG).unwrap().unwrap();
    assert_eq!(
        serving.kind,
        Some(upstream::Kind::Report(proto::process::Report {
            kind: Some(report::Kind::Serving(proto::process::Serving {
                launch_generation: launch.engine,
                generation: 1,
                // A meta engine loads no compiled module.
                module_keys: Vec::new(),
            })),
        }))
    );

    // The metrics, once a second.
    until(&mut requests, LONG, |kind| match kind {
        from_engine::Kind::Metrics(metrics) => Some(metrics),
        _ => None,
    });

    // A meta engine computes nothing, so the request is sent to it asleep: its scheduler takes
    // the request and holds it, forming no batch until a wake, and the shutdown ends it.
    let sleep = wire::engine_command::Kind::ResizeCache(wire::ResizeCache {
        id: 21,
        change: wire::CacheChange::Sleep as i32,
        ..Default::default()
    });
    assert_eq!(operated(&mut requests, 21, sleep), "");
    let request =
        proto::request::Request::Generation(Box::new(proto::request::GenerationRequest {
            trace: 0,
            request_id: proto::request::RequestId(11),
            prompt_token_ids: vec![1, 5, 6],
            multimodal_inputs: Default::default(),
            sampling: Default::default(),
            max_und_tokens: 2,
            priority: 0,
            cache: Default::default(),
            generated_token_ids: Vec::new(),
            adapter: 0,
            transfer: false,
            lend: None,
        }));
    requests
        .deliver(&wire::ToEngine {
            kind: Some(wire::to_engine::Kind::Submit(wire::Submit {
                requests: vec![request.to_wire()],
            })),
        })
        .unwrap();
    let accepted = until(&mut requests, LONG, |kind| match kind {
        from_engine::Kind::Accepted(accepted) => Some(accepted),
        _ => None,
    });
    // The request keeps the identity this connection gave it, and the engine states its own.
    assert_eq!((accepted.request, accepted.scheduler), (11, 0));
    assert_ne!(accepted.engine_request, 0);

    // A shutdown ends the process in order: it exits with status 0, its session closed.
    requests
        .deliver(&wire::ToEngine {
            kind: Some(wire::to_engine::Kind::Engine(wire::EngineCommand {
                kind: Some(wire::engine_command::Kind::Shutdown(wire::Shutdown {})),
            })),
        })
        .unwrap();
    let status = engine.exited(LONG);
    assert!(status.success(), "the engine exited with {status}");

    // The epoch's session is open no more: a head of the epoch opens one again.
    assert!(!holds_session(&storage, launch.epoch, launch.engine, token));
}

/// The clock of a store the test writes at the times it states.
struct SimulatedClock(std::sync::Mutex<std::time::SystemTime>);

impl daemon::observation::Clock for SimulatedClock {
    fn now(&self) -> std::time::SystemTime {
        *self.0.lock().unwrap()
    }
}

/// The bytes of every row of `table` in `store`, read as one batch.
fn whole_table(store: &daemon::observation::Store, table: &str) -> usize {
    let mut cursor = tokio::runtime::Builder::new_current_thread()
        .build()
        .unwrap()
        .block_on(store.cursor(table, &[]))
        .unwrap();
    cursor.fetch(usize::MAX, usize::MAX).len()
}

/// Executes `sql` through the engine's `/admin/query` handler on `requests`, playing the daemon:
/// each `Fetch` the handler reports is answered, as the daemon's link answers it
/// (`daemon::engine::client`), with the next batch of the cursor's rows over `store`, declared at
/// its first fetch. Returns the response's status and body, and the fetches it took. `ids` numbers
/// the commands.
fn admin_query(
    requests: &mut Connection,
    store: &daemon::observation::Store,
    ids: &mut u64,
    sql: &str,
) -> (String, serde_json::Value, usize) {
    let input = format!(
        "POST /admin/query HTTP/1.1\r\nhost: admin\r\ncontent-type: text/plain\r\n\
         content-length: {}\r\n\r\n{sql}",
        sql.len()
    );
    *ids += 1;
    let mut asked = *ids;
    requests
        .deliver(&wire::ToEngine {
            kind: Some(wire::to_engine::Kind::Engine(wire::EngineCommand {
                kind: Some(wire::engine_command::Kind::HandleBytes(wire::HandleBytes {
                    id: asked,
                    connection: 1,
                    input: input.into_bytes(),
                    is_admin: true,
                    ..wire::HandleBytes::default()
                })),
            })),
        })
        .unwrap();

    let mut cursors = std::collections::HashMap::new();
    let mut fetches = 0;
    loop {
        // A response longer than a message arrives in parts ahead of its `Operated`.
        let mut parts = Vec::new();
        let operated = until(requests, LONG, |kind| match kind {
            from_engine::Kind::Operated(operated) if operated.id == asked => Some(operated),
            from_engine::Kind::ResponsePart(part) if part.id == asked => {
                assert!(part.data.len() <= proto::FETCH_MAX_BYTES);
                parts.extend(part.data);
                None
            }
            _ => None,
        });
        assert_eq!(operated.error, "", "{sql}");
        match operated.reports {
            Some(wire::operated::Reports::Fetch(fetch)) => {
                let cursor = cursors.entry(fetch.cursor).or_insert_with(|| {
                    // A cursor over `events` reads the spans of the store's source, which has none.
                    tokio::runtime::Builder::new_current_thread()
                        .build()
                        .unwrap()
                        .block_on(store.cursor(&fetch.table, &fetch.names))
                        .unwrap()
                });
                let rows = cursor.fetch(proto::FETCH_MAX_BYTES, proto::FETCH_MAX_ROWS);
                assert!(rows.len() <= proto::FETCH_MAX_BYTES, "{}", rows.len());
                fetches += 1;
                *ids += 1;
                let response = wire::FetchResponse {
                    id: *ids,
                    correlation_id: asked,
                    rows,
                    error: String::new(),
                };
                asked = response.id;
                requests
                    .deliver(&wire::ToEngine {
                        kind: Some(wire::to_engine::Kind::Engine(wire::EngineCommand {
                            kind: Some(wire::engine_command::Kind::FetchResponse(response)),
                        })),
                    })
                    .unwrap();
            }
            Some(wire::operated::Reports::HandledBytes(handled)) => {
                parts.extend(handled.response);
                let text = String::from_utf8(parts).unwrap();
                let (head, body) = text.split_once("\r\n\r\n").unwrap();
                let status = head.lines().next().unwrap().to_owned();
                return (status, serde_json::from_str(body).unwrap(), fetches);
            }
            other => panic!("the handler responded {other:?} to {sql}"),
        }
    }
}

/// A statement of `/admin/query` over a `stats` table larger than a message of the request
/// interface answers over every row of the table: the engine's `sql-query` handler reads it
/// through cursors over the daemon's observation store, a message of rows at a time
/// (`proto::FETCH_MAX_BYTES`), and folds each row into its result as it reads it. The store holds
/// what a mixture-of-experts deployment writes in a few minutes of serving: the per-expert counter
/// of 40 layers of 256 experts, 10,240 series, every second for [`SECONDS`] seconds. Its count, and
/// the counter totals the evaluation harness reads of a server (`tools/eval`, its telemetry),
/// answer as the store's rows state them, and a statement that reads no table fetches nothing.
/// The totals take the handler more work than one call's budget allows
/// (`registry::Budget::MODEL`): they answer because each batch of rows starts the call's budget
/// over, and only while no batch takes the whole budget.
/// The `events` table reads the same way, all of its 300,002 events, and a result longer than a
/// message crosses back in parts.
#[test]
fn a_statement_over_a_stats_table_larger_than_a_message_answers_over_every_row() {
    /// The seconds of per-expert counter rows the store holds.
    const SECONDS: u64 = 64;
    /// The seconds whose rows a statement returns whole, a result longer than a message.
    const RETURNED: u64 = 32;

    let directory = tempfile::tempdir().unwrap();
    let storage = StorageServer::start();
    let launch = launch(directory.path());
    let Daemon {
        mut requests,
        processes: _processes,
        engine: _engine,
        _claim: _held,
        ..
    } = started(directory.path(), &launch, &storage, &[]);
    until(&mut requests, START_TIMEOUT, |kind| match kind {
        from_engine::Kind::State(state) if state.state == wire::EngineState::Serving as i32 => {
            Some(())
        }
        _ => None,
    });

    let start = std::time::UNIX_EPOCH + Duration::from_secs(1_800_000_000);
    let clock = std::sync::Arc::new(SimulatedClock(std::sync::Mutex::new(start)));
    let store = daemon::observation::Store::new(
        std::sync::Arc::<SimulatedClock>::clone(&clock),
        Default::default(),
    )
    .unwrap();
    let name = "evoserve_expert_tokens_total";
    let mut totals = std::collections::BTreeMap::new();
    let mut returned = 0.0;
    for second in 0..SECONDS {
        *clock.0.lock().unwrap() = start + Duration::from_secs(second);
        let mut batch = Vec::new();
        for layer in 0..40_u64 {
            for expert in 0..256_u64 {
                let labels: daemon::observation::Labels = [
                    ("replica".to_owned(), "0".to_owned()),
                    ("scheduler".to_owned(), "0".to_owned()),
                    ("layer".to_owned(), format!("layers.{layer}.mlp.experts")),
                    ("expert".to_owned(), expert.to_string()),
                ]
                .into();
                let tokens = ((layer * 256 + expert) % 13 + 1 + second) as f64;
                *totals.entry(labels.clone()).or_insert(0.0) += tokens;
                if second < RETURNED {
                    returned += tokens;
                }
                batch.push((labels, tokens));
            }
        }
        store.record_counters_batch(name, 1, &batch).unwrap();
    }
    let bound = <wire::ToEngine as service::Message>::MAX_BYTES;
    let whole = whole_table(&store, "stats");
    assert!(whole > bound, "the table's {whole} bytes fit a message");

    let mut ids = 0;
    let (status, rows, fetches) = admin_query(
        &mut requests,
        &store,
        &mut ids,
        "SELECT count(*) AS n FROM stats",
    );
    assert_eq!(status, "HTTP/1.1 200 OK");
    assert_eq!(rows, serde_json::json!([{"n": 40 * 256 * SECONDS}]));
    // Every batch but the last is all but full: the table took more than a message's worth.
    assert!(
        fetches > whole / proto::FETCH_MAX_BYTES,
        "{fetches} fetches"
    );

    let (status, rows, _) = admin_query(
        &mut requests,
        &store,
        &mut ids,
        "SELECT name, labels, sum(value) AS total FROM stats WHERE histogram IS NULL \
         GROUP BY name, labels",
    );
    assert_eq!(status, "HTTP/1.1 200 OK");
    let read: std::collections::BTreeMap<daemon::observation::Labels, f64> = rows
        .as_array()
        .unwrap()
        .iter()
        .map(|row| {
            assert_eq!(row["name"], name);
            let labels = serde_json::from_value(row["labels"].clone()).unwrap();
            (labels, row["total"].as_f64().unwrap())
        })
        .collect();
    assert_eq!(read, totals);

    let (status, rows, fetches) = admin_query(&mut requests, &store, &mut ids, "SELECT 1");
    assert_eq!(status, "HTTP/1.1 200 OK");
    assert_eq!(rows, serde_json::json!([{"col_0": 1}]));
    assert_eq!(fetches, 0);

    // A result longer than a message crosses in parts: every row of the first `RETURNED`
    // seconds, its labels twice.
    let until = (start + Duration::from_secs(RETURNED))
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let (status, rows, _) = admin_query(
        &mut requests,
        &store,
        &mut ids,
        &format!(
            "SELECT time, name, labels, value, revision, labels AS again FROM stats \
             WHERE name = 'evoserve_expert_tokens_total' AND CAST(time AS BIGINT) < {until}"
        ),
    );
    assert_eq!(status, "HTTP/1.1 200 OK");
    let rows = rows.as_array().unwrap();
    assert_eq!(rows.len(), 40 * 256 * RETURNED as usize);
    let length = serde_json::to_vec(rows).unwrap().len();
    assert!(length > bound, "a result of {length} bytes fits a message");
    let total: f64 = rows.iter().map(|row| row["value"].as_f64().unwrap()).sum();
    assert_eq!(total, returned);

    // `events` reads the same way: 300,000 log events, more than a message of rows and more than
    // the 65,536 a request once carried, between two revision events.
    let pad = "x".repeat(160);
    let revision = daemon::observation::Fields::new;
    store.append(
        daemon::observation::Kind::Revision,
        Default::default(),
        revision(),
        1,
    );
    for n in 0..300_000_u64 {
        let fields = [
            ("n".to_owned(), n.into()),
            ("pad".to_owned(), pad.clone().into()),
        ]
        .into_iter()
        .collect();
        store.append(
            daemon::observation::Kind::Log,
            Default::default(),
            fields,
            1,
        );
    }
    store.append(
        daemon::observation::Kind::Revision,
        Default::default(),
        revision(),
        1,
    );
    let whole = whole_table(&store, "events");
    assert!(whole > bound, "the events' {whole} bytes fit a message");
    let (status, rows, fetches) = admin_query(
        &mut requests,
        &store,
        &mut ids,
        "SELECT kind, count(*) AS n, sum(CAST(fields['n'] AS BIGINT)) AS total FROM events \
         GROUP BY kind ORDER BY kind",
    );
    assert_eq!(status, "HTTP/1.1 200 OK");
    assert_eq!(
        rows,
        serde_json::json!([
            {"kind": "log", "n": 300_000, "total": 299_999.0 * 300_000.0 / 2.0},
            {"kind": "revision", "n": 2, "total": null},
        ])
    );
    assert!(
        fetches > whole / proto::FETCH_MAX_BYTES,
        "{fetches} fetches"
    );
}

/// Sends the engine command `HandleBytes` of `id` over `input` on `requests`, of the admin
/// listener when `is_admin`, carrying `stats_json`.
fn handle_bytes(
    requests: &mut Connection,
    id: u64,
    input: &str,
    is_admin: bool,
    stats_json: &[u8],
) {
    requests
        .deliver(&wire::ToEngine {
            kind: Some(wire::to_engine::Kind::Engine(wire::EngineCommand {
                kind: Some(wire::engine_command::Kind::HandleBytes(wire::HandleBytes {
                    id,
                    connection: id,
                    input: input.as_bytes().to_vec(),
                    is_admin,
                    stats_json: stats_json.to_vec(),
                    ..wire::HandleBytes::default()
                })),
            })),
        })
        .unwrap();
}

/// A statement that runs long, here one whose handler waits for the rows it fetched, delays
/// neither a `/metrics` scrape nor another statement: statements execute in a pool of their own,
/// apart from the admin worker, each in an instance of its own.
#[test]
fn a_statement_waiting_for_its_rows_delays_neither_metrics_nor_another_statement() {
    let directory = tempfile::tempdir().unwrap();
    let storage = StorageServer::start();
    let launch = launch(directory.path());
    let Daemon {
        mut requests,
        processes: _processes,
        engine: _engine,
        _claim: _held,
        ..
    } = started(directory.path(), &launch, &storage, &[]);
    until(&mut requests, START_TIMEOUT, |kind| match kind {
        from_engine::Kind::State(state) if state.state == wire::EngineState::Serving as i32 => {
            Some(())
        }
        _ => None,
    });
    let statement = |sql: &str| {
        format!(
            "POST /admin/query HTTP/1.1\r\nhost: admin\r\ncontent-type: text/plain\r\n\
             content-length: {}\r\n\r\n{sql}",
            sql.len()
        )
    };
    let response = |handled: wire::HandledBytes| {
        let text = String::from_utf8(handled.response).unwrap();
        text.split_once("\r\n\r\n").unwrap().1.to_owned()
    };

    // The long statement fetches its first rows, which the daemon does not answer yet.
    handle_bytes(
        &mut requests,
        1,
        &statement("SELECT count(*) AS n FROM stats"),
        true,
        b"",
    );
    until(&mut requests, LONG, |kind| match kind {
        from_engine::Kind::Operated(operated) if operated.id == 1 => match operated.reports {
            Some(wire::operated::Reports::Fetch(_)) => Some(()),
            other => panic!("the statement fetched no rows: {other:?}"),
        },
        _ => None,
    });

    // A scrape and another statement are answered meanwhile. The scrape reads the exported
    // series through a cursor over `metrics`, which the daemon answers with its rows, then none.
    let rows = br#"[{"time":1795678971000000000,"end_ns":1795678972000000000,"name":"request_success_total","instrument":"counter","labels":{},"value":12.0,"histogram":null,"revision":1}]"#;
    handle_bytes(
        &mut requests,
        2,
        "GET /metrics HTTP/1.1\r\nhost: local\r\n\r\n",
        false,
        b"",
    );
    handle_bytes(&mut requests, 3, &statement("SELECT 1"), true, b"");
    let fetched = |requests: &mut Connection, id: u64, correlation_id: u64, rows: &[u8]| {
        requests
            .deliver(&wire::ToEngine {
                kind: Some(wire::to_engine::Kind::Engine(wire::EngineCommand {
                    kind: Some(wire::engine_command::Kind::FetchResponse(
                        wire::FetchResponse {
                            id,
                            correlation_id,
                            rows: rows.to_vec(),
                            error: String::new(),
                        },
                    )),
                })),
            })
            .unwrap();
    };
    let mut answered = std::collections::BTreeMap::new();
    while answered.len() < 2 {
        let (id, reports) = until(&mut requests, LONG, |kind| match kind {
            from_engine::Kind::Operated(operated) if [2, 3, 5, 6].contains(&operated.id) => {
                Some((operated.id, operated.reports))
            }
            _ => None,
        });
        match (id, reports) {
            (2, Some(wire::operated::Reports::Fetch(fetch))) => {
                assert_eq!(fetch.table, "metrics");
                fetched(&mut requests, 5, 2, rows);
            }
            (5, Some(wire::operated::Reports::Fetch(_))) => fetched(&mut requests, 6, 5, b"[]"),
            (6 | 3, Some(wire::operated::Reports::HandledBytes(handled))) => {
                answered.insert(if id == 6 { 2 } else { 3 }, response(handled));
            }
            (id, other) => panic!("command {id} was answered {other:?}"),
        }
    }
    assert!(
        answered[&2].contains("request_success_total 12"),
        "{}",
        answered[&2]
    );
    assert_eq!(answered[&3], r#"[{"col_0":1}]"#);

    // The long statement goes on once its rows arrive: none.
    requests
        .deliver(&wire::ToEngine {
            kind: Some(wire::to_engine::Kind::Engine(wire::EngineCommand {
                kind: Some(wire::engine_command::Kind::FetchResponse(
                    wire::FetchResponse {
                        id: 4,
                        correlation_id: 1,
                        rows: b"[]".to_vec(),
                        error: String::new(),
                    },
                )),
            })),
        })
        .unwrap();
    let handled = until(&mut requests, LONG, |kind| match kind {
        from_engine::Kind::Operated(operated) if operated.id == 4 => match operated.reports {
            Some(wire::operated::Reports::HandledBytes(handled)) => Some(handled),
            other => panic!("the statement responded {other:?}"),
        },
        _ => None,
    });
    assert_eq!(response(handled), r#"[{"n":0}]"#);
}

/// The bound of each step of an engine on a device: its start reads and maps the release's
/// weights and captures its graphs, its sleep copies the graph
/// pools to host storage, and its close waits for the devices' work.
const DEVICE_BOUND: Duration = Duration::from_secs(1800);

/// An engine serving the released Qwen3-30B-A3B at tensor degree 2 on GPUs 0 and 1 that sleeps
/// and is then shut down ends in order: the sleep gives back its KV cache and suspends its graph
/// pools, and the shutdown closes every owner of its devices' state, streams included, before
/// the devices' contexts are reset, so the process exits with status 0 and its session closed
/// (`docs/admin.md`, Sleep, and wake; `Engine::close`), and its workers destroy the tensor
/// group's communicators, so none of the NCCL shared memory the serving process mapped is left
/// in `/dev/shm` (`docs/architecture.md`, the orderly close). The driver reads a stream of a reset
/// context through freed state once another device's context was reset too, so the case takes
/// two devices; the FP32 fixture has no kernels on a device.
#[test]
#[ignore = "needs GPUs 0 and 1 and the released Qwen3-30B-A3B"]
fn an_engine_on_a_device_shut_down_while_asleep_exits_in_order() {
    let directory = tempfile::tempdir().unwrap();
    let storage = StorageServer::with_transfer_server(transfer_program());
    let mut launch = launch(directory.path());
    launch.engine_config.device.device = proto::config::DeviceKind::Cuda;
    launch.engine_config.model.model = testkit::assets::QWEN3_30B_A3B
        .snapshot()
        .to_string_lossy()
        .into_owned();
    launch.devices = vec![0, 1];
    let parallel = &mut launch.engine_config.parallel;
    parallel.tensor_parallel_size = std::num::NonZeroUsize::new(2).unwrap();
    parallel.worker_groups = vec![WorkerGroupConfig::placed(
        &["localhost".to_owned()],
        proto::config::DeviceKind::Cuda,
        2,
        2,
        WorkerGroupConfig::single_block(proto::config::DEFAULT_BLOCK, 2),
    )];
    // The process interface and the claim stay open until the engine exits, as its daemon's do.
    let Daemon {
        mut engine,
        mut requests,
        processes: _processes,
        _claim: _held,
        token,
    } = started(directory.path(), &launch, &storage, &[]);

    // A start on a device captures its graphs and creates its KV cache before it serves.
    until(&mut requests, DEVICE_BOUND, |kind| match kind {
        from_engine::Kind::State(state) if state.state == wire::EngineState::Serving as i32 => {
            Some(())
        }
        _ => None,
    });
    // The tensor group's two ranks are threads of the one process, whose communicators' proxies
    // map NCCL's shared memory while they serve, linked in `/dev/shm` or already unlinked.
    let shared = nccl_shared_memory(engine.child.id());
    assert!(
        !shared.is_empty(),
        "the serving engine maps no NCCL shared memory"
    );

    let sleep = wire::engine_command::Kind::ResizeCache(wire::ResizeCache {
        id: 31,
        change: wire::CacheChange::Sleep as i32,
        ..Default::default()
    });
    requests
        .deliver(&wire::ToEngine {
            kind: Some(wire::to_engine::Kind::Engine(wire::EngineCommand {
                kind: Some(sleep),
            })),
        })
        .unwrap();
    let slept = until(&mut requests, DEVICE_BOUND, |kind| match kind {
        from_engine::Kind::Operated(operated) if operated.id == 31 => Some(operated.error),
        _ => None,
    });
    assert_eq!(slept, "");

    requests
        .deliver(&wire::ToEngine {
            kind: Some(wire::to_engine::Kind::Engine(wire::EngineCommand {
                kind: Some(wire::engine_command::Kind::Shutdown(wire::Shutdown {})),
            })),
        })
        .unwrap();
    let status = engine.exited(DEVICE_BOUND);
    assert!(status.success(), "the engine exited with {status}");
    assert!(!holds_session(&storage, launch.epoch, launch.engine, token));

    let left: Vec<&PathBuf> = shared.iter().filter(|path| path.exists()).collect();
    assert!(
        left.is_empty(),
        "the engine's close left NCCL's shared memory {left:?}"
    );
}

/// An engine of the dedicated expert group of [`dedicated_experts`] that is killed while it
/// serves leaves none of NCCL's shared memory once its daemon reaped it: the union's exchange
/// communicator keeps its files linked in `/dev/shm` while it lives, the kill ends the process
/// before any communicator is destroyed, and the daemon removes the files the process stated it
/// maps, which no process maps once it is gone (`service::shared_memory`, `docs/architecture.md`,
/// the orderly close).
#[test]
#[ignore = "needs GPUs 0 and 1 and the released Qwen3-30B-A3B"]
fn an_engine_killed_while_it_serves_leaves_no_nccl_shared_memory_once_reaped() {
    let directory = tempfile::tempdir().unwrap();
    let storage = StorageServer::with_transfer_server(transfer_program());
    let launch = dedicated_experts(directory.path());
    let Daemon {
        mut engine,
        mut requests,
        processes: _processes,
        _claim: _held,
        token: _,
    } = started(directory.path(), &launch, &storage, &[]);
    until(&mut requests, DEVICE_BOUND, |kind| match kind {
        from_engine::Kind::State(state) if state.state == wire::EngineState::Serving as i32 => {
            Some(())
        }
        _ => None,
    });
    let linked: Vec<PathBuf> = nccl_shared_memory(engine.child.id())
        .into_iter()
        .filter(|path| path.exists())
        .collect();
    assert!(
        !linked.is_empty(),
        "the serving engine keeps no NCCL shared memory linked"
    );

    engine.child.kill().unwrap();
    let status = engine.exited(DEVICE_BOUND);
    assert_eq!(
        std::os::unix::process::ExitStatusExt::signal(&status),
        Some(rustix::process::Signal::KILL.as_raw()),
        "the engine exited with {status}"
    );
    // Nothing removes the files of communicators a killed process never destroyed but its daemon.
    let killed: Vec<&PathBuf> = linked.iter().filter(|path| path.exists()).collect();
    assert_eq!(
        killed.len(),
        linked.len(),
        "the kill left {killed:?} of {linked:?}"
    );

    service::shared_memory::release(&engine.shared);
    let left: Vec<&PathBuf> = linked.iter().filter(|path| path.exists()).collect();
    assert!(
        left.is_empty(),
        "the killed engine's daemon left NCCL's shared memory {left:?}"
    );
}

/// An engine of the released Qwen3-30B-A3B at tensor degree 2 on GPUs 0 and 1 whose start fails
/// once its tensor group's communicators formed leaves none of NCCL's shared memory once its
/// daemon reaped it. Its checkpoint lacks a weight file its index names: each rank forms the
/// group while it reads the checkpoint's headers beside it, and the read fails with the group
/// formed. The communicators keep files linked in `/dev/shm`, the failed epoch ends the process
/// without destroying them, and the daemon removes the files the process stated as the group
/// formed, which no process maps once it is gone (`service::shared_memory`, `docs/architecture.md`,
/// the orderly close).
#[test]
#[ignore = "needs GPUs 0 and 1 and the released Qwen3-30B-A3B"]
fn an_engine_whose_start_fails_after_its_group_formed_leaves_no_nccl_shared_memory_once_reaped() {
    let directory = tempfile::tempdir().unwrap();
    let storage = StorageServer::with_transfer_server(transfer_program());

    // The release's files but its last weight file, which its index names.
    let release = testkit::assets::QWEN3_30B_A3B.snapshot();
    let checkpoint = directory.path().join("checkpoint");
    std::fs::create_dir(&checkpoint).unwrap();
    for entry in std::fs::read_dir(&release).unwrap() {
        let path = entry.unwrap().path();
        let name = path.file_name().unwrap().to_owned();
        if name != "model-00016-of-00016.safetensors" {
            std::os::unix::fs::symlink(&path, checkpoint.join(name)).unwrap();
        }
    }

    let mut launch = launch(directory.path());
    launch.engine_config.device.device = proto::config::DeviceKind::Cuda;
    launch.engine_config.model.model = checkpoint.to_string_lossy().into_owned();
    launch.devices = vec![0, 1];
    let parallel = &mut launch.engine_config.parallel;
    parallel.tensor_parallel_size = std::num::NonZeroUsize::new(2).unwrap();
    parallel.worker_groups = vec![WorkerGroupConfig::placed(
        &["localhost".to_owned()],
        proto::config::DeviceKind::Cuda,
        2,
        2,
        WorkerGroupConfig::single_block(proto::config::DEFAULT_BLOCK, 2),
    )];

    // NCCL's files of other processes of the host, which this case neither owns nor judges.
    let before = nccl_files();
    let Daemon {
        mut engine,
        requests: _requests,
        processes: _processes,
        _claim: _held,
        token: _,
    } = started(directory.path(), &launch, &storage, &[]);
    let status = engine.exited(DEVICE_BOUND);
    assert_eq!(status.code(), Some(1), "the engine exited with {status}");

    // A new file no process maps is the failed engine's: nothing but its daemon removes it.
    let unmapped = || -> Vec<PathBuf> {
        let mapped = nccl_files_mapped();
        nccl_files()
            .difference(&before)
            .filter(|path| !mapped.contains(*path))
            .cloned()
            .collect()
    };
    let failed = unmapped();
    assert!(
        !failed.is_empty(),
        "the failed start left no NCCL shared memory linked"
    );

    service::shared_memory::release(&engine.shared);
    let left: Vec<PathBuf> = failed.into_iter().filter(|path| path.exists()).collect();
    assert!(
        left.is_empty(),
        "the failed engine's daemon left NCCL's shared memory {left:?}"
    );
}

/// The launch of an engine serving the released Qwen3-30B-A3B with its attention group on GPU 0
/// and its routed experts on a dedicated expert group on GPU 1, the two ranks members of one
/// expert union; its daemon's sockets are in `directory`.
fn dedicated_experts(directory: &Path) -> EngineArgs {
    let mut launch = launch(directory);
    launch.engine_config.device.device = proto::config::DeviceKind::Cuda;
    launch.engine_config.model.model = testkit::assets::QWEN3_30B_A3B
        .snapshot()
        .to_string_lossy()
        .into_owned();

    // The attention group serves the requests; the expert group, which no scheduler serves,
    // computes the routed experts of the attention rank's tokens.
    let rank = |device: &str| proto::config::WorkerRank {
        host: "localhost".to_owned(),
        device: device.parse().unwrap(),
    };
    let attention = WorkerGroupConfig {
        id: proto::config::WorkerGroupId("attention".to_owned()),
        role: proto::config::WorkerGroupRole::default(),
        copies: 1,
        ranks: vec![rank("cuda:0")],
        blocks: WorkerGroupConfig::single_block(proto::config::DEFAULT_BLOCK, 1),
        queue_depth: 2,
        mem_fraction_static: None,
    };
    let experts = WorkerGroupConfig {
        id: proto::config::WorkerGroupId("experts".to_owned()),
        role: proto::config::WorkerGroupRole::Experts,
        copies: 1,
        ranks: vec![rank("cuda:1")],
        blocks: std::collections::BTreeMap::new(),
        queue_depth: 2,
        mem_fraction_static: None,
    };
    launch.engine_config.parallel.worker_groups = vec![attention, experts];
    launch.engine_config.moe.expert_parallel = true;
    launch.group = "attention".to_owned();
    launch.devices = vec![0, 1];
    launch.world_size = 2;
    launch
}

/// This build's `evoserve` as the program a Storage Server runs its Transfer Server from, the
/// allocator of the device storage an engine on a GPU loads into, as a daemon's server runs it.
fn transfer_program() -> storage_server::Program {
    storage_server::Program::open(
        Path::new(env!("CARGO_BIN_EXE_evoserve")),
        vec!["--log-level".into(), "warn".into(), "storage-server".into()],
    )
    .unwrap()
}

/// An engine serving the released Qwen3-30B-A3B with its attention on GPU 0 and its routed
/// experts on a dedicated expert group on GPU 1, the two ranks members of one expert union, ends
/// in order when it is shut down: the workers release the union's exchange transport, whose
/// package opens an NCCL communicator over the members (`deepep`, the selection of the
/// `expert_exchange` keys), so none of the NCCL shared memory the serving process mapped is left
/// in `/dev/shm` (`docs/architecture.md`, the orderly close).
#[test]
#[ignore = "needs GPUs 0 and 1 and the released Qwen3-30B-A3B"]
fn an_engine_of_a_dedicated_expert_group_releases_its_exchange_when_it_shuts_down() {
    let directory = tempfile::tempdir().unwrap();
    let storage = StorageServer::with_transfer_server(transfer_program());
    let launch = dedicated_experts(directory.path());

    // The process interface and the claim stay open until the engine exits, as its daemon's do.
    let Daemon {
        mut engine,
        mut requests,
        processes: _processes,
        _claim: _held,
        token: _,
    } = started(directory.path(), &launch, &storage, &[]);
    until(&mut requests, DEVICE_BOUND, |kind| match kind {
        from_engine::Kind::State(state) if state.state == wire::EngineState::Serving as i32 => {
            Some(())
        }
        _ => None,
    });
    // The union's two members are threads of the one process, whose exchange communicator's
    // proxies map NCCL's shared memory while they serve, linked in `/dev/shm` or already unlinked.
    let shared = nccl_shared_memory(engine.child.id());
    assert!(
        !shared.is_empty(),
        "the serving engine maps no NCCL shared memory"
    );

    requests
        .deliver(&wire::ToEngine {
            kind: Some(wire::to_engine::Kind::Engine(wire::EngineCommand {
                kind: Some(wire::engine_command::Kind::Shutdown(wire::Shutdown {})),
            })),
        })
        .unwrap();
    let status = engine.exited(DEVICE_BOUND);
    assert!(status.success(), "the engine exited with {status}");

    let left: Vec<&PathBuf> = shared.iter().filter(|path| path.exists()).collect();
    assert!(
        left.is_empty(),
        "the engine's close left NCCL's shared memory {left:?}"
    );
}

/// The files of NCCL's host shared memory (`/dev/shm/nccl-*`) that exist now, linked.
fn nccl_files() -> std::collections::BTreeSet<PathBuf> {
    std::fs::read_dir("/dev/shm")
        .unwrap()
        .filter_map(|entry| entry.ok().map(|entry| entry.path()))
        .filter(|path| path.to_string_lossy().starts_with("/dev/shm/nccl-"))
        .collect()
}

/// The files of NCCL's host shared memory that any process of the host maps now, of every
/// process this user may read the mappings of ([`nccl_shared_memory`]).
fn nccl_files_mapped() -> std::collections::BTreeSet<PathBuf> {
    std::fs::read_dir("/proc")
        .unwrap()
        .filter_map(|entry| entry.ok()?.file_name().to_str()?.parse::<u32>().ok())
        .flat_map(|pid| {
            std::fs::read_to_string(format!("/proc/{pid}/maps"))
                .map(|maps| {
                    maps.lines()
                        .filter_map(|line| line.split_whitespace().nth(5))
                        .filter(|path| path.starts_with("/dev/shm/nccl-"))
                        .map(PathBuf::from)
                        .collect::<Vec<_>>()
                })
                .unwrap_or_default()
        })
        .collect()
}

/// The files of NCCL's host shared memory (`/dev/shm/nccl-*`) that process `pid` maps: what its
/// communicators' proxies exchange through. NCCL may unlink a segment's file as soon as every
/// local peer mapped it (NCCL 2.30 does so for ranks that are threads of one process), so a
/// mapping counts whether its file is still linked or not; the files still linked are released
/// when NCCL destroys the communicators.
fn nccl_shared_memory(pid: u32) -> std::collections::BTreeSet<PathBuf> {
    let maps = std::fs::read_to_string(format!("/proc/{pid}/maps")).unwrap();

    // A mapping's path is its line's sixth field; an unlinked file's is followed by "(deleted)".
    maps.lines()
        .filter_map(|line| line.split_whitespace().nth(5))
        .filter(|path| path.starts_with("/dev/shm/nccl-"))
        .map(PathBuf::from)
        .collect()
}

/// The launch of the main process of host `host` in an epoch whose one worker group, of tensor
/// degree 2, has rank 0 on host `a` and rank 1 on host `b`: the Qwen3-MoE fixture on the meta
/// device, one scheduler, as engine 1 (the scheduler node, which holds rank 0) or 2 (its peer,
/// which holds rank 1). Both hosts are this one, each process with sockets of its own in
/// `directory` and a Storage Server of its own.
///
/// The group shards the fixture's routed experts by expert parallelism, each rank holding two of
/// the four whole experts at their full width (`docs/expert_parallelism.md`). A tensor split
/// would instead give each rank half of every expert's 64 channels, which the BF16 routed
/// product's layout pads with zeros to a whole block of 64 (`FusedMoe::DOWN`).
fn two_host_launch(directory: &Path, host: &str, world: World) -> EngineArgs {
    let mut launch = launch(directory);
    let group = WorkerGroupConfig::placed(
        &["a".to_owned(), "b".to_owned()],
        proto::config::DeviceKind::Cuda,
        2,
        2,
        WorkerGroupConfig::single_block(proto::config::DEFAULT_BLOCK, 2),
    );
    let parallel = &mut launch.engine_config.parallel;
    parallel.tensor_parallel_size = std::num::NonZeroUsize::new(2).unwrap();
    parallel.engine_host = "a".to_owned();
    parallel.worker_groups = vec![group];
    launch.engine_config.moe.expert_parallel = true;

    let rank = u32::from(host == "b");
    launch.engine = u64::from(rank) + 1;
    launch.scheduler_node = rank == 0;
    launch.rank = rank;
    launch.world_size = 2;
    launch.host = host.to_owned();
    launch.world = Some(world);
    launch
}

/// The released FastH3 checkpoint a media launch serves, loaded from its shard headers alone.
fn fast_h3() -> PathBuf {
    testkit::assets::FAST_H3_8_STEP.snapshot()
}

/// The base MiniMax-H3 release, loaded from its shard headers alone: its dense denoiser takes an
/// eight-way Ulysses split of the shortest timeline, which the sparse attention of the FastH3
/// exports refuses in the profile run, as it composes rows in blocks the split does not leave
/// whole.
fn minimax_h3() -> PathBuf {
    testkit::assets::MINIMAX_H3.snapshot()
}

/// A media deployment of two hosts: a two-host layout of `testkit::layouts`, whose leader is the
/// host it is given, and the checkpoint it places.
type Deployment = (fn(&str) -> Vec<WorkerGroupConfig>, PathBuf);

/// The launch of the main process of host `host` in an epoch that serves `checkpoint` as
/// `layout`, a two-host layout of `testkit::layouts`, places it on hosts `host-0` and `host-1`,
/// four devices each. The meta device, one scheduler, square videos of the shortest timeline and
/// prompts of up to 256 tokens; engine 1 (the scheduler node, `host-0`) or 2 (its peer,
/// `host-1`), each serving from the first rank its host holds. Both hosts are this one, each
/// process with sockets of its own in `directory` and a Storage Server of its own.
fn media_two_host_launch(
    directory: &Path,
    (layout, checkpoint): Deployment,
    host: &str,
    world: World,
) -> EngineArgs {
    let mut launch = launch(directory);
    let groups = layout("host-0");
    let hosts: Vec<&str> = groups
        .iter()
        .flat_map(|group| &group.ranks)
        .map(|rank| rank.host.as_str())
        .collect();
    launch.world_size = u32::try_from(hosts.len()).unwrap();
    launch.rank = u32::try_from(hosts.iter().position(|held| *held == host).unwrap()).unwrap();

    let config = &mut launch.engine_config;
    config.model.model = checkpoint.to_string_lossy().into_owned();
    config.model.max_model_len = 256;
    config.package = Some(testkit::layouts::package());
    config.parallel.engine_host = "host-0".to_owned();
    config.parallel.worker_groups = groups;
    config.video = proto::config::VideoConfig {
        max_seconds: Some(4.0),
        sizes: Some(vec!["768x768".to_owned()]),
        ..proto::config::VideoConfig::default()
    };

    let scheduler_node = host == "host-0";
    launch.engine = if scheduler_node { 1 } else { 2 };
    launch.scheduler_node = scheduler_node;
    launch.host = host.to_owned();
    launch.devices = vec![0, 1, 2, 3];
    launch.world = Some(world);
    launch
}

/// The two sockets the daemon reserves on the scheduler node for an epoch of two hosts: the peer
/// link's listener and the rendezvous of the ranks' host group. The scheduler node inherits both;
/// its peer dials them.
struct Reserved {
    channel: TcpListener,
    store: TcpListener,
}

impl Reserved {
    fn new() -> Self {
        Self {
            channel: TcpListener::bind("127.0.0.1:0").unwrap(),
            store: TcpListener::bind("127.0.0.1:0").unwrap(),
        }
    }

    /// The descriptors the scheduler node inherits.
    fn inherited(&self) -> Sockets {
        Sockets {
            channel: self.channel.as_raw_fd(),
            store: self.store.as_raw_fd(),
        }
    }

    /// The same descriptors, open while the sockets are, which the scheduler node's process
    /// inherits.
    fn descriptors(&self) -> [BorrowedFd<'_>; 2] {
        [self.channel.as_fd(), self.store.as_fd()]
    }

    /// Where the epoch's two processes meet: with the inherited descriptors for the scheduler
    /// node, without for its peer.
    fn world(&self, inherited: Option<Sockets>) -> World {
        World {
            scheduler: 1,
            channel: self.channel.local_addr().unwrap().to_string(),
            store: self.store.local_addr().unwrap().to_string(),
            peers: 1,
            inherited,
        }
    }
}

/// Reads the start of an epoch of two processes to its end: the scheduler node `a` states
/// `Serving` with its one scheduler, and both report their first generation to their daemons.
fn both_serve(a: &mut Daemon, b: &mut Daemon) {
    let info = until(&mut a.requests, START_TIMEOUT, |kind| match kind {
        from_engine::Kind::State(state) if state.state == wire::EngineState::Serving as i32 => {
            Some(state.info.expect("a serving engine states what it serves"))
        }
        _ => None,
    });
    assert_eq!(info.schedulers, 1);
    for daemon in [a, b] {
        let serving: proto::process::Upstream = daemon.processes.recv(LONG).unwrap().unwrap();
        assert!(matches!(
            serving.kind,
            Some(upstream::Kind::Report(proto::process::Report {
                kind: Some(report::Kind::Serving(proto::process::Serving {
                    generation: 1,
                    ..
                })),
            }))
        ));
    }
}

/// Shuts the scheduler node `a` down, which ends the epoch in order: its peer `b` reads the close
/// of its link and ends too, both with status 0, and neither host's Storage Server (`storage`, the
/// scheduler node's and the peer's, each with the launch generation of its host's engine) holds
/// that engine's session of `epoch`.
fn both_shut_down(a: &mut Daemon, b: &mut Daemon, storage: [(&StorageServer, u64); 2], epoch: u64) {
    a.requests
        .deliver(&wire::ToEngine {
            kind: Some(wire::to_engine::Kind::Engine(wire::EngineCommand {
                kind: Some(wire::engine_command::Kind::Shutdown(wire::Shutdown {})),
            })),
        })
        .unwrap();
    let status = a.engine.exited(LONG);
    assert!(status.success(), "the scheduler node exited with {status}");
    let status = b.engine.exited(LONG);
    assert!(status.success(), "the peer exited with {status}");
    for ((storage, engine), token) in storage.into_iter().zip([a.token, b.token]) {
        assert!(!holds_session(storage, epoch, engine, token));
    }
}

#[test]
fn an_epoch_of_two_processes_of_one_host_standing_for_two_hosts_serves_and_shuts_down() {
    let directory = tempfile::tempdir().unwrap();
    let (here, there) = (directory.path().join("a"), directory.path().join("b"));
    std::fs::create_dir_all(&here).unwrap();
    std::fs::create_dir_all(&there).unwrap();
    // Each host's Storage Server.
    let (storage_a, storage_b) = (StorageServer::start(), StorageServer::start());

    let reserved = Reserved::new();
    let inherited = reserved.inherited();
    let head = two_host_launch(&here, "a", reserved.world(Some(inherited)));
    let peer = two_host_launch(&there, "b", reserved.world(None));

    // The scheduler node accepts its peer before its rank loads; the peer registers once its
    // daemon responded to its claim.
    let mut a = started(&here, &head, &storage_a, &reserved.descriptors());
    let mut b = started(&there, &peer, &storage_b, &[]);

    // Both serve: the scheduler node with its one scheduler, its peer with none, each having
    // started its first generation.
    both_serve(&mut a, &mut b);

    // The scheduler node holds the epoch's session; the peer's host holds the session of its
    // host regions, where the peer's ranks take their parts.
    assert!(holds_session(&storage_a, head.epoch, head.engine, a.token));
    assert!(holds_session(&storage_b, peer.epoch, peer.engine, b.token));

    // A sleep and a wake reach the peer's ranks as well as the scheduler node's.
    let resize = |id, change: wire::CacheChange| {
        wire::engine_command::Kind::ResizeCache(wire::ResizeCache {
            id,
            change: change as i32,
            ..Default::default()
        })
    };
    let slept = operated(&mut a.requests, 21, resize(21, wire::CacheChange::Sleep));
    assert_eq!(slept, "");
    let woken = operated(&mut a.requests, 22, resize(22, wire::CacheChange::Wake));
    assert_eq!(woken, "");

    // One request is accepted by the one scheduler, sent while the epoch sleeps again: a meta
    // epoch computes nothing, so no request may run on it, and a sleeping scheduler holds what
    // it takes and forms no batch until a wake.
    let slept = operated(&mut a.requests, 23, resize(23, wire::CacheChange::Sleep));
    assert_eq!(slept, "");
    let request =
        proto::request::Request::Generation(Box::new(proto::request::GenerationRequest {
            trace: 0,
            request_id: proto::request::RequestId(11),
            prompt_token_ids: vec![1, 5, 6],
            multimodal_inputs: Default::default(),
            sampling: Default::default(),
            max_und_tokens: 2,
            priority: 0,
            cache: Default::default(),
            generated_token_ids: Vec::new(),
            adapter: 0,
            transfer: false,
            lend: None,
        }));
    a.requests
        .deliver(&wire::ToEngine {
            kind: Some(wire::to_engine::Kind::Submit(wire::Submit {
                requests: vec![request.to_wire()],
            })),
        })
        .unwrap();
    let accepted = until(&mut a.requests, LONG, |kind| match kind {
        from_engine::Kind::Accepted(accepted) => Some(accepted),
        _ => None,
    });
    assert_eq!(accepted.scheduler, 0);

    // A shutdown of the scheduler node ends the epoch in order.
    let storage = [(&storage_a, head.engine), (&storage_b, peer.engine)];
    both_shut_down(&mut a, &mut b, storage, head.epoch);
}

/// Starts an epoch of two processes of this host standing for hosts `host-0` and `host-1` that
/// serves `deployment`, a two-host layout of `testkit::layouts` and the checkpoint it places,
/// the scheduler node serving from rank 0 and its peer from `peer_rank`, the first rank of
/// `host-1`; reads both to `Serving`, each holding its session on its own host's Storage Server,
/// and shuts the epoch down in order.
fn media_epoch_serves_and_shuts_down(deployment: Deployment, peer_rank: u32) {
    let directory = tempfile::tempdir().unwrap();
    let (here, there) = (directory.path().join("a"), directory.path().join("b"));
    std::fs::create_dir_all(&here).unwrap();
    std::fs::create_dir_all(&there).unwrap();
    let (storage_a, storage_b) = (StorageServer::start(), StorageServer::start());

    let reserved = Reserved::new();
    let inherited = reserved.inherited();
    let world = reserved.world(Some(inherited));
    let head = media_two_host_launch(&here, deployment.clone(), "host-0", world);
    let world = reserved.world(None);
    let peer = media_two_host_launch(&there, deployment, "host-1", world);
    assert_eq!((head.rank, peer.rank), (0, peer_rank));

    let mut a = started(&here, &head, &storage_a, &reserved.descriptors());
    let mut b = started(&there, &peer, &storage_b, &[]);
    both_serve(&mut a, &mut b);
    assert!(holds_session(&storage_a, head.epoch, head.engine, a.token));
    assert!(holds_session(&storage_b, peer.epoch, peer.engine, b.token));

    let storage = [(&storage_a, head.engine), (&storage_b, peer.engine)];
    both_shut_down(&mut a, &mut b, storage, head.epoch);
}

/// A media epoch whose two replicas each lie on one of two hosts, as
/// `testkit::layouts::fasth3_ulysses4x2_two_host` places them, forms no block's group across its
/// two processes: the scheduler node and its peer each start their own host's ranks, and both
/// serve.
#[test]
#[ignore = "reads the headers of a released FastH3 checkpoint, which the repository does not hold"]
fn a_media_epoch_whose_replicas_lie_on_two_hosts_serves_and_shuts_down() {
    media_epoch_serves_and_shuts_down((testkit::layouts::fasth3_ulysses4x2_two_host, fast_h3()), 4);
}

/// A media epoch whose one Ulysses8 replica spans two hosts, as
/// `testkit::layouts::ulysses8_two_host` places it, forms its denoiser's and its text encoder's
/// groups across its processes: the scheduler node, which holds ranks 0 to 3 of the `model`
/// group, and its peer, which holds ranks 4 to 7, both start and serve.
#[test]
#[ignore = "reads the headers of the released MiniMax-H3 checkpoint, which the repository does not hold"]
fn a_media_epoch_whose_replica_spans_two_hosts_serves_and_shuts_down() {
    media_epoch_serves_and_shuts_down((testkit::layouts::ulysses8_two_host, minimax_h3()), 4);
}

/// The two-host reference deployment, `testkit::layouts::ulysses8_reference_two_host`,
/// whose text encoder lies on `host-0`'s four devices: both processes start and serve.
#[test]
#[ignore = "reads the headers of the released MiniMax-H3 checkpoint, which the repository does not hold"]
fn the_two_host_reference_epoch_serves_and_shuts_down() {
    media_epoch_serves_and_shuts_down(
        (testkit::layouts::ulysses8_reference_two_host, minimax_h3()),
        4,
    );
}

/// The launch of the main process of epoch `epoch`, engine `epoch`, serving the released
/// Qwen3-30B-A3B at tensor degree `devices.len()`, rank `i` on GPU `devices[i]`; its daemon's
/// sockets are in `directory`.
fn released_on_gpus(directory: &Path, epoch: u64, devices: &[u32]) -> EngineArgs {
    let mut launch = testkit::serving::launch();
    launch.engine_config.model.model = testkit::assets::QWEN3_30B_A3B
        .snapshot()
        .to_string_lossy()
        .into_owned();
    launch.epoch = epoch;
    launch.engine = epoch;
    launch.scheduler_node = true;
    launch.requests = format!("unix:{}", directory.join("requests.sock").display());
    launch.processes = format!("unix:{}", directory.join("processes.sock").display());
    launch.devices = devices.to_vec();
    let ranks = devices.len();
    let parallel = &mut launch.engine_config.parallel;
    parallel.tensor_parallel_size = std::num::NonZeroUsize::new(ranks).unwrap();
    let mut group = WorkerGroupConfig::placed(
        &["localhost".to_owned()],
        proto::config::DeviceKind::Cuda,
        ranks,
        2,
        WorkerGroupConfig::single_block(proto::config::DEFAULT_BLOCK, ranks),
    );
    for (rank, device) in group.ranks.iter_mut().zip(devices) {
        rank.device = proto::config::RankDevice::cuda(*device);
    }
    parallel.worker_groups = vec![group];
    launch
}

/// Waits until the engine on `requests` reports `EngineState::Serving`.
fn wait_serving(requests: &mut Connection) {
    until(requests, DEVICE_BOUND, |kind| match kind {
        from_engine::Kind::State(state) if state.state == wire::EngineState::Serving as i32 => {
            Some(())
        }
        _ => None,
    });
}

/// Asserts that `ranks` ranks of the engine on `requests` report zero checkpoint bytes read, zero
/// publications from reads, and nonzero derived bytes.
fn assert_zero_checkpoint_derivation(requests: &mut Connection, ranks: usize) {
    let loads = until(requests, LONG, |kind| match kind {
        from_engine::Kind::Metrics(metrics) if metrics.weights.len() == ranks => {
            Some(metrics.weights)
        }
        _ => None,
    });
    for load in &loads {
        assert_eq!(
            (load.checkpoint_bytes, load.published),
            (0, 0),
            "rank {} on GPU {} read from the checkpoint",
            load.rank,
            load.device
        );
        assert!(
            load.derived_bytes > 0,
            "rank {} on GPU {} derived nothing",
            load.rank,
            load.device
        );
    }
}

/// An engine of a later epoch at another tensor degree takes every weight from the copies the
/// serving epoch retains on the host's GPUs: epoch 1 serves the released Qwen3-30B-A3B at tensor
/// degree 1 on GPU 0 and is committed; epoch 2 starts beside it at tensor degree 2 on GPUs 1 and
/// 2, its Storage Server copying between the GPUs by the host's measured calibration, and the
/// metrics of its main process state, for each rank, that its load read nothing from the
/// checkpoint and published nothing from reads, every byte derived on its GPU from epoch 1's
/// (`docs/architecture.md`, Copy manifests).
#[test]
#[ignore = "needs GPUs 0, 1 and 2 and the released Qwen3-30B-A3B"]
fn an_epoch_of_another_tensor_degree_reads_no_weight_from_the_checkpoint() {
    // The host's calibration, measured as an operator measures it for
    // `storage_config.transfer_calibration`.
    let calibrated = tempfile::tempdir().unwrap();
    let calibration = calibrated.path().join("transfer.json");
    let measured = Command::new(env!("CARGO_BIN_EXE_evoserve"))
        .args(["storage-server", "calibrate", "--output"])
        .arg(&calibration)
        .status()
        .unwrap();
    assert!(measured.success(), "the calibration ended with {measured}");
    let storage = StorageServer::with_calibrated_transfer_server(transfer_program(), &calibration);

    let first_directory = tempfile::tempdir().unwrap();
    let first_launch = released_on_gpus(first_directory.path(), 1, &[0]);
    let Daemon {
        engine: _first,
        requests: mut first_requests,
        processes: _first_processes,
        _claim: mut claim_client,
        token: _,
    } = started(first_directory.path(), &first_launch, &storage, &[]);
    wait_serving(&mut first_requests);
    // Committed, its weights are every later epoch's to read, as the daemon publishes the epoch
    // an update commits.
    claim_client.publish(vec![1]).unwrap();

    let second_directory = tempfile::tempdir().unwrap();
    let second_launch = released_on_gpus(second_directory.path(), 2, &[1, 2]);
    let Daemon {
        engine: _second,
        requests: mut second_requests,
        processes: _second_processes,
        _claim: _held,
        token: _,
    } = started_under(
        second_directory.path(),
        &second_launch,
        &storage,
        &[],
        claim_client,
    );
    wait_serving(&mut second_requests);
    assert_zero_checkpoint_derivation(&mut second_requests, 2);
}

/// An engine starting on a host whose own Storage Server holds no weights derives every weight
/// (including layout-converted expert stacks) from a peer host's Storage Server listed in
/// `weight_peers`, reading zero checkpoint bytes. Two Storage Servers on one machine stand for
/// two hosts: epoch 1 serves Qwen3-30B-A3B at TP1 on GPU 0 on the source server, and epoch 2
/// starts at TP2 on GPUs 1 and 2 on the target server with the source server's TCP endpoint in
/// `weight_peers`.
#[test]
#[ignore = "needs GPUs 0, 1 and 2, fabric/RDMA and the released Qwen3-30B-A3B"]
fn an_epoch_on_another_host_reads_no_weight_from_the_checkpoint() {
    let calibrated = tempfile::tempdir().unwrap();
    let calibration = calibrated.path().join("transfer.json");
    let measured = Command::new(env!("CARGO_BIN_EXE_evoserve"))
        .args([
            "storage-server",
            "calibrate",
            "--fabric",
            "--reads",
            "--output",
        ])
        .arg(&calibration)
        .status()
        .unwrap();
    assert!(measured.success(), "the calibration ended with {measured}");

    let source_storage =
        StorageServer::with_peer_calibrated_transfer_server(transfer_program(), &calibration);
    let target_storage =
        StorageServer::with_peer_calibrated_transfer_server(transfer_program(), &calibration);
    let source_endpoint = source_storage.peer_endpoint().unwrap().to_owned();
    let secret = storage::protocol::PeerSecret([0x5a; 32]);

    // Source host: claim, admit peers, start epoch 1 (TP1 on GPU 0), publish.
    let first_directory = tempfile::tempdir().unwrap();
    let first_launch = released_on_gpus(first_directory.path(), 1, &[0]);
    let mut source_claim =
        storage::ClaimClient::connect(&source_storage.socket, DEPLOYMENT).unwrap();
    source_claim
        .claim(storage::Claimant::Head, 0, Vec::new(), Vec::new())
        .unwrap();
    source_claim.admit_peers(secret).unwrap();
    let Daemon {
        engine: _first,
        requests: mut first_requests,
        processes: _first_processes,
        _claim: mut source_claim,
        token: _,
    } = started_under(
        first_directory.path(),
        &first_launch,
        &source_storage,
        &[],
        source_claim,
    );
    wait_serving(&mut first_requests);
    source_claim.publish(vec![1]).unwrap();

    // Target host: empty Storage Server, admit the same peer secret, start epoch 2 (TP2 on
    // GPUs 1 and 2) with `source_endpoint` in `weight_peers`.
    let second_directory = tempfile::tempdir().unwrap();
    let mut second_launch = released_on_gpus(second_directory.path(), 2, &[1, 2]);
    second_launch.weight_peers = vec![source_endpoint];
    let mut target_claim =
        storage::ClaimClient::connect(&target_storage.socket, DEPLOYMENT).unwrap();
    target_claim
        .claim(storage::Claimant::Head, 0, Vec::new(), Vec::new())
        .unwrap();
    target_claim.admit_peers(secret).unwrap();
    let Daemon {
        engine: _second,
        requests: mut second_requests,
        processes: _second_processes,
        _claim: _target_claim,
        token: _,
    } = started_under(
        second_directory.path(),
        &second_launch,
        &target_storage,
        &[],
        target_claim,
    );
    wait_serving(&mut second_requests);
    assert_zero_checkpoint_derivation(&mut second_requests, 2);
}

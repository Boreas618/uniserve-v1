//! The engine process started as a daemon starts it, the `engine` command of the `hlse`
//! executable, end to end on the meta device.
//!
//! The test plays the daemon on two Unix sockets (the request interface and the process
//! interface) and runs a Storage Server on a thread of its own process. It starts the built
//! `hlse engine` with a launch of the Qwen3-MoE fixture on one rank of one group, `device = "meta"`: the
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
use std::collections::HashMap;
use std::net::TcpListener;
use std::os::fd::{AsFd as _, AsRawFd as _, BorrowedFd, OwnedFd};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, ExitStatus};
use std::sync::{Arc, Mutex, OnceLock, mpsc};
use std::time::{Duration, Instant};

use hlse_core::graph_lease::{
    CollectiveLease, CollectiveLeaseInput, CollectiveLeaseOutput, GpuId, HolderId, HolderMode,
};
use hlse_core::machine::Machine;
use proto::config::{EngineArgs, Sockets, WorkerGroupConfig, World};
use proto::process::{
    CollectiveLeaseEvent, CollectiveLeaseGrantExclusive, CollectiveLeaseRegistered,
    CollectiveLeaseRequest, CollectiveLeaseRevokeExclusive, CollectiveLeaseStepGranted,
    collective_lease_event, collective_lease_request, downstream, report, upstream,
};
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
/// holds it (`service::shm`).
struct EngineProcess {
    child: Child,
    exit: OwnedFd,
    shared: OwnedFd,
}

impl EngineProcess {
    /// Starts `command` as the engine process, which inherits a shared memory file of its own.
    fn spawn(command: &mut Command) -> Self {
        let shared = service::shm::create().unwrap();
        service::shm::inherit(command, &shared);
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

impl Drop for EngineProcess {
    /// Ends the process as its daemon reaps it: killed when it has not exited, and the shared
    /// memory files it stated removed once no process maps them, so a test that ends with its
    /// engine running, or fails, leaves none of NCCL's files in `/dev/shm`.
    fn drop(&mut self) {
        if self.child.try_wait().ok().flatten().is_none() {
            let _ = self.child.kill();
            let _ = self.child.wait();
        }
        service::shm::release(&self.shared);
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
fn accept(listener: &Listener, engine: &mut EngineProcess, bound: Duration) -> Connection {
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

/// Thin wire adapter over the Verus-verified [`CollectiveLease`] machine, mirroring the leader
/// daemon's `CollectiveArbiter` so the engine integration harness exercises real v47 arbitration.
#[derive(Default)]
struct CollectiveArbiter {
    machine: CollectiveLease,
    gpu_ids: HashMap<(String, u32), GpuId>,
    next_gpu_id: GpuId,
    client_to_global: HashMap<(u64, u64), HolderId>,
    global_to_client: HashMap<HolderId, (u64, u64)>,
    next_holder_id: HolderId,
}

impl CollectiveArbiter {
    fn intern_gpu(&mut self, host: &str, device: u32) -> GpuId {
        let host = if host.is_empty() {
            "localhost".to_owned()
        } else {
            host.to_owned()
        };
        if let Some(&id) = self.gpu_ids.get(&(host.clone(), device)) {
            return id;
        }
        self.next_gpu_id = self.next_gpu_id.wrapping_add(1).max(1);
        let id = self.next_gpu_id;
        self.gpu_ids.insert((host, device), id);
        id
    }

    fn drain_outputs(&mut self) -> Vec<(u64, CollectiveLeaseEvent)> {
        let mut out = Vec::new();
        while let Some(ev) = self.machine.next() {
            let (owner, global_holder, kind) = match ev {
                CollectiveLeaseOutput::Registered {
                    owner,
                    holder,
                    exclusive,
                } => (
                    owner,
                    holder,
                    collective_lease_event::Kind::Registered(CollectiveLeaseRegistered {
                        holder: 0,
                        exclusive,
                    }),
                ),
                CollectiveLeaseOutput::RevokeExclusive { owner, holder } => (
                    owner,
                    holder,
                    collective_lease_event::Kind::RevokeExclusive(CollectiveLeaseRevokeExclusive {
                        holder: 0,
                    }),
                ),
                CollectiveLeaseOutput::GrantExclusive { owner, holder } => (
                    owner,
                    holder,
                    collective_lease_event::Kind::GrantExclusive(CollectiveLeaseGrantExclusive {
                        holder: 0,
                    }),
                ),
                CollectiveLeaseOutput::StepGranted { owner, holder, seq } => (
                    owner,
                    holder,
                    collective_lease_event::Kind::StepGranted(CollectiveLeaseStepGranted {
                        holder: 0,
                        seq,
                    }),
                ),
            };
            let Some(&(target_conn, local_holder)) = self.global_to_client.get(&global_holder)
            else {
                continue;
            };
            debug_assert_eq!(target_conn, owner);
            let kind = match kind {
                collective_lease_event::Kind::Registered(mut m) => {
                    m.holder = local_holder;
                    collective_lease_event::Kind::Registered(m)
                }
                collective_lease_event::Kind::RevokeExclusive(mut m) => {
                    m.holder = local_holder;
                    collective_lease_event::Kind::RevokeExclusive(m)
                }
                collective_lease_event::Kind::GrantExclusive(mut m) => {
                    m.holder = local_holder;
                    collective_lease_event::Kind::GrantExclusive(m)
                }
                collective_lease_event::Kind::StepGranted(mut m) => {
                    m.holder = local_holder;
                    collective_lease_event::Kind::StepGranted(m)
                }
            };
            out.push((target_conn, CollectiveLeaseEvent { kind: Some(kind) }));
        }
        out
    }

    fn handle(
        &mut self,
        connection: u64,
        request: CollectiveLeaseRequest,
    ) -> Vec<(u64, CollectiveLeaseEvent)> {
        let Some(kind) = request.kind else {
            return Vec::new();
        };
        match kind {
            collective_lease_request::Kind::Register(reg) => {
                if reg.gpus.is_empty() {
                    return Vec::new();
                }
                if let Some(&existing_global) = self.client_to_global.get(&(connection, reg.holder))
                {
                    let exclusive =
                        self.machine.holder_mode(existing_global) == Some(HolderMode::Exclusive);
                    return vec![(
                        connection,
                        CollectiveLeaseEvent {
                            kind: Some(collective_lease_event::Kind::Registered(
                                CollectiveLeaseRegistered {
                                    holder: reg.holder,
                                    exclusive,
                                },
                            )),
                        },
                    )];
                }
                let gpus: Vec<GpuId> = reg
                    .gpus
                    .iter()
                    .map(|gpu| self.intern_gpu(&gpu.host, gpu.device))
                    .collect();
                self.next_holder_id = self.next_holder_id.wrapping_add(1).max(1);
                let global_holder = self.next_holder_id;
                self.client_to_global
                    .insert((connection, reg.holder), global_holder);
                self.global_to_client
                    .insert(global_holder, (connection, reg.holder));
                self.machine.take(CollectiveLeaseInput::Register {
                    owner: connection,
                    holder: global_holder,
                    gpus,
                });
                self.drain_outputs()
            }
            collective_lease_request::Kind::Unregister(unreg) => {
                let Some(global_holder) = self.client_to_global.remove(&(connection, unreg.holder))
                else {
                    return Vec::new();
                };
                self.global_to_client.remove(&global_holder);
                self.machine.take(CollectiveLeaseInput::Unregister {
                    owner: connection,
                    holder: global_holder,
                });
                self.drain_outputs()
            }
            collective_lease_request::Kind::Yielded(yielded) => {
                let Some(&global_holder) = self.client_to_global.get(&(connection, yielded.holder))
                else {
                    return Vec::new();
                };
                self.machine.take(CollectiveLeaseInput::Yielded {
                    owner: connection,
                    holder: global_holder,
                });
                self.drain_outputs()
            }
            collective_lease_request::Kind::AcquireStep(acq) => {
                let Some(&global_holder) = self.client_to_global.get(&(connection, acq.holder))
                else {
                    return Vec::new();
                };
                self.machine.take(CollectiveLeaseInput::AcquireStep {
                    owner: connection,
                    holder: global_holder,
                    seq: acq.seq,
                });
                self.drain_outputs()
            }
            collective_lease_request::Kind::ReleaseStep(rel) => {
                let Some(&global_holder) = self.client_to_global.get(&(connection, rel.holder))
                else {
                    return Vec::new();
                };
                self.machine.take(CollectiveLeaseInput::ReleaseStep {
                    owner: connection,
                    holder: global_holder,
                    seq: rel.seq,
                });
                self.drain_outputs()
            }
        }
    }

    fn disconnect(&mut self, connection: u64) -> Vec<(u64, CollectiveLeaseEvent)> {
        let dropped: Vec<HolderId> = self
            .client_to_global
            .iter()
            .filter_map(|(&(conn, _), &gid)| (conn == connection).then_some(gid))
            .collect();
        if dropped.is_empty() {
            return Vec::new();
        }
        self.client_to_global
            .retain(|&(conn, _), _| conn != connection);
        for gid in dropped {
            self.global_to_client.remove(&gid);
        }
        self.machine
            .take(CollectiveLeaseInput::Disconnect { owner: connection });
        self.drain_outputs()
    }
}

/// Shared v47 collective lease hub for all test daemons attached to the same Storage Server.
#[derive(Default)]
struct CollectiveHub {
    arbiter: CollectiveArbiter,
    next_connection: u64,
    writers: HashMap<u64, Arc<Mutex<Connection>>>,
}

impl CollectiveHub {
    fn register_connection(&mut self, writer: Arc<Mutex<Connection>>) -> u64 {
        self.next_connection = self.next_connection.wrapping_add(1).max(1);
        let id = self.next_connection;
        self.writers.insert(id, writer);
        id
    }

    fn resolve(
        &self,
        events: Vec<(u64, CollectiveLeaseEvent)>,
    ) -> Vec<(Arc<Mutex<Connection>>, CollectiveLeaseEvent)> {
        events
            .into_iter()
            .filter_map(|(target, event)| {
                self.writers
                    .get(&target)
                    .cloned()
                    .map(|writer| (writer, event))
            })
            .collect()
    }

    fn handle(
        &mut self,
        connection: u64,
        request: CollectiveLeaseRequest,
    ) -> Vec<(Arc<Mutex<Connection>>, CollectiveLeaseEvent)> {
        let events = self.arbiter.handle(connection, request);
        self.resolve(events)
    }

    fn disconnect(
        &mut self,
        connection: u64,
    ) -> Vec<(Arc<Mutex<Connection>>, CollectiveLeaseEvent)> {
        self.writers.remove(&connection);
        let events = self.arbiter.disconnect(connection);
        self.resolve(events)
    }
}

/// Looks up the [`CollectiveHub`] scoped to one test [`StorageServer`] socket so unrelated tests
/// remain isolated while co-resident engines in the same test arbitrate overlapping GPUs together.
fn collective_hub(scope: &Path) -> Arc<Mutex<CollectiveHub>> {
    static HUBS: OnceLock<Mutex<HashMap<PathBuf, Arc<Mutex<CollectiveHub>>>>> = OnceLock::new();
    let hubs = HUBS.get_or_init(|| Mutex::new(HashMap::new()));
    let mut guard = hubs.lock().unwrap();
    Arc::clone(
        guard
            .entry(scope.to_path_buf())
            .or_insert_with(|| Arc::new(Mutex::new(CollectiveHub::default()))),
    )
}

/// Delivers v47 collective lease events outside the hub lock so socket I/O cannot block or
/// deadlock arbitration across co-resident engines.
fn deliver_lease_events(events: Vec<(Arc<Mutex<Connection>>, CollectiveLeaseEvent)>) {
    for (writer, event) in events {
        let frame = proto::process::Downstream {
            kind: Some(downstream::Kind::CollectiveLease(event)),
        };
        if let Ok(mut guard) = writer.lock() {
            let _ = guard.deliver(&frame);
        }
    }
}

/// The daemon end of an engine's process interface once the handshake and claim succeeded.
///
/// A background pump serves v47 `CollectiveLease` requests over the verified [`CollectiveLease`]
/// arbiter and forwards all other upstream frames (such as `Report(Serving)`) to [`Self::recv`].
struct ProcessLink {
    incoming: mpsc::Receiver<proto::process::Upstream>,
    /// Writer handle shared with the hub, used on drop to shut down the socket and wake the pump.
    shutdown: Arc<Mutex<Connection>>,
    pump: Option<std::thread::JoinHandle<()>>,
}

impl ProcessLink {
    fn spawn(scope: &Path, processes: Connection) -> Self {
        Self::spawn_on_hub(collective_hub(scope), processes)
    }

    fn spawn_on_hub(hub: Arc<Mutex<CollectiveHub>>, mut processes: Connection) -> Self {
        let writer = Arc::new(Mutex::new(processes.writer().unwrap()));
        let shutdown = Arc::clone(&writer);
        let connection_id = hub.lock().unwrap().register_connection(writer);
        let (tx, incoming) = mpsc::channel();

        let pump = std::thread::Builder::new()
            .name(format!("it-engine-processes-{connection_id}"))
            .spawn(move || {
                loop {
                    match processes.recv_next::<proto::process::Upstream>() {
                        Ok(proto::process::Upstream {
                            kind: Some(upstream::Kind::CollectiveLease(request)),
                        }) => {
                            let deliveries = hub.lock().unwrap().handle(connection_id, request);
                            deliver_lease_events(deliveries);
                        }
                        Ok(other) => {
                            let _ = tx.send(other);
                        }
                        Err(_) => break,
                    }
                }
                let deliveries = hub.lock().unwrap().disconnect(connection_id);
                deliver_lease_events(deliveries);
            })
            .unwrap();

        Self {
            incoming,
            shutdown,
            pump: Some(pump),
        }
    }

    /// Waits up to `bound` for the next non-lease upstream frame from the engine.
    fn recv(&mut self, bound: Duration) -> std::io::Result<Option<proto::process::Upstream>> {
        match self.incoming.recv_timeout(bound) {
            Ok(frame) => Ok(Some(frame)),
            Err(mpsc::RecvTimeoutError::Timeout) => Ok(None),
            Err(mpsc::RecvTimeoutError::Disconnected) => Err(std::io::Error::new(
                std::io::ErrorKind::UnexpectedEof,
                "engine process interface closed",
            )),
        }
    }
}

impl Drop for ProcessLink {
    fn drop(&mut self) {
        if let Ok(conn) = self.shutdown.lock() {
            conn.shutdown();
        }
        if let Some(pump) = self.pump.take() {
            let _ = pump.join();
        }
    }
}

/// An engine process the test plays the daemon of: its two interfaces, after the handshake and
/// the claim, and the daemon's connection the claim lasts for.
struct Daemon {
    engine: EngineProcess,
    requests: Connection,
    processes: ProcessLink,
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

/// Starts the built `hlse engine` with `launch`, written into `directory` and passed as the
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

    let mut command = Command::new(env!("CARGO_BIN_EXE_hlse"));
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
    let mut engine = EngineProcess::spawn(&mut command);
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

    let processes = ProcessLink::spawn(&storage.socket, processes);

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
    let head = engine::storage::client::StorageClient::connect_head(
        &storage.socket,
        DEPLOYMENT,
        epoch,
        generation,
        claim.0,
        engine::storage::client::StorageContext::default(),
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
            extras: Default::default(),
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
    let name = "hlse_expert_tokens_total";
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
             WHERE name = 'hlse_expert_tokens_total' AND CAST(time AS BIGINT) < {until}"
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

mod hardware;

/// The launch of the main process of host `host` in an epoch whose one worker group, of tensor
/// degree 2, has rank 0 on host `a` and rank 1 on host `b`: the Qwen3-MoE fixture on the meta
/// device, one scheduler, as engine 1 (the scheduler node, which holds rank 0) or 2 (its peer,
/// which holds rank 1). Both hosts are this one, each process with sockets of its own in
/// `directory` and a Storage Server of its own.
///
/// The group shards the fixture's routed experts by expert parallelism, each rank holding two of
/// the four whole experts at their full width. A tensor split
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
            extras: Default::default(),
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

#[test]
fn process_link_arbitrates_v47_collective_leases_and_forwards_reports() {
    use proto::process::{
        CollectiveLeaseAcquireStep, CollectiveLeaseRegister, CollectiveLeaseReleaseStep,
        CollectiveLeaseYielded, GpuRef,
    };

    let hub = Arc::new(Mutex::new(CollectiveHub::default()));
    let (daemon_a, mut engine_a) = Connection::pair().unwrap();
    let (daemon_b, mut engine_b) = Connection::pair().unwrap();
    let mut link_a = ProcessLink::spawn_on_hub(Arc::clone(&hub), daemon_a);
    let _link_b = ProcessLink::spawn_on_hub(hub, daemon_b);

    let send_lease = |conn: &mut Connection, kind: collective_lease_request::Kind| {
        conn.deliver(&proto::process::Upstream {
            kind: Some(upstream::Kind::CollectiveLease(CollectiveLeaseRequest {
                kind: Some(kind),
            })),
        })
        .unwrap();
    };
    let recv_lease = |conn: &mut Connection| -> collective_lease_event::Kind {
        let frame: proto::process::Downstream = conn
            .recv(LONG)
            .unwrap()
            .expect("expected CollectiveLease event in time");
        match frame.kind {
            Some(downstream::Kind::CollectiveLease(CollectiveLeaseEvent { kind: Some(kind) })) => {
                kind
            }
            other => panic!("unexpected downstream frame: {other:?}"),
        }
    };

    // Engine A registers GPUs 0 and 1 alone and receives exclusive ownership.
    send_lease(
        &mut engine_a,
        collective_lease_request::Kind::Register(CollectiveLeaseRegister {
            holder: 7,
            gpus: vec![
                GpuRef {
                    host: "localhost".to_owned(),
                    device: 0,
                },
                GpuRef {
                    host: "localhost".to_owned(),
                    device: 1,
                },
            ],
        }),
    );
    assert_eq!(
        recv_lease(&mut engine_a),
        collective_lease_event::Kind::Registered(CollectiveLeaseRegistered {
            holder: 7,
            exclusive: true,
        })
    );

    // Non-lease upstream frames are forwarded untouched to `ProcessLink::recv`.
    engine_a
        .deliver(&proto::process::Upstream {
            kind: Some(upstream::Kind::Report(proto::process::Report {
                kind: Some(report::Kind::Serving(proto::process::Serving {
                    launch_generation: 1,
                    generation: 1,
                    module_keys: Vec::new(),
                })),
            })),
        })
        .unwrap();
    let serving = link_a.recv(LONG).unwrap().unwrap();
    assert!(matches!(
        serving.kind,
        Some(upstream::Kind::Report(proto::process::Report {
            kind: Some(report::Kind::Serving(proto::process::Serving {
                generation: 1,
                ..
            })),
        }))
    ));

    // Engine B registers an overlapping GPU (empty host normalizes to "localhost"): A's exclusive
    // lease is revoked and B starts serialized.
    send_lease(
        &mut engine_b,
        collective_lease_request::Kind::Register(CollectiveLeaseRegister {
            holder: 3,
            gpus: vec![
                GpuRef {
                    host: String::new(),
                    device: 1,
                },
                GpuRef {
                    host: "localhost".to_owned(),
                    device: 2,
                },
            ],
        }),
    );
    assert_eq!(
        recv_lease(&mut engine_a),
        collective_lease_event::Kind::RevokeExclusive(CollectiveLeaseRevokeExclusive { holder: 7 })
    );
    assert_eq!(
        recv_lease(&mut engine_b),
        collective_lease_event::Kind::Registered(CollectiveLeaseRegistered {
            holder: 3,
            exclusive: false,
        })
    );

    // B's AcquireStep waits until A yields its exclusive lease.
    send_lease(
        &mut engine_b,
        collective_lease_request::Kind::AcquireStep(CollectiveLeaseAcquireStep {
            holder: 3,
            seq: 1,
        }),
    );
    send_lease(
        &mut engine_a,
        collective_lease_request::Kind::Yielded(CollectiveLeaseYielded { holder: 7 }),
    );
    assert_eq!(
        recv_lease(&mut engine_b),
        collective_lease_event::Kind::StepGranted(CollectiveLeaseStepGranted { holder: 3, seq: 1 })
    );

    // After B releases its step and disconnects, A is promoted back to Exclusive.
    send_lease(
        &mut engine_b,
        collective_lease_request::Kind::ReleaseStep(CollectiveLeaseReleaseStep {
            holder: 3,
            seq: 1,
        }),
    );
    drop(engine_b);
    assert_eq!(
        recv_lease(&mut engine_a),
        collective_lease_event::Kind::GrantExclusive(CollectiveLeaseGrantExclusive { holder: 7 })
    );
}

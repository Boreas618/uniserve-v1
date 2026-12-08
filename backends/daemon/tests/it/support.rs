//! An engine's side of the process interface, which the tests drive a daemon with; a node's
//! runtime directory; and the stand-in engines a daemon starts, which are the test crate's
//! `stand-in-engine` binary, the image the tests' nodes run their engines from.

use std::collections::VecDeque;
use std::os::fd::{AsRawFd as _, OwnedFd};
use std::path::PathBuf;

use daemon::DaemonOptions;
use proto::process::{
    Downstream, Engine as EnginePeer, Exit, Hello, Reply, Request, Reserve, Reserved, Spawn, Stop,
    Upstream, Welcome, downstream, event, hello, reply, request, upstream,
};
use service::Connection;

/// The models the stand-in engine (`tests/bin/stand_in_engine.rs`) stands for an engine of, by
/// the model a launch names.
pub(crate) mod model {
    /// Exits with status 1, stating [`FAILURE`] as its exit reason.
    pub(crate) const FAILS: &str = "fails";
    /// The error the [`FAILS`] model ends with.
    pub(crate) const FAILURE: &str =
        "reading the launch at descriptor 3: unknown field `boundary_interval`";
    /// Exits with status 0.
    pub(crate) const SUCCEEDS: &str = "succeeds";
    /// Runs until its lifeline ends or it is killed.
    pub(crate) const FOLLOWS_LIFELINE: &str = "follows-lifeline";
    /// Serves one peer on the store socket its launch's world states it inherited.
    pub(crate) const SERVES_STORE: &str = "serves-store";
    /// Resident `EngineHost` stand-in speaking `--host-control` (`FromHost`/`ToHost`).
    pub(crate) const HOST: &str = "host";
    /// Resident `EngineHost` stand-in that also serves a peer on its inherited store socket
    /// (received via `SCM_RIGHTS` for multiplexed slots).
    pub(crate) const HOST_SERVES_STORE: &str = "host-serves-store";
    /// Resident `EngineHost` stand-in that refuses the next `SpawnEpoch` with `"host is exiting"`
    /// and exits 0, exercising the last-slot exit race fallback.
    pub(crate) const HOST_EXITING_RACE: &str = "host-exiting-race";
    /// Resident `EngineHost` stand-in slot that immediately emits `EpochExited { sticky_fault:
    /// true }` and exits 1 to exercise shared-host crash fan-out and relaunch.
    pub(crate) const HOST_STICKY_FAULT: &str = "host-sticky-fault";
}

/// The deployment the cases' daemons serve.
pub(crate) const DEPLOYMENT: &str = "deployment";

/// The options of the single node `host`, whose process socket is `socket` and whose runtime
/// directory is `runtime`, which holds its GPU registration file.
pub(crate) fn single_node(
    host: &str,
    socket: PathBuf,
    runtime: service::RuntimeDirectory,
) -> DaemonOptions {
    DaemonOptions {
        deployment: DEPLOYMENT.to_owned(),
        gpus: runtime.path().join("gpus"),
        runtime,
        nnodes: 1,
        node_rank: 0,
        host: host.to_owned(),
        address: None,
        dist_init_addr: None,
        socket,
        join_timeout: daemon::JOIN_TIMEOUT,
        join_wait: daemon::JOIN_WAIT,
        node_lease: daemon::DEFAULT_NODE_LEASE,
        storage: storage::Settings::default(),
        // Every engine the node starts is the stand-in engine, which the test crate built.
        image: env!("CARGO_BIN_EXE_stand-in-engine").into(),
    }
}

/// An engine connected to a leader's process socket.
pub(crate) struct Engine {
    connection: Connection,
    next: u64,
    /// Exits that arrived while a reply was awaited.
    exits: VecDeque<Exit>,
}

impl Engine {
    /// Connects to the leader at `address` as an engine of this build.
    pub(crate) fn connect(address: &str) -> Self {
        let (engine, welcome) = Self::hello(address, proto::ENGINE_INTERFACE);
        assert_eq!(welcome.refusal, None, "the leader refused this engine");
        engine
    }

    /// Connects to the leader at `address`, saying hello as an engine whose
    /// build speaks the window `versions`, and returns the leader's welcome.
    pub(crate) fn hello(address: &str, versions: service::Versions) -> (Self, Welcome) {
        let mut engine = Self::dial(address, versions);
        let welcome = engine.welcome();
        (engine, welcome)
    }

    /// Connects to the leader at `address` as an engine of this build that
    /// sends its first request, `kind`, right behind its hello rather than
    /// after the welcome, and returns the request's response.
    pub(crate) fn connect_asking(address: &str, kind: request::Kind) -> (Self, Reply) {
        let mut engine = Self::dial(address, proto::ENGINE_INTERFACE);
        let id = engine.send(kind);
        assert_eq!(
            engine.welcome().refusal,
            None,
            "the leader refused this engine"
        );
        let reply = engine.reply(id);
        (engine, reply)
    }

    /// Connects to the leader at `address`, which is bound once its daemon's start returned, and
    /// says hello as an engine whose build speaks the window `versions`.
    fn dial(address: &str, versions: service::Versions) -> Self {
        let mut connection = Connection::connect(&address.parse().unwrap())
            .unwrap_or_else(|error| panic!("the leader is not reachable at {address}: {error}"));
        connection
            .deliver(&Hello {
                oldest: versions.oldest(),
                newest: versions.newest(),
                build: proto::BUILD.to_owned(),
                peer: Some(hello::Peer::Engine(EnginePeer {
                    deployment: "deployment".into(),
                    // The harness client asks and claims; it is not a main process, so it names no
                    // engine number, no interface and no link of one, and no command is addressed to
                    // it.
                    engine: 0,
                    interface: 0,
                })),
            })
            .unwrap();
        Self {
            connection,
            next: 1,
            exits: VecDeque::new(),
        }
    }

    /// The leader's response to the hello.
    fn welcome(&mut self) -> Welcome {
        self.connection
            .recv_next::<Welcome>()
            .expect("the leader responds to a hello")
    }

    /// Sends one request and returns its response.
    pub(crate) fn request(&mut self, kind: request::Kind) -> Reply {
        let id = self.send(kind);
        self.reply(id)
    }

    /// Sends one request and returns its id, without waiting for its response
    /// ([`Engine::reply`]).
    pub(crate) fn send(&mut self, kind: request::Kind) -> u64 {
        let id = self.next;
        self.next += 1;
        self.connection
            .deliver(&Upstream {
                kind: Some(upstream::Kind::Request(Request {
                    id,
                    kind: Some(kind),
                })),
            })
            .unwrap();
        id
    }

    /// The response to request `id`, keeping the exits that arrive before it.
    pub(crate) fn reply(&mut self, id: u64) -> Reply {
        loop {
            match self.receive() {
                downstream::Kind::Reply(reply) => {
                    assert_eq!(reply.id, id, "the daemon responded another request");
                    return reply;
                }
                downstream::Kind::Event(event) => {
                    if let Some(event::Kind::Exit(exit)) = event.kind {
                        self.exits.push_back(exit);
                    }
                }
            }
        }
    }

    /// Starts `spawn` and returns its process id.
    pub(crate) fn spawn(&mut self, spawn: Spawn) -> u32 {
        match self.request(request::Kind::Spawn(spawn)) {
            Reply {
                kind: Some(reply::Kind::Spawned(spawned)),
                ..
            } => spawned.pid,
            other => panic!("the spawn failed: {other:?}"),
        }
    }

    /// Starts `spawn`, a process that runs until it is ended, and returns it.
    pub(crate) fn start(&mut self, spawn: Spawn) -> Process {
        Process::of(self.spawn(spawn))
    }

    /// Reserves a socket on `host` for `group`.
    pub(crate) fn reserve(&mut self, host: &str, group: &str, routable: bool) -> Reserved {
        let reserve = Reserve {
            host: host.into(),
            group: group.into(),
            routable,
            // Reserved for the owner the asking connection is served for.
            engine: None,
        };
        match self.request(request::Kind::Reserve(reserve)) {
            Reply {
                kind: Some(reply::Kind::Reserved(reserved)),
                ..
            } => reserved,
            other => panic!("the reservation failed: {other:?}"),
        }
    }

    /// Stops `group` on every node.
    pub(crate) fn stop(&mut self, group: &str) {
        let reply = self.request(request::Kind::Stop(Stop {
            group: group.into(),
            generation: None,
        }));
        assert_eq!(reply.error, "", "the stop failed");
        assert!(matches!(reply.kind, Some(reply::Kind::Stopped(_))));
    }

    /// How many exits arrived that nothing read yet.
    pub(crate) fn reported_exits(&self) -> usize {
        self.exits.len()
    }

    /// Waits for the next exit the daemon reports.
    pub(crate) fn exit(&mut self) -> Exit {
        if let Some(exit) = self.exits.pop_front() {
            return exit;
        }
        loop {
            if let downstream::Kind::Event(event) = self.receive()
                && let Some(event::Kind::Exit(exit)) = event.kind
            {
                return exit;
            }
        }
    }

    fn receive(&mut self) -> downstream::Kind {
        let message: Downstream = self
            .connection
            .recv_next()
            .expect("the daemon closed the connection");
        message.kind.expect("the daemon sent an empty message")
    }
}

/// The launch of a stand-in engine of model `model` as `rank` of `group`'s launch `generation`
/// on `host`: an engine's launch, which names the model the stand-in stands for.
pub(crate) fn launch(host: &str, group: &str, rank: u32, generation: u64, model: &str) -> Spawn {
    let mut args = engine_args(model);
    args.engine = generation;
    Spawn {
        host: host.into(),
        group: group.into(),
        rank,
        generation,
        inherit: Vec::new(),
        launch: serde_json::to_vec(&args).unwrap(),
    }
}

/// The launch of a stand-in engine that runs until it is killed or its daemon ends.
pub(crate) fn sleeper(host: &str, group: &str, rank: u32, generation: u64) -> Spawn {
    launch(host, group, rank, generation, model::FOLLOWS_LIFELINE)
}

/// The arguments of a stand-in engine of model `model`: a default deployment's engine
/// configuration naming `model`.
pub(crate) fn engine_args(model: &str) -> proto::config::EngineArgs {
    let mut config = daemon::config::engine_config(&daemon::config::Config::default())
        .expect("the default configuration resolves");
    model.clone_into(&mut config.model.model);
    proto::config::EngineArgs::new(config)
}

/// A process a daemon started, observed through its pidfd, which names it whatever process
/// later takes its id and turns readable once it exited.
pub(crate) struct Process {
    pidfd: OwnedFd,
}

impl Process {
    /// The process `pid`, which runs.
    pub(crate) fn of(pid: u32) -> Self {
        let pidfd = service::pidfd_open(pid)
            .unwrap_or_else(|error| panic!("process {pid} is gone: {error}"));
        Self { pidfd }
    }

    /// Whether the process runs: its pidfd is not readable.
    pub(crate) fn runs(&self) -> bool {
        !self.poll(0)
    }

    /// Waits until the process exited.
    pub(crate) fn wait(&self) {
        self.poll(-1);
    }

    /// Whether the pidfd turned readable within `milliseconds` (forever for -1).
    fn poll(&self, milliseconds: libc::c_int) -> bool {
        let mut polled = libc::pollfd {
            fd: self.pidfd.as_raw_fd(),
            events: libc::POLLIN,
            revents: 0,
        };
        loop {
            // SAFETY: one valid pollfd for the call.
            let ready = unsafe { libc::poll(&mut polled, 1, milliseconds) };
            if ready >= 0 {
                return ready > 0;
            }
            assert_eq!(
                std::io::Error::last_os_error().kind(),
                std::io::ErrorKind::Interrupted
            );
        }
    }
}

/// The runtime directory within `node`, a node's own directory, which it creates.
pub(crate) fn runtime(node: &std::path::Path) -> service::RuntimeDirectory {
    std::fs::create_dir_all(node).unwrap();
    service::RuntimeDirectory::within(node).unwrap()
}

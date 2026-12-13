use proto::process::{
    Downstream, Engine, NodesQuery, Request, Reserve, Stop, Upstream, downstream, reply, request,
    upstream,
};

use super::*;

/// Starts a daemon as [`Daemon::start`] does, under this test process's supervisor shell, which
/// starts every process the daemon supervises.
fn start(options: DaemonOptions, join: Option<Listener>) -> anyhow::Result<Daemon> {
    super::supervisor::tests::shell();
    Daemon::start(options, join)
}

/// Sends request `id` of `kind` on `connection` and returns its reply.
fn ask(connection: &mut Connection, id: u64, kind: request::Kind) -> proto::process::Reply {
    connection
        .deliver(&Upstream {
            kind: Some(upstream::Kind::Request(Request {
                id,
                kind: Some(kind),
            })),
        })
        .unwrap();
    loop {
        let message: Downstream = connection.recv_next().unwrap();
        if let Some(downstream::Kind::Reply(reply)) = message.kind {
            assert_eq!(reply.id, id);
            return reply;
        }
    }
}

/// A process the service starts for its connection, as the daemon's engine control starts a
/// deployment's first launch and the relaunch of a lost engine, reaches the updater with the
/// epoch its launch states; once it ended, the service's process table drops its row, and
/// the updater still names it among its epoch's engines, ended: what a recovery's retention
/// of the epoch reads.
#[test]
fn an_ended_engine_control_start_stays_its_launchs_epochs_ended_engine() {
    let directory = tempfile::tempdir().unwrap();
    let socket = directory.path().join("process.sock");
    let daemon = start(
        DaemonOptions {
            deployment: "model".to_owned(),
            runtime: ::service::RuntimeDirectory::within(directory.path()).unwrap(),
            gpus: directory.path().join(gpus::NODE),
            devices: crate::supervision::gpus::Devices::All,
            nnodes: 1,
            node_rank: 0,
            host: "localhost".to_owned(),
            address: None,
            dist_init_addr: None,
            socket,
            join_timeout: JOIN_TIMEOUT,
            join_wait: JOIN_WAIT,
            node_lease: lease::DEFAULT_NODE_LEASE,
            storage: storage::Settings::default(),
            // A process that ends at once, as an engine whose start failed.
            image: PathBuf::from("/bin/false"),
        },
        None,
    )
    .unwrap();
    let (link, _awake, table) = daemon.take_leader_handles().expect("the leader's handles");
    let epochs = Arc::new(crate::epoch::Epochs::new(table));
    let mut processes = processes::Processes::new(
        Arc::clone(&epochs),
        "model".to_owned(),
        link,
        crate::test_support::recorder(),
    );
    let address = daemon.address().unwrap().to_owned();
    let mut client = Connection::connect(&address.parse().unwrap()).unwrap();
    client
        .deliver(&Hello {
            oldest: proto::ENGINE_INTERFACE.oldest(),
            newest: proto::ENGINE_INTERFACE.newest(),
            build: proto::BUILD.to_owned(),
            peer: Some(hello::Peer::Engine(Engine {
                deployment: "model".to_owned(),
                engine: 0,
                interface: 0,
            })),
        })
        .unwrap();
    let welcome: Welcome = client.recv_next().unwrap();
    assert_eq!(welcome.refusal, None);

    let mut launch = proto::config::EngineArgs::new(
        crate::config::engine_config(&crate::test_support::default_config()).unwrap(),
    );
    launch.engine = 5;
    launch.epoch = 3;
    let spawned = ask(
        &mut client,
        1,
        request::Kind::Spawn(proto::process::Spawn {
            host: "localhost".to_owned(),
            group: "engine".to_owned(),
            rank: 0,
            generation: 5,
            inherit: Vec::new(),
            launch: serde_json::to_vec(&launch).unwrap(),
        }),
    );
    assert!(
        matches!(spawned.kind, Some(reply::Kind::Spawned(_))),
        "{spawned:?}"
    );

    // The updater takes the start and the exit the service saw.
    let deadline = std::time::Instant::now() + Duration::from_secs(10);
    let mut exited = false;
    while !exited {
        assert!(std::time::Instant::now() < deadline, "the exit arrives");
        exited = processes
            .events()
            .iter()
            .any(|event| matches!(event, processes::Event::Exit(_)));
        std::thread::sleep(Duration::from_millis(10));
    }
    // The service lists live processes alone: at its next rounds (here, the replies to
    // queries on the connection) the ended one's row goes.
    let mut id = 2;
    while epochs.processes().iter().any(|row| row.generation == 5) {
        assert!(id < 1000, "the row goes");
        let _ = ask(&mut client, id, request::Kind::Nodes(NodesQuery {}));
        id += 1;
        std::thread::sleep(Duration::from_millis(10));
    }

    let closed = processes.closed_engines(&[3].into());
    assert_eq!(
        (closed.engines, closed.ended, closed.epochs),
        (vec![("engine".to_owned(), 5)], vec![5], vec![3])
    );
}

/// The options of node `host` of a deployment of `nnodes` in `directory`, of rank
/// `node_rank`, reached at `address` and joining at `join`, each host with its runtime
/// directory; its processes run `/bin/true`.
fn node_options(
    directory: &std::path::Path,
    (nnodes, node_rank, host): (u32, u32, &str),
    address: Option<IpAddr>,
    join: Option<::service::Endpoint>,
) -> DaemonOptions {
    let runtime = directory.join(host);
    std::fs::create_dir_all(&runtime).unwrap();
    DaemonOptions {
        deployment: "model".to_owned(),
        runtime: ::service::RuntimeDirectory::within(&runtime).unwrap(),
        gpus: directory.join(format!("{host}.gpus")),
        devices: crate::supervision::gpus::Devices::All,
        nnodes,
        node_rank,
        host: host.to_owned(),
        address,
        dist_init_addr: join,
        socket: directory.join(format!("{host}.sock")),
        join_timeout: JOIN_TIMEOUT,
        join_wait: JOIN_WAIT,
        node_lease: lease::DEFAULT_NODE_LEASE,
        storage: storage::Settings::default(),
        image: PathBuf::from("/bin/true"),
    }
}

/// A client of the process socket at `address`, greeted, with the deployment's nodes its
/// welcome states as (rank, host, address).
fn greeted(address: &str) -> (Connection, Vec<(u32, String, String)>) {
    let mut client = Connection::connect(&address.parse().unwrap()).unwrap();
    client
        .deliver(&Hello {
            oldest: proto::ENGINE_INTERFACE.oldest(),
            newest: proto::ENGINE_INTERFACE.newest(),
            build: proto::BUILD.to_owned(),
            peer: Some(hello::Peer::Engine(Engine {
                deployment: "model".to_owned(),
                engine: 0,
                interface: 0,
            })),
        })
        .unwrap();
    let welcome: Welcome = client.recv_next().unwrap();
    assert_eq!(welcome.refusal, None);
    let nodes = described(&welcome.nodes);
    (client, nodes)
}

/// `nodes` as (rank, host, address).
fn described(nodes: &[proto::process::Node]) -> Vec<(u32, String, String)> {
    nodes
        .iter()
        .map(|node| (node.node_rank, node.host.clone(), node.address.clone()))
        .collect()
}

/// A leader started as the one node of its deployment (a Unix process socket, no join
/// listener, named by its machine) begins to lead several across its daemon's exec, as an
/// update that lists several `hosts` makes it: the next image's service, given the sockets the
/// other nodes reach it at, goes on serving the connection the first image accepted, names
/// its node by its entry and address, serves its process socket on that address, admits a
/// node that joins, and places a process there, a spawn asked before the node joined waiting
/// for its join.
#[test]
fn a_leader_of_one_node_leads_several_after_its_exec() {
    let directory = tempfile::tempdir().unwrap();
    let mut alone = start(
        node_options(directory.path(), (1, 0, "machine"), None, None),
        None,
    )
    .unwrap();
    let unix = alone.address().unwrap().to_owned();
    let (mut served, nodes) = greeted(&unix);
    assert_eq!(nodes, [(0, "machine".to_owned(), String::new())]);

    let (snapshot, fds) = alone.checkpoint().unwrap();
    drop(alone);
    let (network, join) = Network::bind(
        std::net::Ipv4Addr::LOCALHOST.into(),
        &"127.0.0.1:0".parse().unwrap(),
    )
    .unwrap();
    let processes = network.processes.endpoint().to_string();
    let mut leader = Daemon::restore(
        "leader".to_owned(),
        Some(processes.clone()),
        AdoptedService {
            snapshot,
            fds,
            storage: None,
            previous: None,
            window: VersionWindow::new(),
            inheritance: ::service::Inheritance::owned(),
        },
        lease::DEFAULT_NODE_LEASE,
        Some(network),
    )
    .unwrap();
    assert_eq!(leader.address(), Some(processes.as_str()));
    assert!(processes.starts_with("127.0.0.1:"), "{processes}");

    // The connection the first image accepted is served on, and learns the node's new name
    // and the address the other nodes reach it at.
    let known = ask(&mut served, 1, request::Kind::Nodes(NodesQuery {}));
    let Some(reply::Kind::Nodes(known)) = known.kind else {
        panic!("{known:?}");
    };
    let leader_node = (0, "leader".to_owned(), "127.0.0.1".to_owned());
    assert_eq!(described(&known.nodes), std::slice::from_ref(&leader_node));

    // An engine that connects from now on reaches the process socket on the node's address,
    // and asks for a process on a node that has not joined yet, which waits for it.
    let (mut engine, nodes) = greeted(&processes);
    assert_eq!(nodes, std::slice::from_ref(&leader_node));
    let mut spawn = proto::process::Spawn {
        host: "member".to_owned(),
        group: "group".to_owned(),
        rank: 1,
        generation: 2,
        ..proto::process::Spawn::default()
    };
    let mut launch = proto::config::EngineArgs::new(
        crate::config::engine_config(&crate::test_support::default_config()).unwrap(),
    );
    launch.engine = 2;
    launch.devices.clear();
    spawn.launch = serde_json::to_vec(&launch).unwrap();
    engine
        .deliver(&Upstream {
            kind: Some(upstream::Kind::Request(Request {
                id: 7,
                kind: Some(request::Kind::Spawn(spawn)),
            })),
        })
        .unwrap();

    // The node joins at the join listener, and the spawn that awaited it starts its process
    // there, whose exit comes back through the leader.
    let member = start(
        node_options(
            directory.path(),
            (2, 1, "member"),
            Some(std::net::Ipv4Addr::new(127, 0, 0, 2).into()),
            Some(join),
        ),
        None,
    )
    .unwrap();
    let mut spawned = None;
    let mut exit = None;
    while spawned.is_none() || exit.is_none() {
        let message: Downstream = engine.recv_next().unwrap();
        match message.kind {
            Some(downstream::Kind::Reply(reply)) => {
                assert_eq!((reply.id, reply.error.as_str()), (7, ""), "{reply:?}");
                spawned = Some(reply);
            }
            Some(downstream::Kind::Event(proto::process::Event {
                kind: Some(proto::process::event::Kind::Exit(ended)),
            })) => exit = Some(ended),
            _ => {}
        }
    }
    assert!(
        matches!(spawned.unwrap().kind, Some(reply::Kind::Spawned(_))),
        "the member started the process"
    );
    let exit = exit.unwrap();
    assert_eq!((exit.host.as_str(), exit.generation), ("member", 2));

    let known = ask(&mut served, 2, request::Kind::Nodes(NodesQuery {}));
    let Some(reply::Kind::Nodes(known)) = known.kind else {
        panic!("{known:?}");
    };
    assert_eq!(
        described(&known.nodes),
        [
            leader_node,
            (1, "member".to_owned(), "127.0.0.2".to_owned())
        ]
    );
    drop(member);
    leader.stop().unwrap();
}

/// A leader's service passed on goes on with what it served: the next image responds to a
/// request on a connection the first service accepted, holds the socket the first one
/// reserved, and ends it with the group's stop.
#[test]
fn a_resumed_service_serves_the_connections_and_reservations_of_its_handoff() {
    for network in [false, true] {
        resumed_service(network, Resumption::NextImage);
    }
}

/// An exec that fails after the service handed its state over gives it back: the service
/// goes on in this image with every connection and reservation it served.
#[test]
fn a_service_taken_back_after_a_failed_exec_serves_its_connections_and_reservations() {
    for network in [false, true] {
        resumed_service(network, Resumption::TakenBack);
    }
}

/// The variable that marks the process [`a_service_whose_handoff_fails_goes_on_serving`]
/// runs its case in.
const OWN_PROCESS: &str = "HLSE_TEST_HANDOFF_WITHOUT_DESCRIPTORS";

/// A service whose handoff fails before it passed anything on (here: no descriptor of its
/// processes can be made) goes on serving in this image: the handoff fails, and the service
/// answers its connection, holds its reservation and ends it with the group's stop. The case
/// lowers the process's descriptor limit, so it runs in a process of its own.
#[test]
fn a_service_whose_handoff_fails_goes_on_serving() {
    if std::env::var_os(OWN_PROCESS).is_some() {
        resumed_service(false, Resumption::Refused);
        return;
    }
    let status = std::process::Command::new(std::env::current_exe().unwrap())
        .args([
            "--exact",
            "supervision::tests::a_service_whose_handoff_fails_goes_on_serving",
            "--test-threads=1",
        ])
        .env(OWN_PROCESS, "1")
        .status()
        .unwrap();
    assert!(
        status.success(),
        "the case failed in its own process: {status}"
    );
}

/// Which image goes on with a service handed over for an exec.
enum Resumption {
    /// The next image, which the exec replaced this one with.
    NextImage,
    /// This image, whose exec did not happen.
    TakenBack,
    /// This image, whose service never passed on: its handoff failed for want of
    /// descriptors.
    Refused,
}

/// Runs `during` with every descriptor slot below a lowered positive soft limit occupied, so no
/// new descriptor can be allocated meanwhile (guaranteeing `EMFILE` regardless of sparse inherited
/// descriptors) while keeping `RLIMIT_NOFILE` above the service thread's `poll(2)` `nfds` so
/// `poll(2)` does not fail with `EINVAL`. Restores the limit and closes the filler descriptors
/// afterwards, even on unwind.
fn without_descriptors<T>(during: impl FnOnce() -> T) -> T {
    use std::os::fd::AsRawFd as _;

    struct Restore {
        soft: Option<u64>,
        hard: Option<u64>,
        fillers: Vec<std::os::fd::OwnedFd>,
    }
    impl Drop for Restore {
        fn drop(&mut self) {
            let _ = ::service::set_nofile_limit(self.soft, self.hard);
            self.fillers.clear();
        }
    }

    // Linux's `poll(2)` fails with `EINVAL` whenever `nfds > RLIMIT_NOFILE.rlim_cur`, so setting
    // the soft limit to 0 breaks the running service thread's `poll` instead of exercising
    // `EMFILE` during `checkpoint()`. Keep a small positive limit well above `nfds` and fill every
    // remaining free slot below it until the kernel itself returns `EMFILE`.
    const LOWERED_NOFILE: u64 = 64;
    let (seed, _peer) = ::service::pipe_cloexec().unwrap();
    let (soft, hard) = ::service::get_nofile_limit();
    let target = (u64::try_from(seed.as_raw_fd()).unwrap() + 16).max(LOWERED_NOFILE);
    let lowered = soft.map_or(target, |cur| cur.min(target));
    let mut guard = Restore {
        soft,
        hard,
        fillers: Vec::new(),
    };
    ::service::set_nofile_limit(Some(lowered), hard).unwrap();
    loop {
        match ::service::dup_fd_cloexec(seed.as_raw_fd()) {
            Ok(fd) => guard.fillers.push(fd),
            Err(err) if err.raw_os_error() == Some(libc::EMFILE) => break,
            Err(err) => panic!("filling descriptor slots to EMFILE: {err}"),
        }
    }
    let result = during();
    drop(guard);
    result
}

fn resumed_service(network: bool, resumption: Resumption) {
    let directory = tempfile::tempdir().unwrap();
    let socket = directory.path().join("process.sock");
    let join = network.then(|| Daemon::bind_join(&"127.0.0.1:0".parse().unwrap()).unwrap());
    let mut daemon = start(
        DaemonOptions {
            deployment: "model".to_owned(),
            runtime: ::service::RuntimeDirectory::within(directory.path()).unwrap(),
            gpus: directory.path().join(gpus::NODE),
            devices: crate::supervision::gpus::Devices::All,
            nnodes: 1,
            node_rank: 0,
            host: "localhost".to_owned(),
            address: network.then(|| std::net::Ipv4Addr::LOCALHOST.into()),
            dist_init_addr: join.as_ref().map(|(_, endpoint)| endpoint.clone()),
            socket: socket.clone(),
            join_timeout: JOIN_TIMEOUT,
            join_wait: JOIN_WAIT,
            node_lease: lease::DEFAULT_NODE_LEASE,
            storage: storage::Settings::default(),
            image: PathBuf::from(RUNNING_IMAGE),
        },
        join.map(|(listener, _)| listener),
    )
    .unwrap();
    let address = daemon.address().unwrap().to_owned();
    let mut client = Connection::connect(&address.parse().unwrap()).unwrap();
    client
        .deliver(&Hello {
            oldest: proto::ENGINE_INTERFACE.oldest(),
            newest: proto::ENGINE_INTERFACE.newest(),
            build: proto::BUILD.to_owned(),
            // A client of the socket: no engine number, no interface.
            peer: Some(hello::Peer::Engine(Engine {
                deployment: "model".to_owned(),
                engine: 0,
                interface: 0,
            })),
        })
        .unwrap();
    let welcome: Welcome = client.recv_next().unwrap();
    assert_eq!(welcome.refusal, None);
    assert_eq!(welcome.version, proto::ENGINE_INTERFACE.newest());
    let reserved = ask(
        &mut client,
        1,
        request::Kind::Reserve(Reserve {
            host: "localhost".to_owned(),
            group: "model".to_owned(),
            engine: None,
            routable: false,
        }),
    );
    let Some(reply::Kind::Reserved(reserved)) = reserved.kind else {
        panic!("the reservation got no socket: {reserved:?}");
    };

    if let Resumption::Refused = resumption {
        let refused = without_descriptors(|| daemon.checkpoint());
        let Err(error) = refused else {
            panic!("the checkpoint made its descriptors");
        };
        assert!(
            format!("{error:#}").contains("did not checkpoint and goes on serving"),
            "expected a refused checkpoint that keeps serving, got: {error:#}"
        );
    }
    let mut next = match resumption {
        Resumption::Refused => daemon,
        Resumption::NextImage => {
            let (snapshot, fds) = daemon.checkpoint().unwrap();
            // The daemon that passed on ends nothing and leaves its socket.
            drop(daemon);
            assert_eq!(socket.exists(), !network);
            Daemon::restore(
                "localhost".to_owned(),
                Some(address),
                AdoptedService {
                    snapshot,
                    fds,
                    storage: None,
                    previous: None,
                    window: VersionWindow::new(),
                    inheritance: ::service::Inheritance::owned(),
                },
                lease::DEFAULT_NODE_LEASE,
                None,
            )
            .unwrap()
        }
        Resumption::TakenBack => {
            let (snapshot, fds) = daemon.checkpoint().unwrap();
            daemon
                .take_back("localhost".to_owned(), snapshot, fds, None)
                .unwrap();
            daemon
        }
    };

    let nodes = ask(&mut client, 2, request::Kind::Nodes(NodesQuery {}));
    assert!(
        matches!(nodes.kind, Some(reply::Kind::Nodes(_))),
        "{nodes:?}"
    );
    std::net::TcpStream::connect(&reserved.address)
        .expect("the next image holds the reserved socket");
    let stopped = ask(
        &mut client,
        3,
        request::Kind::Stop(Stop {
            group: "model".to_owned(),
            generation: None,
        }),
    );
    assert!(stopped.error.is_empty(), "{}", stopped.error);
    // The group's stop closed the reservation the next image adopted: a launch that inherits
    // it is refused before anything starts.
    let refused = ask(
        &mut client,
        4,
        request::Kind::Spawn(proto::process::Spawn {
            host: "localhost".to_owned(),
            group: "model".to_owned(),
            inherit: vec![reserved.reservation],
            ..proto::process::Spawn::default()
        }),
    );
    assert!(refused.error.contains("no reservation"), "{refused:?}");
    next.stop().unwrap();
}

/// Creates a tiny executable script in `dir` that ignores engine args and sleeps until killed,
/// so supervision handover tests verify live child survival and reaping without GPUs.
fn sleeper_image(dir: &std::path::Path) -> PathBuf {
    use std::os::unix::fs::PermissionsExt as _;
    let path = dir.join("sleeper-engine.sh");
    std::fs::write(&path, "#!/bin/sh\nexec sleep 60\n").unwrap();
    std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o755)).unwrap();
    path
}

/// Minimal CPU-only `EngineArgs` JSON placing one rank on `host` under `engine`.
fn cpu_launch(host: &str, engine: u64, epoch: u64) -> Vec<u8> {
    let mut config = crate::config::engine_config(&crate::test_support::default_config()).unwrap();
    config.parallel.engine_host = host.to_owned();
    config.parallel.worker_groups = vec![proto::config::WorkerGroupConfig {
        id: proto::config::WorkerGroupId("engine".to_owned()),
        role: proto::config::WorkerGroupRole::Model,
        copies: 1,
        ranks: vec![proto::config::WorkerRank {
            host: host.to_owned(),
            device: proto::config::RankDevice {
                kind: proto::config::DeviceKind::Cpu,
                index: None,
            },
        }],
        blocks: proto::config::WorkerGroupConfig::single_block(proto::config::DEFAULT_BLOCK, 1),
        queue_depth: 1,
        mem_fraction_static: None,
    }];
    let mut args = proto::config::EngineArgs::new(config);
    args.host = host.to_owned();
    args.deployment = "model".to_owned();
    args.engine = engine;
    args.epoch = epoch;
    serde_json::to_vec(&args).unwrap()
}

fn pid_alive(pid: u32) -> bool {
    ::service::signal_process(pid, 0).is_ok()
}

fn connect_client(address: &str, deployment: &str) -> Connection {
    let mut client = Connection::connect(&address.parse().unwrap()).unwrap();
    client
        .deliver(&Hello {
            oldest: proto::ENGINE_INTERFACE.oldest(),
            newest: proto::ENGINE_INTERFACE.newest(),
            build: proto::BUILD.to_owned(),
            peer: Some(hello::Peer::Engine(Engine {
                deployment: deployment.to_owned(),
                engine: 0,
                interface: 0,
            })),
        })
        .unwrap();
    let welcome: Welcome = client.recv_next().unwrap();
    assert_eq!(welcome.refusal, None);
    client
}

/// Planned leader handover (`Leadership.tla::Take`, `Handover.tla::OldStop` -> `OldEnd`):
/// - Target member receives the handover payload without stopping its supervised process.
/// - Target promotes its live `Local` into a leader daemon keeping the exact child PID alive.
/// - Old leader reaps its own local child (`OldStop`) before exiting, without killing the
///   target's child.
/// - The promoted new leader supervises and can later stop the adopted child cleanly.
#[test]
fn a_planned_handover_promotes_the_member_and_keeps_its_supervised_process_running() {
    let dir = tempfile::tempdir().unwrap();
    let image = sleeper_image(dir.path());
    let (join, join_ep) = Daemon::bind_join(&"127.0.0.1:0".parse().unwrap()).unwrap();
    let mk_opts = |rank: u32, host: &str, ip: [u8; 4]| {
        let runtime_dir = dir.path().join(host);
        std::fs::create_dir_all(&runtime_dir).unwrap();
        DaemonOptions {
            deployment: "model".to_owned(),
            runtime: ::service::RuntimeDirectory::within(&runtime_dir).unwrap(),
            gpus: dir.path().join(format!("{host}.gpus")),
            devices: crate::supervision::gpus::Devices::All,
            nnodes: 2,
            node_rank: rank,
            host: host.to_owned(),
            address: Some(ip.into()),
            dist_init_addr: Some(join_ep.clone()),
            socket: dir.path().join(format!("{host}.sock")),
            join_timeout: JOIN_TIMEOUT,
            join_wait: JOIN_WAIT,
            node_lease: lease::DEFAULT_NODE_LEASE,
            storage: storage::Settings::default(),
            image: image.clone(),
        }
    };

    let leader_thread = std::thread::spawn({
        let opts = mk_opts(0, "old", [127, 0, 0, 1]);
        move || start(opts, Some(join)).unwrap()
    });
    let member = start(mk_opts(1, "new", [127, 0, 0, 2]), None).unwrap();
    let mut leader = leader_thread.join().unwrap();

    let mut client = connect_client(leader.address().unwrap(), "model");
    // Spawn one child on `old` (must be reaped by OldStop) and one on `new` (must survive).
    let old_spawn = ask(
        &mut client,
        1,
        request::Kind::Spawn(proto::process::Spawn {
            host: "old".to_owned(),
            group: "engine".to_owned(),
            rank: 0,
            generation: 10,
            inherit: Vec::new(),
            launch: cpu_launch("old", 10, 1),
        }),
    );
    let Some(reply::Kind::Spawned(old_spawned)) = old_spawn.kind else {
        panic!("spawn on old failed: {old_spawn:?}");
    };
    let new_spawn = ask(
        &mut client,
        2,
        request::Kind::Spawn(proto::process::Spawn {
            host: "new".to_owned(),
            group: "engine".to_owned(),
            rank: 0,
            generation: 20,
            inherit: Vec::new(),
            launch: cpu_launch("new", 20, 2),
        }),
    );
    let Some(reply::Kind::Spawned(new_spawned)) = new_spawn.kind else {
        panic!("spawn on new failed: {new_spawn:?}");
    };
    assert!(pid_alive(old_spawned.pid));
    assert!(pid_alive(new_spawned.pid));

    let target = leader.switchover_check("new").unwrap();
    assert_eq!(target.address, "127.0.0.2");

    let member_dir = dir.path().to_owned();
    let member_thread = std::thread::spawn(move || {
        let MemberEnded::Switchover(mut incoming) = member.wait_member().unwrap() else {
            panic!("expected MemberEnded::Switchover");
        };
        assert_eq!(incoming.revision, 5);
        assert_eq!(incoming.state, b"handover-state");
        assert_eq!(
            incoming.local.supervisor.pid_of("engine", 0, 20),
            Some(new_spawned.pid)
        );
        let proc_listener =
            Daemon::bind_process_socket(&member_dir.join("new-leader.sock"), None).unwrap();
        let proc_addr = proc_listener.endpoint().to_string();
        let promoted = Daemon::promote_from_member(
            "new".to_owned(),
            incoming.local,
            proc_listener,
            None,
            lease::DEFAULT_NODE_LEASE,
            "model".to_owned(),
        )
        .unwrap();
        incoming
            .leader
            .deliver(&proto::process::FromMember {
                kind: Some(proto::process::from_member::Kind::HandoverReply(
                    proto::process::HandoverReply {
                        revision: 5,
                        taken: true,
                        error: String::new(),
                        requests: "unix:/tmp/new-req.sock".to_owned(),
                        process: proc_addr,
                        join: String::new(),
                    },
                )),
            })
            .unwrap();
        incoming
            .leader
            .deliver(&proto::process::FromMember {
                kind: Some(proto::process::from_member::Kind::HandoverDone(
                    proto::process::HandoverDone { revision: 5 },
                )),
            })
            .unwrap();
        promoted
    });

    let outcome = leader
        .switchover_send("new", 5, b"handover-state".to_vec())
        .unwrap();
    let SwitchoverDecision::Taken { process, .. } = outcome else {
        panic!("expected Taken, got {outcome:?}");
    };
    leader
        .switchover_finish("new", 5, None, vec!["new".to_owned()])
        .unwrap();
    leader.stop().unwrap();
    let mut promoted = member_thread.join().unwrap();

    // `OldStop`: old host's child was reaped before old leader exited.
    assert!(
        !pid_alive(old_spawned.pid),
        "old leader must reap its own local processes before exiting"
    );
    // Zero restart: new host's child kept running with the exact same PID.
    assert!(
        pid_alive(new_spawned.pid),
        "promoted new leader must keep its adopted process alive"
    );

    // Promoted leader supervises the adopted child and can stop & reap it cleanly.
    let mut new_client = connect_client(&process, "model");
    let stopped = ask(
        &mut new_client,
        1,
        request::Kind::Stop(Stop {
            group: "engine".to_owned(),
            generation: Some(20),
        }),
    );
    assert!(stopped.error.is_empty(), "{stopped:?}");
    assert!(
        !pid_alive(new_spawned.pid),
        "promoted leader stop must reap adopted process"
    );
    promoted.stop().unwrap();
}

/// A refused handover resumes the member with its live process untouched and lets the old
/// leader continue serving without interruption (`Leadership.tla::Refuse` -> `Resume`).
#[test]
fn a_refused_handover_resumes_the_member_and_keeps_the_old_leader_serving() {
    let dir = tempfile::tempdir().unwrap();
    let image = sleeper_image(dir.path());
    let (join, join_ep) = Daemon::bind_join(&"127.0.0.1:0".parse().unwrap()).unwrap();
    let mk_opts = |rank: u32, host: &str, ip: [u8; 4]| {
        let runtime_dir = dir.path().join(host);
        std::fs::create_dir_all(&runtime_dir).unwrap();
        DaemonOptions {
            deployment: "model".to_owned(),
            runtime: ::service::RuntimeDirectory::within(&runtime_dir).unwrap(),
            gpus: dir.path().join(format!("{host}.gpus")),
            devices: crate::supervision::gpus::Devices::All,
            nnodes: 2,
            node_rank: rank,
            host: host.to_owned(),
            address: Some(ip.into()),
            dist_init_addr: Some(join_ep.clone()),
            socket: dir.path().join(format!("{host}.sock")),
            join_timeout: JOIN_TIMEOUT,
            join_wait: JOIN_WAIT,
            node_lease: lease::DEFAULT_NODE_LEASE,
            storage: storage::Settings::default(),
            image: image.clone(),
        }
    };

    let leader_thread = std::thread::spawn({
        let opts = mk_opts(0, "old", [127, 0, 0, 1]);
        move || start(opts, Some(join)).unwrap()
    });
    let member = start(mk_opts(1, "new", [127, 0, 0, 2]), None).unwrap();
    let mut leader = leader_thread.join().unwrap();

    let mut client = connect_client(leader.address().unwrap(), "model");
    let spawned = ask(
        &mut client,
        1,
        request::Kind::Spawn(proto::process::Spawn {
            host: "new".to_owned(),
            group: "engine".to_owned(),
            rank: 0,
            generation: 30,
            inherit: Vec::new(),
            launch: cpu_launch("new", 30, 1),
        }),
    );
    let Some(reply::Kind::Spawned(spawned)) = spawned.kind else {
        panic!("spawn failed: {spawned:?}");
    };

    let member_thread = std::thread::spawn(move || {
        let MemberEnded::Switchover(mut incoming) = member.wait_member().unwrap() else {
            panic!("expected MemberEnded::Switchover");
        };
        incoming
            .leader
            .deliver(&proto::process::FromMember {
                kind: Some(proto::process::from_member::Kind::HandoverReply(
                    proto::process::HandoverReply {
                        revision: incoming.revision,
                        taken: false,
                        error: "api port in use".to_owned(),
                        requests: String::new(),
                        process: String::new(),
                        join: String::new(),
                    },
                )),
            })
            .unwrap();
        Daemon::resume_member(*incoming).unwrap()
    });

    let outcome = leader
        .switchover_send("new", 3, b"payload".to_vec())
        .unwrap();
    match outcome {
        SwitchoverDecision::Refused(reason) => assert!(reason.contains("api port in use")),
        other => panic!("expected Refused, got {other:?}"),
    }
    let mut resumed_member = member_thread.join().unwrap();
    assert!(pid_alive(spawned.pid));

    // Old leader still supervises member and can cleanly stop the child.
    let stopped = ask(
        &mut client,
        2,
        request::Kind::Stop(Stop {
            group: "engine".to_owned(),
            generation: Some(30),
        }),
    );
    assert!(stopped.error.is_empty(), "{stopped:?}");
    assert!(!pid_alive(spawned.pid));
    resumed_member.stop().unwrap();
    leader.stop().unwrap();
}

/// `Leadership.tla::Resume` without `ResumeUnasked`: if the target disconnects before answering,
/// the handing leader does NOT resume on silence, and resumes as soon as the target rejoins as
/// a member without having taken the revision.
#[test]
fn a_handing_leader_waits_across_disconnect_until_target_rejoins() {
    let dir = tempfile::tempdir().unwrap();
    let (join, join_ep) = Daemon::bind_join(&"127.0.0.1:0".parse().unwrap()).unwrap();
    let mk_opts = |rank: u32, host: &str, ip: [u8; 4]| {
        let runtime_dir = dir.path().join(host);
        std::fs::create_dir_all(&runtime_dir).unwrap();
        DaemonOptions {
            deployment: "model-rejoin".to_owned(),
            runtime: ::service::RuntimeDirectory::within(&runtime_dir).unwrap(),
            gpus: dir.path().join(format!("{host}.gpus")),
            devices: crate::supervision::gpus::Devices::All,
            nnodes: 2,
            node_rank: rank,
            host: host.to_owned(),
            address: Some(ip.into()),
            dist_init_addr: Some(join_ep.clone()),
            socket: dir.path().join(format!("{host}.sock")),
            join_timeout: JOIN_TIMEOUT,
            join_wait: JOIN_WAIT,
            node_lease: lease::DEFAULT_NODE_LEASE,
            storage: storage::Settings::default(),
            image: PathBuf::from("/bin/true"),
        }
    };

    let leader_thread = std::thread::spawn({
        let opts = mk_opts(0, "old", [127, 0, 0, 1]);
        move || start(opts, Some(join)).unwrap()
    });
    let member = start(mk_opts(1, "new", [127, 0, 0, 2]), None).unwrap();
    let leader = leader_thread.join().unwrap();

    let (tx, rx) = std::sync::mpsc::channel();
    let send_thread = std::thread::spawn(move || {
        let outcome = leader.switchover_send("new", 7, b"state".to_vec()).unwrap();
        let _ = tx.send(outcome);
        leader
    });

    // Target receives payload then crashes (drops connection without replying).
    let MemberEnded::Switchover(incoming) = member.wait_member().unwrap() else {
        panic!("expected switchover");
    };
    drop(incoming);

    // Must NOT resume on silence (`ResumeUnasked` forbidden).
    assert!(
        rx.recv_timeout(Duration::from_millis(250)).is_err(),
        "switching leader must not resume on disconnect/silence alone"
    );

    // Target restarts as member and rejoins without taking rev 7 -> leader resumes.
    let mut rejoined = start(mk_opts(1, "new", [127, 0, 0, 2]), None).unwrap();
    let outcome = rx
        .recv_timeout(Duration::from_secs(5))
        .expect("leader should resume once target rejoined as member");
    assert!(
        matches!(outcome, SwitchoverDecision::Refused(_)),
        "{outcome:?}"
    );

    let mut leader = send_thread.join().unwrap();
    rejoined.stop().unwrap();
    leader.stop().unwrap();
}

/// In a 3-node deployment (`old`, `new`, `third`), handing leadership from `old` to `new`
/// redirects `third` to `new`'s join listener without stopping `third`'s running processes.
#[test]
fn a_third_node_redirects_to_the_new_leader_without_stopping_its_processes() {
    let dir = tempfile::tempdir().unwrap();
    let image = sleeper_image(dir.path());
    let (join, join_ep) = Daemon::bind_join(&"127.0.0.1:0".parse().unwrap()).unwrap();
    let mk_opts = |rank: u32, host: &str, ip: [u8; 4]| {
        let runtime_dir = dir.path().join(host);
        std::fs::create_dir_all(&runtime_dir).unwrap();
        DaemonOptions {
            deployment: "model-three".to_owned(),
            runtime: ::service::RuntimeDirectory::within(&runtime_dir).unwrap(),
            gpus: dir.path().join(format!("{host}.gpus")),
            devices: crate::supervision::gpus::Devices::All,
            nnodes: 3,
            node_rank: rank,
            host: host.to_owned(),
            address: Some(ip.into()),
            dist_init_addr: Some(join_ep.clone()),
            socket: dir.path().join(format!("{host}.sock")),
            join_timeout: JOIN_TIMEOUT,
            join_wait: JOIN_WAIT,
            node_lease: lease::DEFAULT_NODE_LEASE,
            storage: storage::Settings::default(),
            image: image.clone(),
        }
    };

    let leader_thread = std::thread::spawn({
        let opts = mk_opts(0, "old", [127, 0, 0, 1]);
        move || start(opts, Some(join)).unwrap()
    });
    let new_member = start(mk_opts(1, "new", [127, 0, 0, 2]), None).unwrap();
    let mut third_member = start(mk_opts(2, "third", [127, 0, 0, 3]), None).unwrap();
    let mut leader = leader_thread.join().unwrap();

    let mut client = connect_client(leader.address().unwrap(), "model-three");
    let spawned = ask(
        &mut client,
        1,
        request::Kind::Spawn(proto::process::Spawn {
            host: "third".to_owned(),
            group: "engine".to_owned(),
            rank: 0,
            generation: 40,
            inherit: Vec::new(),
            launch: cpu_launch("third", 40, 1),
        }),
    );
    let Some(reply::Kind::Spawned(spawned)) = spawned.kind else {
        panic!("spawn on third failed: {spawned:?}");
    };
    assert!(pid_alive(spawned.pid));

    let (new_join, new_join_ep) = Daemon::bind_join(&"127.0.0.1:0".parse().unwrap()).unwrap();
    let new_join_str = new_join_ep.to_string();
    let new_dir = dir.path().to_owned();
    let new_thread = std::thread::spawn(move || {
        let MemberEnded::Switchover(mut incoming) = new_member.wait_member().unwrap() else {
            panic!("expected switchover on new");
        };
        let proc_listener = Daemon::bind_process_socket(
            &new_dir.join("new-proc.sock"),
            Some([127, 0, 0, 2].into()),
        )
        .unwrap();
        let proc_addr = proc_listener.endpoint().to_string();
        let promoted = Daemon::promote_from_member(
            "new".to_owned(),
            incoming.local,
            proc_listener,
            Some(new_join),
            lease::DEFAULT_NODE_LEASE,
            "model-three".to_owned(),
        )
        .unwrap();
        incoming
            .leader
            .deliver(&proto::process::FromMember {
                kind: Some(proto::process::from_member::Kind::HandoverReply(
                    proto::process::HandoverReply {
                        revision: 9,
                        taken: true,
                        error: String::new(),
                        requests: "tcp://127.0.0.2:0".to_owned(),
                        process: proc_addr,
                        join: new_join_str,
                    },
                )),
            })
            .unwrap();
        incoming
            .leader
            .deliver(&proto::process::FromMember {
                kind: Some(proto::process::from_member::Kind::HandoverDone(
                    proto::process::HandoverDone { revision: 9 },
                )),
            })
            .unwrap();
        promoted
    });

    let outcome = leader.switchover_send("new", 9, b"three".to_vec()).unwrap();
    let SwitchoverDecision::Taken { process, join, .. } = outcome else {
        panic!("expected Taken, got {outcome:?}");
    };
    leader
        .switchover_finish("new", 9, join, vec!["new".to_owned(), "third".to_owned()])
        .unwrap();
    leader.stop().unwrap();
    let mut promoted = new_thread.join().unwrap();

    // Wait briefly for `third` to finish redirecting to `new`, verify its process kept the
    // exact same PID, then stop it through `new`.
    let mut new_client = connect_client(&process, "model-three");
    let deadline = Instant::now() + Duration::from_secs(5);
    loop {
        let nodes = ask(&mut new_client, 1, request::Kind::Nodes(NodesQuery {}));
        if let Some(reply::Kind::Nodes(known)) = nodes.kind
            && known.nodes.iter().any(|n| n.host == "third")
        {
            break;
        }
        assert!(
            Instant::now() < deadline,
            "third node did not redirect to new leader"
        );
        std::thread::sleep(Duration::from_millis(20));
    }
    assert!(
        pid_alive(spawned.pid),
        "redirected third node must keep its supervised process alive"
    );
    let stopped = ask(
        &mut new_client,
        2,
        request::Kind::Stop(Stop {
            group: "engine".to_owned(),
            generation: Some(40),
        }),
    );
    assert!(stopped.error.is_empty(), "{stopped:?}");
    assert!(!pid_alive(spawned.pid));
    third_member.stop().unwrap();
    promoted.stop().unwrap();
}

#[test]
fn member_exec_handoff_preserves_running_process_and_commits() {
    let dir = tempfile::tempdir().unwrap();
    let image = sleeper_image(dir.path());
    let (join_listener, join_ep) = Daemon::bind_join(&"127.0.0.1:0".parse().unwrap()).unwrap();
    let mk_opts = |rank: u32, host: &str, ip: [u8; 4]| {
        let runtime_dir = dir.path().join(host);
        std::fs::create_dir_all(&runtime_dir).unwrap();
        DaemonOptions {
            deployment: "exec-ok".to_owned(),
            runtime: ::service::RuntimeDirectory::within(&runtime_dir).unwrap(),
            gpus: dir.path().join(format!("{host}.gpus")),
            devices: crate::supervision::gpus::Devices::All,
            nnodes: 2,
            node_rank: rank,
            host: host.to_owned(),
            address: Some(ip.into()),
            dist_init_addr: Some(join_ep.clone()),
            socket: dir.path().join(format!("{host}.sock")),
            join_timeout: JOIN_TIMEOUT,
            join_wait: JOIN_WAIT,
            node_lease: lease::DEFAULT_NODE_LEASE,
            storage: storage::Settings::default(),
            image: image.clone(),
        }
    };
    let leader_thread = std::thread::spawn({
        let opts = mk_opts(0, "leader", [127, 0, 0, 1]);
        move || start(opts, Some(join_listener)).unwrap()
    });
    let member = start(mk_opts(1, "member", [127, 0, 0, 2]), None).unwrap();
    let mut leader = leader_thread.join().unwrap();

    let leader_addr = leader.address().unwrap().to_owned();
    let mut client = connect_client(&leader_addr, "exec-ok");
    let spawned = ask(
        &mut client,
        1,
        request::Kind::Spawn(proto::process::Spawn {
            host: "member".to_owned(),
            group: "engine".to_owned(),
            rank: 0,
            generation: 50,
            launch: cpu_launch("member", 50, 50),
            ..Default::default()
        }),
    );
    let Some(reply::Kind::Spawned(spawned)) = spawned.kind else {
        panic!("spawn on member failed: {spawned:?}");
    };
    assert!(pid_alive(spawned.pid));

    let member_thread = std::thread::spawn(move || {
        let MemberEnded::Exec { request, state } = member.wait_member().unwrap() else {
            panic!("expected MemberEnded::Exec");
        };
        assert_eq!(request.image, "/opt/hlse/next");
        assert_eq!(request.digest, "abc123");
        assert!(request.has_sysroot);
        assert_eq!(request.sysroot, "/opt/hlse/sysroot");
        let id = request.id;
        // Exercise the full ServiceSnapshot::Member checkpoint -> restore round trip.
        let mut fds = ::service::FdTable::new();
        let snap = state
            .checkpoint(&mut fds)
            .map_err(|failure| failure.error)
            .unwrap();
        let mut adopted = MemberState::restore(
            "member".to_owned(),
            snap,
            &mut fds,
            None,
            None,
            VersionWindow::new(),
        )
        .unwrap();
        adopted.reply_member_exec(id, true, String::new()).unwrap();
        let member = Daemon::resume_member_state(adopted).unwrap();

        let MemberEnded::ExecCommit(state) = member.wait_member().unwrap() else {
            panic!("expected MemberEnded::ExecCommit");
        };
        Daemon::resume_member_state(*state).unwrap()
    });

    let (succeeded, errors) = leader
        .member_exec(
            "/opt/hlse/next".to_owned(),
            "abc123".to_owned(),
            Some(Some("/opt/hlse/sysroot".to_owned())),
        )
        .unwrap();
    assert_eq!(succeeded, vec!["member".to_owned()]);
    assert!(errors.is_empty(), "{errors:?}");
    assert!(
        pid_alive(spawned.pid),
        "supervised engine on member must survive member exec handoff"
    );

    leader.member_exec_commit();
    let mut member = member_thread.join().unwrap();

    let stopped = ask(
        &mut client,
        2,
        request::Kind::Stop(Stop {
            group: "engine".to_owned(),
            generation: Some(50),
        }),
    );
    assert!(stopped.error.is_empty(), "{stopped:?}");
    assert!(!pid_alive(spawned.pid));
    member.stop().unwrap();
    leader.stop().unwrap();
}

#[test]
fn member_exec_partial_failure_rolls_back_upgraded_member() {
    let dir = tempfile::tempdir().unwrap();
    let image = sleeper_image(dir.path());
    let (join_listener, join_ep) = Daemon::bind_join(&"127.0.0.1:0".parse().unwrap()).unwrap();
    let mk_opts = |rank: u32, host: &str, ip: [u8; 4]| {
        let runtime_dir = dir.path().join(host);
        std::fs::create_dir_all(&runtime_dir).unwrap();
        DaemonOptions {
            deployment: "exec-rb".to_owned(),
            runtime: ::service::RuntimeDirectory::within(&runtime_dir).unwrap(),
            gpus: dir.path().join(format!("{host}.gpus")),
            devices: crate::supervision::gpus::Devices::All,
            nnodes: 3,
            node_rank: rank,
            host: host.to_owned(),
            address: Some(ip.into()),
            dist_init_addr: Some(join_ep.clone()),
            socket: dir.path().join(format!("{host}.sock")),
            join_timeout: JOIN_TIMEOUT,
            join_wait: JOIN_WAIT,
            node_lease: lease::DEFAULT_NODE_LEASE,
            storage: storage::Settings::default(),
            image: image.clone(),
        }
    };
    let leader_thread = std::thread::spawn({
        let opts = mk_opts(0, "leader", [127, 0, 0, 1]);
        move || start(opts, Some(join_listener)).unwrap()
    });
    let m1 = start(mk_opts(1, "m1", [127, 0, 0, 2]), None).unwrap();
    let m2 = start(mk_opts(2, "m2", [127, 0, 0, 3]), None).unwrap();
    let mut leader = leader_thread.join().unwrap();

    let leader_addr = leader.address().unwrap().to_owned();
    let mut client = connect_client(&leader_addr, "exec-rb");
    let s1 = ask(
        &mut client,
        1,
        request::Kind::Spawn(proto::process::Spawn {
            host: "m1".to_owned(),
            group: "engine".to_owned(),
            rank: 0,
            generation: 60,
            launch: cpu_launch("m1", 60, 60),
            ..Default::default()
        }),
    );
    let Some(reply::Kind::Spawned(s1)) = s1.kind else {
        panic!("spawn on m1 failed: {s1:?}");
    };

    let m1_thread = std::thread::spawn(move || {
        let MemberEnded::Exec { request, mut state } = m1.wait_member().unwrap() else {
            panic!("m1 expected MemberEnded::Exec");
        };
        state
            .reply_member_exec(request.id, true, String::new())
            .unwrap();
        let m1 = Daemon::resume_member_state(*state).unwrap();

        let MemberEnded::ExecRollback { id, mut state } = m1.wait_member().unwrap() else {
            panic!("m1 expected MemberEnded::ExecRollback");
        };
        state.reply_member_exec(id, true, String::new()).unwrap();
        Daemon::resume_member_state(*state).unwrap()
    });
    let m2_thread = std::thread::spawn(move || {
        let MemberEnded::Exec { request, mut state } = m2.wait_member().unwrap() else {
            panic!("m2 expected MemberEnded::Exec");
        };
        state
            .reply_member_exec(
                request.id,
                false,
                "opening /missing/hlse: ENOENT".to_owned(),
            )
            .unwrap();
        Daemon::resume_member_state(*state).unwrap()
    });

    let (succeeded, errors) = leader
        .member_exec("/missing/hlse".to_owned(), "deadbeef".to_owned(), None)
        .unwrap();
    assert_eq!(succeeded, vec!["m1".to_owned()]);
    assert_eq!(
        errors,
        vec![("m2".to_owned(), "opening /missing/hlse: ENOENT".to_owned())]
    );

    let (rb_succeeded, rb_errors) = leader.member_exec_rollback(Some(succeeded)).unwrap();
    assert_eq!(rb_succeeded, vec!["m1".to_owned()]);
    assert!(rb_errors.is_empty(), "{rb_errors:?}");

    let mut m1 = m1_thread.join().unwrap();
    let mut m2 = m2_thread.join().unwrap();
    assert!(
        pid_alive(s1.pid),
        "m1 supervised process must survive partial failure and rollback"
    );
    m1.stop().unwrap();
    m2.stop().unwrap();
    leader.stop().unwrap();
}

#[test]
fn member_disconnect_during_exec_fails_without_hanging() {
    let dir = tempfile::tempdir().unwrap();
    let (join_listener, join_ep) = Daemon::bind_join(&"127.0.0.1:0".parse().unwrap()).unwrap();
    let mk_opts = |rank: u32, host: &str, ip: [u8; 4]| {
        let runtime_dir = dir.path().join(host);
        std::fs::create_dir_all(&runtime_dir).unwrap();
        DaemonOptions {
            deployment: "exec-lost".to_owned(),
            runtime: ::service::RuntimeDirectory::within(&runtime_dir).unwrap(),
            gpus: dir.path().join(format!("{host}.gpus")),
            devices: crate::supervision::gpus::Devices::All,
            nnodes: 2,
            node_rank: rank,
            host: host.to_owned(),
            address: Some(ip.into()),
            dist_init_addr: Some(join_ep.clone()),
            socket: dir.path().join(format!("{host}.sock")),
            join_timeout: JOIN_TIMEOUT,
            join_wait: JOIN_WAIT,
            node_lease: lease::DEFAULT_NODE_LEASE,
            storage: storage::Settings::default(),
            image: PathBuf::from("/bin/true"),
        }
    };
    let leader_thread = std::thread::spawn({
        let opts = mk_opts(0, "leader", [127, 0, 0, 1]);
        move || start(opts, Some(join_listener)).unwrap()
    });
    let member = start(mk_opts(1, "member", [127, 0, 0, 2]), None).unwrap();
    let mut leader = leader_thread.join().unwrap();

    let member_thread = std::thread::spawn(move || {
        let MemberEnded::Exec { request, state } = member.wait_member().unwrap() else {
            panic!("expected MemberEnded::Exec");
        };
        drop((request, state));
    });

    let (succeeded, errors) = leader
        .member_exec("/bin/true".to_owned(), String::new(), None)
        .unwrap();
    member_thread.join().unwrap();
    assert!(succeeded.is_empty());
    assert_eq!(errors.len(), 1);
    assert_eq!(errors[0].0, "member");
    assert!(errors[0].1.contains("disconnected"), "{}", errors[0].1);
    leader.stop().unwrap();
}

/// A member's lease outlasts a Storage Server start on the leader's node that takes longer than
/// the third of the lease the member runs on past each renewal: the leader's service answers the
/// member's heartbeats while its server's start reads the transfer calibration, so the process
/// the member runs lives on, and a claim starting the leader's Storage Server is answered once
/// that server serves. The start is slow at an environmental
/// boundary: the calibration record the settings name is a FIFO whose writer fills it only after
/// the whole lease.
#[test]
fn a_members_lease_outlasts_a_slow_storage_start_on_the_leaders_node() {
    use std::os::unix::fs::OpenOptionsExt as _;
    use storage_server::transfer::calibration::{Calibration, Cost, FORMAT, LinkCost, Method};

    let dir = tempfile::tempdir().unwrap();
    let image = sleeper_image(dir.path());
    // The member runs on a third of the lease past each renewal: one second.
    let node_lease = Duration::from_secs(3);
    let delay = node_lease;

    // Both nodes' servers read the calibration their settings name: a current record of a host
    // calibrated without its GPUs (host storage's link to itself alone), so no start runs the
    // calibration step. The leader's server reads it first, at its start, from a FIFO.
    let mut settings = storage::Settings::default();
    settings.server.tcp = Some("127.0.0.1:0".parse().unwrap());
    let record = dir.path().join("record.json");
    Calibration {
        format: FORMAT,
        method: Method {
            chunk_us: settings.server.transfer_chunk_us,
            sample_bytes: 1 << 20,
            samples: 1,
        },
        gpus: Vec::new(),
        links: vec![LinkCost {
            link: storage::protocol::Link {
                source: storage::protocol::LinkEnd::Host,
                destination: storage::protocol::LinkEnd::Host,
            },
            cost: Cost {
                bytes_per_second: 1 << 30,
                overhead_ns: 1,
            },
        }],
        ends: Vec::new(),
        remote: Vec::new(),
        platform: None,
        pools: Vec::new(),
        rows: Vec::new(),
    }
    .write(&record)
    .unwrap();
    let calibration = dir.path().join("transfer-calibration.json");
    ::service::mkfifo(&calibration, 0o600).unwrap();
    settings.server.transfer_calibration = Some(calibration.clone());

    // The FIFO's writer: once the leader's start opened it for its first read, it waits the
    // whole lease, puts the record in the FIFO's place for the start's later reads, and then
    // writes the record through the FIFO and closes it, which ends the first read.
    let writer = std::thread::spawn({
        let calibration = calibration.clone();
        let record = record.clone();
        move || {
            let opened = std::time::Instant::now();
            let mut fifo = loop {
                // A writer's non-blocking open fails until a reader holds the FIFO open.
                match std::fs::OpenOptions::new()
                    .write(true)
                    .custom_flags(libc::O_NONBLOCK)
                    .open(&calibration)
                {
                    Ok(fifo) => break fifo,
                    Err(error) if error.raw_os_error() == Some(libc::ENXIO) => {
                        assert!(
                            opened.elapsed() < Duration::from_secs(60),
                            "the leader's Storage Server reads its calibration"
                        );
                        std::thread::sleep(Duration::from_millis(10));
                    }
                    Err(error) => panic!("{error}"),
                }
            };
            std::thread::sleep(delay);
            let document = std::fs::read(&record).unwrap();
            std::fs::rename(&record, &calibration).unwrap();
            std::io::Write::write_all(&mut fifo, &document).unwrap();
        }
    });

    let (join, join_ep) = Daemon::bind_join(&"127.0.0.1:0".parse().unwrap()).unwrap();
    let options = |rank: u32, host: &str, ip: [u8; 4]| {
        let runtime = dir.path().join(host);
        std::fs::create_dir_all(&runtime).unwrap();
        DaemonOptions {
            deployment: "model".to_owned(),
            runtime: ::service::RuntimeDirectory::within(&runtime).unwrap(),
            gpus: dir.path().join(format!("{host}.gpus")),
            devices: crate::supervision::gpus::Devices::All,
            nnodes: 2,
            node_rank: rank,
            host: host.to_owned(),
            address: Some(ip.into()),
            dist_init_addr: Some(join_ep.clone()),
            socket: dir.path().join(format!("{host}.sock")),
            join_timeout: JOIN_TIMEOUT,
            join_wait: JOIN_WAIT,
            node_lease,
            storage: settings.clone(),
            image: image.clone(),
        }
    };
    let leader_thread = std::thread::spawn({
        let options = options(0, "leader", [127, 0, 0, 1]);
        move || start(options, Some(join)).unwrap()
    });
    let member = start(options(1, "member", [127, 0, 0, 2]), None).unwrap();
    let mut leader = leader_thread.join().unwrap();
    let mut client = connect_client(leader.address().unwrap(), "model");

    let spawned = ask(
        &mut client,
        1,
        request::Kind::Spawn(proto::process::Spawn {
            host: "member".to_owned(),
            group: "engine".to_owned(),
            rank: 0,
            generation: 1,
            inherit: Vec::new(),
            launch: cpu_launch("member", 1, 1),
        }),
    );
    let Some(reply::Kind::Spawned(spawned)) = spawned.kind else {
        panic!("the member starts the process: {spawned:?}");
    };

    // A claim on the leader starts the leader's Storage Server off-thread while the member's
    // heartbeats keep renewing its lease; its reply arrives once that server serves.
    let asked = std::time::Instant::now();
    let claimed = ask(
        &mut client,
        2,
        request::Kind::Claim(proto::process::Claim {
            host: "leader".to_owned(),
            deployment: "model".to_owned(),
            epoch: 1,
            ..proto::process::Claim::default()
        }),
    );
    assert!(
        matches!(claimed.kind, Some(reply::Kind::Claimed(_))),
        "{claimed:?}"
    );
    assert!(
        asked.elapsed() >= delay,
        "the claim awaited the leader's server's start"
    );
    writer.join().unwrap();
    assert!(
        pid_alive(spawned.pid),
        "the member keeps its process through the leader's Storage Server start"
    );

    // The member still serves under its lease: it stops and reaps its process.
    let stopped = ask(
        &mut client,
        3,
        request::Kind::Stop(Stop {
            group: "engine".to_owned(),
            generation: Some(1),
        }),
    );
    assert!(stopped.error.is_empty(), "{stopped:?}");
    assert!(!pid_alive(spawned.pid));

    drop(member);
    leader.stop().unwrap();
}

/// `ProcessSocket::query_gpus` answers for both the leader node locally and every joined member
/// node across the inter-node link.
#[test]
fn gpus_query_answers_for_leader_and_joined_member_over_process_socket() {
    let dir = tempfile::tempdir().unwrap();
    let image = sleeper_image(dir.path());
    let (join, join_ep) = Daemon::bind_join(&"127.0.0.1:0".parse().unwrap()).unwrap();
    let mk_opts = |rank: u32, host: &str, ip: [u8; 4]| {
        let runtime_dir = dir.path().join(host);
        std::fs::create_dir_all(&runtime_dir).unwrap();
        DaemonOptions {
            deployment: "model".to_owned(),
            runtime: ::service::RuntimeDirectory::within(&runtime_dir).unwrap(),
            gpus: dir.path().join(format!("{host}.gpus")),
            devices: crate::supervision::gpus::Devices::All,
            nnodes: 2,
            node_rank: rank,
            host: host.to_owned(),
            address: Some(ip.into()),
            dist_init_addr: Some(join_ep.clone()),
            socket: dir.path().join(format!("{host}.sock")),
            join_timeout: JOIN_TIMEOUT,
            join_wait: JOIN_WAIT,
            node_lease: lease::DEFAULT_NODE_LEASE,
            storage: storage::Settings::default(),
            image: image.clone(),
        }
    };

    let leader_thread = std::thread::spawn({
        let opts = mk_opts(0, "leader-host", [127, 0, 0, 1]);
        move || start(opts, Some(join)).unwrap()
    });
    let member = start(mk_opts(1, "member-host", [127, 0, 0, 2]), None).unwrap();
    let mut leader = leader_thread.join().unwrap();

    let socket = crate::engine::ProcessSocket::new(
        leader.address().unwrap().parse().unwrap(),
        "model".to_owned(),
    );
    let reports = socket.query_gpus(None).unwrap();
    let hosts: Vec<String> = reports.iter().map(|r| r.host.clone()).collect();
    assert_eq!(
        hosts,
        vec!["leader-host".to_owned(), "member-host".to_owned()]
    );

    // Targeted single-host query returns only the requested node.
    let single = socket
        .query_gpus(Some(&["member-host".to_owned()]))
        .unwrap();
    assert_eq!(single.len(), 1);
    assert_eq!(single[0].host, "member-host");

    drop(member);
    leader.stop().unwrap();
}

/// Joining a leader whose `Welcome` carries `lease_ms == 0` is refused instead of silently
/// running the member without a node lease.
#[test]
fn join_endpoint_rejects_zero_node_lease() {
    use std::os::fd::AsRawFd as _;

    let (listener, endpoint) = Daemon::bind_join(&"127.0.0.1:0".parse().unwrap()).unwrap();
    let server = std::thread::spawn(move || {
        let mut conn = loop {
            if let Some(conn) = listener.try_accept().unwrap() {
                break conn;
            }
            let mut fds = [::service::readable_fd(listener.as_raw_fd())];
            let _ = ::service::wait_ready(&mut fds, Some(Duration::from_millis(50)));
        };
        let _hello: Hello = conn.recv_next().unwrap();
        conn.deliver(&Welcome {
            build: proto::BUILD.to_owned(),
            refusal: None,
            nodes: Vec::new(),
            version: proto::ENGINE_INTERFACE.newest(),
            lease_ms: 0,
            handover_status: None,
        })
        .unwrap();
    });

    let mut stop = service::Stop {
        requested: Arc::new(AtomicBool::new(false)),
        checkpoint: Arc::new(AtomicBool::new(false)),
        waker: Waker::new().unwrap(),
    };
    let Err(err) = join_endpoint(
        &endpoint,
        JoinPeer {
            deployment: "demo",
            node_rank: 1,
            host: "member",
            reached_at: std::net::Ipv4Addr::LOCALHOST.into(),
        },
        Duration::from_secs(5),
        proto::ENGINE_INTERFACE,
        &mut stop,
    ) else {
        panic!("join_endpoint must reject a leader that grants lease_ms == 0");
    };
    assert!(
        err.to_string().contains("granted no node lease"),
        "unexpected error: {err:#}"
    );
    server.join().unwrap();
}

/// Stopping a process from a different requester than the control connection that spawned it
/// (whether via `Updater` or another client connection, and on either the leader or a member
/// node) must still deliver `Downstream::Event(Exit)` to the original launcher's control
/// connection — preventing `EngineControl::accept` / `await_started` from hanging indefinitely —
/// while emitting exactly one `Reaped` exit to the updater.
#[test]
fn external_stop_delivers_downstream_exit_to_launch_connection_on_leader_and_member() {
    let dir = tempfile::tempdir().unwrap();
    let image = sleeper_image(dir.path());
    let (join_listener, join_ep) = Daemon::bind_join(&"127.0.0.1:0".parse().unwrap()).unwrap();
    let mk_opts = |rank: u32, host: &str, ip: [u8; 4]| {
        let runtime_dir = dir.path().join(host);
        std::fs::create_dir_all(&runtime_dir).unwrap();
        DaemonOptions {
            deployment: "exit-fanout".to_owned(),
            runtime: ::service::RuntimeDirectory::within(&runtime_dir).unwrap(),
            gpus: dir.path().join(format!("{host}.gpus")),
            devices: crate::supervision::gpus::Devices::All,
            nnodes: 2,
            node_rank: rank,
            host: host.to_owned(),
            address: Some(ip.into()),
            dist_init_addr: Some(join_ep.clone()),
            socket: dir.path().join(format!("{host}.sock")),
            join_timeout: JOIN_TIMEOUT,
            join_wait: JOIN_WAIT,
            node_lease: lease::DEFAULT_NODE_LEASE,
            storage: storage::Settings::default(),
            image: image.clone(),
        }
    };
    let leader_thread = std::thread::spawn({
        let opts = mk_opts(0, "leader", [127, 0, 0, 1]);
        move || start(opts, Some(join_listener)).unwrap()
    });
    let mut member = start(mk_opts(1, "member", [127, 0, 0, 2]), None).unwrap();
    let mut leader = leader_thread.join().unwrap();
    let (link, _awake, _table) = leader.take_leader_handles().expect("leader handles");

    let addr = leader.address().unwrap().to_owned();
    let mut launcher = connect_client(&addr, "exit-fanout");
    let mut stopper = connect_client(&addr, "exit-fanout");

    // 1. Local process on leader spawned by `launcher`, stopped by `Requester::Updater`.
    let spawned_local = ask(
        &mut launcher,
        1,
        request::Kind::Spawn(proto::process::Spawn {
            host: "leader".to_owned(),
            group: "engine".to_owned(),
            rank: 0,
            generation: 50,
            inherit: Vec::new(),
            launch: cpu_launch("leader", 50, 50),
        }),
    );
    assert!(
        matches!(spawned_local.kind, Some(reply::Kind::Spawned(_))),
        "{spawned_local:?}"
    );
    let (reply_tx, reply_rx) = std::sync::mpsc::channel();
    link.requests
        .send((
            Request {
                id: 100,
                kind: Some(request::Kind::Stop(Stop {
                    group: "engine".to_owned(),
                    generation: Some(50),
                })),
            },
            reply_tx,
        ))
        .unwrap();
    let stop_reply = reply_rx
        .recv_timeout(Duration::from_secs(10))
        .expect("updater stop settles");
    assert!(stop_reply.error.is_empty(), "{stop_reply:?}");

    // `launcher` MUST receive `Downstream::Event(Exit { generation: 50 })`.
    let launcher_event: Downstream = launcher
        .recv(Duration::from_secs(5))
        .unwrap()
        .expect("launcher control connection must receive Exit after Updater stop");
    match launcher_event.kind {
        Some(downstream::Kind::Event(proto::process::Event {
            kind: Some(proto::process::event::Kind::Exit(exit)),
        })) => {
            assert_eq!(exit.generation, 50);
            assert_eq!(exit.retire_reason(), proto::process::RetireReason::Stopped);
        }
        other => panic!("expected Exit event on launcher connection, got {other:?}"),
    }
    let updater_exit = link
        .exits
        .recv_timeout(Duration::from_secs(5))
        .expect("updater receives exit once");
    assert_eq!(updater_exit.exit().generation, 50);
    assert!(
        link.exits.try_recv().is_err(),
        "updater must not receive duplicate exit for generation 50"
    );

    // 2. Remote process on member spawned by `launcher`, stopped by a second client `stopper`.
    let spawned_remote = ask(
        &mut launcher,
        2,
        request::Kind::Spawn(proto::process::Spawn {
            host: "member".to_owned(),
            group: "engine".to_owned(),
            rank: 0,
            generation: 51,
            inherit: Vec::new(),
            launch: cpu_launch("member", 51, 51),
        }),
    );
    assert!(
        matches!(spawned_remote.kind, Some(reply::Kind::Spawned(_))),
        "{spawned_remote:?}"
    );
    stopper
        .deliver(&Upstream {
            kind: Some(upstream::Kind::Request(Request {
                id: 200,
                kind: Some(request::Kind::Stop(Stop {
                    group: "engine".to_owned(),
                    generation: Some(51),
                })),
            })),
        })
        .unwrap();
    let mut stopper_saw_exit = false;
    let mut stopper_saw_reply = false;
    while !(stopper_saw_exit && stopper_saw_reply) {
        let msg: Downstream = stopper
            .recv(Duration::from_secs(10))
            .unwrap()
            .expect("stopper receives Exit and Reply");
        match msg.kind {
            Some(downstream::Kind::Event(proto::process::Event {
                kind: Some(proto::process::event::Kind::Exit(exit)),
            })) if exit.generation == 51 => stopper_saw_exit = true,
            Some(downstream::Kind::Reply(reply)) if reply.id == 200 => {
                assert!(reply.error.is_empty(), "{reply:?}");
                stopper_saw_reply = true;
            }
            other => panic!("unexpected downstream on stopper: {other:?}"),
        }
    }

    // `launcher` MUST also receive `Downstream::Event(Exit { generation: 51 })`.
    let remote_launcher_event: Downstream = launcher
        .recv(Duration::from_secs(5))
        .unwrap()
        .expect("launcher control connection must receive Exit after cross-client member stop");
    match remote_launcher_event.kind {
        Some(downstream::Kind::Event(proto::process::Event {
            kind: Some(proto::process::event::Kind::Exit(exit)),
        })) => {
            assert_eq!(exit.generation, 51);
        }
        other => panic!("expected Exit event on launcher for member engine, got {other:?}"),
    }
    let updater_remote_exit = link
        .exits
        .recv_timeout(Duration::from_secs(5))
        .expect("updater receives remote exit once");
    assert_eq!(updater_remote_exit.exit().generation, 51);
    assert!(
        link.exits.try_recv().is_err(),
        "updater must not receive duplicate exit for generation 51"
    );

    member.stop().unwrap();
    leader.stop().unwrap();
}

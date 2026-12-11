//! One node's daemon, driven over its process socket as an engine drives it:
//! the processes it starts, their exits, the sockets it holds for them, and
//! what ends them.

use std::io::BufRead as _;
use std::net::TcpStream;

use daemon::Daemon;
use proto::process::{Exit, reply, request};

use crate::support::{Engine, engine_args, launch, model, runtime, single_node, sleeper};

/// A single-node daemon on `host` whose process socket and runtime directory lie in `directory`.
struct Node {
    daemon: Daemon,
}

impl Node {
    fn start(directory: &tempfile::TempDir, host: &str) -> Self {
        let daemon = crate::start(
            single_node(
                host,
                directory.path().join("process.sock"),
                runtime(directory.path()),
            ),
            None,
        )
        .unwrap();
        Self { daemon }
    }

    fn address(&self) -> &str {
        self.daemon.address().unwrap()
    }
}

/// A process's exit is reported unasked, naming its launch, its status and the error it ended
/// with: a process that fails before it can report anything (an engine that cannot read its
/// launch) states that error as its exit reason, which the node reads as it reaps the process.
#[test]
fn exits_arrive_unasked_and_name_their_launch_and_error() {
    let directory = tempfile::tempdir().unwrap();
    let node = Node::start(&directory, "node");
    let mut engine = Engine::connect(node.address());

    engine.spawn(launch("node", "first", 0, 3, model::FAILS));

    // No further request is sent: the report comes from the daemon's own
    // observation of its children. It names the generation the spawn carried,
    // which is how an engine tells it from an exit of the same rank before
    // its group was relaunched.
    assert_eq!(
        engine.exit(),
        Exit {
            host: "node".into(),
            group: "first".into(),
            rank: 0,
            generation: 3,
            status: "exit status: 1".into(),
            reason: model::FAILURE.into(),
            retire_reason: proto::process::RetireReason::ProcessExited as i32,
        }
    );
}

/// A launch asked for right behind the hello, before the welcome arrived, is
/// the launch of the connection that asked: its exit comes back on it, as
/// the exit of a launch asked for later does.
#[test]
fn a_launch_sent_with_the_hello_reports_its_exit_to_its_connection() {
    let directory = tempfile::tempdir().unwrap();
    let node = Node::start(&directory, "node");
    let (mut engine, reply) = Engine::connect_asking(
        node.address(),
        request::Kind::Spawn(launch("node", "first", 0, 3, model::FAILS)),
    );
    assert!(
        matches!(reply.kind, Some(reply::Kind::Spawned(_))),
        "{reply:?}"
    );

    let exit = engine.exit();
    assert_eq!(
        (exit.group.as_str(), exit.generation, exit.status.as_str()),
        ("first", 3, "exit status: 1")
    );
}

#[test]
fn an_exit_goes_to_the_connection_that_asked_for_the_launch() {
    let directory = tempfile::tempdir().unwrap();
    let node = Node::start(&directory, "node");
    let mut asker = Engine::connect(node.address());
    let mut other = Engine::connect(node.address());

    // Both clients' launches are the deployment's, so the report cannot be
    // routed by owner: a client waiting for its own process must not read
    // another client's exit as that process's.
    asker.spawn(launch("node", "first", 0, 0, model::FAILS));
    assert_eq!(asker.exit().group, "first");

    // The exit was sent before this response, so a report for `other` is
    // already filed behind it when the response arrives.
    other.request(request::Kind::Nodes(Default::default()));
    assert_eq!(other.reported_exits(), 0);
}

#[test]
fn the_first_rank_serves_its_store_on_the_reserved_socket() {
    let directory = tempfile::tempdir().unwrap();
    let node = Node::start(&directory, "node");
    let mut engine = Engine::connect(node.address());

    // A world's two sockets, the peer channel and the store, as engine control reserves them.
    let channel = engine.reserve("node", "group", false);
    let store = engine.reserve("node", "group", false);
    let other = engine.reserve("node", "other", false);
    assert_ne!(store.address, other.address);

    // A reservation is its group's: another group's process cannot take it.
    let mut stolen = launch("node", "other", 0, 0, model::SUCCEEDS);
    stolen.inherit = vec![store.reservation];
    let refused = engine.request(request::Kind::Spawn(stolen));
    assert!(
        refused.error.contains("other"),
        "the refusal names the group: {refused:?}"
    );

    // The stand-in rank accepts one peer on the store it inherits at the number the reservation
    // reported, which its launch's world states as an engine's does, and responds to it with the
    // engine number its launch states.
    let mut args = engine_args(model::SERVES_STORE);
    args.engine = 4;
    args.world = Some(proto::config::World {
        scheduler: 4,
        channel: channel.address.clone(),
        store: store.address.clone(),
        peers: 0,
        inherited: Some(proto::config::Sockets {
            channel: channel.descriptor,
            store: store.descriptor,
        }),
    });
    let mut rank = launch("node", "group", 0, 4, model::SERVES_STORE);
    rank.launch = serde_json::to_vec(&args).unwrap();
    rank.inherit = vec![channel.reservation, store.reservation];
    engine.spawn(rank);

    // The reserved socket is already listening, so this connection waits in
    // its backlog until the rank starts and accepts it.
    let peer = TcpStream::connect(&store.address).unwrap();
    let mut served = String::new();
    std::io::BufReader::new(peer)
        .read_line(&mut served)
        .unwrap();
    assert_eq!(served, "served 4\n");
    assert_eq!(engine.exit().status, "exit status: 0");

    // The daemon passed the socket on and holds it no longer: a second launch cannot inherit
    // it.
    let mut again = launch("node", "group", 0, 5, model::SUCCEEDS);
    again.inherit = vec![store.reservation];
    let refused = engine.request(request::Kind::Spawn(again));
    assert!(
        refused.error.contains("no reservation"),
        "a reservation is inherited once: {refused:?}"
    );
}

#[test]
fn a_reservation_serves_a_launch_another_connection_sends() {
    // A worker group's client reserves a socket and launches the rank that inherits it; the two
    // are separate connections of one deployment, both served for its head, so the reservation
    // made on the first serves the launch sent on the second.
    let directory = tempfile::tempdir().unwrap();
    let node = Node::start(&directory, "node");
    let mut first = Engine::connect(node.address());
    let reserved = first.reserve("node", "group", false);

    let mut second = Engine::connect(node.address());
    let mut rank = launch("node", "group", 0, 1, model::SUCCEEDS);
    rank.inherit = vec![reserved.reservation];
    second.spawn(rank);
    assert_eq!(second.exit().status, "exit status: 0");
}

#[test]
fn a_stop_ends_every_generation_of_one_group_only() {
    let directory = tempfile::tempdir().unwrap();
    let node = Node::start(&directory, "node");
    let mut engine = Engine::connect(node.address());

    // A group's standby ranks run beside its serving ones under a later
    // generation.
    let serving = engine.start(sleeper("node", "stopped", 0, 0));
    let standby = engine.start(sleeper("node", "stopped", 0, 1));
    let kept = engine.start(sleeper("node", "kept", 0, 0));

    // The stop is responded to once the group's processes were killed and reaped.
    engine.stop("stopped");
    assert!(!serving.runs() && !standby.runs());
    assert!(kept.runs(), "a stop ended another group");
}

/// A stop that names one generation ends that launch of the group, reports
/// its exit as every launch's exit is reported, and leaves the standby
/// launched beside it running.
#[test]
fn a_stop_of_one_generation_leaves_the_groups_other_launches() {
    let directory = tempfile::tempdir().unwrap();
    let node = Node::start(&directory, "node");
    let mut engine = Engine::connect(node.address());
    let serving = engine.start(sleeper("node", "group", 0, 0));
    let standby = engine.start(sleeper("node", "group", 0, 1));

    let reply = engine.request(request::Kind::Stop(proto::process::Stop {
        group: "group".into(),
        generation: Some(0),
    }));
    assert_eq!(reply.error, "");
    assert!(!serving.runs());
    assert!(standby.runs(), "a stop of one generation ended another");

    // The update that stopped a previous epoch's engine keeps its weights on
    // this exit.
    let exit = engine.exit();
    assert_eq!(
        (exit.host.as_str(), exit.group.as_str(), exit.generation),
        ("node", "group", 0)
    );
    engine.request(request::Kind::Nodes(Default::default()));
    assert_eq!(
        engine.reported_exits(),
        0,
        "the standby's exit was reported"
    );
}

#[test]
fn an_engine_takes_its_processes_with_it() {
    let directory = tempfile::tempdir().unwrap();
    let node = Node::start(&directory, "node");

    // Two engines of one deployment, as during an epoch change, name the same
    // groups and ranks.
    let mut leaving = Engine::connect(node.address());
    let mut staying = Engine::connect(node.address());
    let left = leaving.start(sleeper("node", "group", 0, 0));
    let stayed = staying.start(sleeper("node", "group", 0, 0));

    drop(leaving);
    left.wait();
    assert!(
        stayed.runs(),
        "an engine's close ended another engine's process"
    );
    assert!(matches!(
        staying
            .request(request::Kind::Stop(proto::process::Stop {
                group: "group".into(),
                generation: None,
            }))
            .kind,
        Some(reply::Kind::Stopped(_))
    ));
    assert!(!stayed.runs());
}

#[test]
fn a_stopped_daemon_takes_its_processes_with_it() {
    let directory = tempfile::tempdir().unwrap();
    let mut node = Node::start(&directory, "node");
    let mut engine = Engine::connect(node.address());
    let process = engine.start(sleeper("node", "group", 0, 0));

    node.daemon.stop().unwrap();
    assert!(!process.runs(), "a process outlived its daemon's stop");
}

/// A daemon serves an engine in the newest version of the engine interface both windows hold,
/// which its welcome states, whether the engine's build is this one, a later one whose window
/// holds this build's newest or an earlier one of one version this build speaks; it refuses an
/// engine whose window shares no version with its own at its hello, with the typed refusal naming
/// both windows.
#[test]
fn a_daemon_serves_engines_in_the_newest_version_both_speak() {
    use proto::process::refusal::Reason;
    use proto::process::{Refusal, VersionRefusal};
    use service::Versions;

    let directory = tempfile::tempdir().unwrap();
    let node = Node::start(&directory, "node");

    let ours = proto::ENGINE_INTERFACE;
    for (offered, agreed) in [
        (ours, ours.newest()),
        (
            Versions::new(ours.newest(), ours.newest() + 1),
            ours.newest(),
        ),
        (Versions::one(ours.oldest()), ours.oldest()),
    ] {
        let (_, welcome) = Engine::hello(node.address(), offered);
        assert_eq!(
            welcome.refusal, None,
            "an engine of versions {offered} is refused"
        );
        assert_eq!(welcome.version, agreed, "an engine of versions {offered}");
    }
    for offered in [
        Versions::one(ours.oldest() - 1),
        Versions::new(ours.newest() + 1, ours.newest() + 2),
    ] {
        let (_, welcome) = Engine::hello(node.address(), offered);
        assert_eq!(
            welcome.refusal,
            Some(Refusal {
                reason: Some(Reason::Version(VersionRefusal {
                    offered: offered.oldest(),
                    spoken: ours.newest(),
                    offered_newest: offered.newest(),
                    spoken_oldest: ours.oldest(),
                })),
            }),
            "an engine of versions {offered}"
        );
    }
}

/// A daemon killed outright takes its processes with it: each follows its lifeline, whose last
/// write end the kernel closes with the daemon.
#[test]
fn a_killed_daemon_takes_its_processes_with_it() {
    let directory = tempfile::tempdir().unwrap();
    let socket = directory.path().join("process.sock");
    let mut host = std::process::Command::new(env!("CARGO_BIN_EXE_daemon-host"))
        .arg("--socket")
        .arg(&socket)
        // The host's runtime directory, which holds its GPU registration file.
        .env("XDG_RUNTIME_DIR", directory.path())
        .stdout(std::process::Stdio::piped())
        .spawn()
        .unwrap();
    // The host reports that its daemon serves.
    let mut ready = String::new();
    std::io::BufReader::new(host.stdout.take().unwrap())
        .read_line(&mut ready)
        .unwrap();
    assert_eq!(ready, "serving\n", "the daemon did not start");
    let mut engine = Engine::connect(&format!("unix:{}", socket.display()));
    let process = engine.start(sleeper("node", "group", 0, 0));

    // SIGKILL skips every exit path of the daemon's own; the kernel closes
    // the lifeline's write end with the daemon.
    host.kill().unwrap();
    host.wait().unwrap();
    process.wait();
}

/// The node ordinal by which a daemon names the GPU a launch states as `ordinal`: the ordinal
/// itself, or the entry `CUDA_VISIBLE_DEVICES` lists at it when the test's environment narrows
/// the devices and that entry is an integer. `None` when the entry names a GPU by its UUID, whose
/// node ordinal the daemon reads from the driver.
fn node_gpu(ordinal: usize) -> Option<u32> {
    match std::env::var("CUDA_VISIBLE_DEVICES") {
        Err(_) => u32::try_from(ordinal).ok(),
        Ok(visible) => visible.split(',').nth(ordinal)?.trim().parse().ok(),
    }
}

/// A GPU belongs to one deployment: on a node whose GPU an engine of one deployment runs on, a
/// second deployment's engine that names the GPU is refused before it starts, with an error that
/// names the first deployment, and starts once the first deployment's daemon ended.
#[test]
fn a_gpu_of_another_deployment_refuses_the_engine_naming_it() {
    let directory = tempfile::tempdir().unwrap();
    // Both deployments' daemons run on one node: they claim in its one registration file.
    let registration = directory.path().join("gpus");
    let start = |deployment: &str| {
        let mut options = single_node(
            "node",
            directory.path().join(format!("{deployment}.sock")),
            runtime(&directory.path().join(deployment)),
        );
        options.deployment = deployment.to_owned();
        options.gpus = registration.clone();
        crate::start(options, None).unwrap()
    };
    let on_gpus = |generation: u64, gpus: Vec<u32>| {
        let mut spawn = sleeper("node", "group", 0, generation);
        let mut args: proto::config::EngineArgs = serde_json::from_slice(&spawn.launch).unwrap();
        args.devices = gpus;
        spawn.launch = serde_json::to_vec(&args).unwrap();
        spawn
    };

    let first = start("first");
    let mut engine = Engine::connect(first.address().unwrap());
    let running = engine.start(on_gpus(1, vec![0, 1]));
    assert!(running.runs());

    let second = start("second");
    let mut other = Engine::connect(second.address().unwrap());
    let refused = other.request(request::Kind::Spawn(on_gpus(1, vec![1])));
    assert!(refused.kind.is_none(), "{refused:?}");
    assert!(
        refused.error.contains("belongs to another deployment")
            && refused.error.contains("deployment first"),
        "{}",
        refused.error
    );
    if let Some(gpu) = node_gpu(1) {
        assert!(
            refused.error.contains(&format!("GPU {gpu} ")),
            "{}",
            refused.error
        );
    }

    // The first deployment's claims end with its daemon.
    drop(engine);
    drop(first);
    let started = other.start(on_gpus(2, vec![1]));
    assert!(started.runs());
}

/// Builds a stand-in `Spawn` naming `processes` so the stand-in writes `started.<generation>`
/// beside the Unix socket once ready (after `HostHello` for host models).
fn host_launch(
    node_address: &str,
    host: &str,
    group: &str,
    rank: u32,
    generation: u64,
    model_name: &str,
) -> proto::process::Spawn {
    let mut args = engine_args(model_name);
    args.engine = generation;
    args.processes = node_address.to_owned();
    proto::process::Spawn {
        host: host.into(),
        group: group.into(),
        rank,
        generation,
        inherit: Vec::new(),
        launch: serde_json::to_vec(&args).unwrap(),
    }
}

/// Waits until the stand-in wrote `started.<generation>` in `directory`, then round-trips two
/// `Nodes` requests so the leader service loop has definitely polled the `--host-control` channel
/// and processed `HostHello`.
fn await_host_ready(directory: &std::path::Path, engine: &mut Engine, generation: u64) {
    let marker = directory.join(format!("started.{generation}"));
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(30);
    while !marker.exists() {
        assert!(
            std::time::Instant::now() < deadline,
            "stand-in never wrote {}",
            marker.display()
        );
        std::thread::sleep(std::time::Duration::from_millis(5));
    }
    engine.request(request::Kind::Nodes(Default::default()));
    engine.request(request::Kind::Nodes(Default::default()));
}

/// Same-build launches multiplex into one resident OS process over `--host-control`: a launch
/// pipelined while the first process is still awaiting `HostHello` queues in `EpochState::Spawning`
/// and shares that process once `HostHello` arrives, and a subsequent launch on the ready process
/// receives both its sealed `EngineArgs` memfd and reserved TCP store listener via `SCM_RIGHTS`.
#[test]
fn same_build_spawns_multiplex_into_one_resident_host_and_pass_reserved_sockets() {
    let directory = tempfile::tempdir().unwrap();
    let node = Node::start(&directory, "node");
    let mut engine = Engine::connect(node.address());

    // Pipeline slot 1 and slot 2 back-to-back so slot 2 exercises queued `EpochState::Spawning`.
    let req1 = engine.send(request::Kind::Spawn(host_launch(
        node.address(),
        "node",
        "group",
        0,
        1,
        model::HOST,
    )));
    let req2 = engine.send(request::Kind::Spawn(host_launch(
        node.address(),
        "node",
        "group",
        1,
        2,
        model::HOST,
    )));
    let pid1 = match engine.reply(req1).kind {
        Some(reply::Kind::Spawned(spawned)) => spawned.pid,
        other => panic!("slot 1 spawn failed: {other:?}"),
    };
    let pid2 = match engine.reply(req2).kind {
        Some(reply::Kind::Spawned(spawned)) => spawned.pid,
        other => panic!("slot 2 deferred spawn failed: {other:?}"),
    };
    assert_eq!(
        pid1, pid2,
        "same-build slots must share one resident OS PID"
    );

    // Reserve a store socket and spawn slot 3 onto the already-Ready resident host.
    let store = engine.reserve("node", "group", false);
    let mut spawn3 = host_launch(
        node.address(),
        "node",
        "group",
        0,
        3,
        model::HOST_SERVES_STORE,
    );
    spawn3.inherit = vec![store.reservation];
    let pid3 = engine.spawn(spawn3);
    assert_eq!(
        pid3, pid1,
        "slot 3 must multiplex into the same resident host"
    );

    // Connecting to slot 3's reserved store proves the listener fd crossed SCM_RIGHTS intact.
    let peer = TcpStream::connect(&store.address).unwrap();
    let mut served = String::new();
    std::io::BufReader::new(peer)
        .read_line(&mut served)
        .unwrap();
    assert_eq!(served, "served 3\n");

    for gen_id in [1, 2, 3] {
        assert_eq!(
            std::fs::read_to_string(directory.path().join(format!("started.{gen_id}"))).unwrap(),
            gen_id.to_string()
        );
    }
}

/// Stopping one generation or closing one client connection inside a shared resident host sends
/// `ToHost::StopEpoch` only for the targeted slot while keeping sibling slots and the shared OS
/// process alive; stopping the final remaining slot cleanly drains and reaps the OS process.
#[test]
fn stopping_one_slot_or_closing_its_connection_preserves_sibling_slots_in_shared_host() {
    let directory = tempfile::tempdir().unwrap();
    let node = Node::start(&directory, "node");
    let mut conn_a = Engine::connect(node.address());
    let mut conn_b = Engine::connect(node.address());

    let pid1 = conn_a.spawn(host_launch(
        node.address(),
        "node",
        "group-a",
        0,
        1,
        model::HOST,
    ));
    let host_proc = crate::support::Process::of(pid1);
    let pid2 = conn_b.spawn(host_launch(
        node.address(),
        "node",
        "group-b",
        0,
        2,
        model::HOST,
    ));
    let pid3 = conn_b.spawn(host_launch(
        node.address(),
        "node",
        "group-b",
        1,
        3,
        model::HOST,
    ));
    assert_eq!(pid1, pid2);
    assert_eq!(pid1, pid3);

    // 1. Stop only generation 2 on conn_b: slot 2 exits cleanly while the shared host keeps running.
    let stop2 = conn_b.request(request::Kind::Stop(proto::process::Stop {
        group: "group-b".into(),
        generation: Some(2),
    }));
    assert_eq!(stop2.error, "");
    assert_eq!(
        stop2.kind,
        Some(reply::Kind::Stopped(proto::process::Stopped {
            exited: vec![2],
        }))
    );
    let exit2 = conn_b.exit();
    assert_eq!(
        (exit2.generation, exit2.status.as_str()),
        (2, "exit status: 0")
    );
    assert!(
        host_proc.runs(),
        "stopping one slot must not terminate sibling slots in the resident host"
    );

    // 2. Drop conn_a: releases slot 1 via StopEpoch while slot 3 still keeps the host alive.
    drop(conn_a);
    conn_b.request(request::Kind::Nodes(Default::default()));
    conn_b.request(request::Kind::Nodes(Default::default()));
    assert!(
        host_proc.runs(),
        "closing one connection must not kill sibling slots owned by another connection"
    );
    assert_eq!(
        conn_b.reported_exits(),
        0,
        "slot 3 must not exit when conn_a closes"
    );

    // 3. Stop the final slot (generation 3): resident host exits cleanly and is reaped.
    let stop3 = conn_b.request(request::Kind::Stop(proto::process::Stop {
        group: "group-b".into(),
        generation: Some(3),
    }));
    assert_eq!(stop3.error, "");
    assert_eq!(
        stop3.kind,
        Some(reply::Kind::Stopped(proto::process::Stopped {
            exited: vec![3],
        }))
    );
    let exit3 = conn_b.exit();
    assert_eq!(
        (exit3.generation, exit3.status.as_str()),
        (3, "exit status: 0")
    );
    assert!(
        !host_proc.runs(),
        "resident host must exit and be reaped once its final slot stops"
    );
}

/// If a resident host declines `SpawnEpoch` with `"host is exiting"` (last-slot exit race),
/// `Supervisor` restores the launch's reserved listener sockets and seamlessly starts a fresh OS
/// host process that inherits them.
#[test]
fn last_slot_exit_race_falls_back_to_fresh_host_and_preserves_reserved_socket() {
    let directory = tempfile::tempdir().unwrap();
    let node = Node::start(&directory, "node");
    let mut engine = Engine::connect(node.address());

    let pid1 = engine.spawn(host_launch(
        node.address(),
        "node",
        "group",
        0,
        1,
        model::HOST_EXITING_RACE,
    ));
    await_host_ready(directory.path(), &mut engine, 1);

    let store = engine.reserve("node", "group", false);
    let mut args2 = engine_args(model::HOST_SERVES_STORE);
    args2.engine = 2;
    args2.processes = node.address().to_owned();
    args2.world = Some(proto::config::World {
        scheduler: 2,
        channel: store.address.clone(),
        store: store.address.clone(),
        peers: 0,
        inherited: Some(proto::config::Sockets {
            channel: store.descriptor,
            store: store.descriptor,
        }),
    });
    let spawn2 = proto::process::Spawn {
        host: "node".into(),
        group: "group".into(),
        rank: 0,
        generation: 2,
        inherit: vec![store.reservation],
        launch: serde_json::to_vec(&args2).unwrap(),
    };

    // Host 1 declines with "host is exiting"; Supervisor transparently restores `store` and
    // starts a fresh OS host process for slot 2.
    let pid2 = engine.spawn(spawn2);
    assert_ne!(
        pid2, pid1,
        "declined SpawnEpoch must fall back to a fresh OS host process"
    );

    let peer = TcpStream::connect(&store.address).unwrap();
    let mut served = String::new();
    std::io::BufReader::new(peer)
        .read_line(&mut served)
        .unwrap();
    assert_eq!(served, "served 2\n");
}

/// When one slot inside a multi-slot resident host suffers a sticky GPU fault and the host exits,
/// `Supervisor` deregisters the dead host, fans out `Exit` reports carrying the hard GPU fault
/// reason to EVERY connection hosting a slot in that process, unblocks `Stop` immediately, and
/// launches subsequent relaunches inside a fresh OS host process.
#[test]
fn shared_host_sticky_fault_fans_out_exits_to_every_connection_and_relaunches_fresh_host() {
    let directory = tempfile::tempdir().unwrap();
    let node = Node::start(&directory, "node");
    let mut conn_a = Engine::connect(node.address());
    let mut conn_b = Engine::connect(node.address());
    let mut conn_c = Engine::connect(node.address());

    let pid1 = conn_a.spawn(host_launch(
        node.address(),
        "node",
        "replica-a",
        0,
        1,
        model::HOST,
    ));
    let dead_host = crate::support::Process::of(pid1);
    let pid2 = conn_b.spawn(host_launch(
        node.address(),
        "node",
        "replica-b",
        0,
        2,
        model::HOST,
    ));
    assert_eq!(pid1, pid2);

    // Slot 3 multiplexes onto the same host and immediately triggers a sticky CUDA fault.
    let pid3 = conn_c.spawn(host_launch(
        node.address(),
        "node",
        "replica-c",
        0,
        3,
        model::HOST_STICKY_FAULT,
    ));
    assert_eq!(pid3, pid1);

    // Every connection receives an Exit report naming its own slot and carrying the sticky fault.
    let exit_a = conn_a.exit();
    let exit_b = conn_b.exit();
    let exit_c = conn_c.exit();
    assert_eq!((exit_a.group.as_str(), exit_a.generation), ("replica-a", 1));
    assert_eq!((exit_b.group.as_str(), exit_b.generation), ("replica-b", 2));
    assert_eq!((exit_c.group.as_str(), exit_c.generation), ("replica-c", 3));
    for exit in [&exit_a, &exit_b, &exit_c] {
        assert!(
            exit.reason.contains("CUDA_ERROR_ILLEGAL_ADDRESS"),
            "expected sticky CUDA fault reason on fanned-out exit: {exit:?}"
        );
    }
    dead_host.wait();

    // `Stop` (as `EngineClient::stop_process` sends on EOF) succeeds immediately on dead slots.
    let stop_a = conn_a.request(request::Kind::Stop(proto::process::Stop {
        group: "replica-a".into(),
        generation: Some(1),
    }));
    assert_eq!(stop_a.error, "");

    // Relaunching after the crash starts a brand-new OS host process and multiplexes onto it.
    let pid4 = conn_a.spawn(host_launch(
        node.address(),
        "node",
        "replica-a",
        0,
        4,
        model::HOST,
    ));
    assert_ne!(pid4, pid1, "relaunch must start a fresh OS host process");
    let pid5 = conn_b.spawn(host_launch(
        node.address(),
        "node",
        "replica-b",
        0,
        5,
        model::HOST,
    ));
    assert_eq!(
        pid5, pid4,
        "subsequent relaunched slots must multiplex into the new resident host"
    );
}

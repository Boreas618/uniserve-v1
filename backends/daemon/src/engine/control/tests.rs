use super::*;

/// A launch places the scheduler node's process on the engine host's devices, as the
/// deployment's ranks name them, with the interfaces the leader states and none it does not.
#[test]
fn a_launch_places_the_process_on_the_engine_hosts_devices() {
    let mut options = crate::test_support::default_config();
    options.checkpoint.model = Some("model".to_owned());
    options.placement.hosts = vec!["host-0".to_owned()];
    options.placement.tensor_parallel_size = std::num::NonZeroUsize::new(2).unwrap();
    options.placement.device.devices = vec![6, 7];
    let args = EngineArgs::new(
        crate::config::engine_config(&options).expect("the configuration resolves"),
    );
    let interfaces = LaunchEndpoints {
        deployment: "",
        requests: "",
        processes: "",
    };

    let [placed] = place_world(args, &[1], &interfaces)
        .expect("the process places")
        .try_into()
        .expect("one host, one process");
    assert_eq!(placed.devices, vec![6, 7]);
    assert_eq!(placed.host, "host-0");
    assert_eq!(placed.engine, 1);
    // A new epoch takes its first engine's number.
    assert_eq!(placed.epoch, 1);
    assert_eq!((placed.rank, placed.world_size), (0, 2));
    assert!(placed.scheduler_node);
    assert!(placed.world.is_none());
    assert!(placed.requests.is_empty() && placed.processes.is_empty());
}

/// A worker group whose ranks spread over two hosts has one engine per host, the engine
/// host's first and holding rank 0, each with its own run of the group's ranks.
#[test]
fn a_group_over_two_hosts_is_one_process_per_host() {
    let mut options = crate::test_support::default_config();
    options.checkpoint.model = Some("model".to_owned());
    options.placement.hosts = vec!["host-0".to_owned()];
    options.placement.tensor_parallel_size = std::num::NonZeroUsize::new(4).unwrap();
    options.placement.device.worker_hosts = vec!["host-1".to_owned()];
    let config = crate::config::engine_config(&options).expect("the configuration resolves");
    let hosts = world_hosts(&config).expect("the hosts of the group");
    assert_eq!(
        hosts,
        vec![
            HostRanks {
                host: "host-0".to_owned(),
                first: 0,
                devices: vec![0, 1],
            },
            HostRanks {
                host: "host-1".to_owned(),
                first: 2,
                devices: vec![0, 1],
            },
        ]
    );
}

/// A worker group `id` of `role` whose ranks are `ranks`, each a host and a GPU of it, in rank
/// order.
fn group(
    id: &str,
    role: proto::config::WorkerGroupRole,
    ranks: &[(&str, u32)],
) -> proto::config::WorkerGroupConfig {
    proto::config::WorkerGroupConfig {
        id: proto::config::WorkerGroupId(id.to_owned()),
        role,
        copies: 1,
        ranks: ranks
            .iter()
            .map(|&(host, device)| proto::config::WorkerRank {
                host: host.to_owned(),
                device: proto::config::DeviceKind::Cuda.rank_device(device),
            })
            .collect(),
        blocks: BTreeMap::new(),
        queue_depth: 2,
        mem_fraction_static: None,
    }
}

/// The launches of a deployment of the worker groups `groups`, whose hosts are `host-0`, the
/// engine host, and `host-1`: one engine per host, numbered 1 and 2, with each launch's host,
/// first rank, devices, world size, whether it is the scheduler node, and epoch.
fn two_host_launches(
    groups: Vec<proto::config::WorkerGroupConfig>,
) -> Vec<(String, u32, Vec<u32>, u32, bool, u64)> {
    let mut options = crate::test_support::default_config();
    options.checkpoint.model = Some("model".to_owned());
    options.placement.hosts = vec!["host-0".to_owned()];
    let mut config = crate::config::engine_config(&options).expect("the configuration resolves");
    config.parallel.worker_groups = groups;
    let args = EngineArgs::new(config);
    let interfaces = LaunchEndpoints {
        deployment: "",
        requests: "",
        processes: "",
    };

    place_world(args, &[1, 2], &interfaces)
        .expect("the world places")
        .into_iter()
        .map(|launch| {
            (
                launch.host,
                launch.rank,
                launch.devices,
                launch.world_size,
                launch.scheduler_node,
                launch.epoch,
            )
        })
        .collect()
}

/// Each host of a two-host deployment runs one engine from the first deployment rank it holds,
/// on the devices of its ranks, in a world of every rank of the deployment; the engine host's
/// is the scheduler node, and every engine is in the epoch of the first. A host's ranks may lie
/// on either side of another host's.
#[test]
fn each_host_of_a_two_host_deployment_starts_from_its_first_rank_in_a_world_of_every_rank() {
    use proto::config::WorkerGroupRole::{Experts, Model};

    // Two groups, each with a replica on each host's four devices: the first group's ranks
    // are 0-3 (`host-0`) and 4-7 (`host-1`), the second group's ranks 8-11 and 12-15.
    let spread = |id| {
        let ranks: Vec<(&str, u32)> = ["host-0", "host-1"]
            .into_iter()
            .flat_map(|host| (0..4).map(move |device| (host, device)))
            .collect();
        group(id, Model, &ranks)
    };
    assert_eq!(
        two_host_launches(vec![spread("first"), spread("second")]),
        vec![
            ("host-0".to_owned(), 0, vec![0, 1, 2, 3], 16, true, 1),
            ("host-1".to_owned(), 4, vec![0, 1, 2, 3], 16, false, 1),
        ]
    );

    // A model group on `host-0` (ranks 0 and 1) and its expert group on `host-1` (ranks 2
    // and 3).
    assert_eq!(
        two_host_launches(vec![
            group("model", Model, &[("host-0", 0), ("host-0", 1)]),
            group("experts", Experts, &[("host-1", 0), ("host-1", 1)]),
        ]),
        vec![
            ("host-0".to_owned(), 0, vec![0, 1], 4, true, 1),
            ("host-1".to_owned(), 2, vec![0, 1], 4, false, 1),
        ]
    );
}

/// A leader that began to lead several nodes in this image, its process socket now on its
/// network address, serves its request socket there for the engines it starts on any node,
/// and still takes the dial of each engine the previous image told to dial the Unix request
/// socket it passed on.
#[test]
fn a_control_resumed_beside_a_network_process_socket_takes_dials_at_both_request_sockets() {
    let directory = tempfile::tempdir().unwrap();
    let passed = service::Endpoint::unix(directory.path().join("requests.sock"));
    let mut fds = service::FdTable::new();
    let snap =
        service::Checkpointable::checkpoint(Listener::bind(&passed).unwrap(), &mut fds).unwrap();
    let control = EngineControl::restore(
        snap,
        &mut fds,
        "127.0.0.1:9".to_owned(),
        "leader".to_owned(),
        "model".to_owned(),
        &service::Inheritance::owned(),
    )
    .unwrap();
    let started: service::Endpoint = control.request_address().parse().unwrap();
    assert!(
        matches!(&started, service::Endpoint::Tcp { host, .. } if host == "127.0.0.1"),
        "the engines this control starts dial {started}"
    );

    let dial = |endpoint: &service::Endpoint, engine: u64| {
        let mut connection = Connection::connect(endpoint).unwrap();
        connection
            .deliver(&wire::Hello {
                oldest: proto::ENGINE_INTERFACE.oldest(),
                newest: proto::ENGINE_INTERFACE.newest(),
                build: String::new(),
                engine,
                interface: proto::process::Interface::Requests as i32,
                abi_identity: String::new(),
            })
            .unwrap();
        connection
    };
    let _adopted = dial(&passed, 5);
    let _new = dial(&started, 6);
    for engine in [6, 5] {
        let (_, _, hello) = control.accept(engine, Exits::Unreported, None).unwrap();
        assert_eq!(hello.engine, engine);
    }
}

/// An epoch update's target starts from a launch that states its own launch generation, the
/// epoch and the daemon's interfaces; one that names the engine it
/// succeeds starts parked, and one that names none serves.
#[test]
fn a_targets_launch_states_its_generation_and_whether_it_parks() {
    let directory = tempfile::tempdir().unwrap();
    let control = EngineControl::new(
        &directory.path().join("requests.sock"),
        service::Endpoint::unix(directory.path().join("processes.sock")).to_string(),
        "host-0".into(),
        "model".into(),
    )
    .unwrap();
    let mut options = crate::test_support::default_config();
    options.checkpoint.model = Some("model".to_owned());
    options.checkpoint.served_model_name = Some("model".to_owned());
    options.placement.hosts = vec!["host-0".to_owned()];
    options.placement.device.devices = vec![0];
    let mut args = EngineArgs::new(
        crate::config::engine_config(&options).expect("the configuration resolves"),
    );
    args.epoch = 3;

    let world = control.target_world(&args, &[9]).unwrap();
    let (launch, inherit) = &world[0];
    assert_eq!(world.len(), 1);
    assert!(inherit.is_empty(), "a world of one host reserves nothing");
    assert_eq!(launch.engine, 9);
    assert_eq!(launch.epoch, 3);
    assert_eq!(
        launch.processes,
        service::Endpoint::unix(directory.path().join("processes.sock")).to_string()
    );
    assert_eq!(launch.requests, control.request_address());
    assert_eq!(launch.world_size, 1);
    assert!(!launch.parked());

    args.predecessor = Some(wire::Predecessor {
        epoch: 3,
        ..Default::default()
    });
    let parked = control.target_world(&args, &[10]).unwrap();
    assert!(parked[0].0.parked());
    assert_eq!(parked[0].0.epoch, 3);
    assert!(
        control.target_world(&args, &[11, 12]).is_err(),
        "one number for each host of the world"
    );
}

/// Every independent replica of an epoch is launched in the epoch's one number, whichever
/// engine number its process gets: the replicas' storages, claims and buffer pool sessions
/// are the epoch's, and the next epoch's number lies above all of them.
#[test]
fn every_replica_of_an_epoch_is_launched_in_its_number() {
    let directory = tempfile::tempdir().unwrap();
    let control = EngineControl::new(
        &directory.path().join("requests.sock"),
        service::Endpoint::unix(directory.path().join("processes.sock")).to_string(),
        "host-0".into(),
        "model".into(),
    )
    .unwrap();
    let mut options = crate::test_support::default_config();
    options.checkpoint.model = Some("model".to_owned());
    options.checkpoint.served_model_name = Some("model".to_owned());
    options.placement.hosts = vec!["host-0".to_owned()];
    options.placement.data_parallel_size = std::num::NonZeroUsize::new(2).unwrap();
    options.placement.device.devices = vec![0, 1];
    let config = crate::config::engine_config(&options).expect("the configuration resolves");

    // The deployment's first epoch is numbered as its first engine is.
    let epoch = control.next_engine();
    let launches: Vec<EngineArgs> = config
        .parallel
        .worker_groups
        .iter()
        .enumerate()
        .map(|(ordinal, group)| {
            let mut replica = config.clone();
            replica.parallel.data_parallel_size = std::num::NonZeroUsize::MIN;
            replica.parallel.worker_groups = vec![group.clone()];
            let mut args = EngineArgs::new(replica);
            args.epoch = epoch;
            args.replica = ordinal as u32;
            args
        })
        .collect();
    assert_eq!(launches.len(), 2, "two independent replicas");
    let placed: Vec<EngineArgs> = launches
        .iter()
        .zip([epoch, epoch + 1])
        .map(|(args, engine)| control.target_world(args, &[engine]).unwrap()[0].0.clone())
        .collect();
    let epochs: Vec<u64> = placed.iter().map(|launch| launch.epoch).collect();
    assert_eq!(epochs, vec![epoch, epoch]);
    let groups: Vec<Vec<&str>> = placed
        .iter()
        .map(|launch| {
            let groups = &launch.engine_config.parallel.worker_groups;
            groups.iter().map(|group| group.id.0.as_str()).collect()
        })
        .collect();
    assert_eq!(groups, vec![vec!["model-0"], vec!["model-1"]]);
}

/// A handoff's control connection whose accepted side is gone closed with the
/// previous's service, and that is the previous image leaving, not an engine exit:
/// the next image waits for the engine's own dial instead of refusing the adoption.
#[test]
fn a_closed_control_connection_is_not_an_engine_exit() {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("processes.sock");
    let endpoint = service::Endpoint::unix(&path);
    let listener = Listener::bind(&endpoint).unwrap();
    // The previous image's client end, whose accepted side closed with its service.
    let mut control = Connection::connect(&endpoint).unwrap();
    drop(listener.try_accept().expect("the accepted connection"));
    drop(listener);

    // The close reaches this end once no process holds the accepted side's socket, and a
    // child another thread of this process is spawning holds a copy until it starts its
    // program: wait for the close, as the adopting daemon's wait does, rather than look once.
    let closed = control.recv_next::<process::Downstream>();
    assert_eq!(
        closed.map(drop).map_err(|error| error.kind()),
        Err(std::io::ErrorKind::UnexpectedEof)
    );
    assert!(
        !still_serving(&mut control).expect("a closed connection is not an engine exit"),
        "a closed control connection reports that the daemon's own client is gone"
    );
}

/// Cold-start (`await_started`), update-target join (`EngineControl::join_target`), and
/// hot-restart adoption (`EngineControl::adopt`) must preserve the `SCM_RIGHTS`
/// `service::AtomicPage` descriptors carried beside the engine's initial `State` frame and
/// deliver `Stats::LivePages` immediately so real-time `/metrics` counters work from step 1 of
/// epoch 1 without waiting for a later `State`.
#[test]
fn cold_start_update_start_and_adopt_preserve_initial_live_atomic_pages() {
    use std::os::unix::net::UnixStream;
    use std::sync::Arc;
    use std::sync::atomic::Ordering;

    use crate::engine::protocol::Stats;
    use proto::report::live;
    use proto::request::wire::{self, from_engine};
    use service::AtomicPage;

    let state_frame = |state: wire::EngineState, schedulers: u32| wire::FromEngine {
        kind: Some(from_engine::Kind::State(wire::State {
            state: state as i32,
            info: Some(wire::EngineInfo {
                limits: Some(wire::GenerationLimits::default()),
                schedulers,
                capacity: Some(wire::BatchCapacity::default()),
                segments: Vec::new(),
                prefix_seeds: Vec::new(),
                stats_period_ms: 1000,
                host_responses: Vec::new(),
                precopy: None,
            }),
            error: String::new(),
            stage: String::new(),
            fault: None,
        })),
    };

    // 1. Cold-start path (`await_started`, `parked = false`): engine sends `State(Serving)` once
    //    with its scheduler's `AtomicPage` FD, then `EngineClient::with_initial` must deliver
    //    `Stats::LivePages` immediately with zero follow-up `State` frames.
    let (daemon_sock, engine_sock) = UnixStream::pair().unwrap();
    let reader = Connection::new(daemon_sock).unwrap();
    let writer = reader.writer().unwrap();
    let mut engine_link = Connection::new(engine_sock).unwrap();
    let (ctrl_a, _ctrl_b) = UnixStream::pair().unwrap();
    let mut controls = vec![Connection::new(ctrl_a).unwrap()];
    let cold_page = AtomicPage::create(live::SLOTS).unwrap();
    let cold_fd = cold_page.descriptor().unwrap();
    engine_link
        .send_with(&state_frame(wire::EngineState::Serving, 1), &[cold_fd])
        .unwrap();
    engine_link.flush().unwrap();

    let mut links = vec![(reader, writer)];
    let mut options = crate::test_support::default_config();
    options.checkpoint.model = Some("model".to_owned());
    let launch = EngineArgs::new(crate::config::engine_config(&options).unwrap());
    let mut ready = await_started(&mut links, &mut controls, &[launch], false).unwrap();
    assert_eq!(ready.len(), 1);
    let cold_ready = ready.pop().unwrap();
    assert_eq!(cold_ready.state, EngineState::Serving);
    assert_eq!(cold_ready.live_pages.len(), 1);

    let (pages_tx, pages_rx) = std::sync::mpsc::channel();
    let pages_tx = std::sync::Mutex::new(pages_tx);
    let (reader, writer) = links.pop().unwrap();
    let dir = tempfile::tempdir().unwrap();
    let process = EngineProcess {
        engine: 1,
        processes: ProcessSocket {
            endpoint: service::Endpoint::unix(dir.path().join("proc.sock")),
            deployment: "test".to_owned(),
            window: crate::supervision::VersionWindow::new(),
        },
        control: None,
    };
    let _client = EngineClient::with_initial(
        reader,
        writer,
        1,
        cold_ready,
        Box::new(move |report| {
            if let Stats::LivePages { pages, .. } = report {
                let _ = service::lock(&pages_tx).send(pages);
            }
        }),
        process,
    )
    .unwrap();
    let attached = pages_rx
        .recv_timeout(std::time::Duration::from_secs(5))
        .expect("cold-start EngineClient::with_initial must deliver Stats::LivePages");
    assert_eq!(attached.len(), 1);
    cold_page.fetch_add(live::GENERATION_TOKENS, 123, Ordering::Release);
    cold_page.fetch_add(live::SPEC_VERIFY_COMMITTED_TOKENS, 45, Ordering::Release);
    assert_eq!(
        attached[0].load(live::GENERATION_TOKENS, Ordering::Acquire),
        123
    );
    assert_eq!(
        attached[0].load(live::SPEC_VERIFY_COMMITTED_TOKENS, Ordering::Acquire),
        45
    );
    drop(engine_link);
    drop(_client);

    // 2. Update-target start path (`EngineControl::join_target`): preserves multiple scheduler
    //    `AtomicPage` FDs even on initial `State(Parked)`.
    let request_sock = dir.path().join("requests.sock");
    let proc_sock = service::Endpoint::unix(dir.path().join("proc2.sock")).to_string();
    let control = EngineControl::new(
        &request_sock,
        proc_sock,
        "localhost".to_owned(),
        "test".to_owned(),
    )
    .unwrap();
    let p0 = Arc::new(AtomicPage::create(live::SLOTS).unwrap());
    let p1 = Arc::new(AtomicPage::create(live::SLOTS).unwrap());
    let p0_sender = Arc::clone(&p0);
    let p1_sender = Arc::clone(&p1);
    let endpoint = service::Endpoint::unix(&request_sock);
    let join_endpoint = endpoint.clone();
    let join_sender = std::thread::spawn(move || {
        let mut conn = Connection::connect(&join_endpoint).unwrap();
        conn.deliver(&wire::Hello {
            oldest: proto::ENGINE_INTERFACE.oldest(),
            newest: proto::ENGINE_INTERFACE.newest(),
            build: proto::BUILD.to_owned(),
            engine: 2,
            abi_identity: String::new(),
            ..wire::Hello::default()
        })
        .unwrap();
        let welcome: wire::Welcome = conn.recv_next().unwrap();
        assert!(welcome.refusal.is_none());
        let fds = [
            p0_sender.descriptor().unwrap(),
            p1_sender.descriptor().unwrap(),
        ];
        conn.send_with(&state_frame(wire::EngineState::Parked, 2), &fds)
            .unwrap();
        conn.flush().unwrap();
        conn
    });
    let (join_pages_tx, join_pages_rx) = std::sync::mpsc::channel();
    let join_pages_tx = std::sync::Mutex::new(join_pages_tx);
    let (_abandon, abandoned) = Cancel::new().unwrap();
    let joined = control
        .join_target(
            &[("localhost".to_owned(), 2)],
            2,
            Box::new(move |report| {
                if let Stats::LivePages { pages, .. } = report {
                    let _ = service::lock(&join_pages_tx).send(pages);
                }
            }),
            &abandoned,
            std::time::Duration::from_secs(5),
        )
        .unwrap();
    let _join_conn = join_sender.join().unwrap();
    assert_eq!(joined.state(), EngineState::Parked);
    let joined_pages = join_pages_rx
        .recv_timeout(std::time::Duration::from_secs(5))
        .expect("update-target join_target must deliver Stats::LivePages");
    assert_eq!(joined_pages.len(), 2);
    p0.fetch_add(live::SPEC_VERIFY_COMMITTED_TOKENS, 11, Ordering::Release);
    p1.fetch_add(live::SPEC_VERIFY_COMMITTED_TOKENS, 22, Ordering::Release);
    assert_eq!(
        joined_pages[0].load(live::SPEC_VERIFY_COMMITTED_TOKENS, Ordering::Acquire),
        11
    );
    assert_eq!(
        joined_pages[1].load(live::SPEC_VERIFY_COMMITTED_TOKENS, Ordering::Acquire),
        22
    );
    drop(_join_conn);
    drop(joined);

    // 3. Hot-restart adoption path (`EngineControl::adopt`): preserves the `AtomicPage` FD
    //    carried beside the attaching engine's `State(Serving)` frame.
    let adopt_page = Arc::new(AtomicPage::create(live::SLOTS).unwrap());
    let adopt_page_sender = Arc::clone(&adopt_page);
    let sender = std::thread::spawn(move || {
        let mut conn = Connection::connect(&endpoint).unwrap();
        conn.deliver(&wire::Hello {
            oldest: proto::ENGINE_INTERFACE.oldest(),
            newest: proto::ENGINE_INTERFACE.newest(),
            build: proto::BUILD.to_owned(),
            engine: 9,
            abi_identity: String::new(),
            ..wire::Hello::default()
        })
        .unwrap();
        let welcome: wire::Welcome = conn.recv_next().unwrap();
        assert!(welcome.refusal.is_none());
        let fd = adopt_page_sender.descriptor().unwrap();
        conn.send_with(&state_frame(wire::EngineState::Serving, 1), &[fd])
            .unwrap();
        conn.flush().unwrap();
        conn
    });
    let (adopt_tx, adopt_rx) = std::sync::mpsc::channel();
    let adopt_tx = std::sync::Mutex::new(adopt_tx);
    let adopted = control
        .adopt(
            9,
            1,
            None,
            Box::new(move |report| {
                if let Stats::LivePages { pages, .. } = report {
                    let _ = service::lock(&adopt_tx).send(pages);
                }
            }),
            None,
        )
        .unwrap();
    let _conn = sender.join().unwrap();
    let adopted_pages = adopt_rx
        .recv_timeout(std::time::Duration::from_secs(5))
        .expect("adopt must deliver Stats::LivePages from initial State frame");
    assert_eq!(adopted_pages.len(), 1);
    adopt_page.fetch_add(live::SPEC_VERIFY_COMMITTED_TOKENS, 88, Ordering::Release);
    assert_eq!(
        adopted_pages[0].load(live::SPEC_VERIFY_COMMITTED_TOKENS, Ordering::Acquire),
        88
    );
    drop(adopted);
}

/// Verifies unified `EngineControl::join_target` fail-fast, cancellation, and dial-timeout bounds:
/// 1. In a 2-host target world `[("host-0", 40), ("host-1", 41)]`, if host-0 dials and reports
///    `Failed` before host-1 ever dials, `join_target` fails immediately with host-0's reason;
/// 2. Cancelling `abandoned` while an already-welcomed engine is in `Starting` unblocks
///    `join_target` immediately without leaking the blocking thread;
/// 3. An engine that never dials within `progress_bound` fails with a clear dial-timeout error.
#[test]
fn join_target_fails_fast_when_first_host_fails_before_second_host_dials_and_on_abandon() {
    use std::sync::Arc;
    use std::time::Duration;

    use proto::request::wire::{self, from_engine};

    let dir = tempfile::tempdir().unwrap();
    let request_sock = dir.path().join("requests.sock");
    let proc_sock = service::Endpoint::unix(dir.path().join("proc.sock")).to_string();
    let control = Arc::new(
        EngineControl::new(
            &request_sock,
            proc_sock,
            "host-0".to_owned(),
            "test".to_owned(),
        )
        .unwrap(),
    );
    let endpoint = service::Endpoint::unix(&request_sock);

    // 1. Host-0 fails before host-1 ever dials.
    let (_abandon1, abandoned1) = Cancel::new().unwrap();
    let ep1 = endpoint.clone();
    let host0 = std::thread::spawn(move || {
        let mut conn = Connection::connect(&ep1).unwrap();
        conn.deliver(&wire::Hello {
            oldest: proto::ENGINE_INTERFACE.oldest(),
            newest: proto::ENGINE_INTERFACE.newest(),
            build: proto::BUILD.to_owned(),
            engine: 40,
            abi_identity: String::new(),
            ..wire::Hello::default()
        })
        .unwrap();
        let welcome: wire::Welcome = conn.recv_next().unwrap();
        assert!(welcome.refusal.is_none());
        conn.deliver(&wire::FromEngine {
            kind: Some(from_engine::Kind::State(wire::State {
                state: wire::EngineState::Failed as i32,
                info: None,
                error: "host-0 GPU init failed".to_owned(),
                stage: String::new(),
                fault: None,
            })),
        })
        .unwrap();
    });
    let (res1_tx, res1_rx) = std::sync::mpsc::channel();
    let ctrl1 = Arc::clone(&control);
    let join1 = std::thread::spawn(move || {
        let res = ctrl1
            .join_target(
                &[("host-0".to_owned(), 40), ("host-1".to_owned(), 41)],
                2,
                Box::new(|_| {}),
                &abandoned1,
                Duration::from_secs(30),
            )
            .map(drop);
        let _ = res1_tx.send(res);
    });
    let err1 = res1_rx
        .recv_timeout(Duration::from_secs(2))
        .expect("join_target must fail fast when host-0 fails before host-1 dials")
        .expect_err("host-0 failure must return Err");
    assert!(
        format!("{err1:#}").contains("host-0 GPU init failed"),
        "{err1:#}"
    );
    host0.join().unwrap();
    join1.join().unwrap();

    // 2. Cancelling `abandoned` mid-`Starting` wakes `join_target` immediately.
    let (abandon2, abandoned2) = Cancel::new().unwrap();
    let (started_tx, started_rx) = std::sync::mpsc::channel::<()>();
    let (release_tx, release_rx) = std::sync::mpsc::channel::<()>();
    let ep2 = endpoint.clone();
    let silent_engine = std::thread::spawn(move || {
        let mut conn = Connection::connect(&ep2).unwrap();
        conn.deliver(&wire::Hello {
            oldest: proto::ENGINE_INTERFACE.oldest(),
            newest: proto::ENGINE_INTERFACE.newest(),
            build: proto::BUILD.to_owned(),
            engine: 42,
            abi_identity: String::new(),
            ..wire::Hello::default()
        })
        .unwrap();
        let welcome: wire::Welcome = conn.recv_next().unwrap();
        assert!(welcome.refusal.is_none());
        conn.deliver(&wire::FromEngine {
            kind: Some(from_engine::Kind::State(wire::State {
                state: wire::EngineState::Starting as i32,
                info: None,
                error: String::new(),
                stage: "warming_up".to_owned(),
                fault: None,
            })),
        })
        .unwrap();
        let _ = started_tx.send(());
        let _ = release_rx.recv();
        drop(conn);
    });
    let (res2_tx, res2_rx) = std::sync::mpsc::channel();
    let ctrl2 = Arc::clone(&control);
    let join2 = std::thread::spawn(move || {
        let res = ctrl2
            .join_target(
                &[("host-0".to_owned(), 42)],
                3,
                Box::new(|_| {}),
                &abandoned2,
                Duration::from_secs(30),
            )
            .map(drop);
        let _ = res2_tx.send(res);
    });
    started_rx.recv_timeout(Duration::from_secs(2)).unwrap();
    abandon2.cancel();
    let err2 = res2_rx
        .recv_timeout(Duration::from_secs(2))
        .expect("join_target must wake immediately on abandon during Starting")
        .expect_err("abandoned join_target must fail");
    assert!(format!("{err2:#}").contains("abandoned"), "{err2:#}");
    let _ = release_tx.send(());
    silent_engine.join().unwrap();
    join2.join().unwrap();

    // 3. Engine that never dials fails once `progress_bound` passes.
    let (_abandon3, abandoned3) = Cancel::new().unwrap();
    let err3 = control
        .join_target(
            &[("host-2".to_owned(), 43)],
            4,
            Box::new(|_| {}),
            &abandoned3,
            Duration::from_millis(120),
        )
        .map(drop)
        .expect_err("missing engine dial must time out");
    let text3 = format!("{err3:#}");
    assert!(
        text3.contains("did not connect") && text3.contains("host-2") && text3.contains("43"),
        "{text3}"
    );
}

/// Verifies `world_stats_sinks` preserves GPU memory, weight-load, and conformance reports from
/// all hosts `0..N` with distinct `host` labels, and emits `Stats::Ended` exactly once after the
/// final host closes (including when a peer sink is dropped without an explicit `Ended` event).
#[test]
fn world_stats_sinks_forwards_all_hosts_with_host_tag_and_emits_ended_once() {
    use std::sync::{Arc, Mutex};

    use proto::request::wire;

    use crate::engine::protocol::Stats;

    let seen: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
    let capture = Arc::clone(&seen);
    let sink: StatsSink = Box::new(move |report| {
        let tag = match report {
            Stats::Memory { epoch, host, .. } => format!("mem:{epoch}:{host}"),
            Stats::Weights { epoch, host, .. } => format!("weights:{epoch}:{host}"),
            Stats::Conformance { epoch, host, .. } => format!("conf:{epoch}:{host}"),
            Stats::Ended { epoch } => format!("ended:{epoch}"),
            _ => "other".to_owned(),
        };
        service::lock(&capture).push(tag);
    });

    let mut sinks = world_stats_sinks(sink, &["node-0", "node-1"]).into_iter();
    let s0 = sinks.next().unwrap();
    let s1 = sinks.next().unwrap();

    s0(Stats::Memory {
        epoch: 7,
        host: String::new(),
        devices: vec![wire::DeviceMemory {
            device: 0,
            budget: 100,
            pools: Vec::new(),
        }],
    });
    s1(Stats::Memory {
        epoch: 7,
        host: String::new(),
        devices: vec![wire::DeviceMemory {
            device: 0,
            budget: 200,
            pools: Vec::new(),
        }],
    });
    s1(Stats::Weights {
        epoch: 7,
        host: String::new(),
        ranks: vec![wire::WeightLoad {
            rank: 4,
            device: 0,
            checkpoint_bytes: 512,
            derived_bytes: 0,
            published: 0,
        }],
    });
    s1(Stats::Conformance {
        epoch: 7,
        host: String::new(),
        checked: vec![wire::Conformance {
            checker: "device_model".to_owned(),
            inputs: 10,
            refusals: 0,
            refused: Vec::new(),
        }],
    });

    // First node closing must NOT fire `Stats::Ended` while peer `node-1` is still live.
    s0(Stats::Ended { epoch: 7 });
    assert_eq!(
        *service::lock(&seen),
        vec![
            "mem:7:node-0",
            "mem:7:node-1",
            "weights:7:node-1",
            "conf:7:node-1",
        ]
    );

    // Dropping the second sink without an explicit `Stats::Ended` still triggers exactly one
    // terminal `Stats::Ended` carrying the last observed epoch.
    drop(s0);
    drop(s1);
    assert_eq!(
        *service::lock(&seen),
        vec![
            "mem:7:node-0",
            "mem:7:node-1",
            "weights:7:node-1",
            "conf:7:node-1",
            "ended:7",
        ]
    );
}

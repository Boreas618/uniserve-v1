use super::*;
use crate::config::Config;

/// A launch places the scheduler node's process on the engine host's devices, as the
/// deployment's ranks name them, with the interfaces the leader states and none it does not.
#[test]
fn a_launch_places_the_process_on_the_engine_hosts_devices() {
    let mut options = Config::default();
    options.checkpoint.model = Some("model".to_owned());
    options.placement.hosts = vec!["host-0".to_owned()];
    options.placement.tensor_parallel_size = std::num::NonZeroUsize::new(2).unwrap();
    options.placement.device.devices = vec![6, 7];
    let args = EngineArgs::new(
        crate::config::engine_config(&options).expect("the configuration resolves"),
    );
    let interfaces = Interfaces {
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
    let mut options = Config::default();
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
    let mut options = Config::default();
    options.checkpoint.model = Some("model".to_owned());
    options.placement.hosts = vec!["host-0".to_owned()];
    let mut config = crate::config::engine_config(&options).expect("the configuration resolves");
    config.parallel.worker_groups = groups;
    let args = EngineArgs::new(config);
    let interfaces = Interfaces {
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
    let mut options = Config::default();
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
    let mut options = Config::default();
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

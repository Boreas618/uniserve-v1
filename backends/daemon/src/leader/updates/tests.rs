use super::*;

/// A package of source digest `digest` whose path package `kernels` holds one kernel source
/// of digest `kernel`.
fn package(digest: &str, kernel: &str) -> proto::config::Package {
    proto::config::Package {
        directory: "/srv/packages/builtins".to_owned(),
        digest: digest.to_owned(),
        kernels: [(
            "builtin-kernels".to_owned(),
            [("gdn.cu".to_owned(), kernel.to_owned())].into(),
        )]
        .into(),
    }
}

/// The engine configuration of the default deployment with `builtins` and `package`.
fn served(
    builtins: proto::config::Package,
    package: Option<proto::config::Package>,
) -> EngineConfig {
    let mut config = crate::config::engine_config(&Config::default()).unwrap();
    config.builtins = builtins;
    config.package = package;
    config
}

fn generation(paths: &[&str]) -> Vec<proto::reload::Change> {
    paths
        .iter()
        .map(|path| proto::reload::Change::new((*path).to_owned(), Effect::Generation))
        .collect()
}

/// A change of either module, or of both, with every kernel source and graph option kept, is
/// the engines' to tell as a program from the modules' slices.
#[test]
fn a_change_of_modules_alone_may_be_a_program() {
    let serving = served(package("a", "k"), Some(package("p", "k")));

    let builtins = served(package("b", "k"), Some(package("p", "k")));
    assert!(modules_alone(
        &generation(&["builtins"]),
        &serving,
        &builtins
    ));

    let root = served(package("a", "k"), Some(package("q", "k")));
    assert!(modules_alone(&generation(&["package"]), &serving, &root));

    let both = served(package("b", "k"), Some(package("q", "k")));
    assert!(modules_alone(
        &generation(&["package", "builtins"]),
        &serving,
        &both
    ));
}

/// Another kernel source, another generation option, a graph option or no change of a module
/// takes a generation without asking the engines.
#[test]
fn a_change_beyond_host_code_takes_a_generation() {
    let serving = served(package("a", "k"), None);

    let kernel = served(package("b", "l"), None);
    assert!(!modules_alone(
        &generation(&["builtins"]),
        &serving,
        &kernel
    ));

    let option = served(package("b", "k"), None);
    assert!(!modules_alone(
        &generation(&["builtins", "max_logprobs"]),
        &serving,
        &option
    ));

    let mut graphs = served(package("b", "k"), None);
    graphs.max_logprobs = graphs.max_logprobs.saturating_add(1);
    assert!(!modules_alone(
        &generation(&["builtins"]),
        &serving,
        &graphs
    ));

    assert!(!modules_alone(&[], &serving, &serving));
}

#[tokio::test]
async fn an_epoch_change_sides_a_serving_replica_without_holding_its_lock() {
    let leader = crate::test_support::scripted_leader();
    let replicas = leader.replicas();
    assert!(
        replicas.iter().all(|replica| replica.client().is_some()),
        "every replica has an engine"
    );
    let launch = proto::config::EngineArgs::new(
        crate::config::engine_config(&Config::default()).unwrap(),
    );
    for replica in &replicas {
        replica.set_served(launch.clone());
    }
    let expected: Vec<_> = replicas
        .iter()
        .map(|replica| {
            serving_nodes_of(std::slice::from_ref(replica)).map_err(|error| error.to_string())
        })
        .collect();

    let (sided, received) = std::sync::mpsc::channel();
    let sides = replicas.clone();
    std::thread::spawn(move || {
        let _ = sided.send(serving_of(&sides).map_err(|error| error.to_string()));
    });
    let found = received
        .recv_timeout(Duration::from_secs(10))
        .expect("the change sides the replicas instead of blocking on their `served` lock");

    match found {
        Ok(found) => {
            assert_eq!(found.len(), replicas.len());
            for (serving, nodes) in found.iter().zip(&expected) {
                assert_eq!(serving.launch.as_ref(), Some(&launch));
                let nodes = nodes.as_ref().expect("the nodes alone are found");
                assert_eq!(serving.nodes.len(), nodes.len());
            }
        }
        Err(error) => {
            let alone = expected
                .iter()
                .find_map(|nodes| nodes.as_ref().err())
                .expect("the change fails only as finding the nodes alone fails");
            assert_eq!(&error, alone);
        }
    }
    leader.shutdown().await.unwrap();
}

#[test]
fn the_daemons_own_step_options_send_no_step_values() {
    let served = Config::default();
    let changed = |change: &dyn Fn(&mut Config)| {
        let mut target = served.clone();
        change(&mut target);
        proto::reload::changes(Some(&served), &target)
    };
    for daemon in [
        changed(&|target| target.paused = true),
        changed(&|target| target.asleep = true),
        changed(&|target| target.flush = 1),
        changed(&|target| target.served_model_name = Some("renamed".to_owned())),
        changed(&|target| {
            target
                .adapters
                .insert("sql".to_owned(), "/adapters/sql".to_owned());
        }),
        changed(&|target| {
            target.server_config.request_timeout = Some(Duration::from_secs(45));
        }),
        changed(&|target| target.update_config.drain_s = 12.0),
        changed(&|target| target.migration_config.max_migrations = 8),
    ] {
        assert_eq!(
            Effects::of(&daemon).heaviest(),
            Some(Effect::Step),
            "{daemon:?}"
        );
        assert!(!tunes(&daemon), "{daemon:?}");
    }
    for engine_step in [
        changed(&|target| target.max_num_batched_tokens = std::num::NonZeroUsize::new(4096)),
        changed(&|target| {
            target.scheduler_config.starvation_timeout = Duration::from_secs(45);
        }),
        changed(&|target| {
            target.scheduler_config.schedule_fuel =
                std::num::NonZeroU64::new(25_000_000).unwrap();
        }),
        changed(&|target| target.kv_cache_config.lease = Duration::from_secs(90)),
    ] {
        assert_eq!(
            Effects::of(&engine_step).heaviest(),
            Some(Effect::Step),
            "{engine_step:?}"
        );
        assert!(tunes(&engine_step), "{engine_step:?}");
    }
    // A token budget wider than the serving one reaches prefill tiers the serving epoch did not
    // capture: a new epoch, whose ranks capture them. A narrower one is a step value.
    let mut budgeted = served.clone();
    budgeted.max_num_batched_tokens = std::num::NonZeroUsize::new(4096);
    for (width, effect) in [(8192, Effect::Epoch), (2048, Effect::Step)] {
        let mut target = budgeted.clone();
        target.max_num_batched_tokens = std::num::NonZeroUsize::new(width);
        let changes = proto::reload::changes(Some(&budgeted), &target);
        assert_eq!(Effects::of(&changes).heaviest(), Some(effect), "{width}");
    }
    let mut unset = budgeted.clone();
    unset.max_num_batched_tokens = None;
    let changes = proto::reload::changes(Some(&budgeted), &unset);
    assert_eq!(Effects::of(&changes).heaviest(), Some(Effect::Epoch));

    let order = changed(&|target| {
        target
            .moe_config
            .expert_order
            .insert("model.layers.0.mlp".to_owned(), vec![1, 0]);
    });
    assert_eq!(Effects::of(&order).heaviest(), Some(Effect::Order));
    assert!(!tunes(&order));
}

#[test]
fn a_layout_is_the_parallel_configuration_slots_and_kv_layout() {
    let served =
        crate::config::engine_config(&Config::default()).expect("the configuration resolves");
    let same = |change: &dyn Fn(&mut EngineConfig)| {
        let mut target = served.clone();
        change(&mut target);
        served.layout() == target.layout()
    };
    assert!(same(&|_| {}));
    assert!(same(
        &|target| target.kv_cache.arena_bytes = std::num::NonZeroU64::new(1 << 30)
    ));
    assert!(same(
        &|target| target.kv_cache.host_tier = !target.kv_cache.host_tier
    ));
    assert!(!same(&|target| target.parallel.worker_groups[0].ranks[0]
        .device =
        proto::config::RankDevice::cuda(3)));
    assert!(!same(
        &|target| target.max_running_requests = std::num::NonZeroUsize::new(3).unwrap()
    ));
    assert!(!same(
        &|target| target.kv_cache.block_size = std::num::NonZeroU32::new(32)
    ));
    assert!(same(&|target| {
        target.cuda_graph.decode_batch_sizes =
            Some(vec![std::num::NonZeroU32::new(2).unwrap()]);
    }));
}

async fn serving(directory: &std::path::Path) -> Leader {
    let leader = crate::test_support::scripted_leader();
    let config = leader.serving_config();
    let control = EngineControl::new(
        &directory.join("requests.sock"),
        service::Endpoint::unix(directory.join("processes.sock")).to_string(),
        crate::config::leader_host(&config),
        "deployment".to_owned(),
    )
    .unwrap();
    leader.replicas()[0].set_control(Arc::new(control));
    leader.epochs().record(
        1,
        crate::epoch::EpochRecord {
            config: crate::config::engine_config(&config).unwrap(),
            previous: None,
            status: proto::admin::EpochState::Serving,
            generation: Some(1),
        },
    );
    leader
}

fn changed(leader: &Leader, change: impl FnOnce(&mut Config)) -> Config {
    let mut config = leader.serving_config();
    change(&mut config);
    config
}

async fn apply(leader: &Leader, target: Config) -> Result<Convergence, UpdateError> {
    let stated = Stated::from_paths(Vec::new());
    let checkpoints = Checkpoints::default();
    Box::pin(leader.apply(target, stated, &checkpoints, false, 2, 2)).await
}

#[tokio::test(flavor = "multi_thread")]
async fn an_unchanged_package_converges_unchanged() {
    let directory = tempfile::tempdir().unwrap();
    let leader = serving(directory.path()).await;
    let current = changed(&leader, |_| {});

    assert!(
        !leader.runs_other_build(),
        "the serving engines run this image's build"
    );
    let applied = apply(&leader, current).await.unwrap();
    assert_eq!(applied, Convergence::Unchanged);
    assert!(leader.updater().in_flight().is_none(), "no update started");

    let fewer = changed(&leader, |config| {
        config.max_running_requests = std::num::NonZeroUsize::new(3).unwrap();
    });
    let moved = apply(&leader, fewer).await;
    assert!(
        !matches!(moved, Ok(Convergence::Unchanged | Convergence::InPlace)),
        "a change of the slot count is an epoch: {moved:?}"
    );
}

/// An epoch change submitted while the serving engine's operations thread is busy (here an
/// engine that answers no cache operation, as one whose thread still creates the segments a
/// `Grow` gave it) leaves that engine serving: a busy operations thread is no lost engine,
/// and only the engine's end replaces it.
#[tokio::test(flavor = "multi_thread")]
async fn an_epoch_change_beside_a_busy_operations_thread_keeps_the_serving_engine() {
    let directory = tempfile::tempdir().unwrap();
    let leader = serving(directory.path()).await;
    let replica = Arc::clone(&leader.replicas()[0]);
    let engine = replica.client().expect("the replica serves an engine");

    let fewer = changed(&leader, |config| {
        config.max_running_requests = std::num::NonZeroUsize::new(3).unwrap();
    });
    let moved = tokio::time::timeout(Duration::from_secs(30), apply(&leader, fewer))
        .await
        .expect("the change ends");
    assert!(
        !matches!(moved, Ok(Convergence::Unchanged | Convergence::InPlace)),
        "a change of the slot count is an epoch: {moved:?}"
    );

    let serving = replica
        .client()
        .expect("the replica still serves an engine after the change");
    assert!(
        Arc::ptr_eq(&serving, &engine),
        "the engine that served before the change serves on"
    );
    assert!(
        matches!(replica.status().engine, proto::admin::ServingState::Serving),
        "the replica serves, not closed: {:?}",
        replica.status().engine
    );
}

/// A recovery's starts take their room from the closed epochs it retained: the first ask on a
/// host retires them there by a claim of the recovery's epoch that keeps the recovery's scopes
/// on the host, and an ask on that host while or after it does waits for that one
/// retirement. With no closed epoch proven ended, no room is made and nothing is retired.
#[tokio::test(flavor = "multi_thread")]
async fn a_recoverys_room_retires_the_closed_epochs_once_per_host() {
    let supervision = crate::test_support::Supervision::serve(|_| Ok(()));
    let directory = tempfile::tempdir().unwrap();
    let control = Arc::new(
        EngineControl::new(
            &directory.path().join("requests.sock"),
            supervision.endpoint.to_string(),
            "host-0".to_owned(),
            "test".to_owned(),
        )
        .unwrap(),
    );
    let scope = proto::process::Scope {
        group: "model".to_owned(),
        rank: 0,
    };
    let room = RecoveryRoom::new(
        7,
        3,
        Ok(vec![1, 2]),
        BTreeMap::from([("host-0".to_owned(), vec![scope.clone()])]),
    );

    let (first, second) = tokio::join!(
        room.make(Arc::clone(&control), "host-0"),
        room.make(Arc::clone(&control), "host-0")
    );
    assert_eq!((first, second), (Ok(()), Ok(())));
    assert_eq!(room.make(Arc::clone(&control), "host-0").await, Ok(()));
    let claims = supervision.claims();
    assert_eq!(claims.len(), 1, "one retirement for the host: {claims:?}");
    let claim = &claims[0];
    assert_eq!(
        (
            claim.host.as_str(),
            claim.epoch,
            claim.scopes.as_slice(),
            claim.retire.as_slice()
        ),
        ("host-0", 3, [scope].as_slice(), [1, 2].as_slice())
    );

    let unproven = RecoveryRoom::new(
        7,
        3,
        Err("the stop of launch 4 ended without proof".to_owned()),
        BTreeMap::new(),
    );
    let refused = unproven.make(control, "host-0").await;
    assert!(
        refused
            .as_ref()
            .is_err_and(|reason| reason.contains("launch 4")),
        "{refused:?}"
    );
    assert_eq!(supervision.claims().len(), 1, "nothing more retired");
}

#[tokio::test(flavor = "multi_thread")]
async fn engines_of_another_build_than_the_daemons_image_are_an_epoch() {
    let directory = tempfile::tempdir().unwrap();
    let leader = serving(directory.path()).await;
    let epochs = leader.epochs();
    let (serving, mut record) = epochs.serving().unwrap();
    record.config.executable = "1.0.0+0123456789abcdef".to_owned();
    epochs.record(serving.number(), record);

    let current = changed(&leader, |_| {});
    assert!(
        leader.runs_other_build(),
        "the package again moves the engines to this daemon's build"
    );
    let applied = apply(&leader, current).await;
    assert!(
        !matches!(applied, Ok(Convergence::Unchanged | Convergence::InPlace)),
        "engines of another build are an epoch: {applied:?}"
    );
}

/// A committed epoch a world serves is published at every host of its world, as an epoch update
/// does before it starts its targets, so the targets map the weights it retains; an epoch on
/// trial is its commit's to publish and is left as it is.
#[tokio::test(flavor = "multi_thread")]
async fn the_committed_serving_epoch_is_published_on_its_worlds_hosts() {
    let supervision = crate::test_support::Supervision::serve(|_| Ok(()));
    let directory = tempfile::tempdir().unwrap();
    let leader = crate::test_support::scripted_leader();
    let config = leader.serving_config();
    let host = crate::config::leader_host(&config);
    let control = EngineControl::new(
        &directory.path().join("requests.sock"),
        supervision.endpoint.to_string(),
        host.clone(),
        "deployment".to_owned(),
    )
    .unwrap();
    let engine_config = crate::config::engine_config(&config).unwrap();
    let record = |status| crate::epoch::EpochRecord {
        config: engine_config.clone(),
        previous: None,
        status,
        generation: Some(1),
    };
    let epochs = leader.epochs();
    epochs.record(1, record(proto::admin::EpochState::Serving));
    epochs.record(2, record(proto::admin::EpochState::Trial));
    let served = move |epoch| proto::config::EngineArgs {
        epoch,
        ..proto::config::EngineArgs::new(engine_config.clone())
    };

    let published = tokio::task::spawn_blocking(move || {
        (
            super::super::replica::publish_committed(&control, &epochs, &served(1)).unwrap(),
            super::super::replica::publish_committed(&control, &epochs, &served(2)).unwrap(),
        )
    })
    .await
    .unwrap();
    assert_eq!(published, (true, false));
    let publications: Vec<_> = supervision
        .publications()
        .into_iter()
        .map(|publish| (publish.host, publish.deployment, publish.epochs))
        .collect();
    assert_eq!(publications, [(host, "deployment".to_owned(), vec![1])]);
}

/// `weight_peers_for` is empty for an in-place update on the same host and lists every other
/// serving host's Storage Server TCP endpoint (sorted, deduplicated) for a cross-host target.
#[test]
fn weight_peers_lists_other_serving_hosts_storage_endpoints() {
    let endpoints = BTreeMap::from([
        ("host-a".to_owned(), "10.0.0.1:41001".to_owned()),
        ("host-b".to_owned(), "10.0.0.2:41002".to_owned()),
        ("host-c".to_owned(), String::new()),
    ]);
    let single = vec!["host-a".to_owned()];
    assert!(weight_peers_for("host-a", &single, &endpoints).is_empty());
    assert_eq!(
        weight_peers_for("host-b", &single, &endpoints),
        vec!["10.0.0.1:41001".to_owned()]
    );

    let pair = vec![
        "host-b".to_owned(),
        "host-a".to_owned(),
        "host-a".to_owned(),
    ];
    assert_eq!(
        weight_peers_for("host-d", &pair, &endpoints),
        vec!["10.0.0.1:41001".to_owned(), "10.0.0.2:41002".to_owned()]
    );
    assert_eq!(
        weight_peers_for("host-b", &pair, &endpoints),
        vec!["10.0.0.1:41001".to_owned()]
    );
}

/// When explicit `worker_groups` places its first rank on another host and `engine_host` is
/// omitted, `config::engine_config` defaults `engine_host` to that first rank's host so
/// `world_hosts` places the target epoch on the new host cleanly.
#[test]
fn explicit_worker_groups_on_another_host_defaults_engine_host() {
    let config = Config {
        hosts: vec!["10.0.0.1".to_owned(), "10.0.0.2".to_owned()],
        worker_groups: Some(vec![proto::config::WorkerGroupConfig {
            id: proto::config::WorkerGroupId("engine".to_owned()),
            role: proto::config::WorkerGroupRole::Model,
            copies: 1,
            ranks: (0..4)
                .map(|gpu| proto::config::WorkerRank {
                    host: "10.0.0.2".to_owned(),
                    device: proto::config::RankDevice::cuda(gpu),
                })
                .collect(),
            blocks: proto::config::WorkerGroupConfig::single_block(
                proto::config::DEFAULT_BLOCK,
                4,
            ),
            queue_depth: 1,
            mem_fraction_static: None,
        }]),
        ..Config::default()
    };
    let engine = crate::config::engine_config(&config).unwrap();
    assert_eq!(engine.parallel.engine_host, "10.0.0.2");
    let hosts = crate::engine::control::world_hosts(&engine).unwrap();
    assert_eq!(hosts.len(), 1);
    assert_eq!(hosts[0].host, "10.0.0.2");
    assert_eq!(hosts[0].devices, vec![0, 1, 2, 3]);
}

/// `transfer_deficit_devices` selects only GPUs of the deployment on weight-peer hosts whose
/// usage plus Transfer Server headroom (unheld `transfer_context` + `transfer_staging`)
/// exceeds their quota limit, requesting `1` byte so `MakeRoom` clears `quota_deficit`.
#[test]
fn transfer_deficit_devices_flags_only_peer_host_gpus_with_transfer_headroom_deficit() {
    let gib = 1_u64 << 30;
    let mib = 1_u64 << 20;
    let quota = |gpu: [u8; 16],
                 deployment: Option<&str>,
                 limit: Option<u64>,
                 kv_bytes: u64,
                 held_ctx: Option<u64>,
                 transfer_context: u64,
                 transfer_staging: u64| {
        let mut reservations = vec![storage::protocol::Reservation {
            item: storage::Item::CacheSegment,
            scope: None,
            epochs: vec![1],
            segment: None,
            bytes: kv_bytes,
        }];
        if let Some(bytes) = held_ctx {
            reservations.push(storage::protocol::Reservation {
                item: storage::Item::TransferContext,
                scope: None,
                epochs: Vec::new(),
                segment: None,
                bytes,
            });
        }
        storage::protocol::Quota {
            gpu,
            deployment: deployment.map(str::to_owned),
            total: 100 * gib,
            limit,
            reservations,
            host_link_bytes_per_second: None,
            transfer_context,
            transfer_staging,
        }
    };

    let gpu_deficit = [1; 16];
    let gpu_held_ctx_fits = [2; 16];
    let gpu_slack = [3; 16];
    let gpu_other_dep = [4; 16];
    let gpu_no_limit = [5; 16];
    let gpu_non_peer = [6; 16];

    let reports = vec![
        proto::admin::NodeUsage {
            host: "host-a".to_owned(),
            quotas: vec![
                // Grown single-node server: filled to limit - transfer_context, now
                // transfer_staging (512 MiB) creates a 512 MiB deficit.
                quota(
                    gpu_deficit,
                    Some("dep"),
                    Some(90 * gib),
                    90 * gib - 300 * mib,
                    None,
                    300 * mib,
                    512 * mib,
                ),
                // Context already reserved in `reservations`: must not be double-counted.
                quota(
                    gpu_held_ctx_fits,
                    Some("dep"),
                    Some(90 * gib),
                    89 * gib,
                    Some(300 * mib),
                    300 * mib,
                    512 * mib,
                ),
                // Fits with unheld context + staging.
                quota(
                    gpu_slack,
                    Some("dep"),
                    Some(90 * gib),
                    88 * gib,
                    None,
                    300 * mib,
                    512 * mib,
                ),
                // Another deployment on the same host: ignored.
                quota(
                    gpu_other_dep,
                    Some("other"),
                    Some(90 * gib),
                    90 * gib,
                    None,
                    300 * mib,
                    512 * mib,
                ),
                // No quota limit: ignored.
                quota(
                    gpu_no_limit,
                    Some("dep"),
                    None,
                    90 * gib,
                    None,
                    300 * mib,
                    512 * mib,
                ),
            ],
            host_storage: storage::protocol::HostStorage::default(),
            tasks: Vec::new(),
            devices: Vec::new(),
        },
        proto::admin::NodeUsage {
            host: "host-b".to_owned(),
            quotas: vec![quota(
                gpu_non_peer,
                Some("dep"),
                Some(90 * gib),
                90 * gib,
                None,
                300 * mib,
                512 * mib,
            )],
            host_storage: storage::protocol::HostStorage::default(),
            tasks: Vec::new(),
            devices: Vec::new(),
        },
    ];

    let peers = BTreeSet::from(["host-a".to_owned()]);
    let devices = transfer_deficit_devices(&reports, "dep", &peers);
    assert_eq!(devices, BTreeMap::from([(gpu_deficit, 1)]));
}

/// A program update whose command ends while the first replica's engine still builds the
/// target's program is abandoned at once; the build landing afterwards leaves that replica
/// executing the target's program, so the update asks it to restore the serving one. The
/// restore is taken, and the update then ends: the deployment accepts its next change.
#[tokio::test(flavor = "multi_thread")]
async fn an_abandoned_program_update_restores_a_build_that_landed_after_it() {
    let (client, engine) = crate::test_support::scripted_client(1, |_| Vec::new());
    let launch = client
        .engine()
        .expect("the scripted engine has a launch generation");
    let leader = crate::test_support::leader_over(
        crate::test_support::SERVED_MODEL.to_owned(),
        vec![Arc::new(client)],
    );
    let config = leader.serving_config();
    let serving = crate::config::engine_config(&config).unwrap();
    for replica in leader.replicas() {
        replica.set_served(proto::config::EngineArgs::new(serving.clone()));
    }
    let recorded = leader.epochs().record(
        1,
        crate::epoch::EpochRecord {
            config: serving.clone(),
            previous: None,
            status: proto::admin::EpochState::Serving,
            generation: Some(1),
        },
    );

    // The target differs from the serving epoch in the built-in packages' host code alone.
    let mut target = Epoch::of(config).unwrap();
    target.engine.builtins.digest = "next".to_owned();
    let node = Node::new(
        "host-0".to_owned(),
        0,
        launch,
        launch,
        Vec::new(),
        target.engine.layout(),
        1,
    );
    let number = 2;
    let update = Update::program(
        number,
        target.clone(),
        recorded,
        crate::engine::control::ENGINE_GROUP.to_owned(),
        vec![node],
        Vec::new(),
        Duration::from_secs(3600),
    );
    let updates = Arc::clone(leader.updater());
    updates.apply(update).unwrap();
    tokio::spawn(swap_programs(
        Arc::clone(&updates),
        Arc::clone(&leader.replicas),
        number,
        Program::of(&target.engine),
        Built::default(),
    ));

    let asked =
        |programs: &std::sync::mpsc::Receiver<_>| programs.recv_timeout(Duration::from_secs(10));
    let build = tokio::task::block_in_place(|| asked(&engine.programs))
        .expect("the first replica's engine is asked to build the target's program");
    assert_eq!(build.builtins_digest, "next");

    // The command ends before the build landed: the update is abandoned while it prepares.
    updates.rollback(proto::admin::Failure::new(
        proto::admin::FailureKind::Decision,
        "the command that submitted the change ended".to_owned(),
    ));
    assert_eq!(updates.phase_of(number), Some(Phase::Abandoned));

    // The build lands: the engine executes the target's program, which the update restores.
    engine.answers.send(true).unwrap();
    let restore = tokio::task::block_in_place(|| asked(&engine.programs))
        .expect("the replica that took the target's program is asked to restore the serving one");
    assert_ne!(restore.builtins_digest, "next");
    engine.answers.send(true).unwrap();

    let ended = tokio::time::timeout(Duration::from_secs(10), async {
        while updates.swaps_program(number) {
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    })
    .await;
    assert!(ended.is_ok(), "the update ends once the restore was taken");
    assert_eq!(updates.phase_of(number), Some(Phase::Abandoned));
    leader.shutdown().await.unwrap();
}

/// One node's report of a GPU of 100 GiB whose deployment's quota is limited to `limit` GiB and
/// holds `held` GiB of cache, whose Transfer Server's context of one GiB is not held now, and
/// whose device NVML read with `free` GiB free; no memory is stated when `free` is `None`.
fn memory_report(
    gpu: [u8; 16],
    limit: u64,
    held: u64,
    free: Option<u64>,
) -> proto::admin::NodeUsage {
    const GIB: u64 = 1 << 30;
    proto::admin::NodeUsage {
        host: "host-a".to_owned(),
        quotas: vec![storage::protocol::Quota {
            gpu,
            deployment: Some("dep".to_owned()),
            total: 100 * GIB,
            limit: Some(limit * GIB),
            reservations: vec![storage::protocol::Reservation {
                item: storage::Item::CacheSegment,
                scope: None,
                epochs: vec![1],
                segment: None,
                bytes: held * GIB,
            }],
            host_link_bytes_per_second: None,
            transfer_context: GIB,
            transfer_staging: 0,
        }],
        host_storage: Default::default(),
        tasks: Vec::new(),
        devices: free
            .map(|free| proto::admin::GpuMemory {
                gpu,
                total: 100 * GIB,
                free: free * GIB,
            })
            .into_iter()
            .collect(),
    }
}

/// An update lends the quota what every GPU of the deployment holds free outside its quotas:
/// NVML's free bytes less what each quota may still take of its limit (the Transfer Server's
/// context counted though not held), the least over the GPUs, and less what a target of a larger
/// fraction raises the limit by first. A GPU of no stated memory lends nothing.
#[test]
fn an_update_lends_only_the_memory_free_outside_every_quota() {
    // A limit of 90 GiB, 80 of them held and one kept for the Transfer Server's context: 9 GiB of
    // the limit are still the quota's, so of 15 GiB free 6 lie outside it.
    let first = memory_report([1; 16], 90, 80, Some(15));
    assert_eq!(lendable(std::slice::from_ref(&first), "dep", 0.9), 0.06);

    // The least over the GPUs: a second GPU of 4 GiB outside its quota bounds both.
    let second = memory_report([2; 16], 90, 80, Some(13));
    assert_eq!(lendable(&[first.clone(), second], "dep", 0.9), 0.04);

    // A target that states 92 % of the GPU raises the limit by 2 GiB of those outside it first,
    // and the lend is rounded down to the thousandth below what is left.
    let raised = lendable(std::slice::from_ref(&first), "dep", 0.92);
    assert!((0.039..0.04).contains(&raised), "{raised}");

    // A device whose free memory the quota's room covers lends nothing, nor does one NVML did not
    // read, nor another deployment's quota.
    assert_eq!(
        lendable(&[memory_report([3; 16], 90, 80, Some(9))], "dep", 0.9),
        0.0
    );
    assert_eq!(
        lendable(
            &[first.clone(), memory_report([4; 16], 90, 80, None)],
            "dep",
            0.9
        ),
        0.0
    );
    assert_eq!(lendable(&[first], "other", 0.9), 0.0);
}

/// An epoch update's targets settle once their predecessors exited, so the update refuses, by
/// the option's name, a previous epoch that serves on beside the targets (a share below one),
/// and takes either thing a previous epoch keeps once its processes exited.
#[test]
fn an_epoch_update_refuses_a_previous_epoch_that_never_exits() {
    let mut options = crate::config::UpdateConfig {
        previous_epoch: proto::admin::PreviousEpoch::Weights,
        share: 1.0,
        ..crate::config::UpdateConfig::default()
    };
    assert_eq!(beside_refusal(&options), None);

    options.previous_epoch = proto::admin::PreviousEpoch::Host;
    assert_eq!(beside_refusal(&options), None);

    options.share = 0.5;
    let part = beside_refusal(&options).unwrap();
    assert!(part.contains("update_config.share = 0.5"), "{part}");
}

/// The bytes of one copy of the weights of the test's model, which its tensor-parallel ranks
/// divide into equal row slices.
const MODEL_BYTES: u64 = 16 << 30;

/// The bandwidth of the link that carries a target rank's bytes no GPU of its host holds.
const LINK_BYTES_PER_SECOND: f64 = 100e9;

/// What a host describes of a target of `target` tensor ranks on the GPUs `devices` while it
/// retains a serving epoch of `held.len()` tensor ranks, serving rank `q` on GPU `held[q]`:
/// each target rank finds on a GPU the rows of its slice that the serving rank there holds, and
/// reads the rest over the link.
fn retained_description(target: u64, held: &[u32], devices: &[u32]) -> proto::config::Description {
    let serving = held.len() as u64;
    // Row slices in units of 1 / (target * serving) of the model: target rank `r` holds
    // `[r * serving, (r + 1) * serving)`, serving rank `q` holds `[q * target, (q + 1) * target)`.
    let unit = MODEL_BYTES / (target * serving);
    let overlap = |rank: u64, q: u64| {
        let (start, end) = (rank * serving, (rank + 1) * serving);
        let (from, to) = (q * target, (q + 1) * target);
        end.min(to).saturating_sub(start.max(from)) * unit
    };
    let local: Vec<Vec<u64>> = (0..target)
        .map(|rank| {
            devices
                .iter()
                .map(|gpu| {
                    held.iter()
                        .zip(0..)
                        .filter(|(on, _)| *on == gpu)
                        .map(|(_, q)| overlap(rank, q))
                        .sum()
                })
                .collect()
        })
        .collect();
    let seconds = local
        .iter()
        .map(|row| {
            row.iter()
                .map(|bytes| (MODEL_BYTES / target - bytes) as f64 / LINK_BYTES_PER_SECOND)
                .collect()
        })
        .collect();
    proto::config::Description {
        devices: devices.to_vec(),
        local,
        seconds,
    }
}

/// Every ordering of `0..n`.
fn permutations(n: usize) -> Vec<Vec<usize>> {
    if n == 0 {
        return vec![Vec::new()];
    }
    let mut all = Vec::new();
    for shorter in permutations(n - 1) {
        for at in 0..n {
            let mut longer = shorter.clone();
            longer.insert(at, n - 1);
            all.push(longer);
        }
    }
    all
}

/// The bytes the ranks of `description` find on their GPUs when rank `r` runs on GPU
/// `devices[r]`.
fn found_bytes(description: &proto::config::Description, devices: &[u32]) -> u64 {
    devices
        .iter()
        .zip(&description.local)
        .map(|(gpu, row)| {
            let column = description.devices.iter().position(|on| on == gpu).unwrap();
            row[column]
        })
        .sum()
}

/// The GPU each rank of `config` runs on, in rank order.
fn rank_devices(config: &EngineConfig) -> Vec<u32> {
    config
        .parallel
        .worker_groups
        .iter()
        .flat_map(|group| group.ranks.iter())
        .map(|rank| rank.device.cuda_ordinal().unwrap())
        .collect()
}

/// An engine control over `supervision`'s process socket, on `config`'s leader host.
fn supervised_control(
    supervision: &crate::test_support::Supervision,
    directory: &std::path::Path,
    config: &Config,
) -> Arc<EngineControl> {
    Arc::new(
        EngineControl::new(
            &directory.join("requests.sock"),
            supervision.endpoint.to_string(),
            crate::config::leader_host(config),
            "deployment".to_owned(),
        )
        .unwrap(),
    )
}

/// A change of the tensor-parallel degree whose target states no devices runs each target rank
/// on the GPU of its host that the host's description shows holding most of its rows: from a
/// serving epoch of four ranks to one of eight, and from eight to four, each serving epoch's
/// ranks on GPUs out of their rank order. The placement takes the most bytes any assignment of
/// the host's GPUs finds, where the numbered order finds none, and every rank keeps a GPU of
/// its own.
#[tokio::test(flavor = "multi_thread")]
async fn a_tensor_degree_change_places_each_rank_on_the_gpu_holding_its_rows() {
    let wider = [2, 0, 3, 1];
    let narrower = [1, 2, 0, 3, 7, 5, 6, 4];
    // Four ranks to eight: each serving rank's GPU holds the whole slice of one of the two
    // target ranks its rows split into. Eight to four on the first four GPUs: those hold one
    // eighth of the model each for the first two target ranks, and nothing of the last two.
    for (target, held, expected) in [
        (8_u64, &wider[..], MODEL_BYTES / 2),
        (4, &narrower[..], MODEL_BYTES / 4),
    ] {
        let config = Config {
            model: Some("/models/dense".to_owned()),
            tensor_parallel_size: std::num::NonZeroUsize::new(target as usize).unwrap(),
            ..Config::default()
        };
        let mut engine = crate::config::engine_config(&config).unwrap();
        let numbered = rank_devices(&engine);
        let description = retained_description(target, held, &numbered);
        let described = description.clone();
        let supervision = crate::test_support::Supervision::describing(
            |_| Ok(()),
            Box::new(move |_| Ok(described.clone())),
        );
        let directory = tempfile::tempdir().unwrap();
        let control = supervised_control(&supervision, directory.path(), &config);

        let launches = epoch_launches(&engine, 2, 2).unwrap();
        let placed = placement::place(&control, &launches).await.unwrap();
        placed.apply(&mut engine);

        let devices = rank_devices(&engine);
        let mut sorted = devices.clone();
        sorted.sort_unstable();
        assert_eq!(sorted, numbered, "a permutation of the launch's GPUs");
        let best = permutations(numbered.len())
            .into_iter()
            .map(|order| {
                let order: Vec<u32> = order.into_iter().map(|index| numbered[index]).collect();
                found_bytes(&description, &order)
            })
            .max()
            .unwrap();
        assert_eq!(found_bytes(&description, &devices), best, "{devices:?}");
        assert_eq!(
            best, expected,
            "the most bytes any order of the host's GPUs finds"
        );
        assert_eq!(
            found_bytes(&description, &numbered),
            0,
            "the numbered order finds none"
        );

        // The launch of the placed target serves its ranks' GPUs in rank order.
        let placed_launches = epoch_launches(&engine, 2, 2).unwrap();
        let hosts = control.host_launches(&placed_launches[0]).unwrap();
        assert_eq!(hosts.len(), 1);
        assert_eq!(hosts[0].devices, devices);
    }
}

/// A host whose description of the target fails refuses the whole change, naming the host and
/// why: no rank is placed in another order instead.
#[tokio::test(flavor = "multi_thread")]
async fn a_failed_description_refuses_the_change_naming_its_host() {
    let config = Config {
        model: Some("/models/dense".to_owned()),
        tensor_parallel_size: std::num::NonZeroUsize::new(8).unwrap(),
        ..Config::default()
    };
    let engine = crate::config::engine_config(&config).unwrap();
    let supervision = crate::test_support::Supervision::describing(
        |_| Ok(()),
        Box::new(|_| Err("the model does not open on the meta device".to_owned())),
    );
    let directory = tempfile::tempdir().unwrap();
    let control = supervised_control(&supervision, directory.path(), &config);

    let launches = epoch_launches(&engine, 2, 2).unwrap();
    let refused = placement::place(&control, &launches).await;
    let host = crate::config::leader_host(&config);
    assert!(
        matches!(&refused, Err(UpdateError::Refused(reason))
            if reason.contains(&host) && reason.contains("meta device")),
        "{refused:?}"
    );
}

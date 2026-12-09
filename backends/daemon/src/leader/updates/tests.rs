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

    // A host-only deployment package (no kernel sources) switching to or from `package = None`
    // (built-in schedule) changes no kernels and stays on the `Effect::Program` path.
    let host_only = proto::config::Package {
        directory: "/srv/packages/pd-1p3d".to_owned(),
        digest: "pd".to_owned(),
        kernels: BTreeMap::new(),
    };
    let with_host_pkg = served(package("a", "k"), Some(host_only));
    let builtin_only = served(package("a", "k"), None);
    assert!(modules_alone(
        &generation(&["package"]),
        &with_host_pkg,
        &builtin_only
    ));
    assert!(modules_alone(
        &generation(&["package"]),
        &builtin_only,
        &with_host_pkg
    ));

    // By contrast, adding or removing a package that DOES declare custom kernel sources must
    // still take a full generation update.
    assert!(!modules_alone(
        &generation(&["package"]),
        &serving,
        &builtin_only
    ));
    assert!(!modules_alone(
        &generation(&["package"]),
        &builtin_only,
        &serving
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
    let launch =
        proto::config::EngineArgs::new(crate::config::engine_config(&Config::default()).unwrap());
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
        changed(&|target| target.controls.paused = true),
        changed(&|target| target.controls.asleep = true),
        changed(&|target| target.controls.flush = 1),
        changed(&|target| target.checkpoint.served_model_name = Some("renamed".to_owned())),
        changed(&|target| {
            target
                .controls
                .adapters
                .insert("sql".to_owned(), "/adapters/sql".to_owned());
        }),
        changed(&|target| {
            target.service.server.request_timeout = Some(Duration::from_secs(45));
        }),
        changed(&|target| target.service.update.share = 0.5),
        changed(&|target| target.service.migration.max_migrations = 8),
    ] {
        assert_eq!(
            Effects::of(&daemon).heaviest(),
            Some(Effect::Step),
            "{daemon:?}"
        );
        assert!(!tunes(&daemon), "{daemon:?}");
    }
    for engine_step in [
        changed(&|target| target.engine.max_num_batched_tokens = std::num::NonZeroUsize::new(4096)),
        changed(&|target| {
            target.engine.scheduler.starvation_timeout = Duration::from_secs(45);
        }),
        changed(&|target| {
            target.engine.scheduler.schedule_fuel = std::num::NonZeroU64::new(25_000_000).unwrap();
        }),
        changed(&|target| target.engine.kv_cache.lease = Duration::from_secs(90)),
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
    budgeted.engine.max_num_batched_tokens = std::num::NonZeroUsize::new(4096);
    for (width, effect) in [(8192, Effect::Epoch), (2048, Effect::Step)] {
        let mut target = budgeted.clone();
        target.engine.max_num_batched_tokens = std::num::NonZeroUsize::new(width);
        let changes = proto::reload::changes(Some(&budgeted), &target);
        assert_eq!(Effects::of(&changes).heaviest(), Some(effect), "{width}");
    }
    let mut unset = budgeted.clone();
    unset.engine.max_num_batched_tokens = None;
    let changes = proto::reload::changes(Some(&budgeted), &unset);
    assert_eq!(Effects::of(&changes).heaviest(), Some(Effect::Epoch));

    let order = changed(&|target| {
        target
            .engine
            .moe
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
        target.cuda_graph.decode_batch_sizes = Some(vec![std::num::NonZeroU32::new(2).unwrap()]);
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
        config.engine.max_running_requests = std::num::NonZeroUsize::new(3).unwrap();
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
        config.engine.max_running_requests = std::num::NonZeroUsize::new(3).unwrap();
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
    let mut config = Config::default();
    config.placement.hosts = vec!["10.0.0.1".to_owned(), "10.0.0.2".to_owned()];
    config.placement.worker_groups = Some(vec![proto::config::WorkerGroupConfig {
        id: proto::config::WorkerGroupId("engine".to_owned()),
        role: proto::config::WorkerGroupRole::Model,
        copies: 1,
        ranks: (0..4)
            .map(|gpu| proto::config::WorkerRank {
                host: "10.0.0.2".to_owned(),
                device: proto::config::RankDevice::cuda(gpu),
            })
            .collect(),
        blocks: proto::config::WorkerGroupConfig::single_block(proto::config::DEFAULT_BLOCK, 4),
        queue_depth: 1,
        mem_fraction_static: None,
    }]);
    let engine = crate::config::engine_config(&config).unwrap();
    assert_eq!(engine.parallel.engine_host, "10.0.0.2");
    let hosts = crate::engine::control::world_hosts(&engine).unwrap();
    assert_eq!(hosts.len(), 1);
    assert_eq!(hosts[0].host, "10.0.0.2");
    assert_eq!(hosts[0].devices, vec![0, 1, 2, 3]);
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

/// An epoch update hands every request over at one step boundary, so it refuses, by the option's
/// name, a previous epoch that serves on beside the targets (a share below one), and takes a
/// whole share.
#[test]
fn an_epoch_update_refuses_a_previous_epoch_that_never_exits() {
    let mut options = crate::config::UpdateConfig {
        share: 1.0,
        ..crate::config::UpdateConfig::default()
    };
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
        let mut config = Config::default();
        config.checkpoint.model = Some("/models/dense".to_owned());
        config.placement.tensor_parallel_size =
            std::num::NonZeroUsize::new(target as usize).unwrap();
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
    let mut config = Config::default();
    config.checkpoint.model = Some("/models/dense".to_owned());
    config.placement.tensor_parallel_size = std::num::NonZeroUsize::new(8).unwrap();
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

/// The launch numbers of the engine of the previous epoch and of the update's target in
/// [`a_committed_updates_predecessor_answers_its_requests_whose_ends_arrive_late`].
const PREDECESSOR: u64 = 4;
const SUCCESSOR: u64 = 9;

/// The tokens each request generates before the previous epoch drains, and in all.
const BEFORE_DRAIN: usize = 3;
const GENERATED: usize = 8;

/// What the test's engines state they serve: room for every request the test sends at once.
fn wire_info() -> proto::request::wire::EngineInfo {
    let info = crate::test_support::engine_info();
    proto::request::wire::EngineInfo {
        limits: Some((&info.limits).into()),
        schedulers: 1,
        capacity: Some(proto::request::wire::BatchCapacity {
            max_batch: 8,
            max_num_batched_tokens: 1024,
            max_running_requests: 8,
        }),
        stats_period_ms: 1000,
        ..proto::request::wire::EngineInfo::default()
    }
}

/// Writes `kind` to an engine's end of its request link.
fn send(link: &mut service::Connection, kind: proto::request::wire::from_engine::Kind) {
    link.deliver(&proto::request::wire::FromEngine { kind: Some(kind) })
        .expect("the engine writes to its request link");
}

/// Writes request `id`'s `events`, one frame each, as an engine states them.
fn send_events(
    link: &mut service::Connection,
    id: proto::request::RequestId,
    events: Vec<proto::request::Event>,
) {
    for event in events {
        let (event, _) = event.to_wire(id);
        send(link, proto::request::wire::from_engine::Kind::Event(event));
    }
}

/// The `count` tokens a request generates from position `from` on.
fn tokens(from: usize, count: usize) -> Vec<proto::request::Event> {
    (from..from + count)
        .map(|position| proto::request::Event::TextToken {
            id: u32::from(b'a') + (position as u32 % 26),
            logprob: None,
        })
        .collect()
}

/// The scheduling of a request that found nothing cached.
fn scheduled() -> proto::request::Event {
    proto::request::Event::Scheduled {
        queued_at: 1.0,
        scheduled_at: 2.0,
        cached_tokens: 0,
    }
}

/// The submission `frame` carries, if it carries one. A route the deployment's schedule asks of
/// the engine is answered with the last slot it offers, as the engine's routing module may; every
/// other frame needs no answer of the test's engines.
fn submitted(
    link: &mut service::Connection,
    frame: proto::request::wire::ToEngine,
) -> Option<proto::request::wire::Submit> {
    use proto::request::wire::{self, engine_command, from_engine, to_engine};

    match frame.kind? {
        to_engine::Kind::Submit(submit) => Some(submit),
        to_engine::Kind::Engine(wire::EngineCommand {
            kind: Some(engine_command::Kind::Route(route)),
        }) => {
            let last = u32::try_from(route.slots.len())
                .ok()
                .and_then(|slots| slots.checked_sub(1));
            let routed = wire::Operated {
                id: route.id,
                error: String::new(),
                reports: Some(wire::operated::Reports::Routed(wire::Routed {
                    prefill_slot: last,
                    decode_slot: last,
                })),
            };
            send(link, from_engine::Kind::Operated(routed));
            None
        }
        _ => None,
    }
}

/// The engine of the previous epoch, at its end of `link`: it accepts each of the `requests`
/// requests it is given, schedules it and generates [`BEFORE_DRAIN`] tokens, and says so on
/// `accepted` once it holds them all. When `drain` says it drains it ends each request
/// migratable, as an engine does at its next step boundary, says on `ended` that those ends are
/// written, and reads its link on until it closes.
fn draining_engine(
    mut link: service::Connection,
    requests: usize,
    accepted: std::sync::mpsc::Sender<()>,
    drain: std::sync::mpsc::Receiver<()>,
    ended: std::sync::mpsc::Sender<()>,
) {
    use proto::request::wire::from_engine;

    let mut held = Vec::new();
    while held.len() < requests {
        let Ok(frame) = link.recv_next::<proto::request::wire::ToEngine>() else {
            return;
        };
        let Some(submit) = submitted(&mut link, frame) else {
            continue;
        };
        for request in submit.requests {
            let id = proto::request::RequestId(request.id);
            let accepted = proto::request::wire::Accepted {
                request: id.0,
                scheduler: 0,
                engine_request: id.0,
            };
            send(&mut link, from_engine::Kind::Accepted(accepted));
            let mut events = vec![scheduled()];
            events.extend(tokens(0, BEFORE_DRAIN));
            send_events(&mut link, id, events);
            held.push(id);
        }
    }
    let _ = accepted.send(());

    if drain.recv().is_err() {
        return;
    }
    for id in held {
        let migratable = proto::request::Event::Migratable {
            cause: proto::request::MigrationCause::Drain,
            denoised_steps: 0,
            stored_layout: Vec::new(),
            lend: None,
        };
        send_events(&mut link, id, vec![migratable]);
    }
    let _ = ended.send(());
    while link.recv_next::<proto::request::wire::ToEngine>().is_ok() {}
}

/// The update's target engine `engine`: dials the request socket `requests` as an engine does,
/// states that it parked, and once `serving` says it was promoted states that it serves. It runs
/// each request it is given on to [`GENERATED`] tokens and finishes it.
fn target_engine(
    requests: std::path::PathBuf,
    engine: u64,
    serving: std::sync::mpsc::Receiver<()>,
) {
    use proto::request::wire::{self, from_engine};

    let Ok(mut link) = service::Connection::connect(&service::Endpoint::unix(&requests)) else {
        return;
    };
    link.deliver(&wire::Hello {
        oldest: proto::ENGINE_INTERFACE.oldest(),
        newest: proto::ENGINE_INTERFACE.newest(),
        build: proto::BUILD.to_owned(),
        engine,
        interface: proto::process::Interface::Requests as i32,
        abi_identity: hlse::abi::IDENTITY.to_owned(),
    })
    .expect("the target says hello");
    if !matches!(
        link.recv::<wire::Welcome>(Duration::from_secs(60)),
        Ok(Some(_))
    ) {
        return;
    }
    let state = |state: wire::EngineState| {
        from_engine::Kind::State(wire::State {
            state: state as i32,
            info: Some(wire_info()),
            error: String::new(),
        })
    };
    send(&mut link, state(wire::EngineState::Parked));

    // No request reaches the target before it serves, so its two writers never interleave.
    let mut promoted = link.writer().expect("a write half of the target's link");
    std::thread::spawn(move || {
        if serving.recv().is_ok() {
            send(&mut promoted, state(wire::EngineState::Serving));
        }
    });

    while let Ok(frame) = link.recv_next::<wire::ToEngine>() {
        let Some(submit) = submitted(&mut link, frame) else {
            continue;
        };
        for request in submit.requests {
            let id = proto::request::RequestId(request.id);
            let Ok(proto::request::Request::Generation(request)) =
                proto::request::Request::from_wire(request)
            else {
                continue;
            };
            send(
                &mut link,
                from_engine::Kind::Accepted(wire::Accepted {
                    request: id.0,
                    scheduler: 0,
                    engine_request: id.0,
                }),
            );
            let already = request.generated_token_ids.len();
            let mut events = vec![scheduled()];
            events.extend(tokens(
                already,
                request.max_und_tokens.saturating_sub(already),
            ));
            events.push(proto::request::Event::Finished {
                reason: proto::request::FinishReason::MaxTokens,
                stop_reason: None,
                prompt_tokens: 4,
                completion_tokens: request.max_und_tokens,
            });
            send_events(&mut link, id, events);
        }
    }
}

/// A request of a four-token prompt that generates [`GENERATED`] tokens.
fn generating() -> proto::request::Request {
    proto::request::Request::Generation(Box::new(proto::request::GenerationRequest {
        trace: 0,
        request_id: Default::default(),
        prompt_token_ids: vec![1, 2, 3, 4],
        multimodal_inputs: Default::default(),
        sampling: proto::request::SamplingParams::default(),
        max_und_tokens: GENERATED,
        priority: 0,
        cache: Default::default(),
        generated_token_ids: Vec::new(),
        adapter: 0,
        transfer: false,
        lend: None,
        extras: Default::default(),
    }))
}

/// An epoch update with no trial commits as soon as the previous epoch reported that it drained,
/// while the migratable ends of that epoch's requests are still on their way over its TCP request
/// link (here held in the network). Each of those requests still continues on the target and
/// finishes whole: none ends with an error because the update ended first.
#[tokio::test(flavor = "multi_thread")]
async fn a_committed_updates_predecessor_answers_its_requests_whose_ends_arrive_late() {
    const REQUESTS: usize = 3;
    const BUILD: &str = "2.0.0+target";

    let mut options = Config::default();
    options.checkpoint.served_model_name = Some(crate::test_support::SERVED_MODEL.to_owned());
    options.service.logging = crate::config::LoggingConfig {
        log_requests: false,
        log_stats: false,
        ..crate::config::LoggingConfig::default()
    };
    let host = crate::config::leader_host(&options);

    // The updater, over the engines' and nodes' fakes at the process interface.
    let epochs = Arc::new(crate::epoch::Epochs::default());
    let (mut engines, link) =
        crate::test_support::Engines::link(testkit::process::Refusals::default());
    engines.serve(PREDECESSOR);
    let processes = crate::supervision::processes::Processes::new(
        Arc::clone(&epochs),
        "deployment".to_owned(),
        link,
        crate::test_support::recorder(),
    );
    let updater = Arc::new(crate::updates::Updater::new(Arc::clone(&epochs), processes));
    let serving = Epoch::of(options.clone()).expect("the configuration resolves");
    let recorded = epochs.record(
        1,
        crate::epoch::EpochRecord {
            config: serving.engine.clone(),
            previous: None,
            status: proto::admin::EpochState::Serving,
            generation: Some(1),
        },
    );
    updater.adopt_records(Vec::new());

    // The previous epoch's engine, whose request link crosses the network.
    let (daemon_end, engine_end, network) = crate::test_support::DelayedLink::open();
    let writer = daemon_end
        .writer()
        .expect("a write half of the request link");
    let predecessor = EngineClient::new(
        daemon_end,
        writer,
        1,
        crate::engine::client::EngineInfo::try_from(wire_info()).expect("a whole report"),
        crate::engine::client::EngineState::Serving,
        Box::new(|_| {}),
        crate::test_support::unsupervised(PREDECESSOR),
    )
    .expect("a client");
    let (accepted, all_accepted) = std::sync::mpsc::channel();
    let (drain, drained) = std::sync::mpsc::channel();
    let (ended, all_ended) = std::sync::mpsc::channel();
    std::thread::spawn(move || draining_engine(engine_end, REQUESTS, accepted, drained, ended));

    let leader = Leader::new_optional(
        vec![Some(Arc::new(predecessor))],
        &options,
        crate::config::ModelKind::Chat,
        Arc::new(Observer::new(observe_span(&options.service.update))),
        crate::test_support::recorder(),
        Arc::clone(&updater),
        Arc::clone(&epochs),
    )
    .expect("a leader");

    let mut streams = Vec::new();
    for _ in 0..REQUESTS {
        let (events, _) = leader.submit(generating()).await.expect("submitted");
        streams.push(events);
    }
    tokio::task::block_in_place(|| all_accepted.recv_timeout(Duration::from_secs(60)))
        .expect("the previous epoch holds every request");

    // The previous epoch drains: its requests' migratable ends are written, and held in the
    // network, before it reports that it drained.
    network.hold();
    drain.send(()).expect("the engine drains");
    tokio::task::block_in_place(|| all_ended.recv_timeout(Duration::from_secs(60)))
        .expect("the engine wrote its requests' ends");

    // An epoch update to a target on this host, with no trial.
    let mut target = serving.clone();
    target.engine.package = Some(proto::config::Package {
        directory: "/deployment".to_owned(),
        digest: "next".to_owned(),
        kernels: proto::config::Kernels::new(),
    });
    let mut launch = proto::config::EngineArgs::new(target.engine.clone());
    launch.epoch = 2;
    launch.host = host.clone();
    launch.engine = SUCCESSOR;
    launch.predecessor = Some(proto::request::wire::Predecessor {
        epoch: 1,
        ..Default::default()
    });
    let mut record = epochs.get(1).expect("the serving record");
    record.generation = None;
    let nodes = vec![Node::new(
        host.clone(),
        0,
        PREDECESSOR,
        PREDECESSOR,
        vec![proto::process::Scope {
            group: "model".to_owned(),
            rank: 0,
        }],
        target.engine.layout(),
        1,
    )];
    let switch = EpochSwitch {
        epoch: 2,
        record,
        launches: vec![(launch.clone(), Vec::new())],
        recompute: false,
        complete: false,
        share: core::WHOLE,
        relaunch: false,
        target_layouts: vec![target.engine.layout()],
        bystanders: Vec::new(),
    };
    let update = Update::epoch(
        1,
        target,
        recorded,
        "engine".to_owned(),
        nodes,
        switch,
        Duration::ZERO,
    );
    updater.apply(update).expect("no update is in flight");

    let directory = tempfile::tempdir().unwrap();
    let supervision = crate::test_support::Supervision::serve(|_| Ok(()));
    let control = Arc::new(
        EngineControl::new(
            &directory.path().join("requests.sock"),
            supervision.endpoint.to_string(),
            host.clone(),
            "deployment".to_owned(),
        )
        .unwrap(),
    );
    let (promote, promoted) = std::sync::mpsc::channel();
    let requests = directory.path().join("requests.sock");
    std::thread::spawn(move || target_engine(requests, SUCCESSOR, promoted));

    let epoch_target = EpochTarget {
        control,
        targets: vec![(launch, vec![(host, SUCCESSOR)])],
        moved: vec![0],
        config: Box::new(options.clone()),
        epoch: 2,
        keep: false,
        raised_fractions: Vec::new(),
    };
    let (registry, first, follower, update_options) = (
        Arc::clone(&leader.replicas),
        Arc::clone(&leader.replicas()[0]),
        Arc::clone(&updater),
        options.service.update.clone(),
    );
    let mut following = tokio::spawn(async move {
        Box::pin(registry.follow_epoch(&first, &follower, 1, &update_options, epoch_target)).await;
    });

    // The fakes take the update on: the target parks and is promoted, the previous epoch
    // reports that it drained, and the update, with no trial, commits.
    let deadline = Instant::now() + Duration::from_secs(60);
    let mut promote = Some(promote);
    loop {
        tokio::task::block_in_place(|| engines.run(&updater, BUILD));
        if let Some(promote) = promote.take_if(|_| {
            updater
                .phase_of(1)
                .is_some_and(|phase| phase != Phase::Preparing)
        }) {
            let _ = promote.send(());
        }
        if let Ok(followed) = tokio::time::timeout(Duration::from_millis(20), &mut following).await
        {
            followed.expect("the follower ends");
            break;
        }
        assert!(Instant::now() < deadline, "the update ends");
    }
    assert_eq!(
        updater.phase_of(1),
        Some(Phase::Committed),
        "the update committed"
    );

    // The previous epoch's requests' ends arrive after the update ended.
    network.release();
    for mut events in streams {
        let mut generated = 0;
        let end = loop {
            let event = tokio::time::timeout(Duration::from_secs(60), events.recv())
                .await
                .expect("the request ends");
            match event {
                Some(proto::request::Event::TextToken { .. }) => generated += 1,
                Some(event) if event.is_terminal() => break event,
                Some(_) => {}
                None => panic!("the request ended without a terminal event"),
            }
        };
        assert!(
            matches!(
                end,
                proto::request::Event::Finished {
                    completion_tokens: GENERATED,
                    ..
                }
            ),
            "the request finishes whole on the target: {end:?}"
        );
        assert_eq!(generated, GENERATED, "every token reaches the request");
    }
}

/// A replica whose lost engine does not start again keeps its requests waiting: the hold holds
/// them while the start runs and goes on holding once it failed, rather than closing and refusing
/// every request.
#[tokio::test]
async fn a_lost_engine_that_does_not_start_again_leaves_the_replica_holding() {
    let leader = crate::test_support::scripted_leader();
    let replica = Arc::clone(&leader.replicas()[0]);
    assert_eq!(replica.status().engine, proto::admin::ServingState::Serving);

    // The scripted replica has no engine control, so the start fails as it begins. It runs under
    // the replica's replacement lock: held here until the start waits for it, then handed over,
    // and taken again once the start ended.
    let replacing = replica.lock_replacing().await;
    replica.relaunch_lost();
    assert_eq!(replica.status().engine, proto::admin::ServingState::Holding);
    tokio::task::yield_now().await;
    drop(replacing);
    drop(replica.lock_replacing().await);

    let status = replica.status();
    assert_eq!(
        status.engine,
        proto::admin::ServingState::Holding,
        "{:?}",
        status.reason
    );
    leader.shutdown().await.unwrap();
}

/// An epoch update's target names the modules its predecessor serves: the packages that
/// predecessor's engines take from the committed configuration, without the deployment's where
/// none was read, and none at all where no built-in packages were.
#[test]
fn a_targets_predecessor_names_the_modules_its_engines_serve() {
    let mut config = Config::default();
    config.engine.builtins = Some(package("b", "k"));
    config.engine.package = Some(proto::config::Package {
        directory: "/srv/deployments/model".to_owned(),
        digest: "m".to_owned(),
        kernels: proto::config::Kernels::new(),
    });
    let engine = crate::config::engine_config(&config).unwrap();
    let deployment = engine.package.as_ref().expect("the deployment's package");

    let own_build = builder::sysroot::engine_build();
    let predecessor = predecessor_serving(4, &config, Some(&own_build), None, false, 16);
    assert_eq!(predecessor.epoch, 4);
    assert_eq!(predecessor.abi_identity, hlse::abi::IDENTITY);
    assert!(!predecessor.warm_sampled);
    assert_eq!(predecessor.active_rows, 16);
    assert_eq!(
        (
            predecessor.builtins.as_str(),
            predecessor.builtins_digest.as_str()
        ),
        engine.builtins.module()
    );
    assert_eq!(
        (
            predecessor.package.as_deref(),
            predecessor.package_digest.as_str()
        ),
        (
            Some(deployment.directory.as_str()),
            deployment.digest.as_str()
        )
    );

    // An explicit SDK ABI identity reported by the predecessor engine is preserved even across a
    // build change; a pre-fix engine of another build without an ABI identity leaves it empty so
    // the target does not attempt a cross-ABI precompile.
    let foreign_build = "2.0.0+0000000000000000";
    let explicit_abi = format!("{}-other", hlse::abi::IDENTITY);
    let with_explicit = predecessor_serving(
        4,
        &config,
        Some(foreign_build),
        Some(&explicit_abi),
        true,
        8,
    );
    assert_eq!(with_explicit.abi_identity, explicit_abi);
    assert!(with_explicit.warm_sampled);
    assert_eq!(with_explicit.active_rows, 8);
    let legacy_foreign = predecessor_serving(4, &config, Some(foreign_build), None, false, 0);
    assert!(legacy_foreign.abi_identity.is_empty());

    config.engine.package = None;
    let alone = predecessor_serving(4, &config, Some(&own_build), None, false, 0);
    assert_eq!((alone.package, alone.package_digest.as_str()), (None, ""));

    config.engine.builtins = None;
    assert!(
        predecessor_serving(4, &config, Some(&own_build), None, false, 0)
            .builtins
            .is_empty()
    );
}

/// Runs a scripted generation trial through `Replica::follow_generation` with two live streaming
/// requests (one that emits a token during the trial and one that does not), then rolls the trial
/// back with `failure` and emits post-rollback continuation tokens + finish on both streams.
async fn run_generation_trial_rollback_scenario(
    failure: proto::admin::Failure,
) -> (
    Leader,
    crate::leader::wal::RequestEvents,
    crate::leader::wal::RequestEvents,
    std::sync::mpsc::Sender<Vec<(proto::request::RequestId, Vec<proto::request::Event>)>>,
    crate::test_support::DelayedLink,
) {
    use proto::request::{Event, FinishReason, RequestId};

    const LAUNCH: u64 = 1;
    const BUILD: &str = "2.0.0+gen";

    let mut options = Config::default();
    options.checkpoint.served_model_name = Some(crate::test_support::SERVED_MODEL.to_owned());
    options.service.logging = crate::config::LoggingConfig {
        log_requests: false,
        log_stats: false,
        ..crate::config::LoggingConfig::default()
    };
    let host = crate::config::leader_host(&options);
    let epochs = Arc::new(crate::epoch::Epochs::default());
    let (mut engines, link) =
        crate::test_support::Engines::link(testkit::process::Refusals::default());
    engines.serve(LAUNCH);
    let processes = crate::supervision::processes::Processes::new(
        Arc::clone(&epochs),
        "deployment".to_owned(),
        link,
        crate::test_support::recorder(),
    );
    let updater = Arc::new(crate::updates::Updater::new(Arc::clone(&epochs), processes));
    let serving = Epoch::of(options.clone()).expect("the configuration resolves");
    let recorded = epochs.record(
        1,
        crate::epoch::EpochRecord {
            config: serving.engine.clone(),
            previous: None,
            status: proto::admin::EpochState::Serving,
            generation: Some(1),
        },
    );
    updater.adopt_records(Vec::new());

    // Scripted request link that accepts both requests and forwards events pushed on `emit_tx`.
    let (daemon_end, mut engine_end, network) = crate::test_support::DelayedLink::open();
    let writer = daemon_end.writer().expect("write half");
    let (emit_tx, emit_rx) = std::sync::mpsc::channel::<Vec<(RequestId, Vec<Event>)>>();
    let (accepted_tx, accepted_rx) = std::sync::mpsc::channel::<RequestId>();
    std::thread::spawn(move || {
        let mut accepted = 0usize;
        while accepted < 2 {
            let Ok(frame) = engine_end.recv_next::<proto::request::wire::ToEngine>() else {
                return;
            };
            let Some(submit) = submitted(&mut engine_end, frame) else {
                continue;
            };
            for request in submit.requests {
                let id = RequestId(request.id);
                let _ = accepted_tx.send(id);
                send_events(
                    &mut engine_end,
                    id,
                    vec![
                        scheduled(),
                        Event::TextToken {
                            id: 10 + request.id as u32,
                            logprob: None,
                        },
                    ],
                );
                accepted += 1;
            }
        }
        while let Ok(batch) = emit_rx.recv() {
            for (id, evs) in batch {
                send_events(&mut engine_end, id, evs);
            }
        }
    });

    let client = EngineClient::new(
        daemon_end,
        writer,
        1,
        crate::engine::client::EngineInfo::try_from(wire_info()).expect("info"),
        crate::engine::client::EngineState::Serving,
        Box::new(|_| {}),
        crate::test_support::unsupervised(LAUNCH),
    )
    .expect("client");

    let leader = Leader::new_optional(
        vec![Some(Arc::new(client))],
        &options,
        crate::config::ModelKind::Chat,
        Arc::new(Observer::new(observe_span(&options.service.update))),
        crate::test_support::recorder(),
        Arc::clone(&updater),
        Arc::clone(&epochs),
    )
    .expect("leader");

    let (mut emitted_stream, _) = leader.submit(generating()).await.expect("submit 1");
    let (mut clean_stream, _) = leader.submit(generating()).await.expect("submit 2");
    let emitted_id = tokio::task::block_in_place(|| {
        accepted_rx
            .recv_timeout(Duration::from_secs(10))
            .expect("req 1 accepted")
    });
    let clean_id = tokio::task::block_in_place(|| {
        accepted_rx
            .recv_timeout(Duration::from_secs(10))
            .expect("req 2 accepted")
    });

    // Drain pre-trial Scheduled + initial TextToken on both streams.
    let recv_t = Duration::from_secs(5);
    assert!(matches!(
        tokio::time::timeout(recv_t, emitted_stream.recv())
            .await
            .expect("emitted scheduled"),
        Some(Event::Scheduled { .. })
    ));
    assert!(matches!(
        tokio::time::timeout(recv_t, emitted_stream.recv())
            .await
            .expect("emitted pre-trial token"),
        Some(Event::TextToken { .. })
    ));
    assert!(matches!(
        tokio::time::timeout(recv_t, clean_stream.recv())
            .await
            .expect("clean scheduled"),
        Some(Event::Scheduled { .. })
    ));
    assert!(matches!(
        tokio::time::timeout(recv_t, clean_stream.recv())
            .await
            .expect("clean pre-trial token"),
        Some(Event::TextToken { .. })
    ));

    // Start a generation update with a long trial and drive it into `Phase::Trial`.
    let mut target = serving.clone();
    target.engine.builtins.digest = "next-gen".to_owned();
    let node = Node::new(
        host,
        0,
        LAUNCH,
        LAUNCH,
        vec![proto::process::Scope {
            group: "model".to_owned(),
            rank: 0,
        }],
        target.engine.layout(),
        1,
    );
    let number = 1;
    let update = Update::generation(
        number,
        target.clone(),
        recorded,
        "engine".to_owned(),
        vec![node],
        Duration::from_secs(3600),
    );
    updater.apply(update).expect("apply generation update");

    let replica = Arc::clone(&leader.replicas()[0]);
    let follower = Arc::clone(&updater);
    let update_opts = options.service.update.clone();
    let mut following = tokio::spawn(async move {
        replica
            .follow_generation(&follower, number, &update_opts, target, 2, Built::default())
            .await;
    });

    let deadline = Instant::now() + Duration::from_secs(15);
    while leader.wal().active_trial() != Some(number) {
        tokio::task::block_in_place(|| engines.run(&updater, BUILD));
        tokio::time::sleep(Duration::from_millis(10)).await;
        assert!(Instant::now() < deadline, "trial did not enter WAL");
    }

    // Emit one token on `emitted_stream` during the trial so it crosses `trial_start_emitted`,
    // leaving `clean_stream` with zero trial-emitted tokens.
    emit_tx
        .send(vec![(
            emitted_id,
            vec![Event::TextToken {
                id: 777,
                logprob: None,
            }],
        )])
        .expect("emit trial token");
    assert!(matches!(
        tokio::time::timeout(recv_t, emitted_stream.recv())
            .await
            .expect("trial token"),
        Some(Event::TextToken { id: 777, .. })
    ));

    // Roll back the active trial with the requested failure cause and let `follow_generation` end.
    updater.rollback(failure).expect("rollback active trial");
    loop {
        tokio::task::block_in_place(|| engines.run(&updater, BUILD));
        if let Ok(done) = tokio::time::timeout(Duration::from_millis(20), &mut following).await {
            done.expect("follow_generation finished");
            break;
        }
        assert!(
            Instant::now() < deadline,
            "follow_generation did not finish"
        );
    }
    assert_eq!(updater.phase_of(number), Some(Phase::RolledBack));
    assert_eq!(leader.wal().active_trial(), None);

    // Send post-rollback continuation tokens + clean finish on both streams.
    emit_tx
        .send(vec![
            (
                emitted_id,
                vec![
                    Event::TextToken {
                        id: 778,
                        logprob: None,
                    },
                    Event::Finished {
                        reason: FinishReason::Stop,
                        prompt_tokens: 4,
                        completion_tokens: 3,
                        stop_reason: None,
                    },
                ],
            ),
            (
                clean_id,
                vec![
                    Event::TextToken {
                        id: 888,
                        logprob: None,
                    },
                    Event::Finished {
                        reason: FinishReason::Stop,
                        prompt_tokens: 4,
                        completion_tokens: 2,
                        stop_reason: None,
                    },
                ],
            ),
        ])
        .expect("emit post-rollback continuation");

    (leader, emitted_stream, clean_stream, emit_tx, network)
}

/// A healthy trial rollback (`FailureKind::Decision`, as on operator `SIGINT` or controller
/// selection of kept options) clears WAL trial tracking without terminating healthy in-flight
/// streams, so streams continue uninterrupted on the kept generation.
#[tokio::test(flavor = "multi_thread")]
async fn healthy_generation_trial_rollback_keeps_inflight_streams_alive() {
    use proto::admin::{Failure, FailureKind};
    use proto::request::{Event, FinishReason};

    let (leader, mut emitted_stream, mut clean_stream, emit_tx, network) =
        run_generation_trial_rollback_scenario(Failure::new(
            FailureKind::Decision,
            "the command that submitted the change was interrupted".to_owned(),
        ))
        .await;

    let recv_t = Duration::from_secs(5);
    assert!(matches!(
        tokio::time::timeout(recv_t, emitted_stream.recv())
            .await
            .expect("emitted post-rb token"),
        Some(Event::TextToken { id: 778, .. })
    ));
    assert!(matches!(
        tokio::time::timeout(recv_t, emitted_stream.recv())
            .await
            .expect("emitted finish"),
        Some(Event::Finished {
            reason: FinishReason::Stop,
            ..
        })
    ));
    assert!(matches!(
        tokio::time::timeout(recv_t, clean_stream.recv())
            .await
            .expect("clean post-rb token"),
        Some(Event::TextToken { id: 888, .. })
    ));
    assert!(matches!(
        tokio::time::timeout(recv_t, clean_stream.recv())
            .await
            .expect("clean finish"),
        Some(Event::Finished {
            reason: FinishReason::Stop,
            ..
        })
    ));
    drop(emit_tx);
    drop(network);
    tokio::time::timeout(Duration::from_secs(5), leader.shutdown())
        .await
        .expect("leader shutdown")
        .unwrap();
}

/// A soft-fault trial rollback (`FailureKind::NonFiniteLogits`) invokes WAL soft-fault recovery,
/// cleanly terminating streams whose trial tokens already crossed `emitted_cursor` while leaving
/// streams with no trial-emitted tokens un-terminated to continue cleanly.
#[tokio::test(flavor = "multi_thread")]
async fn soft_fault_generation_trial_rollback_terminates_emitted_streams_and_restores_clean_ones() {
    use proto::admin::{Failure, FailureKind};
    use proto::request::{Event, FinishReason};

    let (leader, mut emitted_stream, mut clean_stream, emit_tx, network) =
        run_generation_trial_rollback_scenario(Failure::new(
            FailureKind::NonFiniteLogits,
            "non-finite logits for request 1".to_owned(),
        ))
        .await;

    let recv_t = Duration::from_secs(5);
    match tokio::time::timeout(recv_t, emitted_stream.recv())
        .await
        .expect("emitted WAL termination")
    {
        Some(Event::Error { message }) => {
            assert!(
                message.contains("emitted past cursor") && message.contains("non-finite logits"),
                "unexpected WAL termination message: {message}"
            );
        }
        other => panic!("expected clean WAL termination Event::Error, got {other:?}"),
    }

    // The stream with zero trial-emitted tokens was restored without error termination.
    assert!(matches!(
        tokio::time::timeout(recv_t, clean_stream.recv())
            .await
            .expect("clean post-rb token"),
        Some(Event::TextToken { id: 888, .. })
    ));
    assert!(matches!(
        tokio::time::timeout(recv_t, clean_stream.recv())
            .await
            .expect("clean finish"),
        Some(Event::Finished {
            reason: FinishReason::Stop,
            ..
        })
    ));
    drop(emit_tx);
    drop(network);
    tokio::time::timeout(Duration::from_secs(5), leader.shutdown())
        .await
        .expect("leader shutdown")
        .unwrap();
}

/// When a deployment omits `max_model_len` (`engine.model.max_model_len == 0`, checkpoint default),
/// `Leader::snapshot_replay_batches` must not set `max_row_tokens = Some(4)` and drop real traffic;
/// when `max_model_len > 0` is explicit, it enforces `max_model_len + MAX_FOLLOWUP_TOKENS`.
#[tokio::test]
async fn snapshot_replay_batches_accepts_real_traffic_when_max_model_len_is_unset() {
    use proto::replay::{ReplayBatch, ReplayKind, ReplayRow};

    let mut options = Config::default();
    options.checkpoint.served_model_name = Some(crate::test_support::SERVED_MODEL.to_owned());
    let epochs = Arc::new(crate::epoch::Epochs::default());
    let (_engines, link) =
        crate::test_support::Engines::link(testkit::process::Refusals::default());
    let processes = crate::supervision::processes::Processes::new(
        Arc::clone(&epochs),
        "deployment".to_owned(),
        link,
        crate::test_support::recorder(),
    );
    let updater = Arc::new(crate::updates::Updater::new(Arc::clone(&epochs), processes));
    let serving = Epoch::of(options.clone()).expect("the configuration resolves");
    let leader = Leader::new_optional(
        vec![None],
        &options,
        crate::config::ModelKind::Chat,
        Arc::new(Observer::new(observe_span(&options.service.update))),
        crate::test_support::recorder(),
        updater,
        epochs,
    )
    .expect("leader");

    // Record real multi-row traffic (20-token prompts > 4) into the leader's ReplayBuffer.
    for req_id in 1..=4_u64 {
        leader.replay_buffer().record_request_step(ReplayRow {
            request_id: req_id,
            prefix_tokens: Vec::new(),
            step_tokens: (0..20).map(|t| 100 + t + req_id as u32).collect(),
            followup_tokens: Vec::new(),
            seed: Some(req_id),
            kind: ReplayKind::Prefill,
            has_multimodal: false,
        });
    }
    leader.replay_buffer().flush();

    // 1. Unset `max_model_len == 0` (checkpoint default) must return the 4 real 20-token rows
    //    immediately rather than filtering them out and timing out.
    let mut unset = serving.engine.clone();
    unset.model.max_model_len = 0;
    unset.sanitizer.timeout = Duration::from_millis(50);
    let encoded = leader
        .snapshot_replay_batches(&unset, true)
        .await
        .expect("unset max_model_len must not filter out real >4-token requests");
    let batches: Vec<ReplayBatch> = service::msgpack::decode(&encoded).expect("decode batches");
    assert_eq!(batches.len(), 1);
    assert_eq!(batches[0].rows.len(), 4);
    assert_eq!(batches[0].rows[0].step_tokens.len(), 20);

    // 2. Explicit `max_model_len = 12` (`max_row_tokens = 12 + 4 = 16`) excludes the 20-token
    //    rows and accepts a 16-token row.
    let mut bounded = serving.engine.clone();
    bounded.model.max_model_len = 12;
    bounded.sanitizer.timeout = Duration::from_millis(30);
    assert!(
        leader
            .snapshot_replay_batches(&bounded, false)
            .await
            .expect("non-waiting empty snapshot")
            .is_empty(),
        "20-token rows exceed explicit max_model_len (12) + 4 = 16"
    );
    leader.replay_buffer().record_request_step(ReplayRow {
        request_id: 99,
        prefix_tokens: Vec::new(),
        step_tokens: (0..16).map(|t| 200 + t).collect(),
        followup_tokens: Vec::new(),
        seed: Some(99),
        kind: ReplayKind::Prefill,
        has_multimodal: false,
    });
    leader.replay_buffer().flush();
    let encoded_bounded = leader
        .snapshot_replay_batches(&bounded, true)
        .await
        .expect("16-token row fits max_model_len (12) + 4");
    let bounded_batches: Vec<ReplayBatch> =
        service::msgpack::decode(&encoded_bounded).expect("decode bounded batches");
    assert_eq!(bounded_batches.len(), 1);
    assert_eq!(bounded_batches[0].rows.len(), 1);
    assert_eq!(bounded_batches[0].rows[0].request_id, 99);
}

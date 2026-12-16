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
    let mut config = crate::config::engine_config(&crate::test_support::default_config()).unwrap();
    config.builtins = std::sync::Arc::new(builtins);
    config.package = package.map(std::sync::Arc::new);
    config
}

fn generation(paths: &[&str]) -> Vec<proto::reload::Change> {
    paths
        .iter()
        .map(|path| proto::reload::Change::new((*path).to_owned(), UpdateKind::Generation))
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
    // (built-in schedule) changes no kernels and stays on the `UpdateKind::Program` path.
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
    let launch = proto::config::EngineArgs::new(
        crate::config::engine_config(&crate::test_support::default_config()).unwrap(),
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
    let served = crate::test_support::default_config();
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
            UpdateKinds::of(&daemon).heaviest(),
            Some(UpdateKind::Step),
            "{daemon:?}"
        );
        assert!(!tunes(&daemon), "{daemon:?}");
    }
    for engine_step in [
        changed(&|target| target.engine.max_num_batched_tokens = std::num::NonZeroUsize::new(4096)),
        changed(&|target| {
            target.engine.scheduler.starvation_timeout = Some(Duration::from_secs(45));
        }),
        changed(&|target| {
            target.engine.scheduler.schedule_fuel = std::num::NonZeroU64::new(25_000_000).unwrap();
        }),
        changed(&|target| target.engine.kv_cache.lease = Some(Duration::from_secs(90))),
    ] {
        assert_eq!(
            UpdateKinds::of(&engine_step).heaviest(),
            Some(UpdateKind::Step),
            "{engine_step:?}"
        );
        assert!(tunes(&engine_step), "{engine_step:?}");
    }
    // A token budget wider than the serving one reaches prefill tiers the serving epoch did not
    // capture: a new epoch, whose ranks capture them. A narrower one is a step value.
    let mut budgeted = served.clone();
    budgeted.engine.max_num_batched_tokens = std::num::NonZeroUsize::new(4096);
    for (width, effect) in [(8192, UpdateKind::Epoch), (2048, UpdateKind::Step)] {
        let mut target = budgeted.clone();
        target.engine.max_num_batched_tokens = std::num::NonZeroUsize::new(width);
        let changes = proto::reload::changes(Some(&budgeted), &target);
        assert_eq!(
            UpdateKinds::of(&changes).heaviest(),
            Some(effect),
            "{width}"
        );
    }
    let mut unset = budgeted.clone();
    unset.engine.max_num_batched_tokens = None;
    let changes = proto::reload::changes(Some(&budgeted), &unset);
    assert_eq!(
        UpdateKinds::of(&changes).heaviest(),
        Some(UpdateKind::Epoch)
    );

    let order = changed(&|target| {
        target
            .engine
            .moe
            .expert_order
            .insert("model.layers.0.mlp".to_owned(), vec![1, 0]);
    });
    assert_eq!(UpdateKinds::of(&order).heaviest(), Some(UpdateKind::Order));
    assert!(!tunes(&order));
}

#[test]
fn a_layout_is_the_parallel_configuration_slots_and_kv_layout() {
    let served = crate::config::engine_config(&crate::test_support::default_config())
        .expect("the configuration resolves");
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
    leader.epochs().record_for_test(
        1,
        EpochStatus {
            epoch: 1,
            engine_config: crate::config::engine_config(&config).unwrap(),
            previous: None,
            status: hlse_core::updater::EpochRecordState::Serving,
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

async fn apply(leader: &Leader, target: Config) -> Result<ApplyKind, UpdateError> {
    let stated = ExplicitKeys::from_paths(Vec::new());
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
    assert_eq!(applied, ApplyKind::Unchanged);
    assert!(leader.updater().in_flight().is_none(), "no update started");

    let fewer = changed(&leader, |config| {
        config.engine.max_running_requests = std::num::NonZeroUsize::new(3).unwrap();
    });
    let moved = apply(&leader, fewer).await;
    assert!(
        !matches!(moved, Ok(ApplyKind::Unchanged)),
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
        !matches!(moved, Ok(ApplyKind::Unchanged)),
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
    record.engine_config.executable = "1.0.0+0123456789abcdef".to_owned();
    epochs.record_for_test(serving.number(), record);

    let current = changed(&leader, |_| {});
    assert!(
        leader.runs_other_build(),
        "the package again moves the engines to this daemon's build"
    );
    let applied = apply(&leader, current).await;
    assert!(
        !matches!(applied, Ok(ApplyKind::Unchanged)),
        "engines of another build are an epoch: {applied:?}"
    );
}

/// A leader serving epoch 1 through a scripted engine, which the test keeps to state what the
/// engine answers, with its node's processes supervised by `supervision`; the engine's request
/// link agreed on version `interface` of the engine interface, or this build's newest for `None`.
fn serving_scripted(
    supervision: &crate::test_support::Supervision,
    directory: &std::path::Path,
    interface: Option<u32>,
) -> (Leader, crate::test_support::ScriptedEngine) {
    let (client, engine) = crate::test_support::scripted_client(1, |_| Vec::new());
    let client = match interface {
        Some(version) => client.with_interface_for_test(version),
        None => client,
    };
    // The engine's process runs on the leader's host, where its world places its first rank.
    let host = crate::config::leader_host(&crate::test_support::default_config());
    let leader = crate::test_support::leader_over(
        crate::test_support::SERVED_MODEL.to_owned(),
        vec![Arc::new(client.on_host(&host))],
    );
    let config = leader.serving_config();
    let serving = crate::config::engine_config(&config).unwrap();
    for replica in leader.replicas() {
        replica.set_control(supervised_control(supervision, directory, &config));
        replica.set_served(proto::config::EngineArgs::new(serving.clone()));
    }
    leader.epochs().record_for_test(
        1,
        EpochStatus {
            epoch: 1,
            engine_config: serving,
            previous: None,
            status: hlse_core::updater::EpochRecordState::Serving,
            generation: Some(1),
        },
    );
    (leader, engine)
}

/// A node whose description of a target states that it holds none of the target's weights yet:
/// each rank reads all of them, on the GPUs the launch names.
fn describing_nothing_retained() -> crate::test_support::Supervision {
    crate::test_support::Supervision::describing(
        |_| Ok(()),
        Box::new(|args| {
            let devices = rank_devices(&args.engine_config);
            let ranks = devices.len();
            Ok(proto::config::Description {
                devices,
                local: vec![vec![0; ranks]; ranks],
                seconds: vec![vec![0.0; ranks]; ranks],
            })
        }),
    )
}

/// The serving configuration of `leader` with the deployment's package at source digest
/// `digest`: a change of the modules alone, whose options declare a generation.
fn with_package(leader: &Leader, digest: &str) -> Config {
    changed(leader, |config| {
        config.engine.package = Some(proto::config::Package {
            directory: "/srv/deployment".to_owned(),
            digest: digest.to_owned(),
            kernels: proto::config::Kernels::new(),
        });
    })
}

/// A change of the deployment's package whose model reads weights the serving epoch does not
/// hold (here another layout of the routed experts' scales) changes the epoch's weights: it is
/// planned as an epoch, and the change states that its modules made it one. The same change
/// whose model reads only the serving weights stays the generation (here the program) its
/// options declare.
#[tokio::test(flavor = "multi_thread")]
async fn modules_that_read_other_weights_are_an_epoch() {
    let supervision = describing_nothing_retained();
    let directory = tempfile::tempdir().unwrap();
    let (leader, engine) = serving_scripted(&supervision, directory.path(), None);

    *service::lock(&engine.added) = Box::new(|_| proto::request::wire::AddedWeights {
        weights: 48,
        bytes: 1_509_949_440,
        first: Some(
            "model.language_model.layers.0.mlp.experts.0.up_proj.weight_scale in layout \
             interleaved16_swizzled_128x4"
                .to_owned(),
        ),
    });
    let relaid = apply(&leader, with_package(&leader, "relaid")).await;
    match relaid {
        Ok(ApplyKind::Update { report, weights }) => {
            assert_eq!(report.change, proto::admin::ChangeForm::Epoch);
            assert!(
                weights,
                "the change states that its modules made it an epoch"
            );
        }
        other => panic!("modules that read other weights start an epoch update: {other:?}"),
    }
    leader.shutdown().await.unwrap();

    let directory = tempfile::tempdir().unwrap();
    let (leader, engine) = serving_scripted(&supervision, directory.path(), None);
    let kept = apply(&leader, with_package(&leader, "kept")).await;
    match kept {
        Ok(ApplyKind::Update { report, weights }) => {
            assert_ne!(report.change, proto::admin::ChangeForm::Epoch);
            assert!(!weights);
        }
        other => panic!("modules over the serving weights start a generation's update: {other:?}"),
    }
    // The program the update asks of the engine is never answered; the update ends with the
    // leader.
    drop(engine);
    leader.shutdown().await.unwrap();
}

/// A change of the modules whose serving engine speaks an engine interface too old to tell which
/// weights the target's modules read (an engine started while its daemon could still roll back
/// to an earlier image) is planned as an epoch, which is right whatever the modules read, and
/// the change states that its modules made it one.
#[tokio::test(flavor = "multi_thread")]
async fn modules_whose_engine_cannot_tell_their_weights_are_an_epoch() {
    let supervision = describing_nothing_retained();
    let directory = tempfile::tempdir().unwrap();
    let older = proto::ADDED_WEIGHTS - 1;
    let (leader, _engine) = serving_scripted(&supervision, directory.path(), Some(older));

    let changed = apply(&leader, with_package(&leader, "untold")).await;
    match changed {
        Ok(ApplyKind::Update { report, weights }) => {
            assert_eq!(report.change, proto::admin::ChangeForm::Epoch);
            assert!(
                weights,
                "the change states that its modules made it an epoch"
            );
        }
        other => panic!("modules whose engine cannot tell start an epoch update: {other:?}"),
    }
    leader.shutdown().await.unwrap();
}

/// A change of the deployment's package whose model the serving engine is asked about (which
/// weights it reads that the serving ranks do not serve) reaches that engine only once every host
/// of the engine's world was given the target's source and kernel sources: the ranks of a peer's
/// host open the model of the target's modules under kernel sources they read by digest from
/// their own host, so a kernel file the serving generation never named must be there when the
/// question arrives, the first time the deployment names it.
#[tokio::test(flavor = "multi_thread")]
async fn every_host_of_the_asked_world_holds_the_target_kernel_sources_first() {
    const PEER: &str = "peer-host";
    const DIGEST: &str = "deployment-with-norm";
    const KERNEL: &str = "b3fcf564bdd0937fd5473b97ac7b10ab012daba1402bfcc3b11d25249a1b7976";

    let supervision = describing_nothing_retained();
    let directory = tempfile::tempdir().unwrap();

    // One world over two hosts: rank 0 and the scheduler on the leader's host, rank 1 on the
    // peer's, each host's ranks in one engine process.
    let mut options = crate::test_support::default_config();
    options.checkpoint.model = Some(crate::test_support::SERVED_MODEL.to_owned());
    options.placement.tensor_parallel_size = std::num::NonZeroUsize::new(2).unwrap();
    options.placement.device.worker_hosts = vec![PEER.to_owned()];
    // The generation the change starts verifies nothing here, so it waits for no replayed
    // traffic: the test reads what the hosts held when the question was asked, before it.
    options.diagnostics.sanitizer.enabled = false;
    let host = crate::config::leader_host(&options);
    let (scheduler, engine) = crate::test_support::scripted_client(1, |_| Vec::new());
    // The peer's engine process is supervised by the test's node, which stops it at the end.
    let (peer_end, peer_engine) = std::os::unix::net::UnixStream::pair().unwrap();
    let reader = service::Connection::new(peer_end).unwrap();
    let writer = reader.writer().unwrap();
    let peer = EngineClient::new(
        reader,
        writer,
        1,
        crate::test_support::engine_info(),
        crate::engine::client::EngineState::Serving,
        Box::new(|_| {}),
        crate::engine::client::EngineProcess {
            engine: 2,
            processes: supervision.processes.clone(),
            control: None,
        },
    )
    .unwrap()
    .on_host(PEER);
    let world = scheduler.on_host(&host).with_peers(vec![peer]);
    let leader = crate::test_support::leader_serving(
        options,
        crate::config::ModelKind::Chat,
        vec![Arc::new(world)],
    );
    let config = leader.serving_config();
    let serving = crate::config::engine_config(&config).unwrap();
    assert_eq!(
        crate::engine::control::world_hosts(&serving)
            .unwrap()
            .into_iter()
            .map(|ranks| ranks.host)
            .collect::<Vec<_>>(),
        [host.clone(), PEER.to_owned()],
        "the serving world spans the leader's host and the peer's"
    );
    for replica in leader.replicas() {
        replica.set_control(supervised_control(&supervision, directory.path(), &config));
        replica.set_served(proto::config::EngineArgs::new(serving.clone()));
    }
    leader.epochs().record_for_test(
        1,
        EpochStatus {
            epoch: 1,
            engine_config: serving,
            previous: None,
            status: hlse_core::updater::EpochRecordState::Serving,
            generation: Some(1),
        },
    );

    // What the supervision was asked to copy when the engine is asked the question: the hosts
    // the engine reads the target's sources on hold what was copied to them by then.
    let copies = supervision.copies();
    let held_when_asked = Arc::new(std::sync::Mutex::new(None));
    let held = Arc::clone(&held_when_asked);
    *service::lock(&engine.added) = Box::new(move |_| {
        *service::lock(&held) = Some(service::lock(&copies).clone());
        proto::request::wire::AddedWeights::default()
    });

    let target = changed(&leader, |config| {
        config.engine.package = Some(proto::config::Package {
            directory: "/srv/deployment".to_owned(),
            digest: DIGEST.to_owned(),
            kernels: [(
                "two-pass-rms-norm".to_owned(),
                [("two_pass_rms_norm.cu".to_owned(), KERNEL.to_owned())].into(),
            )]
            .into(),
        });
    });
    let applied = apply(&leader, target).await;
    assert!(
        matches!(applied, Ok(ApplyKind::Update { weights: false, .. })),
        "modules over the serving weights start the update their options declare: {applied:?}"
    );

    let held = service::lock(&held_when_asked)
        .take()
        .expect("the serving engine was asked which weights the target's modules read");
    for asked in [host.as_str(), PEER] {
        assert!(
            held.iter().any(|copy| copy.host == asked
                && copy.digest == DIGEST
                && copy.kernels.contains_key(KERNEL)),
            "{asked} holds the target's source and its kernel source before the engine is asked: \
             copies by then {held:?}"
        );
    }

    // The program the update asks of the engine is never answered; the update ends with the
    // leader, and the peer's engine ends its link as the scheduler's does.
    drop(engine);
    drop(peer_engine);
    leader.shutdown().await.unwrap();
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
    let record = |epoch, status| EpochStatus {
        epoch,
        engine_config: engine_config.clone(),
        previous: None,
        status,
        generation: Some(1),
    };
    let epochs = leader.epochs();
    epochs.record_for_test(1, record(1, hlse_core::updater::EpochRecordState::Serving));
    epochs.record_for_test(2, record(2, hlse_core::updater::EpochRecordState::Trial));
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
    let mut config = crate::test_support::default_config();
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
    let recorded = leader.epochs().record_for_test(
        1,
        EpochStatus {
            epoch: 1,
            engine_config: serving.clone(),
            previous: None,
            status: hlse_core::updater::EpochRecordState::Serving,
            generation: Some(1),
        },
    );

    // The target differs from the serving epoch in the built-in packages' host code alone.
    let mut target = Epoch::of(config).unwrap();
    std::sync::Arc::make_mut(&mut target.engine.builtins).digest = "next".to_owned();
    let node = update::node(
        "host-0".to_owned(),
        0,
        launch,
        launch,
        Vec::new(),
        target.engine.layout(),
        1,
    );
    let number = 2;
    let update = update::program(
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
        Arc::clone(&leader.wal),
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
    assert_eq!(updates.phase_of(number), Some(Stage::Abandoned));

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
    assert_eq!(updates.phase_of(number), Some(Stage::Abandoned));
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
        let mut config = crate::test_support::default_config();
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
    let mut config = crate::test_support::default_config();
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
                session: None,
                owner: None,
                endpoint: None,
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
            stage: String::new(),
            fault: None,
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
                    session: None,
                    owner: None,
                    endpoint: None,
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

    let mut options = crate::test_support::default_config();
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
    updater.adopt_records(
        vec![(
            1,
            EpochStatus {
                epoch: 1,
                engine_config: serving.engine.clone(),
                previous: None,
                status: hlse_core::updater::EpochRecordState::Serving,
                generation: Some(1),
            },
        )],
        Vec::new(),
    );
    let recorded = epochs.recorded(1).expect("serving epoch adopted");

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
        Arc::new(Observer::new(observe_span(&options))),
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
    target.engine.package = Some(std::sync::Arc::new(proto::config::Package {
        directory: "/deployment".to_owned(),
        digest: "next".to_owned(),
        kernels: proto::config::Kernels::new(),
    }));
    let mut launch = proto::config::EngineArgs::new(target.engine.clone());
    launch.epoch = 2;
    launch.host = host.clone();
    launch.engine = SUCCESSOR;
    launch.predecessor = Some(proto::request::wire::Predecessor {
        epoch: 1,
        ..Default::default()
    });
    let mut record = epochs.get(1).expect("the serving record");
    record.epoch = 2;
    record.generation = None;
    let nodes = vec![update::node(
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
    let launches = vec![(launch.clone(), Vec::new())];
    let target_layouts = vec![target.engine.layout()];
    let plan = update::epoch_plan(
        &record,
        &launches,
        &target_layouts,
        &[],
        (false, false, core::WHOLE, false),
    );
    let update = update::epoch(
        (1, recorded, "engine".to_owned()),
        target,
        nodes,
        Duration::ZERO,
        plan,
        record,
        launches,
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
        fraction_boosts: crate::leader::replica::FractionBoosts::new(),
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
                .is_some_and(|phase| phase != Stage::Preparing)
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
        Some(Stage::Committed),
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

/// A replica whose restart fails (`relaunch_lost`, `recover`, or `recover_with`) transitions
/// through the single unified restart path and closes its hold with the failure reason instead of
/// stranding waiting requests indefinitely in `GateTarget::Waiting`.
#[tokio::test]
async fn a_failed_replica_restart_closes_the_hold_and_wakes_waiters() {
    let leader = crate::test_support::scripted_leader();
    let replica = Arc::clone(&leader.replicas()[0]);
    assert_eq!(replica.status().engine, proto::admin::ServingState::Serving);

    // Hold the replacement lock so `relaunch_lost` enters `Holding`, park a caller waiting on
    // `hold.ready(None)`, then release the lock so the launch fails (no engine control attached).
    let replacing = replica.lock_replacing().await;
    replica.relaunch_lost();
    assert_eq!(replica.status().engine, proto::admin::ServingState::Holding);
    let waiter = tokio::spawn({
        let replica = Arc::clone(&replica);
        async move { replica.hold_ready_for_test().await }
    });
    tokio::task::yield_now().await;
    drop(replacing);
    drop(replica.lock_replacing().await);

    let status = replica.status();
    assert_eq!(
        status.engine,
        proto::admin::ServingState::Closed,
        "failed relaunch_lost must close the hold rather than stranding in Holding: {:?}",
        status.reason
    );
    assert!(
        status
            .reason
            .as_deref()
            .is_some_and(|r| r.contains("no engine control")),
        "expected failure reason, got {:?}",
        status.reason
    );
    let waited = tokio::time::timeout(Duration::from_secs(2), waiter)
        .await
        .expect("waiting caller must wake promptly when restart closes hold")
        .expect("waiter task did not panic");
    assert!(
        matches!(
            waited,
            Err(crate::engine::client::SubmitError::Unavailable(_))
        ),
        "expected Unavailable error, got {waited:?}"
    );

    // `recover_with` failing on a closed replica must ALSO restore prior config AND leave the
    // hold closed (never stranded in `Holding`).
    let config = replica.config();
    let args = proto::config::EngineArgs::new(
        crate::config::engine_config(&config).expect("default engine config"),
    );
    assert!(replica.recover_with(config, args).await.is_err());
    assert_eq!(
        replica.status().engine,
        proto::admin::ServingState::Closed,
        "failed recover_with must never strand the hold in Holding"
    );

    leader.shutdown().await.unwrap();
}

/// Verifies the single-ledger RAII `FractionBoostGuard`:
/// 1. Borrow raises fractions once and rejects concurrent double-borrows on the same replica;
/// 2. Dropping the guard without commit/restore automatically sends `LowerFractions(baseline)`
///    and clears the ledger;
/// 3. If restoring `LowerFractions` fails on a live engine, the error is surfaced (never
///    discarded) and the ledger retains the active boost so daemon state never diverges.
#[tokio::test]
async fn fraction_boost_guard_restores_on_drop_and_preserves_ledger_on_restore_error() {
    use proto::request::wire::{self, from_engine, to_engine};
    use std::os::unix::net::UnixStream;

    let (daemon_stream, engine_stream) = UnixStream::pair().unwrap();
    let reader = service::Connection::new(daemon_stream.try_clone().unwrap()).unwrap();
    let writer = service::Connection::new(daemon_stream).unwrap();
    let mut engine = service::Connection::new(engine_stream).unwrap();
    let recorded: Arc<std::sync::Mutex<Vec<f64>>> = Arc::new(std::sync::Mutex::new(Vec::new()));
    let fail_next_lower = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let recorded_bg = Arc::clone(&recorded);
    let fail_bg = Arc::clone(&fail_next_lower);

    let engine_thread = std::thread::spawn(move || {
        while let Ok((frame, _)) = engine.recv_next_with::<wire::ToEngine>() {
            match frame.kind {
                Some(to_engine::Kind::Engine(wire::EngineCommand {
                    kind: Some(wire::engine_command::Kind::ResizeCache(resize)),
                })) => {
                    service::lock(&recorded_bg).push(resize.deployment_fraction);
                    let error = if fail_bg.swap(false, std::sync::atomic::Ordering::SeqCst) {
                        "simulated lower failure".to_owned()
                    } else {
                        String::new()
                    };
                    let _ = engine.deliver(&wire::FromEngine {
                        kind: Some(from_engine::Kind::Operated(wire::Operated {
                            id: resize.id,
                            error,
                            reports: None,
                        })),
                    });
                }
                Some(to_engine::Kind::Engine(wire::EngineCommand {
                    kind: Some(wire::engine_command::Kind::Shutdown(_)),
                })) => break,
                _ => {}
            }
        }
    });

    let client = Arc::new(
        crate::engine::client::EngineClient::new(
            reader,
            writer,
            1,
            crate::test_support::engine_info(),
            crate::engine::client::EngineState::Serving,
            Box::new(|_| {}),
            crate::test_support::unsupervised(1),
        )
        .expect("engine client"),
    );
    let mut config = Config::default();
    config.engine.mem_fraction_static = Some(0.6);
    let mut engine_cfg = crate::config::engine_config(&config).expect("engine config");
    engine_cfg.mem_fraction_static = 0.6;

    let leader = crate::test_support::leader_serving(
        config,
        crate::config::ModelKind::Chat,
        vec![Arc::clone(&client)],
    );
    let replica = Arc::clone(&leader.replicas()[0]);
    replica.set_served(proto::config::EngineArgs::new(engine_cfg.clone()));

    let mut higher = engine_cfg.clone();
    higher.mem_fraction_static = 0.85;

    // 1. Borrow raises 0.6 -> 0.85, records in ledger, and rejects double-borrow.
    let guard = replica
        .borrow_fraction_boost(&higher)
        .await
        .expect("borrow boost")
        .expect("higher target needs boost");
    assert!(replica.has_active_fraction_boost());
    assert!(
        replica.borrow_fraction_boost(&higher).await.is_err(),
        "single ledger must reject double borrow on the same replica"
    );

    // 2. Dropping the guard without commit/restore automatically spawns restore to 0.6.
    drop(guard);
    tokio::time::timeout(Duration::from_secs(2), async {
        while replica.has_active_fraction_boost() {
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    })
    .await
    .expect("dropped FractionBoostGuard must restore automatically");
    assert_eq!(*service::lock(&recorded), vec![0.85, 0.6]);

    // 3. Explicit restore failure surfaces error AND keeps ledger active rather than silently
    //    desynchronizing daemon state from the engine.
    let guard2 = replica
        .borrow_fraction_boost(&higher)
        .await
        .expect("second borrow")
        .expect("boost guard");
    let boosts = crate::leader::replica::FractionBoosts::new();
    boosts.push(guard2);
    fail_next_lower.store(true, std::sync::atomic::Ordering::SeqCst);
    let failures = boosts.restore_except(&[]).await;
    assert_eq!(failures.len(), 1, "restore failure must not be discarded");
    assert!(
        failures[0].1.contains("simulated lower failure"),
        "expected failure reason, got {:?}",
        failures
    );
    assert!(
        replica.has_active_fraction_boost(),
        "failed restore must keep ledger boost active so daemon state stays consistent"
    );

    // 4. Explicit reconciliation on the still-living engine retries LowerFractions(baseline=0.6)
    //    and clears the ledger once the transient failure passes.
    replica
        .reconcile_fraction_boost()
        .await
        .expect("reconcile_fraction_boost must recover after transient failure");
    assert!(!replica.has_active_fraction_boost());
    assert_eq!(*service::lock(&recorded), vec![0.85, 0.6, 0.85, 0.6, 0.6]);

    // 5. After another failed restore on the same live engine, a subsequent borrow reuses the
    //    authoritative original baseline (0.6) instead of permanently bricking the replica.
    let guard3 = replica
        .borrow_fraction_boost(&higher)
        .await
        .expect("third borrow")
        .expect("boost guard");
    fail_next_lower.store(true, std::sync::atomic::Ordering::SeqCst);
    assert!(guard3.restore().await.is_err());
    assert!(replica.has_active_fraction_boost());

    let mut even_higher = engine_cfg.clone();
    even_higher.mem_fraction_static = 0.90;
    let guard4 = replica
        .borrow_fraction_boost(&even_higher)
        .await
        .expect("borrow after transient restore failure must reuse original baseline")
        .expect("boost guard");
    guard4
        .restore()
        .await
        .expect("subsequent restore returns to original 0.6 baseline");
    assert!(!replica.has_active_fraction_boost());
    assert_eq!(
        *service::lock(&recorded),
        vec![0.85, 0.6, 0.85, 0.6, 0.6, 0.85, 0.6, 0.90, 0.6]
    );

    // 6. After a failed restore whose boosted engine then dies / is replaced, the stale Weak
    //    ledger entry auto-retires immediately so a fresh engine can borrow cleanly.
    let guard5 = replica
        .borrow_fraction_boost(&higher)
        .await
        .expect("fifth borrow")
        .expect("boost guard");
    fail_next_lower.store(true, std::sync::atomic::Ordering::SeqCst);
    assert!(guard5.restore().await.is_err());
    assert!(replica.has_active_fraction_boost());

    client.detach();
    let _ = engine_thread.join();
    // Wait briefly for `EngineClient::is_alive()` to observe link closure.
    tokio::time::timeout(Duration::from_secs(2), async {
        while client.is_alive() {
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    })
    .await
    .expect("detached client terminates");
    assert!(
        !replica.has_active_fraction_boost(),
        "dead boosted engine must auto-retire stale fraction ledger entry"
    );

    // Attach replacement engine B and verify borrow works immediately with zero bricking.
    let (daemon_b, engine_b) = UnixStream::pair().unwrap();
    let mut engine_conn_b = service::Connection::new(engine_b).unwrap();
    let engine_thread_b = std::thread::spawn(move || {
        while let Ok((msg, _)) = engine_conn_b.recv_next_with::<wire::ToEngine>() {
            if let Some(to_engine::Kind::Engine(wire::EngineCommand {
                kind: Some(wire::engine_command::Kind::ResizeCache(resize)),
            })) = msg.kind
            {
                let _ = engine_conn_b.deliver(&wire::FromEngine {
                    kind: Some(from_engine::Kind::Operated(wire::Operated {
                        id: resize.id,
                        error: String::new(),
                        reports: None,
                    })),
                });
            }
        }
    });
    let client_b = Arc::new(
        crate::engine::client::EngineClient::new(
            service::Connection::new(daemon_b.try_clone().unwrap()).unwrap(),
            service::Connection::new(daemon_b).unwrap(),
            2,
            crate::test_support::engine_info(),
            crate::engine::client::EngineState::Serving,
            Box::new(|_| {}),
            crate::test_support::unsupervised(2),
        )
        .unwrap(),
    );
    replica.enter_update(Some(Arc::clone(&client_b)), false);
    let guard_b = replica
        .borrow_fraction_boost(&higher)
        .await
        .expect("replacement engine B must borrow cleanly after dead engine A")
        .expect("boost guard on B");
    guard_b.commit();
    assert!(!replica.has_active_fraction_boost());

    client_b.detach();
    let _ = engine_thread_b.join();
}

/// An epoch update's target names the modules its predecessor serves: the packages that
/// predecessor's engines take from the committed configuration, without the deployment's where
/// none was read, and none at all where no built-in packages were.
#[test]
fn a_targets_predecessor_names_the_modules_its_engines_serve() {
    let mut config = crate::test_support::default_config();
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

    let mut options = crate::test_support::default_config();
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
    updater.adopt_records(
        vec![(
            1,
            EpochStatus {
                epoch: 1,
                engine_config: serving.engine.clone(),
                previous: None,
                status: hlse_core::updater::EpochRecordState::Serving,
                generation: Some(1),
            },
        )],
        Vec::new(),
    );
    let recorded = epochs.recorded(1).expect("serving epoch adopted");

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
        Arc::new(Observer::new(observe_span(&options))),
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

    // Start a generation update with a long trial and drive it into `Stage::Trial`.
    let mut target = serving.clone();
    std::sync::Arc::make_mut(&mut target.engine.builtins).digest = "next-gen".to_owned();
    let node = update::node(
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
    let update = update::generation(
        number,
        target.clone(),
        recorded,
        "engine".to_owned(),
        vec![node],
        Duration::from_secs(3600),
    );
    updater.apply(update).expect("apply generation update");

    let replicas = Arc::clone(&leader.replicas);
    let wal = Arc::clone(&leader.wal);
    let follower = Arc::clone(&updater);
    let update_opts = options.service.update.clone();
    let mut following = tokio::spawn(async move {
        replicas
            .follow_generation(
                &wal,
                &follower,
                number,
                &update_opts,
                Box::new(target),
                2,
                Built::default(),
                None,
            )
            .await;
    });

    let deadline = Instant::now() + Duration::from_secs(15);
    while leader.wal().active_trial() != Some(number) {
        tokio::task::block_in_place(|| engines.run(&updater, BUILD));
        tokio::time::sleep(Duration::from_millis(10)).await;
        assert!(Instant::now() < deadline, "trial did not enter WAL");
    }

    // Emit one token on `emitted_stream` during the trial so it becomes untrusted on epoch 1,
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
    assert_eq!(updater.phase_of(number), Some(Stage::RolledBack));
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
        Box::pin(run_generation_trial_rollback_scenario(Failure::new(
            FailureKind::Decision,
            "the command that submitted the change was interrupted".to_owned(),
        )))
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

/// An untrusted trial rollback (`FailureKind::NonFiniteLogits`) terminates only streams that
/// emitted trial tokens on the trial epoch while leaving streams with no trial-emitted tokens
/// un-terminated to continue cleanly.
#[tokio::test(flavor = "multi_thread")]
async fn soft_fault_generation_trial_rollback_terminates_emitted_streams_and_restores_clean_ones() {
    use proto::admin::{Failure, FailureKind};
    use proto::request::{Event, FinishReason};

    let (leader, mut emitted_stream, mut clean_stream, emit_tx, network) =
        Box::pin(run_generation_trial_rollback_scenario(Failure::new(
            FailureKind::NonFiniteLogits,
            "non-finite logits for request 1".to_owned(),
        )))
        .await;

    let recv_t = Duration::from_secs(5);
    match tokio::time::timeout(recv_t, emitted_stream.recv())
        .await
        .expect("emitted WAL termination")
    {
        Some(Event::Error { message }) => {
            assert!(
                message.contains("untrusted trial tokens") && message.contains("non-finite logits"),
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

/// A leader with no engine, whose replay ring the update path snapshots, with its serving epoch
/// and the scripted engines its processes link to, which live as long as the caller keeps them.
fn replay_leader() -> (Leader, Epoch, crate::test_support::Engines) {
    let mut options = crate::test_support::default_config();
    options.checkpoint.served_model_name = Some(crate::test_support::SERVED_MODEL.to_owned());
    let epochs = Arc::new(crate::epoch::Epochs::default());
    let (engines, link) = crate::test_support::Engines::link(testkit::process::Refusals::default());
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
        Arc::new(Observer::new(observe_span(&options))),
        crate::test_support::recorder(),
        updater,
        epochs,
    )
    .expect("leader");
    (leader, serving, engines)
}

/// One real prefill row of `tokens` prompt tokens for request `request_id`.
fn prefill_row(request_id: u64, tokens: u32) -> proto::replay::ReplayRow {
    proto::replay::ReplayRow {
        request_id,
        prefix_tokens: Vec::new(),
        step_tokens: (0..tokens).map(|t| 100 + t + request_id as u32).collect(),
        followup_tokens: Vec::new(),
        seed: Some(request_id),
        kind: proto::replay::ReplayKind::Prefill,
        has_multimodal: false,
    }
}

/// When a deployment omits `max_model_len` (`engine.model.max_model_len == 0`, checkpoint default),
/// `Leader::snapshot_replay_batches` must not set `max_row_tokens = Some(4)` and drop real traffic;
/// when `max_model_len > 0` is explicit, it enforces `max_model_len + MAX_FOLLOWUP_TOKENS`.
#[tokio::test]
async fn snapshot_replay_batches_accepts_real_traffic_when_max_model_len_is_unset() {
    use proto::replay::{ReplayBatch, ReplayKind, ReplayRow};

    let (leader, serving, _engines) = replay_leader();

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
        .snapshot_replay_batches(&unset, ReplayWait::Always)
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
            .snapshot_replay_batches(&bounded, ReplayWait::Never)
            .await
            .expect("non-waiting empty snapshot")
            .is_empty(),
        "20-token rows exceed explicit max_model_len (12) + 4 = 16"
    );
    // 3. A single 16-token row is what the deployment served within the bound: a generation's
    //    update verifies on it at once instead of waiting for more concurrent requests.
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
    let encoded_single = leader
        .snapshot_replay_batches(&bounded, ReplayWait::Always)
        .await
        .expect("a single served row is verified on without a wait");
    let single_batches: Vec<ReplayBatch> =
        service::msgpack::decode(&encoded_single).expect("decode single-row batches");
    assert_eq!(single_batches.len(), 1);
    assert_eq!(single_batches[0].rows.len(), 1);
    assert_eq!(single_batches[0].rows[0].request_id, 99);

    // 4. Four concurrent 16-token rows fit max_model_len (12) + 4 and form a full calibration
    //    batch, which the update takes in place of the single row.
    for req_id in 100..104_u64 {
        leader.replay_buffer().record_request_step(ReplayRow {
            request_id: req_id,
            prefix_tokens: Vec::new(),
            step_tokens: (0..16).map(|t| 300 + t + req_id as u32).collect(),
            followup_tokens: Vec::new(),
            seed: Some(req_id),
            kind: ReplayKind::Prefill,
            has_multimodal: false,
        });
    }
    leader.replay_buffer().flush();
    let encoded_bounded = leader
        .snapshot_replay_batches(&bounded, ReplayWait::Always)
        .await
        .expect("four 16-token rows fit max_model_len (12) + 4");
    let bounded_batches: Vec<ReplayBatch> =
        service::msgpack::decode(&encoded_bounded).expect("decode bounded batches");
    assert_eq!(bounded_batches.len(), 1);
    assert_eq!(
        bounded_batches[0].rows.len(),
        proto::replay::TARGET_CALIBRATION_ROWS
    );
    assert!(
        bounded_batches[0]
            .rows
            .iter()
            .all(|row| row.step_tokens.len() == 16)
    );
}

/// An update whose ring holds batches of fewer concurrent requests than a full calibration batch
/// does not wait, whatever its form: it calibrates on the newest rows of every request the ring
/// recorded, which outnumber the widest batch served.
#[tokio::test]
async fn an_update_calibrates_on_every_request_served_without_waiting() {
    use proto::replay::ReplayBatch;

    let (leader, serving, _engines) = replay_leader();
    let mut engine = serving.engine.clone();
    // A wait would outlast the test's own timeout below.
    engine.sanitizer.timeout = Duration::from_secs(600);

    leader
        .replay_buffer()
        .record_batch(vec![prefill_row(1, 8), prefill_row(2, 8)]);
    leader.replay_buffer().record_batch(vec![prefill_row(3, 8)]);

    for wait in [
        ReplayWait::Always,
        ReplayWait::WhileServed,
        ReplayWait::Never,
    ] {
        let encoded = tokio::time::timeout(
            Duration::from_secs(5),
            leader.snapshot_replay_batches(&engine, wait),
        )
        .await
        .unwrap_or_else(|_| panic!("{wait:?}: the update waited although the ring served rows"))
        .expect("the served rows are verified on");
        let batches: Vec<ReplayBatch> = service::msgpack::decode(&encoded).expect("decode");
        assert_eq!(batches.len(), 1, "{wait:?}");
        let ids: Vec<u64> = batches[0].rows.iter().map(|row| row.request_id).collect();
        assert_eq!(
            ids,
            vec![3, 2, 1],
            "{wait:?}: every request served, newest first"
        );
    }
}

/// An update whose ring holds no real batch: a generation's update waits for the first real
/// request and is refused when none arrives; an epoch's update leaves its target uncompared and a
/// program's takes nothing, neither waiting.
#[tokio::test]
async fn an_update_with_no_real_batch_waits_only_in_its_generation_form() {
    use proto::replay::ReplayBatch;

    let (leader, serving, _engines) = replay_leader();
    let mut engine = serving.engine.clone();
    engine.sanitizer.timeout = Duration::from_millis(50);

    for wait in [ReplayWait::WhileServed, ReplayWait::Never] {
        let encoded = leader
            .snapshot_replay_batches(&engine, wait)
            .await
            .expect("no wait, no refusal");
        assert!(encoded.is_empty(), "{wait:?}");
    }

    let refused = leader
        .snapshot_replay_batches(&engine, ReplayWait::Always)
        .await
        .expect_err("no real request arrived within the timeout");
    let refused = refused.to_string();
    assert!(
        refused.contains("waiting for a real request"),
        "the refusal names what it waited for: {refused}"
    );

    // The first real request recorded during a generation update's wait ends it.
    engine.sanitizer.timeout = Duration::from_secs(30);
    let mut traffic = leader.replay_buffer().traffic();
    let buffer = Arc::clone(leader.replay_buffer());
    let recorder = tokio::spawn(async move {
        while *traffic.borrow_and_update()
            != crate::leader::replay_buffer::TrafficWait::Waiting(Duration::from_secs(30))
        {
            traffic.changed().await.expect("the ring lives");
        }
        buffer.record_request_step(prefill_row(7, 8));
    });
    let encoded = leader
        .snapshot_replay_batches(&engine, ReplayWait::Always)
        .await
        .expect("the first real request arrived during the wait");
    recorder.await.expect("the recorder ran");
    let batches: Vec<ReplayBatch> = service::msgpack::decode(&encoded).expect("decode");
    assert_eq!(batches.len(), 1);
    assert_eq!(batches[0].rows.len(), 1);
    assert_eq!(batches[0].rows[0].request_id, 7);
}

/// Scripted multi-replica policy used by post-program-swap live handoff tests.
#[derive(Clone)]
enum SwapRoutePolicy {
    /// Unified DP: keeps every slot resident (`dest == held`).
    Unified,
    /// PD disaggregation with `prefills` leading P replicas (`0..prefills`) and remaining D
    /// replicas (`prefills..slots`).
    PdSplit { prefills: usize },
    /// Custom `request.extras`-driven policy: routes `extras["tier"] == "move"` to slot 1 and
    /// retains every other request on its current slot.
    CustomExtras,
}

impl SwapRoutePolicy {
    fn decide_held(
        &self,
        count: usize,
        held: u32,
        extras: &std::collections::HashMap<String, String>,
    ) -> Option<u32> {
        if count == 0 {
            return None;
        }
        let current = held as usize;
        let dest = match self {
            Self::Unified => current,
            Self::PdSplit { prefills } => {
                let split = (*prefills).min(count);
                if split == count || current >= split {
                    current
                } else {
                    split
                }
            }
            Self::CustomExtras => {
                let moves = extras.get("tier").is_some_and(|v| v == "move");
                if moves && count > 1 { 1 } else { current }
            }
        };
        u32::try_from(dest).ok()
    }

    fn decide(&self, route: &proto::request::wire::Route) -> (Option<u32>, Option<u32>) {
        let count = route.slots.len();
        if count == 0 {
            return (None, None);
        }
        let decoded = proto::request::Request::decode_wire(&route.request).ok();
        let req_gen = match &decoded {
            Some(proto::request::Request::Generation(g)) => Some(g.as_ref()),
            _ => None,
        };
        if let Some(held) = route.held {
            let current = held as usize;
            let dest = match self {
                Self::Unified => current,
                Self::PdSplit { prefills } => {
                    let split = (*prefills).min(count);
                    if split == count || current >= split {
                        current
                    } else {
                        split
                    }
                }
                Self::CustomExtras => {
                    let moves = req_gen
                        .and_then(|g| g.extras.get("tier"))
                        .is_some_and(|v| v == "move");
                    if moves && count > 1 { 1 } else { current }
                }
            };
            return (Some(held), u32::try_from(dest).ok());
        }
        // Admission or continuation routing (`held == None`):
        let continues =
            req_gen.is_some_and(|g| g.lend.is_some() || !g.generated_token_ids.is_empty());
        match self {
            Self::Unified => (Some(0), Some(0)),
            Self::PdSplit { prefills } => {
                let split = (*prefills).min(count);
                let decode = if split == count { 0 } else { split };
                if continues {
                    (u32::try_from(decode).ok(), u32::try_from(decode).ok())
                } else {
                    (Some(0), u32::try_from(decode).ok())
                }
            }
            Self::CustomExtras => {
                let target = if req_gen
                    .and_then(|g| g.extras.get("tier"))
                    .is_some_and(|v| v == "move")
                    && count > 1
                {
                    1
                } else {
                    0
                };
                (u32::try_from(target).ok(), u32::try_from(target).ok())
            }
        }
    }
}

struct ScriptedSwapReplica {
    client: Arc<EngineClient>,
    submitted_tx: std::sync::mpsc::Receiver<(proto::request::RequestId, bool)>,
    set_transfers: std::sync::mpsc::Receiver<(Vec<u64>, Vec<u64>)>,
    held_routes: std::sync::mpsc::Receiver<u32>,
    emit: std::sync::mpsc::Sender<(proto::request::RequestId, Vec<proto::request::Event>)>,
}

#[derive(Default)]
struct SwapReplicaOptions {
    interface_version: Option<u32>,
    /// Optional deterministic gate fired right before replying `Accepted` on the first `Submit`:
    /// `(arrived_tx, release_rx)` lets a test commit a program swap mid-`submit_routed`.
    submit_gate: Option<(std::sync::mpsc::Sender<()>, std::sync::mpsc::Receiver<()>)>,
    /// Optional deterministic gate fired on the first `Route { held: Some(_) }`:
    /// `(arrived_tx, release_rx)` lets a test run a second program swap to completion while the
    /// first swap's `Route(held)` reply is paused in flight.
    held_route_gate: Option<(std::sync::mpsc::Sender<()>, std::sync::mpsc::Receiver<()>)>,
    /// When true, `SetTransfer` replies with a non-empty RPC error so callers exercise failure
    /// handling (WAL revert + aborting queued waves on the failed source replica).
    fail_set_transfer: bool,
}

fn spawn_swap_replica(
    launch: u64,
    engine_id_base: u64,
    policy: Arc<std::sync::Mutex<SwapRoutePolicy>>,
    next_policy: Arc<std::sync::Mutex<Option<SwapRoutePolicy>>>,
    apply_succeeds: bool,
) -> ScriptedSwapReplica {
    spawn_swap_replica_with(
        launch,
        1,
        engine_id_base,
        policy,
        next_policy,
        apply_succeeds,
        SwapReplicaOptions::default(),
    )
}

fn spawn_swap_replica_with(
    launch: u64,
    epoch: u64,
    engine_id_base: u64,
    policy: Arc<std::sync::Mutex<SwapRoutePolicy>>,
    next_policy: Arc<std::sync::Mutex<Option<SwapRoutePolicy>>>,
    apply_succeeds: bool,
    mut options: SwapReplicaOptions,
) -> ScriptedSwapReplica {
    use proto::request::wire::{self, engine_command, from_engine, to_engine};

    let (daemon_end, mut engine_end) = service::Connection::pair().expect("unix socket pair");
    let writer = daemon_end.writer().expect("request link writer");
    let (sub_tx, sub_rx) = std::sync::mpsc::channel();
    let (st_tx, st_rx) = std::sync::mpsc::channel();
    let (hr_tx, hr_rx) = std::sync::mpsc::channel();
    let (emit_tx, emit_rx) =
        std::sync::mpsc::channel::<(proto::request::RequestId, Vec<proto::request::Event>)>();
    let emit_tx_shutdown = emit_tx.clone();
    let (stop_tx, stop_rx) = std::sync::mpsc::channel::<()>();
    let legacy_no_set_transfer_reply = options
        .interface_version
        .is_some_and(|version| version < proto::LIVE_TRANSFER);

    // Separate channel for async delayed replies (`submit_gate` / `held_route_gate`) routed
    // through a shared `engine_writer` so the reader thread stays free to serve concurrent
    // `ApplyProgram` / `Route` / `SetTransfer` frames.
    let (reply_tx, reply_rx) = std::sync::mpsc::channel::<wire::FromEngine>();
    let reply_tx_shutdown = reply_tx.clone();
    let mut event_writer = engine_end.writer().expect("engine event writer");
    let mut reply_writer = engine_end.writer().expect("engine reply writer");
    std::thread::spawn(move || {
        while let Ok((id, events)) = emit_rx.recv() {
            if stop_rx.try_recv().is_ok() {
                return;
            }
            for event in events {
                let (wire_ev, _) = event.to_wire(id);
                let frame = wire::FromEngine {
                    kind: Some(from_engine::Kind::Event(wire_ev)),
                };
                if event_writer.send(&frame).is_err() {
                    return;
                }
            }
        }
    });
    std::thread::spawn(move || {
        while let Ok(frame) = reply_rx.recv() {
            if frame.kind.is_none() {
                return;
            }
            if reply_writer.send(&frame).is_err() {
                return;
            }
        }
    });

    std::thread::spawn(move || {
        let mut next_engine_id = engine_id_base;
        while let Ok(frame) = engine_end.recv_next::<wire::ToEngine>() {
            match frame.kind {
                Some(to_engine::Kind::Submit(submit)) => {
                    for req in submit.requests {
                        let local = proto::request::RequestId(req.id);
                        let engine_id = next_engine_id;
                        next_engine_id += 1;
                        let transfer = matches!(
                            &req.kind,
                            Some(wire::request::Kind::Generation(g)) if g.transfer
                        );
                        let accepted = wire::Accepted {
                            request: local.0,
                            scheduler: 0,
                            engine_request: engine_id,
                            session: None,
                            owner: None,
                            endpoint: None,
                        };
                        if let Some((arrived, release)) = options.submit_gate.take() {
                            let tx = reply_tx.clone();
                            let sub = sub_tx.clone();
                            std::thread::spawn(move || {
                                let _ = arrived.send(());
                                let _ = release.recv();
                                let _ = tx.send(wire::FromEngine {
                                    kind: Some(from_engine::Kind::Accepted(accepted)),
                                });
                                let _ = sub.send((local, transfer));
                            });
                        } else {
                            let _ = reply_tx.send(wire::FromEngine {
                                kind: Some(from_engine::Kind::Accepted(accepted)),
                            });
                            let _ = sub_tx.send((local, transfer));
                        }
                    }
                }
                Some(to_engine::Kind::Engine(wire::EngineCommand {
                    kind: Some(engine_command::Kind::Route(route)),
                })) => {
                    if let Some(held) = route.held {
                        let _ = hr_tx.send(held);
                    }
                    let (prefill_slot, decode_slot) = policy.lock().unwrap().decide(&route);
                    let operated = wire::Operated {
                        id: route.id,
                        error: String::new(),
                        reports: Some(wire::operated::Reports::Routed(wire::Routed {
                            prefill_slot,
                            decode_slot,
                        })),
                    };
                    if route.held.is_some()
                        && let Some((arrived, release)) = options.held_route_gate.take()
                    {
                        let tx = reply_tx.clone();
                        std::thread::spawn(move || {
                            let _ = arrived.send(());
                            let _ = release.recv();
                            let _ = tx.send(wire::FromEngine {
                                kind: Some(from_engine::Kind::Operated(operated)),
                            });
                        });
                    } else {
                        let _ = reply_tx.send(wire::FromEngine {
                            kind: Some(from_engine::Kind::Operated(operated)),
                        });
                    }
                }
                Some(to_engine::Kind::Engine(wire::EngineCommand {
                    kind: Some(engine_command::Kind::RouteBatch(batch)),
                })) => {
                    let count = batch.slots.len();
                    let policy_guard = policy.lock().unwrap();
                    let mut results = Vec::with_capacity(batch.items.len());
                    for item in &batch.items {
                        let _ = hr_tx.send(item.held);
                        results.push(wire::RoutedSlot {
                            decode_slot: policy_guard.decide_held(count, item.held, &item.extras),
                        });
                    }
                    drop(policy_guard);
                    let operated = wire::Operated {
                        id: batch.id,
                        error: String::new(),
                        reports: Some(wire::operated::Reports::RoutedBatch(wire::RoutedBatch {
                            results,
                        })),
                    };
                    if let Some((arrived, release)) = options.held_route_gate.take() {
                        let tx = reply_tx.clone();
                        std::thread::spawn(move || {
                            let _ = arrived.send(());
                            let _ = release.recv();
                            let _ = tx.send(wire::FromEngine {
                                kind: Some(from_engine::Kind::Operated(operated)),
                            });
                        });
                    } else {
                        let _ = reply_tx.send(wire::FromEngine {
                            kind: Some(from_engine::Kind::Operated(operated)),
                        });
                    }
                }
                Some(to_engine::Kind::Engine(wire::EngineCommand {
                    kind: Some(engine_command::Kind::ApplyProgram(apply)),
                })) => {
                    if apply_succeeds {
                        if let Some(next) = next_policy.lock().unwrap().clone() {
                            *policy.lock().unwrap() = next;
                        }
                        let applied = wire::ProgramApplied {
                            swapped: true,
                            ..Default::default()
                        };
                        let operated = wire::Operated {
                            id: apply.id,
                            error: String::new(),
                            reports: Some(wire::operated::Reports::ProgramApplied(applied)),
                        };
                        let _ = reply_tx.send(wire::FromEngine {
                            kind: Some(from_engine::Kind::Operated(operated)),
                        });
                    } else {
                        let operated = wire::Operated {
                            id: apply.id,
                            error: "simulated program apply refusal".to_owned(),
                            reports: None,
                        };
                        let _ = reply_tx.send(wire::FromEngine {
                            kind: Some(from_engine::Kind::Operated(operated)),
                        });
                    }
                }
                Some(to_engine::Kind::Engine(wire::EngineCommand {
                    kind: Some(engine_command::Kind::SetTransfer(set)),
                })) => {
                    let _ = st_tx.send((set.handoff, set.keep));
                    // Older engines decode unknown oneof tag 44 as `None` and send NO `Operated`.
                    if !legacy_no_set_transfer_reply {
                        let operated = wire::Operated {
                            id: set.id,
                            error: if options.fail_set_transfer {
                                "simulated SetTransfer RPC failure".to_owned()
                            } else {
                                String::new()
                            },
                            reports: None,
                        };
                        let _ = reply_tx.send(wire::FromEngine {
                            kind: Some(from_engine::Kind::Operated(operated)),
                        });
                    }
                }
                Some(to_engine::Kind::Engine(wire::EngineCommand {
                    kind: Some(engine_command::Kind::Shutdown(_)),
                })) => {
                    let _ = reply_tx.send(wire::FromEngine {
                        kind: Some(from_engine::Kind::State(wire::State {
                            state: wire::EngineState::Stopped as i32,
                            ..Default::default()
                        })),
                    });
                    let _ = stop_tx.send(());
                    let _ = emit_tx_shutdown.send((proto::request::RequestId(0), Vec::new()));
                    let _ = reply_tx_shutdown.send(wire::FromEngine { kind: None });
                    break;
                }
                _ => {}
            }
        }
    });

    let mut client = EngineClient::new(
        daemon_end,
        writer,
        epoch,
        crate::engine::client::EngineInfo::try_from(wire_info()).expect("engine info"),
        crate::engine::client::EngineState::Serving,
        Box::new(|_| {}),
        crate::test_support::unsupervised(launch),
    )
    .expect("engine client");
    if let Some(version) = options.interface_version {
        client = client.with_interface_for_test(version);
    }
    let client = Arc::new(client);
    ScriptedSwapReplica {
        client,
        submitted_tx: sub_rx,
        set_transfers: st_rx,
        held_routes: hr_rx,
        emit: emit_tx,
    }
}

async fn run_program_swap(leader: &Leader, number: u64, digest: &str, launches: &[u64]) -> Stage {
    let config = leader.serving_config();
    let serving = crate::config::engine_config(&config).unwrap();
    for replica in leader.replicas() {
        replica.set_served(proto::config::EngineArgs::new(serving.clone()));
    }
    let recorded = leader.epochs().record_for_test(
        1,
        EpochStatus {
            epoch: 1,
            engine_config: serving,
            previous: None,
            status: hlse_core::updater::EpochRecordState::Serving,
            generation: Some(1),
        },
    );
    let mut target = Epoch::of(config).unwrap();
    std::sync::Arc::make_mut(&mut target.engine.builtins).digest = digest.to_owned();
    let nodes: Vec<Node> = launches
        .iter()
        .enumerate()
        .map(|(idx, &launch)| {
            update::node(
                format!("host-{idx}"),
                0,
                launch,
                launch,
                Vec::new(),
                target.engine.layout(),
                1,
            )
        })
        .collect();
    let update = update::program(
        number,
        target.clone(),
        recorded,
        crate::engine::control::ENGINE_GROUP.to_owned(),
        nodes,
        Vec::new(),
        Duration::from_secs(3600),
    );
    let updates = Arc::clone(leader.updater());
    updates.apply(update).unwrap();
    swap_programs(
        Arc::clone(&updates),
        Arc::clone(&leader.replicas),
        Arc::clone(&leader.wal),
        number,
        Program::of(&target.engine),
        Built::default(),
    )
    .await;
    updates
        .phase_of(number)
        .expect("program update recorded a phase")
}

/// Committing an `UpdateKind::Program` swap across PD topology transitions (`Unified→2P2D`,
/// `1P3D→2P2D`, `2P2D→3P1D`):
/// 1. Tracks every replica's live requests distinctly in `Wal` (no cross-replica `stream.id()`
///    collision);
/// 2. Re-evaluates every active generation request (`gen > 0` decode AND `gen == 0` prefill) via
///    `Route { held: Some(slot) }` and sends `SetTransfer { handoff }` to newly-P replicas while
///    sending `SetTransfer { keep }` to D replicas;
/// 3. Clears pre-swap `decode` targets so subsequent `MigrationCause::Handoff` continuations
///    route to a live D replica under the new schedule instead of a role-flipped P replica.
#[tokio::test(flavor = "multi_thread")]
async fn program_swap_commit_reevaluates_live_pd_topologies_and_clears_stale_decodes() {
    let policy = Arc::new(std::sync::Mutex::new(SwapRoutePolicy::Unified));
    let next_policy = Arc::new(std::sync::Mutex::new(Some(SwapRoutePolicy::PdSplit {
        prefills: 2,
    })));
    let launches = [11, 12, 13, 14];
    let replicas: Vec<ScriptedSwapReplica> = launches
        .iter()
        .enumerate()
        .map(|(i, &launch)| {
            spawn_swap_replica(
                launch,
                1000 + (i as u64) * 100,
                Arc::clone(&policy),
                Arc::clone(&next_policy),
                true,
            )
        })
        .collect();
    let clients: Vec<Arc<EngineClient>> = replicas.iter().map(|r| Arc::clone(&r.client)).collect();
    let leader =
        crate::test_support::leader_over(crate::test_support::SERVED_MODEL.to_owned(), clients);

    // Submit 4 active requests across replicas 0..4 under Unified DP4:
    // - Replica 0: gen > 0 active decode (engine_id 1000)
    // - Replica 1: gen == 0 in-flight prefill (engine_id 1100)
    // - Replica 2 & 3: gen > 0 active decodes (engine_ids 1200, 1300)
    let mut streams = Vec::new();
    for replica in 0..4u32 {
        let (events, coords) = leader
            .submit_routed(generating(), Some((replica, 0)), None)
            .await
            .expect("submit to replica");
        assert_eq!(coords.0, replica);
        streams.push(events);
    }
    assert_eq!(
        leader.wal().active_count(),
        4,
        "all 4 replicas' requests must coexist in Wal without stream.id() collision"
    );
    // Emit 2 tokens on replicas 0, 2, 3 so they are active gen > 0 decodes; leave replica 1 at
    // gen == 0 (in-flight prefill).
    for &idx in &[0usize, 2, 3] {
        let (local, transfer) = replicas[idx]
            .submitted_tx
            .recv_timeout(Duration::from_secs(5))
            .unwrap();
        assert!(!transfer, "Unified DP4 submits with transfer=false");
        replicas[idx]
            .emit
            .send((local, vec![scheduled(), tokens(0, 1).pop().unwrap()]))
            .unwrap();
        let _ = streams[idx].recv().await;
        let _ = streams[idx].recv().await;
    }
    let (_local1, transfer1) = replicas[1]
        .submitted_tx
        .recv_timeout(Duration::from_secs(5))
        .unwrap();
    assert!(!transfer1);

    // 1. Unified DP4 -> 2P2D (`S6`): replicas 0, 1 become P (handoff); replicas 2, 3 become D
    //    (keep).
    let phase = run_program_swap(&leader, 2, "2p2d", &launches).await;
    assert_eq!(phase, Stage::Committed);

    assert_eq!(
        replicas[0]
            .set_transfers
            .recv_timeout(Duration::from_secs(5))
            .unwrap(),
        (vec![1000], Vec::new()),
        "newly-P replica 0 active gen>0 decode must receive SetTransfer(handoff)"
    );
    assert_eq!(
        replicas[1]
            .set_transfers
            .recv_timeout(Duration::from_secs(5))
            .unwrap(),
        (vec![1100], Vec::new()),
        "newly-P replica 1 in-flight gen==0 prefill must receive SetTransfer(handoff)"
    );
    assert_eq!(
        replicas[2]
            .set_transfers
            .recv_timeout(Duration::from_secs(5))
            .unwrap(),
        (Vec::new(), vec![1200]),
        "D replica 2 active decode must receive SetTransfer(keep)"
    );
    assert_eq!(
        replicas[3]
            .set_transfers
            .recv_timeout(Duration::from_secs(5))
            .unwrap(),
        (Vec::new(), vec![1300]),
        "D replica 3 active decode must receive SetTransfer(keep)"
    );

    // 2. Submit a pre-planned request on P replica 0 with `decode = (2, 0)` (Replica 2, currently
    //    D under 2P2D), then swap 2P2D -> 3P1D (`S2`) so Replica 2 flips D -> P.
    let (mut handoff_stream, _) = leader
        .submit_routed(generating(), Some((0, 0)), Some((2, 0)))
        .await
        .expect("submit with decode=(2,0)");
    let (handoff_local, handoff_transfer) = replicas[0]
        .submitted_tx
        .recv_timeout(Duration::from_secs(5))
        .unwrap();
    assert!(handoff_transfer, "P->D submission sets transfer=true");

    *next_policy.lock().unwrap() = Some(SwapRoutePolicy::PdSplit { prefills: 3 });
    let phase2 = run_program_swap(&leader, 3, "3p1d", &launches).await;
    assert_eq!(phase2, Stage::Committed);

    // Replica 2 flipped D -> P so its active decode 1200 gets `handoff`; Replica 3 stays D (`keep`).
    let (mut r0_handoff, r0_keep) = replicas[0]
        .set_transfers
        .recv_timeout(Duration::from_secs(5))
        .unwrap();
    r0_handoff.sort_unstable();
    assert_eq!(r0_handoff, vec![1000, 1001]);
    assert!(r0_keep.is_empty());
    assert_eq!(
        replicas[1]
            .set_transfers
            .recv_timeout(Duration::from_secs(5))
            .unwrap(),
        (vec![1100], Vec::new()),
        "2P2D->3P1D must keep P replica 1 request marked for handoff"
    );
    assert_eq!(
        replicas[2]
            .set_transfers
            .recv_timeout(Duration::from_secs(5))
            .unwrap(),
        (vec![1200], Vec::new()),
        "2P2D->3P1D must mark newly-P replica 2 decode for handoff"
    );
    assert_eq!(
        replicas[3]
            .set_transfers
            .recv_timeout(Duration::from_secs(5))
            .unwrap(),
        (Vec::new(), vec![1300]),
        "2P2D->3P1D must keep D replica 3 decode resident"
    );

    // When Replica 0's request (originally given stale decode=(2,0)) emits `Migratable(Handoff)`,
    // `Wal` cleared `decode = None`, so it MUST migrate to D replica 3 — NEVER back to newly-P
    // replica 2!
    replicas[0]
        .emit
        .send((
            handoff_local,
            vec![
                scheduled(),
                tokens(0, 1).pop().unwrap(),
                proto::request::Event::Migratable {
                    cause: proto::request::MigrationCause::Handoff,
                    denoised_steps: 0,
                    stored_layout: Vec::new(),
                    lend: Some(proto::request::Lend {
                        endpoint: None,
                        session: 1,
                        owner: 1,
                        tokens: 4,
                        root: None,
                    }),
                },
            ],
        ))
        .unwrap();
    // Drain scheduled + first token, then poll for migration onto Replica 3.
    let _ = handoff_stream.recv().await;
    let _ = handoff_stream.recv().await;
    let recv_task = tokio::spawn(async move { handoff_stream.recv().await });
    let (migrated_local, migrated_transfer) = replicas[3]
        .submitted_tx
        .recv_timeout(Duration::from_secs(5))
        .expect("stale decode=(2,0) must be cleared so handoff lands on live D replica 3");
    assert!(
        !migrated_transfer,
        "handoff continuation on D has transfer=false"
    );
    assert!(
        replicas[2].submitted_tx.try_recv().is_err(),
        "handoff must NEVER land on role-flipped P replica 2"
    );
    replicas[3]
        .emit
        .send((
            migrated_local,
            vec![
                tokens(1, 1).pop().unwrap(),
                proto::request::Event::Finished {
                    reason: proto::request::FinishReason::Stop,
                    stop_reason: None,
                    prompt_tokens: 4,
                    completion_tokens: 2,
                },
            ],
        ))
        .unwrap();
    assert!(recv_task.await.unwrap().is_some());

    // 3. Also verify `1P3D -> 2P2D` (`S1`): flip down to `1P3D`, place a pre-planned request on
    //    P replica 0 with stale `decode = (1, 0)` (Replica 1, currently D under 1P3D), then commit
    //    `1P3D -> 2P2D` so Replica 1 flips `D -> P` (`handoff`), Replica 2 & 3 stay D (`keep`),
    //    and Replica 0's handoff lands on D replica 2 instead of role-flipped P replica 1.
    *next_policy.lock().unwrap() = Some(SwapRoutePolicy::PdSplit { prefills: 1 });
    assert_eq!(
        run_program_swap(&leader, 4, "1p3d", &launches).await,
        Stage::Committed
    );
    for replica in &replicas {
        let _ = replica
            .set_transfers
            .recv_timeout(Duration::from_secs(5))
            .unwrap();
    }
    let (mut s1_stream, _) = leader
        .submit_routed(generating(), Some((0, 0)), Some((1, 0)))
        .await
        .expect("submit under 1P3D with decode=(1,0)");
    let (s1_local, s1_transfer) = replicas[0]
        .submitted_tx
        .recv_timeout(Duration::from_secs(5))
        .unwrap();
    assert!(s1_transfer);

    *next_policy.lock().unwrap() = Some(SwapRoutePolicy::PdSplit { prefills: 2 });
    assert_eq!(
        run_program_swap(&leader, 5, "s1-2p2d", &launches).await,
        Stage::Committed
    );
    let _ = replicas[0]
        .set_transfers
        .recv_timeout(Duration::from_secs(5))
        .unwrap();
    assert_eq!(
        replicas[1]
            .set_transfers
            .recv_timeout(Duration::from_secs(5))
            .unwrap(),
        (vec![1100], Vec::new()),
        "1P3D->2P2D must mark newly-P replica 1 request for handoff"
    );
    assert_eq!(
        replicas[2]
            .set_transfers
            .recv_timeout(Duration::from_secs(5))
            .unwrap(),
        (Vec::new(), vec![1200]),
        "1P3D->2P2D must keep D replica 2 resident"
    );
    assert_eq!(
        replicas[3]
            .set_transfers
            .recv_timeout(Duration::from_secs(5))
            .unwrap(),
        (Vec::new(), vec![1300]),
        "1P3D->2P2D must keep D replica 3 resident"
    );
    replicas[0]
        .emit
        .send((
            s1_local,
            vec![
                scheduled(),
                tokens(0, 1).pop().unwrap(),
                proto::request::Event::Migratable {
                    cause: proto::request::MigrationCause::Handoff,
                    denoised_steps: 0,
                    stored_layout: Vec::new(),
                    lend: None,
                },
            ],
        ))
        .unwrap();
    let _ = s1_stream.recv().await;
    let _ = s1_stream.recv().await;
    let s1_task = tokio::spawn(async move { s1_stream.recv().await });
    let (s1_migrated_local, s1_migrated_transfer) = replicas[2]
        .submitted_tx
        .recv_timeout(Duration::from_secs(5))
        .expect("1P3D->2P2D must clear stale decode=(1,0) so handoff lands on D replica 2");
    assert!(!s1_migrated_transfer);
    assert!(
        replicas[1].submitted_tx.try_recv().is_err(),
        "1P3D->2P2D handoff must NEVER land on role-flipped P replica 1"
    );
    replicas[2]
        .emit
        .send((
            s1_migrated_local,
            vec![
                tokens(1, 1).pop().unwrap(),
                proto::request::Event::Finished {
                    reason: proto::request::FinishReason::Stop,
                    stop_reason: None,
                    prompt_tokens: 4,
                    completion_tokens: 2,
                },
            ],
        ))
        .unwrap();
    assert!(s1_task.await.unwrap().is_some());

    drop(streams);
    leader.shutdown().await.unwrap();
}

/// Reverse flips (`2P2D -> Unified DP4` or `2P2D -> 1P3D` where a P replica becomes D/Unified)
/// clear stale `decode` targets and send `SetTransfer { keep }` so in-flight prefills stay
/// resident without spurious migration.
#[tokio::test(flavor = "multi_thread")]
async fn program_swap_reverse_flip_clears_stale_decode_and_keeps_in_flight_requests() {
    let policy = Arc::new(std::sync::Mutex::new(SwapRoutePolicy::PdSplit {
        prefills: 2,
    }));
    let next_policy = Arc::new(std::sync::Mutex::new(Some(SwapRoutePolicy::Unified)));
    let launches = [21, 22, 23, 24];
    let replicas: Vec<ScriptedSwapReplica> = launches
        .iter()
        .enumerate()
        .map(|(i, &launch)| {
            spawn_swap_replica(
                launch,
                2000 + (i as u64) * 100,
                Arc::clone(&policy),
                Arc::clone(&next_policy),
                true,
            )
        })
        .collect();
    let clients: Vec<Arc<EngineClient>> = replicas.iter().map(|r| Arc::clone(&r.client)).collect();
    let leader =
        crate::test_support::leader_over(crate::test_support::SERVED_MODEL.to_owned(), clients);

    // Submit an in-flight prefill on P replica 1 with `decode = Some((2, 0))` (`transfer = true`).
    let (_stream, _) = leader
        .submit_routed(generating(), Some((1, 0)), Some((2, 0)))
        .await
        .expect("submit on P replica 1");
    let (_local, transfer) = replicas[1]
        .submitted_tx
        .recv_timeout(Duration::from_secs(5))
        .unwrap();
    assert!(transfer);

    let phase = run_program_swap(&leader, 2, "unified", &launches).await;
    assert_eq!(phase, Stage::Committed);

    assert_eq!(
        replicas[1]
            .set_transfers
            .recv_timeout(Duration::from_secs(5))
            .unwrap(),
        (Vec::new(), vec![2100]),
        "reverse flip 2P2D->Unified must send SetTransfer(keep) for in-flight prefill on replica 1"
    );
    leader.shutdown().await.unwrap();
}

/// A policy-free custom schedule that inspects `request.extras` migrates only requests whose
/// extras route off their current slot while retaining sibling requests on the same replica.
#[tokio::test(flavor = "multi_thread")]
async fn program_swap_custom_extras_schedule_routes_held_and_updates_transfer() {
    let policy = Arc::new(std::sync::Mutex::new(SwapRoutePolicy::Unified));
    let next_policy = Arc::new(std::sync::Mutex::new(Some(SwapRoutePolicy::CustomExtras)));
    let launches = [31, 32];
    let replicas: Vec<ScriptedSwapReplica> = launches
        .iter()
        .enumerate()
        .map(|(i, &launch)| {
            spawn_swap_replica(
                launch,
                3000 + (i as u64) * 100,
                Arc::clone(&policy),
                Arc::clone(&next_policy),
                true,
            )
        })
        .collect();
    let clients: Vec<Arc<EngineClient>> = replicas.iter().map(|r| Arc::clone(&r.client)).collect();
    let leader =
        crate::test_support::leader_over(crate::test_support::SERVED_MODEL.to_owned(), clients);

    let mut move_req = generating();
    if let proto::request::Request::Generation(ref mut g) = move_req {
        g.extras.insert("tier".to_owned(), "move".to_owned());
    }
    let mut stay_req = generating();
    if let proto::request::Request::Generation(ref mut g) = stay_req {
        g.extras.insert("tier".to_owned(), "stay".to_owned());
    }
    let (_s1, _) = leader
        .submit_routed(move_req, Some((0, 0)), None)
        .await
        .expect("submit move request");
    let (_s2, _) = leader
        .submit_routed(stay_req, Some((0, 0)), None)
        .await
        .expect("submit stay request");
    let _ = replicas[0]
        .submitted_tx
        .recv_timeout(Duration::from_secs(5))
        .unwrap();
    let _ = replicas[0]
        .submitted_tx
        .recv_timeout(Duration::from_secs(5))
        .unwrap();

    let phase = run_program_swap(&leader, 2, "custom-extras", &launches).await;
    assert_eq!(phase, Stage::Committed);

    let (handoff, keep) = replicas[0]
        .set_transfers
        .recv_timeout(Duration::from_secs(5))
        .unwrap();
    assert_eq!(
        handoff,
        vec![3000],
        "request with extras[tier]=move must receive SetTransfer(handoff)"
    );
    assert_eq!(
        keep,
        vec![3001],
        "request with extras[tier]=stay must receive SetTransfer(keep)"
    );
    leader.shutdown().await.unwrap();
}

/// A program swap that fails and rolls back must NEVER send `Route { held }`, must NEVER send
/// `SetTransfer`, and must preserve pre-existing `WalEntry.decode` targets intact.
#[tokio::test(flavor = "multi_thread")]
async fn program_swap_rollback_never_sends_set_transfer_or_clears_decode() {
    let policy = Arc::new(std::sync::Mutex::new(SwapRoutePolicy::PdSplit {
        prefills: 1,
    }));
    let next_policy = Arc::new(std::sync::Mutex::new(Some(SwapRoutePolicy::PdSplit {
        prefills: 2,
    })));
    let launches = [41, 42];
    // Replica 0 succeeds on build/swap, then Replica 1 refuses ApplyProgram -> triggers full
    // `Stage::RolledBack` with restore of Replica 0.
    let replicas = [
        spawn_swap_replica(
            launches[0],
            4000,
            Arc::clone(&policy),
            Arc::clone(&next_policy),
            true,
        ),
        spawn_swap_replica(
            launches[1],
            4100,
            Arc::clone(&policy),
            Arc::clone(&next_policy),
            false,
        ),
    ];
    let clients: Vec<Arc<EngineClient>> = replicas.iter().map(|r| Arc::clone(&r.client)).collect();
    let leader =
        crate::test_support::leader_over(crate::test_support::SERVED_MODEL.to_owned(), clients);

    let (mut stream, _) = leader
        .submit_routed(generating(), Some((0, 0)), Some((1, 0)))
        .await
        .expect("submit on replica 0 with decode=(1,0)");
    let (local, _) = replicas[0]
        .submitted_tx
        .recv_timeout(Duration::from_secs(5))
        .unwrap();

    let phase = run_program_swap(&leader, 2, "failed-swap", &launches).await;
    assert_eq!(phase, Stage::RolledBack);

    assert!(
        replicas[0].held_routes.try_recv().is_err() && replicas[1].held_routes.try_recv().is_err(),
        "rolled-back swap must never send Route(held=Some)"
    );
    assert!(
        replicas[0].set_transfers.try_recv().is_err()
            && replicas[1].set_transfers.try_recv().is_err(),
        "rolled-back swap must never send SetTransfer"
    );

    // Verify `decode = Some((1, 0))` was NOT cleared: emitting `Migratable(Handoff)` routes
    // directly to Replica 1 without even asking `Route`.
    replicas[0]
        .emit
        .send((
            local,
            vec![
                scheduled(),
                tokens(0, 1).pop().unwrap(),
                proto::request::Event::Migratable {
                    cause: proto::request::MigrationCause::Handoff,
                    denoised_steps: 0,
                    stored_layout: Vec::new(),
                    lend: None,
                },
            ],
        ))
        .unwrap();
    let _ = stream.recv().await;
    let _ = stream.recv().await;
    let recv_task = tokio::spawn(async move { stream.recv().await });
    let (r1_local, _) = replicas[1]
        .submitted_tx
        .recv_timeout(Duration::from_secs(5))
        .expect("preserved decode=(1,0) must route directly to replica 1");
    replicas[1]
        .emit
        .send((
            r1_local,
            vec![
                tokens(1, 1).pop().unwrap(),
                proto::request::Event::Finished {
                    reason: proto::request::FinishReason::Stop,
                    stop_reason: None,
                    prompt_tokens: 4,
                    completion_tokens: 2,
                },
            ],
        ))
        .unwrap();
    assert!(recv_task.await.unwrap().is_some());

    leader.shutdown().await.unwrap();
}

/// Engines speaking a negotiated version earlier than `proto::LIVE_TRANSFER`
/// (`proto::EPOCH_SLOTS == 44`) must NEVER be sent `Route { held: Some(_) }` or `SetTransfer`
/// (which would pollute their prefix tables or hang waiting for an `Operated` reply that older
/// engines never send).
#[tokio::test(flavor = "multi_thread")]
async fn program_swap_skips_route_held_and_set_transfer_on_older_engine_interface() {
    let policy = Arc::new(std::sync::Mutex::new(SwapRoutePolicy::Unified));
    let next_policy = Arc::new(std::sync::Mutex::new(Some(SwapRoutePolicy::PdSplit {
        prefills: 1,
    })));
    let launches = [51, 52];
    let replicas = [
        spawn_swap_replica_with(
            launches[0],
            1,
            5000,
            Arc::clone(&policy),
            Arc::clone(&next_policy),
            true,
            SwapReplicaOptions {
                interface_version: Some(proto::EPOCH_SLOTS),
                ..SwapReplicaOptions::default()
            },
        ),
        spawn_swap_replica_with(
            launches[1],
            1,
            5100,
            Arc::clone(&policy),
            Arc::clone(&next_policy),
            true,
            SwapReplicaOptions {
                interface_version: Some(proto::EPOCH_SLOTS),
                ..SwapReplicaOptions::default()
            },
        ),
    ];
    let clients: Vec<Arc<EngineClient>> = replicas.iter().map(|r| Arc::clone(&r.client)).collect();
    let leader =
        crate::test_support::leader_over(crate::test_support::SERVED_MODEL.to_owned(), clients);

    let (_stream, _) = leader
        .submit_routed(generating(), Some((0, 0)), None)
        .await
        .expect("submit on legacy replica 0");
    let _ = replicas[0]
        .submitted_tx
        .recv_timeout(Duration::from_secs(5))
        .unwrap();

    // Direct `EngineOp::Route { held: Some(0) }` and `EngineOp::SetTransfer` on a version-44
    // client must short-circuit locally with zero wire frames and zero hang.
    let routed = tokio::time::timeout(
        Duration::from_secs(5),
        replicas[0].client.operate(EngineOp::Route {
            request: generating().encode_wire(),
            slots: Vec::new(),
            waiter: 0,
            held: Some(0),
        }),
    )
    .await
    .expect("Route(held) on legacy engine must not hang")
    .expect("Route(held) returns Routed(None, None)");
    assert!(matches!(
        routed,
        EngineReply::Routed {
            prefill: None,
            decode: None
        }
    ));
    let set_reply = tokio::time::timeout(
        Duration::from_secs(5),
        replicas[0].client.operate(EngineOp::SetTransfer {
            handoff: vec![5000],
            keep: Vec::new(),
        }),
    )
    .await
    .expect("SetTransfer on legacy engine must not hang")
    .expect("SetTransfer returns Empty");
    assert!(matches!(set_reply, EngineReply::Empty));

    // A full committed `swap_programs` over version-44 engines must finish promptly without
    // sending `Route(held)` or `SetTransfer` over the wire.
    let phase = tokio::time::timeout(
        Duration::from_secs(5),
        run_program_swap(&leader, 2, "legacy-2p2d", &launches),
    )
    .await
    .expect("swap_programs over legacy engines must complete without hanging");
    assert_eq!(phase, Stage::Committed);
    assert!(
        replicas[0].held_routes.try_recv().is_err() && replicas[1].held_routes.try_recv().is_err(),
        "version-44 engine must never receive Route(held=Some)"
    );
    assert!(
        replicas[0].set_transfers.try_recv().is_err()
            && replicas[1].set_transfers.try_recv().is_err(),
        "version-44 engine must never receive SetTransfer"
    );
    leader.shutdown().await.unwrap();
}

/// When `Leader::submit_routed` completes `route()` before an `UpdateKind::Program` commits,
/// and finishes `submit()` + `wal.register_entry()` AFTER `swap_programs` committed and
/// snapshotted `Wal`, `submit_routed` must observe the advanced
/// `program_epoch`, clear any stale pre-swap `decode` target, and re-evaluate the newly admitted
/// request under the committed schedule (sending `SetTransfer` and syncing `Wal`).
#[tokio::test(flavor = "multi_thread")]
async fn program_swap_in_flight_submit_routed_closes_toctou_window() {
    let policy = Arc::new(std::sync::Mutex::new(SwapRoutePolicy::Unified));
    let next_policy = Arc::new(std::sync::Mutex::new(Some(SwapRoutePolicy::PdSplit {
        prefills: 1,
    })));
    let (submit_arrived_tx, submit_arrived_rx) = std::sync::mpsc::channel();
    let (submit_release_tx, submit_release_rx) = std::sync::mpsc::channel();
    let launches = [61, 62];
    let replicas = [
        spawn_swap_replica_with(
            launches[0],
            1,
            6000,
            Arc::clone(&policy),
            Arc::clone(&next_policy),
            true,
            SwapReplicaOptions {
                submit_gate: Some((submit_arrived_tx, submit_release_rx)),
                ..SwapReplicaOptions::default()
            },
        ),
        spawn_swap_replica(
            launches[1],
            6100,
            Arc::clone(&policy),
            Arc::clone(&next_policy),
            true,
        ),
    ];
    let clients: Vec<Arc<EngineClient>> = replicas.iter().map(|r| Arc::clone(&r.client)).collect();
    let leader = Arc::new(crate::test_support::leader_over(
        crate::test_support::SERVED_MODEL.to_owned(),
        clients,
    ));

    // Start `submit_routed` under Unified (`epoch_before == 0`, routed to Replica 0 with
    // `transfer = false`); wait until Replica 0 receives `Submit` before replying `Accepted`.
    let submit_leader = Arc::clone(&leader);
    let submit_task =
        tokio::spawn(async move { submit_leader.submit_routed(generating(), None, None).await });
    tokio::task::block_in_place(|| submit_arrived_rx.recv_timeout(Duration::from_secs(5)))
        .expect("Replica 0 received Submit before program swap");
    assert_eq!(
        leader.wal().active_count(),
        0,
        "request is still awaiting Accepted and not yet registered in Wal"
    );

    // Commit `Unified -> 1P1D` while `submit_routed` is in flight: `swap_programs` advances
    // `program_epoch` to 1 and snapshots empty `Wal`.
    let phase = run_program_swap(&leader, 2, "toctou-1p1d", &launches).await;
    assert_eq!(phase, Stage::Committed);
    assert!(
        replicas[0].set_transfers.try_recv().is_err(),
        "swap_programs saw 0 active WAL entries before Accepted arrived"
    );

    // Release Replica 0's `Accepted`: `submit_routed` registers the entry into `Wal`, sees
    // `epoch_after (1) != epoch_before (0)`, and immediately re-evaluates it under 1P1D.
    submit_release_tx.send(()).unwrap();
    let (stream, coords) = submit_task
        .await
        .unwrap()
        .expect("in-flight submit_routed succeeds");
    assert_eq!(coords.0, 0);
    let (_local, initial_transfer) = replicas[0]
        .submitted_tx
        .recv_timeout(Duration::from_secs(5))
        .unwrap();
    assert!(
        !initial_transfer,
        "initial Unified submit had transfer=false"
    );
    assert_eq!(
        replicas[0]
            .set_transfers
            .recv_timeout(Duration::from_secs(5))
            .expect("TOCTOU catch-up must send SetTransfer(handoff) before submit_routed returns"),
        (vec![6000], Vec::new()),
    );
    drop(stream);
    leader.shutdown().await.unwrap();
}

/// When back-to-back program swaps (`#1: Unified -> 1P1D`, `#2: 1P1D -> Unified`) overlap
/// such that `#1`'s `Route(held)` finishes AFTER `#2` has already committed and applied
/// `SetTransfer(keep)`, `#1` must observe the advanced `program_epoch`
/// under `reevaluate_fence` and abort without sending a stale `SetTransfer(handoff)`.
#[tokio::test(flavor = "multi_thread")]
async fn program_swap_back_to_back_aborts_stale_route_and_never_reorders_set_transfer() {
    let policy = Arc::new(std::sync::Mutex::new(SwapRoutePolicy::Unified));
    let next_policy = Arc::new(std::sync::Mutex::new(Some(SwapRoutePolicy::PdSplit {
        prefills: 1,
    })));
    let (route1_arrived_tx, route1_arrived_rx) = std::sync::mpsc::channel();
    let (route1_release_tx, route1_release_rx) = std::sync::mpsc::channel();
    let launches = [71, 72];
    let replicas = [
        spawn_swap_replica_with(
            launches[0],
            1,
            7000,
            Arc::clone(&policy),
            Arc::clone(&next_policy),
            true,
            SwapReplicaOptions {
                held_route_gate: Some((route1_arrived_tx, route1_release_rx)),
                ..SwapReplicaOptions::default()
            },
        ),
        spawn_swap_replica(
            launches[1],
            7100,
            Arc::clone(&policy),
            Arc::clone(&next_policy),
            true,
        ),
    ];
    let clients: Vec<Arc<EngineClient>> = replicas.iter().map(|r| Arc::clone(&r.client)).collect();
    let leader = Arc::new(crate::test_support::leader_over(
        crate::test_support::SERVED_MODEL.to_owned(),
        clients,
    ));

    let (_stream, _) = leader
        .submit_routed(generating(), Some((0, 0)), None)
        .await
        .expect("submit active request on replica 0");
    let _ = replicas[0]
        .submitted_tx
        .recv_timeout(Duration::from_secs(5))
        .unwrap();

    // Launch Swap #1 (`Unified -> 1P1D`, wants `handoff`) in a background task just as production
    // `tokio::spawn(swap_programs(...))` does, and pause it inside `Route(held=Some(0))`.
    let swap1_leader = Arc::clone(&leader);
    let swap1_task =
        tokio::spawn(
            async move { run_program_swap(&swap1_leader, 2, "swap1-1p1d", &launches).await },
        );
    tokio::task::block_in_place(|| route1_arrived_rx.recv_timeout(Duration::from_secs(5)))
        .expect("Swap #1 paused inside Route(held=0)");

    // While Swap #1's stale `Route(held=0)` is paused, commit Swap #2 (`1P1D -> Unified`, wants
    // `keep`) to completion.
    *next_policy.lock().unwrap() = Some(SwapRoutePolicy::Unified);
    let phase2 = run_program_swap(&leader, 3, "swap2-unified", &launches).await;
    assert_eq!(phase2, Stage::Committed);
    assert_eq!(
        replicas[0]
            .set_transfers
            .recv_timeout(Duration::from_secs(5))
            .expect("Swap #2 delivers SetTransfer(keep)"),
        (Vec::new(), vec![7000]),
    );

    // Release Swap #1's stale `Route(held=0)` reply (carrying `decode_slot = 1`, i.e. `handoff`).
    // Swap #1 must see `program_epoch` advanced and abort without sending any stale `SetTransfer`.
    route1_release_tx.send(()).unwrap();
    let phase1 = swap1_task.await.unwrap();
    assert_eq!(phase1, Stage::Committed);
    assert!(
        replicas[0].set_transfers.try_recv().is_err(),
        "stale Swap #1 must NOT emit SetTransfer(handoff) after Swap #2 committed"
    );

    leader.shutdown().await.unwrap();
}

/// `reevaluate_transfers` must sync `WalEntry.request.transfer` so:
/// 1. `2P2D -> Unified` (`keep`) followed by `MigrationCause::Drain` submits `transfer == false`;
/// 2. `Unified -> 2P2D` (`handoff`) followed by `MigrationCause::Drain` submits `transfer == true`;
/// 3. daemon `exec` `RequestEvents::checkpoint()` encodes the updated `transfer` flag.
#[tokio::test(flavor = "multi_thread")]
async fn program_swap_syncs_wal_transfer_for_drain_continuation_and_checkpoint() {
    use crate::engine::hold::GateTarget;

    // --- Part 1: `2P2D -> Unified` (`keep`) followed by `Drain` submits `transfer == false`. ---
    let policy1 = Arc::new(std::sync::Mutex::new(SwapRoutePolicy::PdSplit {
        prefills: 1,
    }));
    let next_policy1 = Arc::new(std::sync::Mutex::new(Some(SwapRoutePolicy::Unified)));
    let launches1 = [81, 82];
    let replicas1 = [
        spawn_swap_replica(
            launches1[0],
            8000,
            Arc::clone(&policy1),
            Arc::clone(&next_policy1),
            true,
        ),
        spawn_swap_replica(
            launches1[1],
            8100,
            Arc::clone(&policy1),
            Arc::clone(&next_policy1),
            true,
        ),
    ];
    let clients1: Vec<Arc<EngineClient>> =
        replicas1.iter().map(|r| Arc::clone(&r.client)).collect();
    let leader1 =
        crate::test_support::leader_over(crate::test_support::SERVED_MODEL.to_owned(), clients1);

    let (mut keep_stream, _) = leader1
        .submit_routed(generating(), Some((0, 0)), Some((1, 0)))
        .await
        .expect("submit under 1P1D with transfer=true");
    let (keep_local, initial_keep_transfer) = replicas1[0]
        .submitted_tx
        .recv_timeout(Duration::from_secs(5))
        .unwrap();
    assert!(initial_keep_transfer);

    assert_eq!(
        run_program_swap(&leader1, 2, "drain-unified", &launches1).await,
        Stage::Committed
    );
    assert_eq!(
        replicas1[0]
            .set_transfers
            .recv_timeout(Duration::from_secs(5))
            .unwrap(),
        (Vec::new(), vec![8000]),
    );

    // Move Replica 0's hold to epoch-2 engine and emit `Drain` from epoch-1 engine.
    let epoch2_keep = spawn_swap_replica_with(
        83,
        2,
        8200,
        Arc::clone(&policy1),
        Arc::clone(&next_policy1),
        true,
        SwapReplicaOptions::default(),
    );
    leader1.replicas()[0]
        .next_target(0)
        .hold
        .set_target(GateTarget::Engine(Arc::clone(&epoch2_keep.client)));
    replicas1[0]
        .emit
        .send((
            keep_local,
            vec![
                scheduled(),
                proto::request::Event::Migratable {
                    cause: proto::request::MigrationCause::Drain,
                    denoised_steps: 0,
                    stored_layout: Vec::new(),
                    lend: None,
                },
            ],
        ))
        .unwrap();
    let _ = keep_stream.recv().await;
    let drain_task1 = tokio::spawn(async move { keep_stream.recv().await });
    let (e2_local1, e2_transfer1) = epoch2_keep
        .submitted_tx
        .recv_timeout(Duration::from_secs(5))
        .expect("Drain continuation submitted to epoch-2 engine");
    assert!(
        !e2_transfer1,
        "after 2P2D->Unified (keep), Drain continuation must carry transfer == false"
    );
    epoch2_keep
        .emit
        .send((
            e2_local1,
            vec![
                tokens(0, 1).pop().unwrap(),
                proto::request::Event::Finished {
                    reason: proto::request::FinishReason::Stop,
                    stop_reason: None,
                    prompt_tokens: 4,
                    completion_tokens: 1,
                },
            ],
        ))
        .unwrap();
    assert!(drain_task1.await.unwrap().is_some());
    epoch2_keep.client.shutdown();
    leader1.shutdown().await.unwrap();

    // --- Part 2: `Unified -> 2P2D` (`handoff`) followed by `Drain` AND `checkpoint()` carry
    //     `transfer == true`. ---
    let policy2 = Arc::new(std::sync::Mutex::new(SwapRoutePolicy::Unified));
    let next_policy2 = Arc::new(std::sync::Mutex::new(Some(SwapRoutePolicy::PdSplit {
        prefills: 1,
    })));
    let launches2 = [91, 92];
    let replicas2 = [
        spawn_swap_replica(
            launches2[0],
            9000,
            Arc::clone(&policy2),
            Arc::clone(&next_policy2),
            true,
        ),
        spawn_swap_replica(
            launches2[1],
            9100,
            Arc::clone(&policy2),
            Arc::clone(&next_policy2),
            true,
        ),
    ];
    let clients2: Vec<Arc<EngineClient>> =
        replicas2.iter().map(|r| Arc::clone(&r.client)).collect();
    let leader2 =
        crate::test_support::leader_over(crate::test_support::SERVED_MODEL.to_owned(), clients2);

    let (mut handoff_stream, _) = leader2
        .submit_routed(generating(), Some((0, 0)), None)
        .await
        .expect("submit under Unified with transfer=false");
    let (mut ckpt_stream, _) = leader2
        .submit_routed(generating(), Some((0, 0)), None)
        .await
        .expect("submit second request for checkpoint check");
    let (handoff_local, initial_handoff_transfer) = replicas2[0]
        .submitted_tx
        .recv_timeout(Duration::from_secs(5))
        .unwrap();
    let _ = replicas2[0]
        .submitted_tx
        .recv_timeout(Duration::from_secs(5))
        .unwrap();
    assert!(!initial_handoff_transfer);

    assert_eq!(
        run_program_swap(&leader2, 2, "drain-1p1d", &launches2).await,
        Stage::Committed
    );
    let (mut h_ids, k_ids) = replicas2[0]
        .set_transfers
        .recv_timeout(Duration::from_secs(5))
        .unwrap();
    h_ids.sort_unstable();
    assert_eq!(h_ids, vec![9000, 9001]);
    assert!(k_ids.is_empty());

    // Verify daemon `exec` checkpoint carries updated `transfer == true`.
    let snapshot = ckpt_stream
        .checkpoint(0)
        .expect("active stream checkpoints cleanly");
    let encoded = snapshot.record.expect("checkpoint carries encoded record");
    let decoded = proto::request::Request::decode_wire(&encoded).expect("decode checkpoint record");
    let proto::request::Request::Generation(decoded_gen) = decoded else {
        panic!("expected Generation request in checkpoint");
    };
    assert!(
        decoded_gen.transfer,
        "exec checkpoint after Unified->1P1D (handoff) must carry transfer == true"
    );

    // Verify `MigrationCause::Drain` continuation onto epoch-2 engine carries `transfer == true`.
    let epoch2_handoff = spawn_swap_replica_with(
        93,
        2,
        9200,
        Arc::clone(&policy2),
        Arc::clone(&next_policy2),
        true,
        SwapReplicaOptions::default(),
    );
    leader2.replicas()[0]
        .next_target(0)
        .hold
        .set_target(GateTarget::Engine(Arc::clone(&epoch2_handoff.client)));
    replicas2[0]
        .emit
        .send((
            handoff_local,
            vec![
                scheduled(),
                proto::request::Event::Migratable {
                    cause: proto::request::MigrationCause::Drain,
                    denoised_steps: 0,
                    stored_layout: Vec::new(),
                    lend: None,
                },
            ],
        ))
        .unwrap();
    let _ = handoff_stream.recv().await;
    let drain_task2 = tokio::spawn(async move { handoff_stream.recv().await });
    let (e2_local2, e2_transfer2) = epoch2_handoff
        .submitted_tx
        .recv_timeout(Duration::from_secs(5))
        .expect("Drain continuation submitted to epoch-2 engine");
    assert!(
        e2_transfer2,
        "after Unified->1P1D (handoff), Drain continuation must carry transfer == true"
    );
    epoch2_handoff
        .emit
        .send((
            e2_local2,
            vec![
                tokens(0, 1).pop().unwrap(),
                proto::request::Event::Finished {
                    reason: proto::request::FinishReason::Stop,
                    stop_reason: None,
                    prompt_tokens: 4,
                    completion_tokens: 1,
                },
            ],
        ))
        .unwrap();
    assert!(drain_task2.await.unwrap().is_some());
    epoch2_handoff.client.shutdown();
    leader2.shutdown().await.unwrap();
}

/// `RequestEvents::migrate` must keep zero `.await` points after `client.submit()` returns
/// so cancelling/dropping `stream.recv()` (as SSE `keep_alive` timeouts and `tokio::select!`
/// callers routinely do) while post-swap `Route(held)` is paused can never
/// abandon the newly submitted `EventStream`, leave `self.pending` populated, duplicate the
/// continuation `Submit`, double-count `max_migrations`, or cancel background `SetTransfer`.
#[tokio::test(flavor = "multi_thread")]
async fn program_swap_migrate_reevaluation_preserves_recv_cancel_safety() {
    let policy = Arc::new(std::sync::Mutex::new(SwapRoutePolicy::Unified));
    let next_policy = Arc::new(std::sync::Mutex::new(Some(SwapRoutePolicy::PdSplit {
        prefills: 1,
    })));
    let (submit_arrived_tx, submit_arrived_rx) = std::sync::mpsc::channel();
    let (submit_release_tx, submit_release_rx) = std::sync::mpsc::channel();
    let (route_arrived_tx, route_arrived_rx) = std::sync::mpsc::channel();
    let (route_release_tx, route_release_rx) = std::sync::mpsc::channel();
    let launches = [101, 102];
    let replicas = [
        spawn_swap_replica_with(
            launches[0],
            1,
            10_000,
            Arc::clone(&policy),
            Arc::clone(&next_policy),
            true,
            SwapReplicaOptions {
                submit_gate: Some((submit_arrived_tx, submit_release_rx)),
                held_route_gate: Some((route_arrived_tx, route_release_rx)),
                ..SwapReplicaOptions::default()
            },
        ),
        spawn_swap_replica(
            launches[1],
            10_100,
            Arc::clone(&policy),
            Arc::clone(&next_policy),
            true,
        ),
    ];
    let clients: Vec<Arc<EngineClient>> = replicas.iter().map(|r| Arc::clone(&r.client)).collect();
    let leader = Arc::new(crate::test_support::leader_over(
        crate::test_support::SERVED_MODEL.to_owned(),
        clients,
    ));
    // Strict budget of 1 counted (`Loss`) migration: a non-cancel-safe retry would immediately
    // exceed `max_migrations` and terminate the stream with an error.
    leader.replicas()[1].set_max_migrations(1);

    let (mut stream, _) = leader
        .submit_routed(generating(), Some((1, 0)), None)
        .await
        .expect("submit on Replica 1 under Unified");
    let (r1_local, r1_transfer) = replicas[1]
        .submitted_tx
        .recv_timeout(Duration::from_secs(5))
        .unwrap();
    assert!(!r1_transfer);

    // Emit `Scheduled` followed by `Migratable(Loss)` on Replica 1; drain `Scheduled` so the next
    // `stream.recv()` triggers `carry_out() -> migrate()` onto Replica 0.
    replicas[1]
        .emit
        .send((
            r1_local,
            vec![
                scheduled(),
                proto::request::Event::Migratable {
                    cause: proto::request::MigrationCause::Loss,
                    denoised_steps: 0,
                    stored_layout: Vec::new(),
                    lend: None,
                },
            ],
        ))
        .unwrap();
    assert!(matches!(
        tokio::time::timeout(Duration::from_secs(5), stream.recv())
            .await
            .expect("initial Scheduled"),
        Some(proto::request::Event::Scheduled { .. })
    ));

    let (cancel_tx, cancel_rx) = tokio::sync::oneshot::channel::<()>();
    let recv_task = tokio::spawn(async move {
        tokio::select! {
            _ = cancel_rx => (stream, None),
            event = stream.recv() => (stream, Some(event)),
        }
    });

    // Wait until `migrate()` routed under pre-swap Unified to Replica 0 and sent `Submit`.
    tokio::task::block_in_place(|| submit_arrived_rx.recv_timeout(Duration::from_secs(5)))
        .expect("migrate sent continuation Submit to Replica 0");

    // Commit `Unified -> 1P1D` while `migrate()` is awaiting Replica 0's `Accepted`.
    assert_eq!(
        run_program_swap(&leader, 2, "migrate-cancel-1p1d", &launches).await,
        Stage::Committed
    );
    assert!(
        replicas[0].set_transfers.try_recv().is_err(),
        "swap_programs saw no placed entry while migration was pending"
    );

    // Release Replica 0's `Accepted`: `migrate()` commits `stream` and clears `pending`
    // synchronously, then spawns `reevaluate_entry` which pauses at Replica 0's `held_route_gate`.
    submit_release_tx.send(()).unwrap();
    let (r0_local, r0_transfer) = replicas[0]
        .submitted_tx
        .recv_timeout(Duration::from_secs(5))
        .expect("Replica 0 accepted continuation");
    assert!(
        !r0_transfer,
        "continuation was routed under pre-swap Unified"
    );
    tokio::task::block_in_place(|| route_arrived_rx.recv_timeout(Duration::from_secs(5)))
        .expect("post-swap transfer re-evaluation reached engine route request");

    // Cancel and drop `stream.recv()` while `Route(held)` is STILL paused (simulating SSE
    // `keep_alive` timeout or `tokio::select!` cancellation).
    cancel_tx.send(()).unwrap();
    let (mut stream, cancelled) = recv_task.await.unwrap();
    assert!(
        cancelled.is_none(),
        "recv_task must exit via cancellation branch while Replica 0 has not emitted yet"
    );
    assert!(
        replicas[0].submitted_tx.try_recv().is_err(),
        "cancelling recv() must never duplicate the continuation Submit"
    );

    // Re-enter `stream.recv()` while `held_route_gate` is STILL paused: must receive the token
    // from Replica 0 cleanly (proving `stream` was kept, `pending` was cleared, `max_migrations`
    // was not double-counted, and `recv()` does not stall on `Route(held)`).
    replicas[0]
        .emit
        .send((
            r0_local,
            vec![proto::request::Event::TextToken {
                id: 42,
                logprob: None,
            }],
        ))
        .unwrap();
    assert!(matches!(
        tokio::time::timeout(Duration::from_secs(5), stream.recv())
            .await
            .expect("continuation token after cancelled recv"),
        Some(proto::request::Event::TextToken { id: 42, .. })
    ));

    // Release `held_route_gate`: background `reevaluate_entry` must survive the earlier `recv()`
    // cancellation and deliver `SetTransfer(handoff)` to Replica 0.
    route_release_tx.send(()).unwrap();
    assert_eq!(
        replicas[0]
            .set_transfers
            .recv_timeout(Duration::from_secs(5))
            .expect("background reevaluate_entry must still deliver SetTransfer(handoff)"),
        (vec![10_000], Vec::new()),
    );
    assert!(
        replicas[0].submitted_tx.try_recv().is_err(),
        "Replica 0 must have received exactly one continuation Submit total"
    );

    // Finish the continuation cleanly.
    replicas[0]
        .emit
        .send((
            r0_local,
            vec![proto::request::Event::Finished {
                reason: proto::request::FinishReason::Stop,
                stop_reason: None,
                prompt_tokens: 4,
                completion_tokens: 1,
            }],
        ))
        .unwrap();
    assert!(matches!(
        tokio::time::timeout(Duration::from_secs(5), stream.recv())
            .await
            .expect("continuation Finished"),
        Some(proto::request::Event::Finished {
            reason: proto::request::FinishReason::Stop,
            ..
        })
    ));
    assert_eq!(leader.wal().active_count(), 0);
    leader.shutdown().await.unwrap();
}

/// Regression test for PD same-layout post-swap ITL spikes (`S1`/`S2`/`S6`/`S8`):
/// When multiple active `gen > 0` decode requests sit on a replica that flips to Prefill,
/// `reevaluate_transfers` pipelines their `SetTransfer(handoff)` strictly 1-in-flight per
/// `(source_replica, dest_replica)` link — advancing to the next active decode ONLY once the
/// in-flight handoff continuation emits its first token on the destination replica (or ends), and
/// cancelling remaining waves immediately if a newer committed program swap supersedes the epoch.
#[tokio::test(flavor = "multi_thread")]
async fn program_swap_pipelines_live_decode_handoffs_one_per_link_and_cancels_on_newer_swap() {
    let policy = Arc::new(std::sync::Mutex::new(SwapRoutePolicy::Unified));
    let next_policy = Arc::new(std::sync::Mutex::new(Some(SwapRoutePolicy::PdSplit {
        prefills: 1,
    })));
    let launches = [91, 92];
    let replicas = [
        spawn_swap_replica(
            launches[0],
            11_000,
            Arc::clone(&policy),
            Arc::clone(&next_policy),
            true,
        ),
        spawn_swap_replica(
            launches[1],
            12_000,
            Arc::clone(&policy),
            Arc::clone(&next_policy),
            true,
        ),
    ];
    let clients: Vec<Arc<EngineClient>> = replicas.iter().map(|r| Arc::clone(&r.client)).collect();
    let leader =
        crate::test_support::leader_over(crate::test_support::SERVED_MODEL.to_owned(), clients);

    // Submit 3 active `gen > 0` decode requests on Replica 0 under Unified.
    let mut streams = Vec::new();
    let mut locals = Vec::new();
    for _ in 0..3 {
        let (mut stream, coords) = leader
            .submit_routed(generating(), Some((0, 0)), None)
            .await
            .expect("submit active decode on replica 0");
        assert_eq!(coords.0, 0);
        let (local, transfer) = replicas[0]
            .submitted_tx
            .recv_timeout(Duration::from_secs(5))
            .unwrap();
        assert!(!transfer);
        replicas[0]
            .emit
            .send((local, vec![scheduled(), tokens(0, 1).pop().unwrap()]))
            .unwrap();
        let _ = stream.recv().await;
        let _ = stream.recv().await;
        streams.push(stream);
        locals.push(local);
    }

    // Swap #1: Unified -> 1P1D (Replica 0 -> P, Replica 1 -> D).
    // Wave 0 must dispatch ONLY the first active decode (`11_000`) on link `(0 -> 1)`, leaving
    // `11_001` and `11_002` decoding normally on Replica 0 without freezing together.
    assert_eq!(
        run_program_swap(&leader, 2, "paced-1p1d", &launches).await,
        Stage::Committed
    );
    assert_eq!(
        replicas[0]
            .set_transfers
            .recv_timeout(Duration::from_secs(5))
            .expect("Wave 0 dispatches first active decode handoff"),
        (vec![11_000], Vec::new()),
    );
    // Request #2 (`11_001`) must NOT receive `SetTransfer(handoff)` while request #1 (`11_000`)
    // is still on Replica 0 or importing on Replica 1.
    assert!(
        replicas[0]
            .set_transfers
            .recv_timeout(Duration::from_millis(50))
            .is_err(),
        "Wave 1 must wait until Wave 0's handoff continuation generates on destination"
    );

    // Emit `Migratable(Handoff)` for request #1 (`11_000`) on Replica 0; `migrate()` submits its
    // continuation to Replica 1, but until Replica 1 emits its first token (import done), Wave 1
    // must STILL wait.
    replicas[0]
        .emit
        .send((
            locals[0],
            vec![proto::request::Event::Migratable {
                cause: proto::request::MigrationCause::Handoff,
                denoised_steps: 0,
                stored_layout: Vec::new(),
                lend: None,
            }],
        ))
        .unwrap();
    let mut s0 = streams.remove(0);
    let s0_task = tokio::spawn(async move { s0.recv().await });
    let (r1_local0, r1_transfer0) = replicas[1]
        .submitted_tx
        .recv_timeout(Duration::from_secs(5))
        .expect("continuation of request #1 submitted to Replica 1");
    assert!(!r1_transfer0);
    assert!(
        replicas[0]
            .set_transfers
            .recv_timeout(Duration::from_millis(50))
            .is_err(),
        "Wave 1 must wait until Replica 1 emits the first token after import"
    );

    // Now Replica 1 emits the first token for request #1 -> Wave 1 immediately dispatches
    // `SetTransfer(handoff: [11_001])` while `11_002` stays resident!
    replicas[1]
        .emit
        .send((r1_local0, vec![tokens(10, 1).pop().unwrap()]))
        .unwrap();
    assert!(matches!(
        tokio::time::timeout(Duration::from_secs(5), s0_task)
            .await
            .expect("request #1 emits first token on destination")
            .unwrap(),
        Some(proto::request::Event::TextToken { .. })
    ));
    assert_eq!(
        replicas[0]
            .set_transfers
            .recv_timeout(Duration::from_secs(5))
            .expect("Wave 1 dispatches second active decode handoff after Wave 0 settles"),
        (vec![11_001], Vec::new()),
    );

    // While request #2 (`11_001`) is in flight and request #3 (`11_002`) is still queued in Swap #1,
    // commit Swap #2 (`1P1D -> Unified`). Swap #1's remaining Wave 2 must abort immediately and
    // Swap #2 must cleanly emit `SetTransfer(keep: [11_001, 11_002])` on Replica 0!
    *next_policy.lock().unwrap() = Some(SwapRoutePolicy::Unified);
    assert_eq!(
        run_program_swap(&leader, 3, "paced-back-to-unified", &launches).await,
        Stage::Committed
    );
    let (r0_handoff, mut r0_keep) = replicas[0]
        .set_transfers
        .recv_timeout(Duration::from_secs(5))
        .expect("Swap #2 emits keep for remaining active requests on Replica 0");
    r0_keep.sort_unstable();
    assert!(r0_handoff.is_empty());
    assert_eq!(r0_keep, vec![11_001, 11_002]);
    assert!(
        replicas[0]
            .set_transfers
            .recv_timeout(Duration::from_millis(50))
            .is_err(),
        "superseded Swap #1 must never emit stale Wave 2 handoff after Swap #2 committed"
    );

    leader.shutdown().await.unwrap();
}

/// Builds a two-replica swap fixture with explicit physical link-window parameters and a live
/// `Observer` pre-populated with `dest_free_positions` reported by Replica 1 (epoch 2).
fn handoff_window_fixture(
    launches: [u64; 2],
    engine_id_bases: [u64; 2],
    tp_size: usize,
    queue_depth: usize,
    max_num_batched_tokens: usize,
    dest_free_positions: u64,
) -> (Leader, [ScriptedSwapReplica; 2]) {
    let policy = Arc::new(std::sync::Mutex::new(SwapRoutePolicy::Unified));
    let next_policy = Arc::new(std::sync::Mutex::new(Some(SwapRoutePolicy::PdSplit {
        prefills: 1,
    })));
    let replicas = [
        spawn_swap_replica_with(
            launches[0],
            1,
            engine_id_bases[0],
            Arc::clone(&policy),
            Arc::clone(&next_policy),
            true,
            SwapReplicaOptions::default(),
        ),
        spawn_swap_replica_with(
            launches[1],
            2,
            engine_id_bases[1],
            Arc::clone(&policy),
            Arc::clone(&next_policy),
            true,
            SwapReplicaOptions::default(),
        ),
    ];
    let clients: Vec<Option<Arc<EngineClient>>> = replicas
        .iter()
        .map(|r| Some(Arc::clone(&r.client)))
        .collect();

    let mut options = crate::test_support::default_config();
    options.checkpoint.model = Some(crate::test_support::SERVED_MODEL.to_owned());
    options.checkpoint.served_model_name = Some(crate::test_support::SERVED_MODEL.to_owned());
    options.engine.mem_fraction_static = Some(0.7);
    options.engine.max_num_batched_tokens = std::num::NonZeroUsize::new(max_num_batched_tokens);
    options.engine.max_running_requests = std::num::NonZeroUsize::new(64).unwrap();
    options.placement.tensor_parallel_size = std::num::NonZeroUsize::new(tp_size).unwrap();
    options.placement.device.queue_depth = std::num::NonZeroUsize::new(queue_depth).unwrap();
    options.service.logging = crate::config::LoggingConfig {
        log_requests: false,
        log_stats: false,
        ..crate::config::LoggingConfig::default()
    };

    let observer = Arc::new(Observer::new(observe_span(&options)));
    observer.record(
        2,
        0,
        &proto::report::SchedulerStats {
            device_pages: proto::report::Pages {
                used: 0,
                capacity: 256,
                reclaimable: 0,
                positions: dest_free_positions,
            },
            ..Default::default()
        },
    );
    let (updater, epochs) = crate::test_support::test_updater_with_epochs();
    let leader = Leader::new_optional(
        clients,
        &options,
        crate::config::ModelKind::Chat,
        observer,
        crate::test_support::recorder(),
        updater,
        epochs,
    )
    .unwrap();
    (leader, replicas)
}

fn generating_with_prompt_len(prompt_len: usize) -> proto::request::Request {
    let mut request = generating();
    if let proto::request::Request::Generation(ref mut gen_req) = request {
        gen_req.prompt_token_ids = (1..=prompt_len).map(|i| i as u32).collect();
    }
    request
}

/// Pipelined sliding-window handoff admission and admission-time (`Event::Scheduled`) settlement:
/// - With `tp=2, queue_depth=2` (`max_in_flight=4`), `max_num_batched_tokens=16`
///   (`step_envelope=32`), and destination `free_positions=15`, `token_budget = min(32, 15) = 15`.
/// - Four active `gen > 0` decodes of 5 KV tokens each (`prompt=4, gen=1`) MUST pipeline 3 in
///   Wave 0 (`3 * 5 = 15 <= 15`) and hold the 4th (`20 > 15`).
/// - As soon as request #0 migrates to Replica 1 and Replica 1 emits `Event::Scheduled` (import
///   landed, BEFORE any `TextToken` is produced), the sliding window MUST immediately settle
///   request #0 and dispatch Wave 1 for request #3, while suppressing any duplicate
///   `Event::Scheduled` toward request #0's consumer stream.
#[tokio::test(flavor = "multi_thread")]
async fn program_swap_handoff_gate_pipelines_within_token_window_and_settles_on_scheduled() {
    let launches = [97, 98];
    let (leader, replicas) = handoff_window_fixture(launches, [17_000, 18_000], 2, 2, 16, 15);

    let mut streams = Vec::new();
    let mut locals = Vec::new();
    for _ in 0..4 {
        let (mut stream, coords) = leader
            .submit_routed(generating_with_prompt_len(4), Some((0, 0)), None)
            .await
            .expect("submit active decode on replica 0");
        assert_eq!(coords.0, 0);
        let (local, transfer) = replicas[0]
            .submitted_tx
            .recv_timeout(Duration::from_secs(5))
            .unwrap();
        assert!(!transfer);
        replicas[0]
            .emit
            .send((local, vec![scheduled(), tokens(0, 1).pop().unwrap()]))
            .unwrap();
        assert!(matches!(
            stream.recv().await,
            Some(proto::request::Event::Scheduled { .. })
        ));
        assert!(matches!(
            stream.recv().await,
            Some(proto::request::Event::TextToken { .. })
        ));
        streams.push(stream);
        locals.push(local);
    }

    assert_eq!(
        run_program_swap(&leader, 2, "window-pipeline-1p1d", &launches).await,
        Stage::Committed
    );
    let (mut wave0_handoff, wave0_keep) = replicas[0]
        .set_transfers
        .recv_timeout(Duration::from_secs(5))
        .expect("Wave 0 pipelines the 3 decodes fitting inside token_budget=15");
    wave0_handoff.sort_unstable();
    assert!(wave0_keep.is_empty());
    assert_eq!(wave0_handoff, vec![17_000, 17_001, 17_002]);
    assert!(
        replicas[0]
            .set_transfers
            .recv_timeout(Duration::from_millis(50))
            .is_err(),
        "4th decode (20 > 15 tokens) must wait until an in-flight handoff settles"
    );

    // Migrate request #0 (`17_000`) to Replica 1. Until Replica 1 emits `Event::Scheduled`
    // (past import), Wave 1 must still hold request #3.
    replicas[0]
        .emit
        .send((
            locals[0],
            vec![proto::request::Event::Migratable {
                cause: proto::request::MigrationCause::Handoff,
                denoised_steps: 0,
                stored_layout: Vec::new(),
                lend: None,
            }],
        ))
        .unwrap();
    let mut s0 = streams.remove(0);
    let s0_task = tokio::spawn(async move { s0.recv().await });
    let (r1_local0, r1_transfer0) = replicas[1]
        .submitted_tx
        .recv_timeout(Duration::from_secs(5))
        .expect("continuation of request #0 submitted to Replica 1");
    assert!(!r1_transfer0);
    assert!(
        replicas[0]
            .set_transfers
            .recv_timeout(Duration::from_millis(50))
            .is_err(),
        "Wave 1 must wait while request #0 is still importing on Replica 1"
    );

    // Emit ONLY `Event::Scheduled` (no `TextToken` yet): handoff settles immediately past import,
    // releasing Wave 1 (`17_003`) without waiting for destination's first generated token.
    replicas[1]
        .emit
        .send((r1_local0, vec![scheduled()]))
        .unwrap();
    assert_eq!(
        replicas[0]
            .set_transfers
            .recv_timeout(Duration::from_secs(5))
            .expect("Wave 1 dispatches 4th decode immediately on Event::Scheduled"),
        (vec![17_003], Vec::new()),
    );

    // Confirm consumer stream did NOT receive a duplicate `Event::Scheduled`: `s0_task` must
    // still be waiting until a real `TextToken` arrives on destination.
    assert!(
        !s0_task.is_finished(),
        "continuation Event::Scheduled must be suppressed from consumer stream"
    );
    replicas[1]
        .emit
        .send((r1_local0, vec![tokens(10, 1).pop().unwrap()]))
        .unwrap();
    assert!(matches!(
        tokio::time::timeout(Duration::from_secs(5), s0_task)
            .await
            .expect("request #0 emits next token on destination")
            .unwrap(),
        Some(proto::request::Event::TextToken { .. })
    ));

    leader.shutdown().await.unwrap();
}

/// Long-context safety & liveness bound:
/// When a request's KV length (`prompt=40, gen=1` -> 41 tokens) exceeds the destination's step
/// envelope (`max_num_batched_tokens * queue_depth = 16 * 2 = 32`), even with ample destination
/// free KV headroom (`1_000_000`) and `max_in_flight = 8`, the link window MUST still admit 1
/// request at a time for forward progress and hold the second until the first settles.
#[tokio::test(flavor = "multi_thread")]
async fn program_swap_handoff_gate_clamps_long_context_to_one_in_flight() {
    let launches = [99, 100];
    let (leader, replicas) =
        handoff_window_fixture(launches, [19_000, 20_000], 4, 2, 16, 1_000_000);

    let mut streams = Vec::new();
    let mut locals = Vec::new();
    for _ in 0..2 {
        let (mut stream, coords) = leader
            .submit_routed(generating_with_prompt_len(40), Some((0, 0)), None)
            .await
            .expect("submit long-context decode on replica 0");
        assert_eq!(coords.0, 0);
        let (local, transfer) = replicas[0]
            .submitted_tx
            .recv_timeout(Duration::from_secs(5))
            .unwrap();
        assert!(!transfer);
        replicas[0]
            .emit
            .send((local, vec![scheduled(), tokens(0, 1).pop().unwrap()]))
            .unwrap();
        let _ = stream.recv().await;
        let _ = stream.recv().await;
        streams.push(stream);
        locals.push(local);
    }

    assert_eq!(
        run_program_swap(&leader, 2, "long-context-1p1d", &launches).await,
        Stage::Committed
    );
    assert_eq!(
        replicas[0]
            .set_transfers
            .recv_timeout(Duration::from_secs(5))
            .expect("Wave 0 admits 1 oversized decode for liveness"),
        (vec![19_000], Vec::new()),
    );
    assert!(
        replicas[0]
            .set_transfers
            .recv_timeout(Duration::from_millis(50))
            .is_err(),
        "second oversized decode (41 + 41 > 32) must wait for first to settle"
    );

    replicas[0]
        .emit
        .send((
            locals[0],
            vec![proto::request::Event::Migratable {
                cause: proto::request::MigrationCause::Handoff,
                denoised_steps: 0,
                stored_layout: Vec::new(),
                lend: None,
            }],
        ))
        .unwrap();
    let mut s0 = streams.remove(0);
    let s0_task = tokio::spawn(async move { s0.recv().await });
    let (r1_local0, _) = replicas[1]
        .submitted_tx
        .recv_timeout(Duration::from_secs(5))
        .expect("continuation of long-context request #0 submitted to Replica 1");
    replicas[1]
        .emit
        .send((r1_local0, vec![scheduled()]))
        .unwrap();
    assert_eq!(
        replicas[0]
            .set_transfers
            .recv_timeout(Duration::from_secs(5))
            .expect("Wave 1 dispatches second oversized decode after first settles"),
        (vec![19_001], Vec::new()),
    );

    s0_task.abort();
    drop(streams);
    leader.shutdown().await.unwrap();
}

/// Parallel-channel concurrency cap on tiny prompts:
/// When `token_budget` is abundant (`8192 * 2 = 16384`, `dest_free = 100_000`) and tiny decodes
/// carry only 5 tokens each, the link window MUST still cap concurrent in-flight handoffs at
/// `tp_size * queue_depth` (`1 * 2 = 2`) and refill one slot at a time as prior handoffs settle.
#[tokio::test(flavor = "multi_thread")]
async fn program_swap_handoff_gate_caps_concurrency_by_parallel_channels_on_tiny_prompts() {
    let launches = [101, 102];
    let (leader, replicas) =
        handoff_window_fixture(launches, [21_000, 22_000], 1, 2, 8_192, 100_000);

    let mut streams = Vec::new();
    let mut locals = Vec::new();
    for _ in 0..4 {
        let (mut stream, coords) = leader
            .submit_routed(generating_with_prompt_len(4), Some((0, 0)), None)
            .await
            .expect("submit tiny decode on replica 0");
        assert_eq!(coords.0, 0);
        let (local, transfer) = replicas[0]
            .submitted_tx
            .recv_timeout(Duration::from_secs(5))
            .unwrap();
        assert!(!transfer);
        replicas[0]
            .emit
            .send((local, vec![scheduled(), tokens(0, 1).pop().unwrap()]))
            .unwrap();
        let _ = stream.recv().await;
        let _ = stream.recv().await;
        streams.push(stream);
        locals.push(local);
    }

    assert_eq!(
        run_program_swap(&leader, 2, "channel-cap-1p1d", &launches).await,
        Stage::Committed
    );
    let (mut wave0_handoff, wave0_keep) = replicas[0]
        .set_transfers
        .recv_timeout(Duration::from_secs(5))
        .expect("Wave 0 caps tiny decodes at tp_size * queue_depth = 2");
    wave0_handoff.sort_unstable();
    assert!(wave0_keep.is_empty());
    assert_eq!(wave0_handoff, vec![21_000, 21_001]);
    assert!(
        replicas[0]
            .set_transfers
            .recv_timeout(Duration::from_millis(50))
            .is_err(),
        "remaining tiny decodes must wait while 2 channels are occupied"
    );

    // Settling 1 in-flight handoff opens exactly 1 channel -> dispatches `[21_002]` and holds `21_003`.
    replicas[0]
        .emit
        .send((
            locals[0],
            vec![proto::request::Event::Migratable {
                cause: proto::request::MigrationCause::Handoff,
                denoised_steps: 0,
                stored_layout: Vec::new(),
                lend: None,
            }],
        ))
        .unwrap();
    let mut s0 = streams.remove(0);
    let s0_task = tokio::spawn(async move { s0.recv().await });
    let (r1_local0, _) = replicas[1]
        .submitted_tx
        .recv_timeout(Duration::from_secs(5))
        .expect("continuation of tiny request #0 submitted to Replica 1");
    replicas[1]
        .emit
        .send((r1_local0, vec![scheduled()]))
        .unwrap();
    assert_eq!(
        replicas[0]
            .set_transfers
            .recv_timeout(Duration::from_secs(5))
            .expect("Wave 1 refills exactly one freed channel"),
        (vec![21_002], Vec::new()),
    );
    assert!(
        replicas[0]
            .set_transfers
            .recv_timeout(Duration::from_millis(50))
            .is_err(),
        "4th decode must still wait while 2 channels (`21_001`, `21_002`) remain occupied"
    );

    s0_task.abort();
    drop(streams);
    leader.shutdown().await.unwrap();
}

/// Regression for Round 1 P1-3 (`SetTransfer` RPC failure):
/// When `SetTransfer(handoff)` fails on Replica 0 during Wave 0 with multiple active `gen > 0`
/// decodes queued on `(0 -> 1)`:
/// 1. `WalEntry.request.transfer` MUST be reverted to `false` (no dirty WAL left behind), and
/// 2. remaining queued waves for the failed source replica MUST be dropped immediately (zero
///    tight-loop retry storm against the failing replica).
#[tokio::test(flavor = "multi_thread")]
async fn program_swap_set_transfer_rpc_failure_reverts_wal_and_aborts_failed_source_without_retry_storm()
 {
    let policy = Arc::new(std::sync::Mutex::new(SwapRoutePolicy::Unified));
    let next_policy = Arc::new(std::sync::Mutex::new(Some(SwapRoutePolicy::PdSplit {
        prefills: 1,
    })));
    let launches = [95, 96];
    let replicas = [
        spawn_swap_replica_with(
            launches[0],
            1,
            15_000,
            Arc::clone(&policy),
            Arc::clone(&next_policy),
            true,
            SwapReplicaOptions {
                fail_set_transfer: true,
                ..Default::default()
            },
        ),
        spawn_swap_replica(
            launches[1],
            16_000,
            Arc::clone(&policy),
            Arc::clone(&next_policy),
            true,
        ),
    ];
    let clients: Vec<Arc<EngineClient>> = replicas.iter().map(|r| Arc::clone(&r.client)).collect();
    let leader =
        crate::test_support::leader_over(crate::test_support::SERVED_MODEL.to_owned(), clients);

    let mut streams = Vec::new();
    for _ in 0..3 {
        let (mut stream, coords) = leader
            .submit_routed(generating(), Some((0, 0)), None)
            .await
            .expect("submit active decode on replica 0");
        assert_eq!(coords.0, 0);
        let (local, transfer) = replicas[0]
            .submitted_tx
            .recv_timeout(Duration::from_secs(5))
            .unwrap();
        assert!(!transfer);
        replicas[0]
            .emit
            .send((local, vec![scheduled(), tokens(0, 1).pop().unwrap()]))
            .unwrap();
        let _ = stream.recv().await;
        let _ = stream.recv().await;
        streams.push(stream);
    }

    assert_eq!(
        run_program_swap(&leader, 2, "fail-set-transfer-1p1d", &launches).await,
        Stage::Committed
    );
    // Wave 0 attempts `SetTransfer(handoff: [15_000])` ONCE and fails.
    assert_eq!(
        replicas[0]
            .set_transfers
            .recv_timeout(Duration::from_secs(5))
            .expect("Wave 0 must attempt SetTransfer once"),
        (vec![15_000], Vec::new()),
    );
    // Waves 1..2 MUST NOT tight-loop retry against the failed source replica.
    assert!(
        replicas[0]
            .set_transfers
            .recv_timeout(Duration::from_millis(80))
            .is_err(),
        "failed source replica must not receive tight-loop retry SetTransfers"
    );

    // Verify WAL `transfer` flag on request #1 was reverted to `false` (not left dirty as `true`).
    let snapshot = streams[0]
        .checkpoint(0)
        .expect("active stream checkpoints cleanly");
    let record = snapshot
        .record
        .as_deref()
        .expect("checkpoint carries generation record");
    let decoded = proto::request::Request::decode_wire(record).expect("checkpoint record decodes");
    let proto::request::Request::Generation(gen_req) = decoded else {
        panic!("expected Generation request in checkpoint");
    };
    assert!(
        !gen_req.transfer,
        "failed SetTransfer RPC must revert WAL transfer flag back to false"
    );

    leader.shutdown().await.unwrap();
}

/// Materializing a shorthand `tensor_parallel_size = 2, data_parallel_size = 2` layout into
/// explicit `worker_groups` during failover keeps untouched sibling replicas equivalent under
/// `same_replica_engine_config`, while an actual layout or option change is detected as distinct.
#[test]
fn same_replica_engine_config_matches_untouched_sibling_across_shorthand_failover() {
    use crate::config::{parse, validate};
    use crate::leader::failover::{ClusterGpus, HostGpu, UnusableGpu, select_failover_config};
    use crate::leader::prepare::replica_configs;
    use storage_server::transfer::GpuRecoveryAction;

    let (current, stated) = parse(
        r#"
model = "test-model"
mem_fraction_static = 0.7
hosts = ["host-a"]
tensor_parallel_size = 2
data_parallel_size = 2
[device_config]
devices = [0, 1, 2, 3]
"#,
    )
    .unwrap();
    validate(&current, &stated).unwrap();

    let cluster = ClusterGpus {
        hosts: BTreeMap::from([(
            "host-a".to_owned(),
            vec![
                HostGpu {
                    ordinal: 0,
                    physical: 0,
                    uuid: None,
                    holder: Some("deployment test-model".to_owned()),
                    recovery_action: GpuRecoveryAction::GpuReset,
                    health_error: None,
                },
                HostGpu {
                    ordinal: 1,
                    physical: 1,
                    uuid: None,
                    holder: Some("deployment test-model".to_owned()),
                    recovery_action: GpuRecoveryAction::None,
                    health_error: None,
                },
                HostGpu {
                    ordinal: 2,
                    physical: 2,
                    uuid: None,
                    holder: Some("deployment test-model".to_owned()),
                    recovery_action: GpuRecoveryAction::None,
                    health_error: None,
                },
                HostGpu {
                    ordinal: 3,
                    physical: 3,
                    uuid: None,
                    holder: Some("deployment test-model".to_owned()),
                    recovery_action: GpuRecoveryAction::None,
                    health_error: None,
                },
                HostGpu {
                    ordinal: 4,
                    physical: 4,
                    uuid: None,
                    holder: None,
                    recovery_action: GpuRecoveryAction::None,
                    health_error: None,
                },
            ],
        )]),
    };

    let next = select_failover_config(
        &current,
        &[UnusableGpu {
            host: "host-a".to_owned(),
            ordinal: 0,
            physical: 0,
            action: GpuRecoveryAction::GpuReset,
            detail: None,
        }],
        &cluster,
    )
    .unwrap();

    let before_replicas =
        replica_configs(&crate::config::engine_config(&current).unwrap()).unwrap();
    let after_replicas = replica_configs(&crate::config::engine_config(&next).unwrap()).unwrap();

    // Replica 0 moved from GPU 0 to GPU 4 -> must NOT match.
    assert!(!super::same_replica_engine_config(
        &before_replicas[0],
        &after_replicas[0]
    ));
    // Replica 1 stayed on GPUs 2 and 3 -> MUST match even though shorthand `tensor_parallel_size`
    // was cleared when `worker_groups` was materialized.
    assert!(super::same_replica_engine_config(
        &before_replicas[1],
        &after_replicas[1]
    ));
}

/// Applies a live `Epoch` update (number `1`) to `updater` so `updater.phase_of(1)` is
/// `Some(Stage::Preparing)` while `EpochFollow::join_targets` runs.
fn apply_preparing_epoch_update(
    updater: &crate::updates::Updater,
    epochs: &crate::epoch::Epochs,
    options: &Config,
    host: &str,
    targets: &[(proto::config::EngineArgs, Vec<(String, u64)>)],
) {
    let serving = Epoch::of(options.clone()).expect("serving config resolves");
    updater.adopt_records(
        vec![(
            1,
            EpochStatus {
                epoch: 1,
                engine_config: serving.engine.clone(),
                previous: None,
                status: hlse_core::updater::EpochRecordState::Serving,
                generation: Some(1),
            },
        )],
        Vec::new(),
    );
    let recorded = epochs.recorded(1).expect("serving epoch adopted");
    let mut target = serving.clone();
    target.engine.package = Some(std::sync::Arc::new(proto::config::Package {
        directory: "/deployment".to_owned(),
        digest: "next".to_owned(),
        kernels: proto::config::Kernels::new(),
    }));
    let mut record = epochs.get(1).expect("serving record");
    record.epoch = 2;
    record.generation = None;
    let nodes = vec![update::node(
        host.to_owned(),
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
    let launches: Vec<_> = targets
        .iter()
        .map(|(launch, _)| (launch.clone(), Vec::new()))
        .collect();
    let target_layouts = vec![target.engine.layout(); targets.len()];
    let plan = update::epoch_plan(
        &record,
        &launches,
        &target_layouts,
        &[],
        (false, false, core::WHOLE, false),
    );
    let update = update::epoch(
        (1, recorded, "engine".to_owned()),
        target,
        nodes,
        Duration::ZERO,
        plan,
        record,
        launches,
    );
    updater.apply(update).expect("update 1 applies");
    assert_eq!(updater.phase_of(1), Some(Stage::Preparing));
}

/// Reproduces `HANDOFF.md:210-217` on the daemon side (`follow.rs::join_targets` +
/// `EngineControl::join_target`):
/// When target replica 0 fails startup while target replica 1 stays connected without finishing,
/// `join_targets` must fail fast, roll back the update, and cancel replica 1's wait instead of
/// blocking indefinitely in `join_all` / `await_starts`.
#[tokio::test(flavor = "multi_thread")]
async fn join_targets_fails_fast_when_one_replica_fails_and_abandons_hanging_sibling() {
    use proto::request::wire::{self, from_engine};

    let mut options = Config::default();
    options.engine.mem_fraction_static = Some(0.7);
    let host = crate::config::leader_host(&options);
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
    let leader = crate::test_support::scripted_leader();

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

    let dial_and_welcome = |path: &std::path::Path, engine: u64| {
        let mut conn =
            service::Connection::connect(&service::Endpoint::unix(path)).expect("connect");
        conn.deliver(&wire::Hello {
            oldest: proto::ENGINE_INTERFACE.oldest(),
            newest: proto::ENGINE_INTERFACE.newest(),
            build: proto::BUILD.to_owned(),
            engine,
            interface: proto::process::Interface::Requests as i32,
            abi_identity: hlse::abi::IDENTITY.to_owned(),
        })
        .expect("hello");
        let welcome: wire::Welcome = conn
            .recv(Duration::from_secs(5))
            .expect("welcome recv")
            .expect("welcome frame");
        assert!(welcome.refusal.is_none());
        conn
    };

    let requests_0 = directory.path().join("requests.sock");
    let requests_1 = directory.path().join("requests.sock");
    let (t1_started_tx, t1_started_rx) = std::sync::mpsc::channel::<()>();
    let (release_1_tx, release_1_rx) = std::sync::mpsc::channel::<()>();

    // Target replica 1 dials, reports Starting, and hangs silently keeping its socket open.
    let t1 = std::thread::spawn(move || {
        let mut conn = dial_and_welcome(&requests_1, 21);
        send(
            &mut conn,
            from_engine::Kind::State(wire::State {
                state: wire::EngineState::Starting as i32,
                info: None,
                error: String::new(),
                stage: "loading_ranks".to_owned(),
                fault: None,
            }),
        );
        let _ = t1_started_tx.send(());
        let _ = release_1_rx.recv();
        drop(conn);
    });
    // Target replica 0 fails startup once replica 1 is parked mid-Starting, proving `join_targets`
    // fails fast and cancels replica 1's post-dial wait immediately.
    let t0 = std::thread::spawn(move || {
        t1_started_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("replica 1 reached Starting");
        let mut conn = dial_and_welcome(&requests_0, 20);
        send(
            &mut conn,
            from_engine::Kind::State(wire::State {
                state: wire::EngineState::Failed as i32,
                info: None,
                error: "rank 0 startup failed".to_owned(),
                stage: String::new(),
                fault: None,
            }),
        );
    });

    let launch = proto::config::EngineArgs::new(
        crate::config::engine_config(&options).expect("engine config"),
    );
    let targets = vec![
        (launch.clone(), vec![(host.clone(), 20)]),
        (launch, vec![(host.clone(), 21)]),
    ];
    apply_preparing_epoch_update(&updater, &epochs, &options, &host, &targets);
    let target = EpochTarget {
        control: Arc::clone(&control),
        targets,
        moved: vec![0],
        config: Box::new(options),
        epoch: 2,
        keep: false,
        fraction_boosts: crate::leader::replica::FractionBoosts::new(),
    };
    let follow =
        follow::EpochFollow::new(Arc::clone(&leader.replicas), &leader.replicas()[0], target);
    let mut phases = updater.watch();
    let result = tokio::time::timeout(
        Duration::from_secs(2),
        follow.join_targets(&updater, 1, &mut phases),
    )
    .await;

    let _ = release_1_tx.send(());
    t0.join().unwrap();
    t1.join().unwrap();
    leader.shutdown().await.unwrap();

    let joined = result.expect("join_targets must fail fast instead of hanging on sibling replica");
    assert!(joined.is_none());
}

/// Reproduces `HANDOFF.md:210-217` on the daemon side: when a target engine dials, reports
/// `Starting`, and then stalls without reporting further startup progress past
/// `worker_config.join_timeout`, `join_targets` must abort instead of hanging indefinitely.
#[tokio::test(flavor = "multi_thread")]
async fn join_targets_times_out_silent_engine_without_startup_progress() {
    use proto::request::wire::{self, from_engine};

    let mut options = Config::default();
    options.engine.mem_fraction_static = Some(0.7);
    options.engine.worker.join_timeout = Duration::from_millis(200);
    let host = crate::config::leader_host(&options);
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
    let leader = crate::test_support::scripted_leader();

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

    let requests = directory.path().join("requests.sock");
    let (release_tx, release_rx) = std::sync::mpsc::channel::<()>();
    let target_thread = std::thread::spawn(move || {
        let mut conn =
            service::Connection::connect(&service::Endpoint::unix(&requests)).expect("connect");
        conn.deliver(&wire::Hello {
            oldest: proto::ENGINE_INTERFACE.oldest(),
            newest: proto::ENGINE_INTERFACE.newest(),
            build: proto::BUILD.to_owned(),
            engine: 30,
            interface: proto::process::Interface::Requests as i32,
            abi_identity: hlse::abi::IDENTITY.to_owned(),
        })
        .expect("hello");
        let _welcome: wire::Welcome = conn
            .recv(Duration::from_secs(5))
            .expect("welcome")
            .expect("welcome frame");
        send(
            &mut conn,
            from_engine::Kind::State(wire::State {
                state: wire::EngineState::Starting as i32,
                info: None,
                error: String::new(),
                stage: "loading_ranks".to_owned(),
                fault: None,
            }),
        );
        let _ = release_rx.recv();
        drop(conn);
    });

    let launch = proto::config::EngineArgs::new(
        crate::config::engine_config(&options).expect("engine config"),
    );
    let targets = vec![(launch, vec![(host.clone(), 30)])];
    apply_preparing_epoch_update(&updater, &epochs, &options, &host, &targets);
    let target = EpochTarget {
        control: Arc::clone(&control),
        targets,
        moved: vec![0],
        config: Box::new(options),
        epoch: 2,
        keep: false,
        fraction_boosts: crate::leader::replica::FractionBoosts::new(),
    };
    let follow =
        follow::EpochFollow::new(Arc::clone(&leader.replicas), &leader.replicas()[0], target);
    let mut phases = updater.watch();
    let result = tokio::time::timeout(
        Duration::from_secs(2),
        follow.join_targets(&updater, 1, &mut phases),
    )
    .await;

    let _ = release_tx.send(());
    target_thread.join().unwrap();
    leader.shutdown().await.unwrap();

    let joined = result.expect("join_targets must fail once silent startup exceeds join_timeout");
    assert!(joined.is_none());
}

/// Healthy long startups that emit periodic `EngineState::Starting` progress frames within each
/// `worker_config.join_timeout` window must succeed even when total startup wall time exceeds
/// `join_timeout`.
#[tokio::test(flavor = "multi_thread")]
async fn join_targets_succeeds_across_join_timeout_when_engine_reports_starting_progress() {
    use proto::request::wire::{self, from_engine};

    let mut options = Config::default();
    options.engine.mem_fraction_static = Some(0.7);
    options.engine.worker.join_timeout = Duration::from_millis(160);
    let host = crate::config::leader_host(&options);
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
    let leader = crate::test_support::scripted_leader();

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

    let requests = directory.path().join("requests.sock");
    let (done_tx, done_rx) = std::sync::mpsc::channel::<()>();
    let target_thread = std::thread::spawn(move || {
        let mut conn =
            service::Connection::connect(&service::Endpoint::unix(&requests)).expect("connect");
        conn.deliver(&wire::Hello {
            oldest: proto::ENGINE_INTERFACE.oldest(),
            newest: proto::ENGINE_INTERFACE.newest(),
            build: proto::BUILD.to_owned(),
            engine: 31,
            interface: proto::process::Interface::Requests as i32,
            abi_identity: hlse::abi::IDENTITY.to_owned(),
        })
        .expect("hello");
        let welcome: wire::Welcome = conn
            .recv(Duration::from_secs(5))
            .expect("welcome")
            .expect("welcome frame");
        assert!(welcome.refusal.is_none());

        // Emit 5 stage progress updates spaced 55 ms apart (~275 ms total > 160 ms join_timeout),
        // proving each `Starting` frame resets the silent-startup deadline.
        let stages = [
            "meeting_peers",
            "loading_ranks",
            "opening_session",
            "warming_up",
            "settling_storage",
        ];
        for stage in stages {
            send(
                &mut conn,
                from_engine::Kind::State(wire::State {
                    state: wire::EngineState::Starting as i32,
                    info: None,
                    error: String::new(),
                    stage: stage.to_owned(),
                    fault: None,
                }),
            );
            if done_rx.recv_timeout(Duration::from_millis(55)).is_ok() {
                return;
            }
        }
        send(
            &mut conn,
            from_engine::Kind::State(wire::State {
                state: wire::EngineState::Parked as i32,
                info: Some(wire_info()),
                error: String::new(),
                stage: String::new(),
                fault: None,
            }),
        );
        let _ = done_rx.recv();
        drop(conn);
    });

    let launch = proto::config::EngineArgs::new(
        crate::config::engine_config(&options).expect("engine config"),
    );
    let targets = vec![(launch, vec![(host.clone(), 31)])];
    apply_preparing_epoch_update(&updater, &epochs, &options, &host, &targets);
    let target = EpochTarget {
        control: Arc::clone(&control),
        targets,
        moved: vec![0],
        config: Box::new(options),
        epoch: 2,
        keep: false,
        fraction_boosts: crate::leader::replica::FractionBoosts::new(),
    };
    let follow =
        follow::EpochFollow::new(Arc::clone(&leader.replicas), &leader.replicas()[0], target);
    let mut phases = updater.watch();
    let joined = tokio::time::timeout(
        Duration::from_secs(3),
        follow.join_targets(&updater, 1, &mut phases),
    )
    .await
    .expect("healthy startup with progress must not hang");

    let clients = joined.expect("healthy startup reporting progress past join_timeout must join");
    assert_eq!(clients.len(), 1);
    drop(clients);
    let _ = done_tx.send(());
    target_thread.join().unwrap();
    leader.shutdown().await.unwrap();
}

/// Regression test for `EpochFollow::relaunch_previous_replica`:
/// When `Drain` command delivery to a previous-epoch engine fails before rollback, core records
/// that launch in `u.unserved` and stops it. On a subsequent rollback whose previous-epoch
/// relaunch fails, the follower must still settle the replica on its first attempt rather than
/// mistaking the earlier `u.unserved` entry for an already-settled relaunch:
/// - for a non-`Incorrect` rollback (`Decision`), core keeps the target (`kept == true`) and the
///   replica stays routed to the target engine instead of being blackholed;
/// - for an `Incorrect` rollback (`NonFiniteLogits`), core rejects the target (`kept == false`)
///   and the replica triggers `relaunch_lost()` recovery instead of staying stranded.
#[tokio::test(flavor = "multi_thread")]
async fn failed_rollback_relaunch_after_drain_command_failure_settles_kept_and_unkept_replicas() {
    const BUILD: &str = "2.0.0+target";

    for (failure, expect_kept) in [
        (
            proto::admin::Failure::new(
                proto::admin::FailureKind::Decision,
                "operator rollback".to_owned(),
            ),
            true,
        ),
        (
            proto::admin::Failure::new(
                proto::admin::FailureKind::NonFiniteLogits,
                "non-finite logits on target".to_owned(),
            ),
            false,
        ),
    ] {
        let mut options = crate::test_support::default_config();
        options.checkpoint.model = Some("test-model".to_owned());
        options.checkpoint.served_model_name = Some(crate::test_support::SERVED_MODEL.to_owned());
        let host = crate::config::leader_host(&options);

        let epochs = Arc::new(crate::epoch::Epochs::default());
        let (mut engines, link) =
            crate::test_support::Engines::link(testkit::process::Refusals::default());
        let processes = crate::supervision::processes::Processes::new(
            Arc::clone(&epochs),
            "deployment".to_owned(),
            link,
            crate::test_support::recorder(),
        );
        let updater = Arc::new(crate::updates::Updater::new(Arc::clone(&epochs), processes));
        let serving = Epoch::of(options.clone()).expect("serving config resolves");
        updater.adopt_records(
            vec![(
                1,
                EpochStatus {
                    epoch: 1,
                    engine_config: serving.engine.clone(),
                    previous: None,
                    status: hlse_core::updater::EpochRecordState::Serving,
                    generation: Some(1),
                },
            )],
            Vec::new(),
        );
        let recorded = epochs.recorded(1).expect("serving epoch adopted");

        let (daemon_end, _engine_end) = std::os::unix::net::UnixStream::pair().unwrap();
        let reader = service::Connection::new(daemon_end).unwrap();
        let writer = reader.writer().unwrap();
        let predecessor = EngineClient::new(
            reader,
            writer,
            1,
            crate::engine::client::EngineInfo::try_from(wire_info()).expect("info"),
            crate::engine::client::EngineState::Serving,
            Box::new(|_| {}),
            crate::test_support::unsupervised(PREDECESSOR),
        )
        .expect("predecessor client")
        .on_host(&host);

        let leader = Leader::new_optional(
            vec![Some(Arc::new(predecessor))],
            &options,
            crate::config::ModelKind::Chat,
            Arc::new(Observer::new(observe_span(&options))),
            crate::test_support::recorder(),
            Arc::clone(&updater),
            Arc::clone(&epochs),
        )
        .expect("leader");

        // `EpochTarget.control` points to an unlistening process socket so `relaunch_previous`
        // fails fast, while `replica`'s own control points to a live fake supervision server so
        // we can observe whether `replica.relaunch_lost()` invoked recovery.
        let follow_dir = tempfile::tempdir().unwrap();
        let follow_control = Arc::new(
            EngineControl::new(
                &follow_dir.path().join("requests.sock"),
                service::Endpoint::unix(follow_dir.path().join("unlistening.sock")).to_string(),
                host.clone(),
                "deployment".to_owned(),
            )
            .unwrap(),
        );
        let recovery_dir = tempfile::tempdir().unwrap();
        let recovery_supervision = crate::test_support::Supervision::serve(|_| Ok(()));
        let recovery_control = Arc::new(
            EngineControl::new(
                &recovery_dir.path().join("requests.sock"),
                recovery_supervision.endpoint.to_string(),
                host.clone(),
                "deployment".to_owned(),
            )
            .unwrap(),
        );
        let replica = Arc::clone(&leader.replicas()[0]);
        replica.set_control(recovery_control);
        replica.set_served(proto::config::EngineArgs::new(serving.engine.clone()));

        let mut target = serving.clone();
        target.engine.package = Some(std::sync::Arc::new(proto::config::Package {
            directory: "/deployment".to_owned(),
            digest: "next".to_owned(),
            kernels: proto::config::Kernels::new(),
        }));
        let mut launch = proto::config::EngineArgs::new(target.engine.clone());
        launch.epoch = 2;
        launch.host = host.clone();
        launch.engine = SUCCESSOR;
        launch.predecessor = Some(proto::request::wire::Predecessor {
            epoch: 1,
            ..Default::default()
        });
        let mut record = epochs.get(1).expect("serving record");
        record.epoch = 2;
        record.generation = None;
        let nodes = vec![update::node(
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
        let launches = vec![(launch.clone(), Vec::new())];
        let target_layouts = vec![target.engine.layout()];
        let plan = update::epoch_plan(
            &record,
            &launches,
            &target_layouts,
            &[],
            (false, false, core::WHOLE, false),
        );
        let update = update::epoch(
            (1, recorded, "engine".to_owned()),
            target,
            nodes,
            Duration::from_secs(3600),
            plan,
            record,
            launches,
        );
        // Pre-record `PREDECESSOR` under a mismatched host via the normal process start event so
        // `Processes::command` rejects `Drain` delivery to `PREDECESSOR` on `host`
        // (`command.undelivered`), triggering the exact core path in `answers.rs` that writes
        // `PREDECESSOR` into `u.unserved` and stops it into `previous_exited` before rollback.
        engines.start_controlled_at("stale-host", PREDECESSOR, BUILD, Some(1));
        updater.advance();
        updater.apply(update).expect("update applies");

        let (promote, promoted) = std::sync::mpsc::channel();
        let requests = follow_dir.path().join("requests.sock");
        std::thread::spawn(move || target_engine(requests, SUCCESSOR, promoted));

        let epoch_target = EpochTarget {
            control: follow_control,
            targets: vec![(launch, vec![(host.clone(), SUCCESSOR)])],
            moved: vec![0],
            config: Box::new(options.clone()),
            epoch: 2,
            keep: false,
            fraction_boosts: crate::leader::replica::FractionBoosts::new(),
        };
        let (registry, first, follower, update_options) = (
            Arc::clone(&leader.replicas),
            Arc::clone(&replica),
            Arc::clone(&updater),
            options.service.update.clone(),
        );
        let mut following = tokio::spawn(async move {
            Box::pin(registry.follow_epoch(&first, &follower, 1, &update_options, epoch_target))
                .await;
        });

        // Drive until `SUCCESSOR` is serving (routed onto replica 0), `Drain` command delivery to
        // `PREDECESSOR` has failed into `snap.unserved`, and the resulting `Stop(PREDECESSOR)` has
        // settled (proving `PREDECESSOR` exited into `previous_exited`).
        let deadline = Instant::now() + Duration::from_secs(30);
        let mut promote = Some(promote);
        loop {
            tokio::task::block_in_place(|| engines.run(&updater, BUILD));
            if let Some(promote) = promote.take_if(|_| {
                updater
                    .phase_of(1)
                    .is_some_and(|phase| phase != Stage::Preparing)
            }) {
                let _ = promote.send(());
            }
            let unserved_populated = updater.snapshot_of(1).is_some_and(|snap| {
                snap.unserved
                    .iter()
                    .any(|(launch, _)| *launch == PREDECESSOR)
            });
            let target_routed = replica
                .client()
                .is_some_and(|client| client.engine() == Some(SUCCESSOR));
            if unserved_populated
                && target_routed
                && !updater.awaits_replies()
                && engines.stops().contains(&Some(PREDECESSOR))
            {
                break;
            }
            assert!(
                Instant::now() < deadline,
                "update did not populate unserved + route target (phase={:?}, stops={:?})",
                updater.phase_of(1),
                engines.stops()
            );
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        let pre_rollback_snap = updater.snapshot_of(1).expect("active update snapshot");
        assert!(
            pre_rollback_snap
                .unserved
                .iter()
                .any(|(launch, _)| *launch == PREDECESSOR),
            "failed Drain delivery must populate unserved before rollback: {:?}",
            pre_rollback_snap.unserved
        );

        // Now the stopped previous engine exits on `host`, placing index 0 into
        // `t.previous_exited` while `u.unserved` still carries the earlier failed-`Drain` entry.
        engines.exit(&host, PREDECESSOR, "signal: 9");
        tokio::task::block_in_place(|| engines.run(&updater, BUILD));

        // Roll back the active update and drive `follow_epoch` to completion.
        updater.rollback(failure).expect("rollback update");
        loop {
            tokio::task::block_in_place(|| engines.run(&updater, BUILD));
            if let Ok(done) = tokio::time::timeout(Duration::from_millis(20), &mut following).await
            {
                done.expect("follow_epoch completed");
                break;
            }
            assert!(
                Instant::now() < deadline,
                "follow_epoch did not finish rollback (phase={:?})",
                updater.phase_of(1)
            );
        }
        assert_eq!(updater.phase_of(1), Some(Stage::RolledBack));

        if expect_kept {
            let final_snap = updater.snapshot_of(1).expect("ended snapshot");
            assert!(
                final_snap
                    .on_target
                    .iter()
                    .any(|(launch, _)| *launch == PREDECESSOR),
                "core must keep PREDECESSOR on target after failed Decision rollback relaunch: pre={pre_rollback_snap:#?}\nfinal={final_snap:#?}"
            );
            let routed = replica
                .client()
                .expect("kept target must remain routed when relaunch fails after Drain failure");
            assert_eq!(routed.engine(), Some(SUCCESSOR));
            assert!(
                recovery_supervision.spawns().is_empty(),
                "kept replica must not invoke relaunch_lost recovery"
            );
        } else {
            assert!(
                replica.client().is_none(),
                "unkept replica must not stay routed to an incorrect target"
            );
            while recovery_supervision.spawns().is_empty() {
                assert!(
                    Instant::now() < deadline,
                    "unkept replica must invoke relaunch_lost recovery after failed relaunch"
                );
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        }
        leader.begin_stopping();
        drop(leader);
    }
}

/// Regression test for the `recover_closed_replicas` vs `Replica::recover_after_loss` race:
/// when an incoming `hlse serve` arrives while a replica is actively recovering under
/// `replica.replacing` (with `replica.client().is_none()`), `recover_closed_replicas` must wait
/// for `replica.replacing` BEFORE classifying epochs as dead, calling `self.updates.retain`
/// (which would stop the freshly launched replacement engine and strip its epoch's KV cache), or
/// running placement. Once loss recovery completes and restores the client, `apply` observes the
/// serving replica and converges unchanged with zero `Stop`s or `Recovery` updates.
#[tokio::test(flavor = "multi_thread")]
async fn recover_closed_replicas_waits_for_active_loss_recovery_without_stopping_or_retaining() {
    use crate::engine::hold::GateTarget;

    let dir = tempfile::tempdir().unwrap();
    let stops = Arc::new(std::sync::Mutex::new(Vec::new()));
    let stops_rec = Arc::clone(&stops);
    let supervision = crate::test_support::Supervision::serve(move |generation| {
        service::lock(&stops_rec).push(generation);
        Ok(())
    });
    let (leader, _initial_engine) = serving_scripted(&supervision, dir.path(), None);
    let leader = Arc::new(leader);
    let replica = Arc::clone(&leader.replicas()[0]);
    let target = replica.config();

    // Simulate active `recover_after_loss`: replica holds `replacing`, has `client() == None`
    // (`GateTarget::Holding`), and is starting a replacement engine for serving epoch 1.
    let replacing = replica.lock_replacing().await;
    replica.hold.set_target(GateTarget::Waiting);
    assert!(replica.client().is_none());

    let apply_task = tokio::spawn({
        let leader = Arc::clone(&leader);
        async move { apply(&leader, target).await }
    });

    // While loss recovery holds `replica.replacing`, `recover_closed_replicas` must wait without
    // issuing any `Stop`, `Retain`, or `Recovery` update.
    tokio::time::sleep(Duration::from_millis(80)).await;
    assert!(
        !apply_task.is_finished(),
        "apply must wait for active replica loss recovery before classifying closed replicas"
    );
    assert!(
        service::lock(&stops).is_empty(),
        "recover_closed_replicas must never stop an engine while loss recovery holds replacing: {:?}",
        *service::lock(&stops)
    );
    assert!(
        leader.updater().in_flight().is_none(),
        "recover_closed_replicas must not start a Recovery update while loss recovery is active"
    );
    assert!(
        leader.updater().is_quiescent(),
        "recover_closed_replicas must not run retain while loss recovery is active"
    );

    // Loss recovery finishes: install the recovered engine for epoch 1 and release `replacing`.
    let (recovered_client, _recovered_engine) =
        crate::test_support::scripted_client(1, |_| Vec::new());
    replica
        .hold
        .set_target(GateTarget::Engine(Arc::new(recovered_client)));
    drop(replacing);

    let applied = tokio::time::timeout(Duration::from_secs(5), apply_task)
        .await
        .expect("apply completes promptly once loss recovery releases replacing")
        .expect("apply task did not panic")
        .expect("apply converges cleanly on recovered replica");
    assert_eq!(applied, ApplyKind::Unchanged);
    assert!(
        service::lock(&stops).is_empty(),
        "no engine should have been stopped after loss recovery restored the replica"
    );
    assert!(leader.updater().in_flight().is_none());
    leader.begin_stopping();
}

/// Builds a single serving or expert worker group with the given `(host, cuda_ordinal)` ranks.
fn test_worker_group(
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
            .map(|(host, ordinal)| proto::config::WorkerRank {
                host: (*host).to_owned(),
                device: proto::config::RankDevice::cuda(*ordinal),
            })
            .collect(),
        mem_fraction_static: None,
        queue_depth: proto::config::DEFAULT_QUEUE_DEPTH,
        blocks: proto::config::WorkerGroupConfig::single_block("model", ranks.len()),
    }
}

/// Builds one engine configuration (and launch args) on `engine_host` with `data_parallel`
/// schedulers starting at `replica` ordinal and the specified worker groups.
fn test_engine_launch(
    replica: u32,
    engine_host: &str,
    data_parallel: usize,
    worker_groups: Vec<proto::config::WorkerGroupConfig>,
) -> (usize, proto::config::EngineArgs) {
    let mut config = crate::config::engine_config(&crate::test_support::default_config()).unwrap();
    config.parallel.engine_host = engine_host.to_owned();
    config.parallel.data_parallel_size = std::num::NonZeroUsize::new(data_parallel).unwrap();
    config.parallel.worker_groups = worker_groups;
    let mut args = proto::config::EngineArgs::new(config);
    args.replica = replica;
    (usize::try_from(replica).unwrap(), args)
}

/// Verifies the exact end-to-end invariant between `BufferPool::owners_of` and
/// `PrecopySource::target`: every owner in every predecessor serving group that overlaps at least
/// one starting target engine on the same Storage Server is assigned to exactly one target
/// scheduler (zero dropped, zero duplicated).
fn assert_exact_precopy_coverage(
    serving: &[EngineConfig],
    starting: &[(usize, proto::config::EngineArgs)],
    assigned: &[Vec<u32>],
) {
    assert_eq!(starting.len(), assigned.len());
    for (session_idx, pred) in serving.iter().enumerate() {
        let pred_host = pred.parallel.engine_host.as_str();
        for (group_idx, group) in pred
            .parallel
            .worker_groups
            .iter()
            .filter(|g| g.role.serves_requests())
            .enumerate()
        {
            let pred_devs: BTreeSet<(&str, proto::config::RankDevice)> = group
                .ranks
                .iter()
                .map(|r| (r.host.as_str(), r.device))
                .collect();

            // Simulate `BufferPool::owners_of(target_engine)` for each starting engine.
            let visible_targets: Vec<usize> = starting
                .iter()
                .enumerate()
                .filter(|(_, (_, args))| {
                    if args.engine_config.parallel.engine_host != pred_host {
                        return false;
                    }
                    args.engine_config
                        .parallel
                        .worker_groups
                        .iter()
                        .filter(|g| g.role.serves_requests())
                        .flat_map(|g| g.ranks.iter())
                        .any(|r| pred_devs.contains(&(r.host.as_str(), r.device)))
                })
                .map(|(pos, _)| pos)
                .collect();

            if visible_targets.is_empty() {
                continue;
            }

            for owner in 0u64..64 {
                let source = proto::request::wire::PrecopySource {
                    session: u32::try_from(session_idx + 1).unwrap(),
                    owner: u64::try_from(group_idx).unwrap() * 1000 + owner,
                };
                let mut claimers = Vec::new();
                for &pos in &visible_targets {
                    let (_, args) = &starting[pos];
                    let dp = u32::try_from(args.engine_config.parallel.data_parallel_size.get())
                        .unwrap();
                    let targets = &assigned[pos];
                    for local in 0..dp {
                        let ordinal = args.scheduler_ordinal(local).unwrap();
                        if source.target(targets) == Some(ordinal) {
                            claimers.push(ordinal);
                        }
                    }
                }
                assert_eq!(
                    claimers.len(),
                    1,
                    "session={} group={} owner={} expected exactly 1 claimer, got {:?} (visible_targets={:?}, assigned={:?})",
                    source.session,
                    group_idx,
                    source.owner,
                    claimers,
                    visible_targets,
                    assigned,
                );
            }
        }
    }
}

/// Precopy target assignment matches `BufferPool::owners_of`'s per-group device-overlap scoping
/// across single-host and multi-host parallel topology transitions, avoiding double-sharding when
/// a predecessor partitions a host's GPUs into disjoint serving groups (e.g. `DEP4 -> DP4`,
/// `DP2TP2 -> DP4`, `DP2TP4 -> DP4TP2`, `DP4TP2 -> DP8`).
#[test]
fn precopy_targets_partition_by_device_overlap_components() {
    use proto::config::WorkerGroupRole::{Experts, Model};

    let h0 = "host-0";
    let h1 = "host-1";

    let tp4 = vec![
        test_engine_launch(
            0,
            h0,
            1,
            vec![test_worker_group(
                "model-0",
                Model,
                &[(h0, 0), (h0, 1), (h0, 2), (h0, 3)],
            )],
        )
        .1
        .engine_config,
    ];
    let dep4_launch = test_engine_launch(
        0,
        h0,
        4,
        vec![
            test_worker_group("model-0", Model, &[(h0, 0)]),
            test_worker_group("model-1", Model, &[(h0, 1)]),
            test_worker_group("model-2", Model, &[(h0, 2)]),
            test_worker_group("model-3", Model, &[(h0, 3)]),
            // Dedicated expert group spanning all 4 GPUs does not serve requests and is not
            // registered as a BufferPool group; it must not merge the four serving components.
            test_worker_group("experts", Experts, &[(h0, 0), (h0, 1), (h0, 2), (h0, 3)]),
        ],
    );
    let dep4 = vec![dep4_launch.1.engine_config.clone()];
    let dp4_launches: Vec<_> = (0..4u32)
        .map(|i| {
            test_engine_launch(
                i,
                h0,
                1,
                vec![test_worker_group("model-0", Model, &[(h0, i)])],
            )
        })
        .collect();
    let dp4: Vec<_> = dp4_launches
        .iter()
        .map(|(_, args)| args.engine_config.clone())
        .collect();
    let dp2tp2 = vec![
        test_engine_launch(
            0,
            h0,
            1,
            vec![test_worker_group("model-0", Model, &[(h0, 0), (h0, 1)])],
        )
        .1
        .engine_config,
        test_engine_launch(
            1,
            h0,
            1,
            vec![test_worker_group("model-0", Model, &[(h0, 2), (h0, 3)])],
        )
        .1
        .engine_config,
    ];

    // 1. TP4 -> DP4: all four targets share the single TP4 group -> [0, 1, 2, 3].
    let got = precopy_targets_for(&tp4, &dp4_launches).unwrap();
    assert_eq!(got, vec![vec![0, 1, 2, 3]; 4]);
    assert_exact_precopy_coverage(&tp4, &dp4_launches, &got);

    // 2. DEP4 -> DP4: four disjoint predecessor serving groups -> [0], [1], [2], [3].
    let got = precopy_targets_for(&dep4, &dp4_launches).unwrap();
    assert_eq!(got, vec![vec![0], vec![1], vec![2], vec![3]]);
    assert_exact_precopy_coverage(&dep4, &dp4_launches, &got);

    // 3. DP2TP2 -> DP4: two predecessor groups -> [0, 1], [0, 1], [2, 3], [2, 3].
    let got = precopy_targets_for(&dp2tp2, &dp4_launches).unwrap();
    assert_eq!(got, vec![vec![0, 1], vec![0, 1], vec![2, 3], vec![2, 3]]);
    assert_exact_precopy_coverage(&dp2tp2, &dp4_launches, &got);

    // 4. DP4 -> DEP4: single target engine with 4 schedulers overlaps all 4 DP4 replicas.
    let dep4_starting = vec![dep4_launch];
    let got = precopy_targets_for(&dp4, &dep4_starting).unwrap();
    assert_eq!(got, vec![vec![0, 1, 2, 3]]);
    assert_exact_precopy_coverage(&dp4, &dep4_starting, &got);

    // 5. DP4 -> TP4: single target engine with 1 scheduler.
    let tp4_starting = vec![test_engine_launch(
        0,
        h0,
        1,
        vec![test_worker_group(
            "model-0",
            Model,
            &[(h0, 0), (h0, 1), (h0, 2), (h0, 3)],
        )],
    )];
    let got = precopy_targets_for(&dp4, &tp4_starting).unwrap();
    assert_eq!(got, vec![vec![0]]);
    assert_exact_precopy_coverage(&dp4, &tp4_starting, &got);

    // 6. DP4 -> DP4: four independent 1-to-1 components.
    let got = precopy_targets_for(&dp4, &dp4_launches).unwrap();
    assert_eq!(got, vec![vec![0], vec![1], vec![2], vec![3]]);
    assert_exact_precopy_coverage(&dp4, &dp4_launches, &got);

    // 7. Single-host 8-GPU DP2TP4 -> DP4TP2: two components [0, 1] and [2, 3].
    let dp2tp4_8gpu = vec![
        test_engine_launch(
            0,
            h0,
            1,
            vec![test_worker_group(
                "model-0",
                Model,
                &[(h0, 0), (h0, 1), (h0, 2), (h0, 3)],
            )],
        )
        .1
        .engine_config,
        test_engine_launch(
            1,
            h0,
            1,
            vec![test_worker_group(
                "model-0",
                Model,
                &[(h0, 4), (h0, 5), (h0, 6), (h0, 7)],
            )],
        )
        .1
        .engine_config,
    ];
    let dp4tp2_8gpu_launches: Vec<_> = (0..4u32)
        .map(|i| {
            test_engine_launch(
                i,
                h0,
                1,
                vec![test_worker_group(
                    "model-0",
                    Model,
                    &[(h0, i * 2), (h0, i * 2 + 1)],
                )],
            )
        })
        .collect();
    let dp4tp2_8gpu: Vec<_> = dp4tp2_8gpu_launches
        .iter()
        .map(|(_, args)| args.engine_config.clone())
        .collect();
    let got = precopy_targets_for(&dp2tp4_8gpu, &dp4tp2_8gpu_launches).unwrap();
    assert_eq!(got, vec![vec![0, 1], vec![0, 1], vec![2, 3], vec![2, 3]]);
    assert_exact_precopy_coverage(&dp2tp4_8gpu, &dp4tp2_8gpu_launches, &got);

    // 8. Single-host 8-GPU DP4TP2 -> DP8: four components [0, 1], [2, 3], [4, 5], [6, 7].
    let dp8_launches: Vec<_> = (0..8u32)
        .map(|i| {
            test_engine_launch(
                i,
                h0,
                1,
                vec![test_worker_group("model-0", Model, &[(h0, i)])],
            )
        })
        .collect();
    let got = precopy_targets_for(&dp4tp2_8gpu, &dp8_launches).unwrap();
    assert_eq!(
        got,
        vec![
            vec![0, 1],
            vec![0, 1],
            vec![2, 3],
            vec![2, 3],
            vec![4, 5],
            vec![4, 5],
            vec![6, 7],
            vec![6, 7],
        ]
    );
    assert_exact_precopy_coverage(&dp4tp2_8gpu, &dp8_launches, &got);

    // 9. Multi-host isolation: 2-host TP8 (engine_host = host-0) -> DP2TP4 (host-0 and host-1)
    // keeps each Storage Server scoped to its own targets, and a target on a host with no
    // overlapping predecessor falls back to its own ordinals.
    let tp8_2host = vec![
        test_engine_launch(
            0,
            h0,
            1,
            vec![test_worker_group(
                "model-0",
                Model,
                &[
                    (h0, 0),
                    (h0, 1),
                    (h0, 2),
                    (h0, 3),
                    (h1, 0),
                    (h1, 1),
                    (h1, 2),
                    (h1, 3),
                ],
            )],
        )
        .1
        .engine_config,
    ];
    let dp2tp4_2host_launches = vec![
        test_engine_launch(
            0,
            h0,
            1,
            vec![test_worker_group(
                "model-0",
                Model,
                &[(h0, 0), (h0, 1), (h0, 2), (h0, 3)],
            )],
        ),
        test_engine_launch(
            1,
            h1,
            1,
            vec![test_worker_group(
                "model-0",
                Model,
                &[(h1, 0), (h1, 1), (h1, 2), (h1, 3)],
            )],
        ),
    ];
    let got = precopy_targets_for(&tp8_2host, &dp2tp4_2host_launches).unwrap();
    assert_eq!(got, vec![vec![0], vec![1]]);
    assert_exact_precopy_coverage(&tp8_2host, &dp2tp4_2host_launches, &got);

    // 10. Multi-host independent intra-host expert unions (`DEP4 + DEP4`): replica 0 on `host-0`
    // owns global scheduler ordinals `[0, 1, 2, 3]` and replica 1 on `host-1` owns `[4, 5, 6, 7]`
    // with zero ordinal collision across replicas.
    let dep4_2host_launches = vec![
        test_engine_launch(
            0,
            h0,
            4,
            vec![
                test_worker_group("model-0", Model, &[(h0, 0)]),
                test_worker_group("model-1", Model, &[(h0, 1)]),
                test_worker_group("model-2", Model, &[(h0, 2)]),
                test_worker_group("model-3", Model, &[(h0, 3)]),
            ],
        ),
        test_engine_launch(
            1,
            h1,
            4,
            vec![
                test_worker_group("model-4", Model, &[(h1, 0)]),
                test_worker_group("model-5", Model, &[(h1, 1)]),
                test_worker_group("model-6", Model, &[(h1, 2)]),
                test_worker_group("model-7", Model, &[(h1, 3)]),
            ],
        ),
    ];
    let dep4_2host: Vec<_> = dep4_2host_launches
        .iter()
        .map(|(_, args)| args.engine_config.clone())
        .collect();
    let dp2tp4_2host: Vec<_> = dp2tp4_2host_launches
        .iter()
        .map(|(_, args)| args.engine_config.clone())
        .collect();

    let got = precopy_targets_for(&dep4_2host, &dep4_2host_launches).unwrap();
    assert_eq!(got, vec![vec![0, 1, 2, 3], vec![4, 5, 6, 7]]);
    assert_exact_precopy_coverage(&dep4_2host, &dep4_2host_launches, &got);

    let got = precopy_targets_for(&dp2tp4_2host, &dep4_2host_launches).unwrap();
    assert_eq!(got, vec![vec![0, 1, 2, 3], vec![4, 5, 6, 7]]);
    assert_exact_precopy_coverage(&dp2tp4_2host, &dep4_2host_launches, &got);

    // 11. Heterogeneous `DEP4 (host-0, 4 scheds, base=0) + TP4 (host-1, 1 sched, base=4)`:
    // prefix-sum `scheduler_base` guarantees `[0, 1, 2, 3]` and `[4]` with zero collision.
    let mut dep4_het = test_engine_launch(
        0,
        h0,
        4,
        vec![
            test_worker_group("model-0", Model, &[(h0, 0)]),
            test_worker_group("model-1", Model, &[(h0, 1)]),
            test_worker_group("model-2", Model, &[(h0, 2)]),
            test_worker_group("model-3", Model, &[(h0, 3)]),
        ],
    );
    dep4_het.1.scheduler_base = 0;
    let mut tp4_het = test_engine_launch(
        1,
        h1,
        1,
        vec![test_worker_group(
            "model-0",
            Model,
            &[(h1, 0), (h1, 1), (h1, 2), (h1, 3)],
        )],
    );
    tp4_het.1.scheduler_base = 4;
    let het_launches = vec![dep4_het, tp4_het];
    let got = precopy_targets_for(&dp2tp4_2host, &het_launches).unwrap();
    assert_eq!(got, vec![vec![0, 1, 2, 3], vec![4]]);
    assert_exact_precopy_coverage(&dp2tp4_2host, &het_launches, &got);
}

/// Regression test: a generation/program update whose `update_config.share < 1.0` is refused must
/// validate `share` BEFORE pre-applying step options or renaming `served_model_name`, leaving all
/// replicas and the leader's served model name completely untouched.
#[tokio::test(flavor = "multi_thread")]
async fn generation_update_refused_share_does_not_pre_mutate_replicas_or_rename() {
    let directory = tempfile::tempdir().unwrap();
    let leader = serving(directory.path()).await;
    let initial_name = leader.served_model_name().to_string();
    let initial_max_migrations = leader.replicas()[0]
        .config()
        .service
        .migration
        .max_migrations;

    let target = changed(&leader, |config| {
        config.service.migration.max_migrations = initial_max_migrations + 7;
        config.checkpoint.served_model_name = Some("premature-rename".to_owned());
        config.service.update.share = 0.5;
        config.engine.max_logprobs = config.engine.max_logprobs.saturating_add(3);
    });

    let err = apply(&leader, target)
        .await
        .expect_err("generation update with share < 1.0 must be refused");
    assert!(
        matches!(err, UpdateError::Refused(ref reason) if reason.contains("update_config.share")),
        "expected share refusal, got {err:?}"
    );
    assert_eq!(
        leader.served_model_name().as_ref(),
        initial_name.as_str(),
        "served_model_name must not mutate on refused generation update"
    );
    assert_eq!(
        leader.replicas()[0]
            .config()
            .service
            .migration
            .max_migrations,
        initial_max_migrations,
        "step options must not pre-mutate replicas when generation update is refused"
    );
}

/// Regression test: `Replicas::follow_generation` runs once for all serving replicas, aggregates
/// every replica into the deployment's single trial without racing `begin_trial`, and reverts
/// pre-applied step mutations across every replica when the generation update rolls back.
#[tokio::test(flavor = "multi_thread")]
async fn follow_generation_aggregates_all_replicas_and_reverts_pre_mutations_on_rollback() {
    let (c0, _e0) = crate::test_support::scripted_client(1, |_| Vec::new());
    let (c1, _e1) = crate::test_support::scripted_client(1, |_| Vec::new());
    let launch0 = c0.engine().expect("replica 0 launch");
    let launch1 = c1.engine().expect("replica 1 launch");
    let mut config = crate::test_support::default_config();
    config.checkpoint.model = Some(crate::test_support::SERVED_MODEL.to_owned());
    config.placement.data_parallel_size = std::num::NonZeroUsize::new(2).unwrap();
    let leader = crate::test_support::leader_serving(
        config,
        crate::config::ModelKind::Chat,
        vec![Arc::new(c0), Arc::new(c1)],
    );

    let previous = leader.serving_config();
    let initial_max_migrations = previous.service.migration.max_migrations;
    let serving = crate::config::engine_config(&previous).unwrap();
    let replica_engines = crate::leader::prepare::replica_configs(&serving).unwrap();
    for (replica, engine) in leader.replicas().iter().zip(replica_engines) {
        replica.set_served(proto::config::EngineArgs::new(engine));
    }

    // Simulate pre-applied step mutation (`max_migrations` bumped) on both replicas before rollback.
    let mut pre_mutated = previous.clone();
    pre_mutated.service.migration.max_migrations = initial_max_migrations + 5;
    for replica in leader.replicas() {
        replica.set_config(pre_mutated.clone());
    }

    let recorded = leader.epochs().record_for_test(
        1,
        EpochStatus {
            epoch: 1,
            engine_config: serving.clone(),
            previous: None,
            status: hlse_core::updater::EpochRecordState::Serving,
            generation: Some(1),
        },
    );
    let mut target = Epoch::of(pre_mutated.clone()).unwrap();
    std::sync::Arc::make_mut(&mut target.engine.builtins).digest = "next-multi-replica".to_owned();
    let nodes = vec![
        update::node(
            "host-0".to_owned(),
            0,
            launch0,
            launch0,
            vec![proto::process::Scope {
                group: "model".to_owned(),
                rank: 0,
            }],
            target.engine.layout(),
            1,
        ),
        update::node(
            "host-1".to_owned(),
            0,
            launch1,
            launch1,
            vec![proto::process::Scope {
                group: "model".to_owned(),
                rank: 0,
            }],
            target.engine.layout(),
            1,
        ),
    ];
    let number = 7;
    let update = update::generation(
        number,
        target.clone(),
        recorded,
        crate::engine::control::ENGINE_GROUP.to_owned(),
        nodes,
        Duration::from_secs(3600),
    );
    let updater = Arc::clone(leader.updater());
    updater.apply(update).expect("apply generation update");

    let replicas = Arc::clone(&leader.replicas);
    let wal = Arc::clone(&leader.wal);
    let follower = Arc::clone(&updater);
    let update_opts = pre_mutated.service.update.clone();
    let pre_rollback = Some(Box::new(follow::GenerationPreRollback {
        previous: previous.clone(),
        stated: ExplicitKeys::from_paths(Vec::new()),
        checkpoints: Checkpoints::default(),
        previous_revision: 1,
    }));
    let following = tokio::spawn(async move {
        replicas
            .follow_generation(
                &wal,
                &follower,
                number,
                &update_opts,
                Box::new(target),
                2,
                Built::default(),
                pre_rollback,
            )
            .await;
    });

    // Abandon the update and confirm `follow_generation` reverts pre-mutations on ALL replicas.
    updater.rollback(proto::admin::Failure::new(
        proto::admin::FailureKind::Decision,
        "operator abandoned generation update".to_owned(),
    ));
    assert_eq!(updater.phase_of(number), Some(Stage::Abandoned));
    tokio::time::timeout(Duration::from_secs(10), following)
        .await
        .expect("follow_generation finishes after rollback")
        .expect("follow_generation task succeeded");

    for (idx, replica) in leader.replicas().iter().enumerate() {
        assert_eq!(
            replica.config().service.migration.max_migrations,
            initial_max_migrations,
            "replica {idx} must revert pre-applied max_migrations on rollback"
        );
    }
    leader.shutdown().await.unwrap();
}

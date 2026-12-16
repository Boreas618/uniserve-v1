//! Behavioral tests for [`Leader`], request routing, and replica configuration.

use std::sync::Arc;

use proto::request::{Event, FinishReason, GenerationRequest, Request, SamplingParams};

use super::prepare::{epoch_hosts, epoch_launches, replica_configs};
use super::replica::keeps_standby;
use crate::engine::client::EngineState;
use crate::test_support::{leader_over, scripted_client};

fn text_request() -> Request {
    GenerationRequest {
        trace: 0,
        request_id: Default::default(),
        prompt_token_ids: vec![1, 2, 3, 4],
        multimodal_inputs: Default::default(),
        sampling: SamplingParams::default(),
        max_und_tokens: 64,
        priority: 0,
        cache: Default::default(),
        generated_token_ids: Vec::new(),
        adapter: 0,
        transfer: false,
        lend: None,
        extras: Default::default(),
    }
    .into()
}

fn eos_script(_: crate::test_support::Arrival<'_>) -> Vec<Event> {
    vec![Event::Finished {
        reason: FinishReason::Eos,
        stop_reason: None,
        prompt_tokens: 4,
        completion_tokens: 1,
    }]
}

#[tokio::test]
async fn a_lost_engine_fails_later_requests() {
    let (client, _engine) = scripted_client(1, eos_script);
    let client = Arc::new(client);
    let engine = leader_over("lost-engine-model".into(), vec![Arc::clone(&client)]);

    let mut states = client.states();
    let stopping = Arc::clone(&client);
    tokio::task::spawn_blocking(move || stopping.shutdown())
        .await
        .unwrap();
    while *states.borrow_and_update() != EngineState::Stopped {
        states.changed().await.expect("the client states its end");
    }

    let error = engine.submit(text_request()).await.err();
    assert!(matches!(
        error,
        Some(crate::engine::client::SubmitError::Unavailable(_))
    ));
}

/// Reads `stream` to its end: whether it finished at the end of its sequence.
async fn finishes(stream: &mut crate::leader::wal::RequestEvents) -> bool {
    let mut finished = false;
    while let Some(event) = stream.recv().await {
        if let Event::Finished { reason, .. } = event {
            assert_eq!(reason, FinishReason::Eos);
            finished = true;
        }
    }
    finished
}

#[tokio::test]
async fn a_request_with_no_route_goes_where_the_deployments_schedule_routes_it() {
    // The schedule the scripted engines stand for routes every request to the last scheduler it
    // is lent: of two replicas, the second.
    let (c0, _e0) = scripted_client(1, eos_script);
    let (c1, _e1) = scripted_client(1, eos_script);
    let clients = vec![Arc::new(c0), Arc::new(c1)];
    let engine = leader_over("sim-model".into(), clients.clone());

    let (mut stream, (replica, _)) = engine.submit(text_request()).await.expect("submit");
    assert_eq!(replica, 1);
    assert!(finishes(&mut stream).await);

    // Once the second replica is lost, the schedule is lent the first alone, and routes there.
    let lost = Arc::clone(&clients[1]);
    let mut states = lost.states();
    tokio::task::spawn_blocking(move || lost.shutdown())
        .await
        .unwrap();
    while *states.borrow_and_update() != EngineState::Stopped {
        states.changed().await.expect("the client states its end");
    }
    let (mut stream, (replica, _)) = engine.submit(text_request()).await.unwrap();
    assert_eq!(replica, 0);
    assert!(finishes(&mut stream).await);
    engine.shutdown().await.expect("shutdown replica");
}

#[tokio::test]
async fn a_route_naming_a_scheduler_that_serves_no_more_is_routed_again() {
    let (c0, _e0) = scripted_client(1, eos_script);
    let (c1, _e1) = scripted_client(1, eos_script);
    let engine = leader_over("sim-model".into(), vec![Arc::new(c0), Arc::new(c1)]);

    // The route names replica 7, which does not serve: the schedule routes the request again.
    let (mut stream, (replica, _)) = engine
        .submit_routed(text_request(), Some((7, 0)), None)
        .await
        .expect("submit");
    assert_eq!(replica, 1);
    assert!(finishes(&mut stream).await);
    engine.shutdown().await.expect("shutdown replicas");
}

/// A scripted engine's events for a token request: its scheduling, then every token it has yet
/// to generate up to its limit, and a finish that charges the request's whole usage.
fn generate_rest(arrival: crate::test_support::Arrival<'_>) -> Vec<Event> {
    let crate::test_support::Arrival::Submitted(Request::Generation(request)) = arrival else {
        return Vec::new();
    };
    let generated = request.generated_token_ids.len();
    let mut events = vec![Event::Scheduled {
        queued_at: 1.0,
        scheduled_at: 2.0,
        cached_tokens: 0,
    }];
    events.extend(
        (generated..request.max_und_tokens).map(|position| Event::TextToken {
            id: u32::from(b'a') + position as u32 % 26,
            logprob: None,
        }),
    );
    events.push(Event::Finished {
        reason: FinishReason::MaxTokens,
        stop_reason: None,
        prompt_tokens: 4,
        completion_tokens: request.max_und_tokens,
    });
    events
}

/// Stops `client`'s engine as a lost engine ends: its requests in flight end as migratable
/// (`MigrationCause::Loss`), and it serves no more.
async fn lose(client: &Arc<crate::engine::client::EngineClient>) {
    let mut states = client.states();
    let stopping = Arc::clone(client);
    tokio::task::spawn_blocking(move || stopping.shutdown())
        .await
        .unwrap();
    while *states.borrow_and_update() != EngineState::Stopped {
        states.changed().await.expect("the client states its end");
    }
}

/// The token ids of `stream`'s events up to its terminal one, which it returns.
async fn read_to_end(stream: &mut crate::leader::wal::RequestEvents) -> (Vec<u32>, Event) {
    let mut tokens = Vec::new();
    loop {
        match stream.recv().await {
            Some(Event::TextToken { id, .. }) => tokens.push(id),
            Some(event) if event.is_terminal() => return (tokens, event),
            Some(_) => {}
            None => panic!("the request ended without a terminal event"),
        }
    }
}

/// Of two replicas, the one a request generates on loses its engine, whose replacement does not
/// start: the request continues on the replica that serves, from the tokens it generated, and
/// its consumer reads one stream to the finish. A lost replica's requests do not wait for its
/// relaunch while another replica serves.
#[tokio::test]
async fn a_lost_replicas_request_continues_on_the_replica_that_serves() {
    let (c0, e0) = scripted_client(1, generate_rest);
    // The second replica's engine schedules the request and generates one token, then holds it.
    let (c1, _e1) = scripted_client(1, |_| {
        vec![
            Event::Scheduled {
                queued_at: 1.0,
                scheduled_at: 2.0,
                cached_tokens: 0,
            },
            Event::TextToken {
                id: u32::from(b'a'),
                logprob: None,
            },
        ]
    });
    let clients = vec![Arc::new(c0), Arc::new(c1)];
    let engine = leader_over("sim-model".into(), clients.clone());

    let mut request = text_request();
    let Request::Generation(generation) = &mut request else {
        panic!("the case submits a generation request");
    };
    generation.max_und_tokens = 4;
    let (mut stream, (replica, _)) = engine.submit(request).await.expect("submit");
    assert_eq!(
        replica, 1,
        "the schedule routes the request to the second replica"
    );
    assert!(matches!(stream.recv().await, Some(Event::Scheduled { .. })));
    assert!(matches!(
        stream.recv().await,
        Some(Event::TextToken { id, .. }) if id == u32::from(b'a')
    ));

    lose(&clients[1]).await;
    let (tokens, end) = read_to_end(&mut stream).await;
    assert!(
        matches!(
            end,
            Event::Finished {
                completion_tokens: 4,
                ..
            }
        ),
        "{end:?}"
    );
    assert_eq!(tokens, b"bcd".map(u32::from));

    // The serving replica continued the request from the token the lost one generated.
    let Ok(Request::Generation(continued)) = e0.submitted.try_recv() else {
        panic!("the serving replica took no continuation");
    };
    assert_eq!(continued.generated_token_ids, [u32::from(b'a')]);
    engine.shutdown().await.expect("shutdown replicas");
}

/// A request routed to compute its prompt on one replica and generate on another, whose decode
/// replica is lost before the handoff, continues where the deployment's schedule routes it then:
/// on the replica that serves, with the KV the prefill replica lent.
#[tokio::test]
async fn a_handoff_to_a_lost_replica_continues_where_the_schedule_routes_it() {
    let lend = proto::request::Lend {
        endpoint: Some("10.0.0.2:7000".to_owned()),
        session: 3,
        owner: 9,
        tokens: 4,
        root: None,
    };
    let lent = lend.clone();
    // The prefill replica samples the first token and lends the KV; a continuation it is given
    // generates the rest.
    let (c0, e0) = scripted_client(1, move |arrival| match arrival {
        crate::test_support::Arrival::Submitted(Request::Generation(request))
            if request.lend.is_some() =>
        {
            generate_rest(arrival)
        }
        _ => vec![
            Event::TextToken {
                id: u32::from(b'a'),
                logprob: None,
            },
            Event::Migratable {
                cause: proto::request::MigrationCause::Handoff,
                denoised_steps: 0,
                stored_layout: Vec::new(),
                lend: Some(lent.clone()),
            },
        ],
    });
    let (c1, _e1) = scripted_client(1, generate_rest);
    let clients = vec![Arc::new(c0), Arc::new(c1)];
    let engine = leader_over("sim-model".into(), clients.clone());

    let mut request = text_request();
    let Request::Generation(generation) = &mut request else {
        panic!("the case submits a generation request");
    };
    generation.max_und_tokens = 3;
    let (mut stream, _) = engine
        .submit_routed(request, Some((0, 0)), Some((1, 0)))
        .await
        .expect("submit");
    lose(&clients[1]).await;

    let (tokens, end) = read_to_end(&mut stream).await;
    assert!(matches!(end, Event::Finished { .. }), "{end:?}");
    assert_eq!(tokens, b"abc".map(u32::from));
    let Ok(Request::Generation(prefilled)) = e0.submitted.try_recv() else {
        panic!("the prefill replica took no request");
    };
    assert!(prefilled.transfer);
    let Ok(Request::Generation(continued)) = e0.submitted.try_recv() else {
        panic!("the serving replica took no continuation");
    };
    assert_eq!(continued.lend, Some(lend));
    assert_eq!(continued.generated_token_ids, [u32::from(b'a')]);
    assert!(!continued.transfer);
    engine.shutdown().await.expect("shutdown replicas");
}

fn rank_devices(ranks: std::ops::Range<u32>) -> Vec<String> {
    let kind = crate::config::Config::default().placement.device.device;
    ranks
        .map(|rank| kind.rank_device(rank).to_string())
        .collect()
}

fn deployment(tensor: usize, data: usize, experts: bool) -> proto::config::EngineConfig {
    let mut options = crate::test_support::default_config();
    options.placement.tensor_parallel_size = std::num::NonZeroUsize::new(tensor).unwrap();
    options.placement.data_parallel_size = std::num::NonZeroUsize::new(data).unwrap();
    options.engine.moe.expert_parallel = experts;
    crate::config::engine_config(&options).expect("the configuration resolves")
}

#[test]
fn independent_replicas_keep_their_assigned_tensor_parallel_ranks() {
    let config = deployment(2, 2, false);
    let replicas = replica_configs(&config).unwrap();
    let devices: Vec<Vec<String>> = replicas
        .iter()
        .map(|replica| {
            replica
                .parallel
                .worker_groups
                .iter()
                .flat_map(|group| group.ranks.iter().map(|rank| rank.device.to_string()))
                .collect()
        })
        .collect();
    assert_eq!(devices, vec![rank_devices(0..2), rank_devices(2..4)]);
    assert!(replicas.iter().all(|replica| {
        replica.parallel.data_parallel_size.get() == 1 && replica.scheduler == config.scheduler
    }));
}

#[test]
fn replicas_on_another_host_run_their_engine_there() {
    let mut options = crate::test_support::default_config();
    options.placement.data_parallel_size = std::num::NonZeroUsize::new(4).unwrap();
    options.placement.hosts = vec!["host-1".to_owned()];
    options.placement.device.worker_hosts = vec!["host-2".to_owned()];
    let config = crate::config::engine_config(&options).expect("the configuration resolves");

    let replicas = replica_configs(&config).unwrap();
    let hosts: Vec<&str> = replicas
        .iter()
        .map(|replica| replica.parallel.engine_host.as_str())
        .collect();
    assert_eq!(hosts, ["host-1", "host-1", "host-2", "host-2"]);
    for replica in &replicas {
        let world = crate::engine::control::world_hosts(replica).expect("the replica places");
        assert_eq!(world.len(), 1);
        assert_eq!(world[0].host, replica.parallel.engine_host);
    }
    assert_eq!(epoch_hosts(&config).unwrap(), ["host-1", "host-2"]);
}

#[test]
fn communicating_expert_ranks_stay_in_one_replica() {
    let replicas = replica_configs(&deployment(1, 4, true)).unwrap();
    assert_eq!(replicas.len(), 1);
    assert_eq!(
        replicas[0]
            .parallel
            .worker_groups
            .iter()
            .map(|group| group.ranks.len())
            .sum::<usize>(),
        4
    );
}

#[test]
fn multi_host_expert_unions_split_into_independent_intra_host_replicas() {
    let mut options = crate::test_support::default_config();
    options.placement.tensor_parallel_size = std::num::NonZeroUsize::new(1).unwrap();
    options.placement.data_parallel_size = std::num::NonZeroUsize::new(8).unwrap();
    options.placement.hosts = vec!["host-0".to_owned()];
    options.placement.device.worker_hosts = vec!["host-1".to_owned()];
    options.engine.moe.expert_parallel = true;
    let config = crate::config::engine_config(&options).expect("DEP4+DEP4 resolves");

    let replicas = replica_configs(&config).unwrap();
    assert_eq!(replicas.len(), 2);
    let hosts: Vec<&str> = replicas
        .iter()
        .map(|replica| replica.parallel.engine_host.as_str())
        .collect();
    assert_eq!(hosts, ["host-0", "host-1"]);

    for (expected_host, replica) in ["host-0", "host-1"].into_iter().zip(&replicas) {
        assert!(replica.expert_union());
        assert_eq!(replica.parallel.data_parallel_size.get(), 4);
        assert_eq!(replica.parallel.worker_groups.len(), 4);
        let devices: Vec<String> = replica
            .parallel
            .worker_groups
            .iter()
            .flat_map(|group| group.ranks.iter().map(|rank| rank.device.to_string()))
            .collect();
        assert_eq!(devices, rank_devices(0..4));
        let world =
            crate::engine::control::world_hosts(replica).expect("intra-host replica places");
        assert_eq!(world.len(), 1);
        assert_eq!(world[0].host, expected_host);
    }

    let launches = epoch_launches(&config, 9, 3).unwrap();
    assert_eq!(launches.len(), 2);
    assert_eq!(launches[0].replica, 0);
    assert_eq!(launches[1].replica, 1);
    assert!(
        launches
            .iter()
            .all(|launch| launch.epoch == 9 && launch.revision == 3)
    );
    assert_eq!(epoch_hosts(&config).unwrap(), ["host-0", "host-1"]);
}

#[test]
fn heterogeneous_replicas_produce_independent_configs_and_prefix_sum_scheduler_bases() {
    use proto::config::{CudaGraphConfig, MoeConfig, ReplicaConfig, ReplicaRole};

    let mut options = crate::test_support::default_config();
    options.placement.hosts = vec!["host-0".to_owned(), "host-1".to_owned()];
    options.service.admin.join = 29731;
    // Pool 0: Decode DEP4 (4 schedulers) on host-0; Pool 1: Prefill TP4 (1 scheduler) on host-1.
    // Putting the 4-scheduler replica FIRST proves prefix-sum `scheduler_base` prevents the
    // `replica * dp` collision (`1 * 1 == 1` colliding with replica 0's local scheduler 1).
    let ladder = |values: &[u32]| {
        Some(
            values
                .iter()
                .map(|&v| std::num::NonZeroU32::new(v).unwrap())
                .collect::<Vec<_>>(),
        )
    };
    options.placement.replicas = vec![
        ReplicaConfig {
            role: ReplicaRole::Decode,
            engine_host: Some("host-0".to_owned()),
            tensor_parallel_size: std::num::NonZeroUsize::new(1),
            data_parallel_size: std::num::NonZeroUsize::new(4),
            moe: Some(MoeConfig {
                expert_parallel: true,
                ..Default::default()
            }),
            cuda_graph: Some(CudaGraphConfig {
                decode_batch_sizes: ladder(&[1, 2, 4, 8, 16, 32, 64]),
                prefill_token_sizes: ladder(&[128]),
            }),
            ..Default::default()
        },
        ReplicaConfig {
            role: ReplicaRole::Prefill,
            engine_host: Some("host-1".to_owned()),
            tensor_parallel_size: std::num::NonZeroUsize::new(4),
            data_parallel_size: std::num::NonZeroUsize::new(1),
            moe: Some(MoeConfig {
                expert_parallel: false,
                ..Default::default()
            }),
            cuda_graph: Some(CudaGraphConfig {
                decode_batch_sizes: ladder(&[1, 2]),
                prefill_token_sizes: ladder(&[512, 2048, 8192]),
            }),
            ..Default::default()
        },
    ];
    let config = crate::config::engine_config(&options).expect("heterogeneous pools resolve");
    let launches = epoch_launches(&config, 11, 4).unwrap();
    assert_eq!(launches.len(), 2);

    assert_eq!(launches[0].replica, 0);
    assert_eq!(launches[0].scheduler_base, 0);
    assert_eq!(launches[0].engine_config.parallel.role, ReplicaRole::Decode);
    assert_eq!(launches[0].engine_config.parallel.engine_host, "host-0");
    assert!(launches[0].engine_config.expert_union());
    assert_eq!(
        (0..4)
            .map(|l| launches[0].scheduler_ordinal(l).unwrap())
            .collect::<Vec<_>>(),
        vec![0, 1, 2, 3]
    );

    assert_eq!(launches[1].replica, 1);
    assert_eq!(launches[1].scheduler_base, 4);
    assert_eq!(
        launches[1].engine_config.parallel.role,
        ReplicaRole::Prefill
    );
    assert_eq!(launches[1].engine_config.parallel.engine_host, "host-1");
    assert!(!launches[1].engine_config.expert_union());
    assert_eq!(launches[1].scheduler_ordinal(0).unwrap(), 4);

    assert_eq!(epoch_hosts(&config).unwrap(), ["host-0", "host-1"]);
}

#[test]
fn tensor_parallel_replicas_sharding_their_experts_are_independent() {
    let config = deployment(2, 2, true);
    let launches = epoch_launches(&config, 7, 0).unwrap();
    let devices: Vec<Vec<String>> = launches
        .iter()
        .map(|launch| {
            launch
                .engine_config
                .parallel
                .worker_groups
                .iter()
                .flat_map(|group| group.ranks.iter().map(|rank| rank.device.to_string()))
                .collect()
        })
        .collect();
    assert_eq!(devices, vec![rank_devices(0..2), rank_devices(2..4)]);
    assert!(launches.iter().all(|launch| {
        let replica = &launch.engine_config;
        launch.epoch == 7
            && replica.parallel.data_parallel_size.get() == 1
            && replica.moe.expert_parallel
    }));
}

#[test]
fn a_standby_exists_only_where_the_deployment_reserved_one_and_the_epoch_serves() {
    assert!(keeps_standby(true, EngineState::Serving, true));
    assert!(!keeps_standby(false, EngineState::Serving, true));
    assert!(!keeps_standby(true, EngineState::Parked, true));
    assert!(!keeps_standby(
        true,
        EngineState::Failed("a fatal fault".into()),
        true
    ));
    assert!(!keeps_standby(true, EngineState::Stopped, true));
    assert!(!keeps_standby(true, EngineState::Serving, false));
}

/// While an epoch update's targets take a part share of the new requests, each new request goes
/// to one side, the targets taking exactly their share of every run of requests, the schedule
/// deciding within the side; a whole share sends every one to the targets.
#[tokio::test]
async fn a_part_share_sends_its_share_of_new_requests_to_the_target_replicas() {
    // The schedule the scripted engines stand for routes every request to the last scheduler it
    // is lent: replica 1 of the two unless the request's side offers replica 0 alone.
    let (c0, _e0) = scripted_client(2, eos_script);
    let (c1, _e1) = scripted_client(1, eos_script);
    let engine = leader_over("sim-model".into(), vec![Arc::new(c0), Arc::new(c1)]);
    let replicas = engine.replicas();
    let (target, previous) = (Arc::clone(&replicas[0]), Arc::clone(&replicas[1]));
    engine
        .replicas
        .begin_split(vec![previous], vec![Arc::clone(&target)]);

    let mut routed_to = Vec::new();
    engine
        .epochs
        .announce_route(2, hlse_core::updater::WHOLE / 4);
    for _ in 0..8 {
        let (mut stream, (replica, _)) = engine.submit(text_request()).await.expect("submit");
        assert!(finishes(&mut stream).await);
        routed_to.push(replica);
    }
    assert_eq!(routed_to, [1, 1, 1, 0, 1, 1, 1, 0]);

    // A route the schedule chose before the side (the previous replica's scheduler, as a pick
    // over every serving slot names it) is kept on its side and decided again on the other.
    let mut routed_to = Vec::new();
    for _ in 0..8 {
        let (mut stream, (replica, _)) = engine
            .submit_routed(text_request(), Some((1, 0)), None)
            .await
            .expect("submit");
        assert!(finishes(&mut stream).await);
        routed_to.push(replica);
    }
    assert_eq!(routed_to, [1, 1, 1, 0, 1, 1, 1, 0]);

    engine.epochs.announce_route(2, hlse_core::updater::WHOLE);
    for _ in 0..3 {
        let (mut stream, (replica, _)) = engine.submit(text_request()).await.expect("submit");
        assert!(finishes(&mut stream).await);
        assert_eq!(replica, 0);
    }

    // With no split, the schedule is lent every serving replica again.
    engine.replicas.end_split();
    let (mut stream, (replica, _)) = engine.submit(text_request()).await.expect("submit");
    assert!(finishes(&mut stream).await);
    assert_eq!(replica, 1);
    engine.shutdown().await.expect("shutdown replicas");
}

/// Polls `done` every few milliseconds until it holds, failing the test after ten seconds.
async fn until(what: &str, mut done: impl FnMut() -> bool) {
    let deadline = tokio::time::Instant::now() + std::time::Duration::from_secs(10);
    while !done() {
        assert!(
            tokio::time::Instant::now() < deadline,
            "{what} did not happen"
        );
        tokio::time::sleep(std::time::Duration::from_millis(20)).await;
    }
}

/// Once a rollback is decided, an engine lost from then on is started by no engine of this
/// image: its end is proven, the replica's requests wait, and the exec hands the replica over
/// with no engine and its relaunch stated. When the exec does not replace this image, which
/// serves on, releasing its launches starts the engine here.
#[tokio::test(flavor = "multi_thread")]
async fn an_engine_lost_after_a_rollback_was_decided_starts_only_in_the_image_that_serves_on() {
    use crate::engine::client::{EngineClient, EngineProcess};
    use crate::engine::control::EngineControl;

    let supervision = crate::test_support::Supervision::serve(|_| Ok(()));
    let (daemon, link) = std::os::unix::net::UnixStream::pair().unwrap();
    let reader = service::Connection::new(daemon).unwrap();
    let writer = reader.writer().unwrap();
    let client = EngineClient::new(
        reader,
        writer,
        1,
        crate::test_support::engine_info(),
        EngineState::Serving,
        Box::new(|_| {}),
        EngineProcess {
            engine: 7,
            processes: supervision.processes.clone(),
            control: None,
        },
    )
    .unwrap();
    let engine = leader_over("rollback-model".into(), vec![Arc::new(client)]);
    let replica = Arc::clone(&engine.replicas()[0]);
    let config = engine.serving_config();
    let directory = tempfile::tempdir().unwrap();
    replica.set_control(Arc::new(
        EngineControl::new(
            &directory.path().join("requests.sock"),
            supervision.endpoint.to_string(),
            crate::config::leader_host(&config),
            crate::test_support::unique_deployment(),
        )
        .unwrap(),
    ));
    replica.set_served(proto::config::EngineArgs::new(
        crate::config::engine_config(&config).unwrap(),
    ));

    engine.hold_launches();
    drop(link);
    until(
        "the lost engine's relaunch handed to the next image",
        || {
            replica
                .engine_snapshot()
                .is_ok_and(|(snapshot, _)| snapshot.relaunch)
        },
    )
    .await;
    let (snapshot, _) = replica.engine_snapshot().unwrap();
    assert_eq!(snapshot.engine, 0, "the exec checkpoints no engine");
    assert!(
        supervision.spawns().is_empty(),
        "this image started an engine after the rollback was decided: {:?}",
        supervision.spawns()
    );

    engine.release_launches();
    until("the engine's start in the image that serves on", || {
        !supervision.spawns().is_empty()
    })
    .await;
    assert!(
        !replica.engine_snapshot().unwrap().0.relaunch,
        "the relaunch was taken here"
    );
}

/// Once the daemon enters shutdown (`begin_stopping`), losing the serving engine during the
/// drain/teardown window never spawns a replacement engine.
#[tokio::test(flavor = "multi_thread")]
async fn engine_loss_during_stopping_does_not_restart_engine() {
    use crate::engine::client::{EngineClient, EngineProcess};
    use crate::engine::control::EngineControl;

    let supervision = crate::test_support::Supervision::serve(|_| Ok(()));
    let (daemon, link) = std::os::unix::net::UnixStream::pair().unwrap();
    let reader = service::Connection::new(daemon).unwrap();
    let writer = reader.writer().unwrap();
    let client = EngineClient::new(
        reader,
        writer,
        1,
        crate::test_support::engine_info(),
        EngineState::Serving,
        Box::new(|_| {}),
        EngineProcess {
            engine: 9,
            processes: supervision.processes.clone(),
            control: None,
        },
    )
    .unwrap();
    let engine = leader_over("stopping-model".into(), vec![Arc::new(client)]);
    let replica = Arc::clone(&engine.replicas()[0]);
    let config = engine.serving_config();
    let directory = tempfile::tempdir().unwrap();
    replica.set_control(Arc::new(
        EngineControl::new(
            &directory.path().join("requests.sock"),
            supervision.endpoint.to_string(),
            crate::config::leader_host(&config),
            crate::test_support::unique_deployment(),
        )
        .unwrap(),
    ));
    replica.set_served(proto::config::EngineArgs::new(
        crate::config::engine_config(&config).unwrap(),
    ));

    engine.begin_stopping();
    // Simulate SIGTERM terminating the engine before `leader.shutdown()` runs.
    drop(link);
    tokio::time::sleep(std::time::Duration::from_millis(150)).await;

    assert!(
        supervision.spawns().is_empty(),
        "daemon must not spawn a replacement engine while stopping: {:?}",
        supervision.spawns()
    );
    assert!(
        replica.recover(None).await.is_err(),
        "recover must be refused once stopping has begun"
    );
    engine.shutdown().await.expect("shutdown after engine loss");
}

/// A multi-host replica monitors every peer engine in addition to the scheduler node: when a
/// peer reports a structured device fault while the scheduler node stays `Serving`,
/// `Replica::watch_engine` wakes immediately, terminates both the scheduler node and the peer,
/// and surfaces the peer's fault reason in the hold state.
#[tokio::test]
async fn multi_host_peer_loss_wakes_replica_watch_and_terminates_both_hosts() {
    use crate::engine::client::{EngineClient, EngineProcess};
    use proto::request::wire::{self, from_engine};

    let stops = Arc::new(std::sync::Mutex::new(Vec::new()));
    let supervision = {
        let stops = Arc::clone(&stops);
        crate::test_support::Supervision::serve(move |engine| {
            service::lock(&stops).push(engine);
            Ok(())
        })
    };
    let make_client = |engine_id: u64, host: &str| {
        let (daemon, link) = std::os::unix::net::UnixStream::pair().unwrap();
        let reader = service::Connection::new(daemon).unwrap();
        let writer = reader.writer().unwrap();
        let client = EngineClient::new(
            reader,
            writer,
            1,
            crate::test_support::engine_info(),
            EngineState::Serving,
            Box::new(|_| {}),
            EngineProcess {
                engine: engine_id,
                processes: supervision.processes.clone(),
                control: None,
            },
        )
        .unwrap()
        .on_host(host);
        (client, service::Connection::new(link).unwrap())
    };

    let (leader_raw, _leader_link) = make_client(20, "host-a");
    let (peer_raw, mut peer_link) = make_client(21, "host-b");
    let world = Arc::new(leader_raw.with_peers(vec![peer_raw]));
    let engine = leader_over("multi-host-peer-loss".into(), vec![Arc::clone(&world)]);
    let replica = Arc::clone(&engine.replicas()[0]);
    let mut hold_targets = replica.hold.targets();

    // Peer fails with a structured device fault while the scheduler node stays Serving.
    peer_link
        .deliver(&wire::FromEngine {
            kind: Some(from_engine::Kind::State(wire::State {
                state: wire::EngineState::Failed as i32,
                info: None,
                error: "peer GPU 0 sticky ECC fault".to_owned(),
                stage: String::new(),
                fault: Some(wire::Fault {
                    kind: wire::FaultKind::Device as i32,
                    reason: "peer GPU 0 sticky ECC fault".to_owned(),
                    device: Some(0),
                }),
            })),
        })
        .unwrap();

    // `watch_engine` must detect the peer failure, terminate both engines (20 and 21), and
    // transition the hold out of the dead engine (into Closed, since this test replica has no
    // EngineControl to respawn).
    let closed_reason = tokio::time::timeout(std::time::Duration::from_secs(10), async move {
        loop {
            if let crate::engine::hold::GateTarget::Closed(reason) =
                hold_targets.borrow_and_update().clone()
            {
                return reason;
            }
            hold_targets.changed().await.unwrap();
        }
    })
    .await
    .expect("replica must react promptly to multi-host peer failure");
    assert!(
        closed_reason.contains("peer GPU 0 sticky ECC fault"),
        "{closed_reason}"
    );

    let mut stopped = service::lock(&stops).clone();
    stopped.sort_unstable();
    assert_eq!(
        stopped,
        vec![20, 21],
        "both scheduler host and peer host engines must be terminated"
    );
}

/// Once `Replica::shutdown()` closes `hold` permanently, racing `relaunch_lost()` or
/// `set_target(GateTarget::Waiting)` calls can never revert `GateTarget::Closed` back to
/// `GateTarget::Waiting`, and blocked submission waiters wake immediately with `Unavailable`.
#[tokio::test(flavor = "multi_thread")]
async fn shutdown_hold_closure_is_monotonically_irreversible_against_relaunch_lost() {
    use crate::engine::client::EngineClient;
    use crate::engine::hold::{GateState, GateTarget};

    let (daemon, link) = std::os::unix::net::UnixStream::pair().unwrap();
    let reader = service::Connection::new(daemon).unwrap();
    let writer = reader.writer().unwrap();
    let client = Arc::new(
        EngineClient::new(
            reader,
            writer,
            1,
            crate::test_support::engine_info(),
            EngineState::Serving,
            Box::new(|_| {}),
            crate::test_support::unsupervised(1),
        )
        .unwrap(),
    );
    let engine = leader_over("shutdown-monotonic-model".into(), vec![Arc::clone(&client)]);
    let replica = Arc::clone(&engine.replicas()[0]);
    drop(link);

    // Shutdown permanently closes the hold.
    engine.shutdown().await.expect("shutdown completes");
    assert!(matches!(replica.hold.state(), GateState::Closed(_)));

    // Racing `relaunch_lost()` and direct `set_target(Holding)` must be strict no-ops.
    replica.relaunch_lost();
    replica.hold.set_target(GateTarget::Waiting);
    tokio::task::yield_now().await;

    assert!(
        matches!(replica.hold.state(), GateState::Closed(_)),
        "shutdown hold closure must remain monotonically Closed, got {:?}",
        replica.hold.state()
    );
    let err = tokio::time::timeout(
        std::time::Duration::from_secs(1),
        replica.hold_ready_for_test(),
    )
    .await
    .expect("waiter must wake immediately after shutdown")
    .expect_err("waiter must fail with Unavailable");
    assert!(matches!(
        err,
        crate::engine::client::SubmitError::Unavailable(_)
    ));
}

/// When `EngineOp::Route` defers (`prefill_slot = None`) and `scheduler.starvation_timeout` is
/// configured, `Replicas::route` must wake right past `starvation_timeout` and re-invoke `Route`
/// even when zero stats reports, zero completions, and zero status changes arrive (so the
/// engine's `Router::starved_at` takedown fires promptly on an otherwise quiet deployment).
#[tokio::test]
async fn route_wakes_at_starvation_timeout_without_stats_or_completion_events() {
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::time::{Duration, Instant};

    use crate::engine::client::{EngineClient, EngineProcess};
    use proto::request::wire::{self, engine_command, from_engine, to_engine};

    let supervision = crate::test_support::Supervision::serve(|_| Ok(()));
    let (daemon, link) = std::os::unix::net::UnixStream::pair().unwrap();
    let reader = service::Connection::new(daemon).unwrap();
    let writer = reader.writer().unwrap();
    let client = Arc::new(
        EngineClient::new(
            reader,
            writer,
            1,
            crate::test_support::engine_info(),
            EngineState::Serving,
            Box::new(|_| {}),
            EngineProcess {
                engine: 30,
                processes: supervision.processes.clone(),
                control: None,
            },
        )
        .unwrap(),
    );
    let route_attempts = Arc::new(AtomicUsize::new(0));
    let attempts_bg = Arc::clone(&route_attempts);
    let mut engine_conn = service::Connection::new(link).unwrap();
    let engine_thread = std::thread::spawn(move || {
        while let Ok(Some(msg)) = engine_conn.recv::<wire::ToEngine>(Duration::from_secs(5)) {
            match msg.kind {
                Some(to_engine::Kind::Engine(wire::EngineCommand {
                    kind: Some(engine_command::Kind::Route(route)),
                })) => {
                    let n = attempts_bg.fetch_add(1, Ordering::AcqRel);
                    let slot = (n >= 1).then_some(0u32);
                    let operated = wire::Operated {
                        id: route.id,
                        error: String::new(),
                        reports: Some(wire::operated::Reports::Routed(wire::Routed {
                            prefill_slot: slot,
                            decode_slot: slot,
                        })),
                    };
                    engine_conn
                        .deliver(&wire::FromEngine {
                            kind: Some(from_engine::Kind::Operated(operated)),
                        })
                        .unwrap();
                }
                Some(to_engine::Kind::Submit(submit)) => {
                    for request in submit.requests {
                        let request_id = request.id;
                        engine_conn
                            .deliver(&wire::FromEngine {
                                kind: Some(from_engine::Kind::Accepted(wire::Accepted {
                                    request: request_id,
                                    scheduler: 0,
                                    engine_request: request_id,
                                    session: None,
                                    owner: None,
                                    endpoint: None,
                                })),
                            })
                            .unwrap();
                        let (wire_event, _) = Event::Finished {
                            reason: FinishReason::Eos,
                            stop_reason: None,
                            prompt_tokens: 4,
                            completion_tokens: 1,
                        }
                        .to_wire(proto::request::RequestId(request_id));
                        engine_conn
                            .deliver(&wire::FromEngine {
                                kind: Some(from_engine::Kind::Event(wire_event)),
                            })
                            .unwrap();
                    }
                }
                Some(to_engine::Kind::Engine(wire::EngineCommand {
                    kind: Some(engine_command::Kind::Shutdown(_)),
                })) => {
                    let _ = engine_conn.deliver(&wire::FromEngine {
                        kind: Some(from_engine::Kind::State(wire::State {
                            state: wire::EngineState::Stopped as i32,
                            info: None,
                            error: String::new(),
                            stage: String::new(),
                            fault: None,
                        })),
                    });
                    break;
                }
                _ => {}
            }
        }
    });

    let leader = leader_over("starvation-wake-model".into(), vec![Arc::clone(&client)]);
    let replica = Arc::clone(&leader.replicas()[0]);
    let mut cfg = replica.config();
    cfg.engine.scheduler.starvation_timeout = Some(Duration::from_millis(60));
    replica.set_config(cfg);

    let started = Instant::now();
    let (mut stream, (chosen_replica, _)) =
        tokio::time::timeout(Duration::from_secs(3), leader.submit(text_request()))
            .await
            .expect("route must wake via starvation_timeout without external events")
            .expect("second route attempt succeeds");
    let elapsed = started.elapsed();

    assert_eq!(chosen_replica, 0);
    assert_eq!(route_attempts.load(Ordering::Acquire), 2);
    assert!(
        elapsed >= Duration::from_millis(55),
        "route must wait for starvation_timeout before re-invoking Route (elapsed={elapsed:?})"
    );
    assert!(finishes(&mut stream).await);

    leader.shutdown().await.expect("shutdown leader");
    engine_thread.join().unwrap();
}

/// Regression for live `#675`: when a serving engine fails while `Replica::following == true`
/// (e.g. a promoted previous-epoch engine stalls during rollback before `ClaimRollback` finishes,
/// causing `watch_engine` to exit with "the engine ended under an epoch update, which owns it"),
/// `Replica::leave_update(true)` must synchronously evict the dead client from `hold` (so no
/// caller ever observes a dead launch handle) and immediately resume the replica's single
/// loss-recovery pipeline.
#[tokio::test]
async fn leave_update_evicts_and_recovers_engine_failed_under_epoch_update() {
    use crate::engine::client::{EngineClient, EngineProcess};
    use crate::engine::hold::GateTarget;
    use proto::request::wire::{self, from_engine};

    let stops = Arc::new(std::sync::Mutex::new(Vec::new()));
    let supervision = {
        let stops = Arc::clone(&stops);
        crate::test_support::Supervision::serve(move |engine| {
            service::lock(&stops).push(engine);
            Ok(())
        })
    };
    let make_client = |engine_id: u64, host: &str| {
        let (daemon, link) = std::os::unix::net::UnixStream::pair().unwrap();
        let reader = service::Connection::new(daemon).unwrap();
        let writer = reader.writer().unwrap();
        let client = EngineClient::new(
            reader,
            writer,
            45,
            crate::test_support::engine_info(),
            EngineState::Serving,
            Box::new(|_| {}),
            EngineProcess {
                engine: engine_id,
                processes: supervision.processes.clone(),
                control: None,
            },
        )
        .unwrap()
        .on_host(host);
        (client, service::Connection::new(link).unwrap())
    };

    let (leader_raw, mut leader_link) = make_client(131, "rank-0");
    let (peer_raw, _peer_link) = make_client(132, "rank-1");
    let world = Arc::new(leader_raw.with_peers(vec![peer_raw]));
    let engine = leader_over("leave-update-dead-engine".into(), vec![Arc::clone(&world)]);
    let replica = Arc::clone(&engine.replicas()[0]);
    let mut hold_targets = replica.hold.targets();

    // Place replica under an epoch update (e.g. rollback routed back to previous epoch 45).
    replica.enter_update(Some(Arc::clone(&world)), false);

    // Engine 131 stalls and fails while `following == true`; `watch_engine` sees `following` and
    // exits without touching `hold`.
    let mut state_watch = world.state_watches().remove(0).1;
    leader_link
        .deliver(&wire::FromEngine {
            kind: Some(from_engine::Kind::State(wire::State {
                state: wire::EngineState::Failed as i32,
                info: None,
                error: "prefill batch 7662 stalled 150000 ms".to_owned(),
                stage: String::new(),
                fault: None,
            })),
        })
        .unwrap();
    tokio::time::timeout(std::time::Duration::from_secs(5), async {
        loop {
            if matches!(*state_watch.borrow_and_update(), EngineState::Failed(_)) {
                break;
            }
            state_watch.changed().await.unwrap();
        }
    })
    .await
    .expect("engine state watch must observe Failed");
    // Give the original `watch_engine` task a turn to wake on `Failed`, observe `following == true`,
    // and return.
    tokio::time::sleep(std::time::Duration::from_millis(20)).await;
    assert!(
        replica.client().is_some(),
        "while following == true, watch_engine must yield ownership to the epoch update"
    );

    // Update finishes and releases the replica: dead engine 131 must be evicted synchronously from
    // `hold` (no caller ever sees dead launch 131) and loss recovery must terminate [131, 132]
    // and settle `hold` out of Holding.
    replica.leave_update(true);
    assert!(
        replica.client().is_none(),
        "leave_update(true) must evict a dead engine synchronously before returning"
    );

    let closed_reason = tokio::time::timeout(std::time::Duration::from_secs(10), async move {
        loop {
            if let GateTarget::Closed(reason) = hold_targets.borrow_and_update().clone() {
                return reason;
            }
            hold_targets.changed().await.unwrap();
        }
    })
    .await
    .expect("leave_update recovery must settle the dead replica promptly");
    assert!(
        closed_reason.contains("prefill batch 7662 stalled 150000 ms"),
        "{closed_reason}"
    );
    let mut stopped = service::lock(&stops).clone();
    stopped.sort_unstable();
    assert_eq!(
        stopped,
        vec![131, 132],
        "both scheduler head and peer must be terminated during post-update recovery"
    );
}

/// Multi-host peer failure while `Replica::following == true` (head stays `Serving`, peer enters
/// `Failed`): `leave_update(true)` must inspect every rank's watch in `state_watches()`, evict
/// the broken world synchronously, and terminate both ranks.
#[tokio::test]
async fn leave_update_evicts_and_recovers_multi_host_peer_failed_under_epoch_update() {
    use crate::engine::client::{EngineClient, EngineProcess};
    use crate::engine::hold::GateTarget;
    use proto::request::wire::{self, from_engine};

    let stops = Arc::new(std::sync::Mutex::new(Vec::new()));
    let supervision = {
        let stops = Arc::clone(&stops);
        crate::test_support::Supervision::serve(move |engine| {
            service::lock(&stops).push(engine);
            Ok(())
        })
    };
    let make_client = |engine_id: u64, host: &str| {
        let (daemon, link) = std::os::unix::net::UnixStream::pair().unwrap();
        let reader = service::Connection::new(daemon).unwrap();
        let writer = reader.writer().unwrap();
        let client = EngineClient::new(
            reader,
            writer,
            45,
            crate::test_support::engine_info(),
            EngineState::Serving,
            Box::new(|_| {}),
            EngineProcess {
                engine: engine_id,
                processes: supervision.processes.clone(),
                control: None,
            },
        )
        .unwrap()
        .on_host(host);
        (client, service::Connection::new(link).unwrap())
    };

    let (leader_raw, _leader_link) = make_client(141, "rank-0");
    let (peer_raw, mut peer_link) = make_client(142, "rank-1");
    let world = Arc::new(leader_raw.with_peers(vec![peer_raw]));
    let engine = leader_over("leave-update-peer-dead".into(), vec![Arc::clone(&world)]);
    let replica = Arc::clone(&engine.replicas()[0]);
    let mut hold_targets = replica.hold.targets();

    replica.enter_update(Some(Arc::clone(&world)), false);

    let mut peer_watch = world.state_watches().remove(1).1;
    peer_link
        .deliver(&wire::FromEngine {
            kind: Some(from_engine::Kind::State(wire::State {
                state: wire::EngineState::Failed as i32,
                info: None,
                error: "peer rank-1 stalled during rollback".to_owned(),
                stage: String::new(),
                fault: None,
            })),
        })
        .unwrap();
    tokio::time::timeout(std::time::Duration::from_secs(5), async {
        loop {
            if matches!(*peer_watch.borrow_and_update(), EngineState::Failed(_)) {
                break;
            }
            peer_watch.changed().await.unwrap();
        }
    })
    .await
    .expect("peer watch must observe Failed");
    tokio::time::sleep(std::time::Duration::from_millis(20)).await;

    replica.leave_update(true);
    assert!(
        replica.client().is_none(),
        "leave_update(true) must evict a world whose peer failed while following"
    );

    let closed_reason = tokio::time::timeout(std::time::Duration::from_secs(10), async move {
        loop {
            if let GateTarget::Closed(reason) = hold_targets.borrow_and_update().clone() {
                return reason;
            }
            hold_targets.changed().await.unwrap();
        }
    })
    .await
    .expect("leave_update recovery must settle peer-failed replica promptly");
    assert!(
        closed_reason.contains("peer rank-1 stalled during rollback"),
        "{closed_reason}"
    );
    let mut stopped = service::lock(&stops).clone();
    stopped.sort_unstable();
    assert_eq!(stopped, vec![141, 142]);
}

/// A healthy engine crossing `enter_update` -> `leave_update(true)` stays serving on `hold`, and
/// its original `watch_engine` task remains active to recover any subsequent failure.
#[tokio::test]
async fn leave_update_preserves_healthy_engine_and_watcher() {
    use crate::engine::client::{EngineClient, EngineProcess};
    use crate::engine::hold::GateTarget;
    use proto::request::wire::{self, from_engine};

    let stops = Arc::new(std::sync::Mutex::new(Vec::new()));
    let supervision = {
        let stops = Arc::clone(&stops);
        crate::test_support::Supervision::serve(move |engine| {
            service::lock(&stops).push(engine);
            Ok(())
        })
    };
    let (daemon, link) = std::os::unix::net::UnixStream::pair().unwrap();
    let reader = service::Connection::new(daemon).unwrap();
    let writer = reader.writer().unwrap();
    let client = Arc::new(
        EngineClient::new(
            reader,
            writer,
            45,
            crate::test_support::engine_info(),
            EngineState::Serving,
            Box::new(|_| {}),
            EngineProcess {
                engine: 151,
                processes: supervision.processes.clone(),
                control: None,
            },
        )
        .unwrap()
        .on_host("rank-0"),
    );
    let mut link = service::Connection::new(link).unwrap();
    let engine = leader_over("leave-update-healthy".into(), vec![Arc::clone(&client)]);
    let replica = Arc::clone(&engine.replicas()[0]);
    let mut hold_targets = replica.hold.targets();

    replica.enter_update(Some(Arc::clone(&client)), false);
    replica.leave_update(true);
    assert!(
        replica
            .client()
            .is_some_and(|current| Arc::ptr_eq(&current, &client)),
        "leave_update(true) must keep a healthy serving engine on hold"
    );

    // A later failure after `leave_update(true)` must still be caught by `watch_engine`.
    link.deliver(&wire::FromEngine {
        kind: Some(from_engine::Kind::State(wire::State {
            state: wire::EngineState::Failed as i32,
            info: None,
            error: "post-update fault".to_owned(),
            stage: String::new(),
            fault: None,
        })),
    })
    .unwrap();
    let closed_reason = tokio::time::timeout(std::time::Duration::from_secs(10), async move {
        loop {
            if let GateTarget::Closed(reason) = hold_targets.borrow_and_update().clone() {
                return reason;
            }
            hold_targets.changed().await.unwrap();
        }
    })
    .await
    .expect("original watch_engine must still react after healthy leave_update");
    assert!(
        closed_reason.contains("post-update fault"),
        "{closed_reason}"
    );
    assert_eq!(*service::lock(&stops), vec![151]);
}

/// Config and adoption accessors on a `Leader` initialized with zero replicas fall back to the
/// deployment's stored `Config` instead of panicking on `replicas()[0]`.
#[tokio::test]
async fn empty_replica_leader_config_and_adopt_do_not_panic() {
    let mut config = crate::test_support::default_config();
    config.service.server.max_request_body = 42_000;
    config.checkpoint.media.timeout = std::time::Duration::from_secs(77);

    let (updates, epochs) = crate::test_support::test_updater_with_epochs();
    let leader = crate::leader::Leader::new_optional(
        Vec::new(),
        &config,
        crate::leader::ModelKind::Chat,
        Arc::new(crate::updates::observe::Observer::new(
            std::time::Duration::from_secs(60),
        )),
        crate::test_support::recorder(),
        updates,
        epochs,
    )
    .expect("leader initializes cleanly with zero replicas");

    assert!(leader.replicas().is_empty());
    assert_eq!(
        leader.serving_config().service.server.max_request_body,
        42_000
    );
    assert_eq!(leader.server_config().max_request_body, 42_000);
    assert_eq!(
        leader.media_config().timeout,
        std::time::Duration::from_secs(77)
    );

    let mut adopted = config.clone();
    adopted.service.server.max_request_body = 84_000;
    leader.adopt_first(adopted, false, false, false, None, Vec::new());
    assert_eq!(leader.server_config().max_request_body, 84_000);
}

/// When a disaggregated route names a `decode_slot` whose replica is not serving, `Replicas::route`
/// must re-route through `Schedule::pick` instead of blindly collapsing decode onto `prefill_slot`.
#[tokio::test]
async fn route_reroutes_when_named_decode_slot_is_unavailable_instead_of_collapsing_to_prefill() {
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::time::Duration;

    use crate::engine::client::{EngineClient, EngineProcess};
    use proto::request::wire::{self, engine_command, from_engine, to_engine};

    let supervision = crate::test_support::Supervision::serve(|_| Ok(()));
    let mut clients = Vec::new();
    let route_calls = Arc::new(AtomicUsize::new(0));
    let mut threads = Vec::new();

    for engine_id in [201u64, 202u64] {
        let (daemon, link) = std::os::unix::net::UnixStream::pair().unwrap();
        let reader = service::Connection::new(daemon).unwrap();
        let writer = reader.writer().unwrap();
        clients.push(Arc::new(
            EngineClient::new(
                reader,
                writer,
                1,
                crate::test_support::engine_info(),
                EngineState::Serving,
                Box::new(|_| {}),
                EngineProcess {
                    engine: engine_id,
                    processes: supervision.processes.clone(),
                    control: None,
                },
            )
            .unwrap(),
        ));
        let calls = Arc::clone(&route_calls);
        let mut engine_conn = service::Connection::new(link).unwrap();
        threads.push(std::thread::spawn(move || {
            while let Ok(Some(msg)) = engine_conn.recv::<wire::ToEngine>(Duration::from_secs(5)) {
                if let Some(to_engine::Kind::Engine(wire::EngineCommand {
                    kind: Some(engine_command::Kind::Route(route)),
                })) = msg.kind
                {
                    calls.fetch_add(1, Ordering::AcqRel);
                    let operated = wire::Operated {
                        id: route.id,
                        error: String::new(),
                        reports: Some(wire::operated::Reports::Routed(wire::Routed {
                            prefill_slot: Some(0),
                            decode_slot: Some(1),
                        })),
                    };
                    engine_conn
                        .deliver(&wire::FromEngine {
                            kind: Some(from_engine::Kind::Operated(operated)),
                        })
                        .unwrap();
                }
            }
        }));
    }

    let leader = leader_over("reroute-missing-decode".into(), clients);
    let (replica, target) = leader
        .replicas
        .route(&text_request(), Some((0, 0)), Some((9, 0)), None)
        .await
        .expect("re-route succeeds");
    assert_eq!(replica.ordinal(), 0);
    assert_eq!(target.first.replica, 0);
    assert_eq!(target.decode.as_ref().map(|d| d.replica), Some(1));
    assert_eq!(route_calls.load(Ordering::Acquire), 1);

    drop(leader);
    for t in threads {
        let _ = t.join();
    }
}

/// Explicit heterogeneous `Prefill` + `Decode` `[[replicas]]` pools (with `package = None`) route
/// both fresh prompts (`prefill=0, decode=1`) and decode continuations (`prefill=1, decode=1`)
/// locally in-daemon with zero `EngineOp::Route` IPC calls.
#[tokio::test]
async fn heterogeneous_prefill_decode_pools_route_locally_with_zero_ipc() {
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::time::Duration;

    use crate::engine::client::{EngineClient, EngineProcess};
    use proto::config::{ReplicaConfig, ReplicaRole};
    use proto::request::wire::{self, engine_command, to_engine};

    let supervision = crate::test_support::Supervision::serve(|_| Ok(()));
    let mut clients = Vec::new();
    let ipc_routes = Arc::new(AtomicUsize::new(0));
    let mut threads = Vec::new();

    for engine_id in [211u64, 212u64] {
        let (daemon, link) = std::os::unix::net::UnixStream::pair().unwrap();
        let reader = service::Connection::new(daemon).unwrap();
        let writer = reader.writer().unwrap();
        clients.push(Arc::new(
            EngineClient::new(
                reader,
                writer,
                1,
                crate::test_support::engine_info(),
                EngineState::Serving,
                Box::new(|_| {}),
                EngineProcess {
                    engine: engine_id,
                    processes: supervision.processes.clone(),
                    control: None,
                },
            )
            .unwrap(),
        ));
        let calls = Arc::clone(&ipc_routes);
        let mut engine_conn = service::Connection::new(link).unwrap();
        threads.push(std::thread::spawn(move || {
            while let Ok(Some(msg)) = engine_conn.recv::<wire::ToEngine>(Duration::from_secs(5)) {
                if let Some(to_engine::Kind::Engine(wire::EngineCommand {
                    kind: Some(engine_command::Kind::Route(_)),
                })) = msg.kind
                {
                    calls.fetch_add(1, Ordering::AcqRel);
                }
            }
        }));
    }

    let mut config = crate::test_support::default_config();
    config.placement.replicas = vec![
        ReplicaConfig {
            role: ReplicaRole::Prefill,
            ..Default::default()
        },
        ReplicaConfig {
            role: ReplicaRole::Decode,
            ..Default::default()
        },
    ];
    let leader =
        crate::test_support::leader_serving(config, crate::config::ModelKind::Chat, clients);

    let (replica, target) = leader
        .replicas
        .route(&text_request(), None, None, None)
        .await
        .expect("local heterogeneous route succeeds");
    assert_eq!(replica.ordinal(), 0);
    assert_eq!(target.first.replica, 0);
    assert_eq!(target.decode.as_ref().map(|d| d.replica), Some(1));

    let mut continuation = text_request();
    if let proto::request::Request::Generation(ref mut generation) = continuation {
        generation.generated_token_ids = vec![42];
    }
    let (replica, target) = leader
        .replicas
        .route(&continuation, None, None, None)
        .await
        .expect("local continuation route succeeds");
    assert_eq!(replica.ordinal(), 1);
    assert_eq!(target.first.replica, 1);
    assert!(target.decode.is_none());

    assert_eq!(
        ipc_routes.load(Ordering::Acquire),
        0,
        "heterogeneous Prefill/Decode pools must route locally without EngineOp::Route IPC"
    );

    drop(leader);
    for t in threads {
        let _ = t.join();
    }
}

/// `Replicas::routed` distributes `EngineOp::Route` across serving clients and fails over to a
/// healthy sibling replica when one replica fails `Route` with an error.
#[tokio::test]
async fn route_fails_over_across_serving_replicas_on_rpc_error() {
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::time::Duration;

    use crate::engine::client::{EngineClient, EngineProcess};
    use proto::request::wire::{self, engine_command, from_engine, to_engine};

    let supervision = crate::test_support::Supervision::serve(|_| Ok(()));
    let mut clients = Vec::new();
    let replica0_calls = Arc::new(AtomicUsize::new(0));
    let replica1_calls = Arc::new(AtomicUsize::new(0));
    let mut threads = Vec::new();

    for (engine_id, counter, fail) in [
        (221u64, Arc::clone(&replica0_calls), true),
        (222u64, Arc::clone(&replica1_calls), false),
    ] {
        let (daemon, link) = std::os::unix::net::UnixStream::pair().unwrap();
        let reader = service::Connection::new(daemon).unwrap();
        let writer = reader.writer().unwrap();
        clients.push(Arc::new(
            EngineClient::new(
                reader,
                writer,
                1,
                crate::test_support::engine_info(),
                EngineState::Serving,
                Box::new(|_| {}),
                EngineProcess {
                    engine: engine_id,
                    processes: supervision.processes.clone(),
                    control: None,
                },
            )
            .unwrap(),
        ));
        let mut engine_conn = service::Connection::new(link).unwrap();
        threads.push(std::thread::spawn(move || {
            while let Ok(Some(msg)) = engine_conn.recv::<wire::ToEngine>(Duration::from_secs(5)) {
                if let Some(to_engine::Kind::Engine(wire::EngineCommand {
                    kind: Some(engine_command::Kind::Route(route)),
                })) = msg.kind
                {
                    counter.fetch_add(1, Ordering::AcqRel);
                    let operated = if fail {
                        wire::Operated {
                            id: route.id,
                            error: "injected route error".to_owned(),
                            reports: None,
                        }
                    } else {
                        wire::Operated {
                            id: route.id,
                            error: String::new(),
                            reports: Some(wire::operated::Reports::Routed(wire::Routed {
                                prefill_slot: Some(1),
                                decode_slot: Some(1),
                            })),
                        }
                    };
                    engine_conn
                        .deliver(&wire::FromEngine {
                            kind: Some(from_engine::Kind::Operated(operated)),
                        })
                        .unwrap();
                }
            }
        }));
    }

    let leader = leader_over("route-failover".into(), clients);
    let (replica, target) = leader
        .replicas
        .route(&text_request(), None, None, None)
        .await
        .expect("route fails over from replica 0 to replica 1");
    assert_eq!(replica.ordinal(), 1);
    assert_eq!(target.first.replica, 1);
    assert_eq!(replica0_calls.load(Ordering::Acquire), 1);
    assert_eq!(replica1_calls.load(Ordering::Acquire), 1);

    let (replica, _) = leader
        .replicas
        .route(&text_request(), None, None, None)
        .await
        .expect("second route hits replica 1 directly");
    assert_eq!(replica.ordinal(), 1);
    assert_eq!(replica0_calls.load(Ordering::Acquire), 1);
    assert_eq!(replica1_calls.load(Ordering::Acquire), 2);

    drop(leader);
    for t in threads {
        let _ = t.join();
    }
}

/// When replica 0 stops serving (failed/closed), `Replicas::any_client()` must fail over to a
/// healthy serving sibling replica instead of returning the non-serving client of replica 0.
#[tokio::test]
async fn any_client_fails_over_past_non_serving_replica_zero() {
    let (c0, _e0) = scripted_client(1, generate_rest);
    let (c1, _e1) = scripted_client(1, generate_rest);
    let clients = vec![Arc::new(c0), Arc::new(c1)];
    let engine = leader_over("any-client-failover".into(), clients.clone());

    lose(&clients[0]).await;

    let selected = engine
        .replicas
        .any_client()
        .expect("healthy replica 1 must still be selected");
    assert!(
        Arc::ptr_eq(&selected, &clients[1]),
        "any_client() must skip non-serving replica 0 and return healthy replica 1"
    );
    assert!(selected.is_serving());
    engine.shutdown().await.expect("shutdown replicas");
}

/// Concurrent arrival waves on a 2-replica disaggregated DEP4 deployment (`4` prefill schedulers +
/// `4` decode schedulers) must observe each prior route's `(prefill, decode)` reservation rather
/// than reading identical `running = 0` snapshots and piling onto one stale-`free` rank.
#[tokio::test]
async fn concurrent_disaggregated_dep4_burst_balances_both_prefill_and_decode_ranks() {
    use std::time::Duration;

    use crate::engine::client::{EngineClient, EngineProcess};
    use proto::request::wire::{self, engine_command, from_engine, to_engine};

    let supervision = crate::test_support::Supervision::serve(|_| Ok(()));
    let mut clients = Vec::new();
    let mut threads = Vec::new();

    for engine_id in [231u64, 232u64] {
        let (daemon, link) = std::os::unix::net::UnixStream::pair().unwrap();
        let reader = service::Connection::new(daemon).unwrap();
        let writer = reader.writer().unwrap();
        let mut info = crate::test_support::engine_info();
        info.schedulers = 4;
        clients.push(Arc::new(
            EngineClient::new(
                reader,
                writer,
                1,
                info,
                EngineState::Serving,
                Box::new(|_| {}),
                EngineProcess {
                    engine: engine_id,
                    processes: supervision.processes.clone(),
                    control: None,
                },
            )
            .unwrap(),
        ));
        let mut engine_conn = service::Connection::new(link).unwrap();
        threads.push(std::thread::spawn(move || {
            while let Ok(Some(msg)) = engine_conn.recv::<wire::ToEngine>(Duration::from_secs(5)) {
                if let Some(to_engine::Kind::Engine(wire::EngineCommand {
                    kind: Some(engine_command::Kind::Route(route)),
                })) = msg.kind
                {
                    // Pick least-loaded prefill (replica 0) and least-loaded decode (replica 1),
                    // deliberately breaking equal-load ties toward scheduler 2 (reproducing a
                    // 250ms-stale `Reverse(free)` bias toward one DP rank).
                    let pick = |replica: u32| -> Option<u32> {
                        route
                            .slots
                            .iter()
                            .enumerate()
                            .filter(|(_, s)| s.replica == replica)
                            .min_by_key(|(_, s)| {
                                let stale_free_bias = if s.scheduler == 2 { 0u8 } else { 1u8 };
                                (s.running, stale_free_bias, s.scheduler)
                            })
                            .map(|(idx, _)| idx as u32)
                    };
                    let operated = wire::Operated {
                        id: route.id,
                        error: String::new(),
                        reports: Some(wire::operated::Reports::Routed(wire::Routed {
                            prefill_slot: pick(0),
                            decode_slot: pick(1),
                        })),
                    };
                    engine_conn
                        .deliver(&wire::FromEngine {
                            kind: Some(from_engine::Kind::Operated(operated)),
                        })
                        .unwrap();
                }
            }
        }));
    }

    let leader = Arc::new(leader_over("dep4-burst-balance".into(), clients));
    let mut handles = Vec::new();
    for _ in 0..16 {
        let leader = Arc::clone(&leader);
        handles.push(tokio::spawn(async move {
            leader
                .replicas
                .route_reserved(&text_request(), None, None, None)
                .await
                .expect("route succeeds")
        }));
    }

    let mut prefill_counts = [0usize; 4];
    let mut decode_counts = [0usize; 4];
    let mut held_reservations = Vec::new();
    for handle in handles {
        let (replica, target, reservation) = handle.await.unwrap();
        assert_eq!(replica.ordinal(), 0);
        prefill_counts[target.first.scheduler as usize] += 1;
        let decode = target.decode.expect("disaggregated decode target");
        assert_eq!(decode.replica, 1);
        decode_counts[decode.scheduler as usize] += 1;
        held_reservations.push(reservation);
    }

    assert_eq!(prefill_counts, [4, 4, 4, 4]);
    assert_eq!(decode_counts, [4, 4, 4, 4]);

    drop(held_reservations);
    drop(leader);
    for t in threads {
        let _ = t.join();
    }
}

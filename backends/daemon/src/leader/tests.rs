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
    assert!(engine.is_healthy());

    let mut states = client.states();
    let stopping = Arc::clone(&client);
    tokio::task::spawn_blocking(move || stopping.shutdown())
        .await
        .unwrap();
    while *states.borrow_and_update() != EngineState::Stopped {
        states.changed().await.expect("the client states its end");
    }
    assert!(!engine.is_healthy());

    let error = engine.submit(text_request()).await.err();
    assert!(matches!(
        error,
        Some(crate::engine::client::SubmitError::Unavailable(_))
    ));
}

/// Reads `stream` to its end: whether it finished at the end of its sequence.
async fn finishes(stream: &mut crate::leader::migration::RequestEvents) -> bool {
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
    assert!(engine.is_healthy());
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

fn rank_devices(ranks: std::ops::Range<u32>) -> Vec<String> {
    let kind = crate::config::Config::default().device_config.device;
    ranks
        .map(|rank| kind.rank_device(rank).to_string())
        .collect()
}

fn deployment(tensor: usize, data: usize, experts: bool) -> proto::config::EngineConfig {
    let mut options = crate::config::Config {
        tensor_parallel_size: std::num::NonZeroUsize::new(tensor).unwrap(),
        data_parallel_size: std::num::NonZeroUsize::new(data).unwrap(),
        ..Default::default()
    };
    options.moe_config.expert_parallel = experts;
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
    let mut options = crate::config::Config {
        data_parallel_size: std::num::NonZeroUsize::new(4).unwrap(),
        hosts: vec!["rank-1".to_owned()],
        ..Default::default()
    };
    options.device_config.worker_hosts = vec!["rank-2".to_owned()];
    let config = crate::config::engine_config(&options).expect("the configuration resolves");

    let replicas = replica_configs(&config).unwrap();
    let hosts: Vec<&str> = replicas
        .iter()
        .map(|replica| replica.parallel.engine_host.as_str())
        .collect();
    assert_eq!(hosts, ["rank-1", "rank-1", "rank-2", "rank-2"]);
    for replica in &replicas {
        let world = crate::engine::control::world_hosts(replica).expect("the replica places");
        assert_eq!(world.len(), 1);
        assert_eq!(world[0].host, replica.parallel.engine_host);
    }
    assert_eq!(epoch_hosts(&config).unwrap(), ["rank-1", "rank-2"]);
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
        .announce_route(2, evoserve_core::updater::WHOLE / 4);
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

    engine
        .epochs
        .announce_route(2, evoserve_core::updater::WHOLE);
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

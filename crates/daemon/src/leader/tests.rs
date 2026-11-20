//! Behavioral tests for [`Leader`], request routing, recording, and replica configuration.

use std::sync::Arc;
use std::time::Duration;

use proto::request::{Event, GenerationRequest, Request, SamplingParams};
use testkit::{FakeExecutor, Fixture};

use super::Leader;
use super::prepare::{epoch_hosts, epoch_launches, replica_configs, same_processing};
use super::replica::keeps_standby;
use crate::api::events::Events as _;
use crate::engine::client::EngineState;
use crate::test_support::{
    SERVED_MODEL, configured_tokenizer, engine_of, fake_client, leader_over, letter_fake,
    post_json, router, send, send_streamed, sse_documents, test_model, text_fake,
};

fn letter_engine(
    engine_model: &str,
    shape: impl Fn(FakeExecutor) -> FakeExecutor + Send + 'static,
) -> Leader {
    engine_of(
        crate::test_support::CHAT,
        testkit::args(engine_model),
        Fixture::new(move |fake| shape(letter_fake(fake))),
    )
}

fn ending(fake: FakeExecutor) -> FakeExecutor {
    fake.with_text_len(crate::test_support::TEXT_LEN)
}

fn client_of(engine_model: &str) -> Arc<crate::engine::client::EngineClient> {
    Arc::new(fake_client(
        testkit::args(engine_model),
        Fixture::new(text_fake),
    ))
}

fn chat_request(max_completion_tokens: u32, stop: &[&str], stream: bool) -> serde_json::Value {
    serde_json::json!({
        "model": SERVED_MODEL,
        "messages": [{"role": "user", "content": "prompt"}],
        "max_completion_tokens": max_completion_tokens,
        "temperature": 0.0,
        "allowed_token_ids": [u32::from(b'a')],
        "stop": stop,
        "stream": stream,
    })
}

async fn chat(
    router: &axum::Router,
    body: &serde_json::Value,
) -> (axum::http::StatusCode, serde_json::Value) {
    let (status, _, document) = send(router, post_json("/v1/chat/completions", body)).await;
    (status, document)
}

async fn rows(engine: &Leader, sql: &str) -> Vec<serde_json::Value> {
    let rows = engine.recorder().store().query(sql).await.unwrap();
    serde_json::from_slice(&rows.json().unwrap()).unwrap()
}

async fn total(engine: &Leader, name: &str, scheduler: u32, and: &str) -> f64 {
    let sql = format!(
        "SELECT coalesce(sum(value), 0) AS total FROM stats WHERE name = '{name}' \
         AND labels['replica'] = '{scheduler}' AND labels['scheduler'] = '{scheduler}' {and}"
    );
    rows(engine, &sql).await[0]["total"].as_f64().unwrap()
}

async fn probed(engine: &Leader, name: &str, at_least: u64) -> (u64, f64) {
    let sql = format!("SELECT histogram FROM stats WHERE name = '{name}'");
    let read = || async {
        rows(engine, &sql)
            .await
            .iter()
            .fold((0, 0.0), |(count, sum), row| {
                let histogram = &row["histogram"];
                (
                    count + histogram["count"].as_u64().unwrap(),
                    sum + histogram["sum"].as_f64().unwrap(),
                )
            })
    };
    for _ in 0..500 {
        let observed = read().await;
        if observed.0 >= at_least {
            return observed;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    read().await
}

async fn probed_total(engine: &Leader, name: &str) -> f64 {
    let sql = format!("SELECT coalesce(sum(value), 0) AS total FROM stats WHERE name = '{name}'");
    rows(engine, &sql).await[0]["total"].as_f64().unwrap()
}

async fn finished(engine: &Leader, scheduler: u32, reason: &str) -> f64 {
    let and = format!("AND labels['finish_reason'] = '{reason}'");
    total(engine, "uniserve_requests_total", scheduler, &and).await
}

fn text_request() -> Request {
    GenerationRequest {
        trace: 0,
        request_id: Default::default(),
        prompt_token_ids: vec![1, 2, 3, 4],
        multimodal_inputs: Default::default(),
        sampling: SamplingParams::default(),
        max_und_tokens: 64,
        include_stop_token: false,
        stop_strings: Vec::new(),
        stop_token_ids: Vec::new(),
        priority: 0,
        cache: Default::default(),
        generated_token_ids: Vec::new(),
        adapter: 0,
        transfer: false,
        lend: None,
    }
    .into()
}

#[tokio::test]
async fn an_engine_reports_no_image_capacity_its_groups_were_not_sized_for() {
    let mut launch = testkit::args("image-model");
    launch.engine_config.model.generation_limits = proto::request::GenerationLimits {
        max_vit_grid_tokens: u32::MAX,
        max_vision_feature_bytes: u64::MAX,
        encoder_cache_entries: u32::MAX,
        ..Default::default()
    };
    let client = tokio::task::spawn_blocking(move || fake_client(launch, Fixture::new(text_fake)))
        .await
        .unwrap();

    let limits = client.capabilities().limits;
    assert_eq!(limits.max_vit_grid_tokens, 0);
    assert_eq!(limits.max_vision_feature_bytes, 0);
    assert_eq!(limits.encoder_cache_entries, 0);
    tokio::task::spawn_blocking(move || client.shutdown())
        .await
        .unwrap();
}

#[tokio::test]
async fn a_lost_engine_fails_later_requests() {
    let client = client_of("lost-engine-model");
    let engine = leader_over(
        test_model(crate::test_support::CHAT),
        configured_tokenizer(),
        "lost-engine-model".into(),
        vec![Arc::clone(&client)],
    );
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

#[tokio::test]
async fn concurrent_requests_spread_over_engine_cores() {
    let mut clients = Vec::new();
    for _ in 0..2 {
        clients.push(client_of("sim-model"));
    }
    let engine = leader_over(
        test_model(crate::test_support::CHAT),
        configured_tokenizer(),
        "sim-model".into(),
        clients.clone(),
    );

    let mut streams = Vec::new();
    let mut serving = Vec::new();
    for _ in 0..2 {
        let (stream, core) = engine.submit(text_request()).await.expect("submit request");
        streams.push(stream);
        serving.push(core);
    }
    assert_ne!(serving[0], serving[1]);
    for stream in &mut streams {
        while let Some(event) = stream.recv().await {
            if let Event::Finished { reason, .. } = event {
                assert_eq!(reason, proto::request::FinishReason::Eos);
                break;
            }
        }
    }
    let lost = Arc::clone(&clients[0]);
    let mut states = lost.states();
    tokio::task::spawn_blocking(move || lost.shutdown())
        .await
        .unwrap();
    while *states.borrow_and_update() != EngineState::Stopped {
        states.changed().await.expect("the client states its end");
    }
    assert!(engine.is_healthy());
    let (mut stream, (replica, _)) = engine.submit(text_request()).await.unwrap();
    assert_eq!(replica, 1);
    let mut finished = false;
    while let Some(event) = stream.recv().await {
        if let Event::Finished { reason, .. } = event {
            assert_eq!(reason, proto::request::FinishReason::Eos);
            finished = true;
        }
    }
    assert!(finished);
    engine.shutdown().await.expect("shutdown replica");
}

#[tokio::test]
async fn chat_admission_rejection_remains_a_bad_request() {
    let fixture = Fixture {
        units: 3,
        ..Fixture::new(text_fake)
    };
    let engine = Arc::new(engine_of(
        crate::test_support::CHAT,
        testkit::args(SERVED_MODEL),
        fixture,
    ));
    let router = router(Arc::clone(&engine));
    let request = serde_json::json!({
        "model": SERVED_MODEL,
        "messages": [{"role": "user", "content": "a".repeat(1024)}],
        "max_completion_tokens": 8
    });

    let (status, document) = chat(&router, &request).await;

    assert_eq!(status, axum::http::StatusCode::BAD_REQUEST, "{document}");
    assert_eq!(document["error"]["type"], "invalid_request_error");
    engine.shutdown().await.unwrap();
}

#[test]
fn reported_latency_includes_time_waiting_for_preprocessing() {
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .max_blocking_threads(1)
        .build()
        .unwrap();
    runtime.block_on(async {
        let engine_model = "preprocessing-latency-model";
        let engine = Arc::new(letter_engine(engine_model, ending));
        let router = router(Arc::clone(&engine));

        let (ready_tx, ready_rx) = tokio::sync::oneshot::channel();
        let (release_tx, release_rx) = std::sync::mpsc::channel();
        let occupied = tokio::task::spawn_blocking(move || {
            ready_tx.send(()).unwrap();
            release_rx.recv().unwrap();
        });
        ready_rx.await.unwrap();
        let wait = Duration::from_millis(25);
        let pending = tokio::spawn({
            let router = router.clone();
            async move { chat(&router, &chat_request(8, &["aa"], false)).await }
        });
        tokio::time::sleep(wait).await;
        release_tx.send(()).unwrap();
        occupied.await.unwrap();

        let (status, document) = pending.await.unwrap();
        assert_eq!(status, axum::http::StatusCode::OK, "{document}");
        let (_, seconds) = probed(&engine, "e2e_request_latency_seconds", 1).await;
        assert!(seconds >= wait.as_secs_f64(), "{seconds} s");
        engine.shutdown().await.unwrap();
    });
}

#[tokio::test]
async fn completed_request_is_recorded_in_the_store() {
    let engine = Arc::new(letter_engine("request-metrics-model", ending));
    let router = router(Arc::clone(&engine));

    let (status, document) = chat(&router, &chat_request(3, &[], false)).await;
    assert_eq!(status, axum::http::StatusCode::OK, "{document}");
    assert_eq!(document["choices"][0]["finish_reason"], "length");
    assert_eq!(document["usage"]["completion_tokens"], 3);
    let prompt_tokens = &document["usage"]["prompt_tokens"];

    assert_eq!(finished(&engine, 0, "length").await, 1.0);
    for histogram in [
        "request_prompt_tokens",
        "request_generation_tokens",
        "e2e_request_latency_seconds",
        "request_queue_time_seconds",
        "request_inference_time_seconds",
        "time_to_first_token_seconds",
    ] {
        assert_eq!(probed(&engine, histogram, 1).await.0, 1, "{histogram}");
    }
    assert_eq!(probed(&engine, "inter_token_latency_seconds", 2).await.0, 2);
    assert_eq!(
        probed_total(&engine, "prompt_tokens_total").await,
        prompt_tokens.as_f64().unwrap()
    );
    assert_eq!(probed_total(&engine, "generation_tokens_total").await, 3.0);
    assert_eq!(probed_total(&engine, "request_success_total").await, 1.0);
    let events = rows(
        &engine,
        "SELECT fields FROM events WHERE kind = 'request' AND labels['scheduler'] = '0'",
    )
    .await;
    assert_eq!(events.len(), 1);
    assert_eq!(events[0]["fields"]["output_tokens"], "3");
    assert_eq!(events[0]["fields"]["finish_reason"], "length");
    engine.shutdown().await.unwrap();
}

#[tokio::test]
async fn a_repeated_prompt_reports_its_cached_tokens() {
    let engine = Arc::new(letter_engine("cached-tokens-model", ending));
    let router = router(Arc::clone(&engine));
    let body = |stream: bool| {
        let mut body = serde_json::json!({
            "model": SERVED_MODEL,
            "messages": [{"role": "user", "content": "b".repeat(200)}],
            "max_completion_tokens": 4,
            "temperature": 0.0,
            "allowed_token_ids": [u32::from(b'a')],
            "stream": stream,
        });
        if stream {
            body["stream_options"] = serde_json::json!({"include_usage": true});
        }
        body
    };
    let cached =
        |usage: &serde_json::Value| usage["prompt_tokens_details"]["cached_tokens"].as_u64();

    let (status, first) = chat(&router, &body(false)).await;
    assert_eq!(status, axum::http::StatusCode::OK, "{first}");
    assert_eq!(cached(&first["usage"]), Some(0), "{first}");

    let (status, second) = chat(&router, &body(false)).await;
    assert_eq!(status, axum::http::StatusCode::OK, "{second}");
    let prompt = second["usage"]["prompt_tokens"].as_u64().unwrap();
    let block = u64::from(testkit::BLOCK_TOKENS);
    let reused = (prompt - 1) / block * block;
    assert!(
        reused > 0,
        "a prompt of {prompt} tokens holds a whole block"
    );
    assert_eq!(cached(&second["usage"]), Some(reused), "{second}");

    let mut stream = send_streamed(&router, post_json("/v1/chat/completions", &body(true))).await;
    let mut text = String::new();
    while let Some(frame) = stream.next_frame().await {
        text.push_str(std::str::from_utf8(&frame).unwrap());
    }
    let usage: Vec<serde_json::Value> = sse_documents(&text)
        .into_iter()
        .filter_map(|document| document.get("usage").cloned())
        .collect();
    let [usage] = &usage[..] else {
        panic!("one usage chunk: {text}");
    };
    assert_eq!(cached(usage), Some(reused), "{text}");
    engine.shutdown().await.unwrap();
}

#[tokio::test]
async fn requests_are_recorded_under_the_scheduler_that_served_each() {
    let engine = Arc::new(engine_of(
        crate::test_support::CHAT,
        testkit::launch("core-metrics-model", 2),
        Fixture::new(text_fake),
    ));
    let router = router(Arc::clone(&engine));

    let request = chat_request(3, &[], false);
    let ((first, _), (second, _)) =
        futures::join!(chat(&router, &request), chat(&router, &request));
    assert_eq!(first, axum::http::StatusCode::OK);
    assert_eq!(second, axum::http::StatusCode::OK);

    for scheduler in 0..2 {
        assert_eq!(
            finished(&engine, scheduler, "length").await,
            1.0,
            "scheduler {scheduler}"
        );
    }
    engine.shutdown().await.unwrap();
}

#[tokio::test]
async fn disconnected_request_is_recorded_as_aborted_without_token_usage() {
    let engine = Arc::new(letter_engine("disconnect-metrics-model", |fake| fake));
    let router = router(Arc::clone(&engine));

    let mut stream = send_streamed(
        &router,
        post_json("/v1/chat/completions", &chat_request(1_000, &[], true)),
    )
    .await;
    loop {
        let frame = stream.next_frame().await.expect("the stream goes on");
        if std::str::from_utf8(&frame).is_ok_and(|frame| frame.contains(r#""content":"a"#)) {
            break;
        }
    }
    drop(stream);

    while finished(&engine, 0, "abort").await < 1.0 {
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    assert_eq!(probed(&engine, "time_to_first_token_seconds", 1).await.0, 1);
    assert_eq!(probed_total(&engine, "generation_tokens_total").await, 0.0);
    assert_eq!(probed(&engine, "request_generation_tokens", 0).await.0, 0);
    engine.shutdown().await.unwrap();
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

#[tokio::test]
async fn a_pipeline_differs_by_a_part_file_either_side_holds_alone() {
    let processors = crate::api::test_support::processors();
    let checkpoint = |files: &[(&str, &str)]| {
        let directory = tempfile::tempdir().unwrap();
        std::fs::write(
            directory
                .path()
                .join(scheduling::processing::RootFile::ModularIndex.name()),
            r#"{"_class_name": "TestVideoPipeline"}"#,
        )
        .unwrap();
        for (name, text) in files {
            let path = directory.path().join(name);
            std::fs::create_dir_all(path.parent().unwrap()).unwrap();
            std::fs::write(path, text).unwrap();
        }
        directory
    };
    let compare = |served: &tempfile::TempDir, other: &tempfile::TempDir| {
        let processors = Arc::clone(&processors);
        let served = served.path().to_str().unwrap().to_owned();
        let other = other.path().to_str().unwrap().to_owned();
        async move { same_processing(&processors, &served, &other).await }
    };

    let processor = ("processor/preprocessor_config.json", "{}");
    let served = checkpoint(&[processor, ("scheduler/config.json", "{}")]);
    let same = checkpoint(&[processor, ("scheduler/config.json", "{\"steps\": 8}")]);
    compare(&served, &same)
        .await
        .expect("an undeclared part decides nothing");

    let more = checkpoint(&[processor, ("processor/extra.json", "{}")]);
    for (from, to) in [(&served, &more), (&more, &served)] {
        let error = compare(from, to)
            .await
            .expect_err("a file one side holds alone");
        assert!(error.contains("processor/extra.json"), "{error}");
    }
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

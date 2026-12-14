use super::*;

/// A daemon's hot restart hands its job records to the next image: a completed job keeps
/// its record and its video, which crosses by its shared memory's descriptor, and a running
/// job, stopped at an event boundary, is taken over where it stopped on the engine that
/// computes it, without being cancelled there, and completes in the next image, where its
/// record goes on summing the durations its request reports.
#[tokio::test(flavor = "multi_thread")]
async fn a_job_survives_the_daemons_exec() {
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::time::Duration;

    use proto::request::wire::{self as wire, JobStatus};
    use proto::request::{Event, FinishReason};

    use crate::leader::jobs::{resume, unix_now};
    use crate::test_support::{Arrival, SERVED_MODEL, leader_over, scripted_client, video_jobs};

    let finished = || Event::Finished {
        reason: FinishReason::Completed,
        stop_reason: None,
        prompt_tokens: 4,
        completion_tokens: 0,
    };
    // Each report states two seconds of denoising after half a second waiting for admission.
    let progress = |completed_steps| Event::MediaProgress {
        phase: "denoising".to_owned(),
        completed_steps,
        elapsed: Some(proto::request::Elapsed {
            queued_s: 0.5,
            phase_s: 2.0,
        }),
    };
    let kept_video = vec![3_u8; 5000];
    let made_video = vec![9_u8; 7000];

    // The engine as this image reaches it: the first job completes, the second runs on.
    let submitted = AtomicUsize::new(0);
    let first_video = kept_video.clone();
    let (client, before) = scripted_client(1, move |arrival| match arrival {
        Arrival::Submitted(_) if submitted.fetch_add(1, Ordering::Relaxed) == 0 => {
            vec![video_jobs::artifact(first_video.clone()), finished()]
        }
        Arrival::Submitted(_) => vec![progress(3)],
        Arrival::TakenOver(_) => Vec::new(),
    });
    let leader = Arc::new(leader_over(SERVED_MODEL.to_owned(), vec![Arc::new(client)]));
    let limits = leader.server_config().video_jobs;
    let create = || wire::JobCreate {
        task: Some(wire::ComputeTask {
            request: video_jobs::request().encode_wire(),
            ..Default::default()
        }),
        record: Some(wire::JobRecord {
            total_steps: video_jobs::TOTAL_STEPS,
            ..Default::default()
        }),
    };
    let until = |id: String, holds: fn(&wire::JobRecord) -> bool, jobs| async move {
        let jobs: Arc<crate::leader::jobs::Jobs> = jobs;
        let deadline = tokio::time::Instant::now() + Duration::from_secs(10);
        loop {
            let record = jobs.retrieve(&id, unix_now()).unwrap();
            if holds(&record) {
                return record;
            }
            assert!(tokio::time::Instant::now() < deadline, "{record:?}");
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    };
    let now = unix_now();
    let kept = crate::node::responses::create_job(&leader, create(), &[], &limits, now)
        .await
        .unwrap();
    let completed = until(
        kept.id.clone(),
        |record| record.status == JobStatus::Completed as i32,
        Arc::clone(leader.jobs()),
    )
    .await;
    let running = crate::node::responses::create_job(&leader, create(), &[], &limits, now)
        .await
        .unwrap();
    until(
        running.id.clone(),
        |record| record.completed_steps == 3,
        Arc::clone(leader.jobs()),
    )
    .await;

    // The exec's pause, and the records as the checkpoint carries them (both descriptor-backed
    // in-place succession and inline-byte cross-host switchover use `JobSnapshot`).
    let saved = leader.jobs().save().await;
    let inline = save_jobs(saved.clone(), None).unwrap();
    let inline_encoded = service::msgpack::encode(&inline).unwrap();
    let inline_decoded: Vec<JobSnapshot> = service::msgpack::decode(&inline_encoded).unwrap();
    let inline_restored = restore_jobs(inline_decoded, None).unwrap();
    assert_eq!(inline_restored.len(), saved.len());
    let inline_kept = inline_restored
        .iter()
        .find(|job| job.record.id == kept.id)
        .expect("kept job restored inline");
    assert_eq!(
        inline_kept.media.as_ref().unwrap().bytes.bytes(),
        &kept_video[..]
    );

    let mut fds = FdTable::new();
    let checkpointed = save_jobs(saved, Some(&mut fds)).unwrap();
    let encoded = service::msgpack::encode(&checkpointed).unwrap();
    drop(leader);
    let checkpointed: Vec<JobSnapshot> = service::msgpack::decode(&encoded).unwrap();

    // A descriptor-backed snapshot cannot be restored without an `FdTable`.
    let missing_table: Vec<JobSnapshot> = service::msgpack::decode(&encoded).unwrap();
    assert!(
        restore_jobs(missing_table, None).is_err(),
        "descriptor-backed job media must fail cleanly when no FdTable is supplied"
    );

    // The next image reaches the same engine, which continues the running request.
    let rest = made_video.clone();
    let (client, after) = scripted_client(1, move |arrival| match arrival {
        Arrival::TakenOver(_) => vec![
            progress(video_jobs::TOTAL_STEPS),
            video_jobs::artifact(rest.clone()),
            finished(),
        ],
        Arrival::Submitted(_) => Vec::new(),
    });
    let next = Arc::new(leader_over(SERVED_MODEL.to_owned(), vec![Arc::new(client)]));
    let jobs = restore_jobs(checkpointed, Some(&mut fds)).unwrap();
    next.jobs().restore(jobs, &limits, unix_now());
    resume(&next);

    let (record, media) = next.jobs().content(&kept.id, unix_now()).unwrap();
    assert_eq!(record, completed);
    assert_eq!(media.bytes.bytes(), &kept_video[..]);

    let done = until(
        running.id.clone(),
        |record| record.status == JobStatus::Completed as i32,
        Arc::clone(next.jobs()),
    )
    .await;
    assert_eq!(done.created_at, running.created_at);
    assert_eq!(done.completed_steps, video_jobs::TOTAL_STEPS);
    // One report before the exec and one after it.
    assert_eq!(done.inference_time_s, Some(4.0));
    assert_eq!(done.stage_durations["denoising"], 4.0);
    assert_eq!(done.stage_durations["queued"], 1.0);
    let (_, media) = next.jobs().content(&running.id, unix_now()).unwrap();
    assert_eq!(media.bytes.bytes(), &made_video[..]);

    let took_over = after
        .commands
        .try_iter()
        .any(|command| matches!(command.kind, Some(wire::command::Kind::Takeover(_))));
    assert!(
        took_over,
        "the next image takes the running request's stream over"
    );
    let cancelled = before
        .commands
        .try_iter()
        .any(|command| matches!(command.kind, Some(wire::command::Kind::Cancel(_))));
    assert!(
        !cancelled,
        "the handed request is not cancelled on its engine"
    );
}

#[test]
fn an_update_report_crosses_the_checkpoint() {
    use proto::admin::{ChangeForm, Stage, UpdateReport};

    let report = UpdateReport {
        change: ChangeForm::Epoch,
        update: 3,
        phase: Stage::Trial,
        epoch: 2,
        rollback: false,
        switch_ms: Some(1_234),
        trial_s: Some(4.5),
        deadline_s: None,
        failure: None,
        uncompared: Vec::new(),
        claim_failed: None,
        generation: None,
        unserved: vec!["launch generation 4: the engine did not start again".to_owned()],
        on_target: vec![
            "launch generation 5: the engine did not start again; the target engines of launch \
             generations 7 serve its replica"
                .to_owned(),
        ],
        storage_kept: vec!["epoch 1: the stop was not proven".to_owned()],
        publish_failed: vec!["host-1: no claim of the deployment".to_owned()],
        epoch_form: None,
        trial: None,
        transfers: None,
        opens: 2,
        calibration_rows: Some(3),
        calibration_placements: Some(4),
    };
    let encoded = service::msgpack::encode(&report).expect("the report encodes");
    let decoded: UpdateReport = service::msgpack::decode(&encoded).expect("the report decodes");
    assert_eq!(decoded, report);
}

#[test]
fn an_adopted_epoch_records_the_build_it_serves_and_the_generation_it_runs_at() {
    let options = crate::test_support::default_config();
    let earlier = "1.0.0+0123456789abcdef";
    let served = crate::config::engine_config(&options).expect("the configuration resolves");
    let (record, process) = adopted_epoch(
        7,
        (12, Some(14), Some(earlier)),
        Some(4321),
        (&options, &served),
    )
    .expect("the configuration resolves");
    assert_eq!(record.engine_config.executable, earlier);
    assert_eq!(process.build, earlier);
    assert_eq!(record.status, hlse_core::updater::EpochRecordState::Serving);
    assert_eq!(record.generation, None);
    assert_eq!(process.generation, 12);
    assert_eq!(process.pid, Some(4321));
    assert_eq!(process.interface, Some(14));
}

#[test]
fn format_v8_rejects_v7_switchover_and_missing_previous_build() {
    assert_eq!(FORMATS, service::Versions::new(8, 8));
    assert!(!FORMATS.speaks(7), "format 7 must be rejected by format 8");

    let payload = SwitchoverPayload {
        format: 7,
        deployment: "demo".to_owned(),
        revision: 1,
        elapsed_s: 0.0,
        config: String::new(),
        stated: Vec::new(),
        api_key: None,
        revisions: crate::package::revision::ExportedRevisions {
            current: Some(1),
            revisions: Vec::new(),
        },
        replicas: Vec::new(),
        adapters: std::collections::BTreeMap::new(),
        admissions_paused: false,
        jobs: Vec::new(),
        peer_secret: None,
        spoken: Vec::new(),
        highest_epoch: 0,
        launches: Vec::new(),
        retire: Vec::new(),
        held: Vec::new(),
        policy_states: Vec::new(),
        replay: None,
    };
    let encoded = encode_switchover(&payload).expect("payload encodes");
    let err = decode_and_validate_switchover(&encoded, "demo", "h0")
        .expect_err("format 7 switchover must be rejected");
    assert!(
        err.to_string().contains("format 7"),
        "expected format mismatch error, got: {err:#}"
    );

    let snapshot = PreviousSnapshot {
        image: 0,
        sysroot: Named::Unset,
        build: "2.0.0+0123456789abcdef".to_owned(),
    };
    let mut value = serde_json::to_value(&snapshot).unwrap();
    value.as_object_mut().unwrap().remove("build");
    assert!(
        serde_json::from_value::<PreviousSnapshot>(value).is_err(),
        "PreviousSnapshot without required build tag must be rejected"
    );
}

#[test]
fn stream_snapshot_roundtrips_single_and_multi_choice_uniformly() {
    use crate::leader::wal::{RecoveryCursor, RequestCheckpoint};
    use crate::node::choices::ChoiceSnapshot;

    let single = StreamSnapshot {
        conn_id: 11,
        arrival: 1_700_000_000,
        session: b"sess-1".to_vec(),
        streamed: true,
        return_logprobs: false,
        buffered_events: Vec::new(),
        choices: vec![ChoiceSnapshot {
            replica: 0,
            engine_request: 42,
            consumed: 5,
            record: Some(b"rec-0".to_vec()),
            ended: false,
            continuity: RequestCheckpoint {
                scheduled: Some(true),
                recovery: Some(RecoveryCursor {
                    highest_emitted_epoch: Some(2),
                    untrusted_epoch: Some(2),
                    terminated_reason: None,
                }),
                ..RequestCheckpoint::default()
            },
        }],
    };
    let single_bytes = service::msgpack::encode(&single).expect("encode single-choice snapshot");
    let single_back: StreamSnapshot =
        service::msgpack::decode_lenient(&single_bytes).expect("decode single-choice snapshot");
    assert_eq!(single_back.choices.len(), 1);
    assert_eq!(single_back.choices[0].engine_request, 42);
    assert_eq!(single_back.choices[0].consumed, 5);
    assert_eq!(
        single_back.choices[0].record.as_deref(),
        Some(&b"rec-0"[..])
    );
    assert!(!single_back.choices[0].ended);
    assert_eq!(
        single_back.choices[0].continuity.recovery,
        Some(RecoveryCursor {
            highest_emitted_epoch: Some(2),
            untrusted_epoch: Some(2),
            terminated_reason: None,
        })
    );

    let multi = StreamSnapshot {
        conn_id: 12,
        arrival: 1_700_000_100,
        session: b"sess-2".to_vec(),
        streamed: false,
        return_logprobs: true,
        buffered_events: vec![b"ev-0".to_vec()],
        choices: vec![
            ChoiceSnapshot {
                replica: 0,
                ended: true,
                ..ChoiceSnapshot::default()
            },
            ChoiceSnapshot {
                replica: 1,
                engine_request: 99,
                consumed: 12,
                record: Some(b"rec-1".to_vec()),
                ended: false,
                continuity: RequestCheckpoint {
                    counted: 1,
                    ..RequestCheckpoint::default()
                },
            },
        ],
    };
    let multi_bytes = service::msgpack::encode(&multi).expect("encode multi-choice snapshot");
    let multi_back: StreamSnapshot =
        service::msgpack::decode_lenient(&multi_bytes).expect("decode multi-choice snapshot");
    assert_eq!(multi_back.choices.len(), 2);
    assert!(multi_back.choices[0].ended);
    assert!(!multi_back.choices[1].ended);
    assert_eq!(multi_back.choices[1].replica, 1);
    assert_eq!(multi_back.choices[1].engine_request, 99);
    assert_eq!(multi_back.choices[1].continuity.counted, 1);
}

#[test]
fn next_roundtrips_directly_through_msgpack() {
    for next in [
        Next::Serve,
        Next::Converge(Change {
            revision: 7,
            force: true,
        }),
        Next::Apply(Submitted {
            address: "/tmp/pkg".to_owned(),
            force: false,
        }),
    ] {
        let encoded = service::msgpack::encode(&next).expect("Next encodes");
        let decoded: Next = service::msgpack::decode(&encoded).expect("Next decodes");
        assert_eq!(decoded, next);
    }
}

#[tokio::test]
async fn connections_snapshot_msgpack_does_not_duplicate_buffered_socket_bytes() {
    use tokio::io::AsyncWriteExt as _;
    use tokio::net::UnixStream;
    use tokio_util::either::Either;

    let (server_sock, mut client_sock) = UnixStream::pair().unwrap();
    let shutdown = CancellationToken::new();
    // No consumer is set, so the payload stays unread for the checkpoint.
    let manager = ConnectionManager::new(128 * 1024);
    manager
        .accept_stream_on(
            crate::connections::CLIENT_LISTENER,
            Either::Right(server_sock),
            shutdown.clone(),
        )
        .unwrap();

    let payload = vec![b'A'; 16 * 1024];
    client_sock.write_all(&payload).await.unwrap();
    tokio::time::sleep(std::time::Duration::from_millis(40)).await;

    // An exec stops the listeners' intake and the handler calls before its checkpoint.
    let stopped = manager.stop_accepting().await;
    let mut fds = FdTable::new();
    let (connections_snapshot, held) = manager.checkpoint(&stopped, &mut fds).await.unwrap();
    shutdown.cancel();
    // The exec replaces this image: nothing it held is given back.
    let _replaced = std::mem::ManuallyDrop::new((held, stopped));

    let encoded = service::msgpack::encode(&connections_snapshot)
        .expect("ConnectionsSnapshot encodes cleanly");
    assert!(
        encoded.len() < payload.len(),
        "encoded ConnectionsSnapshot ({} B) must not duplicate {} B of rx_memfd payload",
        encoded.len(),
        payload.len()
    );
    let decoded: ConnectionsSnapshot = service::msgpack::decode(&encoded).unwrap();
    let next_shutdown = CancellationToken::new();
    let resumed = ConnectionManager::restore(decoded, &mut fds, next_shutdown.clone()).unwrap();
    assert_eq!(resumed.open_count(), 1);
    next_shutdown.cancel();
}

/// Growing a single-node deployment into a multi-node deployment renames the adopted
/// single-node launch's host, engine_host, and worker-group rank hosts to the leader's
/// `hosts[0]` entry so subsequent updates find the serving engine's ranks.
#[test]
fn a_single_node_launch_renames_its_host_when_growing_to_several_nodes() {
    let mut config = crate::test_support::default_config();
    config.placement.engine_host = Some("rank-0".to_owned());
    let engine_config = crate::config::engine_config(&config).unwrap();
    let mut served = proto::config::EngineArgs::new(engine_config.clone());
    served.host = "rank-0".to_owned();

    let hosts = vec!["10.0.0.1".to_owned(), "10.0.0.2".to_owned()];

    rename_single_node_launch(&mut served, &hosts, "10.0.0.1");
    assert_eq!(served.host, "10.0.0.1");
    assert_eq!(served.engine_config.parallel.engine_host, "10.0.0.1");
    let placed = crate::engine::control::world_hosts(&served.engine_config).unwrap();
    assert_eq!(placed.len(), 1);
    assert_eq!(placed[0].host, "10.0.0.1");

    // `epoch_launches` stores `EngineArgs::new(...)` with `host == ""`; only `engine_host`
    // and the worker-group ranks carry the old local hostname.
    let mut unplaced = proto::config::EngineArgs::new(engine_config);
    assert!(unplaced.host.is_empty());
    rename_single_node_launch(&mut unplaced, &hosts, "10.0.0.1");
    assert_eq!(unplaced.engine_config.parallel.engine_host, "10.0.0.1");
    let placed = crate::engine::control::world_hosts(&unplaced.engine_config).unwrap();
    assert_eq!(placed.len(), 1);
    assert_eq!(placed[0].host, "10.0.0.1");

    // A launch already placed on a joined member host must not be rewritten to the leader.
    let mut member_cfg = crate::test_support::default_config();
    member_cfg.placement.engine_host = Some("10.0.0.2".to_owned());
    let mut on_member =
        proto::config::EngineArgs::new(crate::config::engine_config(&member_cfg).unwrap());
    rename_single_node_launch(&mut on_member, &hosts, "10.0.0.1");
    assert_eq!(on_member.engine_config.parallel.engine_host, "10.0.0.2");
    let placed = crate::engine::control::world_hosts(&on_member.engine_config).unwrap();
    assert_eq!(placed.len(), 1);
    assert_eq!(placed[0].host, "10.0.0.2");
}

#[test]
fn adopted_processes_preserves_and_self_heals_member_hosted_replicas() {
    let mut member_cfg = crate::test_support::default_config();
    member_cfg.placement.hosts = vec!["10.0.0.1".to_owned(), "10.0.0.2".to_owned()];
    member_cfg.placement.engine_host = Some("10.0.0.2".to_owned());
    let served = proto::config::EngineArgs::new(crate::config::engine_config(&member_cfg).unwrap());

    // Serialized member host is preserved.
    assert_eq!(
        resolved_adopted_processes(&[("10.0.0.2".to_owned(), 7)], 7, &served, "10.0.0.1"),
        vec![("10.0.0.2".to_owned(), 7)]
    );
    // Older handoff without `processes` derives the member host from `served.engine_config`.
    assert_eq!(
        resolved_adopted_processes(&[], 7, &served, "10.0.0.1"),
        vec![("10.0.0.2".to_owned(), 7)]
    );
    // A prior exec that mistagged a member-hosted replica as the leader self-heals.
    assert_eq!(
        resolved_adopted_processes(&[("10.0.0.1".to_owned(), 7)], 7, &served, "10.0.0.1"),
        vec![("10.0.0.2".to_owned(), 7)]
    );
}

/// Planned cross-host switchover carries the monotonic `highest_epoch` watermark while
/// accepting pre-fix payloads that omitted the field (defaulting to `0`).
#[test]
fn switchover_payload_preserves_highest_epoch_and_defaults_for_pre_fix_images() {
    let mut config = crate::test_support::default_config();
    config.checkpoint.model = Some("org/model".to_owned());
    config.placement.hosts = vec!["10.0.0.2".to_owned()];
    let payload = SwitchoverPayload {
        format: FORMATS.newest(),
        deployment: "model".to_owned(),
        revision: 9,
        elapsed_s: 1.5,
        config: crate::config::printed(&config).unwrap(),
        stated: Vec::new(),
        api_key: None,
        revisions: crate::package::revision::ExportedRevisions {
            current: None,
            revisions: Vec::new(),
        },
        replicas: Vec::new(),
        adapters: std::collections::BTreeMap::new(),
        admissions_paused: false,
        jobs: Vec::new(),
        peer_secret: None,
        spoken: Vec::new(),
        highest_epoch: 7,
        launches: Vec::new(),
        retire: Vec::new(),
        held: Vec::new(),
        policy_states: Vec::new(),
        replay: None,
    };
    let encoded = encode_switchover(&payload).unwrap();
    let (decoded, _) = decode_and_validate_switchover(&encoded, "model", "10.0.0.2").unwrap();
    assert_eq!(decoded.highest_epoch, 7);

    // Encode a payload without `highest_epoch` to simulate a pre-fix leader image.
    #[derive(Serialize)]
    struct PreFixSwitchoverPayload {
        format: u32,
        deployment: String,
        revision: u64,
        elapsed_s: f64,
        config: String,
        stated: Vec<String>,
        api_key: Option<String>,
        revisions: crate::package::revision::ExportedRevisions,
        replicas: Vec<ReplicaSnapshot>,
        adapters: std::collections::BTreeMap<String, Adapter>,
        admissions_paused: bool,
        jobs: Vec<JobSnapshot>,
        peer_secret: Option<[u8; 32]>,
        spoken: Vec<u32>,
    }
    let pre_fix = service::msgpack::encode(&PreFixSwitchoverPayload {
        format: payload.format,
        deployment: payload.deployment,
        revision: payload.revision,
        elapsed_s: payload.elapsed_s,
        config: payload.config,
        stated: payload.stated,
        api_key: payload.api_key,
        revisions: payload.revisions,
        replicas: payload.replicas,
        adapters: payload.adapters,
        admissions_paused: payload.admissions_paused,
        jobs: payload.jobs,
        peer_secret: payload.peer_secret,
        spoken: payload.spoken,
    })
    .unwrap();
    let (decoded_old, _) = decode_and_validate_switchover(&pre_fix, "model", "10.0.0.2").unwrap();
    assert_eq!(decoded_old.highest_epoch, 0);
    assert!(decoded_old.policy_states.is_empty());
    assert!(decoded_old.retire.is_empty() && decoded_old.held.is_empty());
}

/// Both in-place daemon exec (`ServingState`) and cross-host leader switchover
/// (`SwitchoverPayload`) preserve `Checkpointable` policy soft states across all four policy
/// interfaces (`Schedule`, `Allocator`, `KvConnector`, `Controller`).
#[test]
fn checkpoint_and_switchover_preserve_all_four_policy_interfaces() {
    let policy_states = vec![
        proto::config::PolicyState {
            interface: "Allocator".to_owned(),
            key: "allocator".to_owned(),
            state: b"alloc-state".to_vec(),
        },
        proto::config::PolicyState {
            interface: "Controller".to_owned(),
            key: "layout".to_owned(),
            state: b"layout-state".to_vec(),
        },
        proto::config::PolicyState {
            interface: "KvConnector".to_owned(),
            key: "kv".to_owned(),
            state: b"kv-state".to_vec(),
        },
        proto::config::PolicyState {
            interface: "Schedule".to_owned(),
            key: "schedule".to_owned(),
            state: b"sched-state".to_vec(),
        },
    ];

    // The previous leader's replay ring: one batch of two concurrent requests.
    let previous = crate::leader::replay_buffer::ReplayBuffer::default();
    previous.record_batch(
        (1..=2_u64)
            .map(|request| proto::replay::ReplayRow {
                request_id: request,
                prefix_tokens: vec![1, 2, 3],
                step_tokens: vec![4],
                followup_tokens: Vec::new(),
                seed: Some(request),
                kind: proto::replay::ReplayKind::Decode,
                has_multimodal: false,
            })
            .collect(),
    );
    let saved = previous.save();
    let saved_batches = saved.batches();

    // 1. Cross-host leader switchover (`SwitchoverPayload`).
    let mut config = crate::test_support::default_config();
    config.checkpoint.model = Some("org/model".to_owned());
    config.placement.hosts = vec!["10.0.0.2".to_owned()];
    config.engine.mem_fraction_static = Some(0.7);
    let payload = SwitchoverPayload {
        format: FORMATS.newest(),
        deployment: "model".to_owned(),
        revision: 3,
        elapsed_s: 0.5,
        config: crate::config::printed(&config).unwrap(),
        stated: Vec::new(),
        api_key: None,
        revisions: crate::package::revision::ExportedRevisions {
            current: None,
            revisions: Vec::new(),
        },
        replicas: Vec::new(),
        adapters: std::collections::BTreeMap::new(),
        admissions_paused: false,
        jobs: Vec::new(),
        peer_secret: None,
        spoken: Vec::new(),
        highest_epoch: 2,
        launches: Vec::new(),
        retire: Vec::new(),
        held: Vec::new(),
        policy_states: policy_states.clone(),
        replay: Some(ReplayBytes {
            batches: saved_batches as u64,
            bytes: service::msgpack::encode(&saved).unwrap(),
        }),
    };
    let encoded = encode_switchover(&payload).unwrap();
    let (decoded, _) = decode_and_validate_switchover(&encoded, "model", "10.0.0.2").unwrap();
    assert_eq!(decoded.policy_states, policy_states);

    // The replay batches the previous leader saved are the batches the next one places.
    let replay = decoded
        .replay
        .expect("the switchover carries the replay batches");
    assert_eq!(replay.batches, saved_batches as u64);
    let next = crate::leader::replay_buffer::ReplayBuffer::default();
    next.reserve(saved_batches);
    let restored: crate::leader::replay_buffer::SavedReplay =
        service::msgpack::decode(&replay.bytes).unwrap();
    assert_eq!(next.restore(restored), saved_batches);
    let filter = proto::replay::ReplayFilter::default();
    assert_eq!(next.snapshot(&filter), previous.snapshot(&filter));

    // 2. In-place daemon exec (`ServingState`).
    let serving = ServingState {
        requests: service::ListenerSnapshot {
            fd: 0,
            endpoint: service::Endpoint::unix("/tmp/requests.sock"),
        },
        replicas: Vec::new(),
        adapters: std::collections::BTreeMap::new(),
        admissions_paused: false,
        highest_epoch: 2,
        launches: Vec::new(),
        retire: vec![3],
        held: vec![(4, 9)],
        policy_states: policy_states.clone(),
        replay: None,
    };
    let encoded_serving = service::msgpack::encode(&serving).unwrap();
    let decoded_serving: ServingState = service::msgpack::decode(&encoded_serving).unwrap();
    assert_eq!(decoded_serving.policy_states, policy_states);
    // The storage awaiting retirement crosses the exec with the policy states.
    assert_eq!(decoded_serving.retire, vec![3]);
    assert_eq!(decoded_serving.held, vec![(4, 9)]);

    // 3. `EngineArgs` JSON round-trip (epoch launches).
    let mut args = proto::config::EngineArgs::new(crate::config::engine_config(&config).unwrap());
    args.policy_states = policy_states.clone();
    let json = serde_json::to_string(&args).unwrap();
    let decoded_args: proto::config::EngineArgs = serde_json::from_str(&json).unwrap();
    assert_eq!(decoded_args.policy_states, policy_states);
}

/// The map field `name` of the map `value`.
fn field<'a>(value: &'a mut serde_json::Value, name: &str) -> &'a mut serde_json::Value {
    value
        .get_mut(name)
        .unwrap_or_else(|| panic!("no field `{name}`"))
}

/// Adds the field `name` to the map `value`.
fn add_field(value: &mut serde_json::Value, name: &str, added: serde_json::Value) {
    let serde_json::Value::Object(entries) = value else {
        panic!("{value:?} is no map");
    };
    entries.insert(name.to_owned(), added);
}

/// A replica's handoff that a previous image wrote with configuration fields this image's types
/// no longer have, in the replica, its launch and its engine's configuration, reads as the replica
/// it hands over, and so does the configuration that image printed with an option this image no
/// longer has. A package's options, which a user states, are still read strictly.
#[test]
fn a_checkpoint_with_configuration_this_image_lacks_reads_as_what_it_captured() {
    let served = proto::config::EngineArgs::new(
        crate::config::engine_config(&crate::test_support::default_config()).unwrap(),
    );
    let replica = ReplicaSnapshot {
        control: None,
        peer_controls: Vec::new(),
        engine: 3,
        next_engine: 4,
        processes: Vec::new(),
        served: served.clone(),
        config: "model = \"m\"\n".to_owned(),
        paused: false,
        asleep: true,
        sleep_paused: false,
        unavailable: Vec::new(),
        relaunch: false,
    };
    let mut written: serde_json::Value =
        service::msgpack::decode(&service::msgpack::encode(&replica).unwrap()).unwrap();
    add_field(&mut written, "removed", serde_json::Value::Bool(true));
    let launch = field(&mut written, "served");
    add_field(launch, "removed", serde_json::json!(1));
    let engine = field(launch, "engine_config");
    add_field(engine, "latent_page_bytes", serde_json::json!(1_u64 << 20));
    let written = service::msgpack::encode(&written).unwrap();

    assert!(service::msgpack::decode::<ReplicaSnapshot>(&written).is_err());
    let read: ReplicaSnapshot = service::msgpack::decode_lenient(&written).unwrap();
    assert_eq!(read.served, served);
    assert_eq!((read.engine, read.next_engine, read.asleep), (3, 4, true));

    let printed = "model = \"m\"\nremoved = 1\n[admin_config]\nport = 7\nremoved = 2\n";
    let config = read_config(printed).unwrap();
    assert_eq!(config.checkpoint.model.as_deref(), Some("m"));
    assert_eq!(config.service.admin.port, 7);
    assert!(crate::config::parse(printed).is_err());
}

/// An exec whose replica runs no engine (its epoch failed before the exec) still continues the
/// previous image's launch numbers: the next launch takes the number the checkpoint states next,
/// never one the previous image gave out, whose sessions and regions the Storage Server still
/// keeps.
#[tokio::test]
async fn a_launch_after_an_exec_with_no_engine_takes_no_checkpointed_number() {
    let directory = tempfile::tempdir().unwrap();
    let control = Arc::new(
        EngineControl::new(
            &directory.path().join("requests.sock"),
            service::Endpoint::unix(directory.path().join("processes.sock")).to_string(),
            "host-0".into(),
            "model".into(),
        )
        .unwrap(),
    );
    let served = proto::config::EngineArgs::new(
        crate::config::engine_config(&crate::test_support::default_config()).unwrap(),
    );
    // The previous image launched engines 1 to 5; the epoch of the last one failed, so no engine
    // serves at the exec.
    let replica = ReplicaSnapshot {
        control: None,
        peer_controls: Vec::new(),
        engine: 0,
        next_engine: 6,
        processes: Vec::new(),
        served,
        config: "model = \"m\"\n".to_owned(),
        paused: false,
        asleep: false,
        sleep_paused: false,
        unavailable: Vec::new(),
        relaunch: false,
    };

    let adopted = adopt_replicas(
        &control,
        vec![(replica, crate::engine::control::WorldControls::default())],
        &crate::test_support::default_config(),
        &crate::test_support::recorder(),
    )
    .await
    .unwrap();

    assert_eq!(adopted.len(), 1);
    assert_eq!(control.launch_number(), 6);
}

/// A replica checkpointed with no engine and its relaunch stated (its engine was lost, its end
/// proven, after the previous image decided a rollback) starts its engine once this image
/// serves, at the launch number the checkpoint states next.
#[tokio::test(flavor = "multi_thread")]
async fn a_replica_whose_engine_was_lost_after_a_rollback_starts_in_the_image_that_serves() {
    let supervision = crate::test_support::Supervision::serve(|_| Ok(()));
    let directory = tempfile::tempdir().unwrap();
    let mut config = crate::test_support::default_config();
    config.checkpoint.model = Some("m".to_owned());
    let control = Arc::new(
        EngineControl::new(
            &directory.path().join("requests.sock"),
            supervision.endpoint.to_string(),
            crate::config::leader_host(&config),
            crate::test_support::unique_deployment(),
        )
        .unwrap(),
    );
    let served = proto::config::EngineArgs::new(crate::config::engine_config(&config).unwrap());
    let replica = ReplicaSnapshot {
        control: None,
        peer_controls: Vec::new(),
        engine: 0,
        next_engine: 6,
        processes: Vec::new(),
        served,
        config: "model = \"m\"\n".to_owned(),
        paused: false,
        asleep: false,
        sleep_paused: false,
        unavailable: Vec::new(),
        relaunch: true,
    };
    let recorder = crate::test_support::recorder();
    let adopted = adopt_replicas(
        &control,
        vec![(replica, crate::engine::control::WorldControls::default())],
        &config,
        &recorder,
    )
    .await
    .unwrap();
    let (updates, epochs) = crate::test_support::test_updater_with_epochs();

    let _leader = build_adopted_leader(
        &config,
        &control,
        adopted,
        &std::collections::BTreeMap::new(),
        updates,
        &epochs,
        &recorder,
        Vec::new(),
        std::collections::BTreeMap::new(),
        false,
        true,
    )
    .unwrap();

    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
    while supervision.spawns().is_empty() {
        assert!(
            std::time::Instant::now() < deadline,
            "no engine started for the replica"
        );
        tokio::time::sleep(std::time::Duration::from_millis(20)).await;
    }
    assert_eq!(supervision.spawns(), vec![6]);
}

/// The client listener moves to the address the options the successor serves with state while
/// it checks the proposal, before it takes any descriptor: the address the predecessor hands
/// over binds nothing, an address another socket holds fails, which refuses the succession, so
/// the predecessor goes on serving where it was, and an address no socket holds is bound.
#[tokio::test]
async fn a_client_address_that_cannot_be_bound_refuses_the_succession() {
    let bound_at = AdminConfig {
        host: "127.0.0.1".to_owned(),
        port: 1,
        ..AdminConfig::default()
    };
    let at_port = |port: u16| {
        read_config(&format!(
            "model = \"m\"\n[admin_config]\nhost = \"127.0.0.1\"\nport = {port}\n"
        ))
        .unwrap()
    };

    let unmoved = bind_moved_client_listener(&bound_at, &at_port(1))
        .await
        .unwrap();
    assert!(unmoved.is_none());

    // A port this test holds for its whole length, so no other socket of the host frees or takes
    // it meanwhile.
    let held = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let held_port = held.local_addr().unwrap().port();
    let Err(refused) = bind_moved_client_listener(&bound_at, &at_port(held_port)).await else {
        panic!("a port another socket holds is bound");
    };
    assert!(
        format!("{refused:#}").contains("binding the client listener"),
        "{refused:#}"
    );

    // A Unix socket in a directory of this test's own, which no other socket can hold.
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("client.sock");
    let at_path = read_config(&format!(
        "model = \"m\"\n[admin_config]\nuds = {:?}\n",
        path.to_str().unwrap()
    ))
    .unwrap();
    let moved = bind_moved_client_listener(&bound_at, &at_path)
        .await
        .unwrap()
        .expect("a moved address is bound");
    assert_eq!(moved.endpoint().unwrap(), service::Endpoint::unix(&path));
    drop(held);
}

/// A successor is named by the executable it runs: the program name it is started with is the
/// path the image's descriptor was opened at, whatever this process was started from.
#[test]
fn a_successor_is_named_by_the_image_it_runs() {
    let directory = tempfile::tempdir().expect("a directory");
    let path = directory.path().join("hlse");
    std::fs::write(&path, b"image").expect("an image");
    let image = OwnedFd::from(std::fs::File::open(&path).expect("the image's descriptor"));

    let name = image_name(&image).expect("the image's name");

    assert_eq!(std::path::Path::new(&name), path.as_path());
    assert_ne!(Some(name), std::env::args_os().next());

    // A copy of an image resident in memory, which a successor runs from, is named by the path
    // the image was installed at.
    let installed = std::path::Path::new("/bin/true");
    let resident = service::image::resident(installed).expect("a resident copy");
    let name = image_name(&resident).expect("the resident copy's name");
    assert_eq!(std::path::Path::new(&name), installed);
}

use super::*;

/// A daemon's hot restart hands its job records to the next image: a completed job keeps
/// its record and its video, which crosses by its shared memory's descriptor, and a running
/// job, stopped at an event boundary, is taken over where it stopped on the engine that
/// computes it, without being cancelled there, and completes in the next image.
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
    let progress = |completed_steps| Event::MediaProgress {
        phase: "denoising".to_owned(),
        completed_steps,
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

    // The exec's pause, and the records as the handoff carries them.
    let mut descriptors = Descriptors::default();
    let handed = hand_jobs(leader.jobs().save().await, &mut descriptors).unwrap();
    let encoded = service::msgpack::encode(&handed).unwrap();
    drop(leader);
    let handed: Vec<JobHandoff> = service::msgpack::decode(&encoded).unwrap();
    let mut taken = descriptors.0;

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
    let jobs = taken_jobs(handed, &mut taken).unwrap();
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
fn an_update_report_crosses_the_handoff() {
    use proto::admin::{ChangeForm, Phase, UpdateReport};

    let report = UpdateReport {
        change: ChangeForm::Epoch,
        update: 3,
        phase: Phase::Trial,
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
    };
    let encoded = service::msgpack::encode(&report).expect("the report encodes");
    let decoded: UpdateReport = service::msgpack::decode(&encoded).expect("the report decodes");
    assert_eq!(decoded, report);
}

#[test]
fn an_adopted_epoch_records_the_build_it_serves_and_the_generation_it_runs_at() {
    let options = Config::default();
    let earlier = "1.0.0+0123456789abcdef";
    let served = crate::config::engine_config(&options).expect("the configuration resolves");
    let (record, process) = adopted_epoch(
        7,
        (12, Some(14), Some(earlier)),
        Some(4321),
        (&options, &served),
    )
    .expect("the configuration resolves");
    assert_eq!(record.config.executable, earlier);
    assert_eq!(process.build, earlier);
    assert_eq!(record.status, proto::admin::EpochState::Serving);
    assert_eq!(record.generation, None);
    assert_eq!(process.generation, 12);
    assert_eq!(process.pid, Some(4321));
    assert_eq!(process.interface, Some(14));
}

#[test]
fn inferred_previous_build_finds_adopted_replica_build_when_handoff_predates_previous_build() {
    let options = Config::default();
    let current = "2.0.0+newbuild00000000";
    let old = "2.0.0+oldbuild00000000";

    let mut old_engine = crate::config::engine_config(&options).expect("config resolves");
    old_engine.executable = old.to_owned();
    let old_replica = ReplicaHandoff {
        control: None,
        peer_controls: Vec::new(),
        engine: 1,
        next_engine: 2,
        processes: Vec::new(),
        served: proto::config::EngineArgs::new(old_engine),
        config: String::new(),
        paused: false,
        asleep: false,
        sleep_paused: false,
        unavailable: Vec::new(),
        relaunch: false,
    };
    assert_eq!(
        inferred_previous_build(&[old_replica], current).as_deref(),
        Some(old)
    );

    let mut current_engine = crate::config::engine_config(&options).expect("config resolves");
    current_engine.executable = current.to_owned();
    let current_replica = ReplicaHandoff {
        control: None,
        peer_controls: Vec::new(),
        engine: 2,
        next_engine: 3,
        processes: Vec::new(),
        served: proto::config::EngineArgs::new(current_engine),
        config: String::new(),
        paused: false,
        asleep: false,
        sleep_paused: false,
        unavailable: Vec::new(),
        relaunch: false,
    };
    assert_eq!(inferred_previous_build(&[current_replica], current), None);
}

/// The next image runs in this image's environment but for the sysroot the exec states: a
/// named directory replaces `HLSE_SYSROOT`, an unset one removes it so the image serves
/// its own sysroot, and none keeps it; the exec's time stamp is the exec's own.
#[test]
fn the_next_image_runs_with_the_sysroot_the_exec_states() {
    let variables = || {
        [
            ("PATH", "/bin"),
            (compile::sysroot::VARIABLE, "/srv/serving"),
            (EXEC_MONO_NS_ENV, "1"),
        ]
        .into_iter()
        .map(|(name, value)| (name.into(), value.into()))
    };
    let values = |pairs: &[std::ffi::OsString], name: &str| -> Vec<String> {
        let prefix = format!("{name}=");
        pairs
            .iter()
            .filter_map(|pair| pair.to_str()?.strip_prefix(&prefix).map(str::to_owned))
            .collect()
    };

    let moved = environment(
        variables(),
        Some(&Named::Path(PathBuf::from("/srv/submitted"))),
    );
    assert_eq!(
        values(&moved, compile::sysroot::VARIABLE),
        ["/srv/submitted"]
    );
    assert_eq!(values(&moved, "PATH"), ["/bin"]);
    assert!(values(&moved, EXEC_MONO_NS_ENV).is_empty());

    let own = environment(variables(), Some(&Named::Unset));
    assert!(values(&own, compile::sysroot::VARIABLE).is_empty());

    let kept = environment(variables(), None);
    assert_eq!(values(&kept, compile::sysroot::VARIABLE), ["/srv/serving"]);
}

#[test]
fn cloexec_guard_restores_cloexec_on_failed_exec() {
    let first = OwnedFd::from(tempfile::tempfile().expect("first file"));
    let second = OwnedFd::from(tempfile::tempfile().expect("second file"));
    {
        let mut guard = CloexecGuard::new();
        guard.inherit(first.as_fd()).expect("clear first");
        guard.inherit(second.as_fd()).expect("clear second");
        assert!(
            !rustix::io::fcntl_getfd(&first)
                .expect("getfd")
                .contains(rustix::io::FdFlags::CLOEXEC)
        );
        assert!(
            !rustix::io::fcntl_getfd(&second)
                .expect("getfd")
                .contains(rustix::io::FdFlags::CLOEXEC)
        );
    }
    assert!(
        rustix::io::fcntl_getfd(&first)
            .expect("getfd")
            .contains(rustix::io::FdFlags::CLOEXEC)
    );
    assert!(
        rustix::io::fcntl_getfd(&second)
            .expect("getfd")
            .contains(rustix::io::FdFlags::CLOEXEC)
    );
}

#[tokio::test]
async fn connections_handoff_msgpack_does_not_duplicate_buffered_socket_bytes() {
    use tokio::io::AsyncWriteExt as _;
    use tokio::net::UnixStream;
    use tokio_util::either::Either;

    let (server_sock, mut client_sock) = UnixStream::pair().unwrap();
    let shutdown = CancellationToken::new();
    // No consumer is set, so the payload stays unread for the handover.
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

    // An exec stops the listeners' intake and the handler calls before its handover.
    let stopped = manager.stop_accepting().await;
    let driving = manager.stop_driving_accepts().await;
    let (connections_handoff, fds, held) = manager.hand_over().await.unwrap();
    shutdown.cancel();
    // The exec replaces this image: nothing it held is given back.
    let _replaced = std::mem::ManuallyDrop::new((held, driving, stopped));

    let encoded =
        service::msgpack::encode(&connections_handoff).expect("ConnectionsHandoff encodes cleanly");
    assert!(
        encoded.len() < payload.len(),
        "encoded ConnectionsHandoff ({} B) must not duplicate {} B of rx_memfd payload",
        encoded.len(),
        payload.len()
    );
    let decoded: ConnectionsHandoff = service::msgpack::decode(&encoded).unwrap();
    let next_shutdown = CancellationToken::new();
    let resumed = ConnectionManager::resume(decoded, fds, next_shutdown.clone()).unwrap();
    assert_eq!(resumed.open_count(), 1);
    next_shutdown.cancel();
}

/// Growing a single-node deployment into a multi-node deployment renames the adopted
/// single-node launch's host, engine_host, and worker-group rank hosts to the leader's
/// `hosts[0]` entry so subsequent updates find the serving engine's ranks.
#[test]
fn a_single_node_launch_renames_its_host_when_growing_to_several_nodes() {
    let config = Config {
        engine_host: Some("rank-0".to_owned()),
        ..Config::default()
    };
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
    let member_cfg = Config {
        engine_host: Some("10.0.0.2".to_owned()),
        ..Config::default()
    };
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
    let member_cfg = Config {
        hosts: vec!["10.0.0.1".to_owned(), "10.0.0.2".to_owned()],
        engine_host: Some("10.0.0.2".to_owned()),
        ..Config::default()
    };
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

/// Planned cross-host handover carries the monotonic `highest_epoch` watermark while
/// accepting pre-fix payloads that omitted the field (defaulting to `0`).
#[test]
fn handover_payload_preserves_highest_epoch_and_defaults_for_pre_fix_images() {
    let config = Config {
        model: Some("org/model".to_owned()),
        hosts: vec!["10.0.0.2".to_owned()],
        ..Config::default()
    };
    let payload = HandoverPayload {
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
    };
    let encoded = encode_handover(&payload).unwrap();
    let (decoded, _) = decode_and_validate_handover(&encoded, "model", "10.0.0.2").unwrap();
    assert_eq!(decoded.highest_epoch, 7);

    // Encode a payload without `highest_epoch` to simulate a pre-fix leader image.
    #[derive(Serialize)]
    struct PreFixHandoverPayload {
        format: u32,
        deployment: String,
        revision: u64,
        elapsed_s: f64,
        config: String,
        stated: Vec<String>,
        api_key: Option<String>,
        revisions: crate::package::revision::ExportedRevisions,
        replicas: Vec<HandoverReplica>,
        adapters: std::collections::BTreeMap<String, Adapter>,
        admissions_paused: bool,
        jobs: Vec<HandoverJob>,
        peer_secret: Option<[u8; 32]>,
        spoken: Vec<u32>,
    }
    let pre_fix = service::msgpack::encode(&PreFixHandoverPayload {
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
    let (decoded_old, _) = decode_and_validate_handover(&pre_fix, "model", "10.0.0.2").unwrap();
    assert_eq!(decoded_old.highest_epoch, 0);
}

/// The map field `name` of the MessagePack map `value`.
fn field<'a>(value: &'a mut refusal::Raw, name: &str) -> &'a mut refusal::Raw {
    let refusal::Raw::Map(entries) = value else {
        panic!("{value:?} is no map");
    };
    entries
        .iter_mut()
        .find(|(key, _)| *key == refusal::Raw::Str(name.to_owned()))
        .map(|(_, value)| value)
        .unwrap_or_else(|| panic!("no field `{name}`"))
}

/// Adds the field `name` to the MessagePack map `value`.
fn add_field(value: &mut refusal::Raw, name: &str, added: refusal::Raw) {
    let refusal::Raw::Map(entries) = value else {
        panic!("{value:?} is no map");
    };
    entries.push((refusal::Raw::Str(name.to_owned()), added));
}

/// A replica's handoff that a previous image wrote with configuration fields this image's types
/// no longer have, in the replica, its launch and its engine's configuration, reads as the replica
/// it hands over, and so does the configuration that image printed with an option this image no
/// longer has. A package's options, which a user states, are still read strictly.
#[test]
fn a_handoff_with_configuration_this_image_lacks_reads_as_what_it_hands_over() {
    let served =
        proto::config::EngineArgs::new(crate::config::engine_config(&Config::default()).unwrap());
    let replica = ReplicaHandoff {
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
    let mut written: refusal::Raw =
        service::msgpack::decode(&service::msgpack::encode(&replica).unwrap()).unwrap();
    add_field(&mut written, "removed", refusal::Raw::Bool(true));
    let launch = field(&mut written, "served");
    add_field(launch, "removed", refusal::Raw::Unsigned(1));
    let engine = field(launch, "engine_config");
    add_field(engine, "latent_page_bytes", refusal::Raw::Unsigned(1 << 20));
    let written = service::msgpack::encode(&written).unwrap();

    assert!(service::msgpack::decode::<ReplicaHandoff>(&written).is_err());
    let read: ReplicaHandoff = service::msgpack::decode_lenient(&written).unwrap();
    assert_eq!(read.served, served);
    assert_eq!((read.engine, read.next_engine, read.asleep), (3, 4, true));

    let printed = "model = \"m\"\nremoved = 1\n[admin_config]\nport = 7\nremoved = 2\n";
    let config = read_config(printed).unwrap();
    assert_eq!(config.model.as_deref(), Some("m"));
    assert_eq!(config.admin_config.port, 7);
    assert!(crate::config::parse(printed).is_err());
}

/// An exec whose replica runs no engine (its epoch failed before the exec) still continues the
/// previous image's launch numbers: the next launch takes the number the handoff states next,
/// never one the previous image gave out, whose sessions and regions the Storage Server still
/// keeps.
#[tokio::test]
async fn a_launch_after_an_exec_with_no_engine_takes_no_handed_over_number() {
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
    let served =
        proto::config::EngineArgs::new(crate::config::engine_config(&Config::default()).unwrap());
    // The previous image launched engines 1 to 5; the epoch of the last one failed, so no engine
    // serves at the exec.
    let replica = ReplicaHandoff {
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
        &Config::default(),
        &crate::test_support::recorder(),
    )
    .await
    .unwrap();

    assert_eq!(adopted.len(), 1);
    assert_eq!(control.launch_number(), 6);
}

/// A replica handed over with no engine and its relaunch stated (its engine was lost, its end
/// proven, after the previous image decided a rollback) starts its engine once this image
/// serves, at the launch number the handoff states next.
#[tokio::test(flavor = "multi_thread")]
async fn a_replica_whose_engine_was_lost_after_a_rollback_starts_in_the_image_that_serves() {
    let supervision = crate::test_support::Supervision::serve(|_| Ok(()));
    let directory = tempfile::tempdir().unwrap();
    let config = Config {
        model: Some("m".to_owned()),
        ..Config::default()
    };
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
    let replica = ReplicaHandoff {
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

/// The handoff a refusal gives back is the previous image's own, field for field, fields this
/// image does not know included, with the refusal stated and no image named to go back to; the
/// descriptors the exec kept stay where the handoff names them.
#[test]
fn a_refused_handoff_is_the_previous_images_own_with_the_refusal_stated() {
    use refusal::Raw;

    let written = Raw::Map(vec![
        (Raw::Str("format".to_owned()), Raw::Unsigned(1)),
        (Raw::Str("previous".to_owned()), Raw::Unsigned(2)),
        (
            Raw::Str("descriptors".to_owned()),
            Raw::Array(vec![Raw::Unsigned(7), Raw::Unsigned(8), Raw::Unsigned(9)]),
        ),
        (
            Raw::Str("unknown to this image".to_owned()),
            Raw::Map(vec![(Raw::Str("delay".to_owned()), Raw::F64(0.5))]),
        ),
        (Raw::Str("offset".to_owned()), Raw::Signed(-3)),
    ]);
    let given_back = refusal::refused(
        &service::msgpack::encode(&written).unwrap(),
        "cannot read it",
    )
    .unwrap();

    let envelope: refusal::Envelope = service::msgpack::decode_lenient(&given_back).unwrap();
    assert_eq!(envelope.refused.as_deref(), Some("cannot read it"));
    assert_eq!(envelope.previous, None);
    assert_eq!(envelope.descriptors, vec![7, 8, 9]);

    let Raw::Map(mut entries) = service::msgpack::decode::<Raw>(&given_back).unwrap() else {
        panic!("the handoff given back is no map");
    };
    let Raw::Map(mut expected) = written else {
        unreachable!()
    };
    expected.retain(|(key, _)| *key != Raw::Str("previous".to_owned()));
    entries.retain(|(key, _)| {
        *key != Raw::Str("previous".to_owned()) && *key != Raw::Str("refused".to_owned())
    });
    assert_eq!(entries, expected);
}

/// The client listener moves to the address the options this image serves with state while the
/// image accepts the handoff, before it takes any descriptor: the address the exec handed over
/// binds nothing, an address another socket holds fails, which refuses the handoff, so the
/// previous image goes on serving where it was, and an address no socket holds is bound.
#[tokio::test]
async fn a_client_address_that_cannot_be_bound_refuses_the_handoff() {
    let bound_at = AdminConfig {
        host: "127.0.0.1".to_owned(),
        port: 1,
        ..AdminConfig::default()
    };
    let at_port =
        |port: u16| format!("model = \"m\"\n[admin_config]\nhost = \"127.0.0.1\"\nport = {port}\n");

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
    let at_path = format!(
        "model = \"m\"\n[admin_config]\nuds = {:?}\n",
        path.to_str().unwrap()
    );
    let moved = bind_moved_client_listener(&bound_at, &at_path)
        .await
        .unwrap()
        .expect("a moved address is bound");
    assert_eq!(moved.endpoint().unwrap(), service::Endpoint::unix(&path));
    drop(held);
}

/// An image executed again on a rollback states first whether it reads the handoff: one that
/// exits unsuccessfully when asked (as an image older than the option does, refusing an option
/// it does not know) is not confirmed, with what it said, and one that exits successfully is.
#[test]
fn an_image_is_confirmed_only_when_it_states_that_it_reads_the_handoff() {
    let encoded = service::msgpack::encode(&serde_json::json!({ "format": 2 })).unwrap();
    let image = |path: &str| OwnedFd::from(std::fs::File::open(path).unwrap());

    let refused = confirm(&encoded, &image("/bin/false"), None).unwrap_err();
    assert!(
        format!("{refused:#}").contains("does not state that it reads the handoff"),
        "{refused:#}"
    );
    confirm(&encoded, &image("/bin/true"), None).unwrap();
}

/// What an image asked to read a handoff reads: a leader's or a member's handoff it cannot read
/// whole is one it refuses, as it would refuse it executed with it.
#[test]
fn a_handoff_this_image_cannot_read_whole_is_one_it_refuses() {
    let unreadable = service::msgpack::encode(&serde_json::json!({
        "format": 2,
        "replicas": "no list of replicas",
    }))
    .unwrap();
    let leader = reads(&unreadable).unwrap_err();
    assert!(
        format!("{leader:#}").contains("decoding the handoff"),
        "{leader:#}"
    );

    let member = [MEMBER_HANDOFF_MAGIC.as_slice(), &unreadable].concat();
    let member = reads(&member).unwrap_err();
    assert!(
        format!("{member:#}").contains("decoding the member handoff"),
        "{member:#}"
    );
}

/// An exec names the next image by the executable it runs: the program name it passes is the
/// path the image's descriptor was opened at, whatever this process was started from.
#[test]
fn an_exec_names_the_image_it_runs() {
    let directory = tempfile::tempdir().expect("a directory");
    let path = directory.path().join("hlse");
    std::fs::write(&path, b"image").expect("an image");
    let image = OwnedFd::from(std::fs::File::open(&path).expect("the image's descriptor"));

    let name = image_name(&image).expect("the image's name");

    assert_eq!(std::path::Path::new(&name), path.as_path());
    assert_ne!(Some(name), std::env::args_os().next());

    // A copy of an image resident in memory, which an exec runs, is named by the path the image
    // was installed at.
    let installed = std::path::Path::new("/bin/true");
    let resident = service::image::resident(installed).expect("a resident copy");
    let name = image_name(&resident).expect("the resident copy's name");
    assert_eq!(std::path::Path::new(&name), installed);
}

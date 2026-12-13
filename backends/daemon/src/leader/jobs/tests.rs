//! The job records' lifecycle, bounds and cancellation, driven over engines played at their
//! request link (`test_support::scripted_client`), whose media cross in parts as from another
//! host.

use std::sync::Arc;
use std::time::Duration;

use proto::config::VideoJobs;
use proto::request::wire::{JobRecord, JobStatus};
use proto::request::{Elapsed, Event, FinishReason, MigrationCause, RejectionKind, Request};

use super::{Jobs, drive, unix_now};
use crate::engine::hold::{AdmissionGate, GateTarget};
use crate::leader::wal::Migrator;
use crate::test_support::{ScriptedEngine, scripted_client, video_jobs};

/// What a video request's lowering states of its output.
fn lowered() -> JobRecord {
    JobRecord {
        model: "sim-model".to_owned(),
        seconds: "5.167".to_owned(),
        num_frames: video_jobs::NUM_FRAMES,
        fps: 24,
        size: video_jobs::SIZE.to_owned(),
        total_steps: video_jobs::TOTAL_STEPS,
        ..JobRecord::default()
    }
}

fn limits(max_jobs: usize, max_retained_bytes: usize) -> VideoJobs {
    VideoJobs {
        max_jobs,
        max_retained_bytes,
        retention: Duration::from_secs(3600),
    }
}

/// A report of a call of `phase` that landed after two seconds in the phase, which followed
/// half a second waiting for admission.
fn progress(phase: &str, completed_steps: u32) -> Event {
    Event::MediaProgress {
        phase: phase.to_owned(),
        completed_steps,
        elapsed: Some(Elapsed {
            queued_s: 0.5,
            phase_s: 2.0,
        }),
    }
}

fn completed() -> Event {
    Event::Finished {
        reason: FinishReason::Completed,
        stop_reason: None,
        prompt_tokens: 4,
        completion_tokens: 0,
    }
}

/// A video of `length` bytes that reads back as itself.
fn video(length: usize) -> Vec<u8> {
    (0..length).map(|at| (at % 251) as u8).collect()
}

/// An engine that answers every request it is given with `events`.
fn engine(
    epoch: u64,
    events: Vec<Event>,
) -> (Arc<crate::engine::client::EngineClient>, ScriptedEngine) {
    let (client, engine) = scripted_client(epoch, move |_| events.clone());
    (Arc::new(client), engine)
}

/// Creates a job of `jobs` under `bounds` and submits its request through `hold`, leaving its
/// driver to record it; returns its identifier.
async fn start(jobs: &Arc<Jobs>, hold: &Arc<AdmissionGate>, bounds: VideoJobs) -> String {
    let (record, cancel) = jobs.create(lowered(), &bounds, unix_now()).unwrap();
    assert_eq!(record.status, JobStatus::Queued as i32);
    assert_eq!(record.completed_steps, 0);

    let migrator = Migrator::new(Arc::clone(hold), 0, None);
    let (events, _) = migrator
        .submit(video_jobs::request(), None, None)
        .await
        .unwrap();
    tokio::spawn(drive(
        Arc::clone(jobs),
        record.id.clone(),
        events,
        cancel,
        Vec::new,
        move || bounds,
    ));
    record.id
}

/// Waits until the record `id` satisfies `holds`, and returns it.
async fn until(jobs: &Jobs, id: &str, holds: impl Fn(&JobRecord) -> bool) -> JobRecord {
    let deadline = tokio::time::Instant::now() + Duration::from_secs(10);
    loop {
        let record = jobs.retrieve(id, unix_now()).unwrap();
        if holds(&record) {
            return record;
        }
        assert!(
            tokio::time::Instant::now() < deadline,
            "the job never reached the awaited state: {record:?}"
        );
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
}

fn status(status: JobStatus) -> impl Fn(&JobRecord) -> bool {
    move |record| record.status == status as i32
}

/// A job is recorded `queued`, runs `in_progress` with the steps its engine reports, and when
/// its engine drains for an epoch change (the request migratable while no engine serves) its
/// record stays and goes on: the next epoch's engine continues the request, and the record
/// completes with every step and the video the engine sent in parts, kept for the retention.
/// Its durations sum what both engines' reports state: the seconds in each phase, the seconds
/// waiting for admission, and the phases' seconds together as its inference time.
#[tokio::test]
async fn a_job_survives_an_epoch_change_and_completes_with_its_video() {
    let (first, _first_engine) = engine(
        1,
        vec![
            progress("denoising", 2),
            Event::Migratable {
                cause: MigrationCause::Drain,
                denoised_steps: 2,
                stored_layout: Vec::new(),
                lend: None,
            },
        ],
    );
    // Larger than one part: the video crosses in three.
    let bytes = video(2 * proto::media::PART_BYTES + 1000);
    let (second, second_engine) = engine(
        2,
        vec![
            progress("denoising", 8),
            progress("decoding", 8),
            video_jobs::artifact(bytes.clone()),
            completed(),
        ],
    );

    let jobs = Arc::new(Jobs::default());
    let hold = Arc::new(AdmissionGate::new());
    // Held to the test's end, as an epoch update keeps the client of each engine it moves a hold
    // off (`Replicas::follow_epoch`) to the update's end: moving the hold off the engine
    // never lets go of a link (`EngineClient::detach`) whose answers, such as the drain's
    // migratable end, are still on their way.
    hold.set_target(GateTarget::Engine(Arc::clone(&first)));
    let bounds = limits(4, 1 << 30);
    let id = start(&jobs, &hold, bounds).await;
    // Between the epochs no engine serves: the migrated request waits in the hold.
    hold.set_target(GateTarget::Waiting);

    let running = until(&jobs, &id, |record| record.completed_steps == 2).await;
    assert_eq!(running.status, JobStatus::InProgress as i32, "{running:?}");
    assert_eq!(running.phase.as_deref(), Some("denoising"));
    assert_eq!(running.inference_time_s, Some(2.0));

    hold.set_target(GateTarget::Engine(second));
    let done = until(&jobs, &id, status(JobStatus::Completed)).await;
    assert!(second_engine.submitted.try_recv().is_ok());
    assert_eq!(done.completed_steps, done.total_steps);
    assert_eq!(done.phase, None);
    // One report of the first engine, two of the second.
    assert_eq!(done.inference_time_s, Some(6.0));
    let mut stages: Vec<(&str, f64)> = done
        .stage_durations
        .iter()
        .map(|(stage, seconds)| (stage.as_str(), *seconds))
        .collect();
    stages.sort_by(|left, right| left.0.cmp(right.0));
    assert_eq!(
        stages,
        [("decoding", 2.0), ("denoising", 4.0), ("queued", 1.5)]
    );
    let completed_at = done.completed_at.unwrap();
    assert_eq!(done.expires_at, Some(completed_at + 3600));

    let (record, media) = jobs.content(&id, unix_now()).unwrap();
    assert_eq!(record, done);
    assert_eq!(media.content_type, "video/mp4");
    assert_eq!(media.bytes.bytes(), &bytes[..]);
    assert_eq!(jobs.list(unix_now()), vec![done]);
}

/// Cancelling a running job removes its record at once and ends its request on its engine; the
/// records name it no more.
#[tokio::test]
async fn a_cancelled_job_ends_its_request_and_leaves_no_record() {
    let (serving, serving_engine) = engine(1, vec![progress("denoising", 1)]);
    let jobs = Arc::new(Jobs::default());
    let hold = Arc::new(AdmissionGate::new());
    hold.set_target(GateTarget::Engine(serving));
    let id = start(&jobs, &hold, limits(4, 1 << 30)).await;
    until(&jobs, &id, status(JobStatus::InProgress)).await;

    let cancelled = jobs.cancel(&id, unix_now()).unwrap();
    assert_eq!(cancelled.id, id);
    // The engine's commands arrive on its thread; the driver runs on this runtime.
    let deadline = tokio::time::Instant::now() + Duration::from_secs(10);
    let command = loop {
        if let Ok(command) = serving_engine.commands.try_recv() {
            break command;
        }
        assert!(
            tokio::time::Instant::now() < deadline,
            "the engine is told to end the request"
        );
        tokio::time::sleep(Duration::from_millis(5)).await;
    };
    assert!(
        matches!(
            command.kind,
            Some(proto::request::wire::command::Kind::Cancel(_))
        ),
        "{command:?}"
    );
    for refused in [
        jobs.retrieve(&id, unix_now()).unwrap_err(),
        jobs.content(&id, unix_now()).unwrap_err(),
        jobs.cancel(&id, unix_now()).unwrap_err(),
    ] {
        assert_eq!(
            (refused.status, refused.code.as_str()),
            (404, "job_not_found")
        );
    }
    assert!(jobs.list(unix_now()).is_empty());
}

/// A job's request that is refused, or that finishes without a video, fails its job with why;
/// the failed record has no content and is kept for the retention like a completed one.
#[tokio::test]
async fn a_refused_or_videoless_request_fails_its_job() {
    for (events, code) in [
        (
            vec![Event::Rejected {
                kind: RejectionKind::Invalid,
                message: "the size is not served".to_owned(),
            }],
            "invalid_request_error",
        ),
        (vec![progress("denoising", 8), completed()], "server_error"),
    ] {
        let (serving, _engine) = engine(1, events);
        let jobs = Arc::new(Jobs::default());
        let hold = Arc::new(AdmissionGate::new());
        hold.set_target(GateTarget::Engine(serving));
        let id = start(&jobs, &hold, limits(4, 1 << 30)).await;

        let failed = until(&jobs, &id, status(JobStatus::Failed)).await;
        assert_eq!(
            failed.error.as_ref().map(|error| error.code.as_str()),
            Some(code)
        );
        assert!(failed.expires_at.is_some());
        let refused = jobs.content(&id, unix_now()).unwrap_err();
        assert_eq!(
            (refused.status, refused.code.as_str()),
            (409, "job_not_completed")
        );
    }
}

/// The records hold at most `max_jobs` at once: a creation beyond them is refused until a
/// record is cancelled or its retention ends, and an expired record is neither retrieved nor
/// listed.
#[test]
fn the_records_are_bounded_by_count_and_retention() {
    let jobs = Jobs::default();
    let bounds = limits(2, 1 << 30);
    let now = 1_000;
    let (first, _) = jobs.create(lowered(), &bounds, now).unwrap();
    let (second, _) = jobs.create(lowered(), &bounds, now).unwrap();
    assert_ne!(first.id, second.id);
    let refused = jobs.create(lowered(), &bounds, now).unwrap_err();
    assert_eq!(
        (refused.status, refused.code.as_str()),
        (429, "job_capacity_exceeded")
    );

    // A listing states the records in the order they were created.
    let listed: Vec<String> = jobs.list(now).into_iter().map(|record| record.id).collect();
    assert_eq!(listed, [first.id.clone(), second.id.clone()]);

    jobs.cancel(&first.id, now).unwrap();
    let (third, _) = jobs.create(lowered(), &bounds, now).unwrap();

    // A finished record expires once its retention ended, freeing its place.
    jobs.fail(
        &second.id,
        super::refusal(500, "server_error", "lost"),
        &bounds,
        now,
    );
    let expires = now + bounds.retention.as_secs();
    assert!(jobs.retrieve(&second.id, expires - 1).is_ok());
    assert_eq!(
        jobs.retrieve(&second.id, expires).unwrap_err().code,
        "job_not_found"
    );
    let listed: Vec<String> = jobs
        .list(expires)
        .into_iter()
        .map(|record| record.id)
        .collect();
    assert_eq!(listed, [third.id]);
    jobs.create(lowered(), &bounds, expires).unwrap();
}

/// The completed records keep at most `max_retained_bytes` of video together: a job whose video
/// does not fit beside the kept ones fails, and the kept video stays retrievable; once the kept
/// record is cancelled its bytes are free again.
#[tokio::test]
async fn a_video_beyond_the_retained_bytes_fails_its_job() {
    let length = 3000;
    let bounds = limits(4, length + length / 2);
    let jobs = Arc::new(Jobs::default());
    let hold = Arc::new(AdmissionGate::new());
    let (serving, _engine) = engine(1, vec![video_jobs::artifact(video(length)), completed()]);
    hold.set_target(GateTarget::Engine(serving));

    let kept = start(&jobs, &hold, bounds).await;
    until(&jobs, &kept, status(JobStatus::Completed)).await;
    let refused = start(&jobs, &hold, bounds).await;
    let failed = until(&jobs, &refused, status(JobStatus::Failed)).await;
    let error = failed.error.unwrap();
    assert_eq!(
        (error.status, error.code.as_str()),
        (507, "artifact_capacity_exceeded")
    );
    assert_eq!(
        jobs.content(&kept, unix_now()).unwrap().1.bytes.bytes(),
        &video(length)[..]
    );

    jobs.cancel(&kept, unix_now()).unwrap();
    let fits = start(&jobs, &hold, bounds).await;
    until(&jobs, &fits, status(JobStatus::Completed)).await;
}

/// The video request a job submits is the one its lowering stated.
#[tokio::test]
async fn a_job_submits_its_lowered_request() {
    let (serving, serving_engine) = engine(1, vec![video_jobs::artifact(video(10)), completed()]);
    let jobs = Arc::new(Jobs::default());
    let hold = Arc::new(AdmissionGate::new());
    hold.set_target(GateTarget::Engine(serving));
    let id = start(&jobs, &hold, limits(4, 1 << 30)).await;
    until(&jobs, &id, status(JobStatus::Completed)).await;

    let Request::Generation(submitted) = serving_engine.submitted.try_recv().unwrap() else {
        panic!("the engine received the lowered request")
    };
    let Request::Generation(lowered) = video_jobs::request() else {
        unreachable!("the jobs' lowered request")
    };
    assert_eq!(submitted.prompt_token_ids, lowered.prompt_token_ids);
}

/// The bounds of the records are capabilities of a video deployment alone, as its
/// `server_config.video_jobs` states them; a deployment whose model generates no video states no
/// capabilities.
#[tokio::test]
async fn a_video_deployment_states_its_job_bounds_as_capabilities() {
    use crate::config::Config;
    use crate::test_support::{SERVED_MODEL, leader_over, leader_serving};

    let (chat, _engine) = engine(1, Vec::new());
    let chat = leader_over(SERVED_MODEL.to_owned(), vec![chat]);
    assert!(chat.capabilities().is_empty());

    let (video, _engine) = engine(1, Vec::new());
    let mut options = Config::default();
    options.checkpoint.model = Some(SERVED_MODEL.to_owned());
    options.checkpoint.video.max_seconds = Some(5.0);
    options.service.server.video_jobs = VideoJobs {
        max_jobs: 7,
        max_retained_bytes: 1 << 20,
        retention: Duration::from_secs(90),
    };
    let video = leader_serving(options, crate::config::ModelKind::Video, vec![video]);
    let capabilities: serde_json::Value = serde_json::from_slice(&video.capabilities()).unwrap();
    assert_eq!(
        capabilities,
        serde_json::json!({"video_jobs": {
            "max_jobs": 7,
            "max_retained_bytes": 1 << 20,
            "retention_seconds": 90,
        }})
    );
}

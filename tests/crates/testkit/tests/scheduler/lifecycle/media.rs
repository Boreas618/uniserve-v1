//! Media requests through the serving machine (`backends/engine/src/scheduler/media.rs`): a
//! media request's calls are its positions, each a host-mode batch of the function the model's
//! `next` names, and its last call's artifact ends it. Such a request reads no cached block and
//! writes none, so the machine's paths for what a token request keeps across engines (tails a
//! drain commits and a continuation clones, the listing a continuation admits through) take none
//! of it, and an arena's outstanding growth holds none of it back while its latents fit.
//!
//! The suite's media model (`crate::harness::MEDIA_ARCHITECTURE`) plans `encode`, one `denoise`
//! a step and `decode_video`; the fake answers the last call with the request's artifact.

use std::time::Instant;

use engine::scheduler::Message;
use proto::request::{Elapsed, Event, FinishReason, MigrationCause, RejectionKind, RequestId};
use storage::runtime::Request;

use crate::harness::{Deployment, Harness, media_request};

/// The denoising steps of every request of the area.
const STEPS: u32 = 3;

/// The functions of a request's calls, in the order its batches ran them.
fn calls(harness: &Harness, id: RequestId) -> Vec<String> {
    harness
        .batches_of(id)
        .iter()
        .map(|batch| batch.function.to_string())
        .collect()
}

/// The calls the suite's media model plans for a request of [`STEPS`] steps.
fn planned() -> Vec<String> {
    let mut calls = vec!["encode".to_owned()];
    calls.extend((0..STEPS).map(|_| "denoise".to_owned()));
    calls.push("decode_video".to_owned());
    calls
}

/// Whether request `id` ended completed with one artifact, its events before it its progress.
fn completed(harness: &Harness, id: RequestId) -> bool {
    let events = harness.events(id);
    let artifacts = events
        .iter()
        .filter(|event| matches!(event, Event::Artifact(_)))
        .count();
    artifacts == 1
        && matches!(
            events.last(),
            Some(Event::Finished {
                reason: FinishReason::Completed,
                ..
            })
        )
}

/// Steps until request `id` ended, at most `steps` steps.
fn run_to_end(harness: &mut Harness, id: RequestId, steps: u64) {
    harness.run_until(steps, |harness| harness.terminal(id).is_some());
}

/// A media request runs the calls its model plans, one batch each in order, and ends completed
/// once its last call returned the artifact; its client hears each call's progress before.
#[test]
fn a_media_request_runs_its_planned_calls_and_ends_with_its_artifact() {
    let mut harness = Deployment::media().build();
    let id = harness.submit_media(media_request(1, STEPS));
    run_to_end(&mut harness, id, 200);

    assert_eq!(calls(&harness, id), planned());
    assert!(completed(&harness, id), "{:?}", harness.events(id));
    let progress = harness
        .events(id)
        .iter()
        .filter(|event| matches!(event, Event::MediaProgress { .. }))
        .count();
    assert_eq!(progress, planned().len(), "one progress event a call");
}

/// A media request's progress reports account for its time on the engine. Each report states
/// the time since the report before it (since the request's arrival, for the first): the wait
/// for the request's admission, which is the wait its `Scheduled` event states, and after it
/// the time in the phase of the call that landed. Summed, the reports tile the time from the
/// request's arrival to its last landed call.
#[test]
fn a_media_request_s_progress_reports_tile_its_time_on_the_engine() {
    let mut harness = Deployment::media().build();
    let id = harness.submit_media(media_request(1, STEPS));
    let arrival = harness.now();

    // Each report's phase and time, with the instant its call landed at. A call's output
    // reaches the scheduler as a step starts, before the step's time passes, so the reports a
    // step adds are of calls that landed at the instant the step started at.
    let mut reports: Vec<(Instant, String, Elapsed)> = Vec::new();
    for _ in 0..200 {
        if harness.terminal(id).is_some() {
            break;
        }
        let landed = harness.now();
        harness.step();

        let stated: Vec<(String, Elapsed)> = harness
            .events(id)
            .into_iter()
            .filter_map(|event| match event {
                Event::MediaProgress {
                    phase,
                    elapsed: Some(elapsed),
                    ..
                } => Some((phase, elapsed)),
                _ => None,
            })
            .skip(reports.len())
            .collect();
        for (phase, elapsed) in stated {
            reports.push((landed, phase, elapsed));
        }
    }
    assert!(completed(&harness, id), "{:?}", harness.events(id));

    // One preparing call, the schedule's steps and one decoding call.
    let phases: Vec<&str> = reports.iter().map(|(_, phase, _)| phase.as_str()).collect();
    assert_eq!(
        phases,
        [
            "preparing",
            "denoising",
            "denoising",
            "denoising",
            "decoding"
        ]
    );

    let mut since = arrival;
    for (landed, phase, elapsed) in &reports {
        let interval = landed.duration_since(since).as_secs_f64();
        assert!(
            (elapsed.queued_s + elapsed.phase_s - interval).abs() < 1e-9,
            "the `{phase}` report states {elapsed:?} of {interval} s"
        );
        since = *landed;
    }

    // The request was admitted once, before its first call: its first report states the
    // wait. The event states instants in seconds since the Unix epoch, which resolve
    // fractions of a microsecond.
    let waited = harness
        .events(id)
        .iter()
        .find_map(|event| match event {
            Event::Scheduled {
                queued_at,
                scheduled_at,
                ..
            } => Some(scheduled_at - queued_at),
            _ => None,
        })
        .expect("an admitted request reports its scheduling");
    let (_, _, first) = &reports[0];
    assert!(
        (first.queued_s - waited).abs() < 1e-6,
        "the first report states a wait of {} s, the scheduling one of {waited} s",
        first.queued_s
    );
    assert!(
        reports[1..]
            .iter()
            .all(|(_, _, elapsed)| elapsed.queued_s == 0.0),
        "{reports:?}"
    );
}

/// A drain that evicts a running media request ends it as migratable and keeps nothing of it at
/// the buffer pool: no tail is committed (the request writes no cache) and none is cloned. The
/// daemon's resubmission lists no block and computes every call again from its first, ending
/// completed with its artifact.
#[test]
fn a_drained_media_request_keeps_no_tail_and_its_continuation_runs_from_its_first_call() {
    let mut harness = Deployment::media().build();
    // What the scheduler's start took (its catalogue's listing) precedes the request.
    let started = harness.taken().len();
    let request = media_request(1, STEPS);
    let id = harness.submit_media(request.clone());
    harness.run_until(50, |harness| {
        calls(harness, id)
            .iter()
            .any(|function| function == "denoise")
    });

    let replied = harness.drain(harness.now());
    let mut drained = false;
    harness.run_until(50, |_| {
        drained = replied.try_recv().is_ok();
        drained
    });
    assert!(drained, "{}", harness.summary());
    assert!(
        matches!(
            harness.events(id).last(),
            Some(Event::Migratable {
                cause: MigrationCause::Drain,
                ..
            })
        ),
        "{:?}",
        harness.events(id)
    );
    let ran = calls(&harness, id).len();
    assert!(
        ran < planned().len(),
        "the drain ended it after {ran} calls"
    );

    // Its owner leaves the buffer pool once the workers stamped its `Detach`, and the drained
    // scheduler admits again (`Resume`).
    harness.run_until(10, |harness| {
        harness
            .taken()
            .iter()
            .any(|request| matches!(request, Request::Detach { .. }))
    });
    harness.apply(Message::Resume);
    harness.submit_media(request);
    // Its first life's events end in its `Migratable`; its continuation's in its own end.
    harness.run_until(200, |harness| completed(harness, id));
    assert!(completed(&harness, id), "{}", harness.summary());
    assert_eq!(
        calls(&harness, id).split_off(ran),
        planned(),
        "the continuation computes every call from its first"
    );

    let kept: Vec<Request> = harness
        .taken()
        .into_iter()
        .skip(started)
        .filter(|taken| {
            matches!(
                taken,
                Request::Commit { .. } | Request::Clone { .. } | Request::List
            )
        })
        .collect();
    assert!(kept.is_empty(), "the pool took {kept:?}");
}

/// While its arena's growth is outstanding (`Message::Growing`), a media request whose latents
/// fit what the arena holds runs to its end: the growth holds back only what does not fit yet.
#[test]
fn a_media_request_that_fits_runs_while_its_arena_s_growth_is_outstanding() {
    let mut harness = Deployment::media().build();
    let kv = harness.region("kv-0");
    assert_eq!(harness.resize("kv-0", 8), 8);
    harness.apply(Message::Growing(kv, Some(256)));

    let id = harness.submit_media(media_request(1, STEPS));
    run_to_end(&mut harness, id, 200);
    assert_eq!(calls(&harness, id), planned());
    assert!(completed(&harness, id), "{:?}", harness.events(id));
}

/// A lending drain (both same-layout live update `shrink=false, lend=true` and cross-layout
/// `shrink=true, lend=true`) refuses `Lend` for a running media request because media
/// continuations never import a lend: the scheduler submits zero `Request::Lend`, immediately
/// evicts the request with `Event::Migratable { lend: None, .. }`, detaches its owner, and
/// replies to the drain without stalling for the lend lease.
#[test]
fn a_lending_drain_refuses_lend_for_running_media_request_and_evicts_immediately() {
    use std::time::Duration;

    for shrink in [false, true] {
        let mut harness = Deployment::media().lease(Duration::from_secs(30)).build();
        let started = harness.taken().len();
        let request = media_request(1, STEPS);
        let id = harness.submit_media(request.clone());
        harness.run_until(50, |harness| {
            calls(harness, id)
                .iter()
                .any(|function| function == "denoise")
        });

        let (reply, replied) = crossbeam_channel::bounded(1);
        harness.apply(Message::Drain(
            MigrationCause::Drain,
            Some(harness.now()),
            shrink,
            true,
            reply,
        ));
        let mut drained = false;
        harness.run_until(50, |_| {
            drained = replied.try_recv().is_ok();
            drained
        });
        assert!(
            drained,
            "lending drain (shrink={shrink}) stalled instead of evicting media request immediately: {}",
            harness.summary()
        );
        assert!(
            matches!(
                harness.events(id).last(),
                Some(Event::Migratable {
                    cause: MigrationCause::Drain,
                    denoised_steps: 0,
                    lend: None,
                    ..
                })
            ),
            "expected immediate eviction with lend=None (shrink={shrink}), got {:?}",
            harness.events(id)
        );

        let lends: Vec<Request> = harness
            .taken()
            .into_iter()
            .skip(started)
            .filter(|taken| matches!(taken, Request::Lend { .. }))
            .collect();
        assert!(
            lends.is_empty(),
            "lending drain (shrink={shrink}) must submit zero Request::Lend for media, got {lends:?}"
        );

        let ran = calls(&harness, id).len();
        harness.run_until(10, |harness| {
            harness
                .taken()
                .iter()
                .skip(started)
                .any(|taken| matches!(taken, Request::Detach { .. }))
        });
        if !shrink {
            harness.apply(Message::Resume);
            harness.submit_media(request);
            harness.run_until(200, |harness| completed(harness, id));
            assert!(completed(&harness, id), "{}", harness.summary());
            assert_eq!(calls(&harness, id).split_off(ran), planned());
        }
    }
}

/// When media functions are split across separate worker groups so no single group serves every
/// function of a request's call plan, the scheduler rejects the media arrival cleanly instead of
/// routing calls to a group missing blocks.
#[test]
fn a_split_group_media_deployment_refuses_requests_when_no_group_serves_every_call() {
    let mut harness = Deployment::media_split().build();
    let id = harness.submit_media(media_request(1, STEPS));
    run_to_end(&mut harness, id, 20);

    let events = harness.events(id);
    assert!(
        matches!(
            events.as_slice(),
            [Event::Rejected {
                kind: RejectionKind::Invalid,
                message,
            }] if message.contains("no worker group serves every function")
        ),
        "expected invalid rejection naming missing coverage, got {events:?}"
    );
    assert!(
        harness.batches_of(id).is_empty(),
        "no batch should launch for an unservable split-group media request"
    );
}

//! Status (SD §8.1): a request goes from waiting to running to finished, for every reason the
//! scheduler ends one (SD §2.1 `RequestStatus`, §3.7, §7.2 "Stop conditions", "Stop strings", "A
//! call's failure"); it is rejected at its arrival or at its admission (§3.2, §3.5, §7.2
//! "Rejection messages"); and a cancel, an abort or a stop string the daemon matched ends it
//! (§3.8, §7.6).
//!
//! What a request's status is reaches the daemon as its events: `Scheduled` when it leaves the
//! waiting queue, its tokens while it runs (each with its scores when the request asks for
//! them), and one terminal event when it ends, after which nothing more is sent for it.

use std::sync::Arc;

use engine::batch::{Batch, ErrorCode};
use engine::scheduler::{Message, Output};
use proto::request::{Event, FinishReason, RejectionKind, RequestId, StopReason, TokenLogprob};
use testkit::executor::output_of;

use crate::harness::{Deployment, EOS, Harness, chat_image, token};

/// Tokens a case scripts: below the fake's sampled window, above every prompt's ids.
const FIRST: u32 = 950;
const SECOND: u32 = 951;

/// Candidates a case's workers score beside the sampled token: tokens no request samples.
const OTHER: u32 = 970;
const THIRD: u32 = 971;

/// Request `id`'s events as its life: `Scheduled` first (queued no later than scheduled), then
/// only its tokens, then its terminal event last. Returns its tokens and its terminal event.
fn lifecycle(harness: &Harness, id: RequestId) -> (Vec<u32>, Event) {
    let events = harness.events(id);
    let Some((
        Event::Scheduled {
            queued_at,
            scheduled_at,
            ..
        },
        rest,
    )) = events.split_first()
    else {
        panic!("request {} was not scheduled first: {events:?}", id.0);
    };
    assert!(queued_at <= scheduled_at, "{events:?}");
    let Some((terminal, running)) = rest.split_last() else {
        panic!("request {} has not ended: {events:?}", id.0);
    };
    let tokens = running.iter().map(|event| match event {
        Event::TextToken { id, .. } => *id,
        other => panic!("request {} was sent {other:?} while it ran", id.0),
    });
    (tokens.collect(), terminal.clone())
}

/// The `Finished` of a token request of `prompt_tokens` that generated `completion_tokens`.
fn finished(
    reason: FinishReason,
    stop_reason: Option<StopReason>,
    prompt_tokens: usize,
    completion_tokens: usize,
) -> String {
    let event = Event::Finished {
        reason,
        stop_reason,
        prompt_tokens,
        completion_tokens,
    };
    format!("{event:?}")
}

#[test]
fn a_request_runs_from_waiting_to_finished_at_its_token_limit() {
    let mut harness = Deployment::tokens().build();
    let id = harness.submit(token(1, 10, 5));
    harness.settle(100);

    let (tokens, terminal) = lifecycle(&harness, id);
    assert_eq!(tokens.len(), 5);
    assert_eq!(
        format!("{terminal:?}"),
        finished(FinishReason::MaxTokens, None, 10, 5)
    );
}

/// An end-of-sequence token ends the request and is never published; usage counts it.
#[test]
fn an_end_of_sequence_token_finishes_the_request_without_being_sent() {
    let mut harness = Deployment::tokens().build();
    let id = harness.submit(token(1, 10, 8));
    harness.sample(id, &[FIRST, SECOND, EOS]);
    harness.settle(100);

    let (tokens, terminal) = lifecycle(&harness, id);
    assert_eq!(tokens, [FIRST, SECOND]);
    assert_eq!(
        format!("{terminal:?}"),
        finished(FinishReason::Eos, None, 10, 3)
    );
}

/// Under `ignore_eos` an end-of-sequence token is a generated token like any other: it is sent,
/// with its score when the request asks for scores, and the request runs to its limit; the one
/// that reaches the limit is sent before the request finishes, so every token the usage counts
/// is streamed (vLLM's `ignore_eos`; SD §7.2 "Stop conditions").
#[test]
fn an_end_of_sequence_token_is_sent_and_counted_under_ignore_eos() {
    let mut harness = Deployment::tokens().build();
    let mut request = token(1, 10, 3);
    request.sampling.ignore_eos = true;
    request.sampling.return_logprobs = true;
    let id = harness.submit(request);
    harness.sample(id, &[EOS, FIRST, EOS]);
    harness.settle(100);

    let events = harness.events(id);
    let sent: Vec<(u32, Option<f32>)> = events
        .iter()
        .filter_map(|event| match event {
            Event::TextToken { id, logprob } => Some((*id, *logprob)),
            _ => None,
        })
        .collect();
    let score = Some(testkit::text::LOGPROB);
    assert_eq!(sent, [(EOS, score), (FIRST, score), (EOS, score)]);
    let terminal = events.last().unwrap();
    assert_eq!(
        format!("{terminal:?}"),
        finished(FinishReason::MaxTokens, None, 10, 3)
    );
}

/// A token's scores reach the request that asked for them: the token is sent with its own score,
/// then its candidates, cut to the token itself and the most likely others the request asked for,
/// each once. A request beside it that asks for no scores is sent its tokens alone, though the
/// workers scored them (SD §7.2 "Logprobs"; vLLM's `logprobs`).
#[test]
fn a_token_carries_the_scores_its_request_asked_for_and_no_other() {
    let entry = |token_id, logprob| TokenLogprob {
        token_id,
        logprob,
        rank: 1,
    };
    let mut harness = Deployment::tokens().build();

    // The workers score every token they sample with a candidate list that names the token,
    // another, the token again and a third.
    let scores = move |batch: &Batch| {
        let mut output = output_of(batch, None);
        for call in &mut output.calls {
            call.token_logprobs = call
                .tokens
                .iter()
                .map(|token| {
                    vec![
                        entry(*token, -0.5),
                        entry(OTHER, -0.75),
                        entry(*token, -0.5),
                        entry(THIRD, -2.0),
                    ]
                })
                .collect();
        }
        Ok(output)
    };
    let _responses = harness.fake.clone().with_output(Arc::new(scores));

    let mut asking = token(1, 10, 3);
    asking.sampling.n_logprobs = 1;
    let asking = harness.submit(asking);
    let silent = harness.submit(token(2, 10, 3));
    harness.settle(100);

    // Each token of the asking request: its own score, then itself and the one other candidate
    // it asked for.
    let tokens = harness.tokens(asking);
    assert_eq!(tokens.len(), 3);
    // Events compare by their debug form: a score is a float, and `Event` states no equality.
    let expected: Vec<String> = tokens
        .iter()
        .flat_map(|token| {
            [
                Event::TextToken {
                    id: *token,
                    logprob: Some(-0.5),
                },
                Event::TokenLogprobs {
                    id: *token,
                    candidates: vec![entry(*token, -0.5), entry(OTHER, -0.75)],
                },
            ]
        })
        .map(|event| format!("{event:?}"))
        .collect();
    let events = harness.events(asking);
    let scored: Vec<String> = events
        .into_iter()
        .filter(|event| matches!(event, Event::TextToken { .. } | Event::TokenLogprobs { .. }))
        .map(|event| format!("{event:?}"))
        .collect();
    assert_eq!(scored, expected);

    // The silent request is sent its tokens alone.
    let (silent_tokens, _) = lifecycle(&harness, silent);
    assert_eq!(silent_tokens.len(), 3);
    let unscored = harness.events(silent).into_iter().all(|event| {
        !matches!(
            event,
            Event::TokenLogprobs { .. }
                | Event::TextToken {
                    logprob: Some(_),
                    ..
                }
        )
    });
    assert!(unscored, "{:?}", harness.events(silent));
}

/// The events one batch's output produces reach the engine together, as one `Output::Events`
/// (SD §2.5): each request's last token with its end, and the ends of every request the batch
/// finished, so the engine writes the streams one step ends to their daemon at once.
#[test]
fn the_events_of_one_batch_leave_together() {
    let mut harness = Deployment::tokens().build();
    let ids: Vec<RequestId> = (1..=3).map(|id| harness.submit(token(id, 10, 4))).collect();
    harness.settle(100);

    // The output each event left in, by its place among the scheduler's outputs.
    let mut left = Vec::new();
    for (at, output) in harness.outputs().iter().enumerate() {
        if let Output::Events(events) = output {
            left.extend(events.iter().map(|(id, event)| (at, *id, event.clone())));
        }
    }
    let output_of = |id: RequestId, last: fn(&Event) -> bool| {
        left.iter()
            .rev()
            .find(|(_, of, event)| *of == id && last(event))
            .map(|(at, ..)| *at)
            .unwrap()
    };
    let token = |event: &Event| matches!(event, Event::TextToken { .. });
    let end = |event: &Event| matches!(event, Event::Finished { .. });

    for &id in &ids {
        assert_eq!(
            output_of(id, token),
            output_of(id, end),
            "{}",
            harness.summary()
        );
    }
    // The requests one decode batch finished end in one output.
    let last_batch = |id: RequestId| harness.batches_of(id).last().map(|batch| batch.id);
    for &id in &ids[1..] {
        if last_batch(id) == last_batch(ids[0]) {
            assert_eq!(output_of(id, end), output_of(ids[0], end));
        }
    }
    assert!(
        ids.iter()
            .filter(|id| last_batch(**id) == last_batch(ids[0]))
            .count()
            > 1,
        "the requests finished in one batch: {}",
        harness.summary()
    );
}

/// Cancelling a running request with `FinishReason::Stop` ends it with `Stop` and no stop token.
#[test]
fn a_stop_cancel_finishes_the_running_request_with_stop() {
    let mut harness = Deployment::tokens().queue_depth(2).build();
    let request = token(1, 10, 20);
    let id = harness.submit(request);
    harness.run_until(30, |harness| harness.tokens(id).len() >= 2);
    harness.apply(Message::Cancel(id, FinishReason::Stop));
    harness.settle(100);
    let (tokens, terminal) = lifecycle(&harness, id);
    assert!(!tokens.is_empty());
    assert!(matches!(
        terminal,
        Event::Finished {
            reason: FinishReason::Stop,
            stop_reason: None,
            ..
        }
    ));
}

/// A cancel ends a waiting request at once, with nothing generated, and it never runs; the
/// request ahead of it runs on.
#[test]
fn a_cancel_ends_a_waiting_request_at_once_with_no_tokens() {
    let mut harness = Deployment::tokens().slots(1).build();
    let running = harness.submit(token(1, 10, 6));
    let waiting = harness.submit(token(2, 10, 6));
    harness.run(3);
    assert!(harness.events(waiting).is_empty(), "one slot: it waits");

    harness.apply(Message::Cancel(waiting, FinishReason::Cancelled));
    assert_eq!(
        harness
            .events(waiting)
            .iter()
            .map(|event| format!("{event:?}"))
            .collect::<Vec<_>>(),
        [finished(FinishReason::Cancelled, None, 10, 0)]
    );
    harness.settle(100);
    assert!(harness.batches_of(waiting).is_empty());
    let (tokens, _) = lifecycle(&harness, running);
    assert_eq!(tokens.len(), 6);
}

/// A cancel ends a running request at once, while its call is still on the device: the call's
/// output is dropped when it returns, and the request's owner is given up only then (SD §7.6).
#[test]
fn a_cancel_ends_a_running_request_at_once_and_drops_its_call_in_flight() {
    let mut harness = Deployment::tokens().build();
    let id = harness.submit(token(1, 10, 20));
    harness.run_until(30, |harness| harness.tokens(id).len() >= 2);
    harness.fake.hold();
    harness.run_until(10, |harness| harness.fake.held() > 0);
    let generated = harness.tokens(id).len();

    harness.apply(Message::Cancel(id, FinishReason::Cancelled));
    let (tokens, terminal) = lifecycle(&harness, id);
    assert_eq!(tokens.len(), generated);
    assert_eq!(
        format!("{terminal:?}"),
        finished(FinishReason::Cancelled, None, 10, generated)
    );
    harness.run(5);
    let detached = |harness: &Harness| {
        let taken = harness.taken();
        taken
            .iter()
            .any(|request| matches!(request, storage::runtime::Request::Detach { .. }))
    };
    assert!(!detached(&harness), "its call is still in flight");

    harness.fake.resume();
    harness.settle(50);
    assert!(detached(&harness));
    assert_eq!(
        harness.events(id).len(),
        generated + 2,
        "nothing after its end"
    );
}

/// An abort ends a running request with `Aborted`.
#[test]
fn an_abort_ends_a_running_request_with_aborted() {
    let mut harness = Deployment::tokens().build();
    let id = harness.submit(token(1, 10, 20));
    harness.run_until(30, |harness| harness.tokens(id).len() >= 2);

    harness.apply(Message::Cancel(id, FinishReason::Aborted));
    let generated = harness.tokens(id).len();
    harness.settle(50);
    let (_, terminal) = lifecycle(&harness, id);
    assert_eq!(
        format!("{terminal:?}"),
        finished(FinishReason::Aborted, None, 10, generated)
    );
}

/// A call that failed for a reason other than its input, a numerical fault or its rank's loss
/// fails its request: an `Error` naming the batch, the row and the phase, then `Finished` with
/// `Error` (SD §7.2 "A call's failure").
#[test]
fn a_failed_call_fails_its_request_with_an_error_naming_the_call() {
    let mut harness = Deployment::tokens().build();
    let id = harness.submit(token(1, 10, 20));
    harness.run_until(30, |harness| harness.tokens(id).len() >= 2);
    harness.fail_calls(id, Some((ErrorCode::ResourceError, None)));
    harness.run_until(10, |harness| harness.terminal(id).is_some());
    harness.settle(50);

    let events = harness.events(id);
    let [.., Event::Error { message }, terminal] = &events[..] else {
        panic!("{events:?}");
    };
    let failed = harness.batches_of(id).pop().unwrap();
    let row = failed.requests.iter().position(|of| *of == id).unwrap();
    let named = [
        format!("call {row} "),
        format!("batch {} ", failed.id.0),
        "(decode)".to_owned(),
    ];
    for part in named {
        assert!(message.contains(&part), "{message} names no {part:?}");
    }
    let generated = events.len() - 3;
    assert_eq!(
        format!("{terminal:?}"),
        finished(FinishReason::Error, None, 10, generated)
    );
}

/// A request that fails its validation is rejected as invalid at its arrival, and the scheduler
/// keeps nothing of it.
#[test]
fn a_request_failing_validation_is_rejected_at_arrival() {
    let mut harness = Deployment::tokens().build();
    let id = harness.submit(token(1, 10, 0));
    let events = harness.events(id);
    let [Event::Rejected { kind, message }] = &events[..] else {
        panic!("{events:?}");
    };
    assert_eq!(*kind, RejectionKind::Invalid);
    assert!(
        message.starts_with("invalid generation request: "),
        "{message}"
    );

    harness.run(5);
    assert_eq!(harness.events(id).len(), 1);
    assert!(harness.batches_of(id).is_empty());
}

/// A request that arrives while the waiting queue is at the policy's bound is rejected as
/// overloaded at its arrival, and kept nowhere (SD §3.2, §7.2 "Rejection messages").
#[test]
fn a_request_beyond_the_queue_bound_is_rejected_at_arrival_as_overloaded() {
    let mut harness = Deployment::tokens().slots(1).max_queued(1).build();
    let running = harness.submit(token(1, 6, 8));
    harness.run_until(10, |harness| !harness.tokens(running).is_empty());
    let waiting = harness.submit(token(2, 6, 2));
    let refused = harness.submit(token(3, 6, 2));
    let events = harness.events(refused);
    let [Event::Rejected { kind, message }] = &events[..] else {
        panic!("{events:?}");
    };
    assert_eq!(*kind, RejectionKind::Overloaded);
    assert_eq!(message, "scheduler waiting queue is full");
    harness.settle(100);
    assert_eq!(harness.tokens(waiting).len(), 2);
    assert!(harness.batches_of(refused).is_empty());
}

/// A token request to a deployment that holds no KV cache is rejected as invalid at its arrival.
#[test]
fn a_token_request_without_a_kv_cache_to_run_on_is_rejected_at_arrival() {
    let mut harness = Deployment::no_kv().build();
    let id = harness.submit(token(1, 10, 4));
    let events = harness.events(id);
    let [Event::Rejected { kind, message }] = &events[..] else {
        panic!("{events:?}");
    };
    assert_eq!(*kind, RejectionKind::Invalid);
    assert_eq!(message, "generation request requires worker KV resources");
}

/// A request that carries input images is rejected as invalid at its arrival by a deployment
/// whose groups encode no image; a text request beside it runs.
#[test]
fn a_request_with_input_images_no_group_encodes_is_rejected_at_arrival() {
    let mut harness = Deployment::tokens().build();
    let chat = harness.submit(chat_image(1, 12, 6, 4));
    let text = harness.submit(token(2, 12, 4));
    let events = harness.events(chat);
    let [Event::Rejected { kind, message }] = &events[..] else {
        panic!("{events:?}");
    };
    assert_eq!(*kind, RejectionKind::Invalid);
    assert!(message.contains("encodes images"), "{message}");

    harness.settle(100);
    assert!(harness.batches_of(chat).is_empty());
    assert_eq!(harness.tokens(text).len(), 4);
}

/// A request whose prompt needs more blocks than the whole cache holds is rejected as invalid
/// before it is queued, and is never scheduled or computed; the request behind it runs (the
/// architecture's recompute preemption: a request that can never fit).
#[test]
fn a_request_longer_than_the_whole_cache_is_rejected_and_the_queue_runs() {
    let mut harness = Deployment::tokens().kv_units(4).build();
    let long = harness.submit(token(1, 40, 4));
    let short = harness.submit(token(2, 6, 4));
    harness.settle(100);

    let events = harness.events(long);
    let [Event::Rejected { kind, message }] = &events[..] else {
        panic!("{events:?}");
    };
    assert_eq!(*kind, RejectionKind::Invalid);
    assert_eq!(message, "request exceeds total KV capacity");
    assert!(harness.batches_of(long).is_empty());
    let (tokens, _) = lifecycle(&harness, short);
    assert_eq!(tokens.len(), 4);
}

/// Requests cancelled at every point of their life (waiting, admitting, prefilling, decoding,
/// with calls in flight) each end once with `Cancelled`, are sent nothing after it, and give
/// back everything they held.
#[test]
fn requests_cancelled_at_every_point_of_their_life_each_end_once() {
    let mut harness = Deployment::tokens().slots(3).build();
    let ids: Vec<RequestId> = (1..=9)
        .map(|id| harness.submit(token(id, 12 + id as u32, 30)))
        .collect();

    for (step, id) in ids.iter().enumerate() {
        if step % 2 == 0 {
            harness.fake.hold();
        }
        harness.step();
        harness.apply(Message::Cancel(*id, FinishReason::Cancelled));
        harness.fake.resume();
    }
    harness.settle(200);

    for id in &ids {
        let events = harness.events(*id);
        let ends: Vec<&Event> = events
            .iter()
            .filter(|event| matches!(event, Event::Finished { .. }))
            .collect();
        assert_eq!(ends.len(), 1, "{events:?}");
        let Some(Event::Finished { reason, .. }) = events.last() else {
            panic!("request {} ended with {events:?}", id.0);
        };
        assert_eq!(*reason, FinishReason::Cancelled);
    }
}

/// Whether the scheduler held no request, as each `Output::Idle` it sent stated, in order.
fn idle_reports(harness: &Harness) -> Vec<bool> {
    harness
        .outputs()
        .iter()
        .filter_map(|output| match output {
            Output::Idle(idle) => Some(*idle),
            _ => None,
        })
        .collect()
}

/// The scheduler states each change of whether it holds any request (`Output::Idle`), which the
/// engine grants its GPUs to work beside serving by: it holds one from the step its first
/// request arrived in, whatever arrives after it, and none once every request ended; a scheduler
/// that never held a request states nothing.
#[test]
fn the_scheduler_states_each_change_of_holding_no_request() {
    let mut harness = Deployment::tokens().build();
    harness.step();
    assert!(idle_reports(&harness).is_empty(), "{}", harness.summary());

    harness.submit(token(1, 10, 4));
    harness.step();
    assert_eq!(idle_reports(&harness), [false], "{}", harness.summary());

    harness.submit(token(2, 10, 4));
    harness.settle(100);
    assert_eq!(
        idle_reports(&harness),
        [false, true],
        "{}",
        harness.summary()
    );

    harness.submit(token(3, 10, 4));
    harness.settle(100);
    assert_eq!(
        idle_reports(&harness),
        [false, true, false, true],
        "{}",
        harness.summary()
    );
}

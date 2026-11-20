//! `update`, `responded` and the ends of a request over the scheduler of
//! `scheduler::tests::bench`: request 1, attached to group A in slot row 3 under `OWNER_A`,
//! with a prompt of three tokens and room for four more. Its requests hold no keys and no
//! blocks, so no call commits or gives up a block.

use crate::batch::{
    Batch, BatchId, BatchOutput, CallOutput, CallStatus, Columns, ErrorCode, Extent, Phase, Row,
    Shape, TimingCounters, Variant,
};
use crossbeam_channel::Receiver;
use proto::request::{
    Event, FinishReason, MigrationCause, RejectionKind, RequestId, StopReason, TokenLogprob,
};
use storage::runtime::{self, Cause, Completion, OwnerId};

use super::super::kv::{Cached, DEVICE};
use super::super::tests::{A, B, Bench, OWNER_A, bench};
use super::super::{Blocks, Output, RequestStatus};

const ID: RequestId = RequestId(1);
const EOS: u32 = 2;
const OWNER_B: OwnerId = OwnerId(11);

/// The bench, with the scheduler's outputs to read.
fn scheduler() -> (Bench, Receiver<Output>) {
    let mut bench = bench(4096);
    let (output, outputs) = crossbeam_channel::unbounded();
    bench.scheduler.output = output;
    (bench, outputs)
}

/// Request 1 running on group A, which serves `phases`, with its prompt computed.
fn running(bench: &mut Bench, phases: &[Phase]) {
    bench.attach(&[(A, OWNER_A, 3)]);
    let scheduler = &mut bench.scheduler;
    let group = &mut scheduler.groups[0];
    group.capacity_mut().phases = phases.iter().map(|phase| 1 << phase.index()).sum();
    group.capacity_mut().eos_token_ids = vec![EOS];

    let request = scheduler.requests.get_mut(&ID).unwrap();
    request.set_status_for_test(RequestStatus::Running);
    request.set_queued_for_test(false);
    for phase in phases {
        request.placement_mut_for_test()[phase.index()] = Some(A);
    }
    request.set_computed_tokens_for_test(3);
    scheduler.running.push(ID);
}

/// Hands `calls` calls of `phase` of request 1 to group A, each of `tokens` tokens, as
/// `schedule` does.
fn schedule(bench: &mut Bench, phase: Phase, calls: u32, tokens: u32) {
    let request = bench.scheduler.requests.get_mut(&ID).unwrap();
    request.scheduled_mut_for_test()[phase.index()] += calls;
    let computed = request.num_computed_tokens() + calls * tokens;
    request.set_computed_tokens_for_test(computed);
    bench.scheduler.groups[0].add_in_flight_for_test(calls);
}

/// A batch of group A with request 1's call of `phase`: `tokens` tokens from cache position
/// `start`.
fn batch(phase: Phase, start: u32, tokens: u32) -> Batch {
    let mut columns = Columns::default();
    columns.rows.calls.push(Row {
        slot: 3,
        kind: phase,
        cache_group: 0,
        rows: 0..1,
    });
    columns.rows.query_offsets = vec![0, tokens as i32];
    columns.rows.positions = (start..start + tokens).map(|at| at as i32).collect();
    columns.rows.cache_positions = columns.rows.positions.clone();
    columns.rows.seq_lens = vec![(start + tokens) as i32];
    columns.rows.logits_rows = vec![tokens as i32 - 1];
    columns.input_ids = vec![1; tokens as usize];
    Batch {
        id: BatchId(7),
        group: A,
        phase,
        kernels: 0,
        schedule: 0,
        revision: 0,
        copy_budget: proto::config::DEFAULT_COPY_BUDGET,
        shape: Shape {
            rows: 1,
            tokens,
            variant: Variant::DecodeGreedy,
            extent: Extent::None,
        },
        requests: vec![ID],
        columns,
        media: Vec::new(),
        new_slots: Vec::new(),
    }
}

fn output(tokens: &[u32]) -> CallOutput {
    CallOutput {
        status: CallStatus::Ok,
        error_code: None,
        error_message: None,
        tokens: tokens.to_vec(),
        step_index: 0,
        cache_computed_len: 0,
        cache_visible_len: 0,
        token_logprobs: Vec::new(),
        prompt_logprobs: Vec::new(),
        media_output: None,
        draft_token_ids: Vec::new(),
    }
}

fn failed(code: ErrorCode, message: Option<&str>) -> CallOutput {
    CallOutput {
        status: CallStatus::Error,
        error_code: Some(code),
        error_message: message.map(str::to_owned),
        ..output(&[])
    }
}

/// Applies `call` as the output of `batch`.
fn apply(bench: &mut Bench, batch: Batch, call: CallOutput) {
    let output = BatchOutput {
        calls: vec![call],
        timing: TimingCounters::default(),
        forward_stats: None,
    };
    bench.scheduler.update(batch, Ok(output));
}

/// The events sent to request 1 so far.
fn events(outputs: &Receiver<Output>) -> Vec<Event> {
    outputs
        .try_iter()
        .flat_map(|output| match output {
            Output::Events(events) => events,
            _ => Vec::new(),
        })
        .filter_map(|(id, event)| (id == ID).then_some(event))
        .collect()
}

/// Writes the requests the scheduler holds, responds to them in order with `completions`, and
/// applies the responses; returns the requests written.
fn respond(bench: &mut Bench, completions: &[Completion]) -> Vec<runtime::Request> {
    bench.scheduler.post().unwrap();
    let taken = bench.take();
    for ((id, _), completion) in taken.iter().zip(completions) {
        bench.complete(*id, completion);
    }
    while let Some((id, owner, request, completion)) = bench.scheduler.next_completion().unwrap() {
        bench.scheduler.responded(id, owner, request, completion);
    }
    taken.into_iter().map(|(_, request)| request).collect()
}

fn detach(owner: OwnerId) -> runtime::Request {
    runtime::Request::Detach {
        owner,
        after: Vec::new(),
    }
}

fn input(bench: &mut Bench) -> &mut proto::request::GenerationRequest {
    let request = bench.scheduler.requests.get_mut(&ID).unwrap();
    match request.input_mut_for_test() {
        proto::request::Request::Generation(input) => input,
        proto::request::Request::Diffusion(_) => unreachable!("request 1 is a token request"),
    }
}

/// A decode's token is appended and sent; an end-of-sequence token is not sent, ends the
/// request with the usage it generated, and its owner is detached through the
/// executor once no call of it is in flight.
#[test]
fn a_decode_sends_its_token_and_an_end_of_sequence_token_finishes_the_request() {
    let (mut bench, outputs) = scheduler();
    running(&mut bench, &[Phase::Prefill, Phase::Decode]);

    schedule(&mut bench, Phase::Decode, 1, 1);
    apply(&mut bench, batch(Phase::Decode, 3, 1), output(&[7]));
    let sent = events(&outputs);
    assert!(matches!(
        sent[..],
        [Event::TextToken {
            id: 7,
            logprob: None
        }]
    ));
    let request = &bench.scheduler.requests[&ID];
    assert_eq!(request.all_tokens(), [1, 2, 3, 7]);
    assert_eq!(request.completed_count(Phase::Decode), 1);
    assert_eq!(bench.scheduler.groups[0].in_flight(), 0);

    schedule(&mut bench, Phase::Decode, 1, 1);
    apply(&mut bench, batch(Phase::Decode, 4, 1), output(&[EOS]));
    let sent = events(&outputs);
    assert!(matches!(
        sent[..],
        [Event::Finished {
            reason: FinishReason::Eos,
            stop_reason: None,
            prompt_tokens: 3,
            completion_tokens: 2,
        }]
    ));
    assert!(bench.scheduler.requests.is_empty());
    assert!(bench.scheduler.running.is_empty());
    assert_eq!(bench.stamps(), [(A, detach(OWNER_A))]);
}

/// Under `ignore_eos` an end-of-sequence token is a generated token: the one that reaches the
/// request's limit is sent with its logprob before the request finishes, so every token the
/// usage counts is streamed.
#[test]
fn an_end_of_sequence_token_at_the_limit_is_sent_under_ignore_eos() {
    let (mut bench, outputs) = scheduler();
    running(&mut bench, &[Phase::Prefill, Phase::Decode]);
    let generation = input(&mut bench);
    generation.sampling.ignore_eos = true;
    generation.max_und_tokens = 2;

    schedule(&mut bench, Phase::Decode, 1, 1);
    apply(&mut bench, batch(Phase::Decode, 3, 1), output(&[EOS]));
    schedule(&mut bench, Phase::Decode, 1, 1);
    apply(&mut bench, batch(Phase::Decode, 4, 1), output(&[EOS]));
    let sent = events(&outputs);
    assert!(
        matches!(
            sent[..],
            [
                Event::TextToken { id: EOS, .. },
                Event::TextToken { id: EOS, .. },
                Event::Finished {
                    reason: FinishReason::MaxTokens,
                    completion_tokens: 2,
                    ..
                }
            ]
        ),
        "{sent:?}"
    );
}

/// A prompt chunk that samples nothing states the position it committed, which the daemon
/// keeps in the request's record; the chunk that samples states its position by its token.
#[test]
fn a_prompt_chunk_that_samples_nothing_states_its_committed_position() {
    let (mut bench, outputs) = scheduler();
    running(&mut bench, &[Phase::Prefill, Phase::Decode]);
    bench
        .scheduler
        .requests
        .get_mut(&ID)
        .unwrap()
        .set_computed_tokens_for_test(0);

    schedule(&mut bench, Phase::Prefill, 1, 2);
    apply(&mut bench, batch(Phase::Prefill, 0, 2), output(&[]));
    assert!(matches!(
        events(&outputs)[..],
        [Event::Commit {
            num_computed_tokens: 2
        }]
    ));

    schedule(&mut bench, Phase::Prefill, 1, 1);
    apply(&mut bench, batch(Phase::Prefill, 2, 1), output(&[7]));
    assert!(matches!(
        events(&outputs)[..],
        [Event::TextToken { id: 7, .. }]
    ));
}

/// A request that finished keeps what it holds while a call of it is in flight; that call's
/// output is dropped when it returns, and only then is its owner detached.
#[test]
fn a_finished_requests_call_in_flight_is_dropped_and_then_its_blocks_are_given_up() {
    let (mut bench, outputs) = scheduler();
    running(&mut bench, &[Phase::Prefill, Phase::Decode]);
    schedule(&mut bench, Phase::Decode, 2, 1);

    apply(&mut bench, batch(Phase::Decode, 3, 1), output(&[EOS]));
    assert!(matches!(
        events(&outputs)[..],
        [Event::Finished {
            reason: FinishReason::Eos,
            ..
        }]
    ));
    assert_eq!(
        bench.scheduler.requests[&ID].status(),
        RequestStatus::Finished
    );
    assert!(bench.stamps().is_empty());

    apply(&mut bench, batch(Phase::Decode, 4, 1), output(&[9]));
    assert!(events(&outputs).is_empty());
    assert!(bench.scheduler.requests.is_empty());
    assert_eq!(bench.stamps(), [(A, detach(OWNER_A))]);
}

/// A verification took its committed token and two drafts; the one draft it rejected was not
/// computed, and its drafter's proposals are the next verification's.
#[test]
fn a_verification_takes_back_the_drafts_it_rejected() {
    let (mut bench, outputs) = scheduler();
    running(&mut bench, &[Phase::Prefill, Phase::Verify]);
    schedule(&mut bench, Phase::Verify, 1, 3);
    assert_eq!(bench.scheduler.requests[&ID].num_computed_tokens(), 6);

    let call = CallOutput {
        draft_token_ids: vec![11, 12],
        ..output(&[5, 6])
    };
    apply(&mut bench, batch(Phase::Verify, 3, 3), call);

    let request = &bench.scheduler.requests[&ID];
    assert_eq!(request.num_computed_tokens(), 5);
    assert_eq!(request.all_tokens(), [1, 2, 3, 5, 6]);
    assert_eq!(request.spec_token_ids_for_test(), [11, 12]);
    assert_eq!(events(&outputs).len(), 2);
}

/// A token's scores go to a request that asked for them, cut to the token and the one most
/// likely candidate it asked for; the token's own score is its `logprob`.
#[test]
fn a_token_carries_the_scores_its_request_asked_for() {
    let (mut bench, outputs) = scheduler();
    running(&mut bench, &[Phase::Prefill, Phase::Decode]);
    input(&mut bench).sampling.n_logprobs = 1;
    schedule(&mut bench, Phase::Decode, 1, 1);

    let entry = |token_id, logprob| TokenLogprob {
        token_id,
        logprob,
        rank: 1,
    };
    let call = CallOutput {
        token_logprobs: vec![vec![
            entry(7, -0.5),
            entry(8, -0.4),
            entry(7, -0.5),
            entry(9, -2.0),
        ]],
        ..output(&[7])
    };
    apply(&mut bench, batch(Phase::Decode, 3, 1), call);

    let sent = events(&outputs);
    assert!(matches!(
        sent[..],
        [
            Event::TextToken {
                id: 7,
                logprob: Some(-0.5)
            },
            Event::TokenLogprobs { id: 7, .. }
        ]
    ));
    let Event::TokenLogprobs { candidates, .. } = &sent[1] else {
        unreachable!()
    };
    let kept: Vec<u32> = candidates.iter().map(|entry| entry.token_id).collect();
    assert_eq!(kept, [7, 8]);
}

/// The chunk that ends a prompt sends the prompt's scores at every position but the first,
/// then the token it sampled; a chunk that scored another count of positions fails the
/// request.
#[test]
fn a_prompt_is_scored_at_every_position_but_its_first() {
    let scored = |positions: usize| {
        let (mut bench, outputs) = scheduler();
        running(&mut bench, &[Phase::Prefill, Phase::Decode]);
        let request = bench.scheduler.requests.get_mut(&ID).unwrap();
        request.set_computed_tokens_for_test(0);
        input(&mut bench).sampling.n_prompt_logprobs = 1;
        schedule(&mut bench, Phase::Prefill, 1, 3);

        let mut prefill = batch(Phase::Prefill, 0, 3);
        prefill.columns.targets = vec![2, 3, -1];
        let entries = vec![
            TokenLogprob {
                token_id: 2,
                logprob: -0.1,
                rank: 1,
            },
            TokenLogprob {
                token_id: 4,
                logprob: -0.2,
                rank: 2,
            },
            TokenLogprob {
                token_id: 5,
                logprob: -0.3,
                rank: 3,
            },
        ];
        let call = CallOutput {
            prompt_logprobs: vec![entries; positions],
            ..output(&[7])
        };
        apply(&mut bench, prefill, call);
        events(&outputs)
    };

    let sent = scored(2);
    let [
        Event::PromptLogprobs { positions },
        Event::TextToken { id: 7, .. },
    ] = &sent[..]
    else {
        panic!("{sent:?}");
    };
    assert_eq!(positions.len(), 2);
    assert!(positions.iter().all(|position| position.entries.len() == 2));

    assert!(matches!(
        scored(1)[..],
        [Event::Finished {
            reason: FinishReason::Error,
            ..
        }]
    ));
}

/// The error rules of a call: an input the rank refused rejects the request as invalid; any
/// other failure, a numerical fault included, fails it with a message naming the call, and a
/// numerical fault reports the batch; a rank that can no longer serve stops the scheduler.
#[test]
fn a_failed_call_ends_its_request_by_its_class() {
    let fail = |call: CallOutput| {
        let (mut bench, outputs) = scheduler();
        running(&mut bench, &[Phase::Prefill, Phase::Decode]);
        schedule(&mut bench, Phase::Decode, 1, 1);
        apply(&mut bench, batch(Phase::Decode, 3, 1), call);
        assert!(bench.scheduler.requests.is_empty() || bench.scheduler.stopped);
        outputs.try_iter().collect::<Vec<Output>>()
    };

    // A batch's events leave as one output, ahead of what the batch reports besides.
    let rejected = fail(failed(ErrorCode::InputError, Some("bad image")));
    assert!(matches!(
        &rejected[..],
        [Output::Events(events)] if matches!(
            &events[..],
            [(ID, Event::Rejected { kind: RejectionKind::Invalid, message })]
                if message == "bad image"
        )
    ));

    let computed = fail(failed(ErrorCode::ComputeError, None));
    assert!(matches!(
        &computed[..],
        [Output::Events(events)] if matches!(
            &events[..],
            [
                (ID, Event::Error { message }),
                (ID, Event::Finished { reason: FinishReason::Error, .. }),
            ] if message == "call 7.0 (Decode) failed: compute_error"
        )
    ));

    let faulted = fail(failed(ErrorCode::NumericalFault, None));
    assert!(matches!(
        &faulted[..],
        [Output::Events(events), Output::NumericalFault(BatchId(7), requests)]
            if requests == &[ID] && matches!(
                &events[..],
                [
                    (ID, Event::Error { .. }),
                    (ID, Event::Finished { reason: FinishReason::Error, .. }),
                ]
            )
    ));

    let lost = fail(failed(ErrorCode::FatalWorkerFailure, None));
    assert!(
        lost.iter()
            .any(|output| matches!(output, Output::Failed(_)))
    );
}

/// An output that names other calls than its batch is the executor's defect.
#[test]
fn an_output_of_other_calls_than_its_batch_stops_the_scheduler() {
    let (mut bench, outputs) = scheduler();
    running(&mut bench, &[Phase::Prefill, Phase::Decode]);
    schedule(&mut bench, Phase::Decode, 1, 1);
    let output = BatchOutput {
        calls: Vec::new(),
        timing: TimingCounters::default(),
        forward_stats: None,
    };
    bench
        .scheduler
        .update(batch(Phase::Decode, 3, 1), Ok(output));
    assert!(
        outputs
            .try_iter()
            .any(|output| matches!(output, Output::Failed(_)))
    );
}

/// Under stop strings a request's `Finished` waits until the daemon's decoder passed every
/// token it published, the unpublished end-of-sequence token aside; a stop string the decoder
/// matched meanwhile turns it into a `Stop`.
#[test]
fn stop_strings_hold_the_finish_for_the_decoder() {
    let finish = || {
        let (mut bench, outputs) = scheduler();
        running(&mut bench, &[Phase::Prefill, Phase::Decode]);
        input(&mut bench).stop_strings = vec!["end".to_owned()];
        schedule(&mut bench, Phase::Decode, 1, 1);
        apply(&mut bench, batch(Phase::Decode, 3, 1), output(&[7]));
        schedule(&mut bench, Phase::Decode, 1, 1);
        apply(&mut bench, batch(Phase::Decode, 4, 1), output(&[EOS]));
        assert!(matches!(
            events(&outputs)[..],
            [Event::TextToken { id: 7, .. }]
        ));
        assert!(bench.scheduler.requests.contains_key(&ID));
        (bench, outputs)
    };

    let (mut bench, outputs) = finish();
    bench.scheduler.acknowledge(ID, 1);
    assert!(matches!(
        events(&outputs)[..],
        [Event::Finished {
            reason: FinishReason::Eos,
            ..
        }]
    ));
    assert!(bench.scheduler.requests.is_empty());

    let (mut bench, outputs) = finish();
    bench.scheduler.cancel(ID, FinishReason::Stop);
    assert!(matches!(
        events(&outputs)[..],
        [Event::Finished {
            reason: FinishReason::Stop,
            stop_reason: None,
            ..
        }]
    ));
    assert!(bench.scheduler.requests.is_empty());
}

/// A cancelled waiting request is gone at once and generated nothing here; a cancelled
/// running request's `Finished` is sent at once and its blocks wait for its call in flight.
#[test]
fn a_cancel_ends_a_request_at_once() {
    let (mut bench, outputs) = scheduler();
    bench.attach(&[]);
    bench
        .scheduler
        .requests
        .get_mut(&ID)
        .unwrap()
        .set_status_for_test(RequestStatus::Waiting);
    bench.scheduler.waiting.push_back(ID);
    bench.scheduler.cancel(ID, FinishReason::Cancelled);
    assert!(matches!(
        events(&outputs)[..],
        [Event::Finished {
            reason: FinishReason::Cancelled,
            prompt_tokens: 3,
            completion_tokens: 0,
            ..
        }]
    ));
    assert!(bench.scheduler.requests.is_empty() && bench.scheduler.waiting.is_empty());

    let (mut bench, outputs) = scheduler();
    running(&mut bench, &[Phase::Prefill, Phase::Decode]);
    schedule(&mut bench, Phase::Decode, 1, 1);
    bench.scheduler.cancel(ID, FinishReason::Aborted);
    assert!(matches!(
        events(&outputs)[..],
        [Event::Finished {
            reason: FinishReason::Aborted,
            ..
        }]
    ));
    assert!(bench.stamps().is_empty());
    apply(&mut bench, batch(Phase::Decode, 3, 1), output(&[7]));
    assert!(events(&outputs).is_empty());
    assert_eq!(bench.stamps(), [(A, detach(OWNER_A))]);
}

/// An admission records each owner's slot from its `Attached`; a `Full` returns the request
/// to its place in the waiting queue, placed nowhere and holding nothing, with every owner of
/// the admission that exists detached.
#[test]
fn a_full_returns_an_admission_to_the_queue_detached() {
    let (mut bench, _outputs) = scheduler();
    bench.attach(&[(A, OWNER_A, 0), (B, OWNER_B, 0)]);
    let scheduler = &mut bench.scheduler;
    scheduler.waiting.push_back(ID);
    let request = scheduler.requests.get_mut(&ID).unwrap();
    request.set_pending_for_test(2);
    request.placement_mut_for_test()[Phase::Prefill.index()] = Some(A);
    request.placement_mut_for_test()[Phase::Decode.index()] = Some(B);
    scheduler.groups[0].set_num_requests_for_test(1);
    scheduler.groups[1].set_num_requests_for_test(1);
    for (owner, group) in [(OWNER_A, A), (OWNER_B, B)] {
        scheduler.submit(runtime::Request::Attach { owner, group });
    }

    // Both `Attach`es are written together; the first is responded to.
    bench.scheduler.post().unwrap();
    let [(first, _), (second, _)] = bench.take()[..] else {
        panic!("the two `Attach`es are written");
    };
    bench.complete(first, &Completion::Attached { slot: 5 });
    respond(&mut bench, &[]);
    let request = &bench.scheduler.requests[&ID];
    assert_eq!(request.attachment(OWNER_A), Some((A, 5)));
    assert_eq!(request.pending(), 1);

    // The second `Attach`'s response arrives now.
    bench.complete(second, &Completion::Full { region: 7 });
    while let Some((id, owner, request, completion)) = bench.scheduler.next_completion().unwrap() {
        bench.scheduler.responded(id, owner, request, completion);
    }

    let scheduler = &bench.scheduler;
    let request = &scheduler.requests[&ID];
    assert_eq!(request.status(), RequestStatus::Waiting);
    assert!(request.is_queued() && request.attached_groups().is_empty() && request.pending() == 0);
    assert!(request.placement_for_test().iter().all(Option::is_none));
    assert_eq!(scheduler.waiting, [ID]);
    assert!(scheduler.owners.is_empty());
    assert_eq!(scheduler.groups[0].num_requests(), 0);
    assert_eq!(scheduler.groups[1].num_requests(), 0);
    assert_eq!(bench.stamps(), [(A, detach(OWNER_A))]);
}

/// An admitted request runs from its hit, which its scheduling event reports as its cached
/// tokens, and leaves the waiting queue.
#[test]
fn an_admitted_request_runs_from_its_hit() {
    let (mut bench, outputs) = scheduler();
    bench.attach(&[(A, OWNER_A, 3)]);
    let scheduler = &mut bench.scheduler;
    scheduler.waiting.push_back(ID);
    scheduler
        .requests
        .get_mut(&ID)
        .unwrap()
        .set_cached_tokens_for_test(2);

    scheduler.admitted(ID);
    let request = &scheduler.requests[&ID];
    assert_eq!(request.status(), RequestStatus::Running);
    assert_eq!(request.num_computed_tokens(), 2);
    assert!(!request.is_queued());
    assert!(scheduler.waiting.is_empty());
    assert_eq!(scheduler.running, [ID]);
    let sent = events(&outputs);
    let [
        Event::Scheduled {
            queued_at,
            scheduled_at,
            cached_tokens,
        },
    ] = sent[..]
    else {
        panic!("{sent:?}");
    };
    assert!(0.0 < queued_at && queued_at <= scheduled_at);
    assert_eq!(cached_tokens, 2);
}

/// A request that transfers lends its owner's blocks once its prompt is computed and its first
/// token sampled: the `Lend` is stamped by the group whose device block table holds them, and
/// once the lend took effect the request ends as migratable with the lend, which names the
/// owner and the tokens it holds; the owner is the lend's from then on, so no `Detach` of it
/// follows.
#[test]
fn a_request_that_transfers_lends_its_blocks_and_ends_with_the_lend() {
    let (mut bench, outputs) = scheduler();
    prefilled(&mut bench);

    let lease = u64::try_from(bench.scheduler.config.lease.as_nanos()).unwrap();
    let lend = runtime::Request::Lend {
        owner: OWNER_A,
        lease,
        after: Vec::new(),
    };
    assert_eq!(bench.stamps(), [(A, lend)]);
    assert_eq!(
        bench.scheduler.requests[&ID].status(),
        RequestStatus::WaitingForRemoteKvs
    );
    assert!(matches!(
        events(&outputs)[..],
        [Event::TextToken { id: 7, .. }]
    ));

    stamp_lend(&mut bench, lease);
    let responded = respond(&mut bench, &[Completion::Done]);
    assert!(matches!(responded[..], [runtime::Request::Lend { .. }]));
    let [
        Event::Migratable {
            cause: MigrationCause::Handoff,
            lend: Some(lend),
            ..
        },
    ] = &events(&outputs)[..]
    else {
        panic!("the request did not end with its lend");
    };
    assert_eq!((lend.owner, lend.tokens), (OWNER_A.0, 3));
    assert!(bench.scheduler.requests.is_empty());
    assert!(
        respond(&mut bench, &[]).is_empty(),
        "no detach of the lent owner"
    );
}

/// A scheduler that fails tells the engine (`Output::Failed`) before it ends a running request
/// as migratable: the engine then tells its daemons that it failed before the request leaves
/// it, so no daemon submits the request to the failing engine again.
#[test]
fn a_failed_scheduler_tells_the_engine_before_its_requests_leave_as_migratable() {
    let (mut bench, outputs) = scheduler();
    running(&mut bench, &[Phase::Decode]);

    bench.scheduler.fail(super::super::Error::Executor(
        "a worker was lost".to_owned(),
    ));

    let order: Vec<&str> = outputs
        .try_iter()
        .flat_map(|output| match output {
            Output::Failed(_) => vec!["failed"],
            Output::Events(events) => events
                .into_iter()
                .filter(|(id, event)| {
                    *id == ID
                        && matches!(
                            event,
                            Event::Migratable {
                                cause: MigrationCause::Loss,
                                ..
                            }
                        )
                })
                .map(|_| "migratable")
                .collect(),
            _ => Vec::new(),
        })
        .collect();
    assert_eq!(order, ["failed", "migratable"]);
}

/// Request 1, which transfers, prefilled on group A: its prompt's one chunk returned its first
/// token.
fn prefilled(bench: &mut Bench) {
    running(bench, &[Phase::Prefill, Phase::Decode]);
    input(bench).transfer = true;
    bench
        .scheduler
        .requests
        .get_mut(&ID)
        .unwrap()
        .set_computed_tokens_for_test(0);

    schedule(bench, Phase::Prefill, 1, 3);
    apply(bench, batch(Phase::Prefill, 0, 3), output(&[7]));
}

/// Group A's workers return request 1's `Lend`, stamped.
fn stamp_lend(bench: &mut Bench, lease: u64) {
    bench.scheduler.stamped(vec![runtime::Request::Lend {
        owner: OWNER_A,
        lease,
        after: vec![(A, 9)],
    }]);
}

/// A running request's `Allocate` that found no room asks for nothing beyond what it holds.
#[test]
fn an_allocate_that_found_no_room_leaves_its_class_short() {
    let (mut bench, _outputs) = scheduler();
    running(&mut bench, &[Phase::Prefill, Phase::Decode]);
    let blocks = &mut bench
        .scheduler
        .requests
        .get_mut(&ID)
        .unwrap()
        .blocks_mut_for_test()[0];
    blocks.end = 2;
    blocks.asked = 3;
    bench.scheduler.submit(runtime::Request::Allocate {
        owner: OWNER_A,
        class: 0,
        at: 2,
        count: 1,
        units: 0,
    });
    respond(&mut bench, &[Completion::Full { region: 4 }]);
    let blocks = bench.scheduler.requests[&ID].blocks_for_test()[0];
    assert_eq!((blocks.end, blocks.asked), (2, 2));
}

/// A refusal of what the scheduler chose from its own counts stops it; a key `cache` believed
/// held is a miss the admission goes on from.
#[test]
fn a_refusal_is_a_miss_only_for_what_cache_believed() {
    let (mut bench, outputs) = scheduler();
    bench.attach(&[(A, OWNER_A, 3)]);
    bench
        .scheduler
        .requests
        .get_mut(&ID)
        .unwrap()
        .set_pending_for_test(2);
    bench.scheduler.submit(runtime::Request::Clone {
        owner: OWNER_A,
        class: 0,
        at: 0,
        key: super::super::tests::key(1),
    });
    respond(&mut bench, &[Completion::Refused { cause: Cause::Key }]);
    assert_eq!(bench.scheduler.requests[&ID].pending(), 1);
    assert!(!bench.scheduler.stopped);

    bench.scheduler.submit(runtime::Request::Allocate {
        owner: OWNER_A,
        class: 0,
        at: 0,
        count: 1,
        units: 0,
    });
    respond(
        &mut bench,
        &[Completion::Refused {
            cause: Cause::Position,
        }],
    );
    assert!(bench.scheduler.stopped);
    assert!(
        outputs
            .try_iter()
            .any(|output| matches!(output, Output::Failed(_)))
    );
}

/// A `Resize` the engine asked for is responded to at its `Resized` with the units the region
/// reached, which set the region's capacity.
#[test]
fn a_resize_is_responded_to_at_its_resized() {
    let (mut bench, outputs) = scheduler();
    let (reply, replied) = crossbeam_channel::bounded(1);
    bench.scheduler.resizing.push((5, Some(reply)));
    bench.scheduler.submit(runtime::Request::Resize {
        region: 5,
        units: 32,
    });
    respond(
        &mut bench,
        &[Completion::Resized {
            units: 30,
            evicted: Vec::new(),
        }],
    );
    assert_eq!(replied.try_recv(), Ok(30));
    assert_eq!(bench.scheduler.kv.capacity(1), 30);
    assert!(bench.scheduler.resizing.is_empty());
    assert!(
        !outputs
            .try_iter()
            .any(|output| matches!(output, Output::Shrunk(..)))
    );
}

/// A `Bound` the engine asked for is responded to once a `Resized` states that the region holds
/// no more than the bound: a shrink that stopped short owes the reply, and the shrink that
/// follows as units come free pays it.
#[test]
fn a_bound_is_responded_to_once_the_region_reached_it() {
    let (mut bench, outputs) = scheduler();
    let (reply, replied) = crossbeam_channel::bounded(1);
    bench.scheduler.bound(5, 30, reply);
    let resized = |units| Completion::Resized {
        units,
        evicted: Vec::new(),
    };

    // Requests still hold two units past the bound.
    respond(&mut bench, &[resized(32)]);
    assert_eq!(bench.scheduler.kv.capacity(1), 32);
    assert!(replied.try_recv().is_err());

    // The scheduler's own shrink toward the bound reaches it once they let them go.
    bench.scheduler.resizing.push((5, None));
    bench.scheduler.submit(runtime::Request::Resize {
        region: 5,
        units: 30,
    });
    respond(&mut bench, &[resized(30)]);
    assert_eq!(replied.try_recv(), Ok(30));
    assert!(bench.scheduler.bounded.is_empty());
    assert!(
        !outputs
            .try_iter()
            .any(|output| matches!(output, Output::Shrunk(..)))
    );
}

/// A drain ends the bounds, so a `Bound` still owed is responded to with what its region holds.
#[test]
fn a_drain_responds_to_the_bounds_it_ends() {
    let (mut bench, _outputs) = scheduler();
    let (reply, replied) = crossbeam_channel::bounded(1);
    bench.scheduler.bound(5, 10, reply);
    respond(
        &mut bench,
        &[Completion::Resized {
            units: 32,
            evicted: Vec::new(),
        }],
    );
    assert!(replied.try_recv().is_err());

    let (drained, _) = crossbeam_channel::bounded(1);
    bench.scheduler.drain(
        MigrationCause::Drain,
        Some(std::time::Instant::now()),
        false,
        drained,
    );
    assert_eq!(replied.try_recv(), Ok(32));
}

/// The events a consumer took return their credit, never beyond the window.
#[test]
fn consumed_events_return_their_credit() {
    let (mut bench, _outputs) = scheduler();
    running(&mut bench, &[Phase::Prefill, Phase::Decode]);
    bench
        .scheduler
        .requests
        .get_mut(&ID)
        .unwrap()
        .set_event_credit_for_test(60);
    bench.scheduler.send(
        ID,
        Event::TextToken {
            id: 7,
            logprob: None,
        },
    );
    assert_eq!(bench.scheduler.requests[&ID].event_credit(), 59);
    bench.scheduler.consumed(ID, 3);
    assert_eq!(bench.scheduler.requests[&ID].event_credit(), 62);
    bench.scheduler.consumed(ID, 10);
    assert_eq!(bench.scheduler.requests[&ID].event_credit(), 64);
}

/// Outputs of one phase are counted in the order their calls were scheduled, those that
/// returned ahead of an earlier call once it returned.
#[test]
fn outputs_are_counted_in_call_order() {
    let (mut bench, _outputs) = scheduler();
    bench.attach(&[]);
    let request = bench.scheduler.requests.get_mut(&ID).unwrap();
    request.complete(Phase::VideoEncode, 1);
    request.complete(Phase::VideoEncode, 2);
    assert_eq!(request.completed_count(Phase::VideoEncode), 0);
    request.complete(Phase::VideoEncode, 0);
    assert_eq!(request.completed_count(Phase::VideoEncode), 3);
    assert!(request.early_for_test().is_empty());
    request.complete(Phase::VideoEncode, 1);
    assert_eq!(request.completed_count(Phase::VideoEncode), 3);
}

/// A block a request's `Commit` left private to it, responded to with `Duplicate`, was never counted as
/// held by it (BP §9, R4): giving the request up leaves the cached block to its other holder,
/// out of the eviction order.
#[test]
fn a_duplicate_is_given_up_without_unpinning_the_cached_block() {
    let (mut bench, _outputs) = scheduler();
    running(&mut bench, &[Phase::Prefill, Phase::Decode]);
    // Another request of the scheduler holds the block cached under key 1 in group A.
    let key = super::super::tests::key(1);
    let cached = Cached {
        key,
        class: 0,
        tokens: 16,
        tiers: DEVICE,
        groups: 1 << A.0,
        pins: 1,
        last_used: 1,
        refused: None,
    };
    bench.scheduler.kv.insert(cached);
    let request = bench.scheduler.requests.get_mut(&ID).unwrap();
    *request.keys_mut_for_test() = vec![vec![key]];
    request.blocks_mut_for_test()[0] = Blocks {
        first: 0,
        shared: 1,
        end: 1,
        asked: 1,
    };

    let commit = |after| runtime::Request::Commit {
        owner: OWNER_A,
        class: 0,
        at: 0,
        key,
        tokens: 16,
        after,
    };
    bench.scheduler.submit(commit(Vec::new()));
    bench.stamps();
    bench.scheduler.stamped(vec![commit(vec![(A, 1)])]);
    assert_eq!(respond(&mut bench, &[Completion::Duplicate]).len(), 1);

    bench.scheduler.cancel(ID, FinishReason::Cancelled);
    bench.scheduler.install_victims();
    let written = respond(&mut bench, &[]);
    assert!(
        !written
            .iter()
            .any(|request| matches!(request, runtime::Request::Victims { .. })),
        "the block is still held: {written:?}"
    );
}

/// A stop token ends the request with `Stop`, unpublished without `include_stop_token`.
#[test]
fn a_stop_token_ends_the_request_unpublished() {
    let (mut bench, outputs) = scheduler();
    running(&mut bench, &[Phase::Prefill, Phase::Decode]);
    input(&mut bench).stop_token_ids = vec![9];
    schedule(&mut bench, Phase::Decode, 1, 1);
    apply(&mut bench, batch(Phase::Decode, 3, 1), output(&[9]));
    assert!(matches!(
        events(&outputs)[..],
        [Event::Finished {
            reason: FinishReason::Stop,
            stop_reason: Some(StopReason::Token(9)),
            completion_tokens: 1,
            ..
        }]
    ));
}

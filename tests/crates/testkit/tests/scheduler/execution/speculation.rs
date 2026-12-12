//! Speculation: a deployment whose token groups verify in place of decoding. The proposals stay on
//! the device (`hlse::progress::Commit`): the host learns only what each call committed.
//!
//! How many drafts a verification carries is the model's `next` to state; a deployment that
//! registers no model progresses one position a call with its group's progress function, here a
//! verification. The drafter of these cases ([`drafter`]) proposes the tokens the model samples
//! next, of which the first `right` are right. The model's token at a logical position is the
//! fake's draw there, so a request generates the same tokens whatever it speculates.

use std::sync::Arc;

use crossbeam_channel::bounded;
use engine::batch::philox::DrawAddress;
use engine::batch::{Numerics, ScheduleOutput};
use engine::scheduler::Message;
use hlse_core::contexts::ContextDecl;
use proto::request::{Event, RequestId};
use storage::key::Digest;
use storage::runtime::{Completion, Request};
use testkit::executor::output_of;
use testkit::text::scored;

use crate::harness::{BLOCK, Deployment, Harness, row_span, token};

/// The drafts a verification carries in these cases' deployments.
const DRAFTS: u32 = 2;

/// The token the model samples at logical `position` of the stream `key`.
fn sample(key: u64, position: u64) -> u32 {
    testkit::draw_token(DrawAddress { key, position })
}

/// Responds to every batch as the model and a drafter whose proposals, held on the device, are
/// the tokens the model samples next, of which the first `right` are right and the rest a token
/// the model never samples. A verification's row samples the model's token after each of its
/// tokens, and commits its proposals while they match those samples, `right` of them at most,
/// then the sample after the last it accepts.
fn drafter(harness: &Harness, right: usize) {
    let response = move |batch: &ScheduleOutput| {
        let mut output = output_of(batch, None);
        if !matches!(batch.function.as_ref(), "prefill" | "decode" | "verify") {
            return Ok(output);
        }
        let columns = &batch.columns;
        let rows = &columns.rows;
        for (index, call) in output.calls.iter_mut().enumerate() {
            let Some(row) = rows.calls.get(index) else {
                continue;
            };
            if call.tokens.is_empty() {
                continue;
            }
            let DrawAddress { key, position } = columns.draws[row.rows.start as usize];

            // The draw of a row lies at the position after its last token.
            if batch.function == "verify" {
                let start = rows.query_offsets[row.rows.start as usize] as usize;
                let end = rows.query_offsets[row.rows.end as usize] as usize;
                let first = position - (end - start) as u64 + 1;
                let accepted = right.min(end - start - 1) as u64;
                let tokens: Vec<u32> = (0..=accepted).map(|at| sample(key, first + at)).collect();
                call.token_logprobs = tokens.iter().map(|token| scored(*token)).collect();
                call.committed = tokens.len() as u32;
                call.tokens = tokens;
            }
        }
        Ok(output)
    };
    let _responses = harness.fake.clone().with_output(Arc::new(response));
}

/// Request `id`'s stream: the key every row of it draws in.
fn stream(harness: &Harness, id: RequestId) -> u64 {
    let first = harness.batches_of(id).remove(0);
    let index = first.requests.iter().position(|of| *of == id).unwrap();
    let row = &first.columns.rows.calls[index];
    first.columns.draws[row.rows.start as usize].key
}

/// The tokens the model samples for a request of `prompt_tokens` tokens on `key`, `count` of them.
fn model(key: u64, prompt_tokens: u32, count: usize) -> Vec<u32> {
    let first = u64::from(prompt_tokens);
    (0..count as u64)
        .map(|at| sample(key, first + at))
        .collect()
}

/// Request `id`'s verifications in order: each one's first cache position, which holds its
/// request's last committed token, and the ids its row stages after it (none the host knows:
/// its proposals are the device's).
fn verifications(harness: &Harness, id: RequestId) -> Vec<(i32, Vec<u32>)> {
    let verifications = harness.batches_of_function(id, "verify");
    verifications
        .iter()
        .map(|batch| {
            let span = row_span(batch, id).unwrap();
            let drafts = batch.columns.input_ids[span.start + 1..span.end]
                .iter()
                .map(|draft| *draft as u32)
                .collect();
            (batch.columns.rows.cache_positions[span.start], drafts)
        })
        .collect()
}

/// A deployment whose token groups verify in place of decoding, as a speculating rank states them,
/// serves token requests: the workers serve understanding when they serve a prefill and token
/// progress, and a verification is a speculating deployment's token progress. A request is
/// admitted, verifies its way to its length and finishes.
#[test]
fn a_deployment_that_verifies_in_place_of_decoding_serves_token_requests() {
    let mut harness = Deployment::tokens().speculative(DRAFTS).verifying().build();
    drafter(&harness, 2);
    let id = harness.submit(token(1, 6, 20));
    harness.settle(200);

    assert!(
        matches!(harness.terminal(id), Some(Event::Finished { .. })),
        "{:?}",
        harness.events(id)
    );
    let key = stream(&harness, id);
    assert_eq!(harness.tokens(id), model(key, 6, 20));
    assert!(!verifications(&harness, id).is_empty());
}

/// The tokens one step commits for a request leave the scheduler together, in one output: the
/// prefill's first token, then each verification's accepted drafts with its bonus token, so the
/// engine writes them to the daemon as one unit and the response streams one chunk per step.
#[test]
fn the_tokens_a_verification_commits_leave_the_scheduler_together() {
    let mut harness = Deployment::tokens().speculative(DRAFTS).verifying().build();
    drafter(&harness, 2);
    let id = harness.submit(token(1, 6, 20));
    harness.settle(200);

    assert!(matches!(harness.terminal(id), Some(Event::Finished { .. })));
    let units = harness.token_units(id);
    let key = stream(&harness, id);
    assert_eq!(units.concat(), model(key, 6, 20));
    // One unit for the prefill's token and one for each verification, each of a verification's
    // carrying its accepted drafts and its bonus token, the last as many as the length leaves.
    assert_eq!(
        units.len(),
        1 + verifications(&harness, id).len(),
        "{units:?}"
    );
    assert_eq!(units[0].len(), 1);
    let (last, full) = units[1..].split_last().unwrap();
    assert!(full.iter().all(|unit| unit.len() == 3), "{units:?}");
    assert!((1..=3).contains(&last.len()), "{units:?}");
}

/// A verification formed while the one before it was on the device is stated where the device
/// writes it: when the one before commits fewer tokens than it verified (its drafts rejected), the
/// landing takes the later steps back to the committed positions and releases the blocks past
/// what they then reserve, and the device continues from the slot's progress there. The row writes
/// only blocks its slot holds (the fake reports a write to any other), and the request generates
/// the model's tokens to its length whatever its drafter proposes.
#[test]
fn a_verification_behind_one_whose_drafts_were_rejected_writes_the_blocks_it_holds() {
    for right in [0, 1] {
        let mut harness = Deployment::tokens().speculative(3).verifying().build();
        drafter(&harness, right);
        let id = harness.submit(token(1, 12, 24));
        harness.settle(400);

        assert!(
            matches!(harness.terminal(id), Some(Event::Finished { .. })),
            "right {right}: {:?}",
            harness.events(id)
        );
        let key = stream(&harness, id);
        assert_eq!(harness.tokens(id), model(key, 12, 24), "right {right}");
    }
}

/// A change of numerics at a boundary of a speculating deployment (a generation's switch) replaces
/// the machine's declarations: the boundary is reached only once the pool answered every placement
/// the verifications in flight asked, so the machine's decision is closed and it takes the
/// replacement. Every running request is preempted, resumed and generates the model's tokens to its
/// length.
#[test]
fn a_change_of_numerics_while_requests_verify_resumes_each_to_its_length() {
    for right in [0, 3] {
        let mut harness = Deployment::tokens().speculative(3).verifying().build();
        drafter(&harness, right);
        let ids: Vec<RequestId> = (1..=4)
            .map(|id| harness.submit(token(id, 12, 24)))
            .collect();
        harness.run_until(200, |harness| harness.tokens(ids[0]).len() >= 5);

        let (reply, paused) = bounded(1);
        harness.apply(Message::Pause(reply));
        harness.run_until(40, |_| !paused.is_empty());
        let (reply, renumbered) = bounded(1);
        let changed = Numerics(Digest::new(b"other numerics").key());
        harness.apply(Message::Numerics(changed, false, reply));
        renumbered.try_recv().unwrap();
        harness.apply(Message::Resume);
        harness.settle(400);

        for id in ids {
            assert!(
                matches!(harness.terminal(id), Some(Event::Finished { .. })),
                "right {right}: {:?}",
                harness.events(id)
            );
            let key = stream(&harness, id);
            assert_eq!(harness.tokens(id), model(key, 12, 24), "right {right}");
        }
    }
}

/// A generation of another draft count switches a serving scheduler's graphs at a boundary
/// (`Message::SetGraphs`), under requests that decode or verify: a generation that starts
/// speculating serves `verify` and no `decode`, one that stops serves `decode` and no `verify`.
/// Every step formed after the switch is one of the generation's functions, whatever the
/// requests were asked before it, and every request generates the model's tokens to its length.
#[test]
fn a_switch_of_draft_count_under_requests_steps_each_with_the_new_functions() {
    let decoding = Deployment::tokens();
    let verifying = Deployment::tokens().speculative(3).verifying();
    for (from, to, gone) in [
        (decoding.clone(), verifying.clone(), "decode"),
        (verifying, decoding, "verify"),
    ] {
        let mut harness = from.build();
        drafter(&harness, 3);
        let ids: Vec<RequestId> = (1..=4)
            .map(|id| harness.submit(token(id, 12, 24)))
            .collect();
        harness.run_until(200, |harness| harness.tokens(ids[0]).len() >= 5);

        let (reply, paused) = bounded(1);
        harness.apply(Message::Pause(reply));
        harness.run_until(40, |_| !paused.is_empty());
        let formed = harness.batches().len();
        let (reply, switched) = bounded(1);
        harness.apply(Message::SetGraphs(Arc::new(to.graphs()), reply));
        switched.try_recv().unwrap();
        harness.apply(Message::Resume);
        harness.settle(400);

        let after: Vec<ScheduleOutput> = harness.batches().split_off(formed);
        assert!(
            after.iter().all(|batch| batch.function != gone),
            "a {gone} formed after the switch"
        );
        for id in ids {
            assert!(
                matches!(harness.terminal(id), Some(Event::Finished { .. })),
                "{gone}: {:?}",
                harness.events(id)
            );
            let key = stream(&harness, id);
            assert_eq!(harness.tokens(id), model(key, 12, 24), "{gone}");
        }
    }
}

/// A model with a recurrent state verifies drafts: a verification of `1 + 3` positions whose
/// drafts the model rejects commits one position, and the request runs on to its length with the
/// model's tokens (the drafter proposes only wrong tokens here). Every overwritten context is
/// snapshotted: a verification whose kept position crosses no block boundary takes no snapshot,
/// though its rejected drafts ran past one.
#[test]
fn a_recurrent_verification_whose_drafts_are_rejected_commits_and_runs_on() {
    let mut harness = Deployment::tokens()
        .cache(&[
            (ContextDecl::append(), BLOCK),
            (ContextDecl::overwrite(), BLOCK),
        ])
        .speculative(3)
        .verifying()
        .build();
    drafter(&harness, 0);
    let id = harness.submit(token(1, 10, 24));
    harness.settle(400);

    assert!(
        matches!(harness.terminal(id), Some(Event::Finished { .. })),
        "{:?}",
        harness.events(id)
    );
    let key = stream(&harness, id);
    assert_eq!(harness.tokens(id), model(key, 10, 24));
}

/// A verification whose positions cross a block's end has its `Grow` place the recurrent state's
/// checkpoint there, which its commit snapshots; when its drafts are taken back before that end,
/// the checkpoint stays the request's own with no cell of the machine naming it, as does the live
/// state page. A preemption gives both back with every page the request holds: once a change of
/// numerics preempted every running request, the pool holds no page of theirs, only the slot rows
/// they keep.
#[test]
fn a_preemption_gives_back_the_checkpoints_a_rejected_verification_placed() {
    let mut harness = Deployment::tokens()
        .cache(&[
            (ContextDecl::append(), BLOCK),
            (ContextDecl::overwrite(), BLOCK),
        ])
        .speculative(3)
        .verifying()
        .build();
    drafter(&harness, 0);
    let ids: Vec<RequestId> = (1..=2)
        .map(|id| harness.submit(token(id, 10, 24)))
        .collect();
    harness.run_until(200, |harness| harness.tokens(ids[0]).len() >= 9);

    let (reply, paused) = bounded(1);
    harness.apply(Message::Pause(reply));
    harness.run_until(40, |_| !paused.is_empty());
    let (reply, renumbered) = bounded(1);
    let changed = Numerics(Digest::new(b"other numerics").key());
    harness.apply(Message::Numerics(changed, false, reply));
    renumbered.try_recv().unwrap();
    harness.run(5);
    assert_eq!(harness.pool.held_context_blocks(), 0);
}

/// Serves `count` token requests of 12 prompt tokens and 48 generated ones one after another,
/// each asking for 5 logprobs per token, on a speculating deployment whose drafter gets `right`
/// drafts right, stepping with `step` (each step checks A1 to A4). The consumer takes every event
/// it was sent, as it is sent. Returns each request's id and stream key once all ended, or fails.
fn serve_one_after_another(
    harness: &mut Harness,
    count: u64,
    step: fn(&mut Harness) -> bool,
) -> Vec<RequestId> {
    let mut ended = Vec::new();
    for id in 1..=count {
        let mut request = token(id, 12, 48);
        request.sampling.n_logprobs = 5;
        let id = harness.submit(request);
        harness.consume_by_hand(id);
        let mut taken = 0;
        for _ in 0..400 {
            step(harness);
            let sent = harness.events(id).len();
            harness.apply(Message::Consumed(id, (sent - taken) as u32));
            taken = sent;
            if harness.terminal(id).is_some() {
                break;
            }
        }
        assert!(
            matches!(harness.terminal(id), Some(Event::Finished { .. })),
            "request {}: {}",
            id.0,
            harness.summary()
        );
        ended.push(id);
    }
    ended
}

/// Speculating requests whose verifications reject some or all of their drafts, one after
/// another, each reach their length with the model's tokens: every landing that takes the step
/// behind it back to the committed positions releases the blocks past them, and the request runs
/// on.
#[test]
fn speculating_requests_one_after_another_each_reach_their_length() {
    for right in [0, 1, 2] {
        let mut harness = Deployment::tokens().speculative(3).verifying().build();
        drafter(&harness, right);
        for id in serve_one_after_another(&mut harness, 10, Harness::step) {
            let key = stream(&harness, id);
            assert_eq!(harness.tokens(id), model(key, 12, 48), "right {right}");
        }
    }
}

/// On a device that runs each batch through the step after the one that formed it, a
/// verification is picked while the one before it is on the device, and its `Grow` asks for the
/// block past the positions that verification reserves. When the one before lands with its
/// drafts rejected, its landing releases that block: the `Release` reaches the pool and the
/// device tables only after the `Grow`'s placement (the fake states a completion mapped after a
/// later request naming its positions), and every request reaches its length with the model's
/// tokens.
#[test]
fn a_release_behind_an_unanswered_growth_reaches_the_pool_after_it() {
    for right in [0, 1] {
        let mut harness = Deployment::tokens().speculative(3).verifying().build();
        drafter(&harness, right);
        harness.fake.hold();
        for id in serve_one_after_another(&mut harness, 4, Harness::step_slow) {
            let key = stream(&harness, id);
            assert_eq!(harness.tokens(id), model(key, 12, 48), "right {right}");
        }
    }
}

/// Verifications picked while the ones before them are on the device, on a cache too small for
/// every request at once, whose drafts the model rejects: a landing takes the verification behind
/// it back to the committed positions and gives up the blocks past what it then reserves, among
/// them blocks only that verification's `Grow` places, while the `Grow` waits for the pool's
/// answer. The pool answers some of those `Grow`s `Shortage`, giving up every block they placed:
/// a `Release` names such a block only once the answer states it placed, so the pool refuses no
/// `Release`, every request reaches its length with the model's tokens, and the pool holds
/// nothing once they ended.
#[test]
fn a_landing_gives_up_the_blocks_of_an_unanswered_growth_only_once_they_are_placed() {
    let mut harness = Deployment::tokens()
        .speculative(3)
        .verifying()
        .kv_units(24)
        .build();
    drafter(&harness, 0);
    harness.fake.hold();
    let ids: Vec<RequestId> = (1..=4)
        .map(|id| harness.submit(token(id, 12, 24)))
        .collect();
    for _ in 0..1200 {
        harness.step_slow();
        if ids.iter().all(|id| harness.terminal(*id).is_some()) && harness.held() == 0 {
            break;
        }
    }

    let shortages = harness
        .responses()
        .into_iter()
        .filter(|response| {
            matches!(
                response,
                (Request::Grow { .. }, Completion::Shortage { .. })
            )
        })
        .count();
    assert!(shortages > 0, "{}", harness.summary());
    let refused: Vec<_> = harness
        .responses()
        .into_iter()
        .filter(|(request, completion)| {
            matches!(request, Request::Release { .. })
                && matches!(completion, Completion::Refused { .. })
        })
        .collect();
    assert!(refused.is_empty(), "{refused:#?}");
    for id in ids {
        assert!(
            matches!(harness.terminal(id), Some(Event::Finished { .. })),
            "request {}: {}",
            id.0,
            harness.summary()
        );
        let key = stream(&harness, id);
        assert_eq!(harness.tokens(id), model(key, 12, 24), "request {}", id.0);
    }
    assert_eq!(harness.held(), 0);
    assert!(harness.failure().is_none());
}

/// Serves token requests `1..=count`, request `id` of `5 + id` prompt tokens and 30 generated
/// ones, the later ones arriving `stagger` steps apart, on a speculating deployment with a host
/// tier whose drafter gets `right` drafts right. The device holds the group's batches: it lands
/// the oldest whenever it holds three, and every `pace` steps. Each step checks A1 to A4. Fails
/// unless every request ended at its length.
///
/// The tokens are not held to the model's: this suite's drafter reads where a row samples from
/// the row's draw, the host's expectation, which for a row launched behind a verification still
/// on the device assumes that verification commits every position it verifies; the device
/// continues from what it committed.
fn serve_behind_stores(count: u64, stagger: u64, pace: u64, right: usize) {
    let mut harness = Deployment::tokens()
        .speculative(3)
        .verifying()
        .host(256)
        .build();
    drafter(&harness, right);
    harness.fake.hold();

    let mut ids: Vec<RequestId> = Vec::new();
    let mut taken: Vec<usize> = Vec::new();
    for step in 0..600 {
        for id in 1..=count {
            if step == (id - 1) * stagger {
                let submitted = harness.submit(token(id, 5 + id as u32, 30));
                harness.consume_by_hand(submitted);
                ids.push(submitted);
                taken.push(0);
            }
        }
        harness.step();
        if harness.fake.held() >= 3 || step % pace == pace - 1 {
            harness.fake.release(1);
        }
        // The consumer takes every event as it is sent.
        for (index, id) in ids.iter().enumerate() {
            let sent = harness.events(*id).len();
            harness.apply(Message::Consumed(*id, (sent - taken[index]) as u32));
            taken[index] = sent;
        }
        if ids.len() as u64 == count && ids.iter().all(|id| harness.terminal(*id).is_some()) {
            break;
        }
    }

    assert_eq!(ids.len() as u64, count);
    for id in ids {
        assert!(
            matches!(harness.terminal(id), Some(Event::Finished { .. })),
            "request {}: {}",
            id.0,
            harness.summary()
        );
        assert_eq!(harness.tokens(id).len(), 30, "request {}", id.0);
    }
}

/// A verification launched while the one before it is on the device states where the device
/// is expected to write it as its batch leaves the group's queue, not as it was launched. Behind
/// the batches that carry the host tier's store copies of the blocks its request filled, the
/// batch waits while the verification before it lands with drafts rejected: the landing takes
/// it back to the committed positions and releases the block past what it then reserves, whose
/// release the workers' tables apply before the batch reaches them. The batch writes only blocks
/// its request holds (A4), and every request reaches its length.
#[test]
fn a_verification_kept_behind_store_copies_while_the_one_before_it_lands_writes_the_blocks_it_holds()
 {
    for (count, stagger, pace, right) in [(2, 0, 4, 1), (3, 2, 5, 0), (3, 0, 5, 1), (4, 3, 4, 1)] {
        serve_behind_stores(count, stagger, pace, right);
    }
}

/// Regression for invariant A4 when `queue_depth == 1` and a pipelined speculative continuation
/// (`step k+1`, `staged == None`) waits in `groups[index].queued` while `step k` (`bound = 4`)
/// lands rejecting drafts (`tokens.len() < bound`): `step k+1` MUST wait for `finish_launch`
/// settlement and block release before submission so `restate` rewrites its `cache_positions`,
/// `positions`, `seq_lens`, and `draws[0].position` to the true post-rejection position rather
/// than the stale optimistic `base + 4` position.
#[test]
fn queued_speculative_continuation_restates_positions_and_draw_after_draft_rejection() {
    let mut harness = Deployment::tokens()
        .speculative(3)
        .verifying()
        .queue_depth(1)
        .build();
    // Drafter proposes 0 correct drafts, so every `bound = 4` verification commits only 1 token.
    drafter(&harness, 0);
    harness.fake.hold();

    let id = harness.submit(token(1, 6, 8));
    // Run until the prefill batch is held on the fake device, release it, then step so step k
    // (`verify`) is in flight (`in_flight == 1 == queue_depth`) while step k+1 (`verify`) queues
    // behind it in `groups[0].queued`.
    for _ in 0..120 {
        harness.step();
        if harness.fake.held() > 0 {
            harness.fake.release(1);
        }
        if harness.terminal(id).is_some() {
            break;
        }
    }
    assert!(
        matches!(harness.terminal(id), Some(Event::Finished { .. })),
        "request must finish cleanly: {}",
        harness.summary()
    );
    assert_eq!(harness.tokens(id).len(), 8);

    // Every submitted `verify` batch after the first must start at `previous_start + 1` (not
    // `previous_start + 4` from stale un-restated speculative positions), with matching `positions`,
    // `seq_lens`, and `draws[0].position`.
    let verifies = harness.batches_of_function(id, "verify");
    assert!(
        verifies.len() >= 4,
        "expected multiple verification steps, got {}",
        verifies.len()
    );
    for (expected_start, batch) in (6i32..).zip(verifies.iter()) {
        let expected_positions: Vec<i32> = (expected_start..expected_start + 4).collect();
        assert_eq!(
            batch.columns.rows.cache_positions, expected_positions,
            "verify batch {} must restate cache_positions after draft rejection",
            batch.id.0
        );
        assert_eq!(
            batch.columns.rows.positions, expected_positions,
            "verify batch {} must restate rotary positions after draft rejection",
            batch.id.0
        );
        assert_eq!(
            batch.columns.rows.seq_lens,
            vec![expected_start + 4],
            "verify batch {} must restate seq_lens after draft rejection",
            batch.id.0
        );
        assert_eq!(
            batch.columns.draws[0].position,
            (expected_start + 4) as u64,
            "verify batch {} must restate Philox draw position after draft rejection",
            batch.id.0
        );
    }
}

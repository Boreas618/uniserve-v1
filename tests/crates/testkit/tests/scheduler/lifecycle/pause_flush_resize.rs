//! Pause, flush and resize: the operations the engine runs at a batch boundary. `Pause` forms no
//! batch and is responded to once nothing is in flight; `Flush` evicts every cached block the
//! scheduler published that no request holds, while the requests it holds keep theirs; `Resize`
//! asks the buffer pool for the arena's new quota in bytes and is responded to at its `Resized`
//! with the units the arena takes, which bound the pages placed from then on: an arena shrinks only
//! once no page it holds reaches past its new end. `Bound` makes a lower quota the arena's at once,
//! places no page past it, and is responded to once the pages past it left and the arena took it,
//! at its deadline, or when a drain ends it.

use std::time::{Duration, Instant};

use crossbeam_channel::{Receiver, bounded};
use engine::scheduler::{BoundMode, Bounded, KeepFailure, Message, Reservations};
use proto::request::{FinishReason, MigrationCause};
use storage::Key;
use storage::runtime::{Completion, Page, Request};

use crate::harness::{A, BLOCK, Deployment, Harness, KV_UNIT, builtins, sharing, token};

/// Sends `Flush` and waits for its reply, which the scheduler sends at once.
pub(super) fn flush(harness: &mut Harness) {
    let (reply, replied) = bounded(1);
    harness.apply(Message::Flush(reply));
    replied.try_recv().unwrap();
}

/// `Pause` is responded to once no batch is in flight, and from it on the scheduler forms no batch;
/// it forms them again at `Resume`, and the request runs to its end.
#[test]
fn pause_is_responded_to_once_nothing_is_in_flight_and_forms_nothing_until_resume() {
    let mut harness = Deployment::tokens().build();
    let id = harness.submit(token(1, 10, 20));
    harness.run_until(30, |harness| harness.tokens(id).len() >= 2);
    harness.fake.hold();
    harness.run_until(10, |harness| harness.fake.held() > 0);

    let (reply, replied): (_, Receiver<()>) = bounded(1);
    harness.apply(Message::Pause(reply));
    let formed = harness.batches().len();
    harness.run(5);
    assert!(replied.try_recv().is_err(), "a batch is in flight");
    assert_eq!(
        harness.batches().len(),
        formed,
        "a paused scheduler forms nothing"
    );

    // The batches in flight return: the pause is responded to at the step that applies them.
    harness.fake.resume();
    harness.step();
    assert!(replied.try_recv().is_ok());
    let generated = harness.tokens(id).len();
    harness.run(5);
    assert_eq!(harness.batches().len(), formed, "still paused");
    assert_eq!(harness.tokens(id).len(), generated);

    harness.apply(Message::Resume);
    harness.settle(100);
    assert_eq!(harness.tokens(id).len(), 20);
}

/// The keys of every `Evict` the buffer pool took, in order.
fn evicted(harness: &Harness) -> Vec<Key> {
    let taken = harness.taken().into_iter();
    let evicts = taken.filter_map(|request| match request {
        Request::Evict { keys } => Some(keys),
        _ => None,
    });
    evicts.flatten().collect()
}

/// A flush evicts every block the scheduler published that no request holds, each under its key;
/// the blocks a running request holds stay: a later request of the evicted prompt computes it from
/// its start, and one of the running request's prompt starts past the blocks that stayed.
#[test]
fn a_flush_evicts_the_published_blocks_no_request_holds() {
    let mut harness = Deployment::tokens().build();
    let ended = harness.submit(token(1, 13, 1));
    harness.run_until(10, |harness| harness.owner(ended, A).is_some());
    let ended_owner = harness.owner(ended, A).unwrap();
    harness.settle(100);
    let ended_keys = harness.committed(ended_owner);
    assert_eq!(ended_keys.len(), 3);
    let running = harness.submit(token(2, 9, 40));
    harness.run_until(30, |harness| harness.tokens(running).len() >= 2);
    let running_keys = harness.committed(harness.owner(running, A).unwrap());
    assert!(!running_keys.is_empty());

    flush(&mut harness);
    harness.run_until(10, |harness| {
        let responses = harness.responses().into_iter();
        let evicted_keys: usize = responses
            .filter(|(request, _)| matches!(request, Request::Evict { .. }))
            .filter_map(|(_, completion)| match completion {
                Completion::Evicted { keys } => Some(keys.len()),
                _ => None,
            })
            .sum();
        evicted_keys >= 3
    });
    let mut gone = evicted(&harness);
    gone.sort_unstable_by_key(|key| key.0);
    let mut expected = ended_keys.clone();
    expected.sort_unstable_by_key(|key| key.0);
    assert_eq!(gone, expected, "the blocks a request holds stay");

    // The evicted prompt is computed again from its start; the held one is read.
    let skip = harness.batches().len();
    let reads_evicted = harness.submit(sharing(3, 1, 13, 2));
    let reads_held = harness.submit(sharing(4, 2, 9, 2));
    harness.settle(200);
    let started = |id| {
        let batches = harness.batches().into_iter().skip(skip);
        let mut prefills = batches.filter(|batch| batch.requests.contains(&id));
        let first = prefills.next().expect("a prefill of the request");
        crate::harness::row_positions(&first, id)[0]
    };
    assert_eq!(started(reads_evicted), 0);
    assert_eq!(started(reads_held), 8);
    assert!(harness.finished_with(running, FinishReason::MaxTokens));
}

/// `Resize` asks the buffer pool for the arena's quota of `units` of its part bytes and is
/// responded to at its `Resized`, with the units the arena takes; those units bound the pages
/// placed from then on: with no growth outstanding, a prompt the smaller arena cannot hold but its
/// numbering does is admitted, as a promoted target's arena at its first segments admits what it
/// grows to hold, and ends with the pool's refusal for size, computing nothing; the same prompt
/// runs once the arena grew back.
#[test]
fn a_resize_is_replied_at_resized_and_bounds_the_pages_placed() {
    let mut harness = Deployment::tokens().build();
    let kv = harness.region("kv-0");
    let (reply, replied) = bounded(1);
    harness.apply(Message::Resize(kv, 8, reply));
    assert!(replied.try_recv().is_err(), "replied only at `Resized`");
    harness.run_until(10, |_| !replied.is_empty());
    assert_eq!(replied.try_recv(), Ok(8));
    let bytes = 8 * KV_UNIT;
    let resized = harness.responses().into_iter().any(|response| {
        response
            == (
                Request::SetTarget {
                    arena: u32::from(kv),
                    bytes,
                },
                Completion::Resized { bytes },
            )
    });
    assert!(resized);

    // Ten blocks of prompt, more than the eight units the arena holds and fewer than its
    // numbering spans: it is not rejected at admission.
    let refused = harness.submit(token(1, 40, 2));
    harness.settle(50);
    assert!(
        harness.finished_with(refused, FinishReason::Error),
        "{:?}",
        harness.events(refused)
    );
    assert!(harness.batches_of(refused).is_empty());

    assert_eq!(harness.resize("kv-0", 256), 256);
    let admitted = harness.submit(token(2, 40, 2));
    harness.settle(100);
    assert_eq!(harness.tokens(admitted).len(), 2);
}

/// While its arena has growth outstanding (`Message::Growing`), as a target's arena after an
/// epoch switch does, a prompt the arena does not hold yet and holds at the growth's units waits,
/// computing nothing, and runs to its end once the arena grew; a prompt past those units is
/// rejected at once.
#[test]
fn a_prompt_within_the_growth_outstanding_waits_for_it_and_runs() {
    let mut harness = Deployment::tokens().build();
    let kv = harness.region("kv-0");
    assert_eq!(harness.resize("kv-0", 8), 8);
    harness.apply(Message::Growing(kv, Some(256)));

    // Ten blocks of prompt: more than the eight units, fewer than the 256 the growth brings.
    let waiting = harness.submit(token(1, 40, 2));
    harness.run(50);
    assert!(
        harness.terminal(waiting).is_none(),
        "{:?}",
        harness.events(waiting)
    );
    assert!(harness.batches_of(waiting).is_empty());

    // 257 blocks of prompt, past the units the growth brings.
    let refused = harness.submit(token(2, 257 * BLOCK, 2));
    harness.run_until(50, |harness| harness.terminal(refused).is_some());
    assert!(
        harness.rejected_for_capacity(refused),
        "{:?}",
        harness.events(refused)
    );

    assert_eq!(harness.resize("kv-0", 256), 256);
    harness.apply(Message::Growing(kv, None));
    harness.run_until(100, |harness| harness.terminal(waiting).is_some());
    assert!(
        harness.finished_with(waiting, FinishReason::MaxTokens),
        "{:?}",
        harness.events(waiting)
    );
    assert_eq!(harness.tokens(waiting).len(), 2);
}

/// A continuation migrated to a promoted target whose arena holds its first segments alone, with
/// its growth into the predecessor's memory outstanding, is admitted rather than rejected, waits
/// for the room the rest of its record needs, and runs to its end once the arena grew; so does a
/// request that arrives fresh beside it.
#[test]
fn a_continuation_at_a_promoted_target_s_first_segments_waits_for_its_growth() {
    let mut harness = Deployment::tokens().build();
    let kv = harness.region("kv-0");
    assert_eq!(harness.resize("kv-0", 8), 8);
    harness.apply(Message::Growing(kv, Some(256)));

    // Ten blocks of record: a prompt of nine and the token its predecessor generated, more than
    // the eight units the arena holds now.
    let mut continuation = token(1, 39, 3);
    continuation.generated_token_ids = vec![7];
    let migrated = harness.submit(continuation);
    let fresh = harness.submit(token(2, 40, 2));
    harness.run(50);
    for id in [migrated, fresh] {
        assert!(harness.terminal(id).is_none(), "{:?}", harness.events(id));
    }

    assert_eq!(harness.resize("kv-0", 256), 256);
    harness.apply(Message::Growing(kv, None));
    harness.run_until(200, |harness| {
        harness.terminal(migrated).is_some() && harness.terminal(fresh).is_some()
    });
    assert!(
        harness.finished_with(migrated, FinishReason::MaxTokens),
        "{:?}",
        harness.events(migrated)
    );
    assert!(harness.finished_with(fresh, FinishReason::MaxTokens));
}

/// A prompt that waits for an arena's growth is decided when the growth ends short of it: once
/// no growth is outstanding and the arena still does not hold it, it ends with an error rather
/// than wait for room nothing will bring.
#[test]
fn a_prompt_waiting_for_growth_that_ends_short_of_it_ends() {
    let mut harness = Deployment::tokens().build();
    let kv = harness.region("kv-0");
    assert_eq!(harness.resize("kv-0", 8), 8);
    harness.apply(Message::Growing(kv, Some(256)));
    let waiting = harness.submit(token(1, 40, 2));
    harness.run(50);
    assert!(harness.terminal(waiting).is_none());

    // The growth ended at the eight units.
    harness.apply(Message::Growing(kv, None));
    harness.run_until(50, |harness| harness.terminal(waiting).is_some());
    assert!(
        harness.finished_with(waiting, FinishReason::Error),
        "{:?}",
        harness.events(waiting)
    );
    assert!(harness.batches_of(waiting).is_empty());
}

/// An arena shrinks only once no page it holds reaches past its new end: a shrink below the pages a
/// running request holds leaves the arena as it was, and is responded to with the units it still
/// takes; once the request ended and a flush evicted the blocks it published, the same shrink
/// reaches its units.
#[test]
fn a_shrink_below_held_pages_keeps_the_arena_until_they_are_gone() {
    let mut harness = Deployment::tokens().build();
    let running = harness.submit(token(1, 40, 30));
    harness.run_until(20, |harness| !harness.tokens(running).is_empty());
    assert_eq!(
        harness.resize("kv-0", 4),
        256,
        "its pages reach past four units"
    );

    harness.settle(200);
    assert_eq!(harness.tokens(running).len(), 30);
    flush(&mut harness);
    harness.run(5);
    assert_eq!(harness.resize("kv-0", 4), 4);
}

/// A change of the numerics the batches compute with, at a boundary (a generation's switch),
/// renames every key the scheduler states: a running request is preempted and resumed, computes its
/// record again and runs to its end, each token sent once; a request of a prompt a request
/// committed before the change maps none of those blocks and computes its prompt from the start.
#[test]
fn a_change_of_numerics_maps_no_block_computed_before_it() {
    let mut harness = Deployment::tokens().build();
    let ended = harness.submit(token(1, 13, 1));
    harness.settle(100);
    let running = harness.submit(token(2, 9, 20));
    harness.run_until(30, |harness| harness.tokens(running).len() >= 2);

    let (reply, replied): (_, Receiver<()>) = bounded(1);
    harness.apply(Message::Pause(reply));
    harness.run_until(20, |_| !replied.is_empty());
    let (reply, renumbered) = bounded(1);
    let changed = engine::batch::Numerics(storage::key::Digest::new(b"other numerics").key());
    harness.apply(Message::Numerics(changed, false, reply));
    renumbered.try_recv().unwrap();
    harness.apply(Message::Resume);

    let skip = harness.batches().len();
    let again = harness.submit(sharing(3, 1, 13, 1));
    harness.settle(200);
    assert!(harness.finished_with(ended, FinishReason::MaxTokens));
    assert!(harness.finished_with(running, FinishReason::MaxTokens));
    assert_eq!(harness.tokens(running).len(), 20);
    let first = harness
        .batches()
        .into_iter()
        .skip(skip)
        .find(|batch| batch.function == "prefill" && batch.requests.contains(&again))
        .expect("a prefill of the request");
    assert_eq!(crate::harness::row_positions(&first, again)[0], 0);
}

/// Switching numerics away (`A -> B`) isolates cached blocks of `A`, and switching back
/// (`B -> A`) restores `A`'s computation identity so a subsequent request re-hits `A`'s original
/// cached blocks directly while mapping none of `B`'s.
#[test]
fn switching_numerics_back_rehits_original_cached_blocks() {
    let numerics_a = testkit::numerics();
    let numerics_b = engine::batch::Numerics(storage::key::Digest::new(b"other numerics").key());
    let mut harness = Deployment::tokens().numerics(numerics_a).build();

    let first_a = harness.submit(token(1, 13, 1));
    harness.settle(100);
    assert!(harness.finished_with(first_a, FinishReason::MaxTokens));

    let switch_to = |harness: &mut Harness, numerics: engine::batch::Numerics| {
        let (reply, paused): (_, Receiver<()>) = bounded(1);
        harness.apply(Message::Pause(reply));
        harness.run_until(20, |_| !paused.is_empty());
        let (reply, renumbered) = bounded(1);
        harness.apply(Message::Numerics(numerics, false, reply));
        renumbered.try_recv().unwrap();
        harness.apply(Message::Resume);
    };

    // Switch `A -> B`: prompt sharing `first_a` maps no block of `A` and computes from 0,
    // caching its own blocks under `B`.
    switch_to(&mut harness, numerics_b);
    let skip_b = harness.batches().len();
    let on_b = harness.submit(sharing(2, 1, 13, 1));
    harness.settle(100);
    assert!(harness.finished_with(on_b, FinishReason::MaxTokens));
    let prefill_b = harness
        .batches()
        .into_iter()
        .skip(skip_b)
        .find(|batch| batch.function == "prefill" && batch.requests.contains(&on_b))
        .expect("prefill under numerics B");
    assert_eq!(crate::harness::row_positions(&prefill_b, on_b)[0], 0);

    // Switch back `B -> A`: original blocks of `A` re-hit directly (prefill starts past the
    // cached prefix blocks of `first_a`), while a prompt cached only under `B` starts at 0.
    let only_b = harness.submit(token(3, 13, 1));
    harness.settle(100);
    assert!(harness.finished_with(only_b, FinishReason::MaxTokens));
    switch_to(&mut harness, numerics_a);

    let skip_back_a = harness.batches().len();
    let back_a = harness.submit(sharing(4, 1, 13, 1));
    harness.settle(100);
    assert!(harness.finished_with(back_a, FinishReason::MaxTokens));
    let prefill_back_a = harness
        .batches()
        .into_iter()
        .skip(skip_back_a)
        .find(|batch| batch.function == "prefill" && batch.requests.contains(&back_a))
        .expect("prefill after returning to numerics A");
    assert!(
        crate::harness::row_positions(&prefill_back_a, back_a)[0] > 0,
        "returning to numerics A must re-hit cached blocks of A, got {:?}",
        crate::harness::row_positions(&prefill_back_a, back_a)
    );

    let skip_b_prompt = harness.batches().len();
    let miss_b = harness.submit(sharing(5, 3, 13, 1));
    harness.settle(100);
    assert!(harness.finished_with(miss_b, FinishReason::MaxTokens));
    let prefill_miss_b = harness
        .batches()
        .into_iter()
        .skip(skip_b_prompt)
        .find(|batch| batch.function == "prefill" && batch.requests.contains(&miss_b))
        .expect("prefill for B-only prompt after returning to A");
    assert_eq!(
        crate::harness::row_positions(&prefill_miss_b, miss_b)[0],
        0,
        "returning to numerics A must not hit blocks cached only under B"
    );
}

/// During a generation trial (`SetSchedule`), commits publish zero blocks into the pool. On an
/// untrusted rollback with unchanged numerics (`RollbackSchedule`, then
/// `Message::Numerics(same, true)`), running requests are preempted and resumed from pre-trial
/// trusted blocks while pre-trial cached blocks stay intact and trial blocks remain unpublished.
#[test]
fn an_untrusted_rollback_with_unchanged_numerics_publishes_no_trial_blocks_and_resumes_from_pre_trial_cache()
 {
    let same_numerics = testkit::numerics();
    let mut harness = Deployment::tokens().numerics(same_numerics).build();

    // Pre-trial trusted prompt commits its full blocks (3 blocks of `BLOCK = 4` tokens).
    let trusted = harness.submit(token(1, 13, 1));
    harness.settle(100);
    assert!(harness.finished_with(trusted, FinishReason::MaxTokens));

    // Enter a generation trial at a boundary (`SetSchedule` pauses publication).
    let (reply, paused): (_, Receiver<()>) = bounded(1);
    harness.apply(Message::Pause(reply));
    harness.run_until(20, |_| !paused.is_empty());
    let (asked, prep_rx) = bounded(1);
    harness.apply(Message::Prepare(asked));
    let prepared = prep_rx
        .try_recv()
        .unwrap()
        .prepare(builtins().clone(), None)
        .unwrap();
    let (reply, set_rx) = bounded(1);
    harness.apply(Message::SetSchedule(Box::new(prepared), reply));
    set_rx.try_recv().unwrap().unwrap();
    harness.apply(Message::Resume);

    // Run a request during the trial that crosses multiple block boundaries (both a fresh
    // prefix prompt and generated tokens) and assert ZERO `Request::Commit` are sent to the pool.
    let taken_before_trial = harness.taken().len();
    let trial_req = harness.submit(token(2, 13, 20));
    harness.run_until(100, |harness| harness.tokens(trial_req).len() >= 6);
    let trial_commits: Vec<_> = harness
        .taken()
        .into_iter()
        .skip(taken_before_trial)
        .filter(|req| matches!(req, Request::Commit { .. }))
        .collect();
    assert!(
        trial_commits.is_empty(),
        "trial commits must not publish any block into the pool: {trial_commits:?}"
    );

    // Untrusted rollback with unchanged numerics: `RollbackSchedule` restores publishing, then
    // `Message::Numerics(same_numerics, true)` preempts and resumes `trial_req`.
    let (reply, paused): (_, Receiver<()>) = bounded(1);
    harness.apply(Message::Pause(reply));
    harness.run_until(40, |_| !paused.is_empty());
    let (reply, rb_rx) = bounded(1);
    harness.apply(Message::RollbackSchedule(reply));
    rb_rx.try_recv().unwrap().unwrap();
    let batches_before_rollback = harness.batches().len();
    let (reply, renumbered) = bounded(1);
    harness.apply(Message::Numerics(same_numerics, true, reply));
    renumbered.try_recv().unwrap();
    harness.apply(Message::Resume);
    harness.settle(200);

    assert!(harness.finished_with(trial_req, FinishReason::MaxTokens));
    assert_eq!(harness.tokens(trial_req).len(), 20);
    // `trial_req` must have been preempted and recomputed via a post-rollback prefill starting at 0
    // (because its prompt was never published before or during the trial).
    let resumed_prefill = harness
        .batches()
        .into_iter()
        .skip(batches_before_rollback)
        .find(|batch| batch.function == "prefill" && batch.requests.contains(&trial_req))
        .expect("untrusted rollback must preempt and recompute the running trial request");
    assert_eq!(
        crate::harness::row_positions(&resumed_prefill, trial_req)[0],
        0
    );

    // Pre-trial trusted blocks of request 1 remain intact and re-hit immediately after rollback.
    let skip_after = harness.batches().len();
    let rehit = harness.submit(sharing(3, 1, 13, 1));
    harness.settle(100);
    assert!(harness.finished_with(rehit, FinishReason::MaxTokens));
    let prefill_rehit = harness
        .batches()
        .into_iter()
        .skip(skip_after)
        .find(|batch| batch.function == "prefill" && batch.requests.contains(&rehit))
        .expect("prefill for pre-trial prompt after untrusted rollback");
    assert!(
        crate::harness::row_positions(&prefill_rehit, rehit)[0] > 0,
        "pre-trial trusted blocks must re-hit after untrusted rollback"
    );
    assert_eq!(harness.failure(), None);
}

/// A running request that committed trusted pre-trial blocks (`> 0` full blocks) before entering
/// an unchanged-numerics generation trial advances across new block boundaries during the trial
/// without publishing any trial block; on untrusted rollback (`RollbackSchedule`, then
/// `Message::Numerics(same, true)`), it is preempted and resumes strictly at its pre-trial
/// trusted block boundary (re-hitting pre-trial blocks and recomputing every trial position).
#[test]
fn a_running_request_with_pre_trial_trusted_prefix_resumes_at_its_pre_trial_boundary_after_untrusted_rollback()
 {
    let same_numerics = testkit::numerics();
    let mut harness = Deployment::tokens().numerics(same_numerics).build();

    // Start a request before the trial whose 13-token prompt fills 3 full blocks (`3 * BLOCK = 12`
    // trusted positions) and keep it running with a 30-token generation budget.
    let running = harness.submit(token(1, 13, 30));
    harness.run_until(100, |harness| harness.tokens(running).len() >= 2);
    let pre_trial_commits = harness
        .taken()
        .into_iter()
        .filter(|req| matches!(req, Request::Commit { .. }))
        .count();
    assert!(
        pre_trial_commits >= 3,
        "pre-trial prefill must commit its 3 full trusted blocks before the trial begins: {pre_trial_commits}"
    );
    assert!(
        harness.terminal(running).is_none(),
        "request must still be running when the generation trial starts"
    );

    // Enter a generation trial at a boundary with unchanged numerics (`SetSchedule` pauses
    // publication).
    let (reply, paused): (_, Receiver<()>) = bounded(1);
    harness.apply(Message::Pause(reply));
    harness.run_until(40, |_| !paused.is_empty());
    let (asked, prep_rx) = bounded(1);
    harness.apply(Message::Prepare(asked));
    let prepared = prep_rx
        .try_recv()
        .unwrap()
        .prepare(builtins().clone(), None)
        .unwrap();
    let (reply, set_rx) = bounded(1);
    harness.apply(Message::SetSchedule(Box::new(prepared), reply));
    set_rx.try_recv().unwrap().unwrap();
    harness.apply(Message::Resume);

    // Advance the same running request across multiple new block boundaries during the trial
    // (past positions 16 and 20) while asserting ZERO `Request::Commit` are published.
    let taken_before_trial = harness.taken().len();
    harness.run_until(100, |harness| harness.tokens(running).len() >= 10);
    let trial_commits: Vec<_> = harness
        .taken()
        .into_iter()
        .skip(taken_before_trial)
        .filter(|req| matches!(req, Request::Commit { .. }))
        .collect();
    assert!(
        trial_commits.is_empty(),
        "trial steps must not publish any block into the pool: {trial_commits:?}"
    );

    // Untrusted rollback with unchanged numerics preempts the running request and resumes it.
    let (reply, paused): (_, Receiver<()>) = bounded(1);
    harness.apply(Message::Pause(reply));
    harness.run_until(40, |_| !paused.is_empty());
    let (reply, rb_rx) = bounded(1);
    harness.apply(Message::RollbackSchedule(reply));
    rb_rx.try_recv().unwrap().unwrap();
    let batches_before_rollback = harness.batches().len();
    let (reply, renumbered) = bounded(1);
    harness.apply(Message::Numerics(same_numerics, true, reply));
    renumbered.try_recv().unwrap();
    harness.apply(Message::Resume);
    harness.settle(200);

    assert!(harness.finished_with(running, FinishReason::MaxTokens));
    assert_eq!(harness.tokens(running).len(), 30);
    let resumed_prefill = harness
        .batches()
        .into_iter()
        .skip(batches_before_rollback)
        .find(|batch| batch.function == "prefill" && batch.requests.contains(&running))
        .expect("untrusted rollback must preempt and resume the running request");
    let resume_pos = crate::harness::row_positions(&resumed_prefill, running)[0];
    assert_eq!(
        resume_pos,
        3 * i32::try_from(BLOCK).unwrap(),
        "running request must resume strictly at its pre-trial trusted block boundary (12), \
         re-hitting all 3 pre-trial blocks without hitting any unpublished trial block"
    );
    assert_eq!(harness.failure(), None);
}

/// On a trusted rollback with unchanged numerics (`Message::Numerics(same, false)`), running
/// requests continue without forced preemption and subsequent commits resume publishing.
#[test]
fn a_trusted_rollback_with_unchanged_numerics_keeps_running_requests_without_preemption() {
    let same_numerics = testkit::numerics();
    let mut harness = Deployment::tokens().numerics(same_numerics).build();

    let (reply, paused): (_, Receiver<()>) = bounded(1);
    harness.apply(Message::Pause(reply));
    harness.run_until(20, |_| !paused.is_empty());
    let (asked, prep_rx) = bounded(1);
    harness.apply(Message::Prepare(asked));
    let prepared = prep_rx
        .try_recv()
        .unwrap()
        .prepare(builtins().clone(), None)
        .unwrap();
    let (reply, set_rx) = bounded(1);
    harness.apply(Message::SetSchedule(Box::new(prepared), reply));
    set_rx.try_recv().unwrap().unwrap();
    harness.apply(Message::Resume);

    let running = harness.submit(token(1, 13, 20));
    harness.run_until(100, |harness| harness.tokens(running).len() >= 3);

    let (reply, paused): (_, Receiver<()>) = bounded(1);
    harness.apply(Message::Pause(reply));
    harness.run_until(40, |_| !paused.is_empty());
    let (reply, rb_rx) = bounded(1);
    harness.apply(Message::RollbackSchedule(reply));
    rb_rx.try_recv().unwrap().unwrap();
    let batches_before_rollback = harness.batches().len();
    let taken_before_resume = harness.taken().len();
    let (reply, renumbered) = bounded(1);
    harness.apply(Message::Numerics(same_numerics, false, reply));
    renumbered.try_recv().unwrap();
    harness.apply(Message::Resume);
    harness.settle(200);

    assert!(harness.finished_with(running, FinishReason::MaxTokens));
    assert_eq!(harness.tokens(running).len(), 20);
    // No recompute prefill was issued for `running`: trusted unchanged-numerics rollback keeps it.
    let recomputed = harness
        .batches()
        .into_iter()
        .skip(batches_before_rollback)
        .any(|batch| batch.function == "prefill" && batch.requests.contains(&running));
    assert!(
        !recomputed,
        "trusted rollback with unchanged numerics must not force-preempt running requests"
    );
    // Publishing resumed after `RollbackSchedule`, so blocks filled post-rollback commit normally.
    let post_commits = harness
        .taken()
        .into_iter()
        .skip(taken_before_resume)
        .filter(|req| matches!(req, Request::Commit { .. }))
        .count();
    assert!(
        post_commits > 0,
        "post-rollback commits must publish blocks once RollbackSchedule resumes publishing"
    );
    assert_eq!(harness.failure(), None);
}

/// Requests that map another request's prompt blocks while those blocks' commits are still on
/// their way to the buffer pool wait to pin them. A change of the numerics at that moment
/// preempts every request, which gives back every position it holds: its waiting pins go with
/// them, so none maps the old blocks into its slot after the release, and each request resumes,
/// computes its record again under the new numerics and runs to its end (the fake device checks
/// that no batch writes a position its slot holds read-only).
#[test]
fn a_change_of_numerics_drops_the_pins_a_preempted_request_waited_to_make() {
    let mut harness = Deployment::tokens().build();
    let first = harness.submit(token(1, 13, 30));
    harness.run_until(60, |harness| !harness.tokens(first).is_empty());
    // The commits' answers are withheld: the later requests' maps of the first one's blocks
    // wait for them.
    harness
        .pool
        .withhold(|request, _| matches!(request, Request::Commit { .. }));
    let ids = [
        first,
        harness.submit(sharing(2, 1, 13, 30)),
        harness.submit(sharing(3, 1, 13, 30)),
    ];
    harness.step();

    let (reply, replied): (_, Receiver<()>) = bounded(1);
    harness.apply(Message::Pause(reply));
    harness.run_until(40, |_| !replied.is_empty());
    let (reply, renumbered) = bounded(1);
    let changed = engine::batch::Numerics(storage::key::Digest::new(b"other numerics").key());
    harness.apply(Message::Numerics(changed, false, reply));
    renumbered.try_recv().unwrap();
    harness.pool.release();
    harness.apply(Message::Resume);
    harness.settle(400);

    for id in ids {
        assert!(
            harness.finished_with(id, FinishReason::MaxTokens),
            "{}",
            harness.summary()
        );
        assert_eq!(harness.tokens(id).len(), 30);
    }
    assert_eq!(harness.failure(), None);
}

/// A pause that comes after the pool placed one reservation of the decided answer and before it
/// placed another holds that answer open, and launches nothing of it: the change of the numerics
/// at its boundary withdraws the answer whole, its placed reservation too, so no step of the old
/// numerics launches and the replacement of the declarations is taken; both requests resume and
/// run to their ends.
#[test]
fn a_change_of_numerics_withdraws_the_answer_a_pause_split_the_placements_of() {
    let mut harness = Deployment::tokens().build();
    let first = harness.submit(token(1, 9, 20));
    harness.run_until(40, |harness| harness.tokens(first).len() >= 2);
    let second = harness.submit(token(2, 9, 20));
    harness.run_until(20, |harness| harness.owner(second, A).is_some());
    for _ in 0..2 {
        harness.step();
    }
    // The second request's reservations wait at the pool while the first one's are placed.
    let owner = harness.owner(second, A);
    harness.pool.withhold(move |request, completion| {
        matches!(request, Request::Grow { .. })
            && matches!(
                completion,
                Completion::Place { owner: of, .. }
                | Completion::Shortage {
                    owner: Some(of), ..
                }
                    if Some(*of) == owner
            )
    });
    harness.step();
    harness.step();

    let (reply, replied): (_, Receiver<()>) = bounded(1);
    harness.apply(Message::Pause(reply));
    harness.step();
    harness.pool.release();
    harness.run_until(40, |_| !replied.is_empty());
    let (reply, renumbered) = bounded(1);
    let changed = engine::batch::Numerics(storage::key::Digest::new(b"other numerics").key());
    harness.apply(Message::Numerics(changed, false, reply));
    renumbered.try_recv().unwrap();
    harness.apply(Message::Resume);
    harness.settle(400);

    // The withdrawn reservation's `Grow` was placed and its completion still on its way: the
    // pool's table held its blocks, so their `Release` was taken, not refused.
    let refused: Vec<_> = harness
        .responses()
        .into_iter()
        .filter(|(request, completion)| {
            matches!(request, Request::Release { .. })
                && matches!(completion, Completion::Refused { .. })
        })
        .collect();
    assert!(refused.is_empty(), "{refused:?}");
    assert_eq!(harness.failure(), None);
    for id in [first, second] {
        assert!(
            harness.finished_with(id, FinishReason::MaxTokens),
            "{}",
            harness.summary()
        );
        assert_eq!(harness.tokens(id).len(), 20);
    }
}

/// A row set aside from an answer (`Input::Defer`: its placement was outstanding one measured
/// step after the answer was asked, and the other rows launched) still holds its reservation
/// when the numerics change with no answer open (the request beside it ended, and no decision
/// is taken while paused): the change withdraws it, so the replacement of the declarations is
/// taken; the request resumes and runs to its end.
#[test]
fn a_change_of_numerics_withdraws_a_row_set_aside_while_no_answer_is_open() {
    let mut harness = Deployment::tokens().build();
    let first = harness.submit(token(1, 9, 8));
    let second = harness.submit(token(2, 9, 20));
    harness.run_until(60, |harness| {
        harness.tokens(first).len() >= 2 && harness.tokens(second).len() >= 2
    });
    // The second request's next placements wait at the pool; the first one's are placed.
    let owner = harness.owner(second, A);
    harness.pool.withhold(move |request, completion| {
        matches!(request, Request::Grow { .. })
            && matches!(completion, Completion::Place { owner: of, .. } if Some(*of) == owner)
    });
    // Its row is set aside, and the first request decodes on without it to its end.
    harness.run_until(80, |harness| {
        harness.pool.withheld() > 0 && harness.finished_with(first, FinishReason::MaxTokens)
    });
    let held = harness.tokens(second).len();

    // The pause comes first and the placement after it: no decision is taken while paused, so the
    // placed row stays aside, holding its reservation, with no answer open.
    let (reply, replied): (_, Receiver<()>) = bounded(1);
    harness.apply(Message::Pause(reply));
    harness.step();
    harness.pool.release();
    harness.run_until(40, |_| !replied.is_empty());
    assert_eq!(harness.tokens(second).len(), held, "the aside row launched");
    let (reply, renumbered) = bounded(1);
    let changed = engine::batch::Numerics(storage::key::Digest::new(b"other numerics").key());
    harness.apply(Message::Numerics(changed, false, reply));
    renumbered.try_recv().unwrap();
    assert_eq!(harness.failure(), None);
    harness.apply(Message::Resume);
    harness.settle(400);

    let refused: Vec<_> = harness
        .responses()
        .into_iter()
        .filter(|(request, completion)| {
            matches!(request, Request::Release { .. })
                && matches!(completion, Completion::Refused { .. })
        })
        .collect();
    assert!(refused.is_empty(), "{refused:?}");
    assert_eq!(harness.failure(), None);
    assert!(
        harness.finished_with(second, FinishReason::MaxTokens),
        "{}",
        harness.summary()
    );
    assert_eq!(harness.tokens(first).len(), 8);
    assert_eq!(harness.tokens(second).len(), 20);
}

/// A request whose pin of another request's published blocks is still at the buffer pool when
/// the numerics change is preempted by the replacement: the pin's answer, read after the
/// request's release of those positions, enters none of them in the executor's tables, and the
/// request resumes, computes its record again under the new numerics and runs to its end (the
/// fake device checks that no completion reaches the tables after a request that gave up its
/// positions).
#[test]
fn a_change_of_numerics_enters_no_block_a_preempted_request_s_pin_answers_late() {
    let mut harness = Deployment::tokens().build();
    let first = harness.submit(token(1, 13, 30));
    harness.run_until(80, |harness| harness.tokens(first).len() >= 3);
    // The second request's pin of the first one's blocks waits at the pool.
    harness
        .pool
        .withhold(|request, _| matches!(request, Request::Pin { .. }));
    let second = harness.submit(sharing(2, 1, 13, 30));
    harness.step();

    let (reply, replied): (_, Receiver<()>) = bounded(1);
    harness.apply(Message::Pause(reply));
    harness.run_until(40, |_| !replied.is_empty());
    let (reply, renumbered) = bounded(1);
    let changed = engine::batch::Numerics(storage::key::Digest::new(b"other numerics").key());
    harness.apply(Message::Numerics(changed, false, reply));
    renumbered.try_recv().unwrap();
    harness.pool.release();
    harness.apply(Message::Resume);
    harness.settle(400);

    assert_eq!(harness.failure(), None);
    for id in [first, second] {
        assert!(
            harness.finished_with(id, FinishReason::MaxTokens),
            "{}",
            harness.summary()
        );
        assert_eq!(harness.tokens(id).len(), 30);
    }
}

/// Sends `Bound` of the region `kv-0` to `units`, answered by `deadline` at the latest, and
/// returns the receiver of its reply.
pub(super) fn bound(harness: &mut Harness, units: u32, deadline: Instant) -> Receiver<Bounded> {
    bound_yielding(harness, units, deadline, false)
}

/// [`bound`], whose running requests past the bound give way at once when `yields`.
fn bound_yielding(
    harness: &mut Harness,
    units: u32,
    deadline: Instant,
    yields: bool,
) -> Receiver<Bounded> {
    let kv = harness.region("kv-0");
    let (reply, replied) = bounded(1);
    harness.apply(Message::Bound(
        kv,
        units,
        Some(deadline),
        if yields {
            BoundMode::Yield
        } else {
            BoundMode::Wait
        },
        reply,
    ));
    replied
}

/// A deployment of `deployment` that computed eight prompts of 64 tokens, whose blocks it
/// caches, and runs a request of a 40-token prompt and 24 tokens past its second token, with
/// the unit of the last page it was placed: a bound to that unit leaves the request's last page
/// past it, and the cached blocks' room within it.
fn running_past(deployment: Deployment) -> (Harness, proto::request::RequestId, u32) {
    let mut harness = deployment.build();
    for id in 1..=8 {
        harness.submit(token(id, 64, 1));
        harness.settle(200);
    }
    let running = harness.submit(token(9, 40, 24));
    harness.run_until(30, |harness| harness.tokens(running).len() >= 2);
    let units = last_unit(&placed(&mut harness, 0));
    (harness, running, units)
}

/// The pages of region `kv-0` the buffer pool placed, from its `skip`th completion on.
pub(super) fn placed(harness: &mut Harness, skip: usize) -> Vec<Page> {
    let kv = u32::from(harness.region("kv-0"));
    let responses = harness.responses().into_iter().skip(skip);
    let pages = responses.flat_map(|(_, completion)| match completion {
        Completion::Place { blocks, .. } => {
            blocks.into_iter().flat_map(|(_, _, pages)| pages).collect()
        }
        _ => Vec::new(),
    });
    pages.filter(|page| page.arena == kv).collect()
}

/// The unit the last byte of `pages` lies in: a bound to it leaves the last page past it.
fn last_unit(pages: &[Page]) -> u32 {
    let end = pages
        .iter()
        .map(|page| page.offset + page.bytes)
        .max()
        .unwrap();
    u32::try_from((end - 1) / KV_UNIT).unwrap()
}

/// The first prompt token a later request of `id` computes: 0 when it reads no cached block of
/// its prompt, past the blocks it reads otherwise.
fn first_computed(harness: &Harness, id: proto::request::RequestId, skip: usize) -> i32 {
    let batches = harness.batches().into_iter().skip(skip);
    let mut prefills = batches.filter(|batch| batch.requests.contains(&id));
    let first = prefills.next().expect("a prefill of the request");
    crate::harness::row_positions(&first, id)[0]
}

/// A bound below cached blocks no request holds evicts the blocks past it and no other, and is
/// responded to once the arena took it, with the units it holds; it waits for no request. A later
/// request of a prompt cached within the bound reads its blocks; one of a prompt cached past it
/// computes it from its start.
#[test]
fn a_bound_evicts_the_cached_blocks_past_it_and_keeps_those_within_it() {
    let mut harness = Deployment::tokens().build();
    let mut pages = Vec::new();
    for id in 1..=8 {
        let skip = harness.responses().len();
        harness.submit(token(id, 64, 1));
        harness.settle(200);
        pages.push(placed(&mut harness, skip));
    }
    // The bound ends where the first four prompts' pages end; a prompt placed wholly past it is
    // the one a bound evicts.
    let units = u32::try_from(
        pages[..4]
            .iter()
            .flatten()
            .map(|page| page.offset + page.bytes)
            .max()
            .unwrap()
            .div_ceil(KV_UNIT),
    )
    .unwrap();
    let bytes = u64::from(units) * KV_UNIT;
    let past = (5..=8u64)
        .zip(&pages[4..])
        .find(|(_, pages)| pages.iter().all(|page| page.offset >= bytes))
        .map(|(id, _)| id)
        .expect("a prompt placed wholly past the first four");

    let deadline = harness.now() + Duration::from_secs(600);
    let replied = bound(&mut harness, units, deadline);
    harness.run_until(50, |_| !replied.is_empty());
    match replied.try_recv().unwrap() {
        Bounded::Reached(reached) => assert!(reached <= units, "{reached} > {units}"),
        other => panic!("{other:?}"),
    }

    let skip = harness.batches().len();
    let within = harness.submit(sharing(101, 1, 64, 2));
    let beyond = harness.submit(sharing(102, past, 64, 2));
    harness.settle(200);
    assert!(
        first_computed(&harness, within, skip) > 0,
        "the blocks within the bound stay cached"
    );
    assert_eq!(first_computed(&harness, beyond, skip), 0);
    for id in [within, beyond] {
        assert!(harness.finished_with(id, FinishReason::MaxTokens), "{id:?}");
    }
}

/// A bound below the pages a running request holds waits for it: the request runs to its end, every
/// page placed from the bound on lies within the bound, and once the request ended the bound is
/// responded to with units within it; a prompt arriving meanwhile runs within the bound too.
#[test]
fn a_bound_waits_for_the_running_request_past_it_and_places_within_it() {
    let mut harness = Deployment::tokens().build();
    for id in 1..=8 {
        harness.submit(token(id, 64, 1));
        harness.settle(200);
    }
    let running = harness.submit(token(9, 40, 24));
    harness.run_until(30, |harness| harness.tokens(running).len() >= 2);
    let units = last_unit(&placed(&mut harness, 0));

    let skip = harness.responses().len();
    let deadline = harness.now() + Duration::from_secs(600);
    let replied = bound(&mut harness, units, deadline);
    harness.run(5);
    assert!(
        replied.is_empty(),
        "the running request still holds pages past the bound"
    );
    let arriving = harness.submit(token(10, 8, 4));
    harness.settle(400);
    assert!(harness.finished_with(running, FinishReason::MaxTokens));
    assert_eq!(harness.tokens(running).len(), 24);
    assert!(harness.finished_with(arriving, FinishReason::MaxTokens));

    harness.run_until(50, |_| !replied.is_empty());
    match replied.try_recv().unwrap() {
        Bounded::Reached(reached) => assert!(reached <= units, "{reached} > {units}"),
        other => panic!("{other:?}"),
    }
    let bytes = u64::from(units) * KV_UNIT;
    for page in placed(&mut harness, skip) {
        assert!(page.offset + page.bytes <= bytes, "{page:?} past {bytes}");
    }
}

/// A bound whose deadline passes before the pages past it left is responded to with the units
/// the arena still holds, the unit its pages reach and the running requests that hold pages past
/// the bound; the arena keeps its quota, and the request runs to its end.
#[test]
fn a_bound_past_its_deadline_states_what_holds_the_units_past_it() {
    let mut harness = Deployment::tokens().build();
    let running = harness.submit(token(1, 40, 60));
    harness.run_until(30, |harness| harness.tokens(running).len() >= 2);
    let pages = placed(&mut harness, 0);
    let units = last_unit(&pages);
    let reach = u32::try_from(
        pages
            .iter()
            .map(|page| page.offset + page.bytes)
            .max()
            .unwrap()
            .div_ceil(KV_UNIT),
    )
    .unwrap();

    let deadline = harness.now();
    let replied = bound(&mut harness, units, deadline);
    harness.run_until(5, |_| !replied.is_empty());
    match replied.try_recv().unwrap() {
        Bounded::Held {
            units: held,
            reach: reached,
            requests,
            ..
        } => {
            assert_eq!(held, 256);
            assert!(reached >= reach, "{reached} < {reach}");
            assert_eq!(requests, 1);
        }
        other => panic!("{other:?}"),
    }
    harness.settle(400);
    assert!(harness.finished_with(running, FinishReason::MaxTokens));
    assert_eq!(harness.tokens(running).len(), 60);
}

/// A yielding bound below the pages a running request holds does not wait for it to end: the
/// request gives way at once, its KV kept in the host tier, and the bound is reached; the
/// request then resumes from the host tier's copies of its blocks, runs to its end within the
/// bound, and generates every token it would have.
#[test]
fn a_yielding_bound_has_the_request_past_it_give_way_and_resume_from_the_host_tier() {
    let (mut control, uninterrupted, _) = running_past(Deployment::tokens().host(256));
    control.settle(400);
    assert!(control.finished_with(uninterrupted, FinishReason::MaxTokens));
    let expected = control.tokens(uninterrupted);
    assert_eq!(expected.len(), 24);

    let (mut harness, running, units) = running_past(Deployment::tokens().host(256));
    let skip = harness.responses().len();
    let taken = harness.taken().len();

    let deadline = harness.now() + Duration::from_secs(600);
    let replied = bound_yielding(&mut harness, units, deadline, true);
    harness.run_until(50, |_| !replied.is_empty());
    match replied.try_recv().unwrap() {
        Bounded::Reached(reached) => assert!(reached <= units, "{reached} > {units}"),
        other => panic!("{other:?}"),
    }
    assert!(
        harness.terminal(running).is_none(),
        "the request gave way before its end"
    );

    harness.settle(400);
    assert!(harness.finished_with(running, FinishReason::MaxTokens));
    assert_eq!(harness.tokens(running), expected);
    let loaded = harness
        .taken()
        .into_iter()
        .skip(taken)
        .any(|request| matches!(request, Request::Load { .. }));
    assert!(loaded, "the request resumed from the host tier");
    let bytes = u64::from(units) * KV_UNIT;
    for page in placed(&mut harness, skip) {
        assert!(page.offset + page.bytes <= bytes, "{page:?} past {bytes}");
    }
}

/// Requests that give way for a reclaim bound stay preempted until the bound ends. A reclaim
/// bound states the published blocks past it, and those stay cached on the device until the
/// shrink takes them; a resumption maps the deepest cached prefix of a request's record, so a
/// request resumed under the bound would map the bound's tail again, hold it, and keep the
/// region from ever reaching the bound. Two requests that publish nothing hold the arena's low
/// units while two more are placed past unit 32 and end, so the room below the bound is free;
/// the two past it give way once, the bound is reached, and each then resumes and runs to its
/// end.
#[test]
fn requests_that_give_way_for_a_reclaim_bound_resume_only_once_it_ends() {
    let mut harness = Deployment::tokens().host(256).kv_units(64).build();
    let fillers: Vec<_> = (1..=2u64)
        .map(|id| {
            let mut request = token(id, 60, 8);
            request.cache.write = false;
            harness.submit(request)
        })
        .collect();
    harness.run_until(60, |harness| {
        fillers.iter().all(|id| !harness.tokens(*id).is_empty())
    });
    let ids: Vec<_> = (3..=4u64)
        .map(|id| harness.submit(token(id, 40, 24)))
        .collect();
    harness.run_until(400, |harness| {
        fillers.iter().all(|id| harness.terminal(*id).is_some())
            && ids.iter().all(|id| harness.tokens(*id).len() >= 2)
    });
    // The published blocks of the two requests, all past unit 32: the tail the bound states.
    let tail: Vec<Key> = ids
        .iter()
        .flat_map(|id| harness.committed(harness.owner(*id, A).unwrap()))
        .collect();
    let units = 32;

    let kv = harness.region("kv-0");
    let (reply, replied) = bounded(1);
    let deadline = harness.now() + Duration::from_secs(600);
    harness.apply(Message::Bound(
        kv,
        units,
        Some(deadline),
        BoundMode::Reclaim {
            tail: tail.into(),
            yields: true,
            await_lends: false,
            reservations: Reservations::default(),
        },
        reply,
    ));
    harness.run_until(400, |_| !replied.is_empty());
    match replied.try_recv().unwrap() {
        Bounded::Reached(reached) => assert!(reached <= units, "{reached} > {units}"),
        other => panic!("{other:?}: {}", harness.summary()),
    }

    harness.settle(800);
    for id in &ids {
        assert!(
            harness.finished_with(*id, FinishReason::MaxTokens),
            "{:?} {}",
            harness.events(*id),
            harness.summary()
        );
    }
    harness.next_report();
    let preempted: u64 = harness
        .reports()
        .into_iter()
        .map(|report| report.preempted_requests)
        .sum();
    assert!(
        preempted <= ids.len() as u64,
        "{preempted} preemptions: {}",
        harness.summary()
    );
}

/// A yielding bound of a region without a host tier keeps the request past it running, as its
/// KV would otherwise be lost: it is answered at once with the request that holds pages past
/// it, the region keeps its quota, and the request runs to its end.
#[test]
fn a_yielding_bound_without_a_host_tier_keeps_its_requests_and_is_unkept() {
    let (mut harness, running, units) = running_past(Deployment::tokens());

    let deadline = harness.now() + Duration::from_secs(600);
    let replied = bound_yielding(&mut harness, units, deadline, true);
    harness.run_until(5, |_| !replied.is_empty());
    assert_eq!(
        replied.try_recv(),
        Ok(Bounded::Unkept {
            requests: 1,
            failure: KeepFailure::NoHostTier,
        })
    );

    harness.settle(400);
    assert!(harness.finished_with(running, FinishReason::MaxTokens));
    assert_eq!(harness.tokens(running).len(), 24);
}

/// Sends a reclaim `Bound` (`BoundMode::Reclaim`, which carries no deadline) of the region `kv-0`
/// to `units` and returns the receiver of its reply.
fn bound_reclaim(harness: &mut Harness, units: u32) -> Receiver<Bounded> {
    let kv = harness.region("kv-0");
    let (reply, replied) = bounded(1);
    harness.apply(Message::Bound(
        kv,
        units,
        None,
        BoundMode::Reclaim {
            tail: std::sync::Arc::from([]),
            yields: false,
            await_lends: false,
            reservations: Reservations::default(),
        },
        reply,
    ));
    replied
}

/// A reclaim bound waits for no request to end by itself. Below the pages a running request
/// owns, with no release of its own under way, it is answered as it begins: held, with the
/// request that keeps the region past it, the region left at its quota and the request running
/// on to its end. Once the request ended, a reclaim bound to the same units is reached as soon as
/// the pool answers the shrink it asks.
#[test]
fn a_reclaim_bound_is_held_at_once_past_a_running_request_and_reached_once_it_ended() {
    let (mut harness, running, units) = running_past(Deployment::tokens());

    let replied = bound_reclaim(&mut harness, units);
    match replied.try_recv() {
        Ok(Bounded::Held { requests, .. }) => assert_eq!(requests, 1),
        other => panic!("a reclaim bound nothing it issued can advance is held at once: {other:?}"),
    }

    harness.settle(400);
    assert!(harness.finished_with(running, FinishReason::MaxTokens));
    assert_eq!(harness.tokens(running).len(), 24);

    let replied = bound_reclaim(&mut harness, units);
    harness.run_until(5, |_| !replied.is_empty());
    match replied.try_recv() {
        Ok(Bounded::Reached(reached)) => assert!(reached <= units, "{reached} > {units}"),
        other => panic!("{other:?}"),
    }
}

/// A drain ends every bound: a bound still owed is responded to with the units its region holds.
#[test]
fn a_drain_responds_to_the_bounds_it_ends() {
    let mut harness = Deployment::tokens().build();
    let running = harness.submit(token(1, 40, 60));
    harness.run_until(30, |harness| harness.tokens(running).len() >= 2);
    let units = last_unit(&placed(&mut harness, 0));
    let deadline = harness.now() + Duration::from_secs(600);
    let replied = bound(&mut harness, units, deadline);
    harness.run(3);
    assert!(replied.is_empty());

    let _drained = harness.drain(harness.now() + Duration::from_secs(600));
    assert_eq!(replied.try_recv(), Ok(Bounded::Ended(256)));
}

/// A running request past a bound whose room the cached blocks fill grows within it by evicting
/// only the blocks its steps take, the least recently used first: it runs to its end, the bound
/// is reached, and the prompt cached last is still read by a later request of it.
#[test]
fn a_request_past_a_bound_evicts_only_the_cached_blocks_it_grows_into() {
    // Three cached prompts of 16 blocks each fill most of a 64-unit arena.
    let mut harness = Deployment::tokens().kv_units(64).build();
    for id in 1..=3 {
        harness.submit(token(id, 64, 1));
        harness.settle(200);
    }
    let running = harness.submit(token(9, 8, 40));
    harness.run_until(30, |harness| harness.tokens(running).len() >= 2);
    let units = last_unit(&placed(&mut harness, 0));

    let deadline = harness.now() + Duration::from_secs(600);
    let replied = bound(&mut harness, units, deadline);
    harness.settle(400);
    assert!(harness.finished_with(running, FinishReason::MaxTokens));
    assert_eq!(harness.tokens(running).len(), 40);
    harness.run_until(50, |_| !replied.is_empty());
    match replied.try_recv().unwrap() {
        Bounded::Reached(reached) => assert!(reached <= units, "{reached} > {units}"),
        other => panic!("{other:?}"),
    }

    let skip = harness.batches().len();
    let reads = harness.submit(sharing(10, 3, 64, 2));
    harness.settle(200);
    assert!(
        first_computed(&harness, reads, skip) > 0,
        "the prompt cached last stays cached"
    );
}

/// A cached block past a bound that every arriving request would map (a prompt prefix they all
/// share) is let go while they keep arriving: a request admitted while the bound is outstanding
/// reads no cached block and computes its prompt within the bound, and once the requests that held
/// places as the bound began ended, the block is evicted and the bound reached. Every request runs
/// to its end.
#[test]
fn a_bound_past_a_prefix_every_arrival_shares_is_reached_while_they_keep_arriving() {
    let mut harness = Deployment::tokens().build();
    // Cached blocks of prompts no later request shares fill the arena's low units: the arrivals
    // evict them as they grow within the bound.
    for id in 1..=8 {
        harness.submit(token(id, 64, 1));
        harness.settle(200);
    }
    // The shared prompt's blocks, published past them: the bound ends where they begin.
    let skip = harness.responses().len();
    harness.submit(sharing(100, 100, 64, 1));
    harness.settle(200);
    let first = placed(&mut harness, skip)
        .iter()
        .map(|page| page.offset)
        .min()
        .unwrap();
    let units = u32::try_from(first / KV_UNIT).unwrap();

    // Requests sharing the prompt run as the bound begins, mapping its blocks.
    let mut sharers = Vec::new();
    for id in 101..=103 {
        sharers.push(harness.submit(sharing(id, 100, 64, 16)));
        harness.run(2);
    }
    let deadline = harness.now() + Duration::from_secs(600);
    let replied = bound(&mut harness, units, deadline);

    // Requests sharing the prompt keep arriving, each before the one before it ended.
    for id in 104..=140 {
        if !replied.is_empty() {
            break;
        }
        sharers.push(harness.submit(sharing(id, 100, 64, 16)));
        harness.run(3);
    }
    match replied.try_recv() {
        Ok(Bounded::Reached(reached)) => assert!(reached <= units, "{reached} > {units}"),
        other => panic!("the bound was not reached while requests kept arriving: {other:?}"),
    }

    harness.settle(400);
    for id in sharers {
        assert!(harness.finished_with(id, FinishReason::MaxTokens), "{id:?}");
        assert_eq!(harness.tokens(id).len(), 16);
    }
}

/// When a non-preempting `Message::Bound` (`yields = false`) cuts below both a live shared prefix
/// and running requests' private pages while older unheld LRU cached blocks sit below the bound,
/// the page reserve evicts only the exact LRU shortfall and `Slabs::evacuate_tail` compacts the
/// live tail pages (including the held shared prefix) below the bound via `Move` — reaching the
/// bound WHILE the long-running requests are still running (never preempting them and never
/// dropping prefix cache hits for subsequent arrivals).
#[test]
fn a_bound_compacts_movable_tail_pages_and_shared_prefix_below_bound_preserving_cache_hits() {
    let mut harness = Deployment::tokens().build();
    // Fill older unheld LRU cached blocks at the low end of the arena (`0..N`).
    for id in 1..=8 {
        harness.submit(token(id, 64, 1));
        harness.settle(200);
    }

    // Publish shared prompt 100 strictly past those older cached blocks; set `units` right before
    // prompt 100 so EVERY block of prompt 100 and its readers' decode pages lie past `units`.
    let skip_publish = harness.responses().len();
    harness.submit(sharing(100, 100, 64, 1));
    harness.settle(200);
    let first = placed(&mut harness, skip_publish)
        .iter()
        .map(|page| page.offset)
        .min()
        .unwrap();
    let units = u32::try_from(first / KV_UNIT).unwrap();
    assert!(units > 0);

    // Launch two long-running requests sharing prompt 100 (`max_tokens = 48`) so both the shared
    // prefix blocks and their private decode pages sit strictly past `units`.
    let r1 = harness.submit(sharing(101, 100, 64, 48));
    let r2 = harness.submit(sharing(102, 100, 64, 48));
    harness.run_until(30, |harness| {
        harness.tokens(r1).len() >= 2 && harness.tokens(r2).len() >= 2
    });
    let taken_before = harness.taken().len();

    let deadline = harness.now() + Duration::from_secs(600);
    let replied = bound(&mut harness, units, deadline);
    // Compacting the tail must reach `units` WELL BEFORE the 48-token requests finish.
    harness.run_until(40, |_| !replied.is_empty());
    match replied.try_recv() {
        Ok(Bounded::Reached(reached)) => assert!(reached <= units, "{reached} > {units}"),
        other => panic!("bound did not compact tail pages below {units}: {other:?}"),
    }
    assert!(
        harness.terminal(r1).is_none() && harness.terminal(r2).is_none(),
        "bound compacted tail pages while both long-running requests were still running"
    );
    let moved = harness
        .taken()
        .into_iter()
        .skip(taken_before)
        .any(|request| matches!(request, Request::Moved { .. }));
    assert!(
        moved,
        "tail compaction must relocate pages via BufferPool Move"
    );

    // A new arrival sharing prompt 100 must hit the relocated prefix cache below `units`.
    let skip_arrival = harness.batches().len();
    let arrival = harness.submit(sharing(103, 100, 64, 4));
    harness.settle(400);
    assert!(
        first_computed(&harness, arrival, skip_arrival) > 0,
        "shared prefix compacted below the bound must preserve prefix cache hits"
    );
    for (id, expected) in [(r1, 48), (r2, 48), (arrival, 4)] {
        assert!(harness.finished_with(id, FinishReason::MaxTokens), "{id:?}");
        assert_eq!(harness.tokens(id).len(), expected);
    }
}

/// An update rolls back while the serving epoch drains lending its running requests. The target's
/// promotion took the lease of the shared KV region while the serving epoch still ran requests,
/// whose steps the target's allocator then placed, and the drain lent them at its first step
/// boundary. The serving epoch's promotion reaches its own units before any `Resume`, as an engine
/// resumes only once its region holds no unit past the segments its ranks map, and the serving
/// epoch then serves on.
#[test]
fn a_rollback_while_a_lending_drain_runs_reaches_the_epoch_s_units_and_serves_on() {
    let mut serving = Deployment::tokens().kv_units(16).kv_limit(64).build();
    let running: Vec<_> = (1..=4)
        .map(|id| serving.submit(token(id, 13, 200)))
        .collect();
    serving.run(20);
    assert!(
        running.iter().all(|&id| serving.terminal(id).is_none()),
        "the requests still run when the update starts"
    );

    // The target's ranks create units 16 to 63, and its promotion takes the lease of the region.
    let mut target = serving.beside(Deployment::tokens().kv_units(64));
    target.grant("kv-0", 1, 16, 48);
    target.resize("kv-0", 64);

    // The serving epoch steps again beside the target and drains at its next step boundary,
    // lending its running requests.
    let mut serving = target.switch_to_parked();
    let (reply, _drained) = bounded(1);
    let boundary = serving.now();
    serving.apply(Message::Drain(
        MigrationCause::Drain,
        Some(boundary),
        false,
        true,
        reply,
    ));
    serving.run(5);

    // The update rolls back: the target's session closes and the serving epoch is promoted again.
    let target = serving.switch_to_parked();
    let before = target.responses().len();
    let mut serving = target.roll_back();
    let kv = u32::from(serving.region("kv-0"));
    let own = 16 * KV_UNIT;
    let reached = |harness: &Harness| {
        let responses = harness.responses().into_iter().skip(before);
        responses
            .filter_map(|response| match response {
                (Request::SetTarget { arena, bytes }, Completion::Resized { bytes: took })
                    if arena == kv && bytes == own =>
                {
                    Some(took)
                }
                _ => None,
            })
            .any(|took| took <= own)
    };
    serving.run_until(50, |harness| reached(harness));

    serving.apply(Message::Resume);
    let fresh = serving.submit(token(10, 13, 8));
    serving.settle(800);
    assert!(
        serving.finished_with(fresh, FinishReason::MaxTokens),
        "{:?}",
        serving.terminal(fresh)
    );
}

/// A rollback's promotion asks the pool for the serving epoch's own units while the target's
/// cached blocks lie in the units the target grew the shared region by. The pool evicts those
/// blocks, which nothing but its cache holds, and the region reaches the epoch's units with no
/// `Flush` and no request. The serving epoch, drained before the target ran and resumed after the
/// rollback, then serves on: the requests it admits keep generating to their ends, none cut short.
#[test]
fn a_rollback_shrink_reaches_the_epoch_s_units_past_the_target_s_cached_blocks() {
    // The region may grow past the serving epoch's 16 units into a segment of the target's.
    let mut serving = Deployment::tokens().kv_units(16).kv_limit(64).build();
    let replied = serving.drain(serving.now() + Duration::from_secs(60));
    serving.run_until(50, |_| replied.try_recv().is_ok());

    // The target's ranks create units 16 to 63, and its promotion grows the region into them;
    // its request of a 100-token prompt (25 blocks) leaves cached blocks past unit 16.
    let mut target = serving.beside(Deployment::tokens().kv_units(64));
    target.grant("kv-0", 1, 16, 48);
    assert_eq!(target.resize("kv-0", 64), 64);
    let wide = target.submit(token(1, 100, 2));
    target.run_until(400, |harness| harness.terminal(wide).is_some());
    target.settle(50);
    let before = target.responses().len();

    let mut serving = target.roll_back();
    serving.apply(Message::Resume);
    let kv = u32::from(serving.region("kv-0"));
    let own = 16 * KV_UNIT;
    let reached = |harness: &Harness| {
        let responses = harness.responses().into_iter().skip(before);
        responses
            .filter_map(|response| match response {
                (Request::SetTarget { arena, bytes }, Completion::Resized { bytes: took })
                    if arena == kv && bytes == own =>
                {
                    Some(took)
                }
                _ => None,
            })
            .any(|took| took <= own)
    };

    // With no request and no `Flush`, the region reaches the epoch's units.
    serving.run_until(50, |harness| reached(harness));

    // Requests the serving epoch admits then, together needing more than its 16 units, run to
    // their ends.
    let requests = [
        serving.submit(token(2, 13, 40)),
        serving.submit(token(3, 20, 16)),
        serving.submit(token(4, 24, 16)),
    ];
    serving.settle(800);
    for (id, generated) in requests.into_iter().zip([40, 16, 16]) {
        assert!(
            serving.finished_with(id, FinishReason::MaxTokens),
            "{id:?}: {:?}",
            serving.terminal(id)
        );
        assert_eq!(serving.tokens(id).len(), generated);
    }
}

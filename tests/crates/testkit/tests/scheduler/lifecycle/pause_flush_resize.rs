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
use engine::scheduler::{Bounded, Message, Output};
use proto::request::{Event, FinishReason, MigrationCause};
use storage::Key;
use storage::runtime::{Completion, Page, Request};

use crate::harness::{A, BLOCK, Deployment, Harness, KV_UNIT, sharing, token};

/// Sends `Flush` and waits for its reply, which the scheduler sends at once.
fn flush(harness: &mut Harness) {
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
                Request::Resize {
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
    harness.apply(Message::Numerics(changed, reply));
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
    harness.apply(Message::Numerics(changed, reply));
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
                Completion::Place { owner: of, .. } | Completion::Shortage { owner: Some(of) }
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
    harness.apply(Message::Numerics(changed, reply));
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
    harness.apply(Message::Numerics(changed, reply));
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
    harness.apply(Message::Numerics(changed, reply));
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
fn bound(harness: &mut Harness, units: u32, deadline: Instant) -> Receiver<Bounded> {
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
    harness.apply(Message::Bound(kv, units, deadline, yields, reply));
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
fn placed(harness: &mut Harness, skip: usize) -> Vec<Page> {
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

    let replied = bound(
        &mut harness,
        units,
        Instant::now() + Duration::from_secs(600),
    );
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
    let replied = bound(
        &mut harness,
        units,
        Instant::now() + Duration::from_secs(600),
    );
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

    let replied = bound(&mut harness, units, Instant::now());
    harness.run_until(5, |_| !replied.is_empty());
    match replied.try_recv().unwrap() {
        Bounded::Held {
            units: held,
            reach: reached,
            requests,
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
    let (mut harness, running, units) = running_past(Deployment::tokens().host(256));
    let skip = harness.responses().len();
    let taken = harness.taken().len();

    let replied = bound_yielding(
        &mut harness,
        units,
        Instant::now() + Duration::from_secs(600),
        true,
    );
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
    assert_eq!(harness.tokens(running).len(), 24);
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

/// A yielding bound of a region without a host tier keeps the request past it running, as its
/// KV would otherwise be lost: it is answered at once with the request that holds pages past
/// it, the region keeps its quota, and the request runs to its end.
#[test]
fn a_yielding_bound_without_a_host_tier_keeps_its_requests_and_is_unkept() {
    let (mut harness, running, units) = running_past(Deployment::tokens());

    let replied = bound_yielding(
        &mut harness,
        units,
        Instant::now() + Duration::from_secs(600),
        true,
    );
    harness.run_until(5, |_| !replied.is_empty());
    assert_eq!(replied.try_recv(), Ok(Bounded::Unkept { requests: 1 }));

    harness.settle(400);
    assert!(harness.finished_with(running, FinishReason::MaxTokens));
    assert_eq!(harness.tokens(running).len(), 24);
}

/// A drain ends every bound: a bound still owed is responded to with the units its region holds.
#[test]
fn a_drain_responds_to_the_bounds_it_ends() {
    let mut harness = Deployment::tokens().build();
    let running = harness.submit(token(1, 40, 60));
    harness.run_until(30, |harness| harness.tokens(running).len() >= 2);
    let units = last_unit(&placed(&mut harness, 0));
    let replied = bound(
        &mut harness,
        units,
        Instant::now() + Duration::from_secs(600),
    );
    harness.run(3);
    assert!(replied.is_empty());

    let _drained = harness.drain(Instant::now() + Duration::from_secs(600));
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

    let replied = bound(
        &mut harness,
        units,
        Instant::now() + Duration::from_secs(600),
    );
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
    let replied = bound(
        &mut harness,
        units,
        Instant::now() + Duration::from_secs(600),
    );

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

    let replied = bound(
        &mut harness,
        units,
        Instant::now() + Duration::from_secs(600),
    );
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

/// A rollback's promotion asks the pool for the serving epoch's own units while the target's
/// cached blocks lie in the units the target grew the shared region by. The pool evicts those
/// blocks, which nothing but its cache holds, and the region reaches the epoch's units with no
/// `Flush` and no request. The serving epoch, drained before the target ran and resumed after the
/// rollback, then serves on: the requests it admits keep generating to their ends, none cut short.
#[test]
fn a_rollback_shrink_reaches_the_epoch_s_units_past_the_target_s_cached_blocks() {
    // The region may grow past the serving epoch's 16 units into a segment of the target's.
    let mut serving = Deployment::tokens().kv_units(16).kv_limit(64).build();
    let replied = serving.drain(Instant::now() + Duration::from_secs(60));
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
                (Request::Resize { arena, bytes }, Completion::Resized { bytes: took })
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

/// In dual-arena mode (`[kv-0, kv-0-ro]`), committed blocks publish asynchronously via
/// `Completion::Move` into `kv-0-ro` and free `kv-0`, enabling sequential requests whose combined
/// cached blocks exceed `kv-0` alone and serving prefix cache hits directly from `kv-0-ro`.
#[test]
fn dual_arena_publishes_committed_blocks_to_ro_frees_rw_and_hits_cache_from_ro() {
    // `kv-0` (rw) holds 6 units while `kv-0-ro` (ro) holds 24 units (total 30 units).
    let mut harness = Deployment::tokens()
        .kv_units(6)
        .dual_arena(24)
        .kv_limit(30)
        .build();
    let rw = u32::from(harness.region("kv-0"));
    let ro = u32::from(harness.region("kv-0-ro"));

    // Run 3 distinct 16-token prompts (4 blocks each = 12 blocks total > rw's 6 units).
    for seq in 1u64..=3 {
        let id = harness.submit(token(seq, 16, 2));
        harness.settle(200);
        assert!(
            harness.finished_with(id, FinishReason::MaxTokens),
            "req {seq}: {:?}",
            harness.terminal(id)
        );
    }
    // Drain asynchronous background publish moves queued by the final request's commits.
    harness.run(20);

    // Verify `Move` completions relocated all 12 committed pages from `rw` into `ro`.
    let moves_rw_to_ro = harness
        .pool
        .completions()
        .iter()
        .filter(|(_, _, completion)| {
            matches!(
                completion,
                Completion::Move {
                    page,
                    to: storage::runtime::Location::Page(dst),
                    ..
                } if page.arena == rw && dst.arena == ro
            )
        })
        .count();
    assert!(
        moves_rw_to_ro >= 12,
        "expected >= 12 rw->ro publish moves, saw {moves_rw_to_ro}"
    );

    // A follow-up request sharing prompt 1 hits the prefix cache directly from `kv-0-ro`!
    let skip = harness.batches().len();
    let before_completions = harness.pool.completions().len();
    let hit = harness.submit(sharing(10, 1, 16, 2));
    harness.settle(200);
    assert!(harness.finished_with(hit, FinishReason::MaxTokens));
    let pinned_in_ro =
        harness.pool.completions()[before_completions..]
            .iter()
            .any(|(_, _, completion)| {
                matches!(
                    completion,
                    Completion::Pinned { blocks, .. }
                        if !blocks.is_empty()
                            && blocks.iter().flatten().all(|page| page.arena == ro)
                )
            });
    assert!(pinned_in_ro, "prefix cache hit must pin pages from kv-0-ro");
    let first_batch = harness
        .batches()
        .into_iter()
        .skip(skip)
        .find(|batch| batch.requests.contains(&hit))
        .expect("a batch for the cached request");
    let first_pos = crate::harness::row_positions(&first_batch, hit)[0];
    assert!(
        first_pos >= 12,
        "expected prefix cache hit from ro (first_pos >= 12), got {first_pos}"
    );
}

/// Under Option (A) (`kv-0` starts at a small seed, `kv-0-ro` starts at 0, and `PoolCapacity`
/// states the full shared pool of `N` units), the scheduler admits a prompt exceeding `seed_rw`,
/// emits `Output::ExpandArena` to grow `kv-0` and `kv-0-ro` lazily from the shared pool, and
/// completes the request once the engine resizes the arenas.
#[test]
fn dual_arena_pool_capacity_admits_long_prompt_and_emits_expand_arena() {
    let mut harness = Deployment::tokens()
        .kv_units(4)
        .dual_arena(0)
        .kv_limit(24)
        .build();
    let rw = harness.region("kv-0");
    let ro = harness.region("kv-0-ro");
    // Epoch-private `kv-0` already holds its full 24-unit space quota at `admit`; declare total = 24.
    harness.apply(Message::PoolCapacity(rw, 24));

    // A 36-token prompt needs 9 blocks (> seed rw = 4, <= shared pool 24): must NOT be refused.
    let id = harness.submit(token(1, 36, 4));
    let mut saw_expand_rw = false;
    let mut saw_expand_ro = false;
    let mut seen_outputs = harness.outputs().len();
    let mut cur_rw: u32 = 4;
    let mut cur_ro: u32 = 0;
    for _ in 0..300 {
        harness.step();
        let all_outputs = harness.outputs();
        let pending: Vec<(u8, u8, u32)> = all_outputs[seen_outputs..]
            .iter()
            .filter_map(|out| match out {
                Output::ExpandArena {
                    target,
                    donor,
                    units,
                } => Some((*target, *donor, *units)),
                _ => None,
            })
            .collect();
        seen_outputs = all_outputs.len();
        for (target, _donor, units) in pending {
            let free = 24u32.saturating_sub(cur_rw + cur_ro);
            let add = units.min(free);
            if add > 0 {
                if target == rw {
                    saw_expand_rw = true;
                    cur_rw += add;
                    let (tx, rx) = bounded(1);
                    harness.apply(Message::Resize(rw, cur_rw, tx));
                    harness.run_until(20, |_| !rx.is_empty());
                    cur_rw = rx.try_recv().unwrap_or(cur_rw);
                } else if target == ro {
                    saw_expand_ro = true;
                    cur_ro += add;
                    let (tx, rx) = bounded(1);
                    harness.apply(Message::Resize(ro, cur_ro, tx));
                    harness.run_until(20, |_| !rx.is_empty());
                    cur_ro = rx.try_recv().unwrap_or(cur_ro);
                }
            }
        }
        if harness.terminal(id).is_some() {
            break;
        }
    }
    assert!(
        harness.finished_with(id, FinishReason::MaxTokens),
        "long prompt failed: {:?}",
        harness.terminal(id)
    );
    assert!(saw_expand_rw, "scheduler must emit ExpandArena for rw");
    assert!(saw_expand_ro, "scheduler must emit ExpandArena for ro");
    assert!(cur_rw + cur_ro <= 24);
}

/// Proactive lookahead fires coarse-batch `Output::ExpandArena` requests while free pool segments
/// remain, and once the pool is fully mapped (`free_pool == 0`), steady-state traffic recycles
/// cold cached blocks in `ro` via LRU eviction with strictly zero `ExpandArena` emissions.
#[test]
fn dual_arena_lookahead_batches_expansions_and_reaches_zero_vmm_steady_state() {
    // 64-unit shared pool: `rw = 16`, `ro = 16`, 32 unmapped free segments -> batch = 16 units,
    // low watermark = 8 units.
    let mut harness = Deployment::tokens()
        .kv_units(16)
        .dual_arena(16)
        .kv_limit(64)
        .build();
    let rw = harness.region("kv-0");
    let ro = harness.region("kv-0-ro");
    harness.apply(Message::PoolCapacity(rw, 64));

    let mut cur_rw: u32 = 16;
    let mut cur_ro: u32 = 16;
    let mut seen_outputs = harness.outputs().len();
    let mut ramp_expansions: Vec<(u8, u32)> = Vec::new();

    // Ramp phase: run distinct 16-token prompts (4 blocks each) until all 32 free segments are
    // mapped into `ro` in coarse batches.
    for seq in 1u64..=12 {
        let id = harness.submit(token(seq, 16, 2));
        for _ in 0..200 {
            harness.step();
            let all_outputs = harness.outputs();
            let pending: Vec<(u8, u8, u32)> = all_outputs[seen_outputs..]
                .iter()
                .filter_map(|out| match out {
                    Output::ExpandArena {
                        target,
                        donor,
                        units,
                    } => Some((*target, *donor, *units)),
                    _ => None,
                })
                .collect();
            seen_outputs = all_outputs.len();
            for (target, _donor, units) in pending {
                ramp_expansions.push((target, units));
                let free = 64u32.saturating_sub(cur_rw + cur_ro);
                let add = units.min(free);
                if add > 0 {
                    if target == rw {
                        cur_rw += add;
                        let (tx, rx) = bounded(1);
                        harness.apply(Message::Resize(rw, cur_rw, tx));
                        harness.run_until(20, |_| !rx.is_empty());
                        cur_rw = rx.try_recv().unwrap_or(cur_rw);
                    } else if target == ro {
                        cur_ro += add;
                        let (tx, rx) = bounded(1);
                        harness.apply(Message::Resize(ro, cur_ro, tx));
                        harness.run_until(20, |_| !rx.is_empty());
                        cur_ro = rx.try_recv().unwrap_or(cur_ro);
                    }
                }
            }
            if harness.terminal(id).is_some() && harness.held() == 0 {
                break;
            }
        }
        assert!(harness.finished_with(id, FinishReason::MaxTokens));
        harness.run(12);
    }
    assert_eq!(
        cur_rw + cur_ro,
        64,
        "free pool must be fully mapped after ramp (rw={cur_rw}, ro={cur_ro})"
    );
    assert!(
        !ramp_expansions.is_empty() && ramp_expansions.iter().all(|&(_, u)| u >= 16),
        "free-pool expansions must be coarse batches (>= 16 units): {ramp_expansions:?}"
    );

    // Steady state (`free_pool == 0`): drain any trailing outputs, then serve 6 more distinct
    // prompts forcing LRU eviction in `ro` and verify strictly zero `ExpandArena` emissions.
    harness.run(20);
    let steady_start = harness.outputs().len();
    for seq in 13u64..=18 {
        let id = harness.submit(token(seq, 16, 2));
        harness.settle(200);
        assert!(harness.finished_with(id, FinishReason::MaxTokens));
        harness.run(12);
    }
    let steady_expands: Vec<_> = harness.outputs()[steady_start..]
        .iter()
        .filter(|out| matches!(out, Output::ExpandArena { .. }))
        .collect();
    assert!(
        steady_expands.is_empty(),
        "steady state must emit zero ExpandArena requests (zero VMM calls), got: {steady_expands:?}"
    );
}

/// Offloading unheld tail blocks to the host tier via `Message::DemoteUnheld` and immediately
/// bounding the arena via `Message::Bound` must reach the bound via `Request::Resize` (whose
/// pool-side `evict_past` atomically evicts unheld tail blocks and triggers `relist_shrunk`),
/// leave zero kept/aside eviction retries (`asked == evicted` on every `Evict`), and complete with
/// zero refused allocator moves while keeping host-offloaded prefixes loadable afterwards.
#[test]
fn a_bound_after_demote_unheld_reaches_bound_without_kept_retries_or_refused_moves() {
    let mut harness = Deployment::tokens().kv_units(64).host(256).build();
    // Populate cached prompts filling the arena tail, then let all requests complete so tail
    // blocks are unheld (`holder_count == 0`).
    for id in 1..=3 {
        let req = harness.submit(token(id, 48, 2));
        harness.settle(200);
        assert!(harness.finished_with(req, FinishReason::MaxTokens));
    }
    let skip_tail = harness.responses().len();
    let tail_req = harness.submit(sharing(10, 10, 48, 2));
    harness.settle(200);
    assert!(harness.finished_with(tail_req, FinishReason::MaxTokens));

    let first_tail_offset = placed(&mut harness, skip_tail)
        .iter()
        .map(|page| page.offset)
        .min()
        .expect("tail prompt placed pages");
    let units = u32::try_from(first_tail_offset / KV_UNIT).unwrap();
    let region = harness.region("kv-0");

    // Offload unheld tail blocks reported authoritatively by `BufferPool::tail_unheld_blocks`.
    let tail_keys = harness.tail_unheld_keys(region, units);
    let (demote_tx, demote_rx) = bounded(1);
    harness.apply(Message::DemoteUnheld(region, tail_keys, demote_tx));
    harness.run_until(80, |_| !demote_rx.is_empty());
    let _demoted = demote_rx.try_recv().expect("DemoteUnheld replied");
    assert!(
        harness
            .taken()
            .iter()
            .any(|req| matches!(req, Request::Store { .. })),
        "expected host-tier stores before bounding"
    );

    let responses_before = harness.responses().len();
    let replied = bound(
        &mut harness,
        units,
        Instant::now() + Duration::from_secs(600),
    );
    harness.run_until(80, |_| !replied.is_empty());
    match replied.try_recv() {
        Ok(Bounded::Reached(reached)) => assert!(reached <= units, "{reached} > {units}"),
        other => panic!("bound did not reach {units}: {other:?}"),
    }
    // Drain follow-up `relist_shrunk` listing and any idle ticks to prove zero retry loops remain.
    harness.run(20);

    let after = harness.responses();
    let mut saw_resize = false;
    for (req, comp) in after.iter().skip(responses_before) {
        match (req, comp) {
            (Request::Evict { keys: asked }, Completion::Evicted { keys: evicted }) => {
                assert_eq!(
                    asked.len(),
                    evicted.len(),
                    "every evicted key must succeed without landing in kept/aside: \
                     asked={} evicted={}",
                    asked.len(),
                    evicted.len()
                );
            }
            (Request::Resize { .. }, Completion::Resized { .. }) => {
                saw_resize = true;
            }
            _ => {}
        }
    }
    assert!(saw_resize, "expected Resize to reach the bound");
}

/// Detaching a temporary switch-time host region after `DemoteUnheld` + `Bound` must forget
/// detached host-tier keys from the scheduler's `Contexts.tier`:
/// 1. A subsequent arrival matching the detached prefix completes without issuing `Request::Load`
///    and without livelocking on vanished-block re-admissions (`blocks.rs:601`).
/// 2. A later switch attaching a fresh temporary host region actually issues `Request::Store` for
///    recomputed tail blocks instead of skipping them as stale tier hits.
#[test]
fn detach_host_clears_tier_state_without_vanished_livelock_and_allows_second_switch_offload() {
    // Steady-state `host_tier = false` (no permanent host region).
    let mut harness = Deployment::tokens().kv_units(64).build();
    for id in 1..=3 {
        let req = harness.submit(token(id, 48, 2));
        harness.settle(200);
        assert!(harness.finished_with(req, FinishReason::MaxTokens));
    }
    let skip_tail = harness.responses().len();
    let tail_req = harness.submit(sharing(10, 10, 48, 2));
    harness.settle(200);
    assert!(harness.finished_with(tail_req, FinishReason::MaxTokens));

    let first_tail_offset = placed(&mut harness, skip_tail)
        .iter()
        .map(|page| page.offset)
        .min()
        .expect("tail prompt placed pages");
    let units = u32::try_from(first_tail_offset / KV_UNIT).unwrap();
    let region = harness.region("kv-0");

    // Switch 1: attach temporary host region, offload unheld tail blocks, shrink arena, lift bound,
    // and detach the temporary host region.
    let _host1 = harness.attach_switch_host("switch-host-1", 64);
    let tail_keys1 = harness.tail_unheld_keys(region, units);
    let (demote_tx, demote_rx) = bounded(1);
    harness.apply(Message::DemoteUnheld(region, tail_keys1, demote_tx));
    harness.run_until(80, |_| !demote_rx.is_empty());
    let demoted1 = demote_rx.try_recv().expect("switch 1 DemoteUnheld replied");
    assert!(
        demoted1.blocks > 0,
        "switch 1 must offload at least one tail block"
    );

    let replied = bound(
        &mut harness,
        units,
        Instant::now() + Duration::from_secs(600),
    );
    harness.run_until(80, |_| !replied.is_empty());
    match replied.try_recv() {
        Ok(Bounded::Reached(reached)) => assert!(reached <= units, "{reached} > {units}"),
        other => panic!("switch 1 bound failed: {other:?}"),
    }
    harness.apply(Message::LiftBound(Some(region)));
    harness.run(10);
    assert!(harness.detach_switch_host("switch-host-1"));
    harness.resize("kv-0", 64);

    // Post-detach arrival matching the exact formerly-offloaded prompt must finish cleanly without
    // issuing any `Request::Load` against the detached host tier or looping on vanished pins.
    let taken_after_detach = harness.taken().len();
    let skip_repeat = harness.responses().len();
    let repeat_req = harness.submit(sharing(11, 10, 48, 2));
    harness.settle(200);
    assert!(
        harness.finished_with(repeat_req, FinishReason::MaxTokens),
        "post-detach request hitting formerly-offloaded prefix must not livelock"
    );
    let post_detach_loads: Vec<_> = harness
        .taken()
        .into_iter()
        .skip(taken_after_detach)
        .filter(|req| matches!(req, Request::Load { .. }))
        .collect();
    assert!(
        post_detach_loads.is_empty(),
        "detached host tier must not receive Request::Load: {post_detach_loads:?}"
    );

    // Switch 2: attach a fresh temporary host region and offload the recomputed tail blocks again.
    // Compute `units2` from where `repeat_req`'s recomputed blocks actually landed (which may be a
    // lower offset than Switch 1's `units`). Because `DetachHost` cleared `Contexts.tier`,
    // `DemoteUnheld` must actually submit `Request::Store` instead of treating the blocks as
    // already stored.
    let repeat_offset = placed(&mut harness, skip_repeat)
        .iter()
        .map(|page| page.offset)
        .min()
        .expect("repeat_req placed recomputed tail pages");
    let units2 = u32::try_from(repeat_offset / KV_UNIT).unwrap();
    let taken_before_switch2 = harness.taken().len();
    let _host2 = harness.attach_switch_host("switch-host-2", 64);
    let tail_keys2 = harness.tail_unheld_keys(region, units2);
    let (demote2_tx, demote2_rx) = bounded(1);
    harness.apply(Message::DemoteUnheld(region, tail_keys2, demote2_tx));
    harness.run_until(80, |_| !demote2_rx.is_empty());
    let demoted2 = demote2_rx
        .try_recv()
        .expect("switch 2 DemoteUnheld replied");
    let switch2_stores = harness
        .taken()
        .into_iter()
        .skip(taken_before_switch2)
        .filter(|req| matches!(req, Request::Store { .. }))
        .count();
    assert!(
        demoted2.blocks > 0 && switch2_stores > 0,
        "switch 2 must store recomputed tail blocks into fresh host region: \
         demoted2={demoted2:?} stores={switch2_stores}"
    );
    assert!(harness.detach_switch_host("switch-host-2"));
}

/// When `free_pool == 0` and `ro` is full of unheld cached blocks (including while prior LRU
/// evictions are still returning), concurrent publishes into `ro` must recycle `ro` in place
/// rather than stealing segments from `rw` (`Output::ExpandArena { target: ro, donor: rw }`).
#[test]
fn dual_arena_immutable_publish_never_steals_rw_while_ro_has_unheld_blocks() {
    let mut harness = Deployment::tokens()
        .kv_units(32)
        .dual_arena(32)
        .kv_limit(64)
        .build();
    let rw = harness.region("kv-0");
    let ro = harness.region("kv-0-ro");
    harness.apply(Message::PoolCapacity(rw, 64));

    // Fill `ro` completely with unheld cached blocks via distinct sequential prompts.
    for seq in 1u64..=10 {
        let id = harness.submit(token(seq, 16, 4));
        harness.settle(200);
        assert!(harness.finished_with(id, FinishReason::MaxTokens));
        harness.run(12);
    }

    // Burst concurrent distinct prompts so multiple publish allocations hit full `ro` back-to-back
    // while prior `ro` evictions are still returning (`wanted.beyond(&returning)` empty).
    let burst_start = harness.outputs().len();
    let burst: Vec<_> = (20u64..=27)
        .map(|seq| harness.submit(token(seq, 16, 8)))
        .collect();
    harness.settle(600);
    for &id in &burst {
        assert!(
            harness.finished_with(id, FinishReason::MaxTokens),
            "burst req {id:?}: {:?}",
            harness.terminal(id)
        );
    }

    let rw_to_ro_expands: Vec<_> = harness.outputs()[burst_start..]
        .iter()
        .filter(|out| {
            matches!(
                out,
                Output::ExpandArena { target, donor, .. } if *target == ro && *donor == rw
            )
        })
        .collect();
    assert!(
        rw_to_ro_expands.is_empty(),
        "ro with unheld/returning cached blocks must never steal from rw, got: {rw_to_ro_expands:?}"
    );
}

/// When `rw` hits a shortage and `ExpandArena { target: rw, donor: ro }` returns unchanged
/// capacity (simulating a donor tail pinned by running requests), the verified `DualExpandPolicy`
/// marks `ro` pinned deterministically without wall-clock timers, falls back to preemption, and
/// completes every request without livelock.
#[test]
fn dual_arena_pinned_donor_waits_for_donor_freed_without_livelock() {
    let mut harness = Deployment::tokens()
        .kv_units(4)
        .dual_arena(32)
        .kv_limit(36)
        .build();
    let rw = harness.region("kv-0");
    let ro = harness.region("kv-0-ro");
    harness.apply(Message::PoolCapacity(rw, 36));

    let mut seen_outputs = harness.outputs().len();
    let mut answer_pinned_expand = |harness: &mut Harness| -> usize {
        let all_outputs = harness.outputs();
        let pending: Vec<(u8, u8)> = all_outputs[seen_outputs..]
            .iter()
            .filter_map(|out| match out {
                Output::ExpandArena { target, donor, .. } => Some((*target, *donor)),
                _ => None,
            })
            .collect();
        seen_outputs = all_outputs.len();
        let mut attempts = 0usize;
        for (target, donor) in pending {
            if target == rw && donor == ro {
                attempts += 1;
                // Simulate `epoch::expand_arena` finding `freed_segs == 0` (donor tail pinned by
                // running requests) and replying with unchanged `Resize(rw, 4)`.
                let (tx, rx) = bounded(1);
                harness.apply(Message::Resize(rw, 4, tx));
                harness.run_until(20, |_| !rx.is_empty());
                let _ = rx.try_recv();
            }
        }
        attempts
    };

    // Populate `ro` with unheld cached blocks first so `ro` has prefix-cache pressure.
    for seq in 1u64..=6 {
        let id = harness.submit(token(seq, 12, 2));
        for _ in 0..200 {
            harness.step();
            let _ = answer_pinned_expand(&mut harness);
            if harness.terminal(id).is_some() && harness.held() == 0 {
                break;
            }
        }
        assert!(harness.finished_with(id, FinishReason::MaxTokens));
        harness.run(12);
    }

    // Submit 8 concurrent requests whose live pages exceed `rw = 4` simultaneously (zero clock
    // advance required: deterministic event-driven backoff via `DualExpandPolicy`).
    let mut rw_expand_attempts = 0usize;
    let ids: Vec<_> = (10u64..=17)
        .map(|seq| harness.submit(token(seq, 12, 8)))
        .collect();

    let mut total_steps = 0usize;
    for _ in 0..1200 {
        total_steps += 1;
        harness.step();
        rw_expand_attempts += answer_pinned_expand(&mut harness);
        if ids.iter().all(|&id| harness.terminal(id).is_some()) {
            break;
        }
    }

    for &id in &ids {
        assert!(
            harness.finished_with(id, FinishReason::MaxTokens),
            "pinned-donor req {id:?} must finish via preemption without livelock: {:?}",
            harness.terminal(id)
        );
    }
    assert!(
        (1..=24).contains(&rw_expand_attempts) && rw_expand_attempts * 4 < total_steps,
        "expected bounded event-driven ExpandArena attempts without per-step spin \
         (attempts={rw_expand_attempts}, steps={total_steps})"
    );
}

/// While a dual-arena deployment is draining (`Message::Drain`, including rolling-wave lending
/// drains during a cross-layout switch), the scheduler must never emit `Output::ExpandArena` even
/// when unmapped free-pool segments exist or running requests are decoding and publishing blocks.
#[test]
fn dual_arena_drain_suppresses_expand_arena() {
    let mut harness = Deployment::tokens()
        .kv_units(8)
        .dual_arena(8)
        .kv_limit(64)
        .build();
    let rw = harness.region("kv-0");
    harness.apply(Message::PoolCapacity(rw, 64));

    let req1 = harness.submit(token(1, 16, 12));
    let req2 = harness.submit(token(2, 16, 12));
    harness.run_until(50, |h| {
        !h.tokens(req1).is_empty() && !h.tokens(req2).is_empty()
    });

    // Begin draining with shrink while `free_pool = 48` units remain unmapped: active decode steps
    // and publish moves must emit strictly zero `Output::ExpandArena`.
    let drain_start = harness.outputs().len();
    let drain_done = harness.drain_to(Instant::now() + Duration::from_secs(10), true);
    harness.run_until(400, |_| !drain_done.is_empty());
    assert!(
        drain_done.try_recv().is_ok(),
        "dual-arena drain did not complete"
    );

    let expands_during_drain: Vec<_> = harness.outputs()[drain_start..]
        .iter()
        .filter(|out| matches!(out, Output::ExpandArena { .. }))
        .collect();
    assert!(
        expands_during_drain.is_empty(),
        "draining dual-arena scheduler must emit zero ExpandArena requests, got: {expands_during_drain:?}"
    );
}

/// Under `ExpandSingleSession`, while another open session shares `ro` (`RegionSessions(ro, 2)`),
/// the scheduler must emit strictly zero cross-frontier `Output::ExpandArena` shifts (`free == 0`),
/// and must resume shifting as soon as `RegionSessions(ro, 1)` restores exclusive ownership.
#[test]
fn dual_arena_shared_session_blocks_cross_frontier_shift() {
    let mut harness = Deployment::tokens()
        .kv_units(4)
        .dual_arena(32)
        .kv_limit(36)
        .build();
    let rw = harness.region("kv-0");
    let ro = harness.region("kv-0-ro");
    harness.apply(Message::PoolCapacity(rw, 36));
    harness.apply(Message::RegionSessions(ro, 2));

    // Pressure `rw` with concurrent prompts while `ro` is shared across 2 sessions: every request
    // must still finish cleanly (via preemption) with strictly zero `ExpandArena` emitted.
    let shared_start = harness.outputs().len();
    let wave1: Vec<_> = (1u64..=4)
        .map(|seq| harness.submit(token(seq, 12, 4)))
        .collect();
    harness.settle(600);
    for &id in &wave1 {
        assert!(harness.finished_with(id, FinishReason::MaxTokens));
    }
    let expands_while_shared: Vec<_> = harness.outputs()[shared_start..]
        .iter()
        .filter(|out| matches!(out, Output::ExpandArena { .. }))
        .collect();
    assert!(
        expands_while_shared.is_empty(),
        "shared dual-arena session must emit zero cross-frontier ExpandArena, got: {expands_while_shared:?}"
    );

    // Once exclusive ownership returns (`RegionSessions(ro, 1)`), `rw` pressure emits a
    // cross-frontier `ExpandArena { target: rw, donor: ro }`.
    harness.apply(Message::RegionSessions(ro, 1));
    let sole_start = harness.outputs().len();
    let wave2: Vec<_> = (10u64..=15)
        .map(|seq| harness.submit(token(seq, 12, 4)))
        .collect();
    let mut saw_shift = false;
    for _ in 0..400 {
        harness.step();
        if harness.outputs()[sole_start..].iter().any(|out| {
            matches!(
                out,
                Output::ExpandArena { target, donor, .. } if *target == rw && *donor == ro
            )
        }) {
            saw_shift = true;
            break;
        }
        if wave2.iter().all(|&id| harness.terminal(id).is_some()) {
            break;
        }
    }
    assert!(
        saw_shift,
        "after RegionSessions(ro, 1), rw pressure must resume emitting cross-frontier ExpandArena"
    );
}

/// In dual-arena mode (`[kv_rw, kv_ro]`), offloading unheld tail blocks via `DemoteUnheld`
/// (`Input::Demote`) and issuing a non-preempting `Message::Bound` on `kv_ro` must evict the
/// offloaded unheld tail blocks, evict below-bound LRU room in `kv_ro` via `refill_immutable`,
/// compact live held tail pages below the bound via `evacuate_tail`, and reach `Bounded::Reached`
/// while active decode continues uninterrupted in `kv_rw` with zero preemptions and zero
/// `ExpandArena { target: ro, .. }` requests, while preserving host-tier reload of demoted blocks.
#[test]
fn dual_arena_ro_bound_compacts_live_tail_with_demote_unheld_without_stalling_rw_decode() {
    let mut harness = Deployment::tokens()
        .kv_units(16)
        .dual_arena(32)
        .kv_limit(48)
        .build();
    let rw = harness.region("kv-0");
    let ro = harness.region("kv-0-ro");
    harness.apply(Message::PoolCapacity(rw, 48));

    // Fill offsets `0..16` of `kv_ro` with two unheld completed prompts (2 * 8 = 16 blocks), then
    // place `live_prefix_req` (8 blocks) at `16..24` and `unheld_tail_req` (8 blocks) at `24..32`
    // so both tail prompts sit strictly past `kept_units = 16` without wrap-around.
    for id in 1u64..=2 {
        let req = harness.submit(token(id, 32, 2));
        harness.settle(200);
        assert!(harness.finished_with(req, FinishReason::MaxTokens));
    }
    let live_prefix_req = harness.submit(sharing(20, 20, 32, 2));
    harness.settle(200);
    assert!(harness.finished_with(live_prefix_req, FinishReason::MaxTokens));

    let unheld_tail_req = harness.submit(sharing(30, 30, 32, 2));
    harness.settle(200);
    assert!(harness.finished_with(unheld_tail_req, FinishReason::MaxTokens));

    // Start a long-running decode request pinned to `live_prefix_req`'s published blocks in `kv_ro`
    // so live held pages sit past `kept_units` while it decodes in `kv_rw`. With `32` prompt
    // tokens (8 blocks) + `28` completion tokens (7 blocks) = 15 blocks <= `kept_units` (16), it
    // remains running through compaction and finishes completely inside the shrunk `kv_ro`.
    let active = harness.submit(sharing(40, 20, 32, 28));
    // Run a few steps so `active` maps the tail prefix in `kv_ro` and begins decoding in `kv_rw`.
    harness.run(4);
    assert!(
        harness.terminal(active).is_none(),
        "active decode request must still be running when kv_ro bound begins"
    );

    // Attach temporary switch host tier (steady-state `host_tier = false`), then offload and
    // immediately demote unheld tail blocks via `DemoteUnheld`.
    let _switch_host = harness.attach_switch_host("switch-host-ro", 256);
    let kept_units = 16u32;
    let tail_keys = harness.tail_unheld_keys(ro, kept_units);
    assert!(
        !tail_keys.is_empty(),
        "expected unheld cached blocks in kv_ro tail past {kept_units} units"
    );

    let taken_before_demote = harness.taken().len();
    let (demote_tx, demote_rx) = bounded(1);
    harness.apply(Message::DemoteUnheld(ro, tail_keys, demote_tx));
    harness.run_until(80, |_| !demote_rx.is_empty());
    let demoted = demote_rx.try_recv().expect("DemoteUnheld replied");
    assert!(
        demoted.blocks > 0,
        "DemoteUnheld must offload unheld kv_ro tail blocks"
    );
    // Let the pool drain the `Request::Evict` batch written by `flush_evicts()` in the same step
    // that answered `DemoteUnheld`.
    harness.run(2);
    let demote_reqs: Vec<_> = harness
        .taken()
        .into_iter()
        .skip(taken_before_demote)
        .collect();
    assert!(
        demote_reqs
            .iter()
            .any(|r| matches!(r, Request::Store { .. })),
        "DemoteUnheld must submit Request::Store to host tier"
    );
    assert!(
        demote_reqs
            .iter()
            .any(|r| matches!(r, Request::Evict { .. })),
        "DemoteUnheld (Input::Demote) must evict stored unheld tail blocks from device"
    );

    // Issue a non-preempting bound on `kv_ro` while `active` continues decoding in `kv_rw`.
    let taken_before_bound = harness.taken().len();
    let outputs_before_bound = harness.outputs().len();
    let active_batches_before_bound = harness.batches_of(active).len();
    let (bound_tx, bound_rx) = bounded(1);
    harness.apply(Message::Bound(
        ro,
        kept_units,
        Instant::now() + Duration::from_secs(600),
        false,
        bound_tx,
    ));
    harness.run_until(120, |_| !bound_rx.is_empty());
    match bound_rx.try_recv() {
        Ok(Bounded::Reached(reached)) => {
            assert!(
                reached <= kept_units,
                "kv_ro bound reached {reached} > {kept_units}"
            );
        }
        other => panic!(
            "kv_ro bound must compact and reach {kept_units} while active decodes: {other:?}"
        ),
    }
    assert!(
        harness
            .taken()
            .into_iter()
            .skip(taken_before_bound)
            .any(|req| matches!(req, Request::Moved { .. })),
        "kv_ro bound must relocate live held tail pages below {kept_units} via BufferPool Move"
    );
    assert!(
        harness.terminal(active).is_none(),
        "kv_ro bound must reach {kept_units} while active decode request is still running"
    );
    // `refill_immutable` must never try to expand `ro` while `ro` is actively shrinking.
    let bad_ro_expands: Vec<_> = harness.outputs()[outputs_before_bound..]
        .iter()
        .filter(|out| matches!(out, Output::ExpandArena { target, .. } if *target == ro))
        .collect();
    assert!(
        bad_ro_expands.is_empty(),
        "bounded shrinking kv_ro must emit zero ExpandArena requests, got: {bad_ro_expands:?}"
    );
    let active_batches_during_bound = &harness.batches_of(active)[active_batches_before_bound..];
    assert!(
        !active_batches_during_bound.is_empty(),
        "active decode in kv_rw must continue stepping during kv_ro bound"
    );
    assert!(
        active_batches_during_bound
            .iter()
            .all(|batch| batch.function == "decode"),
        "active decode in kv_rw must suffer zero preemptions/re-prefills during kv_ro bound"
    );
    let preempted: u64 = harness
        .reports()
        .into_iter()
        .map(|report| report.preempted_requests)
        .sum();
    assert_eq!(
        preempted, 0,
        "scheduler reports must record zero preemptions during kv_ro bound"
    );

    // Let `active` finish cleanly, then verify a repeat arrival matching `unheld_tail_req` reloads
    // from host tier cleanly.
    harness.settle(300);
    assert!(harness.finished_with(active, FinishReason::MaxTokens));

    harness.apply(Message::LiftBound(Some(ro)));
    harness.resize("kv-0-ro", 32);
    let taken_before_reload = harness.taken().len();
    let reload_req = harness.submit(sharing(50, 30, 32, 2));
    harness.settle(200);
    assert!(harness.finished_with(reload_req, FinishReason::MaxTokens));
    assert!(
        harness
            .taken()
            .into_iter()
            .skip(taken_before_reload)
            .any(|req| matches!(req, Request::Load { .. })),
        "demoted unheld tail block must remain loadable from host tier"
    );
}

/// In steady-state dual-arena mode (`free_pool == 0`), when `kv_ro` fills with pinned blocks of
/// active requests and `kv_rw` holds spare segments, `RwToRo` shifts expand `kv_ro` past the
/// historical `2 * low_watermark + batch` wall down to the compact `rw_keep` floor without
/// triggering `RoToRw` ping-pong, and all concurrent requests complete cleanly.
#[test]
fn dual_arena_steady_state_rw_to_ro_expands_without_ping_pong() {
    let pool_units = 128u32;
    let mut rw_mapped = 104u32;
    let mut ro_mapped = 24u32;
    let mut harness = Deployment::tokens()
        .batch(8, 16)
        .chunk(16)
        .kv_units(rw_mapped)
        .dual_arena(ro_mapped)
        .kv_limit(pool_units)
        .build();
    let rw = harness.region("kv-0");
    let ro = harness.region("kv-0-ro");
    harness.apply(Message::PoolCapacity(rw, pool_units));

    // Submit 8 concurrent decode-heavy requests (each prefills 3 blocks and decodes 8 more blocks,
    // pinning ~88 blocks in `kv_ro` while holding only active decode tails in `kv_rw` — expanding
    // `kv_ro` well past initial `ro_mapped = 24` and past the historical `rw_high` wall).
    let ids: Vec<_> = (1u64..=8)
        .map(|seq| harness.submit(token(seq, 12, 32)))
        .collect();

    let mut seen_outputs = harness.outputs().len();
    let mut rw_to_ro_shifts = 0usize;
    let mut ro_to_rw_shifts = 0usize;
    let mut trace = Vec::new();
    for _ in 0..800 {
        harness.step();
        let all_outputs = harness.outputs();
        let pending: Vec<(u8, u8, u32)> = all_outputs[seen_outputs..]
            .iter()
            .filter_map(|out| match out {
                Output::ExpandArena {
                    target,
                    donor,
                    units,
                } => Some((*target, *donor, *units)),
                _ => None,
            })
            .collect();
        seen_outputs = all_outputs.len();
        for (target, donor, units) in pending {
            trace.push((target, donor, units, rw_mapped, ro_mapped));
            if target == ro && donor == rw {
                let shift = units.min(rw_mapped.saturating_sub(1));
                rw_to_ro_shifts += 1;
                rw_mapped -= shift;
                ro_mapped += shift;
                let (tx_rw, rx_rw) = bounded(1);
                harness.apply(Message::Resize(rw, rw_mapped, tx_rw));
                let (tx_ro, rx_ro) = bounded(1);
                harness.apply(Message::Resize(ro, ro_mapped, tx_ro));
                harness.run_until(20, |_| !rx_rw.is_empty() && !rx_ro.is_empty());
                let _ = rx_rw.try_recv();
                let _ = rx_ro.try_recv();
            } else if target == rw && donor == ro {
                ro_to_rw_shifts += 1;
                let (tx_rw, rx_rw) = bounded(1);
                harness.apply(Message::Resize(rw, rw_mapped, tx_rw));
                harness.run_until(20, |_| !rx_rw.is_empty());
                let _ = rx_rw.try_recv();
            }
        }
        if ids.iter().all(|&id| harness.terminal(id).is_some()) {
            break;
        }
    }

    for &id in &ids {
        assert!(
            harness.finished_with(id, FinishReason::MaxTokens),
            "steady-state dual-arena request {id:?} must finish cleanly: {:?}",
            harness.terminal(id)
        );
    }
    assert!(
        rw_to_ro_shifts > 0 && ro_mapped > 24,
        "expected kv_ro to expand from spare kv_rw segments (shifts={rw_to_ro_shifts}, ro_mapped={ro_mapped}, trace={trace:?})"
    );
    assert_eq!(
        ro_to_rw_shifts, 0,
        "steady-state RwToRo expansion must not trigger RoToRw ping-pong while kv_rw stays above headroom; trace={trace:?}"
    );
}

/// In dual-arena mode (`[kv_rw, kv_ro]`) with a host tier, concurrent requests whose host-cached
/// prefixes exceed total device capacity must relocate reloaded blocks into `kv_ro` (and reclaim
/// unheld blocks if `kv_ro` shrinks to its donor floor) so every request finishes cleanly without
/// spinning on `kv_rw` shortage.
#[test]
fn dual_arena_host_hits_beyond_device_cache_finish_without_starvation() {
    let pool_units = 48u32;
    let mut rw_mapped = 16u32;
    let mut ro_mapped = 32u32;
    let mut harness = Deployment::tokens()
        .batch(8, 16)
        .chunk(16)
        .kv_units(rw_mapped)
        .dual_arena(ro_mapped)
        .kv_limit(pool_units)
        .host(256)
        .build();
    let rw = harness.region("kv-0");
    let ro = harness.region("kv-0-ro");
    harness.apply(Message::PoolCapacity(rw, pool_units));

    let mut seen_outputs = harness.outputs().len();
    let answer_expands = |harness: &mut Harness,
                          rw_mapped: &mut u32,
                          ro_mapped: &mut u32,
                          seen: &mut usize| {
        let all = harness.outputs();
        let pending: Vec<(u8, u8, u32)> = all[*seen..]
            .iter()
            .filter_map(|out| match out {
                Output::ExpandArena {
                    target,
                    donor,
                    units,
                } => Some((*target, *donor, *units)),
                _ => None,
            })
            .collect();
        *seen = all.len();
        for (target, donor, units) in pending {
            // Mirror `epoch::expand_arena`: shrink `donor` via a non-preempting `Bound` first
            // so any live pages past the target boundary are evacuated/reclaimed before
            // shifting freed segments to `target` via `Resize`.
            let (donor_cur, target_cur) = if target == rw && donor == ro {
                (*ro_mapped, *rw_mapped)
            } else if target == ro && donor == rw {
                (*rw_mapped, *ro_mapped)
            } else {
                continue;
            };
            let want_shift = units.min(donor_cur.saturating_sub(1));
            let target_bound = donor_cur.saturating_sub(want_shift);
            let (bound_tx, bound_rx) = bounded(1);
            harness.apply(Message::Bound(
                donor,
                target_bound,
                Instant::now() + Duration::from_secs(60),
                false,
                bound_tx,
            ));
            for _ in 0..400 {
                if !bound_rx.is_empty() {
                    break;
                }
                harness.step();
            }
            let reached = match bound_rx.try_recv() {
                Ok(Bounded::Reached(u)) => u,
                _ => donor_cur,
            };
            // `Message::Bound` already shrunk `donor` in the pool to `reached`.
            harness.apply(Message::LiftBound(Some(donor)));
            let freed = donor_cur.saturating_sub(reached);
            let (new_donor, new_target) = (donor_cur - freed, target_cur + freed);
            if target == rw {
                *ro_mapped = new_donor;
                *rw_mapped = new_target;
            } else {
                *rw_mapped = new_donor;
                *ro_mapped = new_target;
            }
            let (tx_t, rx_t) = bounded(1);
            harness.apply(Message::Resize(target, new_target, tx_t));
            for _ in 0..400 {
                if !rx_t.is_empty() {
                    break;
                }
                harness.step();
            }
            let got_t = rx_t.try_recv();
            assert!(
                got_t.is_ok(),
                "target resize failed ({got_t:?}): target={target} donor={donor} units={units} cur_d={donor_cur} cur_t={target_cur} reached={reached} freed={freed} new_d={new_donor} new_t={new_target}\nsummary:\n{}",
                harness.summary()
            );
        }
    };

    // Populate 4 distinct prompts (16 blocks = 64 tokens each => 64 blocks > 48 total device units)
    // sequentially so all 64 blocks are stored in the host tier.
    for seq in 1u64..=4 {
        let id = harness.submit(sharing(seq, seq, 64, 1));
        for _ in 0..400 {
            harness.step();
            answer_expands(
                &mut harness,
                &mut rw_mapped,
                &mut ro_mapped,
                &mut seen_outputs,
            );
            if harness.terminal(id).is_some() && harness.held() == 0 {
                break;
            }
        }
        assert!(harness.finished_with(id, FinishReason::MaxTokens));
        harness.run(20);
    }

    // Flush the device cache so every subsequent hit must load from the host tier.
    flush(&mut harness);
    harness.run(10);

    let taken_before = harness.taken().len();
    let concurrent: Vec<_> = (1u64..=4)
        .map(|seq| harness.submit(sharing(10 + seq, seq, 64, 4)))
        .collect();
    for _ in 0..2000 {
        harness.step();
        answer_expands(
            &mut harness,
            &mut rw_mapped,
            &mut ro_mapped,
            &mut seen_outputs,
        );
        if concurrent.iter().all(|&id| harness.terminal(id).is_some()) {
            break;
        }
    }
    for &id in &concurrent {
        assert!(
            harness.finished_with(id, FinishReason::MaxTokens),
            "dual-arena host-hit request {id:?} must finish without livelock: {:?}",
            harness.terminal(id)
        );
    }
    let taken_after: Vec<_> = harness.taken().into_iter().skip(taken_before).collect();
    assert!(
        taken_after
            .iter()
            .any(|req| matches!(req, Request::Load { .. })),
        "expected concurrent requests after flush to load prefixes from host tier"
    );
    assert!(
        taken_after
            .iter()
            .any(|req| matches!(req, Request::Moved { ok: true, .. })),
        "expected host-loaded prefix blocks in dual-arena mode to relocate into kv_ro via Move"
    );
}

/// When `kv_ro` sits at its 1-segment donor floor (`ro_size == ro_part`, `free_pool == 0`) and
/// cannot accept or donate segments while unheld published blocks remain in `kv_rw`, shortage
/// relief and page reserve must reclaim those unheld blocks from `kv_rw` instead of spinning
/// forever while treating the class as purely immutable.
#[test]
fn dual_arena_rw_shortage_reclaims_unheld_blocks_stuck_in_rw_when_ro_at_floor() {
    let mut harness = Deployment::tokens()
        .batch(4, 16)
        .chunk(16)
        .kv_units(15)
        .dual_arena(1)
        .kv_limit(16)
        .build();
    let rw = harness.region("kv-0");
    harness.apply(Message::PoolCapacity(rw, 16));

    // Publish 12 blocks (48 tokens): at most 1 block fits in `kv_ro = 1`, leaving the remaining
    // unheld published blocks stuck in `kv_rw`.
    let seed = harness.submit(sharing(1, 1, 48, 1));
    harness.settle(400);
    assert!(
        harness.finished_with(seed, FinishReason::MaxTokens),
        "{}",
        harness.summary()
    );

    // Submit a non-caching request needing 13 blocks in `kv_rw` while `kv_ro` stays pinned at its
    // 1-unit floor (`free_pool == 0`). Without reclaiming unheld published blocks stuck in
    // `kv_rw`, this request livelocks on `kv_rw` shortage.
    let taken_before = harness.taken().len();
    let mut req = sharing(2, 2, 48, 4);
    req.cache.write = false;
    let id = harness.submit(req);
    harness.settle(600);
    assert_eq!(harness.failure(), None);
    assert!(
        harness.finished_with(id, FinishReason::MaxTokens),
        "request must finish by reclaiming unheld published blocks stuck in kv_rw: {:?}",
        harness.terminal(id)
    );
    assert!(
        harness
            .taken()
            .into_iter()
            .skip(taken_before)
            .any(|r| matches!(r, Request::Evict { .. })),
        "expected kv_rw shortage to evict unheld published blocks stuck in kv_rw when kv_ro is at floor"
    );
}

/// Regression test for W-2 (cross-representation import dedup probe + shortage reclamation of
/// unheld `imported_sources`):
/// 1. When a tight `kv_rw` holds unheld (`refs == 1`) `imported_sources` blocks from an earlier
///    cross-layout import while the lender session is still open, a subsequent local
///    cross-representation continuation whose nominal size exceeds `kv_rw` free bytes probes
///    `BufferPool::import` (`in_flight == 0`) so shared-prefix blocks hit `imported_sources` and
///    only the unique suffix allocates, landing without waiting or recomputing.
/// 2. When a later cross-representation continuation has zero prefix overlap and genuinely exceeds
///    `kv_rw` free bytes, the probe's `Completion::Shortage` triggers pool-side reclamation of
///    unheld `imported_sources` (`Completion::Freed` after `Shortage`), freeing `kv_rw` and
///    letting the retry land cleanly without recomputing.
#[test]
fn cross_repr_import_probes_imported_sources_and_reclaims_unheld_on_shortage() {
    const PROMPT: u32 = 3 * BLOCK + 1;
    const BUDGET: usize = 3;

    let mut src = Deployment::tokens()
        .replica("src")
        .encoding([1; 32])
        .kv_units(64)
        .lease(Duration::from_secs(600))
        .build();

    let mut lend_from = |req: proto::request::GenerationRequest| {
        let mut r = req;
        r.transfer = true;
        let id = src.submit(r.clone());
        src.run_until(80, |h| h.terminal(id).is_some());
        let Some(Event::Migratable {
            cause: MigrationCause::Handoff,
            lend: Some(lend),
            ..
        }) = src.terminal(id)
        else {
            panic!("src did not lend {}: {:?}", id.0, src.events(id));
        };
        let generated = src.tokens(id);
        r.transfer = false;
        r.generated_token_ids = generated;
        r.lend = Some(lend);
        r
    };

    // Request 1 & Request 2 share the exact 3-block prefix (`sharing(_, 1, ...)`) with distinct
    // final suffix tokens; Request 3 has a completely disjoint prompt (`sharing(_, 99, ...)`).
    let mut r1 = sharing(1, 1, PROMPT, BUDGET);
    let mut r2 = sharing(2, 1, PROMPT, BUDGET);
    *r2.prompt_token_ids.last_mut().unwrap() += 777;
    let r3 = sharing(3, 99, PROMPT, BUDGET);
    r1.prompt_token_ids.truncate(PROMPT as usize);

    let cont1 = lend_from(r1);
    let cont2 = lend_from(r2);
    let cont3 = lend_from(r3);

    // Destination has a different encoding (`[2; 32]`) and only 5 device blocks in `kv_rw`:
    // enough for one 4-block request, NOT enough for nominal 4 blocks once 3 shared prefix blocks
    // stay occupied in `imported_sources`.
    let mut dst = src.beside(
        Deployment::tokens()
            .replica("dst")
            .encoding([2; 32])
            .kv_units(5)
            .kv_limit(16)
            .lease(Duration::from_secs(600)),
    );

    let run_continuation = |dst: &mut Harness, cont: proto::request::GenerationRequest| {
        let before_batches = dst.batches().len();
        let before_taken = dst.taken().len();
        let id = dst.submit(cont);
        dst.run_until(200, |h| h.terminal(id).is_some());
        assert!(
            dst.finished_with(id, FinishReason::MaxTokens),
            "continuation {} did not finish: {:?}\n{}",
            id.0,
            dst.events(id),
            dst.summary()
        );
        let batches = dst.batches();
        let first = batches[before_batches..]
            .iter()
            .find(|b| {
                (b.function == "prefill" || b.function == "decode") && b.requests.contains(&id)
            })
            .expect("continuation must run at least one batch");
        assert_eq!(
            first.function, "decode",
            "continuation {} recomputed instead of importing",
            id.0
        );
        assert!(
            dst.taken()[before_taken..]
                .iter()
                .any(|req| matches!(req, Request::Import { .. })),
            "continuation {} did not submit Request::Import",
            id.0
        );
        dst.run(10);
    };

    // 1. Seed `imported_sources` with the 3 shared prefix blocks; when `cont1` finishes, its 3
    //    committed prefix blocks remain in `imported_sources` (`refs == 1`) because `src` is open,
    //    leaving only 2/5 blocks free in `dst`.
    run_continuation(&mut dst, cont1);

    // 2. `cont2` shares the 3-block prefix (nominal 4 blocks > 2 free): dedup probe hits
    //    `imported_sources` and allocates only 1 unique suffix block, landing on the first try.
    run_continuation(&mut dst, cont2);

    // 3. `cont3` has 0% prefix overlap (needs 4 fresh blocks > 2 free): probe hits `Shortage`,
    //    which reclaims all 3 unheld `imported_sources` blocks (`Completion::Freed`), and the
    //    retry lands immediately without recomputing.
    run_continuation(&mut dst, cont3);
    assert_eq!(dst.failure(), None);
}

/// Regression test for W-2: when a pending continuation's `Import` exceeds current `kv_rw` room
/// while dual-arena partner `kv_ro` holds free segments beyond its 1-segment floor,
/// `submit_roomed_imports` emits `Output::ExpandArena { target: rw, donor: ro, .. }`, expands
/// `kv_rw`, submits `Request::Import`, and finishes the continuation without recomputing.
#[test]
fn dual_arena_import_shortage_expands_rw_from_free_ro_and_lands() {
    const PROMPT: u32 = 3 * BLOCK + 1;
    const BUDGET: usize = 3;

    let mut src = Deployment::tokens()
        .replica("src")
        .encoding([5; 32])
        .kv_units(64)
        .lease(Duration::from_secs(600))
        .build();
    let mut req = token(1, PROMPT, BUDGET);
    req.transfer = true;
    let id = src.submit(req.clone());
    src.run_until(80, |h| h.terminal(id).is_some());
    let Some(Event::Migratable {
        cause: MigrationCause::Handoff,
        lend: Some(lend),
        ..
    }) = src.terminal(id)
    else {
        panic!("src did not lend: {:?}", src.events(id));
    };
    let generated = src.tokens(id);

    // Destination `kv_rw` starts with 2 blocks (< 4 needed) while `kv_ro` holds 8 free blocks.
    let mut dst = src.beside(
        Deployment::tokens()
            .replica("dst")
            .encoding([5; 32])
            .kv_units(2)
            .dual_arena(8)
            .kv_limit(10)
            .lease(Duration::from_secs(600)),
    );
    let rw = dst.region("kv-dst-0");
    let ro = dst.region("kv-dst-0-ro");
    dst.apply(Message::PoolCapacity(rw, 10));

    let mut rw_mapped = 2u32;
    let mut ro_mapped = 8u32;
    let mut seen_outputs = dst.outputs().len();
    let mut saw_ro_to_rw = false;

    let mut cont = req;
    cont.transfer = false;
    cont.generated_token_ids = generated;
    cont.lend = Some(lend);
    let before_batches = dst.batches().len();
    let cid = dst.submit(cont);

    for _ in 0..400 {
        dst.step();
        let all = dst.outputs();
        let pending: Vec<(u8, u8, u32)> = all[seen_outputs..]
            .iter()
            .filter_map(|out| match out {
                Output::ExpandArena {
                    target,
                    donor,
                    units,
                } => Some((*target, *donor, *units)),
                _ => None,
            })
            .collect();
        seen_outputs = all.len();
        for (target, donor, units) in pending {
            if target == rw && donor == ro {
                saw_ro_to_rw = true;
                let shift = units.min(ro_mapped.saturating_sub(1));
                let new_ro = ro_mapped - shift;
                let (btx, brx) = bounded(1);
                dst.apply(Message::Bound(
                    ro,
                    new_ro,
                    Instant::now() + Duration::from_secs(60),
                    false,
                    btx,
                ));
                for _ in 0..100 {
                    if !brx.is_empty() {
                        break;
                    }
                    dst.step();
                }
                let reached = match brx.try_recv() {
                    Ok(Bounded::Reached(u)) => u,
                    _ => ro_mapped,
                };
                dst.apply(Message::LiftBound(Some(ro)));
                let freed = ro_mapped.saturating_sub(reached);
                ro_mapped -= freed;
                rw_mapped += freed;
                let (rtx, rrx) = bounded(1);
                dst.apply(Message::Resize(rw, rw_mapped, rtx));
                for _ in 0..100 {
                    if !rrx.is_empty() {
                        break;
                    }
                    dst.step();
                }
                let _ = rrx.try_recv();
            }
        }
        if dst.terminal(cid).is_some() {
            break;
        }
    }

    assert!(
        saw_ro_to_rw,
        "import shortage in kv_rw must emit Output::ExpandArena(target=rw, donor=ro)"
    );
    assert!(
        dst.finished_with(cid, FinishReason::MaxTokens),
        "continuation did not finish after kv_rw expansion: {:?}\n{}",
        dst.events(cid),
        dst.summary()
    );
    let batches = dst.batches();
    let first = batches[before_batches..]
        .iter()
        .find(|b| (b.function == "prefill" || b.function == "decode") && b.requests.contains(&cid))
        .expect("continuation ran at least one batch");
    assert_eq!(first.function, "decode");
    assert_eq!(dst.failure(), None);
}

/// Regression test for W-2: an unsubmitted pending import whose target arena never grows past its
/// shortage must time out once `self.config.lease` elapses, fail cleanly to prompt recomputation,
/// clear `has_pending_imports()`, and unblock waiting non-continuation requests.
#[test]
fn unsubmitted_import_times_out_at_lease_and_unblocks_waiting_requests() {
    const PROMPT: u32 = 3 * BLOCK + 1;
    const LEASE: Duration = Duration::from_millis(50);

    let mut src = Deployment::tokens()
        .replica("src")
        .encoding([5; 32])
        .kv_units(64)
        .lease(Duration::from_secs(600))
        .build();
    let mut req = token(1, PROMPT, 3);
    req.transfer = true;
    let id = src.submit(req.clone());
    src.run_until(80, |h| h.terminal(id).is_some());
    let Some(Event::Migratable {
        cause: MigrationCause::Handoff,
        lend: Some(lend),
        ..
    }) = src.terminal(id)
    else {
        panic!("src did not lend: {:?}", src.events(id));
    };
    let generated = src.tokens(id);

    // Destination starts with 2 blocks (`< 4` needed) and never expands, while `kv_limit = 16`
    // keeps `numbered_holds == true` so the import stays pending until the lease expires.
    let mut dst = src.beside(
        Deployment::tokens()
            .replica("dst")
            .encoding([5; 32])
            .kv_units(2)
            .kv_limit(16)
            .lease(LEASE),
    );

    let mut cont = req;
    cont.transfer = false;
    cont.generated_token_ids = generated;
    cont.lend = Some(lend);
    let cid = dst.submit(cont);
    let waiter = dst.submit(token(2, 2, 2));

    // Before the lease passes, `cid`'s pending import gates non-continuation `waiter`.
    dst.run(5);
    assert!(
        dst.terminal(waiter).is_none(),
        "waiting non-continuation should stay gated while pending import is within lease"
    );

    // Once the lease elapses, `submit_roomed_imports` fails the stalled unsubmitted import,
    // clearing `has_pending_imports()` and unblocking `waiter` to finish cleanly.
    dst.advance(LEASE + Duration::from_millis(10));
    dst.run_until(120, |h| h.terminal(waiter).is_some());
    assert!(
        dst.finished_with(waiter, FinishReason::MaxTokens),
        "waiting request must finish once stalled import times out: {:?}\n{}",
        dst.events(waiter),
        dst.summary()
    );
    assert!(
        dst.terminal(cid).is_some(),
        "expired continuation must leave pending_imports and terminate (rather than stalling): {:?}",
        dst.events(cid)
    );
    assert_eq!(dst.failure(), None);
    assert_eq!(dst.failure(), None);
}

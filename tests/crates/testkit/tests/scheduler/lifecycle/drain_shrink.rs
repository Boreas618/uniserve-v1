//! Shrinking drain, precopy, single-wave lending handoff, and cross-replica PD import tests.

use std::collections::HashSet;
use std::time::{Duration, Instant};

use engine::batch::ScheduleOutput;
use engine::scheduler::{BoundMode, Bounded, Message, Output, Reservations};
use hlse_core::contexts::ContextDecl;
use proto::request::{Event, FinishReason, Lend, MigrationCause, RequestId};
use storage::Key;
use storage::runtime::{Completion, OwnerId, Request};

use crate::harness::{A, BLOCK, Deployment, Harness, token};

use super::drain::{BUDGET, drained, replied_within, resubmitted};

/// The committed keys whose `Commit` the buffer pool responded to with `Committed`.
fn committed(harness: &Harness) -> HashSet<Key> {
    let responses = harness.responses().into_iter();
    responses
        .filter_map(|response| match response {
            (Request::Commit { key, .. }, Completion::Committed) => Some(key),
            _ => None,
        })
        .collect()
}

/// A deployment where three requests committed ten full blocks each and ended, thirty blocks no
/// request holds, and a fourth request running. Returns the committed keys and the running
/// request.
fn cached_and_running(harness: &mut Harness, max_tokens: usize) -> (HashSet<Key>, RequestId) {
    for id in 1..=3 {
        harness.submit(token(id, 40, 2));
    }
    harness.settle(100);
    let cached = committed(harness);
    assert_eq!(cached.len(), 30);

    let running = harness.submit(token(4, 6, max_tokens));
    harness.run_until(20, |harness| !harness.tokens(running).is_empty());
    (cached, running)
}

/// The `(region, units)` of each `Output::Shrunk` the scheduler reported, in order.
fn shrunk(harness: &Harness) -> Vec<(u8, u32)> {
    harness
        .outputs()
        .iter()
        .filter_map(|output| match output {
            Output::Shrunk(region, units) => Some((*region, *units)),
            _ => None,
        })
        .collect()
}

/// Steps until the drain is responded to; returns how many completions the buffer pool had
/// written by then.
///
/// # Panics
///
/// When the drain is not responded to within 200 steps.
fn responded_after(harness: &mut Harness, replied: &crossbeam_channel::Receiver<()>) -> usize {
    for _ in 0..200 {
        harness.step();
        if replied.try_recv().is_ok() {
            return harness.pool.completions().len();
        }
    }
    panic!("the drain was not responded to: {}", harness.summary());
}

/// A drain to an epoch of another layout gives the device memory back as requests end: the cached
/// blocks no request holds are evicted; every `Resized` of a context arena is reported as
/// `Output::Shrunk` with the units the arena reached; once no request remains the arena gives back
/// everything; and the drain is responded to only after an arena's `Resize` taken after the last
/// `Detach` was answered.
#[test]
fn a_shrinking_drain_gives_the_device_memory_back_as_requests_end() {
    let mut harness = Deployment::tokens().build();
    let kv = harness.region("kv-0");
    let (cached, running) = cached_and_running(&mut harness, 30);

    // At its deadline the running request leaves once its call in flight returned.
    let replied = harness.drain_to(harness.now(), true);
    let responded_at = responded_after(&mut harness, &replied);
    assert!(drained(harness.events(running).last()));

    // The shrink evicted every cached block.
    let evicted: HashSet<Key> = harness
        .responses()
        .into_iter()
        .filter_map(|response| match response {
            (Request::Evict { .. }, Completion::Evicted { keys }) => Some(keys),
            _ => None,
        })
        .flatten()
        .collect();
    assert!(
        cached.is_subset(&evicted),
        "the shrink evicts the cached blocks"
    );

    // Every `Resized` of the arena is reported, with the units it reached, the last nothing.
    let resized: Vec<u64> = harness
        .responses()
        .into_iter()
        .filter_map(|response| match response {
            (Request::SetTarget { arena, .. }, Completion::Resized { bytes })
                if arena == u32::from(kv) =>
            {
                Some(bytes)
            }
            _ => None,
        })
        .collect();
    let reported: Vec<(u8, u32)> = shrunk(&harness)
        .into_iter()
        .filter(|(region, _)| *region == kv)
        .collect();
    assert_eq!(reported.len(), resized.len(), "{reported:?} {resized:?}");
    assert_eq!(
        reported.last(),
        Some(&(kv, 0)),
        "the arena gives back everything"
    );

    // The reply waited for a `Resize` taken after the last `Detach`, and for its response.
    let numbered = harness.pool.requests().to_vec();
    let last_detach = numbered
        .iter()
        .filter(|(_, _, request)| matches!(request, Request::Detach { .. }))
        .map(|(_, number, _)| number.0)
        .max()
        .unwrap();
    let responded: HashSet<u64> = harness.pool.completions()[..responded_at]
        .iter()
        .map(|(_, number, _)| number.0)
        .collect();
    let after = numbered.iter().any(|(_, number, request)| {
        matches!(request, Request::SetTarget { .. })
            && number.0 > last_detach
            && responded.contains(&number.0)
    });
    assert!(
        after,
        "no `Resize` taken after the last `Detach` was answered before the reply"
    );
}

/// A request running when a drain to an epoch of another layout begins steps on to its end, as
/// the shrink gives back only what no live request holds or may still take: no request fails or
/// leaves for the shrink before the deadline, and the drain is responded to once it ended.
#[test]
fn a_request_running_through_a_shrinking_drain_steps_on_to_its_end() {
    let mut harness = Deployment::tokens().build();
    let (_, running) = cached_and_running(&mut harness, 30);
    let replied = harness.drain_to(harness.now() + Duration::from_secs(60), true);
    responded_after(&mut harness, &replied);

    let Some(Event::Finished {
        reason,
        completion_tokens,
        ..
    }) = harness.terminal(running)
    else {
        panic!("{:?}", harness.events(running));
    };
    assert_eq!((reason, completion_tokens), (FinishReason::MaxTokens, 30));
}

/// A request running alone through a shrinking drain keeps room for every page of the blocks
/// it may still take, a block of a model of several layers holding a page per layer: the shrink
/// keeps its held pages and that many pages for each of its remaining blocks, and the request
/// steps on to its end rather than meeting a shortage the shrink made.
#[test]
fn a_shrink_keeps_room_for_every_page_of_the_blocks_a_running_request_may_take() {
    let mut harness = Deployment::tokens().pages(4).kv_units(1024).build();
    let running = harness.submit(token(1, 6, 60));
    harness.run_until(20, |harness| !harness.tokens(running).is_empty());
    let replied = harness.drain_to(harness.now() + Duration::from_secs(60), true);
    responded_after(&mut harness, &replied);

    let Some(Event::Finished {
        reason,
        completion_tokens,
        ..
    }) = harness.terminal(running)
    else {
        panic!("{:?}", harness.events(running));
    };
    assert_eq!((reason, completion_tokens), (FinishReason::MaxTokens, 60));
}

/// A shrinking drain gives memory back while a request still runs, not only once the last one
/// ended: once the cached blocks are evicted, the arena is reported shrunk below what it took
/// before the drain while the running request steps on, and the request, whose blocks grow past
/// what it held when the drain began, still reaches its end.
#[test]
fn a_shrinking_drain_gives_memory_back_while_a_request_runs_and_keeps_what_it_takes() {
    // Blocks of sixteen tokens: the running request fills none when the drain begins and three
    // by its end.
    const WIDE_BLOCK: u32 = 16;
    let mut harness = Deployment::tokens()
        .cache(&[(ContextDecl::append(), WIDE_BLOCK)])
        .build();
    let kv = harness.region("kv-0");
    for id in 1..=3 {
        harness.submit(token(id, 40, 2));
    }
    harness.settle(100);
    let running = harness.submit(token(4, 6, 40));
    harness.run_until(20, |harness| !harness.tokens(running).is_empty());

    let replied = harness.drain_to(harness.now() + Duration::from_secs(60), true);
    harness.run_until(50, |harness| {
        shrunk(harness).iter().any(|(region, _)| *region == kv)
    });
    assert!(
        harness.terminal(running).is_none(),
        "the arena was shrunk while the request ran: {:?}",
        shrunk(&harness)
    );
    responded_after(&mut harness, &replied);
    let Some(Event::Finished {
        reason,
        completion_tokens,
        ..
    }) = harness.terminal(running)
    else {
        panic!("{:?}", harness.events(running));
    };
    assert_eq!((reason, completion_tokens), (FinishReason::MaxTokens, 40));
}

/// P/D: an import has no bound. A continuation whose import the pool answers only long after a
/// copy of its size would be given up (`kv_cache_config.prefetch_timeout_base`, which bounds the
/// copies of cached blocks alone; a transfer's one-time setup, such as the Transfer Server taking
/// its GPUs' contexts, can take that long) waits for the answer, sends nothing meanwhile, and
/// then runs on from the imported positions to its end as an import, not a migration.
#[test]
fn an_import_the_pool_answers_late_lands_as_an_import() {
    const PROMPT: u32 = 13;
    let mut harness = Deployment::tokens().build();
    let mut request = token(1, PROMPT, BUDGET);
    request.transfer = true;
    // Nothing is published under keys, so the continuation finds the lent positions only by
    // importing them.
    request.cache.write = false;
    let id = harness.submit(request.clone());
    harness.run_until(50, |harness| harness.terminal(id).is_some());
    let Some(Event::Migratable {
        lend: Some(lend), ..
    }) = harness.terminal(id)
    else {
        panic!("{:?}", harness.events(id));
    };
    let generated = harness.tokens(id);

    // The pool holds the import's answer back far past a copy's bound.
    harness
        .pool
        .withhold(|request, _| matches!(request, Request::Import { .. }));
    let mut continuation = request;
    continuation.transfer = false;
    continuation.lend = Some(lend);
    continuation.generated_token_ids = generated;
    let before = harness.events(id).len();
    harness.submit(continuation);
    harness.run_until(20, |harness| {
        harness
            .taken()
            .iter()
            .any(|request| matches!(request, Request::Import { .. }))
    });
    harness.advance(Duration::from_secs(5));
    harness.run(20);
    assert!(harness.pool.withheld() > 0, "the import is unanswered");
    assert_eq!(
        harness.events(id).len(),
        before,
        "nothing of it is sent while the import is unanswered: {:?}",
        harness.events(id)
    );

    harness.pool.release();
    harness.run_until(200, |harness| {
        harness.terminal(id).is_some() && harness.events(id).len() > before
    });
    assert!(
        harness.finished_with(id, FinishReason::MaxTokens),
        "{:?}",
        harness.events(id)
    );
    let migrations = harness
        .events(id)
        .iter()
        .filter(|event| matches!(event, Event::Migratable { .. }))
        .count();
    assert_eq!(
        migrations,
        1,
        "only the handoff migrated it: {:?}",
        harness.events(id)
    );
    assert_eq!(harness.failure(), None);
}

/// P/D: a continuation whose group's arena cannot hold the imported pages now, with growth
/// outstanding (a promoted target growing into its predecessor's memory), waits for the room
/// however long it takes without giving the import up, and once the arena grew its import lands
/// and the request runs on from the lent positions, computing none of them here.
#[test]
fn an_import_waiting_for_room_lands_once_the_arena_grew() {
    // Ten blocks: more than the room the arena keeps beside the lender's blocks below.
    const PROMPT: u32 = 10 * BLOCK;
    let mut harness = Deployment::tokens().build();
    let mut request = token(1, PROMPT, BUDGET);
    request.transfer = true;
    // Nothing is published under keys, so the continuation finds the lent positions only by
    // importing them.
    request.cache.write = false;
    let id = harness.submit(request.clone());
    harness.run_until(50, |harness| harness.terminal(id).is_some());
    let Some(Event::Migratable {
        lend: Some(lend), ..
    }) = harness.terminal(id)
    else {
        panic!("{:?}", harness.events(id));
    };
    let generated = harness.tokens(id);

    // The arena keeps little more than the lent blocks, and grows later.
    let kv = harness.region("kv-0");
    let reached = harness.resize("kv-0", 12);
    assert!(
        reached < 2 * 10,
        "the arena keeps less than two records: {reached}"
    );
    harness.apply(Message::Growing(kv, Some(256)));

    let mut continuation = request;
    continuation.transfer = false;
    continuation.lend = Some(lend);
    continuation.generated_token_ids = generated;
    harness.submit(continuation);
    harness.run(20);
    harness.advance(Duration::from_secs(2));
    harness.run(20);
    let migrated = |harness: &mut Harness| {
        harness
            .events(id)
            .iter()
            .filter(|event| matches!(event, Event::Migratable { .. }))
            .count()
            > 1
    };
    assert!(
        !migrated(&mut harness),
        "the import was given up while it waited for room: {:?}",
        harness.events(id)
    );

    assert_eq!(harness.resize("kv-0", 256), 256);
    harness.apply(Message::Growing(kv, None));
    harness.run_until(200, |harness| {
        harness.finished_with(id, FinishReason::MaxTokens) || migrated(harness)
    });
    assert!(
        harness.finished_with(id, FinishReason::MaxTokens),
        "{:?}",
        harness.events(id)
    );
    assert!(
        harness
            .taken()
            .iter()
            .any(|request| matches!(request, Request::Import { .. })),
        "the continuation imported the lent positions"
    );
    assert_eq!(harness.failure(), None);
}

/// A shrinking drain gives back the blocks the pool kept while a request that leaves held them: its
/// give-back evicts the cached blocks the running request committed, which the pool keeps while the
/// request's table holds them, and the request leaves at the deadline with a batch on the device,
/// its release waiting for that batch. The kept blocks are evicted again once the release retired,
/// and the drain is responded to only once the arena gave back everything.
#[test]
fn a_shrinking_drain_gives_back_the_blocks_kept_while_a_leaving_request_held_them() {
    let mut harness = Deployment::tokens().build();
    let kv = harness.region("kv-0");
    let running = harness.submit(token(1, 40, 60));
    harness.run_until(30, |harness| harness.tokens(running).len() >= 2);

    // From here each batch stays on the device through the step after it: the request leaves at
    // the deadline with a batch on the device, whose completion its release waits for.
    harness.fake.hold();
    harness.step_slow();
    let replied = harness.drain_to(harness.now(), true);
    let mut responded = false;
    for _ in 0..200 {
        harness.step_slow();
        if replied.try_recv().is_ok() {
            responded = true;
            break;
        }
    }
    assert!(
        responded,
        "the drain was not responded to: {}",
        harness.summary()
    );
    assert!(drained(harness.events(running).last()));
    assert_eq!(
        shrunk(&harness)
            .into_iter()
            .rfind(|(region, _)| *region == kv),
        Some((kv, 0)),
        "the arena gives back everything before the drain is responded to: {}",
        harness.summary()
    );
}

/// A shrinking drain waits for every page retired behind a batch on the device to free and for
/// the final shrink to reach zero before replying, even when the leaving request wrote no cached
/// blocks (`kept` is empty and no `Evict` is in flight).
#[test]
fn a_shrinking_drain_waits_for_retiring_pages_of_an_uncached_request_before_replying() {
    let mut harness = Deployment::tokens().build();
    let kv = harness.region("kv-0");
    let mut unwritten = token(1, 40, 60);
    unwritten.cache.write = false;
    let running = harness.submit(unwritten);
    harness.run_until(30, |harness| harness.tokens(running).len() >= 2);

    // Freeze the pool's observed `completed` sequence before the next batch lands so the leaving
    // request's `Detach` retires its pages behind an unreached stamp when `Resize(0)` arrives.
    harness.fake.hold_completed();
    harness.step();
    let replied = harness.drain_to(harness.now(), true);
    for _ in 0..8 {
        harness.step();
    }
    assert!(
        replied.try_recv().is_err(),
        "the drain replied while retiring pages still held arena units: shrunk={:?}",
        shrunk(&harness)
    );
    harness.fake.release_completed();

    assert!(
        replied_within(&mut harness, &replied, 200),
        "the drain was not responded to: {}",
        harness.summary()
    );
    assert!(drained(harness.events(running).last()));
    assert_eq!(
        shrunk(&harness)
            .into_iter()
            .rfind(|(region, _)| *region == kv),
        Some((kv, 0)),
        "the arena gives back everything before the drain is responded to: {}",
        harness.summary()
    );
}

/// A shrinking drain whose cached blocks are kept behind an unreached batch stamp does not
/// accept a short `Resized` as the final shrink: once the batch retires and the kept blocks
/// evict, the drain shrinks the arena to zero before replying.
#[test]
fn a_shrinking_drain_waits_for_final_shrink_to_reach_zero_behind_a_held_batch() {
    let mut harness = Deployment::tokens().build();
    let kv = harness.region("kv-0");
    let running = harness.submit(token(1, 40, 60));
    harness.run_until(30, |harness| harness.tokens(running).len() >= 2);

    // Freeze the pool's observed `completed` sequence before the next batch lands so `Detach`,
    // `Evict` and any premature `Resize(0)` hit the pool while the stamp is still unreached.
    harness.fake.hold_completed();
    harness.step();
    let replied = harness.drain_to(harness.now(), true);
    for _ in 0..20 {
        harness.step();
    }
    assert!(
        replied.try_recv().is_err(),
        "the drain replied while kept/retiring blocks still held arena units: shrunk={:?}",
        shrunk(&harness)
    );
    harness.fake.release_completed();

    assert!(
        replied_within(&mut harness, &replied, 200),
        "the drain was not responded to: {}",
        harness.summary()
    );
    assert!(drained(harness.events(running).last()));
    assert_eq!(
        shrunk(&harness)
            .into_iter()
            .rfind(|(region, _)| *region == kv),
        Some((kv, 0)),
        "the arena gives back everything before the drain is responded to: {}",
        harness.summary()
    );
}

/// A drain to a replica that holds its pages in regions of its own lends request 1, still running
/// at the drain's `deadline`, for the deployment's lease: the request ends as migratable for the
/// drain, naming the lend its continuation imports. Returns the lend and the receiver of the
/// drain's reply.
fn lent(harness: &mut Harness, deadline: Instant) -> (Lend, crossbeam_channel::Receiver<()>) {
    let id = harness.submit(token(1, 2 * BLOCK, BUDGET));
    harness.run_until(20, |harness| harness.tokens(id).len() >= 2);

    let replied = harness.drain_lending(deadline);
    harness.run_until(50, |harness| harness.terminal(id).is_some());
    let Some(Event::Migratable {
        cause: MigrationCause::Drain,
        lend: Some(lend),
        ..
    }) = harness.terminal(id)
    else {
        panic!("{:?}", harness.events(id));
    };
    (lend, replied)
}

/// A drain's reply is the epoch's `Drained`, after which the epoch's processes may exit and its
/// session close, which ends every lend it holds. The reply therefore waits, past the lent
/// request's end, until the replica that continues it returned the lend once its import ended,
/// and then comes at once.
#[test]
fn a_drain_s_reply_waits_until_the_importer_returns_its_lend() {
    // A lease longer than the case: only the importer's return ends the lend.
    let mut harness = Deployment::tokens().lease(Duration::from_secs(600)).build();
    let deadline = harness.now();
    let (lend, replied) = lent(&mut harness, deadline);
    assert!(
        !replied_within(&mut harness, &replied, 20),
        "the drain was responded to while its lend stood"
    );

    // The borrower needs room to import the lend. It cannot return it
    // before receiving the answer to this reclaim.
    let (reply, held) = crossbeam_channel::bounded(1);
    let region = harness.region("kv-0");
    harness.apply(Message::Bound(
        region,
        0,
        None,
        BoundMode::Reclaim {
            tail: std::sync::Arc::from([]),
            yields: false,
            await_lends: false,
            reservations: Reservations::default(),
        },
        reply,
    ));
    harness.run_until(20, |_| !held.is_empty());
    assert!(matches!(held.try_recv(), Ok(Bounded::Held { units, .. }) if units > 0));
    assert!(replied.is_empty());

    assert!(harness.pool.give_back(lend.session, OwnerId(lend.owner)));
    assert!(replied_within(&mut harness, &replied, 20));
}

/// A lend no replica returns ends with its lease (`kv_cache_config.lease`): the drain's reply
/// comes then, never later than that one lease past the lend.
#[test]
fn a_drain_s_reply_comes_once_the_lease_of_its_unreturned_lend_passed() {
    let lease = Duration::from_millis(300);
    let mut harness = Deployment::tokens().lease(lease).build();
    let drained_at = Instant::now();
    let deadline = harness.now();
    let (_, replied) = lent(&mut harness, deadline);

    while replied.try_recv().is_err() {
        assert!(
            drained_at.elapsed() < lease + Duration::from_secs(5),
            "the lease passed and the drain was not responded to: {}",
            harness.summary()
        );
        harness.step();
        std::thread::sleep(Duration::from_millis(2));
    }
    // The lend took effect after the drain began, and its lease is the deployment's.
    assert!(
        drained_at.elapsed() >= lease,
        "responded to before the lease passed"
    );
}

/// A lending drain lends every request that runs at its deadline, one that has committed no
/// position yet included: its lend holds none. The target that continues such a request imports
/// nothing, so it gives the lend back and computes the request from its prompt. The drain, which
/// waits for an answer to every lend it made and has no lease that ends one, is responded to
/// once the target took both continuations, and both requests finish with their whole budget.
#[test]
fn a_lend_that_holds_no_position_is_returned_and_its_request_finishes_on_the_target() {
    // Steps of one row: the second request runs without a step while the first prefills.
    let lender = || Deployment::tokens().batch(1, 64).no_lease();
    let mut first = lender().build();
    let requests = [token(1, 2 * BLOCK, BUDGET), token(2, 2 * BLOCK, BUDGET)];
    let ids = requests.clone().map(|request| first.submit(request));
    first.step();

    let replied = first.drain_lending(first.now());
    first.run_until(60, |harness| {
        ids.iter().all(|id| harness.terminal(*id).is_some())
    });
    let lends = ids.map(|id| match first.terminal(id) {
        Some(Event::Migratable {
            cause: MigrationCause::Drain,
            lend: Some(lend),
            ..
        }) => lend,
        _ => panic!("request {} was not lent: {:?}", id.0, first.events(id)),
    });
    assert!(
        lends.iter().any(|lend| lend.tokens == 0),
        "the case lends a request that committed no position: {lends:?}"
    );
    let generated = ids.map(|id| first.tokens(id));
    assert!(
        !replied_within(&mut first, &replied, 20),
        "the drain was responded to while its lends stood"
    );

    // The target continues both requests, as the daemon resubmits them with their lends.
    let mut target = first.beside(lender());
    for ((request, lend), generated) in requests.into_iter().zip(lends).zip(&generated) {
        let mut continuation = request;
        continuation.cache.resume = Some(proto::request::CacheResume {
            epoch: 1,
            request_id: continuation.request_id.0,
            num_computed_tokens: lend.tokens,
        });
        continuation.lend = Some(lend);
        continuation.generated_token_ids = generated.clone();
        target.submit(continuation);
    }
    target.run_until(400, |harness| {
        ids.iter()
            .all(|id| matches!(harness.terminal(*id), Some(Event::Finished { .. })))
    });
    for (id, generated) in ids.into_iter().zip(&generated) {
        let Some(Event::Finished {
            reason,
            completion_tokens,
            ..
        }) = target.terminal(id)
        else {
            panic!("request {} did not finish: {:?}", id.0, target.events(id));
        };
        assert_eq!(
            (reason, completion_tokens),
            (FinishReason::MaxTokens, BUDGET)
        );
        assert_eq!(
            generated.len() + target.tokens(id).len(),
            BUDGET,
            "request {} was sent its whole budget once over both epochs",
            id.0
        );
    }

    // Every lend was answered: the predecessor's drain ends.
    let mut first = target.switch_to_parked();
    assert!(
        replied_within(&mut first, &replied, 40),
        "the drain was not responded to after the target took its lends: {}",
        first.summary()
    );
}

/// A request cancelled while its lend is on the way to the pool is told of its end at once, and
/// of no lend: no continuation will name the lend the pool then answers. The lender ends that
/// lend itself, with the request's owner, so the drain, which has no lease to end a lend by, is
/// responded to, and the pool holds nothing of the request.
#[test]
fn a_request_cancelled_while_its_lend_is_on_the_way_leaves_no_lend_standing() {
    let mut harness = Deployment::tokens().no_lease().build();
    let id = harness.submit(token(1, 2 * BLOCK, BUDGET));
    harness.run_until(20, |harness| harness.tokens(id).len() >= 2);

    harness
        .pool
        .withhold(|request, _| matches!(request, Request::Lend { .. }));
    let replied = harness.drain_lending(harness.now());
    harness.run_until(40, |harness| harness.pool.withheld() > 0);
    harness.apply(Message::Cancel(id, FinishReason::Cancelled));
    assert!(
        matches!(
            harness.terminal(id),
            Some(Event::Finished {
                reason: FinishReason::Cancelled,
                ..
            })
        ),
        "{:?}",
        harness.events(id)
    );
    harness.pool.release();

    assert!(
        replied_within(&mut harness, &replied, 60),
        "the drain was not responded to after its cancelled request's lend: {}",
        harness.summary()
    );
    harness.settle(40);
}

/// A target whose Storage Server states no handoff transport cannot copy the pages of a lend
/// that lies in other regions than its own: the continuation computes its prompt on the target.
/// The lend is given back all the same, so the predecessor's drain, which has no lease to end a
/// lend by, is responded to, and the request finishes with its whole budget.
#[test]
fn a_lend_whose_pages_no_transport_can_copy_is_returned_and_its_request_recomputes() {
    const PROMPT: u32 = 2 * BLOCK + 3;
    let mut first = Deployment::tokens().replica("first").no_lease().build();
    let request = token(1, PROMPT, BUDGET);
    let id = first.submit(request.clone());
    first.run_until(40, |harness| harness.tokens(id).len() >= 2);

    let replied = first.drain_lending(first.now());
    first.run_until(50, |harness| harness.terminal(id).is_some());
    let Some(Event::Migratable {
        cause: MigrationCause::Drain,
        lend: Some(lend),
        ..
    }) = first.terminal(id)
    else {
        panic!("expected drain lend: {:?}", first.events(id));
    };
    let generated = first.tokens(id);

    let mut target = first.beside(
        Deployment::tokens()
            .replica("target")
            .no_lease()
            .no_transports(),
    );
    let mut continuation = request;
    continuation.cache.resume = Some(proto::request::CacheResume {
        epoch: 1,
        request_id: id.0,
        num_computed_tokens: lend.tokens,
    });
    continuation.lend = Some(lend);
    let _batches = resubmitted(&mut target, continuation, generated.clone());
    assert!(target.finished_with(id, FinishReason::MaxTokens));
    assert_eq!(generated.len() + target.tokens(id).len(), BUDGET);

    let mut first = target.switch_to_parked();
    assert!(
        replied_within(&mut first, &replied, 40),
        "the drain was not responded to after the target gave its lend up: {}",
        first.summary()
    );
}

/// A continuation whose import the pool refuses computes its prompt on the target. The lend
/// still stands at the pool then, and the continuation is the one that answers it: it gives the
/// lend back, so the predecessor's drain, which has no lease to end a lend by, is responded to,
/// and the request finishes with its whole budget.
#[test]
fn a_lend_whose_import_the_pool_refuses_is_returned_and_its_request_recomputes() {
    const PROMPT: u32 = 2 * BLOCK + 3;
    let mut first = Deployment::tokens().replica("first").no_lease().build();
    let request = token(1, PROMPT, BUDGET);
    let id = first.submit(request.clone());
    first.run_until(40, |harness| harness.tokens(id).len() >= 2);

    let replied = first.drain_lending(first.now());
    first.run_until(50, |harness| harness.terminal(id).is_some());
    let Some(Event::Migratable {
        cause: MigrationCause::Drain,
        lend: Some(lend),
        ..
    }) = first.terminal(id)
    else {
        panic!("expected drain lend: {:?}", first.events(id));
    };
    let generated = first.tokens(id);

    // A target of other regions takes none of the lent blocks in place: its import copies them.
    // The pool refuses every import that names a position, and takes one that names none.
    let mut target = first.beside(Deployment::tokens().replica("target").no_lease());
    target.pool.refuse(|request| {
        matches!(request, Request::Import { tables, .. } if !tables.is_empty())
            .then_some(storage::runtime::Cause::Position)
    });
    let mut continuation = request;
    continuation.cache.resume = Some(proto::request::CacheResume {
        epoch: 1,
        request_id: id.0,
        num_computed_tokens: lend.tokens,
    });
    continuation.lend = Some(lend);
    let _batches = resubmitted(&mut target, continuation, generated.clone());
    assert!(
        target
            .responses()
            .iter()
            .any(|(request, completion)| matches!(
                (request, completion),
                (Request::Import { tables, .. }, Completion::Refused { .. }) if !tables.is_empty()
            )),
        "the case has the pool refuse the continuation's import"
    );
    assert!(target.finished_with(id, FinishReason::MaxTokens));
    assert_eq!(generated.len() + target.tokens(id).len(), BUDGET);

    let mut first = target.switch_to_parked();
    assert!(
        replied_within(&mut first, &replied, 40),
        "the drain was not responded to after the pool refused the import of its lend: {}",
        first.summary()
    );
}

/// A continuation cancelled while it takes its lend's committed blocks in place never reaches
/// its import. The lend still stands then, and the continuation is the one that answers it: it
/// gives the lend back before it is forgotten, so the predecessor's drain, which has no lease to
/// end a lend by, is responded to.
#[test]
fn a_continuation_cancelled_while_it_takes_its_lend_s_blocks_returns_the_lend() {
    const PROMPT: u32 = 2 * BLOCK + 3;
    let mut first = Deployment::tokens().no_lease().build();
    let request = token(1, PROMPT, BUDGET);
    let id = first.submit(request.clone());
    first.run_until(40, |harness| harness.tokens(id).len() >= 2);

    let replied = first.drain_lending(first.now());
    first.run_until(50, |harness| harness.terminal(id).is_some());
    let Some(Event::Migratable {
        cause: MigrationCause::Drain,
        lend: Some(lend),
        ..
    }) = first.terminal(id)
    else {
        panic!("expected drain lend: {:?}", first.events(id));
    };
    let generated = first.tokens(id);

    let mut target = first.beside(Deployment::tokens().no_lease());
    target
        .pool
        .withhold(|request, _| matches!(request, Request::Take { .. }));
    let mut continuation = request;
    continuation.cache.resume = Some(proto::request::CacheResume {
        epoch: 1,
        request_id: id.0,
        num_computed_tokens: lend.tokens,
    });
    continuation.lend = Some(lend);
    continuation.generated_token_ids = generated;
    target.submit(continuation);
    target.run_until(40, |harness| harness.pool.withheld() > 0);
    target.apply(Message::Cancel(id, FinishReason::Cancelled));
    target.pool.release();
    assert!(target.finished_with(id, FinishReason::Cancelled));
    // The pool's answers to the takes and to what follows them reach the scheduler.
    target.run(20);

    let mut first = target.switch_to_parked();
    assert!(
        replied_within(&mut first, &replied, 40),
        "the drain was not responded to after its lend's continuation was cancelled: {}",
        first.summary()
    );
}

/// The running requests of a lending drain (to an epoch of another layout, which gives the
/// arenas' memory back) whose deadline is far away step on to their own ends on this engine,
/// each on the owner it held before the drain: none is preempted, ended early or lent.
#[test]
fn a_lending_drain_s_running_requests_run_to_their_ends_before_its_deadline() {
    let mut harness = Deployment::tokens().pages(4).kv_units(1024).build();
    let ids = [
        harness.submit(token(1, 2 * BLOCK, 40)),
        harness.submit(token(2, 2 * BLOCK, 40)),
    ];
    harness.run_until(20, |harness| {
        ids.iter().all(|id| harness.tokens(*id).len() >= 2)
    });
    let owners: Vec<Option<OwnerId>> = ids.iter().map(|id| harness.owner(*id, A)).collect();

    let replied = harness.drain_lending(harness.now() + Duration::from_secs(60));
    harness.run_until(400, |harness| {
        ids.iter().all(|id| harness.terminal(*id).is_some())
    });

    for (id, owner) in ids.into_iter().zip(owners) {
        let Some(Event::Finished {
            reason,
            completion_tokens,
            ..
        }) = harness.terminal(id)
        else {
            panic!("request {} did not finish: {:?}", id.0, harness.events(id));
        };
        assert_eq!((reason, completion_tokens), (FinishReason::MaxTokens, 40));
        assert_eq!(
            harness.owner(id, A),
            owner,
            "request {} was preempted",
            id.0
        );
    }
    assert!(replied_within(&mut harness, &replied, 20));
}

/// `Message::Precopy` runs its `Owners` listing rounds on the scheduler's loop and replies once
/// the listing converges, so an epoch update's target can pre-copy after shadow verification and
/// immediately before reporting `Parked`.
#[test]
fn precopy_message_lists_owners_and_replies_on_convergence() {
    let mut harness = Deployment::tokens().build();
    let (reply, replied) = crossbeam_channel::bounded(1);
    harness.apply(Message::Precopy(reply));
    assert!(
        replied_within(&mut harness, &replied, 20),
        "Message::Precopy did not converge and reply: {}",
        harness.summary()
    );
    assert!(
        harness
            .taken()
            .iter()
            .any(|request| matches!(request, Request::Owners)),
        "Message::Precopy submitted no Request::Owners"
    );
}

/// A shrinking lending drain must not call `Request::Evict` (avoiding spurious `Kept` replies on
/// lent blocks) while lent owners stand, yet once running steps and lend creation finish it
/// shrinks unheld tail memory down to the exact lent reach (via `BufferPool::evict_past` + one
/// tail `Resize`) so a cross-layout successor can grow its arena and import the lends. Once the
/// importer returns the lend, the drain flushes, shrinks to zero, and replies.
#[test]
fn a_shrinking_lending_drain_gives_back_unheld_tail_without_evicting_while_lends_stand() {
    let mut harness = Deployment::tokens().lease(Duration::from_secs(600)).build();

    // Populate the prefix cache with a completed request before the crossing request starts.
    let cached = harness.submit(token(1, 2 * BLOCK, 2));
    harness.run_until(40, |harness| harness.terminal(cached).is_some());

    let crossing = harness.submit(token(2, 2 * BLOCK, BUDGET));
    harness.run_until(20, |harness| harness.tokens(crossing).len() >= 2);

    let before_drain = harness.taken().len();
    let replied = harness.drain_lending(harness.now());
    harness.run_until(50, |harness| harness.terminal(crossing).is_some());
    let Some(Event::Migratable {
        cause: MigrationCause::Drain,
        lend: Some(lend),
        ..
    }) = harness.terminal(crossing)
    else {
        panic!("{:?}", harness.events(crossing));
    };

    assert!(
        !replied_within(&mut harness, &replied, 20),
        "the drain replied while its lend stood"
    );
    let while_lent = &harness.taken()[before_drain..];
    assert!(
        !while_lent
            .iter()
            .any(|req| matches!(req, Request::Evict { .. })),
        "a shrinking lending drain must not submit Request::Evict while lends stand: {while_lent:?}"
    );
    // Declarative `SetTarget` shrinks unheld tail to lent reach immediately without waiting on
    // any ad-hoc grace timer.
    for _ in 0..50 {
        if harness.taken()[before_drain..]
            .iter()
            .any(|req| matches!(req, Request::SetTarget { bytes, .. } if *bytes > 0))
        {
            break;
        }
        assert!(
            replied.try_recv().is_err(),
            "the drain replied while its lend stood"
        );
        harness.advance(Duration::from_millis(50));
        harness.step();
    }
    assert!(
        harness.taken()[before_drain..]
            .iter()
            .any(|req| matches!(req, Request::SetTarget { bytes, .. } if *bytes > 0)),
        "a shrinking lending drain must shrink unheld tail to lent reach so the successor can \
         grow and import: {:?}",
        &harness.taken()[before_drain..]
    );
    assert!(
        !harness.taken()[before_drain..]
            .iter()
            .any(|req| matches!(req, Request::Evict { .. })),
        "a shrinking lending drain must not submit Request::Evict while lends stand: {:?}",
        &harness.taken()[before_drain..]
    );

    assert!(harness.pool.give_back(lend.session, OwnerId(lend.owner)));
    assert!(replied_within(&mut harness, &replied, 20));
    assert!(
        harness.taken()[before_drain..]
            .iter()
            .any(|req| matches!(req, Request::SetTarget { bytes: 0, .. })),
        "returning the lend did not trigger the final shrink to zero"
    );
}

/// When two running requests stand lent concurrently in Wave 2 (`W = 2`) of a shrinking rolling-
/// wave drain and the higher-offset lend returns first, dropping its published shared blocks from
/// `refs == 2` to `refs == 1` must re-trigger `evict_past(0)` and shrink the arena down to the
/// remaining lend's reach before the second lend returns.
#[test]
fn returning_a_tail_lend_re_evicts_published_blocks_and_shrinks_while_another_lend_stands() {
    let mut harness = Deployment::tokens().lease(Duration::from_secs(600)).build();

    // Three requests staged in order so any two remaining in Wave 2 (`W = 2`) after Wave 1
    // (`W = 1`) returns have strictly ordered arena offsets (`lo` < `hi`).
    let r1 = harness.submit(token(1, 2 * BLOCK, 100));
    harness.run_until(30, |harness| harness.tokens(r1).len() >= 2);
    let r2 = harness.submit(token(2, 4 * BLOCK, 100));
    harness.run_until(40, |harness| harness.tokens(r2).len() >= 2);
    let r3 = harness.submit(token(3, 6 * BLOCK, 100));
    harness.run_until(50, |harness| harness.tokens(r3).len() >= 2);
    let ids = [r1, r2, r3];

    let replied = harness.drain_lending(harness.now());

    // Wave 1 (seed, W = 1): wait for the first request to lend, then return it to unlock Wave 2.
    harness.run_until(60, |harness| {
        ids.iter().any(|id| harness.terminal(*id).is_some())
    });
    let lend_of = |harness: &Harness, id| match harness.terminal(id) {
        Some(Event::Migratable {
            cause: MigrationCause::Drain,
            lend: Some(lend),
            ..
        }) => Some(lend),
        _ => None,
    };
    let (w1_id, w1_lend) = ids
        .iter()
        .find_map(|&id| lend_of(&harness, id).map(|lend| (id, lend)))
        .expect("Wave 1 must emit one drain lend");
    assert!(
        harness
            .pool
            .give_back(w1_lend.session, OwnerId(w1_lend.owner))
    );

    // Wave 2 (W = 2): both remaining requests lend concurrently (`lo` has lower arena offsets than
    // `hi`).
    let wave2: Vec<RequestId> = ids.into_iter().filter(|&id| id != w1_id).collect();
    assert_eq!(wave2.len(), 2);
    harness.run_until(80, |harness| {
        wave2.iter().all(|id| harness.terminal(*id).is_some())
    });
    let lend_lo = lend_of(&harness, wave2[0])
        .unwrap_or_else(|| panic!("expected Wave 2 drain lend for {:?}", wave2[0]));
    let lend_hi = lend_of(&harness, wave2[1])
        .unwrap_or_else(|| panic!("expected Wave 2 drain lend for {:?}", wave2[1]));

    // Let the initial tail-shrink settle while both Wave 2 lends stand.
    let kv = harness.region("kv-0");
    let min_kv_shrink = |harness: &Harness| {
        shrunk(harness)
            .into_iter()
            .filter(|(region, _)| *region == kv)
            .map(|(_, units)| units)
            .min()
            .unwrap_or(u32::MAX)
    };
    for _ in 0..50 {
        if min_kv_shrink(&harness) != u32::MAX {
            break;
        }
        assert!(replied.try_recv().is_err());
        harness.advance(Duration::from_millis(50));
        harness.step();
    }
    assert_ne!(
        min_kv_shrink(&harness),
        u32::MAX,
        "initial tail shrink while both Wave 2 lends stand did not arrive after grace"
    );
    let before_return = min_kv_shrink(&harness);

    // Returning the higher-offset (tail) lend refreshes `lent_progress_at`; once grace elapses
    // again on the driven clock while `lend_lo` stands, it must evict its newly-unheld published
    // blocks and shrink the arena strictly below `before_return`.
    assert!(
        harness
            .pool
            .give_back(lend_hi.session, OwnerId(lend_hi.owner))
    );
    for _ in 0..50 {
        if min_kv_shrink(&harness) < before_return {
            break;
        }
        assert!(replied.try_recv().is_err());
        harness.advance(Duration::from_millis(50));
        harness.step();
    }
    assert!(
        min_kv_shrink(&harness) < before_return,
        "returning the tail lend must shrink arena strictly below {before_return}, got {}",
        min_kv_shrink(&harness)
    );

    assert!(
        harness
            .pool
            .give_back(lend_lo.session, OwnerId(lend_lo.owner))
    );
    assert!(replied_within(&mut harness, &replied, 20));
}

/// A shrinking lending drain with multiple running requests hands all of them off in one atomic
/// full-concurrency wave (`wave_limit = Some(usize::MAX)`), holds its reply until every standing
/// lend returns via `give_back`, never expands an arena during the drain (`NoExpandDuringDrain`),
/// and shrinks every arena to zero before replying.
#[test]
fn a_single_wave_lending_drain_hands_off_all_requests_and_shrinks_on_return() {
    let mut harness = Deployment::tokens()
        .slots(4)
        .pages(8)
        .kv_units(1024)
        .lease(Duration::from_secs(600))
        .build();
    let ids = [
        harness.submit(token(1, 2 * BLOCK, 100)),
        harness.submit(token(2, 2 * BLOCK, 100)),
        harness.submit(token(3, 2 * BLOCK, 100)),
        harness.submit(token(4, 2 * BLOCK, 100)),
    ];
    harness.run_until(40, |harness| {
        ids.iter().all(|id| harness.tokens(*id).len() >= 2)
    });

    let before_responses = harness.responses().len();
    let replied = harness.drain_lending(harness.now());

    // All 4 running requests lend together in a single full-concurrency wave.
    harness.run_until(60, |harness| {
        ids.iter()
            .filter(|id| harness.terminal(**id).is_some())
            .count()
            == ids.len()
    });
    let lent: Vec<(RequestId, Lend)> = ids
        .iter()
        .filter_map(|&id| match harness.terminal(id) {
            Some(Event::Migratable {
                cause: MigrationCause::Drain,
                lend: Some(lend),
                ..
            }) => Some((id, lend)),
            _ => None,
        })
        .collect();
    assert_eq!(
        lent.len(),
        ids.len(),
        "single-wave lending drain must lend all {} running requests; got {}",
        ids.len(),
        lent.len()
    );

    // While all lends stand, the drain does not reply.
    harness.run(20);
    assert!(
        replied.try_recv().is_err(),
        "drain replied while all lends stood"
    );

    // Returning 3 of 4 lends still keeps the drain open until the last lend returns.
    for (_, lend) in &lent[..3] {
        assert!(harness.pool.give_back(lend.session, OwnerId(lend.owner)));
    }
    harness.run(20);
    assert!(
        replied.try_recv().is_err(),
        "drain replied while the final lend still stood"
    );

    // Returning the final lend lets the drain shrink arenas to zero and reply.
    let (_, last_lend) = &lent[3];
    assert!(
        harness
            .pool
            .give_back(last_lend.session, OwnerId(last_lend.owner))
    );
    assert!(
        replied_within(&mut harness, &replied, 40),
        "drain did not reply after all lends returned: {}",
        harness.summary()
    );

    // Every arena resize outcome during drain is strictly non-increasing (`NoExpandDuringDrain`),
    // ending at 0 bytes after the final lend returns. (Observe `Completion::Resized` rather than
    // raw `Request::Resize` asks because `give_back` issues an initial `Resize(0)` probe to evict
    // unheld cache while standing lends keep the arena above zero.)
    let drain_resizes: Vec<(u32, u64)> = harness.responses()[before_responses..]
        .iter()
        .filter_map(|(req, comp)| match (req, comp) {
            (Request::SetTarget { arena, .. }, Completion::Resized { bytes }) => {
                Some((*arena, *bytes))
            }
            _ => None,
        })
        .collect();
    let mut last_bytes: std::collections::BTreeMap<u32, u64> = std::collections::BTreeMap::new();
    for &(arena, bytes) in &drain_resizes {
        if let Some(prev) = last_bytes.insert(arena, bytes) {
            assert!(
                bytes <= prev,
                "drain must not grow arena {arena} (NoExpandDuringDrain): {prev} -> {bytes}"
            );
        }
    }
    assert!(
        drain_resizes.iter().any(|&(_, bytes)| bytes == 0),
        "drain did not shrink arenas to zero after final lend return: {drain_resizes:?}"
    );
}

/// Regression test for Defect L: cross-replica P/D disaggregation on one host (distinct sessions
/// and distinct device arenas, identical `(tensors, encoding)` representation, including dual-arena
/// `WriteProtection::Always`) transfers a prompt with multiple committed full blocks (`>= 1` full
/// blocks + partial tail). `Take` takes nothing (separate device memories), `Request::Import`
/// copies every block as `Held::Private`, and the decode scheduler's `Request::Commit` for every
/// imported full block succeeds without `Cause::Position`, completing the request cleanly.
///
/// Conversely, when the target replica states a different class representation (`encoding`),
/// `Scheduler::lend_root` differs even when page seeds match (as in `E4M3 <-> BF16` or
/// single-head KV `TP4 <-> TP8`), so the target submits zero `Request::Commit`s while `BufferPool`
/// deduplicates committed source blocks in `imported_sources`.
#[test]
fn cross_replica_pd_import_commits_multiple_full_blocks_and_cross_representation_skips_commit() {
    const PROMPT: u32 = 3 * BLOCK + 3;

    // Part A: Same-representation P/D across separate device arenas (with dual-arena decode).
    let mut prefill = Deployment::tokens()
        .replica("prefill")
        .encoding([5; 32])
        .lease(Duration::from_secs(600))
        .build();
    let mut req = token(1, PROMPT, BUDGET);
    req.transfer = true;
    let id = prefill.submit(req.clone());
    prefill.run_until(80, |h| h.terminal(id).is_some());

    let Some(Event::Migratable {
        cause: MigrationCause::Handoff,
        lend: Some(lend),
        ..
    }) = prefill.terminal(id)
    else {
        panic!("prefill did not lend: {:?}", prefill.events(id));
    };
    assert_eq!(lend.tokens, PROMPT);
    let generated = prefill.tokens(id);
    assert_eq!(generated.len(), 1);

    let mut decode = prefill.beside(
        Deployment::tokens()
            .replica("decode")
            .encoding([5; 32])
            .dual_arena(64)
            .lease(Duration::from_secs(600)),
    );
    let assert_continued_on_replica =
        |harness: &Harness, req_id: RequestId, prefilled: usize, batches: &[ScheduleOutput]| {
            let Some(Event::Finished {
                reason,
                prompt_tokens,
                completion_tokens,
                ..
            }) = harness.terminal(req_id)
            else {
                panic!(
                    "replica did not finish {req_id:?}: {:?}",
                    harness.events(req_id)
                );
            };
            assert_eq!(reason, FinishReason::MaxTokens);
            assert_eq!(prompt_tokens, PROMPT as usize);
            assert_eq!(completion_tokens, BUDGET);
            assert_eq!(harness.tokens(req_id).len(), BUDGET - prefilled);
            let first = batches
                .iter()
                .find(|batch| {
                    (batch.function == "prefill" || batch.function == "decode")
                        && batch.requests.contains(&req_id)
                })
                .expect("decode replica ran at least one batch for continuation");
            assert_eq!(first.function, "decode");
            assert_eq!(first.columns.rows.cache_positions, &[PROMPT as i32]);
        };

    let mut continuation = req.clone();
    continuation.transfer = false;
    continuation.lend = Some(lend);
    let prefilled_a = generated.len();
    let before_decode = decode.taken().len();
    let batches = resubmitted(&mut decode, continuation, generated);
    let decode_reqs = &decode.taken()[before_decode..];
    assert!(
        decode_reqs
            .iter()
            .any(|r| matches!(r, Request::Import { .. })),
        "decode replica must import from prefill replica across separate arenas"
    );
    assert!(
        decode_reqs
            .iter()
            .any(|r| matches!(r, Request::Commit { at: 0, .. })),
        "same-representation decode replica must commit imported full blocks into its cache"
    );
    assert_continued_on_replica(&decode, id, prefilled_a, &batches);

    // Part B: Cross-representation continuation with identical page seeds (`encoding` differs):
    // `lend_root` differs so target publishes nothing (`0` `Request::Commit`s) and finishes
    // cleanly without `Cause::Position` while `BufferPool` uses `imported_sources` dedup.
    let mut src = Deployment::tokens()
        .replica("src")
        .encoding([1; 32])
        .lease(Duration::from_secs(600))
        .build();
    let mut req2 = token(2, PROMPT, BUDGET);
    req2.transfer = true;
    let id2 = src.submit(req2.clone());
    src.run_until(80, |h| h.terminal(id2).is_some());

    let Some(Event::Migratable {
        cause: MigrationCause::Handoff,
        lend: Some(lend2),
        ..
    }) = src.terminal(id2)
    else {
        panic!("source did not lend: {:?}", src.events(id2));
    };
    let gen2 = src.tokens(id2);

    let mut dst = src.beside(
        Deployment::tokens()
            .replica("dst")
            .encoding([2; 32])
            .lease(Duration::from_secs(600)),
    );
    let mut cont2 = req2;
    cont2.transfer = false;
    cont2.lend = Some(lend2);
    let prefilled_b = gen2.len();
    let before_dst = dst.taken().len();
    let batches2 = resubmitted(&mut dst, cont2, gen2);
    let dst_reqs = &dst.taken()[before_dst..];
    assert!(
        dst_reqs.iter().any(|r| matches!(r, Request::Import { .. })),
        "cross-representation target must import from source"
    );
    assert!(
        !dst_reqs.iter().any(|r| matches!(r, Request::Commit { .. })),
        "cross-representation target must not commit imported blocks into its prefix cache"
    );
    assert_continued_on_replica(&dst, id2, prefilled_b, &batches2);
}

/// When `Resume` cancels a shrinking lending drain with `kv_cache_config.lease == None` (the
/// production default where lends live until explicitly returned), the scheduler ends every
/// standing lend of the drain itself: the lend is released in the real `BufferPool` with the lent
/// owner's pages and slot row, fresh requests continue cleanly, and a subsequent shrinking drain
/// can reclaim all arena pages back to zero with zero leaked lends.
#[test]
fn resume_cancelling_drain_with_no_lease_returns_standing_lend_in_real_buffer_pool() {
    let mut harness = Deployment::tokens().kv_units(8).no_lease().build();

    let crossing = harness.submit(token(1, 2 * BLOCK, BUDGET));
    harness.run_until(20, |harness| harness.tokens(crossing).len() >= 2);

    let replied = harness.drain_lending(harness.now());
    harness.run_until(50, |harness| harness.terminal(crossing).is_some());
    let Some(Event::Migratable {
        cause: MigrationCause::Drain,
        lend: Some(lend),
        ..
    }) = harness.terminal(crossing)
    else {
        panic!("expected drain lend: {:?}", harness.events(crossing));
    };

    // With `lease == None`, advancing the clock does not expire the standing lend and the drain
    // stays open until the lend is returned or cancelled by `Resume`.
    for _ in 0..20 {
        harness.advance(Duration::from_secs(60));
        harness.step();
    }
    assert!(
        replied.try_recv().is_err(),
        "drain must not reply while an unbounded-lease lend stands"
    );

    harness.apply(Message::Resume);
    harness.settle(40);

    assert!(
        !harness.pool.give_back(lend.session, OwnerId(lend.owner)),
        "standing drain lend must already be released in the real BufferPool"
    );

    // Serving resumes normally and a subsequent shrinking drain reclaims the arena to 0 bytes.
    let fresh = harness.submit(token(2, 2 * BLOCK, 4));
    harness.run_until(80, |harness| harness.terminal(fresh).is_some());
    assert!(harness.finished_with(fresh, FinishReason::MaxTokens));

    let before_shrink = harness.taken().len();
    let shrunk_replied = harness.drain_to(harness.now(), true);
    assert!(
        replied_within(&mut harness, &shrunk_replied, 40),
        "subsequent shrinking drain must complete with zero leaked lends: {}",
        harness.summary()
    );
    assert!(
        harness.taken()[before_shrink..]
            .iter()
            .any(|req| matches!(req, Request::SetTarget { bytes: 0, .. })),
        "subsequent shrinking drain did not shrink KV arena to zero"
    );
}

/// A rollback under full load: the drain lent a request on every slot of the group, and the
/// update is rolled back before its target took any of them, so every slot row is a lent
/// owner's when `Resume` cancels the drain. The lender ends each standing lend without a slot
/// row of its own, the continuations the daemon routes back find their rows free, and every
/// request finishes with its whole budget, the pool holding nothing of any of them afterwards.
#[test]
fn a_rollback_at_full_load_ends_every_standing_lend_and_finishes_every_request() {
    const SLOTS: u32 = 4;
    let deployment = || Deployment::tokens().slots(SLOTS).kv_units(1024).no_lease();
    let mut first = deployment().build();
    let requests: Vec<_> = (1..=u64::from(SLOTS))
        .map(|id| token(id, 2 * BLOCK, BUDGET))
        .collect();
    let ids: Vec<RequestId> = requests
        .iter()
        .map(|request| first.submit(request.clone()))
        .collect();
    first.run_until(60, |harness| {
        ids.iter().all(|id| harness.tokens(*id).len() >= 2)
    });

    let _replied = first.drain_lending(first.now());
    first.run_until(60, |harness| {
        ids.iter().all(|id| harness.terminal(*id).is_some())
    });
    let lends: Vec<Lend> = ids
        .iter()
        .map(|id| match first.terminal(*id) {
            Some(Event::Migratable {
                cause: MigrationCause::Drain,
                lend: Some(lend),
                ..
            }) => lend,
            _ => panic!("request {} was not lent: {:?}", id.0, first.events(*id)),
        })
        .collect();
    let generated: Vec<Vec<u32>> = ids.iter().map(|id| first.tokens(*id)).collect();

    // The target is rolled back before it took a continuation: the predecessor serves again.
    let target = first.beside(deployment());
    let mut first = target.roll_back();
    first.apply(Message::Resume);

    // The daemon routes each continuation, with its lend, to the epoch that serves.
    for ((request, lend), generated) in requests.into_iter().zip(&lends).zip(&generated) {
        let mut continuation = request;
        continuation.cache.resume = Some(proto::request::CacheResume {
            epoch: 1,
            request_id: continuation.request_id.0,
            num_computed_tokens: lend.tokens,
        });
        continuation.lend = Some(lend.clone());
        continuation.generated_token_ids = generated.clone();
        first.submit(continuation);
    }
    first.run_until(600, |harness| {
        ids.iter()
            .all(|id| matches!(harness.terminal(*id), Some(Event::Finished { .. })))
    });
    for id in &ids {
        let Some(Event::Finished {
            reason,
            completion_tokens,
            ..
        }) = first.terminal(*id)
        else {
            panic!("request {} did not finish: {:?}", id.0, first.events(*id));
        };
        assert_eq!(
            (reason, completion_tokens),
            (FinishReason::MaxTokens, BUDGET)
        );
        assert_eq!(
            first.tokens(*id).len(),
            BUDGET,
            "request {} was sent its whole budget once over both of its lives",
            id.0
        );
    }

    // No lend stands, and no slot row or private block is left of any request.
    first.settle(60);
    for lend in &lends {
        assert!(
            !first.pool.give_back(lend.session, OwnerId(lend.owner)),
            "the lend of owner {} still stood after the rollback",
            lend.owner
        );
    }
}

/// A same-layout successor that continues a lent drain request bypasses prefix-cache `Map`
/// (`lent_here == true` sets `skip_reading_prefix_cache`) and preserves all `0..lend.tokens`
/// positions via in-place `Request::Take` plus tail `Request::Import`. `complete_import` must
/// credit those preserved tokens into `Event::Scheduled::cached_tokens` and
/// `prefix_cache_stats.hits` so reported `hits == queries > 0` matches zero recomputation.
#[test]
fn same_layout_lent_drain_import_credits_prefix_cache_hits_and_cached_tokens() {
    const PROMPT: u32 = 2 * BLOCK + 3;

    let mut first = Deployment::tokens().lease(Duration::from_secs(600)).build();
    let req = token(1, PROMPT, BUDGET);
    let id = first.submit(req.clone());
    first.run_until(40, |h| h.tokens(id).len() >= 2);

    let _replied = first.drain_lending(first.now());
    first.run_until(50, |h| h.terminal(id).is_some());
    let Some(Event::Migratable {
        cause: MigrationCause::Drain,
        lend: Some(lend),
        ..
    }) = first.terminal(id)
    else {
        panic!("expected drain lend: {:?}", first.events(id));
    };
    let generated = first.tokens(id);
    assert!(generated.len() >= 2);

    let mut successor = first.beside(Deployment::tokens().lease(Duration::from_secs(600)));
    let mut continuation = req;
    continuation.lend = Some(lend.clone());
    continuation.cache.resume = Some(proto::request::CacheResume {
        epoch: 1,
        request_id: id.0,
        num_computed_tokens: lend.tokens,
    });
    let _batches = resubmitted(&mut successor, continuation, generated);

    assert!(
        successor
            .taken()
            .iter()
            .any(|req| matches!(req, Request::Take { .. })),
        "same-layout successor must adopt committed blocks in place via Request::Take"
    );

    let scheduled_cached = successor
        .events(id)
        .iter()
        .find_map(|event| match event {
            Event::Scheduled { cached_tokens, .. } => Some(*cached_tokens),
            _ => None,
        })
        .expect("successor must emit Event::Scheduled for the migrated request");
    assert_eq!(
        scheduled_cached, lend.tokens as usize,
        "Event::Scheduled must report the lent+adopted tokens as cached"
    );

    successor.next_report();
    let (queries, hits, host_hits, recomputed, failed_imports) = successor.reports().iter().fold(
        (0_u64, 0_u64, 0_u64, 0_u64, 0_u64),
        |(q, h, hh, r, f), report| {
            (
                q + report.prefix_cache_stats.queries,
                h + report.prefix_cache_stats.hits,
                hh + report.prefix_cache_stats.host_hits,
                r + report.recomputed_tokens,
                f + report.failed_imports,
            )
        },
    );
    assert_eq!(
        (hits, queries),
        (u64::from(lend.tokens), u64::from(lend.tokens)),
        "same-layout lent drain continuation must report hits == queries == lend.tokens"
    );
    assert_eq!(host_hits, 0);
    assert_eq!(recomputed, 0);
    assert_eq!(failed_imports, 0);
}

/// When a lent drain import fails (for example because the predecessor session closed before the
/// successor imported its lend), `complete_import` does not run and neither
/// `Event::Scheduled::cached_tokens` nor `prefix_cache_stats.hits` may be falsely credited.
#[test]
fn failed_lent_drain_import_does_not_credit_prefix_cache_hits() {
    const PROMPT: u32 = 2 * BLOCK + 3;

    let mut first = Deployment::tokens().lease(Duration::from_secs(600)).build();
    let req = token(1, PROMPT, BUDGET);
    let id = first.submit(req.clone());
    first.run_until(40, |h| h.tokens(id).len() >= 2);

    let _replied = first.drain_lending(first.now());
    first.run_until(50, |h| h.terminal(id).is_some());
    let Some(Event::Migratable {
        cause: MigrationCause::Drain,
        lend: Some(lend),
        ..
    }) = first.terminal(id)
    else {
        panic!("expected drain lend: {:?}", first.events(id));
    };
    let generated = first.tokens(id);
    assert!(generated.len() >= 2);

    // `succeed` closes the predecessor session before the continuation arrives, forcing the
    // import to fail and the successor to recompute the prompt locally.
    let mut successor = first.succeed(Deployment::tokens().lease(Duration::from_secs(600)));
    let mut continuation = req;
    continuation.lend = Some(lend.clone());
    continuation.cache.resume = Some(proto::request::CacheResume {
        epoch: 1,
        request_id: id.0,
        num_computed_tokens: lend.tokens,
    });
    let _batches = resubmitted(&mut successor, continuation, generated);

    let scheduled_cached = successor
        .events(id)
        .iter()
        .find_map(|event| match event {
            Event::Scheduled { cached_tokens, .. } => Some(*cached_tokens),
            _ => None,
        })
        .expect("successor must emit Event::Scheduled for the migrated request");
    assert_eq!(
        scheduled_cached, 0,
        "a failed import must not report cached_tokens"
    );

    successor.next_report();
    let (queries, hits, recomputed, failed_imports) =
        successor
            .reports()
            .iter()
            .fold((0_u64, 0_u64, 0_u64, 0_u64), |(q, h, r, f), report| {
                (
                    q + report.prefix_cache_stats.queries,
                    h + report.prefix_cache_stats.hits,
                    r + report.recomputed_tokens,
                    f + report.failed_imports,
                )
            });
    assert_eq!(queries, u64::from(lend.tokens));
    assert_eq!(hits, 0);
    assert_eq!(recomputed, u64::from(lend.tokens));
    assert_eq!(failed_imports, 1);
}

/// Two landed continuations fill the target. Growth depends on the
/// remaining lend being returned, so the target has to run or release
/// an existing holder before that third import can land.
#[test]
fn a_full_target_advances_its_continuations_before_the_source_can_give_back_memory() {
    let mut src = Deployment::tokens()
        .replica("src")
        .devices("host")
        .encoding([1; 32])
        .kv_units(64)
        .no_lease()
        .build();
    let mut continuations = Vec::new();
    for id in 1..=3 {
        let mut request = token(id, 4 * BLOCK - 1, BLOCK as usize + 2);
        request.transfer = true;
        let lent = src.submit(request.clone());
        src.run_until(80, |src| src.terminal(lent).is_some());
        let Some(Event::Migratable {
            lend: Some(lend), ..
        }) = src.terminal(lent)
        else {
            panic!("the predecessor did not lend {id}: {:?}", src.events(lent));
        };
        request.generated_token_ids = src.tokens(lent);
        request.lend = Some(lend);
        request.transfer = false;
        continuations.push(request);
    }
    let mut dst = src.beside(
        Deployment::tokens()
            .replica("dst")
            .devices("host")
            .encoding([2; 32])
            .kv_units(8)
            .kv_limit(64)
            .no_lease(),
    );
    let kv = dst.region("kv-dst-0");
    dst.apply(Message::Growing(kv, Some(64)));
    let ids: Vec<_> = continuations
        .into_iter()
        .map(|request| dst.submit(request))
        .collect();
    dst.run_until(600, |h| ids.iter().all(|id| h.terminal(*id).is_some()));
    for id in ids {
        assert!(
            dst.finished_with(id, FinishReason::MaxTokens),
            "{:?}",
            dst.events(id)
        );
    }
    assert_eq!(dst.failure(), None);
}

/// An epoch update's target admits each continuation once, however many are admitted together.
/// The target follows a request its predecessor still runs with a pre-copy holder no continuation
/// takes, one continuation's import is under way, and three more continuations wait for one
/// admission while the arena has room for one more import. The second import is short, the
/// target gives the holder up for it, and every continuation still imports what its predecessor
/// lent, generates to its length and is never refused.
#[test]
fn continuations_admitted_together_while_an_import_is_short_each_finish() {
    const PROMPT: u32 = 3 * BLOCK + 1;
    const TOKENS: usize = 3;

    let mut src = Deployment::tokens()
        .replica("src")
        .devices("host")
        .encoding([1; 32])
        .kv_units(64)
        .no_lease()
        .build();
    let continuations: Vec<proto::request::GenerationRequest> = (1..=4)
        .map(|id| {
            let mut request = token(id, PROMPT, TOKENS);
            request.transfer = true;
            let lent = src.submit(request.clone());
            src.run_until(80, |src| src.terminal(lent).is_some());
            let Some(Event::Migratable {
                lend: Some(lend), ..
            }) = src.terminal(lent)
            else {
                panic!("the predecessor did not lend {id}: {:?}", src.events(lent));
            };
            request.transfer = false;
            request.generated_token_ids = src.tokens(lent);
            request.lend = Some(lend);
            request
        })
        .collect();
    // A request the predecessor still runs: the target's pre-copy follows it.
    let running = src.submit(token(9, 2 * BLOCK, 1000));
    src.run_until(40, |src| src.tokens(running).len() >= 2);

    // The target's arena holds the followed blocks and two continuations' imports, not three.
    let mut dst = src.beside(
        Deployment::tokens()
            .replica("dst")
            .devices("host")
            .encoding([2; 32])
            .kv_units(12)
            .kv_limit(64)
            .no_lease(),
    );
    let kv = dst.region("kv-dst-0");
    dst.apply(Message::RegionSessions(kv, 1, 1));
    let (caught_up, catching_up) = crossbeam_channel::bounded(1);
    dst.apply(Message::Precopy(caught_up));
    assert!(
        replied_within(&mut dst, &catching_up, 40),
        "the pre-copy did not catch up: {}",
        dst.summary()
    );
    assert!(
        dst.taken()
            .iter()
            .any(|request| matches!(request, Request::Import { follow: true, .. })),
        "the pre-copy follows the predecessor's running request: {}",
        dst.summary()
    );

    // The first continuation's import is under way, and stays so.
    dst.pool
        .withhold(|request, _| matches!(request, Request::Import { follow: false, .. }));
    let mut continuations = continuations.into_iter();
    let mut ids = vec![dst.submit(continuations.next().expect("four continuations"))];
    dst.run_until(40, |dst| {
        dst.taken()
            .iter()
            .any(|request| matches!(request, Request::Import { follow: false, .. }))
    });

    // The other three reach one admission: they arrive while the scheduler is paused, which
    // admits nothing, and their prompts' chains are hashed beside it before it resumes.
    let (paused, _pausing) = crossbeam_channel::bounded(1);
    dst.apply(Message::Pause(paused));
    dst.step();
    ids.extend(continuations.map(|continuation| dst.submit(continuation)));
    std::thread::sleep(Duration::from_millis(50));
    dst.apply(Message::Resume);
    dst.run(4);

    dst.pool.release();
    dst.run_until(600, |dst| ids.iter().all(|id| dst.terminal(*id).is_some()));
    for id in ids {
        assert!(
            dst.finished_with(id, FinishReason::MaxTokens),
            "continuation {} did not generate to its length: {:?}\n{}",
            id.0,
            dst.events(id),
            dst.summary()
        );
    }
    assert_eq!(dst.failure(), None);
}

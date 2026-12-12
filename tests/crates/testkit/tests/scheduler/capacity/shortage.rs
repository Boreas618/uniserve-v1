//! Shortage: what a request whose pages find no room does, and what it takes from the cache.
//!
//! The buffer pool answers a `Grow` whose pages the queue pair's allocator finds no room for, even
//! after migrating, with `Shortage`: nothing of it is held, its step is dropped and the request
//! stays ready with the positions the model stated. The scheduler then lends the schedule's
//! `preempt` the shared blocks it published, and evicts by key each one it names that no request of
//! the group holds, so that the request's next `Grow` finds their room; no request ends for it. The
//! reports count the blocks evicted. When the blocks do not cover the shortage, the running
//! requests the schedule names give way: each is preempted, giving back every page it holds, and
//! resumed once its group has room for its record, which it computes again before it samples on.

use hlse_core::contexts::ContextDecl;
use proto::request::FinishReason;
use storage::Key;
use storage::runtime::{Completion, Request};

use crate::harness::{A, BLOCK, Deployment, Harness, prompt, row_positions, token};

/// The keys of every `Evict` the buffer pool took, in order.
fn evicted(harness: &Harness) -> Vec<Key> {
    let taken = harness.taken().into_iter();
    let evicts = taken.filter_map(|request| match request {
        Request::Evict { keys } => Some(keys),
        _ => None,
    });
    evicts.flatten().collect()
}

/// A request that grows past the free pages of its arena takes the room of the blocks an ended
/// request published, which no request holds: the page reserve evicts them by key ahead of the
/// request's steps, so no `Grow` is answered `Shortage`, and the request runs to its end; the
/// request that published them ended as it would have, and the reports count the blocks
/// evicted.
#[test]
fn a_request_growing_past_the_free_pages_takes_the_room_of_unheld_blocks_without_a_shortage() {
    // Ten blocks of four positions: the first request leaves three published, and the second
    // needs nine.
    let mut harness = Deployment::tokens().kv_units(10).build();
    let cached = harness.submit(token(1, 13, 3));
    harness.run_until(10, |harness| harness.owner(cached, A).is_some());
    let owner = harness.owner(cached, A).unwrap();
    harness.settle(100);
    let keys = harness.committed(owner);
    assert_eq!(keys.len(), 3);
    assert!(evicted(&harness).is_empty());

    let growing = harness.submit(token(2, 5, 30));
    harness.settle(300);
    assert_eq!(shortages(&harness), 0, "{}", harness.summary());
    let victims = evicted(&harness);
    assert!(!victims.is_empty());
    assert!(victims.iter().all(|key| keys.contains(key)), "{victims:?}");
    assert!(harness.finished_with(growing, FinishReason::MaxTokens));
    assert_eq!(harness.tokens(growing).len(), 30);
    assert!(harness.finished_with(cached, FinishReason::MaxTokens));

    harness.next_report();
    let counted: u64 = harness
        .reports()
        .into_iter()
        .map(|report| report.evicted_blocks)
        .sum();
    assert_eq!(counted, victims.len() as u64);
}

/// A deployment that caches no prefixes leaves nothing of an ended request in the arena: the
/// request of the case above (nine blocks of ten, three of them cached there) takes its pages at
/// once, and the pool answers no `Grow` with `Shortage` and evicts nothing.
#[test]
fn without_prefix_caching_an_ended_request_leaves_no_block_a_later_request_finds_short() {
    let mut harness = Deployment::tokens().kv_units(10).build();
    harness.tune(|tuning| tuning.prefix_caching = false);
    harness.step();
    let ended = harness.submit(token(1, 13, 3));
    harness.settle(100);
    assert!(harness.finished_with(ended, FinishReason::MaxTokens));

    let growing = harness.submit(token(2, 5, 30));
    harness.settle(300);
    let short = harness.responses().into_iter().any(|response| {
        matches!(
            response,
            (Request::Grow { .. }, Completion::Shortage { .. })
        )
    });
    assert!(!short, "{}", harness.summary());
    assert!(evicted(&harness).is_empty());
    assert!(harness.finished_with(growing, FinishReason::MaxTokens));
    assert_eq!(harness.tokens(growing).len(), 30);
}

/// Two requests that each fit the arena alone but not together: when one is short, the other
/// is preempted and gives every page it holds back; the short one runs to its end, and the
/// preempted one is resumed from the blocks it published, computes the rest of its record again
/// and runs to its end, each sent every token of its budget once. The reports count the
/// preemption.
#[test]
fn a_shortage_preempts_a_running_request_which_resumes_once_there_is_room() {
    // Eight blocks of four positions; each request reaches 5 + 20 positions, seven blocks.
    let mut harness = Deployment::tokens().kv_units(8).build();
    let first = token(1, 5, 20);
    let mut second = token(2, 5, 20);
    second.prompt_token_ids = (101..=105).collect();
    let ids = [harness.submit(first), harness.submit(second)];
    harness.settle(600);

    for id in ids {
        assert!(
            harness.finished_with(id, FinishReason::MaxTokens),
            "{}",
            harness.summary()
        );
        assert_eq!(harness.tokens(id).len(), 20);
    }

    // A request that computes its record again after it decoded was preempted: it resumed
    // from the blocks it had published, and stages the rest of its record as a prompt.
    let restarted: Vec<_> = ids
        .into_iter()
        .filter(|id| {
            let functions: Vec<String> = harness
                .batches_of(*id)
                .iter()
                .map(|batch| batch.function.to_string())
                .collect();
            let first_decode = functions.iter().position(|function| function == "decode");
            first_decode.is_some_and(|first| functions[first..].iter().any(|f| f == "prefill"))
        })
        .collect();
    assert_eq!(restarted.len(), 1, "one request gave way");
    let short = harness.responses().into_iter().any(|response| {
        matches!(
            response,
            (Request::Grow { .. }, Completion::Shortage { .. })
        )
    });
    assert!(short, "its pages found no room");

    harness.next_report();
    let preempted: u64 = harness
        .reports()
        .into_iter()
        .map(|report| report.preempted_requests)
        .sum();
    assert_eq!(preempted, 1);
}

/// The preemptions the scheduler's reports counted, once it sent its next report.
fn resumed(harness: &mut Harness) -> usize {
    harness.next_report();
    harness
        .reports()
        .into_iter()
        .map(|report| report.preempted_requests)
        .sum::<u64>() as usize
}

/// Requests preempted together resume into the room the group's running requests do not still
/// need, one after another when two of them do not fit together: five requests of 40 to 54
/// prompt positions and 30 output tokens (18 to 21 blocks of four positions each) on 24 blocks,
/// where at most one runs at a time once the cache is full. Resumed together, each would fall
/// short and give way to the other for ever; resumed one at a time, each runs to its end.
#[test]
fn requests_preempted_together_resume_one_at_a_time_and_each_runs_to_its_end() {
    let mut harness = Deployment::tokens().kv_units(24).build();
    let ids: Vec<_> = (1..=5u64)
        .map(|i| {
            let prompt = 40 + (i as u32 % 3) * 7;
            harness.submit(token(i, prompt, 30))
        })
        .collect();
    harness.run_until(3000, |harness| {
        ids.iter().all(|id| harness.terminal(*id).is_some())
    });

    for id in &ids {
        assert!(
            harness.finished_with(*id, FinishReason::MaxTokens),
            "{}",
            harness.summary()
        );
        assert_eq!(harness.tokens(*id).len(), 30);
    }
    // Each preemption is of a request that then ran on: far fewer than one a step.
    let preempted = resumed(&mut harness);
    assert!(preempted < 20, "{preempted} preemptions");
}

/// With nothing else running on its group, the preempted request at the head of the queue
/// resumes as soon as its record alone fits: the room the running requests still need, which
/// holds back a request behind another, never holds back a lone one.
#[test]
fn a_lone_preempted_request_resumes_once_its_record_fits() {
    // Twelve blocks of four positions: the first reaches 40 positions (ten blocks), the second
    // 28 (seven); together they do not fit, and the second gives way.
    let mut harness = Deployment::tokens().kv_units(12).build();
    let first = harness.submit(token(1, 20, 20));
    let mut second = token(2, 8, 20);
    second.prompt_token_ids = (101..=108).collect();
    let second = harness.submit(second);
    harness.run_until(2000, |harness| {
        harness.terminal(first).is_some() && harness.terminal(second).is_some()
    });

    for id in [first, second] {
        assert!(
            harness.finished_with(id, FinishReason::MaxTokens),
            "{}",
            harness.summary()
        );
    }
    assert!(resumed(&mut harness) >= 1, "a request gave way and resumed");
}

/// A request alone whose decode outgrows the whole cache ends where the cache is full, with the
/// finish reason `cache_capacity`, its tokens sent: its next step needs a block the whole cache
/// lacks, and no other request or cached block can give way (`FinishReason::CacheCapacity`).
#[test]
fn a_request_that_outgrows_the_whole_cache_alone_ends_at_its_capacity() {
    let mut harness = Deployment::tokens().kv_units(4).build();
    let id = harness.submit(token(1, 6, 40));
    harness.settle(200);

    assert!(
        harness.finished_with(id, FinishReason::CacheCapacity),
        "{:?}",
        harness.events(id)
    );
    let tokens = harness.tokens(id).len();
    assert!((1..40).contains(&tokens), "{tokens}");
}

/// An arena held below the units its region numbers, as one a warm give-back left that stays so,
/// has no growth outstanding: a request alone whose decode outgrows what it holds ends at its
/// capacity, as in a cache of that size, rather than wait for units nothing will create.
#[test]
fn a_request_outgrowing_an_arena_below_its_numbering_with_no_growth_ends_at_its_capacity() {
    let mut harness = Deployment::tokens().build();
    assert_eq!(harness.resize("kv-0", 4), 4);
    let id = harness.submit(token(1, 6, 40));
    harness.run_until(200, |harness| harness.terminal(id).is_some());

    assert!(
        harness.finished_with(id, FinishReason::CacheCapacity),
        "{:?}",
        harness.events(id)
    );
    let tokens = harness.tokens(id).len();
    assert!((1..40).contains(&tokens), "{tokens}");
}

/// A prompt that waits for its arena's growth beside a decoding request takes nothing from it:
/// the growth brings the room, so the decoding request is never preempted, and both run to
/// their ends once the arena grew.
#[test]
fn a_prompt_waiting_for_growth_preempts_no_running_request() {
    let mut harness = Deployment::tokens().build();
    let kv = harness.region("kv-0");
    assert_eq!(harness.resize("kv-0", 8), 8);
    let decoding = harness.submit(token(1, 12, 20));
    harness.run_until(30, |harness| !harness.tokens(decoding).is_empty());

    // Ten blocks of prompt beside the decoding request's: more than the eight units hold. The
    // arena grows while the decoding request still runs.
    harness.apply(engine::scheduler::Message::Growing(kv, Some(256)));
    let waiting = harness.submit(token(2, 40, 2));
    harness.run(5);
    assert!(
        harness.terminal(waiting).is_none(),
        "{:?}",
        harness.events(waiting)
    );
    assert!(
        harness.terminal(decoding).is_none(),
        "{:?}",
        harness.events(decoding)
    );

    assert_eq!(harness.resize("kv-0", 256), 256);
    harness.apply(engine::scheduler::Message::Growing(kv, None));
    harness.run_until(200, |harness| {
        harness.terminal(waiting).is_some() && harness.terminal(decoding).is_some()
    });
    for id in [decoding, waiting] {
        assert!(
            harness.finished_with(id, FinishReason::MaxTokens),
            "{:?}",
            harness.events(id)
        );
    }
    harness.next_report();
    let preempted: u64 = harness
        .reports()
        .into_iter()
        .map(|report| report.preempted_requests)
        .sum();
    assert_eq!(preempted, 0);
}

/// Two chunked prefills whose chunks saturate `max_num_batched_tokens` and hit `Shortage` while
/// arena growth is outstanding must be deferred out of `Schedule::pick` until room arrives so a
/// ready decoding request behind them continues decoding without starving.
#[test]
fn growing_shortage_prefills_do_not_starve_a_ready_decode_request() {
    let mut harness = Deployment::tokens().batch(8, 16).chunk(8).build();
    let kv = harness.region("kv-0");
    assert_eq!(harness.resize("kv-0", 8), 8);
    harness.apply(engine::scheduler::Message::Growing(kv, Some(256)));

    // Two 40-token prompts (chunk 8 + 8 == 16 == max_num_batched_tokens) enter ahead of a small
    // request that fits in the existing 8-unit arena.
    let prefill_a = harness.submit(token(1, 40, 2));
    let prefill_b = harness.submit(token(2, 40, 2));
    let small = harness.submit(token(3, 8, 6));

    // Even before the arena grows, `small` must complete instead of starving behind the two
    // shortage-blocked prefills.
    harness.run_until(120, |harness| harness.terminal(small).is_some());
    assert!(
        harness.finished_with(small, FinishReason::MaxTokens),
        "{:?}",
        harness.events(small)
    );

    // Once the arena grows, both waiting prefills resume and finish cleanly.
    assert_eq!(harness.resize("kv-0", 256), 256);
    harness.apply(engine::scheduler::Message::Growing(kv, None));
    harness.run_until(200, |harness| {
        harness.terminal(prefill_a).is_some() && harness.terminal(prefill_b).is_some()
    });
    for id in [prefill_a, prefill_b] {
        assert!(
            harness.finished_with(id, FinishReason::MaxTokens),
            "{:?}",
            harness.events(id)
        );
    }
}

/// A prompt alone on its group whose pages find no room, with no cached block and no request to
/// give way and no growth outstanding, is refused for size rather than ask again for room
/// nothing will free: here a lend holds the rest of the arena for a handoff's import, outside
/// any request of the scheduler.
#[test]
fn a_lone_prompt_nothing_gives_way_to_is_refused_for_size() {
    let mut harness = Deployment::tokens().kv_units(8).build();
    // A transferring request lends its prompt's four blocks, which the pool keeps for the lend.
    let mut lending = token(1, 16, 2);
    lending.transfer = true;
    let lending = harness.submit(lending);
    harness.run_until(50, |harness| harness.terminal(lending).is_some());
    let (reply, replied) = crossbeam_channel::bounded(1);
    harness.apply(engine::scheduler::Message::Flush(reply));
    replied.try_recv().unwrap();
    harness.run(5);

    // Six blocks of prompt: within the arena's eight units, more than the four the lend leaves.
    let alone = harness.submit(token(2, 24, 2));
    harness.run_until(100, |harness| harness.terminal(alone).is_some());
    assert!(
        harness.finished_with(alone, FinishReason::Error),
        "{:?}",
        harness.events(alone)
    );
}

/// Requests whose prompts continue one prompt, served one after another in a cache their cached
/// blocks fill: each later one maps the shared prefix, and the blocks the earlier ones left that
/// no request holds give way to its decode, so every one runs to its end.
#[test]
fn requests_of_one_prefix_served_in_turn_reclaim_what_the_earlier_ones_left() {
    let mut harness = Deployment::tokens().kv_units(12).build();
    let shared = crate::harness::prompt(1, 16);
    for (id, extra) in [(1u64, 0u32), (2, 4), (3, 4)] {
        let mut request = token(id, 16 + extra, 16);
        request.prompt_token_ids = shared
            .iter()
            .copied()
            .chain(crate::harness::prompt(id + 10, extra))
            .collect();
        let id = harness.submit(request);
        harness.run_until(300, |harness| harness.terminal(id).is_some());
        assert!(
            harness.finished_with(id, FinishReason::MaxTokens),
            "{:?}",
            harness.events(id)
        );
    }
}

/// Two requests that each fit the arena alone but not together, of which the later arrival,
/// whose longer prompt reaches its blocks first, is the one short: the schedule names the latest
/// arrival to give way, which is the short request itself, and the earlier one runs on. The
/// later one is preempted, resumed once there is room and computes the rest of its record again;
/// each is sent every token of its budget once.
#[test]
fn the_short_request_gives_way_itself_when_the_schedule_names_it() {
    // Eight blocks of four positions; the requests reach 5 + 20 and 7 + 20 positions.
    let mut harness = Deployment::tokens().kv_units(8).build();
    let first = token(1, 5, 20);
    let mut second = token(2, 7, 20);
    second.prompt_token_ids = (101..=107).collect();
    let ids = [harness.submit(first), harness.submit(second)];
    harness.settle(800);

    for id in ids {
        assert!(
            harness.finished_with(id, FinishReason::MaxTokens),
            "{}",
            harness.summary()
        );
        assert_eq!(harness.tokens(id).len(), 20);
    }
    // A request that computes its record again after it decoded was preempted.
    let restarted: Vec<_> = ids
        .into_iter()
        .filter(|id| {
            let functions: Vec<String> = harness
                .batches_of(*id)
                .iter()
                .map(|batch| batch.function.to_string())
                .collect();
            let first_decode = functions.iter().position(|function| function == "decode");
            first_decode.is_some_and(|first| functions[first..].iter().any(|f| f == "prefill"))
        })
        .collect();
    assert_eq!(restarted, [ids[1]], "the latest arrival gave way");
}

/// A group's slot row is given back once the pool takes its owner's `Detach`, which waits for the
/// stamps of the owner's last batches: a request that arrives as an earlier one of the same row
/// ends is attached only once the pool has taken that `Detach`, so every attach is answered with a
/// slot row and the later request runs to its end.
#[test]
fn a_request_arriving_as_another_leaves_is_attached_once_its_row_is_free() {
    let mut harness = Deployment::tokens().slots(1).build();
    // The workers return the first request's stamped `Detach` only later.
    let first = harness.submit(token(1, 5, 3));
    harness.fake.hold_detaches();
    harness.run_until(200, |harness| harness.terminal(first).is_some());
    let second = harness.submit(token(2, 5, 3));
    harness.run(20);
    harness.fake.return_detaches();
    harness.settle(400);

    assert_eq!(harness.failure(), None);
    assert!(
        harness.finished_with(first, FinishReason::MaxTokens),
        "{:?}",
        harness.events(first)
    );
    assert!(
        harness.finished_with(second, FinishReason::MaxTokens),
        "{:?}",
        harness.events(second)
    );
    let unattached: Vec<_> = harness
        .responses()
        .into_iter()
        .filter(|(request, completion)| {
            matches!(request, Request::Attach { .. })
                && !matches!(completion, Completion::Attached { .. })
        })
        .collect();
    assert!(unattached.is_empty(), "{unattached:?}");
}

/// The `Release`s the buffer pool refused, each with the cause it stated.
fn refused_releases(harness: &Harness) -> Vec<String> {
    let responses = harness.responses().into_iter();
    responses
        .filter_map(|(request, completion)| match (&request, completion) {
            (Request::Release { .. }, Completion::Refused { cause }) => {
                Some(format!("{request:?}: {cause:?}"))
            }
            _ => None,
        })
        .collect()
}

/// Requests on a small arena whose `Grow`s fall short again and again, the pages each short one
/// gives back reused by the others: the scheduler releases, for a short `Grow`, only the blocks
/// the pool still holds for the request, never one the pool gave up when it answered short, so
/// the pool refuses no `Release`. Every request runs to its end, and once all have ended the pool
/// holds no private block for any of them: nothing a short `Grow` reserved leaks.
fn short_grows_release_only_what_the_pool_holds(deployment: Deployment) {
    let mut harness = deployment.kv_units(16).slots(8).build();
    let ids: Vec<_> = (1..=5u64)
        .map(|i| harness.submit(token(i, 10 + (i as u32 % 3) * 7, 30)))
        .collect();
    harness.run_until(3000, |harness| {
        ids.iter().all(|id| harness.terminal(*id).is_some())
    });

    let shorts = harness
        .responses()
        .into_iter()
        .filter(|response| {
            matches!(
                response,
                (Request::Grow { .. }, Completion::Shortage { .. })
            )
        })
        .count();
    assert!(shorts >= 2, "{shorts} short grows");
    assert_eq!(refused_releases(&harness), Vec::<String>::new());
    assert_eq!(harness.failure(), None);
    for id in &ids {
        assert!(
            harness.finished_with(*id, FinishReason::MaxTokens),
            "{}",
            harness.summary()
        );
        assert_eq!(harness.tokens(*id).len(), 30);
    }
    harness.settle(50);
    assert_eq!(harness.held(), 0, "private blocks left in the pool");
}

#[test]
fn short_grows_on_a_small_arena_release_only_what_the_pool_holds() {
    short_grows_release_only_what_the_pool_holds(Deployment::tokens());
}

/// With speculation each step reserves its drafter's positions past its bound too: a short
/// `Grow` of a request whose earlier steps landed still releases the drafter's blocks those
/// placed steps reserved, and only those.
#[test]
fn short_speculative_grows_on_a_small_arena_release_only_what_the_pool_holds() {
    short_grows_release_only_what_the_pool_holds(Deployment::tokens().speculative(2));
}

/// The requests in the order their last event (`Finished`) was sent.
fn finish_order(harness: &Harness) -> Vec<proto::request::RequestId> {
    harness
        .sent()
        .filter(|(_, event)| matches!(event, proto::request::Event::Finished { .. }))
        .map(|(id, _)| *id)
        .collect()
}

/// Requests of priorities 0, 0, 9 and 0 that the cache holds together but not their decodes,
/// served by the package `reclaim`, which gives way lowest priority first and admits the
/// waiting requests, those a shortage gave up among them, highest priority first: the requests
/// a shortage gave up are admitted again in the schedule's order, not in the order they gave
/// way, so the priority-9 request, the first given up, continues after every priority-0
/// request that waits with it and ends last. Each request is sent every token of its budget.
#[test]
fn preempted_requests_continue_in_the_schedule_s_order_lowest_priority_last() {
    // Thirty blocks of four positions; each request reaches 24 + 48 positions, eighteen blocks.
    let mut harness = Deployment::tokens()
        .kv_units(30)
        .schedule(crate::execution::schedule::reclaim())
        .build();
    let ids: Vec<_> = [0, 0, 9, 0]
        .into_iter()
        .enumerate()
        .map(|(index, priority)| {
            let mut request = token(index as u64 + 1, 24, 48);
            request.priority = priority;
            harness.submit(request)
        })
        .collect();
    harness.run_until(3000, |harness| {
        ids.iter().all(|id| harness.terminal(*id).is_some())
    });

    for id in &ids {
        assert!(
            harness.finished_with(*id, FinishReason::MaxTokens),
            "{}",
            harness.summary()
        );
        assert_eq!(harness.tokens(*id).len(), 48);
    }
    let order = finish_order(&harness);
    let preempted = resumed(&mut harness);
    assert!(
        preempted >= 2,
        "{preempted} preemptions, finished {order:?}"
    );
    assert_eq!(
        order.last(),
        Some(&ids[2]),
        "finished {order:?} after {preempted} preemptions"
    );
}

/// The `Grow`s the buffer pool answered `Shortage`.
fn shortages(harness: &Harness) -> usize {
    let responses = harness.responses().into_iter();
    responses
        .filter(|response| {
            matches!(
                response,
                (Request::Grow { .. }, Completion::Shortage { .. })
            )
        })
        .count()
}

/// Fills the arena with the published blocks of `count` requests of 27 prompt positions and one
/// output token, seven blocks each, which no request holds once they ended.
fn fill_with_unheld_blocks(harness: &mut Harness, count: u64) {
    let ids: Vec<_> = (1..=count)
        .map(|id| harness.submit(token(id, 27, 1)))
        .collect();
    harness.run_until(500, |harness| {
        ids.iter().all(|id| harness.terminal(*id).is_some())
    });
    for id in ids {
        assert!(
            harness.finished_with(id, FinishReason::MaxTokens),
            "{}",
            harness.summary()
        );
    }
    harness.settle(100);
}

/// The page reserve keeps room free ahead of the steps in flight: a request decoding through an
/// arena that unheld cached blocks fill places every block it crosses on its first `Grow`, as
/// the reserve evicts the blocks released longest ago before the room runs out, and runs to its
/// end without a shortage.
#[test]
fn a_decode_through_a_cache_full_of_unheld_blocks_is_never_short() {
    // 32 blocks of four positions: four ended requests leave 28 published, four are free. The
    // decoding request reaches 44 positions (eleven blocks), seven past the free ones.
    let mut harness = Deployment::tokens().kv_units(32).build();
    fill_with_unheld_blocks(&mut harness, 4);
    assert_eq!(shortages(&harness), 0);

    let decoding = harness.submit(token(9, 4, 40));
    harness.run_until(800, |harness| harness.terminal(decoding).is_some());

    assert!(
        harness.finished_with(decoding, FinishReason::MaxTokens),
        "{}",
        harness.summary()
    );
    assert_eq!(harness.tokens(decoding).len(), 40);
    assert_eq!(shortages(&harness), 0, "{}", harness.summary());
    assert!(
        !evicted(&harness).is_empty(),
        "the reserve evicted cached blocks"
    );
}

/// The page reserve keeps the room every step may place, its whole token budget included, so
/// that steps of long prompts never fall short in a cache full of unheld blocks. The arena holds
/// 256 blocks of four positions and a step 64 tokens (16 blocks) and at most eight requests;
/// prompts of 400 positions, each prefilled in seven chunks of a whole step's tokens, run
/// beside decoding requests after ended requests filled the arena with blocks no request holds.
/// Every `Grow` is placed: the room is made ahead of the steps, never by a shortage's relief.
#[test]
fn steps_of_long_prompts_through_a_cache_full_of_unheld_blocks_are_never_short() {
    let mut harness = Deployment::tokens().kv_units(256).build();
    fill_with_unheld_blocks(&mut harness, 36);
    assert_eq!(shortages(&harness), 0, "{}", harness.summary());

    let mut stream = Vec::new();
    for round in 0..3 {
        let base = 100 + 10 * round;
        stream.push(harness.submit(token(base, 400, 8)));
        stream.push(harness.submit(token(base + 1, 6, 24)));
        stream.push(harness.submit(token(base + 2, 9, 16)));
        harness.run_until(2000, |harness| {
            stream.iter().all(|id| harness.terminal(*id).is_some())
        });
    }

    for id in &stream {
        assert!(
            harness.finished_with(*id, FinishReason::MaxTokens),
            "{}",
            harness.summary()
        );
    }
    assert_eq!(shortages(&harness), 0, "{}", harness.summary());
    assert!(
        !evicted(&harness).is_empty(),
        "the reserve evicted cached blocks"
    );
}

/// A model with a recurrent state places, at each block a decode crosses, the appended block
/// and the checkpoint the step writes: the reserve keeps room for both classes, so a request
/// decoding through an arena that unheld cached blocks and checkpoints fill is never short.
#[test]
fn a_recurrent_decode_through_a_cache_full_of_unheld_blocks_is_never_short() {
    let recurrent = [
        (ContextDecl::append(), BLOCK),
        (ContextDecl::overwrite(), BLOCK),
    ];
    let mut harness = Deployment::tokens().cache(&recurrent).kv_units(48).build();
    fill_with_unheld_blocks(&mut harness, 4);
    assert_eq!(shortages(&harness), 0);

    let decoding = harness.submit(token(9, 4, 40));
    harness.run_until(800, |harness| harness.terminal(decoding).is_some());

    assert!(
        harness.finished_with(decoding, FinishReason::MaxTokens),
        "{}",
        harness.summary()
    );
    assert_eq!(harness.tokens(decoding).len(), 40);
    assert_eq!(shortages(&harness), 0, "{}", harness.summary());
}

/// A model whose recurrent state's page is several times its keys and values' places, where
/// a decode crosses a block's end, a checkpoint page beside its appended block: eight requests
/// decoding together through an arena that unheld cached blocks fill, mostly appended ones, each
/// find room for the checkpoints their steps take on their first `Grow`. The keys and values
/// (640 KiB) and the state (3 MiB) take runs of one cell of the arena (12 MiB) each, so the
/// appended blocks the reserve evicts leave cells the checkpoints take once the allocator moved
/// the appended pages left in them together, rather than vacant slots of the appended blocks'
/// size that no checkpoint takes. The first step of requests that arrive at an idle server is
/// not counted: the reserve formed before they arrived could not hold their pages.
#[test]
fn requests_decoding_together_through_a_cache_full_of_appended_blocks_find_their_checkpoint_pages()
{
    let recurrent = [
        (ContextDecl::append(), BLOCK),
        (ContextDecl::overwrite(), BLOCK),
    ];
    let (kv, state) = (640 << 10, 3 << 20);
    // 120 slabs of 2 MiB, ten cells. Each filling request leaves fifteen appended blocks and
    // its prompt's checkpoint, about 13 MiB, of which fourteen fill the arena.
    let mut harness = Deployment::tokens()
        .cache(&recurrent)
        .shapes(&[kv, state])
        .kv_units(120)
        .build();
    let filling: Vec<_> = (1..=14u64)
        .map(|id| harness.submit(token(id, 60, 1)))
        .collect();
    harness.run_until(2000, |harness| {
        filling.iter().all(|id| harness.terminal(*id).is_some())
    });
    for id in &filling {
        assert!(
            harness.finished_with(*id, FinishReason::MaxTokens),
            "{}",
            harness.summary()
        );
    }
    harness.settle(100);

    let admitted: Vec<_> = (20..28u64)
        .map(|id| harness.submit(token(id, 4, 12)))
        .collect();
    harness.run_until(2000, |harness| {
        admitted.iter().all(|id| !harness.tokens(*id).is_empty())
    });
    let decoding = shortages(&harness);
    harness.run_until(2000, |harness| {
        admitted.iter().all(|id| harness.terminal(*id).is_some())
    });

    for id in &admitted {
        assert!(
            harness.finished_with(*id, FinishReason::MaxTokens),
            "{}",
            harness.summary()
        );
        assert_eq!(harness.tokens(*id).len(), 12);
    }
    assert_eq!(shortages(&harness), decoding, "{}", harness.summary());
}

/// The reserve evicts the cached blocks released longest ago first, whenever they were
/// published: a request that published its prompt's blocks first but ran longest releases them
/// last, so the blocks of a later, shorter request, released before them, give way first.
#[test]
fn the_reserve_evicts_the_blocks_released_longest_ago_first() {
    // 32 blocks of four positions. The long request publishes its 27-position prompt (six full
    // blocks) and decodes 60 tokens; the short one, submitted once the long one's prompt is
    // published, publishes six blocks and ends after one token, long before the long one.
    let mut harness = Deployment::tokens().kv_units(32).build();
    let long = harness.submit(token(1, 27, 60));
    harness.run_until(100, |harness| harness.owner(long, A).is_some());
    let owner = harness.owner(long, A).unwrap();
    harness.run_until(100, |harness| harness.committed(owner).len() == 6);
    let short = harness.submit(token(2, 27, 1));
    harness.run_until(300, |harness| harness.terminal(short).is_some());
    let short_keys = harness.committed(harness.owner(short, A).unwrap());
    harness.run_until(800, |harness| harness.terminal(long).is_some());

    // The long request's decode and then a request growing into the full arena make the
    // reserve evict: the short request's blocks first.
    let growing = harness.submit(token(3, 4, 60));
    harness.run_until(800, |harness| harness.terminal(growing).is_some());
    assert!(harness.finished_with(growing, FinishReason::MaxTokens));
    let victims = evicted(&harness);
    assert!(!victims.is_empty(), "{}", harness.summary());
    let first = &victims[..victims.len().min(short_keys.len())];
    assert!(
        first.iter().all(|key| short_keys.contains(key)),
        "evicted {victims:?}, the short request's blocks {short_keys:?}"
    );
}

/// A block the reserve finds held stays in the eviction order, as last used: two requests that
/// fill the cache together make the reserve read the order while every block in it is held by
/// one of them, and once both ended, the blocks they published give way to a later request's
/// decode, which runs to its end without falling short.
#[test]
fn blocks_held_when_the_reserve_reads_them_give_way_once_their_requests_end() {
    // 40 blocks of four positions; each of the two requests reaches 20 + 58 positions, twenty
    // blocks, so together they leave the reserve no room while holding every published block.
    let mut harness = Deployment::tokens().kv_units(40).build();
    let filling: Vec<_> = (0..2u64)
        .map(|index| harness.submit(token(index + 1, 20, 58)))
        .collect();
    harness.run_until(2000, |harness| {
        filling.iter().all(|id| harness.terminal(*id).is_some())
    });
    for id in &filling {
        assert!(
            harness.finished_with(*id, FinishReason::MaxTokens),
            "{}",
            harness.summary()
        );
    }
    let short = shortages(&harness);

    // The later request reaches 4 + 56 positions, fifteen blocks, of which the free room holds
    // two: the rest is the room of the blocks the two ended requests published.
    let decoding = harness.submit(token(9, 4, 56));
    harness.run_until(2000, |harness| harness.terminal(decoding).is_some());

    assert!(
        harness.finished_with(decoding, FinishReason::MaxTokens),
        "{}",
        harness.summary()
    );
    assert_eq!(harness.tokens(decoding).len(), 56);
    assert_eq!(shortages(&harness), short, "{}", harness.summary());
}

/// A prompt's checkpoint outlives the checkpoints a later decode leaves behind: a recurrent
/// state's decode writes a checkpoint at every block it crosses, and each one it replaces is
/// evicted before the blocks older requests left, so a request continuing the earlier prompt
/// resumes from that prompt's checkpoint and computes its own positions alone.
#[test]
fn a_prompt_s_checkpoint_outlives_the_checkpoints_a_later_decode_leaves_behind() {
    let recurrent = [
        (ContextDecl::append(), BLOCK),
        (ContextDecl::overwrite(), BLOCK),
    ];
    // 32 units: two ended requests leave twelve appended blocks and two checkpoints, the
    // prompt four blocks and its checkpoint; the decode's blocks and checkpoints outgrow the rest.
    let mut harness = Deployment::tokens().cache(&recurrent).kv_units(32).build();
    fill_with_unheld_blocks(&mut harness, 2);

    // A prompt of four blocks, which ends at a block boundary: its checkpoint closes them.
    let prefix = crate::harness::prompt(50, 16);
    let mut first = token(30, 16, 1);
    first.prompt_token_ids = prefix.clone();
    let first = harness.submit(first);
    harness.run_until(400, |harness| harness.terminal(first).is_some());

    // A decode of 40 tokens crosses ten blocks, a checkpoint at each, past the room the cache
    // has free.
    let decoding = harness.submit(token(31, 4, 40));
    harness.run_until(800, |harness| harness.terminal(decoding).is_some());
    assert!(
        harness.finished_with(decoding, FinishReason::MaxTokens),
        "{}",
        harness.summary()
    );
    assert!(!evicted(&harness).is_empty(), "{}", harness.summary());

    let mut later = token(32, 20, 1);
    later.prompt_token_ids = prefix
        .into_iter()
        .chain(crate::harness::prompt(70, 4))
        .collect();
    let later = harness.submit(later);
    harness.run_until(400, |harness| harness.terminal(later).is_some());
    assert!(
        harness.finished_with(later, FinishReason::MaxTokens),
        "{}",
        harness.summary()
    );
    // Its computation starts past the four blocks of the earlier prompt.
    let first_written = harness
        .batches()
        .into_iter()
        .find(|batch| batch.function == "prefill" && batch.requests.contains(&later))
        .and_then(|batch| row_positions(&batch, later).first().copied());
    assert_eq!(first_written, Some(16), "{}", harness.summary());
}

/// The reserve frees only cached blocks no request holds; a true overload, room that the cached
/// blocks cannot make, is still decided by the schedule's configured shortage policy: requests
/// of priorities 0, 9 and 0 that the cache, full of unheld cached blocks, holds together but not
/// their decodes, served by the package `reclaim` (lowest priority gives way first), each run to
/// their end, the priority-9 request gives way and ends last, and every cached block was evicted
/// before any request gave way.
#[test]
fn the_schedule_s_shortage_policy_still_governs_a_true_overload_with_the_reserve() {
    // Forty blocks of four positions: two ended requests leave 14 cached blocks; each of the
    // three requests reaches 20 + 40 positions, fifteen blocks.
    let mut harness = Deployment::tokens()
        .kv_units(40)
        .schedule(crate::execution::schedule::reclaim())
        .build();
    fill_with_unheld_blocks(&mut harness, 2);
    let cached: Vec<Key> = harness
        .taken()
        .into_iter()
        .filter_map(|request| match request {
            Request::Commit { key, .. } => Some(key),
            _ => None,
        })
        .collect();
    let ids: Vec<_> = [0, 9, 0]
        .into_iter()
        .enumerate()
        .map(|(index, priority)| {
            let mut request = token(index as u64 + 20, 20, 40);
            request.priority = priority;
            harness.submit(request)
        })
        .collect();
    harness.run_until(3000, |harness| {
        ids.iter().all(|id| harness.terminal(*id).is_some())
    });

    for id in &ids {
        assert!(
            harness.finished_with(*id, FinishReason::MaxTokens),
            "{}",
            harness.summary()
        );
        assert_eq!(harness.tokens(*id).len(), 40);
    }
    let order = finish_order(&harness);
    assert!(resumed(&mut harness) >= 1, "finished {order:?}");
    assert_eq!(order.last(), Some(&ids[1]), "finished {order:?}");
    let victims = evicted(&harness);
    assert!(
        cached.iter().all(|key| victims.contains(key)),
        "cached {cached:?}, evicted {victims:?}"
    );
}

/// Two running requests short of room at once give up one of them, not both: the first shortage
/// names the request of the greatest priority value to give way, and the second, answered for a
/// `Grow` the pool took before that room returned, counts the room it gives back and waits for
/// it rather than name its own request (the architecture's recompute preemption: no extra victim
/// is named). The request that gave way resumes once the other leaves room; each request is sent
/// every token of its budget once.
#[test]
fn a_mutual_shortage_gives_up_one_request_and_the_other_runs_on() {
    // Eight blocks of four positions; each request reaches 5 + 20 positions, seven blocks, and
    // the two are short together once they fill the eight.
    let mut harness = Deployment::tokens().kv_units(8).build();
    let mut low = token(1, 5, 20);
    low.priority = 1;
    let low = harness.submit(low);
    let mut high = token(2, 5, 20);
    high.prompt_token_ids = (101..=105).collect();
    let high = harness.submit(high);
    harness.settle(800);

    for id in [low, high] {
        assert!(
            harness.finished_with(id, FinishReason::MaxTokens),
            "{}",
            harness.summary()
        );
        assert_eq!(harness.tokens(id).len(), 20);
    }
    // A request that computes its record again after it decoded was preempted.
    let restarted = |id| {
        let functions: Vec<String> = harness
            .batches_of(id)
            .iter()
            .map(|batch| batch.function.to_string())
            .collect();
        let first_decode = functions.iter().position(|function| function == "decode");
        first_decode.is_some_and(|first| functions[first..].iter().any(|f| f == "prefill"))
    };
    assert!(restarted(low), "the priority-1 request gave way");
    assert!(!restarted(high), "the priority-0 request ran on");
    assert_eq!(resumed(&mut harness), 1);
}

/// Multiple running requests that cross a block boundary together into an arena filled with
/// unheld published blocks credit the blocks the first shortage reclaims across the other
/// concurrent shortages from that step: they do not each drain another reserve wave, they do not
/// preempt a running request while unheld blocks cover their lack, and the reclaimed keys leave in
/// batched `Evict` requests rather than one `Evict` per block.
#[test]
fn concurrent_shortages_over_unheld_blocks_evict_once_in_batch_without_preempting() {
    // 80 blocks of four positions: eight ended requests of 7 blocks each leave 56 unheld blocks
    // (24 free). Eight running requests of prompt length 5 (2 blocks each = 16 blocks initially)
    // grow across their 3rd block together (24 blocks total -> 0 free), then cross their 4th block
    // together on the same batched `Grow` -> all eight are short together while 56 unheld blocks
    // exist! With step_reserve = 64/4 + 1*8 = 24 blocks, one relief evicts 25 blocks (plenty for
    // all 8 requests' +1 block each). Without crediting reclaimed blocks, the 8 concurrent
    // shortages drain all 56 unheld blocks (25 + 25 + 6) and preempt running requests!
    let mut harness = Deployment::tokens().kv_units(80).build();
    fill_with_unheld_blocks(&mut harness, 8);
    assert_eq!(shortages(&harness), 0);

    let mut ids = Vec::new();
    for i in 0..8u32 {
        let mut req = token(100 + u64::from(i), 5, 16);
        req.prompt_token_ids = (0..5).map(|k| 10_000 + i * 100 + k).collect();
        ids.push(harness.submit(req));
    }
    harness.settle(1200);

    for &id in &ids {
        assert!(
            harness.finished_with(id, FinishReason::MaxTokens),
            "{}",
            harness.summary()
        );
        assert_eq!(harness.tokens(id).len(), 16);
    }

    // No running request should be preempted when 56 unheld blocks easily cover the 8 requests.
    assert_eq!(
        resumed(&mut harness),
        0,
        "concurrent shortages over unheld blocks must not preempt running requests: {}",
        harness.summary()
    );

    let evict_requests: Vec<Vec<Key>> = harness
        .taken()
        .into_iter()
        .filter_map(|request| match request {
            Request::Evict { keys } => Some(keys),
            _ => None,
        })
        .collect();
    let total_evicted: usize = evict_requests.iter().map(Vec::len).sum();
    eprintln!(
        "concurrent shortage benchmark: shortages={}, evict_requests={}, total_evicted={}, resumed={}",
        shortages(&harness),
        evict_requests.len(),
        total_evicted,
        resumed(&mut harness),
    );
    assert!(
        total_evicted > 0 && total_evicted < 56,
        "concurrent shortages should reclaim only what the wave needs, not drain all 56 unheld blocks (evicted {total_evicted})"
    );
    assert!(
        evict_requests.len() < total_evicted,
        "reclaimed blocks should be submitted in batched Evict requests, not one per block ({} requests for {} keys)",
        evict_requests.len(),
        total_evicted
    );
}

/// A request preempted before the pool placed its state's live page gives back only what it was
/// granted. The third request maps the prefix the first published (its two blocks and the
/// checkpoint of the overwritten context after them), and its first `Grow`, which would place the
/// live page, is answered `Shortage` while the second request holds the room; it gives way. Every
/// `Release` names positions its owner holds, so the pool accepts each one; every request runs to
/// its end and the pool holds nothing once they have.
#[test]
fn a_request_preempted_before_its_live_page_is_placed_releases_only_what_it_holds() {
    // Eight blocks of four positions per class, shared by an appended and an overwritten context.
    let cache = [
        (ContextDecl::append(), BLOCK),
        (ContextDecl::overwrite(), BLOCK),
    ];
    let mut harness = Deployment::tokens().cache(&cache).kv_units(8).build();
    let cached = harness.submit(token(1, 9, 1));
    harness.settle(100);
    assert!(harness.finished_with(cached, FinishReason::MaxTokens));

    let hogging = harness.submit(token(2, 9, 12));
    let mut mapping = token(3, 10, 4);
    mapping.prompt_token_ids = prompt(1, 9);
    mapping.prompt_token_ids.extend(prompt(3, 1));
    let mapping = harness.submit(mapping);
    harness.settle(600);

    let refused: Vec<_> = harness
        .responses()
        .into_iter()
        .filter(|(request, completion)| {
            matches!(request, Request::Release { .. })
                && matches!(completion, Completion::Refused { .. })
        })
        .collect();
    assert!(refused.is_empty(), "{refused:?}");
    assert!(shortages(&harness) > 0, "{}", harness.summary());
    assert!(resumed(&mut harness) > 0, "a request gave way");
    for (id, tokens) in [(hogging, 12), (mapping, 4)] {
        assert!(
            harness.finished_with(id, FinishReason::MaxTokens),
            "{}",
            harness.summary()
        );
        assert_eq!(harness.tokens(id).len(), tokens);
    }
    assert_eq!(harness.held(), 0);
    assert!(harness.failure().is_none());
}

/// A request preempted after its admission mapped a cached prefix, before any batch of it ran,
/// restores no checkpoint it gave back. Its map pinned the checkpoint of the overwritten context
/// the prefix ends at, which its first batch would restore; its first `Grow` is answered
/// `Shortage` and it gives way, releasing that checkpoint with its other cells. When it resumes,
/// every batch restores only a checkpoint its slot holds (the fake executor checks each), and
/// every request runs to its end with the pool holding nothing afterwards.
#[test]
fn a_request_preempted_before_its_first_batch_restores_no_checkpoint_it_gave_back() {
    // Ten blocks of four positions per class, shared by an appended and an overwritten context.
    let cache = [
        (ContextDecl::append(), BLOCK),
        (ContextDecl::overwrite(), BLOCK),
    ];
    let mut harness = Deployment::tokens().cache(&cache).kv_units(10).build();
    let cached = harness.submit(token(1, 9, 1));
    harness.settle(100);
    assert!(harness.finished_with(cached, FinishReason::MaxTokens));

    let hogging = harness.submit(token(2, 9, 12));
    let mut mapping = token(3, 13, 4);
    mapping.prompt_token_ids = prompt(1, 9);
    mapping.prompt_token_ids.extend(prompt(3, 4));
    let mapping = harness.submit(mapping);
    harness.settle(600);

    assert!(resumed(&mut harness) > 0, "a request gave way");
    for (id, tokens) in [(hogging, 12), (mapping, 4)] {
        assert!(
            harness.finished_with(id, FinishReason::MaxTokens),
            "{}",
            harness.summary()
        );
        assert_eq!(harness.tokens(id).len(), tokens);
    }
    assert_eq!(harness.held(), 0);
}

/// Concurrent requests sharing a prefix while commits, admission-map pins, and shortages overlap
/// on a tight hybrid (appended + overwritten) arena: preemption never releases unsubmitted or
/// in-flight pinned positions, so the pool refuses no `Release` (`Cause::Position`), every
/// request runs to its end, and no pages leak.
#[test]
fn preemption_during_concurrent_shared_prefix_mapping_causes_no_refused_releases() {
    let cache = [
        (ContextDecl::append(), BLOCK),
        (ContextDecl::overwrite(), BLOCK),
    ];
    let mut harness = Deployment::tokens()
        .cache(&cache)
        .kv_units(12)
        .slots(6)
        .queue_depth(2)
        .build();

    // First wave seeds a shared prefix and generates sustained memory pressure.
    let seed = harness.submit(token(1, 13, 12));
    let hog = harness.submit(token(2, 13, 12));
    harness.step();
    harness.step();

    // Submit concurrent readers of the prefix while commits and grows are in flight.
    let mut readers = Vec::new();
    for seq in 3..=6u64 {
        let mut req = token(seq, 17, 6);
        req.prompt_token_ids = prompt(1, 13);
        req.prompt_token_ids.extend(prompt(seq, 4));
        readers.push(harness.submit(req));
        harness.step();
    }

    harness.settle(4000);

    assert_eq!(refused_releases(&harness), Vec::<String>::new());
    assert_eq!(harness.failure(), None);
    assert!(shortages(&harness) > 0, "{}", harness.summary());
    assert!(resumed(&mut harness) > 0, "{}", harness.summary());
    for (id, expected) in [(seed, 12), (hog, 12)]
        .into_iter()
        .chain(readers.into_iter().map(|id| (id, 6)))
    {
        assert!(
            harness.finished_with(id, FinishReason::MaxTokens),
            "{}",
            harness.summary()
        );
        assert_eq!(harness.tokens(id).len(), expected);
    }
    assert_eq!(harness.held(), 0);
}

/// In dual-arena mode (`[rw, ro]`), committed cached blocks live in `ro`, not `rw`. When
/// concurrent running requests exhaust `rw`, shortage relief must preempt an `rw` holder instead
/// of evicting unheld cached blocks from `ro` (which frees zero `rw` room and would otherwise
/// destroy `ro`'s prefix cache while failing to relieve `rw`).
#[test]
fn dual_arena_rw_shortage_preempts_rw_without_evicting_ro_prefix_cache() {
    let mut harness = Deployment::tokens()
        .kv_units(8)
        .dual_arena(16)
        .kv_limit(24)
        .batch(4, 8)
        .chunk(4)
        .build();

    // Populate `ro` with 6 unheld cached blocks (24 prompt tokens) from a completed request.
    let seed = harness.submit(token(1, 24, 1));
    harness.settle(200);
    assert!(
        harness.finished_with(seed, FinishReason::MaxTokens),
        "{}",
        harness.summary()
    );
    assert!(evicted(&harness).is_empty(), "{}", harness.summary());

    // Two concurrent requests whose pages stay in `rw` (`cache.write = false`, so they do not
    // publish to `ro`), needing 6 + 6 = 12 blocks in `rw` (exceeding `rw`'s 8 units) while
    // `seed`'s 6 unheld cached blocks sit in `ro`.
    let mut a = token(2, 20, 4);
    a.cache.write = false;
    let mut b = token(3, 20, 4);
    b.cache.write = false;
    let req_a = harness.submit(a);
    let req_b = harness.submit(b);
    harness.settle(800);

    assert_eq!(harness.failure(), None);
    assert!(shortages(&harness) > 0, "{}", harness.summary());
    assert!(resumed(&mut harness) > 0, "{}", harness.summary());
    for id in [req_a, req_b] {
        assert!(
            harness.finished_with(id, FinishReason::MaxTokens),
            "{}",
            harness.summary()
        );
        assert_eq!(harness.tokens(id).len(), 4);
    }
    assert!(
        evicted(&harness).is_empty(),
        "rw shortage must not evict ro prefix cache blocks: {:?}",
        evicted(&harness)
    );
    assert_eq!(harness.held(), 0);
}

/// In dual-arena mode (`[rw, ro]`) for a hybrid model mixing large overwritten state pages (such
/// as Flash-Next's GDN state) with small appended and overwritten contexts (KV, MTP, ring states),
/// filling `ro` with superseded decode checkpoints of the large state class must evict only the
/// large state class on publish pressure, preserving the smaller contexts' shared prefix cache
/// blocks so a follow-up request sharing the earlier prompt hits the entire cached prefix.
#[test]
fn dual_arena_mixed_hybrid_publish_eviction_preserves_small_context_prefix_cache() {
    let hybrid = [
        (ContextDecl::append(), BLOCK),    // kv
        (ContextDecl::overwrite(), BLOCK), // gdn (large state)
        (ContextDecl::overwrite(), BLOCK), // ple
        (ContextDecl::overwrite(), BLOCK), // ring
        (ContextDecl::append(), BLOCK),    // mtp
        (ContextDecl::overwrite(), BLOCK), // mtp_ring (tiny state)
    ];
    // 1,536x size ratio between GDN (3 MiB, one 4 MiB cell per checkpoint) and mtp_ring (2 KiB).
    let shapes = [64 << 10, 3 << 20, 32 << 10, 8 << 10, 16 << 10, 2 << 10];
    // `rw` = 32 slabs (64 MiB), `ro` = 40 slabs (80 MiB = 20 cells of 4 MiB), `free_pool == 0`.
    // The 5 small classes take 5 cells, leaving 15 cells for 3 MiB GDN checkpoints: room for
    // `seed`'s prompt checkpoint (1) + 4 decode prompt checkpoints (4) + 4 concurrent step
    // checkpoints (4) = 9 non-superseded cells, while 4 x 7 = 28 superseded decode checkpoints
    // overflow `ro` and force repeated GDN publish eviction.
    let mut harness = Deployment::tokens()
        .cache(&hybrid)
        .shapes(&shapes)
        .kv_units(32)
        .dual_arena(40)
        .kv_limit(72)
        .batch(8, 32)
        .chunk(16)
        .build();
    let rw = harness.region("kv-0");
    let ro = harness.region("kv-0-ro");
    harness.apply(engine::scheduler::Message::PoolCapacity(rw, 72, 1));

    // Seed a 16-token shared prefix (4 blocks across all 6 contexts) and let its publish into `ro`
    // settle completely.
    let shared_prefix = prompt(50, 16);
    let mut seed = token(1, 16, 1);
    seed.prompt_token_ids = shared_prefix.clone();
    let seed = harness.submit(seed);
    harness.settle(400);
    assert!(
        harness.finished_with(seed, FinishReason::MaxTokens),
        "{}",
        harness.summary()
    );
    harness.run(12);

    // Burst concurrent decodes whose large overwritten checkpoints overflow `ro`'s 20 cells,
    // exercising both `refill_immutable` and reactive `relieve_immutable_publish` while
    // `free_pool == 0`.
    let burst_start = harness.outputs().len();
    let decodes: Vec<_> = (10..14u64)
        .map(|seq| harness.submit(token(seq, 4, 32)))
        .collect();
    harness.settle(2000);
    for id in decodes {
        assert!(
            harness.finished_with(id, FinishReason::MaxTokens),
            "decode {id:?} failed: {:?}",
            harness.terminal(id)
        );
    }
    assert!(
        !evicted(&harness).is_empty(),
        "expected GDN eviction pressure in ro: {}",
        harness.summary()
    );

    // A follow-up request extending the earlier 16-token shared prefix must still hit all 16
    // cached prefix tokens across every context class (prefill starts at position 16, never 0).
    let mut probe = token(99, 20, 1);
    probe.prompt_token_ids = shared_prefix.into_iter().chain(prompt(70, 4)).collect();
    let probe = harness.submit(probe);
    harness.settle(400);
    assert!(
        harness.finished_with(probe, FinishReason::MaxTokens),
        "{}",
        harness.summary()
    );
    let first_written = harness
        .batches()
        .into_iter()
        .find(|batch| batch.function == "prefill" && batch.requests.contains(&probe))
        .and_then(|batch| row_positions(&batch, probe).first().copied());
    assert_eq!(
        first_written,
        Some(16),
        "small-context prefix blocks must survive large-state publish eviction: {}",
        harness.summary()
    );

    // `ro` recycled unheld large-state checkpoints in place without stealing from `rw`.
    let rw_to_ro_expands: Vec<_> = harness.outputs()[burst_start..]
        .iter()
        .filter(|out| {
            matches!(
                out,
                engine::scheduler::Output::ExpandArena { target, donor, .. }
                    if *target == ro && *donor == rw
            )
        })
        .collect();
    assert!(
        rw_to_ro_expands.is_empty(),
        "ro with unheld large-state blocks must not steal from rw: {rw_to_ro_expands:?}"
    );
    assert_eq!(harness.held(), 0);
}

/// When a request finishes and releases its full block range together, tail blocks must enter the
/// oldest end of the LRU eviction queue ahead of earlier prefix blocks so partial eviction removes
/// the decode tail rather than block 0 (which would invalidate the entire prefix hash chain).
#[test]
fn releasing_a_request_evicts_tail_blocks_before_prefix_root_block_zero() {
    // 10 KV units (blocks of 4 tokens). Request 1 computes 24 + 16 = 40 positions (generating 17
    // tokens: 6 prompt blocks plus 4 decode blocks), filling all 10 blocks and releasing 0..10
    // together on completion.
    let mut harness = Deployment::tokens()
        .kv_units(10)
        .batch(4, 32)
        .chunk(32)
        .build();
    let shared_prefix = prompt(100, 24);
    let mut first = token(1, 24, 17);
    first.prompt_token_ids = shared_prefix.clone();
    let first = harness.submit(first);
    harness.settle(600);
    assert!(
        harness.finished_with(first, FinishReason::MaxTokens),
        "{}",
        harness.summary()
    );
    let first_committed = harness.committed(harness.owner(first, A).unwrap());
    assert_eq!(first_committed.len(), 10, "{}", harness.summary());

    // A short distinct request (2 prompt blocks + 1 decode block) forces partial eviction of 3..4
    // blocks out of request 1's 10 blocks.
    let pressure = harness.submit(token(2, 8, 4));
    harness.settle(400);
    assert!(
        harness.finished_with(pressure, FinishReason::MaxTokens),
        "{}",
        harness.summary()
    );
    let victims = evicted(&harness);
    assert!(
        !victims.is_empty() && victims.len() < 7,
        "expected partial eviction of 1..6 blocks, got {}: {}",
        victims.len(),
        harness.summary()
    );
    assert!(
        !victims.contains(&first_committed[0]),
        "prefix root block 0 must not be evicted before tail blocks; evicted={victims:?} committed={first_committed:?}"
    );

    // A follow-up request sharing the first 12 tokens (blocks 0..3) must still hit the prefix
    // cache instead of recomputing from position 0.
    let mut probe = token(3, 16, 1);
    probe.prompt_token_ids = shared_prefix[..12]
        .iter()
        .copied()
        .chain(prompt(200, 4))
        .collect();
    let probe = harness.submit(probe);
    harness.settle(400);
    assert!(
        harness.finished_with(probe, FinishReason::MaxTokens),
        "{}",
        harness.summary()
    );
    let first_written = harness
        .batches()
        .into_iter()
        .find(|batch| batch.function == "prefill" && batch.requests.contains(&probe))
        .and_then(|batch| row_positions(&batch, probe).first().copied());
    assert_eq!(
        first_written,
        Some(12),
        "prefix root blocks 0..3 must remain cached after tail eviction: {}",
        harness.summary()
    );
}

/// A model whose recurrent state's page takes a cell of its own while its keys and values share
/// one: two requests that each fit the arena alone but whose state pages do not fit together.
/// When one request's step finds no cell for its state page while the appended blocks' run
/// still holds vacant slots, the request that gives way stays preempted until a state page's
/// cell is free again, rather than resume at once, fall short of the same page size and give
/// way again: the running request commits every step meanwhile, both requests run to their
/// end, and the preemptions stay few.
#[test]
fn a_request_preempted_for_a_full_page_size_resumes_only_once_that_size_has_room() {
    let recurrent = [
        (ContextDecl::append(), BLOCK),
        (ContextDecl::overwrite(), BLOCK),
    ];
    // Pages of 64 KiB and 3 MiB: cells of 4 MiB, each holding one state page or 64 blocks.
    // Ten slabs of 2 MiB are five cells: one request's live state, the checkpoints of its
    // committed and in-flight steps and its blocks fill four of them, so two requests do
    // not fit together.
    let (kv, state) = (64 << 10, 3 << 20);
    let mut harness = Deployment::tokens()
        .cache(&recurrent)
        .shapes(&[kv, state])
        .kv_units(10)
        .build();
    let ids: Vec<_> = (1..=2u64)
        .map(|id| {
            let mut request = token(id, 8, 40);
            request.prompt_token_ids = prompt(100 * id, 8);
            harness.submit(request)
        })
        .collect();
    harness.run_until(3000, |harness| {
        ids.iter().all(|id| harness.terminal(*id).is_some())
    });

    for id in &ids {
        assert!(
            harness.finished_with(*id, FinishReason::MaxTokens),
            "{}",
            harness.summary()
        );
        assert_eq!(harness.tokens(*id).len(), 40);
    }
    let preempted = resumed(&mut harness);
    assert!(
        preempted <= ids.len(),
        "{preempted} preemptions, {} shortages: {}",
        shortages(&harness),
        harness.summary()
    );
}

/// A model whose recurrent state's page takes a cell of its own, on an arena of four cells: a
/// request holds its live state, the checkpoint it keeps and one checkpoint per step in flight,
/// one cell each, beside a cell of blocks, which the arena cannot place together even empty. The
/// request is refused when it arrives, as one no cache can hold, rather than admitted and ended
/// at its first shortage.
#[test]
fn a_request_whose_pages_no_empty_arena_places_is_refused_at_admission() {
    let recurrent = [
        (ContextDecl::append(), BLOCK),
        (ContextDecl::overwrite(), BLOCK),
    ];
    let (kv, state) = (64 << 10, 3 << 20);
    let mut harness = Deployment::tokens()
        .cache(&recurrent)
        .shapes(&[kv, state])
        .kv_units(8)
        .build();
    let mut request = token(1, 8, 40);
    request.prompt_token_ids = prompt(100, 8);
    let id = harness.submit(request);
    harness.run_until(100, |harness| harness.terminal(id).is_some());

    assert!(
        harness.rejected_for_capacity(id),
        "{:?}",
        harness.events(id)
    );
}

/// Two requests of a model whose recurrent state's page takes a cell of its own, on an arena of
/// five cells: either one's prompt fits there alone, but not both requests together, and
/// neither one's record once it decoded far past the blocks one cell holds. Once one of them
/// gives way, the other is the only request holding pages on its group, and when it outgrows
/// the cache it ends at the cache's capacity, as a request alone does, instead of waiting for
/// pages the preempted request does not hold; the preempted request then resumes and ends the
/// same way. Neither waits without end.
#[test]
fn a_request_the_whole_cache_cannot_hold_ends_while_another_is_preempted() {
    let recurrent = [
        (ContextDecl::append(), BLOCK),
        (ContextDecl::overwrite(), BLOCK),
    ];
    let (kv, state) = (1 << 20, 3 << 20);
    let mut harness = Deployment::tokens()
        .cache(&recurrent)
        .shapes(&[kv, state])
        .kv_units(10)
        .build();
    let ids: Vec<_> = (1..=2u64)
        .map(|id| {
            let mut request = token(id, 8, 40);
            request.prompt_token_ids = prompt(100 * id, 8);
            harness.submit(request)
        })
        .collect();
    harness.run_until(3000, |harness| {
        ids.iter().all(|id| harness.terminal(*id).is_some())
    });

    for &id in &ids {
        assert!(
            harness.finished_with(id, FinishReason::CacheCapacity),
            "{:?}",
            harness.terminal(id)
        );
    }
}

/// Decoding requests that together outgrow the cache: each fits alone, but their blocks fill
/// the arena long before they end. A request that gives way stays preempted while the requests
/// still running grow into the room its pages gave back, rather than resume into that room at
/// once and give way again at the next block another request starts: every request runs to its
/// end, and no request is preempted more than a few times.
#[test]
fn decoding_requests_that_outgrow_the_cache_do_not_trade_its_room_back_and_forth() {
    let mut harness = Deployment::tokens().kv_units(40).build();
    let ids: Vec<_> = (1..=8u64)
        .map(|id| {
            let mut request = token(id, 8, 56);
            request.prompt_token_ids = prompt(100 * id, 8);
            harness.submit(request)
        })
        .collect();
    harness.run_until(20000, |harness| {
        ids.iter().all(|id| harness.terminal(*id).is_some())
    });

    for id in &ids {
        assert!(
            harness.finished_with(*id, FinishReason::MaxTokens),
            "{}",
            harness.summary()
        );
    }
    let preempted = resumed(&mut harness);
    assert!(
        preempted <= 2 * ids.len(),
        "{preempted} preemptions, {} shortages: {}",
        shortages(&harness),
        harness.summary()
    );
}

/// A dual arena (`[rw, ro]`) for a model whose recurrent state's page takes a cell of its own,
/// with requests that publish nothing (`cache.write = false`), so every page they hold stays in
/// `rw`, as a generation update's trial keeps its blocks there. Their blocks and live state
/// pages outgrow `rw`'s five cells while `ro`'s twenty stand empty. A request that gives way for
/// a state page stays preempted until `rw` holds a cell for it again, rather than resume on
/// `ro`'s room, which no `Grow` of it places a page in, fall short of the same page at its first
/// step and give way again: every request runs to its end, and the preemptions stay few.
#[test]
fn a_request_preempted_in_a_full_writable_arena_waits_for_its_room_rather_than_the_read_only_half()
{
    let recurrent = [
        (ContextDecl::append(), BLOCK),
        (ContextDecl::overwrite(), BLOCK),
    ];
    // Pages of 64 KiB and 3 MiB: cells of 4 MiB, each holding one state page or 64 blocks. Each
    // request holds its live state page, a cell each, and 27 blocks: four of them fill `rw`'s
    // five cells once their blocks pass the 64 one cell holds.
    let (kv, state) = (64 << 10, 3 << 20);
    let mut harness = Deployment::tokens()
        .cache(&recurrent)
        .shapes(&[kv, state])
        .kv_units(10)
        .dual_arena(40)
        .kv_limit(50)
        .build();
    let ids: Vec<_> = (1..=4u64)
        .map(|id| {
            let mut request = token(id, 8, 100);
            request.prompt_token_ids = prompt(100 * id, 8);
            request.cache.write = false;
            harness.submit(request)
        })
        .collect();
    harness.run_until(5000, |harness| {
        ids.iter().all(|id| harness.terminal(*id).is_some())
    });

    for id in &ids {
        assert!(
            harness.finished_with(*id, FinishReason::MaxTokens),
            "{}",
            harness.summary()
        );
        assert_eq!(harness.tokens(*id).len(), 100);
    }
    let preempted = resumed(&mut harness);
    assert!(
        preempted <= ids.len(),
        "{preempted} preemptions, {} shortages: {}",
        shortages(&harness),
        harness.summary()
    );
}

/// Requests of a model whose recurrent state's page takes a cell of its own, preempted together,
/// resume one after another when the room holds the state pages of one of them: a request
/// resumed earlier in a decision holds no live page or checkpoint yet (its preemption gave them
/// back, and its first step places them anew), so a request resumed beside it would need the
/// same cells. Six requests on nine cells, where one request's live state, the checkpoint it
/// keeps and one per step in flight take four cells and its blocks two once it decoded: two
/// requests do not fit together. Resumed together into one request's room, two fall short at
/// their first steps and give way again; resumed one at a time, each runs to its end, giving
/// way at most once.
#[test]
fn requests_of_a_recurrent_model_preempted_together_resume_one_at_a_time() {
    let recurrent = [
        (ContextDecl::append(), BLOCK),
        (ContextDecl::overwrite(), BLOCK),
    ];
    // Pages of 512 KiB and 3 MiB: cells of 4 MiB, each holding one state page or 8 blocks.
    // Eighteen slabs of 2 MiB are nine cells.
    let (kv, state) = (512 << 10, 3 << 20);
    let mut harness = Deployment::tokens()
        .cache(&recurrent)
        .shapes(&[kv, state])
        .kv_units(18)
        .build();
    let ids: Vec<_> = (1..=6u64)
        .map(|id| {
            let mut request = token(id, 8, 40);
            request.prompt_token_ids = prompt(100 * id, 8);
            harness.submit(request)
        })
        .collect();
    harness.run_until(5000, |harness| {
        ids.iter().all(|id| harness.terminal(*id).is_some())
    });

    for id in &ids {
        assert!(
            harness.finished_with(*id, FinishReason::MaxTokens),
            "{}",
            harness.summary()
        );
        assert_eq!(harness.tokens(*id).len(), 40);
    }
    let preempted = resumed(&mut harness);
    assert!(
        preempted <= ids.len(),
        "{preempted} preemptions, {} shortages: {}",
        shortages(&harness),
        harness.summary()
    );
}

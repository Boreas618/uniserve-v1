//! Shortage (SD §8.1): what a request whose pages find no room does, and what it takes from the
//! cache (SD §3.6; BP: `Grow` answered `Shortage`).
//!
//! The buffer pool answers a `Grow` whose pages the queue pair's allocator finds no room for,
//! even after migrating, with `Shortage`: nothing of it is held, its step is dropped and the
//! request stays ready with the positions the model stated. The scheduler then lends the
//! schedule's `preempt` the shared blocks it published, and evicts by key each one it names that
//! no request of the group holds, so that the request's next `Grow` finds their room; no request
//! ends for it. The reports count the blocks evicted (SD §7.5). When the blocks do not cover the
//! shortage, the running requests the schedule names give way: each is preempted, giving back
//! every page it holds, and resumed once its group has room for its record, which it computes
//! again before it samples on.

use proto::request::FinishReason;
use storage::Key;
use storage::runtime::{Completion, Request};

use crate::harness::{A, Deployment, Harness, token};

/// The keys of every `Evict` the buffer pool took, in order.
fn evicted(harness: &Harness) -> Vec<Key> {
    let taken = harness.taken().into_iter();
    let evicts = taken.filter_map(|request| match request {
        Request::Evict { keys } => Some(keys),
        _ => None,
    });
    evicts.flatten().collect()
}

/// A request that grows past the free pages of its arena is answered `Shortage`, and the blocks
/// an ended request published, which no request holds, give way: the scheduler evicts them by
/// key, and the short request grows into their room and runs to its end; the request that
/// published them ended as it would have, and the reports count the blocks evicted.
#[test]
fn a_shortage_evicts_published_blocks_no_request_holds_and_the_request_runs_on() {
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
    let short = harness.responses().into_iter().any(|response| {
        matches!(
            response,
            (Request::Grow { .. }, Completion::Shortage { .. })
        )
    });
    assert!(short, "its pages found no room");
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
        assert!(harness.finished_with(id, FinishReason::MaxTokens), "{}", harness.summary());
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

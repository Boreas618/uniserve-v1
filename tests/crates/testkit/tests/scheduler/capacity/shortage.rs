//! Shortage (SD §8.1): what a request whose pages find no room does, and what it takes from the
//! cache (SD §3.6; BP: `Grow` answered `Shortage`).
//!
//! The buffer pool answers a `Grow` whose pages the queue pair's allocator finds no room for,
//! even after migrating, with `Shortage`: nothing of it is held, its step is dropped and the
//! request stays ready with the positions the model stated. The scheduler then lends the
//! schedule's `preempt` the shared blocks it published, and evicts by key each one it names that
//! no request of the group holds, so that the request's next `Grow` finds their room; no request
//! ends for it. The reports count the blocks evicted (SD §7.5).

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

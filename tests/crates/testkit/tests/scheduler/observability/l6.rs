//! L6 (SD §10; the architecture documentation): the scheduler over a buffer pool whose completions
//! are delayed and reordered. Every request ends, with every token it may generate.
//!
//! Each case runs a mixed load of token requests of several lengths under one pace of the buffer
//! pool, on two groups that prefill in chunks beside the decodes, with or without speculation.
//! Every step of every case also checks the scheduler's side of A1 to A4 (the harness's step).

use std::collections::HashSet;

use proto::request::{Event, FinishReason, RequestId};
use storage::runtime::Completion;

use crate::harness::{Deployment, Harness, token};

/// How the buffer pool paces its completions.
#[derive(Clone, Copy, Debug)]
enum Pace {
    /// Every completion is written this many steps after the buffer pool produced it.
    Delayed(u64),
    /// Completions are held over windows of this many steps, then written in reverse.
    Reordered(u64),
}

/// The load: token requests of several prompt and output lengths, each with the tokens it may
/// generate.
const TOKENS: [(u64, u32, usize); 5] =
    [(1, 5, 3), (2, 17, 12), (3, 40, 24), (4, 9, 30), (5, 3, 16)];

/// The steps a case may take: far more than the load needs at any pace.
const STEPS: u64 = 2_000;

/// A run's harness and the requests of its load.
struct Run {
    harness: Harness,
    ids: Vec<RequestId>,
}

/// The deployment the load runs on: two groups that prefill in chunks of 8 tokens in steps of
/// 32, speculating `drafts` drafts per verification when it is above zero.
fn deployment(drafts: u32) -> Deployment {
    let deployment = Deployment::tokens().copies(2).batch(8, 32).chunk(8);
    match drafts {
        0 => deployment,
        drafts => deployment.speculative(drafts),
    }
}

/// Submits the load on `deployment` and steps under `pace` until every request ended and the
/// buffer pool holds nothing of any of them.
fn run(deployment: Deployment, pace: Pace) -> Run {
    let mut harness = deployment.build();
    match pace {
        Pace::Delayed(steps) => harness.pool.delay(steps),
        Pace::Reordered(steps) => harness.reorder(Some(steps)),
    }

    let ids: Vec<RequestId> = TOKENS
        .iter()
        .map(|&(id, prompt, max)| harness.submit(token(id, prompt, max)))
        .collect();
    for _ in 0..STEPS {
        let ended = ids.iter().all(|id| harness.terminal(*id).is_some());
        if ended && harness.held() == 0 {
            break;
        }
        harness.step();
    }
    harness.settle(1);
    Run { harness, ids }
}

/// What every pace must show: every request ended by its own end, with every token it may
/// generate sent once, and gave back everything it held; the buffer pool responded to every
/// request it took once and refused none; the scheduler did not fail.
fn ended(mut run: Run) {
    assert_eq!(run.harness.held(), 0);
    let harness = &run.harness;
    assert_eq!(harness.failure(), None);

    for (id, (_, _, max)) in run.ids.iter().zip(TOKENS) {
        let events = harness.events(*id);
        let Some(Event::Finished {
            reason,
            completion_tokens,
            ..
        }) = events.last()
        else {
            panic!("request {} did not finish: {events:?}", id.0);
        };
        assert_eq!(*reason, FinishReason::MaxTokens, "{events:?}");
        assert_eq!(*completion_tokens, max);
        assert_eq!(harness.tokens(*id).len(), max);
        assert!(matches!(events.first(), Some(Event::Scheduled { .. })));
    }

    // Every completion of a request (number 0 states the pool's own questions, moves and freed
    // places) responded to a request it took, once.
    let responded: Vec<u64> = harness
        .pool
        .completions()
        .iter()
        .map(|(_, id, _)| id.0)
        .filter(|id| *id != 0)
        .collect();
    let unique: HashSet<u64> = responded.iter().copied().collect();
    assert_eq!(unique.len(), responded.len());
    let refused = harness
        .responses()
        .into_iter()
        .filter(|(_, completion)| matches!(completion, Completion::Refused { .. }))
        .count();
    assert_eq!(refused, 0);
}

#[test]
fn delayed_completions_end_every_request() {
    ended(run(deployment(0), Pace::Delayed(6)));
}

#[test]
fn reordered_completions_end_every_request() {
    ended(run(deployment(0), Pace::Reordered(5)));
}

#[test]
fn delayed_completions_under_speculation_end_every_request() {
    ended(run(deployment(2), Pace::Delayed(6)));
}

#[test]
fn reordered_completions_under_speculation_end_every_request() {
    ended(run(deployment(2), Pace::Reordered(5)));
}

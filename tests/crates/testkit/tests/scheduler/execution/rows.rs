//! The rows of a step: while its group has room for every running request, each decode step
//! carries every one of them, whatever blocks their steps grow into, as plain decodes and as
//! speculative verifications. A step's growth is asked of the buffer pool for all its rows at
//! once, so no row waits for the placements of the others in turn and none is left to a later
//! step. A growth the pool refuses for one row's sake ends that row's request alone: the step's
//! other rows are placed and run.

use proto::request::FinishReason;
use storage::runtime::{Cause, Request};

use crate::harness::{Deployment, token};

/// Requests of one length, submitted together into a group with a slot and a row for each.
const REQUESTS: u64 = 64;

/// The tokens each request generates: its first from the prefill, the rest from decode steps.
const GENERATED: usize = 48;

/// Serves [`REQUESTS`] requests of 8 prompt tokens and [`GENERATED`] tokens on `deployment`,
/// with a slot and a batch row for each, and returns the rows of each decode batch in order.
fn decode_rows(deployment: Deployment) -> Vec<usize> {
    let mut harness = deployment
        .batch(REQUESTS as u32, 512)
        .slots(REQUESTS as u32)
        .kv_units(8192)
        .build();
    let ids: Vec<_> = (1..=REQUESTS)
        .map(|id| harness.submit(token(id, 8, GENERATED)))
        .collect();
    harness.run_until(5000, |harness| {
        ids.iter().all(|id| harness.terminal(*id).is_some())
    });

    for id in &ids {
        assert!(harness.finished_with(*id, FinishReason::MaxTokens));
        assert_eq!(harness.tokens(*id).len(), GENERATED);
    }
    assert_eq!(harness.failure(), None);
    harness
        .batches()
        .iter()
        .filter(|batch| batch.function != "prefill")
        .map(|batch| batch.requests.len())
        .collect()
}

/// Blocks of 4 tokens: every decode step of every request grows into a block of its own.
#[test]
fn every_running_request_decodes_in_each_step() {
    let rows = decode_rows(Deployment::tokens());

    assert_eq!(
        rows.len(),
        GENERATED - 1,
        "one decode step per token: {rows:?}"
    );
    assert!(
        rows.iter().all(|&count| count == REQUESTS as usize),
        "a decode step left running requests out: {rows:?}"
    );
}

/// Three drafts per step: each verification commits the accepted drafts and one token, and the
/// steps of every request run together.
#[test]
fn every_running_request_verifies_in_each_step() {
    let rows = decode_rows(Deployment::tokens().speculative(3).verifying());

    assert!(!rows.is_empty());
    assert!(
        rows.iter().all(|&count| count == REQUESTS as usize),
        "a verification step left running requests out: {rows:?}"
    );
}

/// The pool refuses every growth that reaches position 16, which only the request of the
/// 16-token prompt does: its request ends without a token, and the requests whose rows grew in
/// the same step run to their end.
#[test]
fn a_growth_refused_for_one_row_ends_that_request_alone() {
    let mut harness = Deployment::tokens().build();
    harness.pool.refuse(|request| match request {
        Request::Grow { items, .. }
            if items
                .iter()
                .any(|(_, reaches)| reaches.iter().any(|&(_, through)| through >= 16)) =>
        {
            Some(Cause::Position)
        }
        _ => None,
    });
    let refused = harness.submit(token(1, 16, 4));
    let others: Vec<_> = (2..=4).map(|id| harness.submit(token(id, 8, 4))).collect();
    harness.run_until(500, |harness| {
        std::iter::once(&refused)
            .chain(&others)
            .all(|id| harness.terminal(*id).is_some())
    });

    assert!(!harness.finished_with(refused, FinishReason::MaxTokens));
    assert!(harness.tokens(refused).is_empty());
    for id in &others {
        assert!(harness.finished_with(*id, FinishReason::MaxTokens));
        assert_eq!(harness.tokens(*id).len(), 4);
    }
    assert_eq!(harness.failure(), None);
}

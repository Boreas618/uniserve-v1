//! Groups (SD §8.1): a request's home among the worker groups of a deployment (SD §3.5; §4.2
//! "Owners of the classes").
//!
//! A request reaches the serving machine on the token group that holds the fewest requests below
//! its slots (the first on a tie), which is its home: it is attached there by an owner of its
//! own, and every step of it runs there. A group that serves no token function is no request's
//! home.

use proto::request::RequestId;
use storage::runtime::{GroupId, Request};

use crate::harness::{A, B, Deployment, Harness, token};

/// The groups the batches of request `id` ran on, each once, in order.
fn groups_of(harness: &Harness, id: RequestId) -> Vec<GroupId> {
    let mut groups: Vec<GroupId> = harness
        .batches_of(id)
        .iter()
        .map(|batch| batch.group)
        .collect();
    groups.dedup();
    groups
}

/// On two groups that serve every function alike, the first request goes to the first group, the
/// second to the other, which holds fewer, and the third to the first again, on the tie; each
/// request's prefill and decodes all run on its home, where it is attached.
#[test]
fn a_request_goes_to_the_group_holding_the_fewest_and_its_steps_stay_there() {
    let mut harness = Deployment::tokens().copies(2).build();
    let ids: Vec<RequestId> = (1..=3).map(|id| harness.submit(token(id, 10, 4))).collect();
    harness.run_until(10, |harness| {
        ids.iter().all(|id| !harness.batches_of(*id).is_empty())
    });
    let owners: Vec<_> = ids
        .iter()
        .map(|id| (harness.owner(*id, A), harness.owner(*id, B)))
        .collect();
    harness.settle(200);

    let homes: Vec<Vec<GroupId>> = ids.iter().map(|id| groups_of(&harness, *id)).collect();
    assert_eq!(homes, [vec![A], vec![B], vec![A]]);
    for ((on_a, on_b), home) in owners.into_iter().zip(&homes) {
        assert_eq!(
            (on_a.is_some(), on_b.is_some()),
            (home[0] == A, home[0] == B)
        );
    }
    for id in ids {
        assert_eq!(harness.tokens(id).len(), 4);
    }
}

/// A group that serves no token function (it encodes images alone) is no request's home: every
/// request runs on the token group, though the encoder group holds none.
#[test]
fn no_request_is_homed_on_a_group_that_serves_no_token_function() {
    let mut harness = Deployment::tokens().encoder().build();
    let ids: Vec<RequestId> = (1..=3).map(|id| harness.submit(token(id, 10, 3))).collect();
    harness.settle(200);
    for id in ids {
        assert_eq!(groups_of(&harness, id), [A]);
        assert_eq!(harness.tokens(id).len(), 3);
    }
}

/// A request the schedule places on another group than its own moves there with every position
/// it holds (`MoveGroup`, `Migrate`): its old owner is lent, a new owner on the other group
/// imports its positions, and its later steps run there, generating the rest of its budget
/// (SD §3.5 "A change of group").
#[test]
fn a_request_the_schedule_places_on_another_group_moves_there_with_its_positions() {
    const MOVED: i32 = -4;
    let mut harness = Deployment::tokens()
        .copies(2)
        .schedule(crate::execution::schedule::ranked())
        .build();
    let mut request = token(1, 10, 6);
    request.priority = MOVED;
    let id = harness.submit(request);
    harness.settle(200);

    assert_eq!(groups_of(&harness, id), [A, B]);
    assert_eq!(harness.tokens(id).len(), 6);
    let taken = harness.taken();
    assert!(
        taken
            .iter()
            .any(|request| matches!(request, Request::Lend { .. }))
    );
    assert!(
        taken
            .iter()
            .any(|request| matches!(request, Request::Import { .. }))
    );
    // The step after the move continues the positions the request computed on its old group.
    let after = harness
        .batches_of(id)
        .into_iter()
        .find(|batch| batch.group == B)
        .unwrap();
    assert!(after.columns.rows.cache_positions[0] >= 10);
}

/// A scheduler whose session opened after another replica's on the same buffer pool names its
/// arenas by the numbers the pool gave its regions, not by their places in its layout: its
/// requests are placed and run to their end (P/D's second replica on one host).
#[test]
fn a_session_opened_beside_another_replica_s_places_and_runs_its_requests() {
    let mut harness = Deployment::tokens().beside_another_replica().build();
    let id = harness.submit(token(1, 10, 4));
    harness.settle(100);
    assert!(
        harness.finished_with(id, proto::request::FinishReason::MaxTokens),
        "{:?}",
        harness.events(id)
    );
    assert_eq!(harness.tokens(id).len(), 4);
}

//! Groups (SD §8.1): a request's phases on the worker groups of a deployment (SD §3.5 `place`;
//! §4.2 "Owners of the classes"; §7.3 "Routes").
//!
//! Each phase a request runs is placed on a group that serves it. A request placed nowhere yet
//! goes where the policy's `place` names, and its later phases follow it to a group that holds
//! it. A request is attached to every group it is
//! placed on by an owner of its own, and a product one group writes and another reads is mapped
//! and stamped by both.

use proto::request::{Event, RejectionKind, RequestId};
use storage::runtime::GroupId;

use crate::harness::{A, B, Deployment, chat_image, token};

/// On two groups that serve every function alike, a request placed nowhere goes where the policy's
/// `place` names, the group with the fewest requests placed (the first on a tie), and its later
/// functions stay on the group that holds it: the first request, a chat request, prefills, encodes
/// its image and decodes on the first group; the second request runs on the other (SD §3.5
/// `place`; the `arrival` policy's `place`).
#[test]
fn a_request_goes_where_the_policy_places_it_and_its_later_phases_follow_it() {
    let mut harness = Deployment::tokens().images().copies(2).build();
    let chat = harness.submit(chat_image(1, 12, 6, 4));
    let other = harness.submit(token(2, 10, 4));
    harness.settle(200);

    let groups = |id: RequestId| {
        let mut placed: Vec<(String, GroupId)> = harness
            .batches_of(id)
            .iter()
            .map(|batch| (batch.function.to_string(), batch.group))
            .collect();
        placed.dedup();
        placed
    };
    let chat_groups = groups(chat);
    assert!(
        chat_groups
            .iter()
            .any(|(function, _)| function == "encode_image"),
        "{chat_groups:?}"
    );
    assert!(
        chat_groups.iter().all(|(_, group)| *group == A),
        "{chat_groups:?}"
    );
    let other_groups = groups(other);
    assert!(
        other_groups.iter().all(|(_, group)| *group == B),
        "{other_groups:?}"
    );
    assert_eq!(harness.tokens(chat).len(), 4);
    assert_eq!(harness.tokens(other).len(), 4);
}

/// No function is placed on a group that does not serve it: on a deployment whose images are
/// encoded by a group of their own, a chat request's encode runs there and its token calls on
/// the token group; on a deployment where no group encodes images, a chat request is rejected
/// at its arrival (SD §3.5 `place`, §7.2 "Validation of a token request").
#[test]
fn no_phase_is_placed_on_a_group_that_does_not_serve_it() {
    let mut harness = Deployment::tokens().encoder().build();
    let id = harness.submit(chat_image(1, 12, 6, 3));
    harness.settle(100);
    assert_eq!(harness.tokens(id).len(), 3);
    for batch in harness.batches_of(id) {
        let expected = if batch.function == "encode_image" {
            B
        } else {
            A
        };
        assert_eq!(batch.group, expected, "{}", batch.function);
    }

    let mut harness = Deployment::tokens().build();
    let id = harness.submit(chat_image(1, 12, 6, 3));
    let events = harness.events(id);
    let [Event::Rejected { kind, .. }] = &events[..] else {
        panic!("{events:?}");
    };
    assert_eq!(*kind, RejectionKind::Invalid);
}

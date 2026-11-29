//! L6 (SD §10; the architecture documentation): the scheduler over a buffer pool whose completions
//! are delayed, reordered and withheld. Every request ends, with every token it may generate; a
//! request whose placement the pool withholds is left out of the steps while the others run.
//!
//! Each case runs a mixed load of token requests of several lengths under one pace of the buffer
//! pool, on two groups that prefill in chunks beside the decodes, with or without speculation,
//! with a chat image request among them in the cases of a deployment that encodes images. Every
//! step of every case also checks the scheduler's side of A1 to A4 (the harness's step).

use std::collections::HashSet;

use proto::request::{Event, FinishReason, RequestId};
use storage::runtime::{Completion, OwnerId, Request};

use crate::harness::{Deployment, Harness, chat_image, token};

/// How the buffer pool paces its completions.
#[derive(Clone, Copy, Debug)]
enum Pace {
    /// Every completion is written this many steps after the buffer pool produced it.
    Delayed(u64),
    /// Completions are held over windows of this many steps, then written in reverse.
    Reordered(u64),
    /// The placements of one running request's `Grow`s are withheld until it has been left out
    /// of the steps while the others ran ([`withhold_placements`]), then released.
    Withheld,
}

/// The load: token requests of several prompt and output lengths, each with the tokens it may
/// generate.
const TOKENS: [(u64, u32, usize); 5] =
    [(1, 5, 3), (2, 17, 12), (3, 40, 24), (4, 9, 30), (5, 3, 16)];

/// The chat image request of the cases with images: its id, its prompt's tokens, its image's
/// rows and the tokens it may generate.
const CHAT: (u64, u32, u32, usize) = (6, 12, 6, 8);

/// The request whose placements are withheld: a long one.
const STARVED: RequestId = RequestId(4);

/// The steps a case may take: far more than the load needs at any pace.
const STEPS: u64 = 2_000;

/// A run's harness and the requests of its load.
struct Run {
    harness: Harness,
    ids: Vec<RequestId>,
}

/// The deployment the load runs on: two groups that prefill in chunks of 8 tokens in steps of
/// 32, speculating `drafts` drafts per verification when it is above zero, and encoding images
/// when `images`.
fn deployment(drafts: u32, images: bool) -> Deployment {
    let deployment = Deployment::tokens().copies(2).batch(8, 32).chunk(8);
    let deployment = match drafts {
        0 => deployment,
        drafts => deployment.speculative(drafts),
    };
    match images {
        true => deployment.images(),
        false => deployment,
    }
}

/// Submits the load (with the chat image request when `images`) on `deployment` and steps under
/// `pace` until every request ended and the buffer pool holds nothing of any of them.
fn run(deployment: Deployment, pace: Pace, images: bool) -> Run {
    let mut harness = deployment.build();
    match pace {
        Pace::Delayed(steps) => harness.pool.delay(steps),
        Pace::Reordered(steps) => harness.reorder(Some(steps)),
        Pace::Withheld => {}
    }

    let mut ids: Vec<RequestId> = TOKENS
        .iter()
        .map(|&(id, prompt, max)| harness.submit(token(id, prompt, max)))
        .collect();
    if images {
        let (id, prompt, rows, max) = CHAT;
        ids.push(harness.submit(chat_image(id, prompt, rows, max)));
    }
    if let Pace::Withheld = pace {
        withhold_placements(&mut harness);
    }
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

/// Withholds the placements of [`STARVED`]'s `Grow`s once it decodes, until the steps left it out
/// for ten steps in a row while the other requests ran, then releases them. The steps go on while
/// the placement is withheld: its row is set aside from the open answer one measured step after
/// the answer's reservations were asked (`Input::Defer`), and the other rows launch.
fn withhold_placements(harness: &mut Harness) {
    let decodes = |harness: &Harness| {
        harness
            .batches_of(STARVED)
            .iter()
            .any(|batch| matches!(batch.function.as_ref(), "decode" | "verify"))
    };
    for _ in 0..STEPS {
        if decodes(harness) {
            break;
        }
        harness.step();
    }
    assert!(decodes(harness), "request {} never decoded", STARVED.0);
    let group = harness.batches_of(STARVED).last().unwrap().group;
    let owner = harness.owner(STARVED, group).unwrap();
    // A `Grow` is answered item by item: the placements withheld are those of its item.
    harness.pool.withhold(move |request, completion| {
        matches!(request, Request::Grow { .. })
            && matches!(completion, Completion::Place { owner: of, .. } if *of == owner)
    });

    let mut left_out = 0;
    let mut others = 0;
    for _ in 0..STEPS {
        let before = harness.batches().len();
        harness.step();
        let formed = harness.batches().split_off(before);
        let carries = |id: RequestId| formed.iter().any(|batch| batch.requests.contains(&id));
        if !carries(STARVED) && harness.pool.withheld() > 0 {
            left_out += 1;
            others += u64::from(formed.iter().any(|batch| !batch.requests.is_empty()));
        } else {
            left_out = 0;
        }
        if left_out >= 10 && others > 0 {
            break;
        }
    }
    assert!(left_out >= 10, "request {} was not left out", STARVED.0);
    assert!(
        others > 0,
        "no other request ran while its placement was withheld"
    );
    assert!(harness.terminal(STARVED).is_none());
    harness.pool.release();
}

/// What every pace must show: every request ended by its own end, with every token it may
/// generate sent once, and gave back everything it held; the buffer pool responded to every
/// request it took once and refused none; the scheduler did not fail.
fn ended(mut run: Run) {
    assert_eq!(run.harness.held(), 0);
    let harness = &run.harness;
    assert_eq!(harness.failure(), None);

    let budgets = TOKENS.iter().map(|(_, _, max)| *max).chain([CHAT.3]);
    for (id, max) in run.ids.iter().zip(budgets) {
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
    // places) responded to a request it took, once: a `Grow` once per item, its `Place` or
    // `Shortage` naming the item's owner.
    let responded: Vec<(u64, Option<OwnerId>)> = harness
        .pool
        .completions()
        .iter()
        .filter(|(_, id, _)| id.0 != 0)
        .map(|(_, id, completion)| match completion {
            Completion::Place { owner, .. } => (id.0, Some(*owner)),
            Completion::Shortage { owner } => (id.0, *owner),
            _ => (id.0, None),
        })
        .collect();
    let unique: HashSet<(u64, Option<OwnerId>)> = responded.iter().copied().collect();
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
    ended(run(deployment(0, false), Pace::Delayed(6), false));
}

#[test]
fn reordered_completions_end_every_request() {
    ended(run(deployment(0, false), Pace::Reordered(5), false));
}

#[test]
fn delayed_completions_under_speculation_end_every_request() {
    ended(run(deployment(2, false), Pace::Delayed(6), false));
}

#[test]
fn reordered_completions_under_speculation_end_every_request() {
    ended(run(deployment(2, false), Pace::Reordered(5), false));
}

#[test]
fn delayed_completions_end_every_request_with_a_chat_image() {
    ended(run(deployment(0, true), Pace::Delayed(6), true));
}

#[test]
fn reordered_completions_end_every_request_with_a_chat_image() {
    ended(run(deployment(0, true), Pace::Reordered(5), true));
}

#[test]
fn delayed_completions_under_speculation_end_every_request_with_a_chat_image() {
    ended(run(deployment(2, true), Pace::Delayed(6), true));
}

#[test]
fn withheld_placements_leave_their_request_out_while_the_others_run_and_every_request_ends() {
    ended(run(deployment(0, false), Pace::Withheld, false));
}

/// The rows set aside under speculation keep their reservations whole, drafts and verification
/// width included, and launch as reserved once placed.
#[test]
fn withheld_placements_under_speculation_leave_their_request_out_and_every_request_ends() {
    ended(run(deployment(2, false), Pace::Withheld, false));
}

#[test]
fn withheld_placements_under_speculation_with_a_chat_image_and_every_request_ends() {
    ended(run(deployment(2, true), Pace::Withheld, true));
}

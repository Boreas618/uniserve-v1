//! Behaviour of the serving machine through its inputs and outputs: a request's life from arrival
//! to forgetting, what a refused answer, a short reservation, a cancellation and a reclaim leave
//! behind, and that what a client is told is what `Requests` committed.

use std::collections::{BTreeMap, VecDeque};
use std::num::NonZeroU32;

use super::*;
use crate::contexts::{KeyForm, Kind};
use crate::decision::{Candidates, Pick};
use crate::machine::{Machine, drain};

/// The outputs of the last input, once the machines' invariants and the agreements between
/// them were checked.
fn settled(s: &mut Serving) -> Vec<Output> {
    if let Err(err) = s.check() {
        panic!("the machines disagree: {err}");
    }
    drain(s)
}

/// Block size of the tests' contexts.
const B: usize = 4;

fn serving(window: u32) -> Serving {
    serving_on(1, window)
}

fn serving_on(groups: u32, window: u32) -> Serving {
    let budget = Budget {
        tokens: 64,
        requests: 8,
        queue_depth: 2,
        call_window: window,
    };
    Serving::try_new(ServingConfig {
        groups,
        budget,
        stall: 1000,
        block_size: B,
        max_len: 64,
        max_bound: 16,
        decls: vec![ContextDecl::new("kv", Kind::Append, 0, false)],
        snapshots: Vec::new(),
        computation: Key([1; 32]),
    })
    .expect("valid parameters")
}

fn stop(max_tokens: u32) -> Stop {
    Stop {
        max_tokens,
        min_tokens: 0,
        eos: vec![99],
        ignore_eos: false,
    }
}

fn arrive(s: &mut Serving, request: RequestId, prompt: &[Token], max_tokens: u32) -> Vec<Output> {
    arrive_salted(s, request, prompt, max_tokens, b"")
}

/// A request of isolation key `salt` arrives.
fn arrive_salted(
    s: &mut Serving,
    request: RequestId,
    prompt: &[Token],
    max_tokens: u32,
    salt: &[u8],
) -> Vec<Output> {
    s.take(Input::Arrived(Arrival {
        request,
        seed: 0,
        stop: stop(max_tokens),
        context: NewRequest {
            home: 0,
            prompt: prompt.to_vec(),
            inputs: Vec::new(),
            salt: salt.to_vec(),
            skip_reading_prefix_cache: false,
            no_write: false,
            chain: None,
        },
        continues: false,
        import: None,
    }));
    settled(s)
}

/// Every output of `outputs` that is a question to the model, answered with `positions` of
/// function 0 for each, and the outputs that answer gives.
fn answer_next(s: &mut Serving, outputs: Vec<Output>, positions: u32) -> Vec<Output> {
    let mut rest = Vec::new();
    for output in outputs {
        match output {
            Output::Next(next) => {
                s.take(next.answer(Some((0, positions))));
                rest.extend(settled(s));
            }
            other => rest.push(other),
        }
    }
    rest
}

/// A schedule that computes `tokens` of every lent request on the first lent group.
fn every<'s>(
    tokens: &BTreeMap<RequestId, u32>,
) -> impl FnOnce(Candidates<'s, RequestId>, Candidates<'s, GroupId>) -> Answer<'s> + '_ {
    move |requests, groups| {
        let Some((group, _)) = groups.split().into_iter().next() else {
            return Vec::new();
        };
        let work: Vec<(Pick<'s, RequestId>, NonZeroU32)> = requests
            .split()
            .into_iter()
            .map(|(pick, id)| (pick, NonZeroU32::new(tokens[&id]).expect("a token")))
            .collect();
        vec![(group, work)]
    }
}

fn decide(s: &mut Serving, tokens: &[(RequestId, u32)]) -> Vec<Output> {
    let tokens: BTreeMap<RequestId, u32> = tokens.iter().copied().collect();
    s.dispatch(|requests, groups| every(&tokens)(requests, groups));
    settled(s)
}

/// Places every reservation of `outputs` and returns the outputs that gives (the launches among
/// them).
fn place(s: &mut Serving, outputs: Vec<Output>) -> Vec<Output> {
    let mut rest = Vec::new();
    for output in outputs {
        match output {
            Output::Grow(grow) => {
                s.take(grow.placed());
                rest.extend(settled(s));
            }
            other => rest.push(other),
        }
    }
    rest
}

fn launches(outputs: &mut Vec<Output>) -> VecDeque<Launch> {
    let mut found = VecDeque::new();
    let mut rest = Vec::new();
    for output in outputs.drain(..) {
        match output {
            Output::Launch(launch) => found.push_back(launch),
            other => rest.push(other),
        }
    }
    *outputs = rest;
    found
}

fn finish(s: &mut Serving, launch: Launch, tokens: &[&[Token]]) -> Vec<Output> {
    let outcomes = tokens
        .iter()
        .map(|t| RowOutcome::Done {
            tokens: t.to_vec(),
            named: BTreeMap::new(),
        })
        .collect();
    s.take(launch.finished(outcomes));
    settled(s)
}

/// What the client of each request is told, in order.
fn told(outputs: &[Output]) -> Vec<(RequestId, &Event)> {
    outputs
        .iter()
        .filter_map(|output| match output {
            Output::Emit(emit) => Some((emit.request(), emit.event())),
            _ => None,
        })
        .collect()
}

fn contains<F: Fn(&Output) -> bool>(outputs: &[Output], f: F) -> bool {
    outputs.iter().any(f)
}

/// A request's prompt is computed in one step, then one token a step: what its client is told
/// is each token `Requests` committed, ending at its token limit, and the request then leaves
/// every machine and the execution cache.
#[test]
fn a_request_is_served_from_arrival_to_forgetting() {
    let mut s = serving(2);

    let out = arrive(&mut s, RequestId(7), &[1, 2, 3, 4, 5], 3);
    assert!(contains(
        &out,
        |o| matches!(o, Output::Admit(a) if a.request() == RequestId(7))
    ));
    let next = out.iter().find_map(|o| match o {
        Output::Next(next) => Some(next.view()),
        _ => None,
    });
    assert_eq!(
        next,
        Some(RequestView {
            prompt: 5,
            computed: 0,
            in_flight: 0,
            generated: 0
        })
    );

    // The prompt: the model states 5 positions; the schedule gives them; the pool places them.
    let out = answer_next(&mut s, out, 5);
    assert!(
        out.iter()
            .all(|o| matches!(o, Output::Admit(_) | Output::Map(_)))
    );
    let out = decide(&mut s, &[(RequestId(7), 5)]);
    assert!(contains(
        &out,
        |o| matches!(o, Output::Grow(g) if g.positions() == (0, 5))
    ));
    assert!(
        !contains(&out, |o| matches!(o, Output::Launch(_))),
        "nothing launches before placement"
    );
    let mut out = place(&mut s, out);
    let mut launched = launches(&mut out);
    let launch = launched.pop_front().expect("the prompt step launches");
    assert_eq!(launch.rows()[0].staged, Some((0, 5)));
    assert!(launch.rows()[0].samples);
    // The model is asked again once the step is in flight.
    let _ = answer_next(&mut s, out, 1);

    // The step ends with the token it sampled.
    let out = finish(&mut s, launch, &[&[10]]);
    assert_eq!(told(&out), vec![(RequestId(7), &Event::Tokens(vec![10]))]);
    assert!(contains(
        &out,
        |o| matches!(o, Output::Publish(p) if p.blocks().len() == 1)
    ));
    let out = answer_next(&mut s, out, 1);

    // Two more decode steps; the second meets the token limit.
    let mut all = Vec::new();
    for token in [11, 12] {
        let out = decide(&mut s, &[(RequestId(7), 1)]);
        let mut out = place(&mut s, out);
        let launch = launches(&mut out)
            .pop_front()
            .expect("a decode step launches");
        assert_eq!(launch.rows()[0].staged, None);
        // The model is asked again once the step is in flight.
        all.extend(answer_next(&mut s, out, 1));
        let out = finish(&mut s, launch, &[&[token]]);
        all.extend(answer_next(&mut s, out, 1));
    }
    assert_eq!(
        told(&all),
        vec![
            (RequestId(7), &Event::Tokens(vec![11])),
            (RequestId(7), &Event::Tokens(vec![12])),
            (RequestId(7), &Event::End(End::Stopped))
        ]
    );
    assert!(contains(
        &all,
        |o| matches!(o, Output::Forget(f) if f.request() == RequestId(7))
    ));
    assert!(!s.ids.contains_key(&RequestId(7)));
    assert_eq!(s.refused, 0);
    let _ = out;
}

/// An answer that computes more tokens than the model stated is refused whole: it reserves
/// nothing, asks the pool nothing and launches nothing, and the next answer is lent the same
/// candidates.
#[test]
fn a_refused_answer_leaves_no_effect() {
    let mut s = serving(2);
    let out = arrive(&mut s, RequestId(1), &[1, 2, 3], 8);
    let _ = answer_next(&mut s, out, 3);
    let before = s.candidates();
    let steps = s.contexts.requests()[0].steps.len();

    let out = decide(&mut s, &[(RequestId(1), 4)]);
    assert_eq!(out.len(), 1);
    assert!(matches!(
        &out[0],
        Output::Fault(Fault::BeyondPending {
            request: RequestId(1),
            tokens: 4,
            ..
        })
    ));
    assert!(!s.deciding());
    assert_eq!(s.contexts.requests()[0].steps.len(), steps);
    assert_eq!(s.candidates(), before);

    // The same request with what the model stated is accepted.
    let out = decide(&mut s, &[(RequestId(1), 3)]);
    assert!(contains(&out, |o| matches!(o, Output::Grow(_))));
}

/// A reservation the pool cannot place launches nothing: its positions are dropped, and the
/// request is lent again with the positions the model stated. The pool gave up the blocks of a
/// reservation it answered short, so nothing of it is released: a release would name positions
/// the pool's table does not hold.
#[test]
fn a_short_reservation_launches_nothing_and_releases_nothing_the_pool_gave_up() {
    let mut s = serving(2);
    let out = arrive(&mut s, RequestId(1), &[1, 2, 3, 4, 5, 6], 8);
    let _ = answer_next(&mut s, out, 6);
    let out = decide(&mut s, &[(RequestId(1), 6)]);
    let mut released = Vec::new();
    for output in out {
        if let Output::Grow(grow) = output {
            s.take(grow.short());
            released.extend(settled(&mut s));
        }
    }
    assert!(!contains(&released, |o| matches!(o, Output::Release(_))));
    assert!(!contains(&released, |o| matches!(o, Output::Launch(_))));
    assert!(
        s.contexts.requests()[0].tab[0]
            .iter()
            .all(|cell| *cell == crate::contexts::Cell::Empty)
    );
    assert!(!s.deciding());
    assert_eq!(s.contexts.requests()[0].steps.len(), 0);
    assert_eq!(s.candidates().0, vec![RequestId(1)]);
}

/// A request cancelled while a step of it runs is told it ended at once, but the positions it
/// held are released, and it is forgotten, only once that step's batch ended: until then the
/// device may still write them.
#[test]
fn a_cancelled_request_releases_its_positions_once_its_batch_ended() {
    let mut s = serving(2);
    let out = arrive(&mut s, RequestId(1), &[1, 2, 3, 4, 5], 8);
    let _ = answer_next(&mut s, out, 5);
    let out = decide(&mut s, &[(RequestId(1), 5)]);
    let mut out = place(&mut s, out);
    let launch = launches(&mut out).pop_front().expect("launched");

    s.take(Input::Cancelled {
        request: RequestId(1),
    });
    let out = settled(&mut s);
    assert_eq!(
        told(&out),
        vec![(RequestId(1), &Event::End(End::Cancelled))]
    );
    assert!(!contains(&out, |o| matches!(
        o,
        Output::Release(_) | Output::Forget(_)
    )));

    let out = finish(&mut s, launch, &[&[10]]);
    assert!(
        told(&out).is_empty(),
        "a cancelled request's tokens reach no client"
    );
    assert!(contains(&out, |o| matches!(o, Output::Release(_))));
    assert!(contains(
        &out,
        |o| matches!(o, Output::Forget(f) if f.request() == RequestId(1))
    ));
}

/// A request that ends while the step's answer waits for its reservation leaves the answer: the
/// answer's other reservations, all placed, launch at once, and the next decision is lent.
#[test]
fn an_answer_launches_once_a_request_ending_under_it_leaves_its_other_reservations_placed() {
    let mut s = serving(2);
    let out = arrive(&mut s, RequestId(1), &[1, 2, 3, 4, 5], 8);
    let _ = answer_next(&mut s, out, 5);
    let out = arrive(&mut s, RequestId(2), &[11, 12, 13, 14, 15, 16], 8);
    let _ = answer_next(&mut s, out, 6);
    let out = decide(&mut s, &[(RequestId(1), 5), (RequestId(2), 6)]);

    // Request 1's reservation is placed; request 2 is cancelled while its own waits.
    let mut grows: Vec<Grow> = out
        .into_iter()
        .filter_map(|output| match output {
            Output::Grow(grow) => Some(grow),
            _ => None,
        })
        .collect();
    let second = grows.pop().expect("request 2's reservation");
    let first = grows.pop().expect("request 1's reservation");
    assert_eq!(
        (first.request(), second.request()),
        (RequestId(1), RequestId(2))
    );
    s.take(first.placed());
    let out = settled(&mut s);
    assert!(!contains(&out, |o| matches!(o, Output::Launch(_))));
    assert!(s.deciding());

    s.take(Input::Cancelled {
        request: RequestId(2),
    });
    let mut out = settled(&mut s);
    let launched = launches(&mut out)
        .pop_front()
        .expect("request 1's step launches");
    assert_eq!(
        launched
            .rows()
            .iter()
            .map(|row| row.request)
            .collect::<Vec<_>>(),
        vec![RequestId(1)]
    );
    assert!(!s.deciding());
}

/// The cells of every `Release` of `request` among `outputs`.
fn released_of(outputs: &[Output], request: RequestId) -> Vec<(usize, usize)> {
    let mut cells: Vec<(usize, usize)> = outputs
        .iter()
        .filter_map(|output| match output {
            Output::Release(release) if release.request() == request => {
                Some(release.cells().clone())
            }
            _ => None,
        })
        .flatten()
        .collect();
    cells.sort();
    cells
}

/// The open answer is withdrawn whole and launches nothing. Its placed reservation's positions
/// are released at once. Its unplaced one's are not: the pool holds the blocks of a `Grow` from
/// the moment it takes it, and gives them up if it answers short, so a `Release` before its
/// answer could name positions it no longer holds. The request is no candidate of a decision,
/// and is not resumed, until that answer arrives. Answered placed, the positions are released
/// then; answered short, nothing is released. Either way the request is asked its next step
/// again and is a candidate once the model answers. With no open answer, a withdrawal is refused.
#[test]
fn a_withdrawn_answer_releases_an_unplaced_reservation_only_once_the_pool_answers_it_placed() {
    for answered_placed in [true, false] {
        let mut s = serving(2);
        let out = arrive(&mut s, RequestId(1), &[1, 2, 3, 4, 5], 8);
        let _ = answer_next(&mut s, out, 5);
        let out = arrive(&mut s, RequestId(2), &[11, 12, 13, 14, 15, 16], 8);
        let _ = answer_next(&mut s, out, 6);
        let out = decide(&mut s, &[(RequestId(1), 5), (RequestId(2), 6)]);
        let mut grows: Vec<Grow> = out
            .into_iter()
            .filter_map(|output| match output {
                Output::Grow(grow) => Some(grow),
                _ => None,
            })
            .collect();
        let second = grows.pop().expect("request 2's reservation");
        let first = grows.pop().expect("request 1's reservation");
        s.take(first.placed());
        let _ = settled(&mut s);

        s.take(Input::Withdraw);
        let out = settled(&mut s);
        assert!(!contains(&out, |o| matches!(o, Output::Launch(_))));
        assert!(!s.deciding());
        // Request 1's placed reservation: positions 0 .. 5, in blocks of `B` (4) positions.
        assert_eq!(released_of(&out, RequestId(1)), vec![(0, 0), (0, 1)]);
        // Request 2's unplaced one: nothing yet, and no decision takes it until the pool answers.
        assert_eq!(
            released_of(&out, RequestId(2)),
            Vec::<(usize, usize)>::new()
        );
        assert_eq!(s.candidates().0, vec![RequestId(1)]);
        assert!(s.unanswered(RequestId(2)));
        assert!(!s.unanswered(RequestId(1)));
        assert_eq!(s.contexts.requests()[0].steps.len(), 0);
        assert_eq!(s.contexts.requests()[1].steps.len(), 0);

        let refused = s.refused;
        s.take(if answered_placed {
            second.placed()
        } else {
            second.short()
        });
        let out = settled(&mut s);
        assert_eq!(s.refused, refused, "the pool's answer is taken");
        assert!(!contains(&out, |o| matches!(o, Output::Launch(_))));
        // Request 2's reservation: positions 0 .. 6.
        let expected = if answered_placed {
            vec![(0, 0), (0, 1)]
        } else {
            Vec::new()
        };
        assert_eq!(
            released_of(&out, RequestId(2)),
            expected,
            "placed: {answered_placed}"
        );
        assert!(!s.unanswered(RequestId(2)));
        // The request is asked its next step again, and is a candidate once the model answers.
        assert!(contains(
            &out,
            |o| matches!(o, Output::Next(n) if n.request() == RequestId(2))
        ));
        let _ = answer_next(&mut s, out, 6);
        let mut candidates = s.candidates().0;
        candidates.sort();
        assert_eq!(candidates, vec![RequestId(1), RequestId(2)]);

        s.take(Input::Withdraw);
        assert_eq!(s.refused, refused + 1, "no answer is open");
    }
}

/// A step lands while the pool has not answered the reservation of the request's next step, and
/// keeps fewer positions than that reservation assumed: the commit shortens the reservation past
/// a block only the unplaced reservation made private. The pool holds that block from the moment
/// it takes the reservation's `Grow` until it answers, and gives it up if it answers short, so
/// nothing releases it before the answer. Answered placed, it is released then; answered short,
/// it is never released, while the blocks the pool holds whatever it answers are.
#[test]
fn a_commit_before_the_pools_answer_releases_what_only_that_reservation_reserved_once_placed() {
    for answered_placed in [true, false] {
        let mut s = serving(2);
        let out = arrive(&mut s, RequestId(1), &[1, 2, 3], 16);
        let _ = answer_next(&mut s, out, 3);
        let out = decide(&mut s, &[(RequestId(1), 3)]);
        let mut out = place(&mut s, out);
        let prompt = launches(&mut out).pop_front().expect("the prompt's step");
        // The model is asked again with the prompt's step in flight, and states four positions:
        // the prompt's token and three drafts.
        let _ = answer_next(&mut s, out, 4);
        // The prompt's step lands, and the model is asked the step after the drafted one.
        let asked = finish(&mut s, prompt, &[&[10]]);

        // The drafted step reserves positions 3 .. 7 (blocks 0 and 1) and launches.
        let out = decide(&mut s, &[(RequestId(1), 4)]);
        let mut out = place(&mut s, out);
        let drafted = launches(&mut out).pop_front().expect("the drafted step");
        assert!(out.is_empty());

        // The next step reserves positions 7 .. 11: block 2 only this reservation made private.
        // The pool has not answered its `Grow`.
        let _ = answer_next(&mut s, asked, 4);
        let out = decide(&mut s, &[(RequestId(1), 4)]);
        let grow = out
            .into_iter()
            .find_map(|output| match output {
                Output::Grow(grow) => Some(grow),
                _ => None,
            })
            .expect("the next step's reservation");

        // The drafted step lands keeping one position, before the pool's answer is read: the
        // reservation now ends at position 8, and block 2 is not released.
        let out = finish(&mut s, drafted, &[&[11]]);
        assert_eq!(
            released_of(&out, RequestId(1)),
            Vec::<(usize, usize)>::new()
        );
        assert_eq!(
            s.contexts.requests()[0].tab[0][2],
            crate::contexts::Cell::Empty
        );

        let refused = s.refused;
        s.take(if answered_placed {
            grow.placed()
        } else {
            grow.short()
        });
        let out = settled(&mut s);
        assert_eq!(s.refused, refused, "the pool's answer is taken");
        // Placed, the pool holds block 2 and it is released. Short, the pool gave it up: the
        // short step's block 1, which the drafted step's placement holds, is released instead.
        let expected = if answered_placed {
            vec![(0, 2)]
        } else {
            vec![(0, 1)]
        };
        assert_eq!(
            released_of(&out, RequestId(1)),
            expected,
            "placed: {answered_placed}"
        );
        assert_eq!(
            contains(&out, |o| matches!(o, Output::Launch(_))),
            answered_placed
        );
    }
}

/// A request ends while the pool has not answered the reservation of its next step: the block
/// only that reservation made private the pool holds only until it answers, and gives up if it
/// answers short. The end never releases it, whatever the pool answers: the pool frees it with
/// the owner's table when the request is forgotten. The blocks the launched step's placement
/// holds are released once that step's batch ended.
#[test]
fn an_end_before_the_pools_answer_never_releases_what_only_that_reservation_reserved() {
    for answered_placed in [true, false] {
        let mut s = serving(2);
        let out = arrive(&mut s, RequestId(1), &[1, 2, 3], 16);
        let _ = answer_next(&mut s, out, 3);
        let out = decide(&mut s, &[(RequestId(1), 3)]);
        let mut out = place(&mut s, out);
        let prompt = launches(&mut out).pop_front().expect("the prompt's step");
        let _ = answer_next(&mut s, out, 4);
        let asked = finish(&mut s, prompt, &[&[10]]);

        // The drafted step reserves positions 3 .. 7 (blocks 0 and 1) and launches.
        let out = decide(&mut s, &[(RequestId(1), 4)]);
        let mut out = place(&mut s, out);
        let drafted = launches(&mut out).pop_front().expect("the drafted step");

        // The next step reserves positions 7 .. 11: block 2 only this reservation made private.
        // The pool has not answered its `Grow` when the request is cancelled.
        let _ = answer_next(&mut s, asked, 4);
        let out = decide(&mut s, &[(RequestId(1), 4)]);
        let grow = out
            .into_iter()
            .find_map(|output| match output {
                Output::Grow(grow) => Some(grow),
                _ => None,
            })
            .expect("the next step's reservation");

        s.take(Input::Cancelled {
            request: RequestId(1),
        });
        let mut released = released_of(&settled(&mut s), RequestId(1));
        s.take(if answered_placed {
            grow.placed()
        } else {
            grow.short()
        });
        released.extend(released_of(&settled(&mut s), RequestId(1)));
        // The drafted step's batch ends: the request is forgotten and what it held is released.
        released.extend(released_of(
            &finish(&mut s, drafted, &[&[11]]),
            RequestId(1),
        ));
        released.sort();

        assert_eq!(released, vec![(0, 0), (0, 1)], "placed: {answered_placed}");
    }
}

/// A preempted request whose withdrawn reservation the pool has not answered is not resumed: the
/// answer may still change what the pool holds at the positions an admission maps. Once it
/// arrives the request resumes.
#[test]
fn a_request_resumes_only_once_the_pool_answered_its_withdrawn_reservation() {
    let mut s = serving(2);
    let out = arrive(&mut s, RequestId(1), &[1, 2, 3, 4, 5], 8);
    let _ = answer_next(&mut s, out, 5);
    let out = decide(&mut s, &[(RequestId(1), 5)]);
    let grow = out
        .into_iter()
        .find_map(|output| match output {
            Output::Grow(grow) => Some(grow),
            _ => None,
        })
        .expect("request 1's reservation");
    s.take(Input::Withdraw);
    let _ = settled(&mut s);
    s.take(Input::Preempt {
        request: RequestId(1),
    });
    let _ = settled(&mut s);
    assert_eq!(s.preempted(), vec![RequestId(1)]);

    let refused = s.refused;
    s.take(Input::Resume {
        request: RequestId(1),
    });
    let out = settled(&mut s);
    assert_eq!(
        s.refused,
        refused + 1,
        "the resumption waits for the pool's answer"
    );
    assert!(!contains(&out, |o| matches!(o, Output::Map(_))));

    s.take(grow.short());
    let _ = settled(&mut s);
    s.take(Input::Resume {
        request: RequestId(1),
    });
    let out = settled(&mut s);
    assert_eq!(s.refused, refused + 1);
    assert!(contains(&out, |o| matches!(o, Output::Map(_))));
}

/// An invalidation takes back every answer that has not launched: the open answer leaves whole,
/// a request answered but not picked is asked again at once, and the request whose reservation
/// waits at the pool is asked again once the pool answers it (its positions released then, as
/// the pool placed them). Neither is a candidate of a decision until the model answers anew, and
/// the step that then launches carries the function of the new answer.
#[test]
fn an_invalidated_answer_launches_only_with_the_models_new_answer() {
    let mut s = serving(2);
    let out = arrive(&mut s, RequestId(1), &[1, 2, 3, 4, 5], 8);
    let _ = answer_next(&mut s, out, 5);
    let out = arrive(&mut s, RequestId(2), &[11, 12, 13, 14, 15, 16], 8);
    let _ = answer_next(&mut s, out, 6);
    let out = decide_on(&mut s, 0, &[(RequestId(1), 5)]);
    let grow = out
        .into_iter()
        .find_map(|output| match output {
            Output::Grow(grow) => Some(grow),
            _ => None,
        })
        .expect("request 1's reservation");
    assert!(s.deciding());

    s.take(Input::Invalidate);
    let mut out = settled(&mut s);
    assert!(!contains(&out, |o| matches!(o, Output::Launch(_))));
    assert!(!contains(&out, |o| matches!(o, Output::Release(_))));
    assert!(!s.deciding());
    assert!(s.candidates().0.is_empty(), "no answer stands");

    // The pool places request 1's withdrawn reservation: its positions are released, and it is
    // asked again too.
    s.take(grow.placed());
    let answered = settled(&mut s);
    assert!(contains(
        &answered,
        |o| matches!(o, Output::Release(r) if r.request() == RequestId(1))
    ));
    out.extend(answered);
    let mut asked: Vec<RequestId> = out
        .iter()
        .filter_map(|output| match output {
            Output::Next(next) => Some(next.request()),
            _ => None,
        })
        .collect();
    asked.sort_unstable();
    assert_eq!(asked, vec![RequestId(1), RequestId(2)]);
    assert!(s.candidates().0.is_empty(), "no answer stands");

    for output in out {
        if let Output::Next(next) = output {
            let positions = if next.request() == RequestId(1) { 5 } else { 6 };
            s.take(next.answer(Some((1, positions))));
            let _ = settled(&mut s);
        }
    }
    let out = decide(&mut s, &[(RequestId(1), 5), (RequestId(2), 6)]);
    let mut out = place(&mut s, out);
    let launched = launches(&mut out)
        .pop_front()
        .expect("the new answer launches");
    let functions: Vec<(RequestId, u32)> = launched
        .rows()
        .iter()
        .map(|row| (row.request, row.function))
        .collect();
    assert_eq!(functions, vec![(RequestId(1), 1), (RequestId(2), 1)]);
}

/// A shared block a request holds is never reclaimed; once nothing holds it the pool may free it,
/// and a later request with the same prompt does not map it.
#[test]
fn a_reclaimed_block_cannot_be_mapped() {
    let mut s = serving(2);
    let prompt = [1, 2, 3, 4, 5, 6];
    let out = arrive(&mut s, RequestId(1), &prompt, 2);
    let _ = answer_next(&mut s, out, 6);
    let out = decide(&mut s, &[(RequestId(1), 6)]);
    let mut out = place(&mut s, out);
    let launch = launches(&mut out).pop_front().expect("launched");
    let out = finish(&mut s, launch, &[&[10]]);

    // The pool publishes the filled block under identity 100.
    let mut rest = Vec::new();
    for output in out {
        match output {
            Output::Publish(publish) => {
                assert_eq!(publish.blocks().len(), 1);
                s.take(publish.learned(vec![100]));
                rest.extend(settled(&mut s));
            }
            other => rest.push(other),
        }
    }
    s.take(Input::Reclaim { block: 100 });
    let out = settled(&mut s);
    assert!(matches!(&out[..], [Output::Reclaim(r)] if r.block() == 100 && !r.granted()));

    // A second request with the same prompt maps it.
    let out = arrive(&mut s, RequestId(2), &prompt, 2);
    assert!(contains(
        &out,
        |o| matches!(o, Output::Map(m) if m.prefix() == B && m.blocks().len() == 1)
    ));
    s.take(Input::Cancelled {
        request: RequestId(2),
    });
    let _ = settled(&mut s);

    // The first request ends; nothing holds the block, and the pool may free it.
    s.take(Input::Cancelled {
        request: RequestId(1),
    });
    let _ = settled(&mut s);
    s.take(Input::Reclaim { block: 100 });
    let out = settled(&mut s);
    assert!(matches!(&out[..], [Output::Reclaim(r)] if r.block() == 100 && r.granted()));

    // A third request with the same prompt maps nothing.
    let out = arrive(&mut s, RequestId(3), &prompt, 2);
    assert!(contains(
        &out,
        |o| matches!(o, Output::Map(m) if m.prefix() == 0 && m.blocks().is_empty())
    ));
}

/// An arrival the core cannot serve is refused and told so: a request number served already, an
/// empty prompt, one no shorter than the length limit, a group that does not exist.
#[test]
fn an_arrival_the_core_cannot_serve_is_refused() {
    let mut s = serving(2);
    let _ = arrive(&mut s, RequestId(1), &[1, 2], 8);
    for (request, prompt, home) in [
        (1, vec![1, 2], 0),
        (2, vec![], 0),
        (3, vec![0; 64], 0),
        (4, vec![1], 5),
    ] {
        s.take(Input::Arrived(Arrival {
            request: RequestId(request),
            seed: 0,
            stop: stop(8),
            context: NewRequest {
                home: home as usize,
                prompt,
                inputs: Vec::new(),
                salt: Vec::new(),
                skip_reading_prefix_cache: false,
                no_write: false,
                chain: None,
            },
            continues: false,
            import: None,
        }));
        let out = settled(&mut s);
        assert_eq!(
            told(&out),
            vec![(RequestId(request), &Event::End(End::Refused))]
        );
    }
    assert_eq!(
        s.contexts
            .requests()
            .iter()
            .filter(|r| r.state != RequestState::Free)
            .count(),
        1
    );
}

/// Two steps of a request are in flight at once; each lands in order and its token reaches the
/// client in order.
#[test]
fn two_steps_of_a_request_in_flight_land_in_order() {
    let mut s = serving(2);
    let out = arrive(&mut s, RequestId(1), &[1, 2, 3], 8);
    let _ = answer_next(&mut s, out, 3);
    let out = decide(&mut s, &[(RequestId(1), 3)]);
    let mut out = place(&mut s, out);
    let first = launches(&mut out).pop_front().expect("first step");
    // The model is asked again with the step in flight, and states one more position.
    let out = answer_next(&mut s, out, 1);
    assert!(out.is_empty());
    let out = decide(&mut s, &[(RequestId(1), 1)]);
    let mut out = place(&mut s, out);
    let second = launches(&mut out).pop_front().expect("second step");
    assert_eq!(second.rows()[0].base, 3);
    assert_eq!(second.rows()[0].staged, None);

    let mut told_all = Vec::new();
    let out = finish(&mut s, first, &[&[10]]);
    told_all.extend(told(&out).into_iter().map(|(r, e)| (r, format!("{e:?}"))));
    let out = finish(&mut s, second, &[&[11]]);
    told_all.extend(told(&out).into_iter().map(|(r, e)| (r, format!("{e:?}"))));
    assert_eq!(
        told_all,
        vec![
            (RequestId(1), "Tokens([10])".to_owned()),
            (RequestId(1), "Tokens([11])".to_owned())
        ]
    );
}

/// A row that fails on the device ends its request: its client is told it failed, nothing of the
/// step commits, and the positions it held are released and the request forgotten.
#[test]
fn a_failed_row_ends_its_request_and_releases_its_positions() {
    let mut s = serving(2);
    let out = arrive(&mut s, RequestId(1), &[1, 2, 3, 4, 5], 8);
    let _ = answer_next(&mut s, out, 5);
    let out = decide(&mut s, &[(RequestId(1), 5)]);
    let mut out = place(&mut s, out);
    let launch = launches(&mut out).pop_front().expect("launched");

    s.take(launch.finished(vec![RowOutcome::Failed]));
    let out = settled(&mut s);
    assert_eq!(told(&out), vec![(RequestId(1), &Event::End(End::Failed))]);
    assert!(!contains(&out, |o| matches!(o, Output::Publish(_))));
    assert!(contains(&out, |o| matches!(o, Output::Release(_))));
    assert!(contains(
        &out,
        |o| matches!(o, Output::Forget(f) if f.request() == RequestId(1))
    ));
    assert!(!s.ids.contains_key(&RequestId(1)));
}

/// A row that completes without generating tokens (such as the final call of a media request)
/// ends its request cleanly as `End::Completed`, releases its held positions, and forgets it
/// without emitting `End::Failed` or publishing prefix blocks.
#[test]
fn a_completed_row_ends_its_request_without_generating_tokens() {
    let mut s = serving(2);
    let out = arrive(&mut s, RequestId(1), &[1, 2, 3], 1);
    let _ = answer_next(&mut s, out, 1);

    // First two calls advance through the prompt without emitting tokens (`behind == true`).
    for _ in 0..2 {
        let out = decide(&mut s, &[(RequestId(1), 1)]);
        let mut out = place(&mut s, out);
        let launch = launches(&mut out).pop_front().expect("launched");
        let _ = answer_next(&mut s, out, 1);
        let out = finish(&mut s, launch, &[&[]]);
        assert!(told(&out).is_empty());
        let _ = answer_next(&mut s, out, 1);
    }

    // Final call ends the request via `RowOutcome::Completed` without committing generated tokens.
    let out = decide(&mut s, &[(RequestId(1), 1)]);
    let mut out = place(&mut s, out);
    let launch = launches(&mut out).pop_front().expect("launched");
    s.take(launch.finished(vec![RowOutcome::Completed]));
    let out = settled(&mut s);

    assert_eq!(
        told(&out),
        vec![(RequestId(1), &Event::End(End::Completed))]
    );
    assert!(!contains(&out, |o| matches!(o, Output::Publish(_))));
    assert!(contains(&out, |o| matches!(o, Output::Release(_))));
    assert!(contains(
        &out,
        |o| matches!(o, Output::Forget(f) if f.request() == RequestId(1))
    ));
    assert!(!s.ids.contains_key(&RequestId(1)));
}

/// A request whose record reaches the length limit is told the tokens of its last step, then
/// that it ended at the limit.
#[test]
fn a_request_at_the_length_limit_ends_after_its_last_tokens() {
    let mut s = serving(2);
    let prompt: Vec<Token> = (1..=62).collect();
    let out = arrive(&mut s, RequestId(1), &prompt, 1000);
    // The prompt in chunks of the step bound (16), the last one sampling a token.
    let mut out = answer_next(&mut s, out, 16);
    let mut computed = 0;
    while computed < 62 {
        let chunk = (62 - computed).min(16);
        let decided = decide(&mut s, &[(RequestId(1), chunk)]);
        let mut placed = place(&mut s, decided);
        let launch = launches(&mut placed)
            .pop_front()
            .expect("a prompt chunk launches");
        computed += chunk;
        let _ = answer_next(&mut s, placed, 16);
        let tokens: &[Token] = if computed == 62 { &[70] } else { &[] };
        out = finish(&mut s, launch, &[tokens]);
        if computed == 62 {
            assert_eq!(told(&out), vec![(RequestId(1), &Event::Tokens(vec![70]))]);
        }
        out = answer_next(&mut s, out, 16);
    }
    let _ = out;

    // One decode step reaches the limit.
    let out = decide(&mut s, &[(RequestId(1), 1)]);
    let mut out = place(&mut s, out);
    let launch = launches(&mut out)
        .pop_front()
        .expect("a decode step launches");
    let _ = answer_next(&mut s, out, 1);
    let out = finish(&mut s, launch, &[&[71]]);
    assert_eq!(
        told(&out),
        vec![
            (RequestId(1), &Event::Tokens(vec![71])),
            (RequestId(1), &Event::End(End::Length))
        ]
    );
    assert!(contains(
        &out,
        |o| matches!(o, Output::Forget(f) if f.request() == RequestId(1))
    ));
}

/// A preempted request releases its positions and waits; resumed, it maps the prefix its
/// published block holds, computes the rest of its record again from the host, and its client
/// is told only the tokens committed past the record.
#[test]
fn a_preempted_request_resumes_from_its_cached_prefix() {
    let mut s = serving(2);

    let out = arrive(&mut s, RequestId(7), &[1, 2, 3, 4, 5], 8);
    let _ = answer_next(&mut s, out, 5);
    let out = decide(&mut s, &[(RequestId(7), 5)]);
    let mut out = place(&mut s, out);
    let launch = launches(&mut out)
        .pop_front()
        .expect("the prompt step launches");
    // The model's question while the step is in flight stays open.
    let stale = out;
    assert!(contains(&stale, |o| matches!(o, Output::Next(_))));

    // A request with a step on the device cannot be preempted.
    assert_eq!(s.preemptible(), Vec::<RequestId>::new());
    s.take(Input::Preempt {
        request: RequestId(7),
    });
    assert!(settled(&mut s).is_empty());
    assert_eq!(s.refused, 1);

    let out = finish(&mut s, launch, &[&[10]]);
    assert_eq!(told(&out), vec![(RequestId(7), &Event::Tokens(vec![10]))]);

    // Idle: it is preempted, releasing its private cells; its client is told nothing.
    assert_eq!(s.preemptible(), vec![RequestId(7)]);
    s.take(Input::Preempt {
        request: RequestId(7),
    });
    let out = settled(&mut s);
    assert!(contains(
        &out,
        |o| matches!(o, Output::Release(r) if r.request() == RequestId(7))
    ));
    assert!(told(&out).is_empty());
    assert_eq!(s.preempted(), vec![RequestId(7)]);
    // The question asked before the preemption is answered by nothing.
    let refused = s.refused;
    let _ = answer_next(&mut s, stale, 1);
    assert_eq!(s.refused, refused + 1);

    // Resumed: the published block maps positions [0, 4); the model is asked with the record
    // staged through its last token.
    s.take(Input::Resume {
        request: RequestId(7),
    });
    let out = settled(&mut s);
    assert!(contains(
        &out,
        |o| matches!(o, Output::Map(m) if m.request() == RequestId(7) && m.prefix() == 4)
    ));
    let view = out.iter().find_map(|o| match o {
        Output::Next(next) => Some(next.view()),
        _ => None,
    });
    assert_eq!(
        view,
        Some(RequestView {
            prompt: 6,
            computed: 4,
            in_flight: 0,
            generated: 1
        })
    );
    let _ = answer_next(&mut s, out, 8);
    let out = decide(&mut s, &[(RequestId(7), 2)]);
    let mut out = place(&mut s, out);
    let launch = launches(&mut out)
        .pop_front()
        .expect("the recomputing step launches");
    assert_eq!(launch.rows()[0].staged, Some((4, 6)));
    assert!(launch.rows()[0].samples);
    let _ = answer_next(&mut s, out, 1);
    let out = finish(&mut s, launch, &[&[11]]);
    assert_eq!(told(&out), vec![(RequestId(7), &Event::Tokens(vec![11]))]);
    assert_eq!(s.view(RequestId(7)).map(|v| v.computed), Some(6));

    // A request that runs is not resumed.
    s.take(Input::Resume {
        request: RequestId(7),
    });
    assert!(settled(&mut s).is_empty());
}

/// A continuation whose lent positions are importing cannot be preempted: a backend whose map of
/// its cached prefix the pool answered short waits. Once the import landed it can be, and
/// resumed it maps the cached prefix again, computes the positions past it and completes, its
/// client told every token once.
#[test]
fn a_continuation_preempted_once_its_import_landed_resumes_and_completes() {
    let mut s = serving(2);

    // Request 7 computes the prompt and publishes the block of positions [0, 4).
    let out = arrive(&mut s, RequestId(7), &[1, 2, 3, 4, 5], 8);
    let _ = answer_next(&mut s, out, 5);
    let out = decide(&mut s, &[(RequestId(7), 5)]);
    let mut out = place(&mut s, out);
    let launch = launches(&mut out).pop_front().expect("the prompt step");
    let _ = finish(&mut s, launch, &[&[10]]);

    // Request 8, the same prompt lent by another engine, maps [0, 4) and imports the rest.
    s.take(Input::Arrived(Arrival {
        request: RequestId(8),
        seed: 0,
        stop: stop(2),
        context: NewRequest {
            home: 0,
            prompt: vec![1, 2, 3, 4, 5],
            inputs: Vec::new(),
            salt: Vec::new(),
            skip_reading_prefix_cache: false,
            no_write: false,
            chain: None,
        },
        continues: false,
        import: Some(5),
    }));
    let out = settled(&mut s);
    let import = out
        .into_iter()
        .find_map(|output| match output {
            Output::Import(import) => Some(import),
            _ => None,
        })
        .expect("the lent positions import");
    assert_eq!(import.positions(), (4, 5));
    assert!(!s.preemptible().contains(&RequestId(8)));

    // The import lands with the token the lender sampled: the request can be preempted now.
    s.take(import.imported(vec![20], Vec::new()));
    let stale = settled(&mut s);
    assert!(s.preemptible().contains(&RequestId(8)));
    s.take(Input::Preempt {
        request: RequestId(8),
    });
    let _ = settled(&mut s);
    assert_eq!(s.preempted(), vec![RequestId(8)]);
    let _ = answer_next(&mut s, stale, 1);

    // Resumed, it maps [0, 4) and computes positions 4 and 5, sampling its last token.
    s.take(Input::Resume {
        request: RequestId(8),
    });
    let out = settled(&mut s);
    assert!(contains(
        &out,
        |o| matches!(o, Output::Map(m) if m.request() == RequestId(8) && m.prefix() == 4)
    ));
    let _ = answer_next(&mut s, out, 2);
    let out = decide(&mut s, &[(RequestId(8), 2)]);
    let mut out = place(&mut s, out);
    let launch = launches(&mut out)
        .pop_front()
        .expect("the recomputing step");
    let out = finish(&mut s, launch, &[&[21]]);
    let events: Vec<(RequestId, &Event)> = told(&out)
        .into_iter()
        .filter(|(request, _)| *request == RequestId(8))
        .collect();
    assert_eq!(
        events,
        vec![
            (RequestId(8), &Event::Tokens(vec![21])),
            (RequestId(8), &Event::End(End::Stopped))
        ]
    );
}

/// A request maps the cached prefix of an earlier request only when their isolation keys are
/// equal: the same prompt under another salt is computed from its start.
#[test]
fn an_arrival_maps_only_blocks_published_under_its_own_salt() {
    let mut s = serving(2);
    let prompt = [1, 2, 3, 4, 5];
    let mapped = |out: &[Output], request: RequestId| {
        out.iter().find_map(|o| match o {
            Output::Map(m) if m.request() == request => Some(m.prefix()),
            _ => None,
        })
    };

    // The first request's prompt step publishes the blocks of positions [0, 4).
    let out = arrive_salted(&mut s, RequestId(7), &prompt, 8, b"tenant-a");
    assert_eq!(mapped(&out, RequestId(7)).unwrap_or(0), 0);
    let _ = answer_next(&mut s, out, 5);
    let out = decide(&mut s, &[(RequestId(7), 5)]);
    let mut out = place(&mut s, out);
    let launch = launches(&mut out)
        .pop_front()
        .expect("the prompt step launches");
    let _ = finish(&mut s, launch, &[&[10]]);

    // Another salt maps nothing; the same salt maps the four positions.
    let out = arrive_salted(&mut s, RequestId(8), &prompt, 8, b"tenant-b");
    assert_eq!(mapped(&out, RequestId(8)).unwrap_or(0), 0);
    let out = arrive_salted(&mut s, RequestId(9), &prompt, 8, b"tenant-a");
    assert_eq!(mapped(&out, RequestId(9)), Some(4));
}

/// A change of declaration is refused while a step is on the device. At the step boundary it
/// preempts every running request; resumed, a request maps nothing published under the old
/// declaration, computes its whole record again, and its commits follow the new declaration
/// (its overwritten context is snapshotted at the block boundary).
#[test]
fn a_replaced_declaration_preempts_running_requests_and_maps_nothing_published_before() {
    let mut s = serving(2);
    let out = arrive(&mut s, RequestId(7), &[1, 2, 3, 4, 5], 8);
    let _ = answer_next(&mut s, out, 5);
    let out = decide(&mut s, &[(RequestId(7), 5)]);
    let mut out = place(&mut s, out);
    let launch = launches(&mut out)
        .pop_front()
        .expect("the prompt step launches");
    let question = out;

    let decls = vec![
        ContextDecl::new("kv", Kind::Append, 0, false),
        ContextDecl::new("state", Kind::Overwrite, 0, false),
    ];
    s.take(Input::Replace {
        computation: Key([2; 32]),
        decls: Some(decls.clone()),
        snapshots: Some(vec![1]),
    });
    assert!(settled(&mut s).is_empty());
    assert_eq!(s.refused, 1);

    let out = finish(&mut s, launch, &[&[10]]);
    assert!(contains(
        &out,
        |o| matches!(o, Output::Publish(p) if p.blocks().len() == 1)
    ));

    // At the step boundary: preempted, its cells released, its client told nothing.
    s.take(Input::Replace {
        computation: Key([2; 32]),
        decls: Some(decls),
        snapshots: Some(vec![1]),
    });
    let out = settled(&mut s);
    assert!(contains(
        &out,
        |o| matches!(o, Output::Release(r) if r.request() == RequestId(7))
    ));
    assert!(told(&out).is_empty());
    assert_eq!(s.preempted(), vec![RequestId(7)]);
    let refused = s.refused;
    let _ = answer_next(&mut s, question, 1);
    assert_eq!(
        s.refused,
        refused + 1,
        "the old question is answered by nothing"
    );

    // Resumed: the block published under the old declaration is not mapped.
    s.take(Input::Resume {
        request: RequestId(7),
    });
    let out = settled(&mut s);
    assert!(contains(&out, |o| matches!(
        o,
        Output::Map(m) if m.request() == RequestId(7) && m.prefix() == 0 && m.blocks().is_empty()
    )));
    let view = out.iter().find_map(|o| match o {
        Output::Next(next) => Some(next.view()),
        _ => None,
    });
    assert_eq!(
        view,
        Some(RequestView {
            prompt: 6,
            computed: 0,
            in_flight: 0,
            generated: 1
        })
    );
    let _ = answer_next(&mut s, out, 6);
    let out = decide(&mut s, &[(RequestId(7), 6)]);
    let mut out = place(&mut s, out);
    let launch = launches(&mut out)
        .pop_front()
        .expect("the recomputing step launches");
    assert_eq!(launch.rows()[0].staged, Some((0, 6)));
    let _ = answer_next(&mut s, out, 1);
    let out = finish(&mut s, launch, &[&[11]]);
    assert_eq!(told(&out), vec![(RequestId(7), &Event::Tokens(vec![11]))]);
    assert!(contains(&out, |o| matches!(
        o,
        Output::Publish(p) if p.blocks().iter().any(|(context, _, _)| *context == 1)
    )));
}

/// An answer that computes `tokens` of each listed request on group `group`, and the outputs it
/// gives.
fn decide_on(s: &mut Serving, group: GroupId, tokens: &[(RequestId, u32)]) -> Vec<Output> {
    s.dispatch(|requests, groups| {
        let (pick, _) = groups
            .split()
            .into_iter()
            .find(|(_, g)| *g == group)
            .expect("the group is lent");
        let work = requests
            .split()
            .into_iter()
            .filter_map(|(pick, id)| {
                let (_, t) = tokens.iter().find(|(r, _)| *r == id)?;
                Some((pick, NonZeroU32::new(*t).expect("a token")))
            })
            .collect();
        vec![(pick, work)]
    });
    settled(s)
}

/// Request `request` arrives on group `home` with `prompt`, its prompt computed in one step
/// that samples `token`; returns the model's open question.
fn computed_on(
    s: &mut Serving,
    request: RequestId,
    home: GroupId,
    prompt: &[Token],
    token: Token,
) -> Vec<Output> {
    s.take(Input::Arrived(Arrival {
        request,
        seed: 0,
        stop: stop(8),
        context: NewRequest {
            home: home as usize,
            prompt: prompt.to_vec(),
            inputs: Vec::new(),
            salt: Vec::new(),
            skip_reading_prefix_cache: false,
            no_write: false,
            chain: None,
        },
        continues: false,
        import: None,
    }));
    let out = settled(s);
    let _ = answer_next(s, out, prompt.len() as u32);
    let out = decide_on(s, home, &[(request, prompt.len() as u32)]);
    let mut out = place(s, out);
    let launch = launches(&mut out)
        .pop_front()
        .expect("the prompt step launches");
    let question = out;
    let _ = finish(s, launch, &[&[token]]);
    question
}

/// A lost batch takes every step in flight on its group: the requests there keep the positions
/// they committed and release the rest, the batches behind the lost one are counted out (their
/// later report changes nothing), and the requests continue; a request of another group keeps
/// its step in flight.
#[test]
fn a_lost_batch_drops_its_groups_steps_and_its_requests_continue_from_their_committed_positions() {
    let mut s = serving_on(2, 2);
    let question = computed_on(&mut s, RequestId(7), 0, &[1, 2, 3, 4], 10);
    let other = computed_on(&mut s, RequestId(8), 1, &[6, 7, 8], 20);

    // Two decode steps of request 7 in flight on group 0, one of request 8 on group 1.
    let _ = answer_next(&mut s, question, 1);
    let out = decide_on(&mut s, 0, &[(RequestId(7), 1)]);
    let mut out = place(&mut s, out);
    let first = launches(&mut out)
        .pop_front()
        .expect("7's first decode step");
    let out = answer_next(&mut s, out, 1);
    assert!(out.is_empty());
    let out = decide_on(&mut s, 0, &[(RequestId(7), 1)]);
    let mut out = place(&mut s, out);
    let second = launches(&mut out)
        .pop_front()
        .expect("7's second decode step");
    let question = out;
    let _ = answer_next(&mut s, other, 1);
    let out = decide_on(&mut s, 1, &[(RequestId(8), 1)]);
    let mut out = place(&mut s, out);
    let spared = launches(&mut out).pop_front().expect("8's decode step");
    assert_eq!(
        s.view(RequestId(7)).map(|v| (v.computed, v.in_flight)),
        Some((4, 2))
    );

    // The first batch of group 0 is lost: request 7 keeps its four committed positions (its
    // published block), releases the block its steps were given, and is asked again; its client
    // is told nothing.
    s.take(first.lost());
    let out = settled(&mut s);
    assert!(contains(
        &out,
        |o| matches!(o, Output::Release(r) if r.request() == RequestId(7))
    ));
    assert!(told(&out).is_empty());
    assert_eq!(
        s.view(RequestId(7)).map(|v| (v.computed, v.in_flight)),
        Some((4, 0))
    );
    assert!(contains(
        &out,
        |o| matches!(o, Output::Next(n) if n.request() == RequestId(7))
    ));
    let asked = out;
    let refused = s.refusals();
    let _ = answer_next(&mut s, question, 1);
    assert_eq!(
        s.refusals(),
        refused + 1,
        "the question before the loss is answered by nothing"
    );

    // The batch behind it was counted out with it: its report changes nothing.
    s.take(second.finished(vec![RowOutcome::Done {
        tokens: vec![12],
        named: BTreeMap::new(),
    }]));
    assert!(settled(&mut s).is_empty());
    assert_eq!(s.refusals(), refused + 2);

    // Request 8, on group 1, lands its step.
    let out = finish(&mut s, spared, &[&[21]]);
    assert_eq!(told(&out), vec![(RequestId(8), &Event::Tokens(vec![21]))]);

    // Request 7 continues from its committed positions on group 0.
    let _ = answer_next(&mut s, out, 1);
    let _ = answer_next(&mut s, asked, 1);
    let out = decide_on(&mut s, 0, &[(RequestId(7), 1)]);
    let mut out = place(&mut s, out);
    let launch = launches(&mut out)
        .pop_front()
        .expect("7's step after the loss");
    assert_eq!(launch.rows()[0].base, 4);
    let _ = answer_next(&mut s, out, 1);
    let out = finish(&mut s, launch, &[&[11]]);
    assert_eq!(told(&out), vec![(RequestId(7), &Event::Tokens(vec![11]))]);
}

/// A request a shortage parked when a lost batch takes its step continues from its committed
/// positions: the park goes with the step, so the model is asked its next step again.
#[test]
fn a_lost_batch_asks_again_a_request_a_shortage_parked() {
    let mut s = serving(2);
    let out = arrive(&mut s, RequestId(7), &[1, 2, 3, 4, 5], 8);
    let _ = answer_next(&mut s, out, 5);
    let out = decide(&mut s, &[(RequestId(7), 5)]);
    let mut out = place(&mut s, out);
    let launch = launches(&mut out)
        .pop_front()
        .expect("the prompt step launches");
    let _ = answer_next(&mut s, out, 1);
    s.take(Input::DeferShortage {
        request: RequestId(7),
    });
    let _ = settled(&mut s);
    assert!(s.is_shortage_waiting(RequestId(7)));

    s.take(launch.lost());
    let out = settled(&mut s);
    assert!(!s.is_shortage_waiting(RequestId(7)));
    assert!(contains(
        &out,
        |o| matches!(o, Output::Next(n) if n.request() == RequestId(7))
    ));
}

/// A request that ends while a row of it runs and the pool has not answered its withdrawn
/// reservation releases nothing with that late answer: the cells only the reservation reserved
/// go with the request once its row ended.
#[test]
fn an_ended_request_releases_nothing_with_the_late_answer_to_its_withdrawn_reservation() {
    let mut s = serving(2);
    let out = arrive(&mut s, RequestId(1), &[1, 2, 3, 4], 8);
    let _ = answer_next(&mut s, out, 4);
    let out = decide(&mut s, &[(RequestId(1), 4)]);
    let mut out = place(&mut s, out);
    let launch = launches(&mut out)
        .pop_front()
        .expect("the prompt step launches");
    // The next step, at position 4, reserves a block of its own while the prompt runs.
    let _ = answer_next(&mut s, out, 1);
    let grow = decide(&mut s, &[(RequestId(1), 1)])
        .into_iter()
        .find_map(|output| match output {
            Output::Grow(grow) => Some(grow),
            _ => None,
        })
        .expect("request 1's next reservation");
    s.take(Input::Withdraw);
    let _ = settled(&mut s);
    assert!(s.unanswered(RequestId(1)));

    s.take(Input::Cancelled {
        request: RequestId(1),
    });
    let out = settled(&mut s);
    assert_eq!(
        told(&out),
        vec![(RequestId(1), &Event::End(End::Cancelled))]
    );
    let refused = s.refused;
    s.take(grow.placed());
    let out = settled(&mut s);
    assert_eq!(s.refused, refused + 1, "an ended request awaits no answer");
    assert!(released_of(&out, RequestId(1)).is_empty());

    let out = finish(&mut s, launch, &[&[10]]);
    assert!(contains(
        &out,
        |o| matches!(o, Output::Forget(f) if f.request() == RequestId(1))
    ));
}

/// A change of declaration is refused, releasing nothing, while a request's positions are lent
/// to another host (the pool reads them until the copy ends) or the pool has not answered a
/// withdrawn reservation (its answer may still change what the pool holds there); once the copy
/// or the answer ended it preempts the request.
#[test]
fn a_replacement_is_refused_while_a_copy_or_a_withdrawn_reservation_is_open() {
    let mut s = serving(2);
    let out = arrive(&mut s, RequestId(1), &[1, 2, 3, 4, 5], 8);
    let _ = answer_next(&mut s, out, 5);
    let out = decide(&mut s, &[(RequestId(1), 5)]);
    let mut out = place(&mut s, out);
    let launch = launches(&mut out)
        .pop_front()
        .expect("the prompt step launches");
    let _ = finish(&mut s, launch, &[&[10]]);
    s.take(Input::Lend {
        request: RequestId(1),
    });
    let lend = settled(&mut s)
        .into_iter()
        .find_map(|output| match output {
            Output::Lend(lend) => Some(lend),
            _ => None,
        })
        .expect("request 1 lends its positions");

    let refused = s.refused;
    s.take(Input::Replace {
        computation: Key([2; 32]),
        decls: None,
        snapshots: None,
    });
    let out = settled(&mut s);
    assert_eq!(s.refused, refused + 1, "a lent request's cells are read");
    assert!(!contains(&out, |o| matches!(o, Output::Release(_))));
    assert!(s.preempted().is_empty());

    s.take(lend.refused());
    let _ = settled(&mut s);
    s.take(Input::Replace {
        computation: Key([2; 32]),
        decls: None,
        snapshots: None,
    });
    let out = settled(&mut s);
    assert_eq!(s.refused, refused + 1);
    assert!(contains(
        &out,
        |o| matches!(o, Output::Release(r) if r.request() == RequestId(1))
    ));
    assert_eq!(s.preempted(), vec![RequestId(1)]);

    let mut s = serving(2);
    let out = arrive(&mut s, RequestId(2), &[1, 2, 3, 4, 5], 8);
    let _ = answer_next(&mut s, out, 5);
    let grow = decide(&mut s, &[(RequestId(2), 5)])
        .into_iter()
        .find_map(|output| match output {
            Output::Grow(grow) => Some(grow),
            _ => None,
        })
        .expect("request 2's reservation");
    s.take(Input::Withdraw);
    let _ = settled(&mut s);
    assert!(s.unanswered(RequestId(2)));

    let refused = s.refused;
    s.take(Input::Replace {
        computation: Key([2; 32]),
        decls: None,
        snapshots: None,
    });
    let out = settled(&mut s);
    assert_eq!(s.refused, refused + 1, "the pool's answer is awaited");
    assert!(!contains(&out, |o| matches!(o, Output::Release(_))));
    assert!(s.preempted().is_empty());

    s.take(grow.short());
    let _ = settled(&mut s);
    s.take(Input::Replace {
        computation: Key([2; 32]),
        decls: None,
        snapshots: None,
    });
    let _ = settled(&mut s);
    assert_eq!(s.refused, refused + 1);
    assert_eq!(s.preempted(), vec![RequestId(2)]);
}

/// A lost row may have overwritten a context's value in place: with an overwritten context
/// declared, a request one of whose rows was on the device is preempted and waits; resumed, it
/// starts from what it can map.
#[test]
fn a_lost_row_preempts_its_request_when_a_context_is_overwritten_in_place() {
    let budget = Budget {
        tokens: 64,
        requests: 8,
        queue_depth: 2,
        call_window: 2,
    };
    let mut s = Serving::try_new(ServingConfig {
        groups: 1,
        budget,
        stall: 1000,
        block_size: B,
        max_len: 64,
        max_bound: 16,
        decls: vec![
            ContextDecl::new("kv", Kind::Append, 0, false),
            ContextDecl::new("state", Kind::Overwrite, 0, false),
        ],
        snapshots: vec![1],
        computation: Key([1; 32]),
    })
    .expect("valid parameters");
    let question = computed_on(&mut s, RequestId(7), 0, &[1, 2, 3, 4, 5], 10);
    let _ = answer_next(&mut s, question, 1);
    let out = decide_on(&mut s, 0, &[(RequestId(7), 1)]);
    let mut out = place(&mut s, out);
    let launch = launches(&mut out).pop_front().expect("7's decode step");

    s.take(launch.lost());
    let out = settled(&mut s);
    assert!(contains(
        &out,
        |o| matches!(o, Output::Release(r) if r.request() == RequestId(7))
    ));
    assert!(told(&out).is_empty());
    assert_eq!(s.preempted(), vec![RequestId(7)]);

    // Resumed: it maps the snapshot published at the block boundary and recomputes the rest.
    s.take(Input::Resume {
        request: RequestId(7),
    });
    let out = settled(&mut s);
    assert!(contains(
        &out,
        |o| matches!(o, Output::Map(m) if m.request() == RequestId(7) && m.prefix() == 4)
    ));
}

/// A request whose prompt was computed on one group moves to another with no step in flight:
/// the pool copies what it holds, and its next steps launch on the new group only.
#[test]
fn a_request_moves_to_another_group_between_steps() {
    let mut s = serving_on(2, 2);

    let out = arrive(&mut s, RequestId(7), &[1, 2, 3, 4, 5], 8);
    let _ = answer_next(&mut s, out, 5);
    let out = decide(&mut s, &[(RequestId(7), 5)]);
    let mut out = place(&mut s, out);
    let launch = launches(&mut out)
        .pop_front()
        .expect("the prompt step launches");
    assert_eq!(launch.group(), 0);
    let question = out;

    // With a step on the device, to its own group, or to no group: refused.
    for group in [1, 0, 2] {
        s.take(Input::MoveGroup {
            request: RequestId(7),
            group,
        });
        assert!(settled(&mut s).is_empty());
    }
    assert_eq!(s.refused, 3);

    let _ = finish(&mut s, launch, &[&[10]]);
    s.take(Input::MoveGroup {
        request: RequestId(7),
        group: 1,
    });
    let mut out = settled(&mut s);
    let migrate = match out.pop() {
        Some(Output::Migrate(m)) => m,
        other => panic!("expected the migration, got {other:?}"),
    };
    assert!(out.is_empty());
    assert_eq!(
        (migrate.request(), migrate.from(), migrate.to()),
        (RequestId(7), 0, 1)
    );
    assert_eq!(
        migrate.copied().len(),
        1,
        "the published prompt block is copied"
    );
    s.take(migrate.migrated(vec![40]));
    assert!(settled(&mut s).is_empty());

    // The next step runs on group 1; an answer placing it on group 0 is refused.
    let _ = answer_next(&mut s, question, 1);
    s.dispatch(|requests, groups| {
        let (group, _) = groups
            .split()
            .into_iter()
            .find(|(_, g)| *g == 0)
            .expect("group 0");
        let work = requests
            .split()
            .into_iter()
            .map(|(pick, _)| (pick, NonZeroU32::new(1).expect("a token")))
            .collect();
        vec![(group, work)]
    });
    assert!(contains(&settled(&mut s), |o| matches!(
        o,
        Output::Fault(_)
    )));
    s.dispatch(|requests, groups| {
        let (group, _) = groups
            .split()
            .into_iter()
            .find(|(_, g)| *g == 1)
            .expect("group 1");
        let work = requests
            .split()
            .into_iter()
            .map(|(pick, _)| (pick, NonZeroU32::new(1).expect("a token")))
            .collect();
        vec![(group, work)]
    });
    let out = settled(&mut s);
    assert!(contains(
        &out,
        |o| matches!(o, Output::Grow(g) if g.group() == 1)
    ));
    let mut out = place(&mut s, out);
    let launch = launches(&mut out)
        .pop_front()
        .expect("the decode step launches");
    assert_eq!(launch.group(), 1);
    let out = finish(&mut s, launch, &[&[11]]);
    assert_eq!(told(&out), vec![(RequestId(7), &Event::Tokens(vec![11]))]);

    // The copy's identity binds it in group 1: the pool may reclaim it once no request holds it.
    s.take(Input::Cancelled {
        request: RequestId(7),
    });
    let _ = settled(&mut s);
    s.take(Input::Reclaim { block: 40 });
    assert!(contains(
        &settled(&mut s),
        |o| matches!(o, Output::Reclaim(r) if r.block() == 40 && r.granted())
    ));
}

/// A request that writes nothing to the prefix cache publishes neither the block its prompt
/// fills nor the snapshot of the overwritten context at the boundary it crosses, where one that
/// writes publishes both.
#[test]
fn a_request_that_writes_nothing_publishes_nothing() {
    let published = |no_write: bool| {
        let budget = Budget {
            tokens: 64,
            requests: 8,
            queue_depth: 2,
            call_window: 2,
        };
        let decls = vec![
            ContextDecl::new("kv", Kind::Append, 0, false),
            ContextDecl::new("state", Kind::Overwrite, 0, false),
        ];
        let mut s = Serving::try_new(ServingConfig {
            groups: 1,
            budget,
            stall: 1000,
            block_size: B,
            max_len: 64,
            max_bound: 16,
            decls,
            snapshots: vec![1],
            computation: Key([1; 32]),
        })
        .expect("valid parameters");
        s.take(Input::Arrived(Arrival {
            request: RequestId(7),
            seed: 0,
            stop: stop(4),
            context: NewRequest {
                home: 0,
                prompt: vec![1, 2, 3, 4, 5],
                inputs: Vec::new(),
                salt: Vec::new(),
                skip_reading_prefix_cache: false,
                no_write,
                chain: None,
            },
            continues: false,
            import: None,
        }));
        let out = settled(&mut s);
        let _ = answer_next(&mut s, out, 5);
        let out = decide(&mut s, &[(RequestId(7), 5)]);
        let mut out = place(&mut s, out);
        let launch = launches(&mut out)
            .pop_front()
            .expect("the prompt step launches");
        let _ = answer_next(&mut s, out, 1);
        let out = finish(&mut s, launch, &[&[10]]);
        assert_eq!(told(&out), vec![(RequestId(7), &Event::Tokens(vec![10]))]);
        out.iter()
            .map(|o| match o {
                Output::Publish(p) => p.blocks().len(),
                _ => 0,
            })
            .sum::<usize>()
    };
    assert_eq!(published(false), 2);
    assert_eq!(published(true), 0);
}

/// With every overwritten context snapshotted, a request of a model with a recurrent state
/// decodes to its length: each step lists the snapshots, the prompt's step takes the one at the
/// boundary it crosses, and a decode step inside a block takes none and still commits.
#[test]
fn a_recurrent_request_decodes_to_its_length_with_snapshots() {
    let budget = Budget {
        tokens: 64,
        requests: 8,
        queue_depth: 2,
        call_window: 2,
    };
    let decls = vec![
        ContextDecl::new("kv", Kind::Append, 0, false),
        ContextDecl::new("state", Kind::Overwrite, 0, false),
    ];
    let mut s = Serving::try_new(ServingConfig {
        groups: 1,
        budget,
        stall: 1000,
        block_size: B,
        max_len: 64,
        max_bound: 16,
        decls,
        snapshots: vec![1],
        computation: Key([1; 32]),
    })
    .expect("valid parameters");
    let out = arrive(&mut s, RequestId(7), &[1, 2, 3, 4, 5], 4);
    let _ = answer_next(&mut s, out, 5);
    let out = decide(&mut s, &[(RequestId(7), 5)]);
    let mut out = place(&mut s, out);
    let launch = launches(&mut out)
        .pop_front()
        .expect("the prompt step launches");
    let _ = answer_next(&mut s, out, 1);
    let mut all = finish(&mut s, launch, &[&[10]]);
    let out = answer_next(&mut s, std::mem::take(&mut all), 1);
    all.extend(out);

    for token in [11, 12, 13] {
        let out = decide(&mut s, &[(RequestId(7), 1)]);
        let mut out = place(&mut s, out);
        let launch = launches(&mut out)
            .pop_front()
            .expect("a decode step launches");
        all.extend(answer_next(&mut s, out, 1));
        let out = finish(&mut s, launch, &[&[token]]);
        all.extend(answer_next(&mut s, out, 1));
    }
    let tokens: Vec<Token> = told(&all)
        .into_iter()
        .filter_map(|(_, event)| match event {
            Event::Tokens(tokens) => Some(tokens.clone()),
            _ => None,
        })
        .flatten()
        .collect();
    assert_eq!(tokens, [10, 11, 12, 13]);
    assert!(told(&all).contains(&(RequestId(7), &Event::End(End::Stopped))));
}

/// Requests 1 and 2 decided together, and the pool's reservations of each, request 1's first.
fn decided_pair(s: &mut Serving) -> (Grow, Grow) {
    let out = arrive(s, RequestId(1), &[1, 2, 3, 4, 5], 2);
    let _ = answer_next(s, out, 5);
    let out = arrive(s, RequestId(2), &[11, 12, 13, 14, 15, 16], 2);
    let _ = answer_next(s, out, 6);
    let out = decide(s, &[(RequestId(1), 5), (RequestId(2), 6)]);
    let mut grows: Vec<Grow> = out
        .into_iter()
        .filter_map(|output| match output {
            Output::Grow(grow) => Some(grow),
            _ => None,
        })
        .collect();
    let second = grows.pop().expect("request 2's reservation");
    let first = grows.pop().expect("request 1's reservation");
    assert_eq!(
        (first.request(), second.request()),
        (RequestId(1), RequestId(2))
    );
    (first, second)
}

/// The requests of the rows of `launch`.
fn rows_of(launch: &Launch) -> Vec<RequestId> {
    launch.rows().iter().map(|row| row.request).collect()
}

/// A row whose placement the pool withholds is set aside: the placed rest of the answer launches
/// at once, the next decision is lent, the late placement launches nothing by itself, and the
/// row launches as the next decision's open answer, before the schedule is asked; both requests
/// then run to their end and leave nothing held.
#[test]
fn a_deferred_row_launches_the_rest_and_rejoins_the_next_decision_once_placed() {
    let mut s = serving(2);
    let (first, second) = decided_pair(&mut s);
    s.take(first.placed());
    let out = settled(&mut s);
    assert!(!contains(&out, |o| matches!(o, Output::Launch(_))));

    s.take(Input::Defer {
        request: RequestId(2),
    });
    let mut out = settled(&mut s);
    let launched = launches(&mut out)
        .pop_front()
        .expect("request 1's step launches");
    assert_eq!(rows_of(&launched), vec![RequestId(1)]);
    assert!(!s.deciding());
    assert_eq!(
        s.contexts.requests()[1].steps.len(),
        1,
        "request 2 keeps its reservation"
    );

    // The placement arrives late: the row stays aside until a decision.
    s.take(second.placed());
    let out = settled(&mut s);
    assert!(!contains(&out, |o| matches!(o, Output::Launch(_))));

    // The next decision launches the row set aside before the schedule is asked, which then
    // finds request 2 in flight, no candidate of its decision.
    let mut lent: Vec<RequestId> = Vec::new();
    s.dispatch(|requests, _| {
        lent = requests.split().into_iter().map(|(_, id)| id).collect();
        Vec::new()
    });
    let mut out = settled(&mut s);
    assert!(!lent.contains(&RequestId(2)), "{lent:?}");
    let rejoined = launches(&mut out)
        .pop_front()
        .expect("request 2's step launches");
    assert_eq!(rows_of(&rejoined), vec![RequestId(2)]);

    let _ = finish(&mut s, launched, &[&[6]]);
    let _ = finish(&mut s, rejoined, &[&[17]]);
    // Both steps ended: no reservation, no row and no step of either is left.
    assert!(s.aside.is_empty() && s.pending.is_none());
    for (_, slot) in s.held() {
        let entry = s.entries[slot].as_ref().expect("held");
        assert!(!entry.reserved && entry.rows == 0, "{entry:?}");
        assert!(s.contexts.requests()[slot].steps.is_empty());
    }
}

/// A row set aside whose request ends, or that a withdrawal takes back, while the pool has not
/// answered it launches nothing. Withdrawn, its reserved positions are released with the pool's
/// late placement, as the withdrawal of a reservation the pool has not answered does. Ended, they
/// are never released, since the pool gives them up if it answers short: the request is
/// forgotten, and the pool frees them with the owner's table. Nothing of it is held.
#[test]
fn an_aside_row_ended_or_withdrawn_before_its_late_placement_leaves_nothing_held() {
    for withdraw in [false, true] {
        let mut s = serving(2);
        let (first, second) = decided_pair(&mut s);
        s.take(first.placed());
        let _ = settled(&mut s);
        s.take(Input::Defer {
            request: RequestId(2),
        });
        let mut out = settled(&mut s);
        let launched = launches(&mut out)
            .pop_front()
            .expect("request 1's step launches");

        if withdraw {
            s.take(Input::Withdraw);
        } else {
            s.take(Input::Cancelled {
                request: RequestId(2),
            });
        }
        let mut out = settled(&mut s);
        assert!(s.aside.is_empty());

        s.take(second.placed());
        out.extend(settled(&mut s));
        assert!(!contains(&out, |o| matches!(o, Output::Launch(_))));
        assert_eq!(
            contains(
                &out,
                |o| matches!(o, Output::Release(r) if r.request() == RequestId(2))
            ),
            withdraw,
            "request 2's reserved positions are released only when withdrawn ({withdraw})"
        );
        assert_eq!(
            contains(
                &out,
                |o| matches!(o, Output::Forget(f) if f.request() == RequestId(2))
            ),
            !withdraw,
            "an ended request 2 is forgotten ({withdraw})"
        );
        let slot = s.slot(RequestId(2));
        assert!(
            slot.is_none_or(|slot| s.contexts.requests()[slot].steps.is_empty()),
            "request 2 holds no step"
        );
        let _ = finish(&mut s, launched, &[&[6]]);
    }
}

/// A row is set aside only from an open answer of more than one row, while the pool has not
/// placed it, and only once.
#[test]
fn a_row_is_set_aside_once_only_while_its_placement_is_outstanding_beside_another_row() {
    let mut s = serving(2);
    let out = arrive(&mut s, RequestId(1), &[1, 2, 3, 4, 5], 2);
    let _ = answer_next(&mut s, out, 5);
    let _ = decide(&mut s, &[(RequestId(1), 5)]);
    let refused = s.refused;
    s.take(Input::Defer {
        request: RequestId(1),
    });
    let _ = settled(&mut s);
    assert_eq!(
        s.refused,
        refused + 1,
        "an answer of one row sets nothing aside"
    );

    let mut s = serving(2);
    let (first, _second) = decided_pair(&mut s);
    s.take(first.placed());
    let _ = settled(&mut s);
    let refused = s.refused;
    s.take(Input::Defer {
        request: RequestId(1),
    });
    let _ = settled(&mut s);
    assert_eq!(s.refused, refused + 1, "a placed row is not set aside");
    s.take(Input::Defer {
        request: RequestId(2),
    });
    let _ = settled(&mut s);
    s.take(Input::Defer {
        request: RequestId(2),
    });
    let _ = settled(&mut s);
    assert_eq!(s.refused, refused + 2, "a row aside is not set aside again");
}

/// `DualArenaReliefIsolation` and `NoZeroPagePreemption`: an `rw` (`Mutable`) shortage never
/// evicts or credits `ro` (`Immutable`) cached blocks, post-preemption `reclaim_unheld` skips
/// `Immutable`, and every victim selected by `plan_shortage_relief` holds strictly positive
/// `held_rw` pages.
#[test]
fn dual_arena_relief_isolation_and_no_zero_page_preemption() {
    assert!(!cache_role_reclaimable(
        ArenaRole::Mutable,
        ArenaRole::Immutable
    ));
    assert!(cache_role_reclaimable(
        ArenaRole::Mutable,
        ArenaRole::Mutable
    ));
    assert!(cache_role_reclaimable(
        ArenaRole::Immutable,
        ArenaRole::Immutable
    ));
    assert!(!reclaim_unheld_after_preempt_allowed(ArenaRole::Immutable));
    assert!(reclaim_unheld_after_preempt_allowed(ArenaRole::Mutable));

    let candidates = vec![
        ReliefCandidate {
            request: RequestId(1),
            held_rw: 0,
            held_ro: 16,
            is_continuation: false,
            waiting_room: true,
            oversized: true,
        },
        ReliefCandidate {
            request: RequestId(2),
            held_rw: 4,
            held_ro: 0,
            is_continuation: false,
            waiting_room: true,
            oversized: true,
        },
        ReliefCandidate {
            request: RequestId(3),
            held_rw: 2,
            held_ro: 0,
            is_continuation: true,
            waiting_room: true,
            oversized: false,
        },
    ];
    let plan = plan_shortage_relief(&ShortageContext {
        short_req: RequestId(1),
        short_is_continuation: false,
        shortage_role: ArenaRole::Mutable,
        cache_role: ArenaRole::Immutable,
        candidates: &candidates,
        growing: true,
        import_deadlock: false,
        alone: false,
        returning: false,
    });
    assert!(!plan.evict_cache);
    assert!(!plan.reclaim_unheld_after_preempt);
    assert_eq!(plan.victims, vec![RequestId(2)]);

    // Under `growing && import_deadlock`, non-continuation holders yield while zero-page
    // candidates and continuations are excluded.
    let plan_import = plan_shortage_relief(&ShortageContext {
        short_req: RequestId(3),
        short_is_continuation: true,
        shortage_role: ArenaRole::Mutable,
        cache_role: ArenaRole::Immutable,
        candidates: &candidates,
        growing: true,
        import_deadlock: true,
        alone: false,
        returning: false,
    });
    assert_eq!(plan_import.victims, vec![RequestId(2)]);
}

/// `ShortWaitExclusionAndWake`: `Input::DeferShortage` removes a ready request from decision
/// candidates while preserving its demand, and `Input::WakeShortage` restores it.
#[test]
fn shortage_defer_excludes_from_candidates_and_wake_restores_demand() {
    let mut s = serving(2);
    let out1 = arrive(&mut s, RequestId(1), &[1, 2, 3, 4, 5], 2);
    let _ = answer_next(&mut s, out1, 5);
    let out2 = arrive(&mut s, RequestId(2), &[6, 7, 8, 9, 10], 2);
    let _ = answer_next(&mut s, out2, 5);

    let (ready, _) = s.candidates();
    assert_eq!(ready, vec![RequestId(1), RequestId(2)]);

    s.take(Input::DeferShortage {
        request: RequestId(1),
    });
    let _ = settled(&mut s);
    assert!(s.is_shortage_waiting(RequestId(1)));
    assert!(!s.is_shortage_waiting(RequestId(2)));
    let (ready, _) = s.candidates();
    assert_eq!(ready, vec![RequestId(2)]);

    s.take(Input::WakeShortage { group: None });
    let _ = settled(&mut s);
    assert!(!s.is_shortage_waiting(RequestId(1)));
    let (ready, _) = s.candidates();
    assert_eq!(ready, vec![RequestId(1), RequestId(2)]);
}

/// `NoZeroPlacedBusySpin`: `withheld_due_at` returns `None` while zero rows of the open answer
/// are placed, and returns `Some(asked + bound)` once at least one row is placed beside an
/// unplaced row (and `None` when paused).
#[test]
fn withheld_due_at_returns_none_when_zero_rows_placed() {
    let mut s = serving(2);
    let (first, second) = decided_pair(&mut s);
    assert!(!s.has_deferrable_withheld());
    assert_eq!(s.withheld_due_at(false, Some(1_000), 500), None);

    s.take(first.placed());
    let _ = settled(&mut s);
    assert!(s.has_deferrable_withheld());
    assert_eq!(s.withheld_due_at(false, Some(1_000), 500), Some(1_500));
    assert_eq!(s.withheld_due_at(true, Some(1_000), 500), None);
    assert_eq!(s.withheld_due_at(false, None, 500), None);

    // Placing the last row launches the answer, so no withheld deadline remains.
    s.take(second.placed());
    let _ = settled(&mut s);
    assert!(!s.has_deferrable_withheld());
    assert_eq!(s.withheld_due_at(false, Some(1_000), 500), None);
}

/// Pending import ordering, admission gate, and submission/shortage-wait transitions live inside
/// `Serving`.
#[test]
fn pending_import_order_and_admission_gate() {
    let mut s = serving(2);
    assert!(!s.has_pending_imports());
    assert!(s.allow_admission(false));

    let a = Arrival {
        request: RequestId(10),
        seed: 0,
        stop: Stop {
            max_tokens: 4,
            min_tokens: 0,
            ignore_eos: true,
            eos: Vec::new(),
        },
        context: NewRequest {
            home: 0,
            prompt: vec![1, 2, 3, 4, 5],
            inputs: Vec::new(),
            salt: Vec::new(),
            skip_reading_prefix_cache: true,
            no_write: false,
            chain: None,
        },
        continues: false,
        import: Some(4),
    };
    let b = Arrival {
        request: RequestId(11),
        seed: 0,
        stop: Stop {
            max_tokens: 4,
            min_tokens: 0,
            ignore_eos: true,
            eos: Vec::new(),
        },
        context: NewRequest {
            home: 0,
            prompt: vec![1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13],
            inputs: Vec::new(),
            salt: Vec::new(),
            skip_reading_prefix_cache: true,
            no_write: false,
            chain: None,
        },
        continues: false,
        import: Some(12),
    };
    s.take(Input::Arrived(a));
    let _ = settled(&mut s);
    s.take(Input::Arrived(b));
    let _ = settled(&mut s);

    assert!(s.has_pending_imports());
    assert!(!s.allow_admission(false));
    assert!(s.allow_admission(true));
    assert_eq!(
        s.pending_import_order(),
        vec![(RequestId(11), 0, 12), (RequestId(10), 0, 4)]
    );

    s.take(Input::ImportSubmitted {
        request: RequestId(11),
    });
    let _ = settled(&mut s);
    assert!(s.is_import_submitted(RequestId(11)));
    assert_eq!(s.pending_import_order(), vec![(RequestId(10), 0, 4)]);

    s.take(Input::DeferShortage {
        request: RequestId(11),
    });
    let _ = settled(&mut s);
    assert!(!s.is_import_submitted(RequestId(11)));
    assert!(s.is_shortage_waiting(RequestId(11)));
    assert_eq!(s.pending_import_order(), vec![(RequestId(10), 0, 4)]);

    s.take(Input::WakeShortage { group: None });
    let _ = settled(&mut s);
    assert_eq!(
        s.pending_import_order(),
        vec![(RequestId(11), 0, 12), (RequestId(10), 0, 4)]
    );
}

#[test]
fn import_short_retry_and_park_leave_other_shortage_parked_requests_untouched() {
    let mut s = serving_on(2, 2);
    let a = Arrival {
        request: RequestId(10),
        context: NewRequest {
            home: 0,
            prompt: vec![1; 8],
            inputs: Vec::new(),
            salt: Vec::new(),
            skip_reading_prefix_cache: true,
            no_write: false,
            chain: None,
        },
        seed: 0,
        stop: Stop {
            max_tokens: 4,
            min_tokens: 0,
            eos: Vec::new(),
            ignore_eos: false,
        },
        continues: false,
        import: Some(8),
    };
    let b = Arrival {
        request: RequestId(11),
        context: NewRequest {
            home: 1,
            prompt: vec![2; 12],
            inputs: Vec::new(),
            salt: Vec::new(),
            skip_reading_prefix_cache: true,
            no_write: false,
            chain: None,
        },
        seed: 0,
        stop: Stop {
            max_tokens: 4,
            min_tokens: 0,
            eos: Vec::new(),
            ignore_eos: false,
        },
        continues: false,
        import: Some(12),
    };
    s.take(Input::Arrived(a));
    let _ = settled(&mut s);
    s.take(Input::Arrived(b));
    let _ = settled(&mut s);

    // Park request 11 (group 1) on shortage and submit request 10 (group 0).
    s.take(Input::ImportSubmitted {
        request: RequestId(11),
    });
    s.take(Input::ImportShort {
        request: RequestId(11),
        park: true,
    });
    s.take(Input::ImportSubmitted {
        request: RequestId(10),
    });
    let _ = settled(&mut s);
    assert!(s.is_shortage_waiting(RequestId(11)));
    assert!(s.is_import_submitted(RequestId(10)));

    // Immediate retry (`park: false`) clears `import_submitted` on request 10 alone without
    // waking the unrelated shortage-parked request 11 in group 1.
    s.take(Input::ImportShort {
        request: RequestId(10),
        park: false,
    });
    let _ = settled(&mut s);
    assert!(!s.is_import_submitted(RequestId(10)));
    assert!(!s.is_shortage_waiting(RequestId(10)));
    assert!(
        s.is_shortage_waiting(RequestId(11)),
        "ImportShort(park=false) must never wake unrelated shortage-parked requests"
    );
    assert_eq!(s.pending_import_order(), vec![(RequestId(10), 0, 8)]);
}

#[test]
fn replace_non_monotonic_computation_rehits_original_blocks() {
    let mut s = serving(2);
    let prompt = [1, 2, 3, 4, 5];

    // Publish one full block under computation A = Key([1; 32]).
    let out = arrive(&mut s, RequestId(1), &prompt, 4);
    let _ = answer_next(&mut s, out, 5);
    let out = decide(&mut s, &[(RequestId(1), 5)]);
    let mut out = place(&mut s, out);
    let launch = launches(&mut out).pop_front().expect("prompt launches");
    let out = finish(&mut s, launch, &[&[10]]);
    assert!(contains(
        &out,
        |o| matches!(o, Output::Publish(p) if p.blocks().len() == 1)
    ));
    s.take(Input::Cancelled {
        request: RequestId(1),
    });
    let _ = settled(&mut s);

    // Replace to B = Key([2; 32]): request 2 starts at prefix 0 (no hit on A's block).
    s.take(Input::Replace {
        computation: Key([2; 32]),
        decls: None,
        snapshots: None,
    });
    let _ = settled(&mut s);
    let out = arrive(&mut s, RequestId(2), &prompt, 4);
    assert!(contains(
        &out,
        |o| matches!(o, Output::Map(m) if m.request() == RequestId(2) && m.prefix() == 0 && m.blocks().is_empty())
    ));
    s.take(Input::Cancelled {
        request: RequestId(2),
    });
    let _ = settled(&mut s);

    // Replace back to A = Key([1; 32]): request 3 re-hits A's cached block (prefix == B == 4).
    s.take(Input::Replace {
        computation: Key([1; 32]),
        decls: None,
        snapshots: None,
    });
    let _ = settled(&mut s);
    let out = arrive(&mut s, RequestId(3), &prompt, 4);
    assert!(contains(
        &out,
        |o| matches!(o, Output::Map(m) if m.request() == RequestId(3) && m.prefix() == B && m.blocks().len() == 1)
    ));
}

#[test]
fn set_publishing_false_suppresses_publish_and_snapshots_during_trial() {
    let budget = Budget {
        tokens: 64,
        requests: 8,
        queue_depth: 2,
        call_window: 2,
    };
    let mut s = Serving::try_new(ServingConfig {
        groups: 1,
        budget,
        stall: 1000,
        block_size: B,
        max_len: 64,
        max_bound: 16,
        decls: vec![
            ContextDecl::new("kv", Kind::Append, 0, false),
            ContextDecl::new("state", Kind::Overwrite, 0, false),
        ],
        snapshots: vec![1],
        computation: Key([1; 32]),
    })
    .expect("valid parameters");

    // Pre-trial commit publishes KV block + recurrent snapshot under Key([1; 32]).
    let out = arrive(&mut s, RequestId(1), &[1, 2, 3, 4, 5], 4);
    let _ = answer_next(&mut s, out, 5);
    let out = decide(&mut s, &[(RequestId(1), 5)]);
    let mut out = place(&mut s, out);
    let launch = launches(&mut out).pop_front().expect("pre-trial launch");
    let out = finish(&mut s, launch, &[&[10]]);
    let pre_trial_pubs: usize = out
        .iter()
        .map(|o| match o {
            Output::Publish(p) => p.blocks().len(),
            _ => 0,
        })
        .sum();
    assert_eq!(pre_trial_pubs, 2);
    s.take(Input::Cancelled {
        request: RequestId(1),
    });
    let _ = settled(&mut s);

    // Pause publication for a trial with unchanged computation Key([1; 32]).
    s.take(Input::SetPublishing { publishing: false });
    let _ = settled(&mut s);
    assert!(!s.contexts().publishing());

    let out = arrive(&mut s, RequestId(2), &[9, 8, 7, 6, 5], 4);
    let _ = answer_next(&mut s, out, 5);
    let out = decide(&mut s, &[(RequestId(2), 5)]);
    let mut out = place(&mut s, out);
    let launch = launches(&mut out).pop_front().expect("trial launch");
    let out = finish(&mut s, launch, &[&[20]]);
    assert!(
        !contains(&out, |o| matches!(o, Output::Publish(_))),
        "trial commits while !publishing must emit no Publish"
    );

    // Resume publication and roll back via Replace with the same computation Key([1; 32]):
    // request 2 is preempted, its trial blocks are absent from shared, and pre-trial blocks hit.
    s.take(Input::SetPublishing { publishing: true });
    let _ = settled(&mut s);
    s.take(Input::Replace {
        computation: Key([1; 32]),
        decls: None,
        snapshots: None,
    });
    let _ = settled(&mut s);
    assert_eq!(s.preempted(), vec![RequestId(2)]);

    // Resuming request 2 maps zero blocks (its trial computation never entered shared).
    s.take(Input::Resume {
        request: RequestId(2),
    });
    let out = settled(&mut s);
    assert!(contains(
        &out,
        |o| matches!(o, Output::Map(m) if m.request() == RequestId(2) && m.prefix() == 0 && m.blocks().is_empty())
    ));

    // A fresh request sharing the pre-trial prompt still re-hits the pre-trial trusted blocks!
    let out = arrive(&mut s, RequestId(3), &[1, 2, 3, 4, 9], 4);
    assert!(contains(
        &out,
        |o| matches!(o, Output::Map(m) if m.request() == RequestId(3) && m.prefix() == B && m.blocks().len() == 2)
    ));
}

#[test]
fn resolve_shortage_stall_wakes_stalled_dp_group_while_other_dp_group_is_active() {
    let mut s = serving_on(2, 2);

    // Admit two requests on group 0 and commit one step for each so both hold positions, then
    // admit one request on group 1 that stays ready (`!shortage_wait`).
    for (req_id, home, prompt) in [
        (RequestId(1), 0usize, vec![1, 2, 3, 4, 5]),
        (RequestId(2), 0usize, vec![6, 7, 8, 9, 10]),
        (RequestId(3), 1usize, vec![11, 12, 13, 14, 15]),
    ] {
        s.take(Input::Arrived(Arrival {
            request: req_id,
            seed: 0,
            stop: stop(4),
            context: NewRequest {
                home,
                prompt,
                inputs: Vec::new(),
                salt: Vec::new(),
                skip_reading_prefix_cache: true,
                no_write: false,
                chain: None,
            },
            continues: false,
            import: None,
        }));
        let out = settled(&mut s);
        let _ = answer_next(&mut s, out, 5);
    }

    // Commit one step for each request on its own home group so all three hold committed positions
    // (`n > 0`) and have ready decode work.
    s.dispatch(|requests, groups| {
        let mut g_iter = groups.split().into_iter();
        let (g0, _) = g_iter.next().expect("group 0");
        let (g1, _) = g_iter.next().expect("group 1");
        let mut w0 = Vec::new();
        let mut w1 = Vec::new();
        for (pick, id) in requests.split() {
            let n = NonZeroU32::new(5).unwrap();
            if id == RequestId(3) {
                w1.push((pick, n));
            } else {
                w0.push((pick, n));
            }
        }
        vec![(g0, w0), (g1, w1)]
    });
    let out = settled(&mut s);
    let mut out = place(&mut s, out);
    let mut ls = launches(&mut out);
    let launch_a = ls.pop_front().expect("first launch");
    let launch_b = ls.pop_front().expect("second launch");
    for launch in [launch_a, launch_b] {
        let n_rows = launch.rows().len();
        let toks: Vec<&[Token]> = if n_rows == 2 {
            vec![&[21], &[22]]
        } else {
            vec![&[23]]
        };
        let _ = finish(&mut s, launch, &toks);
    }

    // Park BOTH group 0 requests in `shortage_wait`, leaving group 1's request 3 ready and
    // unparked.
    s.take(Input::DeferShortage {
        request: RequestId(1),
    });
    let _ = settled(&mut s);
    s.take(Input::DeferShortage {
        request: RequestId(2),
    });
    let _ = settled(&mut s);
    assert!(s.is_shortage_waiting(RequestId(1)));
    assert!(s.is_shortage_waiting(RequestId(2)));
    assert!(!s.is_shortage_waiting(RequestId(3)));

    // While group 0 itself is still returning, ResolveShortageStall must NOT wake group 0.
    s.take(Input::ResolveShortageStall {
        returning_groups: vec![0, 1],
    });
    let _ = settled(&mut s);
    assert!(s.is_shortage_waiting(RequestId(1)));
    assert!(s.is_shortage_waiting(RequestId(2)));

    // Once group 0 has nothing returning — even while group 1 is BOTH returning (`&[1]`) AND has
    // an unparked ready request (`RequestId(3)`) — group 0 MUST wake so relief can preempt a
    // holder on group 0 instead of deadlocking.
    s.take(Input::ResolveShortageStall {
        returning_groups: vec![1],
    });
    let _ = settled(&mut s);
    assert!(!s.is_shortage_waiting(RequestId(1)));
    assert!(!s.is_shortage_waiting(RequestId(2)));
    assert!(!s.is_shortage_waiting(RequestId(3)));
}

/// When a multi-token speculative step fills and publishes a block read-only while hitting
/// `max_tokens` (or EOS) on an earlier token (`stop_idx < tokens.len() - 1`), `Requests::rec_pos`
/// truncates to `stop_pos < m` while `Contexts` committed `m` (publishing `< m` read-only and
/// keeping/releasing blocks around `m`). `Serving::committed()` must preserve `m` across
/// `Serving::end()` until `Forget` so queued rows restate into writable blocks `[m, m + bound)`.
#[test]
fn committed_preserves_context_position_past_stop_truncation() {
    // Block size `B = 4`, `call_window = 2`.
    // Prompt len 5 (`0..5`, fills block 0), `max_tokens = 3`:
    //   prefill (0..5) -> emits gen #1 (`computed = 5`).
    //   step 1 (5..9, bound=4) + pipelined step 2 (9..13, bound=4, touches block 3 at pos 12).
    //   step 1 commits 3 tokens (`5..8`, `m = 8`):
    //     - fills block 1 (`4..8`) -> publishes `(0, 1)` read-only
    //     - rejects 1 draft -> pulls step 2 back to `8..12` (block 2) and releases block 3 `(0, 3)`
    //     - `max_tokens = 3` hits on `stop_idx = 1` (gen #2, #3) -> `Requests::rec_pos = 7` (< 8!)
    let mut s = serving(2);
    let id = RequestId(77);
    let outs = arrive(&mut s, id, &[1, 2, 3, 4, 5], 3);
    let _ = answer_next(&mut s, outs, 5);

    let outs = decide(&mut s, &[(id, 5)]);
    let mut outs = place(&mut s, outs);
    let prefill = launches(&mut outs).pop_front().expect("prefill launch");
    let outs = answer_next(&mut s, outs, 4);
    let _ = outs;

    let outs = finish(&mut s, prefill, &[&[101]]);
    let _ = answer_next(&mut s, outs, 4);

    let outs = decide(&mut s, &[(id, 4)]);
    let mut outs = place(&mut s, outs);
    let step1 = launches(&mut outs).pop_front().expect("step 1 launch");
    let _ = answer_next(&mut s, outs, 4);

    let outs = decide(&mut s, &[(id, 4)]);
    let mut outs = place(&mut s, outs);
    let step2 = launches(&mut outs).pop_front().expect("step 2 launch");
    assert_eq!(step2.rows()[0].base, 9);
    assert_eq!(step2.rows()[0].bound, 4);

    // Step 1 commits 3 tokens (`m = 8`): publishes block 1, releases block 3, stops at gen #3
    // (`stop_idx = 1`, `Requests::rec_pos = 7 < 8`).
    let step1_outs = finish(&mut s, step1, &[&[102, 103, 104]]);
    assert!(
        step1_outs.iter().any(|o| matches!(
            o,
            Output::Publish(p) if p.blocks().iter().any(|&(c, k, _)| c == 0 && k == 1)
        )),
        "step 1 reaching pos 8 must publish block 1 read-only: {step1_outs:?}"
    );
    assert!(
        step1_outs
            .iter()
            .any(|o| matches!(o, Output::Release(r) if r.cells().contains(&(0, 3)))),
        "step 1 rejecting 1 draft must release trailing block 3: {step1_outs:?}"
    );
    assert!(s.view(id).is_none(), "ended request has no running view");
    assert_eq!(
        s.requests().get(id).map(|r| r.computed()),
        Some(7),
        "Requests::rec_pos truncates to stop_pos = 7 (inside published block 1)"
    );
    assert_eq!(
        s.committed(id),
        Some(8),
        "Serving::committed must retain Contexts committed position 8 until Forget"
    );

    // Retiring the queued step 2 forgets the request and clears `committed`.
    let _ = finish(&mut s, step2, &[&[200]]);
    assert_eq!(s.committed(id), None);
}

/// Regression for 247x GDN checkpoint bloat under long chunked prefill (`checkpoint_interval`
/// ignored by `Serving` and `Scheduler::checkpoint`):
/// 1. `should_snapshot` across a 128K schedule (`block_size = 64`, `chunk = 512`,
///    `checkpoint_interval = 131_072`) skips every intermediate chunk and keeps only `131_072`
///    (1 checkpoint for `131_073`, or `last = 131_008` + `131_072` for exact multiple `131_072`).
/// 2. Live `Serving` with `Input::SetCheckpointInterval` skips intermediate overwritten snapshots
///    in both `checkpoint_position` (for `Grow`) and `Output::Publish` (for `Commit`), while
///    keeping `Grow`/`Commit` synchronized across an in-flight `SetCheckpointInterval` retune.
#[test]
fn checkpoint_interval_skips_intermediate_prefill_snapshots_and_keeps_128k_boundaries_and_retune() {
    // 1. Exact 128K Qwen3.6 schedule math (`block_size = 64`, `chunk = 512`, `interval = 131_072`):
    //    - `prompt = 131_073` (non-multiple of 64): across all 257 chunks, ONLY the final chunk
    //      ending at 131_073 snapshots boundary 131_072 -> exactly 1 GDN checkpoint.
    let block = 64usize;
    let chunk = 512usize;
    let interval = 131_072usize;
    let mut kept_non_mult = Vec::new();
    let mut pos = 0usize;
    let prompt_non_mult = 131_073usize;
    while pos < prompt_non_mult {
        let next = (pos + chunk).min(prompt_non_mult);
        if should_snapshot(pos, next, prompt_non_mult, 0, block, interval) {
            kept_non_mult.push((next / block) * block);
        }
        pos = next;
    }
    assert_eq!(
        kept_non_mult,
        vec![131_072],
        "128K+1 prompt with checkpoint_interval=128K must keep exactly 1 GDN checkpoint"
    );

    //    - `prompt = 131_072` (exact multiple of 64, split at `last = 131_008` by `end_at_reach`):
    //      zero intermediate checkpoints across `[0..130_560)`, keeping only `131_008` (for
    //      identical prompt reissue) and `131_072` (for continuations).
    let mut kept_exact = Vec::new();
    let prompt_exact = 131_072usize;
    let mut base = 0usize;
    while base < 130_560 {
        let next = base + chunk;
        if should_snapshot(base, next, prompt_exact, 0, block, interval) {
            kept_exact.push((next / block) * block);
        }
        base = next;
    }
    if should_snapshot(130_560, 131_008, prompt_exact, 0, block, interval) {
        kept_exact.push(131_008);
    }
    if should_snapshot(131_008, 131_072, prompt_exact, 0, block, interval) {
        kept_exact.push(131_072);
    }
    assert_eq!(
        kept_exact,
        vec![131_008, 131_072],
        "exact 128K prompt must skip all 255 intermediate chunks and keep only last + prompt end"
    );

    // 2. End-to-end `Serving` state machine check with `[Append, Overwrite]`, `block_size = 4`,
    //    `checkpoint_interval = 32`, prompt length 33 in 8-token chunks:
    //    - Chunks `[0,8)`, `[8,16)`, `[16,24)` must emit ZERO overwritten snapshots (`ctx == 1`)
    //      and report `checkpoint_position == 0`.
    //    - Chunk `[24,32)` (multiple of 32) must report `checkpoint_position == 8` and publish
    //      overwritten snapshot `(1, 7)`.
    //    - Mid-flight `SetCheckpointInterval { interval: 4 }` during chunk `[8,16)` must NOT
    //      cause `[8,16)` to commit a snapshot that `Grow` did not place, and takes effect only
    //      at the next idle step boundary (`[16,24)`).
    let mut s = Serving::try_new(ServingConfig {
        groups: 1,
        budget: Budget {
            tokens: 32,
            requests: 4,
            queue_depth: 2,
            call_window: 2,
        },
        stall: 100,
        block_size: 4,
        max_len: 64,
        max_bound: 16,
        decls: vec![ContextDecl::append(), ContextDecl::overwrite()],
        snapshots: vec![1],
        computation: Key([0; 32]),
    })
    .unwrap();
    s.take(Input::SetCheckpointInterval { interval: 32 });
    assert_eq!(s.checkpoint_interval(), 32);

    let id = RequestId(901);
    let prompt_tokens: Vec<Token> = (1..=33).collect();
    let outs = arrive(&mut s, id, &prompt_tokens, 6);
    let _ = answer_next(&mut s, outs, 8);

    // Chunk 1: `[0, 8)` — `checkpoint_position` is 0, Publish has NO overwritten snapshot (`ctx == 1`).
    let outs = decide(&mut s, &[(id, 8)]);
    assert_eq!(s.checkpoint_position(id, 0, 8), 0);
    let mut outs = place(&mut s, outs);
    let step1 = launches(&mut outs).pop_front().unwrap();
    let _ = answer_next(&mut s, outs, 8);
    let out1 = finish(&mut s, step1, &[&[0; 0]]);
    assert!(
        !out1.iter().any(|o| matches!(
            o,
            Output::Publish(p) if p.blocks().iter().any(|&(c, _, _)| c == 1)
        )),
        "chunk [0,8) under interval=32 must not publish overwritten snapshot: {out1:?}"
    );
    let _ = answer_next(&mut s, out1, 8);

    // Chunk 2: `[8, 16)` — retune `SetCheckpointInterval(4)` WHILE `[8,16)` is already in flight.
    // `Grow` saw `interval = 32` (`checkpoint_position == 0`), so `Commit` must also skip snapshot.
    let outs = decide(&mut s, &[(id, 8)]);
    assert_eq!(s.checkpoint_position(id, 8, 16), 0);
    let mut outs = place(&mut s, outs);
    let step2 = launches(&mut outs).pop_front().unwrap();
    let _ = answer_next(&mut s, outs, 8);
    s.take(Input::SetCheckpointInterval { interval: 4 });
    assert_eq!(s.checkpoint_interval(), 4);
    let out2 = finish(&mut s, step2, &[&[0; 0]]);
    assert!(
        !out2.iter().any(|o| matches!(
            o,
            Output::Publish(p) if p.blocks().iter().any(|&(c, _, _)| c == 1)
        )),
        "in-flight chunk [8,16) must retain pre-retune interval=32 so Grow and Commit agree: {out2:?}"
    );
    let _ = answer_next(&mut s, out2, 8);

    // Chunk 3: `[16, 24)` — picked from idle after retune, so `interval = 4` now takes effect!
    let outs = decide(&mut s, &[(id, 8)]);
    assert_eq!(s.checkpoint_position(id, 16, 24), 6);
    let mut outs = place(&mut s, outs);
    let step3 = launches(&mut outs).pop_front().unwrap();
    let _ = answer_next(&mut s, outs, 8);
    let out3 = finish(&mut s, step3, &[&[0; 0]]);
    assert!(
        out3.iter().any(|o| matches!(
            o,
            Output::Publish(p) if p.blocks().iter().any(|&(c, k, _)| c == 1 && k == 5)
        )),
        "idle chunk [16,24) after retune(4) must publish overwritten snapshot at boundary 24 (cell 5): {out3:?}"
    );
}

/// Regression for Curve 3 `S6` (`request=416` `Cause::Position` on class 1 position 96): when a
/// schedule-switch trial calls `SetPublishing(false)` before `Grow` and `CommitSchedule` restores
/// `SetPublishing(true)` before the in-flight step lands in `land_row`, `checkpoint_position` must
/// still report the checkpoint position during `SetPublishing(false)` so `Grow` allocates the
/// overwritten slot that `land_row` will publish — while still skipping intermediate chunks under
/// `checkpoint_interval`.
#[test]
fn checkpoint_position_allocates_across_trial_set_publishing_toggle() {
    let mut s = Serving::try_new(ServingConfig {
        groups: 1,
        budget: Budget {
            tokens: 32,
            requests: 4,
            queue_depth: 2,
            call_window: 2,
        },
        stall: 100,
        block_size: 4,
        max_len: 64,
        max_bound: 16,
        decls: vec![ContextDecl::append(), ContextDecl::overwrite()],
        snapshots: vec![1],
        computation: Key([0; 32]),
    })
    .unwrap();
    s.take(Input::SetCheckpointInterval { interval: 32 });

    let id = RequestId(902);
    let prompt_tokens: Vec<Token> = (1..=16).collect();
    let outs = arrive(&mut s, id, &prompt_tokens, 8);
    let _ = answer_next(&mut s, outs, 16);

    // Pause publishing (`Message::SwitchSchedule` trial) before picking the step that crosses the
    // prompt end `[0, 16)` (boundary 16 = table position 4, cell 3).
    s.take(Input::SetPublishing { publishing: false });
    let outs = decide(&mut s, &[(id, 16)]);
    assert_eq!(
        s.checkpoint_position(id, 0, 16),
        4,
        "Grow during SetPublishing(false) trial must still allocate checkpoint slot for boundary 16"
    );
    // Intermediate prefill chunk `[0, 4)` below `last = 12` and below `interval = 32` still skips.
    assert_eq!(
        s.checkpoint_position(id, 0, 4),
        0,
        "checkpoint_interval compression must still hold while publishing is false"
    );

    let mut outs = place(&mut s, outs);
    let step = launches(&mut outs).pop_front().unwrap();
    let _ = answer_next(&mut s, outs, 8);

    // Restore publishing (`Message::CommitSchedule`) while `[0, 16)` is still in flight.
    s.take(Input::SetPublishing { publishing: true });
    let landed = finish(&mut s, step, &[&[101]]);
    assert!(
        landed.iter().any(|o| matches!(
            o,
            Output::Publish(p) if p.blocks().iter().any(|&(c, k, _)| c == 1 && k == 3)
        )),
        "land_row after CommitSchedule must publish cell 3 matching Grow's checkpoint_position 4: {landed:?}"
    );
}

// The tests of drains, of requests with inputs, of the host tier and of imports.
mod drains;
mod imports;
mod inputs;
mod tier;

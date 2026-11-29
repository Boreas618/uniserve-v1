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
    Serving::try_new(
        groups,
        budget,
        1000,
        B,
        64,
        16,
        vec![ContextDecl::new("kv", Kind::Append, 0, false)],
        Vec::new(),
    )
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
        prompt: prompt.to_vec(),
        seed: 0,
        stop: stop(max_tokens),
        home: 0,
        params: vec![request as u8],
        inputs: Vec::new(),
        salt: salt.to_vec(),
        skip_reading_prefix_cache: false,
        no_write: false,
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
    s.decide(|requests, groups| every(&tokens)(requests, groups));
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

    let out = arrive(&mut s, 7, &[1, 2, 3, 4, 5], 3);
    assert!(contains(
        &out,
        |o| matches!(o, Output::Admit(a) if a.request() == 7)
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
    let out = decide(&mut s, &[(7, 5)]);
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
    assert_eq!(told(&out), vec![(7, &Event::Tokens(vec![10]))]);
    assert!(contains(
        &out,
        |o| matches!(o, Output::Publish(p) if p.blocks().len() == 1)
    ));
    let out = answer_next(&mut s, out, 1);

    // Two more decode steps; the second meets the token limit.
    let mut all = Vec::new();
    for token in [11, 12] {
        let out = decide(&mut s, &[(7, 1)]);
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
            (7, &Event::Tokens(vec![11])),
            (7, &Event::Tokens(vec![12])),
            (7, &Event::End(End::Stopped))
        ]
    );
    assert!(contains(
        &all,
        |o| matches!(o, Output::Forget(f) if f.request() == 7)
    ));
    assert!(!s.ids.contains_key(&7));
    assert_eq!(s.refused, 0);
    let _ = out;
}

/// An answer that computes more tokens than the model stated is refused whole: it reserves
/// nothing, asks the pool nothing and launches nothing, and the next answer is lent the same
/// candidates.
#[test]
fn a_refused_answer_leaves_no_effect() {
    let mut s = serving(2);
    let out = arrive(&mut s, 1, &[1, 2, 3], 8);
    let _ = answer_next(&mut s, out, 3);
    let before = s.candidates();
    let steps = s.contexts.requests()[0].steps.len();

    let out = decide(&mut s, &[(1, 4)]);
    assert_eq!(out.len(), 1);
    assert!(matches!(
        &out[0],
        Output::Fault(Fault::BeyondPending {
            request: 1,
            tokens: 4,
            ..
        })
    ));
    assert!(!s.deciding());
    assert_eq!(s.contexts.requests()[0].steps.len(), steps);
    assert_eq!(s.candidates(), before);

    // The same request with what the model stated is accepted.
    let out = decide(&mut s, &[(1, 3)]);
    assert!(contains(&out, |o| matches!(o, Output::Grow(_))));
}

/// A reservation the pool cannot place launches nothing: its positions are dropped, and the
/// request is lent again with the positions the model stated. The pool gave up the blocks of a
/// reservation it answered short, so nothing of it is released: a release would name positions
/// the pool's table does not hold.
#[test]
fn a_short_reservation_launches_nothing_and_releases_nothing_the_pool_gave_up() {
    let mut s = serving(2);
    let out = arrive(&mut s, 1, &[1, 2, 3, 4, 5, 6], 8);
    let _ = answer_next(&mut s, out, 6);
    let out = decide(&mut s, &[(1, 6)]);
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
    assert_eq!(s.candidates().0, vec![1]);
}

/// A request cancelled while a step of it runs is told it ended at once, but the positions it
/// held are released, and it is forgotten, only once that step's batch ended: until then the
/// device may still write them.
#[test]
fn a_cancelled_request_releases_its_positions_once_its_batch_ended() {
    let mut s = serving(2);
    let out = arrive(&mut s, 1, &[1, 2, 3, 4, 5], 8);
    let _ = answer_next(&mut s, out, 5);
    let out = decide(&mut s, &[(1, 5)]);
    let mut out = place(&mut s, out);
    let launch = launches(&mut out).pop_front().expect("launched");

    s.take(Input::Cancelled { request: 1 });
    let out = settled(&mut s);
    assert_eq!(told(&out), vec![(1, &Event::End(End::Cancelled))]);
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
        |o| matches!(o, Output::Forget(f) if f.request() == 1)
    ));
}

/// A request that ends while the step's answer waits for its reservation leaves the answer: the
/// answer's other reservations, all placed, launch at once, and the next decision is lent.
#[test]
fn an_answer_launches_once_a_request_ending_under_it_leaves_its_other_reservations_placed() {
    let mut s = serving(2);
    let out = arrive(&mut s, 1, &[1, 2, 3, 4, 5], 8);
    let _ = answer_next(&mut s, out, 5);
    let out = arrive(&mut s, 2, &[11, 12, 13, 14, 15, 16], 8);
    let _ = answer_next(&mut s, out, 6);
    let out = decide(&mut s, &[(1, 5), (2, 6)]);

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
    assert_eq!((first.request(), second.request()), (1, 2));
    s.take(first.placed());
    let out = settled(&mut s);
    assert!(!contains(&out, |o| matches!(o, Output::Launch(_))));
    assert!(s.deciding());

    s.take(Input::Cancelled { request: 2 });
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
        vec![1]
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
        let out = arrive(&mut s, 1, &[1, 2, 3, 4, 5], 8);
        let _ = answer_next(&mut s, out, 5);
        let out = arrive(&mut s, 2, &[11, 12, 13, 14, 15, 16], 8);
        let _ = answer_next(&mut s, out, 6);
        let out = decide(&mut s, &[(1, 5), (2, 6)]);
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
        assert_eq!(released_of(&out, 1), vec![(0, 0), (0, 1)]);
        // Request 2's unplaced one: nothing yet, and no decision takes it until the pool answers.
        assert_eq!(released_of(&out, 2), Vec::<(usize, usize)>::new());
        assert_eq!(s.candidates().0, vec![1]);
        assert!(s.unanswered(2));
        assert!(!s.unanswered(1));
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
        assert_eq!(released_of(&out, 2), expected, "placed: {answered_placed}");
        assert!(!s.unanswered(2));
        // The request is asked its next step again, and is a candidate once the model answers.
        assert!(contains(
            &out,
            |o| matches!(o, Output::Next(n) if n.request() == 2)
        ));
        let _ = answer_next(&mut s, out, 6);
        let mut candidates = s.candidates().0;
        candidates.sort();
        assert_eq!(candidates, vec![1, 2]);

        s.take(Input::Withdraw);
        assert_eq!(s.refused, refused + 1, "no answer is open");
    }
}

/// A preempted request whose withdrawn reservation the pool has not answered is not resumed: the
/// answer may still change what the pool holds at the positions an admission maps. Once it
/// arrives the request resumes.
#[test]
fn a_request_resumes_only_once_the_pool_answered_its_withdrawn_reservation() {
    let mut s = serving(2);
    let out = arrive(&mut s, 1, &[1, 2, 3, 4, 5], 8);
    let _ = answer_next(&mut s, out, 5);
    let out = decide(&mut s, &[(1, 5)]);
    let grow = out
        .into_iter()
        .find_map(|output| match output {
            Output::Grow(grow) => Some(grow),
            _ => None,
        })
        .expect("request 1's reservation");
    s.take(Input::Withdraw);
    let _ = settled(&mut s);
    s.take(Input::Preempt { request: 1 });
    let _ = settled(&mut s);
    assert_eq!(s.preempted(), vec![1]);

    let refused = s.refused;
    s.take(Input::Resume { request: 1 });
    let out = settled(&mut s);
    assert_eq!(
        s.refused,
        refused + 1,
        "the resumption waits for the pool's answer"
    );
    assert!(!contains(&out, |o| matches!(o, Output::Map(_))));

    s.take(grow.short());
    let _ = settled(&mut s);
    s.take(Input::Resume { request: 1 });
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
    let out = arrive(&mut s, 1, &[1, 2, 3, 4, 5], 8);
    let _ = answer_next(&mut s, out, 5);
    let out = arrive(&mut s, 2, &[11, 12, 13, 14, 15, 16], 8);
    let _ = answer_next(&mut s, out, 6);
    let out = decide_on(&mut s, 0, &[(1, 5)]);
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
        |o| matches!(o, Output::Release(r) if r.request() == 1)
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
    assert_eq!(asked, vec![1, 2]);
    assert!(s.candidates().0.is_empty(), "no answer stands");

    for output in out {
        if let Output::Next(next) = output {
            let positions = if next.request() == 1 { 5 } else { 6 };
            s.take(next.answer(Some((1, positions))));
            let _ = settled(&mut s);
        }
    }
    let out = decide(&mut s, &[(1, 5), (2, 6)]);
    let mut out = place(&mut s, out);
    let launched = launches(&mut out)
        .pop_front()
        .expect("the new answer launches");
    let functions: Vec<(RequestId, u32)> = launched
        .rows()
        .iter()
        .map(|row| (row.request, row.function))
        .collect();
    assert_eq!(functions, vec![(1, 1), (2, 1)]);
}

/// A shared block a request holds is never reclaimed; once nothing holds it the pool may free it,
/// and a later request with the same prompt does not map it.
#[test]
fn a_reclaimed_block_cannot_be_mapped() {
    let mut s = serving(2);
    let prompt = [1, 2, 3, 4, 5, 6];
    let out = arrive(&mut s, 1, &prompt, 2);
    let _ = answer_next(&mut s, out, 6);
    let out = decide(&mut s, &[(1, 6)]);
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
    let out = arrive(&mut s, 2, &prompt, 2);
    assert!(contains(
        &out,
        |o| matches!(o, Output::Map(m) if m.prefix() == B && m.blocks().len() == 1)
    ));
    s.take(Input::Cancelled { request: 2 });
    let _ = settled(&mut s);

    // The first request ends; nothing holds the block, and the pool may free it.
    s.take(Input::Cancelled { request: 1 });
    let _ = settled(&mut s);
    s.take(Input::Reclaim { block: 100 });
    let out = settled(&mut s);
    assert!(matches!(&out[..], [Output::Reclaim(r)] if r.block() == 100 && r.granted()));

    // A third request with the same prompt maps nothing.
    let out = arrive(&mut s, 3, &prompt, 2);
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
    let _ = arrive(&mut s, 1, &[1, 2], 8);
    for (request, prompt, home) in [
        (1, vec![1, 2], 0),
        (2, vec![], 0),
        (3, vec![0; 64], 0),
        (4, vec![1], 5),
    ] {
        s.take(Input::Arrived(Arrival {
            request,
            prompt,
            seed: 0,
            stop: stop(8),
            home,
            params: Vec::new(),
            inputs: Vec::new(),
            salt: Vec::new(),
            skip_reading_prefix_cache: false,
            no_write: false,
            continues: false,
            import: None,
        }));
        let out = settled(&mut s);
        assert_eq!(told(&out), vec![(request, &Event::End(End::Refused))]);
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
    let out = arrive(&mut s, 1, &[1, 2, 3], 8);
    let _ = answer_next(&mut s, out, 3);
    let out = decide(&mut s, &[(1, 3)]);
    let mut out = place(&mut s, out);
    let first = launches(&mut out).pop_front().expect("first step");
    // The model is asked again with the step in flight, and states one more position.
    let out = answer_next(&mut s, out, 1);
    assert!(out.is_empty());
    let out = decide(&mut s, &[(1, 1)]);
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
            (1, "Tokens([10])".to_owned()),
            (1, "Tokens([11])".to_owned())
        ]
    );
}

/// A row that fails on the device ends its request: its client is told it failed, nothing of the
/// step commits, and the positions it held are released and the request forgotten.
#[test]
fn a_failed_row_ends_its_request_and_releases_its_positions() {
    let mut s = serving(2);
    let out = arrive(&mut s, 1, &[1, 2, 3, 4, 5], 8);
    let _ = answer_next(&mut s, out, 5);
    let out = decide(&mut s, &[(1, 5)]);
    let mut out = place(&mut s, out);
    let launch = launches(&mut out).pop_front().expect("launched");

    s.take(launch.finished(vec![RowOutcome::Failed]));
    let out = settled(&mut s);
    assert_eq!(told(&out), vec![(1, &Event::End(End::Failed))]);
    assert!(!contains(&out, |o| matches!(o, Output::Publish(_))));
    assert!(contains(&out, |o| matches!(o, Output::Release(_))));
    assert!(contains(
        &out,
        |o| matches!(o, Output::Forget(f) if f.request() == 1)
    ));
    assert!(!s.ids.contains_key(&1));
}

/// A request whose record reaches the length limit is told the tokens of its last step, then
/// that it ended at the limit.
#[test]
fn a_request_at_the_length_limit_ends_after_its_last_tokens() {
    let mut s = serving(2);
    let prompt: Vec<Token> = (1..=62).collect();
    let out = arrive(&mut s, 1, &prompt, 1000);
    // The prompt in chunks of the step bound (16), the last one sampling a token.
    let mut out = answer_next(&mut s, out, 16);
    let mut computed = 0;
    while computed < 62 {
        let chunk = (62 - computed).min(16);
        let decided = decide(&mut s, &[(1, chunk)]);
        let mut placed = place(&mut s, decided);
        let launch = launches(&mut placed)
            .pop_front()
            .expect("a prompt chunk launches");
        computed += chunk;
        let _ = answer_next(&mut s, placed, 16);
        let tokens: &[Token] = if computed == 62 { &[70] } else { &[] };
        out = finish(&mut s, launch, &[tokens]);
        if computed == 62 {
            assert_eq!(told(&out), vec![(1, &Event::Tokens(vec![70]))]);
        }
        out = answer_next(&mut s, out, 16);
    }
    let _ = out;

    // One decode step reaches the limit.
    let out = decide(&mut s, &[(1, 1)]);
    let mut out = place(&mut s, out);
    let launch = launches(&mut out)
        .pop_front()
        .expect("a decode step launches");
    let _ = answer_next(&mut s, out, 1);
    let out = finish(&mut s, launch, &[&[71]]);
    assert_eq!(
        told(&out),
        vec![(1, &Event::Tokens(vec![71])), (1, &Event::End(End::Length))]
    );
    assert!(contains(
        &out,
        |o| matches!(o, Output::Forget(f) if f.request() == 1)
    ));
}

/// A preempted request releases its positions and waits; resumed, it maps the prefix its
/// published block holds, computes the rest of its record again from the host, and its client
/// is told only the tokens committed past the record.
#[test]
fn a_preempted_request_resumes_from_its_cached_prefix() {
    let mut s = serving(2);

    let out = arrive(&mut s, 7, &[1, 2, 3, 4, 5], 8);
    let _ = answer_next(&mut s, out, 5);
    let out = decide(&mut s, &[(7, 5)]);
    let mut out = place(&mut s, out);
    let launch = launches(&mut out)
        .pop_front()
        .expect("the prompt step launches");
    // The model's question while the step is in flight stays open.
    let stale = out;
    assert!(contains(&stale, |o| matches!(o, Output::Next(_))));

    // A request with a step on the device cannot be preempted.
    assert_eq!(s.preemptible(), Vec::<RequestId>::new());
    s.take(Input::Preempt { request: 7 });
    assert!(settled(&mut s).is_empty());
    assert_eq!(s.refused, 1);

    let out = finish(&mut s, launch, &[&[10]]);
    assert_eq!(told(&out), vec![(7, &Event::Tokens(vec![10]))]);

    // Idle: it is preempted, releasing its private cells; its client is told nothing.
    assert_eq!(s.preemptible(), vec![7]);
    s.take(Input::Preempt { request: 7 });
    let out = settled(&mut s);
    assert!(contains(
        &out,
        |o| matches!(o, Output::Release(r) if r.request() == 7)
    ));
    assert!(told(&out).is_empty());
    assert_eq!(s.preempted(), vec![7]);
    // The question asked before the preemption is answered by nothing.
    let refused = s.refused;
    let _ = answer_next(&mut s, stale, 1);
    assert_eq!(s.refused, refused + 1);

    // Resumed: the published block maps positions [0, 4); the model is asked with the record
    // staged through its last token.
    s.take(Input::Resume { request: 7 });
    let out = settled(&mut s);
    assert!(contains(
        &out,
        |o| matches!(o, Output::Map(m) if m.request() == 7 && m.prefix() == 4)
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
    let out = decide(&mut s, &[(7, 2)]);
    let mut out = place(&mut s, out);
    let launch = launches(&mut out)
        .pop_front()
        .expect("the recomputing step launches");
    assert_eq!(launch.rows()[0].staged, Some((4, 6)));
    assert!(launch.rows()[0].samples);
    let _ = answer_next(&mut s, out, 1);
    let out = finish(&mut s, launch, &[&[11]]);
    assert_eq!(told(&out), vec![(7, &Event::Tokens(vec![11]))]);
    assert_eq!(s.view(7).map(|v| v.computed), Some(6));

    // A request that runs is not resumed.
    s.take(Input::Resume { request: 7 });
    assert!(settled(&mut s).is_empty());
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
    let out = arrive_salted(&mut s, 7, &prompt, 8, b"tenant-a");
    assert_eq!(mapped(&out, 7).unwrap_or(0), 0);
    let _ = answer_next(&mut s, out, 5);
    let out = decide(&mut s, &[(7, 5)]);
    let mut out = place(&mut s, out);
    let launch = launches(&mut out)
        .pop_front()
        .expect("the prompt step launches");
    let _ = finish(&mut s, launch, &[&[10]]);

    // Another salt maps nothing; the same salt maps the four positions.
    let out = arrive_salted(&mut s, 8, &prompt, 8, b"tenant-b");
    assert_eq!(mapped(&out, 8).unwrap_or(0), 0);
    let out = arrive_salted(&mut s, 9, &prompt, 8, b"tenant-a");
    assert_eq!(mapped(&out, 9), Some(4));
}

/// A change of declaration is refused while a step is on the device. At the step boundary it
/// preempts every running request; resumed, a request maps nothing published under the old
/// declaration, computes its whole record again, and its commits follow the new declaration
/// (its overwritten context is snapshotted at the block boundary).
#[test]
fn a_replaced_declaration_preempts_running_requests_and_maps_nothing_published_before() {
    let mut s = serving(2);
    let out = arrive(&mut s, 7, &[1, 2, 3, 4, 5], 8);
    let _ = answer_next(&mut s, out, 5);
    let out = decide(&mut s, &[(7, 5)]);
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
        decls: Some(decls),
        snapshots: Some(vec![1]),
    });
    let out = settled(&mut s);
    assert!(contains(
        &out,
        |o| matches!(o, Output::Release(r) if r.request() == 7)
    ));
    assert!(told(&out).is_empty());
    assert_eq!(s.preempted(), vec![7]);
    let refused = s.refused;
    let _ = answer_next(&mut s, question, 1);
    assert_eq!(
        s.refused,
        refused + 1,
        "the old question is answered by nothing"
    );

    // Resumed: the block published under the old declaration is not mapped.
    s.take(Input::Resume { request: 7 });
    let out = settled(&mut s);
    assert!(contains(&out, |o| matches!(
        o,
        Output::Map(m) if m.request() == 7 && m.prefix() == 0 && m.blocks().is_empty()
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
    let out = decide(&mut s, &[(7, 6)]);
    let mut out = place(&mut s, out);
    let launch = launches(&mut out)
        .pop_front()
        .expect("the recomputing step launches");
    assert_eq!(launch.rows()[0].staged, Some((0, 6)));
    let _ = answer_next(&mut s, out, 1);
    let out = finish(&mut s, launch, &[&[11]]);
    assert_eq!(told(&out), vec![(7, &Event::Tokens(vec![11]))]);
    assert!(contains(&out, |o| matches!(
        o,
        Output::Publish(p) if p.blocks().iter().any(|(context, _, _)| *context == 1)
    )));
}

/// An answer that computes `tokens` of each listed request on group `group`, and the outputs it
/// gives.
fn decide_on(s: &mut Serving, group: GroupId, tokens: &[(RequestId, u32)]) -> Vec<Output> {
    s.decide(|requests, groups| {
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
        prompt: prompt.to_vec(),
        seed: 0,
        stop: stop(8),
        home,
        params: Vec::new(),
        inputs: Vec::new(),
        salt: Vec::new(),
        skip_reading_prefix_cache: false,
        no_write: false,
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
    let question = computed_on(&mut s, 7, 0, &[1, 2, 3, 4], 10);
    let other = computed_on(&mut s, 8, 1, &[6, 7, 8], 20);

    // Two decode steps of request 7 in flight on group 0, one of request 8 on group 1.
    let _ = answer_next(&mut s, question, 1);
    let out = decide_on(&mut s, 0, &[(7, 1)]);
    let mut out = place(&mut s, out);
    let first = launches(&mut out)
        .pop_front()
        .expect("7's first decode step");
    let out = answer_next(&mut s, out, 1);
    assert!(out.is_empty());
    let out = decide_on(&mut s, 0, &[(7, 1)]);
    let mut out = place(&mut s, out);
    let second = launches(&mut out)
        .pop_front()
        .expect("7's second decode step");
    let question = out;
    let _ = answer_next(&mut s, other, 1);
    let out = decide_on(&mut s, 1, &[(8, 1)]);
    let mut out = place(&mut s, out);
    let spared = launches(&mut out).pop_front().expect("8's decode step");
    assert_eq!(s.view(7).map(|v| (v.computed, v.in_flight)), Some((4, 2)));

    // The first batch of group 0 is lost: request 7 keeps its four committed positions (its
    // published block), releases the block its steps were given, and is asked again; its client
    // is told nothing.
    s.take(first.lost());
    let out = settled(&mut s);
    assert!(contains(
        &out,
        |o| matches!(o, Output::Release(r) if r.request() == 7)
    ));
    assert!(told(&out).is_empty());
    assert_eq!(s.view(7).map(|v| (v.computed, v.in_flight)), Some((4, 0)));
    assert!(contains(
        &out,
        |o| matches!(o, Output::Next(n) if n.request() == 7)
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
    assert_eq!(told(&out), vec![(8, &Event::Tokens(vec![21]))]);

    // Request 7 continues from its committed positions on group 0.
    let _ = answer_next(&mut s, out, 1);
    let _ = answer_next(&mut s, asked, 1);
    let out = decide_on(&mut s, 0, &[(7, 1)]);
    let mut out = place(&mut s, out);
    let launch = launches(&mut out)
        .pop_front()
        .expect("7's step after the loss");
    assert_eq!(launch.rows()[0].base, 4);
    let _ = answer_next(&mut s, out, 1);
    let out = finish(&mut s, launch, &[&[11]]);
    assert_eq!(told(&out), vec![(7, &Event::Tokens(vec![11]))]);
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
    let mut s = Serving::try_new(
        1,
        budget,
        1000,
        B,
        64,
        16,
        vec![
            ContextDecl::new("kv", Kind::Append, 0, false),
            ContextDecl::new("state", Kind::Overwrite, 0, false),
        ],
        vec![1],
    )
    .expect("valid parameters");
    let question = computed_on(&mut s, 7, 0, &[1, 2, 3, 4, 5], 10);
    let _ = answer_next(&mut s, question, 1);
    let out = decide_on(&mut s, 0, &[(7, 1)]);
    let mut out = place(&mut s, out);
    let launch = launches(&mut out).pop_front().expect("7's decode step");

    s.take(launch.lost());
    let out = settled(&mut s);
    assert!(contains(
        &out,
        |o| matches!(o, Output::Release(r) if r.request() == 7)
    ));
    assert!(told(&out).is_empty());
    assert_eq!(s.preempted(), vec![7]);

    // Resumed: it maps the snapshot published at the block boundary and recomputes the rest.
    s.take(Input::Resume { request: 7 });
    let out = settled(&mut s);
    assert!(contains(
        &out,
        |o| matches!(o, Output::Map(m) if m.request() == 7 && m.prefix() == 4)
    ));
}

/// A request whose prompt was computed on one group moves to another with no step in flight:
/// the pool copies what it holds, and its next steps launch on the new group only.
#[test]
fn a_request_moves_to_another_group_between_steps() {
    let mut s = serving_on(2, 2);

    let out = arrive(&mut s, 7, &[1, 2, 3, 4, 5], 8);
    let _ = answer_next(&mut s, out, 5);
    let out = decide(&mut s, &[(7, 5)]);
    let mut out = place(&mut s, out);
    let launch = launches(&mut out)
        .pop_front()
        .expect("the prompt step launches");
    assert_eq!(launch.group(), 0);
    let question = out;

    // With a step on the device, to its own group, or to no group: refused.
    for group in [1, 0, 2] {
        s.take(Input::MoveGroup { request: 7, group });
        assert!(settled(&mut s).is_empty());
    }
    assert_eq!(s.refused, 3);

    let _ = finish(&mut s, launch, &[&[10]]);
    s.take(Input::MoveGroup {
        request: 7,
        group: 1,
    });
    let mut out = settled(&mut s);
    let migrate = match out.pop() {
        Some(Output::Migrate(m)) => m,
        other => panic!("expected the migration, got {other:?}"),
    };
    assert!(out.is_empty());
    assert_eq!((migrate.request(), migrate.from(), migrate.to()), (7, 0, 1));
    assert_eq!(
        migrate.copied().len(),
        1,
        "the published prompt block is copied"
    );
    s.take(migrate.migrated(vec![40]));
    assert!(settled(&mut s).is_empty());

    // The next step runs on group 1; an answer placing it on group 0 is refused.
    let _ = answer_next(&mut s, question, 1);
    s.decide(|requests, groups| {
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
    s.decide(|requests, groups| {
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
    assert_eq!(told(&out), vec![(7, &Event::Tokens(vec![11]))]);

    // The copy's identity binds it in group 1: the pool may reclaim it once no request holds it.
    s.take(Input::Cancelled { request: 7 });
    let _ = settled(&mut s);
    s.take(Input::Reclaim { block: 40 });
    assert!(contains(
        &settled(&mut s),
        |o| matches!(o, Output::Reclaim(r) if r.block() == 40 && r.granted())
    ));
}

/// A drained scheduler admits nothing, lets its preempted requests leave at once and its
/// running ones at the deadline, evicted; uncordoned, it admits again.
#[test]
fn a_drained_scheduler_evicts_its_requests_at_the_deadline() {
    let mut s = serving(2);

    // Request 7 runs a step; request 8 computed its prompt and is preempted.
    let out = arrive(&mut s, 8, &[5, 6, 7], 8);
    let _ = answer_next(&mut s, out, 3);
    let out = decide(&mut s, &[(8, 3)]);
    let mut out = place(&mut s, out);
    let launch = launches(&mut out).pop_front().expect("8's prompt launches");
    let _ = finish(&mut s, launch, &[&[9]]);
    s.take(Input::Preempt { request: 8 });
    let _ = settled(&mut s);
    let out = arrive(&mut s, 7, &[1, 2, 3, 4, 5], 8);
    let _ = answer_next(&mut s, out, 5);
    let out = decide(&mut s, &[(7, 5)]);
    let mut out = place(&mut s, out);
    let launch = launches(&mut out).pop_front().expect("7's prompt launches");

    s.take(Input::Drain {
        deadline: Some(100),
        lend: false,
    });
    let out = settled(&mut s);
    assert_eq!(told(&out), vec![(8, &Event::End(End::Evicted))]);
    assert!(contains(
        &out,
        |o| matches!(o, Output::Forget(f) if f.request() == 8)
    ));
    let out = arrive(&mut s, 9, &[1, 2], 8);
    assert_eq!(told(&out), vec![(9, &Event::End(End::Refused))]);

    // Before the deadline the running request runs on.
    s.take(Input::Tick { now: 50 });
    assert!(told(&settled(&mut s)).is_empty());
    let out = finish(&mut s, launch, &[&[10]]);
    assert_eq!(told(&out), vec![(7, &Event::Tokens(vec![10]))]);
    assert!(!s.drained());

    s.take(Input::Tick { now: 100 });
    let out = settled(&mut s);
    assert_eq!(told(&out), vec![(7, &Event::End(End::Evicted))]);
    assert!(contains(
        &out,
        |o| matches!(o, Output::Forget(f) if f.request() == 7)
    ));
    assert!(s.drained());

    s.take(Input::Uncordon);
    let out = arrive(&mut s, 9, &[1, 2], 8);
    assert!(contains(
        &out,
        |o| matches!(o, Output::Admit(a) if a.request() == 9)
    ));
}

/// A request a drain evicts while its committed positions end inside a block keeps that block
/// as a tail beside the full blocks it published; another engine's machine, whose catalogue
/// knows none of them, admits the request's continuation only once the pool listed the blocks
/// of its group, and then maps the full blocks and clones the tail, computing only the token the
/// first life sampled last.
#[test]
fn a_continuation_learns_the_pools_blocks_and_clones_its_predecessors_tail() {
    let mut first = serving(2);
    let out = arrive(&mut first, 7, &[1, 2, 3, 4, 5, 6, 7, 8, 9], 8);
    let _ = answer_next(&mut first, out, 9);
    let out = decide(&mut first, &[(7, 9)]);
    let mut out = place(&mut first, out);
    let launch = launches(&mut out).pop_front().expect("the prompt launches");
    let out = finish(&mut first, launch, &[&[10]]);
    let mut keys: Vec<(usize, Key, KeyForm)> = Vec::new();
    let mut published = |outputs: &[Output]| {
        for output in outputs {
            if let Output::Publish(publish) = output {
                for (_, index, key) in publish.blocks() {
                    keys.push((*index, key.digest, key.form));
                }
            }
        }
    };
    published(&out);

    // Nine positions: blocks 0 and 1 published as they filled, block 2 holding one position,
    // which the drain's eviction keeps as a tail.
    first.take(Input::Drain {
        deadline: Some(0),
        lend: false,
    });
    let out = settled(&mut first);
    assert!(contains(
        &out,
        |o| matches!(o, Output::Publish(p) if p.tokens() == Some(1))
    ));
    published(&out);
    assert_eq!(
        keys.iter()
            .map(|(index, _, form)| (*index, *form))
            .collect::<Vec<_>>(),
        [
            (0, KeyForm::Prefix),
            (1, KeyForm::Prefix),
            (2, KeyForm::Tail)
        ]
    );

    // The continuation holds the prompt and the token the first life generated.
    let mut next = serving(2);
    next.take(Input::Arrived(Arrival {
        request: 7,
        prompt: (1..=10).collect(),
        seed: 0,
        stop: stop(7),
        home: 0,
        params: vec![7],
        inputs: Vec::new(),
        salt: Vec::new(),
        skip_reading_prefix_cache: false,
        no_write: false,
        continues: true,
        import: None,
    }));
    let out = settled(&mut next);
    assert!(!contains(&out, |o| matches!(
        o,
        Output::Map(_) | Output::Next(_)
    )));
    let list = out
        .into_iter()
        .find_map(|o| match o {
            Output::List(list) => Some(list),
            _ => None,
        })
        .expect("the continuation asks for the group's blocks");

    let blocks = keys
        .iter()
        .enumerate()
        .map(|(id, (_, digest, form))| (id, *digest, 0, *form))
        .collect();
    next.take(list.listed(blocks, Vec::new()));
    let out = settled(&mut next);
    let map = out
        .iter()
        .find_map(|o| match o {
            Output::Map(map) => Some(map),
            _ => None,
        })
        .expect("the continuation is admitted");
    assert_eq!(map.prefix(), 9);
    assert_eq!(map.blocks(), &vec![(0, 0, keys[0].1), (0, 1, keys[1].1)]);
    assert_eq!(map.cloned(), &vec![(0, 2, keys[2].1)]);
    let view = out.iter().find_map(|o| match o {
        Output::Next(next) => Some(next.view()),
        _ => None,
    });
    assert_eq!(view.map(|v| v.computed), Some(9));
}

/// A continuation whose blocks another engine published and its pool's host tier holds, its
/// group holding none: once the pool listed them as the tier's, the request waits for their
/// load ([`Load`]), naming the cell each maps, and is admitted mapping them once loaded.
#[test]
fn a_continuation_loads_the_blocks_the_pools_tier_holds_then_is_admitted() {
    let mut first = serving(2);
    let prompt = [1, 2, 3, 4, 5, 6];
    let out = arrive(&mut first, 7, &prompt, 8);
    let _ = answer_next(&mut first, out, 6);
    let out = decide(&mut first, &[(7, 6)]);
    let mut out = place(&mut first, out);
    let launch = launches(&mut out).pop_front().expect("the prompt launches");
    let published: Vec<(Key, KeyForm)> = finish(&mut first, launch, &[&[10]])
        .iter()
        .filter_map(|o| match o {
            Output::Publish(publish) => Some(
                publish
                    .blocks()
                    .iter()
                    .map(|(_, _, key)| (key.digest, key.form)),
            ),
            _ => None,
        })
        .flatten()
        .collect();
    assert_eq!(published.len(), 1);
    let (digest, form) = published[0];

    let mut next = serving(2);
    next.take(Input::Arrived(Arrival {
        request: 7,
        prompt: prompt.to_vec(),
        seed: 0,
        stop: stop(8),
        home: 0,
        params: vec![7],
        inputs: Vec::new(),
        salt: Vec::new(),
        skip_reading_prefix_cache: false,
        no_write: false,
        continues: true,
        import: None,
    }));
    let list = settled(&mut next)
        .into_iter()
        .find_map(|o| match o {
            Output::List(list) => Some(list),
            _ => None,
        })
        .expect("the continuation asks for the group's blocks");

    // The group holds none of them; the tier holds the published block.
    next.take(list.listed(Vec::new(), vec![(digest, 0, form)]));
    let out = settled(&mut next);
    assert!(!contains(&out, |o| matches!(
        o,
        Output::Map(_) | Output::Next(_)
    )));
    let load = out
        .into_iter()
        .find_map(|o| match o {
            Output::Load(load) => Some(load),
            _ => None,
        })
        .expect("the continuation waits for the tier's block");
    assert_eq!(load.request(), 7);
    assert_eq!(load.digests(), &vec![digest]);
    assert_eq!(load.blocks(), &vec![(0, 0, digest)]);

    // Once loaded, it is admitted at the block's end, mapping the block.
    next.take(load.loaded(vec![200]));
    let out = settled(&mut next);
    let map = out
        .iter()
        .find_map(|o| match o {
            Output::Map(map) => Some(map),
            _ => None,
        })
        .expect("the continuation is admitted");
    assert_eq!(map.prefix(), B);
    assert_eq!(map.blocks(), &vec![(0, 0, digest)]);
    assert!(contains(&out, |o| matches!(o, Output::Next(_))));
}

/// The lends of `outputs`, in order.
fn lends(outputs: Vec<Output>) -> Vec<Lend> {
    outputs
        .into_iter()
        .filter_map(|output| match output {
            Output::Lend(lend) => Some(lend),
            _ => None,
        })
        .collect()
}

/// Whether `outputs` publish a tail, which only a request a drain evicts while it runs keeps.
fn keeps_tail(outputs: &[Output]) -> bool {
    contains(
        outputs,
        |o| matches!(o, Output::Publish(p) if p.tokens().is_some()),
    )
}

/// A drain that lends evicts a request preempted before its deadline at the deadline, as a drain
/// that evicts does, and lends each request still running then: it keeps no tail, and leaves
/// as handed once its copy is taken, or as evicted, again with no tail, once it is refused. The
/// scheduler is drained only once every lend ended.
#[test]
fn a_lending_drain_lends_its_running_requests_at_the_deadline() {
    let mut s = serving(2);

    // Requests 7, 8 and 9 compute their five-position prompts: each holds one full block and
    // one position of the next.
    for request in [7, 8, 9] {
        let out = arrive(&mut s, request, &[1, 2, 3, 4, 5], 8);
        let _ = answer_next(&mut s, out, 5);
    }
    let out = decide(&mut s, &[(7, 5), (8, 5), (9, 5)]);
    let mut out = place(&mut s, out);
    let launch = launches(&mut out).pop_front().expect("the prompts launch");
    // The model states each request's next step while its prompt runs.
    let _ = answer_next(&mut s, out, 1);
    let _ = finish(&mut s, launch, &[&[10], &[10], &[10]]);
    assert_eq!(s.stated(7), Some(1));

    s.take(Input::Drain {
        deadline: Some(100),
        lend: true,
    });
    assert!(told(&settled(&mut s)).is_empty());
    s.take(Input::Preempt { request: 8 });
    let _ = settled(&mut s);
    s.take(Input::Tick { now: 50 });
    let out = settled(&mut s);
    assert!(told(&out).is_empty());
    assert!(lends(out).is_empty(), "nothing lends before the deadline");

    s.take(Input::Tick { now: 100 });
    let out = settled(&mut s);
    assert_eq!(told(&out), vec![(8, &Event::End(End::Evicted))]);
    assert!(!keeps_tail(&out));
    let mut lent = lends(out);
    assert_eq!(
        lent.iter()
            .map(|l| (l.request(), l.through(), l.drains()))
            .collect::<Vec<_>>(),
        [(7, 5, true), (9, 5, true)]
    );
    assert_eq!(
        s.stated(7),
        None,
        "the scheduler holds a lent request no more"
    );
    assert!(!s.drained(), "a request whose lend is open is held");

    let refused = lent.pop().expect("9's lend");
    s.take(lent.pop().expect("7's lend").taken());
    let out = settled(&mut s);
    assert_eq!(told(&out), vec![(7, &Event::End(End::Handed))]);
    assert!(contains(
        &out,
        |o| matches!(o, Output::Forget(f) if f.request() == 7)
    ));
    assert!(!s.drained());

    s.take(refused.refused());
    let out = settled(&mut s);
    assert_eq!(told(&out), vec![(9, &Event::End(End::Evicted))]);
    assert!(!keeps_tail(&out));
    assert!(s.drained());
}

/// At a lending drain's deadline a request with a step in flight is asked for no positions, so
/// no decision picks it again, whether the model answered before the deadline or after; its
/// step lands, and it lends with that landing, its committed positions including the step's.
#[test]
fn a_lending_drain_lends_a_request_once_its_step_in_flight_lands() {
    let mut s = serving(2);
    for request in [7, 8] {
        let out = arrive(&mut s, request, &[1, 2, 3, 4, 5], 8);
        let _ = answer_next(&mut s, out, 5);
    }
    let out = decide(&mut s, &[(7, 5), (8, 5)]);
    let mut out = place(&mut s, out);
    let launch = launches(&mut out).pop_front().expect("the prompts launch");
    // Request 7's next step is stated while its prompt runs; request 8's question stays open.
    let mut questions = Vec::new();
    for output in out {
        match output {
            Output::Next(next) if next.request() == 7 => {
                s.take(next.answer(Some((0, 1))));
                let _ = settled(&mut s);
            }
            Output::Next(next) => questions.push(next),
            _ => {}
        }
    }
    assert_eq!(s.stated(7), Some(1));

    s.take(Input::Drain {
        deadline: Some(0),
        lend: true,
    });
    let out = settled(&mut s);
    assert!(
        lends(out).is_empty(),
        "a request with a step in flight does not lend"
    );
    assert_eq!(s.stated(7), Some(0));
    for next in questions {
        s.take(next.answer(Some((0, 1))));
        let _ = settled(&mut s);
    }
    assert_eq!(s.stated(8), Some(0));
    assert!(
        s.candidates().0.is_empty(),
        "no decision picks a held request"
    );

    let out = finish(&mut s, launch, &[&[10], &[11]]);
    assert_eq!(
        told(&out),
        vec![(7, &Event::Tokens(vec![10])), (8, &Event::Tokens(vec![11]))]
    );
    assert!(!contains(&out, |o| matches!(o, Output::Next(_))));
    assert!(!keeps_tail(&out));
    let lent = lends(out);
    assert_eq!(
        lent.iter()
            .map(|l| (l.request(), l.through(), l.drains()))
            .collect::<Vec<_>>(),
        [(7, 5, true), (8, 5, true)]
    );
    for lend in lent {
        s.take(lend.taken());
        let _ = settled(&mut s);
    }
    assert!(s.drained());
}

/// A request a lending drain holds for its lend is asked nothing more when the model's answers
/// are invalidated (a kernel generation's graphs switch): no decision picks it, and it lends once
/// its step in flight lands.
#[test]
fn an_invalidation_asks_a_request_held_for_a_drain_s_lend_nothing() {
    let mut s = serving(2);
    let out = arrive(&mut s, 7, &[1, 2, 3, 4, 5], 8);
    let _ = answer_next(&mut s, out, 5);
    let out = decide(&mut s, &[(7, 5)]);
    let mut out = place(&mut s, out);
    let launch = launches(&mut out).pop_front().expect("the prompt launches");
    let _ = answer_next(&mut s, out, 1);
    assert_eq!(s.stated(7), Some(1));

    s.take(Input::Drain {
        deadline: Some(0),
        lend: true,
    });
    assert!(lends(settled(&mut s)).is_empty());

    s.take(Input::Invalidate);
    let out = settled(&mut s);
    assert!(
        !contains(&out, |o| matches!(o, Output::Next(_))),
        "a held request is asked nothing"
    );
    assert!(s.candidates().0.is_empty(), "no decision picks a held request");

    let out = finish(&mut s, launch, &[&[10]]);
    assert!(!contains(&out, |o| matches!(o, Output::Next(_))));
    let lent = lends(out);
    assert_eq!(
        lent.iter()
            .map(|l| (l.request(), l.through(), l.drains()))
            .collect::<Vec<_>>(),
        [(7, 5, true)]
    );
}

/// A drain that lends evicts a request preempted before it at once, keeping no tail, as one that
/// evicts does; uncordoned before its deadline, it lends nothing and its requests run on.
#[test]
fn a_lending_drain_evicts_its_preempted_requests_and_lends_nothing_once_uncordoned() {
    let mut s = serving(2);
    for request in [7, 8] {
        let out = arrive(&mut s, request, &[1, 2, 3, 4, 5], 8);
        let _ = answer_next(&mut s, out, 5);
    }
    let out = decide(&mut s, &[(7, 5), (8, 5)]);
    let mut questions = place(&mut s, out);
    let launch = launches(&mut questions)
        .pop_front()
        .expect("the prompts launch");
    let _ = finish(&mut s, launch, &[&[10], &[10]]);
    s.take(Input::Preempt { request: 8 });
    let _ = settled(&mut s);

    s.take(Input::Drain {
        deadline: Some(100),
        lend: true,
    });
    let out = settled(&mut s);
    assert_eq!(told(&out), vec![(8, &Event::End(End::Evicted))]);
    assert!(!keeps_tail(&out));
    assert!(lends(out).is_empty());

    s.take(Input::Uncordon);
    let _ = settled(&mut s);
    s.take(Input::Tick { now: 100 });
    assert!(lends(settled(&mut s)).is_empty());
    let out = answer_next(&mut s, questions, 1);
    assert!(lends(out).is_empty());
    assert_eq!(s.stated(7), Some(1));
}

/// A serving machine whose model declares a context keyed by prefix (`kv`) and one keyed by
/// content that its encoder writes (`rows`), as a vision-language model does.
fn multimodal() -> Serving {
    let budget = Budget {
        tokens: 64,
        requests: 8,
        queue_depth: 2,
        call_window: 2,
    };
    Serving::try_new(
        1,
        budget,
        1000,
        B,
        64,
        16,
        vec![
            ContextDecl::new("kv", Kind::Append, 0, false),
            ContextDecl::new("rows", Kind::Append, 0, true),
        ],
        Vec::new(),
    )
    .expect("valid parameters")
}

/// An image of four rows at positions 2..6, computed by function 1, whose content digest is
/// `digest` repeated.
fn image(digest: u8) -> Placeholder {
    Placeholder {
        function: 1,
        offset: 2,
        length: 4,
        digest: Key([digest; 32]),
    }
}

/// The prompt of `multimodal` requests: text, the image's four placeholder tokens, text.
const IMAGE_PROMPT: [Token; 9] = [1, 2, 7, 7, 7, 7, 3, 4, 5];

fn arrive_with(s: &mut Serving, request: RequestId, inputs: Vec<Placeholder>) -> Vec<Output> {
    s.take(Input::Arrived(Arrival {
        request,
        prompt: IMAGE_PROMPT.to_vec(),
        seed: 0,
        stop: stop(2),
        home: 0,
        params: Vec::new(),
        inputs,
        salt: Vec::new(),
        skip_reading_prefix_cache: false,
        no_write: false,
        continues: false,
        import: None,
    }));
    settled(s)
}

/// The prefix a request was admitted at.
fn mapped_prefix(outputs: &[Output]) -> usize {
    outputs
        .iter()
        .find_map(|output| match output {
            Output::Map(map) => Some(map.prefix()),
            _ => None,
        })
        .expect("the admission's map")
}

/// A request whose prompt holds an image: the model is told the image's rows, the step that
/// reaches them computes the image, and the blocks holding its rows are keyed by its digest. A
/// prompt of the same text with another image maps none of them; one with the same image maps
/// every filled block.
#[test]
fn an_input_reaches_the_step_over_its_rows_and_keys_their_blocks() {
    let mut s = multimodal();
    let out = arrive_with(&mut s, 1, vec![image(5)]);
    let inputs = out
        .iter()
        .find_map(|output| match output {
            Output::Next(next) => Some(next.inputs().clone()),
            _ => None,
        })
        .expect("asked");
    assert_eq!(inputs, vec![image(5)]);

    // The prompt's first chunk stops before the image: its row computes no input.
    let _ = answer_next(&mut s, out, 2);
    let out = decide(&mut s, &[(1, 2)]);
    let mut out = place(&mut s, out);
    let launch = launches(&mut out).pop_front().expect("launched");
    assert!(launch.rows()[0].encodes.is_empty());
    let _ = finish(&mut s, launch, &[&[]]);

    // The rest of the prompt, asked of the model once the first chunk was in flight, reaches the
    // image's rows: its row computes the image.
    let _ = answer_next(&mut s, out, 7);
    let out = decide(&mut s, &[(1, 7)]);
    let mut out = place(&mut s, out);
    let launch = launches(&mut out).pop_front().expect("launched");
    assert_eq!(launch.rows()[0].base, 2);
    assert_eq!(launch.rows()[0].encodes, vec![image(5)]);
    let out = finish(&mut s, launch, &[&[10]]);
    for output in out {
        if let Output::Publish(publish) = output {
            let ids = (0..publish.blocks().len()).map(|i| 100 + i).collect();
            s.take(publish.learned(ids));
            let _ = settled(&mut s);
        }
    }

    // The same text with another image shares no block: its first block holds image rows.
    let out = arrive_with(&mut s, 2, vec![image(6)]);
    assert_eq!(mapped_prefix(&out), 0);

    // The same image maps both filled blocks of each context.
    let out = arrive_with(&mut s, 3, vec![image(5)]);
    assert_eq!(mapped_prefix(&out), 2 * B);
}

/// An arrival whose inputs are not rows of its prompt in order is refused: an input of no rows,
/// one past the prompt's end, and two that overlap.
#[test]
fn an_arrival_whose_inputs_leave_its_prompt_is_refused() {
    let mut s = multimodal();
    let empty = Placeholder {
        length: 0,
        ..image(5)
    };
    let past = Placeholder {
        offset: 7,
        ..image(5)
    };
    let overlapping = Placeholder {
        offset: 4,
        ..image(6)
    };
    for (request, inputs) in [
        (1, vec![empty]),
        (2, vec![past]),
        (3, vec![image(5), overlapping]),
    ] {
        let out = arrive_with(&mut s, request, inputs);
        assert_eq!(told(&out), vec![(request, &Event::End(End::Refused))]);
    }
}

/// A request served through its first block, whose block the pool publishes under identity
/// `block`; the request is then cancelled, so nothing holds the block.
fn published_then_ended(s: &mut Serving, request: RequestId, prompt: &[Token], block: usize) {
    let out = arrive(s, request, prompt, 2);
    let _ = answer_next(s, out, prompt.len() as u32);
    let out = decide(s, &[(request, prompt.len() as u32)]);
    let mut out = place(s, out);
    let launch = launches(&mut out).pop_front().expect("launched");
    for output in finish(s, launch, &[&[10]]) {
        if let Output::Publish(publish) = output {
            s.take(publish.learned(vec![block]));
            let _ = settled(s);
        }
    }
    s.take(Input::Cancelled { request });
    let _ = settled(s);
}

/// A block demoted to the host tier leaves its group; a request whose prefix it holds is asked
/// to wait for its load ([`Load`]) and is admitted, mapping it, only once the pool loaded it.
/// Before that answer it holds no position and nothing about it is launched.
#[test]
fn a_demoted_block_maps_for_a_request_only_after_its_load() {
    let mut s = serving(2);
    let prompt = [1, 2, 3, 4, 5, 6];
    published_then_ended(&mut s, 1, &prompt, 100);

    // The pool evicts the block to the tier: the copy is asked first, the eviction granted once
    // it is stored.
    s.take(Input::Demote { block: 100 });
    let store = match settled(&mut s).pop() {
        Some(Output::Store(store)) => store,
        other => panic!("expected a store, got {other:?}"),
    };
    assert!(store.demotes() && store.block() == 100);
    s.take(store.stored());
    let out = settled(&mut s);
    assert!(matches!(&out[..], [Output::Reclaim(r)] if r.block() == 100 && r.granted()));

    // A request of the same prefix waits for the block's load: no map, no question to the model.
    let out = arrive(&mut s, 2, &prompt, 2);
    let load = out
        .into_iter()
        .find_map(|o| match o {
            Output::Load(load) => Some(load),
            Output::Map(_) | Output::Next(_) => panic!("a request waiting for a load was admitted"),
            _ => None,
        })
        .expect("a load");
    assert_eq!((load.request(), load.digests().len()), (2, 1));
    assert_eq!(s.view(2), None);

    // Once loaded, it is admitted at the block's end, mapping the loaded block.
    s.take(load.loaded(vec![101]));
    let out = settled(&mut s);
    assert!(contains(
        &out,
        |o| matches!(o, Output::Map(m) if m.prefix() == B && m.blocks().len() == 1)
    ));
    assert!(contains(&out, |o| matches!(o, Output::Next(_))));
}

/// A load the pool could not perform (no identity for the block) counts nothing: the request is
/// admitted from what its group holds, which is none of its prefix.
#[test]
fn a_load_that_did_not_complete_maps_nothing() {
    let mut s = serving(2);
    let prompt = [1, 2, 3, 4, 5, 6];
    published_then_ended(&mut s, 1, &prompt, 100);
    s.take(Input::Demote { block: 100 });
    if let Some(Output::Store(store)) = settled(&mut s).pop() {
        s.take(store.stored());
        let _ = settled(&mut s);
    }

    let out = arrive(&mut s, 2, &prompt, 2);
    let load = out
        .into_iter()
        .find_map(|o| match o {
            Output::Load(load) => Some(load),
            _ => None,
        })
        .expect("a load");
    s.take(load.loaded(Vec::new()));
    let out = settled(&mut s);
    assert_eq!(mapped_prefix(&out), 0);

    // A prefetch asks only for blocks the tier holds and the group lacks.
    let digest = s.contexts.tier_blocks()[0].0;
    s.take(Input::Prefetch {
        group: 0,
        digests: vec![digest, Key([7; 32])],
    });
    let prefetch = match settled(&mut s).pop() {
        Some(Output::Prefetch(prefetch)) => prefetch,
        other => panic!("expected a prefetch, got {other:?}"),
    };
    assert_eq!(prefetch.digests(), &vec![digest]);
}

/// A request whose prompt positions `[0, through)` another host computed arrives.
fn arrive_importing(
    s: &mut Serving,
    request: RequestId,
    prompt: &[Token],
    through: usize,
) -> Vec<Output> {
    s.take(Input::Arrived(Arrival {
        request,
        prompt: prompt.to_vec(),
        seed: 0,
        stop: stop(8),
        home: 0,
        params: Vec::new(),
        inputs: Vec::new(),
        salt: Vec::new(),
        skip_reading_prefix_cache: false,
        no_write: false,
        continues: false,
        import: Some(through),
    }));
    settled(s)
}

/// The `Import` of `outputs`, and the other outputs.
fn take_import(outputs: Vec<Output>) -> (Import, Vec<Output>) {
    let mut found = None;
    let mut rest = Vec::new();
    for output in outputs {
        match output {
            Output::Import(import) => found = Some(import),
            other => rest.push(other),
        }
    }
    (found.expect("an import is asked"), rest)
}

/// P/D, the borrower's side: a request imports the prompt another host computed as one step
/// past the step bound. Nothing is asked of the model until the copy ends; then the step lands
/// as a row's does: the blocks it filled are published under the layer's keys, the token the
/// other host sampled reaches the client, and the model is asked for the next step from there.
/// A later request of the same prefix maps what the import published.
#[test]
fn an_imported_prompt_lands_as_a_step_and_publishes_under_the_layers_keys() {
    let mut s = serving(2);
    let prompt: Vec<Token> = (1..=20).collect();
    let out = arrive_importing(&mut s, 1, &prompt, 20);
    let (import, rest) = take_import(out);
    assert_eq!(import.positions(), (0, 20));
    assert!(
        20 > s.contexts.max_bound(),
        "the import's step is past the step bound"
    );
    assert!(!contains(&rest, |o| matches!(o, Output::Next(_))));

    s.take(import.imported(vec![50]));
    let out = settled(&mut s);
    assert!(contains(
        &out,
        |o| matches!(o, Output::Publish(p) if p.blocks().len() == 5)
    ));
    assert_eq!(told(&out), vec![(1, &Event::Tokens(vec![50]))]);
    let view = out.iter().find_map(|o| match o {
        Output::Next(next) => Some(next.view()),
        _ => None,
    });
    assert_eq!(
        view,
        Some(RequestView {
            prompt: 20,
            computed: 20,
            in_flight: 0,
            generated: 1
        })
    );

    // The pool states the published blocks; a request whose prompt shares them maps them.
    for output in out {
        if let Output::Publish(publish) = output {
            let ids = (0..publish.blocks().len()).collect();
            s.take(publish.learned(ids));
            let _ = settled(&mut s);
        }
    }
    let mut longer = prompt.clone();
    longer.push(21);
    let out = arrive(&mut s, 2, &longer, 8);
    assert!(contains(
        &out,
        |o| matches!(o, Output::Map(m) if m.request() == 2 && m.prefix() == 20)
    ));
    assert_eq!(s.refused, 0);
}

/// P/D, a copy that failed: the import's reservation is dropped, and the request computes the
/// prompt here from what it maps. The pool enters an import's blocks in the owner's table only
/// when every page was copied, so nothing of a failed one is released.
#[test]
fn a_failed_import_computes_the_prompt_here() {
    let mut s = serving(2);
    let out = arrive_importing(&mut s, 1, &[1, 2, 3, 4, 5, 6], 6);
    let (import, _) = take_import(out);
    s.take(import.failed());
    let out = settled(&mut s);
    assert!(!contains(&out, |o| matches!(o, Output::Release(_))));
    assert!(contains(
        &out,
        |o| matches!(o, Output::Next(n) if n.view().computed == 0)
    ));
    assert!(told(&out).is_empty());
}

/// P/D: a request cancelled while its positions are copied in is told so at once, but its cells
/// are released, and it is forgotten, only once the copy ended: until then the pool writes them.
#[test]
fn a_request_cancelled_while_importing_releases_its_cells_once_the_copy_ended() {
    let mut s = serving(2);
    let out = arrive_importing(&mut s, 1, &[1, 2, 3, 4, 5, 6], 6);
    let (import, _) = take_import(out);
    s.take(Input::Cancelled { request: 1 });
    let out = settled(&mut s);
    assert_eq!(told(&out), vec![(1, &Event::End(End::Cancelled))]);
    assert!(!contains(&out, |o| matches!(
        o,
        Output::Release(_) | Output::Forget(_)
    )));

    s.take(import.imported(Vec::new()));
    let out = settled(&mut s);
    assert!(contains(&out, |o| matches!(o, Output::Release(_))));
    assert!(contains(
        &out,
        |o| matches!(o, Output::Forget(f) if f.request() == 1)
    ));
}

/// P/D, the lender's side: a request whose prompt was computed lends its committed positions;
/// meanwhile no answer of the model about it is taken and it cannot be preempted. Once the
/// other host took its copy, the request ends here as handed, its cells are released and it is
/// forgotten. A request whose copy was refused runs on here.
#[test]
fn a_lent_request_ends_handed_once_its_copy_is_taken() {
    let mut s = serving(2);
    for request in [1, 2] {
        let out = arrive(&mut s, request, &[1, 2, 3, 4, 5], 8);
        let _ = answer_next(&mut s, out, 5);
    }
    let out = decide(&mut s, &[(1, 5), (2, 5)]);
    let mut out = place(&mut s, out);
    let launch = launches(&mut out).pop_front().expect("the prompts launch");
    let next = out;
    // A step in flight is not lent.
    s.take(Input::Lend { request: 1 });
    let _ = settled(&mut s);
    assert_eq!(s.refused, 1);
    let out = finish(&mut s, launch, &[&[10], &[10]]);

    let mut lends = Vec::new();
    for request in [1, 2] {
        s.take(Input::Lend { request });
        for output in settled(&mut s) {
            if let Output::Lend(lend) = output {
                assert_eq!(lend.through(), 5);
                lends.push(lend);
            }
        }
    }
    assert_eq!(lends.len(), 2);
    // A question asked before the lend is answered by nothing; preemption is refused.
    let refused = s.refused;
    let _ = answer_next(&mut s, out, 1);
    let _ = answer_next(&mut s, next, 1);
    s.take(Input::Preempt { request: 1 });
    let _ = settled(&mut s);
    assert!(s.refused > refused);

    let refused_lend = lends.pop().expect("the second lend");
    s.take(lends.pop().expect("the first lend").taken());
    let out = settled(&mut s);
    assert_eq!(told(&out), vec![(1, &Event::End(End::Handed))]);
    assert!(contains(
        &out,
        |o| matches!(o, Output::Release(r) if r.request() == 1)
    ));
    assert!(contains(
        &out,
        |o| matches!(o, Output::Forget(f) if f.request() == 1)
    ));

    s.take(refused_lend.refused());
    let out = settled(&mut s);
    assert!(told(&out).is_empty());
    assert!(contains(
        &out,
        |o| matches!(o, Output::Next(n) if n.request() == 2 && n.view().computed == 5)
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
        let mut s =
            Serving::try_new(1, budget, 1000, B, 64, 16, decls, vec![1]).expect("valid parameters");
        s.take(Input::Arrived(Arrival {
            request: 7,
            prompt: vec![1, 2, 3, 4, 5],
            seed: 0,
            stop: stop(4),
            home: 0,
            params: Vec::new(),
            inputs: Vec::new(),
            salt: Vec::new(),
            skip_reading_prefix_cache: false,
            no_write,
            continues: false,
            import: None,
        }));
        let out = settled(&mut s);
        let _ = answer_next(&mut s, out, 5);
        let out = decide(&mut s, &[(7, 5)]);
        let mut out = place(&mut s, out);
        let launch = launches(&mut out)
            .pop_front()
            .expect("the prompt step launches");
        let _ = answer_next(&mut s, out, 1);
        let out = finish(&mut s, launch, &[&[10]]);
        assert_eq!(told(&out), vec![(7, &Event::Tokens(vec![10]))]);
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
    let mut s =
        Serving::try_new(1, budget, 1000, B, 64, 16, decls, vec![1]).expect("valid parameters");
    let out = arrive(&mut s, 7, &[1, 2, 3, 4, 5], 4);
    let _ = answer_next(&mut s, out, 5);
    let out = decide(&mut s, &[(7, 5)]);
    let mut out = place(&mut s, out);
    let launch = launches(&mut out)
        .pop_front()
        .expect("the prompt step launches");
    let _ = answer_next(&mut s, out, 1);
    let mut all = finish(&mut s, launch, &[&[10]]);
    let out = answer_next(&mut s, std::mem::take(&mut all), 1);
    all.extend(out);

    for token in [11, 12, 13] {
        let out = decide(&mut s, &[(7, 1)]);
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
    assert!(told(&all).contains(&(7, &Event::End(End::Stopped))));
}

/// Requests 1 and 2 decided together, and the pool's reservations of each, request 1's first.
fn decided_pair(s: &mut Serving) -> (Grow, Grow) {
    let out = arrive(s, 1, &[1, 2, 3, 4, 5], 2);
    let _ = answer_next(s, out, 5);
    let out = arrive(s, 2, &[11, 12, 13, 14, 15, 16], 2);
    let _ = answer_next(s, out, 6);
    let out = decide(s, &[(1, 5), (2, 6)]);
    let mut grows: Vec<Grow> = out
        .into_iter()
        .filter_map(|output| match output {
            Output::Grow(grow) => Some(grow),
            _ => None,
        })
        .collect();
    let second = grows.pop().expect("request 2's reservation");
    let first = grows.pop().expect("request 1's reservation");
    assert_eq!((first.request(), second.request()), (1, 2));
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

    s.take(Input::Defer { request: 2 });
    let mut out = settled(&mut s);
    let launched = launches(&mut out)
        .pop_front()
        .expect("request 1's step launches");
    assert_eq!(rows_of(&launched), vec![1]);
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
    s.decide(|requests, _| {
        lent = requests.split().into_iter().map(|(_, id)| id).collect();
        Vec::new()
    });
    let mut out = settled(&mut s);
    assert!(!lent.contains(&2), "{lent:?}");
    let rejoined = launches(&mut out)
        .pop_front()
        .expect("request 2's step launches");
    assert_eq!(rows_of(&rejoined), vec![2]);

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
/// answered it launches nothing, and its reserved positions are released by the time the pool's
/// late placement arrives (at once, or with that answer, as the withdrawal of a reservation the
/// pool has not answered does): nothing of it is held.
#[test]
fn an_aside_row_ended_or_withdrawn_before_its_late_placement_leaves_nothing_held() {
    for withdraw in [false, true] {
        let mut s = serving(2);
        let (first, second) = decided_pair(&mut s);
        s.take(first.placed());
        let _ = settled(&mut s);
        s.take(Input::Defer { request: 2 });
        let mut out = settled(&mut s);
        let launched = launches(&mut out)
            .pop_front()
            .expect("request 1's step launches");

        if withdraw {
            s.take(Input::Withdraw);
        } else {
            s.take(Input::Cancelled { request: 2 });
        }
        let mut out = settled(&mut s);
        assert!(s.aside.is_empty());

        s.take(second.placed());
        out.extend(settled(&mut s));
        assert!(!contains(&out, |o| matches!(o, Output::Launch(_))));
        assert!(
            contains(
                &out,
                |o| matches!(o, Output::Release(r) if r.request() == 2)
            ),
            "request 2's reserved positions are released ({withdraw})"
        );
        let slot = s.slot(2);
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
    let out = arrive(&mut s, 1, &[1, 2, 3, 4, 5], 2);
    let _ = answer_next(&mut s, out, 5);
    let _ = decide(&mut s, &[(1, 5)]);
    let refused = s.refused;
    s.take(Input::Defer { request: 1 });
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
    s.take(Input::Defer { request: 1 });
    let _ = settled(&mut s);
    assert_eq!(s.refused, refused + 1, "a placed row is not set aside");
    s.take(Input::Defer { request: 2 });
    let _ = settled(&mut s);
    s.take(Input::Defer { request: 2 });
    let _ = settled(&mut s);
    assert_eq!(s.refused, refused + 2, "a row aside is not set aside again");
}

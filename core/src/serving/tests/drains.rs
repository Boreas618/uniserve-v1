//! Drains: a drained scheduler's evictions and lends at its deadline, and uncordoning.

use super::*;

/// A drained scheduler admits nothing, lets its preempted requests leave at once and its
/// running ones at the deadline, evicted; uncordoned, it admits again.
#[test]
fn a_drained_scheduler_evicts_its_requests_at_the_deadline() {
    let mut s = serving(2);

    // Request 7 runs a step; request 8 computed its prompt and is preempted.
    let out = arrive(&mut s, RequestId(8), &[5, 6, 7], 8);
    let _ = answer_next(&mut s, out, 3);
    let out = decide(&mut s, &[(RequestId(8), 3)]);
    let mut out = place(&mut s, out);
    let launch = launches(&mut out).pop_front().expect("8's prompt launches");
    let _ = finish(&mut s, launch, &[&[9]]);
    s.take(Input::Preempt {
        request: RequestId(8),
    });
    let _ = settled(&mut s);
    let out = arrive(&mut s, RequestId(7), &[1, 2, 3, 4, 5], 8);
    let _ = answer_next(&mut s, out, 5);
    let out = decide(&mut s, &[(RequestId(7), 5)]);
    let mut out = place(&mut s, out);
    let launch = launches(&mut out).pop_front().expect("7's prompt launches");

    s.take(Input::Drain {
        deadline: Some(100),
        lend: false,
        fallback: None,
        wave_limit: None,
    });
    let out = settled(&mut s);
    assert_eq!(told(&out), vec![(RequestId(8), &Event::End(End::Evicted))]);
    assert!(contains(
        &out,
        |o| matches!(o, Output::Forget(f) if f.request() == RequestId(8))
    ));
    let out = arrive(&mut s, RequestId(9), &[1, 2], 8);
    assert_eq!(told(&out), vec![(RequestId(9), &Event::End(End::Refused))]);

    // Before the deadline the running request runs on.
    s.take(Input::Tick { now: 50 });
    assert!(told(&settled(&mut s)).is_empty());
    let out = finish(&mut s, launch, &[&[10]]);
    assert_eq!(told(&out), vec![(RequestId(7), &Event::Tokens(vec![10]))]);
    assert!(!s.drained());

    s.take(Input::Tick { now: 100 });
    let out = settled(&mut s);
    assert_eq!(told(&out), vec![(RequestId(7), &Event::End(End::Evicted))]);
    assert!(contains(
        &out,
        |o| matches!(o, Output::Forget(f) if f.request() == RequestId(7))
    ));
    assert!(s.drained());

    s.take(Input::Uncordon);
    let out = arrive(&mut s, RequestId(9), &[1, 2], 8);
    assert!(contains(
        &out,
        |o| matches!(o, Output::Admit(a) if a.request() == RequestId(9))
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
    let out = arrive(&mut first, RequestId(7), &[1, 2, 3, 4, 5, 6, 7, 8, 9], 8);
    let _ = answer_next(&mut first, out, 9);
    let out = decide(&mut first, &[(RequestId(7), 9)]);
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
        fallback: None,
        wave_limit: None,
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
        request: RequestId(7),
        seed: 0,
        stop: stop(7),
        context: NewRequest {
            home: 0,
            prompt: (1..=10).collect(),
            inputs: Vec::new(),
            salt: Vec::new(),
            skip_reading_prefix_cache: false,
            no_write: false,
            chain: None,
        },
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

/// The full blocks an engine published for `prompt`, each with its digest and form, in block
/// order: its machine computes the prompt in one step and commits it.
fn published_blocks(prompt: &[Token]) -> Vec<(Key, KeyForm)> {
    let mut first = serving(2);
    let out = arrive(&mut first, RequestId(7), prompt, 8);
    let _ = answer_next(&mut first, out, prompt.len() as u32);
    let out = decide(&mut first, &[(RequestId(7), prompt.len() as u32)]);
    let mut out = place(&mut first, out);
    let launch = launches(&mut out).pop_front().expect("the prompt launches");
    let out = finish(&mut first, launch, &[&[10]]);
    out.iter()
        .filter_map(|output| match output {
            Output::Publish(publish) => Some(publish.blocks()),
            _ => None,
        })
        .flatten()
        .map(|(_, _, key)| (key.digest, key.form))
        .collect()
}

/// A request that continues no record maps the blocks another engine published once its
/// group's catalogue learned them with no request waiting (a scheduler that starts beside a
/// predecessor of the same layout), at the deepest prefix they reach and without asking the pool
/// for a listing; a machine whose catalogue never learned them computes the whole prompt.
#[test]
fn a_fresh_request_maps_the_blocks_its_catalogue_learned_from_another_engine() {
    let prompt: Vec<Token> = (1..=9).collect();
    let keys = published_blocks(&prompt);
    assert_eq!(keys.len(), 2, "two full blocks of the nine positions");

    let mut unaware = serving(2);
    let out = arrive(&mut unaware, RequestId(8), &prompt, 8);
    let computed = out.iter().find_map(|o| match o {
        Output::Next(next) => Some(next.view().computed),
        _ => None,
    });
    assert_eq!(computed, Some(0));

    let mut next = serving(2);
    let blocks = keys
        .iter()
        .enumerate()
        .map(|(id, (digest, form))| (id, *digest, 0, *form))
        .collect();
    next.take(Catalogue::learned(0, blocks, Vec::new()));
    assert!(
        settled(&mut next).is_empty(),
        "learning asks and tells nothing"
    );

    let out = arrive(&mut next, RequestId(8), &prompt, 8);
    assert!(!contains(&out, |o| matches!(o, Output::List(_))));
    let map = out
        .iter()
        .find_map(|o| match o {
            Output::Map(map) => Some(map),
            _ => None,
        })
        .expect("the request maps the learned blocks");
    assert_eq!(map.prefix(), 8);
    assert_eq!(map.blocks(), &vec![(0, 0, keys[0].0), (0, 1, keys[1].0)]);
}

/// A continuation whose blocks another engine published and its pool's host tier holds, its
/// group holding none: once the pool listed them as the tier's, the request waits for their
/// load ([`Load`]), naming the cell each maps, and is admitted mapping them once loaded.
#[test]
fn a_continuation_loads_the_blocks_the_pools_tier_holds_then_is_admitted() {
    let mut first = serving(2);
    let prompt = [1, 2, 3, 4, 5, 6];
    let out = arrive(&mut first, RequestId(7), &prompt, 8);
    let _ = answer_next(&mut first, out, 6);
    let out = decide(&mut first, &[(RequestId(7), 6)]);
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
        request: RequestId(7),
        seed: 0,
        stop: stop(8),
        context: NewRequest {
            home: 0,
            prompt: prompt.to_vec(),
            inputs: Vec::new(),
            salt: Vec::new(),
            skip_reading_prefix_cache: false,
            no_write: false,
            chain: None,
        },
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
    assert_eq!(load.request(), RequestId(7));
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
    for request in [RequestId(7), RequestId(8), RequestId(9)] {
        let out = arrive(&mut s, request, &[1, 2, 3, 4, 5], 8);
        let _ = answer_next(&mut s, out, 5);
    }
    let out = decide(
        &mut s,
        &[(RequestId(7), 5), (RequestId(8), 5), (RequestId(9), 5)],
    );
    let mut out = place(&mut s, out);
    let launch = launches(&mut out).pop_front().expect("the prompts launch");
    // The model states each request's next step while its prompt runs.
    let _ = answer_next(&mut s, out, 1);
    let _ = finish(&mut s, launch, &[&[10], &[10], &[10]]);
    assert_eq!(s.stated(RequestId(7)), Some(1));

    s.take(Input::Drain {
        deadline: Some(100),
        lend: true,
        fallback: None,
        wave_limit: None,
    });
    assert!(told(&settled(&mut s)).is_empty());
    s.take(Input::Preempt {
        request: RequestId(8),
    });
    let _ = settled(&mut s);
    s.take(Input::Tick { now: 50 });
    let out = settled(&mut s);
    assert!(told(&out).is_empty());
    assert!(lends(out).is_empty(), "nothing lends before the deadline");

    s.take(Input::Tick { now: 100 });
    let out = settled(&mut s);
    assert_eq!(told(&out), vec![(RequestId(8), &Event::End(End::Evicted))]);
    assert!(!keeps_tail(&out));
    let mut lent = lends(out);
    assert_eq!(
        lent.iter()
            .map(|l| (l.request(), l.through(), l.drains()))
            .collect::<Vec<_>>(),
        [(RequestId(7), 5, true), (RequestId(9), 5, true)]
    );
    assert_eq!(
        s.stated(RequestId(7)),
        None,
        "the scheduler holds a lent request no more"
    );
    assert!(!s.drained(), "a request whose lend is open is held");

    let refused = lent.pop().expect("9's lend");
    s.take(lent.pop().expect("7's lend").taken());
    let out = settled(&mut s);
    assert_eq!(told(&out), vec![(RequestId(7), &Event::End(End::Handed))]);
    assert!(contains(
        &out,
        |o| matches!(o, Output::Forget(f) if f.request() == RequestId(7))
    ));
    assert!(!s.drained());

    s.take(refused.refused());
    let out = settled(&mut s);
    assert_eq!(told(&out), vec![(RequestId(9), &Event::End(End::Evicted))]);
    assert!(!keeps_tail(&out));
    assert!(s.drained());
}

/// At a lending drain's deadline a request with a step in flight is asked for no positions, so
/// no decision picks it again, whether the model answered before the deadline or after; its
/// step lands, and it lends with that landing, its committed positions including the step's.
#[test]
fn a_lending_drain_lends_a_request_once_its_step_in_flight_lands() {
    let mut s = serving(2);
    for request in [RequestId(7), RequestId(8)] {
        let out = arrive(&mut s, request, &[1, 2, 3, 4, 5], 8);
        let _ = answer_next(&mut s, out, 5);
    }
    let out = decide(&mut s, &[(RequestId(7), 5), (RequestId(8), 5)]);
    let mut out = place(&mut s, out);
    let launch = launches(&mut out).pop_front().expect("the prompts launch");
    // Request 7's next step is stated while its prompt runs; request 8's question stays open.
    let mut questions = Vec::new();
    for output in out {
        match output {
            Output::Next(next) if next.request() == RequestId(7) => {
                s.take(next.answer(Some((0, 1))));
                let _ = settled(&mut s);
            }
            Output::Next(next) => questions.push(next),
            _ => {}
        }
    }
    assert_eq!(s.stated(RequestId(7)), Some(1));

    s.take(Input::Drain {
        deadline: Some(0),
        lend: true,
        fallback: None,
        wave_limit: None,
    });
    let out = settled(&mut s);
    assert!(
        lends(out).is_empty(),
        "a request with a step in flight does not lend"
    );
    assert_eq!(s.stated(RequestId(7)), Some(0));
    for next in questions {
        s.take(next.answer(Some((0, 1))));
        let _ = settled(&mut s);
    }
    assert_eq!(s.stated(RequestId(8)), Some(0));
    assert!(
        s.candidates().0.is_empty(),
        "no decision picks a held request"
    );

    let out = finish(&mut s, launch, &[&[10], &[11]]);
    assert_eq!(
        told(&out),
        vec![
            (RequestId(7), &Event::Tokens(vec![10])),
            (RequestId(8), &Event::Tokens(vec![11])),
        ]
    );
    assert!(!contains(&out, |o| matches!(o, Output::Next(_))));
    assert!(!keeps_tail(&out));
    let lent = lends(out);
    assert_eq!(
        lent.iter()
            .map(|l| (l.request(), l.through(), l.drains()))
            .collect::<Vec<_>>(),
        [(RequestId(7), 5, true), (RequestId(8), 5, true)]
    );
    for lend in lent {
        s.take(lend.taken());
        let _ = settled(&mut s);
    }
    assert!(s.drained());
}

/// A request a lending drain holds for its lend is held by the drain, not for room: a shortage
/// park it had is dropped with its saved demand, and no wake, whether it was parked before the
/// drain held it or after, gives it demand again, so no decision picks it.
#[test]
fn a_shortage_wake_gives_a_request_held_for_a_drain_s_lend_no_demand() {
    let mut s = serving(2);
    let out = arrive(&mut s, RequestId(7), &[1, 2, 3, 4, 5], 8);
    let _ = answer_next(&mut s, out, 5);
    let out = decide(&mut s, &[(RequestId(7), 5)]);
    let mut out = place(&mut s, out);
    let launch = launches(&mut out).pop_front().expect("the prompt launches");
    let _ = answer_next(&mut s, out, 1);
    assert_eq!(s.stated(RequestId(7)), Some(1));
    s.take(Input::DeferShortage {
        request: RequestId(7),
    });
    let _ = settled(&mut s);
    assert!(s.is_shortage_waiting(RequestId(7)));

    s.take(Input::Drain {
        deadline: Some(0),
        lend: true,
        fallback: None,
        wave_limit: None,
    });
    let out = settled(&mut s);
    assert!(
        lends(out).is_empty(),
        "a request with a step in flight does not lend"
    );
    assert!(!s.is_shortage_waiting(RequestId(7)));

    for _ in 0..2 {
        s.take(Input::WakeShortage { group: None });
        let _ = settled(&mut s);
        assert_eq!(s.stated(RequestId(7)), Some(0));
        assert!(
            s.candidates().0.is_empty(),
            "no decision picks a held request"
        );
        // Parked again while held, the next wake gives it no demand either.
        s.take(Input::DeferShortage {
            request: RequestId(7),
        });
        let _ = settled(&mut s);
    }

    let out = finish(&mut s, launch, &[&[10]]);
    let lent = lends(out);
    assert_eq!(
        lent.iter().map(|l| l.request()).collect::<Vec<_>>(),
        [RequestId(7)],
        "the held request lends once its step landed"
    );
}

/// A request a lending drain holds for its lend is asked nothing more when the model's answers
/// are invalidated (a kernel generation's graphs switch): no decision picks it, and it lends once
/// its step in flight lands.
#[test]
fn an_invalidation_asks_a_request_held_for_a_drain_s_lend_nothing() {
    let mut s = serving(2);
    let out = arrive(&mut s, RequestId(7), &[1, 2, 3, 4, 5], 8);
    let _ = answer_next(&mut s, out, 5);
    let out = decide(&mut s, &[(RequestId(7), 5)]);
    let mut out = place(&mut s, out);
    let launch = launches(&mut out).pop_front().expect("the prompt launches");
    let _ = answer_next(&mut s, out, 1);
    assert_eq!(s.stated(RequestId(7)), Some(1));

    s.take(Input::Drain {
        deadline: Some(0),
        lend: true,
        fallback: None,
        wave_limit: None,
    });
    assert!(lends(settled(&mut s)).is_empty());

    s.take(Input::Invalidate);
    let out = settled(&mut s);
    assert!(
        !contains(&out, |o| matches!(o, Output::Next(_))),
        "a held request is asked nothing"
    );
    assert!(
        s.candidates().0.is_empty(),
        "no decision picks a held request"
    );

    let out = finish(&mut s, launch, &[&[10]]);
    assert!(!contains(&out, |o| matches!(o, Output::Next(_))));
    let lent = lends(out);
    assert_eq!(
        lent.iter()
            .map(|l| (l.request(), l.through(), l.drains()))
            .collect::<Vec<_>>(),
        [(RequestId(7), 5, true)]
    );
}

/// A drain that lends evicts a request preempted before it at once, keeping no tail, as one that
/// evicts does; uncordoned before its deadline, it lends nothing and its requests run on.
#[test]
fn a_lending_drain_evicts_its_preempted_requests_and_lends_nothing_once_uncordoned() {
    let mut s = serving(2);
    for request in [RequestId(7), RequestId(8)] {
        let out = arrive(&mut s, request, &[1, 2, 3, 4, 5], 8);
        let _ = answer_next(&mut s, out, 5);
    }
    let out = decide(&mut s, &[(RequestId(7), 5), (RequestId(8), 5)]);
    let mut questions = place(&mut s, out);
    let launch = launches(&mut questions)
        .pop_front()
        .expect("the prompts launch");
    let _ = finish(&mut s, launch, &[&[10], &[10]]);
    s.take(Input::Preempt {
        request: RequestId(8),
    });
    let _ = settled(&mut s);

    s.take(Input::Drain {
        deadline: Some(100),
        lend: true,
        fallback: None,
        wave_limit: None,
    });
    let out = settled(&mut s);
    assert_eq!(told(&out), vec![(RequestId(8), &Event::End(End::Evicted))]);
    assert!(!keeps_tail(&out));
    assert!(lends(out).is_empty());

    s.take(Input::Uncordon);
    let _ = settled(&mut s);
    s.take(Input::Tick { now: 100 });
    assert!(lends(settled(&mut s)).is_empty());
    let out = answer_next(&mut s, questions, 1);
    assert!(lends(out).is_empty());
    assert_eq!(s.stated(RequestId(7)), Some(1));
}

/// A rolling-wave lending drain (`fallback: Some(fb)`) lends at most `1` running request in
/// Wave 1 while all other running requests keep decoding uninterrupted; Wave 2 widens to at most
/// `2` concurrent lends only after `Input::LendReturned` reports the Wave 1 lend ended.
#[test]
fn a_rolling_wave_lending_drain_bounds_waves_and_keeps_peers_decoding() {
    let mut s = serving(2);
    for request in [RequestId(1), RequestId(2), RequestId(3), RequestId(4)] {
        let out = arrive(&mut s, request, &[1, 2, 3, 4, 5], 16);
        let _ = answer_next(&mut s, out, 5);
    }
    let out = decide(
        &mut s,
        &[
            (RequestId(1), 5),
            (RequestId(2), 5),
            (RequestId(3), 5),
            (RequestId(4), 5),
        ],
    );
    let mut out = place(&mut s, out);
    let launch = launches(&mut out).pop_front().expect("prompts launch");
    let _ = answer_next(&mut s, out, 1);
    let out = finish(&mut s, launch, &[&[10], &[11], &[12], &[13]]);
    let _ = answer_next(&mut s, out, 1);
    assert!(s.allows_arena_expansion());

    // Start a rolling-wave lending drain due immediately, with fallback at t = 1000.
    s.take(Input::Drain {
        deadline: Some(0),
        lend: true,
        fallback: Some(1000),
        wave_limit: None,
    });
    assert!(!s.allows_arena_expansion());
    assert_eq!(s.wave_limit(), 1);
    let out = settled(&mut s);
    let mut wave1 = lends(out);
    assert_eq!(wave1.len(), 1, "Wave 1 lends exactly one seed request");
    let first = wave1.pop().expect("wave 1 lend");
    assert_eq!(
        first.request(),
        RequestId(4),
        "highest-slot running request seeds Wave 1"
    );
    assert!(first.drains());
    assert_eq!(s.wave_active(), &[RequestId(4)]);

    // Requests 1, 2, 3 remain runnable and decode uninterrupted while Wave 1 is open.
    let out = decide(
        &mut s,
        &[(RequestId(1), 1), (RequestId(2), 1), (RequestId(3), 1)],
    );
    let mut out = place(&mut s, out);
    let decode = launches(&mut out).pop_front().expect("peers keep decoding");
    let _ = answer_next(&mut s, out, 1);
    let out = finish(&mut s, decode, &[&[20], &[21], &[22]]);
    assert!(
        !contains(&out, |o| matches!(o, Output::Lend(_))),
        "peers do not lend while Wave 1 is active"
    );
    let _ = answer_next(&mut s, out, 1);

    // Wave 1's lend stands (`taken()` -> `End::Handed`), but Wave 2 must wait until
    // `Input::LendReturned` proves the successor finished importing Wave 1.
    s.take(first.taken());
    let out = settled(&mut s);
    assert_eq!(told(&out), vec![(RequestId(4), &Event::End(End::Handed))]);
    assert!(lends(out).is_empty(), "Wave 2 waits for LendReturned");
    assert_eq!(s.wave_active(), &[RequestId(4)]);
    assert_eq!(s.wave_done(), 0);

    // Duplicate or unrelated LendReturned before Wave 1 returns does nothing.
    s.take(Input::LendReturned {
        request: RequestId(99),
    });
    assert!(lends(settled(&mut s)).is_empty());

    // Wave 1 returns: wave limit widens to 2 and Wave 2 lends 3 and 2 concurrently while 1 runs.
    s.take(Input::LendReturned {
        request: RequestId(4),
    });
    let out = settled(&mut s);
    assert_eq!(s.wave_done(), 1);
    assert_eq!(s.wave_limit(), 2);
    let wave2 = lends(out);
    assert_eq!(
        wave2.iter().map(|l| l.request()).collect::<Vec<_>>(),
        vec![RequestId(3), RequestId(2)],
        "Wave 2 lends at most two requests"
    );
    assert_eq!(s.wave_active(), &[RequestId(3), RequestId(2)]);
    assert_eq!(
        s.stated(RequestId(1)),
        Some(1),
        "request 1 still decodes during Wave 2"
    );

    // Duplicate LendReturned for request 4 is idempotent.
    s.take(Input::LendReturned {
        request: RequestId(4),
    });
    assert!(lends(settled(&mut s)).is_empty());
    assert_eq!(s.wave_done(), 1);

    // Finish Wave 2 and advance to Wave 3 (request 1).
    for l in wave2 {
        s.take(l.taken());
        let _ = settled(&mut s);
    }
    assert!(lends(settled(&mut s)).is_empty());
    s.take(Input::LendReturned {
        request: RequestId(3),
    });
    let mut wave3 = lends(settled(&mut s));
    assert_eq!(wave3.len(), 1);
    let last = wave3.pop().expect("wave 3 lend");
    assert_eq!(last.request(), RequestId(1));
    s.take(last.taken());
    let _ = settled(&mut s);
    assert!(s.drained());
    s.take(Input::LendReturned {
        request: RequestId(2),
    });
    s.take(Input::LendReturned {
        request: RequestId(1),
    });
    let _ = settled(&mut s);
    assert!(s.wave_active().is_empty());
}

/// If a rolling-wave lending drain reaches its hard `fallback` deadline while an earlier wave is
/// still waiting on `LendReturned`, every remaining running request lends at once (`DrainFinality`).
#[test]
fn a_rolling_wave_drain_falls_back_to_all_requests_at_the_hard_deadline() {
    let mut s = serving(2);
    for request in [RequestId(1), RequestId(2), RequestId(3)] {
        let out = arrive(&mut s, request, &[1, 2, 3, 4, 5], 16);
        let _ = answer_next(&mut s, out, 5);
    }
    let out = decide(
        &mut s,
        &[(RequestId(1), 5), (RequestId(2), 5), (RequestId(3), 5)],
    );
    let mut out = place(&mut s, out);
    let launch = launches(&mut out).pop_front().expect("prompts launch");
    let _ = answer_next(&mut s, out, 1);
    let _ = finish(&mut s, launch, &[&[10], &[11], &[12]]);

    s.take(Input::Drain {
        deadline: Some(0),
        lend: true,
        fallback: Some(500),
        wave_limit: None,
    });
    let mut wave1 = lends(settled(&mut s));
    assert_eq!(wave1.len(), 1);
    let first = wave1.pop().expect("wave 1");
    assert_eq!(first.request(), RequestId(3));
    s.take(first.taken());
    let _ = settled(&mut s);

    // Before fallback, requests 1 and 2 stay running because Wave 1 has not returned.
    s.take(Input::Tick { now: 499 });
    assert!(lends(settled(&mut s)).is_empty());

    // At fallback, both remaining running requests lend immediately.
    s.take(Input::Tick { now: 500 });
    let rest = lends(settled(&mut s));
    assert_eq!(
        rest.iter().map(|l| l.request()).collect::<Vec<_>>(),
        vec![RequestId(1), RequestId(2)]
    );
    for l in rest {
        s.take(l.taken());
        let _ = settled(&mut s);
    }
    assert!(s.drained());
}

/// When a wave-selected request finishes naturally or is cancelled while held, its wave slot is
/// released immediately so the drain never stalls; uncordoning restores held requests and
/// re-enables arena expansion (`UncordonRestores`).
#[test]
fn a_rolling_wave_drain_recovers_from_cancellation_and_uncordon() {
    let mut s = serving(2);
    for request in [RequestId(1), RequestId(2), RequestId(3)] {
        let out = arrive(&mut s, request, &[1, 2, 3, 4, 5], 16);
        let _ = answer_next(&mut s, out, 5);
    }
    let out = decide(
        &mut s,
        &[(RequestId(1), 5), (RequestId(2), 5), (RequestId(3), 5)],
    );
    let mut out = place(&mut s, out);
    let launch = launches(&mut out).pop_front().expect("prompts launch");
    let _ = answer_next(&mut s, out, 1);

    // All three have a step in flight: Wave 1 holds request 3 only, leaving 1 and 2 unheld.
    s.take(Input::Drain {
        deadline: Some(0),
        lend: true,
        fallback: Some(500),
        wave_limit: None,
    });
    assert!(lends(settled(&mut s)).is_empty());
    assert_eq!(s.wave_active(), &[RequestId(3)]);
    assert_eq!(s.stated(RequestId(3)), Some(0));
    assert_eq!(s.stated(RequestId(2)), Some(1));
    assert_eq!(s.stated(RequestId(1)), Some(1));

    // Cancelling request 3 frees its wave slot immediately without advancing `wave_done`, so
    // request 2 is held as the new Wave 1 seed.
    s.take(Input::Cancelled {
        request: RequestId(3),
    });
    let _ = settled(&mut s);
    assert_eq!(s.wave_done(), 0);
    assert_eq!(s.wave_active(), &[RequestId(2)]);
    assert_eq!(s.stated(RequestId(2)), Some(0));
    assert_eq!(s.stated(RequestId(1)), Some(1));

    // Uncordoning cancels the rolling-wave drain, clears wave state, and restores expansion.
    s.take(Input::Uncordon);
    let _ = settled(&mut s);
    assert!(s.allows_arena_expansion());
    assert!(s.wave_active().is_empty());
    assert_eq!(s.wave_done(), 0);

    // When the prompt step lands after uncordon, nothing lends and both 1 and 2 continue.
    let out = finish(&mut s, launch, &[&[10], &[11], &[12]]);
    assert!(lends(out).is_empty());
    assert_eq!(s.stated(RequestId(1)), Some(1));
}

/// Passing an explicit full-concurrency `wave_limit: Some(usize::MAX)` lends all running requests
/// in a single concurrent wave (eliminating multi-round serial drain stalls while preserving
/// `WaveWidthBound`, `LendAtMostOnce`, and `NoExpandDuringDrain`).
#[test]
fn explicit_full_wave_limit_lends_all_running_requests_in_one_wave() {
    let budget = Budget {
        tokens: 128,
        requests: 16,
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
        decls: vec![ContextDecl::new("kv", Kind::Append, 0, false)],
        snapshots: Vec::new(),
        computation: Key([1; 32]),
    })
    .expect("valid parameters");
    for request in 1..=16 {
        let out = arrive(&mut s, RequestId(request), &[1, 2, 3, 4, 5], 16);
        let _ = answer_next(&mut s, out, 5);
    }
    let batch: Vec<(RequestId, u32)> = (1..=16).map(|r| (RequestId(r), 5)).collect();
    let out = decide(&mut s, &batch);
    let mut out = place(&mut s, out);
    let launch = launches(&mut out).pop_front().expect("prompts launch");
    let _ = answer_next(&mut s, out, 1);
    let generated: Vec<&[u32]> = vec![&[10]; 16];
    let out = finish(&mut s, launch, &generated);
    let _ = answer_next(&mut s, out, 1);

    s.take(Input::Drain {
        deadline: Some(0),
        lend: true,
        fallback: Some(1000),
        wave_limit: Some(usize::MAX),
    });
    assert!(!s.allows_arena_expansion());
    assert_eq!(s.wave_limit(), usize::MAX);
    let wave1 = lends(settled(&mut s));
    assert_eq!(wave1.len(), 16, "all 16 requests lend in Wave 1");
    assert_eq!(s.wave_active().len(), 16);
    for l in wave1 {
        let req = l.request();
        s.take(l.taken());
        let _ = settled(&mut s);
        s.take(Input::LendReturned { request: req });
        let _ = settled(&mut s);
    }
    assert!(s.drained());
    assert!(s.wave_active().is_empty());
    assert_eq!(s.wave_done(), 16);
}

/// A complete drain (`deadline: None, lend: false`, e.g. a same-layout model-file change where
/// in-flight requests must decode to completion while the successor holds the shared `kv_ro`
/// lease) closes admission without forbidding epoch-private `kv_rw` arena expansion.
#[test]
fn complete_drain_permits_arena_expansion_until_uncordoned_or_drained() {
    let mut s = serving(2);
    let out = arrive(&mut s, RequestId(1), &[1, 2, 3, 4, 5], 16);
    let _ = answer_next(&mut s, out, 5);
    let out = decide(&mut s, &[(RequestId(1), 5)]);
    let mut out = place(&mut s, out);
    let launch = launches(&mut out).pop_front().expect("prompt launches");
    let _ = answer_next(&mut s, out, 1);
    let out = finish(&mut s, launch, &[&[10]]);
    let _ = answer_next(&mut s, out, 1);
    assert!(s.allows_arena_expansion());

    s.take(Input::Drain {
        deadline: None,
        lend: false,
        fallback: None,
        wave_limit: None,
    });
    let _ = settled(&mut s);
    assert!(
        s.allows_arena_expansion(),
        "complete non-lending drain must permit private kv_rw expansion for running requests"
    );
    assert!(!s.drained());

    // A lending or deadline drain still enforces `NoExpandDuringDrain`.
    s.take(Input::Drain {
        deadline: Some(0),
        lend: false,
        fallback: None,
        wave_limit: None,
    });
    assert!(!s.allows_arena_expansion());
}

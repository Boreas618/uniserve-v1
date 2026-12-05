//! Drains: a drained scheduler's evictions and lends at its deadline, and uncordoning.

use super::*;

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
        inputs: Vec::new(),
        salt: Vec::new(),
        skip_reading_prefix_cache: false,
        no_write: false,
        continues: true,
        import: None,
        chain: None,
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
    let out = arrive(&mut first, 7, prompt, 8);
    let _ = answer_next(&mut first, out, prompt.len() as u32);
    let out = decide(&mut first, &[(7, prompt.len() as u32)]);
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
    let out = arrive(&mut unaware, 8, &prompt, 8);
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

    let out = arrive(&mut next, 8, &prompt, 8);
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
        inputs: Vec::new(),
        salt: Vec::new(),
        skip_reading_prefix_cache: false,
        no_write: false,
        continues: true,
        import: None,
        chain: None,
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

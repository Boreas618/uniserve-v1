//! Imported prompts and lent requests: positions another host computed, and a request handed
//! to another host.

use super::*;

/// A request whose prompt positions `[0, through)` another host computed arrives.
fn arrive_importing(
    s: &mut Serving,
    request: RequestId,
    prompt: &[Token],
    through: usize,
) -> Vec<Output> {
    s.take(Input::Arrived(Arrival {
        request,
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
    let out = arrive_importing(&mut s, RequestId(1), &prompt, 20);
    let (import, rest) = take_import(out);
    assert_eq!(import.positions(), (0, 20));
    assert!(
        20 > s.contexts.max_bound(),
        "the import's step is past the step bound"
    );
    assert!(!contains(&rest, |o| matches!(o, Output::Next(_))));

    s.take(import.imported(vec![50], Vec::new()));
    let out = settled(&mut s);
    assert!(contains(
        &out,
        |o| matches!(o, Output::Publish(p) if p.blocks().len() == 5)
    ));
    assert_eq!(told(&out), vec![(RequestId(1), &Event::Tokens(vec![50]))]);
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
    let out = arrive(&mut s, RequestId(2), &longer, 8);
    assert!(contains(
        &out,
        |o| matches!(o, Output::Map(m) if m.request() == RequestId(2) && m.prefix() == 20)
    ));
    assert_eq!(s.refused, 0);
}

/// P/D, a copy that failed: the import's reservation is dropped, and the request computes the
/// prompt here from what it maps. The pool enters an import's blocks in the owner's table only
/// when every page was copied, so nothing of a failed one is released.
#[test]
fn a_failed_import_computes_the_prompt_here() {
    let mut s = serving(2);
    let out = arrive_importing(&mut s, RequestId(1), &[1, 2, 3, 4, 5, 6], 6);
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

/// The `Return` of `outputs`, and the other outputs.
fn take_return(outputs: Vec<Output>) -> (Return, Vec<Output>) {
    let mut found = None;
    let mut rest = Vec::new();
    for output in outputs {
        match output {
            Output::Return(token) => found = Some(token),
            other => rest.push(other),
        }
    }
    (found.expect("the lend is given back"), rest)
}

/// P/D, a lend the request imports nothing of: a lend that holds no position (the lender had
/// committed none), or one whose positions the request maps from its own cache. The lend stands
/// at its lender until this host answers it, so it is given back, and the model is asked for the
/// request's first step only once the pool answered: the request computes its positions here.
#[test]
fn a_request_that_imports_nothing_of_its_lend_gives_it_back_before_its_first_step() {
    let mut s = serving(2);
    let out = arrive_importing(&mut s, RequestId(1), &[1, 2, 3, 4, 5, 6], 0);
    let (token, rest) = take_return(out);
    assert_eq!(token.request(), RequestId(1));
    assert!(!contains(&rest, |o| matches!(
        o,
        Output::Import(_) | Output::Next(_)
    )));

    s.take(token.returned());
    let out = settled(&mut s);
    assert!(contains(
        &out,
        |o| matches!(o, Output::Next(n) if n.view().computed == 0)
    ));
    assert!(told(&out).is_empty());
}

/// A request cancelled while its lend is given back is told so at once, and forgotten only once
/// the pool answered: its owner takes no other request until then.
#[test]
fn a_request_cancelled_while_its_lend_is_given_back_is_forgotten_once_the_pool_answered() {
    let mut s = serving(2);
    let out = arrive_importing(&mut s, RequestId(1), &[1, 2, 3, 4, 5, 6], 0);
    let (token, _) = take_return(out);
    s.take(Input::Cancelled {
        request: RequestId(1),
    });
    let out = settled(&mut s);
    assert_eq!(
        told(&out),
        vec![(RequestId(1), &Event::End(End::Cancelled))]
    );
    assert!(!contains(&out, |o| matches!(o, Output::Forget(_))));

    s.take(token.returned());
    let out = settled(&mut s);
    assert!(!contains(&out, |o| matches!(o, Output::Next(_))));
    assert!(contains(
        &out,
        |o| matches!(o, Output::Forget(f) if f.request() == RequestId(1))
    ));
}

/// P/D: a request cancelled while its positions are copied in is told so at once, and forgotten
/// only once the copy ended: until then the pool writes its cells. They are never released: the
/// pool enters an import's blocks in the owner's table only when every page was copied, and frees
/// them with the owner's table when the request is forgotten.
#[test]
fn a_request_cancelled_while_importing_releases_its_cells_once_the_copy_ended() {
    let mut s = serving(2);
    let out = arrive_importing(&mut s, RequestId(1), &[1, 2, 3, 4, 5, 6], 6);
    let (import, _) = take_import(out);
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

    s.take(import.imported(Vec::new(), Vec::new()));
    let out = settled(&mut s);
    assert!(!contains(&out, |o| matches!(o, Output::Release(_))));
    assert!(contains(
        &out,
        |o| matches!(o, Output::Forget(f) if f.request() == RequestId(1))
    ));
}

/// P/D, the lender's side: a request whose prompt was computed lends its committed positions;
/// meanwhile no answer of the model about it is taken and it cannot be preempted. Once the
/// other host took its copy, the request ends here as handed, its cells are released and it is
/// forgotten. A request whose copy was refused runs on here.
#[test]
fn a_lent_request_ends_handed_once_its_copy_is_taken() {
    let mut s = serving(2);
    for request in [RequestId(1), RequestId(2)] {
        let out = arrive(&mut s, request, &[1, 2, 3, 4, 5], 8);
        let _ = answer_next(&mut s, out, 5);
    }
    let out = decide(&mut s, &[(RequestId(1), 5), (RequestId(2), 5)]);
    let mut out = place(&mut s, out);
    let launch = launches(&mut out).pop_front().expect("the prompts launch");
    let next = out;
    // A step in flight is not lent.
    s.take(Input::Lend {
        request: RequestId(1),
    });
    let _ = settled(&mut s);
    assert_eq!(s.refused, 1);
    let out = finish(&mut s, launch, &[&[10], &[10]]);

    let mut lends = Vec::new();
    for request in [RequestId(1), RequestId(2)] {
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
    s.take(Input::Preempt {
        request: RequestId(1),
    });
    let _ = settled(&mut s);
    assert!(s.refused > refused);

    let refused_lend = lends.pop().expect("the second lend");
    s.take(lends.pop().expect("the first lend").taken());
    let out = settled(&mut s);
    assert_eq!(told(&out), vec![(RequestId(1), &Event::End(End::Handed))]);
    assert!(contains(
        &out,
        |o| matches!(o, Output::Release(r) if r.request() == RequestId(1))
    ));
    assert!(contains(
        &out,
        |o| matches!(o, Output::Forget(f) if f.request() == RequestId(1))
    ));

    s.take(refused_lend.refused());
    let out = settled(&mut s);
    assert!(told(&out).is_empty());
    assert!(contains(
        &out,
        |o| matches!(o, Output::Next(n) if n.request() == RequestId(2) && n.view().computed == 5)
    ));
}

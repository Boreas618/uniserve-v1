//! The host tier: a demoted block maps for a request only after its load.

use super::inputs::mapped_prefix;
use super::*;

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
    published_then_ended(&mut s, RequestId(1), &prompt, 100);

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
    let out = arrive(&mut s, RequestId(2), &prompt, 2);
    let load = out
        .into_iter()
        .find_map(|o| match o {
            Output::Load(load) => Some(load),
            Output::Map(_) | Output::Next(_) => panic!("a request waiting for a load was admitted"),
            _ => None,
        })
        .expect("a load");
    assert_eq!((load.request(), load.digests().len()), (RequestId(2), 1));
    assert_eq!(s.view(RequestId(2)), None);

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
    published_then_ended(&mut s, RequestId(1), &prompt, 100);
    s.take(Input::Demote { block: 100 });
    if let Some(Output::Store(store)) = settled(&mut s).pop() {
        s.take(store.stored());
        let _ = settled(&mut s);
    }

    let out = arrive(&mut s, RequestId(2), &prompt, 2);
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
    let digest = s.contexts.tier_blocks().next().unwrap().0;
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

#[test]
fn serving_take_budgeted_and_step_pending_bound_catalogue_tier_and_migrate_work() {
    let mut s = serving(2);
    let blocks: Vec<(usize, Key, usize, KeyForm)> = (1..=4usize)
        .map(|i| (100 + i, Key([i as u8; 32]), 0, KeyForm::Prefix))
        .collect();
    let tiered: Vec<(Key, usize, KeyForm)> = (10..=12u8)
        .map(|i| (Key([i; 32]), 0, KeyForm::Prefix))
        .collect();

    // Enqueue Catalogue with budget=0: zero blocks learned yet, pending queue non-empty.
    s.take(Catalogue::learned(0, blocks, tiered).budgeted(0));
    assert!(s.has_pending());
    assert_eq!(s.contexts().shared_blocks(0).len(), 0);
    assert_eq!(s.contexts().tier_blocks().len(), 0);
    let _ = settled(&mut s);

    // Step with budget=0 (clamps to 1) then budget=2 until drained.
    let mut steps = 0usize;
    while {
        s.take(Input::StepPending {
            budget: if steps == 0 { 0 } else { 2 },
        });
        s.has_pending()
    } {
        let _ = settled(&mut s);
        steps += 1;
        assert!(steps < 16);
    }
    let _ = settled(&mut s);
    assert!(!s.has_pending());
    assert_eq!(s.contexts().shared_blocks(0).len(), 4);
    assert_eq!(s.contexts().tier_blocks().len(), 3);

    // ForgetTier with budget=1 steps incrementally across all 3 tier digests.
    s.take(
        Input::ForgetTier {
            digests: vec![Key([10; 32]), Key([11; 32]), Key([12; 32])],
        }
        .budgeted(1),
    );
    assert!(s.has_pending());
    assert_eq!(s.contexts().tier_blocks().len(), 2);
    while {
        s.take(Input::StepPending { budget: 1 });
        s.has_pending()
    } {
        let _ = settled(&mut s);
    }
    let _ = settled(&mut s);
    assert!(!s.has_pending());
    assert_eq!(s.contexts().tier_blocks().len(), 0);
}

#[test]
fn serving_listed_budgeted_resumes_only_at_completion_and_handles_cancel() {
    let mut s = serving(2);
    let prompt = [1, 2, 3, 4, 5, 6];
    // Trigger an initial List via Arrival::continues = true (asks pool for catalogue before admit).
    s.take(Input::Arrived(Arrival {
        request: RequestId(1),
        seed: 0,
        stop: stop(2),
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
    let list = settled(&mut s)
        .into_iter()
        .find_map(|o| match o {
            Output::List(l) => Some(l),
            _ => None,
        })
        .expect("expected List output");

    // Answer Listed with 3 blocks and budget=1: request 1 must NOT resume until the final slice.
    let blocks = vec![
        (201, Key([21; 32]), 0, KeyForm::Prefix),
        (202, Key([22; 32]), 0, KeyForm::Prefix),
        (203, Key([23; 32]), 0, KeyForm::Prefix),
    ];
    s.take(list.listed(blocks, Vec::new()).budgeted(1));
    assert!(s.has_pending());
    assert_eq!(s.view(RequestId(1)), None);
    let _ = settled(&mut s);

    // Step 1 more item: still 1 remaining, still not resumed.
    s.take(Input::StepPending { budget: 1 });
    assert!(s.has_pending());
    assert_eq!(s.view(RequestId(1)), None);
    let _ = settled(&mut s);

    // Final slice completes and resumes request 1 cleanly.
    s.take(Input::StepPending { budget: 1 });
    assert!(!s.has_pending());
    let out = settled(&mut s);
    assert!(contains(&out, |o| matches!(o, Output::Next(_))));
    assert!(s.view(RequestId(1)).is_some());

    // Now test interleaved cancel while a second Listed is pending: no panic, no re-admit.
    s.take(Input::Arrived(Arrival {
        request: RequestId(2),
        seed: 0,
        stop: stop(2),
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
    let list2 = settled(&mut s)
        .into_iter()
        .find_map(|o| match o {
            Output::List(l) => Some(l),
            _ => None,
        })
        .expect("expected second List output");
    s.take(
        list2
            .listed(
                vec![
                    (204, Key([24; 32]), 0, KeyForm::Prefix),
                    (205, Key([25; 32]), 0, KeyForm::Prefix),
                ],
                Vec::new(),
            )
            .budgeted(1),
    );
    assert!(s.has_pending());
    s.take(Input::Cancelled {
        request: RequestId(2),
    });
    let _ = settled(&mut s);
    while {
        s.take(Input::StepPending { budget: 1 });
        s.has_pending()
    } {
        let _ = settled(&mut s);
    }
    let _ = settled(&mut s);
    assert_eq!(s.view(RequestId(2)), None);
}

#[test]
fn serving_loaded_budgeted_admits_only_at_completion() {
    let mut s = serving(2);
    // Publish two blocks on group 0, store and demote both to the host tier.
    let prompt = [1, 2, 3, 4, 5, 6, 7, 8, 9];
    let out = arrive(&mut s, RequestId(1), &prompt, 4);
    let _ = answer_next(&mut s, out, 9);
    let out = decide(&mut s, &[(RequestId(1), 9)]);
    let mut out = place(&mut s, out);
    let launch = launches(&mut out).pop_front().expect("prompt launches");
    for output in finish(&mut s, launch, &[&[10]]) {
        if let Output::Publish(publish) = output {
            assert_eq!(publish.blocks().len(), 2);
            s.take(publish.learned(vec![201, 202]));
            let _ = settled(&mut s);
        }
    }
    s.take(Input::Cancelled {
        request: RequestId(1),
    });
    let _ = settled(&mut s);

    for b in [201, 202] {
        s.take(Input::Demote { block: b });
        for o in settled(&mut s) {
            if let Output::Store(st) = o {
                s.take(st.stored());
                let _ = settled(&mut s);
            }
        }
    }
    assert_eq!(s.contexts().shared_blocks(0).len(), 0);
    assert_eq!(s.contexts().tier_blocks().len(), 2);

    // Arrival hits both tier blocks and waits for Load.
    let out = arrive(&mut s, RequestId(2), &prompt, 4);
    let load = out
        .into_iter()
        .find_map(|o| match o {
            Output::Load(l) => Some(l),
            _ => None,
        })
        .expect("expected Load for two tier blocks");
    assert_eq!(load.digests().len(), 2);
    assert_eq!(s.view(RequestId(2)), None);

    // Step Input::Loaded with budget=1: first slice loads one block without admitting request 2.
    s.take(load.loaded(vec![301, 302]).budgeted(1));
    assert!(s.has_pending());
    assert_eq!(s.contexts().shared_blocks(0).len(), 1);
    assert_eq!(s.view(RequestId(2)), None);
    let _ = settled(&mut s);

    // Final slice loads the second block and admits request 2 with prefix 8.
    s.take(Input::StepPending { budget: 1 });
    assert!(!s.has_pending());
    let out = settled(&mut s);
    assert_eq!(s.contexts().shared_blocks(0).len(), 2);
    assert!(contains(&out, |o| matches!(o, Output::Next(_))));
    assert_eq!(s.view(RequestId(2)).map(|v| v.computed), Some(8));
}

#[test]
fn serving_run_or_enqueue_preserves_fifo_when_budget_positive() {
    let mut s = serving(2);
    let key = Key([42; 32]);
    // Queue a Catalogue adding `key` to the host tier with budget=0.
    s.take(Catalogue::learned(0, Vec::new(), vec![(key, 0, KeyForm::Prefix)]).budgeted(0));
    assert!(s.has_pending());
    assert_eq!(s.contexts().tier_blocks().len(), 0);
    let _ = settled(&mut s);

    // Enqueue ForgetTier for the same `key` with budget=1: FIFO requires Catalogue to run first
    // (consuming budget=1), leaving ForgetTier queued behind it rather than overtaking it.
    s.take(Input::ForgetTier { digests: vec![key] }.budgeted(1));
    assert!(s.has_pending());
    assert_eq!(s.contexts().tier_blocks().len(), 1);
    let _ = settled(&mut s);

    // Next step runs ForgetTier and removes `key`, proving Catalogue ran before ForgetTier.
    s.take(Input::StepPending { budget: 1 });
    assert!(!s.has_pending());
    assert_eq!(s.contexts().tier_blocks().len(), 0);
    let _ = settled(&mut s);
}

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
    s.take_budgeted(Catalogue::learned(0, blocks, tiered), 0);
    assert!(s.has_pending());
    assert_eq!(s.contexts().shared_blocks(0).len(), 0);
    assert_eq!(s.contexts().tier_blocks().len(), 0);
    let _ = settled(&mut s);

    // Step with budget=0 (clamps to 1) then budget=2 until drained.
    let mut steps = 0usize;
    while s.step_pending(if steps == 0 { 0 } else { 2 }) {
        let _ = settled(&mut s);
        steps += 1;
        assert!(steps < 16);
    }
    let _ = settled(&mut s);
    assert!(!s.has_pending());
    assert_eq!(s.contexts().shared_blocks(0).len(), 4);
    assert_eq!(s.contexts().tier_blocks().len(), 3);

    // ForgetTier with budget=1 steps incrementally across all 3 tier digests.
    s.take_budgeted(
        Input::ForgetTier {
            digests: vec![Key([10; 32]), Key([11; 32]), Key([12; 32])],
        },
        1,
    );
    assert!(s.has_pending());
    assert_eq!(s.contexts().tier_blocks().len(), 2);
    while s.step_pending(1) {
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
        request: 1,
        prompt: prompt.to_vec(),
        seed: 0,
        stop: stop(2),
        home: 0,
        inputs: Vec::new(),
        salt: Vec::new(),
        skip_reading_prefix_cache: false,
        no_write: false,
        continues: true,
        import: None,
        chain: None,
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
    s.take_budgeted(list.listed(blocks, Vec::new()), 1);
    assert!(s.has_pending());
    assert_eq!(s.view(1), None);
    let _ = settled(&mut s);

    // Step 1 more item: still 1 remaining, still not resumed.
    assert!(s.step_pending(1));
    assert_eq!(s.view(1), None);
    let _ = settled(&mut s);

    // Final slice completes and resumes request 1 cleanly.
    assert!(!s.step_pending(1));
    let out = settled(&mut s);
    assert!(contains(&out, |o| matches!(o, Output::Next(_))));
    assert!(s.view(1).is_some());

    // Now test interleaved cancel while a second Listed is pending: no panic, no re-admit.
    s.take(Input::Arrived(Arrival {
        request: 2,
        prompt: prompt.to_vec(),
        seed: 0,
        stop: stop(2),
        home: 0,
        inputs: Vec::new(),
        salt: Vec::new(),
        skip_reading_prefix_cache: false,
        no_write: false,
        continues: true,
        import: None,
        chain: None,
    }));
    let list2 = settled(&mut s)
        .into_iter()
        .find_map(|o| match o {
            Output::List(l) => Some(l),
            _ => None,
        })
        .expect("expected second List output");
    s.take_budgeted(
        list2.listed(
            vec![
                (204, Key([24; 32]), 0, KeyForm::Prefix),
                (205, Key([25; 32]), 0, KeyForm::Prefix),
            ],
            Vec::new(),
        ),
        1,
    );
    assert!(s.has_pending());
    s.take(Input::Cancelled { request: 2 });
    let _ = settled(&mut s);
    while s.step_pending(1) {
        let _ = settled(&mut s);
    }
    let _ = settled(&mut s);
    assert_eq!(s.view(2), None);
}

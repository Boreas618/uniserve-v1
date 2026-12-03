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

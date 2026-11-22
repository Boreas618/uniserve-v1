//! The numerics a block's key is bound to (SD §4.3): a generation's kernels key the blocks they
//! write by what they compute with, a restart of the same kernels keys them alike, and a trial's
//! blocks are found by no request once the trial rolled back. An image's encoder output is
//! keyed alike: found under the numerics that encoded it, and under no other.

use std::collections::HashSet;

use proto::config::KvCacheConfig;
use proto::request::{ImageEncoder, ImageEncoderInput, ImageInput, Request, RequestId};
use storage::Key;
use storage::runtime;

use super::super::super::{Blocks, Message, RequestStatus};
use super::{DEVICE, Session, batch, full, layout, pin, serving, sized};
use crate::batch::Numerics;
use crate::scheduler::types::span;

/// What the kernels of another generation than the tests' compute with.
fn other() -> Numerics {
    Numerics(Key([2; 32]))
}

/// Has the scheduler of `session` key its blocks by `numerics` from its next batch on, as a
/// switch, a commit or a rollback has every scheduler do.
fn renumber(session: &mut Session, numerics: Numerics) {
    let (reply, replied) = crossbeam_channel::bounded(1);
    session.scheduler.apply(Message::Numerics(numerics, reply));
    replied.recv().unwrap();
}

/// Request `id` of the prompt `1..=12` running on group A with its first `computed` tokens
/// computed, its blocks of four tokens held privately up to its prompt's end.
fn running(session: &mut Session, id: u64, computed: u32) -> RequestId {
    let id = session.request(id, (1..=12).collect());
    let request = session.row_mut(id);
    request.status = RequestStatus::Running;
    request.queued = false;
    request.num_computed_tokens = computed;
    request.blocks[0] = Blocks {
        first: 0,
        shared: 0,
        end: 3,
        asked: 3,
    };
    id
}

/// Request `id` computed its prompt and sampled its first token, and its call's output landed:
/// the keys of the blocks it committed.
fn computes_prompt(session: &mut Session, id: RequestId) -> Vec<Key> {
    let request = session.row_mut(id);
    request.num_computed_tokens = 12;
    request.token_ids.push(13);
    session
        .scheduler
        .commit_filled(id, (&batch("prefill", 0), 0, 0));
    committed(session)
}

/// The class of encoder outputs in a session of one cache group: the class after it.
const ENCODER_CLASS: u8 = 1;

/// Chat request `id` of the prompt `1..=3` whose one image, of digest `[9; 32]`, takes 32 rows
/// of features after its first token, its encoder output keyed as its admission keys it.
fn showing_an_image(session: &mut Session, id: u64) -> RequestId {
    let id = session.request(id, vec![1, 2, 3]);
    let image = ImageInput {
        digest: [9; 32],
        encoded: Vec::new(),
        position: 1,
        num_positions: 1,
        encoders: vec![ImageEncoderInput {
            encoder: ImageEncoder::Vision,
            num_cache_tokens: Some(32),
            max_cache_tokens: None,
            height: None,
            width: None,
        }],
    };
    let Request::Generation(input) = &mut session.row_mut(id).input;
    input.multimodal_inputs.images = vec![image];
    key_encoding(session, id);
    id
}

/// Keys request `id`'s encoder output, which it holds no position of, by the numerics the
/// scheduler serves, as its admission does when it holds no key.
fn key_encoding(session: &mut Session, id: RequestId) {
    let encodings = session.scheduler.kv.encodings_of(session.row(id));
    session.row_mut(id).encodings = encodings;
}

/// The key request `id` names its one encoder output by.
fn encoding(session: &Session, id: RequestId) -> Key {
    let [(key, None)] = session.row(id).encodings[..] else {
        panic!(
            "one encoder output held nowhere: {:?}",
            session.row(id).encodings
        );
    };
    key
}

/// What request `id`'s admission asks for its encoder output: a `Pin` of the output the buffer
/// pool holds under its key, or an `Allocate` that the encode computes it into.
fn asks_for_its_encoding(session: &mut Session, id: RequestId) -> Vec<runtime::Request> {
    let asks = session.scheduler.admission_requests(id);
    asks.into_iter()
        .filter(|ask| span(ask).and_then(|(_, class, _)| class) == Some(ENCODER_CLASS))
        .collect()
}

/// The keys of the `Commit`s the scheduler submitted since the last call.
fn committed(session: &Session) -> Vec<Key> {
    session
        .stamped()
        .into_iter()
        .filter_map(|request| match request {
            runtime::Request::Commit { key, .. } => Some(key),
            _ => None,
        })
        .collect()
}

#[test]
fn a_chain_is_keyed_by_the_numerics_that_compute_it_and_alike_after_a_restart() {
    let prompt: Vec<u32> = (1..=12).collect();
    let keys = |numerics: Option<Numerics>| {
        let mut session = serving(&[full(4)], KvCacheConfig::default());
        if let Some(numerics) = numerics {
            renumber(&mut session, numerics);
        }
        let id = session.request(1, prompt.clone());
        session.row(id).keys[0].clone()
    };

    // Two engines of the same kernels key the prompt's blocks alike.
    let serving = keys(None);
    assert_eq!(serving.len(), 3);
    assert_eq!(keys(None), serving);

    // An engine of other kernels finds none of them.
    let computed_otherwise: HashSet<Key> = keys(Some(other())).into_iter().collect();
    assert!(serving.iter().all(|key| !computed_otherwise.contains(key)));
}

#[test]
fn a_rollback_finds_no_block_the_trial_wrote() {
    let mut session = serving(&[full(4)], KvCacheConfig::default());
    let kept = crate::scheduler::tests::numerics();
    let trial = Numerics::trial(kept, other());

    // Request 1 computed its first block under the kept generation, which committed it, and
    // request 2 waits, keyed by the kept numerics.
    let early = running(&mut session, 1, 4);
    session
        .scheduler
        .commit_filled(early, (&batch("prefill", 0), 0, 0));
    let kept_keys = session.row(early).keys[0].clone();
    assert_eq!(committed(&session), kept_keys[..1]);
    let waiting = session.request(2, (1..=12).collect());
    assert_eq!(session.row(waiting).keys[0], kept_keys);

    // The trial begins: the waiting request is keyed again at its admission, and request 3,
    // which runs on the trial's kernels, commits its blocks under keys of the trial's numerics.
    renumber(&mut session, trial);
    assert!(session.row(waiting).keys.is_empty());
    let during = running(&mut session, 3, 0);
    let trial_keys = computes_prompt(&mut session, during);
    assert_eq!(trial_keys, session.row(during).keys[0]);
    assert_eq!(trial_keys.len(), 3);

    // Request 1 computes on into its second block on the trial's kernels: it publishes none of
    // it under the kept numerics' keys, neither its partial block as it leaves as migratable nor
    // its full blocks as they fill.
    session.row_mut(early).num_computed_tokens = 6;
    session.scheduler.commit_tails(early);
    assert!(committed(&session).is_empty());
    assert!(computes_prompt(&mut session, early).is_empty());

    // The trial rolls back: the kept numerics key every block again, and a request of the same
    // prompt finds the block the kept generation wrote and none the trial wrote.
    renumber(&mut session, kept);
    let after = session.request(4, (1..=12).collect());
    let after_keys = session.row(after).keys[0].clone();
    assert_eq!(after_keys, kept_keys);
    assert!(after_keys.iter().all(|key| !trial_keys.contains(key)));

    // Request 1, which computed on the trial's kernels, still publishes nothing past its first
    // block although its keys are the kept numerics' again.
    session.row_mut(early).token_ids.push(14);
    session.row_mut(early).num_computed_tokens = 13;
    session.scheduler.commit_tails(early);
    assert!(committed(&session).is_empty());
}

#[test]
fn an_image_s_encoding_is_reused_under_the_numerics_that_encoded_it_and_under_no_other() {
    let mut session = layout(&[full(4)], KvCacheConfig::default(), 14);
    let kept = crate::scheduler::tests::numerics();

    // The buffer pool holds on the device the output the serving numerics encoded of request 1's
    // image: under the same numerics, as after a restart of the same kernels, its admission pins
    // that output instead of encoding the image again.
    let waiting = showing_an_image(&mut session, 1);
    let encoded = encoding(&session, waiting);
    session.list(&[(encoded, ENCODER_CLASS, DEVICE)]);
    assert_eq!(
        asks_for_its_encoding(&mut session, waiting),
        [pin(1, ENCODER_CLASS, 0, &[encoded])]
    );

    // Request 2 runs and has not encoded its image of the same bytes yet.
    let running = showing_an_image(&mut session, 2);
    session.row_mut(running).status = RequestStatus::Running;
    session.row_mut(running).queued = false;
    assert_eq!(encoding(&session, running), encoded);

    // Another generation's kernels encode from the next batch on: the waiting request gives up
    // its keys, and keyed again it allocates its output for the image's encode, finding nothing
    // under the output's key of the numerics that served. The running request's encode is the
    // new numerics', so its output is committed under their key.
    renumber(&mut session, other());
    assert!(session.row(waiting).encodings.is_empty());
    key_encoding(&mut session, waiting);
    let computed_otherwise = encoding(&session, waiting);
    assert_ne!(computed_otherwise, encoded);
    assert_eq!(
        asks_for_its_encoding(&mut session, waiting),
        [sized(1, ENCODER_CLASS, 0, 2)]
    );
    assert_eq!(encoding(&session, running), computed_otherwise);

    // The served numerics compute again, as after a rollback: keyed again, the waiting request
    // pins the output they encoded.
    renumber(&mut session, kept);
    key_encoding(&mut session, waiting);
    assert_eq!(
        asks_for_its_encoding(&mut session, waiting),
        [pin(1, ENCODER_CLASS, 0, &[encoded])]
    );
}

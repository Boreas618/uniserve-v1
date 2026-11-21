//! The numerics a block's key is bound to (SD §4.3): a generation's kernels key the blocks they
//! write by what they compute with, a restart of the same kernels keys them alike, and a trial's
//! blocks are found by no request once the trial rolled back.

use std::collections::HashSet;

use proto::config::KvCacheConfig;
use storage::Key;
use storage::runtime;

use super::super::super::{Blocks, Message, RequestStatus};
use super::{Session, batch, full, serving};
use crate::batch::Numerics;
use proto::request::RequestId;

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

//! KV-cache ownership invariants enforced by ledger refusal: each test submits an invalid
//! block or position act to `hlse_core`'s buffer pool, serving, or context machines and asserts
//! that the machine refuses it or ends only the actor's own reference without corrupting state.

mod support;

use hlse_core::Machine;
use hlse_core::contexts::{ContextDecl, Contexts, Input as ContextInput, Kind, NewRequest, Output};
use hlse_core::fault::RequestId;
use hlse_core::key::Key;
use hlse_core::serving::{Input as ServingInput, Output as ServingOutput};
use hlse_core::storage::{Cause, Completion, Medium, OwnerId, Request};
use support::{
    Answering, BLOCK, KV, Pool, answer_next, arrive, context_state, decide, finish, key, launches,
    mapped_prefix, place, publish, serving, settled, step,
};

/// A block must not be released and reused while an in-flight step still reads it. In the
/// serving machine a release is an effect the core issues, not one base code states: a request
/// that ends while a step of it runs on the device has its positions released only once that
/// step's launch ended.
#[test]
fn positions_a_launched_step_still_reads_are_released_only_once_it_ended() {
    let mut machine = serving();
    let arrived = arrive(&mut machine, RequestId(1), &[1, 2, 3, 4, 5]);
    let _ = answer_next(&mut machine, arrived, 5);
    let accepted = decide(&mut machine, &[(RequestId(1), 5)]);
    let mut placed = place(&mut machine, accepted);
    let Some(launch) = launches(&mut placed).pop() else {
        panic!("the prompt's step launches: {placed:?}");
    };

    machine.take(ServingInput::Cancelled {
        request: RequestId(1),
    });
    let cancelled = settled(&mut machine);
    assert!(
        !cancelled
            .iter()
            .any(|output| matches!(output, ServingOutput::Release(_))),
        "{cancelled:?}"
    );

    let ended = finish(&mut machine, launch, 10);
    assert!(
        ended.iter().any(
            |output| matches!(output, ServingOutput::Release(release) if release.request() == RequestId(1))
        ),
        "{ended:?}"
    );
}

/// Positions must count as computed or readable only once a completed write put their content
/// there. In the serving machine a request maps only shared blocks a finished step of an earlier
/// request wrote and the pool published in every context: an admission while that step runs maps
/// nothing, and one after it maps the published prefix.
#[test]
fn positions_count_as_computed_only_once_a_finished_step_wrote_them() {
    let prompt: Vec<u32> = (1..=9).collect();
    let mut machine = serving();
    let arrived = arrive(&mut machine, RequestId(1), &prompt);
    let _ = answer_next(&mut machine, arrived, 9);
    let accepted = decide(&mut machine, &[(RequestId(1), 9)]);
    let mut placed = place(&mut machine, accepted);
    let Some(launch) = launches(&mut placed).pop() else {
        panic!("the prompt's step launches: {placed:?}");
    };

    // The step that writes the prefix is still on the device: nothing of it is mapped.
    let during = arrive(&mut machine, RequestId(2), &prompt);
    assert_eq!(mapped_prefix(&during, RequestId(2)), Some(0), "{during:?}");

    let ended = finish(&mut machine, launch, 10);
    let _ = publish(&mut machine, ended, 0);
    let after = arrive(&mut machine, RequestId(3), &prompt);
    assert_eq!(
        mapped_prefix(&after, RequestId(3)),
        Some(2 * BLOCK),
        "{after:?}"
    );
}

/// A request must not reserve positions beyond its declared length. The context machine
/// reserves a request's positions only within its length: a step past it is refused and changes
/// nothing.
#[test]
fn positions_past_a_request_s_length_are_refused() {
    let declarations = vec![ContextDecl::new("kv", Kind::Append, 0, false)];
    let mut machine = Contexts::new(2, 4, 4, 2, declarations, 1, Key([1; 32]));
    step(
        &mut machine,
        ContextInput::AddRequest(NewRequest {
            home: 0,
            prompt: vec![1, 2, 3],
            inputs: Vec::new(),
            salt: Vec::new(),
            skip_reading_prefix_cache: false,
            no_write: false,
            chain: None,
        }),
    );
    step(&mut machine, ContextInput::Admit { request: 0 });
    let picked = step(
        &mut machine,
        ContextInput::Pick {
            request: 0,
            bound: 4,
        },
    );
    assert!(
        matches!(picked.as_slice(), [Output::Picked { top: 4, .. }]),
        "{picked:?}"
    );
    let before = context_state(&machine);

    let past = step(
        &mut machine,
        ContextInput::Pick {
            request: 0,
            bound: 1,
        },
    );
    assert!(
        matches!(past.as_slice(), [Output::Rejected { .. }]),
        "{past:?}"
    );

    assert_eq!(context_state(&machine), before);
}

fn refused(cause: Cause) -> Option<Completion> {
    Some(Completion::Refused { cause })
}

/// Publishing or storing blocks an owner does not hold must be refused. A commit names the
/// block it publishes by the owner's position, and a position the owner does not hold is
/// refused; a store to the host names blocks by key, and a key no committed block holds stores
/// nothing.
#[test]
fn publishing_or_storing_a_block_the_owner_does_not_hold_changes_nothing() {
    let mut pool = Pool::new();
    pool.attach(1);
    let before = pool.observed();

    assert_eq!(pool.commit(1, 0, 7), refused(Cause::Position));
    let stored = pool.ask(Request::Store {
        group: support::GROUP,
        keys: vec![key(7)],
        tier: Medium::Host,
        reservation: None,
    });
    assert_eq!(stored, Some(Completion::Stored { keys: Vec::new() }));

    assert_eq!(pool.observed(), before);
}

/// Releasing a block held in the prefix cache ends only the releasing owner's reference: the
/// block stays cached and readable by its key, and no allocation hands it out.
#[test]
fn releasing_a_cached_block_ends_only_the_owner_s_reference() {
    let mut pool = Pool::new();
    pool.attach(1);
    pool.attach(2);
    pool.allocate(1, 1);
    assert_eq!(pool.commit(1, 0, 7), Some(Completion::Committed));
    let pinned = pool.ask(Request::Pin {
        owner: OwnerId(2),
        class: KV,
        at: 0,
        keys: vec![key(7)],
    });
    let Some(Completion::Pinned { blocks, .. }) = pinned else {
        panic!("{pinned:?}");
    };
    assert_eq!(blocks.len(), 1);

    assert_eq!(pool.release(1, 0, 1), Some(Completion::Done));

    // Three pages are free; a fourth block is not to be had, since the cached block stays held.
    assert_eq!(
        pool.grow(1, 4),
        Some(Completion::Shortage {
            owner: Some(OwnerId(1)),
            rollback_pages: Vec::new(),
        })
    );
    let pinned = pool.ask(Request::Pin {
        owner: OwnerId(2),
        class: KV,
        at: 1,
        keys: vec![key(7)],
    });
    assert!(
        matches!(pinned, Some(Completion::Pinned { ref blocks, .. }) if blocks.len() == 1),
        "{pinned:?}"
    );
}

/// A physical block must never be placed where a block is already held. A step names positions,
/// not blocks: growing through positions the owner holds places no block again. An allocator that
/// answers the offset of a page the arena holds is refused it, and the block finds no room.
#[test]
fn a_block_is_never_placed_where_a_block_is_held() {
    let mut pool = Pool::new();
    pool.attach(1);
    pool.attach(2);
    pool.allocate(1, 2);
    let before = pool.observed();

    let again = Completion::Place {
        owner: OwnerId(1),
        through: 2 * support::POSITIONS,
        blocks: Vec::new(),
    };
    assert_eq!(pool.grow(1, 2), Some(again));
    assert_eq!(pool.observed(), before);

    pool.answering = Answering::Alias;
    let aliased = pool.grow(2, 1);
    assert_eq!(
        aliased,
        Some(Completion::Shortage {
            owner: Some(OwnerId(2)),
            rollback_pages: Vec::new(),
        })
    );
    assert!(pool.refused > 0, "the aliasing offsets were taken");
    assert_eq!(pool.observed(), before);
}

/// A second release of an already-released block finds the position empty and is refused.
#[test]
fn a_second_release_of_a_block_is_refused() {
    let mut pool = Pool::new();
    pool.attach(1);
    pool.allocate(1, 2);
    assert_eq!(pool.release(1, 0, 1), Some(Completion::Done));
    let before = pool.observed();

    assert_eq!(pool.release(1, 0, 1), refused(Cause::Position));

    assert_eq!(pool.observed(), before);
}

/// Eviction must leave blocks held by any owner in place.
#[test]
fn eviction_leaves_a_held_block_in_place() {
    let mut pool = Pool::new();
    pool.attach(1);
    pool.attach(2);
    pool.allocate(1, 1);
    assert_eq!(pool.commit(1, 0, 7), Some(Completion::Committed));
    let pinned = pool.ask(Request::Pin {
        owner: OwnerId(2),
        class: KV,
        at: 0,
        keys: vec![key(7)],
    });
    assert!(
        matches!(pinned, Some(Completion::Pinned { .. })),
        "{pinned:?}"
    );
    let before = pool.observed();

    let evicted = pool.ask(Request::Evict { keys: vec![key(7)] });
    assert_eq!(evicted, Some(Completion::Evicted { keys: Vec::new() }));

    assert_eq!(pool.observed(), before);
}

/// An owner whose blocks are still being written by a load must not be lent for cross-replica
/// transfer until the load finishes.
#[test]
fn an_owner_a_load_still_writes_is_not_lent() {
    let mut pool = Pool::new();
    pool.attach(1);
    pool.allocate(1, 1);
    assert_eq!(pool.commit(1, 0, 7), Some(Completion::Committed));
    let store = pool.submit(Request::Store {
        group: support::GROUP,
        keys: vec![key(7)],
        tier: Medium::Host,
        reservation: None,
    });
    assert!(matches!(
        pool.completion(store),
        Some(Completion::Copy { .. })
    ));
    let stored = pool.ask(Request::Finish {
        copy: store,
        ok: true,
        after: Vec::new(),
    });
    assert_eq!(stored, Some(Completion::Stored { keys: Vec::new() }));
    assert_eq!(
        pool.ask(Request::Detach {
            owner: OwnerId(1),
            after: Vec::new()
        }),
        Some(Completion::Done)
    );
    let evicted = pool.ask(Request::Evict { keys: vec![key(7)] });
    assert_eq!(evicted, Some(Completion::Evicted { keys: vec![key(7)] }));

    // The host copy is loaded into owner 2's block by a copy that has not ended.
    pool.attach(2);
    let load = pool.submit(Request::Load {
        owner: OwnerId(2),
        class: KV,
        at: 0,
        keys: vec![key(7)],
    });
    assert!(matches!(
        pool.completion(load),
        Some(Completion::Copy { .. })
    ));
    let before = pool.observed();

    let lend = Request::Lend {
        owner: OwnerId(2),
        lease: 1,
        after: Vec::new(),
    };
    assert_eq!(pool.ask(lend.clone()), refused(Cause::Copy));
    assert_eq!(pool.observed(), before);

    let loaded = pool.ask(Request::Finish {
        copy: load,
        ok: true,
        after: Vec::new(),
    });
    assert_eq!(loaded, Some(Completion::Loaded));
    assert_eq!(pool.ask(lend), Some(Completion::Done));
}

/// A release past the owner's held blocks is refused.
#[test]
fn a_release_past_the_owner_s_blocks_is_refused() {
    let mut pool = Pool::new();
    pool.attach(1);
    pool.allocate(1, 1);
    let before = pool.observed();

    assert_eq!(pool.release(1, u32::MAX, 1), refused(Cause::Position));
    assert_eq!(pool.release(1, 0, 2), refused(Cause::Position));

    assert_eq!(pool.observed(), before);
}

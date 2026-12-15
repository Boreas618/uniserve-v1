use super::*;

#[test]
fn an_owner_gets_the_lowest_slot_row_and_then_the_one_given_up_last() {
    let mut fixture = Fixture::new();
    assert_eq!(fixture.attach(1, PREFILL), 1);
    assert_eq!(fixture.attach(2, PREFILL), 2);
    let full = fixture.ask(Request::Attach {
        owner: OwnerId(3),
        group: PREFILL,
    });
    assert_eq!(
        full,
        Some(Completion::Shortage {
            owner: Some(OwnerId(3)),
            rollback_pages: Vec::new(),
        })
    );

    assert_eq!(fixture.detach(1, Vec::new()), Some(Completion::Done));
    assert_eq!(fixture.attach(4, PREFILL), 1);
    assert_eq!(fixture.attach(5, DECODE), 1);
}

#[test]
fn a_request_that_names_what_does_not_fit_is_refused_and_changes_nothing() {
    let mut fixture = Fixture::new();
    fixture.attach(5, PREFILL);
    let refused = |cause| Some(Completion::Refused { cause });

    // R1: an owner number is taken once, and names an owner of the session.
    assert_eq!(
        fixture.ask(Request::Attach {
            owner: OwnerId(5),
            group: PREFILL
        }),
        refused(Cause::Owner)
    );
    assert_eq!(
        fixture.ask(Request::Attach {
            owner: OwnerId(4),
            group: PREFILL
        }),
        refused(Cause::Owner)
    );
    assert_eq!(
        fixture.ask(Request::Attach {
            owner: OwnerId(6),
            group: GroupId(9)
        }),
        refused(Cause::Group)
    );
    assert_eq!(fixture.detach(9, Vec::new()), refused(Cause::Owner));

    // A context grows past the positions its owner holds: a `Grow` through them places nothing.
    fixture.allocate(5, 0, 2);
    assert_eq!(
        fixture.grow(5, 2),
        Some(Completion::Place {
            owner: OwnerId(5),
            through: 2,
            blocks: Vec::new()
        })
    );
    assert_eq!(
        fixture.release(5, 1, 2, Vec::new()),
        refused(Cause::Position)
    );
    assert_eq!(
        fixture.commit(5, 3, 1, Vec::new()),
        refused(Cause::Position)
    );

    // A group of an owner, a size, a group of a stamp and a copy that do not fit: an owner grows
    // on its own group, by no more than its arena holds.
    let elsewhere = Request::Grow {
        group: DECODE,
        stamp: 1,
        items: vec![(OwnerId(5), vec![(KV, 3)])],
    };
    assert_eq!(fixture.ask(elsewhere), refused(Cause::Group));
    assert_eq!(fixture.grow(5, 8), refused(Cause::Size));
    assert_eq!(
        fixture.release(5, 0, 1, vec![(GroupId(9), 1)]),
        refused(Cause::Group)
    );
    assert_eq!(fixture.finish(RequestId(99), true), refused(Cause::Copy));

    // A request number is taken once.
    fixture.pool.take(QUEUE, RequestId(1), Request::List);
    assert_eq!(fixture.response(RequestId(1)), refused(Cause::Request));
    assert_eq!(fixture.free(UNITS), 2);
}

/// A `Grow` item's pages are placed whole or not at all: an item the allocator finds no room for,
/// and moves nothing for, is short, and the owner's context keeps the positions it held.
#[test]
fn a_grow_item_is_placed_whole_or_short() {
    let mut fixture = Fixture::new();
    fixture.attach(1, PREFILL);
    assert_eq!(fixture.allocate(1, 0, 3), [1, 2, 3]);

    assert_eq!(
        fixture.grow(1, 5),
        Some(Completion::Shortage {
            owner: Some(OwnerId(1)),
            rollback_pages: Vec::new(),
        })
    );
    assert_eq!(fixture.free(UNITS), 1);
    assert_eq!(fixture.allocate(1, 3, 1), [4]);
}

#[test]
fn a_released_block_is_reclaimed_when_completed_reaches_every_stamp() {
    let mut fixture = Fixture::new();
    fixture.attach(1, PREFILL);
    fixture.allocate(1, 0, 2);

    // R3: both groups' workers stamped the release.
    let after = vec![(PREFILL, 3), (DECODE, 2)];
    assert_eq!(fixture.release(1, 0, 2, after), Some(Completion::Done));
    assert_eq!(fixture.free(UNITS), 2);

    fixture.advance(PREFILL, 3);
    fixture.checked();
    assert_eq!(fixture.free(UNITS), 2);
    fixture.advance(DECODE, 1);
    assert_eq!(fixture.free(UNITS), 2);
    fixture.advance(DECODE, 2);
    fixture.checked();
    assert_eq!(fixture.free(UNITS), 4);

    // The positions were free from the moment the release was taken.
    assert_eq!(fixture.allocate(1, 0, 1), [1]);
}

#[test]
fn a_commit_takes_effect_at_its_stamp_and_shares_the_block() {
    let mut fixture = Fixture::new();
    fixture.attach(1, PREFILL);
    fixture.attach(2, PREFILL);
    let unit = fixture.allocate(1, 0, 1)[0];

    // R3: until the stamp is reached the block is private and no key names it.
    let id = fixture.submit(
        QUEUE,
        Request::Commit {
            owner: OwnerId(1),
            class: KV,
            at: 0,
            key: key(7),
            tokens: 40,
            after: vec![(PREFILL, 5)],
        },
    );
    assert_eq!(fixture.response(id), None);
    assert_eq!(
        fixture.pin(2, 0, &[7]),
        Some(Completion::Pinned {
            blocks: Vec::new(),
            host: 0
        })
    );
    assert_eq!(
        fixture.commit(1, 0, 8, Vec::new()),
        Some(Completion::Refused {
            cause: Cause::Position
        })
    );

    fixture.advance(PREFILL, 5);
    fixture.checked();
    assert_eq!(fixture.response(id), Some(Completion::Committed));
    assert_eq!(
        fixture.pin(2, 0, &[7]),
        Some(Completion::Pinned {
            blocks: vec![vec![page(unit)]],
            host: 0
        })
    );
    assert_eq!(fixture.listing(), [(key(7), KV, 40, 0b001, 0b01, 0)]);

    // R5: a shared block is not committed again.
    assert_eq!(
        fixture.commit(1, 0, 9, Vec::new()),
        Some(Completion::Refused {
            cause: Cause::Position
        })
    );
}

#[test]
fn a_key_that_is_cached_keeps_its_block() {
    let mut fixture = Fixture::new();
    let first = fixture.cached(1, 7);
    fixture.attach(2, PREFILL);
    let second = fixture.allocate(2, 0, 1)[0];

    // R4: the second block stays private to its owner.
    assert_eq!(
        fixture.commit(2, 0, 7, Vec::new()),
        Some(Completion::Duplicate)
    );
    fixture.attach(3, PREFILL);
    assert_eq!(
        fixture.pin(3, 0, &[7]),
        Some(Completion::Pinned {
            blocks: vec![vec![page(first)]],
            host: 0
        })
    );
    assert_eq!(fixture.release(2, 0, 1, Vec::new()), Some(Completion::Done));
    assert_eq!(fixture.allocate(2, 0, 1), [second]);
}

#[test]
fn a_commit_outlives_the_release_of_its_block() {
    let mut fixture = Fixture::new();
    fixture.attach(1, PREFILL);
    let unit = fixture.allocate(1, 0, 1)[0];
    let id = fixture.submit(
        QUEUE,
        Request::Commit {
            owner: OwnerId(1),
            class: KV,
            at: 0,
            key: key(7),
            tokens: 64,
            after: vec![(PREFILL, 2)],
        },
    );

    // R6: the detach does not cancel the commit; the block becomes shared without a pin.
    assert_eq!(
        fixture.detach(1, vec![(PREFILL, 2)]),
        Some(Completion::Done)
    );
    fixture.advance(PREFILL, 2);
    fixture.checked();
    assert_eq!(fixture.response(id), Some(Completion::Committed));

    fixture.attach(2, PREFILL);
    assert_eq!(
        fixture.pin(2, 0, &[7]),
        Some(Completion::Pinned {
            blocks: vec![vec![page(unit)]],
            host: 0
        })
    );
}

#[test]
fn evict_reclaims_only_shared_blocks_that_nothing_else_holds() {
    let mut fixture = Fixture::new();
    fixture.cached(1, 1);
    fixture.cached(2, 2);
    fixture.attach(3, PREFILL);
    fixture.pin(3, 0, &[2]);

    // R7: the pinned block stays; the completion lists what left.
    let keys = vec![key(1), key(2), key(9)];
    assert_eq!(
        fixture.ask(Request::Evict { keys: keys.clone() }),
        Some(Completion::Evicted { keys: vec![key(1)] })
    );
    assert_eq!(fixture.free(UNITS), 3);

    // R2: a release that waits is a holder too.
    assert_eq!(
        fixture.release(3, 0, 1, vec![(PREFILL, 4)]),
        Some(Completion::Done)
    );
    assert_eq!(
        fixture.ask(Request::Evict { keys: keys.clone() }),
        Some(Completion::Evicted { keys: Vec::new() })
    );
    fixture.advance(PREFILL, 4);
    assert_eq!(
        fixture.ask(Request::Evict { keys }),
        Some(Completion::Evicted { keys: vec![key(2)] })
    );
    assert_eq!(fixture.free(UNITS), 4);
}

/// One key cached in the arenas of two schedulers of a session (each placing its own group's
/// pages through its own queue pair) is two copies: one scheduler's eviction of the key, which it
/// asks once its machine reclaimed its own block, takes only the copy in the arena it places, and
/// the other scheduler, whose machine still holds its copy as cached, pins it.
#[test]
fn an_eviction_takes_only_the_copy_in_the_asking_schedulers_arena() {
    let mut fixture = Fixture::apart(4);
    fixture.cached(1, 9);

    // The decode scheduler caches the same key in its own arena.
    let on_apart = |fixture: &mut Fixture, request: Request| {
        let id = fixture.submit(APART_QUEUE, request);
        fixture.response(id)
    };
    assert!(matches!(
        on_apart(
            &mut fixture,
            Request::Attach {
                owner: OwnerId(2),
                group: DECODE
            }
        ),
        Some(Completion::Attached { .. })
    ));
    let stamp = fixture.pool.group_completed(SERVING, DECODE).unwrap() + 1;
    assert!(matches!(
        on_apart(
            &mut fixture,
            Request::Grow {
                group: DECODE,
                stamp,
                items: vec![(OwnerId(2), vec![(KV, 1)])],
            }
        ),
        Some(Completion::Place { .. })
    ));
    let commit = Request::Commit {
        owner: OwnerId(2),
        class: KV,
        at: 0,
        key: key(9),
        tokens: 64,
        after: Vec::new(),
    };
    assert_eq!(on_apart(&mut fixture, commit), Some(Completion::Committed));
    assert_eq!(
        on_apart(
            &mut fixture,
            Request::Detach {
                owner: OwnerId(2),
                after: Vec::new()
            }
        ),
        Some(Completion::Done)
    );

    // The prefill scheduler reclaims its block and evicts the key.
    assert_eq!(
        fixture.ask(Request::Evict { keys: vec![key(9)] }),
        Some(Completion::Evicted { keys: vec![key(9)] })
    );
    assert_eq!(fixture.free(UNITS), 4);

    // The decode scheduler's next request maps its own copy.
    assert!(matches!(
        on_apart(
            &mut fixture,
            Request::Attach {
                owner: OwnerId(3),
                group: DECODE
            }
        ),
        Some(Completion::Attached { .. })
    ));
    let pinned = on_apart(
        &mut fixture,
        Request::Pin {
            owner: OwnerId(3),
            class: KV,
            at: 0,
            keys: vec![key(9)],
        },
    );
    assert!(
        matches!(&pinned, Some(Completion::Pinned { blocks, .. }) if blocks.len() == 1),
        "the decode scheduler's own copy was taken by the prefill scheduler's eviction: {pinned:?}"
    );
    assert_eq!(fixture.free(APART), 3);
}

/// A shortage that an eviction relieves while no batch runs: the blocks a detached owner left
/// cached fill the arena, another owner's grow is short, and once one key is evicted the same
/// grow is placed with no `completed` word moving in between: the evicted block's page returns
/// to the allocator with the eviction itself, not with the end of a batch the short owner waits
/// to start.
#[test]
fn an_eviction_while_no_batch_runs_gives_its_page_to_the_short_grow() {
    let mut fixture = Fixture::new();
    fixture.attach(1, PREFILL);
    fixture.allocate(1, 0, 4);
    for (at, name) in (0..4).zip(1..) {
        assert_eq!(
            fixture.commit(1, at, name, Vec::new()),
            Some(Completion::Committed)
        );
    }
    assert_eq!(fixture.detach(1, Vec::new()), Some(Completion::Done));
    fixture.attach(2, PREFILL);
    assert_eq!(
        fixture.grow(2, 1),
        Some(Completion::Shortage {
            owner: Some(OwnerId(2)),
            rollback_pages: Vec::new(),
        })
    );

    assert_eq!(
        fixture.ask(Request::Evict { keys: vec![key(1)] }),
        Some(Completion::Evicted { keys: vec![key(1)] })
    );
    assert_eq!(fixture.free(UNITS), 1);
    assert_eq!(fixture.allocate(2, 0, 1).len(), 1);
}

#[test]
fn a_clone_is_a_new_private_block_filled_by_the_worker() {
    let mut fixture = Fixture::new();
    let cached = fixture.cached(1, 7);
    fixture.attach(2, PREFILL);

    let id = fixture.submit(
        QUEUE,
        Request::Clone {
            owner: OwnerId(2),
            class: KV,
            at: 0,
            key: key(7),
        },
    );
    let Some(Completion::Copy {
        group,
        keys,
        from,
        to,
        encodings,
        ..
    }) = fixture.response(id)
    else {
        panic!("no copy")
    };
    assert_eq!(
        (group, keys, from, encodings),
        (PREFILL, vec![key(7)], vec![page(cached)], None)
    );
    // R5: the destination is another block than the cached one.
    assert_ne!(to, [page(cached)]);

    // The position is occupied while the copy writes for it, and the source is held.
    assert_eq!(
        fixture.grow(2, 1),
        Some(Completion::Refused {
            cause: Cause::Position
        })
    );
    assert_eq!(
        fixture.ask(Request::Evict { keys: vec![key(7)] }),
        Some(Completion::Evicted { keys: Vec::new() })
    );

    assert_eq!(fixture.finish(id, true), Some(Completion::Cloned));
    assert_eq!(
        fixture.finish(id, true),
        Some(Completion::Refused { cause: Cause::Copy })
    );
    assert_eq!(
        fixture.commit(2, 0, 8, Vec::new()),
        Some(Completion::Committed)
    );
    assert_eq!(
        fixture.ask(Request::Clone {
            owner: OwnerId(2),
            class: KV,
            at: 1,
            key: key(3)
        }),
        Some(Completion::Refused { cause: Cause::Key })
    );
}

/// R1: an owner number names one owner of its session at a time. After a `Detach`, a copy that
/// still writes for the owner keeps its number taken: another queue pair of the session cannot
/// attach an owner under it until the copy ends.
#[test]
fn an_owner_number_stays_taken_while_a_copy_writes_for_it() {
    let mut fixture = Fixture::apart(4);
    fixture.cached(1, 7);
    fixture.attach(2, PREFILL);
    let id = fixture.submit(
        QUEUE,
        Request::Clone {
            owner: OwnerId(2),
            class: KV,
            at: 0,
            key: key(7),
        },
    );
    assert!(matches!(
        fixture.response(id),
        Some(Completion::Copy { .. })
    ));
    assert_eq!(fixture.detach(2, Vec::new()), Some(Completion::Done));

    let attach_apart = |fixture: &mut Fixture| {
        let id = fixture.submit(
            APART_QUEUE,
            Request::Attach {
                owner: OwnerId(2),
                group: DECODE,
            },
        );
        fixture.response(id)
    };
    assert_eq!(
        attach_apart(&mut fixture),
        Some(Completion::Refused {
            cause: Cause::Owner
        })
    );

    fixture.finish(id, true);
    assert!(matches!(
        attach_apart(&mut fixture),
        Some(Completion::Attached { .. })
    ));
}

#[test]
fn a_failed_copy_retires_its_destination_and_frees_its_position() {
    let mut fixture = Fixture::new();
    fixture.cached(1, 7);
    fixture.attach(2, PREFILL);
    let id = fixture.submit(
        QUEUE,
        Request::Clone {
            owner: OwnerId(2),
            class: KV,
            at: 0,
            key: key(7),
        },
    );
    assert_eq!(fixture.free(UNITS), 2);

    // The give-up is stamped like any finish: the destination is released
    // only when the copy has ended.
    let finish = fixture.submit(
        QUEUE,
        Request::Finish {
            copy: id,
            ok: false,
            after: vec![(PREFILL, 1)],
        },
    );
    assert_eq!(fixture.response(finish), None);
    assert_eq!(fixture.free(UNITS), 2);
    fixture.advance(PREFILL, 1);
    fixture.checked();
    assert_eq!(fixture.response(finish), Some(Completion::Done));
    assert_eq!(fixture.free(UNITS), 3);
    assert_eq!(fixture.allocate(2, 0, 1).len(), 1);
}

#[test]
fn a_store_and_a_load_move_a_key_between_the_device_and_the_host() {
    let mut fixture = Fixture::new();
    let unit = fixture.cached(1, 7);

    // Store: the group's workers copy the device block into a new host block.
    let store = fixture.submit(
        QUEUE,
        Request::Store {
            group: PREFILL,
            keys: vec![key(7), key(9)],
            tier: Medium::Host,
            reservation: None,
        },
    );
    let Some(Completion::Copy { keys, from, to, .. }) = fixture.response(store) else {
        panic!("no copy")
    };
    assert_eq!(
        (keys, from, to),
        (vec![key(7)], vec![page(unit)], vec![run(HOST, 0, 1)])
    );
    assert_eq!(fixture.listing(), [(key(7), KV, 64, 0b001, 0b01, 0)]);
    assert_eq!(
        fixture.finish(store, true),
        Some(Completion::Stored { keys: Vec::new() })
    );
    assert_eq!(fixture.listing(), [(key(7), KV, 64, 0b011, 0b01, 0b11)]);

    // The device copy leaves; a pin now states the host copy.
    assert_eq!(
        fixture.ask(Request::Evict { keys: vec![key(7)] }),
        Some(Completion::Evicted { keys: vec![key(7)] })
    );
    fixture.attach(2, PREFILL);
    assert_eq!(
        fixture.pin(2, 0, &[7]),
        Some(Completion::Pinned {
            blocks: Vec::new(),
            host: 1
        })
    );

    // Load: a new device block, shared and pinned for the owner when its finish takes effect.
    let load = fixture.submit(
        QUEUE,
        Request::Load {
            owner: OwnerId(2),
            class: KV,
            at: 0,
            keys: vec![key(7), key(9)],
        },
    );
    let Some(Completion::Copy { keys, from, to, .. }) = fixture.response(load) else {
        panic!("no copy")
    };
    assert_eq!((keys, from), (vec![key(7)], vec![run(HOST, 0, 1)]));
    assert_eq!(fixture.finish(load, true), Some(Completion::Loaded));
    assert_eq!(
        fixture.pin(2, 1, &[7]),
        Some(Completion::Pinned {
            blocks: vec![to],
            host: 0
        })
    );
    assert_eq!(
        fixture.ask(Request::Evict { keys: vec![key(7)] }),
        Some(Completion::Evicted { keys: Vec::new() })
    );

    // Nothing to load: the request itself is responded to.
    let none = Request::Load {
        owner: OwnerId(2),
        class: KV,
        at: 2,
        keys: vec![key(9)],
    };
    assert_eq!(fixture.ask(none), Some(Completion::Loaded));
}

/// A store copies a key from a region of the group's own: an epoch of another layout holds the
/// key in its own region of the same device, valid in the same memory, which the group's workers
/// do not map, so the store leaves the key to the epoch whose region holds it.
#[test]
fn a_store_reads_no_block_of_another_layout_s_region() {
    let mut fixture = Fixture::new();
    let unit = fixture.cached(1, 7);
    let other = fixture.pool.open_region(
        "units of another layout",
        Medium::Device,
        0,
        (64, 64),
        (1, 4, 5),
    );
    let regions = vec![vec![other], Vec::new(), vec![5, 6], vec![5]];
    fixture.pool.open(
        2,
        2,
        false,
        classes(),
        vec![(GroupId(0), group(0, 2, regions, Memories::one(0)))],
    );

    let store = |group| Request::Store {
        group,
        keys: vec![key(7)],
        tier: Medium::Host,
        reservation: None,
    };
    let across = fixture.submit((2, 0), store(GroupId(0)));
    assert_eq!(
        fixture.response(across),
        Some(Completion::Stored { keys: Vec::new() })
    );

    let same = fixture.submit(QUEUE, store(PREFILL));
    let Some(Completion::Copy { from, .. }) = fixture.response(same) else {
        panic!("no copy")
    };
    assert_eq!(from, vec![page(unit)]);
}

/// A `Listing` states a group as holding a key's device copy when the group may pin it: valid in
/// the memory the group reads it in and visible to its session. A context class's pages lie in
/// arenas that one mapping of the device addresses, so a block another epoch wrote in its own
/// arena of the same memory is a device copy of the group's as well: each session's listing
/// states both blocks as held by its group.
#[test]
fn a_listing_states_a_group_holding_a_block_of_another_epoch_s_arena_on_its_memory() {
    let mut fixture = Fixture::new();
    fixture.cached(1, 7);
    // The other epoch's KV arena, a range of its own on the same device.
    fixture.pool.grant(8, 0, 1 << 20);
    let other = fixture.pool.open_region(
        "units of another epoch",
        Medium::Device,
        8,
        (PAGE, PAGE),
        (0, 5, 5),
    );
    let regions = vec![vec![other], Vec::new(), vec![5, 6], vec![5]];
    fixture.pool.open(
        2,
        2,
        false,
        classes(),
        vec![(GroupId(0), group(0, 2, regions, Memories::one(0)))],
    );
    fixture.arena((2, 0), other, 4);

    // The other epoch commits a block of its own in its region, on the prefill group's memory.
    let queue = (2, 0);
    let owner = OwnerId(1);
    let asks = [
        Request::Attach {
            owner,
            group: GroupId(0),
        },
        Request::Grow {
            group: GroupId(0),
            stamp: 1,
            items: vec![(owner, vec![(KV, 1)])],
        },
        Request::Commit {
            owner,
            class: KV,
            at: 0,
            key: key(8),
            tokens: 64,
            after: Vec::new(),
        },
    ];
    let numbers: Vec<RequestId> = asks
        .into_iter()
        .map(|request| fixture.submit(queue, request))
        .collect();
    let committed = numbers.last().copied().unwrap();
    assert_eq!(fixture.response(committed), Some(Completion::Committed));

    // Each session lists both blocks as held by its group on that memory.
    let held = |listing: Vec<(Key, u8, u16, u8, Groups, Groups)>| -> Vec<(Key, u8, Groups)> {
        let listed = listing.into_iter();
        listed
            .map(|(key, _, _, tiers, held, _)| (key, tiers, held))
            .collect()
    };
    let both = [(key(7), 1, PREFILL.bit()), (key(8), 1, PREFILL.bit())];
    assert_eq!(held(fixture.listing()), both);
    let listed = fixture.submit(queue, Request::List);
    let Some(Completion::Listing { keys }) = fixture.response(listed) else {
        panic!("no listing")
    };
    assert_eq!(held(keys), both);
}

#[test]
fn a_key_that_gained_a_copy_before_the_finish_keeps_it() {
    let mut fixture = Fixture::new();
    fixture.cached(1, 7);
    let first = fixture.submit(
        QUEUE,
        Request::Store {
            group: PREFILL,
            keys: vec![key(7)],
            tier: Medium::Host,
            reservation: None,
        },
    );
    let second = fixture.submit(
        QUEUE,
        Request::Store {
            group: PREFILL,
            keys: vec![key(7)],
            tier: Medium::Host,
            reservation: None,
        },
    );
    assert_eq!(fixture.free(HOST), 0);

    // R4: the second host block is released.
    assert_eq!(
        fixture.finish(first, true),
        Some(Completion::Stored { keys: Vec::new() })
    );
    assert_eq!(
        fixture.finish(second, true),
        Some(Completion::Stored { keys: Vec::new() })
    );
    assert_eq!(fixture.free(HOST), 1);

    // R4 for a load: two owners load the key at once; the second block stays private.
    assert_eq!(
        fixture.ask(Request::Evict { keys: vec![key(7)] }),
        Some(Completion::Evicted { keys: vec![key(7)] })
    );
    fixture.attach(2, PREFILL);
    fixture.attach(3, PREFILL);
    let load = |owner| Request::Load {
        owner: OwnerId(owner),
        class: KV,
        at: 0,
        keys: vec![key(7)],
    };
    let (one, two) = (
        fixture.submit(QUEUE, load(2)),
        fixture.submit(QUEUE, load(3)),
    );
    assert_eq!(fixture.finish(one, true), Some(Completion::Loaded));
    assert_eq!(fixture.finish(two, true), Some(Completion::Duplicate));
    assert_eq!(fixture.detach(3, Vec::new()), Some(Completion::Done));
    assert_eq!(fixture.free(UNITS), 3);
}

#[test]
fn a_trajectory_is_saved_from_the_slot_and_restored_into_it() {
    let mut fixture = Fixture::new();
    let slot = fixture.attach(1, PREFILL);
    let save = fixture.submit(
        QUEUE,
        Request::Save {
            owner: OwnerId(1),
            key: key(5),
            units: 3,
        },
    );
    let Some(Completion::Copy { from, to, .. }) = fixture.response(save) else {
        panic!("no copy")
    };
    assert_eq!(
        (from, to.clone()),
        (vec![run(1, slot, 1)], vec![run(LATENTS, 0, 3)])
    );

    // R1: one save or restore of a slot at a time. The owner may leave meanwhile.
    assert_eq!(
        fixture.ask(Request::Restore {
            owner: OwnerId(1),
            key: key(5)
        }),
        Some(Completion::Refused { cause: Cause::Copy })
    );
    assert_eq!(fixture.detach(1, Vec::new()), Some(Completion::Done));
    assert_eq!(fixture.free(1), 1);
    assert_eq!(fixture.finish(save, true), Some(Completion::Saved));
    assert_eq!(fixture.free(1), 2);

    let slot = fixture.attach(2, DECODE);
    let restore = fixture.submit(
        QUEUE,
        Request::Restore {
            owner: OwnerId(2),
            key: key(5),
        },
    );
    let Some(Completion::Copy { from, to: into, .. }) = fixture.response(restore) else {
        panic!("no copy")
    };
    assert_eq!((from, into), (to, vec![run(2, slot, 1)]));
    assert_eq!(fixture.finish(restore, true), Some(Completion::Restored));
    assert_eq!(
        fixture.ask(Request::Restore {
            owner: OwnerId(2),
            key: key(6)
        }),
        Some(Completion::Refused { cause: Cause::Key })
    );
}

#[test]
fn a_trajectory_saved_under_one_layout_is_restored_under_another_through_the_manifest() {
    let mut fixture = Fixture::new();
    fixture.attach(1, PREFILL);
    let save = fixture.submit(
        QUEUE,
        Request::Save {
            owner: OwnerId(1),
            key: key(5),
            units: 3,
        },
    );
    assert_eq!(fixture.finish(save, true), Some(Completion::Saved));

    // A session of another parallel configuration, the same tensors in another encoding, and
    // one whose trajectories are other tensors; each group's slot rows are the decode group's.
    let group = || {
        let regions = vec![vec![UNITS], Vec::new(), vec![5, 6], vec![5]];
        (GroupId(0), group(0, 2, regions, PART))
    };
    let (other, unlike) = ((2, 0), (3, 0));
    fixture
        .pool
        .open(2, 2, false, laid_out([9; 32]), vec![group()]);
    let (mut classes, trajectory) = laid_out([9; 32]);
    classes[usize::from(TRAJECTORY)].tensors = [7; 32];
    fixture
        .pool
        .open(3, 3, false, (classes, trajectory), vec![group()]);

    let restore = |owner| Request::Restore {
        owner: OwnerId(owner),
        key: key(5),
    };
    for queue in [QUEUE, other, unlike] {
        fixture.submit(
            queue,
            Request::Attach {
                owner: OwnerId(4),
                group: GroupId(0),
            },
        );
    }

    // The layout that saved it copies its bytes as they are; the other names both encodings.
    let same = fixture.submit(QUEUE, restore(4));
    assert!(matches!(
        fixture.response(same),
        Some(Completion::Copy {
            encodings: None,
            ..
        })
    ));
    let across = fixture.submit(other, restore(4));
    let Some(Completion::Copy {
        from, encodings, ..
    }) = fixture.response(across)
    else {
        panic!("no copy")
    };
    assert_eq!(
        (from, encodings),
        (vec![run(LATENTS, 0, 3)], Some(([0; 32], [9; 32])))
    );
    let id = fixture.submit(
        other,
        Request::Finish {
            copy: across,
            ok: true,
            after: Vec::new(),
        },
    );
    assert_eq!(fixture.response(id), Some(Completion::Restored));

    // R1: other tensors are refused, and the scheduler takes the refusal as a miss.
    let refused = fixture.submit(unlike, restore(4));
    assert_eq!(
        fixture.response(refused),
        Some(Completion::Refused {
            cause: Cause::Class
        })
    );
}

#[test]
fn a_load_names_the_encoding_of_the_host_copies_it_reads() {
    let mut fixture = Fixture::new();
    // The other layout's KV arena, over a memory space of its own on the prefill group's device.
    fixture.pool.grant(8, 0, 1 << 20);
    let arena = fixture.pool.open_region(
        "units of another layout",
        Medium::Device,
        8,
        (PAGE, PAGE),
        (0, 5, 5),
    );
    let regions = vec![vec![arena], Vec::new(), vec![5, 6], vec![5]];
    fixture.pool.open(
        2,
        2,
        false,
        laid_out([9; 32]),
        vec![(GroupId(0), group(0, 1, regions, PART))],
    );
    let other = (2, 0);
    fixture.arena(other, arena, 4);

    // Key 7 stored by the serving layout, key 8 by the other one, each from a block it committed.
    fixture.cached(1, 7);
    for request in [
        Request::Attach {
            owner: OwnerId(1),
            group: GroupId(0),
        },
        Request::Grow {
            group: GroupId(0),
            stamp: 1,
            items: vec![(OwnerId(1), vec![(KV, 1)])],
        },
        Request::Commit {
            owner: OwnerId(1),
            class: KV,
            at: 0,
            key: key(8),
            tokens: 64,
            after: Vec::new(),
        },
        Request::Detach {
            owner: OwnerId(1),
            after: Vec::new(),
        },
    ] {
        fixture.submit(other, request);
    }
    for (queue, name, group) in [(QUEUE, 7, PREFILL), (other, 8, GroupId(0))] {
        let store = fixture.submit(
            queue,
            Request::Store {
                group,
                keys: vec![key(name)],
                tier: Medium::Host,
                reservation: None,
            },
        );
        fixture.response(store);
        let id = fixture.submit(
            queue,
            Request::Finish {
                copy: store,
                ok: true,
                after: Vec::new(),
            },
        );
        fixture.response(id);
    }
    // Each key's device block leaves by its own session's eviction: the other layout's block lies
    // in an arena of its own.
    for (queue, name) in [(QUEUE, 7), (other, 8)] {
        let evict = fixture.submit(
            queue,
            Request::Evict {
                keys: vec![key(name)],
            },
        );
        assert_eq!(
            fixture.response(evict),
            Some(Completion::Evicted {
                keys: vec![key(name)]
            })
        );
    }

    // One copy names one pair of encodings: the leading keys written in the first one's.
    fixture.attach(2, PREFILL);
    let load = |keys: Vec<Key>| Request::Load {
        owner: OwnerId(2),
        class: KV,
        at: 0,
        keys,
    };
    let Some(Completion::Copy {
        keys, encodings, ..
    }) = fixture.ask(load(vec![key(7), key(8)]))
    else {
        panic!("no copy")
    };
    assert_eq!((keys, encodings), (vec![key(7)], None));

    let Some(Completion::Copy {
        keys, encodings, ..
    }) = fixture.ask(Request::Load {
        owner: OwnerId(2),
        class: KV,
        at: 1,
        keys: vec![key(8)],
    })
    else {
        panic!("no copy")
    };
    assert_eq!((keys, encodings), (vec![key(8)], Some(([9; 32], [0; 32]))));
}

/// A `Grow` item reaches each context class by its own bound: a class grows the blocks up to the
/// position the item reaches in it, and a class it names no reach of grows none. An item that
/// names a class of no context, or one class twice, is refused and changes nothing.
#[test]
fn a_grow_item_grows_each_context_class_to_its_own_reach() {
    let mut fixture = Fixture::new();

    // A session whose products are a second appended context, of two positions a block, in the
    // same arena as its KV.
    fixture.pool.grant(8, 0, 1 << 20);
    let arena = fixture.pool.open_region(
        "units of two contexts",
        Medium::Device,
        8,
        (PAGE, PAGE),
        (0, 9, 9),
    );
    let (mut classes, trajectory) = classes();
    classes[PRODUCT as usize].context = Some(Context::Appended { positions: 2 });
    classes[PRODUCT as usize].pages = vec![(PAGE, PAGE)];
    let regions = vec![vec![arena], Vec::new(), vec![arena], Vec::new()];
    fixture.pool.open(
        2,
        2,
        false,
        (classes, trajectory),
        vec![(GroupId(0), group(0, 2, regions, Memories::one(0)))],
    );
    fixture.arena((2, 0), arena, 8);

    let queue = (2, 0);
    let owner = OwnerId(1);
    let attach = fixture.submit(
        queue,
        Request::Attach {
            owner,
            group: GroupId(0),
        },
    );
    assert!(matches!(
        fixture.response(attach),
        Some(Completion::Attached { .. })
    ));
    let grow = |stamp, reaches: Vec<(u8, u32)>| Request::Grow {
        group: GroupId(0),
        stamp,
        items: vec![(owner, reaches)],
    };
    // The furthest reach and the `(class, position)` of each block a `Place` states.
    let placed = |completion: Option<Completion>| match completion {
        Some(Completion::Place {
            through, blocks, ..
        }) => {
            let blocks: Vec<(u8, u32)> = blocks.into_iter().map(|(c, at, _)| (c, at)).collect();
            (through, blocks)
        }
        other => panic!("a grow responded {other:?}"),
    };

    // KV reaches position 3 (three blocks of one position), products position 2 (one block).
    let first = fixture.submit(queue, grow(1, vec![(KV, 3), (PRODUCT, 2)]));
    assert_eq!(
        placed(fixture.response(first)),
        (3, vec![(KV, 0), (KV, 1), (KV, 2), (PRODUCT, 0)])
    );

    // Products alone reach further: KV grows nothing.
    let second = fixture.submit(queue, grow(2, vec![(PRODUCT, 4)]));
    assert_eq!(placed(fixture.response(second)), (4, vec![(PRODUCT, 1)]));

    // A class of no context, or a class named twice, is refused and takes no page.
    let refused = |cause| Some(Completion::Refused { cause });
    let free = fixture.free(arena);
    let stray = fixture.submit(queue, grow(3, vec![(KV, 5), (TRAJECTORY, 5)]));
    assert_eq!(fixture.response(stray), refused(Cause::Class));
    let twice = fixture.submit(queue, grow(3, vec![(KV, 5), (KV, 6)]));
    assert_eq!(fixture.response(twice), refused(Cause::Class));
    assert_eq!(fixture.free(arena), free);
}

/// A `Grow` item places an overwritten context's live page and the checkpoint its reach names,
/// each only where the owner holds none, as required pages of the item's set: the `Commit` of the
/// checkpoint the step wrote finds its block, and an item that reaches a checkpoint the owner
/// holds places nothing more.
#[test]
fn a_grow_item_places_the_checkpoint_an_overwritten_context_s_reach_names() {
    let mut fixture = Fixture::new();

    // A session whose products are an overwritten context (a recurrent state), in the same arena
    // as its KV.
    fixture.pool.grant(8, 0, 1 << 20);
    let arena = fixture.pool.open_region(
        "units of two contexts",
        Medium::Device,
        8,
        (PAGE, PAGE),
        (0, 9, 9),
    );
    let (mut classes, trajectory) = classes();
    classes[PRODUCT as usize].context = Some(Context::Overwritten);
    classes[PRODUCT as usize].pages = vec![(PAGE, PAGE)];
    let regions = vec![vec![arena], Vec::new(), vec![arena], Vec::new()];
    fixture.pool.open(
        2,
        2,
        false,
        (classes, trajectory),
        vec![(GroupId(0), group(0, 2, regions, Memories::one(0)))],
    );
    fixture.arena((2, 0), arena, 8);

    let queue = (2, 0);
    let owner = OwnerId(1);
    let attach = fixture.submit(
        queue,
        Request::Attach {
            owner,
            group: GroupId(0),
        },
    );
    assert!(matches!(
        fixture.response(attach),
        Some(Completion::Attached { .. })
    ));
    let grow = |stamp, reaches: Vec<(u8, u32)>| Request::Grow {
        group: GroupId(0),
        stamp,
        items: vec![(owner, reaches)],
    };
    // The furthest appended reach and the `(class, position)` of each block a `Place` states.
    let placed = |completion: Option<Completion>| match completion {
        Some(Completion::Place {
            through, blocks, ..
        }) => {
            let blocks: Vec<(u8, u32)> = blocks.into_iter().map(|(c, at, _)| (c, at)).collect();
            (through, blocks)
        }
        other => panic!("a grow responded {other:?}"),
    };

    // The first step crosses no block's end: the live page alone.
    let first = fixture.submit(queue, grow(1, vec![(KV, 1), (PRODUCT, 0)]));
    assert_eq!(
        placed(fixture.response(first)),
        (1, vec![(KV, 0), (PRODUCT, 0)])
    );

    // The next crosses the end of the third block: the checkpoint after three blocks, at
    // position 3, beside the live page the owner holds.
    let second = fixture.submit(queue, grow(2, vec![(KV, 3), (PRODUCT, 3)]));
    assert_eq!(
        placed(fixture.response(second)),
        (3, vec![(KV, 1), (KV, 2), (PRODUCT, 3)])
    );

    // The checkpoint's commit finds its block.
    let commit = fixture.submit(
        queue,
        Request::Commit {
            owner,
            class: PRODUCT,
            at: 3,
            key: key(9),
            tokens: 3,
            after: Vec::new(),
        },
    );
    assert_eq!(fixture.response(commit), Some(Completion::Committed));

    // A reach of a checkpoint the owner holds places nothing; an item of no appended reach
    // reaches position 0.
    let again = fixture.submit(queue, grow(3, vec![(PRODUCT, 3)]));
    assert_eq!(placed(fixture.response(again)), (0, Vec::new()));
    let next = fixture.submit(queue, grow(4, vec![(PRODUCT, 4)]));
    assert_eq!(placed(fixture.response(next)), (0, vec![(PRODUCT, 4)]));
}

#[test]
fn bounded_list_and_evict_yield_and_interleave_preserving_r1() {
    let mut fixture = Fixture::new();
    for i in 1..=3u8 {
        fixture.cached(u64::from(i), i);
    }

    // Submit List with budget=1: scans 1 cache entry inline and queues the remainder.
    fixture.number += 1;
    let list_id = RequestId(fixture.number);
    fixture.pool.take_budgeted(QUEUE, list_id, Request::List, 1);
    fixture.checked();
    assert!(fixture.pool.has_pending_maintenance());
    assert!(
        fixture.pool.snapshot().is_err(),
        "snapshot must refuse while bounded maintenance is pending"
    );

    // Interleave high-priority Pin and Commit on the same queue pair while List is pending.
    fixture.attach(10, PREFILL);
    assert!(matches!(
        fixture.pin(10, 0, &[1]),
        Some(Completion::Pinned { blocks, .. }) if blocks.len() == 1
    ));
    let u = fixture.allocate(10, 1, 1)[0];
    assert!(u > 0);
    assert_eq!(
        fixture.commit(10, 1, 4, Vec::new()),
        Some(Completion::Committed)
    );
    assert_eq!(fixture.detach(10, Vec::new()), Some(Completion::Done));

    // Enqueue batch Evict with budget=0 (enqueue only, zero scan inline).
    fixture.number += 1;
    let evict_id = RequestId(fixture.number);
    fixture.pool.take_budgeted(
        QUEUE,
        evict_id,
        Request::Evict {
            keys: vec![key(1), key(2), key(3)],
        },
        0,
    );
    fixture.checked();
    assert!(fixture.pool.has_pending_maintenance());

    // Step with budget=0 (clamps to 1) then budget=1 until drained.
    let mut steps = 0usize;
    while fixture
        .pool
        .step_maintenance(if steps == 0 { 0 } else { 1 })
    {
        fixture.checked();
        steps += 1;
        assert!(steps < 32, "maintenance failed to terminate");
    }
    fixture.checked();
    assert!(!fixture.pool.has_pending_maintenance());
    assert!(fixture.pool.snapshot().is_ok());

    match fixture.response(list_id) {
        Some(Completion::Listing { keys }) => {
            assert_eq!(keys.len(), 4);
        }
        other => panic!("expected Listing with 4 keys, got {other:?}"),
    }
    assert_eq!(
        fixture.response(evict_id),
        Some(Completion::Evicted {
            keys: vec![key(1), key(2), key(3)],
        })
    );
}

#[test]
fn bounded_shrink_resize_evict_region_trial_lifecycle_and_close_drop() {
    let mut fixture = Fixture::new();
    // Place 4 unpinned cached blocks across pages 1..=4.
    for i in 1..=4u8 {
        fixture.cached(u64::from(i), i);
    }

    // Bounded shrinking Resize from 5*PAGE down to 3*PAGE (evicts pages 3..=4 across steps).
    fixture.number += 1;
    let resize_id = RequestId(fixture.number);
    fixture.pool.take_budgeted(
        QUEUE,
        resize_id,
        Request::SetTarget {
            arena: u32::from(UNITS),
            bytes: 3 * PAGE,
        },
        1,
    );
    fixture.checked();
    assert!(fixture.pool.has_pending_maintenance());

    // Interleave a high-priority Attach + Pin for page-1 key mid-shrink.
    fixture.attach(20, PREFILL);
    assert!(matches!(
        fixture.pin(20, 0, &[1]),
        Some(Completion::Pinned { blocks, .. }) if blocks.len() == 1
    ));

    let mut steps = 0usize;
    while fixture.pool.step_maintenance(1) {
        fixture.checked();
        steps += 1;
        assert!(steps < 32);
    }
    fixture.checked();
    assert_eq!(
        fixture.response(resize_id),
        Some(Completion::Resized { bytes: 3 * PAGE })
    );
    assert_eq!(fixture.detach(20, Vec::new()), Some(Completion::Done));

    // Bounded evict_region_budgeted: bytes=0 evicts the whole region (including host copies).
    let store = fixture.submit(
        QUEUE,
        Request::Store {
            group: PREFILL,
            keys: vec![key(1)],
            tier: Medium::Host,
            reservation: None,
        },
    );
    let _ = fixture.response(store);
    let fin = fixture.submit(
        QUEUE,
        Request::Finish {
            copy: store,
            ok: true,
            after: Vec::new(),
        },
    );
    let _ = fixture.response(fin);
    fixture.pool.evict_region_budgeted(HOST, 0, 1);
    while fixture.pool.step_maintenance(1) {
        fixture.checked();
    }
    fixture.checked();
    fixture.pool.evict_region_budgeted(UNITS, 2 * PAGE, 1);
    while fixture.pool.step_maintenance(1) {
        fixture.checked();
    }
    fixture.checked();

    // Open a trial epoch (session 2, epoch 2), commit a block, and promote via commit_update_budgeted.
    let regions = vec![vec![UNITS], Vec::new(), vec![5, 6], vec![5]];
    fixture.pool.open(
        2,
        2,
        true,
        classes(),
        vec![(PREFILL, group(0, 1, regions.clone(), PART))],
    );
    let trial_q = (2u32, 0u16);
    fixture.lease(trial_q);
    let _ = fixture.submit(
        trial_q,
        Request::Attach {
            owner: OwnerId(1),
            group: PREFILL,
        },
    );
    let _ = fixture.submit(
        trial_q,
        Request::Grow {
            group: PREFILL,
            stamp: 1,
            items: vec![(OwnerId(1), vec![(KV, 1)])],
        },
    );
    let _ = fixture.submit(
        trial_q,
        Request::Commit {
            owner: OwnerId(1),
            class: KV,
            at: 0,
            key: key(55),
            tokens: 64,
            after: Vec::new(),
        },
    );
    let _ = fixture.submit(
        trial_q,
        Request::Detach {
            owner: OwnerId(1),
            after: Vec::new(),
        },
    );
    fixture.pool.commit_update_budgeted(2, 1);
    while fixture.pool.step_maintenance(1) {
        fixture.checked();
    }
    fixture.checked();
    // Key 55 is now visible to epoch 1.
    fixture.attach(30, PREFILL);
    assert!(matches!(
        fixture.pin(30, 0, &[55]),
        Some(Completion::Pinned { blocks, .. }) if blocks.len() == 1
    ));
    assert_eq!(fixture.detach(30, Vec::new()), Some(Completion::Done));

    // Open trial epoch 3, commit a block, queue a List for session 3, then close + roll_back_budgeted.
    fixture.pool.open(
        3,
        3,
        true,
        classes(),
        vec![(PREFILL, group(0, 1, regions, PART))],
    );
    let trial3_q = (3u32, 0u16);
    fixture.lease(trial3_q);
    fixture.number += 1;
    let s1_list = RequestId(fixture.number);
    fixture.pool.take_budgeted(QUEUE, s1_list, Request::List, 0);
    fixture.number += 1;
    let s3_list = RequestId(fixture.number);
    fixture
        .pool
        .take_budgeted(trial3_q, s3_list, Request::List, 0);
    // Closing session 3 drops session 3's maintenance while preserving session 1's queued List.
    fixture.pool.close(3);
    fixture.checked();
    assert!(fixture.pool.has_pending_maintenance());
    fixture.pool.roll_back_budgeted(3, 1);
    while fixture.pool.step_maintenance(1) {
        fixture.checked();
    }
    fixture.checked();
    assert!(matches!(
        fixture.response(s1_list),
        Some(Completion::Listing { .. })
    ));
    assert_eq!(fixture.response(s3_list), None);
}

#[test]
fn large_cache_tail_reach_shrink_host_retire_and_trial_sweep_preserve_exact_semantics() {
    // 6,000-block paged cache + host copies + trial lifecycle exercising O(log N + |tail|)
    // `running_reach`, `ConvergeTarget`, single-pass `holdings`,
    // `non_paged_keys` region eviction, and `trial_keys` commit/rollback sweeps.
    let key_u32 = |n: u32| {
        let mut bytes = [0u8; 32];
        bytes[..4].copy_from_slice(&n.to_le_bytes());
        bytes[4] = 0xA5;
        Key(bytes)
    };

    const TOTAL_BLOCKS: u32 = 6_000;
    const PIN_INDEX: u32 = 2_500;
    const SHRINK_BOUND_BLOCKS: u32 = 5_500;
    const HOST_BLOCKS: u32 = 32;

    let mut fixture = Fixture::built(PART, PART, TOTAL_BLOCKS + 100, HOST_BLOCKS + 4);
    fixture.attach(1, PREFILL);

    // Populate 6,000 cached device blocks in chunks without calling O(N) `pool.check()` per block.
    let mut next_pos = 0u32;
    let mut stamp = 1u64;
    while next_pos < TOTAL_BLOCKS {
        let batch_end = (next_pos + 500).min(TOTAL_BLOCKS);
        fixture.number += 1;
        let grow_id = RequestId(fixture.number);
        fixture.pool.take(
            QUEUE,
            grow_id,
            Request::Grow {
                group: PREFILL,
                stamp,
                items: vec![(OwnerId(1), vec![(KV, batch_end)])],
            },
        );
        fixture.carry_out();
        assert!(matches!(
            fixture.response(grow_id),
            Some(Completion::Place { .. })
        ));
        for pos in next_pos..batch_end {
            fixture.number += 1;
            let cid = RequestId(fixture.number);
            fixture.pool.take(
                QUEUE,
                cid,
                Request::Commit {
                    owner: OwnerId(1),
                    class: KV,
                    at: pos,
                    key: key_u32(pos + 1),
                    tokens: 64,
                    after: Vec::new(),
                },
            );
            fixture.carry_out();
            assert_eq!(fixture.response(cid), Some(Completion::Committed));
        }
        next_pos = batch_end;
        stamp += 1;
    }
    assert_eq!(fixture.detach(1, Vec::new()), Some(Completion::Done));

    // Pin the block at page `PIN_INDEX + 1` (occupying `[2501*PAGE, 2502*PAGE)`):
    // `running_reach` must walk leaves in reverse and stop immediately at `2502 * PAGE`.
    fixture.attach(2, PREFILL);
    fixture.number += 1;
    let pin_id = RequestId(fixture.number);
    fixture.pool.take(
        QUEUE,
        pin_id,
        Request::Pin {
            owner: OwnerId(2),
            class: KV,
            at: 0,
            keys: vec![key_u32(PIN_INDEX + 1)],
        },
    );
    fixture.carry_out();
    assert!(matches!(
        fixture.response(pin_id),
        Some(Completion::Pinned { blocks, .. }) if blocks.len() == 1
    ));

    let expected_pinned_end = u64::from(PIN_INDEX + 2) * PAGE;
    assert_eq!(fixture.pool.running_reach(UNITS), expected_pinned_end);

    let bound_bytes = u64::from(SHRINK_BOUND_BLOCKS + 1) * PAGE;

    // Store 32 blocks to HOST and verify single-pass `holdings()` returns exact counts on both tiers.
    let host_keys: Vec<Key> = (1..=HOST_BLOCKS).map(key_u32).collect();
    let store_id = fixture.submit(
        QUEUE,
        Request::Store {
            group: PREFILL,
            keys: host_keys,
            tier: Medium::Host,
            reservation: None,
        },
    );
    assert!(matches!(
        fixture.response(store_id),
        Some(Completion::Copy { keys, .. }) if keys.len() == HOST_BLOCKS as usize
    ));
    let fin_id = fixture.submit(
        QUEUE,
        Request::Finish {
            copy: store_id,
            ok: true,
            after: Vec::new(),
        },
    );
    assert_eq!(
        fixture.response(fin_id),
        Some(Completion::Stored { keys: Vec::new() })
    );

    let (dev_keys, host_keys) = cached_keys(&fixture.pool);
    assert_eq!(dev_keys.len(), TOTAL_BLOCKS as usize);
    assert_eq!(host_keys.len(), HOST_BLOCKS as usize);

    // Evicting the whole HOST region removes all 32 host copies via `non_paged_keys` while
    // preserving all 6,000 device copies intact.
    fixture.pool.evict_region_budgeted(HOST, 0, 1024);
    assert!(!fixture.pool.has_pending_maintenance());
    fixture.checked();
    let (dev_after_host, host_after_host) = cached_keys(&fixture.pool);
    assert_eq!(dev_after_host.len(), TOTAL_BLOCKS as usize);
    assert_eq!(host_after_host.len(), 0);

    // Bounded shrinking `Resize` with `budget = 1024` completes in ONE inline pass (only 500 tail
    // candidates collected from `Extents::held_past`, instead of scanning 6,000 cache entries).
    fixture.number += 1;
    let shrink_id = RequestId(fixture.number);
    fixture.pool.take_budgeted(
        QUEUE,
        shrink_id,
        Request::SetTarget {
            arena: u32::from(UNITS),
            bytes: bound_bytes,
        },
        1024,
    );
    fixture.checked();
    assert!(
        !fixture.pool.has_pending_maintenance(),
        "shrinking 500 tail blocks with budget=1024 must finish in one slice"
    );
    assert_eq!(
        fixture.response(shrink_id),
        Some(Completion::Resized { bytes: bound_bytes })
    );
    assert_eq!(
        cached_keys(&fixture.pool).0.len(),
        SHRINK_BOUND_BLOCKS as usize
    );

    // Trial commit & rollback over the 5,500-block cache finish in a single budget=16 slice
    // because `commit_update_slice` and `sweep_slice` scan only `trial_keys`.
    let regions = vec![vec![UNITS], Vec::new(), vec![5, 6], vec![5]];
    fixture.pool.open(
        2,
        2,
        true,
        classes(),
        vec![(PREFILL, group(0, 1, regions.clone(), PART))],
    );
    let trial2 = (2u32, 0u16);
    fixture.lease(trial2);
    // Resize up by 4 pages so trial sessions have room past `bound_bytes`.
    let grow_arena = fixture.submit(
        trial2,
        Request::SetTarget {
            arena: u32::from(UNITS),
            bytes: bound_bytes + 4 * PAGE,
        },
    );
    assert_eq!(
        fixture.response(grow_arena),
        Some(Completion::Resized {
            bytes: bound_bytes + 4 * PAGE,
        })
    );
    let _ = fixture.submit(
        trial2,
        Request::Attach {
            owner: OwnerId(1),
            group: PREFILL,
        },
    );
    let _ = fixture.submit(
        trial2,
        Request::Grow {
            group: PREFILL,
            stamp: 1,
            items: vec![(OwnerId(1), vec![(KV, 2)])],
        },
    );
    for p in 0..2u32 {
        let _ = fixture.submit(
            trial2,
            Request::Commit {
                owner: OwnerId(1),
                class: KV,
                at: p,
                key: key_u32(100_000 + p),
                tokens: 64,
                after: Vec::new(),
            },
        );
    }
    let _ = fixture.submit(
        trial2,
        Request::Detach {
            owner: OwnerId(1),
            after: Vec::new(),
        },
    );
    fixture.pool.commit_update_budgeted(2, 16);
    assert!(
        !fixture.pool.has_pending_maintenance(),
        "promoting 2 trial keys with budget=16 must finish in one slice"
    );
    fixture.checked();

    // Open trial epoch 3, commit 2 trial blocks, close + roll_back_budgeted(3, 16) -> 1 slice.
    fixture.pool.open(
        3,
        3,
        true,
        classes(),
        vec![(PREFILL, group(0, 1, regions, PART))],
    );
    let trial3 = (3u32, 0u16);
    fixture.lease(trial3);
    let _ = fixture.submit(
        trial3,
        Request::Attach {
            owner: OwnerId(1),
            group: PREFILL,
        },
    );
    let _ = fixture.submit(
        trial3,
        Request::Grow {
            group: PREFILL,
            stamp: 1,
            items: vec![(OwnerId(1), vec![(KV, 2)])],
        },
    );
    for p in 0..2u32 {
        let _ = fixture.submit(
            trial3,
            Request::Commit {
                owner: OwnerId(1),
                class: KV,
                at: p,
                key: key_u32(200_000 + p),
                tokens: 64,
                after: Vec::new(),
            },
        );
    }
    let _ = fixture.submit(
        trial3,
        Request::Detach {
            owner: OwnerId(1),
            after: Vec::new(),
        },
    );
    fixture.pool.close(3);
    fixture.pool.roll_back_budgeted(3, 16);
    assert!(
        !fixture.pool.has_pending_maintenance(),
        "sweeping 2 rolled-back trial keys with budget=16 must finish in one slice"
    );
    fixture.checked();

    // Release the remaining pin and verify running_reach drops to 0.
    assert_eq!(fixture.detach(2, Vec::new()), Some(Completion::Done));
    assert_eq!(fixture.pool.running_reach(UNITS), 0);
}

/// Closing a 50,000-block device region via [`BufferPool::end_budgeted`] processes strictly at
/// most `budget` blocks inline, immediately hides all remaining closed-region blocks from
/// sibling-session `Pin` and `List` in the same device memory, interleaves sibling `Grow`/`Commit`
/// cleanly across bounded `step_maintenance` waves, refuses snapshots while mid-drain, and
/// converges to a verified, snapshottable, format-17 post-drain state.
#[test]
fn bounded_end_50k_blocks_bounds_single_turn_work_hides_closed_blocks_and_preserves_invariants() {
    let key_u32 = |n: u32| -> Key {
        let mut bytes = [0u8; 32];
        bytes[..4].copy_from_slice(&n.to_le_bytes());
        bytes[4] = 0x5B;
        Key(bytes)
    };

    const TOTAL_BLOCKS: u32 = 50_000;
    const BUDGET: usize = 256;

    let mut fixture = Fixture::built(PART, PART, TOTAL_BLOCKS + 64, 8);
    fixture.attach(1, PREFILL);

    // Populate 50,000 cached paged device blocks in session 1's `UNITS` region.
    let mut next_pos = 0u32;
    let mut stamp = 1u64;
    while next_pos < TOTAL_BLOCKS {
        let batch_end = (next_pos + 1_000).min(TOTAL_BLOCKS);
        fixture.number += 1;
        let grow_id = RequestId(fixture.number);
        fixture.pool.take(
            QUEUE,
            grow_id,
            Request::Grow {
                group: PREFILL,
                stamp,
                items: vec![(OwnerId(1), vec![(KV, batch_end)])],
            },
        );
        fixture.carry_out();
        assert!(matches!(
            fixture.response(grow_id),
            Some(Completion::Place { .. })
        ));
        for pos in next_pos..batch_end {
            fixture.number += 1;
            let cid = RequestId(fixture.number);
            fixture.pool.take(
                QUEUE,
                cid,
                Request::Commit {
                    owner: OwnerId(1),
                    class: KV,
                    at: pos,
                    key: key_u32(pos + 1),
                    tokens: 64,
                    after: Vec::new(),
                },
            );
            fixture.carry_out();
            assert_eq!(fixture.response(cid), Some(Completion::Committed));
        }
        next_pos = batch_end;
        stamp += 1;
    }
    assert_eq!(fixture.detach(1, Vec::new()), Some(Completion::Done));

    // Open sibling session 2 on its own device arena in the same device memory (memory bit 0)
    // and identical KV representation, modeling a newly switched epoch coexisting during old-epoch
    // exit.
    fixture.pool.grant(9, 0, 1 << 20);
    fixture.pool.grant(10, 0, 1 << 20);
    let epoch2_kv =
        fixture
            .pool
            .open_region("epoch2_kv", Medium::Device, 9, (PAGE, PAGE), (0, 16, 16));
    let epoch2_slots =
        fixture
            .pool
            .open_region("epoch2_slots", Medium::Device, 10, (8, 8), (1, 4, 5));
    let sibling_client: u32 = 2;
    let sibling_q: QueueId = (sibling_client, 0);
    let sibling_regions = vec![vec![epoch2_kv], Vec::new(), vec![5, 6], vec![5]];
    fixture.pool.open(
        sibling_client,
        2,
        false,
        classes(),
        vec![(PREFILL, group(0, epoch2_slots, sibling_regions, PART))],
    );
    fixture.arena(sibling_q, epoch2_kv, 15);

    // Close session 1 with bounded budget=256: must return immediately after one bounded slice,
    // keeping 50,000 - 256 blocks queued in maintenance.
    fixture.pool.end_budgeted(SERVING, BUDGET);
    while fixture.pool.next_asked().is_some() {}
    assert!(
        fixture.pool.has_pending_maintenance(),
        "50,000-block end_budgeted(256) must yield remainder to bounded maintenance"
    );
    assert!(
        fixture.pool.snapshot().is_err(),
        "snapshot must remain refused while closed-region drain is pending"
    );
    assert_eq!(
        cached_keys(&fixture.pool).0.len(),
        TOTAL_BLOCKS as usize - BUDGET,
        "end_budgeted(256) must evict strictly one bounded wave inline"
    );

    // Immediate foreground invisibility: while 49,744 closed-region blocks still reside in the
    // cache awaiting drain, sibling session 2 on the same device memory must observe zero hits
    // from `Pin` and zero entries from `List`.
    let mut sreq = 1u64;
    let mut s_next = || {
        let id = RequestId(sreq);
        sreq += 1;
        id
    };
    let attach_id = s_next();
    fixture.pool.take(
        sibling_q,
        attach_id,
        Request::Attach {
            owner: OwnerId(1),
            group: PREFILL,
        },
    );
    let attach_res = fixture.pool.next_completion();
    assert!(
        matches!(
            attach_res,
            Some((q, id, Completion::Attached { .. })) if q == sibling_q && id == attach_id
        ),
        "expected sibling Attached completion, got {attach_res:?}"
    );
    let pin_id = s_next();
    fixture.pool.take(
        sibling_q,
        pin_id,
        Request::Pin {
            owner: OwnerId(1),
            class: KV,
            at: 0,
            keys: vec![key_u32(1_000), key_u32(25_000), key_u32(TOTAL_BLOCKS)],
        },
    );
    match fixture.pool.next_completion() {
        Some((q, id, Completion::Pinned { blocks, .. })) if q == sibling_q && id == pin_id => {
            assert!(
                blocks.is_empty(),
                "closed-region blocks must be immediately invisible to sibling Pin: {blocks:?}"
            );
        }
        other => panic!("expected empty Pinned completion, got {other:?}"),
    }
    let list_id = s_next();
    fixture.pool.take(sibling_q, list_id, Request::List);
    match fixture.pool.next_completion() {
        Some((q, id, Completion::Listing { keys })) if q == sibling_q && id == list_id => {
            assert!(
                keys.is_empty(),
                "closed-region blocks must be immediately invisible to sibling List, got {}",
                keys.len()
            );
        }
        other => panic!("expected empty Listing completion, got {other:?}"),
    }

    // Interleave sibling Grow + Commit + Pin on `epoch2_kv` mid-drain.
    let sibling_key = key_u32(900_001);
    let grow_id = s_next();
    fixture.pool.take(
        sibling_q,
        grow_id,
        Request::Grow {
            group: PREFILL,
            stamp: 1,
            items: vec![(OwnerId(1), vec![(KV, 1)])],
        },
    );
    fixture.carry_out();
    let grow_res = fixture.pool.next_completion();
    assert!(
        matches!(
            grow_res,
            Some((q, id, Completion::Place { .. })) if q == sibling_q && id == grow_id
        ),
        "expected sibling Place completion, got {grow_res:?}"
    );
    let commit_id = s_next();
    fixture.pool.take(
        sibling_q,
        commit_id,
        Request::Commit {
            owner: OwnerId(1),
            class: KV,
            at: 0,
            key: sibling_key,
            tokens: 64,
            after: Vec::new(),
        },
    );
    assert_eq!(
        fixture.pool.next_completion(),
        Some((sibling_q, commit_id, Completion::Committed))
    );
    let detach_id = s_next();
    fixture.pool.take(
        sibling_q,
        detach_id,
        Request::Detach {
            owner: OwnerId(1),
            after: Vec::new(),
        },
    );
    assert_eq!(
        fixture.pool.next_completion(),
        Some((sibling_q, detach_id, Completion::Done))
    );

    // Drain remaining 49,744 blocks in bounded waves of 256, verifying exact wave count and
    // checking full invariants mid-drain and at completion.
    let mut waves = 0usize;
    while fixture.pool.step_maintenance(BUDGET) {
        while fixture.pool.next_asked().is_some() {}
        waves += 1;
        if waves == 1 || waves == 100 {
            assert!(fixture.pool.check().is_ok());
        }
        assert!(waves <= 220, "bounded close drain failed to converge");
    }
    while fixture.pool.next_asked().is_some() {}
    // 50,000 - 256 = 49,744 remaining -> 194 full waves returning `true`, plus the final wave
    // returning `false` (195 waves total).
    assert_eq!(waves, 194, "expected exact 256-entry bounded wave cadence");
    assert!(!fixture.pool.has_pending_maintenance());
    assert!(fixture.pool.check().is_ok());

    // Only sibling session 2's committed block remains cached, and snapshot/resume succeeds under
    // format 18 (`Region.target_units` for unnamed region withdrawal).
    assert_eq!(cached_keys(&fixture.pool).0, vec![sibling_key]);
    assert_eq!(
        crate::buffer_pool::FORMATS,
        crate::storage::Versions::new(21, 30)
    );
    let snap = fixture
        .pool
        .snapshot()
        .expect("snapshot must succeed after bounded drain completes");
    let (restored, _) = BufferPool::resume(snap).expect("resume after bounded drain must succeed");
    assert!(restored.check().is_ok());
    assert_eq!(cached_keys(&restored).0, vec![sibling_key]);
}

/// From image format 26 (`BLOCK_NUMBERS`) on, an image names each block by the pool's own number,
/// in ascending order, and states the pool's free block list as the pool holds it, so the pool
/// restored from it numbers the blocks it makes next as this pool does; an image of an older
/// format numbers the blocks by their place in it and states no free block list.
#[test]
fn an_image_of_format_26_states_the_pools_block_numbers_and_free_list() {
    let mut fixture = Fixture::new();
    fixture.attach(1, PREFILL);
    fixture.allocate(1, 0, 3);
    // The owner gives its first two blocks up while no batch reads them: their numbers are free,
    // and the third block's number is past them.
    fixture.release(1, 0, 2, Vec::new());
    fixture.carry_out();
    let store = &fixture.pool.store;
    assert!(
        !store.free_blocks.is_empty(),
        "the pool freed block numbers"
    );
    let live: Vec<usize> = (0..store.blocks.len())
        .filter(|&number| store.blocks[number].is_some())
        .collect();

    let own = fixture
        .pool
        .snapshot_in(crate::buffer_pool::image::BLOCK_NUMBERS)
        .unwrap();
    assert_eq!(own.block_numbers.as_deref(), Some(live.as_slice()));
    assert_eq!(
        own.free_blocks.as_deref(),
        Some(store.free_blocks.as_slice())
    );

    let older = fixture
        .pool
        .snapshot_in(crate::buffer_pool::image::BLOCK_NUMBERS - 1)
        .unwrap();
    assert_eq!(older.block_numbers, None);
    assert_eq!(older.free_blocks, None);
    assert_eq!(older.blocks.len(), live.len());
}

/// A pool restored from its image of format 26 (`BLOCK_NUMBERS`) goes on as the pool the image
/// was made of: it holds its blocks under the same numbers and the same free block list, the
/// blocks it makes next take the numbers the pool's free list gives, and it answers the same
/// requests alike.
#[test]
fn a_pool_restored_from_its_image_makes_its_next_blocks_as_the_pool_did() {
    let mut fixture = Fixture::new();
    fixture.attach(1, PREFILL);
    fixture.allocate(1, 0, 3);
    // The owner gives its first two blocks up while no batch reads them: their numbers are free.
    fixture.release(1, 0, 2, Vec::new());
    fixture.carry_out();
    let (restored, _) = BufferPool::resume(
        fixture
            .pool
            .snapshot_in(crate::buffer_pool::image::BLOCK_NUMBERS)
            .unwrap(),
    )
    .unwrap();
    let mut twin = Fixture {
        pool: restored,
        number: fixture.number,
        pending: Vec::new(),
        free_pages: fixture.free_pages.clone(),
        groups: fixture.groups.clone(),
        follow_outputs: Vec::new(),
    };
    let numbers = |fixture: &Fixture| -> Vec<usize> {
        (0..fixture.pool.store.blocks.len())
            .filter(|&number| fixture.pool.store.blocks[number].is_some())
            .collect()
    };
    assert_eq!(numbers(&twin), numbers(&fixture));
    assert_eq!(twin.pool.store.free_blocks, fixture.pool.store.free_blocks);

    let made = fixture.allocate(1, 3, 1);
    assert_eq!(twin.allocate(1, 3, 1), made);
    assert_eq!(numbers(&twin), numbers(&fixture));
    assert_eq!(twin.pool.store.free_blocks, fixture.pool.store.free_blocks);
}

#[test]
fn set_target_short_shrink_never_silently_shrinks_active_lessee_and_allows_tail_allocation() {
    let mut fixture = Fixture::new();
    // Owner 1 holds pages 1..=3 and commits page 3, keeping it pinned until released.
    fixture.attach(1, PREFILL);
    assert_eq!(fixture.allocate(1, 0, 3), [1, 2, 3]);
    assert_eq!(
        fixture.commit(1, 2, 30, Vec::new()),
        Some(Completion::Committed)
    );

    // Ask to shrink down to 2 pages while page 3 is still pinned by owner 1: returns short
    // `Resized { bytes: 5 * PAGE }` and must NOT arm asynchronous background shrink behind the
    // active lessee's allocator.
    let shrink_id = fixture.submit(
        QUEUE,
        Request::SetTarget {
            arena: u32::from(UNITS),
            bytes: 2 * PAGE,
        },
    );
    assert_eq!(
        fixture.response(shrink_id),
        Some(Completion::Resized { bytes: 5 * PAGE })
    );
    assert_eq!(fixture.pool.running_reach(UNITS), 4 * PAGE);

    // Detaching owner 1 unpins page 3 (`key(30)` becomes unheld cached) and frees pages 1..=2.
    // Because `UNITS` has an active lessee, `return_due` must leave `region_units(UNITS)` and
    // `ledger.arena_bytes` at `5 * PAGE` so the engine allocator remains synchronized with the
    // last `Completion::Resized` it received.
    assert_eq!(fixture.detach(1, Vec::new()), Some(Completion::Done));
    assert_eq!(fixture.pool.running_reach(UNITS), 0);
    assert_eq!(fixture.pool.region_units(UNITS), 5);
    assert_eq!(cached_keys(&fixture.pool).0, vec![key(30)]);

    // Allocate a new block at tail offset `4 * PAGE` (strictly past the earlier rejected
    // `2 * PAGE` shrink target, within `5 * PAGE`): must succeed with zero `Output::Refused`.
    fixture.attach(2, PREFILL);
    fixture.number += 1;
    let grow_id = RequestId(fixture.number);
    fixture.pool.take(
        QUEUE,
        grow_id,
        Request::Grow {
            group: PREFILL,
            stamp: 1,
            items: vec![(OwnerId(2), vec![(KV, 1)])],
        },
    );
    let mut alloc_question = None;
    while let Some(out) = fixture.pool.next_asked() {
        match out {
            Output::Allocate(q) => alloc_question = Some(q),
            Output::Refused { .. } => panic!("unexpected refusal before tail allocation: {out:?}"),
            _ => {}
        }
    }
    let alloc_question = alloc_question.expect("grow must ask allocator");
    assert!(
        fixture
            .free_pages
            .get_mut(&u32::from(UNITS))
            .unwrap()
            .remove(&(4 * PAGE)),
        "tail page 4 must be free in fixture allocator"
    );
    crate::machine::Machine::take(
        &mut fixture.pool,
        alloc_question.answer(vec![Some(4 * PAGE)]),
    );
    while let Some(out) = fixture.pool.next_asked() {
        assert!(
            !matches!(out, Output::Refused { .. }),
            "tail allocation within last Resized bound must not be refused: {out:?}"
        );
    }
    assert!(matches!(
        fixture.response(grow_id),
        Some(Completion::Place { .. })
    ));
    assert_eq!(fixture.pool.running_reach(UNITS), 5 * PAGE);

    // Once owner 2 detaches, an explicit follow-up `SetTarget(2 * PAGE)` evicts unheld cached
    // `key(30)` past `2 * PAGE` and contracts cleanly to `2 * PAGE` with `Completion::Resized`.
    assert_eq!(fixture.detach(2, Vec::new()), Some(Completion::Done));
    assert_eq!(fixture.pool.region_units(UNITS), 5);
    let final_shrink = fixture.submit(
        QUEUE,
        Request::SetTarget {
            arena: u32::from(UNITS),
            bytes: 2 * PAGE,
        },
    );
    assert_eq!(
        fixture.response(final_shrink),
        Some(Completion::Resized { bytes: 2 * PAGE })
    );
    assert_eq!(fixture.pool.region_units(UNITS), 2);
    assert!(cached_keys(&fixture.pool).0.is_empty());
    fixture.checked();
}

#[test]
fn set_target_short_shrink_with_in_flight_upcall_never_refuses_tail_answer_on_detach() {
    let mut fixture = Fixture::new();
    // Owner 1 commits page 1 (`key(10)`) and detaches; owner 2 holds pages 2..=4, commits
    // page 4 (`key(40)`), and releases pages 2..=3 so page 4 is its sole remaining hold.
    fixture.attach(1, PREFILL);
    assert_eq!(fixture.allocate(1, 0, 1), [1]);
    assert_eq!(
        fixture.commit(1, 0, 10, Vec::new()),
        Some(Completion::Committed)
    );
    assert_eq!(fixture.detach(1, Vec::new()), Some(Completion::Done));

    fixture.attach(2, PREFILL);
    assert_eq!(fixture.allocate(2, 0, 3), [2, 3, 4]);
    assert_eq!(
        fixture.commit(2, 2, 40, Vec::new()),
        Some(Completion::Committed)
    );
    assert_eq!(fixture.release(2, 0, 2, Vec::new()), Some(Completion::Done));

    // Request shrink to 2 pages while owner 2 pins page 4: returns short `5 * PAGE`.
    let shrink_id = fixture.submit(
        QUEUE,
        Request::SetTarget {
            arena: u32::from(UNITS),
            bytes: 2 * PAGE,
        },
    );
    assert_eq!(
        fixture.response(shrink_id),
        Some(Completion::Resized { bytes: 5 * PAGE })
    );
    assert_eq!(fixture.pool.running_reach(UNITS), 5 * PAGE);

    // Open an in-flight `Output::Allocate` upcall for owner 3 BEFORE owner 2 detaches.
    fixture.attach(3, PREFILL);
    fixture.number += 1;
    let grow_id = RequestId(fixture.number);
    fixture.pool.take(
        QUEUE,
        grow_id,
        Request::Grow {
            group: PREFILL,
            stamp: 1,
            items: vec![(OwnerId(3), vec![(KV, 1)])],
        },
    );
    let mut open_upcall = None;
    while let Some(out) = fixture.pool.next_asked() {
        match out {
            Output::Allocate(q) => open_upcall = Some(q),
            Output::Refused { .. } => panic!("unexpected refusal opening upcall: {out:?}"),
            _ => {}
        }
    }
    let open_upcall = open_upcall.expect("grow must open allocate upcall");

    // While `open_upcall` is in flight on the wire, owner 2 detaches (dropping page 4's refs from
    // 2 to 1 with empty `dirty_ledgers`). `return_due` must NOT silently shrink the active-lessee
    // arena underneath the open upcall.
    fixture.number += 1;
    let detach_id = RequestId(fixture.number);
    fixture.pool.take(
        QUEUE,
        detach_id,
        Request::Detach {
            owner: OwnerId(2),
            after: Vec::new(),
        },
    );
    assert_eq!(fixture.response(detach_id), Some(Completion::Done));
    assert_eq!(fixture.pool.running_reach(UNITS), 0);
    assert_eq!(fixture.pool.region_units(UNITS), 5);

    // Answer the in-flight upcall with tail offset `3 * PAGE` (`> 2 * PAGE`, `< 5 * PAGE`):
    // must succeed with ZERO `Output::Refused`.
    assert!(
        fixture
            .free_pages
            .get_mut(&u32::from(UNITS))
            .unwrap()
            .remove(&(3 * PAGE)),
        "tail page 3 must be free in fixture allocator"
    );
    crate::machine::Machine::take(&mut fixture.pool, open_upcall.answer(vec![Some(3 * PAGE)]));
    while let Some(out) = fixture.pool.next_asked() {
        assert!(
            !matches!(out, Output::Refused { .. }),
            "in-flight upcall answer at tail offset must not be refused: {out:?}"
        );
    }
    assert!(matches!(
        fixture.response(grow_id),
        Some(Completion::Place { .. })
    ));

    // After owner 3 detaches, an explicit `SetTarget(2 * PAGE)` evicts cached tail `key(40)`,
    // keeps `key(10)` at page 1, and contracts `UNITS` to 2 units.
    assert_eq!(fixture.detach(3, Vec::new()), Some(Completion::Done));
    let final_shrink = fixture.submit(
        QUEUE,
        Request::SetTarget {
            arena: u32::from(UNITS),
            bytes: 2 * PAGE,
        },
    );
    assert_eq!(
        fixture.response(final_shrink),
        Some(Completion::Resized { bytes: 2 * PAGE })
    );
    assert_eq!(fixture.pool.running_reach(UNITS), 0);
    assert_eq!(fixture.pool.region_units(UNITS), 2);
    assert_eq!(cached_keys(&fixture.pool).0, vec![key(10)]);
    fixture.checked();
}

#[test]
fn set_target_segment_tree_skips_pinned_tail_leaves_and_evicts_unheld_below() {
    // Build an arena spanning 10+ `Extents` leaves (`LEAF = 256`, 2,600 pages total):
    // - Pages 1..=8 (inside leaf 0) are committed and unheld cached blocks;
    // - Pages 9..=2,568 (spanning 10 full leaves) are pinned by active owner 2.
    let total_units: u32 = 2_600;
    let mut fixture = Fixture::built(PART, PART, total_units, 2);

    fixture.attach(1, PREFILL);
    let mut unheld_keys = Vec::new();
    let pages1 = fixture.allocate(1, 0, 8);
    assert_eq!(pages1.len(), 8);
    for pos in 0..8u32 {
        let mut raw = [0u8; 32];
        raw[0] = 0xA0;
        raw[1] = pos as u8;
        let k = Key(raw);
        let id = fixture.submit(
            QUEUE,
            Request::Commit {
                owner: OwnerId(1),
                class: KV,
                at: pos,
                key: k,
                tokens: 1,
                after: Vec::new(),
            },
        );
        assert_eq!(fixture.response(id), Some(Completion::Committed));
        unheld_keys.push(k);
    }
    // Detaching owner 1 leaves pages 1..=8 unheld cached in leaf 0.
    assert_eq!(fixture.detach(1, Vec::new()), Some(Completion::Done));
    assert_eq!(fixture.pool.running_reach(UNITS), 0);

    // Owner 2 pins 2,560 tail pages (10 full leaves above leaf 0).
    fixture.attach(2, PREFILL);
    let pages2 = fixture.allocate(2, 0, 2_560);
    assert_eq!(pages2.len(), 2_560);
    let pinned_end = (u64::from(*pages2.last().unwrap()) + 1) * PAGE;
    assert_eq!(fixture.pool.running_reach(UNITS), pinned_end);

    // `SetTarget` to 4 pages: `converge_target_slice` with `skip_pinned_leaves = true` must use
    // `unheld_seg` (`prev_unheld_leaf`) to jump across all 10 pinned tail leaves and evict the 4
    // unheld cached blocks sitting at pages 5..=8 while leaving pages 1..=4 and all 2,560 pinned
    // blocks intact.
    let shrink_id = fixture.submit(
        QUEUE,
        Request::SetTarget {
            arena: u32::from(UNITS),
            bytes: 5 * PAGE,
        },
    );
    assert_eq!(
        fixture.response(shrink_id),
        Some(Completion::Resized {
            bytes: u64::from(total_units + 1) * PAGE
        })
    );
    assert_eq!(fixture.pool.running_reach(UNITS), pinned_end);
    // Keys at pages 5..=8 (indices 4..8) were evicted; keys at pages 1..=4 (indices 0..4) stay.
    let mut kept = cached_keys(&fixture.pool).0;
    kept.sort();
    let mut expected_kept = unheld_keys[0..4].to_vec();
    expected_kept.sort();
    assert_eq!(kept, expected_kept);

    // Detaching owner 2 drops every pinned tail page without silently shrinking the active
    // lessee's arena; an explicit follow-up `SetTarget(5 * PAGE)` then contracts straight to 5.
    assert_eq!(fixture.detach(2, Vec::new()), Some(Completion::Done));
    assert_eq!(fixture.pool.running_reach(UNITS), 0);
    assert_eq!(fixture.pool.region_units(UNITS), total_units + 1);
    let final_shrink = fixture.submit(
        QUEUE,
        Request::SetTarget {
            arena: u32::from(UNITS),
            bytes: 5 * PAGE,
        },
    );
    assert_eq!(
        fixture.response(final_shrink),
        Some(Completion::Resized { bytes: 5 * PAGE })
    );
    assert_eq!(fixture.pool.region_units(UNITS), 5);
    fixture.checked();
}

#[test]
fn set_target_high_tail_detach_above_low_cursor_converges_without_stall() {
    let make_key = |tag: u8, idx: u32| -> Key {
        let mut raw = [0u8; 32];
        raw[0] = tag;
        raw[1..5].copy_from_slice(&idx.to_le_bytes());
        Key(raw)
    };

    // Scenario A (active lessee explicit handshake): a short `SetTarget(100 * PAGE)` while
    // owners 2 and 3 pin pages 51..=750 must NOT spawn background shrink when owners 2 and 3
    // detach; a subsequent bounded `SetTarget(100 * PAGE)` evicts all 650+ newly unheld tail
    // pages across bounded waves and contracts cleanly to 100.
    {
        let total_units: u32 = 1_200;
        let mut fixture = Fixture::built(PART, PART, total_units, 2);

        // Pages 1..=50: unheld cached below the 100-page target (must survive).
        fixture.attach(1, PREFILL);
        assert_eq!(fixture.allocate(1, 0, 50).len(), 50);
        let mut kept_keys = Vec::new();
        for pos in 0..50u32 {
            let k = make_key(0xB1, pos);
            let id = fixture.submit(
                QUEUE,
                Request::Commit {
                    owner: OwnerId(1),
                    class: KV,
                    at: pos,
                    key: k,
                    tokens: 1,
                    after: Vec::new(),
                },
            );
            assert_eq!(fixture.response(id), Some(Completion::Committed));
            kept_keys.push(k);
        }
        assert_eq!(fixture.detach(1, Vec::new()), Some(Completion::Done));

        // Pages 51..=400 (350 > LEAF = 256): pinned by owner 2, all committed.
        // Pages 51..=99 (pos 0..49) end at <= 100 * PAGE so they must survive the shrink to 100.
        fixture.attach(2, PREFILL);
        assert_eq!(fixture.allocate(2, 0, 350).len(), 350);
        for pos in 0..350u32 {
            let k = make_key(0xB2, pos);
            let id = fixture.submit(
                QUEUE,
                Request::Commit {
                    owner: OwnerId(2),
                    class: KV,
                    at: pos,
                    key: k,
                    tokens: 1,
                    after: Vec::new(),
                },
            );
            assert_eq!(fixture.response(id), Some(Completion::Committed));
            if pos < 49 {
                kept_keys.push(k);
            }
        }

        // Pages 401..=750 (350 > LEAF = 256): pinned by owner 3, all committed.
        fixture.attach(3, PREFILL);
        assert_eq!(fixture.allocate(3, 0, 350).len(), 350);
        for pos in 0..350u32 {
            let id = fixture.submit(
                QUEUE,
                Request::Commit {
                    owner: OwnerId(3),
                    class: KV,
                    at: pos,
                    key: make_key(0xB3, pos),
                    tokens: 1,
                    after: Vec::new(),
                },
            );
            assert_eq!(fixture.response(id), Some(Completion::Committed));
        }

        // Short shrink while owners 2 and 3 pin pages 51..=750.
        let shrink_id = fixture.submit(
            QUEUE,
            Request::SetTarget {
                arena: u32::from(UNITS),
                bytes: 100 * PAGE,
            },
        );
        assert_eq!(
            fixture.response(shrink_id),
            Some(Completion::Resized {
                bytes: u64::from(total_units + 1) * PAGE
            })
        );

        // Detaching owners 2 and 3 must NOT silently shrink or enqueue background convergence
        // while `QUEUE` is an active lessee.
        assert_eq!(fixture.detach(2, Vec::new()), Some(Completion::Done));
        assert_eq!(fixture.detach(3, Vec::new()), Some(Completion::Done));
        assert!(!fixture.pool.has_pending_maintenance());
        assert_eq!(fixture.pool.region_units(UNITS), total_units + 1);

        // Explicit bounded follow-up `SetTarget(100 * PAGE)` converges across bounded waves and
        // replies `Completion::Resized { bytes: 100 * PAGE }`.
        fixture.number += 1;
        let retry_id = RequestId(fixture.number);
        fixture.pool.take_budgeted(
            QUEUE,
            retry_id,
            Request::SetTarget {
                arena: u32::from(UNITS),
                bytes: 100 * PAGE,
            },
            64,
        );
        assert!(fixture.pool.has_pending_maintenance());
        let mut steps = 0usize;
        while fixture.pool.step_maintenance(64) {
            steps += 1;
            assert!(steps < 64, "ConvergeTarget maintenance failed to terminate");
        }
        assert!(!fixture.pool.has_pending_maintenance());
        assert_eq!(
            fixture.response(retry_id),
            Some(Completion::Resized { bytes: 100 * PAGE })
        );
        assert_eq!(fixture.pool.running_reach(UNITS), 0);
        assert_eq!(fixture.pool.region_units(UNITS), 100);
        let mut actual_kept = cached_keys(&fixture.pool).0;
        actual_kept.sort();
        kept_keys.sort();
        assert_eq!(actual_kept, kept_keys);
        fixture.checked();
    }

    // Scenario B (`queue == Some(QUEUE)`): a bounded `SetTarget` request is queued at a low
    // `upper_cursor`, then a pinned tail (`400 > LEAF` committed pages) above that cursor detaches.
    // The request must sweep the newly-unheld upper tail and return the fully shrunk `Resized`.
    {
        let total_units: u32 = 1_000;
        let mut fixture = Fixture::built(PART, PART, total_units, 2);

        fixture.attach(1, PREFILL);
        assert_eq!(fixture.allocate(1, 0, 400).len(), 400);
        for pos in 0..400u32 {
            let id = fixture.submit(
                QUEUE,
                Request::Commit {
                    owner: OwnerId(1),
                    class: KV,
                    at: pos,
                    key: make_key(0xC1, pos),
                    tokens: 1,
                    after: Vec::new(),
                },
            );
            assert_eq!(fixture.response(id), Some(Completion::Committed));
        }
        assert_eq!(fixture.detach(1, Vec::new()), Some(Completion::Done));

        fixture.attach(2, PREFILL);
        assert_eq!(fixture.allocate(2, 0, 400).len(), 400);
        for pos in 0..400u32 {
            let id = fixture.submit(
                QUEUE,
                Request::Commit {
                    owner: OwnerId(2),
                    class: KV,
                    at: pos,
                    key: make_key(0xC2, pos),
                    tokens: 1,
                    after: Vec::new(),
                },
            );
            assert_eq!(fixture.response(id), Some(Completion::Committed));
        }

        // Submit `SetTarget(100 * PAGE)` with budget 50: skips pinned 401..=800, evicts 50 pages
        // (400..=351), and queues `ConvergeTarget { queue: Some(QUEUE), upper_cursor: ~351*PAGE }`.
        fixture.number += 1;
        let shrink_id = RequestId(fixture.number);
        fixture.pool.take_budgeted(
            QUEUE,
            shrink_id,
            Request::SetTarget {
                arena: u32::from(UNITS),
                bytes: 100 * PAGE,
            },
            50,
        );
        assert!(fixture.pool.has_pending_maintenance());
        assert_eq!(fixture.response(shrink_id), None);

        // Detach owner 2 while `shrink_id` is queued at low cursor (~351 * PAGE).
        assert_eq!(fixture.detach(2, Vec::new()), Some(Completion::Done));

        let mut steps = 0usize;
        while fixture.pool.step_maintenance(64) {
            steps += 1;
            assert!(steps < 64, "SetTarget maintenance failed to terminate");
        }
        assert!(!fixture.pool.has_pending_maintenance());
        assert_eq!(
            fixture.response(shrink_id),
            Some(Completion::Resized { bytes: 100 * PAGE })
        );
        assert_eq!(fixture.pool.running_reach(UNITS), 0);
        assert_eq!(fixture.pool.region_units(UNITS), 100);
        fixture.checked();
    }
}

#[test]
fn set_target_loose_then_tight_concurrent_shrink_never_regrows() {
    let make_key = |tag: u8, idx: u32| -> Key {
        let mut raw = [0u8; 32];
        raw[0] = tag;
        raw[1..5].copy_from_slice(&idx.to_le_bytes());
        Key(raw)
    };

    // A bounded `SetTarget(400 * PAGE)` (`queue: Some(QUEUE)`) is still pending when a stricter
    // synchronous `SetTarget(100 * PAGE)` completes and contracts the arena to 100. Finishing the
    // older `400` item later must complete without regrowing the arena back to 400.
    {
        let total_units: u32 = 600;
        let mut fixture = Fixture::built(PART, PART, total_units, 2);

        fixture.attach(1, PREFILL);
        assert_eq!(fixture.allocate(1, 0, 550).len(), 550);
        for pos in 0..550u32 {
            let id = fixture.submit(
                QUEUE,
                Request::Commit {
                    owner: OwnerId(1),
                    class: KV,
                    at: pos,
                    key: make_key(0xE1, pos),
                    tokens: 1,
                    after: Vec::new(),
                },
            );
            assert_eq!(fixture.response(id), Some(Completion::Committed));
        }
        assert_eq!(fixture.detach(1, Vec::new()), Some(Completion::Done));

        fixture.number += 1;
        let loose_id = RequestId(fixture.number);
        fixture.pool.take_budgeted(
            QUEUE,
            loose_id,
            Request::SetTarget {
                arena: u32::from(UNITS),
                bytes: 400 * PAGE,
            },
            32,
        );
        assert!(fixture.pool.has_pending_maintenance());
        assert_eq!(fixture.response(loose_id), None);

        let tight_id = fixture.submit(
            QUEUE,
            Request::SetTarget {
                arena: u32::from(UNITS),
                bytes: 100 * PAGE,
            },
        );
        assert_eq!(
            fixture.response(tight_id),
            Some(Completion::Resized { bytes: 100 * PAGE })
        );
        assert_eq!(fixture.pool.region_units(UNITS), 100);

        let mut steps = 0usize;
        while fixture.pool.step_maintenance(64) {
            steps += 1;
            assert!(steps < 64, "stale loose SetTarget failed to terminate");
        }
        assert!(!fixture.pool.has_pending_maintenance());
        assert_eq!(
            fixture.response(loose_id),
            Some(Completion::Resized { bytes: 100 * PAGE })
        );
        assert_eq!(fixture.pool.region_units(UNITS), 100);
        fixture.checked();
    }
}

#[test]
fn machine_take_budgeted_inputs_and_step_maintenance_preserve_equivalence() {
    use crate::buffer_pool::{Input, Output};
    use crate::machine::Machine;

    let make_key = |idx: u32| -> Key {
        let mut raw = [0u8; 32];
        raw[0] = 0x7D;
        raw[1..5].copy_from_slice(&idx.to_le_bytes());
        Key(raw)
    };

    let build_populated = || -> (Fixture, Vec<Key>) {
        let mut fixture = Fixture::built(PART, PART, 8, 2);
        fixture.attach(1, PREFILL);
        assert_eq!(fixture.allocate(1, 0, 4).len(), 4);
        let keys: Vec<Key> = (0..4u32).map(make_key).collect();
        for (pos, &key) in keys.iter().enumerate() {
            let id = fixture.submit(
                QUEUE,
                Request::Commit {
                    owner: OwnerId(1),
                    class: KV,
                    at: pos as u32,
                    key,
                    tokens: 1,
                    after: Vec::new(),
                },
            );
            assert_eq!(fixture.response(id), Some(Completion::Committed));
        }
        assert_eq!(fixture.detach(1, Vec::new()), Some(Completion::Done));
        (fixture, keys)
    };

    // Segmented path through `Machine::take`: budgeted Request::Evict (`budget: 0`), bounded
    // `Input::StepMaintenance { budget: 1 }` slices, and budgeted `Input::Close { budget: 0 }`.
    let (mut segmented, keys) = build_populated();
    let evict_id = RequestId(segmented.number + 1);
    Machine::take(
        &mut segmented.pool,
        Input::Request {
            queue: QUEUE,
            id: evict_id,
            request: Request::Evict {
                keys: keys[..3].to_vec(),
            },
            budget: 0,
        },
    );
    assert!(segmented.pool.has_pending_maintenance());
    assert_eq!(segmented.pool.next(), None);

    let mut evict_slices = 0usize;
    let mut segmented_evict_completion = None;
    while segmented.pool.has_pending_maintenance() {
        evict_slices += 1;
        Machine::take(&mut segmented.pool, Input::StepMaintenance { budget: 1 });
        while let Some(output) = segmented.pool.next() {
            match output {
                Output::Completion { id, completion, .. } if id == evict_id => {
                    segmented_evict_completion = Some(completion);
                }
                Output::Changed(_) => {
                    panic!("Input::StepMaintenance must not emit Output::Changed")
                }
                _ => {}
            }
        }
    }
    assert_eq!(evict_slices, 3);

    // Synchronous path through `Machine::take` with `budget: usize::MAX`.
    let (mut sync, _) = build_populated();
    Machine::take(
        &mut sync.pool,
        Input::Request {
            queue: QUEUE,
            id: evict_id,
            request: Request::Evict {
                keys: keys[..3].to_vec(),
            },
            budget: usize::MAX,
        },
    );
    assert!(!sync.pool.has_pending_maintenance());
    let mut sync_evict_completion = None;
    while let Some(output) = sync.pool.next() {
        if let Output::Completion { id, completion, .. } = output
            && id == evict_id
        {
            sync_evict_completion = Some(completion);
        }
    }
    assert_eq!(segmented_evict_completion, sync_evict_completion);
    assert_eq!(
        format!("{:?}", segmented.pool.snapshot().unwrap()),
        format!("{:?}", sync.pool.snapshot().unwrap())
    );

    // Budgeted `Input::Close { budget: 0 }` followed by `StepMaintenance` matches synchronous
    // `Input::Close { budget: usize::MAX }`.
    Machine::take(
        &mut segmented.pool,
        Input::Close {
            client: QUEUE.0,
            budget: 0,
        },
    );
    assert!(segmented.pool.has_pending_maintenance());
    while segmented.pool.has_pending_maintenance() {
        Machine::take(&mut segmented.pool, Input::StepMaintenance { budget: 1 });
        while let Some(output) = segmented.pool.next() {
            assert!(
                !matches!(output, Output::Changed(_)),
                "Input::StepMaintenance must not emit Output::Changed"
            );
        }
    }
    Machine::take(
        &mut sync.pool,
        Input::Close {
            client: QUEUE.0,
            budget: usize::MAX,
        },
    );
    while sync.pool.next().is_some() {}
    assert_eq!(
        format!("{:?}", segmented.pool.snapshot().unwrap()),
        format!("{:?}", sync.pool.snapshot().unwrap())
    );
    segmented.checked();
    sync.checked();
}

/// A restore refuses block numbers or a free list no pool has: numbers without a free list or
/// the reverse, two blocks numbered alike or a block numbered past the block table, and a free
/// list that names a slot holding a block or names a slot twice. An image of a format before
/// block numbers, given the numbers `0..n` and an empty free list, restores the pool it restores
/// without them.
#[test]
fn a_restore_refuses_block_numbers_or_a_free_list_no_pool_has() {
    let mut fixture = Fixture::new();
    fixture.attach(1, PREFILL);
    assert_eq!(fixture.allocate(1, 0, 2), [1, 2]);
    // An image that numbers the blocks by their place in it, so the numbers `0..n` are its own.
    let image = fixture
        .pool
        .snapshot_in(crate::buffer_pool::FORMATS.oldest())
        .expect("a pool without queued outputs makes an image");
    assert_eq!(
        (image.block_numbers.as_ref(), image.free_blocks.as_ref()),
        (None, None)
    );
    let count = image.blocks.len();
    assert!(count >= 2, "the pool holds a slot block and two KV blocks");
    let dense: Vec<usize> = (0..count).collect();

    let stated = |numbers: Option<Vec<usize>>, free: Option<Vec<usize>>| {
        let mut stated = image.clone();
        stated.block_numbers = numbers;
        stated.free_blocks = free;
        BufferPool::from_snapshot(stated)
    };
    let refused = |numbers: Option<Vec<usize>>, free: Option<Vec<usize>>, cause: &str| {
        let error = stated(numbers, free).err();
        assert!(
            error.as_ref().is_some_and(|error| error.contains(cause)),
            "the restore of an image that {cause} gave {error:?}"
        );
    };

    let restored =
        stated(Some(dense.clone()), Some(Vec::new())).expect("a pool's numbering restores");
    let (plain, _) = BufferPool::resume(image.clone()).expect("the image restores");
    assert!(restored.check().is_ok());
    assert_eq!(
        format!("{:?}", restored.snapshot().unwrap()),
        format!("{:?}", plain.snapshot().unwrap())
    );

    // Expressing a newest-format snapshot in a format before `BLOCK_NUMBERS` compacts its block
    // numbers to `0..blocks.len()`, omits `block_numbers`/`free_blocks`, and restores cleanly.
    let mut expressed = fixture.pool.snapshot().expect("newest snapshot succeeds");
    assert!(expressed.block_numbers.is_some() && expressed.free_blocks.is_some());
    expressed
        .express(crate::buffer_pool::image::BLOCK_NUMBERS - 1)
        .expect("format before BLOCK_NUMBERS succeeds");
    assert_eq!(
        (
            expressed.block_numbers.as_ref(),
            expressed.free_blocks.as_ref()
        ),
        (None, None)
    );
    let (from_expressed, _) =
        BufferPool::resume(expressed).expect("compacted older-format snapshot restores");
    assert!(from_expressed.check().is_ok());
    assert_eq!(
        format!("{:?}", from_expressed.snapshot().unwrap()),
        format!("{:?}", plain.snapshot().unwrap())
    );

    refused(
        Some(dense.clone()),
        None,
        "states block numbers without a free list",
    );
    refused(
        None,
        Some(Vec::new()),
        "states a free list without block numbers",
    );
    let mut alike = dense.clone();
    alike[1] = alike[0];
    refused(
        Some(alike),
        Some(Vec::new()),
        "numbers two blocks alike or a block past its block table",
    );
    let mut past = dense.clone();
    past[count - 1] = count;
    refused(
        Some(past),
        Some(Vec::new()),
        "numbers two blocks alike or a block past its block table",
    );
    refused(
        Some(dense.clone()),
        Some(vec![0]),
        "names a slot twice or one that holds a block",
    );
    refused(
        Some(dense),
        Some(vec![count, count]),
        "names a slot twice or one that holds a block",
    );
}

/// `BufferPool::cached_page` must report published cached blocks even while running readers hold
/// them (`refs > 1`) so switch-reclaim tail demand, holder identification, and yielding offload
/// see every cached block past a bound, while still omitting uncached private pages.
#[test]
fn cached_page_includes_held_published_blocks_and_omits_private_pages() {
    let mut fixture = Fixture::new();
    fixture.attach(1, PREFILL);
    let Some(Completion::Place { blocks, .. }) = fixture.grow(1, 2) else {
        panic!("grow failed");
    };
    let p0 = &blocks.iter().find(|b| b.1 == 0).unwrap().2[0];
    let p1 = &blocks.iter().find(|b| b.1 == 1).unwrap().2[0];

    // Before commit, both pages are private (uncached) and omitted by `cached_page`.
    assert_eq!(
        fixture
            .pool
            .cached_page(QUEUE.0, PREFILL, p0.arena, p0.offset),
        None
    );

    // Commit position 0 while owner 1 continues holding it (`refs == 2`: cache + owner 1).
    assert_eq!(
        fixture.commit(1, 0, 0xAB, Vec::new()),
        Some(Completion::Committed)
    );

    assert_eq!(
        fixture
            .pool
            .cached_page(QUEUE.0, PREFILL, p0.arena, p0.offset),
        Some((key(0xAB), KV, false)),
        "held published cached block must be visible to cached_page"
    );
    assert_eq!(
        fixture
            .pool
            .cached_page(QUEUE.0, PREFILL, p1.arena, p1.offset),
        None,
        "uncommitted private page must still be omitted by cached_page"
    );
}

/// Regression for `#1259 (B)`: a client-submitted shrinking `Request::SetTarget` (`Lane::Hot`,
/// behind which `PoolGate` defers subsequent hot-lane requests on that queue) must preempt any
/// active cold/background `Maintenance::List` scan rather than sitting behind tens of thousands
/// of listing entries, and once `Resized` finishes the preempted `List` must resume losslessly
/// from its saved cursor.
#[test]
fn urgent_set_target_preempts_active_cold_list_and_resumes_list_cursor_losslessly() {
    use crate::buffer_pool::{Input, Output};
    use crate::machine::Machine;

    let mut fixture = Fixture::built(PART, PART, 8, 2);
    fixture.attach(1, PREFILL);
    assert_eq!(fixture.allocate(1, 0, 6).len(), 6);
    for pos in 0..6u32 {
        let mut raw = [0u8; 32];
        raw[0] = 0x5A;
        raw[1..5].copy_from_slice(&pos.to_le_bytes());
        let id = fixture.submit(
            QUEUE,
            Request::Commit {
                owner: OwnerId(1),
                class: KV,
                at: pos,
                key: Key(raw),
                tokens: 1,
                after: Vec::new(),
            },
        );
        assert_eq!(fixture.response(id), Some(Completion::Committed));
    }
    assert_eq!(fixture.detach(1, Vec::new()), Some(Completion::Done));

    // Start a cold-lane `Request::List` (`budget = 0`) and step 1 entry so it is actively
    // mid-scan (`active_maintenance_kind() == 3`, `!has_urgent_maintenance()`).
    let list_id = RequestId(fixture.number + 1);
    fixture.number += 1;
    Machine::take(
        &mut fixture.pool,
        Input::Request {
            queue: QUEUE,
            id: list_id,
            request: Request::List,
            budget: 0,
        },
    );
    assert!(!fixture.pool.has_urgent_maintenance());
    assert_eq!(fixture.pool.active_maintenance_kind(), 3);
    Machine::take(&mut fixture.pool, Input::StepMaintenance { budget: 1 });
    while fixture.pool.next().is_some() {}
    assert!(!fixture.pool.has_urgent_maintenance());
    assert_eq!(fixture.pool.active_maintenance_kind(), 3);

    // Submit a multi-block shrinking `Request::SetTarget` (`budget = 1`): it must immediately
    // preempt the active `Maintenance::List` (`has_urgent_maintenance() == true`, kind == 1).
    let shrink_id = RequestId(fixture.number + 1);
    fixture.number += 1;
    Machine::take(
        &mut fixture.pool,
        Input::Request {
            queue: QUEUE,
            id: shrink_id,
            request: Request::SetTarget {
                arena: UNITS as u32,
                bytes: 2 * PAGE,
            },
            budget: 1,
        },
    );
    assert!(
        fixture.pool.has_urgent_maintenance(),
        "multi-block shrinking SetTarget must mark urgent maintenance active"
    );
    assert_eq!(
        fixture.pool.active_maintenance_kind(),
        1,
        "urgent SetTarget must preempt active Maintenance::List"
    );

    let mut completion_order: Vec<RequestId> = Vec::new();
    let mut resized_bytes = None;
    let mut listed_count = None;
    while fixture.pool.has_pending_maintenance() {
        Machine::take(&mut fixture.pool, Input::StepMaintenance { budget: 1 });
        while let Some(output) = fixture.pool.next() {
            if let Output::Completion { id, completion, .. } = output {
                match completion {
                    Completion::Resized { bytes } if id == shrink_id => {
                        completion_order.push(id);
                        resized_bytes = Some(bytes);
                        assert!(
                            !fixture.pool.has_urgent_maintenance(),
                            "urgent flag must clear as soon as SetTarget finishes"
                        );
                        assert_eq!(
                            fixture.pool.active_maintenance_kind(),
                            3,
                            "preempted Maintenance::List must resume immediately after SetTarget"
                        );
                    }
                    Completion::Listing { keys } if id == list_id => {
                        completion_order.push(id);
                        listed_count = Some(keys.len());
                    }
                    _ => {}
                }
            }
        }
    }

    assert_eq!(
        completion_order,
        vec![shrink_id, list_id],
        "urgent SetTarget must complete strictly before preempted cold-lane List"
    );
    assert_eq!(resized_bytes, Some(2 * PAGE));
    assert!(
        listed_count.is_some_and(|n| n >= 1),
        "preempted List must complete with surviving keys: {listed_count:?}"
    );
    assert_eq!(fixture.pool.active_maintenance_kind(), 0);
    fixture.checked();
}

/// Regression for urgent-vs-urgent FIFO starvation in `BufferPool::step_maintenance`: when a
/// large multi-block urgent shrinking `Request::SetTarget` on one arena (`UNITS`) runs alongside
/// a small urgent `Request::SetTarget` on another arena (`APART`), `step_maintenance` must
/// round-robin between peer urgent items after each slice so the small shrink completes promptly
/// rather than waiting for the large shrink to finish 100%, while keeping all urgent items
/// strictly ahead of any preempted cold-lane `Maintenance::List`.
#[test]
fn urgent_set_target_round_robins_across_peer_urgent_shrinks_ahead_of_cold_list() {
    use crate::buffer_pool::{Input, Output};
    use crate::machine::Machine;

    let mut fixture = Fixture::apart(10);

    // Populate `UNITS` (PREFILL / QUEUE) with 8 cached blocks (offsets 0..8 * PAGE).
    fixture.attach(1, PREFILL);
    assert_eq!(fixture.allocate(1, 0, 8).len(), 8);
    for pos in 0..8u32 {
        let mut raw = [0u8; 32];
        raw[0] = 0x71;
        raw[1..5].copy_from_slice(&pos.to_le_bytes());
        let id = fixture.submit(
            QUEUE,
            Request::Commit {
                owner: OwnerId(1),
                class: KV,
                at: pos,
                key: Key(raw),
                tokens: 1,
                after: Vec::new(),
            },
        );
        assert_eq!(fixture.response(id), Some(Completion::Committed));
    }
    assert_eq!(fixture.detach(1, Vec::new()), Some(Completion::Done));

    // Populate `APART` (DECODE / APART_QUEUE) with 3 cached blocks (offsets 0..3 * PAGE).
    let on_apart = |fixture: &mut Fixture, request: Request| {
        let id = fixture.submit(APART_QUEUE, request);
        fixture.response(id)
    };
    assert!(matches!(
        on_apart(
            &mut fixture,
            Request::Attach {
                owner: OwnerId(2),
                group: DECODE,
            }
        ),
        Some(Completion::Attached { .. })
    ));
    let stamp = fixture.pool.group_completed(SERVING, DECODE).unwrap() + 1;
    assert!(matches!(
        on_apart(
            &mut fixture,
            Request::Grow {
                group: DECODE,
                stamp,
                items: vec![(OwnerId(2), vec![(KV, 3)])],
            }
        ),
        Some(Completion::Place { .. })
    ));
    for pos in 0..3u32 {
        let mut raw = [0u8; 32];
        raw[0] = 0x72;
        raw[1..5].copy_from_slice(&pos.to_le_bytes());
        assert_eq!(
            on_apart(
                &mut fixture,
                Request::Commit {
                    owner: OwnerId(2),
                    class: KV,
                    at: pos,
                    key: Key(raw),
                    tokens: 1,
                    after: Vec::new(),
                }
            ),
            Some(Completion::Committed)
        );
    }
    assert_eq!(
        on_apart(
            &mut fixture,
            Request::Detach {
                owner: OwnerId(2),
                after: Vec::new(),
            }
        ),
        Some(Completion::Done)
    );

    // Start a cold-lane `Request::List` and step 1 entry so it is mid-scan.
    let list_id = RequestId(fixture.number + 1);
    fixture.number += 1;
    Machine::take(
        &mut fixture.pool,
        Input::Request {
            queue: QUEUE,
            id: list_id,
            request: Request::List,
            budget: 0,
        },
    );
    Machine::take(&mut fixture.pool, Input::StepMaintenance { budget: 1 });
    while fixture.pool.next().is_some() {}
    assert_eq!(fixture.pool.active_maintenance_kind(), 3);

    // Enqueue a large urgent shrink on `UNITS` (6 blocks past target 2 * PAGE) FIRST,
    // followed by a small urgent shrink on `APART` (1 block past target 2 * PAGE).
    let large_shrink_id = RequestId(fixture.number + 1);
    fixture.number += 1;
    Machine::take(
        &mut fixture.pool,
        Input::Request {
            queue: QUEUE,
            id: large_shrink_id,
            request: Request::SetTarget {
                arena: u32::from(UNITS),
                bytes: 2 * PAGE,
            },
            budget: 1,
        },
    );
    let small_shrink_id = RequestId(fixture.number + 1);
    fixture.number += 1;
    Machine::take(
        &mut fixture.pool,
        Input::Request {
            queue: APART_QUEUE,
            id: small_shrink_id,
            request: Request::SetTarget {
                arena: u32::from(APART),
                bytes: 2 * PAGE,
            },
            budget: 0,
        },
    );
    assert!(fixture.pool.has_urgent_maintenance());

    let mut completion_order: Vec<(usize, RequestId)> = Vec::new();
    let mut large_resized = None;
    let mut small_resized = None;
    let mut listed_count = None;
    let mut step = 0usize;
    while fixture.pool.has_pending_maintenance() {
        step += 1;
        Machine::take(&mut fixture.pool, Input::StepMaintenance { budget: 1 });
        while let Some(output) = fixture.pool.next() {
            if let Output::Completion { id, completion, .. } = output {
                match completion {
                    Completion::Resized { bytes } if id == large_shrink_id => {
                        completion_order.push((step, id));
                        large_resized = Some(bytes);
                    }
                    Completion::Resized { bytes } if id == small_shrink_id => {
                        completion_order.push((step, id));
                        small_resized = Some(bytes);
                    }
                    Completion::Listing { keys } if id == list_id => {
                        completion_order.push((step, id));
                        listed_count = Some(keys.len());
                    }
                    _ => {}
                }
            }
        }
    }

    let order_ids: Vec<RequestId> = completion_order.iter().map(|&(_, id)| id).collect();
    assert_eq!(
        order_ids,
        vec![small_shrink_id, large_shrink_id, list_id],
        "small peer urgent SetTarget must complete via round-robin strictly before large urgent SetTarget and cold List: {completion_order:?}"
    );
    assert!(
        completion_order[0].0 <= 4 && completion_order[1].0 >= 8,
        "small peer urgent SetTarget (2 tail blocks across 2 round-robin queues) must finish within 4 budget-1 slices while large SetTarget is still mid-shrink: {completion_order:?}"
    );
    assert_eq!(small_resized, Some(2 * PAGE));
    assert_eq!(large_resized, Some(2 * PAGE));
    assert!(
        listed_count.is_some_and(|n| n >= 1),
        "preempted cold List must still finish with surviving cached keys: {listed_count:?}"
    );
    assert_eq!(fixture.pool.active_maintenance_kind(), 0);
    fixture.checked();
}

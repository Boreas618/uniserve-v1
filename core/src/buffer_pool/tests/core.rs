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
    assert_eq!(full, Some(Completion::Full { region: 1 }));

    assert_eq!(fixture.detach(1, Vec::new()), Some(Completion::Done));
    assert_eq!(fixture.attach(4, PREFILL), 1);
    assert_eq!(fixture.attach(5, DECODE), 1);
}

/// A `Listing` states first the keys an installed eviction order names, as
/// that order names them (least recently used first), and the others after
/// them by key: a scheduler that starts beside a warm cache, as an epoch's
/// target of the same layout does, takes its eviction order from it.
#[test]
fn a_listing_states_the_installed_eviction_order_first() {
    let mut fixture = Fixture::new();
    for name in [1, 2, 3] {
        fixture.cached(u64::from(name), name);
    }
    let order = Request::Victims {
        region: UNITS,
        keys: vec![key(3), key(1)],
    };
    assert_eq!(fixture.ask(order), Some(Completion::Done));

    let listed: Vec<Key> = fixture
        .listing()
        .into_iter()
        .map(|listed| listed.0)
        .collect();
    assert_eq!(listed, [key(3), key(1), key(2)]);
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

    // A position is occupied from the request that fills it.
    fixture.allocate(5, 0, 2);
    let again = Request::Allocate {
        owner: OwnerId(5),
        class: KV,
        at: 1,
        count: 1,
        units: 0,
    };
    assert_eq!(fixture.ask(again), refused(Cause::Position));
    assert_eq!(
        fixture.release(5, 1, 2, Vec::new()),
        refused(Cause::Position)
    );
    assert_eq!(
        fixture.commit(5, 3, 1, Vec::new()),
        refused(Cause::Position)
    );

    // A class, a size, a group of a stamp and a copy that do not fit.
    let class = Request::Allocate {
        owner: OwnerId(5),
        class: 9,
        at: 5,
        count: 1,
        units: 0,
    };
    assert_eq!(fixture.ask(class), refused(Cause::Class));
    let sized = Request::Allocate {
        owner: OwnerId(5),
        class: KV,
        at: 5,
        count: 1,
        units: 3,
    };
    assert_eq!(fixture.ask(sized), refused(Cause::Size));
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

#[test]
fn an_allocation_is_all_or_none() {
    let mut fixture = Fixture::new();
    fixture.attach(1, PREFILL);
    assert_eq!(fixture.allocate(1, 0, 3), [1, 2, 3]);

    let request = Request::Allocate {
        owner: OwnerId(1),
        class: KV,
        at: 3,
        count: 2,
        units: 0,
    };
    assert_eq!(
        fixture.ask(request),
        Some(Completion::Full { region: UNITS })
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
    assert_eq!(fixture.pool.capacity(QUEUE, UNITS), (2, 2, 0));

    fixture.pool.advance(SERVING, PREFILL, 3);
    fixture.checked();
    assert_eq!(fixture.free(UNITS), 2);
    fixture.pool.advance(SERVING, DECODE, 1);
    assert_eq!(fixture.free(UNITS), 2);
    fixture.pool.advance(SERVING, DECODE, 2);
    fixture.checked();
    assert_eq!(fixture.free(UNITS), 4);
    assert_eq!(fixture.pool.capacity(QUEUE, UNITS), (4, 0, 0));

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

    fixture.pool.advance(SERVING, PREFILL, 5);
    fixture.checked();
    assert_eq!(fixture.response(id), Some(Completion::Committed));
    assert_eq!(
        fixture.pin(2, 0, &[7]),
        Some(Completion::Pinned {
            blocks: vec![vec![(UNITS, unit, 1)]],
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
            blocks: vec![vec![(UNITS, first, 1)]],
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
    fixture.pool.advance(SERVING, PREFILL, 2);
    fixture.checked();
    assert_eq!(fixture.response(id), Some(Completion::Committed));
    assert_eq!(fixture.pool.capacity(QUEUE, UNITS), (3, 0, 1));

    fixture.attach(2, PREFILL);
    assert_eq!(
        fixture.pin(2, 0, &[7]),
        Some(Completion::Pinned {
            blocks: vec![vec![(UNITS, unit, 1)]],
            host: 0
        })
    );
}

#[test]
fn an_allocation_evicts_unpinned_blocks_in_the_installed_order() {
    let mut fixture = Fixture::new();
    let units: Vec<u32> = (1..=4)
        .map(|name| fixture.cached(u64::from(name), name))
        .collect();
    fixture.attach(5, PREFILL);
    assert_eq!(
        fixture.pin(5, 0, &[2]),
        Some(Completion::Pinned {
            blocks: vec![vec![(UNITS, units[1], 1)]],
            host: 0
        })
    );

    // Without an order nothing is evicted.
    let request = Request::Allocate {
        owner: OwnerId(5),
        class: KV,
        at: 1,
        count: 2,
        units: 0,
    };
    assert_eq!(
        fixture.ask(request.clone()),
        Some(Completion::Full { region: UNITS })
    );

    // R7: the pinned block is skipped; the order decides among the others.
    let order = vec![key(2), key(4), key(9), key(1), key(3)];
    assert_eq!(
        fixture.ask(Request::Victims {
            region: UNITS,
            keys: order
        }),
        Some(Completion::Done)
    );
    assert_eq!(fixture.pool.capacity(QUEUE, UNITS), (3, 0, 3));
    let Some(Completion::Allocated { runs, evicted }) = fixture.ask(request) else {
        panic!("not allocated")
    };
    assert_eq!(evicted, [key(4), key(1)]);
    assert_eq!(runs, [(UNITS, units[0], 1), (UNITS, units[3], 1)]);
    assert_eq!(
        fixture
            .listing()
            .iter()
            .map(|listed| listed.0)
            .collect::<Vec<_>>(),
        [key(2), key(3)]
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
    fixture.pool.advance(SERVING, PREFILL, 4);
    assert_eq!(
        fixture.ask(Request::Evict { keys }),
        Some(Completion::Evicted { keys: vec![key(2)] })
    );
    assert_eq!(fixture.free(UNITS), 4);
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
        evicted,
        encodings,
        ..
    }) = fixture.response(id)
    else {
        panic!("no copy")
    };
    assert_eq!(
        (group, keys, from, evicted, encodings),
        (
            PREFILL,
            vec![key(7)],
            vec![(UNITS, cached, 1)],
            Vec::new(),
            None
        )
    );
    // R5: the destination is another block than the cached one.
    assert_ne!(to, [(UNITS, cached, 1)]);

    // The position is occupied while the copy writes for it, and the source is held.
    let request = Request::Allocate {
        owner: OwnerId(2),
        class: KV,
        at: 0,
        count: 1,
        units: 0,
    };
    assert_eq!(
        fixture.ask(request),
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
    fixture.pool.advance(SERVING, PREFILL, 1);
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
        },
    );
    let Some(Completion::Copy { keys, from, to, .. }) = fixture.response(store) else {
        panic!("no copy")
    };
    assert_eq!(
        (keys, from, to),
        (vec![key(7)], vec![(UNITS, unit, 1)], vec![(HOST, 0, 1)])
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
    assert_eq!((keys, from), (vec![key(7)], vec![(HOST, 0, 1)]));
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
        1,
        4,
        5,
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
    assert_eq!(from, vec![(UNITS, unit, 1)]);
}

/// A `Listing` states a group as holding a key's device copy only when the group may pin it: in
/// the group's own region, valid in the memory the group reads it in. Two epochs of different
/// layouts on one device each keep blocks in a region of their own, valid in the same memory;
/// neither session's listing states the other's block as a device copy of its groups, which
/// could neither pin it nor evict it by their orders.
#[test]
fn a_listing_states_no_group_holding_a_block_of_another_layout_s_region() {
    let mut fixture = Fixture::new();
    fixture.cached(1, 7);
    // The other layout's KV units, over a memory space of its own on the same device.
    fixture.pool.grant(8, 0, 1 << 20);
    let other = fixture.pool.open_region(
        "units of another layout",
        Medium::Device,
        8,
        (64, 64),
        1,
        4,
        5,
    );
    let regions = vec![vec![other], Vec::new(), vec![5, 6], vec![5]];
    fixture.pool.open(
        2,
        2,
        false,
        classes(),
        vec![(GroupId(0), group(0, 2, regions, Memories::one(0)))],
    );

    // The other epoch commits a block of its own in its region, on the prefill group's memory.
    let queue = (2, 0);
    let owner = OwnerId(1);
    let asks = [
        Request::Attach {
            owner,
            group: GroupId(0),
        },
        Request::Allocate {
            owner,
            class: KV,
            at: 0,
            count: 1,
            units: 0,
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

    // Each session lists its own block as held by its group and the other's as no device copy:
    // with no host copy, not at all.
    let held = |listing: Vec<(Key, u8, u16, u8, Groups, Groups)>| -> Vec<(Key, u8, Groups)> {
        let listed = listing.into_iter();
        listed
            .map(|(key, _, _, tiers, held, _)| (key, tiers, held))
            .collect()
    };
    assert_eq!(held(fixture.listing()), [(key(7), 1, PREFILL.bit())]);
    let listed = fixture.submit(queue, Request::List);
    let Some(Completion::Listing { keys }) = fixture.response(listed) else {
        panic!("no listing")
    };
    assert_eq!(held(keys), [(key(8), 1, 1)]);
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
        },
    );
    let second = fixture.submit(
        QUEUE,
        Request::Store {
            group: PREFILL,
            keys: vec![key(7)],
            tier: Medium::Host,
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
    assert_eq!(fixture.pool.capacity(QUEUE, UNITS), (2, 0, 0));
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
        (vec![(1, slot, 1)], vec![(LATENTS, 0, 3)])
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
    assert_eq!((from, into), (to, vec![(2, slot, 1)]));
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
fn a_product_is_one_run_on_every_backing_rank() {
    let mut fixture = Fixture::new();
    fixture.attach(1, PREFILL);
    let request = Request::Allocate {
        owner: OwnerId(1),
        class: PRODUCT,
        at: 0,
        count: 1,
        units: 3,
    };
    let allocated = Completion::Allocated {
        runs: vec![(5, 0, 3), (6, 0, 3)],
        evicted: Vec::new(),
    };
    assert_eq!(fixture.ask(request), Some(allocated));

    // All or none across the ranks.
    let more = Request::Allocate {
        owner: OwnerId(1),
        class: PRODUCT,
        at: 1,
        count: 1,
        units: 2,
    };
    assert_eq!(fixture.ask(more), Some(Completion::Full { region: 5 }));
    assert_eq!((fixture.free(5), fixture.free(6)), (1, 1));
    assert_eq!(fixture.detach(1, Vec::new()), Some(Completion::Done));
    assert_eq!((fixture.free(5), fixture.free(6)), (4, 4));
}

#[test]
fn an_encoder_output_is_stored_whole_onto_one_rank_s_part() {
    let mut fixture = Fixture::new();
    fixture.attach(1, PREFILL);

    // An output of three units of the first rank's product buffer: 768 bytes, committed.
    let allocate = Request::Allocate {
        owner: OwnerId(1),
        class: ENCODER,
        at: 0,
        count: 1,
        units: 3,
    };
    assert!(matches!(
        fixture.ask(allocate),
        Some(Completion::Allocated { runs, .. }) if runs == [(5, 0, 3)]
    ));
    let commit = Request::Commit {
        owner: OwnerId(1),
        class: ENCODER,
        at: 0,
        key: key(8),
        tokens: 0,
        after: Vec::new(),
    };
    assert_eq!(fixture.ask(commit), Some(Completion::Committed));

    // Its host copy takes the six host units whose part on the rank holds 768 bytes, not the
    // three whose bytes over both ranks do.
    let store = fixture.submit(
        QUEUE,
        Request::Store {
            group: PREFILL,
            keys: vec![key(8)],
            tier: Medium::Host,
        },
    );
    let Some(Completion::Copy { from, to, .. }) = fixture.response(store) else {
        panic!("no copy")
    };
    assert_eq!((from, to), (vec![(5, 0, 3)], vec![(ENCODERS, 0, 6)]));
    assert_eq!(
        fixture.finish(store, true),
        Some(Completion::Stored { keys: Vec::new() })
    );

    // Loaded back, the device block holds what the rank's part holds: three product units.
    assert_eq!(fixture.detach(1, Vec::new()), Some(Completion::Done));
    assert_eq!(
        fixture.ask(Request::Evict { keys: vec![key(8)] }),
        Some(Completion::Evicted { keys: vec![key(8)] })
    );
    fixture.attach(2, PREFILL);
    let load = Request::Load {
        owner: OwnerId(2),
        class: ENCODER,
        at: 0,
        keys: vec![key(8)],
    };
    let Some(Completion::Copy { from, to, .. }) = fixture.ask(load) else {
        panic!("no copy")
    };
    assert_eq!((from, to), (vec![(ENCODERS, 0, 6)], vec![(5, 0, 3)]));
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
        (vec![(LATENTS, 0, 3)], Some(([0; 32], [9; 32])))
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
    let regions = vec![vec![UNITS], Vec::new(), vec![5, 6], vec![5]];
    fixture.pool.open(
        2,
        2,
        false,
        laid_out([9; 32]),
        vec![(GroupId(0), group(0, 1, regions, PART))],
    );
    let other = (2, 0);

    // Key 7 stored by the serving layout, key 8 by the other one, each from a block it committed.
    fixture.cached(1, 7);
    for request in [
        Request::Attach {
            owner: OwnerId(1),
            group: GroupId(0),
        },
        Request::Allocate {
            owner: OwnerId(1),
            class: KV,
            at: 0,
            count: 1,
            units: 0,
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
    assert_eq!(
        fixture.ask(Request::Evict {
            keys: vec![key(7), key(8)]
        }),
        Some(Completion::Evicted {
            keys: vec![key(7), key(8)]
        })
    );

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

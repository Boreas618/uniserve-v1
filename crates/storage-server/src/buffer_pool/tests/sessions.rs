use super::*;

#[test]
fn a_copy_made_on_trial_is_visible_to_its_epoch_alone_until_the_update_is_committed() {
    let mut fixture = Fixture::new();
    let regions = vec![vec![UNITS], Vec::new(), vec![5, 6]];
    fixture.pool.open(
        2,
        2,
        true,
        classes(),
        vec![(GroupId(0), group(0, 1, regions, PART))],
    );
    let trial = (2, 0);

    // The epoch on trial commits a block.
    fixture.submit(
        trial,
        Request::Attach {
            owner: OwnerId(1),
            group: GroupId(0),
        },
    );
    fixture.submit(
        trial,
        Request::Allocate {
            owner: OwnerId(1),
            class: KV,
            at: 0,
            count: 1,
            units: 0,
        },
    );
    let commit = Request::Commit {
        owner: OwnerId(1),
        class: KV,
        at: 0,
        key: key(7),
        tokens: 64,
        after: Vec::new(),
    };
    let id = fixture.submit(trial, commit);
    assert_eq!(fixture.response(id), Some(Completion::Committed));

    // R8: the serving epoch neither lists nor pins it.
    fixture.attach(1, PREFILL);
    assert_eq!(fixture.listing(), []);
    assert_eq!(
        fixture.pin(1, 0, &[7]),
        Some(Completion::Pinned {
            blocks: Vec::new(),
            host: 0
        })
    );

    fixture.pool.commit_update(2);
    assert_eq!(fixture.listing().len(), 1);
    assert!(
        matches!(fixture.pin(1, 0, &[7]), Some(Completion::Pinned { blocks, .. }) if blocks.len() == 1)
    );
}

/// The replay's state of the pool names each owner and group under its
/// session's epoch, since sessions number their owners alike (an epoch's
/// target numbers its owners from 1 as the serving epoch does), states the
/// owners of open sessions alone, each epoch with its trial, and the epoch
/// on trial a cached copy is visible to alone (R8).
#[test]
fn a_state_names_each_owner_under_its_session_and_each_epoch_with_its_trial() {
    let mut fixture = Fixture::new();
    fixture.attach(1, PREFILL);
    let regions = vec![vec![UNITS], Vec::new(), vec![5, 6]];
    fixture.pool.open(
        2,
        2,
        true,
        classes(),
        vec![(GroupId(0), group(0, 1, regions, PART))],
    );
    let trial = (2, 0);
    fixture.submit(
        trial,
        Request::Attach {
            owner: OwnerId(1),
            group: GroupId(0),
        },
    );
    fixture.submit(
        trial,
        Request::Allocate {
            owner: OwnerId(1),
            class: KV,
            at: 0,
            count: 1,
            units: 0,
        },
    );
    let commit = Request::Commit {
        owner: OwnerId(1),
        class: KV,
        at: 0,
        key: key(7),
        tokens: 64,
        after: Vec::new(),
    };
    let id = fixture.submit(trial, commit);
    assert_eq!(fixture.response(id), Some(Completion::Committed));

    // Owner 1 of each open session, and of a session not open.
    let owners = [
        (QUEUE, OwnerId(1)),
        (trial, OwnerId(1)),
        ((3, 0), OwnerId(1)),
    ];
    let mut names = crate::buffer_pool::replay::SessionNames::default();
    names.update(&fixture.pool.open_sessions());
    let state = fixture.pool.replay_stated(&names, &owners, 0);
    let named: Vec<&str> = state
        .lines()
        .filter(|line| line.starts_with("owner "))
        .collect();
    assert_eq!(named.len(), 2, "{state}");
    assert!(
        named[0].starts_with("owner e1.1 live e1.g0 slot="),
        "{state}"
    );
    assert!(
        named[1].starts_with("owner e2.1 live e2.g0 slot="),
        "{state}"
    );
    assert!(
        state.lines().any(|line| line == "epoch e1 open trial=no"),
        "{state}"
    );
    assert!(
        state.lines().any(|line| line == "epoch e2 open trial=yes"),
        "{state}"
    );
    let cached: Vec<&str> = state
        .lines()
        .filter(|line| line.starts_with("key "))
        .collect();
    assert_eq!(cached.len(), 1, "{state}");
    assert!(cached[0].ends_with(" vd=e2 vh=-"), "{state}");
}

/// A state in the model's terms states an owner's table of the class 0;
/// the units it holds in another class, as a draft model's cache pages
/// taken from the region of the class 0, are stated beside them (`# held`),
/// so that no unit of that region is neither free nor held in the record.
#[test]
fn a_state_marks_the_units_an_owner_holds_in_another_class() {
    let mut fixture = Fixture::new();
    // A session whose class 1 takes its blocks from the KV region.
    let class = |index: u8, units, host| Class {
        units,
        host,
        tensors: [index + 1; 32],
        encoding: [0; 32],
    };
    let classes = vec![
        class(KV, 1, Some((HOST, 1))),
        class(1, 1, None),
        class(2, 0, Some((LATENTS, 0))),
    ];
    let regions = vec![vec![UNITS], vec![UNITS], Vec::new()];
    fixture.pool.open(
        2,
        2,
        false,
        (classes, 2),
        vec![(GroupId(0), group(0, 1, regions, PART))],
    );
    let queue = (2, 0);
    fixture.submit(
        queue,
        Request::Attach {
            owner: OwnerId(1),
            group: GroupId(0),
        },
    );
    let mut taken = Vec::new();
    for class in [KV, 1] {
        let id = fixture.submit(
            queue,
            Request::Allocate {
                owner: OwnerId(1),
                class,
                at: 0,
                count: 1,
                units: 0,
            },
        );
        let Some(Completion::Allocated { runs, .. }) = fixture.response(id) else {
            panic!("the allocation of the class {class} was refused");
        };
        taken.push(format!("{}:{}", runs[0].0, runs[0].1));
    }

    let mut names = crate::buffer_pool::replay::SessionNames::default();
    names.update(&fixture.pool.open_sessions());
    let state = fixture
        .pool
        .replay_stated(&names, &[(queue, OwnerId(1))], 0);
    let marked = fixture.pool.replay_classes(&names);
    let owner = state
        .lines()
        .find(|line| line.starts_with("owner e2.1 "))
        .unwrap();
    assert!(
        owner.ends_with(&format!(" p0=private:{}", taken[0])),
        "{state}"
    );
    assert!(!state.contains(&taken[1]), "{state}");
    assert_eq!(
        marked
            .lines()
            .filter(|line| line.starts_with("# held "))
            .collect::<Vec<_>>(),
        [format!("# held e2.1 class=1 {}", taken[1])],
        "{marked}"
    );
}

/// Two sessions of one engine epoch, as an engine and its parked standby
/// open, are two of the model's epochs: the second is named `e<epoch>-2`,
/// with its groups and owners under that name, and keeps the name when the
/// first closes, so that the standby's takeover reads as the end of the
/// first session alone.
#[test]
fn a_standby_session_of_one_epoch_keeps_a_name_of_its_own() {
    let mut fixture = Fixture::new();
    let mut names = crate::buffer_pool::replay::SessionNames::default();
    names.update(&fixture.pool.open_sessions());
    // The standby: the serving session's epoch, one group over the same
    // memory and KV region, with the decode group's slot rows.
    let regions = vec![vec![UNITS], Vec::new(), vec![5, 6], vec![5]];
    fixture.pool.open(
        2,
        1,
        false,
        classes(),
        vec![(GroupId(0), group(0, 2, regions, PART))],
    );
    names.update(&fixture.pool.open_sessions());
    let standby = (2, 0);
    fixture.submit(
        standby,
        Request::Attach {
            owner: OwnerId(1),
            group: GroupId(0),
        },
    );
    let owners = [(QUEUE, OwnerId(1)), (standby, OwnerId(1))];

    let layout = fixture.pool.replay_layout(&names);
    assert!(layout.contains("layout group e1.g0 "), "{layout}");
    assert!(layout.contains("layout group e1-2.g0 "), "{layout}");
    let state = fixture.pool.replay_stated(&names, &owners, 0);
    let standby_owner = |state: &str| {
        state
            .lines()
            .any(|line| line.starts_with("owner e1-2.1 live e1-2.g0 slot="))
    };
    assert!(standby_owner(&state), "{state}");
    assert!(
        state.lines().any(|line| line == "epoch e1 open trial=no"),
        "{state}"
    );
    assert!(
        state.lines().any(|line| line == "epoch e1-2 open trial=no"),
        "{state}"
    );

    // The serving engine's session ends; the standby's keeps its name.
    fixture.pool.end(SERVING);
    fixture.checked();
    names.update(&fixture.pool.open_sessions());
    let state = fixture.pool.replay_stated(&names, &owners, 0);
    assert!(standby_owner(&state), "{state}");
    let epochs: Vec<&str> = state
        .lines()
        .filter(|line| line.starts_with("epoch "))
        .collect();
    assert_eq!(epochs, ["epoch e1-2 open trial=no"], "{state}");
}

#[test]
fn what_a_rolled_back_epoch_made_is_evicted() {
    let mut fixture = Fixture::new();
    let regions = vec![vec![UNITS], Vec::new(), vec![5, 6]];
    fixture.pool.open(
        2,
        2,
        true,
        classes(),
        vec![(GroupId(0), group(0, 1, regions, PART))],
    );
    let trial = (2, 0);
    fixture.submit(
        trial,
        Request::Attach {
            owner: OwnerId(1),
            group: GroupId(0),
        },
    );
    fixture.submit(
        trial,
        Request::Allocate {
            owner: OwnerId(1),
            class: KV,
            at: 0,
            count: 2,
            units: 0,
        },
    );
    let commit = Request::Commit {
        owner: OwnerId(1),
        class: KV,
        at: 0,
        key: key(7),
        tokens: 64,
        after: Vec::new(),
    };
    fixture.submit(trial, commit);
    assert_eq!(fixture.free(UNITS), 2);

    // The engine is gone: its owners are detached, what it committed stays.
    fixture.pool.close(2);
    fixture.checked();
    assert_eq!((fixture.free(UNITS), fixture.free(1)), (3, 2));
    fixture.pool.roll_back(2);
    fixture.checked();
    assert_eq!(fixture.free(UNITS), 4);
}

#[test]
fn a_lost_engine_s_stamps_count_as_reached_and_its_waiting_commits_are_dropped() {
    let mut fixture = Fixture::new();
    fixture.cached(1, 1);
    fixture.attach(2, PREFILL);
    fixture.allocate(2, 0, 2);
    fixture.commit(2, 0, 7, vec![(PREFILL, 9)]);
    fixture.release(2, 1, 1, vec![(PREFILL, 9)]);
    let clone = fixture.submit(
        QUEUE,
        Request::Clone {
            owner: OwnerId(2),
            class: KV,
            at: 2,
            key: key(1),
        },
    );
    assert_eq!(fixture.free(UNITS), 0);

    fixture.pool.close(SERVING);
    fixture.checked();
    // Only what was committed before stays; a block whose last batch may
    // not have ended is never shared.
    assert_eq!(fixture.free(UNITS), 3);
    assert_eq!(fixture.drain_completions(), Vec::new());
    fixture
        .pool
        .take(QUEUE, RequestId(clone.0 + 1), Request::List);
    assert_eq!(fixture.drain_completions().len(), 1);
}

#[test]
fn a_resize_moves_free_units_between_a_region_and_the_quota() {
    let mut fixture = Fixture::new();
    fixture.cached(1, 1);
    fixture.attach(2, PREFILL);
    fixture.allocate(2, 0, 1);

    // A shrink never takes a private block, and a shared one only in the order.
    let shrink = Request::Resize {
        region: UNITS,
        units: 0,
    };
    assert_eq!(
        fixture.ask(shrink.clone()),
        Some(Completion::Resized {
            units: 2,
            evicted: Vec::new()
        })
    );
    fixture.ask(Request::Victims {
        region: UNITS,
        keys: vec![key(1)],
    });
    assert_eq!(
        fixture.ask(shrink),
        Some(Completion::Resized {
            units: 1,
            evicted: vec![key(1)]
        })
    );

    // Memory is released only where no region holds it: the shrunk units'
    // bytes can be withdrawn, the private block's cannot.
    assert!(!fixture.pool.withdraw(0, 128, 64));
    assert!(fixture.pool.withdraw(0, 192, 128));
    fixture.pool.grant(0, 192, 128);

    // R10: a region of another layout over the same memory grows only by
    // bytes that left this one.
    let other = fixture
        .pool
        .open_region("other layout", Tier::Device, 0, (128, 128), 0, 0, 2);
    let grow = Request::Resize {
        region: other,
        units: 2,
    };
    assert_eq!(
        fixture.ask(grow.clone()),
        Some(Completion::Resized {
            units: 1,
            evicted: Vec::new()
        })
    );
    // The first region gets back the two units whose bytes the other does not hold.
    let back = Request::Resize {
        region: UNITS,
        units: 4,
    };
    assert_eq!(
        fixture.ask(back),
        Some(Completion::Resized {
            units: 3,
            evicted: Vec::new()
        })
    );
    assert_eq!(
        fixture.ask(grow),
        Some(Completion::Resized {
            units: 1,
            evicted: Vec::new()
        })
    );
}

/// A shrink gives back the region's tail past the units it keeps, as the release of its tail
/// segments needs: a cached block of the order that lies there is evicted though units below it
/// are free, which stay, and `Tail` names the cached blocks there beforehand.
#[test]
fn a_shrink_gives_back_the_tail_where_a_cached_block_lies() {
    let mut fixture = Fixture::new();
    // Unit 1 and unit 4 hold cached blocks; units 2 and 3 are free.
    assert_eq!(fixture.cached(1, 1), 1);
    fixture.attach(2, PREFILL);
    assert_eq!(fixture.allocate(2, 0, 2), [2, 3]);
    assert_eq!(fixture.cached(3, 3), 4);
    assert_eq!(fixture.detach(2, Vec::new()), Some(Completion::Done));
    fixture.ask(Request::Victims {
        region: UNITS,
        keys: vec![key(1), key(3)],
    });

    // The two units kept are units 1 and 2: the tail from unit 3 on holds the block of key 3.
    let tail = Request::Tail {
        region: UNITS,
        units: 2,
    };
    assert_eq!(
        fixture.ask(tail.clone()),
        Some(Completion::Tail { keys: vec![key(3)] })
    );
    assert_eq!(
        fixture.ask(Request::Resize {
            region: UNITS,
            units: 2,
        }),
        Some(Completion::Resized {
            units: 2,
            evicted: vec![key(3)]
        })
    );
    assert_eq!(fixture.free(UNITS), 1);
    assert_eq!(
        fixture.ask(tail),
        Some(Completion::Tail { keys: Vec::new() })
    );

    // The tail's bytes left every region and can be withdrawn; unit 2's stay in the region.
    assert!(!fixture.pool.withdraw(0, 2 * 64, 64));
    assert!(fixture.pool.withdraw(0, 3 * 64, 2 * 64));
}

#[test]
fn a_move_s_hold_keeps_a_host_copy_until_it_is_released() {
    let mut fixture = Fixture::new();
    // Both host units hold a copy: of key 7, then of key 8.
    for (owner, name) in [(1, 7), (2, 8)] {
        fixture.cached(owner, name);
        let store = fixture.submit(
            QUEUE,
            Request::Store {
                group: PREFILL,
                keys: vec![key(name)],
                tier: Tier::Host,
            },
        );
        fixture.finish(store, true);
    }
    assert_eq!(fixture.pool.capacity(QUEUE, HOST), (0, 0, 2));

    // A key without a host copy is not held; one with a copy is, and a
    // hold is a holder: the copy is no longer evictable.
    let held = fixture.pool.hold(9, &[key(7), key(9)]);
    fixture.checked();
    assert_eq!(held, [(key(7), (HOST, 0, 1))]);
    assert_eq!(fixture.pool.capacity(QUEUE, HOST), (0, 0, 1));

    // A store that needs room evicts in the installed order and skips it.
    fixture.ask(Request::Victims {
        region: HOST,
        keys: vec![key(7), key(8)],
    });
    fixture.cached(3, 9);
    let store = Request::Store {
        group: PREFILL,
        keys: vec![key(9)],
        tier: Tier::Host,
    };
    let Some(Completion::Copy { evicted, .. }) = fixture.ask(store) else {
        panic!("no copy")
    };
    assert_eq!(evicted, [key(8)]);

    // The release ends every hold of the holder; a second finds none.
    assert!(fixture.pool.release_holds(9));
    fixture.checked();
    assert!(!fixture.pool.release_holds(9));
    assert_eq!(fixture.pool.capacity(QUEUE, HOST), (1, 0, 1));
}

/// A `Replicate` of the block at `at` of an owner's table of a class, read
/// from its run in region `from`, into the memories `group` reads it in.
fn replicate(
    owner: u64,
    class: u8,
    at: u32,
    from: u8,
    group: GroupId,
    after: Vec<(GroupId, u64)>,
) -> Request {
    Request::Replicate {
        owner: OwnerId(owner),
        class,
        at,
        from,
        group,
        after,
    }
}

#[test]
fn a_crossing_waits_for_its_stamps_and_its_task_and_makes_the_block_valid_where_the_group_reads_it()
{
    let mut fixture = Fixture::new();
    fixture.attach(1, PREFILL);
    let unit = fixture.allocate(1, 0, 1)[0];

    // R3: nothing is copied while a batch that may write the block has not ended, and the
    // owner is not lent meanwhile.
    let crossing = fixture.submit(
        QUEUE,
        replicate(1, KV, 0, UNITS, DECODE, vec![(PREFILL, 1)]),
    );
    assert_eq!(fixture.response(crossing), None);
    assert_eq!(drain_started(&mut fixture.pool), Vec::new());
    let lend = Request::Lend {
        owner: OwnerId(1),
        lease: 1_000,
        after: Vec::new(),
    };
    let refused = Some(Completion::Refused { cause: Cause::Copy });
    assert_eq!(fixture.ask(lend.clone()), refused);

    // R1: one crossing of a position into a group at a time.
    let again = replicate(1, KV, 0, UNITS, DECODE, Vec::new());
    let position = Some(Completion::Refused {
        cause: Cause::Position,
    });
    assert_eq!(fixture.ask(again), position);

    // Due, a task copies the block from the prefill group's memory into the decode group's.
    fixture.pool.advance(SERVING, PREFILL, 1);
    fixture.checked();
    assert_eq!(drain_started(&mut fixture.pool), [(QUEUE, crossing)]);
    let run = vec![(UNITS, unit, 1)];
    assert_eq!(
        fixture.pool.work((QUEUE, crossing)),
        [(
            None,
            run.clone(),
            run.clone(),
            Validity::In(Memories::one(0)),
            Memories::one(1)
        )]
    );
    assert_eq!(fixture.ask(lend), refused);
    fixture.pool.ended((QUEUE, crossing), true);
    fixture.checked();
    let replicated = Some(Completion::Replicated {
        runs: run.clone(),
        evicted: Vec::new(),
    });
    assert_eq!(fixture.response(crossing), replicated);

    // R5: a crossing into memory that holds the block is responded to at once.
    for group in [DECODE, PREFILL] {
        let again = replicate(1, KV, 0, UNITS, group, vec![(PREFILL, 2)]);
        assert_eq!(fixture.ask(again), replicated);
    }
    assert!(!fixture.pool.deferred());

    // Both groups' memories hold the block: shared, its device copy is listed for both.
    assert_eq!(
        fixture.commit(1, 0, 7, Vec::new()),
        Some(Completion::Committed)
    );
    assert_eq!(fixture.listing(), [(key(7), KV, 64, 0b001, 0b11, 0)]);
}

#[test]
fn a_crossing_that_names_what_does_not_fit_is_refused_and_changes_nothing() {
    let mut fixture = Fixture::new();
    fixture.cached(1, 7);
    fixture.attach(2, PREFILL);
    fixture.allocate(2, 0, 1);
    let refused = |cause| Some(Completion::Refused { cause });

    let cases = [
        (replicate(9, KV, 0, UNITS, DECODE, Vec::new()), Cause::Owner),
        (
            replicate(2, KV, 1, UNITS, DECODE, Vec::new()),
            Cause::Position,
        ),
        (replicate(2, 9, 0, UNITS, DECODE, Vec::new()), Cause::Class),
        // A region the block has no run in.
        (replicate(2, KV, 0, 5, DECODE, Vec::new()), Cause::Class),
        (
            replicate(2, KV, 0, UNITS, GroupId(9), Vec::new()),
            Cause::Group,
        ),
        (
            replicate(2, KV, 0, UNITS, DECODE, vec![(GroupId(9), 1)]),
            Cause::Group,
        ),
    ];
    for (request, cause) in cases {
        assert_eq!(fixture.ask(request), refused(cause));
    }

    // An owner whose lend waits.
    let lend = Request::Lend {
        owner: OwnerId(2),
        lease: 1_000,
        after: vec![(PREFILL, 1)],
    };
    fixture.submit(QUEUE, lend);
    let crossing = replicate(2, KV, 0, UNITS, DECODE, Vec::new());
    assert_eq!(fixture.ask(crossing), refused(Cause::Owner));

    // R8: an epoch on trial replicates no shared block another epoch may use.
    let regions = vec![vec![UNITS], Vec::new(), vec![5, 6]];
    fixture.pool.open(
        2,
        2,
        true,
        classes(),
        vec![
            (GroupId(0), group(0, 1, regions.clone(), PART)),
            (GroupId(1), group(1, 2, regions, PART)),
        ],
    );
    let trial = (2, 0);
    let attach = Request::Attach {
        owner: OwnerId(1),
        group: GroupId(0),
    };
    fixture.submit(trial, attach);
    let pin = Request::Pin {
        owner: OwnerId(1),
        class: KV,
        at: 0,
        keys: vec![key(7)],
    };
    let pinned = fixture.submit(trial, pin);
    assert!(
        matches!(fixture.response(pinned), Some(Completion::Pinned { blocks, .. }) if blocks.len() == 1)
    );
    let crossing = fixture.submit(trial, replicate(1, KV, 0, UNITS, GroupId(1), Vec::new()));
    assert_eq!(fixture.response(crossing), refused(Cause::Key));
    assert_eq!(drain_started(&mut fixture.pool), Vec::new());
}

#[test]
fn a_detached_owner_s_crossing_holds_its_block_until_its_task_ends() {
    let mut fixture = Fixture::new();
    fixture.attach(1, PREFILL);
    fixture.allocate(1, 0, 1);
    let crossing = fixture.submit(QUEUE, replicate(1, KV, 0, UNITS, DECODE, Vec::new()));
    assert_eq!(drain_started(&mut fixture.pool), [(QUEUE, crossing)]);

    // R9: the detach lets go of the owner's entry; the task still holds the block.
    assert_eq!(fixture.detach(1, Vec::new()), Some(Completion::Done));
    assert_eq!(fixture.free(UNITS), 3);
    fixture.pool.ended((QUEUE, crossing), true);
    fixture.checked();
    assert_eq!(fixture.response(crossing), Some(Completion::Failed));
    assert_eq!(fixture.free(UNITS), 4);

    // A crossing that waits for its stamps holds the block too, and is responded to when due.
    fixture.attach(2, PREFILL);
    fixture.allocate(2, 0, 1);
    let waiting = fixture.submit(
        QUEUE,
        replicate(2, KV, 0, UNITS, DECODE, vec![(PREFILL, 1)]),
    );
    assert_eq!(fixture.detach(2, Vec::new()), Some(Completion::Done));
    assert_eq!(fixture.free(UNITS), 3);
    fixture.pool.advance(SERVING, PREFILL, 1);
    fixture.checked();
    assert_eq!(fixture.response(waiting), Some(Completion::Failed));
    assert_eq!(
        (fixture.free(UNITS), drain_started(&mut fixture.pool)),
        (4, Vec::new())
    );
}

/// A pool with one session over the processes of two hosts: KV units (region 0), the slot rows
/// of two groups (1, 2), a product buffer in each process (3 in `process a`, 4 in
/// `process b`), and a host KV region (5). The classes are KV blocks with host copies and
/// products; the groups are `groups`. Admitted as the Storage Server admits an engine's layout.
fn processes(groups: Vec<storage::runtime::Group>) -> BufferPool {
    let mut pool = BufferPool::new((1_000, 1_000));
    pool.admit(SERVING, &processes_layout(groups)).unwrap();
    pool
}

/// The layout [`processes`] admits.
fn processes_layout(groups: Vec<storage::runtime::Group>) -> storage::runtime::Open {
    use storage::runtime::{Open, Region};

    let region = |name: &str, tier, unit_bytes, reserved, units, memory: &str| Region {
        name: name.into(),
        tier,
        space: name.into(),
        unit_bytes,
        part_bytes: unit_bytes,
        reserved,
        units,
        limit: reserved + units,
        segments: Vec::new(),
        memory: memory.into(),
    };
    let class = |units, host| Class {
        units,
        host,
        tensors: [units as u8; 32],
        encoding: [0; 32],
    };
    let schedulers = vec![groups.iter().map(|group| group.id).collect()];
    Open {
        oldest: storage::runtime::VERSIONS.oldest(),
        newest: Some(storage::runtime::VERSIONS.newest()),
        epoch: 1,
        trial: false,
        regions: vec![
            region("units", Tier::Device, 64, 1, 4, ""),
            region("rows a", Tier::Device, 8, 1, 2, ""),
            region("rows b", Tier::Device, 8, 1, 2, ""),
            region("products a", Tier::Device, 256, 0, 4, "process a"),
            region("products b", Tier::Device, 256, 0, 4, "process b"),
            region("host", Tier::Host, 64, 0, 2, ""),
        ],
        classes: vec![class(1, Some((5, 1))), class(0, None)],
        trajectory: 1,
        groups,
        schedulers,
    }
}

/// A group of [`processes`]' layout.
fn stated(id: u8, memory: &str, slots: u8, regions: Vec<Vec<u8>>) -> storage::runtime::Group {
    storage::runtime::Group {
        id: GroupId(id),
        memory: memory.into(),
        slots,
        regions,
        receives: Vec::new(),
        parts: Vec::new(),
    }
}

#[test]
fn a_crossing_takes_a_run_in_the_receiving_region_of_a_memory_where_the_block_has_none() {
    // The writer backs products in process a; the reader reads them in process b, where it
    // receives them in that process's product buffer.
    let writer = stated(0, "process a", 1, vec![vec![0], vec![3]]);
    let reader = storage::runtime::Group {
        receives: vec![Vec::new(), vec![4]],
        ..stated(1, "process b", 2, vec![vec![0], Vec::new()])
    };
    let mut fixture = Fixture {
        pool: processes(vec![writer, reader]),
        number: 0,
        pending: Vec::new(),
    };
    fixture.attach(1, GroupId(0));
    let allocate = Request::Allocate {
        owner: OwnerId(1),
        class: 1,
        at: 0,
        count: 1,
        units: 3,
    };
    let allocated = Completion::Allocated {
        runs: vec![(3, 0, 3)],
        evicted: Vec::new(),
    };
    assert_eq!(fixture.ask(allocate), Some(allocated));

    // All or none: without room in the receiving region nothing changes.
    let shrink = |units| Request::Resize { region: 4, units };
    fixture.ask(shrink(2));
    let crossing = replicate(1, 1, 0, 3, GroupId(1), vec![(GroupId(0), 1)]);
    assert_eq!(
        fixture.ask(crossing.clone()),
        Some(Completion::Full { region: 4 })
    );
    assert_eq!((fixture.free(4), fixture.pool.deferred()), (2, false));
    fixture.ask(shrink(4));

    // A run of the source run's bytes is taken in process b; the task fills it from process a.
    let crossing = fixture.submit(QUEUE, crossing);
    assert_eq!((fixture.response(crossing), fixture.free(4)), (None, 1));
    // R11: the run just taken holds nothing yet, and no crossing reads it.
    let unwritten = replicate(1, 1, 0, 4, GroupId(0), Vec::new());
    let refused = Some(Completion::Refused {
        cause: Cause::Class,
    });
    assert_eq!(fixture.ask(unwritten), refused);
    fixture.pool.advance(SERVING, GroupId(0), 1);
    fixture.checked();
    assert_eq!(
        fixture.pool.work((QUEUE, crossing)),
        [(
            None,
            vec![(3, 0, 3)],
            vec![(4, 0, 3)],
            Validity::In(Memories::one(0)),
            Memories::one(1)
        )]
    );
    fixture.pool.ended((QUEUE, crossing), true);
    fixture.checked();
    let runs = vec![(4, 0, 3)];
    let evicted = Vec::new();
    assert_eq!(
        fixture.response(crossing),
        Some(Completion::Replicated { runs, evicted })
    );

    // The runs leave with the block.
    let release = Request::Release {
        owner: OwnerId(1),
        class: 1,
        at: 0,
        count: 1,
        after: Vec::new(),
    };
    assert_eq!(fixture.ask(release), Some(Completion::Done));
    assert_eq!((fixture.free(3), fixture.free(4)), (4, 4));
}

/// A committed block a crossing copied into another process holds a run in each memory: a pin
/// of it states the one block with both of its runs, and the key after it, which nothing caches,
/// is not counted as pinned. The runs of one block are never counted against another's key.
#[test]
fn a_pin_states_a_block_held_in_two_memories_with_both_of_its_runs() {
    // The writer caches products in process a; the reader receives them in process b.
    let writer = stated(0, "process a", 2, vec![vec![0], vec![3]]);
    let reader = storage::runtime::Group {
        receives: vec![Vec::new(), vec![4]],
        ..stated(1, "process b", 2, vec![vec![0], Vec::new()])
    };
    let mut fixture = Fixture {
        pool: processes(vec![writer, reader]),
        number: 0,
        pending: Vec::new(),
    };
    fixture.attach(1, GroupId(0));
    let allocate = Request::Allocate {
        owner: OwnerId(1),
        class: 1,
        at: 0,
        count: 1,
        units: 3,
    };
    let allocated = Completion::Allocated {
        runs: vec![(3, 0, 3)],
        evicted: Vec::new(),
    };
    assert_eq!(fixture.ask(allocate), Some(allocated));
    let commit = Request::Commit {
        owner: OwnerId(1),
        class: 1,
        at: 0,
        key: key(8),
        tokens: 0,
        after: Vec::new(),
    };
    assert_eq!(fixture.ask(commit), Some(Completion::Committed));

    let crossing = fixture.submit(QUEUE, replicate(1, 1, 0, 3, GroupId(1), Vec::new()));
    fixture.pool.ended((QUEUE, crossing), true);
    fixture.checked();
    assert_eq!(
        fixture.response(crossing),
        Some(Completion::Replicated {
            runs: vec![(4, 0, 3)],
            evicted: Vec::new(),
        })
    );

    fixture.attach(2, GroupId(0));
    let pin = Request::Pin {
        owner: OwnerId(2),
        class: 1,
        at: 0,
        keys: vec![key(8), key(9)],
    };
    assert_eq!(
        fixture.ask(pin),
        Some(Completion::Pinned {
            blocks: vec![vec![(3, 0, 3), (4, 0, 3)]],
            host: 0,
        })
    );
}

#[test]
fn a_crossing_names_the_keys_taking_its_receiving_run_evicted() {
    // The writer backs products in process a; the reader receives them in process b's buffer,
    // which a third group's committed block, given up and first in the queue pair's order, fills.
    let writer = stated(0, "process a", 1, vec![vec![0], vec![3]]);
    let reader = storage::runtime::Group {
        receives: vec![Vec::new(), vec![4]],
        ..stated(1, "process b", 2, vec![vec![0], Vec::new()])
    };
    let cacher = stated(2, "process b", 2, vec![vec![0], vec![4]]);
    let mut fixture = Fixture {
        pool: processes(vec![writer, reader, cacher]),
        number: 0,
        pending: Vec::new(),
    };
    let product = |owner, units| Request::Allocate {
        owner: OwnerId(owner),
        class: 1,
        at: 0,
        count: 1,
        units,
    };
    fixture.attach(1, GroupId(2));
    fixture.ask(product(1, 4));
    let commit = Request::Commit {
        owner: OwnerId(1),
        class: 1,
        at: 0,
        key: key(9),
        tokens: 1,
        after: Vec::new(),
    };
    assert_eq!(fixture.ask(commit), Some(Completion::Committed));
    assert_eq!(fixture.detach(1, Vec::new()), Some(Completion::Done));
    let victims = Request::Victims {
        region: 4,
        keys: vec![key(9)],
    };
    assert_eq!(fixture.ask(victims), Some(Completion::Done));
    assert_eq!(fixture.free(4), 0);

    // The receiving run evicts the cached block, and the crossing's response names its key, once
    // its task ended.
    fixture.attach(2, GroupId(0));
    fixture.ask(product(2, 3));
    let crossing = fixture.submit(QUEUE, replicate(2, 1, 0, 3, GroupId(1), Vec::new()));
    assert_eq!(fixture.response(crossing), None);
    assert!(fixture.listing().is_empty());
    fixture.pool.ended((QUEUE, crossing), true);
    fixture.checked();
    let replicated = Completion::Replicated {
        runs: vec![(4, 0, 3)],
        evicted: vec![key(9)],
    };
    assert_eq!(fixture.response(crossing), Some(replicated));
}

#[test]
fn a_product_backed_in_two_processes_is_valid_where_the_crossing_names_its_written_run() {
    // The decoder's ranks back products in both processes; the muxer reads them in process a.
    let decoder = stated(0, "process a", 1, vec![vec![0], vec![3, 4]]);
    let muxer = stated(1, "process a", 2, vec![vec![0], vec![3]]);
    let mut fixture = Fixture {
        pool: processes(vec![decoder, muxer]),
        number: 0,
        pending: Vec::new(),
    };
    fixture.attach(1, GroupId(0));
    let allocate = Request::Allocate {
        owner: OwnerId(1),
        class: 1,
        at: 0,
        count: 1,
        units: 2,
    };
    fixture.ask(allocate);

    // A9: the block's content is in process b, where the rank that decoded it wrote it; the
    // task copies it into the muxer's process.
    let crossing = fixture.submit(QUEUE, replicate(1, 1, 0, 4, GroupId(1), Vec::new()));
    assert_eq!(
        fixture.pool.work((QUEUE, crossing)),
        [(
            None,
            vec![(4, 0, 2)],
            vec![(3, 0, 2)],
            Validity::In(Memories::one(1)),
            Memories::one(0)
        )]
    );
    fixture.pool.ended((QUEUE, crossing), true);
    fixture.checked();
    let replicated = Some(Completion::Replicated {
        runs: vec![(3, 0, 2)],
        evicted: Vec::new(),
    });
    assert_eq!(fixture.response(crossing), replicated);

    // Both processes hold it now: another crossing is responded to at once.
    let again = replicate(1, 1, 0, 3, GroupId(1), Vec::new());
    assert_eq!(fixture.ask(again), replicated);
}

#[test]
fn a_store_fills_the_host_parts_a_host_copy_lacks() {
    // The decode group's ranks lie on two hosts: it copies with the part of each.
    let mut fixture = Fixture::with_parts(PART, PART | OTHER_PART);
    fixture.attach(1, PREFILL);
    let unit = fixture.allocate(1, 0, 1)[0];
    fixture.commit(1, 0, 7, Vec::new());
    let crossing = fixture.submit(QUEUE, replicate(1, KV, 0, UNITS, DECODE, Vec::new()));
    fixture.pool.ended((QUEUE, crossing), true);
    fixture.checked();

    let store = |group| Request::Store {
        group,
        keys: vec![key(7)],
        tier: Tier::Host,
    };
    // The parts each copy writes, a bit per part of the storing group in the order it states
    // them.
    let copy = |group, parts| Completion::Copy {
        group,
        keys: vec![key(7)],
        from: vec![(UNITS, unit, 1)],
        to: vec![(HOST, 0, 1)],
        evicted: Vec::new(),
        encodings: None,
        parts: vec![parts],
    };
    let stored = fixture.submit(QUEUE, store(PREFILL));
    assert_eq!(fixture.response(stored), Some(copy(PREFILL, 0b1)));
    fixture.finish(stored, true);
    // The host copy holds the prefill group's part alone: the decode group cannot load it.
    assert_eq!(fixture.listing(), [(key(7), KV, 64, 0b011, 0b11, 0b01)]);

    // The decode group's store fills the part the copy lacks, in the same host block, and its
    // rank whose part holds the copy writes nothing; one copy fills a host block at a time.
    let filled = fixture.submit(QUEUE, store(DECODE));
    assert_eq!(fixture.response(filled), Some(copy(DECODE, 0b10)));
    assert_eq!(fixture.free(HOST), 1);
    let nothing = Some(Completion::Stored { keys: Vec::new() });
    assert_eq!(fixture.ask(store(DECODE)), nothing);
    fixture.finish(filled, true);
    assert_eq!(fixture.listing(), [(key(7), KV, 64, 0b011, 0b11, 0b11)]);

    // Every part of each group holds it: nothing is left to store.
    for group in [PREFILL, DECODE] {
        assert_eq!(fixture.ask(store(group)), nothing);
    }
}

#[test]
fn a_host_copy_on_other_host_parts_is_neither_offered_nor_loaded_nor_restored() {
    // The groups' ranks lie on two hosts, each copying with its own host's part.
    let mut fixture = Fixture::with_parts(PART, OTHER_PART);
    fixture.cached(1, 7);
    let stored = fixture.submit(
        QUEUE,
        Request::Store {
            group: PREFILL,
            keys: vec![key(7)],
            tier: Tier::Host,
        },
    );
    fixture.finish(stored, true);
    fixture.ask(Request::Evict { keys: vec![key(7)] });

    // R11: the host copy is a hit for the group whose part holds it and a miss for the other.
    fixture.attach(2, PREFILL);
    fixture.attach(3, DECODE);
    let offered = |host| {
        Some(Completion::Pinned {
            blocks: Vec::new(),
            host,
        })
    };
    assert_eq!(fixture.pin(2, 0, &[7]), offered(1));
    assert_eq!(fixture.pin(3, 0, &[7]), offered(0));
    let load = |owner| Request::Load {
        owner: OwnerId(owner),
        class: KV,
        at: 0,
        keys: vec![key(7)],
    };
    assert_eq!(fixture.ask(load(3)), Some(Completion::Loaded));
    assert!(matches!(
        fixture.ask(load(2)),
        Some(Completion::Copy { .. })
    ));

    // A trajectory saved on one host is not restored on the other.
    fixture.attach(4, PREFILL);
    let save = fixture.submit(
        QUEUE,
        Request::Save {
            owner: OwnerId(4),
            key: key(9),
            units: 2,
        },
    );
    assert_eq!(fixture.finish(save, true), Some(Completion::Saved));
    let restore = |owner| Request::Restore {
        owner: OwnerId(owner),
        key: key(9),
    };
    let refused = Some(Completion::Refused { cause: Cause::Key });
    assert_eq!(fixture.ask(restore(3)), refused);
    assert!(matches!(
        fixture.ask(restore(4)),
        Some(Completion::Copy { .. })
    ));
}

#[test]
fn a_pool_made_again_from_its_image_carries_a_waiting_crossing() {
    let mut fixture = Fixture::new();
    fixture.attach(1, PREFILL);
    fixture.allocate(1, 0, 1);
    let crossing = fixture.submit(
        QUEUE,
        replicate(1, KV, 0, UNITS, DECODE, vec![(PREFILL, 1)]),
    );

    let image = rmp_serde::to_vec(&fixture.pool).unwrap();
    fixture.pool = rmp_serde::from_slice(&image).unwrap();
    fixture.checked();
    // The crossing still holds the block after its owner let go of it, and comes due.
    assert_eq!(fixture.release(1, 0, 1, Vec::new()), Some(Completion::Done));
    assert_eq!(fixture.free(UNITS), 3);
    fixture.pool.advance(SERVING, PREFILL, 1);
    fixture.checked();
    assert_eq!(fixture.response(crossing), Some(Completion::Failed));
    assert_eq!(fixture.free(UNITS), 4);
}

/// A pool's image carries an import under way and a borrow of a lend: the pool made again
/// puts the imported blocks in the owner's table when the task ends, and keeps the borrowed
/// blocks held after the lend ends, until the peer lets them go.
#[test]
fn a_pool_made_again_from_its_image_carries_an_import_and_a_borrow() {
    let mut fixture = Fixture::new();
    let before = fixture.free(UNITS);
    fixture.attach(1, PREFILL);
    fixture.allocate(1, 0, 1);
    let lend = Request::Lend {
        owner: OwnerId(1),
        lease: 1_000,
        after: Vec::new(),
    };
    assert_eq!(fixture.ask(lend), Some(Completion::Done));
    fixture.attach(2, DECODE);
    let id = fixture.submit(QUEUE, import(2, 0, 1, 1));
    assert_eq!(drain_started(&mut fixture.pool), [(QUEUE, id)]);
    assert!(fixture.pool.borrow(7, SERVING, OwnerId(1)).is_some());

    let image = rmp_serde::to_vec(&fixture.pool).unwrap();
    fixture.pool = rmp_serde::from_slice(&image).unwrap();
    fixture.checked();

    // The lend ends; the import's task and the borrow still hold the lent block.
    assert!(fixture.pool.give_back(SERVING, OwnerId(1)));
    fixture.checked();
    assert_eq!(fixture.free(UNITS), before - 2);
    fixture.pool.ended((QUEUE, id), true);
    fixture.checked();
    assert!(matches!(
        fixture.response(id),
        Some(Completion::Imported { .. })
    ));
    assert_eq!(fixture.free(UNITS), before - 2);
    assert!(fixture.pool.release_borrows(7, None));
    fixture.checked();
    assert_eq!(fixture.free(UNITS), before - 1);
    assert_eq!(fixture.release(2, 0, 1, Vec::new()), Some(Completion::Done));
    assert_eq!(fixture.free(UNITS), before);
}

/// Each region an admission states takes a number of its own, a region stated with no unit yet
/// (a KV region stated before its memory exists) among them; a region's number goes to a new
/// region only once the region closed with the last session that named it, and a closed region
/// a later session states again by its name opens again under its number.
#[test]
fn a_region_number_is_reused_only_once_its_region_closed() {
    use storage::runtime::Region;

    let empty = |name: &str| Region {
        name: name.into(),
        tier: Tier::Device,
        space: "units".into(),
        unit_bytes: 64,
        part_bytes: 64,
        reserved: 0,
        units: 0,
        limit: 8,
        segments: Vec::new(),
        memory: String::new(),
    };
    // The group takes class 0's blocks from the layout's "units" region and from both new KV
    // regions (stated sixth and seventh).
    let mut first = processes_layout(vec![stated(
        0,
        "process a",
        1,
        vec![vec![0, 6, 7], vec![3]],
    )]);
    first.regions.push(empty("kv a"));
    first.regions.push(empty("kv b"));
    let mut pool = BufferPool::new((1_000, 1_000));
    pool.admit(SERVING, &first).unwrap();
    let a = pool.region_number("kv a").unwrap();
    let b = pool.region_number("kv b").unwrap();
    assert_ne!(a, b);
    let numbers: std::collections::BTreeSet<u8> = first
        .regions
        .iter()
        .map(|region| pool.region_number(&region.name).unwrap())
        .collect();
    assert_eq!(numbers.len(), first.regions.len());
    let units = pool.region_number("units").unwrap();

    // The session ends: its device regions close, and their numbers go to the next new regions.
    pool.end(SERVING);
    let mut second = processes_layout(vec![stated(0, "process a", 1, vec![vec![0, 6], vec![3]])]);
    second.epoch = 2;
    second.regions.push(empty("kv c"));
    pool.admit(2, &second).unwrap();
    assert!(numbers.contains(&pool.region_number("kv c").unwrap()));
    // A region the second session states again by its name keeps its number.
    assert_eq!(pool.region_number("units"), Some(units));
}

/// A deployment's sessions state at most 64 memories in use at once, not over the pool's life:
/// a session whose memories no session states any more and no block is valid in leaves their
/// numbers to the memories of the sessions that come after it, while a layout that would state
/// more than 64 at once is refused.
#[test]
fn memories_no_session_uses_any_more_leave_their_numbers_to_later_sessions() {
    let mut pool = processes(vec![stated(0, "process a", 1, vec![vec![0], vec![3]])]);
    pool.end(SERVING);
    for epoch in 2..70 {
        let client = epoch as u32;
        let open = storage::runtime::Open {
            epoch,
            ..processes_layout(vec![stated(0, &format!("gpu {epoch}"), 1, vec![vec![0]])])
        };
        pool.admit(client, &open).unwrap();
        pool.end(client);
    }

    let mut many = processes_layout(vec![stated(0, "gpu 0", 1, vec![vec![0]])]);
    many.groups[0].parts = vec![(0..64).map(|part| ("host".to_owned(), part)).collect()];
    assert!(pool.admit(100, &many).is_err());
}

/// A session states up to `GROUPS` worker groups, as many as a set of `Groups` has bits: a
/// layout of a text group and eight replicas over their own devices opens, and the listing
/// states a block the ninth group committed in its own memory as held by that group alone.
#[test]
fn a_listing_states_a_group_numbered_past_eight() {
    let groups = (0..9)
        .map(|id| stated(id, &format!("gpu {id}"), 1, vec![vec![0]]))
        .collect();
    let mut fixture = Fixture {
        pool: processes(groups),
        number: 0,
        pending: Vec::new(),
    };
    let ninth = GroupId(8);
    fixture.attach(1, ninth);
    fixture.allocate(1, 0, 1);
    assert_eq!(
        fixture.commit(1, 0, 7, Vec::new()),
        Some(Completion::Committed)
    );

    assert_eq!(fixture.listing(), [(key(7), KV, 64, 0b001, ninth.bit(), 0)]);
}

/// Every group number below `GROUPS` is a bit of a listing's sets, so a layout of `GROUPS` groups
/// over one device memory lists a block of that memory as held by each of them; a group numbered
/// `GROUPS` is refused.
#[test]
fn a_session_states_groups_numbered_below_the_bits_of_a_set() {
    let over_one_memory = |ids: std::ops::Range<u8>| -> Vec<storage::runtime::Group> {
        ids.map(|id| stated(id, "gpu", 1, vec![vec![0]])).collect()
    };
    let mut fixture = Fixture {
        pool: processes(over_one_memory(0..GROUPS)),
        number: 0,
        pending: Vec::new(),
    };
    let last = GroupId(GROUPS - 1);
    fixture.attach(1, last);
    fixture.allocate(1, 0, 1);
    assert_eq!(
        fixture.commit(1, 0, 7, Vec::new()),
        Some(Completion::Committed)
    );
    assert_eq!(fixture.listing(), [(key(7), KV, 64, 0b001, Groups::MAX, 0)]);

    let mut pool = BufferPool::new((1_000, 1_000));
    let refused = pool.admit(SERVING, &processes_layout(over_one_memory(1..GROUPS + 1)));
    assert_eq!(
        refused,
        Err(format!(
            "group {GROUPS} is numbered past the {GROUPS} groups a session states"
        ))
    );
}

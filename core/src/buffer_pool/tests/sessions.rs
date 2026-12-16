use super::*;
use crate::buffer_pool::Reserved;
use crate::storage::{Location, Segment};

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
    fixture.lease(trial);
    fixture.submit(
        trial,
        Request::Grow {
            group: GroupId(0),
            stamp: 1,
            items: vec![(OwnerId(1), vec![(KV, 1)])],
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
    fixture.lease(trial);
    fixture.submit(
        trial,
        Request::Grow {
            group: GroupId(0),
            stamp: 1,
            items: vec![(OwnerId(1), vec![(KV, 1)])],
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
    let mut names = crate::buffer_pool::model::SessionNames::default();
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

/// Two sessions of one engine epoch, as an engine and its parked standby
/// open, are two of the model's epochs: the second is named `e<epoch>-2`,
/// with its groups and owners under that name, and keeps the name when the
/// first closes, so that the standby's takeover reads as the end of the
/// first session alone.
#[test]
fn a_standby_session_of_one_epoch_keeps_a_name_of_its_own() {
    let mut fixture = Fixture::new();
    let mut names = crate::buffer_pool::model::SessionNames::default();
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
    fixture.lease(trial);
    fixture.submit(
        trial,
        Request::Grow {
            group: GroupId(0),
            stamp: 1,
            items: vec![(OwnerId(1), vec![(KV, 2)])],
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

/// `Resize` of an arena: it shrinks only while no page reaches past its new end, and then gives
/// the bytes past it back to the quota, from which it grows again.
#[test]
fn an_arena_shrinks_only_past_its_pages_and_grows_from_the_quota() {
    let mut fixture = Fixture::new();
    fixture.attach(1, PREFILL);
    assert_eq!(fixture.allocate(1, 0, 1), [1]);
    let resize = |pages: u64| Request::SetTarget {
        arena: u32::from(UNITS),
        bytes: pages * PAGE,
    };

    // Past the first page nothing is held: the arena keeps two pages and gives the rest back.
    assert_eq!(
        fixture.ask(resize(2)),
        Some(Completion::Resized { bytes: 2 * PAGE })
    );
    assert!(fixture.pool.withdraw(0, 2 * PAGE, 2 * PAGE));
    fixture.pool.grant(0, 2 * PAGE, 2 * PAGE);

    // The first page reaches past an empty arena: it keeps its bytes.
    assert_eq!(
        fixture.ask(resize(0)),
        Some(Completion::Resized { bytes: 2 * PAGE })
    );
    assert!(!fixture.pool.withdraw(0, 0, PAGE));

    // It grows back by the bytes the quota holds.
    assert_eq!(
        fixture.ask(resize(4)),
        Some(Completion::Resized { bytes: 4 * PAGE })
    );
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
                tier: Medium::Host,
                reservation: None,
            },
        );
        fixture.finish(store, true);
    }

    // A key without a host copy is not held; one with a copy is, and a
    // hold is a holder: the copy is no longer evictable.
    let held = fixture.pool.hold(9, &[key(7), key(9)]);
    fixture.checked();
    assert_eq!(held, [(key(7), run(HOST, 0, 1))]);

    // A store that needs room evicts nothing for it: the host tier is short.
    fixture.cached(3, 9);
    let store = Request::Store {
        group: PREFILL,
        keys: vec![key(9)],
        tier: Medium::Host,
        reservation: None,
    };
    assert_eq!(
        fixture.ask(store),
        Some(Completion::Shortage {
            owner: None,
            rollback_pages: Vec::new(),
        })
    );
    assert_eq!(fixture.pool.hold(10, &[key(7), key(8)]).len(), 2);

    // The release ends every hold of the holder; a second finds none.
    assert!(fixture.pool.release_holds(9));
    fixture.checked();
    assert!(!fixture.pool.release_holds(9));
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
    fixture.advance(PREFILL, 1);
    fixture.checked();
    assert_eq!(drain_started(&mut fixture.pool), [(QUEUE, crossing)]);
    let run = vec![page(unit)];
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
    let replicated = Some(Completion::Replicated { pages: run.clone() });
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
    fixture.advance(PREFILL, 1);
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
fn processes(groups: Vec<crate::storage::Group>) -> BufferPool {
    let mut pool = BufferPool::new((1_000, 1_000));
    pool.admit(SERVING, &processes_layout(groups)).unwrap();
    pool
}

/// The layout [`processes`] admits.
fn processes_layout(groups: Vec<crate::storage::Group>) -> crate::storage::Open {
    use crate::storage::{Open, Region};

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
        context: None,
        pages: Vec::new(),
    };
    let schedulers = vec![groups.iter().map(|group| group.id).collect()];
    Open {
        oldest: crate::storage::VERSIONS.oldest(),
        newest: Some(crate::storage::VERSIONS.newest()),
        epoch: 1,
        trial: false,
        regions: vec![
            region("units", Medium::Device, 64, 1, 4, ""),
            region("rows a", Medium::Device, 8, 1, 2, ""),
            region("rows b", Medium::Device, 8, 1, 2, ""),
            region("products a", Medium::Device, 256, 0, 4, "process a"),
            region("products b", Medium::Device, 256, 0, 4, "process b"),
            region("host", Medium::Host, 64, 0, 2, ""),
        ],
        classes: vec![class(1, Some((5, 1))), class(0, None)],
        trajectory: 1,
        groups,
        schedulers,
    }
}

/// The pool of [`processes`] whose class 0 is an appended context of one KV page a block in the
/// "units" arena, which admission gives the serving scheduler's ledger.
fn paged_processes(groups: Vec<crate::storage::Group>) -> BufferPool {
    let mut pool = BufferPool::new((1_000, 1_000));
    pool.admit(SERVING, &paged_layout(groups)).unwrap();
    pool
}

/// The layout [`paged_processes`] admits.
fn paged_layout(groups: Vec<crate::storage::Group>) -> crate::storage::Open {
    let mut layout = processes_layout(groups);
    layout.classes[0].context = Some(Context::Appended { positions: 1 });
    layout.classes[0].pages = vec![(PAGE, PAGE)];
    // The arena's five units are its pages 0 to 4, of which the fixture's allocator gives 1 to 4.
    layout.regions[0].reserved = 0;
    layout.regions[0].units = 5;
    layout.regions[0].limit = 5;
    layout
}

/// A fixture over [`paged_processes`] of one group, whose allocator gives out pages 1 to 4 of
/// the "units" arena.
fn paged_fixture() -> Fixture {
    Fixture {
        pool: paged_processes(vec![stated(0, "process a", 1, vec![vec![0], vec![3]])]),
        number: 0,
        pending: Vec::new(),
        free_pages: [(u32::from(UNITS), (1..=4).map(|page| page * PAGE).collect())].into(),
        groups: BTreeMap::new(),
        follow_outputs: Vec::new(),
    }
}

/// Admits session `client` of epoch `epoch` with the layout of [`paged_fixture`]: it names the
/// serving session's arena.
fn admit_beside(fixture: &mut Fixture, client: u32, epoch: u64) -> Result<(), String> {
    let mut layout = paged_layout(vec![stated(0, "process a", 1, vec![vec![0], vec![3]])]);
    layout.epoch = epoch;
    fixture.pool.admit(client, &layout).map(|_| ())
}

/// The `Grow` of group 0's next batch of session `client` that extends owner `owner`'s KV context
/// through position `through`.
fn grow_of(fixture: &Fixture, client: u32, owner: u64, through: u32) -> Request {
    Request::Grow {
        group: GroupId(0),
        stamp: fixture.pool.group_completed(client, GroupId(0)).unwrap() + 1,
        items: vec![(OwnerId(owner), vec![(KV, through)])],
    }
}

/// The page numbers a `Place` states.
fn placed(completion: Option<Completion>) -> Vec<u32> {
    match completion {
        Some(Completion::Place { blocks, .. }) => blocks
            .iter()
            .flat_map(|block| block.2.iter().map(unit_of))
            .collect(),
        other => panic!("grow responded {other:?}"),
    }
}

/// A session that names an arena another session's queue pair holds the lease of is admitted and
/// maps it: its steps' pages are placed by the lessee's allocator, and it resizes nothing. Once it
/// takes the lease, as a standby, a target of the same layout or the previous epoch at a rollback
/// does when it is promoted, its allocator answers every step of either session, and the previous
/// lessee, which steps its running requests while it drains, resizes nothing; taking the lease
/// back (a rollback) turns it round again.
#[test]
fn a_session_maps_an_arena_another_holds_and_answers_for_it_once_it_takes_the_lease() {
    let mut fixture = paged_fixture();
    fixture.attach(1, GroupId(0));
    assert_eq!(fixture.allocate(1, 0, 1), [1]);

    admit_beside(&mut fixture, 2, 2).unwrap();
    let target = (2, 0);
    let attach = Request::Attach {
        owner: OwnerId(1),
        group: GroupId(0),
    };
    let id = fixture.submit(target, attach);
    assert!(matches!(
        fixture.response(id),
        Some(Completion::Attached { .. })
    ));
    let id = fixture.submit(target, grow_of(&fixture, 2, 1, 1));
    assert_eq!(placed(fixture.response(id)), [2]);
    let refused = Some(Completion::Refused {
        cause: Cause::Class,
    });
    let resize = Request::SetTarget {
        arena: u32::from(UNITS),
        bytes: 5 * PAGE,
    };
    let id = fixture.submit(target, resize.clone());
    assert_eq!(fixture.response(id), refused);

    // The promotion: the target resizes the arena, and the serving owner's next page is placed
    // by the target's allocator.
    fixture.lease(target);
    let id = fixture.submit(target, resize.clone());
    assert_eq!(
        fixture.response(id),
        Some(Completion::Resized { bytes: 5 * PAGE })
    );
    assert_eq!(fixture.ask(resize.clone()), refused);
    fixture.number += 1;
    let step = RequestId(fixture.number);
    fixture
        .pool
        .take(QUEUE, step, grow_of(&fixture, SERVING, 1, 2));
    let Some(Output::Allocate(question)) = fixture.pool.next_asked() else {
        panic!("the draining step asks the lessee's allocator")
    };
    assert_eq!(question.owner(), target);
    crate::machine::Machine::take(&mut fixture.pool, question.answer(vec![Some(3 * PAGE)]));
    assert_eq!(placed(fixture.response(step)), [3]);

    // The rollback: the serving queue pair takes the lease back and resizes the arena again.
    fixture.lease(QUEUE);
    assert_eq!(
        fixture.ask(resize),
        Some(Completion::Resized { bytes: 5 * PAGE })
    );
}

/// A lease that passes while the previous lessee's allocator is asked withdraws the question: the
/// step that asked it ends short, the previous allocator's answer places nothing, and the next
/// question goes to the new lessee's allocator with every place the arena holds.
#[test]
fn a_lease_withdraws_the_previous_lessee_s_question() {
    let mut fixture = paged_fixture();
    fixture.attach(1, GroupId(0));
    assert_eq!(fixture.allocate(1, 0, 1), [1]);
    admit_beside(&mut fixture, 2, 2).unwrap();
    let target = (2, 0);

    // The serving queue pair's step asks its allocator, which has not answered.
    let step = RequestId(100);
    fixture
        .pool
        .take(QUEUE, step, grow_of(&fixture, SERVING, 1, 2));
    let Some(Output::Allocate(question)) = fixture.pool.next_asked() else {
        panic!("the step asks the serving allocator")
    };
    assert_eq!(question.owner(), QUEUE);

    let lease = RequestId(101);
    fixture.pool.take(
        target,
        lease,
        Request::Lease {
            arena: u32::from(UNITS),
        },
    );
    let completions = fixture.drain_completions();
    assert!(
        completions.contains(&(
            QUEUE,
            step,
            Completion::Shortage {
                owner: Some(OwnerId(1)),
                rollback_pages: Vec::new(),
            }
        )),
        "{completions:?}"
    );
    assert!(
        completions.contains(&(target, lease, Completion::Done)),
        "{completions:?}"
    );

    // The serving queue pair's tables name the owner's live page: the new lessee's allocator
    // learns that it is fixed.
    assert!(
        matches!(fixture.pool.next_asked(), Some(Output::Fixed { queue, pages, fixed: true }) if queue == target && pages == [page(1)])
    );

    // The previous allocator answers late: the ledger refuses it, and the page stays free.
    crate::machine::Machine::take(&mut fixture.pool, question.answer(vec![Some(2 * PAGE)]));
    assert!(
        matches!(fixture.pool.next_asked(), Some(Output::Refused { queue, count: 1 }) if queue == target)
    );
    assert!(fixture.pool.next_asked().is_none());
    fixture.checked();

    // The new lessee's first question states the place the arena holds.
    let attach = Request::Attach {
        owner: OwnerId(1),
        group: GroupId(0),
    };
    fixture.pool.take(target, RequestId(102), attach);
    fixture
        .pool
        .take(target, RequestId(103), grow_of(&fixture, 2, 1, 1));
    let Some(Output::Allocate(question)) = fixture.pool.next_asked() else {
        panic!("the step asks the new lessee's allocator")
    };
    assert_eq!(question.owner(), target);
    assert_eq!(
        question.held(),
        Some(
            &[Page {
                arena: u32::from(UNITS),
                offset: PAGE,
                bytes: PAGE
            }][..]
        )
    );
}

/// A page live when the lease passed, or placed for a step of another session since, is named by
/// that session's tables, which the new lessee's moves do not repoint: the ledger refuses its
/// move, and moves the lessee's own pages.
#[test]
fn the_lessee_moves_none_of_the_pages_another_session_s_tables_name() {
    let mut fixture = paged_fixture();
    fixture.attach(1, GroupId(0));
    assert_eq!(fixture.allocate(1, 0, 1), [1]);
    admit_beside(&mut fixture, 2, 2).unwrap();
    let target = (2, 0);
    fixture.lease(target);
    let attach = Request::Attach {
        owner: OwnerId(1),
        group: GroupId(0),
    };
    fixture.submit(target, attach);
    let id = fixture.submit(target, grow_of(&fixture, 2, 1, 1));
    assert_eq!(placed(fixture.response(id)), [2]);
    // The serving owner's draining step, placed by the target's allocator.
    assert_eq!(fixture.allocate(1, 1, 1), [3]);

    // A batch of the target's group ends: the ledger asks the target's allocator for its moves.
    let page = |unit: u64| Page {
        arena: u32::from(UNITS),
        offset: unit * PAGE,
        bytes: PAGE,
    };
    fixture.pool.advance(2, GroupId(0), 1);
    let Some(Output::Migrate(question)) = fixture.pool.next_asked() else {
        panic!("a batch's end asks the lessee for its moves")
    };
    assert_eq!(question.owner(), target);
    let moves = vec![
        (page(1), Location::Page(page(4))),
        (page(2), Location::Page(page(4))),
        (page(3), Location::Tier(0)),
    ];
    crate::machine::Machine::take(&mut fixture.pool, question.answer(moves));
    let mut moved = Vec::new();
    let mut refused = 0;
    while let Some(output) = fixture.pool.next_asked() {
        match output {
            Output::Move(token) => moved.push((token.owner(), token.page())),
            Output::Fixed { fixed: true, .. } => {}
            Output::Refused { count, .. } => refused += count,
            other => panic!("{other:?}"),
        }
    }
    assert_eq!((moved, refused), (vec![(target, page(2))], 2));
}

/// The lease waits for the end of its lessee's session: a session admitted once the lessee's
/// session closed (a relaunch, a standby's engine after the serving engine was lost) is granted
/// it at its admission, and its steps place pages in what the closed session left.
#[test]
fn a_session_admitted_after_the_lessee_closed_is_granted_the_lease() {
    let mut fixture = paged_fixture();
    fixture.attach(1, GroupId(0));
    assert_eq!(fixture.allocate(1, 0, 1), [1]);
    assert_eq!(
        fixture.commit(1, 0, 7, Vec::new()),
        Some(Completion::Committed)
    );
    fixture.pool.close(SERVING);
    fixture.checked();

    admit_beside(&mut fixture, 3, 1).unwrap();
    let relaunch = (3, 0);
    let attach = Request::Attach {
        owner: OwnerId(1),
        group: GroupId(0),
    };
    fixture.submit(relaunch, attach);
    let id = fixture.submit(relaunch, grow_of(&fixture, 3, 1, 1));
    assert_eq!(placed(fixture.response(id)), [2]);
}

/// A session that maps an arena keeps its ledger when the lessee's session closes holding no
/// page there (a lost engine whose blocks were all given up): it takes the lease, and its
/// allocator places its steps from then on.
#[test]
fn a_ledger_stays_while_a_session_that_maps_its_arena_is_open() {
    let mut fixture = paged_fixture();
    admit_beside(&mut fixture, 2, 2).unwrap();
    let survivor = (2, 0);
    let attach = Request::Attach {
        owner: OwnerId(1),
        group: GroupId(0),
    };
    fixture.submit(survivor, attach);
    fixture.pool.close(SERVING);
    fixture.checked();

    fixture.lease(survivor);
    let id = fixture.submit(survivor, grow_of(&fixture, 2, 1, 1));
    assert_eq!(placed(fixture.response(id)), [1]);
}

/// A session that closes while the lessee's allocator is asked for its step's pages holds none of
/// them once the answer arrives: no table of any open session names them, so they return to the
/// allocator at once, and the next step is placed in them.
#[test]
fn a_step_answered_after_its_session_closed_leaves_no_page_held() {
    let mut fixture = paged_fixture();
    fixture.attach(1, GroupId(0));
    assert_eq!(fixture.allocate(1, 0, 1), [1]);
    admit_beside(&mut fixture, 2, 2).unwrap();
    let standby = (2, 0);
    let attach = Request::Attach {
        owner: OwnerId(1),
        group: GroupId(0),
    };
    fixture.submit(standby, attach);

    // The standby's step asks the lessee's allocator, which answers only after the standby's
    // session closed.
    fixture.number += 1;
    fixture.pool.take(
        standby,
        RequestId(fixture.number),
        grow_of(&fixture, 2, 1, 1),
    );
    let Some(Output::Allocate(question)) = fixture.pool.next_asked() else {
        panic!("the standby's step asks the lessee's allocator")
    };
    assert_eq!(question.owner(), QUEUE);
    fixture.pool.close(2);
    let free = fixture.free_pages.get_mut(&u32::from(UNITS)).unwrap();
    assert!(free.remove(&(2 * PAGE)));
    crate::machine::Machine::take(&mut fixture.pool, question.answer(vec![Some(2 * PAGE)]));

    // The page placed for the closed session is retired (stated fixed) and then returned to the
    // lessee's allocator.
    assert!(
        matches!(fixture.pool.next_asked(), Some(Output::Fixed { queue, pages, fixed: true }) if queue == QUEUE && pages == [page(2)])
    );
    assert!(
        matches!(fixture.pool.next_asked(), Some(Output::Freed { queue, pages }) if queue == QUEUE && pages == [page(2)])
    );
    assert!(
        fixture
            .free_pages
            .get_mut(&u32::from(UNITS))
            .unwrap()
            .insert(2 * PAGE)
    );
    fixture.checked();
    assert_eq!(fixture.allocate(1, 1, 1), [2]);
}

/// A move the serving queue pair's allocator named before the lease passed is carried out by the
/// serving workers, whose tables name the page: a pool resumed from its image (a Storage Server
/// passing itself on) holds the move's token for them, not for the new lessee, and their end of
/// it reaches the ledger by the move's number. The block's page is the destination from then on,
/// and the source returns to the lessee's allocator once the serving batch that read it ended.
#[test]
fn a_resumed_move_goes_to_the_queue_pair_whose_allocator_named_it() {
    let mut fixture = paged_fixture();
    fixture.attach(1, GroupId(0));
    assert_eq!(fixture.allocate(1, 0, 1), [1]);
    assert_eq!(
        fixture.commit(1, 0, 7, Vec::new()),
        Some(Completion::Committed)
    );
    admit_beside(&mut fixture, 2, 2).unwrap();
    let target = (2, 0);

    // The serving group's batch ends: its allocator moves the owner's page 1 to page 4.
    fixture.pool.advance(SERVING, GroupId(0), 1);
    let Some(Output::Migrate(question)) = fixture.pool.next_asked() else {
        panic!("a batch's end asks the lessee for its moves")
    };
    let moves = vec![(page(1), Location::Page(page(4)))];
    crate::machine::Machine::take(&mut fixture.pool, question.answer(moves));
    let Some(Output::Move(named)) = fixture.pool.next_asked() else {
        panic!("the ledger accepts the move")
    };
    assert_eq!(named.owner(), QUEUE);
    let free = fixture.free_pages.get_mut(&u32::from(UNITS)).unwrap();
    assert!(free.remove(&(4 * PAGE)));

    // The target is promoted while the page moves, and the Storage Server passes itself on.
    fixture.lease(target);
    let image = fixture.pool.snapshot().unwrap();
    let (pool, outstanding) = BufferPool::resume(image).unwrap();
    fixture.pool = pool;
    let mut tokens = outstanding.into_iter();
    let (Some(Output::Move(resumed)), None) = (tokens.next(), tokens.next()) else {
        panic!("the resumed pool holds the one move in flight")
    };
    assert_eq!(
        (resumed.owner(), resumed.id(), resumed.page(), resumed.to()),
        (QUEUE, named.id(), page(1), Location::Page(page(4)))
    );

    // The serving workers end it, their batch 1, which already ended, the last to read the old
    // place: the serving tables name the new place, which the lessee's allocator learns is
    // fixed; the old place is free with the end, and the still-open previous mover learns it
    // strictly before the new lessee's allocator (`NoStaleCarryReuse`).
    crate::machine::Machine::take(
        &mut fixture.pool,
        resumed.finished(true, vec![(GroupId(0), 1)]),
    );
    assert!(
        matches!(fixture.pool.next_asked(), Some(Output::Fixed { queue, pages, fixed: true }) if queue == target && pages == [page(4)])
    );
    assert!(
        matches!(fixture.pool.next_asked(), Some(Output::Freed { queue, pages }) if queue == QUEUE && pages == [page(1)])
    );
    assert!(
        matches!(fixture.pool.next_asked(), Some(Output::Freed { queue, pages }) if queue == target && pages == [page(1)])
    );
    assert!(
        fixture
            .free_pages
            .get_mut(&u32::from(UNITS))
            .unwrap()
            .insert(PAGE)
    );
    fixture.checked();

    // The block's page, as a pin of its key states it, is the move's destination.
    fixture.attach(2, GroupId(0));
    assert_eq!(
        fixture.pin(2, 0, &[7]),
        Some(Completion::Pinned {
            blocks: vec![vec![page(4)]],
            host: 0
        })
    );
}

/// A page another session pinned is named by that session's tables, which no move of the lessee's
/// repoints: the lessee's allocator moves none of it, and still moves the pages of its own that
/// no other session pinned.
#[test]
fn the_lessee_moves_no_page_another_session_pinned() {
    let mut fixture = paged_fixture();
    fixture.attach(1, GroupId(0));
    // Two steps, so that each block is a page set of its own: the ledger knows a page set as one
    // block.
    assert_eq!(fixture.allocate(1, 0, 1), [1]);
    assert_eq!(fixture.allocate(1, 1, 1), [2]);
    assert_eq!(
        fixture.commit(1, 0, 7, Vec::new()),
        Some(Completion::Committed)
    );
    assert_eq!(
        fixture.commit(1, 1, 8, Vec::new()),
        Some(Completion::Committed)
    );
    admit_beside(&mut fixture, 2, 2).unwrap();
    let target = (2, 0);

    // The target, which maps the arena without its lease, pins the block of key 7: a prefix hit
    // across epochs.
    let attach = Request::Attach {
        owner: OwnerId(1),
        group: GroupId(0),
    };
    fixture.submit(target, attach);
    let pin = Request::Pin {
        owner: OwnerId(1),
        class: KV,
        at: 0,
        keys: vec![key(7)],
    };
    let id = fixture.submit(target, pin);
    assert_eq!(
        fixture.response(id),
        Some(Completion::Pinned {
            blocks: vec![vec![page(1)]],
            host: 0
        })
    );

    // The serving group's batch ends and its allocator moves both pages: the ledger refuses the
    // move of the page the target pinned.
    fixture.pool.advance(SERVING, GroupId(0), 1);
    let Some(Output::Migrate(question)) = fixture.pool.next_asked() else {
        panic!("a batch's end asks the lessee for its moves")
    };
    let moves = vec![
        (page(1), Location::Page(page(3))),
        (page(2), Location::Page(page(4))),
    ];
    crate::machine::Machine::take(&mut fixture.pool, question.answer(moves));
    let mut moved = Vec::new();
    let mut refused = 0;
    while let Some(output) = fixture.pool.next_asked() {
        match output {
            Output::Move(token) => moved.push((token.owner(), token.page())),
            Output::Fixed { fixed: true, .. } => {}
            Output::Refused { count, .. } => refused += count,
            other => panic!("{other:?}"),
        }
    }
    assert_eq!((moved, refused), (vec![(QUEUE, page(2))], 1));
}

/// The serving session's running owner, two blocks long, the first committed under key 7, and a
/// target of the same layout admitted beside it, as at an epoch update's switch.
fn running_beside() -> (Fixture, QueueId) {
    let mut fixture = paged_fixture();
    fixture.attach(1, GroupId(0));
    assert_eq!(fixture.allocate(1, 0, 1), [1]);
    assert_eq!(fixture.allocate(1, 1, 1), [2]);
    assert_eq!(
        fixture.commit(1, 0, 7, Vec::new()),
        Some(Completion::Committed)
    );
    admit_beside(&mut fixture, 2, 2).unwrap();
    (fixture, (2, 0))
}

/// The target's continuation owner takes the lent owner's committed blocks in place by position
/// (`Request::Take`), stopping at the uncommitted private block at position 1.
fn adopt_in_place(fixture: &mut Fixture, target: QueueId) {
    let attach = Request::Attach {
        owner: OwnerId(1),
        group: GroupId(0),
    };
    fixture.submit(target, attach);
    let take = Request::Take {
        owner: OwnerId(1),
        session: SERVING,
        lent: OwnerId(1),
        class: KV,
        at: 0,
        count: 2,
    };
    // While the predecessor's owner is still running (not lent), Take moves nothing.
    let before = fixture.submit(target, take.clone());
    assert_eq!(
        fixture.response(before),
        Some(Completion::Taken { blocks: Vec::new() })
    );

    let lend = Request::Lend {
        owner: OwnerId(1),
        lease: 100,
        after: Vec::new(),
    };
    let lent = fixture.submit(QUEUE, lend);
    assert_eq!(fixture.response(lent), Some(Completion::Done));

    // Once lent, Take moves position 0 (committed) and stops at position 1 (private tail).
    let id = fixture.submit(target, take);
    assert_eq!(
        fixture.response(id),
        Some(Completion::Taken {
            blocks: vec![vec![page(1)]],
        })
    );
}

/// A continuation of the serving layout takes the lent owner's committed block in place, by
/// position: the predecessor's exit frees the private block it wrote and leaves the taken block
/// where the continuation's tables name it.
#[test]
fn a_block_taken_in_place_by_position_stays_when_the_predecessor_exits() {
    let (mut fixture, target) = running_beside();
    adopt_in_place(&mut fixture, target);

    fixture.pool.close(SERVING);
    fixture.checked();
    let free = &fixture.free_pages[&u32::from(UNITS)];
    assert!(free.contains(&(2 * PAGE)));
    assert!(!free.contains(&PAGE));

    // The block is where the continuation reads it: another of its owners pins the same page.
    let attach = Request::Attach {
        owner: OwnerId(2),
        group: GroupId(0),
    };
    fixture.submit(target, attach);
    let pin = Request::Pin {
        owner: OwnerId(2),
        class: KV,
        at: 0,
        keys: vec![key(7)],
    };
    let id = fixture.submit(target, pin);
    assert_eq!(
        fixture.response(id),
        Some(Completion::Pinned {
            blocks: vec![vec![page(1)]],
            host: 0
        })
    );
}

/// A target that fails before its update commits gives back every block it took in place when
/// its session closes: once the lend ends, the private tail is free and the committed shared block
/// remains cached alone.
#[test]
fn a_target_that_fails_before_its_commit_gives_back_what_it_took_in_place() {
    let (mut fixture, target) = running_beside();
    adopt_in_place(&mut fixture, target);

    fixture.pool.close(2);
    fixture.checked();

    // Ending the lend releases the private tail while the taken shared block stays cached.
    assert!(fixture.pool.give_back(SERVING, OwnerId(1)));
    fixture.checked();
    let free = &fixture.free_pages[&u32::from(UNITS)];
    assert!(free.contains(&(2 * PAGE)));
    assert!(!free.contains(&PAGE));
    // Key 7 stays cached under no owner: a new owner of the serving session pins it.
    fixture.attach(3, GroupId(0));
    assert_eq!(
        fixture.pin(3, 0, &[7]),
        Some(Completion::Pinned {
            blocks: vec![vec![page(1)]],
            host: 0
        })
    );
}

/// A session whose class holds the same content in another encoding (an update that changes only
/// the cache's element type, whose block keys are equal) neither lists nor pins the block the
/// serving session's encoding wrote: its kernels would read those bytes as its own layout.
#[test]
fn a_session_of_another_encoding_neither_lists_nor_pins_a_block_written_in_the_serving_one() {
    let mut fixture = paged_fixture();
    fixture.attach(1, GroupId(0));
    assert_eq!(fixture.allocate(1, 0, 1), [1]);
    assert_eq!(
        fixture.commit(1, 0, 7, Vec::new()),
        Some(Completion::Committed)
    );

    let mut layout = paged_layout(vec![stated(0, "process a", 1, vec![vec![0], vec![3]])]);
    layout.epoch = 2;
    layout.classes[0].encoding = [9; 32];
    fixture.pool.admit(2, &layout).unwrap();
    let target = (2, 0);
    let attach = Request::Attach {
        owner: OwnerId(1),
        group: GroupId(0),
    };
    fixture.submit(target, attach);

    let listed = fixture.submit(target, Request::List);
    let Some(Completion::Listing { keys }) = fixture.response(listed) else {
        panic!("a list responds with the listing")
    };
    assert!(
        keys.iter()
            .all(|listed| listed.0 != key(7) || listed.4 == 0),
        "the target's group is listed as holding a block of another encoding: {keys:?}"
    );

    let pin = Request::Pin {
        owner: OwnerId(1),
        class: KV,
        at: 0,
        keys: vec![key(7)],
    };
    let id = fixture.submit(target, pin);
    assert_eq!(
        fixture.response(id),
        Some(Completion::Pinned {
            blocks: Vec::new(),
            host: 0
        })
    );
}

/// A session of another encoding takes none of a lent owner's committed blocks: it reads none of
/// them in place, and its continuation imports every position.
#[test]
fn a_session_of_another_encoding_takes_no_block_of_a_lent_owner() {
    let mut fixture = paged_fixture();
    fixture.attach(1, GroupId(0));
    assert_eq!(fixture.allocate(1, 0, 1), [1]);
    assert_eq!(
        fixture.commit(1, 0, 7, Vec::new()),
        Some(Completion::Committed)
    );
    let lend = Request::Lend {
        owner: OwnerId(1),
        lease: 100,
        after: Vec::new(),
    };
    let lent = fixture.submit(QUEUE, lend);
    assert_eq!(fixture.response(lent), Some(Completion::Done));

    let mut layout = paged_layout(vec![stated(0, "process a", 1, vec![vec![0], vec![3]])]);
    layout.epoch = 2;
    layout.classes[0].encoding = [9; 32];
    fixture.pool.admit(2, &layout).unwrap();
    let target = (2, 0);
    fixture.submit(
        target,
        Request::Attach {
            owner: OwnerId(1),
            group: GroupId(0),
        },
    );
    let take = Request::Take {
        owner: OwnerId(1),
        session: SERVING,
        lent: OwnerId(1),
        class: KV,
        at: 0,
        count: 1,
    };
    let id = fixture.submit(target, take);
    assert_eq!(
        fixture.response(id),
        Some(Completion::Taken { blocks: Vec::new() })
    );
}

/// A session pins no block a page of which another queue pair's workers move: their tables alone
/// are repointed at the move's end. The pin stops short of it, as at a key no device copy serves,
/// and once the move ended it pins the block at its new page.
#[test]
fn a_session_pins_no_page_another_queue_pair_moves() {
    let mut fixture = paged_fixture();
    fixture.attach(1, GroupId(0));
    assert_eq!(fixture.allocate(1, 0, 1), [1]);
    assert_eq!(
        fixture.commit(1, 0, 7, Vec::new()),
        Some(Completion::Committed)
    );
    admit_beside(&mut fixture, 2, 2).unwrap();
    let target = (2, 0);
    let attach = Request::Attach {
        owner: OwnerId(1),
        group: GroupId(0),
    };
    fixture.submit(target, attach);

    // The serving allocator moves the page of key 7 to page 4.
    fixture.pool.advance(SERVING, GroupId(0), 1);
    let Some(Output::Migrate(question)) = fixture.pool.next_asked() else {
        panic!("a batch's end asks the lessee for its moves")
    };
    let moves = vec![(page(1), Location::Page(page(4)))];
    crate::machine::Machine::take(&mut fixture.pool, question.answer(moves));
    let Some(Output::Move(moving)) = fixture.pool.next_asked() else {
        panic!("the ledger accepts the move")
    };
    let free = fixture.free_pages.get_mut(&u32::from(UNITS)).unwrap();
    assert!(free.remove(&(4 * PAGE)));

    let pin = Request::Pin {
        owner: OwnerId(1),
        class: KV,
        at: 0,
        keys: vec![key(7)],
    };
    let id = fixture.submit(target, pin.clone());
    assert_eq!(
        fixture.response(id),
        Some(Completion::Pinned {
            blocks: Vec::new(),
            host: 0
        })
    );

    // The serving workers end the move: the target pins the block at its new page.
    crate::machine::Machine::take(
        &mut fixture.pool,
        moving.finished(true, vec![(GroupId(0), 1)]),
    );
    fixture.checked();
    let id = fixture.submit(target, pin);
    assert_eq!(
        fixture.response(id),
        Some(Completion::Pinned {
            blocks: vec![vec![page(4)]],
            host: 0
        })
    );
}

/// A lease covers a ledger whole: a scheduler whose arenas one ledger holds together with arenas
/// no ledger holds is refused at its admission, and so is a lease the session cannot map.
#[test]
fn a_scheduler_whose_arenas_are_not_one_ledger_s_is_refused() {
    let mut fixture = paged_fixture();
    let mut layout = paged_layout(vec![stated(0, "process a", 1, vec![vec![0], vec![3]])]);
    layout.epoch = 2;
    // A second group of the scheduler takes its KV pages in an arena of its own.
    let mut kv = layout.regions[0].clone();
    kv.name = "units b".into();
    layout.regions.push(kv);
    let other = layout.regions.len() as u8 - 1;
    layout
        .groups
        .push(stated(1, "process b", 2, vec![vec![other], vec![4]]));
    layout.schedulers = vec![vec![GroupId(0), GroupId(1)]];
    assert_eq!(
        fixture.pool.admit(2, &layout).map(|_| ()),
        Err("the arenas of a scheduler are not the arenas of one ledger".to_owned())
    );

    // A queue pair that holds the lease of a ledger of its own takes no other ledger's.
    let mut own = paged_layout(vec![stated(0, "process b", 1, vec![vec![0], vec![4]])]);
    own.epoch = 3;
    own.regions[0].name = "units c".into();
    fixture.pool.admit(3, &own).unwrap();
    let id = fixture.submit(
        (3, 0),
        Request::Lease {
            arena: u32::from(UNITS),
        },
    );
    assert_eq!(
        fixture.response(id),
        Some(Completion::Refused {
            cause: Cause::Class
        })
    );
}

/// A group of [`processes`]' layout.
fn stated(id: u8, memory: &str, slots: u8, regions: Vec<Vec<u8>>) -> crate::storage::Group {
    crate::storage::Group {
        id: GroupId(id),
        memory: memory.into(),
        slots,
        regions,
        receives: Vec::new(),
        parts: Vec::new(),
    }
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
        tier: Medium::Host,
        reservation: None,
    };
    // The parts each copy writes, a bit per part of the storing group in the order it states
    // them.
    let copy = |group, parts| Completion::Copy {
        group,
        keys: vec![key(7)],
        from: vec![page(unit)],
        to: vec![run(HOST, 0, 1)],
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
fn duplicate_keys_in_store_or_load_never_schedule_overlapping_fill_copies() {
    // Store fill: repeating the same key in one Store must fill the host block once, not twice.
    let mut fixture = Fixture::with_parts(PART, PART | OTHER_PART);
    fixture.attach(1, PREFILL);
    let unit = fixture.allocate(1, 0, 1)[0];
    fixture.commit(1, 0, 7, Vec::new());
    let crossing = fixture.submit(QUEUE, replicate(1, KV, 0, UNITS, DECODE, Vec::new()));
    fixture.pool.ended((QUEUE, crossing), true);
    fixture.checked();

    let first = fixture.submit(
        QUEUE,
        Request::Store {
            group: PREFILL,
            keys: vec![key(7)],
            tier: Medium::Host,
            reservation: None,
        },
    );
    fixture.finish(first, true);

    let dup_store = fixture.submit(
        QUEUE,
        Request::Store {
            group: DECODE,
            keys: vec![key(7), key(7)],
            tier: Medium::Host,
            reservation: None,
        },
    );
    assert_eq!(
        fixture.response(dup_store),
        Some(Completion::Copy {
            group: DECODE,
            keys: vec![key(7)],
            from: vec![page(unit)],
            to: vec![run(HOST, 0, 1)],
            encodings: None,
            parts: vec![0b10],
        }),
    );
    fixture.checked();
    fixture.finish(dup_store, true);

    // Load fill: repeating the same key in one Load must not schedule two fill copies into the
    // same device block.
    let mut load_fix = Fixture::with_parts(PART, PART);
    load_fix.attach(1, PREFILL);
    let u2 = load_fix.allocate(1, 0, 1)[0];
    load_fix.commit(1, 0, 9, Vec::new());
    let s2 = load_fix.submit(
        QUEUE,
        Request::Store {
            group: PREFILL,
            keys: vec![key(9)],
            tier: Medium::Host,
            reservation: None,
        },
    );
    load_fix.finish(s2, true);
    load_fix.attach(2, DECODE);
    let dup_load = load_fix.submit(
        QUEUE,
        Request::Load {
            owner: OwnerId(2),
            class: KV,
            at: 0,
            keys: vec![key(9), key(9)],
        },
    );
    assert_eq!(
        load_fix.response(dup_load),
        Some(Completion::Copy {
            group: DECODE,
            keys: vec![key(9)],
            from: vec![run(HOST, 0, 1)],
            to: vec![page(u2)],
            encodings: None,
            parts: Vec::new(),
        }),
    );
    load_fix.checked();
    load_fix.finish(dup_load, true);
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
            tier: Medium::Host,
            reservation: None,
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

/// Each region an admission states takes a number of its own, a region stated with no unit yet
/// (a KV region stated before its memory exists) among them; a region's number goes to a new
/// region only once the region closed with the last session that named it, and a closed region
/// a later session states again by its name opens again under its number.
#[test]
fn a_region_number_is_reused_only_once_its_region_closed() {
    use crate::storage::Region;

    let empty = |name: &str| Region {
        name: name.into(),
        tier: Medium::Device,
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
        let open = crate::storage::Open {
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
        pool: paged_processes(groups),
        number: 0,
        pending: Vec::new(),
        free_pages: [(u32::from(UNITS), (1..=4).map(|page| page * PAGE).collect())].into(),
        groups: BTreeMap::new(),
        follow_outputs: Vec::new(),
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
    let over_one_memory = |ids: std::ops::Range<u8>| -> Vec<crate::storage::Group> {
        ids.map(|id| stated(id, "gpu", 1, vec![vec![0]])).collect()
    };
    let mut fixture = Fixture {
        pool: paged_processes(over_one_memory(0..GROUPS)),
        number: 0,
        pending: Vec::new(),
        free_pages: [(u32::from(UNITS), (1..=4).map(|page| page * PAGE).collect())].into(),
        groups: BTreeMap::new(),
        follow_outputs: Vec::new(),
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

/// The fixture's session with one host copy of each key of `names` in the host KV region, each
/// key's device block cached without a pin.
fn host_copies(names: &[u8]) -> Fixture {
    let mut fixture = Fixture::new();
    for (owner, name) in (1..).zip(names) {
        fixture.cached(owner, *name);
        let store = fixture.submit(
            QUEUE,
            Request::Store {
                group: PREFILL,
                keys: vec![key(*name)],
                tier: Medium::Host,
                reservation: None,
            },
        );
        fixture.finish(store, true);
    }
    fixture
}

/// The keys the pool holds host copies of.
fn host_keys(pool: &BufferPool) -> usize {
    cached_keys(pool).1.len()
}

/// A host region retires only once no session names it: its copies leave the cache, its units
/// leave the region, and nothing holds the region any more.
#[test]
fn a_host_region_no_session_names_retires_with_its_copies() {
    let mut fixture = host_copies(&[7, 8]);
    assert_eq!(host_keys(&fixture.pool), 2);

    // The serving session names the region: it stays as it is.
    assert!(!fixture.pool.retire_region(HOST));
    assert!(!fixture.pool.retired(HOST));
    assert_eq!(host_keys(&fixture.pool), 2);

    // Once the session ended the region retires at once: only the cache held its copies.
    fixture.pool.end(SERVING);
    fixture.checked();
    assert!(fixture.pool.retire_region(HOST));
    fixture.checked();
    assert!(fixture.pool.retired(HOST));
    assert_eq!(host_keys(&fixture.pool), 0);

    // A device region is no host region to retire.
    assert!(!fixture.pool.retire_region(UNITS));
}

/// A closed region drains: a copy something besides the cache held when the region closed leaves
/// the cache once that holder lets go, and the units its block held leave the region, which is
/// then retired. Before, the units went back to the closed region's free units and the copy
/// stayed cached, so the region was never retired and its memory never returned.
#[test]
fn a_closed_region_drains_once_the_holders_of_its_blocks_let_go() {
    let mut fixture = host_copies(&[7]);
    assert_eq!(fixture.pool.hold(9, &[key(7)]).len(), 1);
    fixture.pool.end(SERVING);
    fixture.checked();

    // The hold keeps the copy: the region is closed, and not retired.
    assert!(!fixture.pool.retire_region(HOST));
    fixture.checked();
    assert!(!fixture.pool.retired(HOST));
    assert_eq!(host_keys(&fixture.pool), 1);

    // The hold's release lets go of the block's last holder but the cache, which lets go too.
    assert!(fixture.pool.release_holds(9));
    fixture.checked();
    assert!(fixture.pool.retired(HOST));
    assert_eq!(host_keys(&fixture.pool), 0);
    assert_eq!(
        fixture.pool.free_units(HOST),
        0,
        "no unit stays free in a closed region"
    );
}

/// Re-admitting a client id while a background task from its closed session still runs must not
/// let a reused request number overwrite the live task in `copies` and leak its blocks.
#[test]
fn re_admitting_a_client_while_a_previous_task_runs_does_not_overwrite_its_copies() {
    let mut fixture = Fixture::new();
    let req1 = RequestId(1);
    fixture.pool.take(
        QUEUE,
        req1,
        Request::Prefetch {
            group: PREFILL,
            class: KV,
            units: 0,
            keys: vec![key(7)],
            deadline: 500,
        },
    );
    assert_eq!(fixture.pool.next_started(), Some((QUEUE, req1)));
    fixture.checked();

    // Closing the session keeps the running tier task in `copies` (R9) while clearing `numbers`.
    fixture.pool.close(SERVING);
    assert_eq!(fixture.pool.next_stopped(), Some((QUEUE, req1)));
    fixture.checked();

    // Re-opening the same client id and reusing `RequestId(1)` must refuse cleanly instead of
    // overwriting `(QUEUE, req1)` in `copies` and leaking the previous task's host block.
    fixture.pool.open(
        SERVING,
        2,
        false,
        classes(),
        vec![(
            PREFILL,
            group(
                0,
                1,
                vec![vec![UNITS], Vec::new(), vec![5, 6], vec![5]],
                PART,
            ),
        )],
    );
    fixture.pool.take(
        QUEUE,
        req1,
        Request::Prefetch {
            group: PREFILL,
            class: KV,
            units: 0,
            keys: vec![key(8)],
            deadline: 500,
        },
    );
    assert_eq!(
        fixture.pool.next_completion(),
        Some((
            QUEUE,
            req1,
            Completion::Refused {
                cause: Cause::Request
            }
        ))
    );
    fixture.checked();

    // Ending the surviving task reclaims its host block cleanly.
    fixture.pool.ended((QUEUE, req1), false);
    fixture.checked();
}

/// Restoring an image that holds a live block with zero holders across all holder tables must fail
/// instead of fabricating a synthetic reference count and violating `safe_inv`.
#[test]
fn from_snapshot_rejects_a_snapshot_with_an_unheld_block() {
    let mut fixture = Fixture::new();
    fixture.cached(1, 7);
    let mut snapshot = fixture
        .pool
        .snapshot()
        .expect("pool produces a valid snapshot");
    assert!(!snapshot.blocks.is_empty());
    // Clear the cache entry holding the cached device block so block 0 has zero holders.
    snapshot.cache.clear();
    let err = match BufferPool::from_snapshot(snapshot) {
        Ok(_) => panic!("unheld block must be rejected"),
        Err(msg) => msg,
    };
    assert!(
        err.contains("no holder"),
        "expected unheld-block rejection, got: {err}"
    );
}

/// Attaching a temporary host region to a session opened without a host tier enables `Store` and
/// `Load`, shares cached host copies with a second same-layout session that attaches the same
/// region, keeps the region alive when the first session detaches, and retires it once the last
/// naming session detaches.
#[test]
fn attach_and_detach_host_region_shares_copies_across_sessions_and_retires_on_last_detach() {
    let mut layout_a = paged_layout(vec![stated(0, "process a", 1, vec![vec![0], vec![3]])]);
    // Strip the steady-state host tier (`host_tier = false`): host region is index 5 (last).
    layout_a.regions.pop();
    layout_a.classes[0].host = None;
    layout_a.groups[0].parts.clear();
    let mut layout_b = layout_a.clone();
    layout_b.epoch = 2;
    layout_b.trial = true;

    let mut pool = BufferPool::new((1_000, 1_000));
    let _ = pool.admit(SERVING, &layout_a).expect("admit session 1");
    let _ = pool.admit(2, &layout_b).expect("admit session 2");
    let mut fixture = Fixture {
        pool,
        number: 0,
        pending: Vec::new(),
        free_pages: [(u32::from(UNITS), (1..=4).map(|page| page * PAGE).collect())].into(),
        groups: BTreeMap::new(),
        follow_outputs: Vec::new(),
    };
    fixture.cached(1, 42);

    // Store stores nothing before a host region is attached.
    let store_before = fixture.ask(Request::Store {
        group: PREFILL,
        keys: vec![key(42)],
        tier: Medium::Host,
        reservation: None,
    });
    assert_eq!(store_before, Some(Completion::Stored { keys: Vec::new() }));

    // Attach temporary switch host region to session 1.
    let attach = crate::storage::HostAttachment {
        region: crate::storage::Region {
            name: "host kv switch 0".to_owned(),
            tier: Medium::Host,
            space: "host kv switch 0".to_owned(),
            unit_bytes: 64,
            part_bytes: 64,
            reserved: 0,
            units: 16,
            limit: 16,
            segments: Vec::new(),
            memory: String::new(),
        },
        bindings: vec![(KV, 1)],
        parts: vec![(PREFILL, vec![(KV, vec![("host-0".to_owned(), 0)])])],
    };
    let (host_reg, host_units) = fixture
        .pool
        .attach_host(SERVING, &attach)
        .expect("attach host to session 1");
    assert_eq!(host_units, 16);

    // Store succeeds now that the host region is attached.
    let copy_req = fixture.submit(
        QUEUE,
        Request::Store {
            group: PREFILL,
            keys: vec![key(42)],
            tier: Medium::Host,
            reservation: None,
        },
    );
    fixture.finish(copy_req, true);
    assert_eq!(host_keys(&fixture.pool), 1);

    // Session 2 (same layout) attaches the same switch host region and gets the same number.
    let (host_reg_2, _) = fixture
        .pool
        .attach_host(2, &attach)
        .expect("attach host to session 2");
    assert_eq!(host_reg_2, host_reg);

    // Detaching session 1 keeps the region alive while session 2 still names it.
    assert_eq!(fixture.pool.detach_host(SERVING, host_reg), (false, false));
    assert!(!fixture.pool.retired(host_reg));
    assert_eq!(host_keys(&fixture.pool), 1);

    // Detaching session 2 makes the region unnamed and retires it immediately.
    assert_eq!(fixture.pool.detach_host(2, host_reg), (true, true));
    assert!(fixture.pool.retired(host_reg));
    assert_eq!(host_keys(&fixture.pool), 0);
}

/// Temporary switch-time host-offload blocks stored by a draining epoch must NOT leak into
/// `Request::List` or `Request::Pin` (`host` count) of sessions that have no host tier attached or
/// that bind a distinct host region on the same host memory part.
#[test]
fn switch_host_blocks_are_hidden_from_unattached_and_distinct_region_sessions() {
    let mut layout_a = paged_layout(vec![stated(0, "process a", 1, vec![vec![0], vec![3]])]);
    layout_a.regions.pop();
    layout_a.classes[0].host = None;
    layout_a.groups[0].parts.clear();

    // Session 2: unattached (no host tier) on a distinct device arena (cross-layout target).
    let mut layout_b = layout_a.clone();
    layout_b.epoch = 2;
    layout_b.regions[0].name = "units-b".to_owned();
    layout_b.regions[0].space = "units-b".to_owned();

    // Session 3: binds a distinct switch host region on the same `("host-0", 0)` host part.
    let mut layout_c = layout_a.clone();
    layout_c.epoch = 3;
    layout_c.regions[0].name = "units-c".to_owned();
    layout_c.regions[0].space = "units-c".to_owned();

    let mut pool = BufferPool::new((1_000, 1_000));
    let _ = pool.admit(SERVING, &layout_a).expect("admit session 1");
    let _ = pool.admit(2, &layout_b).expect("admit session 2");
    let _ = pool.admit(3, &layout_c).expect("admit session 3");
    let mut fixture = Fixture {
        pool,
        number: 0,
        pending: Vec::new(),
        free_pages: [(u32::from(UNITS), (1..=4).map(|page| page * PAGE).collect())].into(),
        groups: BTreeMap::new(),
        follow_outputs: Vec::new(),
    };
    fixture.cached(1, 42);

    let attach_a = crate::storage::HostAttachment {
        region: crate::storage::Region {
            name: "host kv switch a".to_owned(),
            tier: Medium::Host,
            space: "host kv switch a".to_owned(),
            unit_bytes: 64,
            part_bytes: 64,
            reserved: 0,
            units: 16,
            limit: 16,
            segments: Vec::new(),
            memory: String::new(),
        },
        bindings: vec![(KV, 1)],
        parts: vec![(PREFILL, vec![(KV, vec![("host-0".to_owned(), 0)])])],
    };
    let _ = fixture
        .pool
        .attach_host(SERVING, &attach_a)
        .expect("attach host A");

    let mut attach_c = attach_a.clone();
    attach_c.region.name = "host kv switch c".to_owned();
    attach_c.region.space = "host kv switch c".to_owned();
    let _ = fixture
        .pool
        .attach_host(3, &attach_c)
        .expect("attach host C");

    // Store key(42) to session 1's switch host region and evict its device copy so it is host-only.
    let copy_req = fixture.submit(
        QUEUE,
        Request::Store {
            group: PREFILL,
            keys: vec![key(42)],
            tier: Medium::Host,
            reservation: None,
        },
    );
    fixture.finish(copy_req, true);
    assert_eq!(
        fixture.ask(Request::Evict {
            keys: vec![key(42)]
        }),
        Some(Completion::Evicted {
            keys: vec![key(42)]
        })
    );

    // Session 1 still sees its own loadable host block (`tiers = 0b010, hosts = 0b01`).
    assert_eq!(fixture.listing(), [(key(42), KV, 64, 0b010, 0, 0b01)]);

    // Session 2 (no host tier attached) must receive an EMPTY listing (zero host-offload leakage).
    let list_b = fixture.submit((2, 0), Request::List);
    assert_eq!(
        fixture.response(list_b),
        Some(Completion::Listing { keys: Vec::new() })
    );

    // Session 3 (distinct host region on the same host part) must ALSO receive an EMPTY listing.
    let list_c = fixture.submit((3, 0), Request::List);
    assert_eq!(
        fixture.response(list_c),
        Some(Completion::Listing { keys: Vec::new() })
    );
}

/// A session attached to a switch host region of one unit a block with no steady-state host tier,
/// with device copies of `names` cached (each by an owner of its own), and the host region's
/// number.
fn switch_host_with(units: u32, names: &[u8]) -> (Fixture, u8) {
    let mut layout = paged_layout(vec![stated(0, "process a", 1, vec![vec![0], vec![3]])]);
    layout.regions.pop();
    layout.classes[0].host = None;
    layout.groups[0].parts.clear();
    let mut pool = BufferPool::new((1_000, 1_000));
    let _ = pool.admit(SERVING, &layout).expect("admit the session");
    let mut fixture = Fixture {
        pool,
        number: 0,
        pending: Vec::new(),
        free_pages: [(u32::from(UNITS), (1..=4).map(|page| page * PAGE).collect())].into(),
        groups: BTreeMap::new(),
        follow_outputs: Vec::new(),
    };
    for &name in names {
        fixture.cached(u64::from(name), name);
    }
    let attach = crate::storage::HostAttachment {
        region: crate::storage::Region {
            name: "host kv switch 0".to_owned(),
            tier: Medium::Host,
            space: "host kv switch 0".to_owned(),
            unit_bytes: 64,
            part_bytes: 64,
            reserved: 0,
            units,
            limit: 16,
            segments: Vec::new(),
            memory: String::new(),
        },
        bindings: vec![(KV, 1)],
        parts: vec![(PREFILL, vec![(KV, vec![("host-0".to_owned(), 0)])])],
    };
    let (region, granted) = fixture
        .pool
        .attach_host(SERVING, &attach)
        .expect("attach the switch host region");
    assert_eq!(granted, units);
    (fixture, region)
}

/// A host store of the session: `Some(copy)` when the pool answered with a copy (finished here),
/// otherwise the completion it answered with at once.
fn host_store(fixture: &mut Fixture, name: u8, reservation: Option<u64>) -> Option<Completion> {
    let id = fixture.submit(
        QUEUE,
        Request::Store {
            group: PREFILL,
            keys: vec![key(name)],
            tier: Medium::Host,
            reservation,
        },
    );
    match fixture.response(id) {
        Some(Completion::Copy { .. }) => fixture.finish(id, true),
        other => other,
    }
}

/// A reservation holds its units against every store that names none: a store without a
/// reservation finds the reserved units taken and answers `Shortage`, while the reserved store
/// takes them whatever was stored meanwhile. A reservation the free units cannot hold whole is
/// refused with the units they hold, and the end of a reservation returns what it still holds.
#[test]
fn a_reservation_keeps_its_units_from_stores_without_one() {
    let (mut fixture, region) = switch_host_with(2, &[41, 42, 43]);

    let reservation = match fixture.pool.reserve_host(SERVING, region, 1) {
        Ok(Reserved::Granted(number)) => number,
        other => panic!("one of two free units is reservable, got {other:?}"),
    };
    assert_eq!(
        fixture.pool.reserve_host(SERVING, region, 2),
        Ok(Reserved::Short(1))
    );
    fixture.checked();

    // The one unreserved unit holds one store; the next store without a reservation is short.
    assert!(matches!(
        host_store(&mut fixture, 41, None),
        Some(Completion::Stored { .. })
    ));
    assert!(matches!(
        host_store(&mut fixture, 42, None),
        Some(Completion::Shortage { .. })
    ));
    // The reserved unit is still there for the store that names the reservation.
    assert!(matches!(
        host_store(&mut fixture, 42, Some(reservation)),
        Some(Completion::Stored { .. })
    ));
    assert_eq!(host_keys(&fixture.pool), 2);
    // Its units are used up: a further reserved store is short like any other.
    assert!(matches!(
        host_store(&mut fixture, 43, Some(reservation)),
        Some(Completion::Shortage { .. })
    ));
    assert_eq!(fixture.pool.end_reservation(SERVING, reservation), Some(0));
    assert_eq!(fixture.pool.end_reservation(SERVING, reservation), None);
    fixture.checked();
}

/// The units a reservation still holds return to every store at its end, and when its session
/// lets go of the region; a reservation names a region a class of the session binds.
#[test]
fn a_reservation_ends_with_its_holder() {
    let (mut fixture, region) = switch_host_with(2, &[41, 42]);
    let reservation = match fixture.pool.reserve_host(SERVING, region, 2) {
        Ok(Reserved::Granted(number)) => number,
        other => panic!("both free units are reservable, got {other:?}"),
    };
    assert!(matches!(
        host_store(&mut fixture, 41, None),
        Some(Completion::Shortage { .. })
    ));
    assert_eq!(fixture.pool.end_reservation(SERVING, reservation), Some(2));
    assert!(matches!(
        host_store(&mut fixture, 41, None),
        Some(Completion::Stored { .. })
    ));

    let again = match fixture.pool.reserve_host(SERVING, region, 1) {
        Ok(Reserved::Granted(number)) => number,
        other => panic!("the last free unit is reservable, got {other:?}"),
    };
    assert_ne!(again, reservation, "no two reservations share a number");
    assert!(fixture.pool.reserve_host(SERVING, UNITS, 1).is_err());
    let _ = fixture.pool.detach_host(SERVING, region);
    assert_eq!(fixture.pool.end_reservation(SERVING, again), None);
    fixture.checked();
}

/// A later reclaim of the same session reserves in a switch host region whose units an earlier
/// reclaim's stores still hold: the pool answers only the free units left past them, so the
/// Storage Server grows the region by exactly the units the later tail lacks.
#[test]
fn a_reservation_after_stores_counts_only_the_free_units_left() {
    let (mut fixture, region) = switch_host_with(3, &[41, 42, 43]);
    let first = match fixture.pool.reserve_host(SERVING, region, 2) {
        Ok(Reserved::Granted(number)) => number,
        other => panic!("two of the three free units are reservable, got {other:?}"),
    };
    for name in [41, 42] {
        assert!(matches!(
            host_store(&mut fixture, name, Some(first)),
            Some(Completion::Stored { .. })
        ));
    }
    assert_eq!(fixture.pool.end_reservation(SERVING, first), Some(0));
    assert_eq!(
        fixture.pool.reserve_host(SERVING, region, 2),
        Ok(Reserved::Short(1)),
        "the two stored blocks hold their units: one free unit is left"
    );
    fixture.checked();
}

/// An image of a format before reservations cannot state a pool whose host region holds one,
/// and states the pool once the reservation ended, leaving the count of reservations out; the
/// newest format states the reservation, which a restored pool holds.
#[test]
fn an_older_image_format_waits_for_reservations_to_end() {
    let (mut fixture, region) = switch_host_with(2, &[41, 42]);
    let reservation = match fixture.pool.reserve_host(SERVING, region, 1) {
        Ok(Reserved::Granted(number)) => number,
        other => panic!("a free unit is reservable, got {other:?}"),
    };
    let mut newest = fixture.pool.snapshot().unwrap();
    let restored = crate::buffer_pool::BufferPool::from_snapshot(newest.clone()).unwrap();
    assert_eq!(
        restored.topology.regions[usize::from(region)].reserved_units(),
        1,
        "the newest format states the reservation"
    );
    assert!(newest.express(crate::buffer_pool::FORMATS.newest()).is_ok());
    // The format before the one that states reservations.
    let before = crate::buffer_pool::image::HOST_RESERVATIONS - 1;
    let mut older = fixture.pool.snapshot().unwrap();
    assert!(
        older.express(before).is_err(),
        "an older format cannot state a held reservation"
    );

    assert_eq!(fixture.pool.end_reservation(SERVING, reservation), Some(1));
    let mut older = fixture.pool.snapshot().unwrap();
    assert!(older.express(before).is_ok());
    assert_eq!(older.issued, None, "the count of reservations is left out");
    fixture.checked();
}

/// A host copy the cache alone holds leaves at `EvictHost` from the only session naming its
/// region, and its unit takes the next store.
#[test]
fn evict_host_returns_the_unit_of_a_forgotten_copy() {
    let (mut fixture, _region) = switch_host_with(1, &[41, 42]);
    assert!(matches!(
        host_store(&mut fixture, 41, None),
        Some(Completion::Stored { .. })
    ));
    assert!(matches!(
        host_store(&mut fixture, 42, None),
        Some(Completion::Shortage { .. })
    ));
    assert_eq!(
        fixture.ask(Request::EvictHost {
            keys: vec![key(41), key(42)]
        }),
        Some(Completion::Evicted {
            keys: vec![key(41)]
        })
    );
    assert_eq!(host_keys(&fixture.pool), 0);
    assert!(matches!(
        host_store(&mut fixture, 42, None),
        Some(Completion::Stored { .. })
    ));
    fixture.checked();
}

/// Regression for full permanent `host_tier = true` eviction during an `epoch` hot-update:
/// when a successor epoch's session is already open naming the same permanent host region,
/// `Request::EvictHost` from the predecessor session MUST still evict unheld (`refs == 1`) host
/// copies so `reserve_host` and steady-state LRU stores recover free units, while an unrelated
/// session that does not name that host region cannot evict from it.
#[test]
fn evict_host_returns_unit_when_sibling_epoch_names_same_permanent_host_region() {
    let mut layout = paged_layout(vec![stated(0, "process a", 1, vec![vec![0], vec![3]])]);
    let host_idx = layout.regions.len() - 1;
    layout.regions[host_idx].units = 1;
    layout.regions[host_idx].limit = 1;

    let mut sibling = layout.clone();
    sibling.epoch = 2;

    let mut unrelated = layout.clone();
    unrelated.epoch = 3;
    unrelated.regions.pop();
    unrelated.classes[0].host = None;
    unrelated.groups[0].parts.clear();

    let mut pool = BufferPool::new((1_000, 1_000));
    let opened = pool.admit(SERVING, &layout).expect("admit epoch 1");
    let host_region = opened[host_idx].0;
    let _ = pool.admit(2, &sibling).expect("admit sibling epoch 2");
    let _ = pool.admit(3, &unrelated).expect("admit unrelated epoch 3");

    let mut fixture = Fixture {
        pool,
        number: 0,
        pending: Vec::new(),
        free_pages: [(u32::from(UNITS), (1..=4).map(|page| page * PAGE).collect())].into(),
        groups: BTreeMap::new(),
        follow_outputs: Vec::new(),
    };
    for name in [41u8, 42u8] {
        fixture.cached(u64::from(name), name);
    }

    // Fill the 1-unit permanent host region from epoch 1; reservation is now short.
    assert!(matches!(
        host_store(&mut fixture, 41, None),
        Some(Completion::Stored { .. })
    ));
    assert_eq!(
        fixture.pool.reserve_host(SERVING, host_region, 1),
        Ok(Reserved::Short(0))
    );

    // An unrelated session that does not name `host_region` cannot evict its copies.
    let id = fixture.submit(
        (3, 0),
        Request::EvictHost {
            keys: vec![key(41)],
        },
    );
    assert_eq!(
        fixture.response(id),
        Some(Completion::Evicted { keys: Vec::new() })
    );
    assert_eq!(host_keys(&fixture.pool), 1);

    // Epoch 1 (which names `host_region` alongside sibling epoch 2) MUST evict unheld block 41,
    // immediately freeing its unit for `reserve_host` and block 42's handover store.
    assert_eq!(
        fixture.ask(Request::EvictHost {
            keys: vec![key(41)]
        }),
        Some(Completion::Evicted {
            keys: vec![key(41)]
        })
    );
    assert_eq!(host_keys(&fixture.pool), 0);
    let reservation = match fixture.pool.reserve_host(SERVING, host_region, 1) {
        Ok(Reserved::Granted(number)) => number,
        other => panic!("freed permanent host unit must be reservable, got {other:?}"),
    };
    assert!(matches!(
        host_store(&mut fixture, 42, Some(reservation)),
        Some(Completion::Stored { .. })
    ));
    assert_eq!(fixture.pool.end_reservation(SERVING, reservation), Some(0));
    fixture.checked();
}

/// Attaching a host region must never overwrite a steady-state host tier already bound on a class.
#[test]
fn attach_host_refuses_to_overwrite_existing_steady_state_host_tier() {
    let mut fixture = Fixture::new();
    let other = crate::storage::HostAttachment {
        region: crate::storage::Region {
            name: "host kv temporary".to_owned(),
            tier: Medium::Host,
            space: "host kv temporary".to_owned(),
            unit_bytes: 64,
            part_bytes: 64,
            reserved: 0,
            units: 8,
            limit: 8,
            segments: Vec::new(),
            memory: String::new(),
        },
        bindings: vec![(KV, 1)],
        parts: vec![(PREFILL, vec![(KV, vec![("host-0".to_owned(), 0)])])],
    };
    let err = fixture
        .pool
        .attach_host(SERVING, &other)
        .expect_err("steady-state host tier must not be overwritten");
    assert!(
        err.contains("already names another host region"),
        "unexpected error: {err}"
    );
}

/// A context class naming two device regions (`[arena_rw, arena_ro]`) opens both arenas inside one
/// scheduler ledger, exposes `arena_rw` via `region()` and `arena_ro` via `immutable_region()`,
/// and allows `Lease` and `Resize` on both regions independently without rewriting allocators.
#[test]
fn dual_arena_context_class_opens_both_regions_in_one_ledger_and_resizes_independently() {
    let mut layout = paged_layout(vec![stated(0, "process a", 1, vec![vec![0], vec![3]])]);
    let mut ro = layout.regions[0].clone();
    ro.name = "kv-ro".into();
    ro.space = "kv-ro".into();
    ro.reserved = 0;
    ro.units = 5;
    ro.limit = 5;
    let ro_idx = layout.regions.len() as u8;
    layout.regions.push(ro);
    layout.groups[0].regions[0].push(ro_idx);

    let mut pool = BufferPool::new((1000, 1000));
    let opened = pool
        .admit(SERVING, &layout)
        .expect("dual-arena context class admits cleanly");
    assert_eq!(opened.len(), layout.regions.len());
    let rw_num = opened[0].0;
    let ro_num = opened[usize::from(ro_idx)].0;
    assert_eq!(pool.workload.region(SERVING, GroupId(0), 0), Ok(rw_num));
    assert_eq!(
        pool.workload.immutable_region(SERVING, GroupId(0), 0),
        Some(ro_num)
    );

    // Both arenas belong to the same ledger and accept independent Resize bounds (e.g. dynamic
    // 2 MiB physical segment migration between arena_ro and arena_rw).
    let q = (SERVING, 0);
    pool.take(
        q,
        RequestId(1),
        Request::Lease {
            arena: u32::from(rw_num),
        },
    );
    assert_eq!(
        pool.next_completion(),
        Some((q, RequestId(1), Completion::Done))
    );

    let ro_bytes = 3 * PAGE;
    pool.take(
        q,
        RequestId(2),
        Request::SetTarget {
            arena: u32::from(ro_num),
            bytes: ro_bytes,
        },
    );
    assert_eq!(
        pool.next_completion(),
        Some((q, RequestId(2), Completion::Resized { bytes: ro_bytes }))
    );

    let rw_bytes = 2 * PAGE;
    pool.take(
        q,
        RequestId(3),
        Request::SetTarget {
            arena: u32::from(rw_num),
            bytes: rw_bytes,
        },
    );
    assert_eq!(
        pool.next_completion(),
        Some((q, RequestId(3), Completion::Resized { bytes: rw_bytes }))
    );
}

/// Drains `Output::Fixed` notifications and returns the next `Output::Allocate` upcall, if any.
fn next_allocate(pool: &mut BufferPool) -> Option<crate::buffer_pool::Allocate> {
    while let Some(out) = pool.next_asked() {
        match out {
            Output::Allocate(alloc) => return Some(alloc),
            Output::Fixed { .. } => continue,
            other => panic!("expected Allocate (or Fixed), got {other:?}"),
        }
    }
    None
}

/// Builds a dual-arena (`[rw, ro]`) paged pool where `rw` is epoch-private and unsegmented (its
/// full `total_limit` quota is seeded at `admit` with 0 entries in `BufferPool::segments`) and
/// `ro_initial_units` shared segments are granted to `ro`'s space, returning `(pool, rw_num,
/// ro_num)`.
fn dual_arena_pool(
    rw_initial_units: u32,
    ro_initial_units: u32,
    free_in_rw: u32,
    trial: bool,
) -> (BufferPool, u8, u8) {
    let total_limit = rw_initial_units + ro_initial_units + free_in_rw;
    let mut layout = paged_layout(vec![stated(0, "process a", 1, vec![vec![0], vec![3]])]);
    layout.trial = trial;
    layout.regions[0].reserved = 0;
    layout.regions[0].units = 0;
    layout.regions[0].limit = total_limit;
    let mut ro = layout.regions[0].clone();
    ro.name = "kv-ro".into();
    ro.space = "kv-ro".into();
    ro.reserved = 0;
    ro.units = 0;
    ro.limit = total_limit;
    let ro_idx = layout.regions.len() as u8;
    layout.regions.push(ro);
    layout.groups[0].regions[0].push(ro_idx);

    let mut pool = BufferPool::new((1000, 1000));
    let opened = pool.admit(SERVING, &layout).expect("dual-arena admits");
    let rw_num = opened[0].0;
    let ro_num = opened[usize::from(ro_idx)].0;

    // Dual-arena `kv_rw` is epoch-private and never enters `BufferPool::segments`.
    assert!(pool.segments_of(rw_num).is_empty());
    if ro_initial_units > 0 {
        let segs: Vec<(Segment, u32)> = (0..ro_initial_units)
            .map(|ord| {
                (
                    Segment {
                        epoch: 1,
                        ordinal: 100 + ord,
                    },
                    1,
                )
            })
            .collect();
        pool.grant_segments(ro_num, 0, &segs, None).unwrap();
    }

    let q = (SERVING, 0);
    if rw_initial_units > 0 {
        pool.take(
            q,
            RequestId(1),
            Request::SetTarget {
                arena: u32::from(rw_num),
                bytes: u64::from(rw_initial_units) * PAGE,
            },
        );
        assert_eq!(
            pool.next_completion(),
            Some((
                q,
                RequestId(1),
                Completion::Resized {
                    bytes: u64::from(rw_initial_units) * PAGE,
                }
            ))
        );
    }
    if ro_initial_units > 0 {
        pool.take(
            q,
            RequestId(2),
            Request::SetTarget {
                arena: u32::from(ro_num),
                bytes: u64::from(ro_initial_units) * PAGE,
            },
        );
        assert_eq!(
            pool.next_completion(),
            Some((
                q,
                RequestId(2),
                Completion::Resized {
                    bytes: u64::from(ro_initial_units) * PAGE,
                }
            ))
        );
    }
    (pool, rw_num, ro_num)
}

/// In dual-arena mode (`[rw, ro]`), `Commit` of a non-trial paged block publishes it asynchronously
/// into `ro` via `Move` and frees its source page in `rw`; `Pin` hits from `ro`; `SetTarget(ro)`
/// reclaims published blocks living in `ro` so `ro` shrinks cleanly; and `trial: true` blocks stay
/// isolated in `rw` until `commit_update` promotes and publishes them.
#[test]
fn dual_arena_commit_publishes_to_immutable_frees_mutable_and_isolates_trial() {
    let (mut pool, rw_num, ro_num) = dual_arena_pool(2, 2, 0, false);
    let q = (SERVING, 0);

    pool.take(
        q,
        RequestId(10),
        Request::Attach {
            owner: OwnerId(1),
            group: GroupId(0),
        },
    );
    let _ = pool.next_completion();
    pool.take(
        q,
        RequestId(11),
        Request::Grow {
            group: GroupId(0),
            stamp: 1,
            items: vec![(OwnerId(1), vec![(KV, 1)])],
        },
    );
    let Some(Output::Allocate(alloc_rw)) = pool.next_asked() else {
        panic!("Grow asks allocate in rw");
    };
    assert_eq!(alloc_rw.demands()[0].1.arena, u32::from(rw_num));
    crate::machine::Machine::take(&mut pool, alloc_rw.answer(vec![Some(0)]));
    assert!(matches!(
        pool.next_completion(),
        Some((_, RequestId(11), Completion::Place { .. }))
    ));

    // Commit immediately returns Committed AND asks Allocate in `ro` with `copy_of: Page(rw, 0)`.
    pool.take(
        q,
        RequestId(12),
        Request::Commit {
            owner: OwnerId(1),
            class: KV,
            at: 0,
            key: key(42),
            tokens: 16,
            after: vec![],
        },
    );
    assert_eq!(
        pool.next_completion(),
        Some((q, RequestId(12), Completion::Committed))
    );
    let Some(alloc_ro) = next_allocate(&mut pool) else {
        panic!("Commit triggers publish Allocate targeting ro");
    };
    assert_eq!(alloc_ro.demands().len(), 1);
    assert_eq!(alloc_ro.demands()[0].1.arena, u32::from(ro_num));
    assert_eq!(
        alloc_ro.demands()[0].1.copy_of,
        Some(Location::Page(Page {
            arena: u32::from(rw_num),
            offset: 0,
            bytes: PAGE,
        }))
    );

    // Place into `ro` at offset PAGE (second unit of `ro`), complete Move -> source in `rw` frees.
    crate::machine::Machine::take(&mut pool, alloc_ro.answer(vec![Some(PAGE)]));
    let Some(Output::Move(mv)) = pool.next_asked() else {
        panic!("publish emits Move rw -> ro");
    };
    assert_eq!(mv.page().arena, u32::from(rw_num));
    assert_eq!(
        mv.to(),
        Location::Page(Page {
            arena: u32::from(ro_num),
            offset: PAGE,
            bytes: PAGE,
        })
    );
    crate::machine::Machine::take(&mut pool, mv.finished(true, vec![]));
    let mut freed_rw = false;
    while let Some(out) = pool.next_asked() {
        if let Output::Freed { pages, .. } = out {
            if pages
                == [Page {
                    arena: u32::from(rw_num),
                    offset: 0,
                    bytes: PAGE,
                }]
            {
                freed_rw = true;
            }
        }
    }
    assert!(freed_rw, "source page in rw must be freed after publish");

    // A second owner pinning key(42) receives the published page in `ro`.
    pool.take(
        q,
        RequestId(13),
        Request::Attach {
            owner: OwnerId(2),
            group: GroupId(0),
        },
    );
    let _ = pool.next_completion();
    pool.take(
        q,
        RequestId(14),
        Request::Pin {
            owner: OwnerId(2),
            class: KV,
            at: 0,
            keys: vec![key(42)],
        },
    );
    assert_eq!(
        pool.next_completion(),
        Some((
            q,
            RequestId(14),
            Completion::Pinned {
                blocks: vec![vec![Page {
                    arena: u32::from(ro_num),
                    offset: PAGE,
                    bytes: PAGE,
                }]],
                host: 0,
            }
        ))
    );

    // Detach both owners so only cache holds key(42), then shrink `ro` below offset PAGE:
    // `SetTarget(ro, PAGE)` must find and evict the published block even though `paged.arena == rw`.
    for (rid, owner) in [(15, OwnerId(1)), (16, OwnerId(2))] {
        pool.take(
            q,
            RequestId(rid),
            Request::Detach {
                owner,
                after: vec![],
            },
        );
        let _ = pool.next_completion();
    }
    pool.take(
        q,
        RequestId(17),
        Request::SetTarget {
            arena: u32::from(ro_num),
            bytes: PAGE,
        },
    );
    assert_eq!(
        pool.next_completion(),
        Some((q, RequestId(17), Completion::Resized { bytes: PAGE }))
    );

    // Trial isolation: a trial session's commits do NOT publish into `ro` until `commit_update`.
    let (mut tpool, trw, tro) = dual_arena_pool(2, 2, 0, true);
    tpool.take(
        q,
        RequestId(20),
        Request::Attach {
            owner: OwnerId(1),
            group: GroupId(0),
        },
    );
    let _ = tpool.next_completion();
    tpool.take(
        q,
        RequestId(21),
        Request::Grow {
            group: GroupId(0),
            stamp: 1,
            items: vec![(OwnerId(1), vec![(KV, 1)])],
        },
    );
    let Some(Output::Allocate(alloc_trw)) = tpool.next_asked() else {
        panic!("trial grow asks allocate");
    };
    assert_eq!(alloc_trw.demands()[0].1.arena, u32::from(trw));
    crate::machine::Machine::take(&mut tpool, alloc_trw.answer(vec![Some(0)]));
    let _ = tpool.next_completion();
    tpool.take(
        q,
        RequestId(22),
        Request::Commit {
            owner: OwnerId(1),
            class: KV,
            at: 0,
            key: key(99),
            tokens: 16,
            after: vec![],
        },
    );
    assert_eq!(
        tpool.next_completion(),
        Some((q, RequestId(22), Completion::Committed))
    );
    assert!(
        tpool.next_asked().is_none(),
        "trial commit must stay isolated in rw and not publish to ro"
    );

    // Once the trial commits (`commit_update`), the promoted block publishes into `ro`.
    tpool.commit_update(1);
    let Some(promoted_pub) = next_allocate(&mut tpool) else {
        panic!("commit_update publishes promoted trial block to ro");
    };
    assert_eq!(promoted_pub.demands()[0].1.arena, u32::from(tro));
}

/// When `ro` starts at 0 bytes (Option A lazy pool) or fills up, `Commit` does not fail or trigger
/// `Shortage`; blocks stay safely live in `rw` and automatically publish to `ro` once `ro` grows
/// (`Resize`) or frees pages (`Evict`/`Freed`).
#[test]
fn dual_arena_unpublished_retries_on_resize_and_freed() {
    // 2 units in `rw`, 0 in `ro`, 2 free units in `rw`'s space (total = 4).
    let (mut pool, rw_num, ro_num) = dual_arena_pool(2, 0, 2, false);
    let q = (SERVING, 0);

    pool.take(
        q,
        RequestId(10),
        Request::Attach {
            owner: OwnerId(1),
            group: GroupId(0),
        },
    );
    let _ = pool.next_completion();
    pool.take(
        q,
        RequestId(11),
        Request::Grow {
            group: GroupId(0),
            stamp: 1,
            items: vec![(OwnerId(1), vec![(KV, 2)])],
        },
    );
    let Some(Output::Allocate(a)) = pool.next_asked() else {
        panic!("grow asks allocate");
    };
    crate::machine::Machine::take(&mut pool, a.answer(vec![Some(0), Some(PAGE)]));
    let _ = pool.next_completion();

    // Commit block 0 while `ro` has 0 bytes -> allocator answers `None` -> stays in `rw`, no Shortage.
    pool.take(
        q,
        RequestId(12),
        Request::Commit {
            owner: OwnerId(1),
            class: KV,
            at: 0,
            key: key(1),
            tokens: 16,
            after: vec![],
        },
    );
    assert_eq!(
        pool.next_completion(),
        Some((q, RequestId(12), Completion::Committed))
    );
    let Some(pub0) = next_allocate(&mut pool) else {
        panic!("commit asks publish");
    };
    crate::machine::Machine::take(&mut pool, pub0.answer(vec![None]));
    assert!(pool.next_completion().is_none(), "no Shortage emitted");

    // Growing `ro` by 1 unit (borrowing from `rw`'s free quota!) automatically retries publish 0.
    pool.take(
        q,
        RequestId(13),
        Request::SetTarget {
            arena: u32::from(ro_num),
            bytes: PAGE,
        },
    );
    assert_eq!(
        pool.next_completion(),
        Some((q, RequestId(13), Completion::Resized { bytes: PAGE }))
    );
    let Some(retry0) = next_allocate(&mut pool) else {
        panic!("Resize(ro) retries unpublished block 0");
    };
    assert_eq!(retry0.demands()[0].1.arena, u32::from(ro_num));
    crate::machine::Machine::take(&mut pool, retry0.answer(vec![Some(0)]));
    let Some(Output::Move(mv0)) = pool.next_asked() else {
        panic!("retry0 starts Move");
    };
    crate::machine::Machine::take(&mut pool, mv0.finished(true, vec![]));
    while pool.next_asked().is_some() {}

    // Now `ro` holds 1/1 unit (full). Commit block 1 -> allocator returns None -> queued unpublished.
    pool.take(
        q,
        RequestId(14),
        Request::Commit {
            owner: OwnerId(1),
            class: KV,
            at: 1,
            key: key(2),
            tokens: 16,
            after: vec![],
        },
    );
    assert_eq!(
        pool.next_completion(),
        Some((q, RequestId(14), Completion::Committed))
    );
    let Some(pub1) = next_allocate(&mut pool) else {
        panic!("commit 1 asks publish");
    };
    crate::machine::Machine::take(&mut pool, pub1.answer(vec![None]));

    // Detach owner 1 and evict key(1) from `ro`: Freed in `ro` automatically retries publish 1!
    pool.take(
        q,
        RequestId(15),
        Request::Detach {
            owner: OwnerId(1),
            after: vec![],
        },
    );
    let _ = pool.next_completion();
    pool.take(q, RequestId(16), Request::Evict { keys: vec![key(1)] });
    assert_eq!(
        pool.next_completion(),
        Some((q, RequestId(16), Completion::Evicted { keys: vec![key(1)] }))
    );
    let mut saw_freed_ro = false;
    let mut saw_retry1 = false;
    while let Some(out) = pool.next_asked() {
        match out {
            Output::Freed { pages, .. } if pages[0].arena == u32::from(ro_num) => {
                saw_freed_ro = true;
            }
            Output::Allocate(q_retry)
                if q_retry.demands().len() == 1
                    && q_retry.demands()[0].1.arena == u32::from(ro_num)
                    && q_retry.demands()[0].1.copy_of
                        == Some(Location::Page(Page {
                            arena: u32::from(rw_num),
                            offset: PAGE,
                            bytes: PAGE,
                        })) =>
            {
                saw_retry1 = true;
            }
            _ => {}
        }
    }
    assert!(
        saw_freed_ro && saw_retry1,
        "Freed in ro must retry unpublished block 1"
    );
}

/// Shared physical quota across `[rw, ro]` enforces `units(rw) + units(ro) <= total_granted`
/// across elastic resizes in both directions, persists borrowed ranges through `Snapshot`, and
/// returns exact original byte intervals so every granted segment withdraws cleanly.
#[test]
fn dual_arena_shared_quota_enforces_cap_persists_image_and_conserves_segments() {
    // 2 units granted to `ro`, 4 units granted to `rw` (2 active in `rw`, 2 free in `rw` space).
    let (mut pool, rw_num, ro_num) = dual_arena_pool(2, 2, 2, false);
    let q = (SERVING, 0);

    // Asking `ro` to grow to 6 units is capped at 4 (2 own + 2 free borrowed from `rw`), enforcing
    // `units(rw) + units(ro) = 2 + 4 = 6 <= 6`.
    pool.take(
        q,
        RequestId(10),
        Request::SetTarget {
            arena: u32::from(ro_num),
            bytes: 6 * PAGE,
        },
    );
    assert_eq!(
        pool.next_completion(),
        Some((q, RequestId(10), Completion::Resized { bytes: 4 * PAGE }))
    );

    // Round-trip `Snapshot` with active borrowed ranges, then shrink `ro` down to 1 unit:
    // the 2 borrowed units return to `rw`'s space and 1 own unit returns to `ro`'s space.
    let snap = pool.snapshot().expect("snapshot");
    let (mut pool, _) = BufferPool::resume(snap).expect("resume preserves dual_borrowed");

    pool.take(
        q,
        RequestId(11),
        Request::SetTarget {
            arena: u32::from(ro_num),
            bytes: PAGE,
        },
    );
    assert_eq!(
        pool.next_completion(),
        Some((q, RequestId(11), Completion::Resized { bytes: PAGE }))
    );

    // Now `rw` can grow to 5 units (4 own + 1 borrowed from `ro`'s freed unit!), capped at 5
    // (`5 + 1 = 6 <= 6`).
    pool.take(
        q,
        RequestId(12),
        Request::SetTarget {
            arena: u32::from(rw_num),
            bytes: 6 * PAGE,
        },
    );
    assert_eq!(
        pool.next_completion(),
        Some((q, RequestId(12), Completion::Resized { bytes: 5 * PAGE }))
    );

    // Shrink both regions to 0 and withdraw every original shared `ro` segment: 100% conserved,
    // while epoch-private `rw` holds 0 segment-table entries throughout.
    for (rid, arena) in [(13, rw_num), (14, ro_num)] {
        pool.take(
            q,
            RequestId(rid),
            Request::SetTarget {
                arena: u32::from(arena),
                bytes: 0,
            },
        );
        assert_eq!(
            pool.next_completion(),
            Some((q, RequestId(rid), Completion::Resized { bytes: 0 }))
        );
    }
    assert!(pool.segments_of(rw_num).is_empty());
    // Withdrawing an idle head before the tail would leave a gap in the successor's mapping.
    let before = pool.segments_of(ro_num);
    assert_eq!(before.len(), 2);
    assert!(pool.withdraw_tail(ro_num, before[0].0).is_err());
    assert_eq!(pool.segments_of(ro_num), before);

    for ord in (0..2).rev() {
        pool.withdraw_tail(
            ro_num,
            Segment {
                epoch: 1,
                ordinal: 100 + ord,
            },
        )
        .expect("every ro segment withdraws cleanly");
    }
    assert!(pool.segments_of(ro_num).is_empty());
}

/// A move started by the previous lessee and retired across a `Lease` handoff delivers
/// `Output::Freed` to the still-open previous mover strictly before delivering `Output::Freed` to
/// the new lessee (`NoStaleCarryReuse`). If the previous mover already closed, only the new
/// lessee receives `Output::Freed`.
#[test]
fn a_move_carried_across_lease_sends_freed_to_open_mover_before_lessee() {
    let mut fixture = paged_fixture();
    fixture.attach(1, GroupId(0));
    assert_eq!(fixture.allocate(1, 0, 1), [1]);
    assert_eq!(
        fixture.commit(1, 0, 7, Vec::new()),
        Some(Completion::Committed)
    );
    admit_beside(&mut fixture, 2, 2).unwrap();
    let target = (2, 0);

    // SERVING starts moving page 1 -> page 4.
    fixture.pool.advance(SERVING, GroupId(0), 1);
    let Some(Output::Migrate(question)) = fixture.pool.next_asked() else {
        panic!("a batch's end asks the lessee for its moves")
    };
    let moves = vec![(page(1), Location::Page(page(4)))];
    crate::machine::Machine::take(&mut fixture.pool, question.answer(moves));
    let Some(Output::Move(moving)) = fixture.pool.next_asked() else {
        panic!("the ledger accepts the move")
    };

    // Target takes the lease while SERVING's move is in flight, then SERVING's move finishes
    // waiting on SERVING step 2.
    let lease_req = fixture.submit(
        target,
        Request::Lease {
            arena: u32::from(UNITS),
        },
    );
    assert_eq!(fixture.response(lease_req), Some(Completion::Done));
    while fixture.pool.next_asked().is_some() {}

    crate::machine::Machine::take(
        &mut fixture.pool,
        moving.finished(true, vec![(GroupId(0), 2)]),
    );
    while fixture.pool.next_asked().is_some() {}

    // Advance SERVING to step 2 while SERVING is still open: SERVING must get Freed(page 1)
    // strictly BEFORE target gets Freed(page 1).
    fixture.pool.advance(SERVING, GroupId(0), 2);
    let mut freed = Vec::new();
    while let Some(out) = fixture.pool.next_asked() {
        if let Output::Freed { queue, pages } = out {
            freed.push((queue, pages));
        }
    }
    assert_eq!(
        freed,
        vec![(QUEUE, vec![page(1)]), (target, vec![page(1)])],
        "open previous mover must receive Freed strictly before new lessee"
    );
    fixture.checked();

    // Closed previous mover case: once SERVING closes before the retirement comes due, only the
    // new lessee receives Freed (never a closed session).
    let mut fixture2 = paged_fixture();
    fixture2.attach(1, GroupId(0));
    assert_eq!(fixture2.allocate(1, 0, 1), [1]);
    assert_eq!(
        fixture2.commit(1, 0, 7, Vec::new()),
        Some(Completion::Committed)
    );
    admit_beside(&mut fixture2, 2, 2).unwrap();
    fixture2.pool.advance(SERVING, GroupId(0), 1);
    let Some(Output::Migrate(q2)) = fixture2.pool.next_asked() else {
        panic!("migrate asked");
    };
    crate::machine::Machine::take(
        &mut fixture2.pool,
        q2.answer(vec![(page(1), Location::Page(page(4)))]),
    );
    let Some(Output::Move(mv2)) = fixture2.pool.next_asked() else {
        panic!("move started");
    };
    let lr2 = fixture2.submit(
        target,
        Request::Lease {
            arena: u32::from(UNITS),
        },
    );
    assert_eq!(fixture2.response(lr2), Some(Completion::Done));
    while fixture2.pool.next_asked().is_some() {}
    crate::machine::Machine::take(
        &mut fixture2.pool,
        mv2.finished(true, vec![(GroupId(0), 2)]),
    );
    while fixture2.pool.next_asked().is_some() {}

    // Close SERVING: SERVING's groups advance to u64::MAX, releasing page 1 to target alone.
    fixture2.pool.end(SERVING);
    let mut freed2 = Vec::new();
    while let Some(out) = fixture2.pool.next_asked() {
        if let Output::Freed { queue, pages } = out {
            freed2.push((queue, pages));
        }
    }
    assert_eq!(
        freed2,
        vec![(target, vec![page(1)])],
        "closed previous mover must not receive Freed"
    );
    fixture2.checked();
}

/// A predecessor that drains holding no owner (it ran no request, or its requests ended before
/// its drain, or a drain that recomputes ended them) runs no step once its admission is closed:
/// the successor's cap lifts at once (`Output::RegionCapLifted`) and its region grows to its own
/// units without waiting for the predecessor to close (`DrainedLenderUnblocksSuccessor`). While
/// its admission is open, the same idle predecessor caps the successor, as it may attach an owner
/// whose steps the successor's allocator would place past its mapped units.
#[test]
fn an_idle_predecessor_uncaps_its_successor_once_its_admission_is_closed() {
    let mut pool = BufferPool::new((1_000, 1_000));
    let mut layout1 = paged_layout(vec![stated(0, "process a", 1, vec![vec![0], vec![3]])]);
    layout1.regions[0].units = 0;
    layout1.regions[0].limit = 8;
    layout1.regions[1].units = 4;
    layout1.regions[1].limit = 5;
    pool.admit(1, &layout1).unwrap();
    let units_reg = pool.region_number("units").unwrap();
    let seg1_0 = Segment {
        epoch: 1,
        ordinal: 0,
    };
    let seg2_1 = Segment {
        epoch: 2,
        ordinal: 1,
    };
    pool.grant_segments(units_reg, 0, &[(seg1_0, 4)], Some(1))
        .unwrap();

    let mut layout2 = layout1.clone();
    layout2.epoch = 2;
    pool.admit(2, &layout2).unwrap();
    pool.grant_segments(units_reg, 4, &[(seg2_1, 4)], Some(2))
        .unwrap();
    while pool.next_asked().is_some() {}

    // Epoch 1 holds no owner, but its admission is open: it caps epoch 2 at its 4 mapped units.
    let (q1, q2) = ((1, 0), (2, 0));
    assert_eq!(pool.active_peer_cap(2, units_reg), Some(4));
    pool.take(
        q2,
        RequestId(1),
        Request::Lease {
            arena: u32::from(units_reg),
        },
    );
    assert_eq!(
        pool.next_completion(),
        Some((q2, RequestId(1), Completion::Done))
    );
    while pool.next_asked().is_some() {}
    let resize = |pool: &mut BufferPool, id| {
        pool.take(
            q2,
            RequestId(id),
            Request::SetTarget {
                arena: u32::from(units_reg),
                bytes: 8 * PAGE,
            },
        );
        pool.next_completion()
    };
    assert_eq!(
        resize(&mut pool, 2),
        Some((q2, RequestId(2), Completion::Resized { bytes: 4 * PAGE }))
    );

    // Epoch 1 drains: closing its admission makes it passive at once.
    pool.take(q1, RequestId(1), Request::Admission { open: false });
    assert_eq!(
        pool.next_completion(),
        Some((q1, RequestId(1), Completion::Done))
    );
    let lifted = std::iter::from_fn(|| pool.next_asked()).any(|out| {
        out == Output::RegionCapLifted {
            client: 2,
            region: units_reg,
            cap_units: None,
        }
    });
    assert!(
        lifted,
        "closing an idle predecessor's admission lifts its successor's cap"
    );
    assert_eq!(pool.active_peer_cap(2, units_reg), None);
    assert_eq!(
        resize(&mut pool, 3),
        Some((q2, RequestId(3), Completion::Resized { bytes: 8 * PAGE }))
    );
    pool.check().unwrap();
}

/// Authoritative session-mapped cap (`ActiveWriterCapExact` + `NoAllocPastPeerMapped` +
/// `DrainedLenderUnblocksSuccessor`):
/// - An active-writer peer caps a segmented device region's `Resize` growth to its mapped units.
/// - An older predecessor (`epoch 1 < epoch 2`) whose admission is closed caps epoch 2 while it
///   holds an owner it has not lent; once it lends its last one it runs no step,
///   `Output::RegionCapLifted` fires immediately, and epoch 2 grows uncapped without waiting for
///   epoch 1 to close.
/// - Epoch 1 cannot `Pin` a block placed past its mapped virtual range.
/// - In the rollback/canary direction (`epoch 1 <= epoch 2`), epoch 2 remains an active writer
///   even after lending.
/// - `mapped` round-trips cleanly through `Snapshot` / `BufferPool::resume`.
#[test]
fn active_writer_peer_caps_shared_resize_and_drained_lender_uncaps_immediately() {
    let mut pool = BufferPool::new((1_000, 1_000));
    let mut layout1 = paged_layout(vec![stated(0, "process a", 1, vec![vec![0], vec![3]])]);
    layout1.regions[0].units = 0;
    layout1.regions[0].limit = 8;
    layout1.regions[1].units = 4;
    layout1.regions[1].limit = 5;
    pool.admit(1, &layout1).unwrap();
    let units_reg = pool.region_number("units").unwrap();

    // Epoch 1 grants 8 units (segments 1/0 and 1/1), then Epoch 2 opens mapping all 8.
    let seg1_0 = Segment {
        epoch: 1,
        ordinal: 0,
    };
    let seg1_1 = Segment {
        epoch: 1,
        ordinal: 1,
    };
    let seg2_1 = Segment {
        epoch: 2,
        ordinal: 1,
    };
    pool.grant_segments(units_reg, 0, &[(seg1_0, 4), (seg1_1, 4)], Some(1))
        .unwrap();

    let mut layout2 = layout1.clone();
    layout2.epoch = 2;
    pool.admit(2, &layout2).unwrap();

    // Epoch 1 withdraws segment 1/1 (units 4..8), so Epoch 1 now maps only 4 units.
    pool.withdraw_segment(units_reg, seg1_1, Some(1)).unwrap();
    assert_eq!(pool.active_peer_cap(2, units_reg), Some(4));

    // Epoch 2 grants segment 2/1 at units 4..8 so quota has 8 units, while Epoch 1 still maps 4.
    pool.grant_segments(units_reg, 4, &[(seg2_1, 4)], Some(2))
        .unwrap();
    assert_eq!(pool.active_peer_cap(2, units_reg), Some(4));

    // Snapshot / resume preserves `mapped` and `active_peer_cap`.
    while pool.next_asked().is_some() {}
    let snap = pool.snapshot().unwrap();
    let (mut pool, _) = BufferPool::resume(snap).unwrap();
    assert_eq!(pool.active_peer_cap(2, units_reg), Some(4));

    let q1 = (1, 0);
    let q2 = (2, 0);
    // Epoch 2 takes the lease and tries to grow to 8 units while Epoch 1 is still an active writer
    // (has an unlent owner 1): Resize MUST cap at 4 units (`NoAllocPastPeerMapped`).
    pool.take(
        q1,
        RequestId(1),
        Request::Attach {
            owner: OwnerId(1),
            group: GroupId(0),
        },
    );
    assert!(matches!(
        pool.next_completion(),
        Some((q, RequestId(1), Completion::Attached { .. })) if q == q1
    ));
    pool.take(
        q2,
        RequestId(1),
        Request::Lease {
            arena: u32::from(units_reg),
        },
    );
    assert_eq!(
        pool.next_completion(),
        Some((q2, RequestId(1), Completion::Done))
    );
    while pool.next_asked().is_some() {}

    pool.take(
        q2,
        RequestId(2),
        Request::SetTarget {
            arena: u32::from(units_reg),
            bytes: 8 * PAGE,
        },
    );
    assert_eq!(
        pool.next_completion(),
        Some((q2, RequestId(2), Completion::Resized { bytes: 4 * PAGE }))
    );

    // Epoch 1 drains: it closes its admission before it lends anything. Its owner is not lent
    // yet, so it may still step and epoch 2 stays capped.
    pool.take(q1, RequestId(2), Request::Admission { open: false });
    assert_eq!(
        pool.next_completion(),
        Some((q1, RequestId(2), Completion::Done))
    );
    assert_eq!(pool.active_peer_cap(2, units_reg), Some(4));

    // Epoch 1 lends its only live owner -> it runs no step any more ->
    // `Output::RegionCapLifted { client: 2, region: units_reg, cap_units: None }` fires immediately!
    pool.take(
        q1,
        RequestId(3),
        Request::Lend {
            owner: OwnerId(1),
            lease: 100,
            after: Vec::new(),
        },
    );
    assert_eq!(
        pool.next_completion(),
        Some((q1, RequestId(3), Completion::Done))
    );
    let mut saw_lift = false;
    while let Some(out) = pool.next_asked() {
        if out
            == (Output::RegionCapLifted {
                client: 2,
                region: units_reg,
                cap_units: None,
            })
        {
            saw_lift = true;
        }
    }
    assert!(
        saw_lift,
        "completing predecessor's final Lend must emit RegionCapLifted immediately"
    );
    assert_eq!(pool.active_peer_cap(2, units_reg), None);

    // Now Epoch 2 retries Resize to 8 units -> succeeds uncapped (`DrainedLenderUnblocksSuccessor`)!
    pool.take(
        q2,
        RequestId(3),
        Request::SetTarget {
            arena: u32::from(units_reg),
            bytes: 8 * PAGE,
        },
    );
    assert_eq!(
        pool.next_completion(),
        Some((q2, RequestId(3), Completion::Resized { bytes: 8 * PAGE }))
    );

    // Epoch 2 places and commits a block at offset `5 * PAGE` (past Epoch 1's 4 mapped units).
    // Epoch 1 must NOT be able to pin it (`block_within_client_mapped` stops short).
    pool.take(
        q2,
        RequestId(4),
        Request::Attach {
            owner: OwnerId(2),
            group: GroupId(0),
        },
    );
    assert!(matches!(
        pool.next_completion(),
        Some((q, RequestId(4), Completion::Attached { .. })) if q == q2
    ));
    pool.take(
        q2,
        RequestId(5),
        Request::Grow {
            group: GroupId(0),
            stamp: 1,
            items: vec![(OwnerId(2), vec![(KV, 1)])],
        },
    );
    let Some(Output::Allocate(alloc_q)) = pool.next_asked() else {
        panic!("Grow asks Allocate");
    };
    crate::machine::Machine::take(&mut pool, alloc_q.answer(vec![Some(5 * PAGE)]));
    let _ = pool.next_completion();
    pool.take(
        q2,
        RequestId(6),
        Request::Commit {
            owner: OwnerId(2),
            class: KV,
            at: 0,
            key: key(42),
            tokens: 16,
            after: Vec::new(),
        },
    );
    assert_eq!(
        pool.next_completion(),
        Some((q2, RequestId(6), Completion::Committed))
    );

    // While its admission is closed, epoch 1 attaches no owner.
    pool.take(
        q1,
        RequestId(4),
        Request::Attach {
            owner: OwnerId(3),
            group: GroupId(0),
        },
    );
    assert_eq!(
        pool.next_completion(),
        Some((
            q1,
            RequestId(4),
            Completion::Refused {
                cause: Cause::Request
            }
        ))
    );

    // Epoch 1 admits again, as a rollback's promotion resumes it: it attaches an owner, which
    // pins no block past its mapped range.
    pool.take(q1, RequestId(5), Request::Admission { open: true });
    assert_eq!(
        pool.next_completion(),
        Some((q1, RequestId(5), Completion::Done))
    );
    pool.take(
        q1,
        RequestId(6),
        Request::Attach {
            owner: OwnerId(3),
            group: GroupId(0),
        },
    );
    assert!(matches!(
        pool.next_completion(),
        Some((q, RequestId(6), Completion::Attached { .. })) if q == q1
    ));
    pool.take(
        q1,
        RequestId(7),
        Request::Pin {
            owner: OwnerId(3),
            class: KV,
            at: 0,
            keys: vec![key(42)],
        },
    );
    assert_eq!(
        pool.next_completion(),
        Some((
            q1,
            RequestId(7),
            Completion::Pinned {
                blocks: Vec::new(),
                host: 0,
            }
        )),
        "session must not pin a cached block past its mapped virtual range"
    );

    // Rollback/canary direction (`epoch 1 <= epoch 2`): even if Epoch 2 lends all its owners,
    // Epoch 2 is newer so it still caps Epoch 1 (`active_peer_cap(1, units_reg) == Some(8)`).
    pool.take(
        q2,
        RequestId(7),
        Request::Lend {
            owner: OwnerId(2),
            lease: 100,
            after: Vec::new(),
        },
    );
    assert_eq!(
        pool.next_completion(),
        Some((q2, RequestId(7), Completion::Done))
    );
    // Epoch 1 must NOT be able to `Request::Take` Epoch 2's lent block at `5 * PAGE` either
    // (`usable_block` / `private_usable` enforce `block_within_client_mapped`), so rollback
    // continuations copy unmapped tail blocks via `Request::Import` instead of faulting past
    // `held extent`.
    pool.take(
        q1,
        RequestId(8),
        Request::Take {
            owner: OwnerId(3),
            session: 2,
            lent: OwnerId(2),
            class: KV,
            at: 0,
            count: 1,
        },
    );
    assert_eq!(
        pool.next_completion(),
        Some((q1, RequestId(8), Completion::Taken { blocks: Vec::new() })),
        "session must not zero-copy Take a lent block past its mapped virtual range"
    );
    assert_eq!(
        pool.active_peer_cap(1, units_reg),
        Some(8),
        "newer peer epoch must still cap older caller epoch (canary/rollback safety)"
    );
    pool.check().unwrap();
}

/// Authoritative tail-reclaim queries (`running_reach`, `safe_reclaim_bound`,
/// `reclaimable_tail_order`) never cut below pinned active/retired/moving ranges
/// (`NoReclaimBelowReach`) and always prioritize unpinned retained read-only cache before
/// writable workspace (`NoReclaimRwBeforeRoUnpinned`).
#[test]
fn authoritative_tail_reclaim_respects_running_reach_and_orders_ro_before_rw() {
    use crate::buffer_pool::{
        TailReclaimEntry, allows_switch_reclaim_bound, reclaimable_tail_order, safe_reclaim_bound,
    };

    let mut fixture = paged_fixture();
    // Owner 1 commits block 10 at offset `1 * PAGE` and releases/detaches -> unheld cached block.
    // Owner 2 holds active block at offset `2 * PAGE` -> pinned (`running_reach == 3 * PAGE`).
    // Owner 3 commits block 20 at offset `3 * PAGE` and releases/detaches -> unheld cached block
    // strictly past `running_reach` (`region_reach == 4 * PAGE`).
    fixture.attach(1, PREFILL);
    assert_eq!(fixture.allocate(1, 0, 1), [1]);
    assert_eq!(
        fixture.commit(1, 0, 10, Vec::new()),
        Some(Completion::Committed)
    );
    assert_eq!(fixture.release(1, 0, 1, Vec::new()), Some(Completion::Done));
    assert_eq!(fixture.detach(1, Vec::new()), Some(Completion::Done));

    fixture.attach(2, PREFILL);
    assert_eq!(fixture.allocate(2, 0, 1), [2]);

    fixture.attach(3, PREFILL);
    assert_eq!(fixture.allocate(3, 0, 1), [3]);
    assert_eq!(
        fixture.commit(3, 0, 20, Vec::new()),
        Some(Completion::Committed)
    );
    assert_eq!(fixture.release(3, 0, 1, Vec::new()), Some(Completion::Done));
    assert_eq!(fixture.detach(3, Vec::new()), Some(Completion::Done));
    fixture.advance(PREFILL, 1);

    fixture.checked();

    assert_eq!(fixture.pool.region_reach(UNITS), 4 * PAGE);
    assert_eq!(fixture.pool.running_reach(UNITS), 3 * PAGE);
    assert_eq!(
        safe_reclaim_bound(fixture.pool.running_reach(UNITS), PAGE),
        3 * PAGE,
        "safe_reclaim_bound must never drop below running_reach (NoReclaimBelowReach)"
    );

    // Ordering: retained RO with releasable bytes (unpinned first, then pinned) strictly precedes
    // local RW workspace (`NoReclaimRwBeforeRoReleasable`).
    let rw_unpinned = TailReclaimEntry {
        region: 0,
        retained: false,
        target_bytes: PAGE,
        reach_bytes: PAGE,
        running_reach_bytes: 0,
        immediately_free_bytes: 4 * PAGE,
        unpinned_tail_bytes: 4 * PAGE,
        releasable_bytes: 4 * PAGE,
    };
    let ro_partial = TailReclaimEntry {
        region: 1,
        retained: true,
        target_bytes: PAGE,
        reach_bytes: 6 * PAGE,
        running_reach_bytes: 3 * PAGE,
        immediately_free_bytes: 0,
        unpinned_tail_bytes: 3 * PAGE,
        releasable_bytes: 5 * PAGE,
    };
    let ro_pinned = TailReclaimEntry {
        region: 2,
        retained: true,
        target_bytes: PAGE,
        reach_bytes: 6 * PAGE,
        running_reach_bytes: 6 * PAGE,
        immediately_free_bytes: 0,
        unpinned_tail_bytes: 0,
        releasable_bytes: 5 * PAGE,
    };
    let ordered = reclaimable_tail_order(&vec![rw_unpinned, ro_pinned, ro_partial]);
    assert_eq!(
        ordered.iter().map(|e| e.region).collect::<Vec<_>>(),
        vec![1, 2, 0],
        "unpinned retained RO (1) must precede pinned retained RO (2), which precedes RW (0)"
    );

    // Non-preempting switch reclaim bound admission (`NoReclaimRwBeforeRoReleasable` +
    // `NoStarveWriteArena`): retained RO is always allowed; writable RW is forbidden while RO has
    // releasable bytes OR when running requests hold pages at/above target_bytes.
    assert!(allows_switch_reclaim_bound(true, true, 6 * PAGE, PAGE));
    assert!(!allows_switch_reclaim_bound(false, true, 0, 2 * PAGE));
    assert!(!allows_switch_reclaim_bound(
        false,
        true,
        2 * PAGE,
        4 * PAGE
    ));
    assert!(!allows_switch_reclaim_bound(false, false, 2 * PAGE, PAGE));
    assert!(!allows_switch_reclaim_bound(
        false,
        false,
        2 * PAGE,
        2 * PAGE
    ));
    assert!(allows_switch_reclaim_bound(
        false,
        false,
        2 * PAGE,
        3 * PAGE
    ));
    assert!(allows_switch_reclaim_bound(false, false, 0, 0));
}
/// On a growing dual-arena `Resize` with a parked unpublished publish demand, `Machine::next()`
/// MUST deliver `Output::Completion { completion: Completion::Resized { .. }, .. }` strictly
/// before any retried `Output::Allocate` upcall (`ResizeBeforeUpcall`).
#[test]
fn dual_arena_resize_delivers_resized_strictly_before_retry_allocate() {
    let (mut pool, _rw_num, ro_num) = dual_arena_pool(2, 0, 2, false);
    let q = (SERVING, 0);

    pool.take(
        q,
        RequestId(10),
        Request::Attach {
            owner: OwnerId(1),
            group: GroupId(0),
        },
    );
    let _ = pool.next_completion();
    pool.take(
        q,
        RequestId(11),
        Request::Grow {
            group: GroupId(0),
            stamp: 1,
            items: vec![(OwnerId(1), vec![(KV, 1)])],
        },
    );
    let Some(Output::Allocate(alloc_rw)) = pool.next_asked() else {
        panic!("grow asks rw allocate");
    };
    crate::machine::Machine::take(&mut pool, alloc_rw.answer(vec![Some(0)]));
    let _ = pool.next_completion();

    // Commit while `ro` has 0 bytes -> allocator answers `None` -> block parks in `unpublished`.
    pool.take(
        q,
        RequestId(12),
        Request::Commit {
            owner: OwnerId(1),
            class: KV,
            at: 0,
            key: key(42),
            tokens: 1,
            after: vec![],
        },
    );
    assert_eq!(
        pool.next_completion(),
        Some((q, RequestId(12), Completion::Committed))
    );
    let Some(pub0) = next_allocate(&mut pool) else {
        panic!("commit asks ro publish");
    };
    crate::machine::Machine::take(&mut pool, pub0.answer(vec![None]));
    while pool.next_completion().is_some() {}
    while pool.next_asked().is_some() {}

    // Grow `ro` to 1 page and drain `Machine::next()` in exact delivery order.
    pool.take(
        q,
        RequestId(13),
        Request::SetTarget {
            arena: u32::from(ro_num),
            bytes: PAGE,
        },
    );
    let mut saw_resized = false;
    let mut saw_retry = false;
    while let Some(out) = crate::machine::Machine::next(&mut pool) {
        match out {
            Output::Completion {
                id,
                completion: Completion::Resized { bytes },
                ..
            } if id == RequestId(13) && bytes == PAGE => {
                assert!(!saw_retry, "Allocate arrived before Completion::Resized");
                saw_resized = true;
            }
            Output::Allocate(retry) => {
                assert!(
                    saw_resized,
                    "ResizeBeforeUpcall violated: retry Allocate delivered before Resized"
                );
                assert_eq!(retry.demands()[0].1.arena, u32::from(ro_num));
                saw_retry = true;
            }
            _ => {}
        }
    }
    assert!(saw_resized && saw_retry);
    assert!(pool.check().is_ok());
}

/// Regression test for 2-hop (3-epoch) same-layout `WriteProtection::Always` succession:
/// - Epoch 1 opens `[kv_rw, kv_ro]` where `kv_rw` is epoch-private (0 segment-table entries) and
///   `kv_ro` holds shared segments `[1/0..1/2]`.
/// - Epoch 1 publishes block `A` into `kv_ro` (survives cross-epoch), leaves unheld block `B`
///   unpublished in `kv_rw` (queued in `unpublished`), and leaves lent block `C` unpublished in
///   `kv_rw` (`refs == 2`, held by both `cache` and Epoch 1's lent owner).
/// - Epoch 2 opens the SAME layout, takes `Lease`, pins `A` zero-copy in `kv_ro`, misses both
///   `B` (evicted on takeover) and `C` (blocked by `block_in_foreign_dual_mutable`), sees zero
///   stale `retry_unpublished` upcalls when `kv_ro` grows, closes Epoch 1 with zero orphaned
///   `kv_rw` table entries, and grants `2/3` to `kv_ro`.
/// - Epoch 3 opens the SAME layout, takes `Lease`, grants `3/4` to `kv_ro`, resizes `[kv_rw,
///   kv_ro]`, and STILL pins `A` zero-copy from `kv_ro` with zero segment-table collisions.
#[test]
fn dual_arena_three_epoch_same_layout_handoff_isolates_private_rw_and_preserves_ro() {
    const EPOCH1: u32 = 1;
    const EPOCH2: u32 = 2;
    const EPOCH3: u32 = 3;

    let make_layout = |epoch: u64| {
        let mut layout = paged_layout(vec![stated(0, "process a", 1, vec![vec![0], vec![3]])]);
        layout.epoch = epoch;
        layout.regions[0].name = format!("kv-rw-{epoch}");
        layout.regions[0].space = format!("dev-rw-{epoch}");
        layout.regions[0].reserved = 0;
        layout.regions[0].units = 0;
        layout.regions[0].limit = 8;
        let mut ro = layout.regions[0].clone();
        ro.name = "kv-ro".into();
        ro.space = "kv-ro".into();
        ro.reserved = 0;
        ro.units = 0;
        ro.limit = 8;
        let ro_idx = layout.regions.len() as u8;
        layout.regions.push(ro);
        layout.groups[0].regions[0].push(ro_idx);
        (layout, ro_idx)
    };

    let mut pool = BufferPool::new((1000, 1000));
    let (layout1, ro_idx) = make_layout(1);
    let opened1 = pool.admit(EPOCH1, &layout1).expect("epoch 1 admits");
    let rw_num = opened1[0].0;
    let ro_num = opened1[usize::from(ro_idx)].0;
    assert!(pool.segments_of(rw_num).is_empty());

    // Grant 1 shared segment (`1/0`) to `kv_ro` so `A` fits in `kv_ro` while `B` and `C` stay
    // unpublished in `kv_rw`.
    pool.grant_segments(
        ro_num,
        0,
        &[(
            Segment {
                epoch: 1,
                ordinal: 0,
            },
            1,
        )],
        Some(1),
    )
    .expect("epoch 1 grants ro segment 1/0");

    let q1 = (EPOCH1, 0);
    pool.take(
        q1,
        RequestId(1),
        Request::SetTarget {
            arena: u32::from(rw_num),
            bytes: 3 * PAGE,
        },
    );
    assert_eq!(
        pool.next_completion(),
        Some((q1, RequestId(1), Completion::Resized { bytes: 3 * PAGE }))
    );
    pool.take(
        q1,
        RequestId(2),
        Request::SetTarget {
            arena: u32::from(ro_num),
            bytes: PAGE,
        },
    );
    assert_eq!(
        pool.next_completion(),
        Some((q1, RequestId(2), Completion::Resized { bytes: PAGE }))
    );

    // Owner 1 grows 3 blocks in `kv_rw` (positions 0, 1, 2).
    pool.take(
        q1,
        RequestId(3),
        Request::Attach {
            owner: OwnerId(1),
            group: GroupId(0),
        },
    );
    assert!(matches!(
        pool.next_completion(),
        Some((_, RequestId(3), Completion::Attached { .. }))
    ));
    pool.take(
        q1,
        RequestId(4),
        Request::Grow {
            group: GroupId(0),
            stamp: 1,
            items: vec![(OwnerId(1), vec![(0, 3)])],
        },
    );
    let Some(Output::Allocate(alloc1)) = pool.next_asked() else {
        panic!("epoch 1 grow allocate upcall");
    };
    crate::machine::Machine::take(
        &mut pool,
        alloc1.answer(vec![Some(0), Some(PAGE), Some(2 * PAGE)]),
    );
    assert!(matches!(
        pool.next_completion(),
        Some((_, RequestId(4), Completion::Place { .. }))
    ));

    // Commit position 0 (`key(10)` = block A) -> publishes to `kv_ro` at offset 0.
    pool.take(
        q1,
        RequestId(5),
        Request::Commit {
            owner: OwnerId(1),
            class: 0,
            at: 0,
            key: key(10),
            tokens: 1,
            after: vec![],
        },
    );
    assert_eq!(
        pool.next_completion(),
        Some((q1, RequestId(5), Completion::Committed))
    );
    let Some(pub_a) = next_allocate(&mut pool) else {
        panic!("publish A to kv_ro");
    };
    assert_eq!(pub_a.demands()[0].1.arena, u32::from(ro_num));
    crate::machine::Machine::take(&mut pool, pub_a.answer(vec![Some(0)]));
    let Some(Output::Move(mv_a)) = pool.next_asked() else {
        panic!("publish A emits Move rw -> ro");
    };
    crate::machine::Machine::take(&mut pool, mv_a.finished(true, vec![]));
    while pool.next_asked().is_some() {}

    // Commit position 1 (`key(11)` = block B) and position 2 (`key(12)` = block C) while `kv_ro`
    // is full -> both publish demands refuse (`None`) and remain in `kv_rw` + `unpublished`.
    for (rid, at, k) in [(6, 1, 11), (7, 2, 12)] {
        pool.take(
            q1,
            RequestId(rid),
            Request::Commit {
                owner: OwnerId(1),
                class: 0,
                at,
                key: key(k),
                tokens: 1,
                after: vec![],
            },
        );
        assert_eq!(
            pool.next_completion(),
            Some((q1, RequestId(rid), Completion::Committed))
        );
        let Some(pub_bc) = next_allocate(&mut pool) else {
            panic!("publish attempt for key {k}");
        };
        crate::machine::Machine::take(&mut pool, pub_bc.answer(vec![None]));
    }
    // Release position 1 (B) from owner 1 so B is unheld in `cache` (`refs == 1`), while C stays
    // held by owner 1 (`refs == 2`, e.g. lent owner during switchover).
    pool.take(
        q1,
        RequestId(8),
        Request::Release {
            owner: OwnerId(1),
            class: 0,
            at: 1,
            count: 1,
            after: vec![],
        },
    );
    assert_eq!(
        pool.next_completion(),
        Some((q1, RequestId(8), Completion::Done))
    );
    pool.take(
        q1,
        RequestId(9),
        Request::Lend {
            owner: OwnerId(1),
            lease: 500,
            after: vec![],
        },
    );
    assert_eq!(
        pool.next_completion(),
        Some((q1, RequestId(9), Completion::Done))
    );
    while pool.next_asked().is_some() {}

    // --- Hop 1: Epoch 2 opens SAME layout (private kv_rw_2 + shared kv_ro) ---
    let (layout2, _) = make_layout(2);
    let opened2 = pool.admit(EPOCH2, &layout2).expect("epoch 2 admits");
    let rw_num2 = opened2[0].0;
    assert_ne!(rw_num2, rw_num);
    assert_eq!(opened2[usize::from(ro_idx)].0, ro_num);
    assert!(pool.segments_of(rw_num2).is_empty());
    assert_eq!(pool.segments_of(ro_num).len(), 1);

    let q2 = (EPOCH2, 0);
    pool.take(
        q2,
        RequestId(20),
        Request::Lease {
            arena: u32::from(ro_num),
        },
    );
    assert_eq!(
        pool.next_completion(),
        Some((q2, RequestId(20), Completion::Done))
    );
    while pool.next_asked().is_some() {}

    // Epoch 2 attaches owner 2 and pins `[A, B, C]`: ONLY published `A` in `kv_ro` hits!
    pool.take(
        q2,
        RequestId(21),
        Request::Attach {
            owner: OwnerId(2),
            group: GroupId(0),
        },
    );
    assert!(matches!(
        pool.next_completion(),
        Some((_, RequestId(21), Completion::Attached { .. }))
    ));
    pool.take(
        q2,
        RequestId(22),
        Request::Pin {
            owner: OwnerId(2),
            class: 0,
            at: 0,
            keys: vec![key(10), key(11)],
        },
    );
    match pool.next_completion() {
        Some((_, RequestId(22), Completion::Pinned { blocks, .. })) => {
            assert_eq!(
                blocks.len(),
                1,
                "A in kv_ro hits, B in Epoch 1 kv_rw evicted"
            );
            assert_eq!(blocks[0][0].arena, u32::from(ro_num));
        }
        other => panic!("unexpected Pin [A, B] completion: {other:?}"),
    }
    pool.take(
        q2,
        RequestId(23),
        Request::Pin {
            owner: OwnerId(2),
            class: 0,
            at: 1,
            keys: vec![key(12)],
        },
    );
    match pool.next_completion() {
        Some((_, RequestId(23), Completion::Pinned { blocks, .. })) => {
            assert!(
                blocks.is_empty(),
                "C still in Epoch 1's lent MutableArena must never pin on Epoch 2"
            );
        }
        other => panic!("unexpected Pin [C] completion: {other:?}"),
    }

    // Epoch 1 exits -> ZERO orphaned `kv_rw` entries; Epoch 2 grants `2/1` to `kv_ro` and grows
    // `kv_ro` -> ZERO stale `retry_unpublished` `Output::Allocate` for Epoch 1's B/C!
    pool.end(EPOCH1);
    while let Some(out) = pool.next_asked() {
        assert!(
            !matches!(out, Output::Allocate(_)),
            "ending Epoch 1 must not trigger publish Allocate on Epoch 2: {out:?}"
        );
    }
    assert!(pool.segments_of(rw_num).is_empty());
    // Even after Epoch 1 closed, C (`writer == EPOCH1`, still in `kv_rw`) must never pin on Epoch 2.
    pool.take(
        q2,
        RequestId(24),
        Request::Pin {
            owner: OwnerId(2),
            class: 0,
            at: 1,
            keys: vec![key(12)],
        },
    );
    match pool.next_completion() {
        Some((_, RequestId(24), Completion::Pinned { blocks, .. })) => {
            assert!(
                blocks.is_empty(),
                "C written by closed Epoch 1 into kv_rw must stay invisible to Epoch 2"
            );
        }
        other => panic!("unexpected Pin [C] after Epoch 1 close: {other:?}"),
    }
    pool.grant_segments(
        ro_num,
        1,
        &[(
            Segment {
                epoch: 2,
                ordinal: 1,
            },
            1,
        )],
        Some(2),
    )
    .expect("epoch 2 grants ro segment 2/1");
    pool.take(
        q2,
        RequestId(25),
        Request::SetTarget {
            arena: u32::from(ro_num),
            bytes: 2 * PAGE,
        },
    );
    assert_eq!(
        pool.next_completion(),
        Some((q2, RequestId(25), Completion::Resized { bytes: 2 * PAGE }))
    );
    while let Some(out) = pool.next_asked() {
        assert!(
            !matches!(out, Output::Allocate(_)),
            "stale Epoch 1 unpublished items must not trigger Allocate on Epoch 2: {out:?}"
        );
    }
    pool.take(
        q2,
        RequestId(26),
        Request::SetTarget {
            arena: u32::from(rw_num2),
            bytes: 2 * PAGE,
        },
    );
    assert_eq!(
        pool.next_completion(),
        Some((q2, RequestId(26), Completion::Resized { bytes: 2 * PAGE }))
    );

    // --- Hop 2: Epoch 3 opens SAME layout (private kv_rw_3 + shared kv_ro) ---
    let (layout3, _) = make_layout(3);
    let opened3 = pool.admit(EPOCH3, &layout3).expect("epoch 3 admits");
    let rw_num3 = opened3[0].0;
    assert_ne!(rw_num3, rw_num2);
    assert_eq!(opened3[usize::from(ro_idx)].0, ro_num);
    assert!(pool.segments_of(rw_num3).is_empty());
    assert_eq!(pool.segments_of(ro_num).len(), 2);

    let q3 = (EPOCH3, 0);
    pool.take(
        q3,
        RequestId(30),
        Request::Lease {
            arena: u32::from(ro_num),
        },
    );
    assert_eq!(
        pool.next_completion(),
        Some((q3, RequestId(30), Completion::Done))
    );
    pool.end(EPOCH2);
    pool.grant_segments(
        ro_num,
        2,
        &[(
            Segment {
                epoch: 3,
                ordinal: 2,
            },
            1,
        )],
        Some(3),
    )
    .expect("epoch 3 grants ro segment 3/2 without collision");
    pool.take(
        q3,
        RequestId(31),
        Request::SetTarget {
            arena: u32::from(ro_num),
            bytes: 3 * PAGE,
        },
    );
    assert_eq!(
        pool.next_completion(),
        Some((q3, RequestId(31), Completion::Resized { bytes: 3 * PAGE }))
    );
    pool.take(
        q3,
        RequestId(32),
        Request::SetTarget {
            arena: u32::from(rw_num3),
            bytes: 2 * PAGE,
        },
    );
    assert_eq!(
        pool.next_completion(),
        Some((q3, RequestId(32), Completion::Resized { bytes: 2 * PAGE }))
    );

    // Block A published by Epoch 1 into `ImmutableArena` (`kv_ro`) STILL hits zero-copy on Epoch 3!
    pool.take(
        q3,
        RequestId(33),
        Request::Attach {
            owner: OwnerId(3),
            group: GroupId(0),
        },
    );
    assert!(matches!(
        pool.next_completion(),
        Some((_, RequestId(33), Completion::Attached { .. }))
    ));
    pool.take(
        q3,
        RequestId(34),
        Request::Pin {
            owner: OwnerId(3),
            class: 0,
            at: 0,
            keys: vec![key(10)],
        },
    );
    match pool.next_completion() {
        Some((_, RequestId(34), Completion::Pinned { blocks, .. })) => {
            assert_eq!(blocks.len(), 1);
            assert_eq!(blocks[0][0].arena, u32::from(ro_num));
        }
        other => panic!("unexpected Epoch 3 Pin [A] completion: {other:?}"),
    }
    assert!(pool.check().is_ok());
}

/// Regression test for Defect G: Epoch 1 holding live pages at high offsets in its private
/// `kv_rw_1` (`reach = 91*PAGE`) never blocks Epoch 2 from resizing its own private `kv_rw_2`
/// smaller (`12*PAGE`), allocating strictly inside `[0, 12*PAGE)` with `held == Some([])`,
/// adopting Epoch 1's committed `kv_ro` blocks via `Request::Take` (while skipping Epoch 1's
/// unpublished `kv_rw_1` blocks), running concurrent rolling-wave drain on `kv_rw_1`, round-
/// tripping through `BufferPool::snapshot`/`from_snapshot`, and retaining published `kv_ro`
/// blocks (both pinnable and evictable by Epoch 2) after Epoch 1 closes.
#[test]
fn dual_arena_defect_g_epoch_private_rw_isolates_reach_resize_take_and_snapshot() {
    const EPOCH1: u32 = 1;
    const EPOCH2: u32 = 2;

    let make_layout = |epoch: u64, limit: u32| {
        let mut layout = paged_layout(vec![stated(0, "process a", 1, vec![vec![0], vec![3]])]);
        layout.epoch = epoch;
        layout.regions[1].name = format!("rows-a-{epoch}");
        layout.regions[1].space = format!("rows-a-{epoch}");
        layout.regions[1].units = 2;
        layout.regions[1].limit = 3;
        layout.regions[0].name = format!("kv-rw-{epoch}");
        layout.regions[0].space = format!("dev-rw-{epoch}");
        layout.regions[0].reserved = 0;
        layout.regions[0].units = 0;
        layout.regions[0].limit = limit;
        let mut ro = layout.regions[0].clone();
        ro.name = "kv-ro".into();
        ro.space = "kv-ro".into();
        ro.reserved = 0;
        ro.units = 0;
        ro.limit = limit;
        let ro_idx = layout.regions.len() as u8;
        layout.regions.push(ro);
        layout.groups[0].regions[0].push(ro_idx);
        (layout, ro_idx)
    };

    let mut pool = BufferPool::new((1000, 1000));
    let (layout1, ro_idx) = make_layout(1, 100);
    let opened1 = pool.admit(EPOCH1, &layout1).expect("epoch 1 admits");
    let rw1 = opened1[0].0;
    let ro = opened1[usize::from(ro_idx)].0;
    pool.grant_segments(
        ro,
        0,
        &[(
            Segment {
                epoch: 1,
                ordinal: 0,
            },
            4,
        )],
        Some(1),
    )
    .expect("grant ro segments");

    let q1 = (EPOCH1, 0);
    let q2 = (EPOCH2, 0);
    pool.take(
        q1,
        RequestId(1),
        Request::SetTarget {
            arena: u32::from(rw1),
            bytes: 96 * PAGE,
        },
    );
    assert_eq!(
        pool.next_completion(),
        Some((q1, RequestId(1), Completion::Resized { bytes: 96 * PAGE }))
    );
    pool.take(
        q1,
        RequestId(2),
        Request::SetTarget {
            arena: u32::from(ro),
            bytes: 4 * PAGE,
        },
    );
    assert_eq!(
        pool.next_completion(),
        Some((q1, RequestId(2), Completion::Resized { bytes: 4 * PAGE }))
    );

    // Epoch 1 places 2 blocks: position 0 at offset 0 (published to kv_ro@0), position 1 at high
    // offset `90*PAGE` (`reach = 91*PAGE`, kept live in Epoch 1's `kv_rw_1`).
    pool.take(
        q1,
        RequestId(3),
        Request::Attach {
            owner: OwnerId(1),
            group: GroupId(0),
        },
    );
    let _ = pool.next_completion();
    pool.take(
        q1,
        RequestId(4),
        Request::Grow {
            group: GroupId(0),
            stamp: 1,
            items: vec![(OwnerId(1), vec![(0, 2)])],
        },
    );
    let alloc1 = next_allocate(&mut pool).expect("epoch 1 grow allocate");
    assert_eq!(alloc1.arena(), Some(u32::from(rw1)));
    crate::machine::Machine::take(&mut pool, alloc1.answer(vec![Some(0), Some(90 * PAGE)]));
    let _ = pool.next_completion();

    // Commit and publish position 0 (`key(50)`) to `kv_ro@0`.
    pool.take(
        q1,
        RequestId(5),
        Request::Commit {
            owner: OwnerId(1),
            class: 0,
            at: 0,
            key: key(50),
            tokens: 1,
            after: vec![],
        },
    );
    assert_eq!(
        pool.next_completion(),
        Some((q1, RequestId(5), Completion::Committed))
    );
    let pub_a = next_allocate(&mut pool).expect("publish key(50) to kv_ro");
    assert_eq!(pub_a.arena(), Some(u32::from(ro)));
    crate::machine::Machine::take(&mut pool, pub_a.answer(vec![Some(0)]));
    let Some(Output::Move(mv_a)) = pool.next_asked() else {
        panic!("expected cross-ledger publish Move");
    };
    crate::machine::Machine::take(&mut pool, mv_a.finished(true, vec![]));
    while pool.next_asked().is_some() {}

    // Epoch 1 lends owner 1 (holding `[key(50) in ro, private block at 90*PAGE in rw1]`).
    pool.take(
        q1,
        RequestId(6),
        Request::Lend {
            owner: OwnerId(1),
            lease: 500,
            after: vec![],
        },
    );
    assert_eq!(
        pool.next_completion(),
        Some((q1, RequestId(6), Completion::Done))
    );

    // Reject a duplicate session attempting to share Epoch 1's live `kv-rw-1`.
    let (dup_layout, _) = make_layout(1, 100);
    assert!(
        pool.admit(99, &dup_layout).is_err(),
        "two live sessions must never share a dual-arena mutable region"
    );

    // Epoch 2 opens with a larger stated limit (120) -> Pool aligns `kv-rw-2`'s limit to `kv-ro`'s
    // authoritative 100, assigns `rw2 != rw1` with 0 initial units, and shares `ro`.
    let (layout2, _) = make_layout(2, 120);
    let opened2 = pool.admit(EPOCH2, &layout2).expect("epoch 2 admits");
    let rw2 = opened2[0].0;
    assert_ne!(rw2, rw1);
    assert_eq!(opened2[0].1, 0);
    assert_eq!(opened2[usize::from(ro_idx)].0, ro);
    assert_eq!(pool.limit_of(rw2), 100);

    // Epoch 2 takes shared `ro` lease and resizes its own `kv-rw-2` to `12*PAGE` (strictly below
    // Epoch 1's live `91*PAGE` reach in `kv-rw-1`!).
    pool.take(
        q2,
        RequestId(20),
        Request::Lease {
            arena: u32::from(ro),
        },
    );
    assert_eq!(
        pool.next_completion(),
        Some((q2, RequestId(20), Completion::Done))
    );
    while pool.next_asked().is_some() {}
    pool.take(
        q2,
        RequestId(21),
        Request::SetTarget {
            arena: u32::from(rw2),
            bytes: 12 * PAGE,
        },
    );
    assert_eq!(
        pool.next_completion(),
        Some((q2, RequestId(21), Completion::Resized { bytes: 12 * PAGE }))
    );

    // Epoch 2 grows a block in `kv-rw-2`: its first upcall reports `arena == Some(rw2)` and
    // `held == Some([])` (zero Epoch 1 pages) and places at offset `0 < 12*PAGE`.
    pool.take(
        q2,
        RequestId(22),
        Request::Attach {
            owner: OwnerId(10),
            group: GroupId(0),
        },
    );
    let _ = pool.next_completion();
    pool.take(
        q2,
        RequestId(23),
        Request::Grow {
            group: GroupId(0),
            stamp: 1,
            items: vec![(OwnerId(10), vec![(0, 1)])],
        },
    );
    let alloc2 = next_allocate(&mut pool).expect("epoch 2 grow allocate");
    assert_eq!(alloc2.arena(), Some(u32::from(rw2)));
    assert_eq!(alloc2.held(), Some(&[][..]));
    crate::machine::Machine::take(&mut pool, alloc2.answer(vec![Some(0)]));
    assert!(matches!(
        pool.next_completion(),
        Some((_, RequestId(23), Completion::Place { .. }))
    ));

    // Epoch 2 runs `Request::Take` on Epoch 1's lent owner: adopts `key(50)` zero-copy in `kv_ro`
    // and skips Epoch 1's unpublished block in `kv_rw_1`.
    pool.take(
        q2,
        RequestId(24),
        Request::Attach {
            owner: OwnerId(11),
            group: GroupId(0),
        },
    );
    let _ = pool.next_completion();
    pool.take(
        q2,
        RequestId(25),
        Request::Take {
            owner: OwnerId(11),
            session: EPOCH1,
            lent: OwnerId(1),
            class: 0,
            at: 0,
            count: 2,
        },
    );
    match pool.next_completion() {
        Some((_, RequestId(25), Completion::Taken { blocks })) => {
            assert_eq!(blocks.len(), 1, "only published ro block adopted");
            assert_eq!(blocks[0][0].arena, u32::from(ro));
        }
        other => panic!("unexpected Take completion: {other:?}"),
    }

    // Concurrent rolling-wave drain: Epoch 1 still grows in its own `kv_rw_1` while Epoch 2 is
    // live and holds the `kv_ro` lease.
    pool.take(
        q1,
        RequestId(7),
        Request::Attach {
            owner: OwnerId(2),
            group: GroupId(0),
        },
    );
    let _ = pool.next_completion();
    pool.take(
        q1,
        RequestId(8),
        Request::Grow {
            group: GroupId(0),
            stamp: 2,
            items: vec![(OwnerId(2), vec![(0, 1)])],
        },
    );
    let alloc1_drain = next_allocate(&mut pool).expect("epoch 1 concurrent drain grow");
    assert_eq!(alloc1_drain.arena(), Some(u32::from(rw1)));
    crate::machine::Machine::take(&mut pool, alloc1_drain.answer(vec![Some(10 * PAGE)]));
    assert!(matches!(
        pool.next_completion(),
        Some((_, RequestId(8), Completion::Place { .. }))
    ));

    // Snapshot & restore mid-switchover preserves all 3 ledgers (`L_ro`, `L_rw_1`, `L_rw_2`).
    let snap = pool.snapshot().expect("snapshot with dual-epoch ledgers");
    let mut pool = BufferPool::from_snapshot(snap).expect("restore dual-epoch snapshot");
    assert!(pool.check().is_ok());

    // Epoch 1 closes: its private `kv_rw_1` closes and retires, while published `key(50)` in
    // `kv_ro` survives in cache and remains both pinnable and evictable by Epoch 2.
    pool.end(EPOCH1);
    while pool.next_asked().is_some() {}
    pool.take(
        q2,
        RequestId(26),
        Request::Detach {
            owner: OwnerId(11),
            after: vec![],
        },
    );
    let _ = pool.next_completion();
    pool.take(
        q2,
        RequestId(27),
        Request::Attach {
            owner: OwnerId(12),
            group: GroupId(0),
        },
    );
    let _ = pool.next_completion();
    pool.take(
        q2,
        RequestId(28),
        Request::Pin {
            owner: OwnerId(12),
            class: 0,
            at: 0,
            keys: vec![key(50)],
        },
    );
    match pool.next_completion() {
        Some((_, RequestId(28), Completion::Pinned { blocks, .. })) => {
            assert_eq!(blocks.len(), 1);
            assert_eq!(blocks[0][0].arena, u32::from(ro));
        }
        other => panic!("published key(50) must survive Epoch 1 close: {other:?}"),
    }
    pool.take(
        q2,
        RequestId(29),
        Request::Detach {
            owner: OwnerId(12),
            after: vec![],
        },
    );
    let _ = pool.next_completion();
    pool.take(
        q2,
        RequestId(30),
        Request::Evict {
            keys: vec![key(50)],
        },
    );
    assert_eq!(
        pool.next_completion(),
        Some((
            q2,
            RequestId(30),
            Completion::Evicted {
                keys: vec![key(50)]
            }
        ))
    );
    assert!(pool.check().is_ok());
}

/// Regression test for sole-engine hard fault with epoch-private `kv_rw` isolation: when the only
/// serving session in dual-arena (`[kv_rw, kv_ro]`) mode ends while `StorageServer` still retains
/// `kv_ro`'s segments, `BufferPool::end` retains `kv_ro` and its published cached blocks across
/// the zero-session gap while immediately retiring the dead epoch-private `kv_rw` region. A
/// relaunched engine lists and zero-copy pins every published `kv_ro` block, misses unpublished
/// `kv_rw` blocks, sees zero stale publish retries, receives an empty `held` snapshot on its
/// fresh `kv_rw` ledger, and receives `held: Some([ro@0])` on its first `kv_ro` publish upcall.
#[test]
fn dual_arena_immutable_cache_survives_sole_session_end_and_relaunch_pin() {
    const EPOCH1: u32 = 1;
    const RELAUNCH: u32 = 2;

    let make_layout = |epoch: u64, rw_tag: &str| {
        let mut layout = paged_layout(vec![stated(0, "process a", 1, vec![vec![0], vec![3]])]);
        layout.epoch = epoch;
        layout.regions[0].name = format!("kv-rw-{rw_tag}");
        layout.regions[0].space = format!("kv-rw-{rw_tag}");
        layout.regions[0].reserved = 0;
        layout.regions[0].units = 0;
        layout.regions[0].limit = 8;
        let mut ro = layout.regions[0].clone();
        ro.name = "kv-ro".into();
        ro.space = "kv-ro".into();
        ro.reserved = 0;
        ro.units = 0;
        ro.limit = 8;
        let ro_idx = layout.regions.len() as u8;
        layout.regions.push(ro);
        layout.groups[0].regions[0].push(ro_idx);
        (layout, ro_idx)
    };

    let mut pool = BufferPool::new((1000, 1000));
    let (layout1, ro_idx) = make_layout(1, "e1");
    let opened1 = pool.admit(EPOCH1, &layout1).expect("epoch 1 admits");
    let rw_num = opened1[0].0;
    let ro_num = opened1[usize::from(ro_idx)].0;

    pool.grant_segments(
        ro_num,
        0,
        &[(
            Segment {
                epoch: 1,
                ordinal: 0,
            },
            1,
        )],
        Some(1),
    )
    .expect("grant ro segment 1/0");

    let q1 = (EPOCH1, 0);
    pool.take(
        q1,
        RequestId(1),
        Request::SetTarget {
            arena: u32::from(rw_num),
            bytes: 3 * PAGE,
        },
    );
    assert_eq!(
        pool.next_completion(),
        Some((q1, RequestId(1), Completion::Resized { bytes: 3 * PAGE }))
    );
    pool.take(
        q1,
        RequestId(2),
        Request::SetTarget {
            arena: u32::from(ro_num),
            bytes: PAGE,
        },
    );
    assert_eq!(
        pool.next_completion(),
        Some((q1, RequestId(2), Completion::Resized { bytes: PAGE }))
    );

    pool.take(
        q1,
        RequestId(3),
        Request::Attach {
            owner: OwnerId(1),
            group: GroupId(0),
        },
    );
    assert!(matches!(
        pool.next_completion(),
        Some((_, RequestId(3), Completion::Attached { .. }))
    ));
    pool.take(
        q1,
        RequestId(4),
        Request::Grow {
            group: GroupId(0),
            stamp: 1,
            items: vec![(OwnerId(1), vec![(0, 2)])],
        },
    );
    let alloc1 = next_allocate(&mut pool).expect("grow allocate upcall");
    crate::machine::Machine::take(&mut pool, alloc1.answer(vec![Some(0), Some(PAGE)]));
    assert!(matches!(
        pool.next_completion(),
        Some((_, RequestId(4), Completion::Place { .. }))
    ));

    // Commit position 0 (`key(41)`) -> publishes into `kv_ro[0]`.
    pool.take(
        q1,
        RequestId(5),
        Request::Commit {
            owner: OwnerId(1),
            class: 0,
            at: 0,
            key: key(41),
            tokens: 1,
            after: vec![],
        },
    );
    assert_eq!(
        pool.next_completion(),
        Some((q1, RequestId(5), Completion::Committed))
    );
    let pub1 = next_allocate(&mut pool).expect("publish key(41) to kv_ro");
    assert_eq!(pub1.demands()[0].1.arena, u32::from(ro_num));
    crate::machine::Machine::take(&mut pool, pub1.answer(vec![Some(0)]));
    let Some(Output::Move(mv1)) = pool.next_asked() else {
        panic!("publish key(41) move");
    };
    crate::machine::Machine::take(&mut pool, mv1.finished(true, vec![]));
    while pool.next_asked().is_some() {}

    // Commit position 1 (`key(42)`) while `kv_ro` is full -> remains unpublished in `kv_rw`
    // and queued in `unpublished`.
    pool.take(
        q1,
        RequestId(6),
        Request::Commit {
            owner: OwnerId(1),
            class: 0,
            at: 1,
            key: key(42),
            tokens: 1,
            after: vec![],
        },
    );
    assert_eq!(
        pool.next_completion(),
        Some((q1, RequestId(6), Completion::Committed))
    );
    let pub2 = next_allocate(&mut pool).expect("publish attempt for key(42)");
    crate::machine::Machine::take(&mut pool, pub2.answer(vec![None]));
    while pool.next_asked().is_some() {}

    // Sole serving engine dies (`SIGKILL` -> zero open sessions).
    pool.end(EPOCH1);
    while pool.next_asked().is_some() {}
    assert!(pool.check().is_ok());
    assert!(!pool.retired(ro_num), "retained kv_ro must stay open");
    assert!(
        pool.retired(rw_num),
        "dead epoch-private kv_rw must retire immediately while preserving published kv_ro blocks"
    );
    assert_eq!(pool.segments_of(ro_num).len(), 1);
    assert!(pool.segments_of(rw_num).is_empty());

    // Replacement engine relaunches into the same epoch and layout with a fresh `kv_rw` name.
    let (layout2, _) = make_layout(1, "relaunch");
    let opened2 = pool.admit(RELAUNCH, &layout2).expect("relaunch admits");
    let rw2_num = opened2[0].0;
    assert_eq!(
        opened2[0].1, 0,
        "dead engine's kv_rw must reopen at 0 units"
    );
    assert_eq!(
        opened2[usize::from(ro_idx)],
        (ro_num, 1),
        "retained kv_ro must reopen with its preserved units"
    );

    let q2 = (RELAUNCH, 0);
    // Catalogue listing must expose published `key(41)` and exclude dead `key(42)`.
    pool.take(q2, RequestId(20), Request::List);
    match pool.next_completion() {
        Some((_, RequestId(20), Completion::Listing { keys })) => {
            assert_eq!(keys.len(), 1, "only published kv_ro block should be listed");
            assert_eq!(keys[0].0, key(41));
            assert_ne!(keys[0].4, 0, "group 0 must see key(41) on device");
        }
        other => panic!("unexpected List completion on relaunch: {other:?}"),
    }

    // Pin `[key(41), key(42)]` hits `key(41)` zero-copy in `kv_ro` and misses `key(42)`.
    pool.take(
        q2,
        RequestId(21),
        Request::Attach {
            owner: OwnerId(2),
            group: GroupId(0),
        },
    );
    assert!(matches!(
        pool.next_completion(),
        Some((_, RequestId(21), Completion::Attached { .. }))
    ));
    pool.take(
        q2,
        RequestId(22),
        Request::Pin {
            owner: OwnerId(2),
            class: 0,
            at: 0,
            keys: vec![key(41), key(42)],
        },
    );
    match pool.next_completion() {
        Some((_, RequestId(22), Completion::Pinned { blocks, .. })) => {
            assert_eq!(blocks.len(), 1);
            assert_eq!(blocks[0][0].arena, u32::from(ro_num));
            assert_eq!(blocks[0][0].offset, 0);
        }
        other => panic!("unexpected Pin completion on relaunch: {other:?}"),
    }

    // Growing `kv_ro` emits zero stale `Output::Allocate` retries from dead Engine 1.
    pool.grant_segments(
        ro_num,
        1,
        &[(
            Segment {
                epoch: 1,
                ordinal: 1,
            },
            1,
        )],
        Some(1),
    )
    .expect("grant ro segment 1/1");
    pool.take(
        q2,
        RequestId(23),
        Request::SetTarget {
            arena: u32::from(ro_num),
            bytes: 2 * PAGE,
        },
    );
    assert_eq!(
        pool.next_completion(),
        Some((q2, RequestId(23), Completion::Resized { bytes: 2 * PAGE }))
    );
    while let Some(out) = pool.next_asked() {
        assert!(
            !matches!(out, Output::Allocate(_)),
            "stale dead-engine publish retry emitted on relaunch resize: {out:?}"
        );
    }
    pool.take(
        q2,
        RequestId(24),
        Request::SetTarget {
            arena: u32::from(rw2_num),
            bytes: 2 * PAGE,
        },
    );
    assert_eq!(
        pool.next_completion(),
        Some((q2, RequestId(24), Completion::Resized { bytes: 2 * PAGE }))
    );

    // First `Grow` hits the fresh private `kv_rw` ledger (empty held snapshot on `rw2_num`).
    pool.take(
        q2,
        RequestId(25),
        Request::Grow {
            group: GroupId(0),
            stamp: 1,
            items: vec![(OwnerId(2), vec![(0, 2)])],
        },
    );
    let alloc2 = next_allocate(&mut pool).expect("relaunch grow allocate upcall");
    assert_eq!(alloc2.arena(), Some(u32::from(rw2_num)));
    assert_eq!(alloc2.held().map(|h| h.len()), Some(0));
    crate::machine::Machine::take(&mut pool, alloc2.answer(vec![Some(0)]));
    assert!(matches!(
        pool.next_completion(),
        Some((_, RequestId(25), Completion::Place { .. }))
    ));

    // Committing position 1 publishes onto the retained `kv_ro` ledger, whose first upcall after
    // relaunch delivers `held: Some([ro_num@0])` with `arena: Some(ro_num)`.
    pool.take(
        q2,
        RequestId(26),
        Request::Commit {
            owner: OwnerId(2),
            class: 0,
            at: 1,
            key: key(43),
            tokens: 1,
            after: vec![],
        },
    );
    assert_eq!(
        pool.next_completion(),
        Some((q2, RequestId(26), Completion::Committed))
    );
    let pub3 = next_allocate(&mut pool).expect("relaunch publish upcall on retained kv_ro");
    assert_eq!(pub3.arena(), Some(u32::from(ro_num)));
    let held_snapshot = pub3
        .held()
        .expect("fresh relaunch lease on retained kv_ro must deliver held snapshot");
    assert_eq!(held_snapshot.len(), 1);
    assert_eq!(held_snapshot[0].arena, u32::from(ro_num));
    assert_eq!(held_snapshot[0].offset, 0);
    crate::machine::Machine::take(&mut pool, pub3.answer(vec![Some(PAGE)]));
    while let Some(out) = pool.next_asked() {
        if let Output::Move(mv) = out {
            crate::machine::Machine::take(&mut pool, mv.finished(true, vec![]));
        }
    }
    assert!(pool.check().is_ok());
}

/// Regression test for retained-`kv_ro` reclaim lifecycle: when `StorageServer` reclaim withdraws
/// orphaned segments (`by_epoch == None`) from an unnamed retained `kv_ro`, partial tail
/// withdrawal evicts only tail blocks and preserves earlier segments, while withdrawing the final
/// segment closes `kv_ro` cleanly with zero leaked slots.
#[test]
fn dual_arena_unnamed_immutable_shrinks_and_closes_when_reclaim_withdraws_segments() {
    const EPOCH1: u32 = 1;
    const EPOCH2: u32 = 2;
    const EPOCH3: u32 = 3;

    let make_layout = |epoch: u64, rw_tag: &str| {
        let mut layout = paged_layout(vec![stated(0, "process a", 1, vec![vec![0], vec![3]])]);
        layout.epoch = epoch;
        layout.regions[0].name = format!("kv-rw-{rw_tag}");
        layout.regions[0].space = format!("kv-rw-{rw_tag}");
        layout.regions[0].reserved = 0;
        layout.regions[0].units = 0;
        layout.regions[0].limit = 8;
        let mut ro = layout.regions[0].clone();
        ro.name = "kv-ro".into();
        ro.space = "kv-ro".into();
        ro.reserved = 0;
        ro.units = 0;
        ro.limit = 8;
        let ro_idx = layout.regions.len() as u8;
        layout.regions.push(ro);
        layout.groups[0].regions[0].push(ro_idx);
        (layout, ro_idx)
    };

    let mut pool = BufferPool::new((1000, 1000));
    let (layout1, ro_idx) = make_layout(1, "e1");
    let opened1 = pool.admit(EPOCH1, &layout1).expect("epoch 1 admits");
    let rw_num = opened1[0].0;
    let ro_num = opened1[usize::from(ro_idx)].0;

    let seg0 = Segment {
        epoch: 1,
        ordinal: 0,
    };
    let seg1 = Segment {
        epoch: 1,
        ordinal: 1,
    };
    pool.grant_segments(ro_num, 0, &[(seg0, 1), (seg1, 1)], Some(1))
        .expect("grant ro segments 1/0 and 1/1");

    let q1 = (EPOCH1, 0);
    pool.take(
        q1,
        RequestId(1),
        Request::SetTarget {
            arena: u32::from(rw_num),
            bytes: 2 * PAGE,
        },
    );
    let _ = pool.next_completion();
    pool.take(
        q1,
        RequestId(2),
        Request::SetTarget {
            arena: u32::from(ro_num),
            bytes: 2 * PAGE,
        },
    );
    let _ = pool.next_completion();

    // Grow 2 blocks and publish key(51) to `kv_ro[0]` (seg0) and key(52) to `kv_ro[PAGE]` (seg1).
    pool.take(
        q1,
        RequestId(3),
        Request::Attach {
            owner: OwnerId(1),
            group: GroupId(0),
        },
    );
    let _ = pool.next_completion();
    pool.take(
        q1,
        RequestId(4),
        Request::Grow {
            group: GroupId(0),
            stamp: 1,
            items: vec![(OwnerId(1), vec![(0, 2)])],
        },
    );
    let alloc1 = next_allocate(&mut pool).expect("grow allocate");
    crate::machine::Machine::take(&mut pool, alloc1.answer(vec![Some(0), Some(PAGE)]));
    let _ = pool.next_completion();

    for (rid, at, k, ro_off) in [(5, 0, 51, 0), (6, 1, 52, PAGE)] {
        pool.take(
            q1,
            RequestId(rid),
            Request::Commit {
                owner: OwnerId(1),
                class: 0,
                at,
                key: key(k),
                tokens: 1,
                after: vec![],
            },
        );
        let _ = pool.next_completion();
        let pub_req = next_allocate(&mut pool).expect("publish key");
        crate::machine::Machine::take(&mut pool, pub_req.answer(vec![Some(ro_off)]));
        let Some(Output::Move(mv)) = pool.next_asked() else {
            panic!("move key({k})");
        };
        crate::machine::Machine::take(&mut pool, mv.finished(true, vec![]));
        while pool.next_asked().is_some() {}
    }

    // Sole session ends; `kv_ro` segments stay retained while dead `kv_rw` retires immediately.
    pool.end(EPOCH1);
    while pool.next_asked().is_some() {}
    assert_eq!(pool.segments_of(ro_num).len(), 2);
    assert!(pool.retired(rw_num));

    // Partial tail reclaim withdraws `seg1` while preserving `seg0` and `key(51)`.
    pool.withdraw_segment(ro_num, seg1, None)
        .expect("reclaim tail segment 1/1");
    assert_eq!(pool.segments_of(ro_num).len(), 1);
    assert!(!pool.retired(ro_num));

    let (layout2, _) = make_layout(1, "e2");
    let opened2 = pool.admit(EPOCH2, &layout2).expect("epoch 2 admits");
    assert_eq!(opened2[0], (rw_num, 0));
    assert_eq!(opened2[usize::from(ro_idx)], (ro_num, 1));
    pool.take((EPOCH2, 0), RequestId(10), Request::List);
    match pool.next_completion() {
        Some((_, RequestId(10), Completion::Listing { keys })) => {
            assert_eq!(keys.len(), 1);
            assert_eq!(keys[0].0, key(51));
        }
        other => panic!("unexpected list after tail reclaim: {other:?}"),
    }
    pool.end(EPOCH2);
    while pool.next_asked().is_some() {}

    // Full epoch retirement withdraws final `seg0` -> closes `kv_ro` cleanly.
    pool.withdraw_segment(ro_num, seg0, None)
        .expect("reclaim final segment 1/0");
    assert!(pool.segments_of(ro_num).is_empty());
    assert!(
        pool.retired(ro_num),
        "kv_ro must retire after final reclaim"
    );
    assert!(pool.retired(rw_num), "epoch-private kv_rw must be retired");

    let (layout3, _) = make_layout(2, "e3");
    let opened3 = pool.admit(EPOCH3, &layout3).expect("epoch 3 admits");
    assert_eq!(opened3[0], (rw_num, 0));
    assert_eq!(opened3[usize::from(ro_idx)], (ro_num, 0));
    pool.take((EPOCH3, 0), RequestId(20), Request::List);
    match pool.next_completion() {
        Some((_, RequestId(20), Completion::Listing { keys })) => {
            assert!(keys.is_empty(), "all retired kv_ro blocks must be gone");
        }
        other => panic!("unexpected list after full reclaim: {other:?}"),
    }
    assert!(pool.check().is_ok());
}

/// In dual-arena mode (`[kv_rw, kv_ro]`), completing a non-trial host-tier `Request::Load` must
/// asynchronously publish the reloaded block into `kv_ro` via `Move` and release its `kv_rw` page
/// (matching `Request::Commit` so host-reloaded blocks receive read-only protection and do not
/// saturate `kv_rw`), whereas a trial session's `Request::Load` must stay isolated in `kv_rw`.
#[test]
fn dual_arena_host_load_publishes_to_immutable_arena_and_keeps_trial_isolated() {
    let make_dual_host_layout = |epoch: u64, trial: bool| {
        let mut layout = paged_layout(vec![stated(0, "process a", 1, vec![vec![0], vec![3]])]);
        layout.epoch = epoch;
        layout.trial = trial;
        layout.regions[0].name = format!("kv-rw-e{epoch}");
        layout.regions[0].space = format!("kv-rw-e{epoch}");
        layout.regions[0].reserved = 0;
        layout.regions[0].units = 0;
        layout.regions[0].limit = 8;
        let mut ro = layout.regions[0].clone();
        ro.name = "kv-ro".into();
        ro.space = "kv-ro".into();
        ro.reserved = 0;
        ro.units = 0;
        ro.limit = 8;
        let ro_idx = layout.regions.len() as u8;
        layout.regions.push(ro);
        layout.groups[0].regions[0].push(ro_idx);
        (layout, ro_idx)
    };

    let mut pool = BufferPool::new((1000, 1000));
    let (layout1, ro_idx) = make_dual_host_layout(1, false);
    let opened1 = pool.admit(1, &layout1).expect("epoch 1 admits");
    let rw_num = opened1[0].0;
    let ro_num = opened1[usize::from(ro_idx)].0;
    pool.grant_segments(
        ro_num,
        0,
        &[(
            Segment {
                epoch: 1,
                ordinal: 0,
            },
            2,
        )],
        Some(1),
    )
    .expect("grant ro segments");

    let q1 = (1u32, 0u16);
    pool.take(
        q1,
        RequestId(1),
        Request::SetTarget {
            arena: u32::from(rw_num),
            bytes: 4 * PAGE,
        },
    );
    assert_eq!(
        pool.next_completion(),
        Some((q1, RequestId(1), Completion::Resized { bytes: 4 * PAGE }))
    );
    pool.take(
        q1,
        RequestId(2),
        Request::SetTarget {
            arena: u32::from(ro_num),
            bytes: 2 * PAGE,
        },
    );
    assert_eq!(
        pool.next_completion(),
        Some((q1, RequestId(2), Completion::Resized { bytes: 2 * PAGE }))
    );

    // Commit `key(42)` into `kv_ro`, store it to host tier, detach owner 1, and evict from device.
    pool.take(
        q1,
        RequestId(3),
        Request::Attach {
            owner: OwnerId(1),
            group: GroupId(0),
        },
    );
    assert!(matches!(
        pool.next_completion(),
        Some((_, RequestId(3), Completion::Attached { .. }))
    ));
    pool.take(
        q1,
        RequestId(4),
        Request::Grow {
            group: GroupId(0),
            stamp: 1,
            items: vec![(OwnerId(1), vec![(0, 1)])],
        },
    );
    let Some(Output::Allocate(alloc1)) = pool.next_asked() else {
        panic!("expected grow Allocate");
    };
    crate::machine::Machine::take(&mut pool, alloc1.answer(vec![Some(0)]));
    assert!(matches!(
        pool.next_completion(),
        Some((_, RequestId(4), Completion::Place { .. }))
    ));
    pool.take(
        q1,
        RequestId(5),
        Request::Commit {
            owner: OwnerId(1),
            class: 0,
            at: 0,
            key: key(42),
            tokens: 1,
            after: vec![],
        },
    );
    assert_eq!(
        pool.next_completion(),
        Some((q1, RequestId(5), Completion::Committed))
    );
    let pub1 = loop {
        match pool.next_asked() {
            Some(Output::Fixed { .. }) => continue,
            Some(Output::Allocate(alloc)) => break alloc,
            other => panic!("expected commit publish Allocate in kv_ro, got {other:?}"),
        }
    };
    assert_eq!(pub1.demands()[0].1.arena, u32::from(ro_num));
    crate::machine::Machine::take(&mut pool, pub1.answer(vec![Some(0)]));
    let mv1 = loop {
        match pool.next_asked() {
            Some(Output::Fixed { .. }) => continue,
            Some(Output::Move(mv)) => break mv,
            other => panic!("expected commit publish Move, got {other:?}"),
        }
    };
    crate::machine::Machine::take(&mut pool, mv1.finished(true, Vec::new()));
    while pool.next_asked().is_some() {}

    pool.take(
        q1,
        RequestId(6),
        Request::Store {
            group: GroupId(0),
            keys: vec![key(42)],
            tier: Medium::Host,
            reservation: None,
        },
    );
    assert!(matches!(
        pool.next_completion(),
        Some((_, RequestId(6), Completion::Copy { .. }))
    ));
    pool.take(
        q1,
        RequestId(7),
        Request::Finish {
            copy: RequestId(6),
            ok: true,
            after: Vec::new(),
        },
    );
    assert!(matches!(
        pool.next_completion(),
        Some((_, RequestId(7), Completion::Stored { .. }))
    ));
    pool.take(
        q1,
        RequestId(8),
        Request::Detach {
            owner: OwnerId(1),
            after: vec![],
        },
    );
    assert_eq!(
        pool.next_completion(),
        Some((q1, RequestId(8), Completion::Done))
    );
    pool.take(
        q1,
        RequestId(9),
        Request::Evict {
            keys: vec![key(42)],
        },
    );
    assert_eq!(
        pool.next_completion(),
        Some((
            q1,
            RequestId(9),
            Completion::Evicted {
                keys: vec![key(42)],
            }
        ))
    );
    while pool.next_asked().is_some() {}

    // Non-trial Owner 2 loads `key(42)` from host tier -> allocates in `kv_rw`, finishes copy,
    // and immediately emits `Output::Allocate` targeting `kv_ro` to relocate out of `kv_rw`.
    pool.take(
        q1,
        RequestId(10),
        Request::Attach {
            owner: OwnerId(2),
            group: GroupId(0),
        },
    );
    assert!(matches!(
        pool.next_completion(),
        Some((_, RequestId(10), Completion::Attached { .. }))
    ));
    pool.take(
        q1,
        RequestId(11),
        Request::Load {
            owner: OwnerId(2),
            class: 0,
            at: 0,
            keys: vec![key(42)],
        },
    );
    let Some(Output::Allocate(load_alloc)) = pool.next_asked() else {
        panic!("expected host load Allocate in kv_rw");
    };
    assert_eq!(load_alloc.demands()[0].1.arena, u32::from(rw_num));
    crate::machine::Machine::take(&mut pool, load_alloc.answer(vec![Some(PAGE)]));
    assert!(matches!(
        pool.next_completion(),
        Some((_, RequestId(11), Completion::Copy { .. }))
    ));
    pool.take(
        q1,
        RequestId(12),
        Request::Finish {
            copy: RequestId(11),
            ok: true,
            after: Vec::new(),
        },
    );
    assert_eq!(
        pool.next_completion(),
        Some((q1, RequestId(12), Completion::Loaded))
    );
    let load_pub = loop {
        match pool.next_asked() {
            Some(Output::Fixed { .. }) => continue,
            Some(Output::Allocate(alloc)) => break alloc,
            other => {
                panic!("host load finish in dual-arena mode must publish into kv_ro, got {other:?}")
            }
        }
    };
    assert_eq!(load_pub.demands()[0].1.arena, u32::from(ro_num));
    crate::machine::Machine::take(&mut pool, load_pub.answer(vec![Some(PAGE)]));
    let load_mv = loop {
        match pool.next_asked() {
            Some(Output::Fixed { .. }) => continue,
            Some(Output::Move(mv)) => break mv,
            other => panic!("expected Move relocating host-loaded block to kv_ro, got {other:?}"),
        }
    };
    crate::machine::Machine::take(&mut pool, load_mv.finished(true, Vec::new()));
    let mut freed_rw_page = false;
    while let Some(out) = pool.next_asked() {
        if let Output::Freed { pages, .. } = out
            && pages
                .iter()
                .any(|p| p.arena == u32::from(rw_num) && p.offset == PAGE)
        {
            freed_rw_page = true;
        }
    }
    assert!(
        freed_rw_page,
        "relocating host-loaded block to kv_ro must free its temporary kv_rw page"
    );

    // Owner 3 pinning `key(42)` sees it directly in `kv_ro`.
    pool.take(
        q1,
        RequestId(13),
        Request::Attach {
            owner: OwnerId(3),
            group: GroupId(0),
        },
    );
    assert!(matches!(
        pool.next_completion(),
        Some((_, RequestId(13), Completion::Attached { .. }))
    ));
    pool.take(
        q1,
        RequestId(14),
        Request::Pin {
            owner: OwnerId(3),
            class: 0,
            at: 0,
            keys: vec![key(42)],
        },
    );
    match pool.next_completion() {
        Some((_, RequestId(14), Completion::Pinned { blocks, .. })) => {
            assert_eq!(blocks.len(), 1);
            assert_eq!(blocks[0][0].arena, u32::from(ro_num));
            assert_eq!(blocks[0][0].offset, PAGE);
        }
        other => panic!("unexpected Pin completion after host load publish: {other:?}"),
    }

    // Detach and evict `key(42)`, then verify a trial session's `Request::Load` keeps the block
    // isolated in `kv_rw` (zero publish `Output::Allocate` targeting `kv_ro`).
    for (rid, owner) in [(15, OwnerId(2)), (16, OwnerId(3))] {
        pool.take(
            q1,
            RequestId(rid),
            Request::Detach {
                owner,
                after: vec![],
            },
        );
        assert_eq!(
            pool.next_completion(),
            Some((q1, RequestId(rid), Completion::Done))
        );
    }
    pool.take(
        q1,
        RequestId(17),
        Request::Evict {
            keys: vec![key(42)],
        },
    );
    assert_eq!(
        pool.next_completion(),
        Some((
            q1,
            RequestId(17),
            Completion::Evicted {
                keys: vec![key(42)],
            }
        ))
    );
    while pool.next_asked().is_some() {}

    let (trial_layout, _) = make_dual_host_layout(2, true);
    let opened2 = pool.admit(2, &trial_layout).expect("trial epoch admits");
    let q2 = (2u32, 0u16);
    pool.take(
        q2,
        RequestId(19),
        Request::Lease {
            arena: u32::from(opened2[0].0),
        },
    );
    assert_eq!(
        pool.next_completion(),
        Some((q2, RequestId(19), Completion::Done))
    );
    pool.take(
        q2,
        RequestId(20),
        Request::SetTarget {
            arena: u32::from(opened2[0].0),
            bytes: 2 * PAGE,
        },
    );
    assert_eq!(
        pool.next_completion(),
        Some((q2, RequestId(20), Completion::Resized { bytes: 2 * PAGE }))
    );
    pool.take(
        q2,
        RequestId(21),
        Request::Attach {
            owner: OwnerId(10),
            group: GroupId(0),
        },
    );
    assert!(matches!(
        pool.next_completion(),
        Some((_, RequestId(21), Completion::Attached { .. }))
    ));
    pool.take(
        q2,
        RequestId(22),
        Request::Load {
            owner: OwnerId(10),
            class: 0,
            at: 0,
            keys: vec![key(42)],
        },
    );
    let Some(Output::Allocate(trial_load_alloc)) = pool.next_asked() else {
        panic!("expected trial host load Allocate");
    };
    crate::machine::Machine::take(&mut pool, trial_load_alloc.answer(vec![Some(0)]));
    assert!(matches!(
        pool.next_completion(),
        Some((_, RequestId(22), Completion::Copy { .. }))
    ));
    pool.take(
        q2,
        RequestId(23),
        Request::Finish {
            copy: RequestId(22),
            ok: true,
            after: Vec::new(),
        },
    );
    assert_eq!(
        pool.next_completion(),
        Some((q2, RequestId(23), Completion::Loaded))
    );
    while let Some(out) = pool.next_asked() {
        assert!(
            !matches!(out, Output::Allocate(_)),
            "trial host load must remain isolated in kv_rw without publishing to kv_ro: {out:?}"
        );
    }
    assert!(pool.check().is_ok());
}

/// Regression for dual-arena cross-ledger compaction with a parked unpublished block: when cached
/// block `B` in `kv_rw` is parked in `unpublished` because `kv_ro` is full, compaction in `kv_rw`
/// (`p1 -> p2`) refreshes `B`'s unpublished source offset in place without spamming the full
/// `kv_ro` with a redundant `Publish`; a subsequent `Freed` on `kv_ro` then emits exactly one
/// `Publish(p2)` (no stale `p1` and no duplicate), and `Resize(kv_ro, 0)` shrinks directly to `0`.
#[test]
fn dual_arena_cross_ledger_compaction_and_retry_unpublished_never_orphans_ro_pages() {
    const EPOCH1: u32 = 1;

    let mut layout = paged_layout(vec![stated(0, "process a", 1, vec![vec![0], vec![3]])]);
    layout.epoch = 1;
    layout.regions[0].name = "kv-rw-1".into();
    layout.regions[0].space = "dev-rw-1".into();
    layout.regions[0].reserved = 0;
    layout.regions[0].units = 0;
    layout.regions[0].limit = 4;
    let mut ro = layout.regions[0].clone();
    ro.name = "kv-ro".into();
    ro.space = "kv-ro".into();
    ro.reserved = 0;
    ro.units = 0;
    ro.limit = 4;
    let ro_idx = layout.regions.len() as u8;
    layout.regions.push(ro);
    layout.groups[0].regions[0].push(ro_idx);

    let mut pool = BufferPool::new((1000, 1000));
    let opened = pool.admit(EPOCH1, &layout).expect("epoch 1 admits");
    let rw_num = opened[0].0;
    let ro_num = opened[usize::from(ro_idx)].0;
    pool.grant_segments(
        ro_num,
        0,
        &[(
            Segment {
                epoch: 1,
                ordinal: 0,
            },
            1,
        )],
        Some(1),
    )
    .expect("grant 1 segment to kv_ro");

    let q1 = (EPOCH1, 0);
    // Size `rw` to 2 pages and `ro` to 1 page (holds exactly one block).
    pool.take(
        q1,
        RequestId(1),
        Request::SetTarget {
            arena: u32::from(rw_num),
            bytes: 2 * PAGE,
        },
    );
    assert_eq!(
        pool.next_completion(),
        Some((q1, RequestId(1), Completion::Resized { bytes: 2 * PAGE }))
    );
    pool.take(
        q1,
        RequestId(2),
        Request::SetTarget {
            arena: u32::from(ro_num),
            bytes: PAGE,
        },
    );
    assert_eq!(
        pool.next_completion(),
        Some((q1, RequestId(2), Completion::Resized { bytes: PAGE }))
    );

    // Owner 1 grows two blocks in `rw`: A at offset 0, B at offset PAGE.
    pool.take(
        q1,
        RequestId(3),
        Request::Attach {
            owner: OwnerId(1),
            group: GroupId(0),
        },
    );
    let _ = pool.next_completion();
    pool.take(
        q1,
        RequestId(4),
        Request::Grow {
            group: GroupId(0),
            stamp: 1,
            items: vec![(OwnerId(1), vec![(0, 2)])],
        },
    );
    let Some(Output::Allocate(alloc_rw)) = pool.next_asked() else {
        panic!("expected Grow Allocate");
    };
    crate::machine::Machine::take(&mut pool, alloc_rw.answer(vec![Some(0), Some(PAGE)]));
    let _ = pool.next_completion();

    // Commit A -> publishes into `ro` offset 0, filling `ro` (1/1) and freeing `rw` offset 0.
    pool.take(
        q1,
        RequestId(5),
        Request::Commit {
            owner: OwnerId(1),
            class: 0,
            at: 0,
            key: key(1),
            tokens: 16,
            after: vec![],
        },
    );
    assert_eq!(
        pool.next_completion(),
        Some((q1, RequestId(5), Completion::Committed))
    );
    let Some(pub_a) = next_allocate(&mut pool) else {
        panic!("expected Publish Allocate for A");
    };
    crate::machine::Machine::take(&mut pool, pub_a.answer(vec![Some(0)]));
    let mut mv_a = None;
    while let Some(out) = pool.next_asked() {
        if let Output::Move(m) = out {
            mv_a = Some(m);
        }
    }
    let mv_a = mv_a.expect("expected Publish Move for A");
    crate::machine::Machine::take(&mut pool, mv_a.finished(true, vec![]));
    while pool.next_asked().is_some() {}

    // Commit B while `ro` is full -> allocator answers `None` -> B parks in `unpublished` and
    // unpins `PUBLISH_PIN` in `rw` so `rw` can compact B from offset PAGE to offset 0.
    pool.take(
        q1,
        RequestId(6),
        Request::Commit {
            owner: OwnerId(1),
            class: 0,
            at: 1,
            key: key(2),
            tokens: 16,
            after: vec![],
        },
    );
    assert_eq!(
        pool.next_completion(),
        Some((q1, RequestId(6), Completion::Committed))
    );
    let Some(pub_b_full) = next_allocate(&mut pool) else {
        panic!("expected Publish Allocate for B");
    };
    crate::machine::Machine::take(&mut pool, pub_b_full.answer(vec![None]));
    while pool.next_asked().is_some() {}

    // Detach Owner 1 so both A and B are cache-only (`refs == 1`).
    pool.take(
        q1,
        RequestId(7),
        Request::Detach {
            owner: OwnerId(1),
            after: vec![],
        },
    );
    let _ = pool.next_completion();

    // Compact B inside `rw` from `p1 = (rw, PAGE)` to `p2 = (rw, 0)`.
    let p1 = Page {
        arena: u32::from(rw_num),
        offset: PAGE,
        bytes: PAGE,
    };
    let p2 = Page {
        arena: u32::from(rw_num),
        offset: 0,
        bytes: PAGE,
    };
    pool.advance(EPOCH1, GroupId(0), 1);
    let mut migrate_rw = None;
    let mut other_migrates = Vec::new();
    while let Some(out) = pool.next_asked() {
        if let Output::Migrate(m) = out {
            if m.arena() == Some(u32::from(rw_num)) {
                migrate_rw = Some(m);
            } else {
                other_migrates.push(m);
            }
        }
    }
    for m in other_migrates {
        crate::machine::Machine::take(&mut pool, m.answer(vec![]));
    }
    let migrate_rw = migrate_rw.expect("expected Migrate question on rw ledger");
    crate::machine::Machine::take(&mut pool, migrate_rw.answer(vec![(p1, Location::Page(p2))]));
    let mut compact_mv = None;
    while let Some(out) = pool.next_asked() {
        if let Output::Move(m) = out {
            compact_mv = Some(m);
        }
    }
    let compact_mv = compact_mv.expect("expected compaction Move p1 -> p2");
    crate::machine::Machine::take(&mut pool, compact_mv.finished(true, vec![]));

    // Compaction repointed B to `p2` and refreshed its parked unpublished entry in place without
    // spamming the full `ro` ledger with a redundant `Output::Allocate`.
    while let Some(out) = pool.next_asked() {
        assert!(
            !matches!(out, Output::Allocate(_)),
            "compacting a parked unpublished block while ro is full must refresh in place without redundant Publish: {out:?}"
        );
    }

    // Evicting A from `ro` frees a page and triggers `retry_unpublished(ro)`, which must emit
    // exactly one Publish referencing the refreshed post-compaction offset `p2` (never stale `p1`
    // and never a duplicate).
    pool.take(q1, RequestId(8), Request::Evict { keys: vec![key(1)] });
    assert_eq!(
        pool.next_completion(),
        Some((q1, RequestId(8), Completion::Evicted { keys: vec![key(1)] }))
    );
    let mut saw_freed_ro = false;
    let mut pub_b1 = None;
    while let Some(out) = pool.next_asked() {
        match out {
            Output::Freed { ref pages, .. } => {
                if pages.iter().any(|p| p.arena == u32::from(ro_num)) {
                    saw_freed_ro = true;
                }
            }
            Output::Allocate(a) => {
                assert!(
                    pub_b1.is_none(),
                    "Freed on ro must emit at most one Publish for B: {a:?}"
                );
                pub_b1 = Some(a);
            }
            _ => {}
        }
    }
    assert!(saw_freed_ro, "evicting A must free its page in ro");
    let pub_b1 = pub_b1.expect("Freed on ro must retry unpublished B from refreshed p2");
    assert_eq!(pub_b1.demands().len(), 1);
    assert_eq!(pub_b1.demands()[0].1.arena, u32::from(ro_num));
    assert_eq!(pub_b1.demands()[0].1.copy_of, Some(Location::Page(p2)));

    // Answer Publish #1 (`p2 -> (ro, 0)`) and finish its Move.
    crate::machine::Machine::take(&mut pool, pub_b1.answer(vec![Some(0)]));
    let mut mv_b1 = None;
    while let Some(out) = pool.next_asked() {
        match out {
            Output::Move(m) => mv_b1 = Some(m),
            Output::Allocate(dup) => {
                panic!("duplicate Publish #2 must not be queued after Publish #1: {dup:?}");
            }
            _ => {}
        }
    }
    let mv_b1 = mv_b1.expect("expected Publish #1 Move");
    crate::machine::Machine::take(&mut pool, mv_b1.finished(true, vec![]));
    while let Some(out) = pool.next_asked() {
        assert!(
            !matches!(out, Output::Allocate(_) | Output::Move(_)),
            "completing Publish #1 must not start any duplicate move in ro: {out:?}"
        );
    }

    // Now final shrink of `kv_ro` to 0 must succeed immediately with `bytes == 0` (zero orphaned
    // `Hold::Live` pages in `L_ro`).
    pool.take(
        q1,
        RequestId(9),
        Request::SetTarget {
            arena: u32::from(ro_num),
            bytes: 0,
        },
    );
    assert_eq!(
        pool.next_completion(),
        Some((q1, RequestId(9), Completion::Resized { bytes: 0 })),
        "Resize(kv_ro, 0) must shrink directly to 0 with zero orphaned pages"
    );
    assert!(pool.check().is_ok());
}

/// Regression for W-1 Part (a) Defect A2: when `retry_unpublished(kv_ro)` fires while `kv_rw`
/// already has an in-flight compaction move `p1 -> p2` on an unpublished block, it must defer
/// instead of submitting a stale cross-ledger `Publish(p1)` that would race `p1 -> p2` and
/// orphan a page in `kv_ro`; once compaction completes (or fails), the block still publishes
/// cleanly and `Resize(kv_ro, 0)` converges directly to `0`.
#[test]
fn dual_arena_retry_unpublished_defers_while_rw_compaction_in_flight() {
    const EPOCH1: u32 = 1;

    let mut layout = paged_layout(vec![stated(0, "process a", 1, vec![vec![0], vec![3]])]);
    layout.epoch = 1;
    layout.regions[0].name = "kv-rw-1".into();
    layout.regions[0].space = "dev-rw-1".into();
    layout.regions[0].reserved = 0;
    layout.regions[0].units = 0;
    layout.regions[0].limit = 4;
    let mut ro = layout.regions[0].clone();
    ro.name = "kv-ro".into();
    ro.space = "kv-ro".into();
    ro.reserved = 0;
    ro.units = 0;
    ro.limit = 4;
    let ro_idx = layout.regions.len() as u8;
    layout.regions.push(ro);
    layout.groups[0].regions[0].push(ro_idx);

    let mut pool = BufferPool::new((1000, 1000));
    let opened = pool.admit(EPOCH1, &layout).expect("epoch 1 admits");
    let rw_num = opened[0].0;
    let ro_num = opened[usize::from(ro_idx)].0;
    pool.grant_segments(
        ro_num,
        0,
        &[(
            Segment {
                epoch: 1,
                ordinal: 0,
            },
            1,
        )],
        Some(1),
    )
    .expect("grant 1 segment to kv_ro");

    let q1 = (EPOCH1, 0);
    pool.take(
        q1,
        RequestId(1),
        Request::SetTarget {
            arena: u32::from(rw_num),
            bytes: 3 * PAGE,
        },
    );
    let _ = pool.next_completion();
    pool.take(
        q1,
        RequestId(2),
        Request::SetTarget {
            arena: u32::from(ro_num),
            bytes: PAGE,
        },
    );
    let _ = pool.next_completion();

    pool.take(
        q1,
        RequestId(3),
        Request::Attach {
            owner: OwnerId(1),
            group: GroupId(0),
        },
    );
    let _ = pool.next_completion();
    pool.take(
        q1,
        RequestId(4),
        Request::Grow {
            group: GroupId(0),
            stamp: 1,
            items: vec![(OwnerId(1), vec![(0, 2)])],
        },
    );
    let Some(Output::Allocate(alloc_rw)) = pool.next_asked() else {
        panic!("expected Grow Allocate");
    };
    crate::machine::Machine::take(&mut pool, alloc_rw.answer(vec![Some(0), Some(PAGE)]));
    let _ = pool.next_completion();

    // Publish A into `ro` (fills `ro` 1/1 and frees `(rw, 0)`).
    pool.take(
        q1,
        RequestId(5),
        Request::Commit {
            owner: OwnerId(1),
            class: 0,
            at: 0,
            key: key(11),
            tokens: 16,
            after: vec![],
        },
    );
    let _ = pool.next_completion();
    let pub_a = next_allocate(&mut pool).expect("publish A");
    crate::machine::Machine::take(&mut pool, pub_a.answer(vec![Some(0)]));
    let mut mv_a = None;
    while let Some(out) = pool.next_asked() {
        if let Output::Move(m) = out {
            mv_a = Some(m);
        }
    }
    crate::machine::Machine::take(&mut pool, mv_a.expect("mv A").finished(true, vec![]));
    while pool.next_asked().is_some() {}

    // Commit B while `ro` is full -> parks in `unpublished` at `p1 = (rw, PAGE)`, unpinned.
    pool.take(
        q1,
        RequestId(6),
        Request::Commit {
            owner: OwnerId(1),
            class: 0,
            at: 1,
            key: key(12),
            tokens: 16,
            after: vec![],
        },
    );
    let _ = pool.next_completion();
    let pub_b_full = next_allocate(&mut pool).expect("publish B");
    crate::machine::Machine::take(&mut pool, pub_b_full.answer(vec![None]));
    while pool.next_asked().is_some() {}

    pool.take(
        q1,
        RequestId(7),
        Request::Detach {
            owner: OwnerId(1),
            after: vec![],
        },
    );
    let _ = pool.next_completion();

    // Start `rw` compaction `p1 -> p2` and keep it IN FLIGHT.
    let p1 = Page {
        arena: u32::from(rw_num),
        offset: PAGE,
        bytes: PAGE,
    };
    let p2 = Page {
        arena: u32::from(rw_num),
        offset: 0,
        bytes: PAGE,
    };
    pool.advance(EPOCH1, GroupId(0), 1);
    let mut migrate_rw = None;
    let mut other_migrates = Vec::new();
    while let Some(out) = pool.next_asked() {
        if let Output::Migrate(m) = out {
            if m.arena() == Some(u32::from(rw_num)) {
                migrate_rw = Some(m);
            } else {
                other_migrates.push(m);
            }
        }
    }
    for m in other_migrates {
        crate::machine::Machine::take(&mut pool, m.answer(vec![]));
    }
    crate::machine::Machine::take(
        &mut pool,
        migrate_rw
            .expect("rw Migrate")
            .answer(vec![(p1, Location::Page(p2))]),
    );
    let mut compact_mv = None;
    while let Some(out) = pool.next_asked() {
        if let Output::Move(m) = out {
            compact_mv = Some(m);
        }
    }
    let compact_mv = compact_mv.expect("compaction Move p1 -> p2");

    // While `p1 -> p2` is STILL IN FLIGHT, evict A from `ro` -> fires `Effect::Freed` ->
    // `retry_unpublished(ro)`. It MUST NOT emit an `Output::Allocate` for stale `p1`!
    pool.take(
        q1,
        RequestId(8),
        Request::Evict {
            keys: vec![key(11)],
        },
    );
    assert_eq!(
        pool.next_completion(),
        Some((
            q1,
            RequestId(8),
            Completion::Evicted {
                keys: vec![key(11)]
            }
        ))
    );
    while let Some(out) = pool.next_asked() {
        assert!(
            !matches!(out, Output::Allocate(_)),
            "retry_unpublished must defer while rw compaction p1 -> p2 is in flight: {out:?}"
        );
    }

    // First verify that if the compaction fails (`ok = false`), the deferred unpublished entry
    // remains queued, its unused destination page returns via `Completion::Undone` (never
    // `Output::Freed`), and it can be compacted again cleanly without losing block B.
    crate::machine::Machine::take(&mut pool, compact_mv.finished(false, vec![]));
    assert_eq!(
        pool.next_completion(),
        Some((q1, RequestId(0), Completion::Undone { pages: vec![p2] })),
        "failed compaction move must return its unused destination via Completion::Undone"
    );
    while pool.next_asked().is_some() {}

    // Start a second compaction `p1 -> p2` and finish it with `ok = true` -> repointed clears
    // the deferred unpublished entry for B and publishes from `p2` alone.
    pool.advance(EPOCH1, GroupId(0), 2);
    let mut migrate_rw2 = None;
    let mut other_migrates2 = Vec::new();
    while let Some(out) = pool.next_asked() {
        if let Output::Migrate(m) = out {
            if m.arena() == Some(u32::from(rw_num)) {
                migrate_rw2 = Some(m);
            } else {
                other_migrates2.push(m);
            }
        }
    }
    for m in other_migrates2 {
        crate::machine::Machine::take(&mut pool, m.answer(vec![]));
    }
    crate::machine::Machine::take(
        &mut pool,
        migrate_rw2
            .expect("second rw Migrate")
            .answer(vec![(p1, Location::Page(p2))]),
    );
    let mut compact_mv2 = None;
    while let Some(out) = pool.next_asked() {
        if let Output::Move(m) = out {
            compact_mv2 = Some(m);
        }
    }
    crate::machine::Machine::take(
        &mut pool,
        compact_mv2
            .expect("second compaction Move")
            .finished(true, vec![]),
    );
    let mut pub_b = None;
    while let Some(out) = pool.next_asked() {
        if let Output::Allocate(a) = out {
            pub_b = Some(a);
        }
    }
    let pub_b = pub_b.expect("post-compaction publish from p2");
    assert_eq!(pub_b.demands()[0].1.copy_of, Some(Location::Page(p2)));
    crate::machine::Machine::take(&mut pool, pub_b.answer(vec![Some(0)]));
    let mut mv_b = None;
    while let Some(out) = pool.next_asked() {
        if let Output::Move(m) = out {
            mv_b = Some(m);
        }
    }
    crate::machine::Machine::take(
        &mut pool,
        mv_b.expect("publish Move").finished(true, vec![]),
    );
    while pool.next_asked().is_some() {}

    // Final shrink of `kv_ro` to 0 converges immediately to 0 with zero orphaned pages.
    pool.take(
        q1,
        RequestId(9),
        Request::SetTarget {
            arena: u32::from(ro_num),
            bytes: 0,
        },
    );
    assert_eq!(
        pool.next_completion(),
        Some((q1, RequestId(9), Completion::Resized { bytes: 0 })),
        "Resize(kv_ro, 0) must return 0 after deferred publish completes"
    );
    assert!(pool.check().is_ok());
}

/// Regression for O(U) / O(1) unpublished handling at scale (`U = 3,000`): parking 3,000
/// unpublished blocks in `kv_rw` while `kv_ro` is full, compacting all 3,000 pages in `kv_rw`
/// (`repointed`), retrying all 3,000 on `kv_ro` growth (`retry_unpublished`), and completing all
/// 3,000 cross-ledger publish moves must finish in sub-second linear time with zero redundant
/// publishes while `kv_ro` is full, zero lost or duplicated blocks, and zero orphaned `kv_ro`
/// pages on final shrink to `0`.
#[test]
fn dual_arena_large_unpublished_compaction_and_retry_is_linear_and_lossless() {
    use std::collections::BTreeSet;

    const EPOCH1: u32 = 1;
    const COUNT: usize = 3_000;
    const LIMIT_UNITS: u32 = 10_000;

    let distinct_key = |idx: u64| -> Key {
        let mut bytes = [0u8; 32];
        bytes[..8].copy_from_slice(&idx.to_le_bytes());
        Key(bytes)
    };

    let mut layout = paged_layout(vec![stated(0, "process a", 1, vec![vec![0], vec![3]])]);
    layout.epoch = 1;
    layout.regions[0].name = "kv-rw-1".into();
    layout.regions[0].space = "dev-rw-1".into();
    layout.regions[0].reserved = 0;
    layout.regions[0].units = 0;
    layout.regions[0].limit = LIMIT_UNITS;
    let mut ro = layout.regions[0].clone();
    ro.name = "kv-ro".into();
    ro.space = "kv-ro".into();
    ro.reserved = 0;
    ro.units = 0;
    ro.limit = LIMIT_UNITS;
    let ro_idx = layout.regions.len() as u8;
    layout.regions.push(ro);
    layout.groups[0].regions[0].push(ro_idx);

    let mut pool = BufferPool::new((1_000, 1_000));
    let opened = pool.admit(EPOCH1, &layout).expect("epoch 1 admits");
    let rw_num = opened[0].0;
    let ro_num = opened[usize::from(ro_idx)].0;
    pool.grant_segments(
        ro_num,
        0,
        &[(
            Segment {
                epoch: 1,
                ordinal: 0,
            },
            LIMIT_UNITS,
        )],
        Some(u64::from(LIMIT_UNITS)),
    )
    .expect("grant backing segment to kv_ro");

    let q1 = (EPOCH1, 0);
    let mut req_id: u64 = 1;
    let mut next_req = || {
        let id = RequestId(req_id);
        req_id += 1;
        id
    };

    // Size `rw` for `2 * COUNT + 1` pages (initial slots + compaction targets) and `ro` to 1 page.
    let rw_bytes = (2 * COUNT as u64 + 1) * PAGE;
    let rid = next_req();
    pool.take(
        q1,
        rid,
        Request::SetTarget {
            arena: u32::from(rw_num),
            bytes: rw_bytes,
        },
    );
    assert_eq!(
        pool.next_completion(),
        Some((q1, rid, Completion::Resized { bytes: rw_bytes }))
    );
    let rid = next_req();
    pool.take(
        q1,
        rid,
        Request::SetTarget {
            arena: u32::from(ro_num),
            bytes: PAGE,
        },
    );
    assert_eq!(
        pool.next_completion(),
        Some((q1, rid, Completion::Resized { bytes: PAGE }))
    );

    let rid = next_req();
    pool.take(
        q1,
        rid,
        Request::Attach {
            owner: OwnerId(1),
            group: GroupId(0),
        },
    );
    let _ = pool.next_completion();

    // Grow `COUNT + 1` blocks in `rw` at offsets `0 ..= COUNT * PAGE`.
    let total_blocks = COUNT + 1;
    let rid = next_req();
    pool.take(
        q1,
        rid,
        Request::Grow {
            group: GroupId(0),
            stamp: 1,
            items: vec![(OwnerId(1), vec![(0, total_blocks as u32)])],
        },
    );
    let Some(Output::Allocate(alloc_rw)) = pool.next_asked() else {
        panic!("expected Grow Allocate for {total_blocks} blocks");
    };
    let initial_offsets: Vec<Option<u64>> =
        (0..total_blocks).map(|i| Some(i as u64 * PAGE)).collect();
    crate::machine::Machine::take(&mut pool, alloc_rw.answer(initial_offsets));
    let _ = pool.next_completion();

    // Commit block 0 -> fills `ro` (1/1) at offset 0 and frees `(rw, 0)`.
    let rid = next_req();
    pool.take(
        q1,
        rid,
        Request::Commit {
            owner: OwnerId(1),
            class: 0,
            at: 0,
            key: distinct_key(0),
            tokens: 16,
            after: vec![],
        },
    );
    assert_eq!(
        pool.next_completion(),
        Some((q1, rid, Completion::Committed))
    );
    let pub_0 = next_allocate(&mut pool).expect("publish block 0");
    crate::machine::Machine::take(&mut pool, pub_0.answer(vec![Some(0)]));
    let mut mv_0 = None;
    while let Some(out) = pool.next_asked() {
        if let Output::Move(m) = out {
            mv_0 = Some(m);
        }
    }
    crate::machine::Machine::take(&mut pool, mv_0.expect("mv block 0").finished(true, vec![]));
    while pool.next_asked().is_some() {}

    // Commit `COUNT` blocks while `ro` is full -> all `COUNT` park in `self.unpublished`.
    for i in 1..=COUNT {
        let rid = next_req();
        pool.take(
            q1,
            rid,
            Request::Commit {
                owner: OwnerId(1),
                class: 0,
                at: i as u32,
                key: distinct_key(i as u64),
                tokens: 16,
                after: vec![],
            },
        );
        assert_eq!(
            pool.next_completion(),
            Some((q1, rid, Completion::Committed))
        );
        let pub_i = next_allocate(&mut pool).expect("publish while ro full");
        crate::machine::Machine::take(&mut pool, pub_i.answer(vec![None]));
        while pool.next_asked().is_some() {}
    }

    let rid = next_req();
    pool.take(
        q1,
        rid,
        Request::Detach {
            owner: OwnerId(1),
            after: vec![],
        },
    );
    let _ = pool.next_completion();

    // Compact all `COUNT = 3,000` parked unpublished blocks inside `kv_rw` from
    // `i * PAGE` to `(COUNT + i) * PAGE`. Under the old O(U²) `remove_unpublished_for_block`
    // loop this moved ~4.5e9 items; in O(1)/O(U) it finishes in milliseconds and emits zero
    // redundant `Output::Allocate` to full `kv_ro`.
    pool.advance(EPOCH1, GroupId(0), 1);
    let mut migrate_rw = None;
    let mut other_migrates = Vec::new();
    while let Some(out) = pool.next_asked() {
        if let Output::Migrate(m) = out {
            if m.arena() == Some(u32::from(rw_num)) {
                migrate_rw = Some(m);
            } else {
                other_migrates.push(m);
            }
        }
    }
    for m in other_migrates {
        crate::machine::Machine::take(&mut pool, m.answer(vec![]));
    }
    let compaction_moves: Vec<(Page, Location)> = (1..=COUNT)
        .map(|i| {
            let from = Page {
                arena: u32::from(rw_num),
                offset: i as u64 * PAGE,
                bytes: PAGE,
            };
            let to = Page {
                arena: u32::from(rw_num),
                offset: (COUNT + i) as u64 * PAGE,
                bytes: PAGE,
            };
            (from, Location::Page(to))
        })
        .collect();
    crate::machine::Machine::take(
        &mut pool,
        migrate_rw.expect("rw Migrate").answer(compaction_moves),
    );
    let mut compact_mvs = Vec::with_capacity(COUNT);
    while let Some(out) = pool.next_asked() {
        if let Output::Move(m) = out {
            compact_mvs.push(m);
        }
    }
    assert_eq!(compact_mvs.len(), COUNT);
    for mv in compact_mvs {
        crate::machine::Machine::take(&mut pool, mv.finished(true, vec![]));
        while let Some(out) = pool.next_asked() {
            assert!(
                !matches!(out, Output::Allocate(_)),
                "compacting parked unpublished block while ro is full must not emit Allocate: {out:?}"
            );
        }
    }

    // Grow `kv_ro` to fit all `COUNT + 1` blocks -> `retry_unpublished(ro)` must emit ONE
    // `Output::Allocate` carrying all `COUNT = 3,000` updated post-compaction offsets.
    let ro_grown_bytes = (COUNT as u64 + 1) * PAGE;
    let rid = next_req();
    pool.take(
        q1,
        rid,
        Request::SetTarget {
            arena: u32::from(ro_num),
            bytes: ro_grown_bytes,
        },
    );
    assert_eq!(
        pool.next_completion(),
        Some((
            q1,
            rid,
            Completion::Resized {
                bytes: ro_grown_bytes
            }
        ))
    );
    let mut retry_alloc = None;
    while let Some(out) = pool.next_asked() {
        if let Output::Allocate(a) = out {
            assert!(
                retry_alloc.is_none(),
                "expected single batched retry Allocate"
            );
            retry_alloc = Some(a);
        }
    }
    let retry_alloc = retry_alloc.expect("growing kv_ro must trigger retry_unpublished");
    assert_eq!(retry_alloc.demands().len(), COUNT);
    let mut seen_src_offsets = BTreeSet::new();
    for (_, d) in retry_alloc.demands() {
        assert_eq!(d.arena, u32::from(ro_num));
        let Some(Location::Page(src)) = d.copy_of else {
            panic!("expected Page copy_of on retried publish demand");
        };
        assert_eq!(src.arena, u32::from(rw_num));
        assert!(
            src.offset >= (COUNT as u64 + 1) * PAGE && src.offset <= (2 * COUNT as u64) * PAGE,
            "retried publish must reference updated post-compaction offset, got {}",
            src.offset
        );
        assert!(
            seen_src_offsets.insert(src.offset),
            "duplicate source offset {} in retry_unpublished batch",
            src.offset
        );
    }
    assert_eq!(seen_src_offsets.len(), COUNT);

    // Place and complete all `COUNT = 3,000` cross-ledger publish moves (`repointed`).
    let ro_offsets: Vec<Option<u64>> = (1..=COUNT).map(|i| Some(i as u64 * PAGE)).collect();
    crate::machine::Machine::take(&mut pool, retry_alloc.answer(ro_offsets));
    let mut publish_mvs = Vec::with_capacity(COUNT);
    while let Some(out) = pool.next_asked() {
        if let Output::Move(m) = out {
            publish_mvs.push(m);
        }
    }
    assert_eq!(publish_mvs.len(), COUNT);
    for mv in publish_mvs {
        crate::machine::Machine::take(&mut pool, mv.finished(true, vec![]));
        while let Some(out) = pool.next_asked() {
            assert!(
                !matches!(out, Output::Allocate(_) | Output::Move(_)),
                "completing publish must not enqueue duplicate publish: {out:?}"
            );
        }
    }
    // Final shrink of `kv_ro` to `0` must evict all `COUNT + 1` blocks cleanly with zero orphaned
    // pages.
    let rid = next_req();
    pool.take(
        q1,
        rid,
        Request::SetTarget {
            arena: u32::from(ro_num),
            bytes: 0,
        },
    );
    assert_eq!(
        pool.next_completion(),
        Some((q1, rid, Completion::Resized { bytes: 0 })),
        "Resize(kv_ro, 0) must converge directly to 0 with zero orphaned pages"
    );
    assert!(pool.check().is_ok());
}

/// Minimal-copy dual-arena partition (`Request::Owners` vs `Request::Take`):
/// When Epoch 2 opens the same layout beside Epoch 1 (`kv_ro` shared, `kv_rw_2 != kv_rw_1`),
/// `Request::Owners` must evaluate readability per block rather than skipping the whole group:
/// - committed blocks published in shared `kv_ro` are skipped (zero-copy `Request::Take`),
/// - committed blocks still in Epoch 1's epoch-private `kv_rw_1` (both unpublished `Held::Shared`
///   and committed duplicate `Held::Private`) are listed as minimal contiguous runs and cleanly
///   copied by `Request::Import` while Epoch 1 is still running,
/// - uncommitted private tail blocks are never listed.
#[test]
fn dual_arena_same_layout_owners_partitions_published_ro_from_private_rw() {
    const EPOCH1: u32 = 1;
    const EPOCH2: u32 = 2;

    let make_layout = |epoch: u64, limit: u32| {
        let mut layout = paged_layout(vec![stated(0, "process a", 1, vec![vec![0], vec![3]])]);
        layout.epoch = epoch;
        layout.regions[1].name = format!("rows-a-{epoch}");
        layout.regions[1].space = format!("rows-a-{epoch}");
        layout.regions[1].units = 2;
        layout.regions[1].limit = 3;
        layout.regions[0].name = format!("kv-rw-{epoch}");
        layout.regions[0].space = format!("dev-rw-{epoch}");
        layout.regions[0].reserved = 0;
        layout.regions[0].units = 0;
        layout.regions[0].limit = limit;
        let mut ro = layout.regions[0].clone();
        ro.name = "kv-ro".into();
        ro.space = "kv-ro".into();
        ro.reserved = 0;
        ro.units = 0;
        ro.limit = limit;
        let ro_idx = layout.regions.len() as u8;
        layout.regions.push(ro);
        layout.groups[0].regions[0].push(ro_idx);
        (layout, ro_idx)
    };

    let mut pool = BufferPool::new((1000, 1000));
    // Epoch 1 opens at v24 (pre-repoint) so pos 3 exercises R4 private committed duplicate
    // retention in `kv_rw_1` alongside unpublished pos 1 (v25 zero-copy repoint is covered by
    // `dual_arena_duplicate_commit_repoints_zero_copy_to_kv_ro_and_preserves_v24_and_moving_fallbacks`).
    let (mut layout1, ro_idx) = make_layout(1, 32);
    layout1.oldest = 24;
    layout1.newest = Some(24);
    let opened1 = pool.admit(EPOCH1, &layout1).expect("epoch 1 admits");
    let rw1 = opened1[0].0;
    let ro = opened1[usize::from(ro_idx)].0;
    pool.grant_segments(
        ro,
        0,
        &[(
            Segment {
                epoch: 1,
                ordinal: 0,
            },
            2,
        )],
        Some(1),
    )
    .expect("grant 2 ro pages");

    let q1 = (EPOCH1, 0);
    let q2 = (EPOCH2, 0);
    let mut next_id = 1u64;
    let mut rid = || {
        let id = RequestId(next_id);
        next_id += 1;
        id
    };

    // Resize Epoch 1's `kv_rw_1` (16 pages) and shared `kv_ro` (2 pages).
    let r = rid();
    pool.take(
        q1,
        r,
        Request::SetTarget {
            arena: u32::from(rw1),
            bytes: 16 * PAGE,
        },
    );
    assert_eq!(
        pool.next_completion(),
        Some((q1, r, Completion::Resized { bytes: 16 * PAGE }))
    );
    let r = rid();
    pool.take(
        q1,
        r,
        Request::SetTarget {
            arena: u32::from(ro),
            bytes: 2 * PAGE,
        },
    );
    assert_eq!(
        pool.next_completion(),
        Some((q1, r, Completion::Resized { bytes: 2 * PAGE }))
    );

    // Owner 1 allocates 5 contiguous positions in `kv_rw_1`:
    //   pos 0: key(10) -> committed & published to `kv_ro@0` (Held::Shared in kv_ro)
    //   pos 1: key(11) -> committed & unpublished in `kv_rw_1` (Held::Shared, LEDGER_MUTABLE)
    //   pos 2: key(12) -> committed & published to `kv_ro@1` (Held::Shared in kv_ro)
    //   pos 3: key(10) -> committed duplicate in `kv_rw_1` (Held::Private, block_committed == true)
    //   pos 4: uncommitted private decode tail in `kv_rw_1` (Held::Private, !block_committed)
    let r = rid();
    pool.take(
        q1,
        r,
        Request::Attach {
            owner: OwnerId(1),
            group: GroupId(0),
        },
    );
    let _ = pool.next_completion();
    let r = rid();
    pool.take(
        q1,
        r,
        Request::Grow {
            group: GroupId(0),
            stamp: 1,
            items: vec![(OwnerId(1), vec![(0, 5)])],
        },
    );
    let alloc1 = next_allocate(&mut pool).expect("epoch 1 grow allocate");
    assert_eq!(alloc1.arena(), Some(u32::from(rw1)));
    crate::machine::Machine::take(
        &mut pool,
        alloc1.answer(vec![
            Some(0),
            Some(PAGE),
            Some(2 * PAGE),
            Some(3 * PAGE),
            Some(4 * PAGE),
        ]),
    );
    assert!(matches!(
        pool.next_completion(),
        Some((_, _, Completion::Place { .. }))
    ));

    // Commit pos 0 (`key(10)`) and publish it to `kv_ro@0`.
    let r = rid();
    pool.take(
        q1,
        r,
        Request::Commit {
            owner: OwnerId(1),
            class: 0,
            at: 0,
            key: key(10),
            tokens: 1,
            after: vec![],
        },
    );
    assert_eq!(pool.next_completion(), Some((q1, r, Completion::Committed)));
    let pub0 = next_allocate(&mut pool).expect("publish pos 0 to kv_ro");
    assert_eq!(pub0.arena(), Some(u32::from(ro)));
    crate::machine::Machine::take(&mut pool, pub0.answer(vec![Some(0)]));
    let Some(Output::Move(mv0)) = pool.next_asked() else {
        panic!("expected publish Move for pos 0");
    };
    crate::machine::Machine::take(&mut pool, mv0.finished(true, vec![]));
    while pool.next_asked().is_some() {}

    // Commit pos 1 (`key(11)`), refusing its publish allocation so it stays committed in `kv_rw_1`.
    let r = rid();
    pool.take(
        q1,
        r,
        Request::Commit {
            owner: OwnerId(1),
            class: 0,
            at: 1,
            key: key(11),
            tokens: 1,
            after: vec![],
        },
    );
    assert_eq!(pool.next_completion(), Some((q1, r, Completion::Committed)));
    let pub1 = next_allocate(&mut pool).expect("publish pos 1 attempt");
    assert_eq!(pub1.arena(), Some(u32::from(ro)));
    crate::machine::Machine::take(&mut pool, pub1.answer(vec![None]));
    while pool.next_asked().is_some() {}

    // Commit pos 2 (`key(12)`) and publish it to `kv_ro@1`, creating a non-contiguous gap.
    let r = rid();
    pool.take(
        q1,
        r,
        Request::Commit {
            owner: OwnerId(1),
            class: 0,
            at: 2,
            key: key(12),
            tokens: 1,
            after: vec![],
        },
    );
    assert_eq!(pool.next_completion(), Some((q1, r, Completion::Committed)));
    let pub2 = next_allocate(&mut pool).expect("publish pos 2 to kv_ro");
    assert_eq!(pub2.arena(), Some(u32::from(ro)));
    crate::machine::Machine::take(&mut pool, pub2.answer(vec![Some(PAGE)]));
    let Some(Output::Move(mv2)) = pool.next_asked() else {
        panic!("expected publish Move for pos 2");
    };
    crate::machine::Machine::take(&mut pool, mv2.finished(true, vec![]));
    while pool.next_asked().is_some() {}

    // Commit pos 3 with already-cached `key(10)` -> `Duplicate`: private committed block in `kv_rw_1`.
    let r = rid();
    pool.take(
        q1,
        r,
        Request::Commit {
            owner: OwnerId(1),
            class: 0,
            at: 3,
            key: key(10),
            tokens: 1,
            after: vec![],
        },
    );
    assert_eq!(pool.next_completion(), Some((q1, r, Completion::Duplicate)));
    while pool.next_asked().is_some() {}

    // Epoch 2 opens same layout (`kv_rw_2 != kv_rw_1`, shared `kv_ro`) and takes `Lease(ro)`.
    let (layout2, _) = make_layout(2, 32);
    let opened2 = pool.admit(EPOCH2, &layout2).expect("epoch 2 admits");
    let rw2 = opened2[0].0;
    assert_ne!(rw2, rw1);
    assert_eq!(opened2[usize::from(ro_idx)].0, ro);
    let r = rid();
    pool.take(
        q2,
        r,
        Request::Lease {
            arena: u32::from(ro),
        },
    );
    assert_eq!(pool.next_completion(), Some((q2, r, Completion::Done)));
    while pool.next_asked().is_some() {}
    let r = rid();
    pool.take(
        q2,
        r,
        Request::SetTarget {
            arena: u32::from(rw2),
            bytes: 8 * PAGE,
        },
    );
    assert_eq!(
        pool.next_completion(),
        Some((q2, r, Completion::Resized { bytes: 8 * PAGE }))
    );

    // 1. Minimal-copy `Request::Owners`: skips published `kv_ro` positions 0 & 2 and uncommitted
    //    tail position 4; lists ONLY the two committed `kv_rw_1` positions (1 and 3) as disjoint runs.
    let r = rid();
    pool.take(q2, r, Request::Owners);
    assert_eq!(
        pool.next_completion(),
        Some((
            q2,
            r,
            Completion::Owners {
                runs: vec![(EPOCH1, OwnerId(1), 0, 1, 1), (EPOCH1, OwnerId(1), 0, 3, 1)],
            }
        ))
    );

    // 2. Epoch 2 precopies both listed `kv_rw_1` runs from the still-running Epoch 1 owner.
    let r = rid();
    pool.take(
        q2,
        r,
        Request::Attach {
            owner: OwnerId(10),
            group: GroupId(0),
        },
    );
    let _ = pool.next_completion();
    for (idx, pos) in [1u32, 3u32].into_iter().enumerate() {
        let imp = rid();
        pool.take(
            q2,
            imp,
            Request::Import {
                owner: OwnerId(10),
                tables: vec![(0, pos, 1)],
                lender: crate::storage::Lender {
                    endpoint: None,
                    session: EPOCH1,
                    owner: OwnerId(1),
                },
                follow: false,
                transport: crate::storage::TransportCode(0),
                trace: 0,
            },
        );
        let alloc_imp = next_allocate(&mut pool).expect("import allocate in rw2");
        assert_eq!(alloc_imp.arena(), Some(u32::from(rw2)));
        crate::machine::Machine::take(&mut pool, alloc_imp.answer(vec![Some((idx as u64) * PAGE)]));
        assert_eq!(pool.next_started(), Some((q2, imp)));
        pool.ended((q2, imp), true);
        assert!(matches!(
            pool.next_completion(),
            Some((q2_out, id_out, Completion::Imported { pages }))
                if q2_out == q2 && id_out == imp && pages.len() == 1
        ));
    }

    // 3. Handover complement check: once Epoch 1 lends owner 1, `Request::Take` adopts the exact
    //    two `kv_ro` positions skipped by `Owners` (0 and 2) zero-copy into the SAME owner 10
    //    without colliding with precopied positions 1 and 3!
    let r = rid();
    pool.take(
        q1,
        r,
        Request::Lend {
            owner: OwnerId(1),
            lease: 500,
            after: vec![],
        },
    );
    assert_eq!(pool.next_completion(), Some((q1, r, Completion::Done)));

    let r = rid();
    pool.take(
        q2,
        r,
        Request::Take {
            owner: OwnerId(10),
            session: EPOCH1,
            lent: OwnerId(1),
            class: 0,
            at: 0,
            count: 5,
        },
    );
    match pool.next_completion() {
        Some((_, r_out, Completion::Taken { blocks })) if r_out == r => {
            assert_eq!(
                blocks.len(),
                1,
                "Take at 0 must adopt pos 0 in kv_ro and stop at pos 1"
            );
            assert_eq!(blocks[0][0].arena, u32::from(ro));
        }
        other => panic!("unexpected Take(0) completion: {other:?}"),
    }

    let r = rid();
    pool.take(
        q2,
        r,
        Request::Take {
            owner: OwnerId(10),
            session: EPOCH1,
            lent: OwnerId(1),
            class: 0,
            at: 2,
            count: 3,
        },
    );
    match pool.next_completion() {
        Some((_, r_out, Completion::Taken { blocks })) if r_out == r => {
            assert_eq!(
                blocks.len(),
                1,
                "Take at 2 must adopt pos 2 in kv_ro and stop at pos 3"
            );
            assert_eq!(blocks[0][0].arena, u32::from(ro));
        }
        other => panic!("unexpected Take(2) completion: {other:?}"),
    }

    assert!(pool.check().is_ok());
}

/// Regression for `S9-008`: `Snapshot` persists deferred dual-arena `unpublished` publish retry
/// entries across `snapshot()` -> `resume()` so growing `kv_ro` after restart retries the parked
/// publish instead of stranding blocks in `kv_rw`, and guarantees deterministic canonical order.
#[test]
fn snapshot_persists_unpublished_retries_and_canonical_order() {
    let (mut pool, _rw_num, ro_num) = dual_arena_pool(2, 0, 2, false);
    let q = (SERVING, 0);

    pool.take(
        q,
        RequestId(10),
        Request::Attach {
            owner: OwnerId(1),
            group: GroupId(0),
        },
    );
    let _ = pool.next_completion();
    pool.take(
        q,
        RequestId(11),
        Request::Grow {
            group: GroupId(0),
            stamp: 1,
            items: vec![(OwnerId(1), vec![(KV, 1)])],
        },
    );
    let Some(Output::Allocate(a)) = pool.next_asked() else {
        panic!("grow asks allocate");
    };
    crate::machine::Machine::take(&mut pool, a.answer(vec![Some(0)]));
    let _ = pool.next_completion();

    pool.take(
        q,
        RequestId(12),
        Request::Commit {
            owner: OwnerId(1),
            class: KV,
            at: 0,
            key: key(77),
            tokens: 16,
            after: vec![],
        },
    );
    assert_eq!(
        pool.next_completion(),
        Some((q, RequestId(12), Completion::Committed))
    );
    let pub_ask = next_allocate(&mut pool).expect("initial publish allocate in kv_ro");
    crate::machine::Machine::take(&mut pool, pub_ask.answer(vec![None]));
    while pool.next_asked().is_some() {}

    let snap1 = pool.snapshot().expect("snapshot with parked unpublished");
    let snap2 = pool.snapshot().expect("second snapshot");
    assert_eq!(
        snap1.unpublished.len(),
        1,
        "unpublished retry must be persisted"
    );
    assert_eq!(snap1.unpublished, snap2.unpublished);
    assert_eq!(snap1.sessions, snap2.sessions);
    assert_eq!(snap1.mapped, snap2.mapped);

    let (mut resumed, outstanding) = BufferPool::resume(snap1).expect("resume");
    assert!(outstanding.is_empty());
    assert!(resumed.check().is_ok());

    resumed.take(
        q,
        RequestId(13),
        Request::SetTarget {
            arena: u32::from(ro_num),
            bytes: PAGE,
        },
    );
    assert_eq!(
        resumed.next_completion(),
        Some((q, RequestId(13), Completion::Resized { bytes: PAGE }))
    );
    let retry_alloc = next_allocate(&mut resumed)
        .expect("growing kv_ro after resume must retry persisted unpublished block");
    assert_eq!(retry_alloc.demands()[0].1.arena, u32::from(ro_num));
}

#[test]
fn snapshot_preserves_unpublished_fifo_order_across_swap_removals() {
    let (mut pool, _rw_num, ro_num) = dual_arena_pool(6, 1, 2, false);
    let q = (SERVING, 0);

    pool.take(
        q,
        RequestId(10),
        Request::Attach {
            owner: OwnerId(1),
            group: GroupId(0),
        },
    );
    let _ = pool.next_completion();

    // Grow 5 pages in kv_rw: pos 0 will publish into kv_ro (filling its 1 page),
    // pos 1..=4 will park in `unpublished` and `unpublished_queues[ro]`.
    pool.take(
        q,
        RequestId(11),
        Request::Grow {
            group: GroupId(0),
            stamp: 1,
            items: vec![(OwnerId(1), vec![(KV, 5)])],
        },
    );
    let Some(Output::Allocate(a)) = pool.next_asked() else {
        panic!("grow asks allocate");
    };
    crate::machine::Machine::take(
        &mut pool,
        a.answer(vec![
            Some(0),
            Some(PAGE),
            Some(2 * PAGE),
            Some(3 * PAGE),
            Some(4 * PAGE),
        ]),
    );
    let _ = pool.next_completion();

    // Commit pos 0 and let its publish into kv_ro succeed, occupying kv_ro's single page.
    pool.take(
        q,
        RequestId(12),
        Request::Commit {
            owner: OwnerId(1),
            class: KV,
            at: 0,
            key: key(1),
            tokens: 16,
            after: vec![],
        },
    );
    let _ = pool.next_completion();
    let pub0 = next_allocate(&mut pool).expect("publish allocate for pos 0");
    crate::machine::Machine::take(&mut pool, pub0.answer(vec![Some(0)]));
    let mut moved = Vec::new();
    while let Some(out) = pool.next_asked() {
        if let Output::Move(m) = out {
            moved.push(m);
        }
    }
    assert_eq!(moved.len(), 1);
    crate::machine::Machine::take(&mut pool, moved.pop().unwrap().finished(true, vec![]));
    while pool.next_asked().is_some() {}

    // Commit pos 1..=4 while kv_ro is full -> all four park in FIFO order [1, 2, 3, 4].
    for (idx, pos) in (1u32..=4).enumerate() {
        pool.take(
            q,
            RequestId(20 + idx as u64),
            Request::Commit {
                owner: OwnerId(1),
                class: KV,
                at: pos,
                key: key(10 + pos as u8),
                tokens: 16,
                after: vec![],
            },
        );
        let _ = pool.next_completion();
        let ask = next_allocate(&mut pool).expect("publish allocate while kv_ro is full");
        crate::machine::Machine::take(&mut pool, ask.answer(vec![None]));
        while pool.next_asked().is_some() {}
    }

    // Release owner 1 so committed blocks are only held by cache, then evict pos 0 (`key(1)`)
    // from kv_ro. That frees 1 page in kv_ro, so `retry_unpublished(ro, Some(PAGE))` pops pos 1
    // via `DenseMap::remove`, which swap-removes pos 4 into slot 0 (DenseMap order becomes
    // [4, 2, 3] while FIFO queue order stays [2, 3, 4]).
    pool.take(
        q,
        RequestId(30),
        Request::Detach {
            owner: OwnerId(1),
            after: vec![],
        },
    );
    let _ = pool.next_completion();
    pool.advance(SERVING, GroupId(0), 1);
    while let Some(out) = pool.next_asked() {
        if let Output::Migrate(m) = out {
            crate::machine::Machine::take(&mut pool, m.answer(vec![]));
        }
    }
    pool.take(q, RequestId(31), Request::Evict { keys: vec![key(1)] });
    let _ = pool.next_completion();
    let take_retry_allocate = |p: &mut BufferPool| {
        while let Some(out) = p.next_asked() {
            if let Output::Allocate(a) = out {
                return a;
            }
        }
        panic!("freed kv_ro page must trigger budgeted retry_unpublished");
    };
    let pub1 = take_retry_allocate(&mut pool);
    assert_eq!(pub1.demands().len(), 1);
    assert_eq!(pub1.demands()[0].1.position, 1);
    crate::machine::Machine::take(&mut pool, pub1.answer(vec![Some(0)]));
    let mut moved1 = Vec::new();
    while let Some(out) = pool.next_asked() {
        if let Output::Move(m) = out {
            moved1.push(m);
        }
    }
    assert_eq!(moved1.len(), 1);
    crate::machine::Machine::take(&mut pool, moved1.pop().unwrap().finished(true, vec![]));
    while pool.next_asked().is_some() {}

    // Snapshot in newest format (27) and older format (26) and resume both successors.
    let snap27 = pool.snapshot().expect("format 27 snapshot");
    assert_eq!(snap27.unpublished.len(), 3);
    let mut snap26 = pool.snapshot_in(26).expect("format 26 snapshot");
    snap26.express(26).expect("express format 26");

    let (mut resumed27, _) = BufferPool::resume(snap27.clone()).expect("resume format 27");
    let snap27_again = resumed27.snapshot().expect("re-snapshot format 27");
    assert_eq!(
        snap27.unpublished, snap27_again.unpublished,
        "re-snapshotting must preserve canonical unpublished FIFO order"
    );
    let (mut resumed26, _) = BufferPool::resume(snap26).expect("resume format 26");

    // Evicting pos 1 (`key(11)`) frees one page in kv_ro (`Effect::Freed` with budget = PAGE),
    // triggering `retry_unpublished(ro, Some(PAGE))`. Predecessor and both successors must all
    // pop pos 2 (the FIFO head), not pos 4 (which DenseMap swap-remove moved to slot 0).
    let evict_ro = |p: &mut BufferPool| {
        p.take(
            q,
            RequestId(32),
            Request::Evict {
                keys: vec![key(11)],
            },
        );
        let _ = p.next_completion();
        take_retry_allocate(p)
    };
    let pred_alloc = evict_ro(&mut pool);
    let succ27_alloc = evict_ro(&mut resumed27);
    let succ26_alloc = evict_ro(&mut resumed26);

    assert_eq!(pred_alloc.demands().len(), 1);
    assert_eq!(pred_alloc.demands()[0].1.arena, u32::from(ro_num));
    assert_eq!(pred_alloc.demands()[0].1.position, 2);
    assert_eq!(succ27_alloc.demands(), pred_alloc.demands());
    assert_eq!(succ26_alloc.demands(), pred_alloc.demands());
}

/// Regression for `S9-011`: verified `composed()` merges chained moves, cancels round-trips,
/// and reports every vacated transit page without duplicates.
#[test]
fn verified_composed_merges_chains_and_cancels_cycles() {
    let p = |offset: u64| Page {
        arena: 0,
        offset,
        bytes: 1024,
    };
    let (copies, vacated) = crate::buffer_pool::pages::composed(vec![
        (p(0), Location::Page(p(1024))),
        (p(1024), Location::Page(p(2048))),
        (p(4096), Location::Page(p(8192))),
        (p(8192), Location::Page(p(4096))),
    ]);
    assert_eq!(copies, vec![(p(0), Location::Page(p(2048)))]);
    assert_eq!(vacated, vec![p(1024), p(8192)]);
}

/// Regression for `#1433` A1 + `#1436` single-source v17 snapshot:
/// When one `Grow` allocates multiple context classes into a shared page `set` in `kv_rw`,
/// committing class A pins ONLY class A's page in `rw_ledger` (emits `Output::Fixed(true)` only
/// for class A's page), leaving sibling class B's page in the same `set` movable (`0` refusals).
/// Snapshotting and resuming while class A's cross-ledger publish is in flight keeps `FORMATS` at
/// `17..=17` and reconstructs `rw_ledger`'s per-page publish pin from `ro_ledger`'s active
/// external flight.
#[test]
fn dual_arena_per_page_publish_pin_keeps_sibling_class_movable_and_restores_v17_snapshot() {
    const STATE: u8 = 2;
    assert_eq!(
        crate::buffer_pool::FORMATS,
        crate::storage::Versions::new(21, 30),
        "snapshot formats must be v21 through v30 (zero-copy repoint + transferred lends + undone sessions)"
    );

    let mut layout = paged_layout(vec![stated(
        0,
        "process a",
        1,
        vec![vec![0], vec![3], vec![0]],
    )]);
    layout.classes.push(Class {
        units: 1,
        host: Some((5, 1)),
        tensors: [2; 32],
        encoding: [0; 32],
        context: Some(Context::Appended { positions: 1 }),
        pages: vec![(PAGE, PAGE)],
    });
    layout.regions[0].reserved = 0;
    layout.regions[0].units = 0;
    layout.regions[0].limit = 16;
    let mut ro = layout.regions[0].clone();
    ro.name = "kv-ro".into();
    ro.space = "kv-ro".into();
    ro.reserved = 0;
    ro.units = 0;
    ro.limit = 16;
    let ro_idx = layout.regions.len() as u8;
    layout.regions.push(ro);
    layout.groups[0].regions[0].push(ro_idx);
    layout.groups[0].regions[2].push(ro_idx);

    let mut pool = BufferPool::new((1000, 1000));
    let opened = pool
        .admit(SERVING, &layout)
        .expect("2-class dual-arena admits");
    let rw_num = opened[0].0;
    let ro_num = opened[usize::from(ro_idx)].0;
    let segs: Vec<(Segment, u32)> = (0..4)
        .map(|ord| {
            (
                Segment {
                    epoch: 1,
                    ordinal: 200 + ord,
                },
                1,
            )
        })
        .collect();
    pool.grant_segments(ro_num, 0, &segs, None).unwrap();

    let q = (SERVING, 0);
    pool.take(
        q,
        RequestId(1),
        Request::SetTarget {
            arena: u32::from(rw_num),
            bytes: 8 * PAGE,
        },
    );
    let _ = pool.next_completion();
    pool.take(
        q,
        RequestId(2),
        Request::SetTarget {
            arena: u32::from(ro_num),
            bytes: 4 * PAGE,
        },
    );
    let _ = pool.next_completion();
    while pool.next_asked().is_some() {}

    pool.take(
        q,
        RequestId(3),
        Request::Attach {
            owner: OwnerId(1),
            group: GroupId(0),
        },
    );
    let _ = pool.next_completion();

    // Grow BOTH `KV` (class 0) and `STATE` (class 2) in ONE `Grow` item -> both blocks share `set`.
    pool.take(
        q,
        RequestId(4),
        Request::Grow {
            group: GroupId(0),
            stamp: 1,
            items: vec![(OwnerId(1), vec![(KV, 1), (STATE, 1)])],
        },
    );
    let alloc_rw = next_allocate(&mut pool).expect("grow allocates both classes in rw");
    assert_eq!(alloc_rw.demands().len(), 2);
    assert_eq!(
        alloc_rw.demands()[0].0,
        alloc_rw.demands()[1].0,
        "both classes in one Grow item share a page set"
    );
    crate::machine::Machine::take(&mut pool, alloc_rw.answer(vec![Some(0), Some(PAGE)]));
    let _ = pool.next_completion();
    while pool.next_asked().is_some() {}

    let page_kv = Page {
        arena: u32::from(rw_num),
        offset: 0,
        bytes: PAGE,
    };
    let page_state = Page {
        arena: u32::from(rw_num),
        offset: PAGE,
        bytes: PAGE,
    };

    // Commit ONLY `KV`: must emit `Output::Fixed(true)` ONLY for `page_kv` (NOT `page_state`).
    pool.take(
        q,
        RequestId(5),
        Request::Commit {
            owner: OwnerId(1),
            class: KV,
            at: 0,
            key: key(201),
            tokens: 16,
            after: vec![],
        },
    );
    assert_eq!(
        pool.next_completion(),
        Some((q, RequestId(5), Completion::Committed))
    );
    let mut fixed_events = Vec::new();
    let mut pub_alloc = None;
    while let Some(out) = pool.next_asked() {
        match out {
            Output::Fixed { pages, fixed, .. } => fixed_events.push((pages, fixed)),
            Output::Allocate(a) => pub_alloc = Some(a),
            _ => {}
        }
    }
    assert_eq!(
        fixed_events,
        vec![(vec![page_kv], true)],
        "committing KV must publish-pin ONLY KV's page, never sibling STATE in same set"
    );
    let pub_alloc = pub_alloc.expect("commit emits cross-ledger publish Allocate in ro");
    crate::machine::Machine::take(&mut pool, pub_alloc.answer(vec![Some(0)]));
    let mut pub_mv = None;
    while let Some(out) = pool.next_asked() {
        if let Output::Move(m) = out {
            pub_mv = Some(m);
        }
    }
    assert!(pub_mv.is_some(), "cross-ledger publish Move started");

    // Snapshot & resume while `KV` publish is in flight: `rw_ledger.page_pins` must be
    // reconstructed from `ro_ledger`'s external flight without persisting `page_pins`.
    let snap = pool.snapshot().expect("snapshot with in-flight publish");
    let (mut resumed, outstanding) = BufferPool::resume(snap).expect("resume v17 snapshot");
    assert!(resumed.check().is_ok());
    let resumed_pub_mv = outstanding
        .into_iter()
        .find_map(|o| match o {
            Output::Move(m) => Some(m),
            _ => None,
        })
        .expect("resumed pool re-emits in-flight publish Move");

    // Trigger `Migrate` on `rw`: moving sibling `page_state` MUST succeed with 0 refusals, while
    // moving reconstructed-pinned `page_kv` MUST be refused.
    resumed.advance(SERVING, GroupId(0), 1);
    let mut rw_mig = None;
    while let Some(out) = resumed.next_asked() {
        if let Output::Migrate(m) = out {
            if m.arena() == Some(u32::from(rw_num)) {
                rw_mig = Some(m);
            } else {
                crate::machine::Machine::take(&mut resumed, m.answer(Vec::new()));
            }
        }
    }
    let rw_mig = rw_mig.expect("Advance opens rw Migrate");
    let dst_state = Page {
        arena: u32::from(rw_num),
        offset: 2 * PAGE,
        bytes: PAGE,
    };
    let dst_kv = Page {
        arena: u32::from(rw_num),
        offset: 3 * PAGE,
        bytes: PAGE,
    };
    crate::machine::Machine::take(
        &mut resumed,
        rw_mig.answer(vec![
            (page_state, Location::Page(dst_state)),
            (page_kv, Location::Page(dst_kv)),
        ]),
    );
    let mut moved_pages = Vec::new();
    let mut refused_total: u64 = 0;
    while let Some(out) = resumed.next_asked() {
        match out {
            Output::Move(m) => {
                moved_pages.push(m.page());
                crate::machine::Machine::take(&mut resumed, m.finished(true, vec![]));
            }
            Output::Refused { count, .. } => refused_total += count,
            _ => {}
        }
    }
    assert_eq!(
        moved_pages,
        vec![page_state],
        "sibling STATE page in shared set must remain movable; KV page pin must survive v17 snapshot"
    );
    assert_eq!(
        refused_total, 1,
        "only the reconstructed-pinned KV page may be refused"
    );

    // Complete the publish move and verify clean state.
    crate::machine::Machine::take(&mut resumed, resumed_pub_mv.finished(true, vec![]));
    while resumed.next_asked().is_some() {}
    assert!(resumed.check().is_ok());
}

/// Regression for `#1433` A2 + `#1440` T3:
/// 1. When `ro` has a backlog of parked `unpublished` items and 1 page is freed (`Effect::Freed`),
///    `retry_unpublished` pops only `O(1)` work fitting `freed_bytes` instead of re-pinning and
///    retrying the entire backlog.
/// 2. When `Advance` arrives on `ro` while `Question::Publish` is open, `ro` records
///    `pending_migrate`, skips speculative `Effect::Freed` retries that would consume freshly
///    freed low-offset slots, and opens `Output::Migrate` immediately when `Publish` closes.
#[test]
fn dual_arena_freed_retry_unpublished_is_bounded_and_defers_to_pending_migrate() {
    let (mut pool, _rw_num, ro_num) = dual_arena_pool(12, 2, 12, false);
    let q = (SERVING, 0);
    let mut req: u64 = 10;
    let mut next_req = || {
        let id = RequestId(req);
        req += 1;
        id
    };

    pool.take(
        q,
        next_req(),
        Request::Attach {
            owner: OwnerId(1),
            group: GroupId(0),
        },
    );
    let _ = pool.next_completion();

    // Grow 8 blocks in `rw`.
    pool.take(
        q,
        next_req(),
        Request::Grow {
            group: GroupId(0),
            stamp: 1,
            items: vec![(OwnerId(1), vec![(KV, 8)])],
        },
    );
    let grow_alloc = next_allocate(&mut pool).expect("grow asks 8 pages in rw");
    let rw_offsets: Vec<Option<u64>> = (0..8).map(|i| Some(i * PAGE)).collect();
    crate::machine::Machine::take(&mut pool, grow_alloc.answer(rw_offsets));
    let _ = pool.next_completion();
    while pool.next_asked().is_some() {}

    // Commit blocks 0 and 1 -> published into `ro` (fills `ro`'s 2 pages at offsets 0 and PAGE).
    for i in 0u32..2 {
        pool.take(
            q,
            next_req(),
            Request::Commit {
                owner: OwnerId(1),
                class: KV,
                at: i,
                key: key(200 + i as u8),
                tokens: 16,
                after: vec![],
            },
        );
        let _ = pool.next_completion();
        let pub_alloc = next_allocate(&mut pool).expect("ro publish allocate");
        crate::machine::Machine::take(&mut pool, pub_alloc.answer(vec![Some(u64::from(i) * PAGE)]));
        let mut mv = None;
        while let Some(out) = pool.next_asked() {
            if let Output::Move(m) = out {
                mv = Some(m);
            }
        }
        crate::machine::Machine::take(&mut pool, mv.expect("publish move").finished(true, vec![]));
        while pool.next_asked().is_some() {}
    }

    // Commit blocks 2..8 while `ro` is full -> all 6 park in `unpublished`.
    for i in 2u32..8 {
        pool.take(
            q,
            next_req(),
            Request::Commit {
                owner: OwnerId(1),
                class: KV,
                at: i,
                key: key(200 + i as u8),
                tokens: 16,
                after: vec![],
            },
        );
        let _ = pool.next_completion();
        let pub_alloc = next_allocate(&mut pool).expect("full ro publish allocate");
        crate::machine::Machine::take(&mut pool, pub_alloc.answer(vec![None]));
        while pool.next_asked().is_some() {}
    }
    // Detach OwnerId(1) so cached blocks in `ro` are unheld and evictable.
    pool.take(
        q,
        next_req(),
        Request::Detach {
            owner: OwnerId(1),
            after: vec![],
        },
    );
    let _ = pool.next_completion();
    while pool.next_asked().is_some() {}

    // 1. A2 bounded `Effect::Freed`: evict 1 page (block 0) from `ro` -> `retry_unpublished` must
    //    emit ONLY 1 demand (bounded to `freed_bytes == PAGE`), NOT all 6 parked items!
    pool.take(
        q,
        next_req(),
        Request::Evict {
            keys: vec![key(200)],
        },
    );
    let _ = pool.next_completion();
    let mut ro_allocs = Vec::new();
    while let Some(out) = pool.next_asked() {
        match out {
            Output::Allocate(a) if a.arena() == Some(u32::from(ro_num)) => ro_allocs.push(a),
            Output::Migrate(m) => {
                crate::machine::Machine::take(&mut pool, m.answer(Vec::new()));
            }
            _ => {}
        }
    }
    assert_eq!(
        ro_allocs.len(),
        1,
        "single-page eviction triggers 1 bounded retry Allocate"
    );
    let bounded_alloc = ro_allocs.remove(0);
    assert_eq!(
        bounded_alloc.demands().len(),
        1,
        "Effect::Freed(1 page) must retry strictly 1 page-sized demand, leaving the other 5 parked"
    );

    // 2. T3 deferred `Migrate` + `Effect::Freed` yield: while `bounded_alloc` (`Question::Publish`)
    //    is open on `ro`, first advance step 1 -> `Advance` sees `Question::Publish` open and sets
    //    `pending_migrate = true`. Next, evict block 1 -> `Effect::Freed` observes
    //    `has_pending_migrate() == true` and skips speculative `retry_unpublished` so freshly freed
    //    low-offset slots stay available for `Migrate`. Answering `bounded_alloc` must immediately
    //    emit `Output::Migrate` on `ro` with zero `Allocate` queued behind it!
    pool.advance(SERVING, GroupId(0), 1);
    while let Some(out) = pool.next_asked() {
        if let Output::Migrate(m) = out {
            assert_ne!(
                m.arena(),
                Some(u32::from(ro_num)),
                "ro Migrate must defer while Question::Publish is open"
            );
            crate::machine::Machine::take(&mut pool, m.answer(Vec::new()));
        }
    }
    pool.take(
        q,
        next_req(),
        Request::Evict {
            keys: vec![key(201)],
        },
    );
    let _ = pool.next_completion();
    while let Some(out) = pool.next_asked() {
        assert!(
            !matches!(out, Output::Allocate(ref a) if a.arena() == Some(u32::from(ro_num))),
            "Effect::Freed while pending_migrate is set must not emit ro Allocate: {out:?}"
        );
    }

    crate::machine::Machine::take(&mut pool, bounded_alloc.answer(vec![Some(0)]));
    let mut ro_mig = None;
    let mut ro_next_alloc = None;
    while let Some(out) = pool.next_asked() {
        match out {
            Output::Migrate(m) if m.arena() == Some(u32::from(ro_num)) => ro_mig = Some(m),
            Output::Allocate(a) if a.arena() == Some(u32::from(ro_num)) => ro_next_alloc = Some(a),
            Output::Move(mv) => {
                crate::machine::Machine::take(&mut pool, mv.finished(true, vec![]));
            }
            _ => {}
        }
    }
    assert!(
        ro_next_alloc.is_none(),
        "Effect::Freed while pending_migrate is set must not enqueue Allocate ahead of Migrate"
    );
    let ro_mig =
        ro_mig.expect("closing Question::Publish must immediately emit deferred ro Migrate");
    crate::machine::Machine::take(&mut pool, ro_mig.answer(Vec::new()));
    while let Some(out) = pool.next_asked() {
        assert!(
            !matches!(out, Output::Allocate(ref a) if a.arena() == Some(u32::from(ro_num))),
            "no speculative Allocate should have been queued during pending_migrate: {out:?}"
        );
    }

    // 3. Grant additional segments to `ro` and grow via `Resize` (unbounded
    //    `retry_unpublished(ro, None)`) -> drains all remaining 5 parked items cleanly in 1 batch.
    let extra_segs: Vec<(Segment, u32)> = (0..6u32)
        .map(|ord| {
            (
                Segment {
                    epoch: 1,
                    ordinal: 300 + ord,
                },
                1,
            )
        })
        .collect();
    pool.grant_segments(ro_num, 2, &extra_segs, None).unwrap();
    let rid = next_req();
    pool.take(
        q,
        rid,
        Request::SetTarget {
            arena: u32::from(ro_num),
            bytes: 8 * PAGE,
        },
    );
    assert_eq!(
        pool.next_completion(),
        Some((q, rid, Completion::Resized { bytes: 8 * PAGE }))
    );
    let resize_alloc = next_allocate(&mut pool).expect("growing ro retries all remaining 5 items");
    assert_eq!(resize_alloc.demands().len(), 5);
    let offsets: Vec<Option<u64>> = (1..=5).map(|i| Some(i * PAGE)).collect();
    crate::machine::Machine::take(&mut pool, resize_alloc.answer(offsets));
    while let Some(out) = pool.next_asked() {
        if let Output::Move(mv) = out {
            crate::machine::Machine::take(&mut pool, mv.finished(true, vec![]));
        }
    }
    assert!(pool.check().is_ok());
}

/// Bounded close of an epoch with dual-arena `(kv_rw, kv_ro)` preserves all blocks published to
/// shared `kv_ro`, immediately hides unpublished blocks in closed `kv_rw` (including skipping
/// stale `unpublished` publish retries sourced from closed `kv_rw`), drains `kv_rw` across
/// bounded `step_maintenance` waves while retiring its ledger cleanly, and drains stale closed
/// blocks before reopening a region of the same name via `admit`.
#[test]
fn bounded_end_dual_arena_preserves_published_ro_hides_unpublished_rw_and_drains_on_reopen() {
    let key_u32 = |n: u32| -> Key {
        let mut bytes = [0u8; 32];
        bytes[..4].copy_from_slice(&n.to_le_bytes());
        bytes[4] = 0xD2;
        Key(bytes)
    };

    const TOTAL_RW: u32 = 600;
    const PUBLISHED_RO: u32 = 20;
    const BUDGET: usize = 64;

    let (mut pool, rw_num, ro_num) = dual_arena_pool(TOTAL_RW, PUBLISHED_RO, 16, false);
    let q1 = (SERVING, 0);
    let mut req: u64 = 10;
    let mut next_req = || {
        let id = RequestId(req);
        req += 1;
        id
    };

    // Populate 600 blocks in session 1's `kv_rw`.
    pool.take(
        q1,
        next_req(),
        Request::Attach {
            owner: OwnerId(1),
            group: GroupId(0),
        },
    );
    let _ = pool.next_completion();
    pool.take(
        q1,
        next_req(),
        Request::Grow {
            group: GroupId(0),
            stamp: 1,
            items: vec![(OwnerId(1), vec![(KV, TOTAL_RW)])],
        },
    );
    let grow_alloc = next_allocate(&mut pool).expect("grow asks 600 pages in rw");
    let rw_offsets: Vec<Option<u64>> = (0..TOTAL_RW).map(|i| Some(u64::from(i) * PAGE)).collect();
    crate::machine::Machine::take(&mut pool, grow_alloc.answer(rw_offsets));
    let _ = pool.next_completion();
    while pool.next_asked().is_some() {}

    // Commit first 20 blocks -> publish all 20 into `ro`.
    for i in 0..PUBLISHED_RO {
        pool.take(
            q1,
            next_req(),
            Request::Commit {
                owner: OwnerId(1),
                class: KV,
                at: i,
                key: key_u32(i + 1),
                tokens: 16,
                after: Vec::new(),
            },
        );
        let _ = pool.next_completion();
        let pub_alloc = next_allocate(&mut pool).expect("ro publish allocate");
        crate::machine::Machine::take(&mut pool, pub_alloc.answer(vec![Some(u64::from(i) * PAGE)]));
        let mut mv = None;
        while let Some(out) = pool.next_asked() {
            if let Output::Move(m) = out {
                mv = Some(m);
            }
        }
        crate::machine::Machine::take(&mut pool, mv.expect("publish move").finished(true, vec![]));
        while pool.next_asked().is_some() {}
    }

    // Commit remaining 580 blocks while `ro` is full -> they remain in `kv_rw` and park in
    // `unpublished`.
    for i in PUBLISHED_RO..TOTAL_RW {
        pool.take(
            q1,
            next_req(),
            Request::Commit {
                owner: OwnerId(1),
                class: KV,
                at: i,
                key: key_u32(i + 1),
                tokens: 16,
                after: Vec::new(),
            },
        );
        let _ = pool.next_completion();
        while let Some(out) = pool.next_asked() {
            if let Output::Allocate(a) = out {
                let n = a.demands().len();
                crate::machine::Machine::take(&mut pool, a.answer(vec![None; n]));
            }
        }
    }
    pool.take(
        q1,
        next_req(),
        Request::Detach {
            owner: OwnerId(1),
            after: Vec::new(),
        },
    );
    let _ = pool.next_completion();
    while pool.next_asked().is_some() {}

    // Open session 2 sharing `kv-ro` with its own private `kv-rw-2`.
    let mut layout2 = paged_layout(vec![stated(0, "process a", 1, vec![vec![0], vec![3]])]);
    layout2.epoch = 2;
    layout2.regions[0].name = "kv-rw-2".into();
    layout2.regions[0].space = "kv-rw-2".into();
    layout2.regions[0].reserved = 0;
    layout2.regions[0].units = 0;
    layout2.regions[0].limit = 256;
    let mut ro2 = layout2.regions[0].clone();
    ro2.name = "kv-ro".into();
    ro2.space = "kv-ro".into();
    ro2.reserved = 0;
    ro2.units = 0;
    ro2.limit = TOTAL_RW + PUBLISHED_RO + 16;
    let ro2_idx = layout2.regions.len() as u8;
    layout2.regions.push(ro2);
    layout2.groups[0].regions[0].push(ro2_idx);
    let opened2 = pool.admit(2, &layout2).expect("session 2 admits");
    let rw2_num = opened2[0].0;
    assert_eq!(opened2[usize::from(ro2_idx)].0, ro_num);
    assert_ne!(rw2_num, rw_num);

    // Session 2 takes over `kv-ro` lease and resizes `kv-rw-2`.
    let q2 = (2u32, 0u16);
    let mut req2: u64 = 1;
    let mut next_req2 = || {
        let id = RequestId(req2);
        req2 += 1;
        id
    };
    pool.take(
        q2,
        next_req2(),
        Request::Lease {
            arena: u32::from(ro_num),
        },
    );
    assert_eq!(pool.next_completion().map(|c| c.2), Some(Completion::Done));
    while pool.next_asked().is_some() {}
    pool.take(
        q2,
        next_req2(),
        Request::SetTarget {
            arena: u32::from(rw2_num),
            bytes: 200 * PAGE,
        },
    );
    assert_eq!(
        pool.next_completion().map(|c| c.2),
        Some(Completion::Resized { bytes: 200 * PAGE })
    );
    while pool.next_asked().is_some() {}

    // Close session 1 with bounded budget=64 -> must yield remainder of `kv_rw` to maintenance,
    // preserve all 20 published `kv-ro` blocks, and hide all unpublished `kv_rw` blocks immediately.
    pool.end_budgeted(SERVING, BUDGET);
    while pool.next_asked().is_some() {}
    assert!(pool.has_pending_maintenance());
    assert!(pool.check().is_ok());

    pool.take(
        q2,
        next_req2(),
        Request::Attach {
            owner: OwnerId(1),
            group: GroupId(0),
        },
    );
    let _ = pool.next_completion();
    let ro_keys: Vec<Key> = (1..=PUBLISHED_RO).map(key_u32).collect();
    pool.take(
        q2,
        next_req2(),
        Request::Pin {
            owner: OwnerId(1),
            class: KV,
            at: 0,
            keys: ro_keys,
        },
    );
    match pool.next_completion() {
        Some((q, _, Completion::Pinned { blocks, .. })) if q == q2 => {
            assert_eq!(
                blocks.len(),
                PUBLISHED_RO as usize,
                "all 20 published kv_ro blocks must stay immediately pinnable"
            );
        }
        other => panic!("expected 20 pinned ro blocks, got {other:?}"),
    }
    pool.take(
        q2,
        next_req2(),
        Request::Pin {
            owner: OwnerId(1),
            class: KV,
            at: PUBLISHED_RO,
            keys: vec![key_u32(PUBLISHED_RO + 100), key_u32(TOTAL_RW)],
        },
    );
    match pool.next_completion() {
        Some((q, _, Completion::Pinned { blocks, .. })) if q == q2 => {
            assert!(
                blocks.is_empty(),
                "unpublished blocks in closed kv_rw must be immediately invisible"
            );
        }
        other => panic!("expected 0 pinned rw blocks, got {other:?}"),
    }
    pool.take(
        q2,
        next_req2(),
        Request::Detach {
            owner: OwnerId(1),
            after: Vec::new(),
        },
    );
    let _ = pool.next_completion();

    // Evict 1 block from `ro` mid-drain -> `Effect::Freed` runs `retry_unpublished(ro)` which must
    // drop stale unpublished items from closed `kv_rw` instead of emitting stale `ro` allocates.
    pool.take(
        q2,
        next_req2(),
        Request::Evict {
            keys: vec![key_u32(1)],
        },
    );
    let _ = pool.next_completion();
    while let Some(out) = pool.next_asked() {
        assert!(
            !matches!(out, Output::Allocate(ref a) if a.arena() == Some(u32::from(ro_num))),
            "stale unpublished items from closed kv_rw must not trigger ro Allocate: {out:?}"
        );
    }

    // Drain remaining `kv_rw` blocks via bounded `step_maintenance`.
    let mut waves = 0usize;
    while pool.step_maintenance(BUDGET) {
        while pool.next_asked().is_some() {}
        waves += 1;
        assert!(waves < 32);
    }
    while pool.next_asked().is_some() {}
    assert!(!pool.has_pending_maintenance());
    assert!(pool.check().is_ok());
    assert_eq!(
        cached_keys(&pool).0.len(),
        (PUBLISHED_RO - 1) as usize,
        "only the 19 surviving kv_ro blocks should remain after kv_rw finishes draining"
    );

    // Populate 180 unpublished blocks in session 2's `kv-rw-2`, close with budget=32 so `kv-rw-2`
    // is mid-drain, then immediately reopen a session 3 naming `"kv-rw-2"` by the same name:
    // `admit` must drain stale closed blocks before reopening so zero stale blocks resurrect.
    pool.take(
        q2,
        next_req2(),
        Request::Attach {
            owner: OwnerId(2),
            group: GroupId(0),
        },
    );
    let _ = pool.next_completion();
    pool.take(
        q2,
        next_req2(),
        Request::Grow {
            group: GroupId(0),
            stamp: 1,
            items: vec![(OwnerId(2), vec![(KV, 180)])],
        },
    );
    let grow2 = next_allocate(&mut pool).expect("grow asks 180 pages in rw2");
    let rw2_offsets: Vec<Option<u64>> = (0..180u32).map(|i| Some(u64::from(i) * PAGE)).collect();
    crate::machine::Machine::take(&mut pool, grow2.answer(rw2_offsets));
    let _ = pool.next_completion();
    for i in 0..180u32 {
        pool.take(
            q2,
            next_req2(),
            Request::Commit {
                owner: OwnerId(2),
                class: KV,
                at: i,
                key: key_u32(10_000 + i),
                tokens: 16,
                after: Vec::new(),
            },
        );
        let _ = pool.next_completion();
        while let Some(out) = pool.next_asked() {
            if let Output::Allocate(a) = out {
                let n = a.demands().len();
                crate::machine::Machine::take(&mut pool, a.answer(vec![None; n]));
            }
        }
    }
    pool.take(
        q2,
        next_req2(),
        Request::Detach {
            owner: OwnerId(2),
            after: Vec::new(),
        },
    );
    let _ = pool.next_completion();
    while pool.next_asked().is_some() {}

    pool.end_budgeted(2, 32);
    while pool.next_asked().is_some() {}
    assert!(pool.has_pending_maintenance());

    // Reopen `"kv-rw-2"` by the same name in session 3 while its close drain is still queued.
    let mut layout3 = layout2;
    layout3.epoch = 3;
    let opened3 = pool
        .admit(3, &layout3)
        .expect("reopening mid-drain region by name must drain and admit cleanly");
    assert_eq!(opened3[0].0, rw2_num);
    assert!(!pool.has_pending_maintenance());
    assert!(pool.check().is_ok());

    let q3 = (3u32, 0u16);
    pool.take(
        q3,
        RequestId(1),
        Request::Attach {
            owner: OwnerId(1),
            group: GroupId(0),
        },
    );
    let _ = pool.next_completion();
    pool.take(
        q3,
        RequestId(2),
        Request::Pin {
            owner: OwnerId(1),
            class: KV,
            at: 0,
            keys: vec![key_u32(10_100), key_u32(10_179)],
        },
    );
    match pool.next_completion() {
        Some((q, _, Completion::Pinned { blocks, .. })) if q == q3 => {
            assert!(
                blocks.is_empty(),
                "reopening a mid-drain region by name must never resurrect stale blocks"
            );
        }
        other => panic!("expected empty Pinned completion, got {other:?}"),
    }
    while pool.next_asked().is_some() {}
    let snap = pool
        .snapshot()
        .expect("snapshot after reopen drain succeeds");
    let (restored, _) = BufferPool::resume(snap).expect("resume succeeds");
    assert!(restored.check().is_ok());
}

/// Verifies the exact boundary between unnamed retained region withdrawal and active-lessee
/// synchronization:
/// 1. When an unnamed retained `kv_ro` region has a segment withdrawal blocked by a peer borrow,
///    its background withdrawal ceiling (`target_units`) survives snapshot/resume and converges
///    automatically once the borrow releases (`!has_active_lessee`).
/// 2. When a successor session admits and takes over the lease of that retained `kv_ro` region
///    before the borrow releases, the background withdrawal ceiling is cancelled so the active
///    lessee's capacity is never silently shrunk when the borrow later ends.
#[test]
fn unnamed_retained_withdraw_converges_on_borrow_release_and_cancels_on_session_takeover() {
    const EPOCH1: u32 = 1;
    const EPOCH2: u32 = 2;
    const PEER: u64 = 77;

    let make_layout = |epoch: u64, rw_tag: &str| {
        let mut layout = paged_layout(vec![stated(0, "process a", 1, vec![vec![0], vec![3]])]);
        layout.epoch = epoch;
        layout.regions[0].name = format!("kv-rw-{rw_tag}");
        layout.regions[0].space = format!("kv-rw-{rw_tag}");
        layout.regions[0].reserved = 0;
        layout.regions[0].units = 0;
        layout.regions[0].limit = 8;
        let mut ro = layout.regions[0].clone();
        ro.name = "kv-ro".into();
        ro.space = "kv-ro".into();
        ro.reserved = 0;
        ro.units = 0;
        ro.limit = 8;
        let ro_idx = layout.regions.len() as u8;
        layout.regions.push(ro);
        layout.groups[0].regions[0].push(ro_idx);
        (layout, ro_idx)
    };

    let build_with_borrowed_tail = || {
        let mut pool = BufferPool::new((1000, 1000));
        let (layout1, ro_idx) = make_layout(1, "e1");
        let opened1 = pool.admit(EPOCH1, &layout1).expect("epoch 1 admits");
        let rw_num = opened1[0].0;
        let ro_num = opened1[usize::from(ro_idx)].0;
        let seg0 = Segment {
            epoch: 1,
            ordinal: 0,
        };
        let seg1 = Segment {
            epoch: 1,
            ordinal: 1,
        };
        pool.grant_segments(ro_num, 0, &[(seg0, 1), (seg1, 1)], Some(1))
            .expect("grant ro segments");

        let q1 = (EPOCH1, 0);
        pool.take(
            q1,
            RequestId(1),
            Request::SetTarget {
                arena: u32::from(rw_num),
                bytes: 2 * PAGE,
            },
        );
        let _ = pool.next_completion();
        pool.take(
            q1,
            RequestId(2),
            Request::SetTarget {
                arena: u32::from(ro_num),
                bytes: 2 * PAGE,
            },
        );
        let _ = pool.next_completion();

        pool.take(
            q1,
            RequestId(3),
            Request::Attach {
                owner: OwnerId(1),
                group: GroupId(0),
            },
        );
        let _ = pool.next_completion();
        pool.take(
            q1,
            RequestId(4),
            Request::Grow {
                group: GroupId(0),
                stamp: 1,
                items: vec![(OwnerId(1), vec![(0, 2)])],
            },
        );
        let alloc1 = next_allocate(&mut pool).expect("grow allocate");
        crate::machine::Machine::take(&mut pool, alloc1.answer(vec![Some(0), Some(PAGE)]));
        let _ = pool.next_completion();

        for (rid, at, k, ro_off) in [(5, 0, 51, 0), (6, 1, 52, PAGE)] {
            pool.take(
                q1,
                RequestId(rid),
                Request::Commit {
                    owner: OwnerId(1),
                    class: 0,
                    at,
                    key: key(k),
                    tokens: 1,
                    after: vec![],
                },
            );
            let _ = pool.next_completion();
            let pub_req = next_allocate(&mut pool).expect("publish key");
            crate::machine::Machine::take(&mut pool, pub_req.answer(vec![Some(ro_off)]));
            let Some(Output::Move(mv)) = pool.next_asked() else {
                panic!("move key({k})");
            };
            crate::machine::Machine::take(&mut pool, mv.finished(true, vec![]));
            while pool.next_asked().is_some() {}
        }

        // Lend owner 1 (holding published `key(52)` in `seg1`) and let `PEER` borrow it before
        // `EPOCH1` closes, keeping `seg1` pinned in the unnamed retained `kv_ro`.
        pool.take(
            q1,
            RequestId(7),
            Request::Lend {
                owner: OwnerId(1),
                lease: 10_000,
                after: vec![],
            },
        );
        assert_eq!(
            pool.next_completion(),
            Some((q1, RequestId(7), Completion::Done))
        );
        assert!(pool.borrow(PEER, EPOCH1, OwnerId(1)).is_some());

        pool.end(EPOCH1);
        while pool.next_asked().is_some() {}
        assert_eq!(pool.region_units(ro_num), 2);

        // Withdrawing `seg1` while borrowed cannot remove the segment yet, but records the
        // background withdrawal ceiling (`target_units = Some(1)`) on unnamed `ro_num`.
        assert!(pool.withdraw_segment(ro_num, seg1, None).is_err());
        assert_eq!(pool.region_units(ro_num), 2);
        assert!(!pool.tail_free(ro_num, seg1));
        assert_eq!(pool.tail_occupants(ro_num, seg1), [(ro_num, 1)]);
        (pool, ro_idx, ro_num, seg1)
    };

    // Part A: no active session takes over; withdrawal ceiling persists across format-18
    // snapshot/resume and converges automatically once `PEER` releases its borrow.
    {
        let (pool, _, ro_num, seg1) = build_with_borrowed_tail();
        let snap = pool.snapshot().expect("snapshot unnamed pending withdraw");
        let (mut pool, _) = BufferPool::resume(snap).expect("resume unnamed pending withdraw");
        assert_eq!(pool.region_units(ro_num), 2);

        assert!(pool.release_borrows(PEER, (EPOCH1, OwnerId(1))));
        while pool.next_asked().is_some() {}
        assert_eq!(
            pool.region_units(ro_num),
            1,
            "unnamed retained region must converge automatically once borrow releases"
        );
        assert!(pool.tail_free(ro_num, seg1));
        assert!(pool.tail_occupants(ro_num, seg1).is_empty());
        pool.withdraw_segment(ro_num, seg1, None)
            .expect("seg1 withdrawal must now succeed");
        assert_eq!(pool.segments_of(ro_num).len(), 1);
        assert!(pool.check().is_ok());
    }

    // Part B: `EPOCH2` admits and takes over the lease of `ro_num` before `PEER` releases its
    // borrow. Lease takeover cancels the unnamed withdrawal ceiling so releasing the borrow never
    // silently shrinks `ro_num` behind `EPOCH2`'s allocator, and `EPOCH2` can place at offset
    // `PAGE` with zero `Output::Refused`.
    {
        let (mut pool, ro_idx, ro_num, _) = build_with_borrowed_tail();
        let (layout2, _) = make_layout(2, "e2");
        let opened2 = pool.admit(EPOCH2, &layout2).expect("epoch 2 admits");
        let rw2_num = opened2[0].0;
        assert_eq!(opened2[usize::from(ro_idx)], (ro_num, 2));

        assert!(pool.release_borrows(PEER, (EPOCH1, OwnerId(1))));
        while pool.next_asked().is_some() {}
        assert_eq!(
            pool.region_units(ro_num),
            2,
            "active lessee must never be silently shrunk by a superseded unnamed withdraw"
        );

        let q2 = (EPOCH2, 0);
        pool.take(
            q2,
            RequestId(1),
            Request::SetTarget {
                arena: u32::from(rw2_num),
                bytes: PAGE,
            },
        );
        let _ = pool.next_completion();
        pool.take(
            q2,
            RequestId(2),
            Request::Attach {
                owner: OwnerId(10),
                group: GroupId(0),
            },
        );
        let _ = pool.next_completion();
        pool.take(
            q2,
            RequestId(3),
            Request::Evict {
                keys: vec![key(52)],
            },
        );
        let _ = pool.next_completion();
        while pool.next_asked().is_some() {}

        pool.take(
            q2,
            RequestId(4),
            Request::Grow {
                group: GroupId(0),
                stamp: 1,
                items: vec![(OwnerId(10), vec![(0, 1)])],
            },
        );
        let alloc2 = next_allocate(&mut pool).expect("epoch 2 grow allocate");
        crate::machine::Machine::take(&mut pool, alloc2.answer(vec![Some(0)]));
        let _ = pool.next_completion();
        pool.take(
            q2,
            RequestId(5),
            Request::Commit {
                owner: OwnerId(10),
                class: 0,
                at: 0,
                key: key(53),
                tokens: 1,
                after: vec![],
            },
        );
        let _ = pool.next_completion();
        let pub2 = next_allocate(&mut pool).expect("epoch 2 publish allocate");
        crate::machine::Machine::take(&mut pool, pub2.answer(vec![Some(PAGE)]));
        let mut moved = None;
        while let Some(out) = pool.next_asked() {
            match out {
                Output::Move(mv) => moved = Some(mv),
                Output::Refused { .. } => {
                    panic!("active lessee publish at offset PAGE must not be refused: {out:?}")
                }
                _ => {}
            }
        }
        let mv = moved.expect("publish move into ro offset PAGE must succeed");
        crate::machine::Machine::take(&mut pool, mv.finished(true, vec![]));
        while pool.next_asked().is_some() {}
        assert_eq!(pool.region_units(ro_num), 2);
        assert!(pool.check().is_ok());
    }
}

/// The layout of engine epoch `epoch` over one process: its KV units (region 0), its group's
/// slot rows (1), a product buffer (2) and a host KV region (3). The device regions are the
/// epoch's own, named with their spaces by the epoch as an engine names each epoch's mutable
/// arena and slot rows; the host region is every epoch's.
fn epoch_layout(epoch: u64) -> crate::storage::Open {
    let mut layout = processes_layout(vec![stated(0, "process a", 1, vec![vec![0], vec![2]])]);
    layout.epoch = epoch;
    // The regions the group names: the second process's slot rows and products are dropped.
    layout.regions.remove(4);
    layout.regions.remove(2);
    layout.classes[0].host = Some((3, 1));
    for region in &mut layout.regions {
        if matches!(region.tier, Medium::Device) {
            region.name = format!("{} {epoch}", region.name);
            region.space = region.name.clone();
        }
    }
    layout
}

/// A segmented read-only arena every epoch shares, granted its segments from unit 0 as an
/// engine grants a successor's, added to `layout`; returns the region's index in the layout.
fn with_shared_arena(layout: &mut crate::storage::Open) -> usize {
    let mut shared = layout.regions[0].clone();
    shared.name = "kv-ro".into();
    shared.space = "kv-ro".into();
    shared.reserved = 0;
    shared.units = 0;
    shared.limit = 1_000;
    layout.regions.push(shared);
    layout.regions.len() - 1
}

/// A long-lived pool admits epochs without end, each stating spaces of its own: a space no
/// region, borrow or segment holds any more leaves its number to a new one, so every epoch is
/// admitted, the spaces never share memory, and the shared arena's grants from its next unit are
/// admitted all along.
#[test]
fn epochs_without_end_are_admitted_and_their_spaces_never_share_memory() {
    let mut pool = BufferPool::new((1_000, 1_000));
    let mut first = epoch_layout(0);
    let shared = with_shared_arena(&mut first);
    let opened = pool
        .admit(SERVING, &first)
        .expect("the first epoch is admitted");
    let ro = opened[shared].0;

    // More epochs than a byte numbers spaces, each with five device spaces of its own.
    for epoch in 1..=300_u32 {
        let client = SERVING + epoch;
        pool.admit(client, &epoch_layout(u64::from(epoch)))
            .unwrap_or_else(|refusal| panic!("epoch {epoch} is refused: {refusal}"));
        pool.grant_segments(
            ro,
            epoch - 1,
            &[(
                Segment {
                    epoch: u64::from(epoch),
                    ordinal: 0,
                },
                1,
            )],
            Some(u64::from(epoch)),
        )
        .unwrap_or_else(|refusal| {
            panic!("the shared arena's grant in epoch {epoch} is refused: {refusal}")
        });
        pool.check()
            .unwrap_or_else(|inconsistency| panic!("after epoch {epoch}: {inconsistency}"));
        pool.end(client);
        pool.check()
            .unwrap_or_else(|inconsistency| panic!("after epoch {epoch} ended: {inconsistency}"));
    }
    assert_eq!(pool.segments_of(ro).len(), 300);
}

/// Spaces a segment still holds keep their numbers; once every number holds a space, a layout
/// that states another new space is refused with the reason, and the pool is unchanged by it.
#[test]
fn a_layout_is_refused_once_every_space_number_holds_a_space() {
    let mut pool = BufferPool::new((1_000, 1_000));
    let mut refusal = None;
    for epoch in 1..=300_u32 {
        let client = SERVING + epoch;
        // An epoch whose only device region states a segmented space of its own, which keeps
        // its segment, and so its space, after the epoch ends.
        let mut layout = epoch_layout(u64::from(epoch));
        let kept = with_shared_arena(&mut layout);
        layout.regions[kept].name = format!("kv-ro {epoch}");
        layout.regions[kept].space = format!("kv-ro {epoch}");
        match pool.admit(client, &layout) {
            Ok(opened) => {
                pool.grant_segments(
                    opened[kept].0,
                    0,
                    &[(
                        Segment {
                            epoch: u64::from(epoch),
                            ordinal: 0,
                        },
                        1,
                    )],
                    Some(u64::from(epoch)),
                )
                .unwrap_or_else(|refusal| {
                    panic!("the grant in epoch {epoch} is refused: {refusal}")
                });
                pool.end(client);
            }
            Err(reason) => {
                refusal = Some((epoch, reason));
                break;
            }
        }
        pool.check()
            .unwrap_or_else(|inconsistency| panic!("after epoch {epoch}: {inconsistency}"));
    }
    let (epoch, reason) = refusal.expect("a layout is refused before every number is spent");
    assert!(
        reason.contains("256 memory spaces at once"),
        "epoch {epoch}: {reason}"
    );
    pool.check()
        .expect("the refused layout leaves the pool consistent");
}

/// Regression for the two-host rollback livelock: when a cross-ledger `Question::Publish`
/// targeting `kv_ro` is answered with a free offset, but the publish move cannot start (for
/// instance because a peer session opened during a rolled-back update still names the page set in
/// `kv_ro`, making the set fixed), the arena returns that unused destination offset via
/// `Deallocate` and keeps the demand in `unpublished`. Returning an unused allocation answer must
/// not trigger `Effect::Freed -> retry_unpublished`, or the pool spins forever emitting
/// `Output::Allocate` on every answer and starving subsequent `SetTarget` requests on `kv_ro`.
#[test]
fn dual_arena_unstarted_publish_deallocate_does_not_spin_after_rollback_lease() {
    const STATE: u8 = 2;
    const TARGET: u32 = SERVING + 1;

    let make_layout = |epoch: u32| {
        let mut layout = paged_layout(vec![stated(
            0,
            "process a",
            1,
            vec![vec![0], vec![3], vec![0]],
        )]);
        layout.classes.push(Class {
            units: 1,
            host: Some((5, 1)),
            tensors: [2; 32],
            encoding: [0; 32],
            context: Some(Context::Appended { positions: 1 }),
            pages: vec![(PAGE, PAGE)],
        });
        layout.regions[0].name = format!("kv-rw-{epoch}");
        layout.regions[0].space = format!("kv-rw-{epoch}");
        layout.regions[0].reserved = 0;
        layout.regions[0].units = 0;
        layout.regions[0].limit = 16;
        let mut ro = layout.regions[0].clone();
        ro.name = "kv-ro".into();
        ro.space = "kv-ro".into();
        ro.reserved = 0;
        ro.units = 0;
        ro.limit = 16;
        let ro_idx = layout.regions.len() as u8;
        layout.regions.push(ro);
        layout.groups[0].regions[0].push(ro_idx);
        layout.groups[0].regions[2].push(ro_idx);
        (layout, ro_idx)
    };

    let (layout1, ro_idx) = make_layout(1);
    let mut pool = BufferPool::new((1000, 1000));
    let opened1 = pool.admit(SERVING, &layout1).expect("epoch 1 admits");
    let rw_num = opened1[0].0;
    let ro_num = opened1[usize::from(ro_idx)].0;
    let segs: Vec<(Segment, u32)> = (0..6)
        .map(|ord| {
            (
                Segment {
                    epoch: 1,
                    ordinal: 200 + ord,
                },
                1,
            )
        })
        .collect();
    pool.grant_segments(ro_num, 0, &segs, None).unwrap();

    let q1 = (SERVING, 0);
    pool.take(
        q1,
        RequestId(1),
        Request::SetTarget {
            arena: u32::from(rw_num),
            bytes: 8 * PAGE,
        },
    );
    let _ = pool.next_completion();
    pool.take(
        q1,
        RequestId(2),
        Request::SetTarget {
            arena: u32::from(ro_num),
            bytes: 4 * PAGE,
        },
    );
    let _ = pool.next_completion();
    while pool.next_asked().is_some() {}

    // Epoch 1 grows both `KV` and `STATE` (2 positions each) in one `Grow` item so all four
    // blocks share one page set.
    pool.take(
        q1,
        RequestId(3),
        Request::Attach {
            owner: OwnerId(1),
            group: GroupId(0),
        },
    );
    let _ = pool.next_completion();
    pool.take(
        q1,
        RequestId(4),
        Request::Grow {
            group: GroupId(0),
            stamp: 1,
            items: vec![(OwnerId(1), vec![(KV, 2), (STATE, 2)])],
        },
    );
    let alloc_rw = next_allocate(&mut pool).expect("grow allocates both classes in rw");
    crate::machine::Machine::take(
        &mut pool,
        alloc_rw.answer(vec![Some(0), Some(PAGE), Some(2 * PAGE), Some(3 * PAGE)]),
    );
    let _ = pool.next_completion();
    while pool.next_asked().is_some() {}

    // Commit `KV` pos 0 and complete its publish move into `kv_ro`, so `kv_ro` holds a live page
    // of `set`.
    pool.take(
        q1,
        RequestId(5),
        Request::Commit {
            owner: OwnerId(1),
            class: KV,
            at: 0,
            key: key(211),
            tokens: 16,
            after: vec![],
        },
    );
    let _ = pool.next_completion();
    let pub_kv = next_allocate(&mut pool).expect("KV publish asks kv_ro");
    crate::machine::Machine::take(&mut pool, pub_kv.answer(vec![Some(0)]));
    let mut mv_kv = None;
    while let Some(out) = pool.next_asked() {
        if let Output::Move(m) = out {
            mv_kv = Some(m);
        }
    }
    let mv_kv = mv_kv.expect("KV publish starts a move");
    crate::machine::Machine::take(&mut pool, mv_kv.finished(true, vec![]));
    while pool.next_asked().is_some() {}

    // Epoch 2 (update target) opens mapping the shared `kv_ro` and takes its lease.
    let (layout2, _) = make_layout(2);
    let opened2 = pool.admit(TARGET, &layout2).expect("epoch 2 admits");
    assert_eq!(opened2[usize::from(ro_idx)].0, ro_num);
    let q2 = (TARGET, 0);
    pool.take(
        q2,
        RequestId(1),
        Request::Lease {
            arena: u32::from(ro_num),
        },
    );
    let _ = pool.next_completion();
    while pool.next_asked().is_some() {}

    // Rollback: Epoch 1 takes the lease of `kv_ro` back while Epoch 2 is still open, fixing the
    // page set in `kv_ro` (Epoch 2's session still names every block live in `kv_ro`).
    pool.take(
        q1,
        RequestId(6),
        Request::Lease {
            arena: u32::from(ro_num),
        },
    );
    let _ = pool.next_completion();
    while pool.next_asked().is_some() {}

    // Epoch 1 commits `STATE` pos 0 first (parks it in `unpublished` because `set` is fixed),
    // then commits `STATE` pos 1 (same fixed `set`): returning pos 1's unused destination offset
    // via `Deallocate` MUST NOT trigger `Effect::Freed -> retry_unpublished` to pop pos 0 and
    // spin forever in a ping-pong Allocate/Deallocate livelock!
    pool.take(
        q1,
        RequestId(7),
        Request::Commit {
            owner: OwnerId(1),
            class: STATE,
            at: 0,
            key: key(212),
            tokens: 16,
            after: vec![],
        },
    );
    let _ = pool.next_completion();
    let alloc0 = next_allocate(&mut pool).expect("STATE pos 0 publish asks kv_ro");
    crate::machine::Machine::take(&mut pool, alloc0.answer(vec![Some(PAGE)]));
    while pool.next_asked().is_some() {}

    pool.take(
        q1,
        RequestId(8),
        Request::Commit {
            owner: OwnerId(1),
            class: STATE,
            at: 1,
            key: key(213),
            tokens: 16,
            after: vec![],
        },
    );
    let _ = pool.next_completion();
    let alloc = next_allocate(&mut pool).expect("STATE pos 1 publish asks kv_ro");

    // Answering with a free offset cannot start the move while `set` is fixed by Epoch 2: the
    // unused destination offset must be returned via `Completion::Undone` (never `Output::Freed`)
    // and MUST NOT immediately emit another `Output::Allocate` (which would ping-pong pos 0 <->
    // pos 1 forever!).
    {
        crate::machine::Machine::take(&mut pool, alloc.answer(vec![Some(PAGE)]));
        let mut returned_undone = false;
        while let Some((queue, id, comp)) = pool.next_completion() {
            if queue == q1
                && id == RequestId(0)
                && let Completion::Undone { pages } = comp
                && pages
                    .iter()
                    .any(|p| p.arena == u32::from(ro_num) && p.offset == PAGE)
            {
                returned_undone = true;
            }
        }
        let mut unexpected_freed = 0usize;
        let mut follow_up_allocs = 0usize;
        while let Some(out) = pool.next_asked() {
            match out {
                Output::Freed { queue, .. } if queue == q1 => {
                    unexpected_freed += 1;
                }
                Output::Allocate(_) => {
                    follow_up_allocs += 1;
                }
                _ => {}
            }
        }
        assert!(
            returned_undone,
            "the unused destination offset of an unstarted publish must be returned via Completion::Undone"
        );
        assert_eq!(
            unexpected_freed, 0,
            "returning an unused publish offset must not emit Output::Freed on v27 sessions"
        );
        assert_eq!(
            follow_up_allocs, 0,
            "returning an unused publish offset must not self-trigger another Allocate (livelock)"
        );
    }

    // Once Epoch 2 closes, the set is no longer fixed and a subsequent resize publishes `STATE`
    // cleanly into `kv_ro`.
    pool.end(TARGET);
    while pool.next_asked().is_some() {}
    pool.take(
        q1,
        RequestId(9),
        Request::SetTarget {
            arena: u32::from(ro_num),
            bytes: 6 * PAGE,
        },
    );
    let _ = pool.next_completion();
    let pub_after_close = next_allocate(&mut pool)
        .expect("after peer closes, growing kv_ro retries and publishes STATE");
    assert_eq!(pub_after_close.demands().len(), 2);
    crate::machine::Machine::take(
        &mut pool,
        pub_after_close.answer(vec![Some(PAGE), Some(2 * PAGE)]),
    );
    let mut moves = Vec::new();
    while let Some(out) = pool.next_asked() {
        if let Output::Move(m) = out {
            moves.push(m);
        }
    }
    assert_eq!(
        moves.len(),
        2,
        "both STATE blocks start publish moves once peer session closed"
    );
    for mv in moves {
        crate::machine::Machine::take(&mut pool, mv.finished(true, vec![]));
        while pool.next_asked().is_some() {}
    }
    pool.check()
        .expect("pool remains consistent after rollback publish");
}

/// Opening a device region unsegmented with non-zero initial units (`segments` empty) records
/// those initial units as the session's mapped extent (`topology.mapped`): when a newer epoch
/// later grants tail segments past them, the earlier session keeps its initial mapped extent so
/// `active_peer_cap` reports that extent (not 0), `List` and `Pin` keep serving blocks within
/// the initial extent, and `List` and `Pin` both exclude blocks placed in the newer epoch's tail
/// segments.
#[test]
fn unsegmented_open_retains_initial_mapped_extent_when_successor_grants_tail_segments() {
    let mut pool = BufferPool::new((1_000, 1_000));
    let mut layout1 = paged_layout(vec![stated(0, "process a", 1, vec![vec![0], vec![3]])]);
    layout1.regions[0].units = 4;
    layout1.regions[0].limit = 8;
    layout1.regions[1].units = 4;
    layout1.regions[1].limit = 5;
    pool.admit(1, &layout1).unwrap();
    let units_reg = pool.region_number("units").unwrap();

    // Epoch 1 closes admission (drains) so Epoch 2 may grow past Epoch 1's 4 initial units.
    let (q1, q2) = ((1, 0), (2, 0));
    pool.take(q1, RequestId(1), Request::Admission { open: false });
    assert_eq!(
        pool.next_completion(),
        Some((q1, RequestId(1), Completion::Done))
    );

    let mut layout2 = layout1.clone();
    layout2.epoch = 2;
    layout2.regions[0].units = 8;
    pool.admit(2, &layout2).unwrap();
    let seg2_1 = Segment {
        epoch: 2,
        ordinal: 1,
    };
    pool.grant_segments(units_reg, 4, &[(seg2_1, 4)], Some(2))
        .unwrap();
    while pool.next_asked().is_some() {}

    // Epoch 2 grows to 8 units, places one block inside Epoch 1's [0..4) extent (offset 2*PAGE)
    // and one block past it in Epoch 2's tail segment (offset 5*PAGE), then commits both.
    pool.take(
        q2,
        RequestId(1),
        Request::Lease {
            arena: u32::from(units_reg),
        },
    );
    assert_eq!(
        pool.next_completion(),
        Some((q2, RequestId(1), Completion::Done))
    );
    while pool.next_asked().is_some() {}
    pool.take(
        q2,
        RequestId(2),
        Request::SetTarget {
            arena: u32::from(units_reg),
            bytes: 8 * PAGE,
        },
    );
    assert_eq!(
        pool.next_completion(),
        Some((q2, RequestId(2), Completion::Resized { bytes: 8 * PAGE }))
    );
    pool.take(
        q2,
        RequestId(3),
        Request::Attach {
            owner: OwnerId(1),
            group: GroupId(0),
        },
    );
    assert!(matches!(
        pool.next_completion(),
        Some((q, RequestId(3), Completion::Attached { .. })) if q == q2
    ));
    pool.take(
        q2,
        RequestId(4),
        Request::Grow {
            group: GroupId(0),
            stamp: 1,
            items: vec![(OwnerId(1), vec![(KV, 2)])],
        },
    );
    let Some(Output::Allocate(alloc_q)) = pool.next_asked() else {
        panic!("Grow asks Allocate");
    };
    crate::machine::Machine::take(
        &mut pool,
        alloc_q.answer(vec![Some(2 * PAGE), Some(5 * PAGE)]),
    );
    let _ = pool.next_completion();
    pool.take(
        q2,
        RequestId(5),
        Request::Commit {
            owner: OwnerId(1),
            class: KV,
            at: 0,
            key: key(10),
            tokens: 16,
            after: Vec::new(),
        },
    );
    assert_eq!(
        pool.next_completion(),
        Some((q2, RequestId(5), Completion::Committed))
    );
    pool.take(
        q2,
        RequestId(6),
        Request::Commit {
            owner: OwnerId(1),
            class: KV,
            at: 1,
            key: key(11),
            tokens: 16,
            after: Vec::new(),
        },
    );
    assert_eq!(
        pool.next_completion(),
        Some((q2, RequestId(6), Completion::Committed))
    );

    // Epoch 1 resumes admission: its active peer cap for Epoch 2 must be its initial 4 units
    // (not 0), `List` must include only the in-range block `key(10)` (excluding `key(11)` at
    // 5*PAGE), and `Pin` must pin `key(10)` while stopping before `key(11)`.
    pool.take(q1, RequestId(2), Request::Admission { open: true });
    assert_eq!(
        pool.next_completion(),
        Some((q1, RequestId(2), Completion::Done))
    );
    assert_eq!(pool.active_peer_cap(2, units_reg), Some(4));

    pool.take(q1, RequestId(3), Request::List);
    let listed = match pool.next_completion() {
        Some((q, RequestId(3), Completion::Listing { keys })) if q == q1 => keys,
        other => panic!("expected Listing for epoch 1, got {other:?}"),
    };
    assert!(
        listed.iter().any(|(k, ..)| *k == key(10)),
        "in-range block at 2*PAGE must appear in epoch 1's List: {listed:?}"
    );
    assert!(
        !listed.iter().any(|(k, ..)| *k == key(11)),
        "tail block at 5*PAGE past epoch 1's 4 mapped units must not appear in List: {listed:?}"
    );

    pool.take(
        q1,
        RequestId(4),
        Request::Attach {
            owner: OwnerId(2),
            group: GroupId(0),
        },
    );
    assert!(matches!(
        pool.next_completion(),
        Some((q, RequestId(4), Completion::Attached { .. })) if q == q1
    ));
    pool.take(
        q1,
        RequestId(5),
        Request::Pin {
            owner: OwnerId(2),
            class: KV,
            at: 0,
            keys: vec![key(10), key(11)],
        },
    );
    match pool.next_completion() {
        Some((q, RequestId(5), Completion::Pinned { blocks, host: 0 })) if q == q1 => {
            assert_eq!(
                blocks.len(),
                1,
                "epoch 1 must pin key(10) within [0..4) and stop before key(11) at 5*PAGE: {blocks:?}"
            );
            assert_eq!(blocks[0][0].offset, 2 * PAGE);
        }
        other => panic!("expected 1 pinned block for epoch 1, got {other:?}"),
    }
    pool.check().unwrap();
}

/// Regression for `#462`/`#475`: when `kv_ro` is full (or under a shrink bound) while an open
/// `Question::Publish` is in flight and N more blocks commit in `kv_rw` (queueing N batches in
/// `ro_ledger.pending_publishes` and pinning `PUBLISH_PIN` on `kv_rw`), answering the open publish
/// with `[None]` must drain ALL queued same-arena publish batches to `unpublished` in one pass,
/// emit ZERO follow-up `Output::Allocate` upcalls, unpin `PUBLISH_PIN` on `kv_rw` immediately, and
/// preserve strict FIFO retry ordering on subsequent `Effect::Freed` and `Resize` growth.
#[test]
fn dual_arena_publish_refusal_drains_queued_publishes_and_unpins_rw_without_upcall_storm() {
    let (mut pool, rw_num, ro_num) = dual_arena_pool(12, 2, 12, false);
    let q = (SERVING, 0);
    let mut req: u64 = 10;
    let mut next_req = || {
        let id = RequestId(req);
        req += 1;
        id
    };

    pool.take(
        q,
        next_req(),
        Request::Attach {
            owner: OwnerId(1),
            group: GroupId(0),
        },
    );
    let _ = pool.next_completion();

    // Grow 8 blocks in `rw` at offsets 0..8 * PAGE.
    pool.take(
        q,
        next_req(),
        Request::Grow {
            group: GroupId(0),
            stamp: 1,
            items: vec![(OwnerId(1), vec![(KV, 8)])],
        },
    );
    let grow_alloc = next_allocate(&mut pool).expect("grow asks 8 pages in rw");
    let rw_offsets: Vec<Option<u64>> = (0..8).map(|i| Some(i * PAGE)).collect();
    crate::machine::Machine::take(&mut pool, grow_alloc.answer(rw_offsets));
    let _ = pool.next_completion();
    while pool.next_asked().is_some() {}

    // Commit blocks 0 and 1 -> fill `ro`'s 2 pages at offsets 0 and PAGE.
    for i in 0u32..2 {
        pool.take(
            q,
            next_req(),
            Request::Commit {
                owner: OwnerId(1),
                class: KV,
                at: i,
                key: key(150 + i as u8),
                tokens: 16,
                after: vec![],
            },
        );
        let _ = pool.next_completion();
        let pub_alloc = next_allocate(&mut pool).expect("ro publish allocate");
        crate::machine::Machine::take(&mut pool, pub_alloc.answer(vec![Some(u64::from(i) * PAGE)]));
        let mut mv = None;
        while let Some(out) = pool.next_asked() {
            if let Output::Move(m) = out {
                mv = Some(m);
            }
        }
        crate::machine::Machine::take(&mut pool, mv.expect("publish move").finished(true, vec![]));
        while pool.next_asked().is_some() {}
    }

    // Commit block 2 -> opens Question::Publish on `ro` (leave it open!).
    pool.take(
        q,
        next_req(),
        Request::Commit {
            owner: OwnerId(1),
            class: KV,
            at: 2,
            key: key(152),
            tokens: 16,
            after: vec![],
        },
    );
    let _ = pool.next_completion();
    let open_pub = next_allocate(&mut pool).expect("block 2 opens Question::Publish on ro");
    assert_eq!(open_pub.arena(), Some(u32::from(ro_num)));

    // While `open_pub` is in flight, commit blocks 3..8 in `rw` -> all 5 queue in
    // `ro_ledger.pending_publishes` and pin `PUBLISH_PIN` on their `kv_rw` pages.
    for i in 3u32..8 {
        pool.take(
            q,
            next_req(),
            Request::Commit {
                owner: OwnerId(1),
                class: KV,
                at: i,
                key: key(150 + i as u8),
                tokens: 16,
                after: vec![],
            },
        );
        let _ = pool.next_completion();
        while let Some(out) = pool.next_asked() {
            assert!(
                !matches!(out, Output::Allocate(ref a) if a.arena() == Some(u32::from(ro_num))),
                "queued publish behind open Question::Publish must not emit extra Allocate: {out:?}"
            );
        }
    }

    // Answer `open_pub` with [None] (refused because `ro` is full or under a shrink bound).
    // Must emit ZERO follow-up `Output::Allocate` upcalls and unpin `PUBLISH_PIN` on all 6
    // `kv_rw` source pages (offsets 2..8 * PAGE).
    crate::machine::Machine::take(&mut pool, open_pub.answer(vec![None]));
    let mut unpinned_rw_offsets = Vec::new();
    while let Some(out) = pool.next_asked() {
        match out {
            Output::Allocate(a) => {
                panic!(
                    "refused publish must drain queued same-arena publishes with ZERO follow-up Allocate, got {a:?}"
                );
            }
            Output::Fixed { pages, fixed, .. } if !fixed => {
                for p in pages {
                    if p.arena == u32::from(rw_num) {
                        unpinned_rw_offsets.push(p.offset);
                    }
                }
            }
            _ => {}
        }
    }
    unpinned_rw_offsets.sort_unstable();
    let expected_rw_offsets: Vec<u64> = (2..8u64).map(|i| i * PAGE).collect();
    assert_eq!(
        unpinned_rw_offsets, expected_rw_offsets,
        "all 6 parked blocks must immediately unpin PUBLISH_PIN on kv_rw"
    );

    // Detach OwnerId(1) so cached blocks in `ro` are evictable, then evict block 0 (1 page) ->
    // `Effect::Freed` must retry strictly block 2 (offset 2 * PAGE, oldest in FIFO order).
    pool.take(
        q,
        next_req(),
        Request::Detach {
            owner: OwnerId(1),
            after: vec![],
        },
    );
    let _ = pool.next_completion();
    while pool.next_asked().is_some() {}

    pool.take(
        q,
        next_req(),
        Request::Evict {
            keys: vec![key(150)],
        },
    );
    let _ = pool.next_completion();
    let mut retry_one = None;
    while let Some(out) = pool.next_asked() {
        match out {
            Output::Allocate(a) if a.arena() == Some(u32::from(ro_num)) => {
                assert!(retry_one.is_none(), "single freed page triggers 1 Allocate");
                retry_one = Some(a);
            }
            Output::Migrate(m) => {
                crate::machine::Machine::take(&mut pool, m.answer(Vec::new()));
            }
            _ => {}
        }
    }
    let retry_one = retry_one.expect("evicting 1 page from ro retries oldest unpublished block");
    assert_eq!(retry_one.demands().len(), 1);
    assert_eq!(
        retry_one.demands()[0].1.copy_of,
        Some(Location::Page(Page {
            arena: u32::from(rw_num),
            offset: 2 * PAGE,
            bytes: PAGE,
        })),
        "strict FIFO: block 2 (offset 2*PAGE) must retry first"
    );
    crate::machine::Machine::take(&mut pool, retry_one.answer(vec![Some(0)]));
    let mut mv = None;
    while let Some(out) = pool.next_asked() {
        if let Output::Move(m) = out {
            mv = Some(m);
        }
    }
    crate::machine::Machine::take(&mut pool, mv.expect("move block 2").finished(true, vec![]));
    while pool.next_asked().is_some() {}

    // Grow `ro` to hold the remaining 5 parked blocks (blocks 3..8) -> Resize triggers 1 batched
    // Allocate in exact FIFO order (offsets 3..8 * PAGE).
    let extra_segs: Vec<(Segment, u32)> = (0..6u32)
        .map(|ord| {
            (
                Segment {
                    epoch: 1,
                    ordinal: 400 + ord,
                },
                1,
            )
        })
        .collect();
    pool.grant_segments(ro_num, 2, &extra_segs, None).unwrap();
    pool.take(
        q,
        next_req(),
        Request::SetTarget {
            arena: u32::from(ro_num),
            bytes: 8 * PAGE,
        },
    );
    let _ = pool.next_completion();
    let retry_rest = next_allocate(&mut pool).expect("growing ro retries remaining 5 parked items");
    let retry_src_offsets: Vec<u64> = retry_rest
        .demands()
        .iter()
        .map(|d| match d.1.copy_of {
            Some(Location::Page(p)) => p.offset,
            other => panic!("expected source page, got {other:?}"),
        })
        .collect();
    assert_eq!(
        retry_src_offsets,
        (3..8u64).map(|i| i * PAGE).collect::<Vec<_>>(),
        "remaining 5 parked blocks must retry in exact FIFO order"
    );
    let dest_offsets: Vec<Option<u64>> = (2..7u64).map(|i| Some(i * PAGE)).collect();
    crate::machine::Machine::take(&mut pool, retry_rest.answer(dest_offsets));
    let mut moves = Vec::new();
    while let Some(out) = pool.next_asked() {
        if let Output::Move(m) = out {
            moves.push(m);
        }
    }
    assert_eq!(moves.len(), 5);
    for m in moves {
        crate::machine::Machine::take(&mut pool, m.finished(true, vec![]));
        while pool.next_asked().is_some() {}
    }
    pool.check().unwrap();
}

/// Verifies zero-copy `Completion::Repoint` on `Duplicate` commits for v25 sessions:
/// 1. Committing an already-published `kv_ro` key on a v25 session switches the owner's table
///    position to `Held::Shared(existing)` in `kv_ro`, emits `Completion::Repoint` + `Fixed`
///    without allocating in `kv_ro`, and frees the `kv_rw` source page after `Finished` + `Advance`.
/// 2. Snapshot format 28 preserves in-flight repoints and `repoint_sessions` across resume, while
///    `Snapshot::express(27)` refuses while a repoint is live and succeeds once it drains.
/// 3. If the session negotiated v24, `Commit` falls back cleanly to R4 private duplicate
///    retention without emitting `Repoint`.
#[test]
fn dual_arena_duplicate_commit_repoints_zero_copy_to_kv_ro_and_preserves_v24_fallback() {
    const EPOCH1: u32 = 1;
    const EPOCH2: u32 = 2;
    const EPOCH3: u32 = 3;

    let make_layout = |epoch: u64| {
        let mut layout = paged_layout(vec![stated(0, "process a", 1, vec![vec![0], vec![3]])]);
        layout.epoch = epoch;
        layout.regions[1].name = format!("rows-a-{epoch}");
        layout.regions[1].space = format!("rows-a-{epoch}");
        layout.regions[1].units = 2;
        layout.regions[1].limit = 4;
        layout.regions[0].name = format!("kv-rw-{epoch}");
        layout.regions[0].space = format!("dev-rw-{epoch}");
        layout.regions[0].reserved = 0;
        layout.regions[0].units = 0;
        layout.regions[0].limit = 16;
        let mut ro = layout.regions[0].clone();
        ro.name = "kv-ro".into();
        ro.space = "kv-ro".into();
        ro.reserved = 0;
        ro.units = 0;
        ro.limit = 16;
        let ro_idx = layout.regions.len() as u8;
        layout.regions.push(ro);
        layout.groups[0].regions[0].push(ro_idx);
        (layout, ro_idx)
    };

    let mut pool = BufferPool::new((1000, 1000));
    let (layout1, ro_idx) = make_layout(1);
    let opened1 = pool.admit(EPOCH1, &layout1).expect("epoch 1 admits");
    let rw1 = opened1[0].0;
    let ro = opened1[usize::from(ro_idx)].0;
    pool.grant_segments(
        ro,
        0,
        &[(
            Segment {
                epoch: 1,
                ordinal: 0,
            },
            4,
        )],
        Some(1),
    )
    .expect("grant 4 ro pages");

    let q1 = (EPOCH1, 0);
    let q2 = (EPOCH2, 0);
    let q3 = (EPOCH3, 0);
    let mut next_id = 1u64;
    let mut rid = || {
        let id = RequestId(next_id);
        next_id += 1;
        id
    };

    let r = rid();
    pool.take(
        q1,
        r,
        Request::SetTarget {
            arena: u32::from(rw1),
            bytes: 8 * PAGE,
        },
    );
    assert_eq!(
        pool.next_completion(),
        Some((q1, r, Completion::Resized { bytes: 8 * PAGE }))
    );
    let r = rid();
    pool.take(
        q1,
        r,
        Request::SetTarget {
            arena: u32::from(ro),
            bytes: 4 * PAGE,
        },
    );
    assert_eq!(
        pool.next_completion(),
        Some((q1, r, Completion::Resized { bytes: 4 * PAGE }))
    );

    // Epoch 1 publishes `key(10)` into `kv_ro@0` and `key(11)` into `kv_ro@PAGE`.
    let r = rid();
    pool.take(
        q1,
        r,
        Request::Attach {
            owner: OwnerId(1),
            group: GroupId(0),
        },
    );
    let _ = pool.next_completion();
    let r = rid();
    pool.take(
        q1,
        r,
        Request::Grow {
            group: GroupId(0),
            stamp: 1,
            items: vec![(OwnerId(1), vec![(0, 2)])],
        },
    );
    let alloc1 = next_allocate(&mut pool).expect("epoch 1 grow");
    crate::machine::Machine::take(&mut pool, alloc1.answer(vec![Some(0), Some(PAGE)]));
    let _ = pool.next_completion();
    for (pos, k, ro_off) in [(0u32, key(10), 0u64), (1u32, key(11), PAGE)] {
        let r = rid();
        pool.take(
            q1,
            r,
            Request::Commit {
                owner: OwnerId(1),
                class: 0,
                at: pos,
                key: k,
                tokens: 1,
                after: vec![],
            },
        );
        assert_eq!(pool.next_completion(), Some((q1, r, Completion::Committed)));
        let pub_q = next_allocate(&mut pool).expect("publish to kv_ro");
        crate::machine::Machine::take(&mut pool, pub_q.answer(vec![Some(ro_off)]));
        let Some(Output::Move(mv)) = pool.next_asked() else {
            panic!("expected publish move");
        };
        crate::machine::Machine::take(&mut pool, mv.finished(true, vec![]));
        while pool.next_asked().is_some() {}
    }

    // Epoch 2 (v25) opens same layout, takes `Lease(ro)`, grows 2 private blocks in `kv_rw_2`,
    // and commits `key(10)` (already in `kv_ro@0`).
    let (layout2, _) = make_layout(2);
    let opened2 = pool.admit(EPOCH2, &layout2).expect("epoch 2 admits");
    let rw2 = opened2[0].0;
    let r = rid();
    pool.take(
        q2,
        r,
        Request::Lease {
            arena: u32::from(ro),
        },
    );
    assert_eq!(pool.next_completion(), Some((q2, r, Completion::Done)));
    while pool.next_asked().is_some() {}
    let r = rid();
    pool.take(
        q2,
        r,
        Request::SetTarget {
            arena: u32::from(rw2),
            bytes: 8 * PAGE,
        },
    );
    assert_eq!(
        pool.next_completion(),
        Some((q2, r, Completion::Resized { bytes: 8 * PAGE }))
    );
    let r = rid();
    pool.take(
        q2,
        r,
        Request::Attach {
            owner: OwnerId(2),
            group: GroupId(0),
        },
    );
    let _ = pool.next_completion();
    let r = rid();
    pool.take(
        q2,
        r,
        Request::Grow {
            group: GroupId(0),
            stamp: 1,
            items: vec![(OwnerId(2), vec![(0, 2)])],
        },
    );
    let alloc2 = next_allocate(&mut pool).expect("epoch 2 grow");
    crate::machine::Machine::take(&mut pool, alloc2.answer(vec![Some(0), Some(PAGE)]));
    let _ = pool.next_completion();

    // Commit pos 0 with already-published `key(10)`: must emit `Duplicate` + zero-copy `Repoint`
    // (`kv_rw_2@0 -> kv_ro@0`) without requesting any `kv_ro` allocation!
    let r = rid();
    pool.take(
        q2,
        r,
        Request::Commit {
            owner: OwnerId(2),
            class: 0,
            at: 0,
            key: key(10),
            tokens: 1,
            after: vec![],
        },
    );
    assert_eq!(pool.next_completion(), Some((q2, r, Completion::Duplicate)));
    let mut repoint_mv = None;
    let mut fixed_seen = false;
    while let Some(out) = pool.next_asked() {
        match out {
            Output::Move(mv) => {
                assert!(mv.is_repoint(), "expected zero-copy repoint move");
                assert_eq!(
                    mv.page(),
                    Page {
                        arena: u32::from(rw2),
                        offset: 0,
                        bytes: PAGE,
                    }
                );
                assert_eq!(
                    mv.to(),
                    Location::Page(Page {
                        arena: u32::from(ro),
                        offset: 0,
                        bytes: PAGE,
                    })
                );
                assert!(matches!(mv.stated(), Completion::Repoint { .. }));
                repoint_mv = Some(mv);
            }
            Output::Fixed {
                pages, fixed: true, ..
            } => {
                assert_eq!(pages.len(), 1);
                assert_eq!(pages[0].arena, u32::from(rw2));
                assert_eq!(pages[0].offset, 0);
                fixed_seen = true;
            }
            Output::Allocate(_) => panic!("zero-copy repoint must not allocate in kv_ro"),
            _ => {}
        }
    }
    let repoint_mv = repoint_mv.expect("must emit zero-copy Repoint move");
    assert!(
        fixed_seen,
        "must fix source rw2 page while repoint is in flight"
    );
    pool.check().unwrap();

    // Format 27 express refuses while repoint is live; format 28 snapshot + resume preserves it!
    let snap = pool.snapshot().expect("snapshot with live repoint");
    assert!(
        snap.clone().express(27).is_err(),
        "format 27 must refuse snapshot with active repoint flight"
    );
    let (mut pool, outstanding) = BufferPool::resume(snap).expect("resume format 28 snapshot");
    pool.check().unwrap();
    let resumed_mv = outstanding
        .into_iter()
        .find_map(|o| match o {
            Output::Move(m) if m.id() == repoint_mv.id() => Some(m),
            _ => None,
        })
        .expect("resumed pool must re-expose active repoint flight");
    assert!(resumed_mv.is_repoint());
    assert!(matches!(resumed_mv.stated(), Completion::Repoint { .. }));

    // Complete repoint with reader stamp `(0, 2)` and advance -> `kv_rw_2@0` frees cleanly!
    crate::machine::Machine::take(&mut pool, resumed_mv.finished(true, vec![(GroupId(0), 2)]));
    while pool.next_asked().is_some() {}
    pool.advance(EPOCH2, GroupId(0), 2);
    let mut freed_rw2_0 = false;
    while let Some(out) = pool.next_asked() {
        if let Output::Freed { pages, .. } = out {
            if pages
                .iter()
                .any(|p| p.arena == u32::from(rw2) && p.offset == 0)
            {
                freed_rw2_0 = true;
            }
        }
    }
    assert!(
        freed_rw2_0,
        "old rw2@0 page must free once repoint readers finish"
    );
    // Now that no repoint flight is active, `express(27)` succeeds cleanly.
    let mut drained_snap = pool.snapshot().expect("snapshot after repoint drain");
    drained_snap
        .express(27)
        .expect("format 27 must accept snapshot once repoint flights drained");

    // Epoch 3 (v24) opens same layout and commits duplicate `key(10)` -> must fall back to R4
    // private duplicate without emitting `Repoint` or allocating in `kv_ro`.
    let (mut layout3, _) = make_layout(3);
    layout3.oldest = 24;
    layout3.newest = Some(24);
    let opened3 = pool.admit(EPOCH3, &layout3).expect("epoch 3 (v24) admits");
    let rw3 = opened3[0].0;
    let r = rid();
    pool.take(
        q3,
        r,
        Request::SetTarget {
            arena: u32::from(rw3),
            bytes: 8 * PAGE,
        },
    );
    let _ = pool.next_completion();
    let r = rid();
    pool.take(
        q3,
        r,
        Request::Attach {
            owner: OwnerId(3),
            group: GroupId(0),
        },
    );
    let _ = pool.next_completion();
    let r = rid();
    pool.take(
        q3,
        r,
        Request::Grow {
            group: GroupId(0),
            stamp: 1,
            items: vec![(OwnerId(3), vec![(0, 1)])],
        },
    );
    let alloc3 = next_allocate(&mut pool).expect("epoch 3 grow");
    crate::machine::Machine::take(&mut pool, alloc3.answer(vec![Some(0)]));
    let _ = pool.next_completion();
    let r = rid();
    pool.take(
        q3,
        r,
        Request::Commit {
            owner: OwnerId(3),
            class: 0,
            at: 0,
            key: key(10),
            tokens: 1,
            after: vec![],
        },
    );
    assert_eq!(pool.next_completion(), Some((q3, r, Completion::Duplicate)));
    while let Some(out) = pool.next_asked() {
        assert!(
            !matches!(out, Output::Move(_) | Output::Allocate(_)),
            "v24 session must fall back to R4 without emitting Repoint or kv_ro Allocate: {out:?}"
        );
    }
    pool.check().unwrap();
}

/// Regression for `#597` (`test_an_unrecoverable_gpu_fails_over_to_a_free_healthy_gpu`):
/// When GPU 0 publishes a block from its epoch-private `kv_rw_0` (`region = r`) into `kv_ro_0`
/// and GPU 0's session closes while `kv_ro_0` still holds the published block, failing over to
/// GPU 1 opens a new `kv_rw_1` (which may reuse closed region slot `r`) paired with a distinct
/// `kv_ro_1`:
/// 1. Publishing from `kv_rw_0 -> kv_ro_0` rehomes `paged.arena` to `kv_ro_0`, so GPU 1's first
///    commit of the same key on reused region `r` does not collide with GPU 0's `kv_ro_0` block
///    and commits + publishes cleanly into GPU 1's `kv_ro_1`.
/// 2. GPU 1's subsequent duplicate commit of that key emits `Completion::Repoint` strictly
///    targeting GPU 1's `kv_ro_1` (never GPU 0's unmapped `kv_ro_0`) and frees the `kv_rw_1` page
///    cleanly once `Request::Moved { ok: true }` lands.
#[test]
fn gpu_failover_reused_rw_region_rehomes_published_ro_and_never_repoints_foreign_gpu() {
    const GPU0_EPOCH: u32 = 1;
    const GPU1_EPOCH: u32 = 2;

    let make_gpu_layout = |gpu: u64, epoch: u64| {
        let mut layout = paged_layout(vec![stated(0, "process a", 1, vec![vec![0], vec![3]])]);
        layout.epoch = epoch;
        layout.regions[1].name = format!("rows-gpu{gpu}-{epoch}");
        layout.regions[1].space = format!("rows-gpu{gpu}-{epoch}");
        layout.regions[1].units = 2;
        layout.regions[1].limit = 4;
        layout.regions[0].name = format!("kv-rw-gpu{gpu}-{epoch}");
        layout.regions[0].space = format!("dev-rw-gpu{gpu}-{epoch}");
        layout.regions[0].reserved = 0;
        layout.regions[0].units = 0;
        layout.regions[0].limit = 16;
        let mut ro = layout.regions[0].clone();
        ro.name = format!("kv-ro-gpu{gpu}");
        ro.space = format!("kv-ro-gpu{gpu}");
        ro.reserved = 0;
        ro.units = 0;
        ro.limit = 16;
        let ro_idx = layout.regions.len() as u8;
        layout.regions.push(ro);
        layout.groups[0].regions[0].push(ro_idx);
        (layout, ro_idx)
    };

    let mut pool = BufferPool::new((1000, 1000));
    let mut next_id = 1u64;
    let mut rid = || {
        let id = RequestId(next_id);
        next_id += 1;
        id
    };

    // 1. Engine 1 opens on GPU 0, commits key(1) in `rw_gpu0`, publishes it into `ro_gpu0`, then
    //    dies (session close) while `ro_gpu0` stays open holding key(1).
    let (layout0, ro_idx) = make_gpu_layout(0, 1);
    let opened0 = pool.admit(GPU0_EPOCH, &layout0).expect("gpu0 admits");
    let rw_gpu0 = opened0[0].0;
    let ro_gpu0 = opened0[usize::from(ro_idx)].0;
    pool.grant_segments(
        ro_gpu0,
        0,
        &[(
            Segment {
                epoch: 1,
                ordinal: 0,
            },
            4,
        )],
        Some(1),
    )
    .expect("grant gpu0 ro");
    let q0 = (GPU0_EPOCH, 0);
    for (arena, bytes) in [(rw_gpu0, 4 * PAGE), (ro_gpu0, 4 * PAGE)] {
        let r = rid();
        pool.take(
            q0,
            r,
            Request::SetTarget {
                arena: u32::from(arena),
                bytes,
            },
        );
        assert_eq!(
            pool.next_completion(),
            Some((q0, r, Completion::Resized { bytes }))
        );
    }
    let r = rid();
    pool.take(
        q0,
        r,
        Request::Attach {
            owner: OwnerId(1),
            group: GroupId(0),
        },
    );
    let _ = pool.next_completion();
    let r = rid();
    pool.take(
        q0,
        r,
        Request::Grow {
            group: GroupId(0),
            stamp: 1,
            items: vec![(OwnerId(1), vec![(0, 1)])],
        },
    );
    let alloc0 = next_allocate(&mut pool).expect("gpu0 grow");
    crate::machine::Machine::take(&mut pool, alloc0.answer(vec![Some(0)]));
    let _ = pool.next_completion();
    let r = rid();
    pool.take(
        q0,
        r,
        Request::Commit {
            owner: OwnerId(1),
            class: 0,
            at: 0,
            key: key(1),
            tokens: 1,
            after: vec![],
        },
    );
    assert_eq!(pool.next_completion(), Some((q0, r, Completion::Committed)));
    let pub0 = next_allocate(&mut pool).expect("gpu0 publish to ro_gpu0");
    crate::machine::Machine::take(&mut pool, pub0.answer(vec![Some(0)]));
    let Some(Output::Move(mv0)) = pool.next_asked() else {
        panic!("expected gpu0 publish move");
    };
    crate::machine::Machine::take(&mut pool, mv0.finished(true, vec![]));
    while pool.next_asked().is_some() {}

    // Engine 1 dies on GPU 0 -> its `rw_gpu0` closes; `ro_gpu0` remains open with published key(1).
    pool.end(GPU0_EPOCH);
    while pool.next_asked().is_some() {}
    pool.check().unwrap();
    assert!(
        pool.region_reusable(usize::from(rw_gpu0)),
        "rehomed published block must leave closed rw_gpu0 reusable with zero stale region refs"
    );

    // 2. Engine 2 fails over to GPU 1 (`rw_gpu1` reuses `rw_gpu0`'s region slot, paired with a
    //    distinct `ro_gpu1`).
    let (layout1, ro_idx1) = make_gpu_layout(1, 2);
    let opened1 = pool.admit(GPU1_EPOCH, &layout1).expect("gpu1 admits");
    let rw_gpu1 = opened1[0].0;
    let ro_gpu1 = opened1[usize::from(ro_idx1)].0;
    assert_eq!(rw_gpu1, rw_gpu0, "closed rw_gpu0 slot is reused by rw_gpu1");
    assert_ne!(ro_gpu1, ro_gpu0, "gpu1 has its own distinct kv_ro arena");
    pool.grant_segments(
        ro_gpu1,
        0,
        &[(
            Segment {
                epoch: 2,
                ordinal: 0,
            },
            4,
        )],
        Some(2),
    )
    .expect("grant gpu1 ro");
    let q1 = (GPU1_EPOCH, 0);
    for (arena, bytes) in [(rw_gpu1, 4 * PAGE), (ro_gpu1, 4 * PAGE)] {
        let r = rid();
        pool.take(
            q1,
            r,
            Request::SetTarget {
                arena: u32::from(arena),
                bytes,
            },
        );
        assert_eq!(
            pool.next_completion(),
            Some((q1, r, Completion::Resized { bytes }))
        );
    }

    // First request on GPU 1 commits key(1): must NOT collide with GPU 0's `ro_gpu0` copy!
    let r = rid();
    pool.take(
        q1,
        r,
        Request::Attach {
            owner: OwnerId(2),
            group: GroupId(0),
        },
    );
    let _ = pool.next_completion();
    let r = rid();
    pool.take(
        q1,
        r,
        Request::Grow {
            group: GroupId(0),
            stamp: 1,
            items: vec![(OwnerId(2), vec![(0, 1)])],
        },
    );
    let alloc1 = next_allocate(&mut pool).expect("gpu1 req1 grow");
    crate::machine::Machine::take(&mut pool, alloc1.answer(vec![Some(0)]));
    let _ = pool.next_completion();
    let r = rid();
    pool.take(
        q1,
        r,
        Request::Commit {
            owner: OwnerId(2),
            class: 0,
            at: 0,
            key: key(1),
            tokens: 1,
            after: vec![],
        },
    );
    assert_eq!(
        pool.next_completion(),
        Some((q1, r, Completion::Committed)),
        "gpu1 first commit of key(1) must commit on gpu1 rather than colliding with dead gpu0"
    );
    let pub1 = next_allocate(&mut pool).expect("gpu1 publish key(1) to ro_gpu1");
    crate::machine::Machine::take(&mut pool, pub1.answer(vec![Some(PAGE)]));
    let Some(Output::Move(mv1)) = pool.next_asked() else {
        panic!("expected gpu1 publish move");
    };
    assert_eq!(
        mv1.to(),
        Location::Page(Page {
            arena: u32::from(ro_gpu1),
            offset: PAGE,
            bytes: PAGE,
        })
    );
    crate::machine::Machine::take(&mut pool, mv1.finished(true, vec![(GroupId(0), 1)]));
    while let Some(out) = pool.next_asked() {
        if let Output::Migrate(m) = out {
            crate::machine::Machine::take(&mut pool, m.answer(vec![]));
        }
    }
    pool.advance(GPU1_EPOCH, GroupId(0), 1);
    while let Some(out) = pool.next_asked() {
        if let Output::Migrate(m) = out {
            crate::machine::Machine::take(&mut pool, m.answer(vec![]));
        }
    }

    // Second request on GPU 1 commits duplicate key(1): must repoint zero-copy to `ro_gpu1@PAGE`,
    // NEVER to foreign GPU 0's `ro_gpu0@0`!
    let r = rid();
    pool.take(
        q1,
        r,
        Request::Attach {
            owner: OwnerId(3),
            group: GroupId(0),
        },
    );
    let att3 = pool.next_completion();
    assert!(
        matches!(att3, Some((q, req, Completion::Attached { .. })) if q == q1 && req == r),
        "gpu1 req2 attach must succeed: {att3:?}"
    );
    let r = rid();
    pool.take(
        q1,
        r,
        Request::Grow {
            group: GroupId(0),
            stamp: 2,
            items: vec![(OwnerId(3), vec![(0, 1)])],
        },
    );
    let alloc2 = next_allocate(&mut pool).unwrap_or_else(|| {
        panic!(
            "gpu1 req2 grow failed; completion={:?} outstanding={:?}",
            pool.next_completion(),
            pool.outstanding()
        )
    });
    crate::machine::Machine::take(&mut pool, alloc2.answer(vec![Some(0)]));
    let _ = pool.next_completion();
    let r = rid();
    pool.take(
        q1,
        r,
        Request::Commit {
            owner: OwnerId(3),
            class: 0,
            at: 0,
            key: key(1),
            tokens: 1,
            after: vec![],
        },
    );
    assert_eq!(pool.next_completion(), Some((q1, r, Completion::Duplicate)));
    let mut repoint_mv = None;
    while let Some(out) = pool.next_asked() {
        if let Output::Move(mv) = out {
            assert!(mv.is_repoint());
            assert_eq!(
                mv.page(),
                Page {
                    arena: u32::from(rw_gpu1),
                    offset: 0,
                    bytes: PAGE,
                }
            );
            assert_eq!(
                mv.to(),
                Location::Page(Page {
                    arena: u32::from(ro_gpu1),
                    offset: PAGE,
                    bytes: PAGE,
                }),
                "repoint target must reside in gpu1's ro_gpu1, never foreign gpu0's ro_gpu0"
            );
            repoint_mv = Some(mv);
        }
    }
    let repoint_mv = repoint_mv.expect("must emit repoint to ro_gpu1");
    crate::machine::Machine::take(&mut pool, repoint_mv.finished(true, vec![(GroupId(0), 3)]));
    while pool.next_asked().is_some() {}
    pool.advance(GPU1_EPOCH, GroupId(0), 3);
    let mut freed = false;
    while let Some(out) = pool.next_asked() {
        if let Output::Freed { pages, .. } = out {
            if pages
                .iter()
                .any(|p| p.arena == u32::from(rw_gpu1) && p.offset == 0)
            {
                freed = true;
            }
        }
    }
    assert!(
        freed,
        "source rw_gpu1@0 page must free after ok=true repoint"
    );
    pool.check().unwrap();
}

/// Zero-copy `Completion::Repoint` must respect `block_within_client_mapped`: if Epoch 2 grew
/// segmented `kv_ro` past Epoch 1's mapped extent and published a key in the tail segment,
/// Epoch 1 committing a duplicate of that key must NOT emit a `Repoint` targeting an unmapped
/// `kv_ro` offset (must fall back cleanly to R4).
#[test]
fn dual_arena_duplicate_commit_never_repoints_past_client_mapped_extent() {
    const EPOCH1: u32 = 1;
    const EPOCH2: u32 = 2;

    let make_layout = |epoch: u64| {
        let mut layout = paged_layout(vec![stated(0, "process a", 1, vec![vec![0], vec![3]])]);
        layout.epoch = epoch;
        layout.regions[1].name = format!("rows-a-{epoch}");
        layout.regions[1].space = format!("rows-a-{epoch}");
        layout.regions[1].units = 2;
        layout.regions[1].limit = 4;
        layout.regions[0].name = format!("kv-rw-{epoch}");
        layout.regions[0].space = format!("dev-rw-{epoch}");
        layout.regions[0].reserved = 0;
        layout.regions[0].units = 0;
        layout.regions[0].limit = 16;
        let mut ro = layout.regions[0].clone();
        ro.name = "kv-ro".into();
        ro.space = "kv-ro".into();
        ro.reserved = 0;
        ro.units = 0;
        ro.limit = 16;
        let ro_idx = layout.regions.len() as u8;
        layout.regions.push(ro);
        layout.groups[0].regions[0].push(ro_idx);
        (layout, ro_idx)
    };

    let mut pool = BufferPool::new((1000, 1000));
    let mut next_id = 1u64;
    let mut rid = || {
        let id = RequestId(next_id);
        next_id += 1;
        id
    };

    // Epoch 1 opens and maps only 1 unit (`[0, PAGE)`) of segmented `kv_ro`.
    let (layout1, ro_idx) = make_layout(1);
    let opened1 = pool.admit(EPOCH1, &layout1).expect("epoch 1 admits");
    let rw1 = opened1[0].0;
    let ro = opened1[usize::from(ro_idx)].0;
    pool.grant_segments(
        ro,
        0,
        &[(
            Segment {
                epoch: 1,
                ordinal: 0,
            },
            1,
        )],
        Some(1),
    )
    .expect("grant 1 ro unit to epoch 1");
    let q1 = (EPOCH1, 0);
    let q2 = (EPOCH2, 0);
    for (arena, bytes) in [(rw1, 4 * PAGE), (ro, PAGE)] {
        let r = rid();
        pool.take(
            q1,
            r,
            Request::SetTarget {
                arena: u32::from(arena),
                bytes,
            },
        );
        assert_eq!(
            pool.next_completion(),
            Some((q1, r, Completion::Resized { bytes }))
        );
    }
    // Epoch 1 closes admission while idle so Epoch 2 can grow `kv_ro` past Epoch 1's 1-unit
    // mapped extent, then reopens admission (or commits an already-attached owner) below.
    let r = rid();
    pool.take(
        q1,
        r,
        Request::Attach {
            owner: OwnerId(1),
            group: GroupId(0),
        },
    );
    let _ = pool.next_completion();
    let r = rid();
    pool.take(
        q1,
        r,
        Request::Grow {
            group: GroupId(0),
            stamp: 1,
            items: vec![(OwnerId(1), vec![(0, 1)])],
        },
    );
    let alloc1 = next_allocate(&mut pool).expect("epoch 1 grow");
    crate::machine::Machine::take(&mut pool, alloc1.answer(vec![Some(0)]));
    let _ = pool.next_completion();

    // Epoch 2 opens, takes `Lease(ro)`, maps a second segment (`[PAGE, 2*PAGE)`), and publishes
    // `key(99)` at offset `PAGE` (strictly past Epoch 1's 1-unit mapped extent).
    let (layout2, _) = make_layout(2);
    let opened2 = pool.admit(EPOCH2, &layout2).expect("epoch 2 admits");
    let rw2 = opened2[0].0;
    pool.grant_segments(
        ro,
        1,
        &[(
            Segment {
                epoch: 2,
                ordinal: 1,
            },
            1,
        )],
        Some(2),
    )
    .expect("grant 2nd ro unit");
    // Lift Epoch 2's peer cap on `ro` by draining Epoch 1's admission while keeping Owner 1
    // alive? No — Epoch 2 can only grow past Epoch 1's mapped extent once Epoch 1 has no unlent
    // owners; attach Owner 1 on Epoch 1 AFTER Epoch 2 grows `ro`!
    let r = rid();
    pool.take(
        q1,
        r,
        Request::Detach {
            owner: OwnerId(1),
            after: vec![],
        },
    );
    let _ = pool.next_completion();
    let r = rid();
    pool.take(q1, r, Request::Admission { open: false });
    assert_eq!(pool.next_completion(), Some((q1, r, Completion::Done)));
    let r = rid();
    pool.take(
        q2,
        r,
        Request::Lease {
            arena: u32::from(ro),
        },
    );
    assert_eq!(pool.next_completion(), Some((q2, r, Completion::Done)));
    while pool.next_asked().is_some() {}
    for (arena, bytes) in [(rw2, 4 * PAGE), (ro, 2 * PAGE)] {
        let r = rid();
        pool.take(
            q2,
            r,
            Request::SetTarget {
                arena: u32::from(arena),
                bytes,
            },
        );
        assert_eq!(
            pool.next_completion(),
            Some((q2, r, Completion::Resized { bytes }))
        );
    }
    let r = rid();
    pool.take(
        q2,
        r,
        Request::Attach {
            owner: OwnerId(2),
            group: GroupId(0),
        },
    );
    let _ = pool.next_completion();
    let r = rid();
    pool.take(
        q2,
        r,
        Request::Grow {
            group: GroupId(0),
            stamp: 1,
            items: vec![(OwnerId(2), vec![(0, 1)])],
        },
    );
    let alloc2 = next_allocate(&mut pool).expect("epoch 2 grow");
    crate::machine::Machine::take(&mut pool, alloc2.answer(vec![Some(0)]));
    let _ = pool.next_completion();
    let r = rid();
    pool.take(
        q2,
        r,
        Request::Commit {
            owner: OwnerId(2),
            class: 0,
            at: 0,
            key: key(99),
            tokens: 1,
            after: vec![],
        },
    );
    assert_eq!(pool.next_completion(), Some((q2, r, Completion::Committed)));
    let pub2 = next_allocate(&mut pool).expect("epoch 2 publish key(99) at tail PAGE");
    crate::machine::Machine::take(&mut pool, pub2.answer(vec![Some(PAGE)]));
    let Some(Output::Move(mv2)) = pool.next_asked() else {
        panic!("expected publish move");
    };
    crate::machine::Machine::take(&mut pool, mv2.finished(true, vec![]));
    while pool.next_asked().is_some() {}

    // Epoch 1 re-opens admission (still mapped only up to 1 unit `[0, PAGE)` of `kv_ro`) and
    // commits duplicate `key(99)`: `kv_ro@PAGE` is past Epoch 1's mapped extent (`1`),
    // so Epoch 1 MUST NOT receive `Completion::Repoint` targeting `kv_ro@PAGE` (falls back to R4).
    let r = rid();
    pool.take(q1, r, Request::Admission { open: true });
    assert_eq!(pool.next_completion(), Some((q1, r, Completion::Done)));
    let r = rid();
    pool.take(
        q1,
        r,
        Request::Attach {
            owner: OwnerId(3),
            group: GroupId(0),
        },
    );
    let att1 = pool.next_completion();
    assert!(
        matches!(att1, Some((q, req, Completion::Attached { .. })) if q == q1 && req == r),
        "epoch 1 owner 3 attach must succeed: {att1:?}"
    );
    let r = rid();
    pool.take(
        q1,
        r,
        Request::Grow {
            group: GroupId(0),
            stamp: 2,
            items: vec![(OwnerId(3), vec![(0, 1)])],
        },
    );
    let alloc1 = next_allocate(&mut pool).unwrap_or_else(|| {
        panic!(
            "epoch 1 grow failed; completion={:?}",
            pool.next_completion()
        )
    });
    crate::machine::Machine::take(&mut pool, alloc1.answer(vec![Some(PAGE)]));
    let _ = pool.next_completion();
    let r = rid();
    pool.take(
        q1,
        r,
        Request::Commit {
            owner: OwnerId(3),
            class: 0,
            at: 0,
            key: key(99),
            tokens: 1,
            after: vec![],
        },
    );
    assert_eq!(pool.next_completion(), Some((q1, r, Completion::Duplicate)));
    while let Some(out) = pool.next_asked() {
        assert!(
            !matches!(out, Output::Move(_) | Output::Freed { .. }),
            "epoch 1 must not receive Repoint/Freed targeting unmapped kv_ro@PAGE: {out:?}"
        );
    }
    pool.check().unwrap();
}

/// Regression: when Owner 1 commits a block in `kv_rw` and its cross-ledger external publish
/// (`kv_rw -> kv_ro`, owned by `ro_ledger`) is in flight, a duplicate commit of the same key by
/// Owner 2 MUST NOT emit `Completion::Repoint` targeting Owner 1's moving `kv_rw` page (which is
/// about to migrate to `kv_ro` and be freed/reallocated). Once the publish completes and the block
/// resides in `kv_ro`, a subsequent duplicate commit repoints cleanly directly onto `kv_ro`.
#[test]
fn duplicate_commit_skips_repoint_while_target_has_in_flight_external_publish_to_ro() {
    let (mut pool, _rw_num, ro_num) = dual_arena_pool(8, 4, 0, false);
    let q = (SERVING, 0);
    let mut seq = 10u64;
    let mut rid = || {
        seq += 1;
        RequestId(seq)
    };

    for owner in [1u64, 2] {
        let r = rid();
        pool.take(
            q,
            r,
            Request::Attach {
                owner: OwnerId(owner),
                group: GroupId(0),
            },
        );
        let _ = pool.next_completion();
    }

    // Grow owners 1 and 2 in `kv_rw` (owner 2 gets 2 blocks: pos 0 for the duplicate during
    // in-flight publish, pos 1 for the duplicate after publish lands in `kv_ro`).
    for (idx, (owner, through)) in [(1u64, 1u32), (2u64, 2u32)].into_iter().enumerate() {
        let r = rid();
        pool.take(
            q,
            r,
            Request::Grow {
                group: GroupId(0),
                stamp: idx as u64 + 1,
                items: vec![(OwnerId(owner), vec![(0, through)])],
            },
        );
        let alloc = next_allocate(&mut pool).expect("grow allocate");
        let offsets = if through == 1 {
            vec![Some(0)]
        } else {
            vec![Some(PAGE), Some(2 * PAGE)]
        };
        crate::machine::Machine::take(&mut pool, alloc.answer(offsets));
        let _ = pool.next_completion();
    }

    // Owner 1 commits `key(42)` -> starts cross-ledger external publish `kv_rw@0 -> kv_ro@0`
    // (leave the move in flight!).
    let r = rid();
    pool.take(
        q,
        r,
        Request::Commit {
            owner: OwnerId(1),
            class: 0,
            at: 0,
            key: key(42),
            tokens: 1,
            after: vec![],
        },
    );
    assert_eq!(pool.next_completion(), Some((q, r, Completion::Committed)));
    let pub_alloc = next_allocate(&mut pool).expect("publish allocate in kv_ro");
    crate::machine::Machine::take(&mut pool, pub_alloc.answer(vec![Some(0)]));
    let pub_mv = match pool.next_asked() {
        Some(Output::Move(mv)) => mv,
        other => panic!("expected external publish Output::Move, got {other:?}"),
    };
    while let Some(out) = pool.next_asked() {
        assert!(
            !matches!(out, Output::Move(_)),
            "unexpected extra move: {out:?}"
        );
    }

    // Owner 2 commits duplicate `key(42)` while Owner 1's external publish move is in flight:
    // MUST NOT emit `Completion::Repoint` targeting `kv_rw@0` (must fall back to private R4).
    let r = rid();
    pool.take(
        q,
        r,
        Request::Commit {
            owner: OwnerId(2),
            class: 0,
            at: 0,
            key: key(42),
            tokens: 1,
            after: vec![],
        },
    );
    assert_eq!(pool.next_completion(), Some((q, r, Completion::Duplicate)));
    while let Some(out) = pool.next_asked() {
        assert!(
            !matches!(out, Output::Move(_) | Output::Freed { .. }),
            "duplicate commit during in-flight external publish must not emit Repoint/Freed: {out:?}"
        );
    }

    // Complete Owner 1's external publish (`kv_rw@0 -> kv_ro@0`), rehoming `key(42)` into `kv_ro`.
    crate::machine::Machine::take(&mut pool, pub_mv.finished(true, vec![]));
    while pool.next_asked().is_some() {}

    // Owner 2 commits a second duplicate `key(42)` at position 1 now that it rests stably in
    // `kv_ro@0`: MUST emit zero-copy `Completion::Repoint` directly targeting `kv_ro@0`.
    let r = rid();
    pool.take(
        q,
        r,
        Request::Commit {
            owner: OwnerId(2),
            class: 0,
            at: 1,
            key: key(42),
            tokens: 1,
            after: vec![],
        },
    );
    assert_eq!(pool.next_completion(), Some((q, r, Completion::Duplicate)));
    let mut saw_repoint_to_ro = false;
    while let Some(out) = pool.next_asked() {
        if let Output::Move(mv) = out {
            assert!(mv.is_repoint(), "expected Repoint move onto stable kv_ro");
            assert_eq!(
                mv.to(),
                Location::Page(Page {
                    arena: u32::from(ro_num),
                    offset: 0,
                    bytes: PAGE
                })
            );
            saw_repoint_to_ro = true;
            crate::machine::Machine::take(&mut pool, mv.finished(true, vec![]));
        }
    }
    assert!(
        saw_repoint_to_ro,
        "expected zero-copy Repoint onto stable kv_ro@0"
    );
    pool.check().unwrap();
}

/// Regression: after `rehome_published_block` rehomes a committed dual-arena block from `kv_rw`
/// into `kv_ro`, a `Request::Load` for that key (which also has a host copy) must observe the
/// resident visible `kv_ro` copy in `load_sources` and return `Completion::Loaded` immediately
/// with zero host-to-device copies rather than allocating a private duplicate in `kv_rw`.
#[test]
fn load_returns_loaded_without_copy_when_rehomed_block_is_resident_in_ro() {
    let (mut pool, _rw_num, _ro_num) = dual_arena_pool(8, 4, 0, false);
    let q = (SERVING, 0);
    let mut seq = 10u64;
    let mut rid = || {
        seq += 1;
        RequestId(seq)
    };

    for owner in [1u64, 2] {
        let r = rid();
        pool.take(
            q,
            r,
            Request::Attach {
                owner: OwnerId(owner),
                group: GroupId(0),
            },
        );
        let _ = pool.next_completion();
    }

    // Owner 1 grows, commits `key(77)`, and publishes + rehomes it into `kv_ro`.
    let r = rid();
    pool.take(
        q,
        r,
        Request::Grow {
            group: GroupId(0),
            stamp: 1,
            items: vec![(OwnerId(1), vec![(0, 1)])],
        },
    );
    let alloc = next_allocate(&mut pool).expect("grow allocate");
    crate::machine::Machine::take(&mut pool, alloc.answer(vec![Some(0)]));
    let _ = pool.next_completion();

    let r = rid();
    pool.take(
        q,
        r,
        Request::Commit {
            owner: OwnerId(1),
            class: 0,
            at: 0,
            key: key(77),
            tokens: 1,
            after: vec![],
        },
    );
    assert_eq!(pool.next_completion(), Some((q, r, Completion::Committed)));
    let pub_alloc = next_allocate(&mut pool).expect("publish allocate");
    crate::machine::Machine::take(&mut pool, pub_alloc.answer(vec![Some(0)]));
    let Some(Output::Move(pub_mv)) = pool.next_asked() else {
        panic!("expected publish move");
    };
    crate::machine::Machine::take(&mut pool, pub_mv.finished(true, vec![]));
    while pool.next_asked().is_some() {}

    // Store `key(77)` to the host tier so a host copy exists alongside the rehomed `kv_ro` copy.
    let store_id = rid();
    pool.take(
        q,
        store_id,
        Request::Store {
            group: GroupId(0),
            keys: vec![key(77)],
            tier: Medium::Host,
            reservation: None,
        },
    );
    assert!(
        matches!(pool.next_completion(), Some((cq, cid, Completion::Copy { .. })) if cq == q && cid == store_id),
        "host store must emit Copy"
    );
    let fin_id = rid();
    pool.take(
        q,
        fin_id,
        Request::Finish {
            copy: store_id,
            ok: true,
            after: vec![],
        },
    );
    assert_eq!(
        pool.next_completion(),
        Some((q, fin_id, Completion::Stored { keys: Vec::new() }))
    );

    // Owner 2 requests `Load` of `key(77)`: because the rehomed `kv_ro` copy is already visible
    // and valid, `load_sources` must stop and return `Completion::Loaded` immediately with zero
    // allocations or copies.
    let load_id = rid();
    pool.take(
        q,
        load_id,
        Request::Load {
            owner: OwnerId(2),
            class: 0,
            at: 0,
            keys: vec![key(77)],
        },
    );
    assert_eq!(
        pool.next_completion(),
        Some((q, load_id, Completion::Loaded))
    );
    assert!(
        pool.next_asked().is_none(),
        "rehomed kv_ro hit must not allocate kv_rw pages or launch a host copy"
    );
    pool.check().unwrap();
}

/// Regression for `#1127`: when a multi-class `Request::Grow` partially allocates a smaller page
/// class (`Some(small)`) while a larger page class has zero free slots (`None`), `BufferPool`
/// returns the unused tentative `small` pages via `Output::Undone` (never `Output::Freed`) on
/// both the pre-`Migrate` and post-`Migrate` `Allocate` answers for v27 sessions, preserves
/// `undone_sessions` across format 30 snapshots (dropping cleanly on `express(29)`), and falls
/// back to `Output::Freed` for legacy v26 sessions.
#[test]
fn partial_allocate_shortage_emits_undone_not_freed_and_legacy_v26_falls_back() {
    const PAGE_LARGE: u64 = PAGE;
    const PAGE_SMALL: u64 = PAGE / 2;

    let make_layout = |newest: u32| {
        let mut layout = paged_layout(vec![stated(
            0,
            "process a",
            1,
            vec![vec![0], vec![3], vec![0]],
        )]);
        layout.oldest = crate::storage::VERSIONS.oldest();
        layout.newest = Some(newest);
        layout.classes[0].pages = vec![(PAGE_LARGE, PAGE_LARGE)];
        layout.classes.push(Class {
            units: 1,
            host: None,
            tensors: [2; 32],
            encoding: [0; 32],
            context: Some(Context::Appended { positions: 1 }),
            pages: vec![(PAGE_SMALL, PAGE_SMALL)],
        });
        layout
    };

    // 1. v27 session (`UNDONE`): both partial `Allocate` answers must emit `Output::Undone` and
    // ZERO `Output::Freed`, and snapshot format 30 preserves `undone_sessions`.
    let mut pool = BufferPool::new((1000, 1000));
    let q = (SERVING, 0);
    let opened = pool
        .admit(SERVING, &make_layout(crate::storage::UNDONE))
        .expect("v27 session admits");
    let rw_num = opened[0].0;
    let snap30 = pool.snapshot().expect("format 30 snapshot");
    let mut snap29 = snap30.clone();
    snap29
        .express(29)
        .expect("express format 29 drops undone_sessions");
    assert!(snap29.undone_sessions.is_none());
    let (mut pool, _) = BufferPool::resume(snap30).expect("resume format 30 snapshot");

    pool.take(
        q,
        RequestId(1),
        Request::SetTarget {
            arena: u32::from(rw_num),
            bytes: PAGE_LARGE * 4,
        },
    );
    let _ = pool.next_completion();
    pool.take(
        q,
        RequestId(2),
        Request::Attach {
            owner: OwnerId(1),
            group: GroupId(0),
        },
    );
    assert!(matches!(
        pool.next_completion(),
        Some((_, _, Completion::Attached { .. }))
    ));
    pool.take(
        q,
        RequestId(3),
        Request::Grow {
            group: GroupId(0),
            stamp: 1,
            items: vec![(OwnerId(1), vec![(0, 1), (2, 1)])],
        },
    );

    // Allocate #1: large class fails (`None`), small class tentatively allocates (`Some(0)`).
    let alloc1 = next_allocate(&mut pool).expect("first Allocate upcall");
    assert_eq!(alloc1.demands().len(), 2);
    crate::machine::Machine::take(&mut pool, alloc1.answer(vec![None, Some(0)]));
    let mut undone1 = Vec::new();
    while let Some((cq, id, comp)) = pool.next_completion() {
        if cq == q
            && id == RequestId(0)
            && let Completion::Undone { pages } = comp
        {
            undone1.extend(pages);
        }
    }
    let mut freed1 = Vec::new();
    let mut migrate = None;
    while let Some(out) = pool.next_asked() {
        match out {
            Output::Freed { queue, pages } if queue == q => freed1.extend(pages),
            Output::Migrate(m) => migrate = Some(m),
            _ => {}
        }
    }
    assert_eq!(
        undone1.len(),
        1,
        "first partial Allocate must return unused small page via Completion::Undone"
    );
    assert_eq!(undone1[0].bytes, PAGE_SMALL);
    assert!(
        freed1.is_empty(),
        "first partial Allocate must NOT emit Output::Freed"
    );

    // Migrate replies with zero moves -> Allocate #2 -> same partial failure -> Undone strictly
    // BEFORE Shortage (so the scheduler allocator reclaims tentative pages before relieve/import_shortage!).
    let mig = migrate.expect("Migrate upcall after first partial Allocate");
    crate::machine::Machine::take(&mut pool, mig.answer(Vec::new()));
    let alloc2 = next_allocate(&mut pool).expect("second Allocate upcall after Migrate");
    crate::machine::Machine::take(&mut pool, alloc2.answer(vec![None, Some(0)]));

    let first_comp = pool
        .next_completion()
        .expect("Undone must precede Shortage");
    assert!(
        matches!(
            &first_comp,
            (cq, RequestId(0), Completion::Undone { pages })
                if *cq == q && pages.len() == 1 && pages[0].bytes == PAGE_SMALL
        ),
        "Completion::Undone must be emitted strictly before Completion::Shortage: {first_comp:?}"
    );
    let second_comp = pool.next_completion().expect("Shortage completion");
    assert!(
        matches!(
            second_comp,
            (cq, RequestId(3), Completion::Shortage { owner: Some(OwnerId(1)), .. }) if cq == q
        ),
        "Grow must complete with Shortage after Undone: {second_comp:?}"
    );
    let mut freed2 = Vec::new();
    while let Some(out) = pool.next_asked() {
        if let Output::Freed { queue, pages } = out
            && queue == q
        {
            freed2.extend(pages);
        }
    }
    assert!(
        freed2.is_empty(),
        "second partial Allocate must NOT emit Output::Freed"
    );
    pool.check().unwrap();

    // 2. Legacy v26 session falls back cleanly to `Output::Freed` (never emits tag 35 `Undone`).
    let mut legacy = BufferPool::new((1000, 1000));
    let opened_legacy = legacy
        .admit(SERVING, &make_layout(crate::storage::SEAL))
        .expect("v26 session admits");
    let legacy_rw = opened_legacy[0].0;
    legacy.take(
        q,
        RequestId(1),
        Request::SetTarget {
            arena: u32::from(legacy_rw),
            bytes: PAGE_LARGE * 4,
        },
    );
    let _ = legacy.next_completion();
    legacy.take(
        q,
        RequestId(2),
        Request::Attach {
            owner: OwnerId(1),
            group: GroupId(0),
        },
    );
    let _ = legacy.next_completion();
    legacy.take(
        q,
        RequestId(3),
        Request::Grow {
            group: GroupId(0),
            stamp: 1,
            items: vec![(OwnerId(1), vec![(0, 1), (2, 1)])],
        },
    );
    let legacy_alloc = next_allocate(&mut legacy).expect("legacy Allocate upcall");
    crate::machine::Machine::take(&mut legacy, legacy_alloc.answer(vec![None, Some(0)]));
    let mut legacy_undone = 0usize;
    while let Some((_, _, comp)) = legacy.next_completion() {
        if matches!(comp, Completion::Undone { .. }) {
            legacy_undone += 1;
        }
    }
    let mut legacy_freed = 0usize;
    while let Some(out) = legacy.next_asked() {
        if let Output::Freed { queue, pages } = out
            && queue == q
        {
            legacy_freed += pages.len();
        }
    }
    assert_eq!(
        legacy_undone, 0,
        "v26 session must never receive Completion::Undone"
    );
    assert_eq!(
        legacy_freed, 1,
        "v26 session must fall back to Output::Freed"
    );
    legacy.check().unwrap();
}

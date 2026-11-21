use storage::Key;
use storage::runtime::{Cause, Medium};

use super::*;

const GROUP: GroupId = GroupId(0);

/// The KV units on the device, the host pool of their copies, this rank's product buffer
/// and another rank's.
const DEVICE: u8 = 0;
const HOST: u8 = 4;
const PRODUCTS: u8 = 2;
const OTHER_PRODUCTS: u8 = 3;

/// The bytes of a unit of each region, summed over the ranks: a product unit is smaller than
/// a host unit.
const UNIT_BYTES: [(u8, u64); 4] = [
    (DEVICE, 1024),
    (HOST, 1024),
    (PRODUCTS, 256),
    (OTHER_PRODUCTS, 256),
];

fn tables() -> BlockTables {
    BlockTables::new(GROUP, &[DEVICE, HOST, PRODUCTS], &UNIT_BYTES)
}

/// The changes a batch's write states, once every runner wrote them.
fn written(tables: &mut BlockTables) -> Vec<Change> {
    let changes = tables.changes();
    tables.written();
    changes
}

fn keys(count: u8) -> Vec<Key> {
    (0..count).map(|byte| Key([byte; 32])).collect()
}

/// The slot under which the entries of `owner` are kept, as the scheduler names it: 0, which
/// addresses nothing, for an owner the table does not hold.
fn slot_of(tables: &BlockTables, owner: u64) -> u32 {
    tables.slot(OwnerId(owner)).unwrap_or(0)
}

fn attach(tables: &mut BlockTables, owner: u64, slot: u32) {
    let request = Request::Attach {
        owner: OwnerId(owner),
        group: GROUP,
    };

    tables
        .map(slot, RequestId(0), &request, &Completion::Attached { slot })
        .expect("an owner is attached");
}

fn detach(owner: u64) -> Request {
    Request::Detach {
        owner: OwnerId(owner),
        after: vec![],
    }
}

/// Hands the table an `Allocate` of one block per run with its `Allocated`.
fn allocate(tables: &mut BlockTables, owner: u64, class: u8, at: u32, runs: &[Run]) -> Result<()> {
    let request = Request::Allocate {
        owner: OwnerId(owner),
        class,
        at,
        count: runs.len() as u32,
        units: 0,
    };
    let completion = Completion::Allocated {
        runs: runs.to_vec(),
        evicted: vec![],
    };

    let slot = slot_of(tables, owner);
    tables.map(slot, RequestId(0), &request, &completion)
}

/// Hands the table a `Load` of one key per pair of runs with the `Copy` that responds to it.
fn load(
    tables: &mut BlockTables,
    id: u64,
    owner: u64,
    at: u32,
    from: &[Run],
    to: &[Run],
) -> Result<()> {
    let request = Request::Load {
        owner: OwnerId(owner),
        class: 0,
        at,
        keys: keys(from.len() as u8),
    };
    let completion = Completion::Copy {
        group: GROUP,
        keys: keys(from.len() as u8),
        from: from.to_vec(),
        to: to.to_vec(),
        evicted: vec![],
        encodings: None,
        parts: Vec::new(),
    };

    let slot = slot_of(tables, owner);
    tables.map(slot, RequestId(id), &request, &completion)
}

fn finish(copy: u64, ok: bool) -> Request {
    Request::Finish {
        copy: RequestId(copy),
        ok,
        after: vec![],
    }
}

fn entries(tables: &BlockTables, slot: u32, class: u8) -> Vec<(u32, Run)> {
    tables.entries(slot, class).collect()
}

#[test]
fn an_entry_appears_only_from_a_completion_at_the_position_its_request_named() {
    let mut tables = tables();
    attach(&mut tables, 1, 3);
    assert_eq!(tables.slot(OwnerId(1)), Some(3));

    // A request that got no blocks leaves the table as it was.
    let request = Request::Allocate {
        owner: OwnerId(1),
        class: 0,
        at: 5,
        count: 2,
        units: 0,
    };
    for completion in [
        Completion::Full { region: DEVICE },
        Completion::Refused {
            cause: Cause::Position,
        },
    ] {
        tables.map(3, RequestId(1), &request, &completion).unwrap();
    }
    assert_eq!(entries(&tables, 3, 0), []);

    allocate(&mut tables, 1, 0, 5, &[(DEVICE, 7, 1), (DEVICE, 9, 1)]).unwrap();
    assert_eq!(
        entries(&tables, 3, 0),
        [(5, (DEVICE, 7, 1)), (6, (DEVICE, 9, 1))]
    );
    assert_eq!(tables.run(3, 0, 6), Some((DEVICE, 9, 1)));
    assert_eq!(tables.run(3, 0, 4), None);
    assert_eq!(tables.run(3, 1, 5), None);
    assert_eq!(tables.run(2, 0, 5), None);

    // Slot 0, a slot other than the one the owner's entries are kept under, a position
    // that holds an entry and a completion that does not respond to its request give nothing.
    assert!(allocate(&mut tables, 2, 0, 0, &[(DEVICE, 11, 1)]).is_err());
    let elsewhere = Request::Allocate {
        owner: OwnerId(1),
        class: 0,
        at: 0,
        count: 1,
        units: 0,
    };
    let one = Completion::Allocated {
        runs: vec![(DEVICE, 11, 1)],
        evicted: vec![],
    };
    assert!(tables.map(4, RequestId(2), &elsewhere, &one).is_err());
    assert!(allocate(&mut tables, 1, 0, 4, &[(DEVICE, 11, 1), (DEVICE, 12, 1)]).is_err());
    let without_response = Request::Attach {
        owner: OwnerId(4),
        group: GROUP,
    };
    let allocated = Completion::Allocated {
        runs: vec![(DEVICE, 11, 1)],
        evicted: vec![],
    };
    assert!(
        tables
            .map(3, RequestId(2), &without_response, &allocated)
            .is_err()
    );

    assert_eq!(
        entries(&tables, 3, 0),
        [(5, (DEVICE, 7, 1)), (6, (DEVICE, 9, 1))]
    );
    assert_eq!(tables.slot(OwnerId(4)), None);
}

#[test]
fn a_release_a_detach_and_a_transfer_remove_exactly_the_entries_they_name() {
    let mut tables = tables();
    for owner in 1..=3 {
        attach(&mut tables, owner, owner as u32);
        let first = owner as u32 * 10;
        let runs: Vec<Run> = (0..4).map(|unit| (DEVICE, first + unit, 1)).collect();
        allocate(&mut tables, owner, 0, 0, &runs).unwrap();
    }
    allocate(&mut tables, 1, 1, 0, &[(DEVICE, 50, 2)]).unwrap();

    // A release names positions of one class of one owner.
    let release = Request::Release {
        owner: OwnerId(1),
        class: 0,
        at: 1,
        count: 2,
        after: vec![],
    };
    tables.apply(&release).unwrap();
    assert_eq!(
        entries(&tables, 1, 0),
        [(0, (DEVICE, 10, 1)), (3, (DEVICE, 13, 1))]
    );
    assert_eq!(entries(&tables, 1, 1), [(0, (DEVICE, 50, 2))]);
    assert_eq!(entries(&tables, 2, 0).len(), 4);

    // A detach and a lend name an owner: its slot and every entry of it.
    tables.apply(&detach(2)).unwrap();
    let lend = Request::Lend {
        owner: OwnerId(3),
        lease: 1_000,
        after: vec![],
    };
    tables.apply(&lend).unwrap();
    assert_eq!(entries(&tables, 2, 0), []);
    assert_eq!(entries(&tables, 3, 0), []);
    assert_eq!(tables.slot(OwnerId(2)), None);
    assert_eq!(tables.slot(OwnerId(3)), None);
    assert_eq!(entries(&tables, 1, 0).len(), 2);
    assert_eq!(entries(&tables, 1, 1).len(), 1);

    // A request for an owner the table does not hold changes nothing, and the slot that
    // was left is another owner's to take, without entries.
    tables.apply(&detach(2)).unwrap();
    tables.apply(&release).unwrap();
    attach(&mut tables, 4, 2);
    assert_eq!(entries(&tables, 2, 0), []);
    assert_eq!(entries(&tables, 1, 0).len(), 2);

    // Only a request a worker stamps is applied.
    let unstamped = Request::Attach {
        owner: OwnerId(5),
        group: GROUP,
    };
    assert!(tables.apply(&unstamped).is_err());
}

#[test]
fn a_group_that_reads_a_class_keeps_its_entries_under_the_slot_of_its_own_owner() {
    // Owner 1 is the request's attachment to this group, in slot 2; owner 7 is its
    // attachment to the group that writes the product class 5, whose completions this
    // group is passed under slot 2 too.
    let mut tables = tables();
    attach(&mut tables, 1, 2);
    allocate(&mut tables, 1, 0, 0, &[(DEVICE, 7, 1)]).unwrap();

    let products = Request::Allocate {
        owner: OwnerId(7),
        class: 5,
        at: 0,
        count: 2,
        units: 3,
    };
    let allocated = Completion::Allocated {
        runs: vec![(PRODUCTS, 0, 3), (PRODUCTS, 3, 3)],
        evicted: vec![],
    };
    tables.map(2, RequestId(1), &products, &allocated).unwrap();
    assert_eq!(tables.slot(OwnerId(7)), Some(2));
    assert_eq!(
        entries(&tables, 2, 5),
        [(0, (PRODUCTS, 0, 3)), (1, (PRODUCTS, 3, 3))]
    );

    // The other group's owner does not hold the slot: a third owner cannot attach there,
    // and owner 7's entries are kept under no other slot.
    let attach_there = Request::Attach {
        owner: OwnerId(9),
        group: GROUP,
    };
    assert!(
        tables
            .map(
                2,
                RequestId(2),
                &attach_there,
                &Completion::Attached { slot: 2 }
            )
            .is_err()
    );
    let more = Request::Allocate {
        owner: OwnerId(7),
        class: 5,
        at: 2,
        count: 1,
        units: 3,
    };
    let one = Completion::Allocated {
        runs: vec![(PRODUCTS, 6, 3)],
        evicted: vec![],
    };
    assert!(tables.map(3, RequestId(3), &more, &one).is_err());

    // A request that takes entries away takes only its own owner's: the product owner's
    // detach leaves owner 1's entries, and owner 1's release leaves the products.
    let release = Request::Release {
        owner: OwnerId(1),
        class: 5,
        at: 0,
        count: 2,
        after: vec![],
    };
    tables.apply(&release).unwrap();
    assert_eq!(entries(&tables, 2, 5).len(), 2);

    tables.apply(&detach(7)).unwrap();
    assert_eq!(entries(&tables, 2, 5), []);
    assert_eq!(entries(&tables, 2, 0), [(0, (DEVICE, 7, 1))]);
    assert_eq!(tables.slot(OwnerId(7)), None);
    assert_eq!(tables.slot(OwnerId(1)), Some(2));
}

#[test]
fn a_committed_entry_is_read_only() {
    let mut tables = tables();
    attach(&mut tables, 1, 1);
    allocate(&mut tables, 1, 0, 0, &[(DEVICE, 7, 1), (DEVICE, 8, 1)]).unwrap();
    assert!(tables.writable(1, 0, 0));
    assert!(tables.writable(1, 0, 1));
    assert!(!tables.writable(1, 0, 2));

    let commit = Request::Commit {
        owner: OwnerId(1),
        class: 0,
        at: 0,
        key: Key([1; 32]),
        tokens: 64,
        after: vec![],
    };
    tables.apply(&commit).unwrap();
    assert!(!tables.writable(1, 0, 0));
    assert!(tables.writable(1, 0, 1));
    assert_eq!(tables.run(1, 0, 0), Some((DEVICE, 7, 1)));

    // The block stays its owner's alone when the key is cached already, and is still
    // not written again.
    tables
        .map(1, RequestId(9), &commit, &Completion::Duplicate)
        .unwrap();
    assert!(!tables.writable(1, 0, 0));
}

/// A product its writer wrote in one process and its group reads in two, as the denoising
/// group of a deployment over two hosts reads the conditioning its first text rank wrote: the
/// crossing freezes the entry it reads, and its response gives each rank the runs its own
/// process maps, the reading process an entry it never had and the writing process none new.
#[test]
fn a_crossing_freezes_its_entry_and_maps_only_the_runs_of_each_process() {
    // The product buffer of the first rank of the group on the other host.
    const RECEIVING: u8 = 7;
    let mut writing = tables();
    let mut reading = BlockTables::new(GROUP, &[DEVICE, HOST, RECEIVING], &UNIT_BYTES);
    for tables in [&mut writing, &mut reading] {
        attach(tables, 1, 2);
        allocate(tables, 1, 5, 0, &[(PRODUCTS, 0, 3)]).unwrap();
    }
    assert!(writing.writable(2, 5, 0));
    assert_eq!(reading.runs(2, 5, 0), []);

    // Stamped by every rank of the group: the entry a batch wrote is frozen, and a rank
    // that holds none is left as it was.
    let replicate = Request::Replicate {
        owner: OwnerId(1),
        class: 5,
        at: 0,
        from: PRODUCTS,
        group: GROUP,
        after: vec![],
    };
    for tables in [&mut writing, &mut reading] {
        tables.apply(&replicate).unwrap();
        written(tables);
    }
    assert!(!writing.writable(2, 5, 0));

    // The block's runs in the group's regions and its receiving region: each rank keeps
    // those of its own process, read-only, and resets nothing.
    let replicated = Completion::Replicated {
        runs: vec![(PRODUCTS, 0, 3), (RECEIVING, 9, 3)],
        evicted: vec![],
    };
    for tables in [&mut writing, &mut reading] {
        tables
            .map(2, RequestId(2), &replicate, &replicated)
            .unwrap();
    }
    assert_eq!(writing.runs(2, 5, 0), [(PRODUCTS, 0, 3)]);
    assert!(!writing.writable(2, 5, 0));
    assert_eq!(written(&mut writing), []);
    assert_eq!(reading.runs(2, 5, 0), [(RECEIVING, 9, 3)]);
    assert!(!reading.writable(2, 5, 0));
    assert_eq!(
        written(&mut reading),
        [Change {
            slot: 2,
            class: 5,
            position: 0,
            run: Some((RECEIVING, 9, 3)),
            reset: false,
            writable: false,
        }]
    );

    // A response for another group, of no run, to another request, or giving a position
    // runs other than those its entry holds, changes nothing.
    let elsewhere = Request::Replicate {
        owner: OwnerId(1),
        class: 5,
        at: 0,
        from: PRODUCTS,
        group: GroupId(1),
        after: vec![],
    };
    let none = Completion::Replicated {
        runs: vec![],
        evicted: vec![],
    };
    let other = Completion::Replicated {
        runs: vec![(RECEIVING, 12, 3)],
        evicted: vec![],
    };
    let without_response = Request::Release {
        owner: OwnerId(1),
        class: 5,
        at: 0,
        count: 1,
        after: vec![],
    };
    for (request, completion) in [
        (&elsewhere, &replicated),
        (&replicate, &none),
        (&without_response, &replicated),
        (&replicate, &other),
    ] {
        assert!(reading.map(2, RequestId(3), request, completion).is_err());
    }
    assert_eq!(reading.runs(2, 5, 0), [(RECEIVING, 9, 3)]);

    // The owner's release takes the crossed entry away with the others.
    reading.apply(&without_response).unwrap();
    assert_eq!(reading.runs(2, 5, 0), []);
}

/// A group whose ranks lie on two hosts copies a class with a host part on each, this rank's
/// the second the group states: a store writes on the parts its response names, so a rank whose
/// part holds the host copy already leaves it as it is, and a group that states no host parts
/// writes every rank's.
#[test]
fn a_copy_to_the_host_runs_only_on_the_host_parts_its_response_names() {
    let mut stating = tables().with_parts(&[(HOST, Some(1))]);
    let store = Request::Store {
        group: GROUP,
        keys: keys(3),
        tier: Medium::Host,
    };
    // The second key's copy fills the other host's part alone.
    let stored = Completion::Copy {
        group: GROUP,
        keys: keys(3),
        from: vec![(DEVICE, 1, 1), (DEVICE, 2, 1), (DEVICE, 3, 1)],
        to: vec![(HOST, 4, 1), (HOST, 5, 1), (HOST, 6, 1)],
        evicted: vec![],
        encodings: None,
        parts: vec![0b11, 0b01, 0b10],
    };
    stating.map(0, RequestId(1), &store, &stored).unwrap();
    let copy = stating.start_copy().unwrap();
    assert_eq!(
        copy.runs,
        [
            ((DEVICE, 1, 1), (HOST, 4, 1)),
            ((DEVICE, 3, 1), (HOST, 6, 1))
        ]
    );

    // Parts stated for some keys and not others say nothing a rank can follow.
    let short = Completion::Copy {
        group: GROUP,
        keys: keys(3),
        from: vec![(DEVICE, 1, 1), (DEVICE, 2, 1), (DEVICE, 3, 1)],
        to: vec![(HOST, 4, 1), (HOST, 5, 1), (HOST, 6, 1)],
        evicted: vec![],
        encodings: None,
        parts: vec![0b11],
    };
    assert!(stating.map(0, RequestId(2), &store, &short).is_err());

    // A rank whose host part is none of the group's writes none; a group that states no host
    // part has every rank write its own.
    let mut outside = tables().with_parts(&[(HOST, None)]);
    outside.map(0, RequestId(3), &store, &stored).unwrap();
    assert_eq!(outside.start_copy().unwrap().runs, []);
    let mut unstated = tables();
    unstated.map(0, RequestId(4), &store, &stored).unwrap();
    assert_eq!(unstated.start_copy().unwrap().runs.len(), 3);
}

#[test]
fn pinned_and_loaded_entries_are_never_writable() {
    let mut tables = tables();
    attach(&mut tables, 1, 1);

    // Two of three keys were pinned: the leading positions.
    let pin = Request::Pin {
        owner: OwnerId(1),
        class: 0,
        at: 0,
        keys: keys(3),
    };
    let pinned = Completion::Pinned {
        blocks: vec![vec![(DEVICE, 20, 1)], vec![(DEVICE, 21, 1)]],
        host: 1,
    };
    tables.map(1, RequestId(1), &pin, &pinned).unwrap();
    assert_eq!(
        entries(&tables, 1, 0),
        [(0, (DEVICE, 20, 1)), (1, (DEVICE, 21, 1))]
    );

    // A load fills its positions when the `Finish` of its copies is responded to, whether
    // the blocks became the keys' or stayed the owner's alone.
    load(&mut tables, 2, 1, 2, &[(HOST, 0, 1)], &[(DEVICE, 22, 1)]).unwrap();
    load(&mut tables, 3, 1, 3, &[(HOST, 1, 1)], &[(DEVICE, 23, 1)]).unwrap();
    assert_eq!(entries(&tables, 1, 0).len(), 2);

    for (copy, response) in [(2, Completion::Loaded), (3, Completion::Duplicate)] {
        assert_eq!(tables.start_copy().map(|copy| copy.request.0), Some(copy));
        tables.apply(&finish(copy, true)).unwrap();
        tables
            .map(1, RequestId(10), &finish(copy, true), &response)
            .unwrap();
    }
    assert_eq!(tables.run(1, 0, 2), Some((DEVICE, 22, 1)));
    assert_eq!(tables.run(1, 0, 3), Some((DEVICE, 23, 1)));

    for position in 0..4 {
        assert!(!tables.writable(1, 0, position));
    }
}

#[test]
fn a_clone_is_an_entry_only_once_its_copy_is_responded() {
    let mut tables = tables();
    attach(&mut tables, 1, 1);

    let clone = Request::Clone {
        owner: OwnerId(1),
        class: 0,
        at: 6,
        key: Key([1; 32]),
    };
    let copy = Completion::Copy {
        group: GROUP,
        keys: keys(1),
        from: vec![(DEVICE, 30, 1)],
        to: vec![(DEVICE, 31, 1)],
        evicted: vec![],
        encodings: None,
        parts: Vec::new(),
    };
    tables.map(1, RequestId(5), &clone, &copy).unwrap();

    // Until then only the copy writes the destination.
    let started = tables.start_copy().unwrap();
    assert_eq!(started.runs, [((DEVICE, 30, 1), (DEVICE, 31, 1))]);
    tables.apply(&finish(5, true)).unwrap();
    assert_eq!(tables.run(1, 0, 6), None);
    assert!(!tables.writable(1, 0, 6));

    // One `Finish` ends a copy: a give-up that crosses the copy's own is discarded.
    tables.apply(&finish(5, false)).unwrap();

    tables
        .map(1, RequestId(6), &finish(5, true), &Completion::Cloned)
        .unwrap();
    assert_eq!(tables.run(1, 0, 6), Some((DEVICE, 31, 1)));
    assert!(tables.writable(1, 0, 6));
}

#[test]
fn a_copy_is_queued_by_its_completion_and_dropped_by_a_give_up_before_it_starts() {
    let mut tables = tables();
    attach(&mut tables, 1, 1);

    let store = Request::Store {
        group: GROUP,
        keys: keys(2),
        tier: Medium::Host,
    };
    let copy = Completion::Copy {
        group: GROUP,
        keys: keys(2),
        from: vec![(DEVICE, 5, 1), (DEVICE, 6, 1)],
        to: vec![(HOST, 0, 1), (HOST, 1, 1)],
        evicted: vec![],
        encodings: None,
        parts: Vec::new(),
    };
    tables.map(0, RequestId(10), &store, &copy).unwrap();
    load(&mut tables, 11, 1, 0, &[(HOST, 2, 1)], &[(DEVICE, 7, 1)]).unwrap();

    // A copy that names a region of no stated unit size is refused, and queues nothing.
    let unstated = Completion::Copy {
        group: GROUP,
        keys: keys(1),
        from: vec![(9, 0, 1)],
        to: vec![(HOST, 5, 1)],
        evicted: vec![],
        encodings: None,
        parts: Vec::new(),
    };
    assert!(tables.map(0, RequestId(12), &store, &unstated).is_err());

    let queued: Vec<(u64, u64)> = tables
        .queued_copies()
        .map(|(copy, bytes)| (copy.request.0, bytes))
        .collect();
    assert_eq!(queued, [(10, 2048), (11, 1024)]);

    // A copy that no batch has started cannot have run, and stays queued.
    assert!(tables.apply(&finish(11, true)).is_err());
    assert_eq!(tables.queued_copies().count(), 2);

    // The load is given up before a batch takes it: it is never run and fills nothing.
    tables.apply(&finish(11, false)).unwrap();
    tables
        .map(1, RequestId(12), &finish(11, false), &Completion::Done)
        .unwrap();

    let started = tables.start_copy().unwrap();
    assert_eq!(started.request, RequestId(10));
    assert_eq!(
        started.runs,
        [
            ((DEVICE, 5, 1), (HOST, 0, 1)),
            ((DEVICE, 6, 1), (HOST, 1, 1))
        ]
    );
    assert_eq!(tables.start_copy(), None);
    assert_eq!(tables.queued_copies().count(), 0);
    assert_eq!(tables.run(1, 0, 0), None);

    // A started copy is offered to no further batch, also after its end is reported.
    tables.apply(&finish(10, true)).unwrap();
    let stored = Completion::Stored { keys: vec![] };
    tables
        .map(0, RequestId(14), &finish(10, true), &stored)
        .unwrap();
    assert_eq!(tables.start_copy(), None);

    // A load whose owner leaves while its copy runs fills nothing, and the slot's next
    // owner gets no entry from it.
    load(&mut tables, 15, 1, 0, &[(HOST, 3, 1)], &[(DEVICE, 8, 1)]).unwrap();
    assert_eq!(tables.start_copy().map(|copy| copy.request.0), Some(15));
    tables.apply(&detach(1)).unwrap();
    attach(&mut tables, 2, 1);

    tables.apply(&finish(15, true)).unwrap();
    tables
        .map(1, RequestId(16), &finish(15, true), &Completion::Loaded)
        .unwrap();
    assert_eq!(entries(&tables, 1, 0), []);
}

#[test]
fn the_changes_are_taken_once_and_state_what_the_table_holds() {
    let mut tables = tables();
    attach(&mut tables, 1, 2);
    let change = |position, run: Option<Run>, reset, writable| Change {
        slot: 2,
        class: 0,
        position,
        run,
        reset,
        writable,
    };

    allocate(&mut tables, 1, 0, 0, &[(DEVICE, 7, 1), (DEVICE, 8, 1)]).unwrap();
    assert_eq!(
        written(&mut tables),
        [
            change(0, Some((DEVICE, 7, 1)), true, true),
            change(1, Some((DEVICE, 8, 1)), true, true)
        ]
    );
    assert_eq!(written(&mut tables), []);

    // A commit changes no address and makes the entry read-only; a release leaves the position
    // without one.
    let commit = Request::Commit {
        owner: OwnerId(1),
        class: 0,
        at: 0,
        key: Key([1; 32]),
        tokens: 64,
        after: vec![],
    };
    tables.apply(&commit).unwrap();
    assert_eq!(
        written(&mut tables),
        [change(0, Some((DEVICE, 7, 1)), false, false)]
    );
    tables.apply(&commit).unwrap();
    assert_eq!(written(&mut tables), []);

    let release = |at| Request::Release {
        owner: OwnerId(1),
        class: 0,
        at,
        count: 1,
        after: vec![],
    };
    tables.apply(&release(1)).unwrap();
    assert_eq!(written(&mut tables), [change(1, None, false, false)]);

    // A block that was allocated and released between two batches is not reset: its
    // units are no longer the owner's. A pinned block that took a released position is
    // stated once, with its content kept.
    allocate(&mut tables, 1, 0, 1, &[(DEVICE, 9, 1)]).unwrap();
    tables.apply(&release(1)).unwrap();
    allocate(&mut tables, 1, 0, 2, &[(DEVICE, 10, 1)]).unwrap();
    tables.apply(&release(2)).unwrap();
    let pin = Request::Pin {
        owner: OwnerId(1),
        class: 0,
        at: 2,
        keys: keys(1),
    };
    let pinned = Completion::Pinned {
        blocks: vec![vec![(DEVICE, 20, 1)]],
        host: 0,
    };
    tables.map(2, RequestId(3), &pin, &pinned).unwrap();
    assert_eq!(
        written(&mut tables),
        [
            change(1, None, false, false),
            change(2, Some((DEVICE, 20, 1)), false, false)
        ]
    );
    assert_eq!(written(&mut tables), []);
}

/// A write that failed leaves the tables' changes and protections stated: the next write states
/// them again, with what changed since, until a write succeeds.
#[test]
fn changes_stay_stated_until_they_are_written() {
    let mut tables = tables();
    attach(&mut tables, 1, 2);
    allocate(&mut tables, 1, 0, 0, &[(DEVICE, 7, 1)]).unwrap();
    let allocated = Change {
        slot: 2,
        class: 0,
        position: 0,
        run: Some((DEVICE, 7, 1)),
        reset: true,
        writable: true,
    };

    // A write that fails takes nothing.
    assert_eq!(tables.changes(), [allocated]);
    assert_eq!(tables.protections(), [((DEVICE, 7, 1), true)]);

    allocate(&mut tables, 1, 0, 1, &[(DEVICE, 8, 1)]).unwrap();
    let later = Change {
        position: 1,
        run: Some((DEVICE, 8, 1)),
        ..allocated
    };
    assert_eq!(written(&mut tables), [allocated, later]);
    assert_eq!(tables.changes(), []);
    assert_eq!(tables.protections(), []);
}

#[test]
fn an_allocated_entry_a_commit_marked_before_the_next_batch_is_not_reset() {
    let mut tables = tables();
    attach(&mut tables, 1, 2);
    allocate(&mut tables, 1, 0, 0, &[(DEVICE, 7, 1), (DEVICE, 8, 1)]).unwrap();

    // The first block is committed before a batch takes the changes: it is read-only, and a
    // reset would write its units. The second is still the owner's to write.
    let commit = Request::Commit {
        owner: OwnerId(1),
        class: 0,
        at: 0,
        key: Key([1; 32]),
        tokens: 64,
        after: vec![],
    };
    tables.apply(&commit).unwrap();

    let change = |position, unit, reset, writable| Change {
        slot: 2,
        class: 0,
        position,
        run: Some((DEVICE, unit, 1)),
        reset,
        writable,
    };
    assert_eq!(
        written(&mut tables),
        [change(0, 7, false, false), change(1, 8, true, true)]
    );
}

#[test]
fn a_copy_mapped_after_its_owner_left_runs_and_fills_nothing() {
    let mut tables = tables();
    attach(&mut tables, 1, 1);
    tables.apply(&detach(1)).unwrap();

    // The `Copy` of the owner's load arrives after its detach: the copy is queued, since it
    // must run and end with its `Finish`, and the owner is not held again.
    let request = Request::Load {
        owner: OwnerId(1),
        class: 0,
        at: 0,
        keys: keys(1),
    };
    let completion = Completion::Copy {
        group: GROUP,
        keys: keys(1),
        from: vec![(HOST, 0, 1)],
        to: vec![(DEVICE, 7, 1)],
        evicted: vec![],
        encodings: None,
        parts: Vec::new(),
    };
    tables.map(1, RequestId(5), &request, &completion).unwrap();
    assert_eq!(tables.slot(OwnerId(1)), None);

    // The slot's next owner gets nothing from the copy, which runs with the next batch,
    // whatever responds to its `Finish`.
    attach(&mut tables, 2, 1);
    assert_eq!(
        tables.start_copy(),
        Some(BlockCopy {
            request: RequestId(5),
            runs: vec![((HOST, 0, 1), (DEVICE, 7, 1))],
            encodings: None,
        })
    );
    tables.apply(&finish(5, true)).unwrap();
    tables
        .map(1, RequestId(6), &finish(5, true), &Completion::Loaded)
        .unwrap();

    assert_eq!(entries(&tables, 1, 0), []);
    assert_eq!(tables.slot(OwnerId(1)), None);
    assert_eq!(tables.slot(OwnerId(2)), Some(1));
}

#[test]
fn a_rank_keeps_the_run_of_a_block_in_its_own_region() {
    let mut tables = tables();
    attach(&mut tables, 1, 1);

    // Two products of three units, each backed by this rank and by another.
    let products = Request::Allocate {
        owner: OwnerId(1),
        class: 5,
        at: 0,
        count: 2,
        units: 3,
    };
    let allocated = Completion::Allocated {
        runs: vec![
            (PRODUCTS, 0, 3),
            (OTHER_PRODUCTS, 8, 3),
            (PRODUCTS, 3, 3),
            (OTHER_PRODUCTS, 11, 3),
        ],
        evicted: vec![],
    };
    tables.map(1, RequestId(1), &products, &allocated).unwrap();
    assert_eq!(
        entries(&tables, 1, 5),
        [(0, (PRODUCTS, 0, 3)), (1, (PRODUCTS, 3, 3))]
    );
    assert_eq!(tables.run(1, 5, 1), Some((PRODUCTS, 3, 3)));

    // An import's blocks are the owner's to write, and their units, which its task wrote,
    // are not reset; a response of more or fewer runs than blocks is refused.
    attach(&mut tables, 2, 4);
    let import = Request::Import {
        owner: OwnerId(2),
        tables: vec![(0, 0, 2)],
        lender: storage::runtime::Lender {
            endpoint: None,
            session: 1,
            owner: OwnerId(9),
        },
        push: false,
        transport: storage::runtime::transport_code(evoserve::kv::Transport::Nixl),
        trace: 0,
    };
    let short = Completion::Imported {
        runs: vec![(DEVICE, 40, 1)],
        evicted: vec![],
    };
    assert!(tables.map(4, RequestId(2), &import, &short).is_err());
    let imported = Completion::Imported {
        runs: vec![(DEVICE, 40, 1), (DEVICE, 41, 1)],
        evicted: vec![],
    };
    written(&mut tables);
    tables.map(4, RequestId(2), &import, &imported).unwrap();
    assert_eq!(
        entries(&tables, 4, 0),
        [(0, (DEVICE, 40, 1)), (1, (DEVICE, 41, 1))]
    );
    assert!(tables.writable(4, 0, 0) && tables.writable(4, 0, 1));
    assert!(written(&mut tables).iter().all(|change| !change.reset));
    tables.apply(&detach(2)).unwrap();

    // A load into another rank's memory, and a store from it to a host pool this rank
    // maps, are not this rank's to run, and give it no entry; their requests are still
    // started and responded here.
    let encoded = Request::Load {
        owner: OwnerId(1),
        class: 6,
        at: 0,
        keys: keys(1),
    };
    let loaded = Completion::Copy {
        group: GROUP,
        keys: keys(1),
        from: vec![(HOST, 0, 3)],
        to: vec![(OTHER_PRODUCTS, 20, 3)],
        evicted: vec![],
        encodings: None,
        parts: Vec::new(),
    };
    tables.map(1, RequestId(3), &encoded, &loaded).unwrap();
    let store = Request::Store {
        group: GROUP,
        keys: keys(1),
        tier: Medium::Host,
    };
    let stored = Completion::Copy {
        group: GROUP,
        keys: keys(1),
        from: vec![(OTHER_PRODUCTS, 23, 3)],
        to: vec![(HOST, 3, 3)],
        evicted: vec![],
        encodings: None,
        parts: Vec::new(),
    };
    tables.map(0, RequestId(4), &store, &stored).unwrap();

    // Each still counts what it moves over the group, at its larger side: three host units.
    let bytes: Vec<u64> = tables.queued_copies().map(|(_, bytes)| bytes).collect();
    assert_eq!(bytes, [3 * 1024, 3 * 1024]);

    for request in [3, 4] {
        assert_eq!(
            tables.start_copy(),
            Some(BlockCopy {
                request: RequestId(request),
                runs: vec![],
                encodings: None,
            })
        );
    }

    tables.apply(&finish(3, true)).unwrap();
    tables
        .map(1, RequestId(5), &finish(3, true), &Completion::Loaded)
        .unwrap();
    assert_eq!(entries(&tables, 1, 6), []);
}

/// A cached block of a product backed by both ranks of the process is pinned with both of
/// its runs: the entry keeps both, as an allocated block's does, the device table and the
/// kernels address the rank's own, and the next key's position stays vacant. A completion
/// that states more blocks than the pin named keys is refused, and so is a block with no run.
#[test]
fn a_pinned_block_of_several_memories_keeps_every_run() {
    let mut pinning = tables().with_peers(&[OTHER_PRODUCTS]);
    attach(&mut pinning, 1, 1);
    written(&mut pinning);

    let pin = Request::Pin {
        owner: OwnerId(1),
        class: 5,
        at: 0,
        keys: keys(2),
    };
    let pinned = Completion::Pinned {
        blocks: vec![vec![(PRODUCTS, 4, 3), (OTHER_PRODUCTS, 12, 3)]],
        host: 0,
    };
    pinning.map(1, RequestId(1), &pin, &pinned).unwrap();
    assert_eq!(
        pinning.runs(1, 5, 0),
        [(PRODUCTS, 4, 3), (OTHER_PRODUCTS, 12, 3)]
    );
    assert_eq!(pinning.run(1, 5, 0), Some((PRODUCTS, 4, 3)));
    assert!(!pinning.writable(1, 5, 0));
    assert_eq!(pinning.runs(1, 5, 1), []);

    let mut refusing = tables().with_peers(&[OTHER_PRODUCTS]);
    attach(&mut refusing, 1, 1);
    let one_key = Request::Pin {
        owner: OwnerId(1),
        class: 5,
        at: 0,
        keys: keys(1),
    };
    let two_blocks = Completion::Pinned {
        blocks: vec![vec![(PRODUCTS, 4, 3)], vec![(PRODUCTS, 7, 3)]],
        host: 0,
    };
    assert!(
        refusing
            .map(1, RequestId(1), &one_key, &two_blocks)
            .is_err()
    );
    let no_run = Completion::Pinned {
        blocks: vec![vec![]],
        host: 0,
    };
    assert!(refusing.map(1, RequestId(2), &one_key, &no_run).is_err());
    assert_eq!(refusing.runs(1, 5, 0), []);
}

#[test]
fn a_rank_keeps_every_run_its_process_maps_and_runs_the_copies_of_its_own_memory() {
    // This rank's product buffer and the one of the other rank of its process.
    let mut tables = tables().with_peers(&[OTHER_PRODUCTS]);
    attach(&mut tables, 1, 1);

    // A product backed by both ranks: the entry keeps both runs, and the device table and
    // the kernels address the rank's own.
    let products = Request::Allocate {
        owner: OwnerId(1),
        class: 5,
        at: 0,
        count: 1,
        units: 3,
    };
    let allocated = Completion::Allocated {
        runs: vec![(PRODUCTS, 0, 3), (OTHER_PRODUCTS, 8, 3)],
        evicted: vec![],
    };
    tables.map(1, RequestId(1), &products, &allocated).unwrap();
    assert_eq!(
        tables.runs(1, 5, 0),
        [(PRODUCTS, 0, 3), (OTHER_PRODUCTS, 8, 3)]
    );
    assert_eq!(tables.run(1, 5, 0), Some((PRODUCTS, 0, 3)));
    assert!(tables.writable(1, 5, 0));

    // A block the other rank alone holds is an entry this rank reaches, with nothing for
    // its own device table to address.
    written(&mut tables);
    let pin = Request::Pin {
        owner: OwnerId(1),
        class: 6,
        at: 0,
        keys: keys(1),
    };
    let pinned = Completion::Pinned {
        blocks: vec![vec![(OTHER_PRODUCTS, 12, 2)]],
        host: 0,
    };
    tables.map(1, RequestId(2), &pin, &pinned).unwrap();
    assert_eq!(tables.runs(1, 6, 0), [(OTHER_PRODUCTS, 12, 2)]);
    assert_eq!(tables.run(1, 6, 0), None);
    assert_eq!(entries(&tables, 1, 6), []);
    assert_eq!(
        written(&mut tables),
        [Change {
            slot: 1,
            class: 6,
            position: 0,
            run: None,
            reset: false,
            writable: false,
        }]
    );

    // A load into the other rank's buffer is that rank's copy, which this rank starts with
    // its batch and does not run; its destination is an entry here once it is responded to. The
    // copy carries the encodings its completion names.
    let load = Request::Load {
        owner: OwnerId(1),
        class: 6,
        at: 1,
        keys: keys(1),
    };
    let copy = Completion::Copy {
        group: GROUP,
        keys: keys(1),
        from: vec![(HOST, 4, 3)],
        to: vec![(OTHER_PRODUCTS, 0, 3)],
        evicted: vec![],
        encodings: Some(([1; 32], [2; 32])),
        parts: Vec::new(),
    };
    tables.map(1, RequestId(3), &load, &copy).unwrap();
    assert_eq!(
        tables.start_copy(),
        Some(BlockCopy {
            request: RequestId(3),
            runs: vec![],
            encodings: Some(([1; 32], [2; 32])),
        })
    );
    tables.apply(&finish(3, true)).unwrap();
    tables
        .map(1, RequestId(4), &finish(3, true), &Completion::Loaded)
        .unwrap();
    assert_eq!(tables.runs(1, 6, 1), [(OTHER_PRODUCTS, 0, 3)]);
    assert!(!tables.writable(1, 6, 1));

    // A detach takes the owner's entries, every run of each with them.
    tables.apply(&detach(2)).unwrap();
    assert_eq!(tables.runs(4, 5, 0), []);
}

/// Recurrent-state working blocks live at `LIVE` (`1 << 30`) and above; mapping them must stay
/// indexed in `entries` without resizing `dense_runs` to an 8 GiB Vec per slot.
#[test]
fn live_state_positions_do_not_grow_dense_runs() {
    let mut tables = tables();
    attach(&mut tables, 1, 1);

    let live = crate::batch::cache::LIVE;
    let allocate = Request::Allocate {
        owner: OwnerId(1),
        class: 2,
        at: live,
        count: 2,
        units: 4,
    };
    let allocated = Completion::Allocated {
        runs: vec![(DEVICE, 10, 4), (DEVICE, 14, 4)],
        evicted: vec![],
    };
    tables.map(1, RequestId(1), &allocate, &allocated).unwrap();

    assert_eq!(tables.run(1, 2, live), Some((DEVICE, 10, 4)));
    assert_eq!(tables.run(1, 2, live + 1), Some((DEVICE, 14, 4)));
    assert!(tables.dense_runs(1, 2).is_empty());
}

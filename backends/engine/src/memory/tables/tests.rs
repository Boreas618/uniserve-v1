use storage::Key;

use super::*;

const GROUP: GroupId = GroupId(0);

/// The group's arena, its host region of pages and its product buffer.
const ARENA: u8 = 0;
const HOST: u8 = 4;
const PRODUCTS: u8 = 2;
/// Another epoch's arena, which this rank does not map.
const FOREIGN: u8 = 9;

/// Class 0: an appended context of two layers, a page each; class 1: an overwritten context of
/// three layer fields; class 2: media products, one page of units.
const KV: u8 = 0;
const STATE: u8 = 1;

fn tables() -> BlockTables {
    BlockTables::new(
        GROUP,
        &[(ARENA, 2 << 20), (HOST, 4096), (PRODUCTS, 256)],
        &[2, 3, 0],
    )
}

fn page(arena: u8, offset: u64, bytes: u64) -> Page {
    Page {
        arena: u32::from(arena),
        offset,
        bytes,
    }
}

/// One block of class `KV` at byte `offset` of `arena`: two 4 KiB pages, one per layer.
fn kv_block(arena: u8, offset: u64) -> Vec<Page> {
    vec![page(arena, offset, 4096), page(arena, offset + 4096, 4096)]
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

fn attach(tables: &mut BlockTables, owner: u64, slot: u32) {
    let request = Request::Attach {
        owner: OwnerId(owner),
        group: GROUP,
    };
    tables
        .map(
            slot,
            RequestId(0),
            Some(&request),
            &Completion::Attached { slot },
        )
        .expect("an owner is attached");
}

/// Hands the table a `Grow` of `owner` with the `Place` of `blocks`.
fn place(
    tables: &mut BlockTables,
    (owner, slot): (u64, u32),
    blocks: Vec<(u8, u32, Vec<Page>)>,
) -> Result<()> {
    let request = Request::Grow {
        group: GROUP,
        stamp: 1,
        items: vec![(OwnerId(owner), vec![(KV, 64)])],
    };
    let completion = Completion::Place {
        owner: OwnerId(owner),
        through: 64,
        blocks,
    };
    tables.map(slot, RequestId(1), Some(&request), &completion)
}

fn finish(copy: u64, ok: bool) -> Request {
    Request::Finish {
        copy: RequestId(copy),
        ok,
        after: vec![],
    }
}

/// A placed block is writable and reset once; each of its pages is the rank's to address; a
/// position no completion named holds no entry.
#[test]
fn a_placed_block_is_a_writable_entry_reset_once() {
    let mut tables = tables();
    attach(&mut tables, 1, 3);
    place(&mut tables, (1, 3), vec![(KV, 0, kv_block(ARENA, 0))]).unwrap();

    assert!(tables.writable(3, KV, 0));
    assert!(!tables.writable(3, KV, 1));
    assert_eq!(tables.own(3, KV, 0), Some(kv_block(ARENA, 0)));

    let changes = written(&mut tables);
    assert_eq!(changes.len(), 1);
    assert!(changes[0].reset && changes[0].writable);
    assert_eq!(changes[0].pages, Some(kv_block(ARENA, 0)));
    // Taken once: the next write states nothing.
    assert!(written(&mut tables).is_empty());
}

/// A `Place` of a block of other pages than its class holds, or for an owner the `Grow` does not
/// grow, is refused and changes nothing.
#[test]
fn a_place_its_grow_does_not_name_is_refused() {
    let mut tables = tables();
    attach(&mut tables, 1, 3);

    let short = vec![(KV, 0, vec![page(ARENA, 0, 4096)])];
    assert!(place(&mut tables, (1, 3), short).is_err());

    let request = Request::Grow {
        group: GROUP,
        stamp: 1,
        items: vec![(OwnerId(2), vec![(KV, 64)])],
    };
    let completion = Completion::Place {
        owner: OwnerId(1),
        through: 64,
        blocks: vec![(KV, 0, kv_block(ARENA, 0))],
    };
    assert!(
        tables
            .map(3, RequestId(1), Some(&request), &completion)
            .is_err()
    );
    assert!(tables.changes().is_empty());
}

/// A pinned block is read-only, and a commit makes a placed one read-only without resetting it.
#[test]
fn pinned_and_committed_entries_are_read_only() {
    let mut tables = tables();
    attach(&mut tables, 1, 3);

    let pin = Request::Pin {
        owner: OwnerId(1),
        class: KV,
        at: 0,
        keys: keys(1),
    };
    let pinned = Completion::Pinned {
        blocks: vec![kv_block(ARENA, 1 << 20)],
        host: 0,
    };
    tables.map(3, RequestId(2), Some(&pin), &pinned).unwrap();
    assert!(!tables.writable(3, KV, 0));

    place(&mut tables, (1, 3), vec![(KV, 1, kv_block(ARENA, 0))]).unwrap();
    let commit = Request::Commit {
        owner: OwnerId(1),
        class: KV,
        at: 1,
        key: Key([7; 32]),
        tokens: 64,
        after: vec![],
    };
    tables.apply(&commit).unwrap();

    // A placement a commit marked before the next batch is no write target and no reset.
    let changes = written(&mut tables);
    let placed = changes.iter().find(|change| change.position == 1).unwrap();
    assert!(!placed.writable && !placed.reset);
    assert!(changes.iter().all(|change| !change.writable));
}

/// A taken block enters the table read-only without resetting its pages, and `Taken` stating more
/// blocks than asked is rejected.
#[test]
fn taken_entries_are_read_only_and_bounded_by_count() {
    let mut tables = tables();
    attach(&mut tables, 1, 3);

    let take = Request::Take {
        owner: OwnerId(1),
        session: 1,
        lent: OwnerId(9),
        class: KV,
        at: 0,
        count: 2,
    };
    let taken = Completion::Taken {
        blocks: vec![kv_block(ARENA, 1 << 20), kv_block(ARENA, 2 << 20)],
    };
    tables.map(3, RequestId(2), Some(&take), &taken).unwrap();
    assert!(!tables.writable(3, KV, 0));
    assert!(!tables.writable(3, KV, 1));
    let changes = written(&mut tables);
    assert_eq!(changes.len(), 2);
    assert!(
        changes
            .iter()
            .all(|change| !change.writable && !change.reset)
    );

    let too_many = Request::Take {
        owner: OwnerId(1),
        session: 1,
        lent: OwnerId(9),
        class: KV,
        at: 2,
        count: 1,
    };
    assert!(
        tables
            .map(3, RequestId(3), Some(&too_many), &taken)
            .is_err()
    );
}

/// A release and a detach take exactly the entries they name away, each a change to no entry.
#[test]
fn a_release_and_a_detach_remove_exactly_their_entries() {
    let mut tables = tables();
    attach(&mut tables, 1, 3);
    attach(&mut tables, 2, 4);
    let blocks = (0..3)
        .map(|at| (KV, at, kv_block(ARENA, u64::from(at) << 16)))
        .collect();
    place(&mut tables, (1, 3), blocks).unwrap();
    place(&mut tables, (2, 4), vec![(KV, 0, kv_block(ARENA, 1 << 20))]).unwrap();
    written(&mut tables);

    let release = Request::Release {
        owner: OwnerId(1),
        class: KV,
        at: 1,
        count: 2,
        after: vec![],
    };
    tables.apply(&release).unwrap();
    let changes = written(&mut tables);
    assert_eq!(
        changes.iter().map(|c| c.position).collect::<Vec<_>>(),
        [1, 2]
    );
    assert!(changes.iter().all(|change| change.pages.is_none()));
    assert!(tables.own(3, KV, 0).is_some());

    tables
        .apply(&Request::Detach {
            owner: OwnerId(1),
            after: vec![],
        })
        .unwrap();
    assert!(tables.own(3, KV, 0).is_none());
    assert!(tables.own(4, KV, 0).is_some());
}

/// A state block's pages are one per layer field, and its live column is position 0.
#[test]
fn an_overwritten_block_holds_a_page_per_layer_field() {
    let mut tables = tables();
    attach(&mut tables, 1, 3);
    let live = vec![
        page(ARENA, 0, 512),
        page(ARENA, 512, 512),
        page(ARENA, 1024, 512),
    ];
    place(&mut tables, (1, 3), vec![(STATE, 0, live.clone())]).unwrap();

    let changes = written(&mut tables);
    assert_eq!(changes[0].class, STATE);
    assert_eq!(changes[0].pages, Some(live));
}

/// A move repoints every entry that names its page, a shared one in every slot, once carried
/// out; a move not carried out leaves them; a moved page keeps its state and is not reset.
#[test]
fn a_move_repoints_every_entry_of_its_page_once_carried_out() {
    let mut tables = tables();
    attach(&mut tables, 1, 3);
    attach(&mut tables, 2, 4);
    let shared = kv_block(ARENA, 1 << 20);
    for (owner, slot) in [(1, 3), (2, 4)] {
        let pin = Request::Pin {
            owner: OwnerId(owner),
            class: KV,
            at: 0,
            keys: keys(1),
        };
        let pinned = Completion::Pinned {
            blocks: vec![shared.clone()],
            host: 0,
        };
        tables.map(slot, RequestId(2), Some(&pin), &pinned).unwrap();
    }
    written(&mut tables);

    let to = page(ARENA, 3 << 20, 4096);
    let moved = Completion::Move {
        id: 5,
        page: shared[0],
        to: Location::Page(to),
        after: vec![],
    };
    tables.map(u32::MAX, RequestId(0), None, &moved).unwrap();
    assert!(tables.has_moves());

    let moves = tables.start_moves(u64::MAX);
    assert_eq!(moves.len(), 1);
    assert!(moves[0].copies && moves[0].possible);
    // Until carried out, both slots name the old page.
    assert_eq!(tables.pages(3, KV, 0)[0], shared[0]);

    tables.moved(&moves[0], true);
    for slot in [3, 4] {
        assert_eq!(tables.pages(slot, KV, 0), [to, shared[1]]);
    }
    let changes = written(&mut tables);
    assert_eq!(changes.len(), 2);
    assert!(changes.iter().all(|change| !change.reset));

    // The old page is free now: no entry names it.
    let freed = Completion::Freed {
        pages: vec![shared[0]],
    };
    tables.map(u32::MAX, RequestId(0), None, &freed).unwrap();
    // The new one is still named.
    let named = Completion::Freed { pages: vec![to] };
    assert!(tables.map(u32::MAX, RequestId(0), None, &named).is_err());
}

/// The pool repoints a moved block only once it takes the move's `Moved`, so a pin and a store's
/// copy it answered before then name the page's old place, and may reach the table after the
/// worker carried the move out: their entry and their copy take the new place. The `Freed` of
/// the old place that follows the `Moved` then frees a page no entry names, and once it is free
/// a completion that names it again names a page the pool placed anew.
#[test]
fn a_completion_the_pool_wrote_before_a_carried_move_ended_names_the_new_place() {
    let mut tables = tables();
    attach(&mut tables, 1, 3);
    attach(&mut tables, 2, 4);
    let shared = kv_block(ARENA, 1 << 20);
    let pin = |owner: u64| Request::Pin {
        owner: OwnerId(owner),
        class: KV,
        at: 0,
        keys: keys(1),
    };
    let pinned = Completion::Pinned {
        blocks: vec![shared.clone()],
        host: 0,
    };
    tables.map(3, RequestId(2), Some(&pin(1)), &pinned).unwrap();

    // The worker carries the move of the block's first page out with its next batch.
    let to = page(ARENA, 3 << 20, 4096);
    let moved = Completion::Move {
        id: 5,
        page: shared[0],
        to: Location::Page(to),
        after: vec![],
    };
    tables.map(u32::MAX, RequestId(0), None, &moved).unwrap();
    let moves = tables.start_moves(u64::MAX);
    tables.moved(&moves[0], true);
    assert_eq!(tables.pages(3, KV, 0), [to, shared[1]]);

    // Owner 2's pin and a store, answered before the pool took the `Moved`, name the old place.
    tables.map(4, RequestId(6), Some(&pin(2)), &pinned).unwrap();
    assert_eq!(tables.pages(4, KV, 0), [to, shared[1]]);
    let store = Request::Store {
        group: GROUP,
        keys: keys(1),
        tier: storage::runtime::Medium::Host,
    };
    let stored = Completion::Copy {
        group: GROUP,
        keys: keys(1),
        from: shared.clone(),
        to: vec![page(HOST, 0, 8192)],
        encodings: None,
        parts: Vec::new(),
    };
    tables
        .map(u32::MAX, RequestId(7), Some(&store), &stored)
        .unwrap();
    let copy = tables.start_copy().unwrap();
    assert_eq!(copy.pages[0].0, to);
    assert_eq!(copy.pages[1].0, shared[1]);

    // The pool took the `Moved` and frees the old place, which no entry names.
    let freed = Completion::Freed {
        pages: vec![shared[0]],
    };
    tables.map(u32::MAX, RequestId(0), None, &freed).unwrap();
    let named = Completion::Freed { pages: vec![to] };
    assert!(tables.map(u32::MAX, RequestId(0), None, &named).is_err());

    // Placed anew under another owner's block, the old place is named as it is.
    attach(&mut tables, 3, 5);
    place(&mut tables, (3, 5), vec![(KV, 0, shared.clone())]).unwrap();
    assert_eq!(tables.pages(5, KV, 0), shared);
}

/// A copy queued before a move of the page it reads was carried out reads the page's new place
/// when a later batch starts it.
#[test]
fn a_copy_queued_before_a_carried_move_reads_the_new_place() {
    let mut tables = tables();
    let block = kv_block(ARENA, 1 << 20);
    let store = Request::Store {
        group: GROUP,
        keys: keys(1),
        tier: storage::runtime::Medium::Host,
    };
    let stored = Completion::Copy {
        group: GROUP,
        keys: keys(1),
        from: block.clone(),
        to: vec![page(HOST, 0, 8192)],
        encodings: None,
        parts: Vec::new(),
    };
    tables
        .map(u32::MAX, RequestId(7), Some(&store), &stored)
        .unwrap();

    let to = page(ARENA, 3 << 20, 4096);
    let moved = Completion::Move {
        id: 5,
        page: block[1],
        to: Location::Page(to),
        after: vec![],
    };
    tables.map(u32::MAX, RequestId(0), None, &moved).unwrap();
    let moves = tables.start_moves(u64::MAX);
    tables.moved(&moves[0], true);

    let copy = tables.start_copy().unwrap();
    assert_eq!(copy.pages[0].0, block[0]);
    assert_eq!(copy.pages[1].0, to);
}

/// Moves start in the order asked, as many as the copy budget admits together, a larger one
/// alone; a move to a tier is one the rank cannot carry out.
#[test]
fn moves_start_within_the_copy_budget() {
    let mut tables = tables();
    for (id, offset) in [(1, 0), (2, 4096), (3, 8192)] {
        let moved = Completion::Move {
            id,
            page: page(ARENA, offset, 4096),
            to: Location::Page(page(ARENA, (1 << 20) + offset, 4096)),
            after: vec![],
        };
        tables.map(u32::MAX, RequestId(0), None, &moved).unwrap();
    }
    let tier = Completion::Move {
        id: 4,
        page: page(ARENA, 16384, 4096),
        to: Location::Tier(0),
        after: vec![],
    };
    tables.map(u32::MAX, RequestId(0), None, &tier).unwrap();

    let ids = |moves: Vec<PageMove>| moves.iter().map(|m| m.id).collect::<Vec<_>>();
    assert_eq!(ids(tables.start_moves(8192)), [1, 2]);
    assert_eq!(ids(tables.start_moves(1024)), [3]);
    let last = tables.start_moves(u64::MAX);
    assert_eq!(ids(last.clone()), [4]);
    assert!(!last[0].possible);
    assert!(!tables.has_moves());
}

/// A `Freed` of a page an entry still names is refused.
#[test]
fn a_freed_page_no_entry_may_name() {
    let mut tables = tables();
    attach(&mut tables, 1, 3);
    place(&mut tables, (1, 3), vec![(KV, 0, kv_block(ARENA, 0))]).unwrap();

    let freed = Completion::Freed {
        pages: vec![page(ARENA, 4096, 4096)],
    };
    assert!(tables.map(u32::MAX, RequestId(0), None, &freed).is_err());

    let elsewhere = Completion::Freed {
        pages: vec![page(ARENA, 1 << 20, 4096)],
    };
    tables
        .map(u32::MAX, RequestId(0), None, &elsewhere)
        .unwrap();
}

/// A block whose pages lie in an arena the rank does not map gives the rank no entry.
#[test]
fn a_block_in_another_arena_gives_no_entry() {
    let mut tables = tables();
    attach(&mut tables, 1, 3);
    let pin = Request::Pin {
        owner: OwnerId(1),
        class: KV,
        at: 0,
        keys: keys(1),
    };
    let pinned = Completion::Pinned {
        blocks: vec![kv_block(FOREIGN, 0)],
        host: 0,
    };
    tables.map(3, RequestId(2), Some(&pin), &pinned).unwrap();

    assert!(tables.pages(3, KV, 0).is_empty());
    assert!(tables.changes().is_empty());
}

/// A clone's destination is an entry only once the `Finish` of its copy is responded to, and
/// writable then; a copy given up before a batch starts it never runs.
#[test]
fn a_clone_is_an_entry_only_once_its_copy_is_responded() {
    let mut tables = tables();
    attach(&mut tables, 1, 3);
    let clone = Request::Clone {
        owner: OwnerId(1),
        class: KV,
        at: 2,
        key: Key([1; 32]),
    };
    let copy = Completion::Copy {
        group: GROUP,
        keys: keys(1),
        from: kv_block(ARENA, 0),
        to: kv_block(ARENA, 1 << 20),
        encodings: None,
        parts: Vec::new(),
    };
    tables.map(3, RequestId(7), Some(&clone), &copy).unwrap();
    assert!(tables.pages(3, KV, 2).is_empty());

    let (queued, bytes) = tables.queued_copies().next().unwrap();
    assert_eq!((queued.pages.len(), bytes), (2, 8192));
    tables.start_copy().unwrap();
    tables.apply(&finish(7, true)).unwrap();
    tables
        .map(3, RequestId(8), Some(&finish(7, true)), &Completion::Cloned)
        .unwrap();
    assert!(tables.writable(3, KV, 2));

    // A copy given up before it starts is dropped.
    tables.map(3, RequestId(9), Some(&clone), &copy).unwrap();
    tables.apply(&finish(9, false)).unwrap();
    assert!(tables.queued_copies().next().is_none());
}

/// A copy to the host states one host unit per key, which holds the block's pages back to back:
/// the block's pages are copied into it page by page, each at its offset in the unit; a load
/// from the host is split the same way into the pages it fills.
#[test]
fn a_host_unit_is_split_into_the_pages_of_its_block() {
    let mut tables = tables();
    attach(&mut tables, 1, 3);
    let store = Request::Store {
        group: GROUP,
        keys: keys(1),
        tier: storage::runtime::Medium::Host,
    };
    let stored = Completion::Copy {
        group: GROUP,
        keys: keys(1),
        from: kv_block(ARENA, 0),
        to: vec![page(HOST, 8192, 8192)],
        encodings: None,
        parts: Vec::new(),
    };
    tables
        .map(u32::MAX, RequestId(7), Some(&store), &stored)
        .unwrap();
    let (queued, bytes) = tables.queued_copies().next().unwrap();
    assert_eq!(
        queued.pages,
        vec![
            (page(ARENA, 0, 4096), page(HOST, 8192, 4096)),
            (page(ARENA, 4096, 4096), page(HOST, 12288, 4096)),
        ]
    );
    assert_eq!(bytes, 8192);
    tables.start_copy().unwrap();

    let load = Request::Load {
        owner: OwnerId(1),
        class: KV,
        at: 0,
        keys: keys(1),
    };
    let loaded = Completion::Copy {
        group: GROUP,
        keys: keys(1),
        from: vec![page(HOST, 8192, 8192)],
        to: kv_block(ARENA, 1 << 20),
        encodings: None,
        parts: Vec::new(),
    };
    tables.map(3, RequestId(8), Some(&load), &loaded).unwrap();
    let (queued, _) = tables.queued_copies().next().unwrap();
    assert_eq!(
        queued.pages,
        vec![
            (page(HOST, 8192, 4096), page(ARENA, 1 << 20, 4096)),
            (page(HOST, 12288, 4096), page(ARENA, (1 << 20) + 4096, 4096)),
        ]
    );

    // A unit smaller than the block's pages is refused.
    let short = Completion::Copy {
        group: GROUP,
        keys: keys(1),
        from: kv_block(ARENA, 0),
        to: vec![page(HOST, 0, 4096)],
        encodings: None,
        parts: Vec::new(),
    };
    assert!(
        tables
            .map(u32::MAX, RequestId(9), Some(&store), &short)
            .is_err()
    );
}

#[test]
fn temporary_host_region_attach_enables_store_and_load_copies_and_detach_removes_it() {
    const TEMP_HOST: u8 = 4;
    let mut tables = BlockTables::new(GROUP, &[(ARENA, 1 << 20)], &[2, 0]);
    let owner = OwnerId(11);
    let attach = Request::Attach {
        owner,
        group: GROUP,
    };
    tables
        .map(
            5,
            RequestId(1),
            Some(&attach),
            &Completion::Attached { slot: 5 },
        )
        .unwrap();

    // Before attaching TEMP_HOST, a Load copying from TEMP_HOST into ARENA is refused.
    let load = Request::Load {
        owner,
        class: KV,
        at: 0,
        keys: keys(1),
    };
    let loaded = Completion::Copy {
        group: GROUP,
        keys: keys(1),
        from: vec![page(TEMP_HOST, 8192, 8192)],
        to: kv_block(ARENA, 1 << 20),
        encodings: None,
        parts: Vec::new(),
    };
    assert!(tables.map(5, RequestId(2), Some(&load), &loaded).is_err());

    // After attaching TEMP_HOST with this rank's part bit 0, both Store and Load queue exact pages.
    tables.attach_host_regions(&[(TEMP_HOST, 8192)], &[(TEMP_HOST, Some(0))]);

    let store = Request::Store {
        group: GROUP,
        keys: keys(1),
        tier: storage::runtime::Medium::Host,
    };
    let stored = Completion::Copy {
        group: GROUP,
        keys: keys(1),
        from: kv_block(ARENA, 0),
        to: vec![page(TEMP_HOST, 8192, 8192)],
        encodings: None,
        parts: vec![1],
    };
    tables
        .map(u32::MAX, RequestId(3), Some(&store), &stored)
        .unwrap();
    let (queued, bytes) = tables.queued_copies().next().unwrap();
    assert_eq!(queued.pages.len(), 2);
    assert_eq!(bytes, 8192);
    tables.start_copy().unwrap();

    tables.map(5, RequestId(4), Some(&load), &loaded).unwrap();
    let (queued, _) = tables.queued_copies().next().unwrap();
    assert_eq!(queued.pages.len(), 2);
    tables.start_copy().unwrap();

    // After detaching TEMP_HOST, copies from TEMP_HOST are once again rejected.
    tables.detach_host_regions(&[TEMP_HOST]);
    assert!(tables.map(5, RequestId(5), Some(&load), &loaded).is_err());
}

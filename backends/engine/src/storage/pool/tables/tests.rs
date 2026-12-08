use std::ffi::c_void;

use ::storage::Key;
use platform::{Device, LaunchConfig, Library};
use tensor::DType;

use super::storage::{
    DeltaHistory, GatheredUpdates, MAX_HISTORY_ENTRIES, SCATTER_U32_PTX, STEP_DESC_ALIGN,
    coalesce_writes,
};
use super::*;
use crate::storage::context::{ContextLayout, StateField};
use crate::storage::pool::layout::Class;

const GROUP: GroupId = GroupId(0);
const ARENA: u8 = 0;
const HOST: u8 = 4;
const PRODUCTS: u8 = 2;
const FOREIGN: u8 = 9;
const KV: u8 = 0;
const STATE: u8 = 1;

/// Owned snapshot of one [`PendingEntry`] for host-authority assertions.
#[derive(Clone, Debug, PartialEq, Eq)]
struct PendingSnapshot {
    slot: u32,
    class: u8,
    position: u32,
    pages: Vec<Page>,
    writable: bool,
    reset: bool,
    imported: bool,
}

fn host_tables() -> PageTable {
    PageTable::new(
        GROUP,
        &[(ARENA, 2 << 20), (HOST, 4096), (PRODUCTS, 256)],
        &[2, 3, 0],
    )
}

fn arena_page(arena: u8, offset: u64, bytes: u64) -> Page {
    Page {
        arena: u32::from(arena),
        offset,
        bytes,
    }
}

fn kv_block(arena: u8, offset: u64) -> Vec<Page> {
    vec![
        arena_page(arena, offset, 4096),
        arena_page(arena, offset + 4096, 4096),
    ]
}

fn written(tables: &mut PageTable) -> Vec<PendingSnapshot> {
    let entries = tables
        .pending()
        .map(|entry| PendingSnapshot {
            slot: entry.slot,
            class: entry.class,
            position: entry.position,
            pages: entry.pages.to_vec(),
            writable: entry.writable,
            reset: entry.reset,
            imported: entry.imported,
        })
        .collect();
    tables.mark_written();
    entries
}

fn keys(count: u8) -> Vec<Key> {
    (0..count).map(|byte| Key([byte; 32])).collect()
}

fn attach<B: PageTableStorage>(tables: &mut PageTable<B>, owner: u64, slot: u32) {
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

fn place<B: PageTableStorage>(
    tables: &mut PageTable<B>,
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

#[test]
fn a_placed_block_is_a_writable_entry_reset_once() {
    let mut tables = host_tables();
    attach(&mut tables, 1, 3);
    place(&mut tables, (1, 3), vec![(KV, 0, kv_block(ARENA, 0))]).unwrap();

    assert!(tables.writable(3, KV, 0));
    assert!(!tables.writable(3, KV, 1));
    assert_eq!(tables.own(3, KV, 0), Some(kv_block(ARENA, 0).as_slice()));

    let updates = written(&mut tables);
    assert_eq!(updates.len(), 1);
    assert!(updates[0].reset && updates[0].writable);
    assert_eq!(updates[0].pages, kv_block(ARENA, 0));
    assert!(written(&mut tables).is_empty());
}

#[test]
fn a_place_its_grow_does_not_name_is_refused() {
    let mut tables = host_tables();
    attach(&mut tables, 1, 3);

    let short = vec![(KV, 0, vec![arena_page(ARENA, 0, 4096)])];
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
    assert!(!tables.has_pending());
}

#[test]
fn pinned_and_committed_entries_are_read_only() {
    let mut tables = host_tables();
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
    tables.apply_request(&commit).unwrap();

    let updates = written(&mut tables);
    let placed = updates.iter().find(|entry| entry.position == 1).unwrap();
    assert!(!placed.writable && !placed.reset);
    assert!(updates.iter().all(|entry| !entry.writable));
}

#[test]
fn taken_entries_are_read_only_and_bounded_by_count() {
    let mut tables = host_tables();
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
    let updates = written(&mut tables);
    assert_eq!(updates.len(), 2);
    assert!(updates.iter().all(|entry| !entry.writable && !entry.reset));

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

#[test]
fn a_release_and_a_detach_remove_exactly_their_entries() {
    let mut tables = host_tables();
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
    tables.apply_request(&release).unwrap();
    let updates = written(&mut tables);
    assert_eq!(
        updates
            .iter()
            .map(|entry| entry.position)
            .collect::<Vec<_>>(),
        [1, 2]
    );
    assert!(updates.iter().all(|entry| entry.pages.is_empty()));
    assert!(tables.own(3, KV, 0).is_some());

    tables
        .apply_request(&Request::Detach {
            owner: OwnerId(1),
            after: vec![],
        })
        .unwrap();
    assert!(tables.own(3, KV, 0).is_none());
    assert!(tables.own(4, KV, 0).is_some());
}

#[test]
fn an_overwritten_block_holds_a_page_per_layer_field() {
    let mut tables = host_tables();
    attach(&mut tables, 1, 3);
    let live = vec![
        arena_page(ARENA, 0, 512),
        arena_page(ARENA, 512, 512),
        arena_page(ARENA, 1024, 512),
    ];
    place(&mut tables, (1, 3), vec![(STATE, 0, live.clone())]).unwrap();

    let updates = written(&mut tables);
    assert_eq!(updates[0].class, STATE);
    assert_eq!(updates[0].pages, live);
}

#[test]
fn a_move_repoints_every_entry_of_its_page_once_carried_out() {
    let mut tables = host_tables();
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

    let to = arena_page(ARENA, 3 << 20, 4096);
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
    assert_eq!(tables.pages(3, KV, 0)[0], shared[0]);

    tables.moved(&moves[0], true);
    for slot in [3, 4] {
        assert_eq!(tables.pages(slot, KV, 0), [to, shared[1]]);
    }
    let updates = written(&mut tables);
    assert_eq!(updates.len(), 2);
    assert!(updates.iter().all(|entry| !entry.reset));

    let freed = Completion::Freed {
        pages: vec![shared[0]],
    };
    tables.map(u32::MAX, RequestId(0), None, &freed).unwrap();
    let named = Completion::Freed { pages: vec![to] };
    assert!(tables.map(u32::MAX, RequestId(0), None, &named).is_err());
}

#[test]
fn a_completion_the_pool_wrote_before_a_carried_move_ended_names_the_new_place() {
    let mut tables = host_tables();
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

    let to = arena_page(ARENA, 3 << 20, 4096);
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

    tables.map(4, RequestId(6), Some(&pin(2)), &pinned).unwrap();
    assert_eq!(tables.pages(4, KV, 0), [to, shared[1]]);
    let store = Request::Store {
        group: GROUP,
        keys: keys(1),
        tier: ::storage::runtime::Medium::Host,
    };
    let stored = Completion::Copy {
        group: GROUP,
        keys: keys(1),
        from: shared.clone(),
        to: vec![arena_page(HOST, 0, 8192)],
        encodings: None,
        parts: Vec::new(),
    };
    tables
        .map(u32::MAX, RequestId(7), Some(&store), &stored)
        .unwrap();
    let copy = tables.start_copy().unwrap();
    assert_eq!(copy.pages[0].0, to);
    assert_eq!(copy.pages[1].0, shared[1]);

    let freed = Completion::Freed {
        pages: vec![shared[0]],
    };
    tables.map(u32::MAX, RequestId(0), None, &freed).unwrap();
    let named = Completion::Freed { pages: vec![to] };
    assert!(tables.map(u32::MAX, RequestId(0), None, &named).is_err());

    attach(&mut tables, 3, 5);
    place(&mut tables, (3, 5), vec![(KV, 0, shared.clone())]).unwrap();
    assert_eq!(tables.pages(5, KV, 0), shared);
}

#[test]
fn a_copy_queued_before_a_carried_move_reads_the_new_place() {
    let mut tables = host_tables();
    let block = kv_block(ARENA, 1 << 20);
    let store = Request::Store {
        group: GROUP,
        keys: keys(1),
        tier: ::storage::runtime::Medium::Host,
    };
    let stored = Completion::Copy {
        group: GROUP,
        keys: keys(1),
        from: block.clone(),
        to: vec![arena_page(HOST, 0, 8192)],
        encodings: None,
        parts: Vec::new(),
    };
    tables
        .map(u32::MAX, RequestId(7), Some(&store), &stored)
        .unwrap();

    let to = arena_page(ARENA, 3 << 20, 4096);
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

#[test]
fn moves_start_within_the_copy_budget() {
    let mut tables = host_tables();
    for (id, offset) in [(1, 0), (2, 4096), (3, 8192)] {
        let moved = Completion::Move {
            id,
            page: arena_page(ARENA, offset, 4096),
            to: Location::Page(arena_page(ARENA, (1 << 20) + offset, 4096)),
            after: vec![],
        };
        tables.map(u32::MAX, RequestId(0), None, &moved).unwrap();
    }
    let tier = Completion::Move {
        id: 4,
        page: arena_page(ARENA, 16384, 4096),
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

#[test]
fn a_freed_page_no_entry_may_name() {
    let mut tables = host_tables();
    attach(&mut tables, 1, 3);
    place(&mut tables, (1, 3), vec![(KV, 0, kv_block(ARENA, 0))]).unwrap();

    let freed = Completion::Freed {
        pages: vec![arena_page(ARENA, 4096, 4096)],
    };
    assert!(tables.map(u32::MAX, RequestId(0), None, &freed).is_err());

    let elsewhere = Completion::Freed {
        pages: vec![arena_page(ARENA, 1 << 20, 4096)],
    };
    tables
        .map(u32::MAX, RequestId(0), None, &elsewhere)
        .unwrap();
}

#[test]
fn a_block_in_another_arena_gives_no_entry() {
    let mut tables = host_tables();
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
    assert!(!tables.has_pending());
}

#[test]
fn a_clone_is_an_entry_only_once_its_copy_is_responded() {
    let mut tables = host_tables();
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
    tables.apply_request(&finish(7, true)).unwrap();
    tables
        .map(3, RequestId(8), Some(&finish(7, true)), &Completion::Cloned)
        .unwrap();
    assert!(tables.writable(3, KV, 2));

    tables.map(3, RequestId(9), Some(&clone), &copy).unwrap();
    tables.apply_request(&finish(9, false)).unwrap();
    assert!(tables.queued_copies().next().is_none());
}

#[test]
fn a_host_unit_is_split_into_the_pages_of_its_block() {
    let mut tables = host_tables();
    attach(&mut tables, 1, 3);
    let store = Request::Store {
        group: GROUP,
        keys: keys(1),
        tier: ::storage::runtime::Medium::Host,
    };
    let stored = Completion::Copy {
        group: GROUP,
        keys: keys(1),
        from: kv_block(ARENA, 0),
        to: vec![arena_page(HOST, 8192, 8192)],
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
            (arena_page(ARENA, 0, 4096), arena_page(HOST, 8192, 4096)),
            (arena_page(ARENA, 4096, 4096), arena_page(HOST, 12288, 4096)),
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
        from: vec![arena_page(HOST, 8192, 8192)],
        to: kv_block(ARENA, 1 << 20),
        encodings: None,
        parts: Vec::new(),
    };
    tables.map(3, RequestId(8), Some(&load), &loaded).unwrap();
    let (queued, _) = tables.queued_copies().next().unwrap();
    assert_eq!(
        queued.pages,
        vec![
            (
                arena_page(HOST, 8192, 4096),
                arena_page(ARENA, 1 << 20, 4096)
            ),
            (
                arena_page(HOST, 12288, 4096),
                arena_page(ARENA, (1 << 20) + 4096, 4096)
            ),
        ]
    );

    let short = Completion::Copy {
        group: GROUP,
        keys: keys(1),
        from: kv_block(ARENA, 0),
        to: vec![arena_page(HOST, 0, 4096)],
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
    let mut tables = PageTable::new(GROUP, &[(ARENA, 1 << 20)], &[2, 0]);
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

    let load = Request::Load {
        owner,
        class: KV,
        at: 0,
        keys: keys(1),
    };
    let loaded = Completion::Copy {
        group: GROUP,
        keys: keys(1),
        from: vec![arena_page(TEMP_HOST, 8192, 8192)],
        to: kv_block(ARENA, 1 << 20),
        encodings: None,
        parts: Vec::new(),
    };
    assert!(tables.map(5, RequestId(2), Some(&load), &loaded).is_err());

    tables.attach_host_regions(&[(TEMP_HOST, 8192)], &[(TEMP_HOST, Some(0))]);

    let store = Request::Store {
        group: GROUP,
        keys: keys(1),
        tier: ::storage::runtime::Medium::Host,
    };
    let stored = Completion::Copy {
        group: GROUP,
        keys: keys(1),
        from: kv_block(ARENA, 0),
        to: vec![arena_page(TEMP_HOST, 8192, 8192)],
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

    tables.detach_host_regions(&[TEMP_HOST]);
    assert!(tables.map(5, RequestId(5), Some(&load), &loaded).is_err());
}

/// A model of two attention layers of one 64-wide head and one recurrent layer of a
/// convolution window, in blocks of 16 positions: class 0 its keys and values, a block of two
/// pages of 4 KiB aligned at 4 KiB, class 1 its state, a block of one page of 512 bytes.
fn layout() -> CacheLayout {
    let field = |name: &str, dims: &[usize]| StateField {
        name: name.to_owned(),
        dtype: DType::BF16,
        dims: dims.to_vec(),
    };
    let keys = vec![field("keys", &[1, 64]), field("values", &[1, 64])];
    let contexts = [
        ContextLayout::appended_planes("kv", (0, 0), 2, keys),
        ContextLayout::overwritten("conv", 0, vec![vec![field("window", &[2, 128])]]),
    ];
    CacheLayout::new(&contexts, 16, DType::BF16).unwrap()
}

fn page(offset: u64, bytes: u64) -> Page {
    Page {
        arena: 0,
        offset,
        bytes,
    }
}

/// Direct single-`PageTable<MetaTableStorage>` flow: buffer-pool completions update host
/// authority and `flush(None)` populates the dense mirror without any intermediate `Change` queue.
#[test]
fn single_page_table_flushes_host_authority_directly_to_dense_mirror() {
    let layout = layout();
    let mut table = PageTable::<MetaTableStorage>::meta(&layout, 2, 3)
        .unwrap()
        .with_authority(GROUP, &[(ARENA, 1 << 20)], &[1, 1]);
    attach(&mut table, 1, 2);
    place(
        &mut table,
        (1, 2),
        vec![
            (0, 1, vec![page(8 << 10, 8192)]),
            (1, 0, vec![page(1536, 512)]),
        ],
    )
    .unwrap();
    assert!(table.has_pending());

    table.flush(None).unwrap();
    assert!(!table.has_pending());
    let pages = table.host_pages(0);
    assert_eq!((pages[3 + 1], pages[9 + 3 + 1]), (2, 3));
    assert_eq!(table.mirror.appended[0].writable[3 + 1], 1);
    assert_eq!(table.host_state()[4], 3);
}

#[test]
fn a_change_states_each_layer_s_page_index_and_the_block_s_writable_bit() {
    let layout = layout();
    let mut tables = PageTable::<MetaTableStorage>::meta(&layout, 2, 3).unwrap();
    let entry = |class, position, page: Option<Page>| TableEntry {
        slot: 2,
        class,
        position,
        writable: page.is_some(),
        page,
    };

    tables
        .apply_entries(
            &[
                entry(0, 1, Some(page(8 << 10, 8192))),
                entry(1, 0, Some(page(1536, 512))),
            ],
            None,
        )
        .unwrap();
    let pages = tables.host_pages(0);
    assert_eq!((pages[3 + 1], pages[9 + 3 + 1]), (2, 3));
    assert_eq!(tables.mirror.appended[0].writable[3 + 1], 1);
    assert_eq!(tables.host_state()[4], 3);

    tables.apply_entries(&[entry(0, 1, None)], None).unwrap();
    assert_eq!(tables.host_pages(0)[3 + 1], NO_PAGE);
    assert_eq!(tables.mirror.appended[0].writable[3 + 1], 0);
}

#[test]
fn a_change_the_tables_cannot_address_changes_nothing() {
    let mut tables = PageTable::<MetaTableStorage>::meta(&layout(), 2, 3).unwrap();
    let entry = |position, page| TableEntry {
        slot: 1,
        class: 0,
        position,
        page: Some(page),
        writable: true,
    };

    let misaligned = entry(0, page(512, 8192));
    let short = entry(0, page(0, 4096));
    let past = entry(3, page(0, 8192));
    for refused in [misaligned, short, past] {
        assert!(tables.apply_entries(&[refused], None).is_err());
    }
    assert!(tables.host_pages(0).iter().all(|&entry| entry == NO_PAGE));
}

#[test]
fn coalesce_writes_keeps_last_value_per_offset_in_sorted_order() {
    let mut writes = vec![
        WordWrite {
            offset: 10,
            value: 1,
        },
        WordWrite {
            offset: 3,
            value: 2,
        },
        WordWrite {
            offset: 10,
            value: 99,
        },
        WordWrite {
            offset: 7,
            value: 5,
        },
        WordWrite {
            offset: 3,
            value: 42,
        },
    ];
    coalesce_writes(&mut writes);
    assert_eq!(
        writes,
        vec![
            WordWrite {
                offset: 3,
                value: 42,
            },
            WordWrite {
                offset: 7,
                value: 5,
            },
            WordWrite {
                offset: 10,
                value: 99,
            },
        ]
    );
}

#[test]
fn step_desc_layout_aligns_and_packs_all_ten_fields() {
    let layout = layout();
    let shape = StepDescShape {
        max_rows: 4,
        max_tokens: 16,
    };
    let desc = StepDescLayout::new(&layout, 3, shape).unwrap();
    assert_eq!(desc.appended.len(), 1);
    assert!(desc.total_bytes() > 0);
    assert_eq!(desc.total_bytes() % STEP_DESC_ALIGN, 0);
    for off in [
        desc.appended[0].tables,
        desc.appended[0].slots,
        desc.appended[0].writable,
        desc.offsets,
        desc.lengths,
        desc.queries,
        desc.checkpoints,
        desc.pages,
        desc.checkpoint_pages,
        desc.token_pages,
    ] {
        assert_eq!(off % STEP_DESC_ALIGN, 0);
    }

    let high_slot: i64 = 4_295_000_064;
    let app_data = [AppendedStepData {
        class: 0,
        tables: &[10, 11, 12, 13, 14, 15, 20, 21, 22, 23, 24, 25],
        slots: &[1, 2, high_slot, -1, 5, 6, high_slot + 1, -1],
        writable: &[1, 0, 1, 0, 1, 0],
    }];
    let data = StepDescData {
        rows: 2,
        tokens: 4,
        appended: &app_data,
        offsets: &[0, 2, 4],
        lengths: &[10, 20],
        queries: &[2, 2],
        pages: &[1024, 2048],
        checkpoints: &[16, 0],
        checkpoint_pages: &[4096, 8192],
        token_pages: &[512, 1024, 1536, 2048],
    };
    let mut packed = vec![0_u8; desc.total_bytes()];
    desc.pack_into(&data, &mut packed).unwrap();
    assert_eq!(packed.len(), desc.total_bytes());
    assert_eq!(
        bytemuck::cast_slice::<u8, i64>(
            &packed[desc.appended[0].slots..desc.appended[0].slots + 8 * 8]
        ),
        app_data[0].slots
    );
    assert_eq!(
        bytemuck::cast_slice::<u8, u32>(&packed[desc.offsets..desc.offsets + 12]),
        &[0, 2, 4]
    );
    assert_eq!(
        bytemuck::cast_slice::<u8, i64>(&packed[desc.token_pages..desc.token_pages + 32]),
        &[512, 1024, 1536, 2048]
    );

    let bad = StepDescData { rows: 5, ..data };
    assert!(desc.pack_into(&bad, &mut packed).is_err());
}

#[test]
fn table_ring_exact_mapped_bytes_uses_granularity_and_queue_depth_plus_one() {
    let g = 2 << 20;
    assert_eq!(TableRing::exact_mapped_bytes(4096, 0, 2, g), 3 * g);
    assert_eq!(TableRing::exact_mapped_bytes(4096, 1024, 0, g), 2 * g);
    assert_eq!(TableRing::exact_mapped_bytes(g + 4096, 0, 3, g), 4 * 2 * g);
}

fn addresses(layout: &CacheLayout, at: u64) -> Vec<Vec<u64>> {
    let mut tables = PageTable::<MetaTableStorage>::meta(layout, 1, 1).unwrap();
    let entries: Vec<TableEntry> = layout
        .classes
        .iter()
        .enumerate()
        .map(|(class, shape)| {
            let [(bytes, _)] = shape.pages()[..] else {
                panic!("a block of class {class} is one page");
            };
            TableEntry {
                slot: 1,
                class: class as u8,
                position: 0,
                page: Some(page(at, bytes)),
                writable: true,
            }
        })
        .collect();
    tables.apply_entries(&entries, None).unwrap();

    let mut addresses: Vec<Vec<u64>> = layout
        .appended()
        .map(|(class, appended)| {
            let entries = tables.host_pages(class);
            (0..appended.layers as usize)
                .map(|layer| u64::from(entries[layer * 2]) * appended.align)
                .collect()
        })
        .collect();
    let state = tables.host_state();
    addresses.push(
        layout
            .fields
            .iter()
            .enumerate()
            .map(|(field, page)| u64::from(state[field]) * page.align)
            .collect(),
    );
    addresses
}

#[test]
fn a_kernel_reads_each_page_of_a_block_at_its_place_in_the_block() {
    let field = |name: &str, dims: &[usize]| StateField {
        name: name.to_owned(),
        dtype: DType::BF16,
        dims: dims.to_vec(),
    };
    let attention = |heads: usize, width: usize, layers: u32| {
        let fields = vec![
            field("keys", &[heads, width]),
            field("values", &[heads, width]),
        ];
        ContextLayout::appended_planes("kv", (0, 0), layers, fields)
    };
    let gated_delta = vec![
        vec![
            field("window", &[3, 2048]),
            field("matrices", &[8, 128, 128]),
        ];
        30
    ];
    let hybrid = [
        attention(1, 256, 10),
        ContextLayout::overwritten("gated_delta", 0, gated_delta),
    ];
    let dense = [attention(2, 128, 36)];

    let at = 64 << 20;
    for contexts in [&hybrid[..], &dense[..]] {
        let layout = CacheLayout::new(contexts, 64, DType::BF16).unwrap();
        let read = addresses(&layout, at);

        let mut placed: Vec<Vec<(u64, u64, u64)>> = layout
            .appended()
            .map(|(_, appended)| {
                (0..appended.layers)
                    .map(|layer| {
                        (
                            at + appended.layer_offset(layer),
                            appended.bytes,
                            appended.align,
                        )
                    })
                    .collect()
            })
            .collect();
        placed.push(
            layout
                .overwritten()
                .flat_map(|(_, overwritten)| {
                    overwritten
                        .pages()
                        .zip(&overwritten.offsets)
                        .map(|(page, &offset)| (at + offset, page.bytes, page.align))
                        .collect::<Vec<_>>()
                })
                .collect(),
        );

        for (class, (read, placed)) in read.iter().zip(&placed).enumerate() {
            let expected: Vec<u64> = placed.iter().map(|&(address, ..)| address).collect();
            assert_eq!(read, &expected, "class {class}");
            let block = layout
                .classes
                .get(class)
                .map_or(0, |shape| shape.pages()[0].0);
            let mut ranges: Vec<(u64, u64)> = placed
                .iter()
                .map(|&(address, bytes, align)| {
                    assert!(
                        address.is_multiple_of(align),
                        "a page at {address}, align {align}"
                    );
                    (address, address + bytes)
                })
                .collect();
            ranges.sort_unstable();
            for pair in ranges.windows(2) {
                assert!(pair[0].1 <= pair[1].0, "pages {pair:?} overlap");
            }
            if let (Some(first), Some(last)) = (ranges.first(), ranges.last()) {
                assert!(first.0 >= at && (block == 0 || last.1 <= at + block));
            }
        }
    }
}

/// Delta history stays bounded by `MAX_HISTORY_ENTRIES` and `total_words / 2` even when
/// `min_gen` stays pinned at 0 (idle non-rotating `TableRing` slots).
#[test]
fn history_is_bounded_by_entries_and_words() {
    let mut history = DeltaHistory::default();
    let large_table_words = 10_000;

    for generation in 1..=(MAX_HISTORY_ENTRIES as u64 + 40) {
        history.record(
            generation,
            vec![WordWrite {
                offset: (generation as u32) % 16,
                value: generation as u32,
            }],
        );
        history.prune(0, large_table_words);
        assert!(history.entries.len() <= MAX_HISTORY_ENTRIES);
        assert_eq!(
            history.words,
            history.entries.iter().map(|(_, b)| b.len()).sum::<usize>()
        );
    }
    assert_eq!(history.entries.len(), MAX_HISTORY_ENTRIES);
    assert_eq!(history.entries.front().unwrap().0, 41);

    // Recent slot at gen 103 hits the zero-copy single-generation fast path in place.
    let mut gathered = Vec::new();
    let last_gen = MAX_HISTORY_ENTRIES as u64 + 40;
    match history.gather_replay(last_gen - 1, large_table_words, &mut gathered) {
        GatheredUpdates::Single(idx) => {
            let batch = &history.entries[idx].1;
            assert_eq!(batch.len(), 1);
            assert_eq!(batch[0].value, last_gen as u32);
        }
        other => panic!(
            "expected zero-copy Single fast path, got {}",
            match other {
                GatheredUpdates::Snapshot => "Snapshot",
                GatheredUpdates::Scratch => "Scratch",
                GatheredUpdates::Single(_) => unreachable!(),
            }
        ),
    }

    // Multi-generation slot at gen 102 coalesces deltas into `gathered`.
    assert!(matches!(
        history.gather_replay(last_gen - 2, large_table_words, &mut gathered),
        GatheredUpdates::Scratch
    ));
    assert_eq!(gathered.len(), 2);

    // Word-budget overflow clears retained deltas and reports overflow so `TableRingModel`
    // transitions lagging slots to `TableSync::FullRebuild`.
    assert!(history.prune(0, 20));
    assert!(history.entries.is_empty());
    assert_eq!(history.words, 0);
}

/// Overwritten checkpoint columns (`position >= 1`) in the device state table are write targets
/// for recurrent kernels: read-only checkpoints (`writable: false`, such as pinned prefix
/// checkpoints or published checkpoints in `ImmutableArena`) must remain `NO_PAGE` so no kernel
/// ever writes to a read-only page, while live state (`position: 0`) and writable private
/// checkpoints remain populated.
#[test]
fn non_writable_overwritten_checkpoints_are_cleared_while_writable_and_live_pages_remain() {
    let layout = layout();
    // 1 slot -> 2 rows, width 2 -> 3 columns (live 0, checkpoints 1 and 2), 1 state field.
    let mut tables = PageTable::<MetaTableStorage>::meta(&layout, 1, 2).unwrap();
    let state_entry = |position, offset, writable| TableEntry {
        slot: 1,
        class: 1,
        position,
        page: Some(page(offset, 512)),
        writable,
    };

    tables
        .apply_entries(
            &[
                state_entry(0, 1536, true),
                state_entry(1, 2560, true),
                state_entry(2, 3584, false),
            ],
            None,
        )
        .unwrap();
    assert_eq!(tables.host_state()[0], 3);
    assert_eq!(tables.host_state()[1], 5);
    assert_eq!(tables.host_state()[2], NO_PAGE);

    // Publishing/relocating checkpoint 1 marks it read-only and clears its device write slot while
    // leaving the live state column untouched.
    tables
        .apply_entries(&[state_entry(1, 4608, false)], None)
        .unwrap();
    assert_eq!(tables.host_state()[0], 3);
    assert_eq!(tables.host_state()[1], NO_PAGE);
    assert_eq!(tables.host_state()[2], NO_PAGE);
}

#[test]
fn scatter_u32_ptx_declares_expected_entry() {
    let ptx = std::str::from_utf8(SCATTER_U32_PTX).expect("valid UTF-8 PTX");
    assert!(ptx.contains(".version 7.0"));
    assert!(ptx.contains(".visible .entry scatter_u32("));
}

const PROBE_PTX: &[u8] = b"\
.version 7.0
.target sm_80
.address_size 64

.visible .entry write_u32(.param .u64 p_dst, .param .u32 p_val)
{
    .reg .b64 %rd0;
    .reg .b32 %r0;
    ld.param.u64 %rd0, [p_dst];
    ld.param.u32 %r0, [p_val];
    st.global.u32 [%rd0], %r0;
    ret;
}

.visible .entry read_u32(.param .u64 p_src, .param .u64 p_dst)
{
    .reg .b64 %rd0, %rd1;
    .reg .b32 %r0;
    ld.param.u64 %rd0, [p_src];
    ld.param.u64 %rd1, [p_dst];
    ld.global.u32 %r0, [%rd0];
    st.global.u32 [%rd1], %r0;
    ret;
}
";

fn launch_write_u32(
    device: DeviceId,
    stream: &Stream,
    mut addr: u64,
    mut val: u32,
) -> platform::Result<()> {
    let handle = Device::new(device)?;
    let lib = Library::load(&handle, PROBE_PTX)?;
    let kernel = lib.kernel("write_u32")?;
    let mut params: [*mut c_void; 2] = [
        std::ptr::from_mut(&mut addr).cast(),
        std::ptr::from_mut(&mut val).cast(),
    ];
    // SAFETY: `params` matches `write_u32(u64, u32)`.
    unsafe {
        kernel.launch_ex(
            stream,
            &LaunchConfig::new([1, 1, 1], [1, 1, 1]),
            &mut params,
        )
    }?;
    stream.synchronize()
}

fn launch_read_u32(
    device: DeviceId,
    stream: &Stream,
    mut src: u64,
    mut dst: u64,
) -> platform::Result<()> {
    let handle = Device::new(device)?;
    let lib = Library::load(&handle, PROBE_PTX)?;
    let kernel = lib.kernel("read_u32")?;
    let mut params: [*mut c_void; 2] = [
        std::ptr::from_mut(&mut src).cast(),
        std::ptr::from_mut(&mut dst).cast(),
    ];
    // SAFETY: `params` matches `read_u32(u64, u64)`.
    unsafe {
        kernel.launch_ex(
            stream,
            &LaunchConfig::new([1, 1, 1], [1, 1, 1]),
            &mut params,
        )
    }?;
    stream.synchronize()
}

fn assert_illegal_address(err: platform::Error, label: &str) {
    match err {
        platform::Error::Driver { code: 700, .. } => {}
        other => panic!("{label}: expected CUDA_ERROR_ILLEGAL_ADDRESS (700), got {other:?}"),
    }
}

fn run_in_child_process(test_name: &str, mode_env: &str, mode: &str) {
    let exe = std::env::current_exe().expect("current test binary");
    let output = std::process::Command::new(exe)
        .arg("--exact")
        .arg(test_name)
        .arg("--ignored")
        .arg("--nocapture")
        .env(mode_env, mode)
        .output()
        .expect("spawn child test process");
    assert!(
        output.status.success(),
        "child {test_name} ({mode}) failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr),
    );
}

#[test]
#[ignore = "requires a CUDA device"]
fn the_device_tables_hold_the_host_tables_after_a_crossing_through_a_full_ring() {
    let field = |name: &str, dims: &[usize]| StateField {
        name: name.to_owned(),
        dtype: DType::BF16,
        dims: dims.to_vec(),
    };
    let keys = vec![field("keys", &[1, 64]), field("values", &[1, 64])];
    let contexts = [
        ContextLayout::appended_planes("kv", (0, 0), 4, keys),
        ContextLayout::overwritten(
            "conv",
            0,
            vec![vec![field("window", &[2, 128]), field("matrix", &[4, 128])]; 6],
        ),
    ];
    let layout = CacheLayout::new(&contexts, 16, DType::BF16).unwrap();
    let (slots, width) = (32_u32, 16_u32);
    let device = DeviceId(0);
    let stream = Stream::with_least_priority(device).unwrap();
    let mut tables =
        PageTable::<TableRingStorage>::open(&layout, (slots, width), (device, &stream), 512)
            .unwrap();

    let (Class::Appended(kv), Class::Overwritten(state)) = (&layout.classes[0], &layout.classes[1])
    else {
        panic!("an appended and an overwritten class");
    };
    let (kv_bytes, state_bytes) = (kv.block_bytes(), state.bytes);
    let mut next = 64_u64 << 20;
    let mut place = |bytes: u64| {
        let at = next;
        next += bytes.next_multiple_of(4 << 20);
        page(at, bytes)
    };
    let entry = |slot, class, position, block: Page| TableEntry {
        slot,
        class,
        position,
        page: Some(block),
        writable: true,
    };
    let opening: Vec<TableEntry> = (1..=slots)
        .flat_map(|slot| {
            [
                entry(slot, 0, 0, place(kv_bytes)),
                entry(slot, 1, 0, place(state_bytes)),
            ]
        })
        .collect();
    let crossing: Vec<TableEntry> = (1..=slots)
        .flat_map(|slot| {
            [
                entry(slot, 0, 1, place(kv_bytes)),
                entry(slot, 1, 1, place(state_bytes)),
            ]
        })
        .collect();
    for entries in [opening, crossing] {
        tables.apply_entries(&entries, Some(&stream)).unwrap();
    }
    stream.synchronize().unwrap();

    let words = PageTable::bytes(&layout, slots, width) as usize / 4;
    let mut device_words = vec![0_u32; words];
    let ro = tables.storage.ring.ro_lease(tables.active_slot()).unwrap();
    platform::copy_to_host(
        bytemuck::cast_slice_mut(&mut device_words),
        &ro.slice(0, (words * 4) as u64).unwrap(),
        &stream,
    )
    .unwrap();

    let pages = &tables.mirror.appended[0].pages;
    let writable = &tables.mirror.appended[0].writable;
    let state_at = tables.mirror.state_offset() / 4;
    assert_eq!(&device_words[..pages.len()], &pages[..]);
    assert_eq!(
        &device_words[pages.len()..pages.len() + writable.len()],
        &writable[..]
    );
    assert_eq!(
        &device_words[state_at..state_at + tables.mirror.state.len()],
        &tables.mirror.state[..]
    );
    let fields = tables.mirror.aligns.len();
    let row = (slots as usize - 1) * tables.mirror.columns * fields;
    assert!(
        tables.mirror.state[row + fields..row + 2 * fields]
            .iter()
            .all(|&entry| entry != NO_PAGE)
    );

    let pages_len = tables.mirror.appended[0].pages.len();
    let final_kv = place(kv_bytes);
    let final_state = place(state_bytes);
    let duplicate = vec![
        entry(1, 0, 1, place(kv_bytes)),
        entry(1, 1, 1, place(state_bytes)),
        entry(1, 0, 1, final_kv),
        entry(1, 1, 1, final_state),
    ];
    tables.apply_entries(&duplicate, Some(&stream)).unwrap();
    stream.synchronize().unwrap();

    let mut after_dup = vec![0_u32; words];
    let ro = tables.storage.ring.ro_lease(tables.active_slot()).unwrap();
    platform::copy_to_host(
        bytemuck::cast_slice_mut(&mut after_dup),
        &ro.slice(0, (words * 4) as u64).unwrap(),
        &stream,
    )
    .unwrap();
    assert_eq!(
        &after_dup[..pages_len],
        &tables.mirror.appended[0].pages[..]
    );
    assert_eq!(
        &after_dup[state_at..state_at + tables.mirror.state.len()],
        &tables.mirror.state[..]
    );
}

#[test]
#[ignore = "requires a CUDA device"]
fn table_ring_rotates_with_behind_leases_catches_up_deltas_and_stages_step_desc() {
    let layout = layout();
    let (slots, width) = (4_u32, 3_u32);
    let device = DeviceId(0);
    let stream = Stream::with_least_priority(device).unwrap();
    let shape = StepDescShape {
        max_rows: 4,
        max_tokens: 8,
    };
    let mut tables = PageTable::<TableRingStorage>::open_ring(
        &layout,
        (slots, width),
        shape,
        2,
        (device, &stream),
        64 << 10,
    )
    .unwrap();
    assert_eq!(tables.ring_depth(), 3);
    assert_eq!(tables.active_slot(), 0);

    let entry = |slot, class, position, offset, bytes| TableEntry {
        slot,
        class,
        position,
        page: Some(page(offset, bytes)),
        writable: true,
    };

    tables
        .apply_entries(
            &[entry(1, 0, 0, 8 << 10, 8192), entry(1, 1, 0, 512, 512)],
            Some(&stream),
        )
        .unwrap();
    let app0 = [AppendedStepData {
        class: 0,
        tables: &[2, NO_PAGE, NO_PAGE, 3, NO_PAGE, NO_PAGE],
        slots: &[32, 33, 4_295_000_064, -1],
        writable: &[1, 0, 0],
    }];
    let step0 = StepDescData {
        rows: 1,
        tokens: 2,
        appended: &app0,
        offsets: &[0, 2],
        lengths: &[2],
        queries: &[2],
        pages: &[512],
        checkpoints: &[16],
        checkpoint_pages: &[1024],
        token_pages: &[2048, 2560],
    };
    let view0 = tables.stage_step(&step0, &stream).unwrap();
    assert_eq!(view0.slot, 0);
    tables.record_read(0, &stream).unwrap();

    let s1 = tables
        .advance_slot(&[entry(2, 0, 1, 16 << 10, 8192)], &stream)
        .unwrap();
    assert_eq!(s1, 1);
    tables.record_read(1, &stream).unwrap();

    let s2 = tables
        .advance_slot(&[entry(1, 0, 0, 24 << 10, 8192)], &stream)
        .unwrap();
    assert_eq!(s2, 2);
    tables.record_read(2, &stream).unwrap();

    let s3 = tables.advance_slot(&[], &stream).unwrap();
    assert_eq!(s3, 0);
    stream.synchronize().unwrap();
    assert!(!tables.slot_busy(0).unwrap());

    let words = PageTable::bytes(&layout, slots, width) as usize / 4;
    let mut device_words = vec![0_u32; words];
    let ro0 = tables.storage.ring.ro_lease(0).unwrap();
    platform::copy_to_host(
        bytemuck::cast_slice_mut(&mut device_words),
        &ro0.slice(0, (words * 4) as u64).unwrap(),
        &stream,
    )
    .unwrap();
    assert_eq!(device_words, tables.host_snapshot_words());

    let view3 = tables.stage_step(&step0, &stream).unwrap();
    stream.synchronize().unwrap();
    assert_eq!(view3.slot, 0);
    assert_eq!(view3.appended.len(), 1);

    let read_u32 = |t: &Tensor, len: usize| -> Vec<u32> {
        let op = ops::operand(t).unwrap();
        let lease = op.lease().unwrap();
        let mut out = vec![0_u32; len];
        platform::copy_to_host(
            bytemuck::cast_slice_mut(&mut out),
            &lease.slice(0, (len * 4) as u64).unwrap(),
            &stream,
        )
        .unwrap();
        out
    };
    let read_i64 = |t: &Tensor, len: usize| -> Vec<i64> {
        let op = ops::operand(t).unwrap();
        let lease = op.lease().unwrap();
        let mut out = vec![0_i64; len];
        platform::copy_to_host(
            bytemuck::cast_slice_mut(&mut out),
            &lease.slice(0, (len * 8) as u64).unwrap(),
            &stream,
        )
        .unwrap();
        out
    };

    assert_eq!(read_u32(&view3.appended[0].tables, 6), app0[0].tables);
    assert_eq!(read_i64(&view3.appended[0].slots, 4), app0[0].slots);
    assert_eq!(read_u32(&view3.appended[0].writable, 3), app0[0].writable);
    assert_eq!(read_u32(&view3.offsets, 2), step0.offsets);
    assert_eq!(read_u32(&view3.lengths, 1), step0.lengths);
    assert_eq!(read_u32(&view3.queries, 1), step0.queries);
    assert_eq!(read_u32(&view3.checkpoints, 1), step0.checkpoints);
    assert_eq!(read_i64(view3.pages.as_ref().unwrap(), 1), step0.pages);
    assert_eq!(
        read_i64(view3.checkpoint_pages.as_ref().unwrap(), 1),
        step0.checkpoint_pages
    );
    assert_eq!(
        read_i64(view3.token_pages.as_ref().unwrap(), 2),
        step0.token_pages
    );
}

#[test]
#[ignore = "requires a CUDA device"]
fn table_ring_hardware_fault_isolation() {
    const MODE_ENV: &str = "HLSE_TABLE_RING_FAULT_MODE";
    const TEST_NAME: &str = "storage::pool::tables::tests::table_ring_hardware_fault_isolation";
    if let Ok(mode) = std::env::var(MODE_ENV) {
        let layout = layout();
        let device = DeviceId(0);
        let stream = Stream::with_least_priority(device).unwrap();
        let shape = StepDescShape {
            max_rows: 2,
            max_tokens: 4,
        };
        let tables = PageTable::<TableRingStorage>::open_ring(
            &layout,
            (2, 3),
            shape,
            2,
            (device, &stream),
            64 << 10,
        )
        .unwrap();
        let ring = &tables.storage.ring;
        let ro0 = ring.ro_lease(0).unwrap();
        let err = match mode.as_str() {
            "write_table_ro" => launch_write_u32(device, &stream, ro0.address(), 0xDEAD_BEEF)
                .expect_err("write to table_ro must fault"),
            "write_step_desc_ro" => launch_write_u32(
                device,
                &stream,
                ro0.address() + ring.step_desc_offset as u64,
                0xDEAD_BEEF,
            )
            .expect_err("write to StepDesc table_ro must fault"),
            "write_guard_before" => {
                launch_write_u32(device, &stream, ring.guard_before_address(1), 0x1234)
                    .expect_err("write to leading GuardPage must fault")
            }
            "read_guard_after" => {
                let scratch = platform::DeviceAllocation::linear(device, 64).unwrap();
                launch_read_u32(
                    device,
                    &stream,
                    ring.guard_after_address(1),
                    scratch.address(),
                )
                .expect_err("read from trailing GuardPage must fault")
            }
            other => panic!("unexpected mode {other}"),
        };
        assert_illegal_address(err, &mode);
        return;
    }

    for mode in [
        "write_table_ro",
        "write_step_desc_ro",
        "write_guard_before",
        "read_guard_after",
    ] {
        run_in_child_process(TEST_NAME, MODE_ENV, mode);
    }
}

#[test]
#[ignore = "requires a CUDA device"]
fn table_ring_bounded_history_catches_up_lagged_slot_on_gpu() {
    let layout = layout();
    let block = layout.appended().next().unwrap().1.block_bytes();
    let device = DeviceId(0);
    let stream = Stream::with_least_priority(device).unwrap();
    let mut tables = PageTable::<TableRingStorage>::open_ring(
        &layout,
        (2, 4),
        StepDescShape::default(),
        2,
        (device, &stream),
        64 << 10,
    )
    .unwrap();

    let steps = (MAX_HISTORY_ENTRIES as u64) + 32;
    for step in 0..steps {
        let pos = (step % 4) as u32;
        let page_idx = (step % 7) + 1;
        tables
            .apply_entries(
                &[TableEntry {
                    slot: 1,
                    class: 0,
                    position: pos,
                    page: Some(Page {
                        arena: 0,
                        offset: page_idx * block,
                        bytes: block,
                    }),
                    writable: step % 2 == 0,
                }],
                Some(&stream),
            )
            .unwrap();
        assert!(tables.storage.history.entries.len() <= MAX_HISTORY_ENTRIES);
    }

    let slot1 = tables.advance_slot(&[], &stream).unwrap();
    assert_eq!(slot1, 1);
    stream.synchronize().unwrap();

    let dev_pages = tables.pages_tensor(0).unwrap();
    let op = ops::operand(&dev_pages).unwrap();
    let lease = op.lease().unwrap();
    let expected = tables.host_pages(0);
    let mut got = vec![0_u32; expected.len()];
    platform::copy_to_host(
        bytemuck::cast_slice_mut(&mut got),
        &lease.slice(0, (expected.len() * 4) as u64).unwrap(),
        &stream,
    )
    .unwrap();
    assert_eq!(got, expected);
}

#[test]
fn dual_arena_move_into_immutable_clears_writable_across_all_imported_slots() {
    const ARENA_RW: u8 = 0;
    const ARENA_RO: u8 = 2;

    let mut tables = PageTable::new(GROUP, &[(ARENA_RW, 2 << 20), (ARENA_RO, 2 << 20)], &[1])
        .with_immutable_regions(&[ARENA_RO]);

    attach(&mut tables, 1, 1);
    attach(&mut tables, 2, 2);

    let shared_rw = arena_page(ARENA_RW, 4096, 4096);
    let private_rw = arena_page(ARENA_RW, 8192, 4096);
    let import_req = |owner: u64, count: u32| Request::Import {
        owner: OwnerId(owner),
        tables: vec![(KV, 0, count)],
        lender: ::storage::runtime::Lender {
            endpoint: None,
            session: 99,
            owner: OwnerId(owner),
        },
        push: false,
        transport: ::storage::runtime::TransportCode(0),
        trace: 0,
    };

    // Both precopy owners mount the same deduplicated `imported_sources` block at pos 0 in
    // `ARENA_RW`, while slot 1 also holds an uncommitted private tail block at pos 1.
    tables
        .map(
            1,
            RequestId(1),
            Some(&import_req(1, 2)),
            &Completion::Imported {
                pages: vec![shared_rw, private_rw],
            },
        )
        .unwrap();
    tables
        .map(
            2,
            RequestId(2),
            Some(&import_req(2, 1)),
            &Completion::Imported {
                pages: vec![shared_rw],
            },
        )
        .unwrap();
    assert!(tables.writable(1, KV, 0));
    assert!(tables.writable(1, KV, 1));
    assert!(tables.writable(2, KV, 0));

    // Publication moves the shared block from `ARENA_RW` into hardware read-only `ARENA_RO`
    // (as triggered by `prefix_seed`'s unstamped `Commit` -> `publish_block_if_dual`).
    let ro_page = arena_page(ARENA_RO, 0, 4096);
    tables
        .map(
            u32::MAX,
            RequestId(0),
            None,
            &Completion::Move {
                id: 7,
                page: shared_rw,
                to: Location::Page(ro_page),
                after: vec![],
            },
        )
        .unwrap();
    let moves = tables.start_moves(u64::MAX);
    assert_eq!(moves.len(), 1);
    tables.moved(&moves[0], true);

    for slot in [1, 2] {
        assert_eq!(tables.pages(slot, KV, 0), [ro_page]);
        assert!(
            !tables.writable(slot, KV, 0),
            "slot {slot} pos 0 moved to ImmutableArena must become read-only"
        );
    }
    // Private uncommitted tail block in `ARENA_RW` stays writable.
    assert_eq!(tables.pages(1, KV, 1), [private_rw]);
    assert!(tables.writable(1, KV, 1));

    let updates = written(&mut tables);
    for slot in [1, 2] {
        let entry = updates
            .iter()
            .find(|u| u.slot == slot && u.class == KV && u.position == 0)
            .expect("moved slot entry must be dirty");
        assert_eq!(entry.pages, vec![ro_page]);
        assert!(!entry.writable && !entry.reset);
    }
    let tail = updates
        .iter()
        .find(|u| u.slot == 1 && u.class == KV && u.position == 1)
        .expect("private tail entry must be dirty");
    assert!(tail.writable);
}

#[test]
fn dual_arena_import_naming_immutable_or_carried_ro_page_enters_read_only() {
    const ARENA_RW: u8 = 0;
    const ARENA_RO: u8 = 2;

    let mut tables = PageTable::new(GROUP, &[(ARENA_RW, 2 << 20), (ARENA_RO, 2 << 20)], &[1])
        .with_immutable_regions(&[ARENA_RO]);

    attach(&mut tables, 1, 1);
    attach(&mut tables, 2, 2);

    let old_rw = arena_page(ARENA_RW, 4096, 4096);
    let ro_direct = arena_page(ARENA_RO, 0, 4096);
    let ro_carried = arena_page(ARENA_RO, 4096, 4096);
    let tail_rw = arena_page(ARENA_RW, 8192, 4096);

    // Carry a move `old_rw -> ro_carried` so `self.host.carried` translates stale `old_rw`
    // completions arriving before `Freed`.
    tables
        .map(
            u32::MAX,
            RequestId(0),
            None,
            &Completion::Move {
                id: 9,
                page: old_rw,
                to: Location::Page(ro_carried),
                after: vec![],
            },
        )
        .unwrap();
    let moves = tables.start_moves(u64::MAX);
    tables.moved(&moves[0], true);

    let import = |owner: u64, count: u32| Request::Import {
        owner: OwnerId(owner),
        tables: vec![(KV, 0, count)],
        lender: ::storage::runtime::Lender {
            endpoint: None,
            session: 99,
            owner: OwnerId(owner),
        },
        push: false,
        transport: ::storage::runtime::TransportCode(0),
        trace: 0,
    };

    // Slot 1 receives one direct `ARENA_RO` page (pos 0) and one `ARENA_RW` tail page (pos 1).
    tables
        .map(
            1,
            RequestId(10),
            Some(&import(1, 2)),
            &Completion::Imported {
                pages: vec![ro_direct, tail_rw],
            },
        )
        .unwrap();
    assert_eq!(tables.pages(1, KV, 0), [ro_direct]);
    assert!(!tables.writable(1, KV, 0));
    assert_eq!(tables.pages(1, KV, 1), [tail_rw]);
    assert!(tables.writable(1, KV, 1));

    // Slot 2 receives `old_rw` which `carried` redirects to `ro_carried`; it must also enter
    // read-only.
    tables
        .map(
            2,
            RequestId(11),
            Some(&import(2, 1)),
            &Completion::Imported {
                pages: vec![old_rw],
            },
        )
        .unwrap();
    assert_eq!(tables.pages(2, KV, 0), [ro_carried]);
    assert!(!tables.writable(2, KV, 0));

    let updates = written(&mut tables);
    assert!(
        updates
            .iter()
            .filter(|u| u.position == 0)
            .all(|u| !u.writable && !u.reset)
    );
}

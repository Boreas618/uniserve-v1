use ::storage::Key;
use platform::{DeviceId, Stream};
use tensor::DType;

use super::storage::{SCATTER_U32_PTX, WordWrite, coalesce_writes};
use super::*;
use crate::storage::context::{ContextLayout, StateField};
use crate::storage::pool::layout::{CacheLayout, Class};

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

fn attach(tables: &mut PageTable, owner: u64, slot: u32) {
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

fn place(
    tables: &mut PageTable,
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
fn sealed_entries_become_read_only_and_skip_reset() {
    let mut tables = host_tables();
    attach(&mut tables, 1, 3);
    place(&mut tables, (1, 3), vec![(KV, 0, kv_block(ARENA, 0))]).unwrap();
    assert!(tables.writable(3, KV, 0));

    let seal = Request::Seal {
        owner: OwnerId(1),
        class: KV,
        at: 0,
        after: vec![],
    };
    tables.apply_request(&seal).unwrap();
    assert!(!tables.writable(3, KV, 0));

    let updates = written(&mut tables);
    let entry = updates.iter().find(|entry| entry.position == 0).unwrap();
    assert!(!entry.writable && !entry.reset);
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
    assert!(tables.has_moves(u64::MAX));

    let moves = tables.start_moves(u64::MAX, u64::MAX);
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
    let moves = tables.start_moves(u64::MAX, u64::MAX);
    tables.moved(&moves[0], true);
    assert_eq!(tables.pages(3, KV, 0), [to, shared[1]]);

    tables.map(4, RequestId(6), Some(&pin(2)), &pinned).unwrap();
    assert_eq!(tables.pages(4, KV, 0), [to, shared[1]]);
    let store = Request::Store {
        group: GROUP,
        keys: keys(1),
        tier: ::storage::runtime::Medium::Host,
        reservation: None,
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
    let copy = tables.start_copy(u64::MAX).unwrap();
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
        reservation: None,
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
    let moves = tables.start_moves(u64::MAX, u64::MAX);
    tables.moved(&moves[0], true);

    let copy = tables.start_copy(u64::MAX).unwrap();
    assert_eq!(copy.pages[0].0, block[0]);
    assert_eq!(copy.pages[1].0, to);
}

/// Carries out the move of `page` to `to`, as a batch does once the buffer pool asks for it.
fn carry(tables: &mut PageTable, page: Page, to: Page) {
    let asked = Completion::Move {
        id: 0,
        page,
        to: Location::Page(to),
        after: vec![],
    };
    tables.map(u32::MAX, RequestId(0), None, &asked).unwrap();

    for page_move in tables.start_moves(u64::MAX, u64::MAX) {
        tables.moved(&page_move, true);
    }
}

/// States `pages` free, as the buffer pool does once nothing names them.
fn free(tables: &mut PageTable, pages: &[Page]) {
    let freed = Completion::Freed {
        pages: pages.to_vec(),
    };
    tables.map(u32::MAX, RequestId(0), None, &freed).unwrap();
}

/// The page the rank reads for a completion that names `page`: the source of the copy a store
/// of `page` to host memory starts.
fn read_for(tables: &mut PageTable, page: Page) -> Page {
    let store = Request::Store {
        group: GROUP,
        keys: keys(1),
        tier: ::storage::runtime::Medium::Host,
        reservation: None,
    };
    let stored = Completion::Copy {
        group: GROUP,
        keys: keys(1),
        from: vec![page],
        to: vec![arena_page(HOST, 0, 4096)],
        encodings: None,
        parts: Vec::new(),
    };
    tables
        .map(u32::MAX, RequestId(7), Some(&store), &stored)
        .unwrap();

    tables.start_copy(u64::MAX).unwrap().pages[0].0
}

/// The page of the device arena numbered `index`.
fn numbered(index: u64) -> Page {
    arena_page(ARENA, index * 4096, 4096)
}

#[test]
fn a_page_moved_twice_is_read_at_its_last_place_until_each_old_place_is_freed() {
    let mut tables = host_tables();
    let (first, second, last) = (numbered(1), numbered(2), numbered(3));
    carry(&mut tables, first, second);
    carry(&mut tables, second, last);

    for page in [first, second, last] {
        assert_eq!(read_for(&mut tables, page), last);
    }

    free(&mut tables, &[first]);
    assert_eq!(read_for(&mut tables, first), first);
    assert_eq!(read_for(&mut tables, second), last);

    free(&mut tables, &[second]);
    assert_eq!(read_for(&mut tables, second), second);
}

#[test]
fn a_freed_place_given_out_again_is_a_place_of_its_own() {
    let mut tables = host_tables();
    let (reused, kept, other, next) = (numbered(1), numbered(2), numbered(3), numbered(4));
    carry(&mut tables, reused, kept);
    free(&mut tables, &[reused]);

    // The freed place takes another page: it names that page, not the page that left it.
    carry(&mut tables, other, reused);
    assert_eq!(read_for(&mut tables, reused), reused);
    assert_eq!(read_for(&mut tables, other), reused);
    assert_eq!(read_for(&mut tables, kept), kept);

    // Only the page that lies at the place now follows a move away from it.
    carry(&mut tables, reused, next);
    assert_eq!(read_for(&mut tables, reused), next);
    assert_eq!(read_for(&mut tables, other), next);
    assert_eq!(read_for(&mut tables, kept), kept);
}

#[test]
fn a_place_freed_after_a_move_into_it_is_translated_to_no_more() {
    let mut tables = host_tables();
    let (old, new, older) = (numbered(1), numbered(2), numbered(3));
    carry(&mut tables, older, old);
    carry(&mut tables, old, new);
    assert_eq!(read_for(&mut tables, older), new);

    // The page's current place is freed: no old place leads to it any more.
    free(&mut tables, &[new]);
    assert_eq!(read_for(&mut tables, old), old);
    assert_eq!(read_for(&mut tables, older), older);
    assert_eq!(read_for(&mut tables, new), new);
}

#[test]
fn a_place_freed_before_a_move_translates_like_any_other() {
    let mut tables = host_tables();
    let (from, to, next) = (numbered(1), numbered(2), numbered(3));
    free(&mut tables, &[from, to]);

    carry(&mut tables, from, to);
    assert_eq!(read_for(&mut tables, from), to);

    carry(&mut tables, to, next);
    assert_eq!(read_for(&mut tables, from), next);
    assert_eq!(read_for(&mut tables, to), next);
}

/// The translations as the buffer-pool protocol defines them, stated without any index: a move
/// redirects every old place that leads to the moved page and translates the page's own place,
/// and a freed place ends every translation that starts at it or leads to it.
#[derive(Default)]
struct StatedTranslations(Vec<(Page, Page)>);

impl StatedTranslations {
    fn moved(&mut self, page: Page, to: Page) {
        self.0.retain(|(old, _)| *old != page);
        for (_, current) in &mut self.0 {
            if *current == page {
                *current = to;
            }
        }
        self.0.push((page, to));
    }

    fn freed(&mut self, pages: &[Page]) {
        self.0
            .retain(|(old, current)| !pages.contains(old) && !pages.contains(current));
    }

    fn read_for(&self, page: Page) -> Page {
        self.0
            .iter()
            .find(|(old, _)| *old == page)
            .map_or(page, |(_, current)| *current)
    }
}

#[test]
fn many_moves_and_frees_leave_every_place_read_as_the_protocol_states() {
    const PLACES: u64 = 96;
    const STEPS: usize = 20_000;

    // A fixed xorshift sequence: the same moves and frees on every run.
    let mut state = 0x9E37_79B9_7F4A_7C15u64;
    let mut draw = |bound: u64| {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state % bound
    };

    let mut tables = host_tables();
    let mut stated = StatedTranslations::default();
    for step in 0..STEPS {
        // Few places and as many frees as moves: places are moved repeatedly, reused after a
        // free, freed after a move and moved after a free in every order.
        if draw(2) == 0 {
            let (page, to) = (numbered(draw(PLACES)), numbered(draw(PLACES)));
            carry(&mut tables, page, to);
            stated.moved(page, to);
        } else {
            let pages: Vec<Page> = (0..=draw(2)).map(|_| numbered(draw(PLACES))).collect();
            free(&mut tables, &pages);
            stated.freed(&pages);
        }

        if step % 97 == 0 || step + 1 == STEPS {
            for index in 0..PLACES {
                let page = numbered(index);
                assert_eq!(
                    read_for(&mut tables, page),
                    stated.read_for(page),
                    "place {index} after step {step}"
                );
            }
        }
    }
}

/// The translations one move of a page two old places lead to, one `Freed` of an old place and
/// one `Freed` of a current place visit, beside `kept` translations of other pages.
fn visits_beside(kept: u64) -> usize {
    let mut tables = host_tables();
    for index in 0..kept {
        carry(&mut tables, numbered(2 * index), numbered(2 * index + 1));
    }
    let base = 2 * kept;
    carry(&mut tables, numbered(base), numbered(base + 1));
    carry(&mut tables, numbered(base + 1), numbered(base + 2));

    let before = tables.carried.visited;
    carry(&mut tables, numbered(base + 2), numbered(base + 3));
    free(&mut tables, &[numbered(base)]);
    free(&mut tables, &[numbered(base + 3)]);
    tables.carried.visited - before
}

#[test]
fn a_move_and_a_freed_place_visit_only_the_translations_of_their_page() {
    assert_eq!(visits_beside(4), visits_beside(4096));
}

#[test]
fn a_batch_starts_the_copies_and_moves_queued_up_to_the_table_job_it_reads_behind() {
    let mut tables = host_tables();
    let store = Request::Store {
        group: GROUP,
        keys: keys(1),
        tier: ::storage::runtime::Medium::Host,
        reservation: None,
    };
    let stored = |offset: u64| Completion::Copy {
        group: GROUP,
        keys: keys(1),
        from: vec![numbered(offset)],
        to: vec![arena_page(HOST, offset * 4096, 4096)],
        encodings: None,
        parts: Vec::new(),
    };
    let asked = |id: u64| Completion::Move {
        id,
        page: numbered(10 + id),
        to: Location::Page(numbered(20 + id)),
        after: vec![],
    };

    // Table jobs 1 and 2 queue a copy and a move, and so do table jobs 3 and 4.
    for (position, copy, id) in [(1, 1, 1), (3, 2, 2)] {
        tables.advance(position);
        tables
            .map(u32::MAX, RequestId(copy), Some(&store), &stored(copy))
            .unwrap();
        tables.advance(position + 1);
        tables
            .map(u32::MAX, RequestId(0), None, &asked(id))
            .unwrap();
    }

    // A batch that reads the tables behind job 2 starts and carries what jobs 1 and 2 queued,
    // although the rank applied jobs 3 and 4 already.
    assert_eq!(tables.queued_copies(2).count(), 1);
    assert_eq!(tables.start_copy(2).unwrap().request, RequestId(1));
    assert!(tables.start_copy(2).is_none());
    let carried: Vec<u64> = tables
        .start_moves(u64::MAX, 2)
        .iter()
        .map(|page_move| page_move.id)
        .collect();
    assert_eq!(carried, [1]);
    assert!(!tables.has_moves(2));

    // The next batch reads behind job 4.
    assert!(tables.has_moves(4));
    assert_eq!(tables.start_copy(4).unwrap().request, RequestId(2));
    assert_eq!(tables.start_moves(u64::MAX, 4).len(), 1);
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
    assert_eq!(ids(tables.start_moves(8192, u64::MAX)), [1, 2]);
    assert_eq!(ids(tables.start_moves(1024, u64::MAX)), [3]);
    let last = tables.start_moves(u64::MAX, u64::MAX);
    assert_eq!(ids(last.clone()), [4]);
    assert!(!last[0].possible);
    assert!(!tables.has_moves(u64::MAX));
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

    let (queued, bytes) = tables.queued_copies(u64::MAX).next().unwrap();
    assert_eq!((queued.pages.len(), bytes), (2, 8192));
    tables.start_copy(u64::MAX).unwrap();
    tables.apply_request(&finish(7, true)).unwrap();
    tables
        .map(3, RequestId(8), Some(&finish(7, true)), &Completion::Cloned)
        .unwrap();
    assert!(tables.writable(3, KV, 2));

    tables.map(3, RequestId(9), Some(&clone), &copy).unwrap();
    tables.apply_request(&finish(9, false)).unwrap();
    assert!(tables.queued_copies(u64::MAX).next().is_none());
}

#[test]
fn a_host_unit_is_split_into_the_pages_of_its_block() {
    let mut tables = host_tables();
    attach(&mut tables, 1, 3);
    let store = Request::Store {
        group: GROUP,
        keys: keys(1),
        tier: ::storage::runtime::Medium::Host,
        reservation: None,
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
    let (queued, bytes) = tables.queued_copies(u64::MAX).next().unwrap();
    assert_eq!(
        queued.pages,
        vec![
            (arena_page(ARENA, 0, 4096), arena_page(HOST, 8192, 4096)),
            (arena_page(ARENA, 4096, 4096), arena_page(HOST, 12288, 4096)),
        ]
    );
    assert_eq!(bytes, 8192);
    tables.start_copy(u64::MAX).unwrap();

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
    let (queued, _) = tables.queued_copies(u64::MAX).next().unwrap();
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

/// Failed `Finish { ok: true }` responses (e.g. `Completion::Denied`) drop pending `destinations`
/// so they never leak until `Detach`, and `attached_slots` tracks slot reuse cleanly.
#[test]
fn failed_finish_drops_pending_destination_and_detach_releases_slot_index() {
    let mut tables = host_tables();
    attach(&mut tables, 1, 2);

    // Owner 2 cannot claim slot 2 while owner 1 holds it.
    let bad_attach = Request::Attach {
        owner: OwnerId(2),
        group: GROUP,
    };
    assert!(
        tables
            .map(
                2,
                RequestId(10),
                Some(&bad_attach),
                &Completion::Attached { slot: 2 }
            )
            .is_err()
    );

    // Queue a `Load` destination for owner 1, start the copy, mark `Finish { ok: true }`, then
    // respond with `Completion::Failed`: `destinations` must be cleaned up immediately.
    let load = Request::Load {
        owner: OwnerId(1),
        class: KV,
        at: 0,
        keys: keys(1),
    };
    let copy = Completion::Copy {
        group: GROUP,
        keys: keys(1),
        from: kv_block(HOST, 0),
        to: kv_block(ARENA, 0),
        encodings: None,
        parts: vec![],
    };
    tables.map(2, RequestId(20), Some(&load), &copy).unwrap();
    assert!(tables.destinations.contains_key(&RequestId(20)));
    tables.start_copy(u64::MAX).unwrap();

    let fin = finish(20, true);
    tables.apply_request(&fin).unwrap();
    tables
        .map(2, RequestId(21), Some(&fin), &Completion::Failed)
        .unwrap();
    assert!(
        !tables.destinations.contains_key(&RequestId(20)),
        "non-fill Finish completion must remove pending destination"
    );

    // Detaching owner 1 frees slot 2 in `attached_slots` so owner 2 can attach to slot 2.
    tables
        .apply_request(&Request::Detach {
            owner: OwnerId(1),
            after: vec![],
        })
        .unwrap();
    attach(&mut tables, 2, 2);
    assert_eq!(tables.slot(OwnerId(2)), Some(2));
}

#[test]
fn detaching_the_refused_slot_preserves_the_other_requests_writable_page() {
    use proto::config::WriteProtection;

    use crate::storage::pool::{KvCacheConfig, KvStorage, StepCounts, layout::MAX_ALIGN};

    let layout = std::sync::Arc::new(layout());
    let config = KvCacheConfig {
        layout: std::sync::Arc::clone(&layout),
        units: 2,
        unit_bytes: MAX_ALIGN,
        slots: 2,
        width: 1,
        segments: None,
        step: StepCounts { pages: 2 },
        queue_depth: 1,
        write_protection: WriteProtection::Always,
    };
    let mut cache = KvStorage::meta_with_step_chunks(config, Some(0)).unwrap();
    let mut host = PageTable::new(GROUP, &[(ARENA, MAX_ALIGN)], &[1, 1]);
    attach(&mut host, 1, 1);
    attach(&mut host, 2, 2);

    // Both placements reach the same batch. Only the recurrent state needs a mapped step page.
    let (kv, appended) = layout.appended().next().unwrap();
    let (state, overwritten) = layout.overwritten().next().unwrap();
    let block = page(0, appended.block_bytes());
    let recurrent = page(MAX_ALIGN, overwritten.bytes);
    place(&mut host, (1, 1), vec![(kv, 0, vec![block])]).unwrap();
    place(&mut host, (2, 2), vec![(state, 0, vec![recurrent])]).unwrap();

    assert!(matches!(
        cache.sync_tables(&host, None),
        Err(Error::Invalid(_))
    ));
    assert_eq!(cache.tables().host_pages(kv)[0], NO_PAGE);

    // The worker acknowledges a table write only after all ranks accept it. A later batch
    // must publish both the page number and its write permission without a second placement.
    host.apply_request(&Request::Detach {
        owner: OwnerId(2),
        after: vec![],
    })
    .unwrap();
    cache.sync_tables(&host, None).unwrap();
    host.mark_written();
    assert!(host.writable(1, kv, 0));
    assert_ne!(cache.tables().host_pages(kv)[0], NO_PAGE);
    assert_eq!(cache.tables().appended[usize::from(kv)].writable[0], 1);
}

#[test]
fn a_change_states_each_layer_s_page_index_and_the_block_s_writable_bit() {
    let layout = layout();
    let mut tables = DeviceTables::meta(&layout, 2, 3).unwrap();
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
    assert_eq!(tables.appended[0].writable[3 + 1], 1);
    assert_eq!(tables.host_state()[4], 3);

    tables.apply_entries(&[entry(0, 1, None)], None).unwrap();
    assert_eq!(tables.host_pages(0)[3 + 1], NO_PAGE);
    assert_eq!(tables.appended[0].writable[3 + 1], 0);
}

#[test]
fn a_change_the_tables_cannot_address_changes_nothing() {
    let mut tables = DeviceTables::meta(&layout(), 2, 3).unwrap();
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
    let overflow = entry(0, page(u64::MAX - 1024, 8192));
    for refused in [misaligned, short, past, overflow] {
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
fn protected_table_bytes_rounds_single_slot_to_granularity() {
    let g = 2 << 20;
    let layout = layout();
    assert_eq!(DeviceTables::protected_bytes(&layout, 4, 4, g), g);
    let large_slots = 4096;
    let large_width = 512;
    let logical = DeviceTables::logical_bytes(&layout, large_slots, large_width);
    assert!(logical > g);
    assert_eq!(
        DeviceTables::protected_bytes(&layout, large_slots, large_width, g),
        logical.next_multiple_of(g)
    );
}

fn addresses(layout: &CacheLayout, at: u64) -> Vec<Vec<u64>> {
    let mut tables = DeviceTables::meta(layout, 1, 1).unwrap();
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

/// Overwritten checkpoint columns (`position >= 1`) in the device state table are write targets
/// for recurrent kernels: read-only checkpoints (`writable: false`, such as pinned prefix
/// checkpoints or published checkpoints in `ImmutableArena`) must remain `NO_PAGE` so no kernel
/// ever writes to a read-only page, while live state (`position: 0`) and writable private
/// checkpoints remain populated.
#[test]
fn non_writable_overwritten_checkpoints_are_cleared_while_writable_and_live_pages_remain() {
    let layout = layout();
    // 1 slot -> 2 rows, width 2 -> 3 columns (live 0, checkpoints 1 and 2), 1 state field.
    let mut tables = DeviceTables::meta(&layout, 1, 2).unwrap();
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

#[test]
#[ignore = "[hw:gpu1] requires a CUDA device"]
fn the_device_tables_hold_the_host_tables_after_a_crossing_through_a_full_ring() {
    platform::background::run(platform::Admission::Immediate, |background| {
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
        let mut tables = DeviceTables::open_protected(
            background,
            &layout,
            (slots, width),
            (device, &stream),
            512,
        )
        .unwrap();

        let (Class::Appended(kv), Class::Overwritten(state)) =
            (&layout.classes[0], &layout.classes[1])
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

        let words = DeviceTables::logical_bytes(&layout, slots, width) as usize / 4;
        let mut device_words = vec![0_u32; words];
        let ro = tables.ro_lease().unwrap();
        platform::copy_to_host(
            background,
            bytemuck::cast_slice_mut(&mut device_words),
            &ro.slice(0, (words * 4) as u64).unwrap(),
            &stream,
        )
        .unwrap();

        let pages = &tables.appended[0].pages;
        let writable = &tables.appended[0].writable;
        let state_at = tables.state_offset() / 4;
        assert_eq!(&device_words[..pages.len()], &pages[..]);
        assert_eq!(
            &device_words[pages.len()..pages.len() + writable.len()],
            &writable[..]
        );
        assert_eq!(
            &device_words[state_at..state_at + tables.state.len()],
            &tables.state[..]
        );
        let fields = tables.aligns.len();
        let row = (slots as usize - 1) * tables.columns * fields;
        assert!(
            tables.state[row + fields..row + 2 * fields]
                .iter()
                .all(|&entry| entry != NO_PAGE)
        );

        let pages_len = tables.appended[0].pages.len();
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
        let ro = tables.ro_lease().unwrap();
        platform::copy_to_host(
            background,
            bytemuck::cast_slice_mut(&mut after_dup),
            &ro.slice(0, (words * 4) as u64).unwrap(),
            &stream,
        )
        .unwrap();
        assert_eq!(&after_dup[..pages_len], &tables.appended[0].pages[..]);
        assert_eq!(
            &after_dup[state_at..state_at + tables.state.len()],
            &tables.state[..]
        );
    });
}

#[test]
#[ignore = "[hw:gpu1] requires a CUDA device"]
fn protected_table_hardware_fault_isolation() {
    platform::background::run(platform::Admission::Immediate, |background| {
        use crate::storage::pool::fault_probe;

        const MODE_ENV: &str = "HLSE_PROTECTED_TABLE_FAULT_MODE";
        const TEST_NAME: &str =
            "storage::pool::tables::tests::protected_table_hardware_fault_isolation";
        if let Ok(mode) = std::env::var(MODE_ENV) {
            let layout = layout();
            let device = DeviceId(0);
            let stream = Stream::with_least_priority(device).unwrap();
            let tables = DeviceTables::open_protected(
                background,
                &layout,
                (2, 3),
                (device, &stream),
                64 << 10,
            )
            .unwrap();
            let ro = tables.ro_lease().unwrap();
            let err = match mode.as_str() {
                "write_table_ro" => {
                    fault_probe::write_u32(background, device, &stream, ro.address(), 0xDEAD_BEEF)
                        .expect_err("write to table_ro must fault")
                }
                "write_guard_before" => fault_probe::write_u32(
                    background,
                    device,
                    &stream,
                    tables.guard_before_address(),
                    0x1234,
                )
                .expect_err("write to leading GuardPage must fault"),
                "read_guard_after" => {
                    let scratch =
                        platform::DeviceAllocation::linear(background, device, 64).unwrap();
                    fault_probe::read_u32(
                        background,
                        device,
                        &stream,
                        tables.guard_after_address(),
                        scratch.address(),
                    )
                    .expect_err("read from trailing GuardPage must fault")
                }
                other => panic!("unexpected mode {other}"),
            };
            fault_probe::assert_illegal_address(err, &mode);
            return;
        }

        for mode in ["write_table_ro", "write_guard_before", "read_guard_after"] {
            fault_probe::run_child(TEST_NAME, MODE_ENV, mode);
        }
    });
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
        follow: false,
        transport: ::storage::runtime::TransportCode(0),
        trace: 0,
    };

    // Slot 1 imports both `shared_rw` and its private tail `private_rw` in `ARENA_RW`; while
    // slot 1 is the sole holder in `PageTable`, both remain writable until shared or committed.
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
    assert!(tables.writable(1, KV, 0));
    assert!(tables.writable(1, KV, 1));
    // Flush slot 1's initial writes so the second import must re-dirty slot 1 pos 0.
    let _ = written(&mut tables);

    // Slot 2 mounts the same deduplicated `imported_sources` block `shared_rw` in `ARENA_RW`:
    // both holders immediately become read-only (`writable = false`, `reset = false`) even before
    // any `kv_rw -> kv_ro` publication move, while slot 1's private tail stays writable.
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
    assert!(!tables.writable(1, KV, 0));
    assert!(tables.writable(1, KV, 1));
    assert!(!tables.writable(2, KV, 0));
    let shared_updates = written(&mut tables);
    for slot in [1, 2] {
        let entry = shared_updates
            .iter()
            .find(|u| u.slot == slot && u.class == KV && u.position == 0)
            .expect("shared imported slot entry must be dirty when second holder mounts it");
        assert_eq!(entry.pages, vec![shared_rw]);
        assert!(!entry.writable && !entry.reset);
    }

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
    let moves = tables.start_moves(u64::MAX, u64::MAX);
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
    let moves = tables.start_moves(u64::MAX, u64::MAX);
    tables.moved(&moves[0], true);

    let import = |owner: u64, count: u32| Request::Import {
        owner: OwnerId(owner),
        tables: vec![(KV, 0, count)],
        lender: ::storage::runtime::Lender {
            endpoint: None,
            session: 99,
            owner: OwnerId(owner),
        },
        follow: false,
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

#[test]
fn attach_and_detach_host_regions_admit_and_remove_dynamic_host_copies() {
    const TEMP_HOST: u8 = 5;
    let mut tables = PageTable::new(GROUP, &[(ARENA, 8192)], &[2, 1]);
    attach(&mut tables, 1, 3);

    let store = Request::Store {
        group: GROUP,
        keys: keys(1),
        tier: ::storage::runtime::Medium::Host,
        reservation: None,
    };
    let stored = Completion::Copy {
        group: GROUP,
        keys: keys(1),
        from: kv_block(ARENA, 0),
        to: vec![arena_page(TEMP_HOST, 8192, 8192)],
        encodings: None,
        parts: vec![1],
    };
    let load = Request::Load {
        owner: OwnerId(1),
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

    // Before `attach_host_regions`, TEMP_HOST is not mapped by this rank: `Store` queues 0 local
    // page copies and `Load` from unmapped TEMP_HOST into mapped ARENA is rejected.
    tables
        .map(u32::MAX, RequestId(1), Some(&store), &stored)
        .unwrap();
    let (empty_before, _) = tables
        .queued_copies(u64::MAX)
        .next()
        .expect("queued empty copy");
    assert!(empty_before.pages.is_empty());
    tables.start_copy(u64::MAX).unwrap();
    assert!(tables.map(3, RequestId(2), Some(&load), &loaded).is_err());

    // After dynamically attaching TEMP_HOST with part bit 0, `map` admits both device->host
    // `Store` and host->device `Load` copies over TEMP_HOST.
    tables.attach_host_regions(&[(TEMP_HOST, 8192)], &[(TEMP_HOST, Some(0))]);
    tables
        .map(u32::MAX, RequestId(3), Some(&store), &stored)
        .unwrap();
    let (queued, bytes) = tables
        .queued_copies(u64::MAX)
        .next()
        .expect("queued host store");
    assert_eq!(bytes, 8192);
    assert_eq!(
        queued.pages,
        vec![
            (
                arena_page(ARENA, 0, 4096),
                arena_page(TEMP_HOST, 8192, 4096)
            ),
            (
                arena_page(ARENA, 4096, 4096),
                arena_page(TEMP_HOST, 12288, 4096)
            ),
        ]
    );
    tables.start_copy(u64::MAX).unwrap();

    tables.map(3, RequestId(4), Some(&load), &loaded).unwrap();
    let (queued_load, _) = tables
        .queued_copies(u64::MAX)
        .next()
        .expect("queued host load");
    assert_eq!(queued_load.pages.len(), 2);
    tables.start_copy(u64::MAX).unwrap();

    // After detaching TEMP_HOST, `Store` queues 0 local page copies and `Load` is rejected again.
    tables.detach_host_regions(&[TEMP_HOST]);
    tables
        .map(u32::MAX, RequestId(5), Some(&store), &stored)
        .unwrap();
    let (empty_after, _) = tables
        .queued_copies(u64::MAX)
        .next()
        .expect("queued empty copy");
    assert!(empty_after.pages.is_empty());
    tables.start_copy(u64::MAX).unwrap();
    assert!(tables.map(3, RequestId(6), Some(&load), &loaded).is_err());
}

#[test]
fn repoint_redirects_writable_entry_to_read_only_page_without_copy_or_budget() {
    let mut tables = host_tables();
    attach(&mut tables, 1, 3);
    let private_pages = kv_block(ARENA, 1 << 20);
    let grow = Request::Grow {
        group: GROUP,
        stamp: 1,
        items: vec![(OwnerId(1), vec![(KV, 1)])],
    };
    let placed = Completion::Place {
        owner: OwnerId(1),
        blocks: vec![(KV, 0, private_pages.clone())],
        through: 0,
    };
    tables
        .map(3, RequestId(1), Some(&grow), &placed)
        .expect("grow places writable private pages");
    let initial = written(&mut tables);
    assert_eq!(initial.len(), 1);
    assert!(initial[0].writable && initial[0].reset);

    let shared_0 = arena_page(ARENA, 3 << 20, 4096);
    let shared_1 = arena_page(ARENA, (3 << 20) + 4096, 4096);
    for (id, (from, to)) in [
        (41u64, (private_pages[0], shared_0)),
        (42u64, (private_pages[1], shared_1)),
    ] {
        let repoint = Completion::Repoint {
            id,
            page: from,
            to,
            after: vec![],
        };
        tables
            .map(u32::MAX, RequestId(0), None, &repoint)
            .expect("repoint queues");
    }

    // Both repoints start together even under a 1-byte copy budget because `copies == false`.
    let moves = tables.start_moves(1, u64::MAX);
    assert_eq!(moves.len(), 2);
    for mv in &moves {
        assert!(!mv.copies && mv.possible && mv.read_only);
        tables.moved(mv, true);
        assert_eq!(
            PageTable::moved_request(mv, true, vec![(GROUP, 7)]),
            Request::Moved {
                id: mv.id,
                ok: true,
                after: vec![(GROUP, 7)],
            }
        );
    }

    assert_eq!(tables.pages(3, KV, 0), [shared_0, shared_1]);
    let updates = written(&mut tables);
    assert_eq!(updates.len(), 1);
    assert!(
        !updates[0].writable && !updates[0].reset,
        "repointed entry must become read-only without reset"
    );

    // Old private pages may now be freed; new shared destination pages remain named.
    tables
        .map(
            u32::MAX,
            RequestId(0),
            None,
            &Completion::Freed {
                pages: private_pages,
            },
        )
        .expect("old private pages are no longer named");
    assert!(
        tables
            .map(
                u32::MAX,
                RequestId(0),
                None,
                &Completion::Freed {
                    pages: vec![shared_0],
                },
            )
            .is_err()
    );
}

#[test]
fn repoint_targeting_unmapped_arena_marks_impossible_and_keeps_source_named() {
    let mut tables = PageTable::new(GROUP, &[(ARENA, 4096)], &[1]);
    attach(&mut tables, 1, 2);
    let source = arena_page(ARENA, 0, 4096);
    place(&mut tables, (1, 2), vec![(KV, 0, vec![source])]).expect("place");
    assert!(written(&mut tables)[0].writable);

    // Target page lies in an unmapped foreign arena (e.g. a failed GPU's arena).
    let foreign_target = arena_page(99, 0, 4096);
    tables
        .map(
            u32::MAX,
            RequestId(0),
            None,
            &Completion::Repoint {
                id: 55,
                page: source,
                to: foreign_target,
                after: vec![],
            },
        )
        .expect("repoint queues");

    let moves = tables.start_moves(1, u64::MAX);
    assert_eq!(moves.len(), 1);
    assert!(!moves[0].copies);
    assert!(!moves[0].possible);
    assert!(moves[0].read_only);

    // `moved(mv, false)` leaves `(2, KV, 0)` naming `source`, matching the `Arenas` invariant
    // that `Request::Moved { ok: false }` never retires or frees `source`.
    tables.moved(&moves[0], false);
    assert_eq!(tables.pages(2, KV, 0), [source]);
    assert!(
        tables
            .map(
                u32::MAX,
                RequestId(0),
                None,
                &Completion::Freed {
                    pages: vec![source],
                },
            )
            .is_err(),
        "source page remains named after failed repoint"
    );
}

#[test]
fn moved_repoint_resolves_destination_through_carried_translations() {
    const ARENA_RO: u8 = 2;
    let mut tables = PageTable::new(GROUP, &[(ARENA, 4096), (ARENA_RO, 4096)], &[1])
        .with_immutable_regions(&[ARENA_RO]);
    attach(&mut tables, 1, 1);
    attach(&mut tables, 2, 2);

    let rw_owner1 = arena_page(ARENA, 0, 4096);
    let rw_owner2 = arena_page(ARENA, 4096, 4096);
    let ro_dest = arena_page(ARENA_RO, 0, 4096);
    place(&mut tables, (1, 1), vec![(KV, 0, vec![rw_owner1])]).expect("place owner 1");
    place(&mut tables, (2, 2), vec![(KV, 0, vec![rw_owner2])]).expect("place owner 2");
    let _ = written(&mut tables);

    // Owner 1's page moves `rw_owner1 -> ro_dest` first (recording `carried[rw_owner1] = ro_dest`),
    // then a repoint `rw_owner2 -> rw_owner1` executes: `PageTable::moved` must follow `carried`
    // so Owner 2 lands on `ro_dest` (read-only), leaving `rw_owner1` unreferenced and safe to free.
    tables
        .map(
            u32::MAX,
            RequestId(0),
            None,
            &Completion::Move {
                id: 10,
                page: rw_owner1,
                to: Location::Page(ro_dest),
                after: vec![],
            },
        )
        .expect("queue publish move");
    tables
        .map(
            u32::MAX,
            RequestId(0),
            None,
            &Completion::Repoint {
                id: 11,
                page: rw_owner2,
                to: rw_owner1,
                after: vec![],
            },
        )
        .expect("queue repoint");

    let moves = tables.start_moves(u64::MAX, u64::MAX);
    assert_eq!(moves.len(), 2);
    tables.moved(&moves[0], true);
    tables.moved(&moves[1], true);

    assert_eq!(tables.pages(1, KV, 0), [ro_dest]);
    assert_eq!(tables.pages(2, KV, 0), [ro_dest]);
    assert!(!tables.writable(1, KV, 0));
    assert!(!tables.writable(2, KV, 0));

    tables
        .map(
            u32::MAX,
            RequestId(0),
            None,
            &Completion::Freed {
                pages: vec![rw_owner1, rw_owner2],
            },
        )
        .expect("both old rw pages are no longer named after carried resolution");
}

#[test]
fn put_shared_page_across_many_holders_keeps_every_holder_read_only() {
    let mut tables = host_tables();
    let shared = kv_block(ARENA, 0);

    // Owner 1 gets sole private ownership of `shared` (`writable == true`).
    attach(&mut tables, 1, 1);
    place(&mut tables, (1, 1), vec![(KV, 0, shared.clone())]).unwrap();
    assert!(tables.writable(1, KV, 0));

    // Sharing `shared` across 4 more owners (covering `1 -> 2` and `2 -> 3 -> 4 -> 5` in
    // `PageTable::put`) must clear owner 1's writable bit on `1 -> 2` and keep every holder
    // read-only (`writable == false`) thereafter.
    for owner in 2..=5 {
        let slot = owner as u32;
        attach(&mut tables, owner, slot);
        place(&mut tables, (owner, slot), vec![(KV, 0, shared.clone())]).unwrap();
        for existing in 1..=owner {
            let existing_slot = existing as u32;
            assert!(
                !tables.writable(existing_slot, KV, 0),
                "holder {existing} must be read-only once {owner} holders share the block"
            );
            assert_eq!(tables.pages(existing_slot, KV, 0), shared);
        }
    }
}

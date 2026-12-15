//! The pages of the pool's context classes: one arena ledger ([`arena::Arenas`]) per queue pair that
//! owns arenas, the questions they put to that queue pair's allocator, and the blocks they place.
//!
//! A class the session declares with a [`Context`] holds its blocks as pages of the device arena
//! of its owner's group (an arena region of the layout), placed by the arena's allocator: the
//! pool derives each step's demands from the classes' page shapes ([`BufferPool::grow`]), asks
//! the queue pair's ledger, and records the pages each `Place` names in the blocks of the page
//! set it placed. The ledger checks every offset and move against I1, keeps bytes a page left
//! until their readers' stamps, and moves a page only after its writers and frees the source
//! only after its readers ([`super::arena`]).
//!
//! # Composition
//!
//! | Pool | Ledger of a queue pair |
//! | --- | --- |
//! | `Grow` | [`arena::Input::Step`] to the ledger that holds the group's arenas, whichever session's queue pair asks: one page set per item, the pages of the blocks the item's owner does not hold yet, placed whole or not at all |
//! | `Lease` | [`arena::Input::Lease`] to the ledger that holds the arena, once the session maps every arena of it ([`BufferPool::lease`]) |
//! | `Pin` of a paged block's key, or the `Clone` that copies it | [`arena::Input::Pin`] of its page set to the ledger that holds it, whose queue pair then names it, which fixes it unless the queue pair holds the lease; neither takes a block a page of which another queue pair's workers move ([`arena::Arenas::isolated`]) |
//! | an answer made by consuming [`Allocate`] or [`Migrate`], a move's end by consuming [`Move`] | the ledger's own [`arena::Allocate::answer`], [`arena::Migrate::answer`], [`arena::Move::finished`] |
//! | the drop of a paged block's last reference ([`BufferPool::reclaim`]) | [`arena::Input::Release`] of its pages, its readers having ended |
//! | a placement of a page set the pool no longer waits for (its session closed while the allocator was asked) | [`arena::Input::Release`] of the set's pages: no table names them and no step of the closed session runs |
//! | `Advance` of any group | [`arena::Input::Advance`] to every ledger: a shared page's readers may be of another session |
//! | the end of an input that gives up pages (a request, a tick, a task's end, a borrow's end, a roll-back, a session's end) | [`arena::Input::Advance`] of the pool's first group's word again, or with no group open of each ledger's own first word ([`BufferPool::return_due`]): the pages given up under stamps already reached return to the allocator before the next input |
//! | `Instance` | [`arena::Input::Instance`] to the ledger the queue pair holds the lease of |
//! | the close of a session | [`arena::Input::Close`] to every ledger before the session's ledgers retire: its queue pairs name no page set any more ([`BufferPool::retire_ledgers`]) |
//! | `SetTarget` | [`arena::Input::Resize`], with the arena region's target units, from the lessee alone; a shrink runs bounded reverse tail-leaf eviction within the request and synchronizes capacity strictly via its `Completion::Resized` reply |
//!
//! # One ledger per arena, leased to one queue pair
//!
//! An arena region has one ledger, whichever sessions name it: an epoch's standby, a target of
//! its layout, its relaunch and the previous epoch at a rollback all name the serving epoch's
//! arena. The ledger is made at the admission of the first session that names the arena, under
//! its scheduler's queue pair, the name every page set placed there records
//! ([`PageTable::ledger`]). The ledger's lease is held by one queue pair at a time, the lessee: its
//! allocator answers every question, learns every free place and names every move, and the pool
//! sends those tokens to it. A session admitted while an open session's queue pair holds the lease
//! maps the arena; it is granted the lease at its admission once the lessee's session closed, and
//! takes it by `Lease` when it is promoted; the ledger outlives a lessee's session that closes
//! while such a session is open, even holding nothing. Its steps are placed by the lessee's
//! allocator meanwhile, and the step's queue pair names their page sets, which fixes them, as the
//! previous lessee names every set live when a lease passes and a queue pair names every set it
//! pins or copies (`arena::Input::Pin`): only the tables of the lessee's workers are repointed at
//! a move's end, so no move of a fixed set starts. A session's names go at its close
//! (`arena::Input::Close`). For the same reason no queue pair pins or copies a block a page of
//! which another queue pair's workers move.
//!
//! The ledger's `Place` records the pages in their blocks and completes the `Grow` item with
//! [`Completion::Place`]; `Repointed` repoints a block's record; `Shortage` gives up the set's
//! blocks and completes the item with [`Completion::Shortage`]. `Allocate`, `Migrate` and `Move`
//! leave as tokens ([`Output::Allocate`], [`Output::Migrate`], [`Output::Move`]); `Deallocate`
//! leaves as [`Output::Freed`], `Fixed` as [`Output::Fixed`] to the lessee's allocator, and
//! `Refused` as [`Output::Refused`].
//!
//! # Only the pool makes effects
//!
//! A token's fields are private and it has no public constructor and no `Clone`; a backend
//! answers a question only by consuming it, so an answer always names the queue pair whose
//! allocator was asked, and a reply that names no held token cannot become an input:
//!
//! ```compile_fail,E0451
//! use hlse_core::buffer_pool::{Reply, Input};
//! let forged = Input::Reply(Reply { owner: (1, 0), input: todo!(), vacated: Vec::new() });
//! ```

use vstd::prelude::*;

#[cfg(verus_keep_ghost)]
use crate::collections::spec_mix64;
use crate::collections::{DenseMap, FifoQueue, TableKey, mix64};
#[cfg(verus_keep_ghost)]
use crate::collections::{
    lemma_seq_sum_concat, lemma_seq_sum_push, lemma_seq_sum_remove, lemma_seq_sum_swap_remove,
    lemma_seq_sum_update, seq_sum,
};
use crate::storage::{
    Completion, Context, Demand, GroupId, Location, OwnerId, Page, RequestId, Stamps,
};

use crate::machine::Machine;

use super::arena;
use super::machine::Output;
use super::util::contains_u8;
use super::{
    BlockId, BufferPool, ClientId, Held, LEDGER_MUTABLE, LedgerId, QueueId, Taken, Validity,
    table_get, table_remove,
};
#[cfg(verus_keep_ghost)]
use super::{
    bid_seq_count, block_refs_ok_fields, block_roles_ok_fields, copy_is_priv_write,
    copy_list_priv_write_refs, copy_list_refs, copy_priv_write_refs, deferred_commits_wf,
    f_bid_count, f_copy_priv_write_refs, f_copy_refs, f_held_priv_refs, f_held_shared_refs,
    f_owner_priv_refs, f_owner_refs, f_owner_shared_refs, f_owner_slot_refs,
    f_owner_table_priv_refs, f_owner_table_refs, f_owner_table_shared_refs, f_placing_block_refs,
    f_placing_refs, f_vec_bid_refs, held_at, held_dec, held_eq, held_inc, held_map_add,
    held_map_sub, keeps_outputs, lemma_bid_seq_count_suffix_step,
    lemma_blocks_meta_preserves_imported_sources, lemma_blocks_meta_preserves_roles_inv,
    lemma_imported_sources_owner_same, lemma_placing_blocks_suffix_step,
    lemma_roles_ok_drop_ghost_priv, lemma_roles_ok_ghost_held_monotone, owners_priv_valid_wf,
    placing_refs, roles_ok_fields, slot_copies_wf, table_lookup_spec, table_sorted,
};
use crate::storage::Cause;

verus! {

/// Where a block of a context class lies: in the arenas of the ledger of queue pair `ledger`, in
/// the arena region `arena`, asked as page set `set`; its pages, in the order of its class's page
/// shapes, are there once the set is placed (empty before), each a place in the arena or, after
/// a move to a tier, the tier.
#[derive(Debug)]
#[cfg_attr(not(verus_keep_ghost), derive(Clone))]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), derive(serde::Serialize, serde::Deserialize))]
pub(crate) struct PageTable {
    pub(crate) ledger: QueueId,
    /// Tag of the ledger (`LEDGER_SHARED = 0`, `LEDGER_MUTABLE = 1`), combined with `ledger` to
    /// form the [`LedgerId`] key in [`BufferPool::ledgers`].
    pub(crate) tag: u8,
    pub(crate) arena: u8,
    pub(crate) set: usize,
    pub(crate) writer: ClientId,
    pub(crate) pages: Vec<Location>,
}

/// A page set a ledger was asked to place, and what its placement completes. It holds one
/// reference to each of its blocks until it is placed or short.
#[cfg_attr(not(verus_keep_ghost), derive(Clone, Debug))]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), derive(serde::Serialize, serde::Deserialize))]
pub(crate) struct Placing {
    /// The queue pair and the request whose completion waits for it.
    pub(crate) queue: QueueId,
    pub(crate) request: RequestId,
    pub(crate) owner: OwnerId,
    /// Its blocks in demand order: the block, its class, its position and its number of pages.
    pub(crate) blocks: Vec<(BlockId, u8, u32, u32)>,
    pub(crate) then: Continuation,
}

/// The continuation of a page set's placement: what its request does once the set is placed.
#[cfg_attr(not(verus_keep_ghost), derive(Clone, Debug))]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), derive(serde::Serialize, serde::Deserialize))]
pub(crate) enum Continuation {
    /// A `Grow` item: the owner's contexts reach position `through`, and its table holds the
    /// set's blocks.
    Grow { through: u32 },
    /// The copies of the request into the set's blocks: their `Copy` completion, whose places to
    /// write the placement states.
    Copy { completion: Completion },
    /// A task of the request that writes the set's blocks: it starts once they are placed.
    Task,
}

/// Deduplication key for queued unpublished publish retry entries: one pending retry per
/// `(block, page_index, destination arena)`.
pub(crate) type UnpublishedKey = (BlockId, usize, u32);

/// A publish relocation demand waiting for its destination arena to grow or free pages.
#[derive(Clone, Copy)]
#[cfg_attr(not(verus_keep_ghost), derive(Debug, PartialEq, Eq))]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), derive(serde::Serialize, serde::Deserialize))]
pub(crate) struct UnpublishedItem {
    pub(crate) ledger: LedgerId,
    pub(crate) block: BlockId,
    pub(crate) page_index: usize,
    pub(crate) demand: (BlockId, Demand),
    /// Set when a retry or fresh publish was deferred solely because the source page was already
    /// compacting in `kv_rw`; once compaction repoints that page, publish resumes immediately.
    pub(crate) retry_pending: bool,
}

/// What a ledger's output asks of the pool itself: the outputs the pool carries out are
/// forwarded to its backend as they leave the ledger.
pub(crate) enum Effect {
    /// The page set `set` is placed at `pages`, in demand order, by the ledger of `ledger`.
    Placed { ledger: LedgerId, set: usize, pages: Vec<Page> },
    /// A page of page set `set` moved from `from` to `to` in `ledger`, with reader stamps `after`.
    Repointed { ledger: LedgerId, set: usize, from: Page, to: Location, after: Vec<arena::Stamp> },
    /// An external cross-ledger publish move in `ledger` ended without repointing (failed or
    /// released in flight); releases `from` in its owning ledger if `released` and unpins it.
    ExternalEnded {
        ledger: LedgerId,
        set: usize,
        from: Page,
        released: bool,
        after: Vec<arena::Stamp>,
    },
    /// The page sets of `demands` found no room.
    Short { demands: Vec<(BlockId, Demand)> },
    /// Publish relocation demands that found no room in their destination arena and will be
    /// retried once the destination arena grows or frees pages.
    Unpublished { ledger: LedgerId, demands: Vec<(BlockId, Demand)> },
    /// Arena regions that had pages freed (with total freed bytes per arena) so waiting publish
    /// relocations targeting them retry in bounded `O(k)` work (`#1433` A2).
    Freed { freed: Vec<(u8, u64)> },
}

/// An allocator's answer or a move's end, made only by consuming the token it answers, for the
/// queue pair whose ledger asked. `vacated` are the places a page passes through within one
/// answer's moves ([`arena::Migrate::answer`]): never written, they return to the allocator at
/// once.
#[derive(Debug, PartialEq, Eq)]
pub struct Reply {
    /// The ledger the answer is an input of.
    ledger: LedgerId,
    /// The queue pair whose allocator answered, or whose workers ended the move.
    owner: QueueId,
    input: arena::Input,
    vacated: Vec<Page>,
}

/// A context class as a `Grow` derives its demands: its number, how it grows, its page shapes
/// `(bytes, alignment)`, and the arena region of the step's group.
pub(crate) struct Shape {
    /// The ledger that holds the arena region and leases it to the step's queue pair.
    pub(crate) ledger: LedgerId,
    pub(crate) class: u8,
    pub(crate) context: Context,
    pub(crate) pages: Vec<(u64, u64)>,
    pub(crate) region: u8,
}

/// Whether `location` is the place `page`.
fn at_place(location: Location, page: Page) -> bool {
    match location {
        Location::Page(p) => p.arena == page.arena && p.offset == page.offset && p.bytes == page.bytes,
        Location::Tier(_) => false,
    }
}

/// The position a `Grow` item reaches in context class `class`: its reach of the class, `None`
/// when it names none.
fn reach_of(reaches: &[(u8, u32)], class: u8) -> (res: Option<u32>)
    ensures
        res.is_some() ==> exists|i: int| 0 <= i < reaches@.len() && reaches@[i].0 == class,
{
    let mut i: usize = 0;
    while i < reaches.len()
        invariant
            0 <= i <= reaches@.len(),
        decreases reaches@.len() - i,
    {
        if reaches[i].0 == class {
            return Some(reaches[i].1);
        }
        i = i + 1;
    }
    None
}

/// The furthest position a `Grow` item reaches in any of its appended classes, 0 when it reaches
/// none. An overwritten class's reach names a checkpoint, not a position of the request.
fn reaches_top(shapes: &Vec<Shape>, reaches: &Vec<(u8, u32)>) -> u32 {
    let mut top: u32 = 0;
    let mut i: usize = 0;
    while i < reaches.len()
        invariant
            0 <= i <= reaches@.len(),
        decreases reaches@.len() - i,
    {
        let mut appends = false;
        let mut s: usize = 0;
        while s < shapes.len()
            invariant
                0 <= s <= shapes@.len(),
                i < reaches@.len(),
            decreases shapes@.len() - s,
        {
            if shapes[s].class == reaches[i].0 {
                if let Context::Appended { .. } = shapes[s].context {
                    appends = true;
                }
            }
            s = s + 1;
        }
        if appends && reaches[i].1 > top {
            top = reaches[i].1;
        }
        i = i + 1;
    }
    top
}

/// Whether every reach of a `Grow` item names a context class of the group, each class once.
fn reaches_named(shapes: &Vec<Shape>, reaches: &Vec<(u8, u32)>) -> bool {
    let mut i: usize = 0;
    while i < reaches.len()
        invariant
            0 <= i <= reaches@.len(),
        decreases reaches@.len() - i,
    {
        let class = reaches[i].0;
        let mut shaped = false;
        let mut s: usize = 0;
        while s < shapes.len()
            invariant
                0 <= s <= shapes@.len(),
            decreases shapes@.len() - s,
        {
            if shapes[s].class == class {
                shaped = true;
            }
            s = s + 1;
        }
        if !shaped {
            return false;
        }
        let mut j: usize = 0;
        while j < i
            invariant
                0 <= j <= i,
                i < reaches@.len(),
            decreases i - j,
        {
            if reaches[j].0 == class {
                return false;
            }
            j = j + 1;
        }
        i = i + 1;
    }
    true
}

/// The blocks `[held, need)` an appended context of `positions` positions a block lacks up to
/// position `through`, given the last position it holds.
fn appended(last: Option<u32>, positions: u32, through: u32) -> (u64, u64) {
    let held: u64 = match last {
        Some(p) => p as u64 + 1,
        None => 0,
    };
    if positions == 0 {
        return (held, held);
    }
    let need = (through as u64 + positions as u64 - 1) / (positions as u64);
    (held, need)
}

/// The pages an overwritten context lacks for a `Grow` reach `checkpoint`, as
/// `(live, checkpoint)`: its live page (position 0) when the owner holds none, and the checkpoint
/// `checkpoint` (the state after that many blocks, which the step writes as it crosses their end)
/// when it is not 0 and the owner holds none there.
fn overwritten(table: &Vec<(u32, Held)>, checkpoint: u32) -> (bool, bool) {
    let live = table_get(table, 0).is_none();
    let saved = checkpoint > 0 && table_get(table, checkpoint).is_none();
    (live, saved)
}

/// The bytes of one block of `pages`, saturating.
fn block_bytes(pages: &Vec<(u64, u64)>) -> u64 {
    let mut total: u64 = 0;
    let mut i: usize = 0;
    while i < pages.len()
        invariant
            0 <= i <= pages@.len(),
        decreases pages@.len() - i,
    {
        total = if total <= u64::MAX - pages[i].0 { total + pages[i].0 } else { u64::MAX };
        i = i + 1;
    }
    total
}

/// The highest position a position-sorted table holds, if any.
fn last_position(table: &Vec<(u32, Held)>) -> Option<u32> {
    if table.len() == 0 {
        None
    } else {
        Some(table[table.len() - 1].0)
    }
}

/// Opaque well-formedness predicate for the derived per-arena FIFO retry queues on [`Paging`].
#[verifier::opaque]
pub(crate) open spec fn unpublished_queues_wf(
    queues: DenseMap<u32, FifoQueue<UnpublishedKey>>,
) -> bool {
    &&& queues.wf()
    &&& forall|a: u32|
        #[trigger] queues.dom_spec().contains(a) ==> queues.map_view()[a].wf()
}

/// Temporarily swapped-out `unpublished` map and its derived per-arena FIFO queues, preserving
/// O(1) save/restore across shrink and maintenance `return_due` flushes.
pub(crate) struct SavedUnpublished {
    pub(crate) map: DenseMap<UnpublishedKey, UnpublishedItem>,
    pub(crate) queues: DenseMap<u32, FifoQueue<UnpublishedKey>>,
}

impl SavedUnpublished {
    pub(crate) open spec fn wf(&self) -> bool {
        &&& self.map.wf()
        &&& unpublished_queues_wf(self.queues)
    }
}

/// Arena ledgers, dirty-retirement set, in-flight page placements, place ownership index, and
/// dual-arena publish retry map owned by [`BufferPool`].
pub(crate) struct Paging {
    /// Per ledger identity `(owner_queue, tag)`, the ledger of its arenas and allocator questions.
    pub(crate) ledgers: DenseMap<LedgerId, arena::Arenas>,
    /// Ledgers that recorded a retirement since the last [`BufferPool::return_due`] flush (`S9-006`).
    pub(crate) dirty_ledgers: DenseMap<LedgerId, ()>,
    /// The page sets asked of a ledger and not yet placed or short, by number.
    pub(crate) placing: DenseMap<u64, Placing>,
    /// The paged block that holds each place `(arena, offset)` placed for it.
    pub(crate) places: DenseMap<(u32, u64), u64>,
    /// The number of the next page set.
    pub(crate) next_set: usize,
    /// Transient retry map for committed blocks whose publish relocation to `arena_ro` found no
    /// room and waits for `arena_ro` to grow or free pages, keyed by `(block, page_index, arena)`
    /// for O(1) lookup, update, deduplication, and removal.
    pub(crate) unpublished: DenseMap<UnpublishedKey, UnpublishedItem>,
    /// Derived per-target-arena FIFO retry queues indexing [`Self::unpublished`] keys so
    /// `Effect::Freed` retries only `O(k)` entries fitting `freed_bytes` instead of scanning the
    /// entire `unpublished` map (`#1433` A2). Stale keys removed from `unpublished` are lazily
    /// skipped on pop. Rebuilt from `unpublished` on snapshot restore (`FORMATS` stays 17).
    pub(crate) unpublished_queues: DenseMap<u32, FifoQueue<UnpublishedKey>>,
    /// The ends of moves carried out whose block a copy or cross-host borrow of the pool still
    /// reads, in the order they came ([`BufferPool::answered`]): each move stays in flight, its old
    /// place the block's page, until no copy or borrow reads the block, and its ledger takes the
    /// end then ([`BufferPool::answer_held_ends`]).
    pub(crate) held_ends: Vec<HeldEnd>,
}

/// The end of a move whose workers carried it out while a copy of the pool read the moved block.
///
/// A copy reads the pages its block stated when the copy was planned: for a block that moved
/// meanwhile, the move's old place. Taking the end would make the new place the block's page and
/// retire the old one under the stamps of the batches that read it, which no copy is among, so
/// the old place could be placed again and cleared while the copy still reads it. The pool holds
/// the end instead, and its ledger takes it once no copy reads the block: the old place is then
/// retired under the same stamps, which those batches reached already.
#[cfg_attr(not(verus_keep_ghost), derive(Clone, Debug))]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), derive(serde::Serialize, serde::Deserialize))]
pub(crate) struct HeldEnd {
    /// The ledger the move is in flight in (for a publish across ledgers, the read-only one).
    pub(crate) ledger: LedgerId,
    /// The queue pair whose workers ended the move.
    pub(crate) owner: QueueId,
    /// The move's number in its ledger.
    pub(crate) id: u64,
    /// The stamps of the last batches launched with the page's old place.
    pub(crate) after: Vec<arena::Stamp>,
}

impl Paging {
    /// Structural invariant of arena ledgers, dirty-ledger set, placements, places, and
    /// unpublished publish retries.
    pub(crate) open spec fn wf(&self) -> bool {
        &&& self.ledgers.wf()
        &&& forall|q: LedgerId|
            #[trigger] self.ledgers.dom_spec().contains(q) ==> {
                &&& self.ledgers.map_view()[q].wf()
                &&& self.ledgers.map_view()[q].spec_ledger() == q
            }
        &&& super::dirty_ledgers_wf(self.dirty_ledgers)
        &&& self.placing.wf()
        &&& self.places.wf()
        &&& self.unpublished.wf()
        &&& unpublished_queues_wf(self.unpublished_queues)
    }

    pub(crate) fn new() -> (res: Self)
        ensures
            res.wf(),
            res.ledgers.dom_spec() =~= Set::empty(),
            res.dirty_ledgers.dom_spec() =~= Set::empty(),
            res.placing.dom_spec() =~= Set::empty(),
            res.placing.keys_spec() =~= Seq::empty(),
            res.placing.vals_spec() =~= Seq::empty(),
            res.places.dom_spec() =~= Set::empty(),
            res.next_set == 0,
            res.unpublished.dom_spec() =~= Set::empty(),
            res.held_ends@ =~= Seq::empty(),
    {
        let res = Self {
            ledgers: DenseMap::new(),
            dirty_ledgers: DenseMap::new(),
            placing: DenseMap::new(),
            places: DenseMap::new(),
            next_set: 0,
            unpublished: DenseMap::new(),
            unpublished_queues: DenseMap::new(),
            held_ends: Vec::new(),
        };
        proof {
            reveal(super::dirty_ledgers_wf);
            reveal(unpublished_queues_wf);
        }
        res
    }

    /// Re-inserts entries from `saved` in each arena's FIFO queue order (`saved.queues`),
    /// optionally excluding entries belonging to `exclude_ledger`, so neither swap-removals in
    /// `saved.map` nor snapshot restoration can scramble retry pop order.
    pub(crate) fn reinsert_saved(
        &mut self,
        mut saved: SavedUnpublished,
        exclude_ledger: Option<LedgerId>,
    )
        requires
            old(self).wf(),
            saved.wf(),
        ensures
            final(self).wf(),
            final(self).ledgers == old(self).ledgers,
            final(self).dirty_ledgers == old(self).dirty_ledgers,
            final(self).placing == old(self).placing,
            final(self).places == old(self).places,
            final(self).next_set == old(self).next_set,
            final(self).held_ends == old(self).held_ends,
    {
        proof {
            reveal(unpublished_queues_wf);
            saved.queues.lemma_wf_lens();
        }
        let qn = saved.queues.len();
        let mut qi: usize = 0;
        while qi < qn
            invariant
                self.wf(),
                saved.wf(),
                saved.queues.wf(),
                qn == saved.queues.keys_spec().len(),
                qn == saved.queues.vals_spec().len(),
                0 <= qi <= qn,
                self.ledgers == old(self).ledgers,
                self.dirty_ledgers == old(self).dirty_ledgers,
                self.placing == old(self).placing,
                self.places == old(self).places,
                self.next_set == old(self).next_set,
                self.held_ends == old(self).held_ends,
            decreases qn - qi,
        {
            proof {
                reveal(unpublished_queues_wf);
                saved.queues.lemma_map_view_at(qi as int);
            }
            let qlen = saved.queues.val_at(qi).len();
            let mut j: usize = 0;
            while j < qlen
                invariant
                    self.wf(),
                    saved.wf(),
                    saved.queues.wf(),
                    qn == saved.queues.keys_spec().len(),
                    qn == saved.queues.vals_spec().len(),
                    0 <= qi < qn,
                    qlen == saved.queues.vals_spec()[qi as int].view().len(),
                    saved.queues.vals_spec()[qi as int].wf(),
                    0 <= j <= qlen,
                    self.ledgers == old(self).ledgers,
                    self.dirty_ledgers == old(self).dirty_ledgers,
                    self.placing == old(self).placing,
                    self.places == old(self).places,
                    self.next_set == old(self).next_set,
                    self.held_ends == old(self).held_ends,
                decreases qlen - j,
            {
                if let Some(&key) = saved.queues.val_at(qi).get(j) {
                    if let Some(item) = saved.map.remove(&key) {
                        let keep = match exclude_ledger {
                            Some(ledger) => {
                                item.ledger.0.0 != ledger.0.0
                                    || item.ledger.0.1 != ledger.0.1
                                    || item.ledger.1 != ledger.1
                            },
                            None => true,
                        };
                        if keep {
                            self.insert_unpublished(key, item);
                        }
                    }
                }
                j = j + 1;
            }
            qi = qi + 1;
        }
        // Preserve any entry that was present in `saved.map` but absent from `saved.queues`.
        let rem = saved.map.len();
        let mut i: usize = 0;
        while i < rem
            invariant
                self.wf(),
                saved.map.wf(),
                rem == saved.map.keys_spec().len(),
                0 <= i <= rem,
                self.ledgers == old(self).ledgers,
                self.dirty_ledgers == old(self).dirty_ledgers,
                self.placing == old(self).placing,
                self.places == old(self).places,
                self.next_set == old(self).next_set,
                self.held_ends == old(self).held_ends,
            decreases rem - i,
        {
            let key = *saved.map.key_at(i);
            let item = *saved.map.val_at(i);
            let keep = match exclude_ledger {
                Some(ledger) => {
                    item.ledger.0.0 != ledger.0.0
                        || item.ledger.0.1 != ledger.0.1
                        || item.ledger.1 != ledger.1
                },
                None => true,
            };
            if keep {
                self.insert_unpublished(key, item);
            }
            i = i + 1;
        }
    }

    /// Inserts `(key, item)` into `self.unpublished` and appends `key` to its target arena's
    /// derived FIFO retry queue if `key` was not already present (preserving `self.wf()`).
    pub(crate) fn insert_unpublished(&mut self, key: UnpublishedKey, item: UnpublishedItem)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            final(self).ledgers == old(self).ledgers,
            final(self).dirty_ledgers == old(self).dirty_ledgers,
            final(self).placing == old(self).placing,
            final(self).places == old(self).places,
            final(self).next_set == old(self).next_set,
            final(self).held_ends == old(self).held_ends,
    {
        let existed = self.unpublished.insert(key, item).is_some();
        if !existed {
            self.enqueue_unpublished_key(key.2, key);
        }
    }

    /// Appends `key` to the derived FIFO retry queue for target arena `arena`.
    pub(crate) fn enqueue_unpublished_key(&mut self, arena: u32, key: UnpublishedKey)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            final(self).ledgers == old(self).ledgers,
            final(self).dirty_ledgers == old(self).dirty_ledgers,
            final(self).placing == old(self).placing,
            final(self).places == old(self).places,
            final(self).next_set == old(self).next_set,
            final(self).held_ends == old(self).held_ends,
            final(self).unpublished == old(self).unpublished,
            forall|q: LedgerId, idx: u32, h: arena::Held|
                final(self).ledgers.dom_spec().contains(q)
                    && (#[trigger] final(self).ledgers.map_view()[q].unheld_contains_spec(idx, h))
                    ==> old(self).ledgers.dom_spec().contains(q)
                        && old(self).ledgers.map_view()[q].unheld_contains_spec(idx, h),
    {
        proof {
            reveal(unpublished_queues_wf);
        }
        let mut q = match self.unpublished_queues.remove(&arena) {
            Some(existing) => existing,
            None => FifoQueue::new(),
        };
        q.push_back(key);
        let _ = self.unpublished_queues.insert(arena, q);
        proof {
            assert forall|a: u32| #[trigger] self.unpublished_queues.dom_spec().contains(a)
                implies self.unpublished_queues.map_view()[a].wf() by {
                if a != arena {
                    assert(old(self).unpublished_queues.dom_spec().contains(a));
                }
            };
        }
    }

    /// Builds derived per-target-arena FIFO retry queues from `unpublished` (used by snapshot
    /// restore).
    pub(crate) fn build_unpublished_queues(
        unpublished: &DenseMap<UnpublishedKey, UnpublishedItem>,
    ) -> (queues: DenseMap<u32, FifoQueue<UnpublishedKey>>)
        requires
            unpublished.wf(),
        ensures
            unpublished_queues_wf(queues),
    {
        let mut queues: DenseMap<u32, FifoQueue<UnpublishedKey>> = DenseMap::new();
        proof {
            reveal(unpublished_queues_wf);
        }
        let n = unpublished.len();
        let mut i: usize = 0;
        while i < n
            invariant
                unpublished.wf(),
                n == unpublished.keys_spec().len(),
                0 <= i <= n,
                unpublished_queues_wf(queues),
            decreases n - i,
        {
            let key = *unpublished.key_at(i);
            let arena = key.2;
            let ghost pre_queues = queues;
            proof {
                reveal(unpublished_queues_wf);
            }
            let mut q = match queues.remove(&arena) {
                Some(existing) => existing,
                None => FifoQueue::new(),
            };
            q.push_back(key);
            let _ = queues.insert(arena, q);
            proof {
                reveal(unpublished_queues_wf);
                assert forall|a: u32| #[trigger] queues.dom_spec().contains(a)
                    implies queues.map_view()[a].wf() by {
                    if a != arena {
                        assert(pre_queues.dom_spec().contains(a));
                    }
                };
            }
            i = i + 1;
        }
        queues
    }

    /// The ledger named `ledger`, if it exists.
    pub(crate) fn ledger_find(&self, ledger: LedgerId) -> (res: Option<usize>)
        requires
            self.ledgers.wf(),
        ensures
            self.ledgers.vals_spec().len() == self.ledgers.keys_spec().len(),
            match res {
                Some(idx) => {
                    &&& idx < self.ledgers.keys_spec().len()
                    &&& self.ledgers.keys_spec()[idx as int] == ledger
                },
                None => !self.ledgers.dom_spec().contains(ledger),
            },
    {
        self.ledgers.find(&ledger)
    }


    /// Runs `input` on ledger `queue`, updates `dirty_ledgers`, and returns its drained outputs
    /// together with the ledger's lessee and first arena (preserving `self.wf()`).
    pub(crate) fn take_ledger_outputs(
        &mut self,
        queue: LedgerId,
        input: arena::Input,
    ) -> (res: Option<(QueueId, Option<u32>, Vec<arena::Output>)>)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            final(self).placing == old(self).placing,
            final(self).places == old(self).places,
            final(self).next_set == old(self).next_set,
            final(self).unpublished == old(self).unpublished,
            final(self).unpublished_queues == old(self).unpublished_queues,
            final(self).held_ends == old(self).held_ends,
            res.is_none() ==> *final(self) == *old(self),
            !matches!(input, arena::Input::Finished(_)) ==> forall|q: LedgerId, id: u64|
                old(self).ledgers.dom_spec().contains(q)
                    && (#[trigger] old(self).ledgers.map_view()[q].spec_flight_set(id)).is_some()
                    ==> final(self).ledgers.dom_spec().contains(q)
                        && final(self).ledgers.map_view()[q].spec_flight_set(id)
                            == old(self).ledgers.map_view()[q].spec_flight_set(id),
            forall|q: LedgerId, idx: u32, h: arena::Held|
                final(self).ledgers.dom_spec().contains(q)
                    && (#[trigger] final(self).ledgers.map_view()[q].unheld_contains_spec(idx, h))
                    ==> old(self).ledgers.dom_spec().contains(q)
                        && old(self).ledgers.map_view()[q].unheld_contains_spec(idx, h),
    {
        let _lidx = match self.ledger_find(queue) {
            Some(idx) => idx,
            None => return None,
        };
        proof {
            self.ledgers.lemma_map_view_at(_lidx as int);
        }
        let mut ledger = match self.ledgers.remove(&queue) {
            Some(l) => l,
            None => return None,
        };
        let ghost taken = ledger;
        let ghost input_ghost = input;
        proof {
            assert(old(self).ledgers.dom_spec().contains(queue));
            assert(taken == old(self).ledgers.map_view()[queue]);
        }
        let may_retire = match &input {
            arena::Input::Release { .. } | arena::Input::Finished(_) => true,
            _ => false,
        };
        ledger.take(input);
        let ghost after_take = ledger;
        let has_ret = ledger.has_retirements();
        let outputs = ledger.drain();
        let lessee = ledger.lessee();
        let first_arena = ledger.first_arena();
        let _ = self.ledgers.insert(queue, ledger);
        proof {
            reveal(super::dirty_ledgers_wf);
        }
        if may_retire && has_ret {
            let _ = self.dirty_ledgers.insert(queue, ());
        } else if !has_ret {
            let _ = self.dirty_ledgers.remove(&queue);
        }
        proof {
            assert forall|q: LedgerId| #[trigger] self.ledgers.dom_spec().contains(q) implies {
                &&& self.ledgers.map_view()[q].wf()
                &&& self.ledgers.map_view()[q].spec_ledger() == q
            } by {
                if q != queue {
                    assert(old(self).ledgers.dom_spec().contains(q));
                }
            };
            if !matches!(input_ghost, arena::Input::Finished(_)) {
                assert forall|q: LedgerId, id: u64|
                    old(self).ledgers.dom_spec().contains(q)
                        && (#[trigger] old(self).ledgers.map_view()[q].spec_flight_set(id)).is_some()
                implies self.ledgers.dom_spec().contains(q)
                    && self.ledgers.map_view()[q].spec_flight_set(id)
                        == old(self).ledgers.map_view()[q].spec_flight_set(id)
                by {
                    if q == queue {
                        arena::Arenas::lemma_take_keeps_flight_set(taken, after_take, input_ghost, id);
                        arena::Arenas::lemma_same_flights_same_flight_set(
                            after_take,
                            self.ledgers.map_view()[queue],
                            id,
                        );
                    } else {
                        assert(self.ledgers.map_view()[q] == old(self).ledgers.map_view()[q]);
                    }
                };
            }
        }
        Some((lessee, first_arena, outputs))
    }

    /// Flushes due retirements on ledger `queue` without advancing `completed` words and returns
    /// its drained outputs together with its lessee and first arena (`S9-006`).
    pub(crate) fn flush_ledger_outputs(
        &mut self,
        queue: LedgerId,
    ) -> (res: Option<(QueueId, Option<u32>, Vec<arena::Output>)>)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            final(self).placing == old(self).placing,
            final(self).places == old(self).places,
            final(self).next_set == old(self).next_set,
            final(self).unpublished == old(self).unpublished,
            final(self).unpublished_queues == old(self).unpublished_queues,
            final(self).held_ends == old(self).held_ends,
            res.is_none() ==> *final(self) == *old(self),
            forall|q: LedgerId, id: u64|
                old(self).ledgers.dom_spec().contains(q)
                    && (#[trigger] old(self).ledgers.map_view()[q].spec_flight_set(id)).is_some()
                    ==> final(self).ledgers.dom_spec().contains(q)
                        && final(self).ledgers.map_view()[q].spec_flight_set(id)
                            == old(self).ledgers.map_view()[q].spec_flight_set(id),
            forall|q: LedgerId, idx: u32, h: arena::Held|
                final(self).ledgers.dom_spec().contains(q)
                    && (#[trigger] final(self).ledgers.map_view()[q].unheld_contains_spec(idx, h))
                    ==> old(self).ledgers.dom_spec().contains(q)
                        && old(self).ledgers.map_view()[q].unheld_contains_spec(idx, h),
    {
        let _lidx = match self.ledger_find(queue) {
            Some(idx) => idx,
            None => return None,
        };
        proof {
            self.ledgers.lemma_map_view_at(_lidx as int);
        }
        let mut ledger = match self.ledgers.remove(&queue) {
            Some(l) => l,
            None => return None,
        };
        let ghost taken = ledger;
        proof {
            assert(old(self).ledgers.dom_spec().contains(queue));
            assert(taken == old(self).ledgers.map_view()[queue]);
        }
        ledger.flush_retired();
        let ghost after_flush = ledger;
        let outputs = ledger.drain();
        let lessee = ledger.lessee();
        let first_arena = ledger.first_arena();
        let _ = self.ledgers.insert(queue, ledger);
        proof {
            assert forall|q: LedgerId| #[trigger] self.ledgers.dom_spec().contains(q) implies {
                &&& self.ledgers.map_view()[q].wf()
                &&& self.ledgers.map_view()[q].spec_ledger() == q
            } by {
                if q != queue {
                    assert(old(self).ledgers.dom_spec().contains(q));
                }
            };
            assert forall|q: LedgerId, id: u64|
                old(self).ledgers.dom_spec().contains(q)
                    && (#[trigger] old(self).ledgers.map_view()[q].spec_flight_set(id)).is_some()
            implies self.ledgers.dom_spec().contains(q)
                && self.ledgers.map_view()[q].spec_flight_set(id)
                    == old(self).ledgers.map_view()[q].spec_flight_set(id)
            by {
                if q == queue {
                    arena::Arenas::lemma_same_flights_same_flight_set(taken, after_flush, id);
                    arena::Arenas::lemma_same_flights_same_flight_set(
                        after_flush,
                        self.ledgers.map_view()[queue],
                        id,
                    );
                } else {
                    assert(self.ledgers.map_view()[q] == old(self).ledgers.map_view()[q]);
                }
            };
        }
        Some((lessee, first_arena, outputs))
    }
}

impl BufferPool {
    /// Clears the per-range unheld-cached flag for `(arena, offset)` across every ledger holding
    /// `arena`, preserving `self.inv()` and `same_state` while guaranteeing no ledger keeps an
    /// unheld flag at `(arena, offset)`.
    pub(crate) fn clear_place_unheld(&mut self, arena: u32, offset: u64)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self).state() == old(self).state(),
            final(self).store == old(self).store,
            final(self).topology == old(self).topology,
            final(self).workload == old(self).workload,
            final(self).handoffs == old(self).handoffs,
            final(self).outbox == old(self).outbox,
            final(self).paging.dirty_ledgers == old(self).paging.dirty_ledgers,
            final(self).paging.placing == old(self).paging.placing,
            final(self).paging.places == old(self).paging.places,
            final(self).paging.next_set == old(self).paging.next_set,
            final(self).paging.unpublished == old(self).paging.unpublished,
            final(self).paging.unpublished_queues == old(self).paging.unpublished_queues,
            final(self)._ghost_held@ == old(self)._ghost_held@,
            final(self)._ghost_priv@ == old(self)._ghost_priv@,
            final(self)._ghost_commit@ == old(self)._ghost_commit@,
            final(self)._ghost_closing@ == old(self)._ghost_closing@,
            final(self).paging.ledgers.dom_spec() =~= old(self).paging.ledgers.dom_spec(),
            forall|q: LedgerId| #[trigger] final(self).paging.ledgers.dom_spec().contains(q)
                ==> final(self).paging.ledgers.map_view()[q].view() == old(self).paging.ledgers.map_view()[q].view(),
            forall|q: LedgerId, idx: u32, h: arena::Held|
                final(self).paging.ledgers.dom_spec().contains(q)
                    && (#[trigger] final(self).paging.ledgers.map_view()[q].unheld_contains_spec(idx, h))
                    ==> old(self).paging.ledgers.dom_spec().contains(q)
                        && old(self).paging.ledgers.map_view()[q].unheld_contains_spec(idx, h)
                        && !(idx == arena && h.offset == offset),
    {
        // Each ledger is read at its place in the table, and one that holds the arena is changed
        // at that place: the table keeps its order, so no ledger is looked up by its identity,
        // none leaves the table, and nothing is allocated for a page.
        let mut ledger = arena::Arenas::vacant();
        let ghost keys = self.paging.ledgers.keys_spec();
        proof {
            self.paging.ledgers.lemma_wf_lens();
        }
        let mut i: usize = 0;
        while i < self.paging.ledgers.len()
            invariant
                self.inv(),
                self.state() == old(self).state(),
                self.store == old(self).store,
                self.topology == old(self).topology,
                self.workload == old(self).workload,
                self.handoffs == old(self).handoffs,
                self.outbox == old(self).outbox,
                self.paging.dirty_ledgers == old(self).paging.dirty_ledgers,
                self.paging.placing == old(self).paging.placing,
                self.paging.places == old(self).paging.places,
                self.paging.next_set == old(self).paging.next_set,
                self.paging.unpublished == old(self).paging.unpublished,
                self.paging.unpublished_queues == old(self).paging.unpublished_queues,
                self._ghost_held@ == old(self)._ghost_held@,
                self._ghost_priv@ == old(self)._ghost_priv@,
                self._ghost_commit@ == old(self)._ghost_commit@,
                self._ghost_closing@ == old(self)._ghost_closing@,
                self.paging.ledgers.keys_spec() == keys,
                self.paging.ledgers.vals_spec().len() == keys.len(),
                self.paging.ledgers.dom_spec() =~= old(self).paging.ledgers.dom_spec(),
                forall|q: LedgerId| #[trigger] self.paging.ledgers.dom_spec().contains(q)
                    ==> self.paging.ledgers.map_view()[q].view() == old(self).paging.ledgers.map_view()[q].view(),
                forall|q: LedgerId, idx: u32, h: arena::Held|
                    self.paging.ledgers.dom_spec().contains(q)
                        && (#[trigger] self.paging.ledgers.map_view()[q].unheld_contains_spec(idx, h))
                        ==> old(self).paging.ledgers.dom_spec().contains(q)
                            && old(self).paging.ledgers.map_view()[q].unheld_contains_spec(idx, h),
                forall|j: int, h: arena::Held|
                    0 <= j < i
                        && (#[trigger] self.paging.ledgers.map_view()[keys[j]].unheld_contains_spec(arena, h))
                        ==> h.offset != offset,
                0 <= i <= keys.len(),
            decreases keys.len() - i,
        {
            let ghost q = keys[i as int];
            proof {
                self.paging.ledgers.lemma_map_view_at(i as int);
            }
            if self.paging.ledgers.val_at(i).holds_arena(arena) {
                let ghost pre_ledgers = self.paging.ledgers;
                let ghost pre_map = self.paging.ledgers.map_view();
                self.paging.ledgers.swap_val(i, &mut ledger);
                proof {
                    assert(ledger == pre_map[q]);
                }
                ledger.set_page_unheld(arena, offset, false);
                let ghost cleared = ledger;
                self.paging.ledgers.swap_val(i, &mut ledger);
                proof {
                    let post_map = self.paging.ledgers.map_view();
                    assert(post_map =~= pre_map.insert(q, cleared));
                    assert(post_map.dom() =~= pre_map.dom());
                    assert forall|q2: LedgerId| #[trigger] post_map.dom().contains(q2)
                        implies post_map[q2].wf()
                            && post_map[q2].spec_ledger() == q2
                            && post_map[q2].view() == pre_map[q2].view() by {
                        if q2 != q {
                            assert(post_map[q2] == pre_map[q2]);
                        }
                    };
                    assert(super::image::ledgers_state(post_map) =~= super::image::ledgers_state(pre_map));
                    super::lemma_extents_unheld_sound_monotone_ledgers(
                        pre_map,
                        post_map,
                        self.paging.places.map_view(),
                        self.store.blocks@,
                        self.store.cache.vals_spec(),
                        self.handoffs.imported_by_block.dom_spec(),
                    );
                    assert forall|q2: LedgerId, id: u64|
                        pre_ledgers.dom_spec().contains(q2)
                            && (#[trigger] pre_ledgers.map_view()[q2].spec_flight_set(id)).is_some()
                    implies self.paging.ledgers.dom_spec().contains(q2)
                        && self.paging.ledgers.map_view()[q2].spec_flight_set(id)
                            == pre_ledgers.map_view()[q2].spec_flight_set(id)
                    by {
                        arena::Arenas::lemma_same_flights_same_flight_set(pre_map[q2], post_map[q2], id);
                    };
                    super::lemma_held_ends_sound_ledgers_preserved(
                        self.store.blocks,
                        self.workload.copies,
                        self.handoffs.borrows,
                        self.paging.held_ends,
                        pre_ledgers,
                        self.paging.ledgers,
                        self.handoffs.imported_sources,
                        self.read_sets,
                    );
                }
            } else {
                proof {
                    assert(!self.paging.ledgers.map_view()[q].holds_arena_spec(arena));
                    assert forall|h: arena::Held|
                        !self.paging.ledgers.map_view()[q].unheld_contains_spec(arena, h) by {
                        if self.paging.ledgers.map_view()[q].unheld_contains_spec(arena, h) {
                            self.paging.ledgers.map_view()[q].lemma_unheld_requires_holds_arena(arena, h);
                        }
                    };
                }
            }
            i = i + 1;
        }
        proof {
            assert forall|q: LedgerId, idx: u32, h: arena::Held|
                self.paging.ledgers.dom_spec().contains(q)
                    && (#[trigger] self.paging.ledgers.map_view()[q].unheld_contains_spec(idx, h))
            implies !(idx == arena && h.offset == offset) by {
                if idx == arena {
                    let j = choose|j: int| 0 <= j < keys.len() && keys[j] == q;
                    assert(self.paging.ledgers.map_view()[keys[j]].unheld_contains_spec(arena, h));
                    assert(h.offset != offset);
                }
            };
        }
    }

    /// Clears the per-range unheld-cached flag for every page listed in `blocks[bid].paged`,
    /// ensuring no surviving unheld range in any ledger resolves to `bid` through `self.paging.places`.
    pub(crate) fn clear_block_unheld(&mut self, bid: BlockId)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self).state() == old(self).state(),
            final(self).store == old(self).store,
            final(self).topology == old(self).topology,
            final(self).workload == old(self).workload,
            final(self).handoffs == old(self).handoffs,
            final(self).outbox == old(self).outbox,
            final(self).paging.dirty_ledgers == old(self).paging.dirty_ledgers,
            final(self).paging.placing == old(self).paging.placing,
            final(self).paging.places == old(self).paging.places,
            final(self).paging.next_set == old(self).paging.next_set,
            final(self).paging.unpublished == old(self).paging.unpublished,
            final(self).paging.unpublished_queues == old(self).paging.unpublished_queues,
            final(self)._ghost_held@ == old(self)._ghost_held@,
            final(self)._ghost_priv@ == old(self)._ghost_priv@,
            final(self)._ghost_commit@ == old(self)._ghost_commit@,
            final(self)._ghost_closing@ == old(self)._ghost_closing@,
            final(self).paging.ledgers.dom_spec() =~= old(self).paging.ledgers.dom_spec(),
            forall|q: LedgerId| #[trigger] final(self).paging.ledgers.dom_spec().contains(q)
                ==> final(self).paging.ledgers.map_view()[q].view() == old(self).paging.ledgers.map_view()[q].view(),
            forall|q: LedgerId, idx: u32, h: arena::Held|
                final(self).paging.ledgers.dom_spec().contains(q)
                    && (#[trigger] final(self).paging.ledgers.map_view()[q].unheld_contains_spec(idx, h))
                    ==> final(self).paging.places.dom_spec().contains((idx, h.offset))
                        && final(self).paging.places.map_view()[(idx, h.offset)] as BlockId != bid,
    {
        let mut places_to_clear: Vec<(u32, u64)> = Vec::new();
        if bid < self.store.blocks.len() {
            if let Some(block) = &self.store.blocks[bid] {
                if let Some(pt) = &block.paged {
                    let mut i: usize = 0;
                    while i < pt.pages.len()
                        invariant
                            0 <= i <= pt.pages@.len(),
                            forall|pi: int| 0 <= pi < i ==> match #[trigger] pt.pages@[pi] {
                                Location::Page(pg) => places_to_clear@.contains((pg.arena, pg.offset)),
                                Location::Tier(_) => true,
                            },
                        decreases pt.pages@.len() - i,
                    {
                        if let Location::Page(pg) = pt.pages[i] {
                            let ghost prev = places_to_clear@;
                            places_to_clear.push((pg.arena, pg.offset));
                            proof {
                                assert forall|pi: int| 0 <= pi < i + 1 implies match #[trigger] pt.pages@[pi] {
                                    Location::Page(p2) => places_to_clear@.contains((p2.arena, p2.offset)),
                                    Location::Tier(_) => true,
                                } by {
                                    if pi < i {
                                        if let Location::Page(p2) = pt.pages@[pi] {
                                            vstd::seq_lib::lemma_seq_contains_after_push(prev, (pg.arena, pg.offset), (p2.arena, p2.offset));
                                        }
                                    } else {
                                        assert(places_to_clear@[prev.len() as int] == (pg.arena, pg.offset));
                                    }
                                };
                            }
                        }
                        i = i + 1;
                    }
                }
            }
        }
        let mut k: usize = 0;
        while k < places_to_clear.len()
            invariant
                self.inv(),
                self.state() == old(self).state(),
                self.store == old(self).store,
                self.topology == old(self).topology,
                self.workload == old(self).workload,
                self.handoffs == old(self).handoffs,
                self.outbox == old(self).outbox,
                self.paging.dirty_ledgers == old(self).paging.dirty_ledgers,
                self.paging.placing == old(self).paging.placing,
                self.paging.places == old(self).paging.places,
                self.paging.next_set == old(self).paging.next_set,
                self.paging.unpublished == old(self).paging.unpublished,
                self.paging.unpublished_queues == old(self).paging.unpublished_queues,
                self._ghost_held@ == old(self)._ghost_held@,
                self._ghost_priv@ == old(self)._ghost_priv@,
                self._ghost_commit@ == old(self)._ghost_commit@,
                self._ghost_closing@ == old(self)._ghost_closing@,
                self.paging.ledgers.dom_spec() =~= old(self).paging.ledgers.dom_spec(),
                forall|q: LedgerId| #[trigger] self.paging.ledgers.dom_spec().contains(q)
                    ==> self.paging.ledgers.map_view()[q].view() == old(self).paging.ledgers.map_view()[q].view(),
                forall|j: int, q: LedgerId, h: arena::Held|
                    0 <= j < k
                        && self.paging.ledgers.dom_spec().contains(q)
                        && (#[trigger] self.paging.ledgers.map_view()[q].unheld_contains_spec(places_to_clear@[j].0, h))
                        ==> h.offset != places_to_clear@[j].1,
                0 <= k <= places_to_clear@.len(),
            decreases places_to_clear@.len() - k,
        {
            let (a, o) = places_to_clear[k];
            self.clear_place_unheld(a, o);
            k = k + 1;
        }
        proof {
            reveal(super::extents_unheld_sound);
            assert forall|q: LedgerId, idx: u32, h: arena::Held|
                self.paging.ledgers.dom_spec().contains(q)
                    && (#[trigger] self.paging.ledgers.map_view()[q].unheld_contains_spec(idx, h))
            implies self.paging.places.dom_spec().contains((idx, h.offset))
                && self.paging.places.map_view()[(idx, h.offset)] as BlockId != bid by {
                let b = self.paging.places.map_view()[(idx, h.offset)] as BlockId;
                if b == bid {
                    assert((bid as int) < self.store.blocks@.len() && self.store.blocks@[bid as int].is_some());
                    let blk = self.store.blocks@[bid as int].unwrap();
                    assert(super::block_lists_place(blk, idx, h.offset));
                    let pt = blk.paged.unwrap();
                    let pi = choose|pi: int| 0 <= pi < pt.pages@.len()
                        && match #[trigger] pt.pages@[pi] {
                            Location::Page(pg) => pg.arena == idx && pg.offset == h.offset,
                            Location::Tier(_) => false,
                        };
                    assert(places_to_clear@.contains((idx, h.offset)));
                    let j = choose|j: int| 0 <= j < places_to_clear@.len() && places_to_clear@[j] == (idx, h.offset);
                    assert(self.paging.ledgers.map_view()[q].unheld_contains_spec(places_to_clear@[j].0, h));
                    assert(h.offset != places_to_clear@[j].1);
                }
            };
        }
    }

    /// Marks every live page of `bid` unheld in its owning arena's extent tree when `bid` is
    /// currently live, indexed as a device-cached block or session-scoped imported source, and
    /// held only by that single index entry (`refs <= 1`).
    pub(crate) fn mark_block_unheld(&mut self, bid: BlockId)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self).state() == old(self).state(),
            final(self).store == old(self).store,
            final(self).topology == old(self).topology,
            final(self).workload == old(self).workload,
            final(self).handoffs == old(self).handoffs,
            final(self).outbox == old(self).outbox,
            final(self).paging.dirty_ledgers == old(self).paging.dirty_ledgers,
            final(self).paging.placing == old(self).paging.placing,
            final(self).paging.places == old(self).paging.places,
            final(self).paging.next_set == old(self).paging.next_set,
            final(self).paging.unpublished == old(self).paging.unpublished,
            final(self).paging.unpublished_queues == old(self).paging.unpublished_queues,
            final(self)._ghost_held@ == old(self)._ghost_held@,
            final(self)._ghost_priv@ == old(self)._ghost_priv@,
            final(self)._ghost_commit@ == old(self)._ghost_commit@,
            final(self)._ghost_closing@ == old(self)._ghost_closing@,
    {
        if bid >= self.store.blocks.len() {
            return;
        }
        let is_unheld = match &self.store.blocks[bid] {
            Some(b) => b.refs <= 1 && b.paged.is_some(),
            None => false,
        };
        let is_indexable = self.is_block_cached_device(bid)
            || self.handoffs.imported_source_key(bid).is_some();
        if !is_unheld || !is_indexable {
            return;
        }
        let mut to_mark: Vec<(u32, u64)> = Vec::new();
        if let Some(b) = &self.store.blocks[bid] {
            if let Some(pt) = &b.paged {
                let mut i: usize = 0;
                while i < pt.pages.len()
                    invariant
                        self.inv(),
                        (bid as int) < self.store.blocks@.len(),
                        self.store.blocks@[bid as int].is_some(),
                        self.store.blocks@[bid as int].unwrap().paged == Some(*pt),
                        0 <= i <= pt.pages@.len(),
                        forall|k: int| 0 <= k < to_mark@.len() ==> {
                            &&& (#[trigger] to_mark@[k]).0 <= 255
                            &&& self.paging.places.dom_spec().contains(to_mark@[k])
                            &&& self.paging.places.map_view()[to_mark@[k]] as BlockId == bid
                            &&& super::block_lists_place(self.store.blocks@[bid as int].unwrap(), to_mark@[k].0, to_mark@[k].1)
                        },
                    decreases pt.pages@.len() - i,
                {
                    if let Location::Page(pg) = pt.pages[i] {
                        if pg.arena <= 255 {
                            if let Some(owner_bid) = self.paging.places.get(&(pg.arena, pg.offset)) {
                                if *owner_bid == bid as u64 {
                                    let ghost prev = to_mark@;
                                    to_mark.push((pg.arena, pg.offset));
                                    proof {
                                        assert(pt.pages@[i as int] == Location::Page(pg));
                                        assert(super::block_lists_place(self.store.blocks@[bid as int].unwrap(), pg.arena, pg.offset));
                                        assert forall|k: int| 0 <= k < to_mark@.len() implies {
                                            &&& (#[trigger] to_mark@[k]).0 <= 255
                                            &&& self.paging.places.dom_spec().contains(to_mark@[k])
                                            &&& self.paging.places.map_view()[to_mark@[k]] as BlockId == bid
                                            &&& super::block_lists_place(self.store.blocks@[bid as int].unwrap(), to_mark@[k].0, to_mark@[k].1)
                                        } by {
                                            if k < prev.len() {
                                                assert(to_mark@[k] == prev[k]);
                                            }
                                        };
                                    }
                                }
                            }
                        }
                    }
                    i = i + 1;
                }
            }
        }
        let mut ledger = arena::Arenas::vacant();
        let mut k: usize = 0;
        while k < to_mark.len()
            invariant
                self.inv(),
                self.state() == old(self).state(),
                self.store == old(self).store,
                self.topology == old(self).topology,
                self.workload == old(self).workload,
                self.handoffs == old(self).handoffs,
                self.outbox == old(self).outbox,
                self.paging.dirty_ledgers == old(self).paging.dirty_ledgers,
                self.paging.placing == old(self).paging.placing,
                self.paging.places == old(self).paging.places,
                self.paging.next_set == old(self).paging.next_set,
                self.paging.unpublished == old(self).paging.unpublished,
                self.paging.unpublished_queues == old(self).paging.unpublished_queues,
                self._ghost_held@ == old(self)._ghost_held@,
                self._ghost_priv@ == old(self)._ghost_priv@,
                self._ghost_commit@ == old(self)._ghost_commit@,
                self._ghost_closing@ == old(self)._ghost_closing@,
                super::block_unheld_cached_fields(self.store.blocks@, self.store.cache.vals_spec(), self.handoffs.imported_by_block.dom_spec(), bid),
                forall|j: int| 0 <= j < to_mark@.len() ==> {
                    &&& (#[trigger] to_mark@[j]).0 <= 255
                    &&& self.paging.places.dom_spec().contains(to_mark@[j])
                    &&& self.paging.places.map_view()[to_mark@[j]] as BlockId == bid
                    &&& super::block_lists_place(self.store.blocks@[bid as int].unwrap(), to_mark@[j].0, to_mark@[j].1)
                },
                0 <= k <= to_mark@.len(),
            decreases to_mark@.len() - k,
        {
            let (a, o) = to_mark[k];
            if let Some(lidx) = self.arena_ledger(a as u8) {
                proof {
                    self.paging.ledgers.lemma_map_view_at(lidx as int);
                }
                let ghost q = self.paging.ledgers.keys_spec()[lidx as int];
                let ghost pre_ledgers = self.paging.ledgers;
                let ghost pre_map = self.paging.ledgers.map_view();
                // The ledger is changed at its place in the table and never leaves it.
                self.paging.ledgers.swap_val(lidx, &mut ledger);
                {
                    proof {
                        assert(pre_map.dom().contains(q));
                        assert(ledger == pre_map[q]);
                    }
                    ledger.set_page_unheld(a, o, true);
                    let ghost marked = ledger;
                    self.paging.ledgers.swap_val(lidx, &mut ledger);
                    proof {
                        let post_map = self.paging.ledgers.map_view();
                        assert(post_map =~= pre_map.insert(q, marked));
                        assert(post_map.dom() =~= pre_map.dom());
                        assert forall|q2: LedgerId| #[trigger] post_map.dom().contains(q2)
                            implies post_map[q2].wf()
                                && post_map[q2].spec_ledger() == q2
                                && post_map[q2].view() == pre_map[q2].view() by {
                            if q2 != q {
                                assert(post_map[q2] == pre_map[q2]);
                            }
                        };
                        assert(super::image::ledgers_state(post_map) =~= super::image::ledgers_state(pre_map));
                        assert forall|q2: LedgerId, id: u64|
                            pre_ledgers.dom_spec().contains(q2)
                                && (#[trigger] pre_ledgers.map_view()[q2].spec_flight_set(id)).is_some()
                        implies self.paging.ledgers.dom_spec().contains(q2)
                            && self.paging.ledgers.map_view()[q2].spec_flight_set(id)
                                == pre_ledgers.map_view()[q2].spec_flight_set(id)
                        by {
                            arena::Arenas::lemma_same_flights_same_flight_set(pre_map[q2], post_map[q2], id);
                        };
                        super::lemma_held_ends_sound_ledgers_preserved(
                            self.store.blocks,
                            self.workload.copies,
                            self.handoffs.borrows,
                            self.paging.held_ends,
                            pre_ledgers,
                            self.paging.ledgers,
                            self.handoffs.imported_sources,
                            self.read_sets,
                        );
                        reveal(super::extents_unheld_sound);
                        assert forall|q2: LedgerId, idx: u32, h: arena::Held|
                            post_map.dom().contains(q2)
                                && (#[trigger] post_map[q2].unheld_contains_spec(idx, h))
                        implies {
                            &&& arena::extents::is_live(h.hold)
                            &&& idx <= 255
                            &&& self.paging.places.dom_spec().contains((idx, h.offset))
                            &&& {
                                let b2 = self.paging.places.map_view()[(idx, h.offset)] as BlockId;
                                &&& super::block_unheld_cached_fields(self.store.blocks@, self.store.cache.vals_spec(), self.handoffs.imported_by_block.dom_spec(), b2)
                                &&& super::block_lists_place(self.store.blocks@[b2 as int].unwrap(), idx, h.offset)
                            }
                        } by {
                            if q2 == q && idx == a && h.offset == o {
                                assert(arena::extents::is_live(h.hold));
                                assert(self.paging.places.map_view()[(a, o)] as BlockId == bid);
                            } else {
                                assert(pre_map.dom().contains(q2));
                                assert(pre_map[q2].unheld_contains_spec(idx, h));
                            }
                        };
                    }
                }
            }
            k = k + 1;
        }
    }

    /// Populates per-leaf `Extents` unheld-cached flags for every currently unheld device-cached
    /// block after snapshot restore, preserving `self.inv()` and `same_state`.
    pub(crate) fn sync_all_unheld_flags(&mut self)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self).state() == old(self).state(),
            final(self)._ghost_held@ == old(self)._ghost_held@,
            final(self)._ghost_priv@ == old(self)._ghost_priv@,
            final(self)._ghost_commit@ == old(self)._ghost_commit@,
            final(self)._ghost_closing@ == old(self)._ghost_closing@,
    {
        let mut bids: Vec<BlockId> = Vec::new();
        let mut ci: usize = 0;
        while ci < self.store.cache.len()
            invariant
                self.inv(),
                0 <= ci <= self.store.cache.vals_spec().len(),
            decreases self.store.cache.vals_spec().len() - ci,
        {
            let entry = self.store.cache.val_at(ci);
            let mut di: usize = 0;
            while di < entry.device.len()
                invariant
                    self.inv(),
                    ci < self.store.cache.vals_spec().len(),
                    entry == self.store.cache.vals_spec()[ci as int],
                    0 <= di <= entry.device@.len(),
                decreases entry.device@.len() - di,
            {
                let bid = entry.device[di].0;
                if bid < self.store.blocks.len() {
                    if let Some(b) = &self.store.blocks[bid] {
                        if b.refs <= 1 && b.paged.is_some() {
                            bids.push(bid);
                        }
                    }
                }
                di = di + 1;
            }
            ci = ci + 1;
        }
        let mut ii: usize = 0;
        while ii < self.handoffs.imported_sources.len()
            invariant
                self.inv(),
                0 <= ii <= self.handoffs.imported_sources.vals_spec().len(),
            decreases self.handoffs.imported_sources.vals_spec().len() - ii,
        {
            let bid = *self.handoffs.imported_sources.val_at(ii);
            if bid < self.store.blocks.len() {
                if let Some(b) = &self.store.blocks[bid] {
                    if b.refs <= 1 && b.paged.is_some() {
                        bids.push(bid);
                    }
                }
            }
            ii = ii + 1;
        }
        let mut i: usize = 0;
        while i < bids.len()
            invariant
                self.inv(),
                self.state() == old(self).state(),
                self._ghost_held@ == old(self)._ghost_held@,
                self._ghost_priv@ == old(self)._ghost_priv@,
                self._ghost_commit@ == old(self)._ghost_commit@,
                self._ghost_closing@ == old(self)._ghost_closing@,
                0 <= i <= bids@.len(),
            decreases bids@.len() - i,
        {
            self.mark_block_unheld(bids[i]);
            i = i + 1;
        }
    }

    /// Whether `region` is the immutable (`ro`, index 1) partner of any open dual-arena group.
    fn is_immutable_arena(&self, region: u8) -> bool
        requires
            self.inv(),
    {
        let mut g: usize = 0;
        while g < self.workload.groups.len()
            invariant
                self.inv(),
                0 <= g,
            decreases self.workload.groups.keys_spec().len() - g,
        {
            let group = self.workload.groups.val_at(g);
            let mut c: usize = 0;
            while c < group.regions.len()
                invariant
                    0 <= c <= group.regions@.len(),
                decreases group.regions@.len() - c,
            {
                let regs = &group.regions[c];
                if regs.len() == 2 && regs[1] == region && regs[0] != region {
                    return true;
                }
                c = c + 1;
            }
            g = g + 1;
        }
        false
    }

    /// Computes the optional target arena tag attached to `Allocate`/`Migrate` upcalls emitted by
    /// `ledger` for `lessee`: `Some(first_arena)` whenever the ledger participates in a dual-arena
    /// split so the engine routes upcalls unambiguously between its per-ledger allocators, and
    /// `None` in single-ledger mode so wire tag 22 stays unchanged.
    fn upcall_arena(
        &self,
        ledger: LedgerId,
        lessee: QueueId,
        first_arena: Option<u32>,
    ) -> Option<u32>
        requires
            self.inv(),
    {
        if ledger.1 == LEDGER_MUTABLE {
            return first_arena;
        }
        if self.lease_find_tag(lessee, LEDGER_MUTABLE).is_some() {
            return first_arena;
        }
        if let Some(a) = first_arena {
            if a <= 255 && self.is_immutable_arena(a as u8) {
                return first_arena;
            }
        }
        None
    }

    /// The bytes of arena region `region`: its units, of its part bytes each (offsets are in one
    /// rank's part, shared by every rank of the group).
    pub(crate) fn arena_bytes(&self, region: u8) -> u64 {
        let r = region as usize;
        if r < self.topology.regions.len() {
            super::util::sat_mul_u64(self.topology.regions[r].units() as u64, self.topology.regions[r].part_bytes)
        } else {
            0
        }
    }

    /// Whether `request` is a shrinking `Request::SetTarget` whose requested byte ceiling is
    /// strictly below the region's current allocated byte capacity (the only `SetTarget` form
    /// that must wait for open allocator upcalls on that arena before admitting).
    pub fn is_shrinking_set_target(&self, request: &crate::storage::Request) -> bool
        requires
            self.inv(),
    {
        match request {
            crate::storage::Request::SetTarget { arena, bytes } => {
                if *arena > 255 || (*arena as usize) >= self.topology.regions.len() {
                    false
                } else {
                    *bytes < self.arena_bytes(*arena as u8)
                }
            }
            _ => false,
        }
    }

    /// Computes the exact arena conflict scope of `request` on `queue` for [`crate::PoolGate`]
    /// per-arena deferral and bypass decisions.
    ///
    /// Every [`crate::storage::Request`] variant is matched exhaustively so non-allocating or
    /// arena-scoped operations never silently fall back to [`crate::pool_gate::RequestArenas::All`]
    /// and collapse per-arena isolation during a concurrent shrinking `SetTarget` on another arena
    /// (for example `kv_ro` shrinking while `kv_rw` serves online `Grow`/`Import`/`Release` steps).
    pub fn request_arenas(
        &self,
        queue: QueueId,
        request: &crate::storage::Request,
    ) -> crate::pool_gate::RequestArenas
        requires
            self.inv(),
    {
        let client = queue.0;
        match request {
            crate::storage::Request::SetTarget { arena, .. }
            | crate::storage::Request::Lease { arena } => {
                let mut v: Vec<u32> = Vec::with_capacity(1);
                v.push(*arena);
                crate::pool_gate::RequestArenas::Only(v)
            }
            crate::storage::Request::Attach { group, .. } => match self.workload.groups_find(client, *group) {
                Some(gidx) => {
                    let mut v: Vec<u32> = Vec::with_capacity(1);
                    v.push(self.workload.groups.val_at(gidx).slots as u32);
                    crate::pool_gate::RequestArenas::Only(v)
                }
                None => crate::pool_gate::RequestArenas::All,
            },
            crate::storage::Request::Grow { group, items, .. } => {
                if self.workload.groups_find(client, *group).is_none() {
                    return crate::pool_gate::RequestArenas::All;
                }
                let mut arenas: Vec<u32> = Vec::new();
                let mut i: usize = 0;
                while i < items.len()
                    invariant
                        self.inv(),
                        0 <= i <= items@.len(),
                    decreases items@.len() - i,
                {
                    let reaches = &items[i].1;
                    let mut j: usize = 0;
                    while j < reaches.len()
                        invariant
                            self.inv(),
                            0 <= i < items@.len(),
                            reaches == &items@[i as int].1,
                            0 <= j <= reaches@.len(),
                        decreases reaches@.len() - j,
                    {
                        let class = reaches[j].0;
                        let r = match self.workload.region(client, *group, class) {
                            Ok(r) => r as u32,
                            Err(_) => return crate::pool_gate::RequestArenas::All,
                        };
                        let mut seen = false;
                        let mut k: usize = 0;
                        while k < arenas.len()
                            invariant
                                0 <= k <= arenas@.len(),
                            decreases arenas@.len() - k,
                        {
                            if arenas[k] == r {
                                seen = true;
                                break;
                            }
                            k = k + 1;
                        }
                        if !seen {
                            arenas.push(r);
                        }
                        j = j + 1;
                    }
                    i = i + 1;
                }
                crate::pool_gate::RequestArenas::Only(arenas)
            }
            crate::storage::Request::Import { owner, tables, .. } => {
                let group = match self.workload.owners_find(client, *owner) {
                    Some(oidx) => self.workload.owners.val_at(oidx).group,
                    None => return crate::pool_gate::RequestArenas::All,
                };
                let mut arenas: Vec<u32> = Vec::new();
                let mut i: usize = 0;
                while i < tables.len()
                    invariant
                        self.inv(),
                        0 <= i <= tables@.len(),
                    decreases tables@.len() - i,
                {
                    let class = tables[i].0;
                    let r = match self.workload.region(client, group, class) {
                        Ok(r) => r as u32,
                        Err(_) => return crate::pool_gate::RequestArenas::All,
                    };
                    let mut seen = false;
                    let mut k: usize = 0;
                    while k < arenas.len()
                        invariant
                            0 <= k <= arenas@.len(),
                        decreases arenas@.len() - k,
                    {
                        if arenas[k] == r {
                            seen = true;
                            break;
                        }
                        k = k + 1;
                    }
                    if !seen {
                        arenas.push(r);
                    }
                    i = i + 1;
                }
                crate::pool_gate::RequestArenas::Only(arenas)
            }
            crate::storage::Request::Pin { owner, class, .. }
            | crate::storage::Request::Commit { owner, class, .. } => {
                let group = match self.workload.owners_find(client, *owner) {
                    Some(oidx) => self.workload.owners.val_at(oidx).group,
                    None => return crate::pool_gate::RequestArenas::All,
                };
                if let Some(ro) = self.workload.immutable_region(client, group, *class) {
                    let mut v: Vec<u32> = Vec::with_capacity(1);
                    v.push(ro as u32);
                    crate::pool_gate::RequestArenas::Only(v)
                } else if let Ok(r) = self.workload.region(client, group, *class) {
                    let mut v: Vec<u32> = Vec::with_capacity(1);
                    v.push(r as u32);
                    crate::pool_gate::RequestArenas::Only(v)
                } else {
                    crate::pool_gate::RequestArenas::All
                }
            }
            crate::storage::Request::Clone { owner, class, .. }
            | crate::storage::Request::Load { owner, class, .. }
            | crate::storage::Request::Replicate { owner, class, .. } => {
                let group = match self.workload.owners_find(client, *owner) {
                    Some(oidx) => self.workload.owners.val_at(oidx).group,
                    None => return crate::pool_gate::RequestArenas::All,
                };
                match self.workload.region(client, group, *class) {
                    Ok(r) => {
                        let mut v: Vec<u32> = Vec::with_capacity(1);
                        v.push(r as u32);
                        crate::pool_gate::RequestArenas::Only(v)
                    }
                    Err(_) => crate::pool_gate::RequestArenas::All,
                }
            }
            crate::storage::Request::Store { group, keys, .. } => {
                if self.workload.groups_find(client, *group).is_none() {
                    return crate::pool_gate::RequestArenas::All;
                }
                let mut arenas: Vec<u32> = Vec::new();
                let mut i: usize = 0;
                while i < keys.len()
                    invariant
                        self.inv(),
                        0 <= i <= keys@.len(),
                    decreases keys@.len() - i,
                {
                    if let Some(cidx) = self.store.cache.find(&keys[i]) {
                        let class = self.store.cache.val_at(cidx).class;
                        let r_opt = if let Some(ro) =
                            self.workload.immutable_region(client, *group, class)
                        {
                            Some(ro as u32)
                        } else if let Ok(r) = self.workload.region(client, *group, class) {
                            Some(r as u32)
                        } else {
                            None
                        };
                        if let Some(r) = r_opt {
                            let mut seen = false;
                            let mut k: usize = 0;
                            while k < arenas.len()
                                invariant
                                    0 <= k <= arenas@.len(),
                                decreases arenas@.len() - k,
                            {
                                if arenas[k] == r {
                                    seen = true;
                                    break;
                                }
                                k = k + 1;
                            }
                            if !seen {
                                arenas.push(r);
                            }
                        }
                    }
                    i = i + 1;
                }
                crate::pool_gate::RequestArenas::Only(arenas)
            }
            crate::storage::Request::Release { owner, class, .. } => {
                let group = match self.workload.owners_find(client, *owner) {
                    Some(oidx) => self.workload.owners.val_at(oidx).group,
                    None => return crate::pool_gate::RequestArenas::Only(Vec::new()),
                };
                match self.workload.region(client, group, *class) {
                    Ok(r) => {
                        let mut v: Vec<u32> = Vec::with_capacity(1);
                        v.push(r as u32);
                        crate::pool_gate::RequestArenas::Only(v)
                    }
                    Err(_) => crate::pool_gate::RequestArenas::Only(Vec::new()),
                }
            }
            crate::storage::Request::Detach { owner, .. }
            | crate::storage::Request::Lend { owner, .. } => {
                let group = match self.workload.owners_find(client, *owner) {
                    Some(oidx) => self.workload.owners.val_at(oidx).group,
                    None => return crate::pool_gate::RequestArenas::Only(Vec::new()),
                };
                let gidx = match self.workload.groups_find(client, group) {
                    Some(i) => i,
                    None => return crate::pool_gate::RequestArenas::Only(Vec::new()),
                };
                let grp = self.workload.groups.val_at(gidx);
                let mut arenas: Vec<u32> = Vec::new();
                arenas.push(grp.slots as u32);
                let mut c: usize = 0;
                while c < grp.regions.len()
                    invariant
                        0 <= c <= grp.regions@.len(),
                    decreases grp.regions@.len() - c,
                {
                    if grp.regions[c].len() > 0 {
                        // Primary mutable region (`regions[c][0]` = `kv_rw`): preserves causal
                        // ordering behind `kv_rw` `Import`/`SetTarget` without conflicting with
                        // concurrent `kv_ro` (`regions[c][1]`) shrinks.
                        let r = grp.regions[c][0] as u32;
                        let mut seen = false;
                        let mut k: usize = 0;
                        while k < arenas.len()
                            invariant
                                0 <= k <= arenas@.len(),
                            decreases arenas@.len() - k,
                        {
                            if arenas[k] == r {
                                seen = true;
                                break;
                            }
                            k = k + 1;
                        }
                        if !seen {
                            arenas.push(r);
                        }
                    }
                    c = c + 1;
                }
                crate::pool_gate::RequestArenas::Only(arenas)
            }
            // Non-allocating completion, host-only, and metadata requests never allocate device
            // KV/slot pages or raise any arena extent; per-owner causality against deferred
            // requests is enforced independently by `PoolGate::owners_conflict`.
            crate::storage::Request::Finish { .. }
            | crate::storage::Request::Save { .. }
            | crate::storage::Request::Restore { .. }
            | crate::storage::Request::Prefetch { .. }
            | crate::storage::Request::EvictHost { .. }
            | crate::storage::Request::List
            | crate::storage::Request::Owners
            | crate::storage::Request::Take { .. }
            | crate::storage::Request::SwapOut { .. }
            | crate::storage::Request::Admission { .. }
            | crate::storage::Request::Seal { .. } => {
                crate::pool_gate::RequestArenas::Only(Vec::new())
            }
            crate::storage::Request::Evict { .. }
            | crate::storage::Request::Reply { .. }
            | crate::storage::Request::Moved { .. }
            | crate::storage::Request::Instance => crate::pool_gate::RequestArenas::All,
        }
    }

    /// Removes page set `set` from `self.paging.placing`, transferring its block references into `ghost_held`.
    ///
    /// Its proof runs in a prover instance of its own: it re-establishes the reference counts of
    /// every block after one placement leaves, which the shared instance's context of the pool's
    /// other state otherwise outweighs.
    #[verifier::spinoff_prover]
    pub(crate) fn placing_remove(&mut self, set: u64) -> (res: Option<Placing>)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            match res {
                Some(p) => forall|b: BlockId| #[trigger] held_at(final(self)._ghost_held@, b)
                    == held_at(old(self)._ghost_held@, b) + placing_refs(p, b),
                None => final(self)._ghost_held@ == old(self)._ghost_held@,
            },
            final(self)._ghost_priv@ == old(self)._ghost_priv@,
            final(self)._ghost_commit@ == old(self)._ghost_commit@,
            keeps_outputs(*old(self), *final(self)),
            final(self).workload.now == old(self).workload.now,
            final(self).topology.regions@ == old(self).topology.regions@,
            final(self).workload.groups == old(self).workload.groups,
            final(self).workload.owners == old(self).workload.owners,
            final(self).workload.copies == old(self).workload.copies,
            final(self).topology.sessions == old(self).topology.sessions,
            final(self).handoffs.imports == old(self).handoffs.imports,
            final(self).handoffs.borrows == old(self).handoffs.borrows,
            final(self).store.blocks@ == old(self).store.blocks@,
            final(self).paging.placing.map_view() =~= old(self).paging.placing.map_view().remove(set),
            match res {
                Some(p) => old(self).paging.placing.dom_spec().contains(set)
                    && old(self).paging.placing.map_view()[set] == p
                    && super::task_is_placing(old(self).paging.placing, (p.queue, p.request)),
                None => !old(self).paging.placing.dom_spec().contains(set),
            },
            forall|t: (QueueId, RequestId)|
                #[trigger] super::task_is_placing(final(self).paging.placing, t)
                    ==> super::task_is_placing(old(self).paging.placing, t),
    {
        let ghost pre_placing = self.paging.placing.vals_spec();
        let ghost pre_gh = self._ghost_held@;
        let res = self.paging.placing.remove(&set);
        proof {
            reveal(crate::collections::dense_remove_vals_spec);
            if res.is_some() {
                let p = res.unwrap();
                let idx = choose|idx: int|
                    0 <= idx < pre_placing.len()
                    && old(self).paging.placing.keys_spec()[idx] == set
                    && pre_placing[idx] == p
                    && self.paging.placing.vals_spec() =~= if idx == pre_placing.len() - 1 {
                        pre_placing.drop_last()
                    } else {
                        pre_placing.update(idx, pre_placing.last()).drop_last()
                    };
                self._ghost_held = Ghost(held_map_add(pre_gh, |b: BlockId| placing_refs(p, b)));
                assert forall|b: BlockId| #[trigger] block_refs_ok_fields(
                    self.store.blocks@,
                    self._ghost_held@,
                    self.store.cache.vals_spec(),
                    self.workload.owners.vals_spec(),
                    self.workload.groups.vals_spec(),
                    self.store.holds.vals_spec(),
                    self.handoffs.borrows.vals_spec(),
                    self.paging.placing.vals_spec(),
                    self.workload.copies.vals_spec(),
                    self.handoffs.imported_sources.vals_spec(),
                    b,
                ) by {
                    assert(block_refs_ok_fields(
                        self.store.blocks@,
                        pre_gh,
                        self.store.cache.vals_spec(),
                        self.workload.owners.vals_spec(),
                        self.workload.groups.vals_spec(),
                        self.store.holds.vals_spec(),
                        self.handoffs.borrows.vals_spec(),
                        pre_placing,
                        self.workload.copies.vals_spec(),
                        self.handoffs.imported_sources.vals_spec(),
                        b,
                    ));
                    lemma_seq_sum_swap_remove(pre_placing, idx, f_placing_refs(b));
                };
                assert(super::task_is_placing(old(self).paging.placing, (p.queue, p.request))) by {
                    assert(pre_placing[idx] == p);
                };
                assert forall|t: (QueueId, RequestId)|
                    #[trigger] super::task_is_placing(self.paging.placing, t)
                implies super::task_is_placing(old(self).paging.placing, t) by {
                    let j = choose|j: int|
                        0 <= j < self.paging.placing.vals_spec().len()
                            && self.paging.placing.vals_spec()[j].queue == t.0
                            && self.paging.placing.vals_spec()[j].request == t.1;
                    if idx == pre_placing.len() - 1 {
                        assert(pre_placing[j] == self.paging.placing.vals_spec()[j]);
                    } else if j == idx {
                        assert(pre_placing[pre_placing.len() - 1] == self.paging.placing.vals_spec()[j]);
                    } else {
                        assert(pre_placing[j] == self.paging.placing.vals_spec()[j]);
                    }
                };
                assert forall|b: BlockId| #[trigger] held_at(self._ghost_priv@, b) <= held_at(self._ghost_held@, b)
                    && held_at(self._ghost_commit@, b) <= held_at(self._ghost_held@, b)
                by {
                    assert(block_roles_ok_fields(
                        self.store.cache.vals_spec(),
                        self.workload.owners.vals_spec(),
                        self.workload.groups.vals_spec(),
                        self.store.holds.vals_spec(),
                        self.workload.copies.vals_spec(),
                        self.handoffs.imported_sources.vals_spec(),
                        pre_gh,
                        self._ghost_priv@,
                        self._ghost_commit@,
                        b,
                    ));
                };
                lemma_roles_ok_ghost_held_monotone(
                    self.store.cache.vals_spec(),
                    self.workload.owners.vals_spec(),
                    self.workload.groups.vals_spec(),
                    self.store.holds.vals_spec(),
                    self.workload.copies.vals_spec(),
                    self.handoffs.imported_sources.vals_spec(),
                    pre_gh,
                    self._ghost_held@,
                    self._ghost_priv@,
                    self._ghost_commit@,
                );
            }
        }
        res
    }

    /// Inserts a fresh page set `set` into `self.paging.placing` (key not present), consuming its block
    /// references from `ghost_held` without modifying any other table or `blocks`.
    fn placing_insert_fresh(&mut self, set: u64, placing: Placing)
        requires
            old(self).inv(),
            !old(self).paging.placing.dom_spec().contains(set),
            forall|b: BlockId| #[trigger] held_at(old(self)._ghost_held@, b) >= placing_refs(placing, b),
            forall|b: BlockId| #[trigger] held_at(old(self)._ghost_priv@, b) + placing_refs(placing, b)
                <= held_at(old(self)._ghost_held@, b),
            forall|b: BlockId| #[trigger] held_at(old(self)._ghost_commit@, b) + placing_refs(placing, b)
                <= held_at(old(self)._ghost_held@, b),
        ensures
            final(self).inv(),
            forall|b: BlockId| #[trigger] held_at(final(self)._ghost_held@, b) + placing_refs(placing, b)
                == held_at(old(self)._ghost_held@, b),
            final(self)._ghost_priv@ == old(self)._ghost_priv@,
            final(self)._ghost_commit@ == old(self)._ghost_commit@,
            keeps_outputs(*old(self), *final(self)),
            final(self).workload.now == old(self).workload.now,
            final(self).topology.regions@ == old(self).topology.regions@,
            final(self).workload.groups == old(self).workload.groups,
            final(self).workload.copies == old(self).workload.copies,
            final(self).topology.sessions == old(self).topology.sessions,
            final(self).handoffs.imports == old(self).handoffs.imports,
            final(self).handoffs.imported_sources == old(self).handoffs.imported_sources,
            final(self).workload.owners == old(self).workload.owners,
            final(self).store.cache == old(self).store.cache,
            final(self).topology.classes == old(self).topology.classes,
            final(self).handoffs.borrows == old(self).handoffs.borrows,
            final(self).store.blocks@ == old(self).store.blocks@,
            forall|t: (QueueId, RequestId)|
                t != (placing.queue, placing.request) ==>
                    #[trigger] super::task_is_placing(final(self).paging.placing, t)
                        == super::task_is_placing(old(self).paging.placing, t),
    {
        let ghost pre_placing = self.paging.placing.vals_spec();
        let ghost pre_gh = self._ghost_held@;
        let ghost ins_p = placing;
        let _ = self.paging.placing.insert(set, placing);
        proof {
            reveal(crate::collections::dense_insert_vals_spec);
            assert(self.paging.placing.vals_spec() =~= pre_placing.push(ins_p));
            assert forall|t: (QueueId, RequestId)|
                t != (ins_p.queue, ins_p.request)
            implies #[trigger] super::task_is_placing(self.paging.placing, t)
                == super::task_is_placing(old(self).paging.placing, t) by {
                if super::task_is_placing(self.paging.placing, t) {
                    let j = choose|j: int|
                        0 <= j < self.paging.placing.vals_spec().len()
                            && self.paging.placing.vals_spec()[j].queue == t.0
                            && self.paging.placing.vals_spec()[j].request == t.1;
                    assert(j < pre_placing.len());
                    assert(pre_placing[j] == self.paging.placing.vals_spec()[j]);
                }
                if super::task_is_placing(old(self).paging.placing, t) {
                    let j = choose|j: int|
                        0 <= j < pre_placing.len()
                            && pre_placing[j].queue == t.0
                            && pre_placing[j].request == t.1;
                    assert(self.paging.placing.vals_spec()[j] == pre_placing[j]);
                }
            };
            self._ghost_held = Ghost(held_map_sub(pre_gh, |b: BlockId| placing_refs(ins_p, b)));
            assert forall|b: BlockId| #[trigger] block_refs_ok_fields(
                self.store.blocks@,
                self._ghost_held@,
                self.store.cache.vals_spec(),
                self.workload.owners.vals_spec(),
                self.workload.groups.vals_spec(),
                self.store.holds.vals_spec(),
                self.handoffs.borrows.vals_spec(),
                self.paging.placing.vals_spec(),
                self.workload.copies.vals_spec(),
                self.handoffs.imported_sources.vals_spec(),
                b,
            ) by {
                assert(block_refs_ok_fields(
                    self.store.blocks@,
                    pre_gh,
                    self.store.cache.vals_spec(),
                    self.workload.owners.vals_spec(),
                    self.workload.groups.vals_spec(),
                    self.store.holds.vals_spec(),
                    self.handoffs.borrows.vals_spec(),
                    pre_placing,
                    self.workload.copies.vals_spec(),
                    self.handoffs.imported_sources.vals_spec(),
                    b,
                ));
                lemma_seq_sum_push(pre_placing, ins_p, f_placing_refs(b));
            };
            lemma_roles_ok_ghost_held_monotone(
                self.store.cache.vals_spec(),
                self.workload.owners.vals_spec(),
                self.workload.groups.vals_spec(),
                self.store.holds.vals_spec(),
                self.workload.copies.vals_spec(),
                self.handoffs.imported_sources.vals_spec(),
                pre_gh,
                self._ghost_held@,
                self._ghost_priv@,
                self._ghost_commit@,
            );
        }
    }

    /// Inserts page set `set` into `self.paging.placing`, reclaiming any displaced prior entry's blocks
    /// so `set` wraparound never leaks references.
    fn placing_insert(&mut self, set: u64, placing: Placing)
        requires
            old(self).inv(),
            forall|b: BlockId| #[trigger] held_at(old(self)._ghost_held@, b) >= placing_refs(placing, b),
            forall|b: BlockId| #[trigger] held_at(old(self)._ghost_priv@, b) + placing_refs(placing, b)
                <= held_at(old(self)._ghost_held@, b),
            forall|b: BlockId| #[trigger] held_at(old(self)._ghost_commit@, b) + placing_refs(placing, b)
                <= held_at(old(self)._ghost_held@, b),
        ensures
            final(self).inv(),
            forall|b: BlockId| #[trigger] held_at(final(self)._ghost_held@, b) + placing_refs(placing, b)
                == held_at(old(self)._ghost_held@, b),
            final(self)._ghost_priv@ == old(self)._ghost_priv@,
            final(self)._ghost_commit@ == old(self)._ghost_commit@,
            keeps_outputs(*old(self), *final(self)),
            final(self).workload.now == old(self).workload.now,
            final(self).topology.regions@.len() == old(self).topology.regions@.len(),
            final(self).workload.groups == old(self).workload.groups,
            final(self).workload.copies == old(self).workload.copies,
    {
        let ghost pre_placing = self.paging.placing.vals_spec();
        let ghost pre_gh = self._ghost_held@;
        let ghost pre_gp = self._ghost_priv@;
        let ghost pre_gc = self._ghost_commit@;
        let ghost ins_p = placing;
        let prev = self.paging.placing.insert(set, placing);
        proof {
            reveal(crate::collections::dense_insert_vals_spec);
        }
        match prev {
            None => {
                proof {
                    self._ghost_held = Ghost(held_map_sub(pre_gh, |b: BlockId| placing_refs(ins_p, b)));
                    assert forall|b: BlockId| #[trigger] block_refs_ok_fields(
                        self.store.blocks@,
                        self._ghost_held@,
                        self.store.cache.vals_spec(),
                        self.workload.owners.vals_spec(),
                        self.workload.groups.vals_spec(),
                        self.store.holds.vals_spec(),
                        self.handoffs.borrows.vals_spec(),
                        self.paging.placing.vals_spec(),
                        self.workload.copies.vals_spec(),
                        self.handoffs.imported_sources.vals_spec(),
                        b,
                    ) by {
                        assert(block_refs_ok_fields(
                            self.store.blocks@,
                            pre_gh,
                            self.store.cache.vals_spec(),
                            self.workload.owners.vals_spec(),
                            self.workload.groups.vals_spec(),
                            self.store.holds.vals_spec(),
                            self.handoffs.borrows.vals_spec(),
                            pre_placing,
                            self.workload.copies.vals_spec(),
                            self.handoffs.imported_sources.vals_spec(),
                            b,
                        ));
                        lemma_seq_sum_push(pre_placing, ins_p, f_placing_refs(b));
                    };
                    lemma_roles_ok_ghost_held_monotone(
                        self.store.cache.vals_spec(),
                        self.workload.owners.vals_spec(),
                        self.workload.groups.vals_spec(),
                        self.store.holds.vals_spec(),
                        self.workload.copies.vals_spec(),
                        self.handoffs.imported_sources.vals_spec(),
                        pre_gh,
                        self._ghost_held@,
                        self._ghost_priv@,
                        self._ghost_commit@,
                    );
                }
            }
            Some(old_p) => {
                proof {
                    let idx = choose|idx: int|
                        0 <= idx < pre_placing.len()
                        && old(self).paging.placing.keys_spec()[idx] == set
                        && pre_placing[idx] == old_p
                        && self.paging.placing.vals_spec() =~= pre_placing.update(idx, ins_p);
                    let sub_gh = held_map_sub(pre_gh, |b: BlockId| placing_refs(ins_p, b));
                    self._ghost_held = Ghost(held_map_add(sub_gh, |b: BlockId| placing_refs(old_p, b)));
                    assert forall|b: BlockId| #[trigger] block_refs_ok_fields(
                        self.store.blocks@,
                        self._ghost_held@,
                        self.store.cache.vals_spec(),
                        self.workload.owners.vals_spec(),
                        self.workload.groups.vals_spec(),
                        self.store.holds.vals_spec(),
                        self.handoffs.borrows.vals_spec(),
                        self.paging.placing.vals_spec(),
                        self.workload.copies.vals_spec(),
                        self.handoffs.imported_sources.vals_spec(),
                        b,
                    ) by {
                        assert(block_refs_ok_fields(
                            self.store.blocks@,
                            pre_gh,
                            self.store.cache.vals_spec(),
                            self.workload.owners.vals_spec(),
                            self.workload.groups.vals_spec(),
                            self.store.holds.vals_spec(),
                            self.handoffs.borrows.vals_spec(),
                            pre_placing,
                            self.workload.copies.vals_spec(),
                            self.handoffs.imported_sources.vals_spec(),
                            b,
                        ));
                        lemma_seq_sum_update(pre_placing, idx, ins_p, f_placing_refs(b));
                    };
                    lemma_roles_ok_ghost_held_monotone(
                        self.store.cache.vals_spec(),
                        self.workload.owners.vals_spec(),
                        self.workload.groups.vals_spec(),
                        self.store.holds.vals_spec(),
                        self.workload.copies.vals_spec(),
                        self.handoffs.imported_sources.vals_spec(),
                        pre_gh,
                        self._ghost_held@,
                        self._ghost_priv@,
                        self._ghost_commit@,
                    );
                }
                let ghost after_ins = self._ghost_held@;
                let mut k: usize = 0;
                while k < old_p.blocks.len()
                    invariant
                        self.inv(),
                        keeps_outputs(*old(self), *self),
                        self.workload.now == old(self).workload.now,
                        self.topology.regions@.len() == old(self).topology.regions@.len(),
                        self.workload.groups == old(self).workload.groups,
                        self.workload.copies == old(self).workload.copies,
                        self._ghost_priv@ == pre_gp,
                        self._ghost_commit@ == pre_gc,
                        0 <= k <= old_p.blocks@.len(),
                        forall|b: BlockId| #[trigger] held_at(pre_gh, b) >= placing_refs(ins_p, b),
                        forall|b: BlockId| #[trigger] held_at(pre_gp, b) + placing_refs(ins_p, b)
                            <= held_at(pre_gh, b),
                        forall|b: BlockId| #[trigger] held_at(pre_gc, b) + placing_refs(ins_p, b)
                            <= held_at(pre_gh, b),
                        forall|b: BlockId| #[trigger] held_at(after_ins, b) + placing_refs(ins_p, b)
                            == held_at(pre_gh, b) + placing_refs(old_p, b),
                        forall|b: BlockId| #[trigger] held_at(self._ghost_held@, b)
                            + seq_sum(old_p.blocks@.subrange(0, k as int), f_placing_block_refs(b))
                            == held_at(after_ins, b),
                    decreases old_p.blocks@.len() - k,
                {
                    let bid = old_p.blocks[k].0;
                    proof {
                        assert(old_p.blocks@ =~= old_p.blocks@.subrange(0, k as int)
                            + old_p.blocks@.subrange(k as int, old_p.blocks@.len() as int));
                        lemma_seq_sum_concat(
                            old_p.blocks@.subrange(0, k as int),
                            old_p.blocks@.subrange(k as int, old_p.blocks@.len() as int),
                            f_placing_block_refs(bid),
                        );
                        lemma_placing_blocks_suffix_step(old_p.blocks@, k as int);
                        assert(held_at(pre_gh, bid) >= placing_refs(ins_p, bid));
                        assert(held_at(self._ghost_held@, bid) >= 1);
                    }
                    self.reclaim(bid);
                    proof {
                        assert(old_p.blocks@.subrange(0, k + 1).drop_last()
                            =~= old_p.blocks@.subrange(0, k as int));
                        assert(old_p.blocks@.subrange(0, k + 1).last() == old_p.blocks@[k as int]);
                        assert forall|b: BlockId| #[trigger] held_at(self._ghost_held@, b)
                            + seq_sum(old_p.blocks@.subrange(0, k + 1), f_placing_block_refs(b))
                            == held_at(after_ins, b)
                        by {
                            lemma_seq_sum_push(
                                old_p.blocks@.subrange(0, k as int),
                                old_p.blocks@[k as int],
                                f_placing_block_refs(b),
                            );
                        };
                    }
                    k = k + 1;
                }
                proof {
                    assert(old_p.blocks@.subrange(0, old_p.blocks@.len() as int) =~= old_p.blocks@);
                }
            }
        }
    }

    /// Gives `input` to the ledger named `queue` and drains it: what leaves for the backend is
    /// queued, and what concerns the pool's records is returned. Nothing when `queue` names no
    /// ledger.
    pub(crate) fn ledger_take(&mut self, queue: LedgerId, input: arena::Input) -> (effects: Vec<Effect>)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self)._ghost_held@ == old(self)._ghost_held@,
            final(self)._ghost_priv@ == old(self)._ghost_priv@,
            final(self)._ghost_commit@ == old(self)._ghost_commit@,
            keeps_outputs(*old(self), *final(self)),
            final(self).workload.now == old(self).workload.now,
            final(self).topology.regions@ == old(self).topology.regions@,
            final(self).workload.groups == old(self).workload.groups,
            final(self).workload.copies == old(self).workload.copies,
            final(self).topology.sessions == old(self).topology.sessions,
            final(self).handoffs.imports == old(self).handoffs.imports,
            final(self).handoffs.imported_sources == old(self).handoffs.imported_sources,
            final(self).workload.owners == old(self).workload.owners,
            final(self).store.cache == old(self).store.cache,
            final(self).topology.classes == old(self).topology.classes,
            final(self).topology.trial == old(self).topology.trial,
            final(self).handoffs.borrows == old(self).handoffs.borrows,
            final(self).handoffs.lends == old(self).handoffs.lends,
            final(self).paging.placing == old(self).paging.placing,
            final(self).store.blocks@ == old(self).store.blocks@,
    {
        let may_free_held = !matches!(input, arena::Input::Answered(_))
            && !matches!(&input, arena::Input::Finished(f) if !f.ok());
        let may_end_flight = matches!(&input, arena::Input::Finished(_));
        let ghost pre_ledgers_map = self.paging.ledgers;
        let ghost pre_ledgers = self.paging.ledgers.map_view();
        match self.paging.take_ledger_outputs(queue, input) {
            Some((lessee, first_arena, outputs)) => {
                if may_end_flight && self.paging.held_ends.len() > 0 {
                    self.read_sets.held_ends_recheck = true;
                }
                proof {
                    super::lemma_extents_unheld_sound_monotone_ledgers(
                        pre_ledgers,
                        self.paging.ledgers.map_view(),
                        self.paging.places.map_view(),
                        self.store.blocks@,
                        self.store.cache.vals_spec(),
                        self.handoffs.imported_by_block.dom_spec(),
                    );
                    if self.read_sets.held_ends_recheck || self.paging.held_ends@.len() == 0 {
                        reveal(super::read_sets_inv_fields);
                        reveal(super::held_ends_sound);
                    } else {
                        assert(!may_end_flight);
                        super::lemma_held_ends_sound_ledgers_preserved(
                            self.store.blocks,
                            self.workload.copies,
                            self.handoffs.borrows,
                            self.paging.held_ends,
                            pre_ledgers_map,
                            self.paging.ledgers,
                            self.handoffs.imported_sources,
                            self.read_sets,
                        );
                    }
                }
                self.drain_ledger_outputs(queue, lessee, first_arena, outputs, may_free_held)
            }
            None => Vec::new(),
        }
    }

    /// Flushes any due retirements on ledger `queue` without advancing its `completed` words or
    /// triggering a step-end `Migrate`, draining and forwarding resulting outputs (`S9-006`).
    pub(crate) fn ledger_flush_retired(&mut self, queue: LedgerId) -> (effects: Vec<Effect>)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self)._ghost_held@ == old(self)._ghost_held@,
            final(self)._ghost_priv@ == old(self)._ghost_priv@,
            final(self)._ghost_commit@ == old(self)._ghost_commit@,
            keeps_outputs(*old(self), *final(self)),
            final(self).workload.now == old(self).workload.now,
            final(self).topology.regions@ == old(self).topology.regions@,
            final(self).workload.groups == old(self).workload.groups,
            final(self).workload.copies == old(self).workload.copies,
            final(self).topology.sessions == old(self).topology.sessions,
            final(self).handoffs.imports == old(self).handoffs.imports,
            final(self).handoffs.imported_sources == old(self).handoffs.imported_sources,
            final(self).workload.owners == old(self).workload.owners,
            final(self).store.cache == old(self).store.cache,
            final(self).topology.classes == old(self).topology.classes,
            final(self).topology.trial == old(self).topology.trial,
            final(self).handoffs.borrows == old(self).handoffs.borrows,
            final(self).paging.placing == old(self).paging.placing,
            final(self).store.blocks@ == old(self).store.blocks@,
    {
        let ghost pre_ledgers_map = self.paging.ledgers;
        let ghost pre_ledgers = self.paging.ledgers.map_view();
        match self.paging.flush_ledger_outputs(queue) {
            Some((lessee, first_arena, outputs)) => {
                proof {
                    super::lemma_extents_unheld_sound_monotone_ledgers(
                        pre_ledgers,
                        self.paging.ledgers.map_view(),
                        self.paging.places.map_view(),
                        self.store.blocks@,
                        self.store.cache.vals_spec(),
                        self.handoffs.imported_by_block.dom_spec(),
                    );
                    super::lemma_held_ends_sound_ledgers_preserved(
                        self.store.blocks,
                        self.workload.copies,
                        self.handoffs.borrows,
                        self.paging.held_ends,
                        pre_ledgers_map,
                        self.paging.ledgers,
                        self.handoffs.imported_sources,
                        self.read_sets,
                    );
                }
                self.drain_ledger_outputs(queue, lessee, first_arena, outputs, true)
            }
            None => Vec::new(),
        }
    }

    /// Flushes all dirty ledgers after rolling back a short placement, capturing `target`'s
    /// `Deallocate` pages into `rollback_pages` so they leave atomically inside
    /// `Completion::Shortage` instead of splitting into an isolated `Output::Freed`.
    fn flush_rollback_pages(&mut self, target: Option<QueueId>, rollback_pages: &mut Vec<Page>)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self)._ghost_held@ == old(self)._ghost_held@,
            final(self)._ghost_priv@ == old(self)._ghost_priv@,
            final(self)._ghost_commit@ == old(self)._ghost_commit@,
            keeps_outputs(*old(self), *final(self)),
            final(self).workload.now == old(self).workload.now,
            final(self).topology.regions@ == old(self).topology.regions@,
            final(self).workload.groups == old(self).workload.groups,
            final(self).workload.copies == old(self).workload.copies,
            final(self).topology.sessions == old(self).topology.sessions,
            final(self).handoffs.imports == old(self).handoffs.imports,
            final(self).handoffs.imported_sources == old(self).handoffs.imported_sources,
            final(self).workload.owners == old(self).workload.owners,
            final(self).store.cache == old(self).store.cache,
            final(self).handoffs.borrows == old(self).handoffs.borrows,
            final(self).paging.placing == old(self).paging.placing,
            final(self).store.blocks@ == old(self).store.blocks@,
    {
        proof {
            reveal(super::dirty_ledgers_wf);
        }
        if self.paging.dirty_ledgers.len() == 0 {
            return;
        }
        let mut dirty: Vec<LedgerId> = Vec::with_capacity(self.paging.dirty_ledgers.len());
        let mut i: usize = 0;
        while i < self.paging.dirty_ledgers.len()
            invariant
                self.inv(),
                self.paging.dirty_ledgers.wf(),
                0 <= i <= self.paging.dirty_ledgers.keys_spec().len(),
            decreases self.paging.dirty_ledgers.keys_spec().len() - i,
        {
            dirty.push(*self.paging.dirty_ledgers.key_at(i));
            i = i + 1;
        }
        self.paging.dirty_ledgers = DenseMap::new();
        let mut k: usize = 0;
        while k < dirty.len()
            invariant
                self.inv(),
                self._ghost_held@ == old(self)._ghost_held@,
                self._ghost_priv@ == old(self)._ghost_priv@,
                self._ghost_commit@ == old(self)._ghost_commit@,
                keeps_outputs(*old(self), *self),
                self.workload.now == old(self).workload.now,
                self.topology.regions@ == old(self).topology.regions@,
                self.workload.groups == old(self).workload.groups,
                self.workload.copies == old(self).workload.copies,
                self.topology.sessions == old(self).topology.sessions,
                self.handoffs.imports == old(self).handoffs.imports,
                self.handoffs.imported_sources == old(self).handoffs.imported_sources,
                self.workload.owners == old(self).workload.owners,
                self.store.cache == old(self).store.cache,
                self.handoffs.borrows == old(self).handoffs.borrows,
                self.paging.placing == old(self).paging.placing,
                self.store.blocks@ == old(self).store.blocks@,
                0 <= k <= dirty@.len(),
            decreases dirty@.len() - k,
        {
            let queue = dirty[k];
            let ghost pre_ledgers_map = self.paging.ledgers;
            let ghost pre_ledgers = self.paging.ledgers.map_view();
            if let Some((lessee, first_arena, mut outputs)) = self.paging.flush_ledger_outputs(queue) {
                proof {
                    super::lemma_extents_unheld_sound_monotone_ledgers(
                        pre_ledgers,
                        self.paging.ledgers.map_view(),
                        self.paging.places.map_view(),
                        self.store.blocks@,
                        self.store.cache.vals_spec(),
                        self.handoffs.imported_by_block.dom_spec(),
                    );
                    super::lemma_held_ends_sound_ledgers_preserved(
                        self.store.blocks,
                        self.workload.copies,
                        self.handoffs.borrows,
                        self.paging.held_ends,
                        pre_ledgers_map,
                        self.paging.ledgers,
                        self.handoffs.imported_sources,
                        self.read_sets,
                    );
                }
                let tag_arena = self.upcall_arena(queue, lessee, first_arena);
                let mut forward: Vec<Output> = Vec::new();
                super::util::vec_reverse(&mut outputs);
                while outputs.len() > 0
                    invariant
                        self.topology.sessions.wf(),
                    decreases outputs@.len(),
                {
                    let item = match outputs.pop() {
                        Some(o) => o,
                        None => break,
                    };
                    match item {
                        arena::Output::Allocate(q) => forward.push(Output::Allocate(q.with_arena(tag_arena))),
                        arena::Output::Migrate(q) => forward.push(Output::Migrate(q.with_arena(tag_arena))),
                        arena::Output::Move(m) => forward.push(Output::Move(m)),
                        arena::Output::Deallocate(d) => {
                            let (pages, mover) = d.into_parts();
                            match mover {
                                Some(prev) => {
                                    if (prev.0 != lessee.0 || prev.1 != lessee.1)
                                        && self.topology.sessions_find(prev.0).is_some()
                                    {
                                        forward.push(Output::Freed { queue: prev, pages });
                                    }
                                }
                                None => {
                                    let collect = match target {
                                        Some(t) => lessee.0 == t.0 && lessee.1 == t.1,
                                        None => false,
                                    };
                                    if collect {
                                        let mut pi: usize = 0;
                                        while pi < pages.len()
                                            invariant
                                                0 <= pi <= pages@.len(),
                                            decreases pages@.len() - pi,
                                        {
                                            rollback_pages.push(pages[pi]);
                                            pi = pi + 1;
                                        }
                                    } else if self.topology.sessions_find(lessee.0).is_some() {
                                        forward.push(Output::Freed { queue: lessee, pages });
                                    }
                                }
                            }
                        }
                        arena::Output::Refused(r) => {
                            forward.push(Output::Refused { queue: lessee, count: r.count() })
                        }
                        arena::Output::Fixed(f) => {
                            let (pages, fixed) = f.into_parts();
                            forward.push(Output::Fixed { queue: lessee, pages, fixed });
                        }
                        arena::Output::Place(_)
                        | arena::Output::Repointed(_)
                        | arena::Output::ExternalEnded(_)
                        | arena::Output::Shortage(_)
                        | arena::Output::Unpublished(_) => {}
                    }
                }
                self.ask(forward);
                if let Some(lidx) = self.paging.ledger_find(queue) {
                    let cur_lessee = self.paging.ledgers.val_at(lidx).lessee();
                    if self.topology.sessions_find(cur_lessee.0).is_none()
                        && self.paging.ledgers.val_at(lidx).holds_nothing()
                        && !self.mapped_by_open(lidx, None)
                    {
                        let ghost pre_rm_ledgers = self.paging.ledgers.map_view();
                        let _ = self.paging.ledgers.remove(&queue);
                        if self.paging.held_ends.len() > 0 {
                            self.read_sets.held_ends_recheck = true;
                        }
                        proof {
                            reveal(super::dirty_ledgers_wf);
                            reveal(super::read_sets_inv_fields);
                            reveal(super::held_ends_sound);
                            assert forall|q2: LedgerId|
                                #[trigger] self.paging.ledgers.dom_spec().contains(q2)
                                implies self.paging.ledgers.map_view()[q2].wf()
                                    && self.paging.ledgers.map_view()[q2].spec_ledger() == q2 by {
                                assert(pre_rm_ledgers.dom().contains(q2));
                            };
                            super::lemma_extents_unheld_sound_monotone_ledgers(
                                pre_rm_ledgers,
                                self.paging.ledgers.map_view(),
                                self.paging.places.map_view(),
                                self.store.blocks@,
                                self.store.cache.vals_spec(),
                                self.handoffs.imported_by_block.dom_spec(),
                            );
                        }
                        let _ = self.paging.dirty_ledgers.remove(&queue);
                    }
                }
            }
            k = k + 1;
        }
    }

    /// Translates `outputs` drained from ledger `queue` into backend [`Output`]s (queued via
    /// [`Self::ask`]) and internal pool [`Effect`]s in original FIFO order in O(N) time.
    ///
    /// `may_free_held` is `false` for [`arena::Input::Answered`] and failed moves
    /// (`arena::Input::Finished` with `!ok`): per `emitted_one`, neither releases pre-step held
    /// bytes (each only returns unused tentative offsets from its own allocation answer or failed
    /// move destination). For sessions supporting [`crate::storage::UNDONE`], those unused offsets
    /// leave as unsolicited [`Completion::Undone`] completions (`RequestId(0)`) on
    /// `outbox.completions` strictly ahead of any ensuing [`Completion::Shortage`] or `Migrate`
    /// upcall, restoring pre-upcall free offsets in exact causal order without releasing held
    /// capacity or triggering `Effect::Freed` / `Input::WakeShortage`. Legacy sessions fall back
    /// to [`Output::Freed`].
    fn drain_ledger_outputs(
        &mut self,
        queue: LedgerId,
        lessee: QueueId,
        first_arena: Option<u32>,
        mut outputs: Vec<arena::Output>,
        may_free_held: bool,
    ) -> (effects: Vec<Effect>)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self)._ghost_held@ == old(self)._ghost_held@,
            final(self)._ghost_priv@ == old(self)._ghost_priv@,
            final(self)._ghost_commit@ == old(self)._ghost_commit@,
            keeps_outputs(*old(self), *final(self)),
            (!may_free_held && old(self).topology.undone_sessions@.contains(lessee.0)) ==>
                forall|j: int| old(self).outbox.asked@.len() <= j < final(self).outbox.asked@.len() ==>
                    match #[trigger] final(self).outbox.asked@[j] {
                        Output::Freed { queue: q, .. } => q != lessee,
                        _ => true,
                    },
            final(self).workload.now == old(self).workload.now,
            final(self).topology.regions@ == old(self).topology.regions@,
            final(self).workload.groups == old(self).workload.groups,
            final(self).workload.copies == old(self).workload.copies,
            final(self).topology.sessions == old(self).topology.sessions,
            final(self).handoffs.imports == old(self).handoffs.imports,
            final(self).handoffs.imported_sources == old(self).handoffs.imported_sources,
            final(self).workload.owners == old(self).workload.owners,
            final(self).store.cache == old(self).store.cache,
            final(self).topology.classes == old(self).topology.classes,
            final(self).topology.trial == old(self).topology.trial,
            final(self).handoffs.borrows == old(self).handoffs.borrows,
            final(self).handoffs.lends == old(self).handoffs.lends,
            final(self).paging.placing == old(self).paging.placing,
            final(self).store.blocks@ == old(self).store.blocks@,
    {
        let mut effects: Vec<Effect> = Vec::new();
        let tag_arena = self.upcall_arena(queue, lessee, first_arena);
        let emit_undone = !may_free_held && self.topology.undone_supported(lessee.0);
        let mut forward: Vec<Output> = Vec::new();
        let mut undone_batches: Vec<Vec<Page>> = Vec::new();
        super::util::vec_reverse(&mut outputs);
        while outputs.len() > 0
            invariant
                self.topology.sessions.wf(),
                self.topology.undone_sessions@ == old(self).topology.undone_sessions@,
                emit_undone == (!may_free_held && old(self).topology.undone_sessions@.contains(lessee.0)),
                emit_undone ==> forall|j: int| 0 <= j < forward@.len() ==>
                    match #[trigger] forward@[j] {
                        Output::Freed { queue: q, .. } => q != lessee,
                        _ => true,
                    },
            decreases outputs@.len(),
        {
            let item = match outputs.pop() {
                Some(o) => o,
                None => break,
            };
            match item {
                arena::Output::Allocate(q) => forward.push(Output::Allocate(q.with_arena(tag_arena))),
                arena::Output::Migrate(q) => forward.push(Output::Migrate(q.with_arena(tag_arena))),
                arena::Output::Move(m) => forward.push(Output::Move(m)),
                arena::Output::Deallocate(d) => {
                    let (pages, mover) = d.into_parts();
                    match mover {
                        Some(prev) => {
                            // Notify an open previous mover (`prev != lessee`) strictly before the
                            // lessee's `Deallocate` so its worker tables retire carried-move
                            // entries before the lessee can reallocate these pages
                            // (`NoStaleCarryReuse`).
                            if (prev.0 != lessee.0 || prev.1 != lessee.1) && self.topology.sessions_find(prev.0).is_some() {
                                forward.push(Output::Freed { queue: prev, pages });
                            }
                        },
                        None => {
                            if may_free_held {
                                let mut freed: Vec<(u8, u64)> = Vec::new();
                                let mut pi: usize = 0;
                                while pi < pages.len()
                                    invariant
                                        0 <= pi <= pages@.len(),
                                    decreases pages@.len() - pi,
                                {
                                    let a = pages[pi].arena;
                                    let b = pages[pi].bytes;
                                    if a <= 255 {
                                        let region = a as u8;
                                        let mut found = false;
                                        let mut fi: usize = 0;
                                        while fi < freed.len()
                                            invariant
                                                0 <= fi <= freed@.len(),
                                            decreases freed@.len() - fi,
                                        {
                                            if freed[fi].0 == region {
                                                let next = super::util::sat_add_u64(freed[fi].1, b);
                                                freed.set(fi, (region, next));
                                                found = true;
                                                break;
                                            }
                                            fi = fi + 1;
                                        }
                                        if !found {
                                            freed.push((region, b));
                                        }
                                    }
                                    pi = pi + 1;
                                }
                                if freed.len() > 0 {
                                    effects.push(Effect::Freed { freed });
                                }
                                forward.push(Output::Freed { queue: lessee, pages });
                            } else if emit_undone {
                                undone_batches.push(pages);
                            } else {
                                forward.push(Output::Freed { queue: lessee, pages });
                            }
                        },
                    }
                }
                arena::Output::Refused(r) => forward.push(Output::Refused { queue: lessee, count: r.count() }),
                arena::Output::Fixed(f) => {
                    let (pages, fixed) = f.into_parts();
                    forward.push(Output::Fixed { queue: lessee, pages, fixed });
                }
                arena::Output::Place(pl) => {
                    let (set, pages) = pl.into_parts();
                    effects.push(Effect::Placed { ledger: queue, set, pages });
                }
                arena::Output::Repointed(r) => {
                    let (set, from, to, after) = r.into_parts();
                    effects.push(Effect::Repointed { ledger: queue, set, from, to, after });
                }
                arena::Output::ExternalEnded(e) => {
                    let (set, from, released, after) = e.into_parts();
                    effects.push(Effect::ExternalEnded { ledger: queue, set, from, released, after });
                }
                arena::Output::Shortage(sh) => effects.push(Effect::Short { demands: sh.into_unplaced() }),
                arena::Output::Unpublished(u) => {
                    effects.push(Effect::Unpublished { ledger: queue, demands: u.into_demands() });
                }
            }
        }
        super::util::vec_reverse(&mut undone_batches);
        while undone_batches.len() > 0
            invariant
                self.inv(),
                self._ghost_held@ == old(self)._ghost_held@,
                self._ghost_priv@ == old(self)._ghost_priv@,
                self._ghost_commit@ == old(self)._ghost_commit@,
                keeps_outputs(*old(self), *self),
                self.outbox.asked@ == old(self).outbox.asked@,
                self.topology == old(self).topology,
                self.workload.now == old(self).workload.now,
                self.workload.groups == old(self).workload.groups,
                self.workload.copies == old(self).workload.copies,
                self.workload.owners == old(self).workload.owners,
                self.handoffs.imports == old(self).handoffs.imports,
                self.handoffs.imported_sources == old(self).handoffs.imported_sources,
                self.handoffs.borrows == old(self).handoffs.borrows,
                self.handoffs.lends == old(self).handoffs.lends,
                self.paging.placing == old(self).paging.placing,
                self.store == old(self).store,
            decreases undone_batches@.len(),
        {
            if let Some(pages) = undone_batches.pop() {
                self.complete(lessee, RequestId(0), Completion::Undone { pages });
            }
        }
        self.ask(forward);
        effects
    }

    /// Queues `outputs` for the backend after those already queued.
    fn ask(&mut self, outputs: Vec<Output>)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self)._ghost_held@ == old(self)._ghost_held@,
            final(self)._ghost_priv@ == old(self)._ghost_priv@,
            final(self)._ghost_commit@ == old(self)._ghost_commit@,
            keeps_outputs(*old(self), *final(self)),
            forall|j: int| old(self).outbox.asked@.len() <= j < final(self).outbox.asked@.len() ==>
                outputs@.contains(#[trigger] final(self).outbox.asked@[j]),
            final(self).workload.now == old(self).workload.now,
            final(self).topology.regions@ == old(self).topology.regions@,
            final(self).workload.groups == old(self).workload.groups,
            final(self).workload.copies == old(self).workload.copies,
            final(self).topology.sessions == old(self).topology.sessions,
            final(self).handoffs.imports == old(self).handoffs.imports,
            final(self).handoffs.imported_sources == old(self).handoffs.imported_sources,
            final(self).workload.owners == old(self).workload.owners,
            final(self).store.cache == old(self).store.cache,
            final(self).topology.classes == old(self).topology.classes,
            final(self).topology.trial == old(self).topology.trial,
            final(self).handoffs.borrows == old(self).handoffs.borrows,
            final(self).handoffs.lends == old(self).handoffs.lends,
            final(self).paging.placing == old(self).paging.placing,
            final(self).store.blocks@ == old(self).store.blocks@,
    {
        let ghost orig_outputs = outputs@;
        let mut rest = outputs;
        super::util::vec_reverse(&mut rest);
        proof {
            assert forall|k: int| 0 <= k < rest@.len() implies orig_outputs.contains(rest@[k]) by {
                let idx = orig_outputs.len() - 1 - k;
                assert(rest@[k] == orig_outputs[idx]);
            };
        }
        while rest.len() > 0
            invariant
                self.inv(),
                self._ghost_held@ == old(self)._ghost_held@,
                self._ghost_priv@ == old(self)._ghost_priv@,
                self._ghost_commit@ == old(self)._ghost_commit@,
                keeps_outputs(*old(self), *self),
                forall|j: int| old(self).outbox.asked@.len() <= j < self.outbox.asked@.len() ==>
                    orig_outputs.contains(#[trigger] self.outbox.asked@[j]),
                forall|k: int| 0 <= k < rest@.len() ==> orig_outputs.contains(rest@[k]),
                self.workload.now == old(self).workload.now,
                self.topology.regions@ == old(self).topology.regions@,
                self.workload.groups == old(self).workload.groups,
                self.workload.copies == old(self).workload.copies,
                self.workload.owners == old(self).workload.owners,
                self.store.cache == old(self).store.cache,
                self.topology.classes == old(self).topology.classes,
                self.topology.trial == old(self).topology.trial,
                self.handoffs.borrows == old(self).handoffs.borrows,
                self.handoffs.lends == old(self).handoffs.lends,
                self.paging.placing == old(self).paging.placing,
                self.store.blocks@ == old(self).store.blocks@,
            decreases rest@.len(),
        {
            let ghost pre_len = rest@.len();
            if let Some(output) = rest.pop() {
                proof {
                    assert(orig_outputs.contains(output));
                }
                self.outbox.asked.push_back(output);
            }
        }
    }

    /// Carries the effects of a ledger's outputs out on the pool's records.
    pub(crate) fn apply(&mut self, effects: Vec<Effect>)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            held_eq(final(self)._ghost_held@, old(self)._ghost_held@),
            held_eq(final(self)._ghost_priv@, old(self)._ghost_priv@),
            final(self)._ghost_commit@ == old(self)._ghost_commit@,
            keeps_outputs(*old(self), *final(self)),
            final(self).workload.now == old(self).workload.now,
            final(self).topology.regions@.len() == old(self).topology.regions@.len(),
            super::regions_units_le(old(self).topology.regions@, final(self).topology.regions@),
            final(self).workload.groups == old(self).workload.groups,
            final(self).topology.sessions == old(self).topology.sessions,
            final(self).handoffs.imports.dom_spec().subset_of(old(self).handoffs.imports.dom_spec()),
            final(self).workload.owners.dom_spec() =~= old(self).workload.owners.dom_spec(),
            final(self).workload.copies.dom_spec().subset_of(old(self).workload.copies.dom_spec()),
            forall|t: (QueueId, RequestId)| #[trigger] final(self).workload.copies.dom_spec().contains(t) ==> (
                old(self).workload.copies.dom_spec().contains(t)
                && final(self).workload.copies.map_view()[t] == old(self).workload.copies.map_view()[t]
            ),
            super::reclaim_frame(*old(self), *final(self)),
    {
        let mut rest = effects;
        super::util::vec_reverse(&mut rest);
        while rest.len() > 0
            invariant
                self.inv(),
                held_eq(self._ghost_held@, old(self)._ghost_held@),
                held_eq(self._ghost_priv@, old(self)._ghost_priv@),
                self._ghost_commit@ == old(self)._ghost_commit@,
                keeps_outputs(*old(self), *self),
                self.workload.now == old(self).workload.now,
                self.topology.regions@.len() == old(self).topology.regions@.len(),
                super::regions_units_le(old(self).topology.regions@, self.topology.regions@),
                self.workload.groups == old(self).workload.groups,
                self.topology.sessions == old(self).topology.sessions,
                self.handoffs.imports.dom_spec().subset_of(old(self).handoffs.imports.dom_spec()),
                self.workload.owners.dom_spec() =~= old(self).workload.owners.dom_spec(),
                self.workload.copies.dom_spec().subset_of(old(self).workload.copies.dom_spec()),
                forall|t: (QueueId, RequestId)| #[trigger] self.workload.copies.dom_spec().contains(t) ==> (
                    old(self).workload.copies.dom_spec().contains(t)
                    && self.workload.copies.map_view()[t] == old(self).workload.copies.map_view()[t]
                ),
                super::reclaim_frame(*old(self), *self),
            decreases rest@.len(),
        {
            let effect = match rest.pop() {
                Some(e) => e,
                None => break,
            };
            match effect {
                Effect::Placed { ledger, set, pages } => self.placed(ledger, set, pages),
                Effect::Repointed { ledger, set, from, to, after } => {
                    self.repointed(ledger, set, from, to, after);
                }
                Effect::ExternalEnded { ledger, set, from, released, after } => {
                    self.external_ended(ledger, set, from, released, after);
                }
                Effect::Short { demands } => self.short(demands),
                Effect::Unpublished { ledger, demands } => self.record_unpublished(ledger, demands),
                Effect::Freed { freed } => {
                    let mut ai: usize = 0;
                    while ai < freed.len()
                        invariant
                            self.inv(),
                            held_eq(self._ghost_held@, old(self)._ghost_held@),
                            held_eq(self._ghost_priv@, old(self)._ghost_priv@),
                            self._ghost_commit@ == old(self)._ghost_commit@,
                            keeps_outputs(*old(self), *self),
                            self.workload.now == old(self).workload.now,
                            self.topology.regions@.len() == old(self).topology.regions@.len(),
                            super::regions_units_le(old(self).topology.regions@, self.topology.regions@),
                            self.workload.groups == old(self).workload.groups,
                            self.topology.sessions == old(self).topology.sessions,
                            self.handoffs.imports.dom_spec().subset_of(old(self).handoffs.imports.dom_spec()),
                            self.workload.owners.dom_spec() =~= old(self).workload.owners.dom_spec(),
                            self.workload.copies.dom_spec().subset_of(old(self).workload.copies.dom_spec()),
                            forall|t: (QueueId, RequestId)| #[trigger] self.workload.copies.dom_spec().contains(t) ==> (
                                old(self).workload.copies.dom_spec().contains(t)
                                && self.workload.copies.map_view()[t] == old(self).workload.copies.map_view()[t]
                            ),
                            super::reclaim_frame(*old(self), *self),
                            0 <= ai <= freed@.len(),
                        decreases freed@.len() - ai,
                    {
                        self.retry_unpublished(freed[ai].0, Some(freed[ai].1));
                        ai = ai + 1;
                    }
                }
            }
        }
    }

    /// The page set `set` is placed by the ledger of `ledger`: each of its blocks takes its
    /// pages, in demand order, and the set's request is completed with the blocks its owner still
    /// holds.
    ///
    /// A set the pool does not wait for any more was given up with its session, which closed
    /// while the allocator was asked ([`Self::close_ledgers`]): its blocks are gone and no table
    /// names its pages, so the ledger takes them back at once. No batch reads or writes them: the
    /// closed session's batches all ended at its close, and only a `Place` completion, which the
    /// set no longer has a request for, would tell a batch where they are. The caller's input
    /// returns them to the allocator ([`Self::return_due`]).
    fn placed(&mut self, ledger: LedgerId, set: usize, pages: Vec<Page>)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            held_eq(final(self)._ghost_held@, old(self)._ghost_held@),
            held_eq(final(self)._ghost_priv@, old(self)._ghost_priv@),
            final(self)._ghost_commit@ == old(self)._ghost_commit@,
            keeps_outputs(*old(self), *final(self)),
            final(self).workload.now == old(self).workload.now,
            final(self).topology.regions@.len() == old(self).topology.regions@.len(),
            super::regions_units_le(old(self).topology.regions@, final(self).topology.regions@),
            final(self).workload.groups == old(self).workload.groups,
            final(self).workload.owners == old(self).workload.owners,
            final(self).workload.copies.dom_spec().subset_of(old(self).workload.copies.dom_spec()),
            forall|t: (QueueId, RequestId)| #[trigger] final(self).workload.copies.dom_spec().contains(t) ==> (
                old(self).workload.copies.dom_spec().contains(t)
                && final(self).workload.copies.map_view()[t] == old(self).workload.copies.map_view()[t]
            ),
            final(self).topology.sessions == old(self).topology.sessions,
            final(self).handoffs.imports.dom_spec().subset_of(old(self).handoffs.imports.dom_spec()),
            super::reclaim_frame(*old(self), *final(self)),
    {
        let placing = match self.placing_remove(set as u64) {
            Some(p) => p,
            None => {
                if pages.len() > 0 {
                    // A release makes no placement, move end or shortage.
                    let _ = self.ledger_take(
                        ledger,
                        arena::Input::Release { block: set as BlockId, pages, after: Vec::new() },
                    );
                }
                return;
            }
        };
        let ghost after_rm = self._ghost_held@;
        proof {
            assert forall|b: BlockId| #[trigger] held_at(old(self)._ghost_priv@, b) <= held_at(old(self)._ghost_held@, b)
            by {
                assert(block_roles_ok_fields(
                    old(self).store.cache.vals_spec(),
                    old(self).workload.owners.vals_spec(),
                    old(self).workload.groups.vals_spec(),
                    old(self).store.holds.vals_spec(),
                    old(self).workload.copies.vals_spec(),
                    old(self).handoffs.imported_sources.vals_spec(),
                    old(self)._ghost_held@,
                    old(self)._ghost_priv@,
                    old(self)._ghost_commit@,
                    b,
                ));
            };
            assert forall|b: BlockId| #[trigger] held_at(old(self)._ghost_commit@, b) <= held_at(old(self)._ghost_held@, b)
            by {
                assert(block_roles_ok_fields(
                    old(self).store.cache.vals_spec(),
                    old(self).workload.owners.vals_spec(),
                    old(self).workload.groups.vals_spec(),
                    old(self).store.holds.vals_spec(),
                    old(self).workload.copies.vals_spec(),
                    old(self).handoffs.imported_sources.vals_spec(),
                    old(self)._ghost_held@,
                    old(self)._ghost_priv@,
                    old(self)._ghost_commit@,
                    b,
                ));
            };
        }
        let is_copy_write = match &placing.then {
            Continuation::Grow { .. } => false,
            Continuation::Copy { .. } | Continuation::Task => true,
        };
        let mut stated: Vec<(u8, u32, Vec<Page>)> = Vec::new();
        let mut write_pins: Vec<Page> = Vec::new();
        let mut at: usize = 0;
        let mut i: usize = 0;
        while i < placing.blocks.len()
            invariant
                self.inv(),
                keeps_outputs(*old(self), *self),
                self.workload.now == old(self).workload.now,
                self.topology.regions@.len() == old(self).topology.regions@.len(),
                super::regions_units_le(old(self).topology.regions@, self.topology.regions@),
                self.workload.groups == old(self).workload.groups,
                self.workload.owners == old(self).workload.owners,
                self.workload.copies == old(self).workload.copies,
                self.topology.sessions == old(self).topology.sessions,
                self.handoffs.imports == old(self).handoffs.imports,
                super::reclaim_frame(*old(self), *self),
                self._ghost_priv@ == old(self)._ghost_priv@,
                self._ghost_commit@ == old(self)._ghost_commit@,
                0 <= i <= placing.blocks@.len(),
                forall|b: BlockId| #[trigger] held_at(old(self)._ghost_priv@, b) <= held_at(old(self)._ghost_held@, b),
                forall|b: BlockId| #[trigger] held_at(old(self)._ghost_commit@, b) <= held_at(old(self)._ghost_held@, b),
                forall|b: BlockId| #[trigger] held_at(after_rm, b)
                    == held_at(old(self)._ghost_held@, b) + placing_refs(placing, b),
                forall|b: BlockId| #[trigger] held_at(self._ghost_held@, b)
                    + seq_sum(placing.blocks@.subrange(0, i as int), f_placing_block_refs(b))
                    == held_at(after_rm, b),
            decreases placing.blocks@.len() - i,
        {
            let (bid, class, position, count) = placing.blocks[i];
            let mut own: Vec<Page> = Vec::new();
            let mut k: u32 = 0;
            while k < count && at < pages.len()
                invariant
                    0 <= k <= count,
                decreases count - k,
            {
                own.push(pages[at]);
                at = at + 1;
                k = k + 1;
            }
            self.set_block_pages(bid, &own);
            // Only the placement references a block its holder gave up before it was placed.
            if self.store.refs(bid) > 1 {
                if is_copy_write {
                    let mut p_idx: usize = 0;
                    while p_idx < own.len()
                        invariant
                            0 <= p_idx <= own@.len(),
                        decreases own@.len() - p_idx,
                    {
                        write_pins.push(own[p_idx]);
                        p_idx = p_idx + 1;
                    }
                }
                stated.push((class, position, own));
            }
            proof {
                assert(placing.blocks@ =~= placing.blocks@.subrange(0, i as int)
                    + placing.blocks@.subrange(i as int, placing.blocks@.len() as int));
                lemma_seq_sum_concat(
                    placing.blocks@.subrange(0, i as int),
                    placing.blocks@.subrange(i as int, placing.blocks@.len() as int),
                    f_placing_block_refs(bid),
                );
                lemma_placing_blocks_suffix_step(placing.blocks@, i as int);
                assert(held_at(self._ghost_held@, bid) >= 1);
            }
            self.reclaim(bid);
            proof {
                assert(placing.blocks@.subrange(0, i + 1).drop_last()
                    =~= placing.blocks@.subrange(0, i as int));
                assert(placing.blocks@.subrange(0, i + 1).last() == placing.blocks@[i as int]);
                assert forall|b: BlockId| #[trigger] held_at(self._ghost_held@, b)
                    + seq_sum(placing.blocks@.subrange(0, i + 1), f_placing_block_refs(b))
                    == held_at(after_rm, b)
                by {
                    lemma_seq_sum_push(
                        placing.blocks@.subrange(0, i as int),
                        placing.blocks@[i as int],
                        f_placing_block_refs(b),
                    );
                };
            }
            i = i + 1;
        }
        proof {
            assert(placing.blocks@.subrange(0, placing.blocks@.len() as int) =~= placing.blocks@);
        }
        // Pin freshly placed pages of a live `Copy` (`Import`/`Follow`/`Clone`/`Load`) against
        // arena compaction before handing their physical offsets to the Transfer Server or workers.
        // Without this pin, `Migrate` can relocate and recycle a destination page while an
        // asynchronous copy (whose `BoundManifest` or `Completion::Copy` still targets the old
        // offset) is in flight, causing the late copy write to overwrite a newly allocated live
        // block at that offset.
        if write_pins.len() > 0 {
            let ghost pre_pin = *self;
            let _ = self.ledger_take(
                ledger,
                arena::Input::PinWrite { block: set, pages: write_pins },
            );
            proof {
                super::invariants::lemma_keeps_outputs_trans(*old(self), pre_pin, *self);
            }
        }
        let task = (placing.queue, placing.request);
        match placing.then {
            Continuation::Grow { through } => {
                self.complete(task.0, task.1, Completion::Place { owner: placing.owner, through, blocks: stated });
            }
            Continuation::Copy { completion } => {
                let completion = self.written_to(task, completion);
                self.complete(task.0, task.1, completion);
            }
            Continuation::Task => {
                // The task starts once the last of its page sets is placed, if it still copies.
                // If an import's importing owner was already detached while waiting on the
                // allocator, settle it cleanly instead of emitting a `StartTask` whose owner
                // (and destination memory) no longer exist.
                if self.workload.copies_find(task).is_some() && !self.waits_placing(task) {
                    if self.is_orphaned_import(task) {
                        self.cancel_orphaned_import(task);
                    } else {
                        self.begin_span(task);
                        self.outbox.started.push_back(task);
                    }
                }
            }
        }
    }

    /// Settles an import task whose importing owner was detached before the task started:
    /// drops its copies (reclaiming all placed destination pages and read references), removes
    /// its import/response/trace records, stops any cross-host follow stream, and emits a
    /// terminal `Completion::Followed { done: true }` when `follow` was active.
    #[verifier::spinoff_prover]
    fn cancel_orphaned_import(&mut self, task: (QueueId, RequestId))
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            held_eq(final(self)._ghost_held@, old(self)._ghost_held@),
            held_eq(final(self)._ghost_priv@, old(self)._ghost_priv@),
            final(self)._ghost_commit@ == old(self)._ghost_commit@,
            keeps_outputs(*old(self), *final(self)),
            final(self).workload.now == old(self).workload.now,
            final(self).topology.regions@.len() == old(self).topology.regions@.len(),
            super::regions_units_le(old(self).topology.regions@, final(self).topology.regions@),
            final(self).workload.groups == old(self).workload.groups,
            final(self).workload.owners == old(self).workload.owners,
            final(self).workload.copies.dom_spec().subset_of(old(self).workload.copies.dom_spec()),
            forall|t: (QueueId, RequestId)| #[trigger] final(self).workload.copies.dom_spec().contains(t) ==> (
                old(self).workload.copies.dom_spec().contains(t)
                && final(self).workload.copies.map_view()[t] == old(self).workload.copies.map_view()[t]
            ),
            final(self).topology.sessions == old(self).topology.sessions,
            final(self).handoffs.imports.dom_spec().subset_of(old(self).handoffs.imports.dom_spec()),
            final(self).handoffs.borrows == old(self).handoffs.borrows,
            super::blocks_runs_monotone_free(old(self).store.blocks@, final(self).store.blocks@),
            final(self).paging.placing == old(self).paging.placing,
            forall|t: (QueueId, RequestId)|
                t != task && (#[trigger] old(self).workload.copies.dom_spec().contains(t)) ==> (
                    final(self).workload.copies.dom_spec().contains(t)
                    && final(self).workload.copies.map_view()[t] == old(self).workload.copies.map_view()[t]
                ),
    {
        let client = task.0.0;
        let ghost pre_gh = old(self)._ghost_held@;
        let ghost pre_gp = old(self)._ghost_priv@;
        let ghost pre_gc = old(self)._ghost_commit@;
        proof {
            assert forall|b: BlockId| #[trigger] held_at(pre_gp, b) <= held_at(pre_gh, b)
            by {
                assert(block_roles_ok_fields(
                    old(self).store.cache.vals_spec(),
                    old(self).workload.owners.vals_spec(),
                    old(self).workload.groups.vals_spec(),
                    old(self).store.holds.vals_spec(),
                    old(self).workload.copies.vals_spec(),
                    old(self).handoffs.imported_sources.vals_spec(),
                    pre_gh,
                    pre_gp,
                    pre_gc,
                    b,
                ));
            };
            assert forall|b: BlockId| #[trigger] held_at(pre_gc, b) <= held_at(pre_gh, b)
            by {
                assert(block_roles_ok_fields(
                    old(self).store.cache.vals_spec(),
                    old(self).workload.owners.vals_spec(),
                    old(self).workload.groups.vals_spec(),
                    old(self).store.holds.vals_spec(),
                    old(self).workload.copies.vals_spec(),
                    old(self).handoffs.imported_sources.vals_spec(),
                    pre_gh,
                    pre_gp,
                    pre_gc,
                    b,
                ));
            };
        }
        if let Some(copies) = self.copies_remove(task) {
            let ghost pre_unpin = *self;
            self.unpin_copy_writes(&copies);
            proof {
                super::invariants::lemma_keeps_outputs_trans(*old(self), pre_unpin, *self);
            }
            let mut rest = copies;
            let ghost orig_copies = rest@;
            super::util::vec_reverse(&mut rest);
            proof {
                super::lemma_copy_list_refs_reverse(orig_copies, rest@);
                super::lemma_copy_list_write_refs_reverse(orig_copies, rest@);
            }
            while rest.len() > 0
                invariant
                    self.inv(),
                    keeps_outputs(*old(self), *self),
                    self.workload.now == old(self).workload.now,
                    self.topology.regions@.len() == old(self).topology.regions@.len(),
                    super::regions_units_le(old(self).topology.regions@, self.topology.regions@),
                    self.workload.groups == old(self).workload.groups,
                    self.workload.owners == old(self).workload.owners,
                    self.topology.sessions == old(self).topology.sessions,
                    self.handoffs.imports.dom_spec().subset_of(old(self).handoffs.imports.dom_spec()),
                    self.handoffs.borrows == old(self).handoffs.borrows,
                    super::blocks_runs_monotone_free(old(self).store.blocks@, self.store.blocks@),
                    self.paging.placing == old(self).paging.placing,
                    self.workload.copies.dom_spec().subset_of(old(self).workload.copies.dom_spec()),
                    forall|t: (QueueId, RequestId)| #[trigger] self.workload.copies.dom_spec().contains(t) ==> (
                        old(self).workload.copies.dom_spec().contains(t)
                        && self.workload.copies.map_view()[t] == old(self).workload.copies.map_view()[t]
                    ),
                    forall|t: (QueueId, RequestId)|
                        t != task && (#[trigger] old(self).workload.copies.dom_spec().contains(t)) ==> (
                            self.workload.copies.dom_spec().contains(t)
                            && self.workload.copies.map_view()[t] == old(self).workload.copies.map_view()[t]
                        ),
                    self._ghost_commit@ == pre_gc,
                    forall|b: BlockId| #[trigger] held_at(pre_gp, b) <= held_at(pre_gh, b),
                    forall|b: BlockId| #[trigger] held_at(pre_gc, b) <= held_at(pre_gh, b),
                    forall|b: BlockId| #[trigger] held_at(self._ghost_held@, b)
                        == held_at(pre_gh, b) + copy_list_refs(rest@, b),
                    forall|b: BlockId| #[trigger] held_at(self._ghost_priv@, b)
                        == held_at(pre_gp, b) + copy_list_priv_write_refs(rest@, b),
                decreases rest@.len(),
            {
                let ghost pre_rest = rest@;
                if let Some(copy) = rest.pop() {
                    proof {
                        assert(pre_rest.drop_last() =~= rest@);
                        assert(pre_rest.last() == copy);
                        assert forall|b: BlockId|
                            copy_list_refs(pre_rest, b)
                                == copy_list_refs(rest@, b) + super::copy_refs(copy, b)
                            && copy_list_priv_write_refs(pre_rest, b)
                                == copy_list_priv_write_refs(rest@, b) + copy_priv_write_refs(copy, b)
                            && copy_list_priv_write_refs(rest@, b) <= copy_list_refs(rest@, b)
                        by {
                            crate::collections::lemma_seq_sum_le(
                                rest@,
                                f_copy_priv_write_refs(b),
                                f_copy_refs(b),
                            );
                        };
                    }
                    self.drop_copy(client, copy);
                }
            }
        }
        if let Some(imp) = self.imports_remove(task) {
            let had_response = self.responses_remove(task).is_some();
            let _ = self.traces_remove(task);
            if imp.follow {
                if self.follows_remove(task).is_some() && imp.lender.endpoint.is_some() {
                    self.outbox.asked.push_back(super::machine::Output::StopFollowRemote {
                        queue: task.0,
                        request: task.1,
                    });
                }
                if had_response {
                    self.complete(
                        task.0,
                        task.1,
                        Completion::Followed {
                            blocks: Vec::new(),
                            pages: Vec::new(),
                            done: true,
                        },
                    );
                }
            }
        }
    }

    /// Opens the handoff span of task `task`, if it has a trace: the bytes its copies write, on
    /// every rank (a page states one rank's part).
    pub(crate) fn begin_span(&mut self, task: (QueueId, RequestId))
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self)._ghost_held@ == old(self)._ghost_held@,
            final(self)._ghost_priv@ == old(self)._ghost_priv@,
            final(self)._ghost_commit@ == old(self)._ghost_commit@,
            keeps_outputs(*old(self), *final(self)),
            final(self).workload.now == old(self).workload.now,
            final(self).topology.regions@ == old(self).topology.regions@,
            final(self).workload.groups == old(self).workload.groups,
            final(self).workload.owners == old(self).workload.owners,
            final(self).workload.copies == old(self).workload.copies,
            final(self).topology.sessions == old(self).topology.sessions,
            final(self).handoffs.imports == old(self).handoffs.imports,
            final(self).handoffs.borrows == old(self).handoffs.borrows,
            final(self).paging.placing == old(self).paging.placing,
            final(self).store.blocks@ == old(self).store.blocks@,
    {
        let trace = match self.handoffs.traces_get(task) {
            Some(t) => t,
            None => return,
        };
        let mut bytes: u64 = 0;
        if let Some(idx) = self.workload.copies_find(task) {
            let copies = self.workload.copies.val_at(idx);
            let mut i: usize = 0;
            while i < copies.len()
                invariant
                    self.inv(),
                    0 <= i <= copies@.len(),
                decreases copies@.len() - i,
            {
                let places = self.block_stated(copies[i].write);
                let mut k: usize = 0;
                while k < places.len()
                    invariant
                        0 <= k <= places@.len(),
                    decreases places@.len() - k,
                {
                    let region = places[k].arena as usize;
                    let ranks = if region < self.topology.regions.len() && self.topology.regions[region].part_bytes > 0 {
                        self.topology.regions[region].unit_bytes / self.topology.regions[region].part_bytes
                    } else {
                        1
                    };
                    bytes = super::util::sat_add_u64(bytes, super::util::sat_mul_u64(places[k].bytes, ranks));
                    k = k + 1;
                }
                i = i + 1;
            }
        }
        self.outbox.spans.push_back(super::SpanEvent::Begin { trace, bytes });
    }

    /// Whether a page set of task `task` is still to be placed.
    pub(crate) fn waits_placing(&self, task: (QueueId, RequestId)) -> (res: bool)
        requires
            self.inv(),
        ensures
            res <==> super::task_is_placing(self.paging.placing, task),
    {
        proof {
            self.paging.placing.lemma_wf_facts();
        }
        let mut i: usize = 0;
        while i < self.paging.placing.len()
            invariant
                self.inv(),
                0 <= i <= self.paging.placing.vals_spec().len(),
                forall|k: int|
                    0 <= k < i ==> !(
                        (#[trigger] self.paging.placing.vals_spec()[k]).queue == task.0
                            && self.paging.placing.vals_spec()[k].request == task.1
                    ),
            decreases self.paging.placing.keys_spec().len() - i,
        {
            let placing = self.paging.placing.val_at(i);
            if placing.queue.0 == task.0.0
                && placing.queue.1 == task.0.1
                && placing.request.0 == task.1.0
            {
                proof {
                    assert(self.paging.placing.vals_spec()[i as int].queue == task.0);
                    assert(self.paging.placing.vals_spec()[i as int].request == task.1);
                }
                return true;
            }
            i = i + 1;
        }
        proof {
            self.paging.placing.lemma_wf_facts();
        }
        false
    }

    /// The `Copy` completion of task `task` with the places its copies write, in their order.
    fn written_to(&self, task: (QueueId, RequestId), completion: Completion) -> Completion
        requires
            self.inv(),
    {
        let mut to: Vec<Page> = Vec::new();
        if let Some(idx) = self.workload.copies_find(task) {
            let copies = self.workload.copies.val_at(idx);
            let mut i: usize = 0;
            while i < copies.len()
                invariant
                    self.inv(),
                    0 <= i <= copies@.len(),
                decreases copies@.len() - i,
            {
                let places = self.block_stated(copies[i].write);
                let mut k: usize = 0;
                while k < places.len()
                    invariant
                        0 <= k <= places@.len(),
                    decreases places@.len() - k,
                {
                    to.push(places[k]);
                    k = k + 1;
                }
                i = i + 1;
            }
        }
        match completion {
            Completion::Copy { group, keys, from, encodings, parts, .. } => {
                Completion::Copy { group, keys, from, to, encodings, parts }
            }
            other => other,
        }
    }

    /// Records `pages` as the pages of paged block `bid`, and indexes them.
    #[verifier::spinoff_prover]
    fn set_block_pages(&mut self, bid: BlockId, pages: &Vec<Page>)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self)._ghost_held@ == old(self)._ghost_held@,
            final(self)._ghost_priv@ == old(self)._ghost_priv@,
            final(self)._ghost_commit@ == old(self)._ghost_commit@,
            keeps_outputs(*old(self), *final(self)),
            final(self).workload.now == old(self).workload.now,
            final(self).topology.regions@ == old(self).topology.regions@,
            final(self).workload.groups == old(self).workload.groups,
            final(self).workload.owners == old(self).workload.owners,
            final(self).workload.copies == old(self).workload.copies,
            final(self).topology.sessions == old(self).topology.sessions,
            final(self).handoffs.imports == old(self).handoffs.imports,
            final(self).handoffs.borrows == old(self).handoffs.borrows,
            final(self).paging.placing == old(self).paging.placing,
            super::blocks_runs_monotone_free(old(self).store.blocks@, final(self).store.blocks@),
            final(self).store.blocks@.len() == old(self).store.blocks@.len(),
    {
        if bid >= self.store.blocks.len() {
            return;
        }
        let mut located: Vec<Location> = Vec::with_capacity(pages.len());
        let mut i: usize = 0;
        while i < pages.len()
            invariant
                0 <= i <= pages@.len(),
            decreases pages@.len() - i,
        {
            located.push(Location::Page(pages[i]));
            i = i + 1;
        }
        self.clear_block_unheld(bid);
        let ghost pre_blocks_vec = self.store.blocks;
        let ghost pre_blocks = self.store.blocks@;
        let ghost pre_host = *self;
        let mut slot = self.store.blocks[bid].take();
        if let Some(mut b) = slot {
            if let Some(mut paged) = b.paged {
                paged.pages = located;
                b.paged = Some(paged);
            }
            slot = Some(b);
        }
        self.store.blocks.set(bid, slot);
        proof { super::swap::lemma_host_lent_meta(pre_host, *self); }
        proof {
            super::lemma_regions_covered_same_runs(self.topology.regions@, pre_blocks, self.store.blocks@);
            super::lemma_free_blocks_same_slots(self.store.free_blocks@, pre_blocks, self.store.blocks@);
            assert forall|b: BlockId| #[trigger] block_refs_ok_fields(
                self.store.blocks@,
                self._ghost_held@,
                self.store.cache.vals_spec(),
                self.workload.owners.vals_spec(),
                self.workload.groups.vals_spec(),
                self.store.holds.vals_spec(),
                self.handoffs.borrows.vals_spec(),
                self.paging.placing.vals_spec(),
                self.workload.copies.vals_spec(),
                self.handoffs.imported_sources.vals_spec(),
                b,
            ) by {
                assert(block_refs_ok_fields(
                    pre_blocks,
                    self._ghost_held@,
                    self.store.cache.vals_spec(),
                    self.workload.owners.vals_spec(),
                    self.workload.groups.vals_spec(),
                    self.store.holds.vals_spec(),
                    self.handoffs.borrows.vals_spec(),
                    self.paging.placing.vals_spec(),
                    self.workload.copies.vals_spec(),
                    self.handoffs.imported_sources.vals_spec(),
                    b,
                ));
            };
            lemma_blocks_meta_preserves_roles_inv(
                pre_blocks,
                self.store.blocks@,
                self.store.cache.vals_spec(),
                self.workload.owners.vals_spec(),
                self.workload.owners.map_view(),
                self.workload.groups.vals_spec(),
                self.workload.copies.vals_spec(),
            );
            lemma_blocks_meta_preserves_imported_sources(
                pre_blocks,
                self.store.blocks@,
                self.handoffs.imported_sources.keys_spec(),
                self.handoffs.imported_sources.vals_spec(),
                self.workload.owners.map_view(),
                self.topology.sessions.map_view(),
            );
            super::lemma_read_sets_inv_blocks_same_set(
                pre_blocks_vec,
                self.store.blocks,
                self.workload.copies,
                self.handoffs.borrows,
                self.paging.held_ends,
                self.paging.ledgers,
                self.handoffs.imported_sources,
                self.read_sets,
            );
            reveal(super::extents_unheld_sound);
            assert forall|q: LedgerId, idx: u32, h: arena::Held|
                self.paging.ledgers.dom_spec().contains(q)
                    && (#[trigger] self.paging.ledgers.map_view()[q].unheld_contains_spec(idx, h))
            implies {
                &&& arena::extents::is_live(h.hold)
                &&& idx <= 255
                &&& self.paging.places.dom_spec().contains((idx, h.offset))
                &&& {
                    let b2 = self.paging.places.map_view()[(idx, h.offset)] as BlockId;
                    &&& super::block_unheld_cached_fields(self.store.blocks@, self.store.cache.vals_spec(), self.handoffs.imported_by_block.dom_spec(), b2)
                    &&& super::block_lists_place(self.store.blocks@[b2 as int].unwrap(), idx, h.offset)
                }
            } by {
                let b2 = self.paging.places.map_view()[(idx, h.offset)] as BlockId;
                assert(b2 != bid);
                assert(self.store.blocks@[b2 as int] == pre_blocks[b2 as int]);
            };
        }
        let mut k: usize = 0;
        while k < pages.len()
            invariant
                self.inv(),
                self._ghost_held@ == old(self)._ghost_held@,
                self._ghost_priv@ == old(self)._ghost_priv@,
                self._ghost_commit@ == old(self)._ghost_commit@,
                keeps_outputs(*old(self), *self),
                self.workload.now == old(self).workload.now,
                self.topology.regions@ == old(self).topology.regions@,
                self.workload.groups == old(self).workload.groups,
                self.workload.owners == old(self).workload.owners,
                self.workload.copies == old(self).workload.copies,
                self.topology.sessions == old(self).topology.sessions,
                self.handoffs.imports == old(self).handoffs.imports,
                self.handoffs.borrows == old(self).handoffs.borrows,
                self.paging.placing == old(self).paging.placing,
                super::blocks_runs_monotone_free(old(self).store.blocks@, self.store.blocks@),
                self.store.blocks@.len() == old(self).store.blocks@.len(),
                0 <= k <= pages@.len(),
            decreases pages@.len() - k,
        {
            let pg = pages[k];
            self.clear_place_unheld(pg.arena, pg.offset);
            let ghost pre_places = self.paging.places.map_view();
            let _ = self.paging.places.insert((pg.arena, pg.offset), bid as u64);
            proof {
                reveal(super::extents_unheld_sound);
                assert forall|q: LedgerId, idx: u32, h: arena::Held|
                    self.paging.ledgers.dom_spec().contains(q)
                        && (#[trigger] self.paging.ledgers.map_view()[q].unheld_contains_spec(idx, h))
                implies {
                    &&& arena::extents::is_live(h.hold)
                    &&& idx <= 255
                    &&& self.paging.places.dom_spec().contains((idx, h.offset))
                    &&& {
                        let b2 = self.paging.places.map_view()[(idx, h.offset)] as BlockId;
                        &&& super::block_unheld_cached_fields(self.store.blocks@, self.store.cache.vals_spec(), self.handoffs.imported_by_block.dom_spec(), b2)
                        &&& super::block_lists_place(self.store.blocks@[b2 as int].unwrap(), idx, h.offset)
                    }
                } by {
                    assert((idx, h.offset) != (pg.arena, pg.offset));
                    assert(pre_places.dom().contains((idx, h.offset)));
                    assert(self.paging.places.map_view()[(idx, h.offset)] == pre_places[(idx, h.offset)]);
                };
            }
            k = k + 1;
        }
    }

    /// Pins every placed page of paged block `bid` against compaction for one active copy writer
    /// (`arena::Input::PinWrite`). No-op for unit-backed blocks or blocks whose pages are not yet
    /// placed.
    pub(crate) fn pin_copy_write_block(&mut self, bid: BlockId)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self)._ghost_held@ == old(self)._ghost_held@,
            final(self)._ghost_priv@ == old(self)._ghost_priv@,
            final(self)._ghost_commit@ == old(self)._ghost_commit@,
            keeps_outputs(*old(self), *final(self)),
            final(self).workload.now == old(self).workload.now,
            final(self).topology.regions@ == old(self).topology.regions@,
            final(self).workload.groups == old(self).workload.groups,
            final(self).workload.copies == old(self).workload.copies,
            final(self).topology.sessions == old(self).topology.sessions,
            final(self).handoffs.imports == old(self).handoffs.imports,
            final(self).handoffs.imported_sources == old(self).handoffs.imported_sources,
            final(self).workload.owners == old(self).workload.owners,
            final(self).store.cache == old(self).store.cache,
            final(self).topology.classes == old(self).topology.classes,
            final(self).topology.trial == old(self).topology.trial,
            final(self).handoffs.borrows == old(self).handoffs.borrows,
            final(self).paging.placing == old(self).paging.placing,
            final(self).store.blocks@ == old(self).store.blocks@,
    {
        if bid >= self.store.blocks.len() {
            return;
        }
        let (fallback, set, pages): (LedgerId, usize, Vec<Page>) = match &self.store.blocks[bid] {
            Some(b) => match &b.paged {
                Some(paged) => {
                    let mut out: Vec<Page> = Vec::new();
                    let mut i: usize = 0;
                    while i < paged.pages.len()
                        invariant
                            0 <= i <= paged.pages@.len(),
                        decreases paged.pages@.len() - i,
                    {
                        if let Location::Page(p) = paged.pages[i] {
                            out.push(p);
                        }
                        i = i + 1;
                    }
                    ((paged.ledger, paged.tag), paged.set, out)
                }
                None => return,
            },
            None => return,
        };
        if pages.len() == 0 {
            return;
        }
        let mut cur_ledger: Option<LedgerId> = None;
        let mut batch: Vec<Page> = Vec::new();
        let mut i: usize = 0;
        while i < pages.len()
            invariant
                self.inv(),
                self._ghost_held@ == old(self)._ghost_held@,
                self._ghost_priv@ == old(self)._ghost_priv@,
                self._ghost_commit@ == old(self)._ghost_commit@,
                keeps_outputs(*old(self), *self),
                self.workload.now == old(self).workload.now,
                self.topology.regions@ == old(self).topology.regions@,
                self.workload.groups == old(self).workload.groups,
                self.workload.copies == old(self).workload.copies,
                self.topology.sessions == old(self).topology.sessions,
                self.handoffs.imports == old(self).handoffs.imports,
                self.handoffs.imported_sources == old(self).handoffs.imported_sources,
                self.workload.owners == old(self).workload.owners,
                self.store.cache == old(self).store.cache,
                self.topology.classes == old(self).topology.classes,
                self.topology.trial == old(self).topology.trial,
                self.handoffs.borrows == old(self).handoffs.borrows,
                self.paging.placing == old(self).paging.placing,
                self.store.blocks@ == old(self).store.blocks@,
                0 <= i <= pages@.len(),
            decreases pages@.len() - i,
        {
            let p = pages[i];
            let owner_ledger: LedgerId = if p.arena <= 255 {
                match self.arena_ledger(p.arena as u8) {
                    Some(lidx) => *self.paging.ledgers.key_at(lidx),
                    None => fallback,
                }
            } else {
                fallback
            };
            let same = match cur_ledger {
                Some(cl) => cl.0.0 == owner_ledger.0.0 && cl.0.1 == owner_ledger.0.1 && cl.1 == owner_ledger.1,
                None => true,
            };
            if !same {
                if let Some(cl) = cur_ledger {
                    if batch.len() > 0 {
                        let mut send: Vec<Page> = Vec::new();
                        core::mem::swap(&mut send, &mut batch);
                        let ghost mid = *self;
                        let _ = self.ledger_take(cl, arena::Input::PinWrite { block: set, pages: send });
                        proof {
                            super::invariants::lemma_keeps_outputs_trans(*old(self), mid, *self);
                        }
                    }
                }
            }
            cur_ledger = Some(owner_ledger);
            batch.push(p);
            i = i + 1;
        }
        if let Some(cl) = cur_ledger {
            if batch.len() > 0 {
                let ghost mid = *self;
                let _ = self.ledger_take(cl, arena::Input::PinWrite { block: set, pages: batch });
                proof {
                    super::invariants::lemma_keeps_outputs_trans(*old(self), mid, *self);
                }
            }
        }
    }

    /// Releases one copy-writer compaction pin on every placed page of paged block `bid`
    /// (`arena::Input::UnpinWrite`). No-op for unit-backed blocks or blocks whose pages are not
    /// yet placed.
    pub(crate) fn unpin_copy_write_block(&mut self, bid: BlockId)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self)._ghost_held@ == old(self)._ghost_held@,
            final(self)._ghost_priv@ == old(self)._ghost_priv@,
            final(self)._ghost_commit@ == old(self)._ghost_commit@,
            keeps_outputs(*old(self), *final(self)),
            final(self).workload.now == old(self).workload.now,
            final(self).topology.regions@ == old(self).topology.regions@,
            final(self).workload.groups == old(self).workload.groups,
            final(self).workload.copies == old(self).workload.copies,
            final(self).topology.sessions == old(self).topology.sessions,
            final(self).handoffs.imports == old(self).handoffs.imports,
            final(self).handoffs.imported_sources == old(self).handoffs.imported_sources,
            final(self).workload.owners == old(self).workload.owners,
            final(self).store.cache == old(self).store.cache,
            final(self).topology.classes == old(self).topology.classes,
            final(self).topology.trial == old(self).topology.trial,
            final(self).handoffs.borrows == old(self).handoffs.borrows,
            final(self).paging.placing == old(self).paging.placing,
            final(self).store.blocks@ == old(self).store.blocks@,
    {
        if bid >= self.store.blocks.len() {
            return;
        }
        let (fallback, set, pages): (LedgerId, usize, Vec<Page>) = match &self.store.blocks[bid] {
            Some(b) => match &b.paged {
                Some(paged) => {
                    let mut out: Vec<Page> = Vec::new();
                    let mut i: usize = 0;
                    while i < paged.pages.len()
                        invariant
                            0 <= i <= paged.pages@.len(),
                        decreases paged.pages@.len() - i,
                    {
                        if let Location::Page(p) = paged.pages[i] {
                            out.push(p);
                        }
                        i = i + 1;
                    }
                    ((paged.ledger, paged.tag), paged.set, out)
                }
                None => return,
            },
            None => return,
        };
        if pages.len() == 0 {
            return;
        }
        let mut cur_ledger: Option<LedgerId> = None;
        let mut batch: Vec<Page> = Vec::new();
        let mut i: usize = 0;
        while i < pages.len()
            invariant
                self.inv(),
                self._ghost_held@ == old(self)._ghost_held@,
                self._ghost_priv@ == old(self)._ghost_priv@,
                self._ghost_commit@ == old(self)._ghost_commit@,
                keeps_outputs(*old(self), *self),
                self.workload.now == old(self).workload.now,
                self.topology.regions@ == old(self).topology.regions@,
                self.workload.groups == old(self).workload.groups,
                self.workload.copies == old(self).workload.copies,
                self.topology.sessions == old(self).topology.sessions,
                self.handoffs.imports == old(self).handoffs.imports,
                self.handoffs.imported_sources == old(self).handoffs.imported_sources,
                self.workload.owners == old(self).workload.owners,
                self.store.cache == old(self).store.cache,
                self.topology.classes == old(self).topology.classes,
                self.topology.trial == old(self).topology.trial,
                self.handoffs.borrows == old(self).handoffs.borrows,
                self.paging.placing == old(self).paging.placing,
                self.store.blocks@ == old(self).store.blocks@,
                0 <= i <= pages@.len(),
            decreases pages@.len() - i,
        {
            let p = pages[i];
            let owner_ledger: LedgerId = if p.arena <= 255 {
                match self.arena_ledger(p.arena as u8) {
                    Some(lidx) => *self.paging.ledgers.key_at(lidx),
                    None => fallback,
                }
            } else {
                fallback
            };
            let same = match cur_ledger {
                Some(cl) => cl.0.0 == owner_ledger.0.0 && cl.0.1 == owner_ledger.0.1 && cl.1 == owner_ledger.1,
                None => true,
            };
            if !same {
                if let Some(cl) = cur_ledger {
                    if batch.len() > 0 {
                        let mut send: Vec<Page> = Vec::new();
                        core::mem::swap(&mut send, &mut batch);
                        let ghost mid = *self;
                        let _ = self.ledger_take(cl, arena::Input::UnpinWrite { block: set, pages: send });
                        proof {
                            super::invariants::lemma_keeps_outputs_trans(*old(self), mid, *self);
                        }
                    }
                }
            }
            cur_ledger = Some(owner_ledger);
            batch.push(p);
            i = i + 1;
        }
        if let Some(cl) = cur_ledger {
            if batch.len() > 0 {
                let ghost mid = *self;
                let _ = self.ledger_take(cl, arena::Input::UnpinWrite { block: set, pages: batch });
                proof {
                    super::invariants::lemma_keeps_outputs_trans(*old(self), mid, *self);
                }
            }
        }
    }

    /// Releases copy-writer compaction pins for every paged destination block in `copies`, batching
    /// consecutive pages sharing `(owner_ledger, set)` into a single `UnpinWrite` (and thus one
    /// `Output::Fixed` notification) per page set.
    pub(crate) fn unpin_copy_writes(&mut self, copies: &Vec<super::Copy>)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self)._ghost_held@ == old(self)._ghost_held@,
            final(self)._ghost_priv@ == old(self)._ghost_priv@,
            final(self)._ghost_commit@ == old(self)._ghost_commit@,
            keeps_outputs(*old(self), *final(self)),
            final(self).workload.now == old(self).workload.now,
            final(self).topology.regions@ == old(self).topology.regions@,
            final(self).workload.groups == old(self).workload.groups,
            final(self).workload.copies == old(self).workload.copies,
            final(self).topology.sessions == old(self).topology.sessions,
            final(self).handoffs.imports == old(self).handoffs.imports,
            final(self).handoffs.imported_sources == old(self).handoffs.imported_sources,
            final(self).workload.owners == old(self).workload.owners,
            final(self).store.cache == old(self).store.cache,
            final(self).topology.classes == old(self).topology.classes,
            final(self).topology.trial == old(self).topology.trial,
            final(self).handoffs.borrows == old(self).handoffs.borrows,
            final(self).paging.placing == old(self).paging.placing,
            final(self).store.blocks@ == old(self).store.blocks@,
    {
        let mut cur_key: Option<(LedgerId, usize)> = None;
        let mut batch: Vec<Page> = Vec::new();
        let mut ci: usize = 0;
        while ci < copies.len()
            invariant
                self.inv(),
                self._ghost_held@ == old(self)._ghost_held@,
                self._ghost_priv@ == old(self)._ghost_priv@,
                self._ghost_commit@ == old(self)._ghost_commit@,
                keeps_outputs(*old(self), *self),
                self.workload.now == old(self).workload.now,
                self.topology.regions@ == old(self).topology.regions@,
                self.workload.groups == old(self).workload.groups,
                self.workload.copies == old(self).workload.copies,
                self.topology.sessions == old(self).topology.sessions,
                self.handoffs.imports == old(self).handoffs.imports,
                self.handoffs.imported_sources == old(self).handoffs.imported_sources,
                self.workload.owners == old(self).workload.owners,
                self.store.cache == old(self).store.cache,
                self.topology.classes == old(self).topology.classes,
                self.topology.trial == old(self).topology.trial,
                self.handoffs.borrows == old(self).handoffs.borrows,
                self.paging.placing == old(self).paging.placing,
                self.store.blocks@ == old(self).store.blocks@,
                0 <= ci <= copies@.len(),
            decreases copies@.len() - ci,
        {
            let bid = copies[ci].write;
            if bid < self.store.blocks.len() {
                let block_pages: Option<(LedgerId, usize, Vec<Page>)> = match &self.store.blocks[bid] {
                    Some(b) => match &b.paged {
                        Some(paged) => {
                            let mut out: Vec<Page> = Vec::new();
                            let mut pi: usize = 0;
                            while pi < paged.pages.len()
                                invariant
                                    0 <= pi <= paged.pages@.len(),
                                decreases paged.pages@.len() - pi,
                            {
                                if let Location::Page(p) = paged.pages[pi] {
                                    out.push(p);
                                }
                                pi = pi + 1;
                            }
                            Some(((paged.ledger, paged.tag), paged.set, out))
                        }
                        None => None,
                    },
                    None => None,
                };
                if let Some((fallback, set, pages)) = block_pages {
                    let mut pi: usize = 0;
                    while pi < pages.len()
                        invariant
                            self.inv(),
                            self._ghost_held@ == old(self)._ghost_held@,
                            self._ghost_priv@ == old(self)._ghost_priv@,
                            self._ghost_commit@ == old(self)._ghost_commit@,
                            keeps_outputs(*old(self), *self),
                            self.workload.now == old(self).workload.now,
                            self.topology.regions@ == old(self).topology.regions@,
                            self.workload.groups == old(self).workload.groups,
                            self.workload.copies == old(self).workload.copies,
                            self.topology.sessions == old(self).topology.sessions,
                            self.handoffs.imports == old(self).handoffs.imports,
                            self.handoffs.imported_sources == old(self).handoffs.imported_sources,
                            self.workload.owners == old(self).workload.owners,
                            self.store.cache == old(self).store.cache,
                            self.topology.classes == old(self).topology.classes,
                            self.topology.trial == old(self).topology.trial,
                            self.handoffs.borrows == old(self).handoffs.borrows,
                            self.paging.placing == old(self).paging.placing,
                            self.store.blocks@ == old(self).store.blocks@,
                            0 <= pi <= pages@.len(),
                        decreases pages@.len() - pi,
                    {
                        let p = pages[pi];
                        let owner_ledger: LedgerId = if p.arena <= 255 {
                            match self.arena_ledger(p.arena as u8) {
                                Some(lidx) => *self.paging.ledgers.key_at(lidx),
                                None => fallback,
                            }
                        } else {
                            fallback
                        };
                        let same = match cur_key {
                            Some((cl, cs)) => {
                                cl.0.0 == owner_ledger.0.0
                                    && cl.0.1 == owner_ledger.0.1
                                    && cl.1 == owner_ledger.1
                                    && cs == set
                            }
                            None => true,
                        };
                        if !same {
                            if let Some((cl, cs)) = cur_key {
                                if batch.len() > 0 {
                                    let mut send: Vec<Page> = Vec::new();
                                    core::mem::swap(&mut send, &mut batch);
                                    let ghost mid = *self;
                                    let _ = self.ledger_take(
                                        cl,
                                        arena::Input::UnpinWrite { block: cs, pages: send },
                                    );
                                    proof {
                                        super::invariants::lemma_keeps_outputs_trans(*old(self), mid, *self);
                                    }
                                }
                            }
                        }
                        cur_key = Some((owner_ledger, set));
                        batch.push(p);
                        pi = pi + 1;
                    }
                }
            }
            ci = ci + 1;
        }
        if let Some((cl, cs)) = cur_key {
            if batch.len() > 0 {
                let ghost mid = *self;
                let _ = self.ledger_take(cl, arena::Input::UnpinWrite { block: cs, pages: batch });
                proof {
                    super::invariants::lemma_keeps_outputs_trans(*old(self), mid, *self);
                }
            }
        }
    }

    /// Removes the per-page publish pin on `page` in `rw_ledger` once `ro_ledger` holds no
    /// remaining external flights or open/pending publish demands sourcing `page` (`#1433` A1).
    fn maybe_unpin_publish(
        &mut self,
        rw_ledger: LedgerId,
        ro_ledger: LedgerId,
        set: usize,
        page: Page,
    )
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self)._ghost_held@ == old(self)._ghost_held@,
            final(self)._ghost_priv@ == old(self)._ghost_priv@,
            final(self)._ghost_commit@ == old(self)._ghost_commit@,
            keeps_outputs(*old(self), *final(self)),
            final(self).workload.now == old(self).workload.now,
            final(self).topology.regions@ == old(self).topology.regions@,
            final(self).workload.groups == old(self).workload.groups,
            final(self).workload.owners == old(self).workload.owners,
            final(self).store.cache == old(self).store.cache,
            final(self).workload.copies == old(self).workload.copies,
            final(self).topology.sessions == old(self).topology.sessions,
            final(self).handoffs.imports == old(self).handoffs.imports,
            final(self).handoffs.imported_sources == old(self).handoffs.imported_sources,
            final(self).topology.classes == old(self).topology.classes,
            final(self).topology.trial == old(self).topology.trial,
            final(self).handoffs.borrows == old(self).handoffs.borrows,
            final(self).handoffs.lends == old(self).handoffs.lends,
            final(self).paging.placing == old(self).paging.placing,
            final(self).store.blocks@ == old(self).store.blocks@,
    {
        if rw_ledger.0.0 == ro_ledger.0.0
            && rw_ledger.0.1 == ro_ledger.0.1
            && rw_ledger.1 == ro_ledger.1
        {
            return;
        }
        let still_pending = match self.paging.ledger_find(ro_ledger) {
            Some(lidx) => {
                proof {
                    self.paging.ledgers.lemma_map_view_at(lidx as int);
                }
                self.paging.ledgers.val_at(lidx).has_external_publish_for_page(page)
            }
            None => false,
        };
        if !still_pending {
            let mut pages: Vec<Page> = Vec::new();
            pages.push(page);
            let _ = self.ledger_take(
                rw_ledger,
                arena::Input::UnpinPages { block: set, pages },
            );
        }
    }

    /// Cancels any unstarted cross-ledger `Publish` demand referencing `page` in `ro_ledger`.
    fn cancel_external_publish_in(&mut self, ro_ledger: LedgerId, page: Page)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self)._ghost_held@ == old(self)._ghost_held@,
            final(self)._ghost_priv@ == old(self)._ghost_priv@,
            final(self)._ghost_commit@ == old(self)._ghost_commit@,
            keeps_outputs(*old(self), *final(self)),
            final(self).workload.now == old(self).workload.now,
            final(self).topology.regions@ == old(self).topology.regions@,
            final(self).workload.groups == old(self).workload.groups,
            final(self).workload.owners == old(self).workload.owners,
            final(self).store.cache == old(self).store.cache,
            final(self).workload.copies == old(self).workload.copies,
            final(self).topology.sessions == old(self).topology.sessions,
            final(self).handoffs.imports == old(self).handoffs.imports,
            final(self).handoffs.imported_sources == old(self).handoffs.imported_sources,
            final(self).topology.classes == old(self).topology.classes,
            final(self).topology.trial == old(self).topology.trial,
            final(self).handoffs.borrows == old(self).handoffs.borrows,
            final(self).handoffs.lends == old(self).handoffs.lends,
            final(self).paging.placing == old(self).paging.placing,
            final(self).store.blocks@ == old(self).store.blocks@,
    {
        let lidx = match self.paging.ledger_find(ro_ledger) {
            Some(idx) => idx,
            None => return,
        };
        proof {
            self.paging.ledgers.lemma_map_view_at(lidx as int);
        }
        if !self.paging.ledgers.val_at(lidx).has_publish_demand_for_page(page) {
            return;
        }
        let ghost pre_ledgers_map = self.paging.ledgers;
        let ghost pre_ledgers = self.paging.ledgers.map_view();
        proof {
            assert(pre_ledgers.dom().contains(ro_ledger));
        }
        let mut ledger = match self.paging.ledgers.remove(&ro_ledger) {
            Some(l) => l,
            None => return,
        };
        proof {
            assert(pre_ledgers.dom().contains(ro_ledger));
            assert(ledger == pre_ledgers[ro_ledger]);
        }
        ledger.cancel_external_publish(page);
        let _ = self.paging.ledgers.insert(ro_ledger, ledger);
        proof {
            assert forall|q: LedgerId| #[trigger] self.paging.ledgers.dom_spec().contains(q) implies {
                &&& self.paging.ledgers.map_view()[q].wf()
                &&& self.paging.ledgers.map_view()[q].spec_ledger() == q
            } by {
                if q != ro_ledger {
                    assert(pre_ledgers.dom().contains(q));
                }
            };
            super::lemma_extents_unheld_sound_monotone_ledgers(
                pre_ledgers,
                self.paging.ledgers.map_view(),
                self.paging.places.map_view(),
                self.store.blocks@,
                self.store.cache.vals_spec(),
                self.handoffs.imported_by_block.dom_spec(),
            );
            assert forall|q: LedgerId, id: u64|
                pre_ledgers_map.dom_spec().contains(q)
                    && (#[trigger] pre_ledgers_map.map_view()[q].spec_flight_set(id)).is_some()
            implies self.paging.ledgers.dom_spec().contains(q)
                && self.paging.ledgers.map_view()[q].spec_flight_set(id)
                    == pre_ledgers_map.map_view()[q].spec_flight_set(id)
            by {
                if q == ro_ledger {
                    arena::Arenas::lemma_same_flights_same_flight_set(
                        pre_ledgers[ro_ledger],
                        self.paging.ledgers.map_view()[ro_ledger],
                        id,
                    );
                } else {
                    assert(self.paging.ledgers.map_view()[q] == pre_ledgers[q]);
                }
            };
            super::lemma_held_ends_sound_ledgers_preserved(
                self.store.blocks,
                self.workload.copies,
                self.handoffs.borrows,
                self.paging.held_ends,
                pre_ledgers_map,
                self.paging.ledgers,
                self.handoffs.imported_sources,
                self.read_sets,
            );
        }
    }

    /// An external cross-ledger publish move in `ro_ledger` ended without repointing (copy failed
    /// or block released in flight): if `released`, releases `from` in its owning ledger under
    /// `after`, then clears the per-page publish pin on `from` once no publish remains for it.
    fn external_ended(
        &mut self,
        ro_ledger: LedgerId,
        set: usize,
        from: Page,
        released: bool,
        after: Vec<arena::Stamp>,
    )
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self)._ghost_held@ == old(self)._ghost_held@,
            final(self)._ghost_priv@ == old(self)._ghost_priv@,
            final(self)._ghost_commit@ == old(self)._ghost_commit@,
            keeps_outputs(*old(self), *final(self)),
            final(self).workload.now == old(self).workload.now,
            final(self).topology.regions@ == old(self).topology.regions@,
            final(self).workload.groups == old(self).workload.groups,
            final(self).workload.owners == old(self).workload.owners,
            final(self).workload.copies == old(self).workload.copies,
            final(self).topology.sessions == old(self).topology.sessions,
            final(self).handoffs.imports == old(self).handoffs.imports,
            final(self).handoffs.borrows == old(self).handoffs.borrows,
            final(self).paging.placing == old(self).paging.placing,
            final(self).store.blocks@ == old(self).store.blocks@,
    {
        if from.arena > 255 {
            return;
        }
        let rw_ledger = match self.arena_ledger(from.arena as u8) {
            Some(lidx) => *self.paging.ledgers.key_at(lidx),
            None => return,
        };
        if released {
            let mut rel: Vec<Page> = Vec::new();
            rel.push(from);
            let _ = self.ledger_take(
                rw_ledger,
                arena::Input::Release { block: set, pages: rel, after },
            );
        }
        self.maybe_unpin_publish(rw_ledger, ro_ledger, set, from);
    }

    /// Checks in O(1) whether cached block `bid` appears in its cache entry's `device` list with
    /// no sibling copy already reporting `ro_arena` as its region. When `Some((cidx, d0))`,
    /// rehoming `bid`'s `paged.arena` to `ro_arena` preserves `cache_entries_wf`.
    #[verifier::spinoff_prover]
    fn rehome_published_arena(&self, bid: BlockId, ro_arena: u8) -> (res: Option<(usize, usize)>)
        requires
            self.inv(),
            (bid as int) < self.store.blocks@.len(),
            self.store.blocks@[bid as int].is_some(),
        ensures
            match res {
                Some((cidx, d0)) => {
                    &&& cidx < self.store.cache.vals_spec().len()
                    &&& d0 < self.store.cache.vals_spec()[cidx as int].device@.len()
                    &&& self.store.cache.vals_spec()[cidx as int].device@[d0 as int].0 == bid
                    &&& forall|k: int|
                        0 <= k < self.store.cache.vals_spec()[cidx as int].device@.len()
                            && self.store.cache.vals_spec()[cidx as int].device@[k].0 != bid
                        ==> self.store.region_spec(
                            (#[trigger] self.store.cache.vals_spec()[cidx as int].device@[k]).0
                        ) != ro_arena
                }
                None => true,
            },
    {
        let key = match self.store.cached(bid) {
            Some(k) => k,
            None => return None,
        };
        let cidx = match self.store.cache_find(&key) {
            Some(c) => c,
            None => return None,
        };
        proof {
            self.store.cache.lemma_wf_lens();
        }
        let dev_len = self.store.cache.val_at(cidx).device.len();
        let mut found_d: Option<usize> = None;
        let mut collision = false;
        let mut di: usize = 0;
        while di < dev_len
            invariant
                self.inv(),
                cidx < self.store.cache.keys_spec().len(),
                cidx < self.store.cache.vals_spec().len(),
                dev_len == self.store.cache.vals_spec()[cidx as int].device@.len(),
                0 <= di <= dev_len,
                match found_d {
                    Some(d0) => d0 < dev_len
                        && self.store.cache.vals_spec()[cidx as int].device@[d0 as int].0 == bid,
                    None => true,
                },
                !collision ==> forall|k: int|
                    0 <= k < di
                        && self.store.cache.vals_spec()[cidx as int].device@[k].0 != bid
                    ==> self.store.region_spec(
                        (#[trigger] self.store.cache.vals_spec()[cidx as int].device@[k]).0
                    ) != ro_arena,
            decreases dev_len - di,
        {
            let other = self.store.cache.val_at(cidx).device[di].0;
            if other == bid {
                found_d = Some(di);
            } else if self.store.region(other) == ro_arena {
                collision = true;
            }
            di = di + 1;
        }
        if let Some(d0) = found_d {
            if !collision {
                return Some((cidx, d0));
            }
        }
        None
    }

    /// Rehomes a fully published paged block's `paged.arena` from its original epoch-private
    /// `kv_rw` to its physical `kv_ro` arena (`ro_arena`) when `bid` is cached with no sibling
    /// copy already claiming `ro_arena`. Closing the old `kv_rw` then leaves zero stale `region()`
    /// references that could alias onto a newly opened region reusing that slot.
    #[verifier::spinoff_prover]
    fn rehome_published_block(&mut self, bid: BlockId, ro_arena: u8)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self)._ghost_held@ == old(self)._ghost_held@,
            final(self)._ghost_priv@ == old(self)._ghost_priv@,
            final(self)._ghost_commit@ == old(self)._ghost_commit@,
            keeps_outputs(*old(self), *final(self)),
            final(self).workload.now == old(self).workload.now,
            final(self).topology.regions@ == old(self).topology.regions@,
            final(self).workload.groups == old(self).workload.groups,
            final(self).workload.owners == old(self).workload.owners,
            final(self).workload.copies == old(self).workload.copies,
            final(self).topology.sessions == old(self).topology.sessions,
            final(self).handoffs.imports == old(self).handoffs.imports,
            final(self).handoffs.borrows == old(self).handoffs.borrows,
            final(self).paging.placing == old(self).paging.placing,
            super::blocks_runs_monotone_free(old(self).store.blocks@, final(self).store.blocks@),
    {
        if bid >= self.store.blocks.len() {
            return;
        }
        if self.store.blocks[bid].is_none() {
            return;
        }
        let (_cidx, _d0) = match self.rehome_published_arena(bid, ro_arena) {
            Some(pair) => pair,
            None => return,
        };
        let ghost pre_blocks_vec = self.store.blocks;
        let ghost pre_blocks = self.store.blocks@;
        let ghost pre_host = *self;
        let mut slot = self.store.blocks[bid].take();
        if let Some(mut b) = slot {
            if let Some(mut paged) = b.paged {
                paged.arena = ro_arena;
                b.paged = Some(paged);
            }
            slot = Some(b);
        }
        self.store.blocks.set(bid, slot);
        proof {
            super::swap::lemma_host_lent_meta(pre_host, *self);
            super::lemma_regions_covered_same_runs(self.topology.regions@, pre_blocks, self.store.blocks@);
            super::lemma_free_blocks_same_slots(self.store.free_blocks@, pre_blocks, self.store.blocks@);
            assert forall|b: BlockId| #[trigger] block_refs_ok_fields(
                self.store.blocks@,
                self._ghost_held@,
                self.store.cache.vals_spec(),
                self.workload.owners.vals_spec(),
                self.workload.groups.vals_spec(),
                self.store.holds.vals_spec(),
                self.handoffs.borrows.vals_spec(),
                self.paging.placing.vals_spec(),
                self.workload.copies.vals_spec(),
                self.handoffs.imported_sources.vals_spec(),
                b,
            ) by {
                assert(block_refs_ok_fields(
                    pre_blocks,
                    self._ghost_held@,
                    self.store.cache.vals_spec(),
                    self.workload.owners.vals_spec(),
                    self.workload.groups.vals_spec(),
                    self.store.holds.vals_spec(),
                    self.handoffs.borrows.vals_spec(),
                    self.paging.placing.vals_spec(),
                    self.workload.copies.vals_spec(),
                    self.handoffs.imported_sources.vals_spec(),
                    b,
                ));
            };
            assert forall|ci: int, d1: int, d2: int|
                #![trigger self.store.cache.vals_spec()[ci].device@[d1], self.store.cache.vals_spec()[ci].device@[d2]]
                0 <= ci < self.store.cache.vals_spec().len()
                    && 0 <= d1 < self.store.cache.vals_spec()[ci].device@.len()
                    && 0 <= d2 < self.store.cache.vals_spec()[ci].device@.len()
                    && d1 != d2
                    && self.store.cache.vals_spec()[ci].device@[d1].0 == bid
                implies {
                    let other = self.store.cache.vals_spec()[ci].device@[d2].0;
                    (other as int) < self.store.blocks@.len()
                        && self.store.blocks@[other as int].is_some()
                        && (bid as int) < self.store.blocks@.len()
                        && self.store.blocks@[bid as int].is_some()
                        && self.store.blocks@[other as int].unwrap().region_spec()
                            != self.store.blocks@[bid as int].unwrap().region_spec()
                }
            by {
                assert(block_roles_ok_fields(
                    self.store.cache.vals_spec(),
                    self.workload.owners.vals_spec(),
                    self.workload.groups.vals_spec(),
                    self.store.holds.vals_spec(),
                    self.workload.copies.vals_spec(),
                    self.handoffs.imported_sources.vals_spec(),
                    self._ghost_held@,
                    self._ghost_priv@,
                    self._ghost_commit@,
                    bid,
                ));
                super::lemma_device_copy_unique(
                    self.store.cache.vals_spec(),
                    bid,
                    _cidx as int,
                    _d0 as int,
                    ci,
                    d1,
                );
                assert(ci == _cidx as int && d1 == _d0 as int);
                let other = self.store.cache.vals_spec()[_cidx as int].device@[d2].0;
                assert((other as int) < pre_blocks.len() && pre_blocks[other as int].is_some());
                if d1 < d2 {
                    assert(pre_blocks[bid as int].unwrap().region_spec()
                        != pre_blocks[other as int].unwrap().region_spec());
                } else {
                    assert(pre_blocks[other as int].unwrap().region_spec()
                        != pre_blocks[bid as int].unwrap().region_spec());
                }
                assert(other != bid);
                assert(self.store.blocks@[other as int] == pre_blocks[other as int]);
                if pre_blocks[bid as int].unwrap().paged.is_some() {
                    assert(self.store.blocks@[bid as int].unwrap().region_spec() == ro_arena);
                    assert(pre_blocks[other as int].unwrap().region_spec() != ro_arena);
                } else {
                    assert(self.store.blocks@[bid as int] == pre_blocks[bid as int]);
                }
            };
            super::lemma_blocks_rehome_preserves_roles_inv(
                pre_blocks,
                self.store.blocks@,
                self.store.cache.vals_spec(),
                self.workload.owners.vals_spec(),
                self.workload.owners.map_view(),
                self.workload.groups.vals_spec(),
                self.workload.copies.vals_spec(),
                bid,
            );
            lemma_blocks_meta_preserves_imported_sources(
                pre_blocks,
                self.store.blocks@,
                self.handoffs.imported_sources.keys_spec(),
                self.handoffs.imported_sources.vals_spec(),
                self.workload.owners.map_view(),
                self.topology.sessions.map_view(),
            );
            reveal(super::read_sets_inv_fields);
            reveal(super::unheld_imported_sound);
            assert(super::unheld_imported_sound(
                self.store.blocks@,
                self.handoffs.imported_sources,
                self.read_sets.unheld_imported,
            )) by {
                crate::collections::lemma_seq_sum_at(
                    self.store.cache.vals_spec()[_cidx as int].device@,
                    _d0 as int,
                    super::f_device_refs(bid),
                );
                crate::collections::lemma_seq_sum_at(
                    self.store.cache.vals_spec(),
                    _cidx as int,
                    super::f_entry_device_refs(bid),
                );
                assert(block_roles_ok_fields(
                    self.store.cache.vals_spec(),
                    self.workload.owners.vals_spec(),
                    self.workload.groups.vals_spec(),
                    self.store.holds.vals_spec(),
                    self.workload.copies.vals_spec(),
                    self.handoffs.imported_sources.vals_spec(),
                    self._ghost_held@,
                    self._ghost_priv@,
                    self._ghost_commit@,
                    bid,
                ));
                assert(seq_sum(self.handoffs.imported_sources.vals_spec(), f_bid_count(bid)) == 0);
                self.handoffs.imported_sources.lemma_wf_lens();
                assert forall|k2: super::ImportSourceKey|
                    #[trigger] self.handoffs.imported_sources.dom_spec().contains(k2)
                implies {
                    let b2 = self.handoffs.imported_sources.map_view()[k2];
                    ((b2 as int) < self.store.blocks@.len()
                        && self.store.blocks@[b2 as int].is_some()
                        && self.store.blocks@[b2 as int].unwrap().refs == 1)
                        ==> super::unheld_imported_has(
                            self.read_sets.unheld_imported,
                            (k2.client, self.store.blocks@[b2 as int].unwrap().region_spec()),
                            k2,
                        )
                } by {
                    let b2 = self.handoffs.imported_sources.map_view()[k2];
                    let j = choose|j: int|
                        0 <= j < self.handoffs.imported_sources.keys_spec().len()
                            && self.handoffs.imported_sources.keys_spec()[j] == k2;
                    self.handoffs.imported_sources.lemma_map_view_at(j);
                    crate::collections::lemma_seq_sum_at(
                        self.handoffs.imported_sources.vals_spec(),
                        j,
                        f_bid_count(bid),
                    );
                    assert(b2 != bid);
                    if (b2 as int) < self.store.blocks@.len() {
                        assert(self.store.blocks@[b2 as int] == pre_blocks[b2 as int]);
                    }
                };
            };
            super::lemma_read_sets_inv_blocks_same_set_imp(
                pre_blocks_vec,
                self.store.blocks,
                self.workload.copies,
                self.handoffs.borrows,
                self.paging.held_ends,
                self.paging.ledgers,
                self.handoffs.imported_sources,
                self.read_sets,
                self.read_sets,
            );
            reveal(super::extents_unheld_sound);
            assert forall|q: LedgerId, idx: u32, h: arena::Held|
                self.paging.ledgers.dom_spec().contains(q)
                    && (#[trigger] self.paging.ledgers.map_view()[q].unheld_contains_spec(idx, h))
            implies {
                &&& arena::extents::is_live(h.hold)
                &&& idx <= 255
                &&& self.paging.places.dom_spec().contains((idx, h.offset))
                &&& {
                    let b2 = self.paging.places.map_view()[(idx, h.offset)] as BlockId;
                    &&& super::block_unheld_cached_fields(self.store.blocks@, self.store.cache.vals_spec(), self.handoffs.imported_by_block.dom_spec(), b2)
                    &&& super::block_lists_place(self.store.blocks@[b2 as int].unwrap(), idx, h.offset)
                }
            } by {
                let b2 = self.paging.places.map_view()[(idx, h.offset)] as BlockId;
                if b2 == bid {
                    assert(self.store.blocks@[bid as int].unwrap().refs == pre_blocks[bid as int].unwrap().refs);
                    assert(self.store.blocks@[bid as int].unwrap().paged.is_some() == pre_blocks[bid as int].unwrap().paged.is_some());
                    if let Some(p0) = pre_blocks[bid as int].unwrap().paged {
                        assert(self.store.blocks@[bid as int].unwrap().paged.unwrap().pages@ == p0.pages@);
                    }
                } else {
                    assert(self.store.blocks@[b2 as int] == pre_blocks[b2 as int]);
                }
            };
        }
    }

    /// A page of page set `set` moved from `from` to `to` in `ro_ledger`: the block that held it
    /// there holds it at `to` from now on. For a cross-ledger publish (`rw -> ro`), releases
    /// `from` in its epoch-private mutable ledger under `after`, unpins [`arena::PUBLISH_PIN`]
    /// once no publish remains, and flips the block's owning ledger to `ro_ledger` once all its
    /// pages have left the mutable arena.
    #[verifier::spinoff_prover]
    fn repointed(
        &mut self,
        ro_ledger: LedgerId,
        set: usize,
        from: Page,
        to: Location,
        after: Vec<arena::Stamp>,
    )
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self)._ghost_held@ == old(self)._ghost_held@,
            final(self)._ghost_priv@ == old(self)._ghost_priv@,
            final(self)._ghost_commit@ == old(self)._ghost_commit@,
            keeps_outputs(*old(self), *final(self)),
            final(self).workload.now == old(self).workload.now,
            final(self).topology.regions@ == old(self).topology.regions@,
            final(self).workload.groups == old(self).workload.groups,
            final(self).workload.owners == old(self).workload.owners,
            final(self).workload.copies == old(self).workload.copies,
            final(self).topology.sessions == old(self).topology.sessions,
            final(self).handoffs.imports == old(self).handoffs.imports,
            final(self).handoffs.borrows == old(self).handoffs.borrows,
            final(self).paging.placing == old(self).paging.placing,
            super::blocks_runs_monotone_free(old(self).store.blocks@, final(self).store.blocks@),
    {
        // Peek `self.paging.places` before removing so a stale or unmatched repoint cannot erase the
        // `places` entry of another block that reused `(from.arena, from.offset)`.
        let mut matched_bid: Option<BlockId> = None;
        if let Some(pidx) = self.paging.places.find(&(from.arena, from.offset)) {
            let bid_u64 = *self.paging.places.val_at(pidx);
            if bid_u64 < self.store.blocks.len() as u64 {
                let candidate = bid_u64 as usize;
                let matches_set = match &self.store.blocks[candidate] {
                    Some(b) => match &b.paged {
                        Some(paged) => {
                            if paged.set == set {
                                let mut has_from = false;
                                let mut k: usize = 0;
                                while k < paged.pages.len()
                                    invariant
                                        0 <= k <= paged.pages@.len(),
                                    decreases paged.pages@.len() - k,
                                {
                                    if at_place(paged.pages[k], from) {
                                        has_from = true;
                                    }
                                    k = k + 1;
                                }
                                has_from
                            } else {
                                false
                            }
                        }
                        None => false,
                    },
                    None => false,
                };
                if matches_set {
                    matched_bid = Some(candidate);
                }
            }
        }
        let bid = match matched_bid {
            Some(b) => b,
            None => {
                // `ro_ledger` just transitioned `to` from `Hold::Moving` to `Hold::Live(set)`,
                // but no live block owns `from` under `set` anymore. Release `to` immediately so
                // it cannot remain orphaned in `ro_ledger` forever.
                if let Location::Page(q) = to {
                    let mut rel: Vec<Page> = Vec::new();
                    rel.push(q);
                    let _ = self.ledger_take(
                        ro_ledger,
                        arena::Input::Release { block: set, pages: rel, after: Vec::new() },
                    );
                }
                return;
            }
        };
        self.clear_block_unheld(bid);
        self.clear_place_unheld(from.arena, from.offset);
        if let Location::Page(q) = to {
            self.clear_place_unheld(q.arena, q.offset);
        }
        let ghost pre_places = self.paging.places.map_view();
        let _ = self.paging.places.remove(&(from.arena, from.offset));
        let ghost pre_blocks_vec = self.store.blocks;
        let ghost pre_blocks = self.store.blocks@;
        let mut republish: Option<u8> = None;
        let mut cross_release: Option<(LedgerId, bool)> = None;
        let mut moved_indices: Vec<usize> = Vec::new();
        let mut num_pages: usize = 0;
        let mut rw_region: u8 = 0;
        let mut has_rw_region = false;
        let ghost pre_host = *self;
        let mut slot = self.store.blocks[bid].take();
        if let Some(mut b) = slot {
            if let Some(mut paged) = b.paged {
                if paged.set == set {
                    let old_ledger = (paged.ledger, paged.tag);
                    num_pages = paged.pages.len();
                    rw_region = paged.arena;
                    has_rw_region = true;
                    let mut i: usize = 0;
                    while i < paged.pages.len()
                        invariant
                            0 <= i <= paged.pages@.len(),
                        decreases paged.pages@.len() - i,
                    {
                        if at_place(paged.pages[i], from) {
                            paged.pages.set(i, to);
                            moved_indices.push(i);
                        }
                        i = i + 1;
                    }
                    if let Location::Page(q) = to {
                        let _ = self.paging.places.insert((q.arena, q.offset), bid as u64);
                    }
                    let cross = old_ledger.0.0 != ro_ledger.0.0
                        || old_ledger.0.1 != ro_ledger.0.1
                        || old_ledger.1 != ro_ledger.1;
                    if cross {
                        let mut has_remaining_rw = false;
                        let mut k: usize = 0;
                        while k < paged.pages.len()
                            invariant
                                0 <= k <= paged.pages@.len(),
                            decreases paged.pages@.len() - k,
                        {
                            if let Location::Page(p) = paged.pages[k] {
                                if p.arena == paged.arena as u32 {
                                    has_remaining_rw = true;
                                }
                            }
                            k = k + 1;
                        }
                        if !has_remaining_rw {
                            paged.ledger = ro_ledger.0;
                            paged.tag = ro_ledger.1;
                        }
                        cross_release = Some((old_ledger, has_remaining_rw));
                    } else if let Location::Page(q) = to {
                        // If compaction moved a cached non-trial block within `rw` while its
                        // initial `Publish` used the old source offset, re-queue publish from the
                        // new offset so the block never stays stranded in `rw`.
                        if b.cached.is_some()
                            && self.topology.made_by(paged.writer).is_none()
                            && q.arena == paged.arena as u32
                        {
                            republish = b.class;
                        }
                    }
                }
                b.paged = Some(paged);
            }
            slot = Some(b);
        }
        self.store.blocks.set(bid, slot);
        proof { super::swap::lemma_host_lent_meta(pre_host, *self); }
        proof {
            super::lemma_regions_covered_same_runs(self.topology.regions@, pre_blocks, self.store.blocks@);
            super::lemma_free_blocks_same_slots(self.store.free_blocks@, pre_blocks, self.store.blocks@);
            assert forall|b: BlockId| #[trigger] block_refs_ok_fields(
                self.store.blocks@,
                self._ghost_held@,
                self.store.cache.vals_spec(),
                self.workload.owners.vals_spec(),
                self.workload.groups.vals_spec(),
                self.store.holds.vals_spec(),
                self.handoffs.borrows.vals_spec(),
                self.paging.placing.vals_spec(),
                self.workload.copies.vals_spec(),
                self.handoffs.imported_sources.vals_spec(),
                b,
            ) by {
                assert(block_refs_ok_fields(
                    pre_blocks,
                    self._ghost_held@,
                    self.store.cache.vals_spec(),
                    self.workload.owners.vals_spec(),
                    self.workload.groups.vals_spec(),
                    self.store.holds.vals_spec(),
                    self.handoffs.borrows.vals_spec(),
                    self.paging.placing.vals_spec(),
                    self.workload.copies.vals_spec(),
                    self.handoffs.imported_sources.vals_spec(),
                    b,
                ));
            };
            lemma_blocks_meta_preserves_roles_inv(
                pre_blocks,
                self.store.blocks@,
                self.store.cache.vals_spec(),
                self.workload.owners.vals_spec(),
                self.workload.owners.map_view(),
                self.workload.groups.vals_spec(),
                self.workload.copies.vals_spec(),
            );
            lemma_blocks_meta_preserves_imported_sources(
                pre_blocks,
                self.store.blocks@,
                self.handoffs.imported_sources.keys_spec(),
                self.handoffs.imported_sources.vals_spec(),
                self.workload.owners.map_view(),
                self.topology.sessions.map_view(),
            );
            let ghost to_place: Option<(u32, u64)> = match to {
                Location::Page(qp) => Some((qp.arena, qp.offset)),
                Location::Tier(_) => None,
            };
            super::lemma_extents_unheld_sound_repoint(
                self.paging.ledgers.map_view(),
                pre_places,
                self.paging.places.map_view(),
                pre_blocks,
                self.store.blocks@,
                self.store.cache.vals_spec(),
                self.handoffs.imported_by_block.dom_spec(),
                bid,
                (from.arena, from.offset),
                to_place,
            );
            super::lemma_read_sets_inv_blocks_same_set(
                pre_blocks_vec,
                self.store.blocks,
                self.workload.copies,
                self.handoffs.borrows,
                self.paging.held_ends,
                self.paging.ledgers,
                self.handoffs.imported_sources,
                self.read_sets,
            );
        }
        self.mark_block_unheld(bid);
        if let Some((rw_ledger, has_remaining_rw)) = cross_release {
            if !has_remaining_rw {
                if let Location::Page(q) = to {
                    if q.arena <= 255 {
                        self.rehome_published_block(bid, q.arena as u8);
                    }
                }
            }
            // Cancel any duplicate queued publish referencing `from` before releasing `from` back
            // to `rw_ledger`, so a stale publish cannot later copy from a freed or reused offset.
            self.cancel_external_publish_in(ro_ledger, from);
            let dst_arena_opt: Option<u32> = match to {
                Location::Page(q) => Some(q.arena),
                _ if has_rw_region => match self.immutable_region_for(rw_region) {
                    Some(dst) => Some(dst as u32),
                    None => None,
                },
                _ => None,
            };
            if let Some(dst_arena) = dst_arena_opt {
                if !has_remaining_rw {
                    self.remove_unpublished_for_block_pages(bid, dst_arena, num_pages);
                } else {
                    self.remove_unpublished_for_block_indices(bid, dst_arena, &moved_indices);
                }
            }
            let mut rel: Vec<Page> = Vec::new();
            rel.push(from);
            let _ = self.ledger_take(
                rw_ledger,
                arena::Input::Release { block: set, pages: rel, after },
            );
            self.maybe_unpin_publish(rw_ledger, ro_ledger, set, from);
        } else {
            // Compaction moved `from` within `rw_ledger`: cancel any unstarted external publish in
            // the paired immutable ledger that still names the old source offset `from`.
            if from.arena <= 255 {
                if let Some(ro_region) = self.immutable_region_for(from.arena as u8) {
                    if let Some(ro_lidx) = self.arena_ledger(ro_region) {
                        let ro_partner = *self.paging.ledgers.key_at(ro_lidx);
                        if ro_partner.0.0 != ro_ledger.0.0
                            || ro_partner.0.1 != ro_ledger.0.1
                            || ro_partner.1 != ro_ledger.1
                        {
                            self.cancel_external_publish_in(ro_partner, from);
                        }
                    }
                }
            }
            if let Some(class) = republish {
                // If every compacted page of `bid` is already parked in `unpublished` with
                // `retry_pending == false`, refresh its source offset in place in O(1) instead of
                // spamming a full `kv_ro` with another doomed `Publish` round-trip. Otherwise
                // clear stale unpublished entries for `bid` and publish immediately from the new
                // post-compaction offsets.
                let mut refreshed_in_place = false;
                if let Location::Page(q) = to {
                    if has_rw_region {
                        if let Some(dst) = self.immutable_region_for(rw_region) {
                            if self.refresh_unpublished_after_compaction(
                                bid,
                                dst as u32,
                                &moved_indices,
                                q,
                            ) {
                                refreshed_in_place = true;
                            } else {
                                self.remove_unpublished_for_block_pages(bid, dst as u32, num_pages);
                            }
                        }
                    }
                }
                if !refreshed_in_place {
                    self.publish_block_if_dual(OwnerId(0), class, 0, bid);
                }
            }
        }
    }

    /// The page sets of `demands` found no room: their blocks are given up, and their requests
    /// complete short.
    fn short(&mut self, demands: Vec<(BlockId, Demand)>)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            held_eq(final(self)._ghost_held@, old(self)._ghost_held@),
            held_eq(final(self)._ghost_priv@, old(self)._ghost_priv@),
            final(self)._ghost_commit@ == old(self)._ghost_commit@,
            keeps_outputs(*old(self), *final(self)),
            final(self).workload.now == old(self).workload.now,
            final(self).topology.regions@.len() == old(self).topology.regions@.len(),
            super::regions_units_le(old(self).topology.regions@, final(self).topology.regions@),
            final(self).workload.groups == old(self).workload.groups,
            final(self).topology.sessions == old(self).topology.sessions,
            final(self).handoffs.imports.dom_spec().subset_of(old(self).handoffs.imports.dom_spec()),
            final(self).workload.owners.dom_spec() =~= old(self).workload.owners.dom_spec(),
            final(self).workload.copies.dom_spec().subset_of(old(self).workload.copies.dom_spec()),
            forall|t: (QueueId, RequestId)| #[trigger] final(self).workload.copies.dom_spec().contains(t) ==> (
                old(self).workload.copies.dom_spec().contains(t)
                && final(self).workload.copies.map_view()[t] == old(self).workload.copies.map_view()[t]
            ),
            super::reclaim_frame(*old(self), *final(self)),
    {
        let mut i: usize = 0;
        while i < demands.len()
            invariant
                self.inv(),
                held_eq(self._ghost_held@, old(self)._ghost_held@),
                held_eq(self._ghost_priv@, old(self)._ghost_priv@),
                self._ghost_commit@ == old(self)._ghost_commit@,
                keeps_outputs(*old(self), *self),
                self.workload.now == old(self).workload.now,
                self.topology.regions@.len() == old(self).topology.regions@.len(),
                super::regions_units_le(old(self).topology.regions@, self.topology.regions@),
                self.workload.groups == old(self).workload.groups,
                self.topology.sessions == old(self).topology.sessions,
                self.handoffs.imports.dom_spec().subset_of(old(self).handoffs.imports.dom_spec()),
                self.workload.owners.dom_spec() =~= old(self).workload.owners.dom_spec(),
                self.workload.copies.dom_spec().subset_of(old(self).workload.copies.dom_spec()),
                forall|t: (QueueId, RequestId)| #[trigger] self.workload.copies.dom_spec().contains(t) ==> (
                    old(self).workload.copies.dom_spec().contains(t)
                    && self.workload.copies.map_view()[t] == old(self).workload.copies.map_view()[t]
                ),
                super::reclaim_frame(*old(self), *self),
                0 <= i <= demands@.len(),
            decreases demands@.len() - i,
        {
            // The demands of a set are listed one after another: the first of them gives it up.
            let ghost pre_rm = *self;
            let demand_arena = demands[i].1.arena;
            if let Some(placing) = self.placing_remove(demands[i].0 as u64) {
                let ghost after_rm = self._ghost_held@;
                let ghost pre_gp = self._ghost_priv@;
                let ghost pre_gc = self._ghost_commit@;
                let client = placing.queue.0;
                let task = (placing.queue, placing.request);
                let growing = match placing.then {
                    Continuation::Grow { .. } => true,
                    _ => false,
                };
                // A request that copies into the set gives its copies up, and with them what they
                // read and write; a task that would write them never starts. A request asked for
                // several sets responds once, at its first set short.
                proof {
                    assert forall|b: BlockId| #[trigger] held_at(pre_gp, b) <= held_at(after_rm, b)
                    by {
                        assert(block_roles_ok_fields(
                            self.store.cache.vals_spec(),
                            self.workload.owners.vals_spec(),
                            self.workload.groups.vals_spec(),
                            self.store.holds.vals_spec(),
                            self.workload.copies.vals_spec(),
                            self.handoffs.imported_sources.vals_spec(),
                            after_rm,
                            pre_gp,
                            pre_gc,
                            b,
                        ));
                    };
                    assert forall|b: BlockId| #[trigger] held_at(pre_gc, b) <= held_at(after_rm, b)
                    by {
                        assert(block_roles_ok_fields(
                            self.store.cache.vals_spec(),
                            self.workload.owners.vals_spec(),
                            self.workload.groups.vals_spec(),
                            self.store.holds.vals_spec(),
                            self.workload.copies.vals_spec(),
                            self.handoffs.imported_sources.vals_spec(),
                            after_rm,
                            pre_gp,
                            pre_gc,
                            b,
                        ));
                    };
                    assert forall|b: BlockId| #[trigger] held_at(pre_gp, b) <= held_at(old(self)._ghost_held@, b)
                    by {
                        assert(block_roles_ok_fields(
                            pre_rm.store.cache.vals_spec(),
                            pre_rm.workload.owners.vals_spec(),
                            pre_rm.workload.groups.vals_spec(),
                            pre_rm.store.holds.vals_spec(),
                            pre_rm.workload.copies.vals_spec(),
                            pre_rm.handoffs.imported_sources.vals_spec(),
                            pre_rm._ghost_held@,
                            pre_rm._ghost_priv@,
                            pre_rm._ghost_commit@,
                            b,
                        ));
                    };
                    assert forall|b: BlockId| #[trigger] held_at(pre_gc, b) <= held_at(old(self)._ghost_held@, b)
                    by {
                        assert(block_roles_ok_fields(
                            pre_rm.store.cache.vals_spec(),
                            pre_rm.workload.owners.vals_spec(),
                            pre_rm.workload.groups.vals_spec(),
                            pre_rm.store.holds.vals_spec(),
                            pre_rm.workload.copies.vals_spec(),
                            pre_rm.handoffs.imported_sources.vals_spec(),
                            pre_rm._ghost_held@,
                            pre_rm._ghost_priv@,
                            pre_rm._ghost_commit@,
                            b,
                        ));
                    };
                }
                let mut answered = growing;
                if !growing {
                    if let Some(copies) = self.copies_remove(task) {
                        let ghost pre_unpin = *self;
                        self.unpin_copy_writes(&copies);
                        proof {
                            super::invariants::lemma_keeps_outputs_trans(*old(self), pre_unpin, *self);
                        }
                        answered = true;
                        let mut rest = copies;
                        let ghost orig_copies = rest@;
                        super::util::vec_reverse(&mut rest);
                        proof {
                            super::lemma_copy_list_refs_reverse(orig_copies, rest@);
                            super::lemma_copy_list_write_refs_reverse(orig_copies, rest@);
                        }
                        while rest.len() > 0
                            invariant
                                self.inv(),
                                keeps_outputs(*old(self), *self),
                                self.workload.now == old(self).workload.now,
                                self.topology.regions@.len() == old(self).topology.regions@.len(),
                                super::regions_units_le(old(self).topology.regions@, self.topology.regions@),
                                self.workload.groups == old(self).workload.groups,
                                self.topology.sessions == old(self).topology.sessions,
                                self.handoffs.imports.dom_spec().subset_of(old(self).handoffs.imports.dom_spec()),
                                self.workload.owners.dom_spec() =~= old(self).workload.owners.dom_spec(),
                                self.workload.copies.dom_spec().subset_of(old(self).workload.copies.dom_spec()),
                                forall|t: (QueueId, RequestId)| #[trigger] self.workload.copies.dom_spec().contains(t) ==> (
                                    old(self).workload.copies.dom_spec().contains(t)
                                    && self.workload.copies.map_view()[t] == old(self).workload.copies.map_view()[t]
                                ),
                                super::reclaim_frame(*old(self), *self),
                                self._ghost_commit@ == pre_gc,
                                forall|b: BlockId| #[trigger] held_at(pre_gp, b) <= held_at(after_rm, b),
                                forall|b: BlockId| #[trigger] held_at(pre_gc, b) <= held_at(after_rm, b),
                                forall|b: BlockId| #[trigger] held_at(pre_gp, b) <= held_at(old(self)._ghost_held@, b),
                                forall|b: BlockId| #[trigger] held_at(pre_gc, b) <= held_at(old(self)._ghost_held@, b),
                                forall|b: BlockId| #[trigger] held_at(self._ghost_held@, b)
                                    == held_at(after_rm, b) + copy_list_refs(rest@, b),
                                forall|b: BlockId| #[trigger] held_at(self._ghost_priv@, b)
                                    == held_at(pre_gp, b) + copy_list_priv_write_refs(rest@, b),
                            decreases rest@.len(),
                        {
                            let ghost pre_rest = rest@;
                            if let Some(copy) = rest.pop() {
                                proof {
                                    assert(pre_rest.drop_last() =~= rest@);
                                    assert(pre_rest.last() == copy);
                                    assert forall|b: BlockId|
                                        copy_list_refs(pre_rest, b)
                                            == copy_list_refs(rest@, b) + super::copy_refs(copy, b)
                                        && copy_list_priv_write_refs(pre_rest, b)
                                            == copy_list_priv_write_refs(rest@, b) + copy_priv_write_refs(copy, b)
                                        && copy_list_priv_write_refs(rest@, b) <= copy_list_refs(rest@, b)
                                    by {
                                        crate::collections::lemma_seq_sum_le(
                                            rest@,
                                            f_copy_priv_write_refs(b),
                                            f_copy_refs(b),
                                        );
                                    };
                                }
                                self.drop_copy(client, copy);
                            }
                        }
                    }
                    if let Some(imp) = self.imports_remove(task) {
                        let _ = self.responses_remove(task);
                        if let Some(oidx) = self.workload.owners_find(client, placing.owner) {
                            self.owner_set_moving(oidx, false);
                        }
                        if imp.follow {
                            if self.follows_remove(task).is_some() && imp.lender.endpoint.is_some() {
                                self.outbox.asked.push_back(super::machine::Output::StopFollowRemote {
                                    queue: task.0,
                                    request: task.1,
                                });
                            }
                        }
                    }
                }
                let mut k: usize = 0;
                while k < placing.blocks.len()
                    invariant
                        self.inv(),
                        keeps_outputs(*old(self), *self),
                        self.workload.now == old(self).workload.now,
                        self.topology.regions@.len() == old(self).topology.regions@.len(),
                        super::regions_units_le(old(self).topology.regions@, self.topology.regions@),
                        self.workload.groups == old(self).workload.groups,
                        self.topology.sessions == old(self).topology.sessions,
                        self.handoffs.imports.dom_spec().subset_of(old(self).handoffs.imports.dom_spec()),
                        self.workload.owners.dom_spec() =~= old(self).workload.owners.dom_spec(),
                        self.workload.copies.dom_spec().subset_of(old(self).workload.copies.dom_spec()),
                        forall|t: (QueueId, RequestId)| #[trigger] self.workload.copies.dom_spec().contains(t) ==> (
                            old(self).workload.copies.dom_spec().contains(t)
                            && self.workload.copies.map_view()[t] == old(self).workload.copies.map_view()[t]
                        ),
                        super::reclaim_frame(*old(self), *self),
                        held_eq(self._ghost_priv@, pre_gp),
                        self._ghost_commit@ == pre_gc,
                        0 <= k <= placing.blocks@.len(),
                        forall|b: BlockId| #[trigger] held_at(pre_gp, b) <= held_at(old(self)._ghost_held@, b),
                        forall|b: BlockId| #[trigger] held_at(pre_gc, b) <= held_at(old(self)._ghost_held@, b),
                        forall|b: BlockId| #[trigger] held_at(after_rm, b)
                            == held_at(old(self)._ghost_held@, b) + placing_refs(placing, b),
                        forall|b: BlockId| #[trigger] held_at(self._ghost_held@, b)
                            + seq_sum(placing.blocks@.subrange(0, k as int), f_placing_block_refs(b))
                            == held_at(after_rm, b),
                    decreases placing.blocks@.len() - k,
                {
                    let (bid, class, position, _) = placing.blocks[k];
                    if growing {
                        self.unlist(client, placing.owner, class, position, bid);
                    }
                    proof {
                        assert(placing.blocks@ =~= placing.blocks@.subrange(0, k as int)
                            + placing.blocks@.subrange(k as int, placing.blocks@.len() as int));
                        lemma_seq_sum_concat(
                            placing.blocks@.subrange(0, k as int),
                            placing.blocks@.subrange(k as int, placing.blocks@.len() as int),
                            f_placing_block_refs(bid),
                        );
                        lemma_placing_blocks_suffix_step(placing.blocks@, k as int);
                        assert(held_at(self._ghost_held@, bid) >= 1);
                    }
                    self.reclaim(bid);
                    proof {
                        assert(placing.blocks@.subrange(0, k + 1).drop_last()
                            =~= placing.blocks@.subrange(0, k as int));
                        assert(placing.blocks@.subrange(0, k + 1).last() == placing.blocks@[k as int]);
                        assert forall|b: BlockId| #[trigger] held_at(self._ghost_held@, b)
                            + seq_sum(placing.blocks@.subrange(0, k + 1), f_placing_block_refs(b))
                            == held_at(after_rm, b)
                        by {
                            lemma_seq_sum_push(
                                placing.blocks@.subrange(0, k as int),
                                placing.blocks@[k as int],
                                f_placing_block_refs(b),
                            );
                        };
                    }
                    k = k + 1;
                }
                proof {
                    assert(placing.blocks@.subrange(0, placing.blocks@.len() as int) =~= placing.blocks@);
                }
                if demand_arena <= u8::MAX as u32 {
                    self.evict_client_imported_in_region(client, demand_arena as u8);
                }
                if answered {
                    let mut rollback_pages: Vec<Page> = Vec::new();
                    self.flush_rollback_pages(Some(placing.queue), &mut rollback_pages);
                    self.complete(
                        placing.queue,
                        placing.request,
                        Completion::Shortage {
                            owner: Some(placing.owner),
                            rollback_pages,
                        },
                    );
                } else {
                    let mut unused_rollback: Vec<Page> = Vec::new();
                    self.flush_rollback_pages(None, &mut unused_rollback);
                }
            }
            i = i + 1;
        }
    }

    /// Preempts every local `Import` or `Follow` task reading lent owner `(client, owner)` that is
    /// still parked waiting for allocator page placement (`waits_placing`).
    ///
    /// A parked import has never entered `outbox.started`, yet its `copies` and `imports` entries
    /// hold references to `(client, owner)` that would otherwise force `SwapOut` to fail with
    /// `Cause::Copy`, creating a circular deadlock when `SwapOut` is needed to free the very GPU
    /// segments the parked import is waiting on. Cancelling the unstarted placement drops its
    /// `placing`, `copies`, `imports`, `responses`, `traces`, and (for follows) `follows` entries,
    /// clears `Owner::moving`, and answers the caller (`Completion::Shortage` for one-shot imports,
    /// `Completion::Followed { done: true }` for follows) so it retries cleanly once segments free.
    /// Any late allocator answer for a removed placement set is released harmlessly by `placed()`
    /// or ignored by `short()`. Actively running (`!waits_placing`) copies already hold all their
    /// destination pages and are left untouched so `lend_read` continues to return `Cause::Copy`.
    #[verifier::spinoff_prover]
    pub(crate) fn cancel_placing_reads(&mut self, client: ClientId, owner: OwnerId)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            held_eq(final(self)._ghost_held@, old(self)._ghost_held@),
            held_eq(final(self)._ghost_priv@, old(self)._ghost_priv@),
            final(self)._ghost_commit@ == old(self)._ghost_commit@,
            keeps_outputs(*old(self), *final(self)),
            final(self).workload.now == old(self).workload.now,
            final(self).topology.regions@.len() == old(self).topology.regions@.len(),
            final(self).workload.copies.dom_spec().subset_of(old(self).workload.copies.dom_spec()),
    {
        let mut tasks: Vec<(QueueId, RequestId)> = Vec::new();
        let mut ii: usize = 0;
        while ii < self.handoffs.imports.len()
            invariant
                self.inv(),
                *self == *old(self),
                0 <= ii <= self.handoffs.imports.keys_spec().len(),
            decreases self.handoffs.imports.keys_spec().len() - ii,
        {
            let task = *self.handoffs.imports.key_at(ii);
            let imp = self.handoffs.imports.val_at(ii);
            if imp.lender.endpoint.is_none()
                && imp.lender.session == client
                && imp.lender.owner.0 == owner.0
                && self.waits_placing(task)
            {
                tasks.push(task);
            }
            ii = ii + 1;
        }
        let mut ti: usize = 0;
        while ti < tasks.len()
            invariant
                self.inv(),
                held_eq(self._ghost_held@, old(self)._ghost_held@),
                held_eq(self._ghost_priv@, old(self)._ghost_priv@),
                self._ghost_commit@ == old(self)._ghost_commit@,
                keeps_outputs(*old(self), *self),
                self.workload.now == old(self).workload.now,
                self.topology.regions@.len() == old(self).topology.regions@.len(),
                self.workload.copies.dom_spec().subset_of(old(self).workload.copies.dom_spec()),
                0 <= ti <= tasks@.len(),
            decreases tasks@.len() - ti,
        {
            self.cancel_placing_import(tasks[ti]);
            ti = ti + 1;
        }
    }

    /// Drops one unstarted (`waits_placing`) local import or follow task, reclaiming its unplaced
    /// blocks and copy references, clearing `Owner::moving`, and answering its queue pair.
    #[verifier::spinoff_prover]
    fn cancel_placing_import(&mut self, task: (QueueId, RequestId))
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            held_eq(final(self)._ghost_held@, old(self)._ghost_held@),
            held_eq(final(self)._ghost_priv@, old(self)._ghost_priv@),
            final(self)._ghost_commit@ == old(self)._ghost_commit@,
            keeps_outputs(*old(self), *final(self)),
            final(self).workload.now == old(self).workload.now,
            final(self).topology.regions@.len() == old(self).topology.regions@.len(),
            final(self).workload.copies.dom_spec().subset_of(old(self).workload.copies.dom_spec()),
    {
        let imp_client = task.0.0;
        let mut sets: Vec<u64> = Vec::new();
        let mut pi: usize = 0;
        while pi < self.paging.placing.len()
            invariant
                self.inv(),
                *self == *old(self),
                0 <= pi <= self.paging.placing.keys_spec().len(),
            decreases self.paging.placing.keys_spec().len() - pi,
        {
            let p = self.paging.placing.val_at(pi);
            if p.queue.0 == task.0.0 && p.queue.1 == task.0.1 && p.request.0 == task.1.0 {
                sets.push(*self.paging.placing.key_at(pi));
            }
            pi = pi + 1;
        }
        let mut si: usize = 0;
        while si < sets.len()
            invariant
                self.inv(),
                held_eq(self._ghost_held@, old(self)._ghost_held@),
                held_eq(self._ghost_priv@, old(self)._ghost_priv@),
                self._ghost_commit@ == old(self)._ghost_commit@,
                keeps_outputs(*old(self), *self),
                self.workload.now == old(self).workload.now,
                self.topology.regions@.len() == old(self).topology.regions@.len(),
                self.workload.copies == old(self).workload.copies,
                0 <= si <= sets@.len(),
            decreases sets@.len() - si,
        {
            let ghost pre_rm = *self;
            if let Some(placing) = self.placing_remove(sets[si]) {
                let ghost after_rm = self._ghost_held@;
                proof {
                    assert forall|bid: BlockId| #[trigger] held_at(old(self)._ghost_priv@, bid)
                        <= held_at(old(self)._ghost_held@, bid)
                    by {
                        assert(block_roles_ok_fields(
                            pre_rm.store.cache.vals_spec(),
                            pre_rm.workload.owners.vals_spec(),
                            pre_rm.workload.groups.vals_spec(),
                            pre_rm.store.holds.vals_spec(),
                            pre_rm.workload.copies.vals_spec(),
                            pre_rm.handoffs.imported_sources.vals_spec(),
                            pre_rm._ghost_held@,
                            pre_rm._ghost_priv@,
                            pre_rm._ghost_commit@,
                            bid,
                        ));
                    };
                    assert forall|bid: BlockId| #[trigger] held_at(old(self)._ghost_commit@, bid)
                        <= held_at(old(self)._ghost_held@, bid)
                    by {
                        assert(block_roles_ok_fields(
                            pre_rm.store.cache.vals_spec(),
                            pre_rm.workload.owners.vals_spec(),
                            pre_rm.workload.groups.vals_spec(),
                            pre_rm.store.holds.vals_spec(),
                            pre_rm.workload.copies.vals_spec(),
                            pre_rm.handoffs.imported_sources.vals_spec(),
                            pre_rm._ghost_held@,
                            pre_rm._ghost_priv@,
                            pre_rm._ghost_commit@,
                            bid,
                        ));
                    };
                }
                let mut b: usize = 0;
                while b < placing.blocks.len()
                    invariant
                        self.inv(),
                        held_eq(self._ghost_priv@, old(self)._ghost_priv@),
                        self._ghost_commit@ == old(self)._ghost_commit@,
                        keeps_outputs(*old(self), *self),
                        self.workload.now == old(self).workload.now,
                        self.topology.regions@.len() == old(self).topology.regions@.len(),
                        self.workload.copies == old(self).workload.copies,
                        0 <= b <= placing.blocks@.len(),
                        forall|bid: BlockId| #[trigger] held_at(old(self)._ghost_priv@, bid)
                            <= held_at(old(self)._ghost_held@, bid),
                        forall|bid: BlockId| #[trigger] held_at(old(self)._ghost_commit@, bid)
                            <= held_at(old(self)._ghost_held@, bid),
                        forall|bid: BlockId| #[trigger] held_at(after_rm, bid)
                            == held_at(old(self)._ghost_held@, bid) + placing_refs(placing, bid),
                        forall|bid: BlockId| #[trigger] held_at(self._ghost_held@, bid)
                            + seq_sum(placing.blocks@.subrange(0, b as int), f_placing_block_refs(bid))
                            == held_at(after_rm, bid),
                    decreases placing.blocks@.len() - b,
                {
                    let bid = placing.blocks[b].0;
                    proof {
                        assert(placing.blocks@ =~= placing.blocks@.subrange(0, b as int)
                            + placing.blocks@.subrange(b as int, placing.blocks@.len() as int));
                        lemma_seq_sum_concat(
                            placing.blocks@.subrange(0, b as int),
                            placing.blocks@.subrange(b as int, placing.blocks@.len() as int),
                            f_placing_block_refs(bid),
                        );
                        lemma_placing_blocks_suffix_step(placing.blocks@, b as int);
                        assert(held_at(self._ghost_held@, bid) >= 1);
                    }
                    self.reclaim(bid);
                    proof {
                        assert(placing.blocks@.subrange(0, b + 1).drop_last()
                            =~= placing.blocks@.subrange(0, b as int));
                        assert(placing.blocks@.subrange(0, b + 1).last() == placing.blocks@[b as int]);
                        assert forall|bid2: BlockId| #[trigger] held_at(self._ghost_held@, bid2)
                            + seq_sum(placing.blocks@.subrange(0, b + 1), f_placing_block_refs(bid2))
                            == held_at(after_rm, bid2)
                        by {
                            lemma_seq_sum_push(
                                placing.blocks@.subrange(0, b as int),
                                placing.blocks@[b as int],
                                f_placing_block_refs(bid2),
                            );
                        };
                    }
                    b = b + 1;
                }
                proof {
                    assert(placing.blocks@.subrange(0, placing.blocks@.len() as int) =~= placing.blocks@);
                }
            }
            si = si + 1;
        }
        let ghost pre_copies_gh = self._ghost_held@;
        let ghost pre_copies_gp = self._ghost_priv@;
        let ghost pre_copies_gc = self._ghost_commit@;
        proof {
            assert forall|b: BlockId| #[trigger] held_at(pre_copies_gp, b) <= held_at(pre_copies_gh, b)
            by {
                assert(block_roles_ok_fields(
                    self.store.cache.vals_spec(),
                    self.workload.owners.vals_spec(),
                    self.workload.groups.vals_spec(),
                    self.store.holds.vals_spec(),
                    self.workload.copies.vals_spec(),
                    self.handoffs.imported_sources.vals_spec(),
                    pre_copies_gh,
                    pre_copies_gp,
                    pre_copies_gc,
                    b,
                ));
            };
            assert forall|b: BlockId| #[trigger] held_at(pre_copies_gc, b) <= held_at(pre_copies_gh, b)
            by {
                assert(block_roles_ok_fields(
                    self.store.cache.vals_spec(),
                    self.workload.owners.vals_spec(),
                    self.workload.groups.vals_spec(),
                    self.store.holds.vals_spec(),
                    self.workload.copies.vals_spec(),
                    self.handoffs.imported_sources.vals_spec(),
                    pre_copies_gh,
                    pre_copies_gp,
                    pre_copies_gc,
                    b,
                ));
            };
        }
        if let Some(copies) = self.copies_remove(task) {
            let mut rest = copies;
            let ghost orig_copies = rest@;
            super::util::vec_reverse(&mut rest);
            proof {
                super::lemma_copy_list_refs_reverse(orig_copies, rest@);
                super::lemma_copy_list_write_refs_reverse(orig_copies, rest@);
            }
            while rest.len() > 0
                invariant
                    self.inv(),
                    keeps_outputs(*old(self), *self),
                    self.workload.now == old(self).workload.now,
                    self.topology.regions@.len() == old(self).topology.regions@.len(),
                    self.workload.copies.dom_spec().subset_of(old(self).workload.copies.dom_spec()),
                    self._ghost_commit@ == pre_copies_gc,
                    forall|b: BlockId| #[trigger] held_at(pre_copies_gp, b) <= held_at(pre_copies_gh, b),
                    forall|b: BlockId| #[trigger] held_at(pre_copies_gc, b) <= held_at(pre_copies_gh, b),
                    forall|b: BlockId| #[trigger] held_at(self._ghost_held@, b)
                        == held_at(pre_copies_gh, b) + copy_list_refs(rest@, b),
                    forall|b: BlockId| #[trigger] held_at(self._ghost_priv@, b)
                        == held_at(pre_copies_gp, b) + copy_list_priv_write_refs(rest@, b),
                decreases rest@.len(),
            {
                let ghost pre_rest = rest@;
                if let Some(copy) = rest.pop() {
                    proof {
                        assert(pre_rest.drop_last() =~= rest@);
                        assert(pre_rest.last() == copy);
                        assert forall|b: BlockId|
                            copy_list_refs(pre_rest, b)
                                == copy_list_refs(rest@, b) + super::copy_refs(copy, b)
                            && copy_list_priv_write_refs(pre_rest, b)
                                == copy_list_priv_write_refs(rest@, b) + copy_priv_write_refs(copy, b)
                            && copy_list_priv_write_refs(rest@, b) <= copy_list_refs(rest@, b)
                        by {
                            crate::collections::lemma_seq_sum_le(
                                rest@,
                                f_copy_priv_write_refs(b),
                                f_copy_refs(b),
                            );
                        };
                    }
                    self.drop_copy(imp_client, copy);
                }
            }
        }
        if let Some(imp) = self.imports_remove(task) {
            let _ = self.responses_remove(task);
            let _ = self.traces_remove(task);
            if let Some(oidx) = self.workload.owners_find(imp_client, imp.owner) {
                self.owner_set_moving(oidx, false);
            }
            if imp.follow {
                let _ = self.follows_remove(task);
                let mut unused_rollback: Vec<Page> = Vec::new();
                self.flush_rollback_pages(None, &mut unused_rollback);
                self.complete(
                    task.0,
                    task.1,
                    Completion::Followed {
                        blocks: Vec::new(),
                        pages: Vec::new(),
                        done: true,
                    },
                );
            } else {
                let mut rollback_pages: Vec<Page> = Vec::new();
                self.flush_rollback_pages(Some(task.0), &mut rollback_pages);
                self.complete(
                    task.0,
                    task.1,
                    Completion::Shortage {
                        owner: Some(imp.owner),
                        rollback_pages,
                    },
                );
            }
        } else {
            let mut unused_rollback: Vec<Page> = Vec::new();
            self.flush_rollback_pages(None, &mut unused_rollback);
        }
    }

    /// Takes private block `bid` out of the owner's table at `(class, position)`, where it still
    /// is, and drops the table's reference to it.
    #[verifier::spinoff_prover]
    fn unlist(&mut self, client: ClientId, owner: OwnerId, class: u8, position: u32, bid: BlockId)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            held_eq(final(self)._ghost_held@, old(self)._ghost_held@),
            final(self)._ghost_priv@ == old(self)._ghost_priv@,
            final(self)._ghost_commit@ == old(self)._ghost_commit@,
            keeps_outputs(*old(self), *final(self)),
            final(self).workload.now == old(self).workload.now,
            final(self).topology.regions@.len() == old(self).topology.regions@.len(),
            super::regions_units_le(old(self).topology.regions@, final(self).topology.regions@),
            final(self).workload.groups == old(self).workload.groups,
            final(self).topology.sessions == old(self).topology.sessions,
            final(self).handoffs.imports == old(self).handoffs.imports,
            final(self).workload.owners.dom_spec() =~= old(self).workload.owners.dom_spec(),
            final(self).workload.copies == old(self).workload.copies,
            super::reclaim_frame(*old(self), *final(self)),
    {
        let oidx = match self.workload.owners_find(client, owner) {
            Some(i) => i,
            None => return,
        };
        proof {
            self.workload.owners.lemma_map_view_at(oidx as int);
        }
        let listed = if (class as usize) < self.workload.owners.val_at(oidx).tables.len() {
            match table_get(&self.workload.owners.val_at(oidx).tables[class as usize], position) {
                Some(Held::Private(b)) => b == bid,
                _ => false,
            }
        } else {
            false
        };
        if !listed {
            return;
        }
        let ghost pre_owners = self.workload.owners.vals_spec();
        let ghost pre_owners_map = self.workload.owners.map_view();
        let ghost pre_owner = pre_owners[oidx as int];
        let ghost pre_gh = self._ghost_held@;
        let mut found = super::Owner { group: GroupId(0), slot: 0, tables: Vec::new(), moving: false };
        self.workload.owners.swap_val(oidx, &mut found);
        let _removed = table_remove(&mut found.tables[class as usize], position);
        let ghost new_owner = found;
        self.workload.owners.swap_val(oidx, &mut found);
        proof {
            // Taking out a private entry removes no pin (P5).
            assert(pre_owners_map[(client, owner)] == pre_owner);
            assert(self.workload.owners.map_view() =~= pre_owners_map.insert((client, owner), new_owner));
            assert(new_owner.tables@ =~= pre_owner.tables@.update(class as int, new_owner.tables@[class as int]));
            super::lemma_owner_table_shrink_pins(pre_owner, new_owner, class as int);
            super::lemma_pins_visible_owner_same(
                pre_owners_map,
                self.store.cache.map_view(),
                self.topology.sessions.map_view(),
                (client, owner),
                new_owner,
            );
            lemma_imported_sources_owner_same(
                self.handoffs.imported_sources.keys_spec(),
                self.handoffs.imported_sources.vals_spec(),
                self.store.blocks@,
                pre_owners_map,
                self.topology.sessions.map_view(),
                (client, owner),
                new_owner,
            );
            assert(_removed == Some(Held::Private(bid)));
            self._ghost_held = Ghost(held_inc(pre_gh, bid, 1));
            assert forall|b: BlockId| #[trigger] block_refs_ok_fields(
                self.store.blocks@,
                self._ghost_held@,
                self.store.cache.vals_spec(),
                self.workload.owners.vals_spec(),
                self.workload.groups.vals_spec(),
                self.store.holds.vals_spec(),
                self.handoffs.borrows.vals_spec(),
                self.paging.placing.vals_spec(),
                self.workload.copies.vals_spec(),
                self.handoffs.imported_sources.vals_spec(),
                b,
            ) by {
                assert(block_refs_ok_fields(
                    self.store.blocks@,
                    pre_gh,
                    self.store.cache.vals_spec(),
                    pre_owners,
                    self.workload.groups.vals_spec(),
                    self.store.holds.vals_spec(),
                    self.handoffs.borrows.vals_spec(),
                    self.paging.placing.vals_spec(),
                    self.workload.copies.vals_spec(),
                    self.handoffs.imported_sources.vals_spec(),
                    b,
                ));
                assert(new_owner.tables@ =~= pre_owner.tables@.update(class as int, new_owner.tables@[class as int]));
                lemma_seq_sum_update(
                    pre_owner.tables@,
                    class as int,
                    new_owner.tables@[class as int],
                    f_owner_table_refs(b),
                );
                assert(self.workload.owners.vals_spec() =~= pre_owners.update(oidx as int, new_owner));
                lemma_seq_sum_update(pre_owners, oidx as int, new_owner, f_owner_refs(b));
            };
            assert forall|b: BlockId|
                seq_sum(self.workload.owners.vals_spec(), f_owner_slot_refs(b))
                    == seq_sum(pre_owners, f_owner_slot_refs(b))
                && seq_sum(self.workload.owners.vals_spec(), f_owner_priv_refs(b))
                    + (if b == bid { 1nat } else { 0nat })
                    == seq_sum(pre_owners, f_owner_priv_refs(b))
                && seq_sum(self.workload.owners.vals_spec(), f_owner_shared_refs(b))
                    == seq_sum(pre_owners, f_owner_shared_refs(b))
            by {
                assert(new_owner.tables@ =~= pre_owner.tables@.update(class as int, new_owner.tables@[class as int]));
                assert(self.workload.owners.vals_spec() =~= pre_owners.update(oidx as int, new_owner));
                lemma_seq_sum_update(pre_owners, oidx as int, new_owner, f_owner_slot_refs(b));
                lemma_seq_sum_update(
                    pre_owner.tables@,
                    class as int,
                    new_owner.tables@[class as int],
                    f_owner_table_priv_refs(b),
                );
                lemma_seq_sum_update(pre_owners, oidx as int, new_owner, f_owner_priv_refs(b));
                lemma_seq_sum_update(
                    pre_owner.tables@,
                    class as int,
                    new_owner.tables@[class as int],
                    f_owner_table_shared_refs(b),
                );
                lemma_seq_sum_update(pre_owners, oidx as int, new_owner, f_owner_shared_refs(b));
            };
            assert(roles_ok_fields(
                self.store.cache.vals_spec(),
                self.workload.owners.vals_spec(),
                self.workload.groups.vals_spec(),
                self.store.holds.vals_spec(),
                self.workload.copies.vals_spec(),
                self.handoffs.imported_sources.vals_spec(),
                self._ghost_held@,
                self._ghost_priv@,
                self._ghost_commit@,
            )) by {
                assert forall|b: BlockId| #[trigger] block_roles_ok_fields(
                    self.store.cache.vals_spec(),
                    self.workload.owners.vals_spec(),
                    self.workload.groups.vals_spec(),
                    self.store.holds.vals_spec(),
                    self.workload.copies.vals_spec(),
                    self.handoffs.imported_sources.vals_spec(),
                    self._ghost_held@,
                    self._ghost_priv@,
                    self._ghost_commit@,
                    b,
                ) by {
                    assert(block_roles_ok_fields(
                        self.store.cache.vals_spec(),
                        pre_owners,
                        self.workload.groups.vals_spec(),
                        self.store.holds.vals_spec(),
                        self.workload.copies.vals_spec(),
                        self.handoffs.imported_sources.vals_spec(),
                        pre_gh,
                        self._ghost_priv@,
                        self._ghost_commit@,
                        b,
                    ));
                };
            };
            assert(block_roles_ok_fields(
                self.store.cache.vals_spec(),
                pre_owners,
                self.workload.groups.vals_spec(),
                self.store.holds.vals_spec(),
                self.workload.copies.vals_spec(),
                self.handoffs.imported_sources.vals_spec(),
                pre_gh,
                self._ghost_priv@,
                self._ghost_commit@,
                bid,
            ));
            assert(held_at(self._ghost_priv@, bid) < held_at(self._ghost_held@, bid));
            assert(held_at(self._ghost_commit@, bid) < held_at(self._ghost_held@, bid));
            assert(deferred_commits_wf(
                self.workload.groups.vals_spec(),
                self.workload.owners.vals_spec(),
                self.workload.owners.map_view(),
                self.store.blocks@,
            )) by {
                assert(self.workload.owners.map_view() =~= pre_owners_map.insert((client, owner), new_owner));
                assert(pre_owners_map[(client, owner)] == pre_owner);
                assert forall|gi: int, di: int|
                    0 <= gi < self.workload.groups.vals_spec().len()
                        && 0 <= di < (#[trigger] self.workload.groups.vals_spec()[gi]).deferred@.len()
                implies super::deferred_item_wf(
                    self.workload.owners.vals_spec(),
                    self.workload.owners.map_view(),
                    self.store.blocks@,
                    (#[trigger] self.workload.groups.vals_spec()[gi].deferred@[di]).1,
                ) by {
                    let d = self.workload.groups.vals_spec()[gi].deferred@[di].1;
                    assert(super::deferred_item_wf(pre_owners, pre_owners_map, self.store.blocks@, d));
                    match d {
                        super::Deferred::Commit { queue: dq, owner: oid, class: c2, at: at2, block: b2, .. }
                        | super::Deferred::Seal { queue: dq, owner: oid, class: c2, at: at2, block: b2, .. } => {
                            if seq_sum(self.workload.owners.vals_spec(), f_owner_priv_refs(b2)) > 0 {
                                assert(block_roles_ok_fields(
                                    self.store.cache.vals_spec(),
                                    pre_owners,
                                    self.workload.groups.vals_spec(),
                                    self.store.holds.vals_spec(),
                                    self.workload.copies.vals_spec(),
                                    self.handoffs.imported_sources.vals_spec(),
                                    pre_gh,
                                    self._ghost_priv@,
                                    self._ghost_commit@,
                                    b2,
                                ));
                                assert(b2 != bid);
                                if (dq.0, oid) == (client, owner) && c2 == class && at2 == position {
                                    assert(table_lookup_spec(pre_owner.tables@[class as int]@, position)
                                        == Some(Held::Private(bid)));
                                }
                            }
                        }
                        _ => {}
                    }
                };
            };
            assert(self.workload.owners.map_view() =~= pre_owners_map.insert((client, owner), new_owner));
            super::lemma_slot_copies_wf_same_slot(
                self.workload.copies.map_view(),
                pre_owners_map,
                self.workload.owners.map_view(),
                (client, owner),
                new_owner,
            );
            super::lemma_sessions_meta_wf_same_group(
                self.topology.sessions.map_view(),
                self.topology.trial.map_view(),
                self.workload.groups.map_view(),
                pre_owners_map,
                self.workload.owners.map_view(),
                self.workload.copies.map_view(),
                self.handoffs.imports.dom_spec(),
                self._ghost_closing@,
                (client, owner),
                new_owner,
            );
            assert(self.workload.owners.vals_spec() =~= pre_owners.update(oidx as int, new_owner));
            assert(new_owner.tables@ =~= pre_owner.tables@.update(class as int, new_owner.tables@[class as int]));
            super::lemma_owners_priv_valid_wf_remove(
                pre_owners,
                self.workload.owners.vals_spec(),
                self.store.blocks@,
                oidx as int,
                class as int,
                position,
            );
            assert(super::owner_tables_wf(self.workload.owners.map_view()));
            assert(self.workload.wf());
            assert(self.struct_inv());
            assert(self.refs_balanced());
            // The position leaves the owner's table: every host block an owner names it named
            // before (P9).
            assert forall|p: u32| #[trigger] super::owner_names_host(new_owner, class as int, p, self.store.blocks@, self.topology.regions@)
                implies super::owner_names_host(pre_owner, class as int, p, self.store.blocks@, self.topology.regions@)
                    || self.handoffs.lends.dom_spec().contains((client, owner))
            by {
                if p != position {
                    assert(table_lookup_spec(new_owner.tables@[class as int]@, p)
                        == table_lookup_spec(pre_owner.tables@[class as int]@, p));
                }
            };
            assert(pre_owners_map[(client, owner)] == pre_owner);
            super::lemma_host_blocks_lent_table(
                pre_owners_map,
                self.workload.owners.map_view(),
                (client, owner),
                new_owner,
                class as int,
                self.handoffs.lends.dom_spec(),
                self.store.blocks@,
                self.topology.regions@,
            );
            assert(self.roles_inv());
        }
        self.disown_block(bid);
        self.reclaim(bid);
    }

    /// The context classes of session `client` with the arena region of group `group` each, and
    /// the ledger that holds those arenas: `None` when a context class has no single region on the
    /// group, or no one ledger holds every one of their regions. Any session that names an arena
    /// asks its ledger for pages; the ledger asks its lessee's allocator.
    fn shapes(&self, queue: QueueId, group: GroupId) -> (res: Option<Vec<Shape>>)
        requires
            self.inv(),
        ensures
            match res {
                Some(s) => s@.len() > 0 ==> self.workload.groups.dom_spec().contains((queue.0, group)),
                None => true,
            },
    {
        let client = queue.0;
        let cidx = self.topology.classes_find(client)?;
        let classes = &self.topology.classes.val_at(cidx).0;
        let mut held: Option<usize> = None;
        let mut out: Vec<Shape> = Vec::new();
        let mut c: usize = 0;
        while c < classes.len() && c < 256
            invariant
                self.inv(),
                0 <= c,
                out@.len() > 0 ==> self.workload.groups.dom_spec().contains((client, group)),
                match held {
                    Some(lidx) => lidx < self.paging.ledgers.keys_spec().len(),
                    None => true,
                },
            decreases classes@.len() - c,
        {
            if let Some(context) = classes[c].context {
                let region = match self.workload.region(client, group, c as u8) {
                    Ok(r) => r,
                    Err(_) => return None,
                };
                let lidx = match held {
                    Some(lidx) => lidx,
                    None => match self.arena_ledger(region) {
                        Some(lidx) => lidx,
                        None => return None,
                    },
                };
                held = Some(lidx);
                if !self.paging.ledgers.val_at(lidx).holds_arena(region as u32) || classes[c].pages.len() == 0 {
                    return None;
                }
                let ledger = *self.paging.ledgers.key_at(lidx);
                out.push(Shape { ledger, class: c as u8, context, pages: crate::collections::copy_vec(&classes[c].pages), region });
            }
            c = c + 1;
        }
        Some(out)
    }

    /// `Grow`: the step of `group` whose batch `stamp` writes the pages its items need. Every
    /// item's owner must be attached to the group and settled, and need no more bytes than its
    /// arena holds; then each item becomes one page set of the blocks its owner does not hold up
    /// to its positions (an appended context's blocks past the last it holds, an overwritten
    /// context's live page and the checkpoint its reach names), asked of the queue pair's ledger
    /// in item order, each placed whole or not at all. An item that needs no block is placed at
    /// once. A checkpoint is a required page of its set like any other: the step writes it, and
    /// its `Commit` then finds it.
    pub(crate) fn grow(
        &mut self,
        queue: QueueId,
        id: RequestId,
        group: GroupId,
        stamp: u64,
        items: &[(OwnerId, Vec<(u8, u32)>)],
    ) -> (res: Taken)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            held_eq(final(self)._ghost_held@, old(self)._ghost_held@),
            held_eq(final(self)._ghost_priv@, old(self)._ghost_priv@),
            final(self)._ghost_commit@ == old(self)._ghost_commit@,
            keeps_outputs(*old(self), *final(self)),
            final(self).workload.now == old(self).workload.now,
            final(self).topology.regions@.len() == old(self).topology.regions@.len(),
    {
        let client = queue.0;
        if self.workload.groups_find(client, group).is_none() {
            return Err(Cause::Group);
        }
        let shapes = match self.shapes(queue, group) {
            Some(s) => s,
            None => return Err(Cause::Class),
        };
        // Every item is checked before anything changes.
        let mut v: usize = 0;
        while v < items.len()
            invariant
                self.inv(),
                self._ghost_held@ == old(self)._ghost_held@,
                self._ghost_priv@ == old(self)._ghost_priv@,
                self._ghost_commit@ == old(self)._ghost_commit@,
                self.workload.groups == old(self).workload.groups,
                client == queue.0,
                self.workload.groups.dom_spec().contains((client, group)),
                0 <= v <= items@.len(),
            decreases items@.len() - v,
        {
            let owner = items[v].0;
            let reaches = &items[v].1;
            if !reaches_named(&shapes, reaches) {
                return Err(Cause::Class);
            }
            let oidx = match self.workload.settled(client, owner) {
                Ok(i) => i,
                Err(cause) => return Err(cause),
            };
            if self.workload.owners.val_at(oidx).group != group {
                return Err(Cause::Group);
            }
            let mut s: usize = 0;
            while s < shapes.len()
                invariant
                    self.inv(),
                    self._ghost_held@ == old(self)._ghost_held@,
                    self._ghost_priv@ == old(self)._ghost_priv@,
                    self._ghost_commit@ == old(self)._ghost_commit@,
                    self.workload.groups == old(self).workload.groups,
                    0 <= s <= shapes@.len(),
                    oidx < self.workload.owners.keys_spec().len(),
                decreases shapes@.len() - s,
            {
                let shape = &shapes[s];
                let reach = reach_of(reaches, shape.class);
                let through = match reach { Some(t) => t, None => 0 };
                let tabled = (shape.class as usize) < self.workload.owners.val_at(oidx).tables.len();
                match shape.context {
                    Context::Appended { positions } => {
                        let (held, need) = if reach.is_some() && tabled {
                            let table = &self.workload.owners.val_at(oidx).tables[shape.class as usize];
                            appended(last_position(table), positions, through)
                        } else {
                            (0, 0)
                        };
                        let bytes = block_bytes(&shape.pages);
                        let fits = if bytes > 0 { self.arena_bytes(shape.region) / bytes } else { u64::MAX };
                        if need > held && need - held > fits {
                            return Err(Cause::Size);
                        }
                        // A position a copy writes for is not grown into (R1).
                        if need > held {
                            if need > u32::MAX as u64
                                || !self.free_positions(client, owner, shape.class, held as u32, (need - held) as u32)
                            {
                                return Err(Cause::Position);
                            }
                        }
                    },
                    Context::Overwritten => {
                        let (live, saved) = if reach.is_some() && tabled {
                            overwritten(&self.workload.owners.val_at(oidx).tables[shape.class as usize], through)
                        } else {
                            (false, false)
                        };
                        // Neither the live page nor the checkpoint is grown into where a copy
                        // writes (R1).
                        if live && !self.free_positions(client, owner, shape.class, 0, 1) {
                            return Err(Cause::Position);
                        }
                        if saved && !self.free_positions(client, owner, shape.class, through, 1) {
                            return Err(Cause::Position);
                        }
                    },
                }
                s = s + 1;
            }
            v = v + 1;
        }

        let mut demands: Vec<(BlockId, Demand)> = Vec::new();
        let mut i: usize = 0;
        while i < items.len()
            invariant
                self.inv(),
                held_eq(self._ghost_held@, old(self)._ghost_held@),
                held_eq(self._ghost_priv@, old(self)._ghost_priv@),
                self._ghost_commit@ == old(self)._ghost_commit@,
                self.workload.groups == old(self).workload.groups,
                client == queue.0,
                self.workload.groups.dom_spec().contains((client, group)),
                keeps_outputs(*old(self), *self),
                self.workload.now == old(self).workload.now,
                self.topology.regions@.len() == old(self).topology.regions@.len(),
                0 <= i <= items@.len(),
            decreases items@.len() - i,
        {
            let owner = items[i].0;
            let through = reaches_top(&shapes, &items[i].1);
            let set = self.paging.next_set;
            self.paging.next_set = if self.paging.next_set < usize::MAX { self.paging.next_set + 1 } else { 0 };
            let ghost pre_item_gh = self._ghost_held@;
            proof {
                assert(client == queue.0);
                assert forall|b: BlockId| #[trigger] held_at(self._ghost_priv@, b) <= held_at(pre_item_gh, b)
                by {
                    assert(block_roles_ok_fields(
                        self.store.cache.vals_spec(),
                        self.workload.owners.vals_spec(),
                        self.workload.groups.vals_spec(),
                        self.store.holds.vals_spec(),
                        self.workload.copies.vals_spec(),
                        self.handoffs.imported_sources.vals_spec(),
                        pre_item_gh,
                        self._ghost_priv@,
                        self._ghost_commit@,
                        b,
                    ));
                };
                assert forall|b: BlockId| #[trigger] held_at(self._ghost_commit@, b) <= held_at(pre_item_gh, b)
                by {
                    assert(block_roles_ok_fields(
                        self.store.cache.vals_spec(),
                        self.workload.owners.vals_spec(),
                        self.workload.groups.vals_spec(),
                        self.store.holds.vals_spec(),
                        self.workload.copies.vals_spec(),
                        self.handoffs.imported_sources.vals_spec(),
                        pre_item_gh,
                        self._ghost_priv@,
                        self._ghost_commit@,
                        b,
                    ));
                };
            }
            let blocks = self.grow_item((queue, owner, group), &shapes, set, &items[i].1, &mut demands);
            if blocks.len() == 0 {
                self.complete(queue, id, Completion::Place { owner, through, blocks: Vec::new() });
            } else {
                let then = Continuation::Grow { through };
                self.placing_insert(set as u64, Placing { queue, request: id, owner, blocks, then });
            }
            i = i + 1;
        }
        // Every shape's arena is the one ledger's (`shapes`), whichever session's queue pair asks.
        if demands.len() > 0 && shapes.len() > 0 {
            let step = arena::Input::Step { stamp: (client, group, stamp), queue, demands };
            let effects = self.ledger_take(shapes[0].ledger, step);
            self.apply(effects);
        }
        Ok(None)
    }

    /// The blocks one `Grow` item makes for `owner`, in each context class up to the position the
    /// item reaches in it (none in a class it names no reach of), each listed private in the
    /// owner's table and held by the placement too; their demands are appended to `demands` as
    /// page set `set`. An overwritten class grows its live page and the checkpoint its reach
    /// names, each only where the owner holds none.
    fn grow_item(
        &mut self,
        (queue, owner, group): (QueueId, OwnerId, GroupId),
        shapes: &Vec<Shape>,
        set: usize,
        reaches: &Vec<(u8, u32)>,
        demands: &mut Vec<(BlockId, Demand)>,
    ) -> (blocks: Vec<(BlockId, u8, u32, u32)>)
        requires
            old(self).inv(),
            old(self).workload.groups.dom_spec().contains((queue.0, group)),
        ensures
            final(self).inv(),
            forall|b: BlockId| #[trigger] held_at(final(self)._ghost_held@, b)
                == held_at(old(self)._ghost_held@, b) + seq_sum(blocks@, f_placing_block_refs(b)),
            held_eq(final(self)._ghost_priv@, old(self)._ghost_priv@),
            final(self)._ghost_commit@ == old(self)._ghost_commit@,
            keeps_outputs(*old(self), *final(self)),
            final(self).workload.now == old(self).workload.now,
            final(self).topology.regions@.len() == old(self).topology.regions@.len(),
            final(self).workload.groups == old(self).workload.groups,
    {
        let client = queue.0;
        let mut blocks: Vec<(BlockId, u8, u32, u32)> = Vec::new();
        let memory = self.memory(client, group);
        let mut s: usize = 0;
        while s < shapes.len()
            invariant
                self.inv(),
                forall|b: BlockId| #[trigger] held_at(self._ghost_held@, b)
                    == held_at(old(self)._ghost_held@, b) + seq_sum(blocks@, f_placing_block_refs(b)),
                held_eq(self._ghost_priv@, old(self)._ghost_priv@),
                self._ghost_commit@ == old(self)._ghost_commit@,
                memory.0 != 0,
                keeps_outputs(*old(self), *self),
                self.workload.now == old(self).workload.now,
                self.topology.regions@.len() == old(self).topology.regions@.len(),
                self.workload.groups == old(self).workload.groups,
                0 <= s <= shapes@.len(),
            decreases shapes@.len() - s,
        {
            let shape = &shapes[s];
            let class = shape.class;
            let oidx = match self.workload.owners_find(client, owner) {
                Some(i) => i,
                None => return blocks,
            };
            let reach = reach_of(reaches.as_slice(), class);
            let through = match reach { Some(t) => t, None => 0 };
            let tabled = (class as usize) < self.workload.owners.val_at(oidx).tables.len();
            let valid = Validity::In(self.lies_in(shape.region, memory));
            match shape.context {
                Context::Appended { positions } => {
                    let (first, end) = if reach.is_some() && tabled {
                        appended(last_position(&self.workload.owners.val_at(oidx).tables[class as usize]), positions, through)
                    } else {
                        (0, 0)
                    };
                    let mut position = first;
                    while position < end && position <= u32::MAX as u64
                        invariant
                            self.inv(),
                            forall|b: BlockId| #[trigger] held_at(self._ghost_held@, b)
                                == held_at(old(self)._ghost_held@, b) + seq_sum(blocks@, f_placing_block_refs(b)),
                            held_eq(self._ghost_priv@, old(self)._ghost_priv@),
                            self._ghost_commit@ == old(self)._ghost_commit@,
                            valid.nonempty_spec(),
                            keeps_outputs(*old(self), *self),
                            self.workload.now == old(self).workload.now,
                            self.topology.regions@.len() == old(self).topology.regions@.len(),
                            self.workload.groups == old(self).workload.groups,
                        decreases end - position,
                    {
                        self.grow_block((client, owner), shape, (set, through, position as u32), valid, demands, &mut blocks);
                        position = position + 1;
                    }
                },
                Context::Overwritten => {
                    let (live, saved) = if reach.is_some() && tabled {
                        overwritten(&self.workload.owners.val_at(oidx).tables[class as usize], through)
                    } else {
                        (false, false)
                    };
                    if live {
                        self.grow_block((client, owner), shape, (set, through, 0), valid, demands, &mut blocks);
                    }
                    if saved {
                        self.grow_block((client, owner), shape, (set, through, through), valid, demands, &mut blocks);
                    }
                },
            }
            s = s + 1;
        }
        blocks
    }

    /// One block of a `Grow` item: a block of `shape`'s class at `position` of the owner's table,
    /// private to the owner and held by the placement too, whose page demands are appended to
    /// `demands` as page set `set` (the item reaching `through` in the class) and which is listed
    /// in `blocks` with its class, position and number of pages.
    fn grow_block(
        &mut self,
        (client, owner): (ClientId, OwnerId),
        shape: &Shape,
        (set, through, position): (usize, u32, u32),
        valid: Validity,
        demands: &mut Vec<(BlockId, Demand)>,
        blocks: &mut Vec<(BlockId, u8, u32, u32)>,
    )
        requires
            old(self).inv(),
            valid.nonempty_spec(),
        ensures
            final(self).inv(),
            forall|b: BlockId| #[trigger] held_at(final(self)._ghost_held@, b)
                + seq_sum(old(blocks)@, f_placing_block_refs(b))
                == held_at(old(self)._ghost_held@, b)
                    + seq_sum(final(blocks)@, f_placing_block_refs(b)),
            held_eq(final(self)._ghost_priv@, old(self)._ghost_priv@),
            final(self)._ghost_commit@ == old(self)._ghost_commit@,
            keeps_outputs(*old(self), *final(self)),
            final(self).workload.now == old(self).workload.now,
            final(self).topology.regions@.len() == old(self).topology.regions@.len(),
            final(self).workload.groups == old(self).workload.groups,
    {
        let class = shape.class;
        let pages = &shape.pages;
        let paged = PageTable {
            ledger: shape.ledger.0,
            tag: shape.ledger.1,
            arena: shape.region,
            set,
            writer: client,
            pages: Vec::new(),
        };
        // The owner's table and the placement each hold the block.
        let encoding = self.topology.representation(client, class);
        let bid = self.alloc_paged_block(class, encoding, valid, paged);
        let mut tabled = false;
        if let Some(oidx) = self.workload.owners_find(client, owner) {
            if (class as usize) < self.workload.owners.val_at(oidx).tables.len() {
                tabled = true;
                if let Some(prev) = self.owner_table_insert(oidx, class, position, Held::Private(bid)) {
                    if prev.is_private() {
                        self.disown_block(prev.block_id());
                    }
                    self.reclaim(prev.block_id());
                }
            }
        }
        if !tabled {
            self.disown_block(bid);
            proof {
                let ghost pre_gp = self._ghost_priv@;
                assert(block_roles_ok_fields(
                    old(self).store.cache.vals_spec(),
                    old(self).workload.owners.vals_spec(),
                    old(self).workload.groups.vals_spec(),
                    old(self).store.holds.vals_spec(),
                    old(self).workload.copies.vals_spec(),
                    old(self).handoffs.imported_sources.vals_spec(),
                    old(self)._ghost_held@,
                    old(self)._ghost_priv@,
                    old(self)._ghost_commit@,
                    bid,
                ));
                self._ghost_priv = Ghost(held_dec(pre_gp, bid, 1));
                lemma_roles_ok_drop_ghost_priv(
                    self.store.cache.vals_spec(),
                    self.workload.owners.vals_spec(),
                    self.workload.groups.vals_spec(),
                    self.store.holds.vals_spec(),
                    self.workload.copies.vals_spec(),
                    self.handoffs.imported_sources.vals_spec(),
                    self._ghost_held@,
                    pre_gp,
                    self._ghost_commit@,
                    bid,
                );
            }
            self.reclaim(bid);
        }
        let mut k: usize = 0;
        while k < pages.len()
            invariant
                0 <= k <= pages@.len(),
            decreases pages@.len() - k,
        {
            demands.push((
                set,
                Demand {
                    owner,
                    context: class as u32,
                    position: through,
                    arena: shape.region as u32,
                    bytes: pages[k].0,
                    align: pages[k].1,
                    optional: false,
                    copy_of: None,
                },
            ));
            k = k + 1;
        }
        let ghost pre_blocks = blocks@;
        let entry = (bid, class, position, pages.len() as u32);
        blocks.push(entry);
        proof {
            assert forall|b: BlockId| #[trigger] held_at(self._ghost_held@, b)
                + seq_sum(pre_blocks, f_placing_block_refs(b))
                == held_at(old(self)._ghost_held@, b)
                    + seq_sum(blocks@, f_placing_block_refs(b))
            by {
                lemma_seq_sum_push(pre_blocks, entry, f_placing_block_refs(b));
            };
        }
    }

    /// First ledger index `>= from` holding arena `region`, if any.
    pub(crate) open spec fn first_arena_ledger_spec(&self, region: u8, from: int) -> Option<int>
        decreases self.paging.ledgers.vals_spec().len() - from,
    {
        if from < 0 || from >= self.paging.ledgers.vals_spec().len() {
            None
        } else if self.paging.ledgers.vals_spec()[from].holds_arena_spec(region as u32) {
            Some(from)
        } else {
            self.first_arena_ledger_spec(region, from + 1)
        }
    }

    /// The ledger that holds arena region `region`, if any.
    pub(crate) fn arena_ledger(&self, region: u8) -> (res: Option<usize>)
        requires
            self.inv(),
        ensures
            match res {
                Some(idx) => {
                    &&& idx < self.paging.ledgers.keys_spec().len()
                    &&& self.first_arena_ledger_spec(region, 0) == Some(idx as int)
                    &&& self.paging.ledgers.vals_spec()[idx as int].holds_arena_spec(region as u32)
                },
                None => self.first_arena_ledger_spec(region, 0) is None,
            },
    {
        proof {
            self.paging.ledgers.lemma_wf_lens();
        }
        let mut i: usize = 0;
        while i < self.paging.ledgers.len()
            invariant
                self.inv(),
                0 <= i <= self.paging.ledgers.keys_spec().len(),
                self.first_arena_ledger_spec(region, 0) == self.first_arena_ledger_spec(region, i as int),
            decreases self.paging.ledgers.keys_spec().len() - i,
        {
            if self.paging.ledgers.val_at(i).holds_arena(region as u32) {
                return Some(i);
            }
            i = i + 1;
        }
        None
    }

    /// Spec predicate: `region` has an arena ledger whose lessee session is currently open.
    pub(crate) closed spec fn has_active_lessee_spec(&self, region: u8) -> bool {
        match self.first_arena_ledger_spec(region, 0) {
            Some(idx) => self.topology.sessions.dom_spec().contains(
                self.paging.ledgers.vals_spec()[idx].view().lessee.0,
            ),
            None => false,
        }
    }

    /// Whether `region` is currently leased by an open session's allocator.
    pub(crate) fn has_active_lessee(&self, region: u8) -> (res: bool)
        requires
            self.inv(),
        ensures
            res == self.has_active_lessee_spec(region),
    {
        match self.arena_ledger(region) {
            Some(lidx) => {
                let lessee = self.paging.ledgers.val_at(lidx).lessee();
                self.topology.sessions_find(lessee.0).is_some()
            }
            None => false,
        }
    }

    /// Whether an eviction queue pair `queue` asks reaches the copies in region `region`: the
    /// region is an arena `queue` places (its own ledger's, or one whose lease it holds), or a
    /// region no allocator answers for, whose copies are no scheduler's own.
    pub(crate) fn evicts_in(&self, queue: QueueId, region: u8) -> (yes: bool)
        requires
            self.inv(),
    {
        match self.arena_ledger(region) {
            Some(lidx) => {
                let ledger = self.paging.ledgers.val_at(lidx);
                ledger.owner() == queue || ledger.lessee() == queue
            },
            None => true,
        }
    }

    /// Whether `queue` may evict cached device block `bid`: for a paged block, checks ownership or
    /// lease of the block's current ledger `(paged.ledger, paged.tag)` so a successor holding `ro`
    /// can evict blocks published there by a draining predecessor whose private `rw` ledger is
    /// still open; for non-paged blocks, checks [`Self::evicts_in`].
    pub(crate) fn evicts_block(&self, queue: QueueId, bid: BlockId) -> bool
        requires
            self.inv(),
    {
        if bid >= self.store.blocks.len() {
            return false;
        }
        match &self.store.blocks[bid] {
            Some(block) => match &block.paged {
                Some(paged) => match self.paging.ledger_find((paged.ledger, paged.tag)) {
                    Some(lidx) => {
                        let ledger = self.paging.ledgers.val_at(lidx);
                        ledger.owner() == queue || ledger.lessee() == queue
                    },
                    None => true,
                },
                None => self.evicts_in(queue, block.region()),
            },
            None => false,
        }
    }

    /// The ledger with tag `tag` that queue pair `queue` holds the lease of, if any.
    pub(crate) fn lease_find_tag(&self, queue: QueueId, tag: u8) -> (res: Option<usize>)
        requires
            self.inv(),
        ensures
            match res {
                Some(idx) => idx < self.paging.ledgers.keys_spec().len(),
                None => true,
            },
    {
        proof {
            self.paging.ledgers.lemma_wf_lens();
        }
        let mut i: usize = 0;
        while i < self.paging.ledgers.len()
            invariant
                self.inv(),
                0 <= i,
            decreases self.paging.ledgers.keys_spec().len() - i,
        {
            let key = *self.paging.ledgers.key_at(i);
            let lessee = self.paging.ledgers.val_at(i).lessee();
            if key.1 == tag && lessee.0 == queue.0 && lessee.1 == queue.1 {
                return Some(i);
            }
            i = i + 1;
        }
        None
    }

    /// Whether session `client` names arena region `region` as the region of a context class on
    /// one of its groups: it maps the arena.
    fn maps_arena(&self, client: ClientId, region: u8) -> bool
        requires
            self.inv(),
    {
        let cidx = match self.topology.classes_find(client) {
            Some(i) => i,
            None => return false,
        };
        let classes = &self.topology.classes.val_at(cidx).0;
        let mut g: usize = 0;
        while g < self.workload.groups.len()
            invariant
                self.inv(),
                0 <= g,
            decreases self.workload.groups.keys_spec().len() - g,
        {
            if self.workload.groups.key_at(g).0 == client {
                let group = self.workload.groups.val_at(g);
                let mut c: usize = 0;
                while c < classes.len() && c < group.regions.len()
                    invariant
                        0 <= c,
                    decreases classes@.len() - c,
                {
                    if classes[c].context.is_some()
                        && (group.regions[c].len() == 1 || group.regions[c].len() == 2)
                        && super::util::contains_u8(group.regions[c].as_slice(), region)
                    {
                        return true;
                    }
                    c = c + 1;
                }
            }
            g = g + 1;
        }
        false
    }

    /// `Lease`: queue pair `queue` takes the lease of the ledger that holds arena region `arena`,
    /// as an engine does when it is promoted (a standby after the serving engine, a target at its
    /// switch, the previous epoch at a rollback). Its session must map every arena of the ledger
    /// and the queue pair hold the lease of no other ledger. The previous lessee's open question
    /// and its waiting demands end short ([`arena::Input::Lease`]); its pages stay its blocks',
    /// released as they were, and no block live now is moved from now on.
    pub(crate) fn lease(&mut self, queue: QueueId, arena: u32) -> (res: Taken)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            held_eq(final(self)._ghost_held@, old(self)._ghost_held@),
            held_eq(final(self)._ghost_priv@, old(self)._ghost_priv@),
            final(self)._ghost_commit@ == old(self)._ghost_commit@,
            keeps_outputs(*old(self), *final(self)),
            final(self).workload.now == old(self).workload.now,
            final(self).topology.regions@.len() == old(self).topology.regions@.len(),
    {
        if arena > 255 {
            return Err(Cause::Class);
        }
        let lidx = match self.arena_ledger(arena as u8) {
            Some(i) => i,
            None => return Err(Cause::Class),
        };
        let ledger = *self.paging.ledgers.key_at(lidx);
        if let Some(other) = self.lease_find_tag(queue, ledger.1) {
            if other != lidx {
                return Err(Cause::Class);
            }
        }
        let prev_client = self.paging.ledgers.val_at(lidx).lessee().0;
        let arenas = self.paging.ledgers.val_at(lidx).arenas();
        let mut arena_ids: Vec<u32> = Vec::with_capacity(arenas.len());
        let mut a: usize = 0;
        while a < arenas.len()
            invariant
                self.inv(),
                self._ghost_held@ == old(self)._ghost_held@,
                self._ghost_priv@ == old(self)._ghost_priv@,
                self._ghost_commit@ == old(self)._ghost_commit@,
                0 <= a <= arenas@.len(),
            decreases arenas@.len() - a,
        {
            let index = arenas[a].index();
            if index > 255 || !self.maps_arena(queue.0, index as u8) {
                return Err(Cause::Class);
            }
            arena_ids.push(index);
            a = a + 1;
        }
        let effects = self.ledger_take(ledger, arena::Input::Lease { lessee: queue });
        self.apply(effects);
        let mut ci: usize = 0;
        while ci < arena_ids.len()
            invariant
                self.inv(),
                held_eq(self._ghost_held@, old(self)._ghost_held@),
                held_eq(self._ghost_priv@, old(self)._ghost_priv@),
                self._ghost_commit@ == old(self)._ghost_commit@,
                keeps_outputs(*old(self), *self),
                self.workload.now == old(self).workload.now,
                self.topology.regions@.len() == old(self).topology.regions@.len(),
                0 <= ci <= arena_ids@.len(),
            decreases arena_ids@.len() - ci,
        {
            let aid = arena_ids[ci];
            if aid <= 255 {
                self.set_region_target_units(aid as u8, None);
            }
            ci = ci + 1;
        }
        if prev_client != queue.0 {
            self.purge_dual_mutable_on_takeover(ledger, arena_ids.as_slice());
        }
        Ok(Some(Completion::Done))
    }

    /// On a cross-session `Lease` takeover of `ledger`, evicts any unheld cached blocks still
    /// residing in an epoch-private dual mutable arena (`kv_rw`) owned by `ledger`, drops queued
    /// publish retries targeting `ledger` so the new session never copies stale pages from the
    /// previous epoch's `MutableArena` into `ImmutableArena`, and returns due pages immediately.
    /// Published blocks in `ImmutableArena` (`kv_ro`) remain untouched.
    pub(crate) fn purge_dual_mutable_on_takeover(
        &mut self,
        ledger: LedgerId,
        arenas: &[u32],
    )
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            held_eq(final(self)._ghost_held@, old(self)._ghost_held@),
            held_eq(final(self)._ghost_priv@, old(self)._ghost_priv@),
            final(self)._ghost_commit@ == old(self)._ghost_commit@,
            keeps_outputs(*old(self), *final(self)),
            final(self).workload.now == old(self).workload.now,
            final(self).topology.regions@.len() == old(self).topology.regions@.len(),
    {
        let mut any_evicted = false;
        let mut a: usize = 0;
        while a < arenas.len()
            invariant
                self.inv(),
                held_eq(self._ghost_held@, old(self)._ghost_held@),
                held_eq(self._ghost_priv@, old(self)._ghost_priv@),
                self._ghost_commit@ == old(self)._ghost_commit@,
                keeps_outputs(*old(self), *self),
                self.workload.now == old(self).workload.now,
                self.topology.regions@.len() == old(self).topology.regions@.len(),
                0 <= a <= arenas@.len(),
            decreases arenas@.len() - a,
        {
            let index = arenas[a];
            if index <= 255
                && (index as usize) < self.topology.regions.len()
                && self.immutable_region_for(index as u8).is_some()
            {
                any_evicted = true;
                self.converge_target_budgeted(
                    index as u8,
                    0,
                    None,
                    super::arena::extents::LEAF,
                );
            }
            a = a + 1;
        }
        self.clear_unpublished_for(ledger);
        if any_evicted {
            self.return_due();
        }
    }

    /// Removes any queued publish retry items belonging to `ledger` in O(U) so dead or replaced
    /// `MutableArena` pages never emit stale `Output::Allocate` retries on a later resize.
    fn clear_unpublished_for(&mut self, ledger: LedgerId)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self)._ghost_held@ == old(self)._ghost_held@,
            final(self)._ghost_priv@ == old(self)._ghost_priv@,
            final(self)._ghost_commit@ == old(self)._ghost_commit@,
            keeps_outputs(*old(self), *final(self)),
            final(self).workload.now == old(self).workload.now,
            final(self).topology.regions@ == old(self).topology.regions@,
            final(self).workload.groups == old(self).workload.groups,
            final(self).workload.owners == old(self).workload.owners,
            final(self).store.cache == old(self).store.cache,
            final(self).workload.copies == old(self).workload.copies,
            final(self).topology.sessions == old(self).topology.sessions,
    {
        if self.paging.unpublished.len() == 0 {
            return;
        }
        let saved = self.take_unpublished();
        self.paging.reinsert_saved(saved, Some(ledger));
    }

    /// Removes any queued unpublished publish retry items belonging to `bid` across page indices
    /// `0..num_pages` for destination arena `dst_arena` in O(num_pages).
    fn remove_unpublished_for_block_pages(&mut self, bid: BlockId, dst_arena: u32, num_pages: usize)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self)._ghost_held@ == old(self)._ghost_held@,
            final(self)._ghost_priv@ == old(self)._ghost_priv@,
            final(self)._ghost_commit@ == old(self)._ghost_commit@,
            keeps_outputs(*old(self), *final(self)),
            final(self).workload.now == old(self).workload.now,
            final(self).topology.regions@ == old(self).topology.regions@,
            final(self).workload.groups == old(self).workload.groups,
            final(self).workload.owners == old(self).workload.owners,
            final(self).store.cache == old(self).store.cache,
            final(self).workload.copies == old(self).workload.copies,
            final(self).topology.sessions == old(self).topology.sessions,
            final(self).handoffs.imports == old(self).handoffs.imports,
            final(self).topology.classes == old(self).topology.classes,
            final(self).topology.trial == old(self).topology.trial,
            final(self).handoffs.borrows == old(self).handoffs.borrows,
            final(self).paging.placing == old(self).paging.placing,
            final(self).store.blocks@ == old(self).store.blocks@,
    {
        if self.paging.unpublished.len() == 0 {
            return;
        }
        let mut k: usize = 0;
        while k < num_pages
            invariant
                self.inv(),
                self._ghost_held@ == old(self)._ghost_held@,
                self._ghost_priv@ == old(self)._ghost_priv@,
                self._ghost_commit@ == old(self)._ghost_commit@,
                keeps_outputs(*old(self), *self),
                self.workload.now == old(self).workload.now,
                self.topology.regions@ == old(self).topology.regions@,
                self.workload.groups == old(self).workload.groups,
                self.workload.owners == old(self).workload.owners,
                self.store.cache == old(self).store.cache,
                self.workload.copies == old(self).workload.copies,
                self.topology.sessions == old(self).topology.sessions,
                self.handoffs.imports == old(self).handoffs.imports,
                self.topology.classes == old(self).topology.classes,
                self.topology.trial == old(self).topology.trial,
                self.handoffs.borrows == old(self).handoffs.borrows,
                self.paging.placing == old(self).paging.placing,
                self.store.blocks@ == old(self).store.blocks@,
                0 <= k <= num_pages,
            decreases num_pages - k,
        {
            let key: UnpublishedKey = (bid, k, dst_arena);
            let _ = self.paging.unpublished.remove(&key);
            k = k + 1;
        }
        if self.paging.unpublished.len() == 0 {
            self.paging.unpublished_queues = DenseMap::new();
            proof {
                reveal(unpublished_queues_wf);
            }
        }
    }

    /// Removes queued unpublished publish retry items for `bid`'s `indices` in `dst_arena` in
    /// O(indices.len()).
    fn remove_unpublished_for_block_indices(
        &mut self,
        bid: BlockId,
        dst_arena: u32,
        indices: &Vec<usize>,
    )
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self)._ghost_held@ == old(self)._ghost_held@,
            final(self)._ghost_priv@ == old(self)._ghost_priv@,
            final(self)._ghost_commit@ == old(self)._ghost_commit@,
            keeps_outputs(*old(self), *final(self)),
            final(self).workload.now == old(self).workload.now,
            final(self).topology.regions@ == old(self).topology.regions@,
            final(self).workload.groups == old(self).workload.groups,
            final(self).workload.owners == old(self).workload.owners,
            final(self).store.cache == old(self).store.cache,
            final(self).workload.copies == old(self).workload.copies,
            final(self).topology.sessions == old(self).topology.sessions,
            final(self).handoffs.imports == old(self).handoffs.imports,
            final(self).topology.classes == old(self).topology.classes,
            final(self).topology.trial == old(self).topology.trial,
            final(self).handoffs.borrows == old(self).handoffs.borrows,
            final(self).paging.placing == old(self).paging.placing,
            final(self).store.blocks@ == old(self).store.blocks@,
    {
        if self.paging.unpublished.len() == 0 {
            return;
        }
        let mut i: usize = 0;
        while i < indices.len()
            invariant
                self.inv(),
                self._ghost_held@ == old(self)._ghost_held@,
                self._ghost_priv@ == old(self)._ghost_priv@,
                self._ghost_commit@ == old(self)._ghost_commit@,
                keeps_outputs(*old(self), *self),
                self.workload.now == old(self).workload.now,
                self.topology.regions@ == old(self).topology.regions@,
                self.workload.groups == old(self).workload.groups,
                self.workload.owners == old(self).workload.owners,
                self.store.cache == old(self).store.cache,
                self.workload.copies == old(self).workload.copies,
                self.topology.sessions == old(self).topology.sessions,
                self.handoffs.imports == old(self).handoffs.imports,
                self.topology.classes == old(self).topology.classes,
                self.topology.trial == old(self).topology.trial,
                self.handoffs.borrows == old(self).handoffs.borrows,
                self.paging.placing == old(self).paging.placing,
                self.store.blocks@ == old(self).store.blocks@,
                0 <= i <= indices@.len(),
            decreases indices@.len() - i,
        {
            let key: UnpublishedKey = (bid, indices[i], dst_arena);
            let _ = self.paging.unpublished.remove(&key);
            i = i + 1;
        }
        if self.paging.unpublished.len() == 0 {
            self.paging.unpublished_queues = DenseMap::new();
            proof {
                reveal(unpublished_queues_wf);
            }
        }
    }

    /// If every compacted page in `moved_indices` is already parked in `self.paging.unpublished` with
    /// `retry_pending == false`, updates each entry's `demand.copy_of` and `demand.bytes` to
    /// `to_page` in place in O(moved_indices.len()) and returns `true`. Returns `false` if any
    /// moved page is absent or marked `retry_pending == true` so the caller publishes immediately.
    fn refresh_unpublished_after_compaction(
        &mut self,
        bid: BlockId,
        dst_arena: u32,
        moved_indices: &Vec<usize>,
        to_page: Page,
    ) -> (refreshed: bool)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self)._ghost_held@ == old(self)._ghost_held@,
            final(self)._ghost_priv@ == old(self)._ghost_priv@,
            final(self)._ghost_commit@ == old(self)._ghost_commit@,
            keeps_outputs(*old(self), *final(self)),
            final(self).workload.now == old(self).workload.now,
            final(self).topology.regions@ == old(self).topology.regions@,
            final(self).workload.groups == old(self).workload.groups,
            final(self).workload.owners == old(self).workload.owners,
            final(self).store.cache == old(self).store.cache,
            final(self).workload.copies == old(self).workload.copies,
            final(self).topology.sessions == old(self).topology.sessions,
            final(self).handoffs.imports == old(self).handoffs.imports,
            final(self).topology.classes == old(self).topology.classes,
            final(self).topology.trial == old(self).topology.trial,
            final(self).handoffs.borrows == old(self).handoffs.borrows,
            final(self).paging.placing == old(self).paging.placing,
            final(self).store.blocks@ == old(self).store.blocks@,
    {
        if moved_indices.len() == 0 || self.paging.unpublished.len() == 0 {
            return false;
        }
        let mut all_quiet = true;
        let mut mi: usize = 0;
        while mi < moved_indices.len() && all_quiet
            invariant
                self.paging.unpublished.wf(),
                0 <= mi <= moved_indices@.len(),
            decreases moved_indices@.len() - mi,
        {
            let key: UnpublishedKey = (bid, moved_indices[mi], dst_arena);
            match self.paging.unpublished.find(&key) {
                Some(uidx) => {
                    if self.paging.unpublished.val_at(uidx).retry_pending {
                        all_quiet = false;
                    }
                }
                None => {
                    all_quiet = false;
                }
            }
            mi = mi + 1;
        }
        if !all_quiet {
            return false;
        }
        let mut ui: usize = 0;
        while ui < moved_indices.len()
            invariant
                self.inv(),
                self._ghost_held@ == old(self)._ghost_held@,
                self._ghost_priv@ == old(self)._ghost_priv@,
                self._ghost_commit@ == old(self)._ghost_commit@,
                keeps_outputs(*old(self), *self),
                self.workload.now == old(self).workload.now,
                self.topology.regions@ == old(self).topology.regions@,
                self.workload.groups == old(self).workload.groups,
                self.workload.owners == old(self).workload.owners,
                self.store.cache == old(self).store.cache,
                self.workload.copies == old(self).workload.copies,
                self.topology.sessions == old(self).topology.sessions,
                self.handoffs.imports == old(self).handoffs.imports,
                self.topology.classes == old(self).topology.classes,
                self.topology.trial == old(self).topology.trial,
                self.handoffs.borrows == old(self).handoffs.borrows,
                self.paging.placing == old(self).paging.placing,
                self.store.blocks@ == old(self).store.blocks@,
                0 <= ui <= moved_indices@.len(),
            decreases moved_indices@.len() - ui,
        {
            let key: UnpublishedKey = (bid, moved_indices[ui], dst_arena);
            if let Some(uidx) = self.paging.unpublished.find(&key) {
                let mut item = *self.paging.unpublished.val_at(uidx);
                item.demand.1.bytes = to_page.bytes;
                item.demand.1.copy_of = Some(Location::Page(to_page));
                self.paging.unpublished.set_val(uidx, item);
            }
            ui = ui + 1;
        }
        true
    }

    /// Shrinks an unnamed retained device region (`kv_ro`) below unit `first` before an orphaned
    /// segment starting at `first` is withdrawn by reclaim: evicts cached blocks reaching past
    /// `first`, returns freed pages, shrinks the arena in its ledger and region table, and retires
    /// any now-empty closed-session ledger.
    pub(crate) fn shrink_unnamed_for_withdraw(&mut self, region: u8, first: u32)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            held_eq(final(self)._ghost_held@, old(self)._ghost_held@),
            held_eq(final(self)._ghost_priv@, old(self)._ghost_priv@),
            final(self)._ghost_commit@ == old(self)._ghost_commit@,
            keeps_outputs(*old(self), *final(self)),
            final(self).workload.now == old(self).workload.now,
            final(self).topology.regions@.len() == old(self).topology.regions@.len(),
    {
        let r_idx = region as usize;
        if r_idx >= self.topology.regions.len() || self.has_active_lessee(region) {
            return;
        }
        let reserved = self.topology.regions[r_idx].span().0;
        let cur_units = self.topology.regions[r_idx].units();
        let cur_end = super::util::sat_add_u32(reserved, cur_units);
        if cur_units == 0 || first >= cur_end {
            return;
        }
        let kept_units = super::util::sat_sub_u32(first, reserved);
        let part_bytes = self.topology.regions[r_idx].part_bytes;
        let kept_bytes: u64 = if kept_units == 0 {
            0
        } else if part_bytes > 0 && (kept_units as u64) <= u64::MAX / part_bytes {
            proof {
                assert((kept_units as int) * (part_bytes as int) <= u64::MAX as int)
                    by (nonlinear_arith)
                    requires
                        part_bytes > 0,
                        (kept_units as u64) <= u64::MAX / part_bytes;
            }
            (kept_units as u64) * part_bytes
        } else {
            u64::MAX
        };
        let effective_target = match self.topology.regions[r_idx].target_units() {
            Some(prev) if prev < kept_units => prev,
            _ => kept_units,
        };
        self.set_region_target_units(region, Some(effective_target));
        self.converge_target_budgeted(
            region,
            kept_bytes,
            Some(kept_units),
            super::arena::extents::LEAF,
        );
        let saved = self.take_unpublished();
        self.return_due();
        self.restore_unpublished(saved);
        let _ = self.try_finish_target_shrink(region, kept_bytes, kept_units);
        self.retire_ledgers(None);
    }

    /// Spec predicate: page location `loc` lies in `arena` and extends strictly past `bytes`.
    pub(crate) open spec fn page_reaches_past_spec(loc: Location, arena: u32, bytes: u64) -> bool {
        match loc {
            Location::Page(page) => page.arena == arena && (page.offset as int + page.bytes as int > bytes as int),
            Location::Tier(_) => false,
        }
    }

    /// Spec predicate: paged block `id` has at least one page in `arena` reaching strictly past
    /// `bytes`.
    pub open(crate) spec fn block_reaches_past_spec(&self, id: BlockId, arena: u32, bytes: u64) -> bool {
        (id as int) < self.store.blocks@.len()
            && match self.store.blocks@[id as int] {
                Some(block) => match block.paged {
                    Some(paged) => exists|i: int| 0 <= i < paged.pages@.len()
                        && Self::page_reaches_past_spec(#[trigger] paged.pages@[i], arena, bytes),
                    None => false,
                },
                None => false,
            }
    }

    /// Whether paged block `id` has a page in arena `arena` that reaches past the arena's first
    /// `bytes` bytes.
    pub(crate) fn reaches_past(&self, id: BlockId, arena: u32, bytes: u64) -> (yes: bool)
        ensures
            yes == self.block_reaches_past_spec(id, arena, bytes),
    {
        if id >= self.store.blocks.len() {
            return false;
        }
        let paged = match &self.store.blocks[id] {
            Some(block) => match &block.paged {
                Some(paged) => paged,
                None => return false,
            },
            None => return false,
        };
        let mut i: usize = 0;
        while i < paged.pages.len()
            invariant
                (id as int) < self.store.blocks@.len(),
                self.store.blocks@[id as int] is Some,
                self.store.blocks@[id as int].unwrap().paged == Some(*paged),
                0 <= i <= paged.pages@.len(),
                forall|k: int| 0 <= k < i ==> !Self::page_reaches_past_spec(#[trigger] paged.pages@[k], arena, bytes),
            decreases paged.pages@.len() - i,
        {
            match paged.pages[i] {
                Location::Page(page) => {
                    if page.arena == arena && (page.offset as u128) + (page.bytes as u128) > (bytes as u128) {
                        proof {
                            assert(self.store.blocks@[id as int].unwrap().paged.unwrap().pages@[i as int] == paged.pages@[i as int]);
                            assert(Self::page_reaches_past_spec(self.store.blocks@[id as int].unwrap().paged.unwrap().pages@[i as int], arena, bytes));
                        }
                        return true;
                    }
                },
                Location::Tier(_) => {},
            }
            i = i + 1;
        }
        false
    }

    /// Whether paged block `id` currently holds a page in arena `arena`.
    pub(crate) fn block_has_page_in(&self, id: BlockId, arena: u32) -> bool {
        if id >= self.store.blocks.len() {
            return false;
        }
        let paged = match &self.store.blocks[id] {
            Some(block) => match &block.paged {
                Some(paged) => paged,
                None => return false,
            },
            None => return false,
        };
        let mut i: usize = 0;
        while i < paged.pages.len()
            decreases paged.pages@.len() - i,
        {
            match paged.pages[i] {
                Location::Page(page) => {
                    if page.arena == arena {
                        return true;
                    }
                },
                Location::Tier(_) => {},
            }
            i = i + 1;
        }
        false
    }

    /// Whether block `id` holds storage in any closed region: for a paged block, checks the actual
    /// physical arena of each live page so a block allocated in an epoch-private `kv_rw` and
    /// published into still-open `kv_ro` is not treated as closed when its writer's `kv_rw` closes;
    /// for non-paged (or page-less) blocks, checks `block.region()`.
    pub(crate) fn block_in_closed_region(&self, id: BlockId) -> bool {
        if id >= self.store.blocks.len() {
            return false;
        }
        let block = match &self.store.blocks[id] {
            Some(block) => block,
            None => return false,
        };
        if let Some(paged) = &block.paged {
            let mut any_page = false;
            let mut i: usize = 0;
            while i < paged.pages.len()
                decreases paged.pages@.len() - i,
            {
                if let Location::Page(page) = paged.pages[i] {
                    any_page = true;
                    if page.arena < self.topology.regions.len() as u32
                        && self.topology.regions[page.arena as usize].is_closed()
                    {
                        return true;
                    }
                }
                i = i + 1;
            }
            if any_page {
                return false;
            }
        }
        let region = block.region() as usize;
        region < self.topology.regions.len() && self.topology.regions[region].is_closed()
    }

    /// Whether paged block `id` holds at least one page in another arena than `arena` and zero
    /// pages in `arena` (for example, a block allocated in an epoch-private `kv_rw` and published
    /// into shared `kv_ro`, which must remain cached when its writer's `kv_rw` region closes).
    pub(crate) fn block_published_elsewhere(&self, id: BlockId, arena: u32) -> bool {
        if id >= self.store.blocks.len() {
            return false;
        }
        let paged = match &self.store.blocks[id] {
            Some(block) => match &block.paged {
                Some(paged) => paged,
                None => return false,
            },
            None => return false,
        };
        let mut elsewhere = false;
        let mut i: usize = 0;
        while i < paged.pages.len()
            decreases paged.pages@.len() - i,
        {
            match paged.pages[i] {
                Location::Page(page) => {
                    if page.arena == arena {
                        return false;
                    }
                    elsewhere = true;
                },
                Location::Tier(_) => {},
            }
            i = i + 1;
        }
        elsewhere
    }

    /// Whether paged block `id` holds at least one page and every page physically resides in
    /// `arena` (for example, a block published into shared `kv_ro` whose pages all lie in `kv_ro`,
    /// regardless of which epoch's `kv_rw` originally allocated it).
    pub(crate) fn block_all_pages_in_arena(&self, id: BlockId, arena: u8) -> bool {
        if id >= self.store.blocks.len() {
            return false;
        }
        let paged = match &self.store.blocks[id] {
            Some(block) => match &block.paged {
                Some(paged) => paged,
                None => return false,
            },
            None => return false,
        };
        if paged.pages.len() == 0 {
            return false;
        }
        let target = arena as u32;
        let mut i: usize = 0;
        while i < paged.pages.len()
            decreases paged.pages@.len() - i,
        {
            match paged.pages[i] {
                Location::Page(page) => {
                    if page.arena != target {
                        return false;
                    }
                },
                Location::Tier(_) => return false,
            }
            i = i + 1;
        }
        true
    }

    /// The partner region paired with `region` on a dual-arena (`[rw, ro]`) context class of
    /// session `client`, or `None` for single-region classes. Scoping to `client` ensures that
    /// when two same-layout epochs coexist with distinct private `kv_rw` regions sharing one
    /// `kv_ro`, resizing `kv_ro` inspects the caller's own `kv_rw` rather than another epoch's.
    pub(crate) fn dual_peer_for(&self, client: ClientId, region: u8) -> Option<u8>
        requires
            self.inv(),
    {
        let mut g: usize = 0;
        while g < self.workload.groups.len()
            invariant
                self.inv(),
                0 <= g,
            decreases self.workload.groups.keys_spec().len() - g,
        {
            if self.workload.groups.key_at(g).0 == client {
                let group = self.workload.groups.val_at(g);
                let mut c: usize = 0;
                while c < group.regions.len()
                    invariant
                        0 <= c <= group.regions@.len(),
                    decreases group.regions@.len() - c,
                {
                    let regs = &group.regions[c];
                    if regs.len() == 2 && regs[0] != regs[1] {
                        if regs[0] == region {
                            return Some(regs[1]);
                        }
                        if regs[1] == region {
                            return Some(regs[0]);
                        }
                    }
                    c = c + 1;
                }
            }
            g = g + 1;
        }
        None
    }

    /// The immutable publish destination region paired with mutable region `rw_region` (`[rw, ro]`
    /// on any open group), or `None` when `rw_region` has no immutable partner. O(1) lookup via
    /// [`Region::immutable_partner`], maintained by [`super::immutable_partners_wf`] (`S9-005`).
    pub(crate) fn immutable_region_for(&self, rw_region: u8) -> (res: Option<u8>)
        requires
            self.inv(),
        ensures
            (rw_region as usize) < self.topology.regions@.len()
                ==> res == self.topology.regions@[rw_region as int].immutable_partner,
    {
        if (rw_region as usize) < self.topology.regions.len() {
            self.topology.regions[rw_region as usize].immutable_partner
        } else {
            None
        }
    }

    /// Page alignments declared for `class` by an open session that maps `region`.
    fn class_page_aligns(&self, region: u8, class: u8) -> Vec<u64>
        requires
            self.inv(),
    {
        let mut g: usize = 0;
        while g < self.workload.groups.len()
            invariant
                self.inv(),
                0 <= g,
            decreases self.workload.groups.keys_spec().len() - g,
        {
            let client = self.workload.groups.key_at(g).0;
            let group = self.workload.groups.val_at(g);
            if (class as usize) < group.regions.len()
                && contains_u8(group.regions[class as usize].as_slice(), region)
            {
                if let Some(cidx) = self.topology.classes_find(client) {
                    let classes = &self.topology.classes.val_at(cidx).0;
                    if (class as usize) < classes.len() {
                        let pages = &classes[class as usize].pages;
                        let mut aligns: Vec<u64> = Vec::with_capacity(pages.len());
                        let mut k: usize = 0;
                        while k < pages.len()
                            invariant
                                0 <= k <= pages@.len(),
                            decreases pages@.len() - k,
                        {
                            aligns.push(pages[k].1);
                            k = k + 1;
                        }
                        return aligns;
                    }
                }
            }
            g = g + 1;
        }
        Vec::new()
    }

    /// In dual-arena mode (`[rw, ro]`), submits a non-destructive copy-on-publish relocation of
    /// committed paged block `bid` from its epoch-private mutable arena into its paired shared
    /// immutable arena, pinning the source block in the mutable ledger with [`arena::PUBLISH_PIN`]
    /// for cross-ledger publishes so compaction cannot relocate it mid-copy.
    pub(crate) fn publish_block_if_dual(
        &mut self,
        owner: OwnerId,
        class: u8,
        at: u32,
        bid: BlockId,
    )
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self)._ghost_held@ == old(self)._ghost_held@,
            final(self)._ghost_priv@ == old(self)._ghost_priv@,
            final(self)._ghost_commit@ == old(self)._ghost_commit@,
            keeps_outputs(*old(self), *final(self)),
            final(self).workload.now == old(self).workload.now,
            final(self).topology.regions@ == old(self).topology.regions@,
            final(self).topology.sessions == old(self).topology.sessions,
            final(self).workload.groups == old(self).workload.groups,
            final(self).workload.owners == old(self).workload.owners,
            final(self).store.cache == old(self).store.cache,
            final(self).workload.copies == old(self).workload.copies,
            final(self).topology.sessions == old(self).topology.sessions,
            final(self).handoffs.imports == old(self).handoffs.imports,
            final(self).topology.classes == old(self).topology.classes,
            final(self).topology.trial == old(self).topology.trial,
            final(self).handoffs.borrows == old(self).handoffs.borrows,
            final(self).paging.placing == old(self).paging.placing,
            final(self).store.blocks@ == old(self).store.blocks@,
    {
        if bid >= self.store.blocks.len() {
            return;
        }
        let (rw_ledger, rw_region, dst, set, writer, cached_key, src_pages) =
            match &self.store.blocks[bid] {
            Some(block) => match &block.paged {
                Some(paged) => {
                    let dst = match self.immutable_region_for(paged.arena) {
                        Some(d) => d,
                        None => return,
                    };
                    let mut list: Vec<(usize, Page)> = Vec::new();
                    let mut k: usize = 0;
                    while k < paged.pages.len()
                        invariant
                            0 <= k <= paged.pages@.len(),
                        decreases paged.pages@.len() - k,
                    {
                        if let Location::Page(p) = paged.pages[k] {
                            if p.arena != dst as u32 {
                                list.push((k, p));
                            }
                        }
                        k = k + 1;
                    }
                    (
                        (paged.ledger, paged.tag),
                        paged.arena,
                        dst,
                        paged.set,
                        paged.writer,
                        block.cached,
                        list,
                    )
                },
                None => return,
            },
            None => return,
        };
        if src_pages.len() == 0 {
            return;
        }
        if let Some(key) = cached_key {
            if let Some(cidx) = self.store.cache_find(&key) {
                if self.entry_has_published_copy_in_arena(None, cidx, dst, bid) {
                    return;
                }
            }
        }
        let ro_lidx = match self.arena_ledger(dst) {
            Some(i) => i,
            None => return,
        };
        let ro_ledger = *self.paging.ledgers.key_at(ro_lidx);
        let cross = rw_ledger.0.0 != ro_ledger.0.0
            || rw_ledger.0.1 != ro_ledger.0.1
            || rw_ledger.1 != ro_ledger.1;
        if cross && self.paging.ledgers.val_at(ro_lidx).lessee().0 != writer {
            // The shared immutable ledger's lease has already moved to another session; that
            // session does not map this writer's private `kv_rw` and must not copy from it.
            return;
        }
        let rw_lidx = self.paging.ledger_find(rw_ledger);
        let aligns = self.class_page_aligns(rw_region, class);
        let mut demands: Vec<(BlockId, Demand)> = Vec::with_capacity(src_pages.len());
        let mut pin_pages: Vec<Page> = Vec::with_capacity(src_pages.len());
        let mut deferred: Vec<UnpublishedItem> = Vec::new();
        let mut i: usize = 0;
        while i < src_pages.len()
            invariant
                self.inv(),
                self.paging.ledgers == old(self).paging.ledgers,
                ro_lidx < self.paging.ledgers.keys_spec().len(),
                match rw_lidx {
                    Some(ri) => ri < self.paging.ledgers.keys_spec().len(),
                    None => true,
                },
                0 <= i <= src_pages@.len(),
            decreases src_pages@.len() - i,
        {
            let (k, p) = src_pages[i];
            let align = if k < aligns.len() && aligns[k] > 0 { aligns[k] } else { 1 };
            let demand = (
                set,
                Demand {
                    owner,
                    context: class as u32,
                    position: at,
                    arena: dst as u32,
                    bytes: p.bytes,
                    align,
                    optional: false,
                    copy_of: Some(Location::Page(p)),
                },
            );
            proof {
                self.paging.ledgers.lemma_map_view_at(ro_lidx as int);
            }
            let already_publishing = if cross {
                self.paging.ledgers.val_at(ro_lidx).has_external_publish_for_page(p)
            } else {
                self.paging.ledgers.val_at(ro_lidx).has_publish_from_page(p)
            };
            if already_publishing {
                i = i + 1;
                continue;
            }
            let rw_moving = if cross {
                match rw_lidx {
                    Some(ri) => {
                        proof {
                            self.paging.ledgers.lemma_map_view_at(ri as int);
                        }
                        self.paging.ledgers.val_at(ri).has_flight_from(p)
                    }
                    None => false,
                }
            } else {
                false
            };
            if rw_moving {
                // Source page is currently compacting in `rw_ledger`; defer instead of starting a
                // competing cross-ledger publish from an offset that is about to move. Mark
                // `retry_pending` so compaction completion immediately publishes from the new
                // offset without waiting for another `Freed`/`Resize`.
                deferred.push(UnpublishedItem {
                    ledger: ro_ledger,
                    block: bid,
                    page_index: k,
                    demand,
                    retry_pending: true,
                });
                i = i + 1;
                continue;
            }
            pin_pages.push(p);
            demands.push(demand);
            i = i + 1;
        }
        let mut di: usize = 0;
        while di < deferred.len()
            invariant
                self.inv(),
                self._ghost_held@ == old(self)._ghost_held@,
                self._ghost_priv@ == old(self)._ghost_priv@,
                self._ghost_commit@ == old(self)._ghost_commit@,
                keeps_outputs(*old(self), *self),
                self.workload.now == old(self).workload.now,
                self.topology.regions@ == old(self).topology.regions@,
                self.workload.groups == old(self).workload.groups,
                self.workload.owners == old(self).workload.owners,
                self.store.cache == old(self).store.cache,
                self.workload.copies == old(self).workload.copies,
                self.topology.sessions == old(self).topology.sessions,
                self.handoffs.imports == old(self).handoffs.imports,
                self.topology.classes == old(self).topology.classes,
                self.topology.trial == old(self).topology.trial,
                self.handoffs.borrows == old(self).handoffs.borrows,
                self.paging.placing == old(self).paging.placing,
                self.store.blocks@ == old(self).store.blocks@,
                0 <= di <= deferred@.len(),
            decreases deferred@.len() - di,
        {
            let item = deferred[di];
            let key: UnpublishedKey = (item.block, item.page_index, item.demand.1.arena);
            self.paging.insert_unpublished(key, item);
            di = di + 1;
        }
        if demands.len() == 0 {
            return;
        }
        if cross {
            let _ = self.ledger_take(
                rw_ledger,
                arena::Input::PinPages { block: set, pages: pin_pages },
            );
        }
        // `arena::Input::Publish` only queues or emits `Output::Allocate` (no pool effects).
        let _ = self.ledger_take(ro_ledger, arena::Input::Publish { demands });
    }

    /// Records publish relocation demands that found no room in their destination arena so they
    /// automatically retry once that arena grows or frees pages. Unpins [`arena::PUBLISH_PIN`]
    /// on the source mutable ledger so parked blocks never pin `kv_rw` against compaction or
    /// segment donation while waiting for `kv_ro` to grow.
    fn record_unpublished(&mut self, ro_ledger: LedgerId, demands: Vec<(BlockId, Demand)>)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self)._ghost_held@ == old(self)._ghost_held@,
            final(self)._ghost_priv@ == old(self)._ghost_priv@,
            final(self)._ghost_commit@ == old(self)._ghost_commit@,
            keeps_outputs(*old(self), *final(self)),
            final(self).workload.now == old(self).workload.now,
            final(self).topology.regions@ == old(self).topology.regions@,
            final(self).workload.groups == old(self).workload.groups,
            final(self).workload.owners == old(self).workload.owners,
            final(self).store.cache == old(self).store.cache,
            final(self).workload.copies == old(self).workload.copies,
            final(self).topology.sessions == old(self).topology.sessions,
            final(self).handoffs.imports == old(self).handoffs.imports,
            final(self).topology.classes == old(self).topology.classes,
            final(self).topology.trial == old(self).topology.trial,
            final(self).handoffs.borrows == old(self).handoffs.borrows,
            final(self).paging.placing == old(self).paging.placing,
            final(self).store.blocks@ == old(self).store.blocks@,
    {
        let mut i: usize = 0;
        while i < demands.len()
            invariant
                self.inv(),
                self._ghost_held@ == old(self)._ghost_held@,
                self._ghost_priv@ == old(self)._ghost_priv@,
                self._ghost_commit@ == old(self)._ghost_commit@,
                keeps_outputs(*old(self), *self),
                self.workload.now == old(self).workload.now,
                self.topology.regions@ == old(self).topology.regions@,
                self.workload.groups == old(self).workload.groups,
                self.workload.owners == old(self).workload.owners,
                self.store.cache == old(self).store.cache,
                self.workload.copies == old(self).workload.copies,
                self.topology.sessions == old(self).topology.sessions,
                self.handoffs.imports == old(self).handoffs.imports,
                self.topology.classes == old(self).topology.classes,
                self.topology.trial == old(self).topology.trial,
                self.handoffs.borrows == old(self).handoffs.borrows,
                self.paging.placing == old(self).paging.placing,
                self.store.blocks@ == old(self).store.blocks@,
                0 <= i <= demands@.len(),
            decreases demands@.len() - i,
        {
            let d = demands[i];
            if let Some(Location::Page(src)) = d.1.copy_of {
                let mut is_cross = false;
                if src.arena <= 255 {
                    if let Some(rw_lidx) = self.arena_ledger(src.arena as u8) {
                        let rw_ledger = *self.paging.ledgers.key_at(rw_lidx);
                        if rw_ledger.0.0 != ro_ledger.0.0
                            || rw_ledger.0.1 != ro_ledger.0.1
                            || rw_ledger.1 != ro_ledger.1
                        {
                            is_cross = true;
                            self.maybe_unpin_publish(rw_ledger, ro_ledger, d.0, src);
                        }
                    }
                }
                if let Some(pidx) = self.paging.places.find(&(src.arena, src.offset)) {
                    let bid = *self.paging.places.val_at(pidx) as BlockId;
                    if bid < self.store.blocks.len() {
                        let found_info: Option<(usize, ClientId)> = match &self.store.blocks[bid] {
                            Some(block) if block.cached.is_some() => match &block.paged {
                                Some(paged) if paged.set == d.0 => {
                                    let mut found: Option<usize> = None;
                                    let mut k: usize = 0;
                                    while k < paged.pages.len()
                                        invariant
                                            0 <= k <= paged.pages@.len(),
                                        decreases paged.pages@.len() - k,
                                    {
                                        if at_place(paged.pages[k], src) {
                                            found = Some(k);
                                        }
                                        k = k + 1;
                                    }
                                    match found {
                                        Some(idx) => Some((idx, paged.writer)),
                                        None => None,
                                    }
                                },
                                _ => None,
                            },
                            _ => None,
                        };
                        if let Some((page_index, writer)) = found_info {
                            let lessee_ok = if is_cross {
                                match self.paging.ledger_find(ro_ledger) {
                                    Some(lidx) => self.paging.ledgers.val_at(lidx).lessee().0 == writer,
                                    None => false,
                                }
                            } else {
                                true
                            };
                            if lessee_ok {
                                let key: UnpublishedKey = (bid, page_index, d.1.arena);
                                if self.paging.unpublished.find(&key).is_none() {
                                    self.paging.insert_unpublished(
                                        key,
                                        UnpublishedItem {
                                            ledger: ro_ledger,
                                            block: bid,
                                            page_index,
                                            demand: d,
                                            retry_pending: false,
                                        },
                                    );
                                }
                            }
                        }
                    }
                }
            }
            i = i + 1;
        }
    }

    /// Retries queued publish relocations targeting `dst_region` after that arena grows or frees
    /// pages, refreshing each page's current source offset in case it compacted while waiting and
    /// re-pinning cross-ledger sources per page (`#1433` A1 + A2).
    ///
    /// When `max_bytes` is `Some(budget)` (an `Effect::Freed` retry), pops from the per-arena FIFO
    /// queue in `O(k)` until `budget_used >= budget` (and skips when `dst_ledger` has a deferred
    /// step-end `Migrate`, `#1440` T3). When `max_bytes` is `None` (a growing `Resize`), drains
    /// all queued items targeting `dst_region` in one batch.
    pub(crate) fn retry_unpublished(&mut self, dst_region: u8, max_bytes: Option<u64>)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self)._ghost_held@ == old(self)._ghost_held@,
            final(self)._ghost_priv@ == old(self)._ghost_priv@,
            final(self)._ghost_commit@ == old(self)._ghost_commit@,
            keeps_outputs(*old(self), *final(self)),
            final(self).workload.now == old(self).workload.now,
            final(self).topology.regions@ == old(self).topology.regions@,
            final(self).workload.groups == old(self).workload.groups,
            final(self).workload.owners == old(self).workload.owners,
            final(self).store.cache == old(self).store.cache,
            final(self).workload.copies == old(self).workload.copies,
            final(self).topology.sessions == old(self).topology.sessions,
            final(self).handoffs.imports == old(self).handoffs.imports,
            final(self).topology.classes == old(self).topology.classes,
            final(self).topology.trial == old(self).topology.trial,
            final(self).handoffs.borrows == old(self).handoffs.borrows,
            final(self).paging.placing == old(self).paging.placing,
            final(self).store.blocks@ == old(self).store.blocks@,
    {
        if self.paging.unpublished.len() == 0 {
            return;
        }
        let target = dst_region as u32;
        let dst_lidx = self.arena_ledger(dst_region);
        let dst_ledger = match dst_lidx {
            Some(lidx) => Some(*self.paging.ledgers.key_at(lidx)),
            None => None,
        };
        if max_bytes.is_some() {
            if let Some(lidx) = dst_lidx {
                if self.paging.ledgers.val_at(lidx).has_pending_migrate() {
                    return;
                }
            }
        }
        proof {
            reveal(unpublished_queues_wf);
        }
        let mut queue = match self.paging.unpublished_queues.remove(&target) {
            Some(q) => q,
            None => return,
        };
        let mut deferred_keys: Vec<UnpublishedKey> = Vec::new();
        let mut deferred_seen: DenseMap<UnpublishedKey, u8> = DenseMap::new();
        let mut seen_src: DenseMap<(u32, u64), u8> = DenseMap::new();
        let mut demands: Vec<(BlockId, Demand)> = Vec::new();
        let mut pins: Vec<(LedgerId, usize, Page)> = Vec::new();
        let mut budget_used: u64 = 0;
        while !queue.is_empty()
            invariant
                self.inv(),
                self.paging.ledgers == old(self).paging.ledgers,
                self._ghost_held@ == old(self)._ghost_held@,
                self._ghost_priv@ == old(self)._ghost_priv@,
                self._ghost_commit@ == old(self)._ghost_commit@,
                keeps_outputs(*old(self), *self),
                self.workload.now == old(self).workload.now,
                self.topology.regions@ == old(self).topology.regions@,
                self.workload.groups == old(self).workload.groups,
                self.workload.owners == old(self).workload.owners,
                self.store.cache == old(self).store.cache,
                self.workload.copies == old(self).workload.copies,
                self.topology.sessions == old(self).topology.sessions,
                self.handoffs.imports == old(self).handoffs.imports,
                self.topology.classes == old(self).topology.classes,
                self.topology.trial == old(self).topology.trial,
                self.handoffs.borrows == old(self).handoffs.borrows,
                self.paging.placing == old(self).paging.placing,
                self.store.blocks@ == old(self).store.blocks@,
                queue.wf(),
                deferred_seen.wf(),
                seen_src.wf(),
                match dst_lidx {
                    Some(lidx) => lidx < self.paging.ledgers.keys_spec().len(),
                    None => true,
                },
            decreases queue.view().len(),
        {
            if let Some(budget) = max_bytes {
                if budget_used >= budget {
                    break;
                }
            }
            let key = match queue.pop_front() {
                Some(k) => k,
                None => break,
            };
            if deferred_seen.find(&key).is_some() {
                continue;
            }
            let item = match self.paging.unpublished.remove(&key) {
                Some(it) => it,
                None => continue,
            };
            if item.demand.1.arena != target {
                self.paging.insert_unpublished(key, item);
                continue;
            }
            if item.block >= self.store.blocks.len() {
                continue;
            }
            let ro_lidx = match (dst_lidx, dst_ledger) {
                (Some(lidx), Some(dl))
                    if dl.0.0 == item.ledger.0.0
                        && dl.0.1 == item.ledger.0.1
                        && dl.1 == item.ledger.1 =>
                {
                    lidx
                }
                _ => {
                    continue;
                }
            };
            let cur_src: Option<(LedgerId, Page)> = match &self.store.blocks[item.block] {
                Some(block) if block.cached.is_some() => match &block.paged {
                    Some(paged)
                        if paged.set == item.demand.0
                            && item.page_index < paged.pages.len() =>
                    {
                        match paged.pages[item.page_index] {
                            Location::Page(p)
                                if p.arena != target
                                    && !(p.arena < self.topology.regions.len() as u32
                                        && self.topology.regions[p.arena as usize].is_closed()) =>
                            {
                                Some(((paged.ledger, paged.tag), p))
                            }
                            _ => None,
                        }
                    },
                    _ => None,
                },
                _ => None,
            };
            if let Some((rw_ledger, src)) = cur_src {
                let cross = rw_ledger.0.0 != item.ledger.0.0
                    || rw_ledger.0.1 != item.ledger.0.1
                    || rw_ledger.1 != item.ledger.1;
                proof {
                    self.paging.ledgers.lemma_map_view_at(ro_lidx as int);
                }
                if cross {
                    if self.paging.ledgers.val_at(ro_lidx).has_external_publish_for_page(src) {
                        continue;
                    }
                    let rw_moving = match self.paging.ledger_find(rw_ledger) {
                        Some(rw_lidx) => {
                            proof {
                                self.paging.ledgers.lemma_map_view_at(rw_lidx as int);
                            }
                            self.paging.ledgers.val_at(rw_lidx).has_flight_from(src)
                        }
                        None => false,
                    };
                    if rw_moving {
                        // Compaction in `rw_ledger` is moving `src`; keep the retry queued with
                        // `retry_pending = true` so compaction completion immediately publishes
                        // from the new offset, or keeps it queued if compaction fails.
                        let mut deferred_item = item;
                        deferred_item.retry_pending = true;
                        let _ = self.paging.unpublished.insert(key, deferred_item);
                        let _ = deferred_seen.insert(key, 1u8);
                        deferred_keys.push(key);
                        continue;
                    }
                } else {
                    if self.paging.ledgers.val_at(ro_lidx).has_flight_from(src) {
                        let mut deferred_item = item;
                        deferred_item.retry_pending = true;
                        let _ = self.paging.unpublished.insert(key, deferred_item);
                        let _ = deferred_seen.insert(key, 1u8);
                        deferred_keys.push(key);
                        continue;
                    }
                    if self.paging.ledgers.val_at(ro_lidx).has_publish_from_page(src) {
                        continue;
                    }
                }
                // O(1) deduplication against any demand already batched for the same source page
                // in this retry pass.
                let src_key = (src.arena, src.offset);
                if seen_src.find(&src_key).is_some() {
                    continue;
                }
                let _ = seen_src.insert(src_key, 1u8);
                if cross {
                    pins.push((rw_ledger, item.demand.0, src));
                }
                let mut demand = item.demand;
                demand.1.bytes = src.bytes;
                demand.1.copy_of = Some(Location::Page(src));
                demands.push(demand);
                budget_used = super::util::sat_add_u64(budget_used, src.bytes);
            }
        }
        let mut di: usize = 0;
        while di < deferred_keys.len()
            invariant
                queue.wf(),
                0 <= di <= deferred_keys@.len(),
            decreases deferred_keys@.len() - di,
        {
            queue.push_back(deferred_keys[di]);
            di = di + 1;
        }
        if !queue.is_empty() && self.paging.unpublished.len() > 0 {
            let ghost pre_queues = self.paging.unpublished_queues;
            proof {
                reveal(unpublished_queues_wf);
            }
            let _ = self.paging.unpublished_queues.insert(target, queue);
            proof {
                reveal(unpublished_queues_wf);
                assert forall|a: u32| #[trigger] self.paging.unpublished_queues.dom_spec().contains(a)
                    implies self.paging.unpublished_queues.map_view()[a].wf() by {
                    if a != target {
                        assert(pre_queues.dom_spec().contains(a));
                    }
                };
            }
        } else if self.paging.unpublished.len() == 0 {
            self.paging.unpublished_queues = DenseMap::new();
            proof {
                reveal(unpublished_queues_wf);
            }
        }
        let mut pi: usize = 0;
        while pi < pins.len()
            invariant
                self.inv(),
                self._ghost_held@ == old(self)._ghost_held@,
                self._ghost_priv@ == old(self)._ghost_priv@,
                self._ghost_commit@ == old(self)._ghost_commit@,
                keeps_outputs(*old(self), *self),
                self.workload.now == old(self).workload.now,
                self.topology.regions@ == old(self).topology.regions@,
                self.workload.groups == old(self).workload.groups,
                self.workload.owners == old(self).workload.owners,
                self.store.cache == old(self).store.cache,
                self.workload.copies == old(self).workload.copies,
                self.topology.sessions == old(self).topology.sessions,
                self.handoffs.imports == old(self).handoffs.imports,
                self.topology.classes == old(self).topology.classes,
                self.topology.trial == old(self).topology.trial,
                self.handoffs.borrows == old(self).handoffs.borrows,
                self.paging.placing == old(self).paging.placing,
                self.store.blocks@ == old(self).store.blocks@,
                0 <= pi <= pins@.len(),
            decreases pins@.len() - pi,
        {
            let (rw_ledger, set, src) = pins[pi];
            let mut one: Vec<Page> = Vec::new();
            one.push(src);
            let _ = self.ledger_take(
                rw_ledger,
                arena::Input::PinPages { block: set, pages: one },
            );
            pi = pi + 1;
        }
        if demands.len() > 0 {
            if let Some(dl) = dst_ledger {
                let _ = self.ledger_take(dl, arena::Input::Publish { demands });
            }
        }
    }

    /// Removes and returns every queued unpublished publish item and its derived per-arena FIFO
    /// queues in O(1).
    pub(crate) fn take_unpublished(&mut self) -> (out: SavedUnpublished)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            out.wf(),
            final(self).paging.ledgers == old(self).paging.ledgers,
            final(self)._ghost_held@ == old(self)._ghost_held@,
            final(self)._ghost_priv@ == old(self)._ghost_priv@,
            final(self)._ghost_commit@ == old(self)._ghost_commit@,
            keeps_outputs(*old(self), *final(self)),
            final(self).workload.now == old(self).workload.now,
            final(self).topology.regions@ == old(self).topology.regions@,
            final(self).workload.groups == old(self).workload.groups,
            final(self).workload.owners == old(self).workload.owners,
            final(self).store.cache == old(self).store.cache,
            final(self).workload.copies == old(self).workload.copies,
            final(self).topology.sessions == old(self).topology.sessions,
            final(self).handoffs.imports == old(self).handoffs.imports,
            final(self).topology.classes == old(self).topology.classes,
            final(self).topology.trial == old(self).topology.trial,
            final(self).handoffs.borrows == old(self).handoffs.borrows,
            final(self).paging.placing == old(self).paging.placing,
            final(self).store.blocks@ == old(self).store.blocks@,
    {
        let mut map: DenseMap<UnpublishedKey, UnpublishedItem> = DenseMap::new();
        let mut queues: DenseMap<u32, FifoQueue<UnpublishedKey>> = DenseMap::new();
        core::mem::swap(&mut self.paging.unpublished, &mut map);
        core::mem::swap(&mut self.paging.unpublished_queues, &mut queues);
        proof {
            reveal(unpublished_queues_wf);
        }
        SavedUnpublished { map, queues }
    }

    /// Re-appends previously saved unpublished publish items in O(1) when empty, or O(U) otherwise.
    pub(crate) fn restore_unpublished(&mut self, items: SavedUnpublished)
        requires
            old(self).inv(),
            items.wf(),
        ensures
            final(self).inv(),
            final(self)._ghost_held@ == old(self)._ghost_held@,
            final(self)._ghost_priv@ == old(self)._ghost_priv@,
            final(self)._ghost_commit@ == old(self)._ghost_commit@,
            keeps_outputs(*old(self), *final(self)),
            final(self).workload.now == old(self).workload.now,
            final(self).topology.regions@ == old(self).topology.regions@,
            final(self).workload.groups == old(self).workload.groups,
            final(self).workload.owners == old(self).workload.owners,
            final(self).store.cache == old(self).store.cache,
            final(self).workload.copies == old(self).workload.copies,
            final(self).topology.sessions == old(self).topology.sessions,
            final(self).handoffs.imports == old(self).handoffs.imports,
            final(self).topology.classes == old(self).topology.classes,
            final(self).topology.trial == old(self).topology.trial,
            final(self).handoffs.borrows == old(self).handoffs.borrows,
            final(self).paging.placing == old(self).paging.placing,
            final(self).store.blocks@ == old(self).store.blocks@,
    {
        if self.paging.unpublished.len() == 0 {
            self.paging.unpublished = items.map;
            self.paging.unpublished_queues = items.queues;
            return;
        }
        self.paging.reinsert_saved(items, None);
    }

    /// Collects the region indices of all epoch-private [`LEDGER_MUTABLE`] arenas leased by
    /// `client`.
    pub(crate) fn dual_mutable_regions_for_client(&self, client: ClientId) -> Vec<u8>
        requires
            self.inv(),
    {
        let mut regions: Vec<u8> = Vec::new();
        let mut i: usize = 0;
        while i < self.paging.ledgers.len()
            invariant
                self.inv(),
                0 <= i,
            decreases self.paging.ledgers.keys_spec().len() - i,
        {
            if self.paging.ledgers.key_at(i).1 == LEDGER_MUTABLE
                && self.paging.ledgers.val_at(i).lessee().0 == client
            {
                let arenas = self.paging.ledgers.val_at(i).arenas();
                let mut a: usize = 0;
                while a < arenas.len()
                    invariant
                        0 <= a <= arenas@.len(),
                    decreases arenas@.len() - a,
                {
                    let idx = arenas[a].index();
                    if idx <= 255 && !contains_u8(regions.as_slice(), idx as u8) {
                        regions.push(idx as u8);
                    }
                    a = a + 1;
                }
            }
            i = i + 1;
        }
        regions
    }

    /// Evicts unheld cached blocks residing in any epoch-private [`LEDGER_MUTABLE`] arena leased
    /// by closing session `client`, releasing their pages via bounded reverse tail-leaf
    /// convergence so the private ledger drains and retires cleanly at `Close`.
    pub(crate) fn evict_dual_mutable_for_client(&mut self, client: ClientId)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            held_eq(final(self)._ghost_held@, old(self)._ghost_held@),
            held_eq(final(self)._ghost_priv@, old(self)._ghost_priv@),
            final(self)._ghost_commit@ == old(self)._ghost_commit@,
            keeps_outputs(*old(self), *final(self)),
            final(self).workload.now == old(self).workload.now,
            final(self).topology.regions@.len() == old(self).topology.regions@.len(),
            super::regions_units_le(old(self).topology.regions@, final(self).topology.regions@),
            final(self).topology.sessions == old(self).topology.sessions,
            super::reclaim_frame(*old(self), *final(self)),
    {
        let regions = self.dual_mutable_regions_for_client(client);
        let mut r: usize = 0;
        while r < regions.len()
            invariant
                self.inv(),
                held_eq(self._ghost_held@, old(self)._ghost_held@),
                held_eq(self._ghost_priv@, old(self)._ghost_priv@),
                self._ghost_commit@ == old(self)._ghost_commit@,
                keeps_outputs(*old(self), *self),
                self.workload.now == old(self).workload.now,
                self.topology.regions@.len() == old(self).topology.regions@.len(),
                super::regions_units_le(old(self).topology.regions@, self.topology.regions@),
                self.topology.sessions == old(self).topology.sessions,
                super::reclaim_frame(*old(self), *self),
                0 <= r <= regions@.len(),
            decreases regions@.len() - r,
        {
            let reg = regions[r];
            if (reg as usize) < self.topology.regions.len() {
                self.converge_target_budgeted(reg, 0, None, super::arena::extents::LEAF);
            }
            r = r + 1;
        }
    }

    /// Sets or clears the background withdrawal ceiling (`target_units`) on `region` while
    /// preserving all region span, quota, and block invariants.
    pub(crate) fn set_region_target_units(&mut self, region: u8, target: Option<u32>)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self)._ghost_held@ == old(self)._ghost_held@,
            final(self)._ghost_priv@ == old(self)._ghost_priv@,
            final(self)._ghost_commit@ == old(self)._ghost_commit@,
            keeps_outputs(*old(self), *final(self)),
            final(self).workload.now == old(self).workload.now,
            final(self).topology.regions@.len() == old(self).topology.regions@.len(),
            super::regions_units_le(old(self).topology.regions@, final(self).topology.regions@),
            forall|r: int| 0 <= r < final(self).topology.regions@.len() ==>
                final(self).topology.regions@[r].units_spec() == old(self).topology.regions@[r].units_spec(),
            final(self).topology.sessions == old(self).topology.sessions,
            final(self).workload.groups == old(self).workload.groups,
            final(self).workload.owners == old(self).workload.owners,
            final(self).workload.copies == old(self).workload.copies,
            final(self).store.cache == old(self).store.cache,
            final(self).handoffs.borrows == old(self).handoffs.borrows,
            final(self).paging.placing == old(self).paging.placing,
            final(self).store.blocks@ == old(self).store.blocks@,
            (region as int) < old(self).topology.regions@.len() ==>
                final(self).topology.regions@[region as int].target_units == target,
    {
        let r_idx = region as usize;
        if r_idx >= self.topology.regions.len() {
            return;
        }
        let ghost old_regions = self.topology.regions@;
        let ghost pre_host = *self;
        self.topology.regions[r_idx].set_target_units(target);
        proof { super::swap::lemma_host_lent_meta(pre_host, *self); }
        proof {
            super::lemma_immutable_partners_wf_frame(
                old_regions,
                self.topology.regions@,
                self.workload.groups.vals_spec(),
                self.workload.groups.vals_spec(),
            );
            super::lemma_regions_covered_same_nonfree(
                old_regions,
                self.topology.regions@,
                self.store.blocks@,
                r_idx as int,
            );
            assert forall|bid: int| 0 <= bid < self.store.blocks@.len() implies
                match #[trigger] self.store.blocks@[bid] {
                    None => true,
                    Some(b) => b.wf(self.topology.regions@),
                }
            by {
                if let Some(b) = self.store.blocks@[bid] {
                    assert forall|k: int| 0 <= k < b.runs@.len() implies {
                        let br = #[trigger] b.runs@[k];
                        &&& (br.region as int) < self.topology.regions@.len()
                        &&& br.wf(
                            br.region,
                            self.topology.regions@[br.region as int].span_spec().0,
                            self.topology.regions@[br.region as int].span_spec().1,
                        )
                        &&& self.topology.regions@[br.region as int].free_set().disjoint(br.unit_set())
                        &&& self.topology.regions@[br.region as int].outside_set().disjoint(br.unit_set())
                    } by {
                        let br = b.runs@[k];
                        if br.region as int == r_idx as int {
                            assert(self.topology.regions@[r_idx as int].free@ == old_regions[r_idx as int].free@);
                            assert(self.topology.regions@[r_idx as int].outside@ == old_regions[r_idx as int].outside@);
                        }
                    };
                }
            };
        }
    }

    /// Clears `target_units` on `region` only when the region's current capacity already satisfies
    /// the recorded declarative target (`units <= target_units`), preserving any stricter pending
    /// shrink target.
    pub(crate) fn clear_satisfied_target_units(&mut self, region: u8)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self)._ghost_held@ == old(self)._ghost_held@,
            final(self)._ghost_priv@ == old(self)._ghost_priv@,
            final(self)._ghost_commit@ == old(self)._ghost_commit@,
            keeps_outputs(*old(self), *final(self)),
            final(self).workload.now == old(self).workload.now,
            final(self).topology.regions@.len() == old(self).topology.regions@.len(),
            super::regions_units_le(old(self).topology.regions@, final(self).topology.regions@),
            forall|r: int| 0 <= r < final(self).topology.regions@.len() ==>
                final(self).topology.regions@[r].units_spec() == old(self).topology.regions@[r].units_spec(),
            final(self).topology.sessions == old(self).topology.sessions,
            final(self).workload.groups == old(self).workload.groups,
            final(self).workload.owners == old(self).workload.owners,
            final(self).workload.copies == old(self).workload.copies,
            final(self).store.cache == old(self).store.cache,
            final(self).handoffs.borrows == old(self).handoffs.borrows,
            final(self).paging.placing == old(self).paging.placing,
            final(self).store.blocks@ == old(self).store.blocks@,
    {
        let r_idx = region as usize;
        if r_idx >= self.topology.regions.len() {
            return;
        }
        if let Some(cur) = self.topology.regions[r_idx].target_units() {
            if self.topology.regions[r_idx].units() <= cur {
                self.set_region_target_units(region, None);
            }
        }
    }

    /// Attempts to contract `region` to `(target_bytes, target_units)`: shrinks the ledger and
    /// region quota when no live extents remain past `target_bytes`, and clears `target_units`
    /// only when the region's current recorded withdrawal ceiling is already satisfied
    /// (`units <= target_units`), preserving any stricter pending withdrawal ceiling on unnamed
    /// regions.
    pub(crate) fn try_finish_target_shrink(
        &mut self,
        region: u8,
        target_bytes: u64,
        target_units: u32,
    ) -> (shrunk: bool)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            held_eq(final(self)._ghost_held@, old(self)._ghost_held@),
            held_eq(final(self)._ghost_priv@, old(self)._ghost_priv@),
            final(self)._ghost_commit@ == old(self)._ghost_commit@,
            keeps_outputs(*old(self), *final(self)),
            final(self).workload.now == old(self).workload.now,
            final(self).topology.regions@.len() == old(self).topology.regions@.len(),
            super::regions_units_le(old(self).topology.regions@, final(self).topology.regions@),
            final(self).topology.sessions == old(self).topology.sessions,
            super::reclaim_frame(*old(self), *final(self)),
            final(self).workload.owners.dom_spec() =~= old(self).workload.owners.dom_spec(),
    {
        let r_idx = region as usize;
        if r_idx >= self.topology.regions.len() {
            return false;
        }
        let now = self.topology.regions[r_idx].units();
        if target_units >= now {
            self.clear_satisfied_target_units(region);
            return true;
        }
        let end = self.topology.regions[r_idx].tail_of(target_units);
        let owner = match self.arena_ledger(region) {
            Some(lidx) => Some(*self.paging.ledgers.key_at(lidx)),
            None => None,
        };
        match owner {
            Some(ledger) => {
                let effects = self.ledger_take(
                    ledger,
                    arena::Input::Resize { arena: region as u32, bytes: target_bytes },
                );
                self.apply(effects);
                let taken = match self.paging.ledger_find(ledger) {
                    Some(lidx) => self.paging.ledgers.val_at(lidx).arena_bytes(region as u32),
                    None => None,
                };
                if taken == Some(target_bytes) {
                    self.shrink_region_to_quota(region, end);
                    self.clear_satisfied_target_units(region);
                    true
                } else {
                    false
                }
            }
            None => {
                self.shrink_region_to_quota(region, end);
                self.clear_satisfied_target_units(region);
                true
            }
        }
    }

    /// Finalizes a bounded shrinking `Request::SetTarget` after its reverse tail-leaf convergence
    /// sweep completes, contracting to `(target_bytes, target_units)` when no live extents remain
    /// past `target_bytes` without regrowing if the region already shrank below `target_units`.
    /// Never leaves `target_units` armed for an active lessee: future shrinks synchronize strictly
    /// via explicit `Request::SetTarget -> Completion::Resized` handshakes.
    pub(crate) fn finish_set_target_shrink(
        &mut self,
        queue: QueueId,
        arena: u32,
        region: u8,
        target_bytes: u64,
        target_units: u32,
    ) -> (res: Taken)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            held_eq(final(self)._ghost_held@, old(self)._ghost_held@),
            held_eq(final(self)._ghost_priv@, old(self)._ghost_priv@),
            final(self)._ghost_commit@ == old(self)._ghost_commit@,
            keeps_outputs(*old(self), *final(self)),
            final(self).workload.now == old(self).workload.now,
            final(self).topology.regions@.len() == old(self).topology.regions@.len(),
            final(self).topology.sessions == old(self).topology.sessions,
            super::regions_units_le(old(self).topology.regions@, final(self).topology.regions@),
            super::reclaim_frame(*old(self), *final(self)),
            final(self).workload.owners.dom_spec() =~= old(self).workload.owners.dom_spec(),
    {
        if arena > 255 || (region as usize) >= self.topology.regions.len() || arena as u8 != region {
            return Err(Cause::Class);
        }
        if let Some(lidx) = self.arena_ledger(region) {
            let lessee = self.paging.ledgers.val_at(lidx).lessee();
            if lessee.0 != queue.0 || lessee.1 != queue.1 {
                return Err(Cause::Class);
            }
        }
        self.set_region_target_units(region, None);
        let now = self.topology.regions[region as usize].units();
        if target_units < now {
            let _ = self.try_finish_target_shrink(region, target_bytes, target_units);
        }
        Ok(Some(Completion::Resized { bytes: self.arena_bytes(region) }))
    }

    /// `SetTarget`: updates the capacity of arena region `arena` toward `bytes` (of its part bytes
    /// a unit). Growing updates expand monotonically up to peer/dual caps; shrinking updates
    /// attempt contraction within this request and report the exact achieved capacity in
    /// `Completion::Resized` without arming asynchronous background shrink behind an active
    /// lessee's allocator.
    pub(crate) fn set_target_inner(
        &mut self,
        queue: QueueId,
        id: RequestId,
        arena: u32,
        bytes: u64,
    ) -> (res: Taken)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            held_eq(final(self)._ghost_held@, old(self)._ghost_held@),
            held_eq(final(self)._ghost_priv@, old(self)._ghost_priv@),
            final(self)._ghost_commit@ == old(self)._ghost_commit@,
            keeps_outputs(*old(self), *final(self)),
            final(self).workload.now == old(self).workload.now,
            final(self).topology.regions@.len() == old(self).topology.regions@.len(),
            arena <= 255
                && (arena as int) < old(self).topology.regions@.len()
                && old(self).region_segmented_spec(arena as u8)
                ==> forall|peer: ClientId|
                    #[trigger] old(self).topology.mapped.dom_spec().contains((peer, arena as u8))
                    && old(self).peer_active_writer_spec(queue.0, peer)
                    ==> (
                        final(self).topology.regions@[arena as int].units_spec()
                            <= old(self).topology.regions@[arena as int].units_spec()
                        || final(self).topology.regions@[arena as int].units_spec()
                            <= old(self).peer_effective_mapped_spec(peer, arena as u8)
                    ),
            // On a growing resize, `Completion::Resized` is queued on `completions` before
            // `retry_unpublished` enqueues any `Output::Allocate` on `asked`, so `Machine::next`
            // delivers `Resized` strictly ahead of publish retry upcalls (`ResizeBeforeUpcall`).
            res == Ok(None) ==> exists|k: int|
                old(self).outbox.completions.view().len() <= k
                    && k < final(self).outbox.completions.view().len()
                    && (#[trigger] final(self).outbox.completions.view()[k]).0 == queue
                    && final(self).outbox.completions.view()[k].1 == id
                    && final(self).outbox.completions.view()[k].2 is Resized,
    {
        if arena > 255 || (arena as usize) >= self.topology.regions.len() {
            return Err(Cause::Class);
        }
        let region = arena as u8;
        let part = self.topology.regions[region as usize].part_bytes;
        if part == 0 || bytes % part != 0 || bytes / part > u32::MAX as u64 {
            return Err(Cause::Size);
        }
        let wanted = (bytes / part) as u32;
        let owner = self.arena_ledger(region);
        let mut ledger: LedgerId = (queue, 0);
        if let Some(lidx) = owner {
            let lessee = self.paging.ledgers.val_at(lidx).lessee();
            if lessee.0 != queue.0 || lessee.1 != queue.1 {
                return Err(Cause::Class);
            }
            ledger = *self.paging.ledgers.key_at(lidx);
        }
        let now = self.topology.regions[region as usize].units();
        if wanted > now {
            let peer_cap = self.active_peer_cap(queue.0, region);
            self.set_region_target_units(region, None);
            let mut eff_wanted = match peer_cap {
                Some(cap) if cap < wanted => cap,
                _ => wanted,
            };
            // Dual-arena partners `[kv_rw, kv_ro]` of the caller's session share one physical
            // segment pool of capacity `span.1 - span.0`: enforce `units(region) + units(peer)
            // <= span.1 - span.0`.
            if let Some(peer) = self.dual_peer_for(queue.0, region) {
                let r_idx = region as usize;
                let p_idx = peer as usize;
                if p_idx < self.topology.regions.len() {
                    let r_span = self.topology.regions[r_idx].span();
                    let p_span = self.topology.regions[p_idx].span();
                    if r_span.0 == p_span.0
                        && r_span.1 == p_span.1
                        && self.topology.regions[r_idx].unit_bytes == self.topology.regions[p_idx].unit_bytes
                    {
                        let total_cap = super::util::sat_sub_u32(r_span.1, r_span.0);
                        let dual_cap =
                            super::util::sat_sub_u32(total_cap, self.topology.regions[p_idx].units());
                        if dual_cap < eff_wanted {
                            eff_wanted = dual_cap;
                        }
                    }
                }
            }
            let mut grown: u32 = 0;
            if eff_wanted > now {
                let delta = eff_wanted - now;
                grown = self.grow_region_from_quota(region, delta);
                if grown < delta {
                    if let Some(peer) = self.dual_peer_for(queue.0, region) {
                        let extra = self.grow_dual_from_peer(region, peer, delta - grown);
                        grown = grown + extra;
                    }
                }
            }
            let bytes_now = self.arena_bytes(region);
            if owner.is_some() {
                let effects = self.ledger_take(ledger, arena::Input::Resize { arena, bytes: bytes_now });
                self.apply(effects);
            }
            // Queue `Completion::Resized` strictly before `retry_unpublished` emits any
            // `Output::Allocate` upcall so allocators always observe grown capacity first.
            let ghost before_resized = self.outbox.completions.view().len();
            self.complete(queue, id, Completion::Resized { bytes: bytes_now });
            let ghost after_resized = self.outbox.completions.view();
            if grown > 0 {
                self.retry_unpublished(region, None);
            }
            proof {
                assert(old(self).outbox.completions.view().len() <= before_resized);
                assert(before_resized < after_resized.len());
                assert(after_resized[before_resized as int]
                    == (queue, id, Completion::Resized { bytes: bytes_now }));
                assert(self.outbox.completions.view()[before_resized as int]
                    == after_resized[before_resized as int]);
            }
            return Ok(None);
        } else if wanted < now {
            self.set_region_target_units(region, None);
            let _ = self.try_finish_target_shrink(region, bytes, wanted);
        } else {
            self.set_region_target_units(region, None);
        }
        Ok(Some(Completion::Resized { bytes: self.arena_bytes(region) }))
    }

    /// New paged blocks of context class `class` for request `request` of queue pair `queue`,
    /// for `owner` of group `group`: one for each entry of `sources`, each page copying the place
    /// its entry names (none when the bytes come from elsewhere), asked of the queue pair's ledger
    /// as one page set placed whole or not at all, whose placement completes the request as `then`
    /// states. Each block is held by the caller and by the placement. `None`, with nothing asked,
    /// when the class has no arena on the group; otherwise the blocks, and the effects of the
    /// ledger's outputs for the caller to carry out once it holds them.
    pub(crate) fn alloc_pages(
        &mut self,
        queue: QueueId,
        request: RequestId,
        (owner, group, class, at): (OwnerId, GroupId, u8, u32),
        sources: &Vec<Option<Vec<Page>>>,
        then: Continuation,
    ) -> (res: Option<(Vec<BlockId>, Vec<Effect>)>)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            match res {
                Some((blocks, _)) => {
                    &&& final(self).workload.groups.dom_spec().contains((queue.0, group))
                    &&& blocks@.len() == sources@.len()
                    &&& forall|b: BlockId| #[trigger] held_at(final(self)._ghost_held@, b)
                        == held_at(old(self)._ghost_held@, b) + bid_seq_count(blocks@, b)
                    &&& forall|b: BlockId| #[trigger] held_at(final(self)._ghost_priv@, b)
                        == held_at(old(self)._ghost_priv@, b) + bid_seq_count(blocks@, b)
                    &&& forall|j: int| 0 <= j < blocks@.len() ==> {
                        let bid = #[trigger] blocks@[j];
                        &&& (bid as int) < final(self).store.blocks@.len()
                        &&& final(self).store.blocks@[bid as int].is_some()
                        &&& final(self).store.blocks@[bid as int].unwrap().valid.nonempty_spec()
                        &&& final(self).store.blocks@[bid as int].unwrap().has_storage_spec()
                    }
                }
                None => final(self)._ghost_held@ == old(self)._ghost_held@
                    && final(self)._ghost_priv@ == old(self)._ghost_priv@,
            },
            final(self)._ghost_commit@ == old(self)._ghost_commit@,
            keeps_outputs(*old(self), *final(self)),
            final(self).workload.now == old(self).workload.now,
            final(self).topology.regions@.len() == old(self).topology.regions@.len(),
            final(self).workload.groups == old(self).workload.groups,
            final(self).workload.owners == old(self).workload.owners,
            final(self).store.cache == old(self).store.cache,
            final(self).workload.copies == old(self).workload.copies,
            final(self).topology.classes == old(self).topology.classes,
            final(self).topology.sessions == old(self).topology.sessions,
            final(self).handoffs.imports == old(self).handoffs.imports,
            final(self).handoffs.borrows == old(self).handoffs.borrows,
            forall|t: (QueueId, RequestId)|
                t != (queue, request) ==>
                    #[trigger] super::task_is_placing(final(self).paging.placing, t)
                        == super::task_is_placing(old(self).paging.placing, t),
            final(self).store.blocks@.len() >= old(self).store.blocks@.len(),
            forall|b: int| 0 <= b < old(self).store.blocks@.len() && old(self).store.blocks@[b].is_some()
                ==> final(self).store.blocks@[b].is_some()
                    && final(self).store.blocks@[b].unwrap().valid == old(self).store.blocks@[b].unwrap().valid
                    && final(self).store.blocks@[b].unwrap().runs@ == old(self).store.blocks@[b].unwrap().runs@
                    && final(self).store.blocks@[b].unwrap().paged == old(self).store.blocks@[b].unwrap().paged,
    {
        let client = queue.0;
        let shapes = match self.shapes(queue, group) {
            Some(s) => s,
            None => return None,
        };
        let mut found: Option<usize> = None;
        let mut s: usize = 0;
        while s < shapes.len()
            invariant
                0 <= s <= shapes@.len(),
                match found {
                    Some(f) => f < shapes@.len(),
                    None => true,
                },
            decreases shapes@.len() - s,
        {
            if shapes[s].class == class {
                found = Some(s);
            }
            s = s + 1;
        }
        let shape = match found {
            Some(s) => &shapes[s],
            None => return None,
        };
        let set = self.paging.next_set;
        if self.paging.placing.find(&(set as u64)).is_some() {
            return None;
        }
        self.paging.next_set = if self.paging.next_set < usize::MAX { self.paging.next_set + 1 } else { 0 };
        let valid = Validity::In(self.lies_in(shape.region, self.memory(client, group)));
        let mut blocks: Vec<BlockId> = Vec::new();
        let mut listed: Vec<(BlockId, u8, u32, u32)> = Vec::new();
        let mut demands: Vec<(BlockId, Demand)> = Vec::new();
        let mut b: usize = 0;
        proof {
            assert forall|x: BlockId| #[trigger] held_at(old(self)._ghost_priv@, x)
                <= held_at(old(self)._ghost_held@, x)
            by {
                assert(block_roles_ok_fields(
                    old(self).store.cache.vals_spec(),
                    old(self).workload.owners.vals_spec(),
                    old(self).workload.groups.vals_spec(),
                    old(self).store.holds.vals_spec(),
                    old(self).workload.copies.vals_spec(),
                    old(self).handoffs.imported_sources.vals_spec(),
                    old(self)._ghost_held@,
                    old(self)._ghost_priv@,
                    old(self)._ghost_commit@,
                    x,
                ));
            };
            assert forall|x: BlockId| #[trigger] held_at(old(self)._ghost_commit@, x)
                <= held_at(old(self)._ghost_held@, x)
            by {
                assert(block_roles_ok_fields(
                    old(self).store.cache.vals_spec(),
                    old(self).workload.owners.vals_spec(),
                    old(self).workload.groups.vals_spec(),
                    old(self).store.holds.vals_spec(),
                    old(self).workload.copies.vals_spec(),
                    old(self).handoffs.imported_sources.vals_spec(),
                    old(self)._ghost_held@,
                    old(self)._ghost_priv@,
                    old(self)._ghost_commit@,
                    x,
                ));
            };
        }
        // Every new block holds the class's representation: a load converts into it.
        let encoding = self.topology.representation(client, class);
        while b < sources.len()
            invariant
                self.inv(),
                !self.paging.placing.dom_spec().contains(set as u64),
                valid.nonempty_spec(),
                keeps_outputs(*old(self), *self),
                self.workload.now == old(self).workload.now,
                self.topology.regions@.len() == old(self).topology.regions@.len(),
                self.workload.groups == old(self).workload.groups,
                self.workload.owners == old(self).workload.owners,
                self.store.cache == old(self).store.cache,
                self.workload.copies == old(self).workload.copies,
                self.topology.classes == old(self).topology.classes,
                self.topology.sessions == old(self).topology.sessions,
                self.handoffs.imports == old(self).handoffs.imports,
                self.handoffs.borrows == old(self).handoffs.borrows,
                self.paging.placing == old(self).paging.placing,
                self._ghost_commit@ == old(self)._ghost_commit@,
                self.store.blocks@.len() >= old(self).store.blocks@.len(),
                forall|x: int| 0 <= x < old(self).store.blocks@.len() && old(self).store.blocks@[x].is_some()
                    ==> self.store.blocks@[x].is_some()
                        && self.store.blocks@[x].unwrap().valid == old(self).store.blocks@[x].unwrap().valid
                        && self.store.blocks@[x].unwrap().runs@ == old(self).store.blocks@[x].unwrap().runs@
                        && self.store.blocks@[x].unwrap().paged == old(self).store.blocks@[x].unwrap().paged,
                0 <= b <= sources@.len(),
                blocks@.len() == b,
                forall|j: int| 0 <= j < blocks@.len() ==> {
                    let bid = #[trigger] blocks@[j];
                    &&& (bid as int) < self.store.blocks@.len()
                    &&& self.store.blocks@[bid as int].is_some()
                    &&& self.store.blocks@[bid as int].unwrap().valid.nonempty_spec()
                    &&& self.store.blocks@[bid as int].unwrap().has_storage_spec()
                },
                forall|x: BlockId| #[trigger] held_at(old(self)._ghost_priv@, x) <= held_at(old(self)._ghost_held@, x),
                forall|x: BlockId| #[trigger] held_at(old(self)._ghost_commit@, x) <= held_at(old(self)._ghost_held@, x),
                forall|x: BlockId| #[trigger] held_at(self._ghost_held@, x)
                    == held_at(old(self)._ghost_held@, x)
                        + bid_seq_count(blocks@, x)
                        + seq_sum(listed@, f_placing_block_refs(x)),
                forall|x: BlockId| #[trigger] held_at(self._ghost_priv@, x)
                    == held_at(old(self)._ghost_priv@, x) + bid_seq_count(blocks@, x),
            decreases sources@.len() - b,
        {
            let ghost pre_blocks = blocks@;
            let ghost pre_listed = listed@;
            let paged = PageTable {
            ledger: shape.ledger.0,
            tag: shape.ledger.1,
            arena: shape.region,
            set,
            writer: client,
            pages: Vec::new(),
        };
            let bid = self.alloc_paged_block(class, encoding, valid, paged);
            // The caller holds the block with no ownership of its own: a copy's write.
            self.disown_block(bid);
            let mut k: usize = 0;
            while k < shape.pages.len()
                invariant
                    0 <= k <= shape.pages@.len(),
                    b < sources@.len(),
                decreases shape.pages@.len() - k,
            {
                let copy_of = match &sources[b] {
                    Some(places) if k < places.len() => Some(Location::Page(places[k])),
                    _ => None,
                };
                demands.push((
                    set,
                    Demand {
                        owner,
                        context: class as u32,
                        position: at,
                        arena: shape.region as u32,
                        bytes: shape.pages[k].0,
                        align: shape.pages[k].1,
                        optional: false,
                        copy_of,
                    },
                ));
                k = k + 1;
            }
            blocks.push(bid);
            let item = (bid, class, at, shape.pages.len() as u32);
            listed.push(item);
            proof {
                assert forall|x: BlockId| #[trigger] held_at(self._ghost_held@, x)
                    == held_at(old(self)._ghost_held@, x)
                        + bid_seq_count(blocks@, x)
                        + seq_sum(listed@, f_placing_block_refs(x))
                by {
                    lemma_seq_sum_push(pre_blocks, bid, f_bid_count(x));
                    lemma_seq_sum_push(pre_listed, item, f_placing_block_refs(x));
                };
                assert forall|x: BlockId| #[trigger] held_at(self._ghost_priv@, x)
                    == held_at(old(self)._ghost_priv@, x) + bid_seq_count(blocks@, x)
                by {
                    lemma_seq_sum_push(pre_blocks, bid, f_bid_count(x));
                };
            }
            b = b + 1;
        }
        let ledger = shape.ledger;
        self.placing_insert_fresh(set as u64, Placing { queue, request, owner, blocks: listed, then });
        let effects = self.ledger_take(ledger, arena::Input::Step { stamp: (client, group, 0), queue, demands });
        Some((blocks, effects))
    }

    /// Spec predicate for whether `class` of `client` is a paged context class.
    pub(crate) open spec fn paged_class_spec(&self, client: ClientId, class: u8) -> bool {
        self.topology.classes.dom_spec().contains(client)
            && (class as usize) < self.topology.classes.map_view()[client].0@.len()
            && self.topology.classes.map_view()[client].0@[class as int].context.is_some()
    }

    /// Whether class `class` of session `client` holds its blocks as pages: a class of a context
    /// the model declares.
    pub(crate) fn paged_class(&self, client: ClientId, class: u8) -> (res: bool)
        requires
            self.inv(),
        ensures
            res == self.paged_class_spec(client, class),
    {
        match self.topology.classes_find(client) {
            Some(idx) => {
                proof {
                    self.topology.classes.lemma_map_view_at(idx as int);
                }
                let list = &self.topology.classes.val_at(idx).0;
                if (class as usize) < list.len() {
                    list[class as usize].context.is_some()
                } else {
                    false
                }
            }
            None => false,
        }
    }

    /// Drops one reference (and its unconsumed private write token) to each block of `lists`.
    pub(crate) fn reclaim_all(&mut self, lists: Vec<Vec<BlockId>>)
        requires
            old(self).inv(),
            forall|b: BlockId| #[trigger] held_at(old(self)._ghost_held@, b) >= seq_sum(lists@, f_vec_bid_refs(b)),
            forall|b: BlockId| #[trigger] held_at(old(self)._ghost_priv@, b) >= seq_sum(lists@, f_vec_bid_refs(b)),
            forall|b: BlockId| #[trigger] held_at(old(self)._ghost_commit@, b) + seq_sum(lists@, f_vec_bid_refs(b))
                <= held_at(old(self)._ghost_held@, b),
        ensures
            final(self).inv(),
            forall|b: BlockId| #[trigger] held_at(final(self)._ghost_held@, b) + seq_sum(lists@, f_vec_bid_refs(b))
                == held_at(old(self)._ghost_held@, b),
            forall|b: BlockId| #[trigger] held_at(final(self)._ghost_priv@, b) + seq_sum(lists@, f_vec_bid_refs(b))
                == held_at(old(self)._ghost_priv@, b),
            final(self)._ghost_commit@ == old(self)._ghost_commit@,
            keeps_outputs(*old(self), *final(self)),
            final(self).workload.now == old(self).workload.now,
            final(self).topology.regions@.len() == old(self).topology.regions@.len(),
            final(self).topology.sessions == old(self).topology.sessions,
            super::reclaim_frame(*old(self), *final(self)),
            final(self).workload.owners == old(self).workload.owners,
    {
        let ghost pre_gh = self._ghost_held@;
        let ghost pre_gp = self._ghost_priv@;
        let ghost pre_gc = self._ghost_commit@;
        proof {
            assert forall|b: BlockId| #[trigger] held_at(pre_gp, b) <= held_at(pre_gh, b)
            by {
                assert(block_roles_ok_fields(
                    self.store.cache.vals_spec(),
                    self.workload.owners.vals_spec(),
                    self.workload.groups.vals_spec(),
                    self.store.holds.vals_spec(),
                    self.workload.copies.vals_spec(),
                    self.handoffs.imported_sources.vals_spec(),
                    pre_gh,
                    pre_gp,
                    pre_gc,
                    b,
                ));
            };
        }
        let mut i: usize = 0;
        while i < lists.len()
            invariant
                self.inv(),
                keeps_outputs(*old(self), *self),
                super::reclaim_frame(*old(self), *self),
                self.workload.owners == old(self).workload.owners,
                self.workload.now == old(self).workload.now,
                self.topology.regions@.len() == old(self).topology.regions@.len(),
                self.topology.sessions == old(self).topology.sessions,
                0 <= i <= lists@.len(),
                pre_gh == old(self)._ghost_held@,
                pre_gp == old(self)._ghost_priv@,
                pre_gc == old(self)._ghost_commit@,
                self._ghost_commit@ == pre_gc,
                forall|b: BlockId| #[trigger] held_at(pre_gp, b) <= held_at(pre_gh, b),
                forall|b: BlockId| #[trigger] held_at(pre_gh, b) >= seq_sum(lists@, f_vec_bid_refs(b)),
                forall|b: BlockId| #[trigger] held_at(pre_gp, b) >= seq_sum(lists@, f_vec_bid_refs(b)),
                forall|b: BlockId| #[trigger] held_at(pre_gc, b) + seq_sum(lists@, f_vec_bid_refs(b))
                    <= held_at(pre_gh, b),
                forall|b: BlockId| #[trigger] held_at(self._ghost_held@, b)
                    + seq_sum(lists@.subrange(0, i as int), f_vec_bid_refs(b))
                    == held_at(pre_gh, b),
                forall|b: BlockId| #[trigger] held_at(self._ghost_priv@, b)
                    + seq_sum(lists@.subrange(0, i as int), f_vec_bid_refs(b))
                    == held_at(pre_gp, b),
            decreases lists@.len() - i,
        {
            let mut k: usize = 0;
            while k < lists[i].len()
                invariant
                    self.inv(),
                    keeps_outputs(*old(self), *self),
                    super::reclaim_frame(*old(self), *self),
                    self.workload.owners == old(self).workload.owners,
                    self.workload.now == old(self).workload.now,
                    self.topology.regions@.len() == old(self).topology.regions@.len(),
                    self.topology.sessions == old(self).topology.sessions,
                    0 <= i < lists@.len(),
                    0 <= k <= lists@[i as int]@.len(),
                    pre_gh == old(self)._ghost_held@,
                    pre_gp == old(self)._ghost_priv@,
                    pre_gc == old(self)._ghost_commit@,
                    self._ghost_commit@ == pre_gc,
                    forall|b: BlockId| #[trigger] held_at(pre_gp, b) <= held_at(pre_gh, b),
                    forall|b: BlockId| #[trigger] held_at(pre_gh, b) >= seq_sum(lists@, f_vec_bid_refs(b)),
                    forall|b: BlockId| #[trigger] held_at(pre_gp, b) >= seq_sum(lists@, f_vec_bid_refs(b)),
                    forall|b: BlockId| #[trigger] held_at(pre_gc, b) + seq_sum(lists@, f_vec_bid_refs(b))
                        <= held_at(pre_gh, b),
                    forall|b: BlockId| #[trigger] held_at(self._ghost_held@, b)
                        + seq_sum(lists@.subrange(0, i as int), f_vec_bid_refs(b))
                        + bid_seq_count(lists@[i as int]@.subrange(0, k as int), b)
                        == held_at(pre_gh, b),
                    forall|b: BlockId| #[trigger] held_at(self._ghost_priv@, b)
                        + seq_sum(lists@.subrange(0, i as int), f_vec_bid_refs(b))
                        + bid_seq_count(lists@[i as int]@.subrange(0, k as int), b)
                        == held_at(pre_gp, b),
                decreases lists@[i as int]@.len() - k,
            {
                let bid = lists[i][k];
                proof {
                    assert(lists@ =~= lists@.subrange(0, i as int) + lists@.subrange(i as int, lists@.len() as int));
                    lemma_seq_sum_concat(
                        lists@.subrange(0, i as int),
                        lists@.subrange(i as int, lists@.len() as int),
                        f_vec_bid_refs(bid),
                    );
                    let suf = lists@.subrange(i as int, lists@.len() as int);
                    assert(suf[0] == lists@[i as int]);
                    crate::collections::lemma_seq_sum_at(suf, 0, f_vec_bid_refs(bid));
                    let row = lists@[i as int]@;
                    assert(row =~= row.subrange(0, k as int) + row.subrange(k as int, row.len() as int));
                    lemma_seq_sum_concat(
                        row.subrange(0, k as int),
                        row.subrange(k as int, row.len() as int),
                        f_bid_count(bid),
                    );
                    lemma_bid_seq_count_suffix_step(row, k as int);
                    assert(held_at(pre_gh, bid) >= seq_sum(lists@, f_vec_bid_refs(bid)));
                    assert(held_at(pre_gp, bid) >= seq_sum(lists@, f_vec_bid_refs(bid)));
                    assert(held_at(self._ghost_held@, bid) >= 1);
                    assert(held_at(self._ghost_priv@, bid) >= 1);
                    let ghost step_gp = self._ghost_priv@;
                    self._ghost_priv = Ghost(held_dec(step_gp, bid, 1));
                    lemma_roles_ok_drop_ghost_priv(
                        self.store.cache.vals_spec(),
                        self.workload.owners.vals_spec(),
                        self.workload.groups.vals_spec(),
                        self.store.holds.vals_spec(),
                        self.workload.copies.vals_spec(),
                        self.handoffs.imported_sources.vals_spec(),
                        self._ghost_held@,
                        step_gp,
                        self._ghost_commit@,
                        bid,
                    );
                }
                self.reclaim(bid);
                proof {
                    let row = lists@[i as int]@;
                    assert(row.subrange(0, k as int).push(bid) =~= row.subrange(0, k + 1));
                    assert forall|b: BlockId| #[trigger] held_at(self._ghost_held@, b)
                        + seq_sum(lists@.subrange(0, i as int), f_vec_bid_refs(b))
                        + bid_seq_count(row.subrange(0, k + 1), b)
                        == held_at(pre_gh, b)
                    by {
                        lemma_seq_sum_push(row.subrange(0, k as int), bid, f_bid_count(b));
                    };
                    assert forall|b: BlockId| #[trigger] held_at(self._ghost_priv@, b)
                        + seq_sum(lists@.subrange(0, i as int), f_vec_bid_refs(b))
                        + bid_seq_count(row.subrange(0, k + 1), b)
                        == held_at(pre_gp, b)
                    by {
                        lemma_seq_sum_push(row.subrange(0, k as int), bid, f_bid_count(b));
                    };
                }
                k = k + 1;
            }
            proof {
                assert(lists@[i as int]@.subrange(0, lists@[i as int]@.len() as int) =~= lists@[i as int]@);
                assert(lists@.subrange(0, i as int).push(lists@[i as int]) =~= lists@.subrange(0, i + 1));
                assert forall|b: BlockId| #[trigger] held_at(self._ghost_held@, b)
                    + seq_sum(lists@.subrange(0, i + 1), f_vec_bid_refs(b))
                    == held_at(pre_gh, b)
                by {
                    lemma_seq_sum_push(lists@.subrange(0, i as int), lists@[i as int], f_vec_bid_refs(b));
                };
                assert forall|b: BlockId| #[trigger] held_at(self._ghost_priv@, b)
                    + seq_sum(lists@.subrange(0, i + 1), f_vec_bid_refs(b))
                    == held_at(pre_gp, b)
                by {
                    lemma_seq_sum_push(lists@.subrange(0, i as int), lists@[i as int], f_vec_bid_refs(b));
                };
            }
            i = i + 1;
        }
        proof {
            assert(lists@.subrange(0, lists@.len() as int) =~= lists@);
        }
    }

    /// The places of the pages of a block of context class `class` of session `client`, one
    /// after another in the one place `places` names (a host copy holds a block's pages in their
    /// order): `None` unless `places` is one place that holds them all.
    pub(crate) fn split_place(&self, places: &Vec<Page>, client: ClientId, class: u8) -> Option<Vec<Page>>
        requires
            self.inv(),
    {
        if places.len() != 1 {
            return None;
        }
        let whole = places[0];
        let found = match self.topology.class(client, class) {
            Ok(c) => c,
            Err(_) => return None,
        };
        let mut out: Vec<Page> = Vec::with_capacity(found.pages.len());
        let mut used: u64 = 0;
        let mut i: usize = 0;
        while i < found.pages.len()
            invariant
                0 <= i <= found.pages@.len(),
                used <= whole.bytes,
            decreases found.pages@.len() - i,
        {
            let bytes = found.pages[i].0;
            if bytes > whole.bytes - used || whole.offset > u64::MAX - used {
                return None;
            }
            out.push(Page { arena: whole.arena, offset: whole.offset + used, bytes });
            used = used + bytes;
            i = i + 1;
        }
        Some(out)
    }

    /// Whether block `block` is live in `blocks` and its pages are page set `set`.
    pub(crate) open spec fn block_has_set(
        blocks: Seq<Option<super::Block>>,
        block: BlockId,
        set: BlockId,
    ) -> bool {
        (block as int) < blocks.len()
            && match blocks[block as int] {
                Some(read) => match read.paged {
                    Some(paged) => paged.set == set,
                    None => false,
                },
                None => false,
            }
    }

    /// Whether any block in `list` has page set `set`.
    pub(crate) open spec fn block_list_has_set(
        blocks: Seq<Option<super::Block>>,
        list: Seq<BlockId>,
        set: BlockId,
    ) -> bool {
        exists|r: int| 0 <= r < list.len() && Self::block_has_set(blocks, #[trigger] list[r], set)
    }

    /// Whether any copy of one task (`copies`) reads a block with page set `set`.
    pub(crate) open spec fn task_copies_read_set(
        blocks: Seq<Option<super::Block>>,
        copies: Seq<super::types::Copy>,
        set: BlockId,
    ) -> bool {
        exists|c: int|
            0 <= c < copies.len()
                && Self::block_list_has_set(blocks, (#[trigger] copies[c]).reads@, set)
    }

    /// Whether any live copy of the pool reads a block whose pages are page set `set`.
    #[verifier::opaque]
    pub(crate) open spec fn spec_copies_read_set(&self, set: BlockId) -> bool {
        exists|t: int|
            0 <= t < self.workload.copies.keys_spec().len()
                && Self::task_copies_read_set(
                    self.store.blocks@,
                    (#[trigger] self.workload.copies.vals_spec()[t])@,
                    set,
                )
    }

    /// Whether any standing cross-host borrow (active or awaiting revocation) holds a block whose
    /// pages are page set `set`.
    #[verifier::opaque]
    pub(crate) open spec fn spec_borrows_read_set(&self, set: BlockId) -> bool {
        exists|b: int|
            0 <= b < self.handoffs.borrows.keys_spec().len()
                && Self::block_list_has_set(
                    self.store.blocks@,
                    (#[trigger] self.handoffs.borrows.vals_spec()[b])@,
                    set,
                )
    }

    /// Whether any live copy or cross-host borrow of the pool reads a block whose pages are page
    /// set `set`.
    #[verifier::opaque]
    pub(crate) open spec fn spec_reads_set(&self, set: BlockId) -> bool {
        self.spec_copies_read_set(set) || self.spec_borrows_read_set(set)
    }

    /// Whether a live copy or cross-host borrow of the pool reads the block of the in-flight move
    /// numbered `id` in `ledger`.
    pub(crate) open spec fn spec_reads_moving(&self, ledger: LedgerId, id: u64) -> bool {
        self.paging.ledgers.dom_spec().contains(ledger)
            && match self.paging.ledgers.map_view()[ledger].spec_flight_set(id) {
                Some(set) => self.spec_reads_set(set),
                None => false,
            }
    }

    /// Whether `answer` is the successful end of a move whose block a live copy or cross-host
    /// borrow of `self` reads.
    pub open(in crate::buffer_pool::pages) spec fn spec_holds_move_end(
        &self,
        answer: Reply,
    ) -> bool {
        match answer.input {
            arena::Input::Finished(end) => {
                end.spec_ok() && self.spec_reads_moving(answer.ledger, end.spec_id())
            }
            _ => false,
        }
    }

    /// Whether `pre` and `post` have identical arena ledgers and block tables.
    pub open(in crate::buffer_pool::pages) spec fn spec_ledgers_and_blocks_unchanged(
        pre: BufferPool,
        post: BufferPool,
    ) -> bool {
        post.paging.ledgers == pre.paging.ledgers && post.store.blocks@ == pre.store.blocks@
    }

    /// The end of an allocator's question or of a move, made by consuming its token: given to
    /// the ledger of the queue pair whose allocator was asked.
    ///
    /// The end of a move its workers carried out while a copy or cross-host borrow of the pool
    /// reads the moved block is held instead ([`HeldEnd`]): the reader reads the block's old place,
    /// which the end would retire, so the move stays in flight and the old place the block's page
    /// until no copy or borrow reads the block ([`Self::answer_held_ends`]).
    pub(crate) fn answered(&mut self, answer: Reply)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            super::keeps_held(*old(self), *final(self)),
            keeps_outputs(*old(self), *final(self)),
            final(self).now_spec() == old(self).now_spec(),
            final(self).num_regions_spec() == old(self).num_regions_spec(),
            old(self).spec_holds_move_end(answer)
                ==> BufferPool::spec_ledgers_and_blocks_unchanged(*old(self), *final(self)),
    {
        let held_set = match &answer.input {
            arena::Input::Finished(end) if end.ok() => {
                self.reads_moving_set(answer.ledger, end.id())
            }
            _ => None,
        };
        if let Some(set) = held_set {
            if let arena::Input::Finished(end) = answer.input {
                let id = end.id();
                let ghost pre_self = *self;
                let ghost pre_ends = self.paging.held_ends@;
                let ghost pre_sets = self.read_sets.held_end_sets;
                proof {
                    reveal(super::read_sets_inv_fields);
                    reveal(super::held_ends_sound);
                }
                self.paging.held_ends.push(HeldEnd {
                    ledger: answer.ledger,
                    owner: answer.owner,
                    id,
                    after: end.into_after(),
                });
                let _ = self.read_sets.held_end_sets.insert(set, ());
                proof {
                    reveal(super::read_sets_inv_fields);
                    reveal(super::held_ends_sound);
                    reveal(BufferPool::spec_reads_set);
                    super::lemma_copies_read_set_sum_iff(pre_self, set);
                    super::lemma_borrows_read_set_sum_iff(pre_self, set);
                    assert(pre_self.spec_reads_set(set));
                    assert(seq_sum(self.workload.copies.vals_spec(), super::f_copy_list_read_set_count(self.store.blocks@, set)) > 0
                        || seq_sum(self.handoffs.borrows.vals_spec(), super::f_bid_list_set_count(self.store.blocks@, set)) > 0);
                    if !self.read_sets.held_ends_recheck {
                        assert forall|i: int| 0 <= i < self.paging.held_ends@.len() implies {
                            let e = #[trigger] self.paging.held_ends@[i];
                            &&& self.paging.ledgers.dom_spec().contains(e.ledger)
                            &&& match self.paging.ledgers.map_view()[e.ledger].spec_flight_set(e.id) {
                                Some(s) => {
                                    &&& self.read_sets.held_end_sets.dom_spec().contains(s)
                                    &&& (seq_sum(self.workload.copies.vals_spec(), super::f_copy_list_read_set_count(self.store.blocks@, s)) > 0
                                        || seq_sum(self.handoffs.borrows.vals_spec(), super::f_bid_list_set_count(self.store.blocks@, s)) > 0)
                                }
                                None => false,
                            }
                        } by {
                            if i < pre_ends.len() {
                                let e = pre_ends[i];
                                assert(self.paging.held_ends@[i] == e);
                                assert(self.paging.ledgers.dom_spec().contains(e.ledger));
                                if let Some(s) = self.paging.ledgers.map_view()[e.ledger].spec_flight_set(e.id) {
                                    assert(pre_sets.dom_spec().contains(s));
                                    assert(self.read_sets.held_end_sets.dom_spec().contains(s));
                                }
                            } else {
                                assert(i == pre_ends.len());
                                let e = self.paging.held_ends@[i];
                                assert(e.ledger == answer.ledger && e.id == id);
                                assert(self.paging.ledgers.dom_spec().contains(answer.ledger));
                                assert(self.paging.ledgers.map_view()[answer.ledger].spec_flight_set(id) == Some(set));
                                assert(self.read_sets.held_end_sets.dom_spec().contains(set));
                            }
                        };
                    }
                }
            }
            return;
        }

        let effects = self.ledger_take(answer.ledger, answer.input);
        self.apply(effects);
        if answer.vacated.len() > 0 {
            if self.topology.undone_supported(answer.owner.0) {
                self.complete(
                    answer.owner,
                    RequestId(0),
                    Completion::Undone { pages: answer.vacated },
                );
            } else {
                let mut freed: Vec<Output> = Vec::new();
                freed.push(Output::Freed { queue: answer.owner, pages: answer.vacated });
                self.ask(freed);
            }
        }
        self.settle();
    }

    /// Gives each held end of a move whose block no copy or cross-host borrow of the pool reads any
    /// more to its ledger, in the order the ends came, as the ledger would have taken it when the
    /// move's workers ended it ([`Self::answered`]); an end whose block a copy or borrow still
    /// reads stays held. Called by [`Self::return_due`] once an input may have ended copies or
    /// borrows.
    pub(crate) fn answer_held_ends(&mut self)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            held_eq(final(self)._ghost_held@, old(self)._ghost_held@),
            held_eq(final(self)._ghost_priv@, old(self)._ghost_priv@),
            final(self)._ghost_commit@ == old(self)._ghost_commit@,
            keeps_outputs(*old(self), *final(self)),
            final(self).workload.now == old(self).workload.now,
            final(self).topology.regions@.len() == old(self).topology.regions@.len(),
            final(self).topology.sessions == old(self).topology.sessions,
            super::regions_units_le(old(self).topology.regions@, final(self).topology.regions@),
            super::reclaim_frame(*old(self), *final(self)),
            final(self).workload.owners.dom_spec() =~= old(self).workload.owners.dom_spec(),
    {
        if self.paging.held_ends.len() == 0 || !self.read_sets.held_ends_recheck {
            return;
        }
        let mut held: Vec<HeldEnd> = Vec::new();
        core::mem::swap(&mut held, &mut self.paging.held_ends);
        self.read_sets.held_end_sets = DenseMap::new();
        self.read_sets.held_ends_recheck = true;
        proof {
            reveal(super::read_sets_inv_fields);
            reveal(super::held_ends_sound);
        }
        // Reverse once and pop from the back so held ends are processed in FIFO arrival order in
        // O(n) total work rather than shifting the vector on each step.
        super::util::vec_reverse(&mut held);
        let mut took_any: bool = false;
        while held.len() > 0
            invariant
                self.inv(),
                self.read_sets.held_ends_recheck,
                !took_any ==> (
                    self.paging.ledgers == old(self).paging.ledgers
                    && self.store.blocks@ == old(self).store.blocks@
                    && self.workload.copies == old(self).workload.copies
                    && self.handoffs.borrows == old(self).handoffs.borrows
                    && super::held_ends_sound(
                        self.paging.held_ends@,
                        self.read_sets.held_end_sets,
                        false,
                        self.paging.ledgers.map_view(),
                        self.store.blocks@,
                        self.workload.copies.vals_spec(),
                        self.handoffs.borrows.vals_spec(),
                    )
                ),
                held_eq(self._ghost_held@, old(self)._ghost_held@),
                held_eq(self._ghost_priv@, old(self)._ghost_priv@),
                self._ghost_commit@ == old(self)._ghost_commit@,
                keeps_outputs(*old(self), *self),
                self.workload.now == old(self).workload.now,
                self.topology.regions@.len() == old(self).topology.regions@.len(),
                self.topology.sessions == old(self).topology.sessions,
                super::regions_units_le(old(self).topology.regions@, self.topology.regions@),
                super::reclaim_frame(*old(self), *self),
                self.workload.owners.dom_spec() =~= old(self).workload.owners.dom_spec(),
            decreases held@.len(),
        {
            let Some(end) = held.pop() else {
                break;
            };
            // A ledger that closed, or ended the move unfinished as its lessee's session closed,
            // keeps no flight of that number: the move's end was stated already.
            let flying = match self.paging.ledgers.get(&end.ledger) {
                Some(arenas) => arenas.flight_set(end.id).is_some(),
                None => false,
            };
            if flying {
                if let Some(set) = self.reads_moving_set(end.ledger, end.id) {
                    let ghost pre_self = *self;
                    let ghost pre_ends = self.paging.held_ends@;
                    let ghost pre_sets = self.read_sets.held_end_sets;
                    proof {
                        reveal(super::read_sets_inv_fields);
                        reveal(super::held_ends_sound);
                    }
                    self.paging.held_ends.push(end);
                    let _ = self.read_sets.held_end_sets.insert(set, ());
                    proof {
                        reveal(super::read_sets_inv_fields);
                        reveal(super::held_ends_sound);
                        if !took_any {
                            reveal(BufferPool::spec_reads_set);
                            super::lemma_copies_read_set_sum_iff(pre_self, set);
                            super::lemma_borrows_read_set_sum_iff(pre_self, set);
                            assert(pre_self.spec_reads_set(set));
                            assert(seq_sum(self.workload.copies.vals_spec(), super::f_copy_list_read_set_count(self.store.blocks@, set)) > 0
                                || seq_sum(self.handoffs.borrows.vals_spec(), super::f_bid_list_set_count(self.store.blocks@, set)) > 0);
                            assert forall|i: int| 0 <= i < self.paging.held_ends@.len() implies {
                                let e = #[trigger] self.paging.held_ends@[i];
                                &&& self.paging.ledgers.dom_spec().contains(e.ledger)
                                &&& match self.paging.ledgers.map_view()[e.ledger].spec_flight_set(e.id) {
                                    Some(s) => {
                                        &&& self.read_sets.held_end_sets.dom_spec().contains(s)
                                        &&& (seq_sum(self.workload.copies.vals_spec(), super::f_copy_list_read_set_count(self.store.blocks@, s)) > 0
                                            || seq_sum(self.handoffs.borrows.vals_spec(), super::f_bid_list_set_count(self.store.blocks@, s)) > 0)
                                    }
                                    None => false,
                                }
                            } by {
                                if i < pre_ends.len() {
                                    let e = pre_ends[i];
                                    assert(self.paging.held_ends@[i] == e);
                                    assert(self.paging.ledgers.dom_spec().contains(e.ledger));
                                    if let Some(s) = self.paging.ledgers.map_view()[e.ledger].spec_flight_set(e.id) {
                                        assert(pre_sets.dom_spec().contains(s));
                                        assert(self.read_sets.held_end_sets.dom_spec().contains(s));
                                    }
                                } else {
                                    assert(i == pre_ends.len());
                                    let e = self.paging.held_ends@[i];
                                    assert(e == end);
                                    assert(self.paging.ledgers.dom_spec().contains(end.ledger));
                                    assert(self.paging.ledgers.map_view()[end.ledger].spec_flight_set(end.id) == Some(set));
                                    assert(self.read_sets.held_end_sets.dom_spec().contains(set));
                                }
                            };
                        }
                    }
                } else {
                    took_any = true;
                    let ghost mid = *self;
                    let effects = self.ledger_take(
                        end.ledger,
                        arena::Input::Finished(arena::Finished::carried(end.id, end.after)),
                    );
                    self.apply(effects);
                    self.read_sets.held_ends_recheck = true;
                    proof {
                        reveal(super::read_sets_inv_fields);
                        reveal(super::held_ends_sound);
                        super::invariants::lemma_keeps_outputs_trans(*old(self), mid, *self);
                    }
                }
            }
        }
        if !took_any || self.paging.held_ends.len() == 0 {
            self.read_sets.held_ends_recheck = false;
            proof {
                reveal(super::read_sets_inv_fields);
                reveal(super::held_ends_sound);
            }
        }
    }

    /// Returns `Some(set)` when move `id` is in flight in `ledger` for page set `set` AND a live
    /// copy or cross-host borrow reads `set`; otherwise `None`.
    fn reads_moving_set(&self, ledger: LedgerId, id: u64) -> (res: Option<BlockId>)
        requires
            self.inv(),
        ensures
            res.is_some() == self.spec_reads_moving(ledger, id),
            match res {
                Some(set) => {
                    &&& self.paging.ledgers.dom_spec().contains(ledger)
                    &&& self.paging.ledgers.map_view()[ledger].spec_flight_set(id) == Some(set)
                    &&& self.spec_reads_set(set)
                }
                None => true,
            },
    {
        let set = match self.paging.ledgers.get(&ledger) {
            Some(arenas) => match arenas.flight_set(id) {
                Some(set) => set,
                None => return None,
            },
            None => return None,
        };
        if self.reads_set(set) {
            Some(set)
        } else {
            None
        }
    }

    /// Whether a copy or cross-host borrow of the pool reads a block whose pages are page set
    /// `set`: local copies and remote borrowers read the pages their blocks stated when planned or
    /// borrowed. Uses the verified O(1) incremental refcount indices unless a count overflowed
    /// `u64::MAX`, in which case it falls back to scanning the table.
    #[verifier::spinoff_prover]
    fn reads_set(&self, set: BlockId) -> (yes: bool)
        requires
            self.inv(),
        ensures
            yes == self.spec_reads_set(set),
    {
        let copy_reads = if !self.read_sets.copy_overflowed {
            proof {
                reveal(super::read_sets_inv_fields);
                reveal(super::read_sets_sound);
            }
            let hit = self.read_sets.copy_counts.contains_key(&set);
            proof {
                reveal(super::read_sets_inv_fields);
                reveal(super::read_sets_sound);
                reveal(super::read_set_map_pos);
                super::lemma_copies_read_set_sum_iff(*self, set);
                assert(super::read_set_map_count(self.read_sets.copy_counts, set)
                    == seq_sum(
                        self.workload.copies.vals_spec(),
                        super::f_copy_list_read_set_count(self.store.blocks@, set),
                    ));
            }
            hit
        } else {
            self.reads_set_scan_copies(set)
        };
        if copy_reads {
            proof {
                reveal(BufferPool::spec_reads_set);
            }
            return true;
        }
        let borrow_reads = if !self.read_sets.borrow_overflowed {
            proof {
                reveal(super::read_sets_inv_fields);
                reveal(super::read_sets_sound);
            }
            let hit = self.read_sets.borrow_counts.contains_key(&set);
            proof {
                reveal(super::read_sets_inv_fields);
                reveal(super::read_sets_sound);
                reveal(super::read_set_map_pos);
                super::lemma_borrows_read_set_sum_iff(*self, set);
                assert(super::read_set_map_count(self.read_sets.borrow_counts, set)
                    == seq_sum(
                        self.handoffs.borrows.vals_spec(),
                        super::f_bid_list_set_count(self.store.blocks@, set),
                    ));
            }
            hit
        } else {
            self.reads_set_scan_borrows(set)
        };
        proof {
            reveal(BufferPool::spec_reads_set);
        }
        borrow_reads
    }

    /// Overflow fallback scan of `self.workload.copies` for [`Self::reads_set`].
    #[verifier::spinoff_prover]
    fn reads_set_scan_copies(&self, set: BlockId) -> (yes: bool)
        requires
            self.inv(),
        ensures
            yes == self.spec_copies_read_set(set),
    {
        proof {
            reveal(BufferPool::spec_copies_read_set);
            self.workload.copies.lemma_wf_lens();
        }
        let mut t: usize = 0;
        while t < self.workload.copies.len()
            invariant
                self.inv(),
                self.workload.copies.vals_spec().len() == self.workload.copies.keys_spec().len(),
                0 <= t <= self.workload.copies.keys_spec().len(),
                forall|k: int|
                    0 <= k < t ==> !Self::task_copies_read_set(
                        self.store.blocks@,
                        (#[trigger] self.workload.copies.vals_spec()[k])@,
                        set,
                    ),
            decreases self.workload.copies.keys_spec().len() - t,
        {
            let copies = self.workload.copies.val_at(t);
            let mut c: usize = 0;
            while c < copies.len()
                invariant
                    self.inv(),
                    self.workload.copies.vals_spec().len() == self.workload.copies.keys_spec().len(),
                    0 <= t < self.workload.copies.keys_spec().len(),
                    *copies == self.workload.copies.vals_spec()[t as int],
                    0 <= c <= copies@.len(),
                    forall|k: int|
                        0 <= k < c ==> !Self::block_list_has_set(
                            self.store.blocks@,
                            (#[trigger] copies@[k]).reads@,
                            set,
                        ),
                decreases copies@.len() - c,
            {
                let reads = &copies[c].reads;
                let mut r: usize = 0;
                while r < reads.len()
                    invariant
                        self.inv(),
                        self.workload.copies.vals_spec().len()
                            == self.workload.copies.keys_spec().len(),
                        0 <= t < self.workload.copies.keys_spec().len(),
                        *copies == self.workload.copies.vals_spec()[t as int],
                        0 <= c < copies@.len(),
                        *reads == copies@[c as int].reads,
                        0 <= r <= reads@.len(),
                        forall|k: int|
                            0 <= k < r ==> !Self::block_has_set(
                                self.store.blocks@,
                                #[trigger] reads@[k],
                                set,
                            ),
                    decreases reads@.len() - r,
                {
                    let block = reads[r];
                    if block < self.store.blocks.len() {
                        if let Some(read) = &self.store.blocks[block] {
                            if let Some(paged) = &read.paged {
                                if paged.set == set {
                                    proof {
                                        reveal(BufferPool::spec_copies_read_set);
                                        assert(Self::block_has_set(
                                            self.store.blocks@,
                                            reads@[r as int],
                                            set,
                                        ));
                                        assert(Self::block_list_has_set(
                                            self.store.blocks@,
                                            copies@[c as int].reads@,
                                            set,
                                        ));
                                        assert(Self::task_copies_read_set(
                                            self.store.blocks@,
                                            self.workload.copies.vals_spec()[t as int]@,
                                            set,
                                        ));
                                        assert(self.spec_copies_read_set(set));
                                    }
                                    return true;
                                }
                            }
                        }
                    }
                    r = r + 1;
                }
                c = c + 1;
            }
            t = t + 1;
        }
        false
    }

    /// Overflow fallback scan of `self.handoffs.borrows` for [`Self::reads_set`].
    #[verifier::spinoff_prover]
    fn reads_set_scan_borrows(&self, set: BlockId) -> (yes: bool)
        requires
            self.inv(),
        ensures
            yes == self.spec_borrows_read_set(set),
    {
        proof {
            reveal(BufferPool::spec_borrows_read_set);
            self.handoffs.borrows.lemma_wf_lens();
        }
        let mut b: usize = 0;
        while b < self.handoffs.borrows.len()
            invariant
                self.inv(),
                self.handoffs.borrows.vals_spec().len() == self.handoffs.borrows.keys_spec().len(),
                0 <= b <= self.handoffs.borrows.keys_spec().len(),
                forall|k: int|
                    0 <= k < b ==> !Self::block_list_has_set(
                        self.store.blocks@,
                        (#[trigger] self.handoffs.borrows.vals_spec()[k])@,
                        set,
                    ),
            decreases self.handoffs.borrows.keys_spec().len() - b,
        {
            let borrowed = self.handoffs.borrows.val_at(b);
            let mut r: usize = 0;
            while r < borrowed.len()
                invariant
                    self.inv(),
                    self.handoffs.borrows.vals_spec().len()
                        == self.handoffs.borrows.keys_spec().len(),
                    0 <= b < self.handoffs.borrows.keys_spec().len(),
                    *borrowed == self.handoffs.borrows.vals_spec()[b as int],
                    0 <= r <= borrowed@.len(),
                    forall|k: int|
                        0 <= k < r ==> !Self::block_has_set(
                            self.store.blocks@,
                            #[trigger] borrowed@[k],
                            set,
                        ),
                decreases borrowed@.len() - r,
            {
                let block = borrowed[r];
                if block < self.store.blocks.len() {
                    if let Some(read) = &self.store.blocks[block] {
                        if let Some(paged) = &read.paged {
                            if paged.set == set {
                                proof {
                                    reveal(BufferPool::spec_borrows_read_set);
                                    assert(Self::block_has_set(
                                        self.store.blocks@,
                                        borrowed@[r as int],
                                        set,
                                    ));
                                    assert(Self::block_list_has_set(
                                        self.store.blocks@,
                                        self.handoffs.borrows.vals_spec()[b as int]@,
                                        set,
                                    ));
                                    assert(self.spec_borrows_read_set(set));
                                }
                                return true;
                            }
                        }
                    }
                }
                r = r + 1;
            }
            b = b + 1;
        }
        false
    }

    /// `Instance`: a new allocator instance answers the queue pair from now on, forwarded to
    /// every ledger currently leased by `queue` (both shared and epoch-private dual-mutable).
    pub(crate) fn instance(&mut self, queue: QueueId) -> (res: Taken)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            held_eq(final(self)._ghost_held@, old(self)._ghost_held@),
            held_eq(final(self)._ghost_priv@, old(self)._ghost_priv@),
            final(self)._ghost_commit@ == old(self)._ghost_commit@,
            keeps_outputs(*old(self), *final(self)),
            final(self).workload.now == old(self).workload.now,
            final(self).topology.regions@.len() == old(self).topology.regions@.len(),
    {
        let mut leased: Vec<LedgerId> = Vec::new();
        let mut i: usize = 0;
        while i < self.paging.ledgers.len()
            invariant
                self.inv(),
                0 <= i,
            decreases self.paging.ledgers.keys_spec().len() - i,
        {
            let lessee = self.paging.ledgers.val_at(i).lessee();
            if lessee.0 == queue.0 && lessee.1 == queue.1 {
                leased.push(*self.paging.ledgers.key_at(i));
            }
            i = i + 1;
        }
        if leased.len() == 0 {
            return Err(Cause::Group);
        }
        let mut k: usize = 0;
        while k < leased.len()
            invariant
                self.inv(),
                held_eq(self._ghost_held@, old(self)._ghost_held@),
                held_eq(self._ghost_priv@, old(self)._ghost_priv@),
                self._ghost_commit@ == old(self)._ghost_commit@,
                keeps_outputs(*old(self), *self),
                self.workload.now == old(self).workload.now,
                self.topology.regions@.len() == old(self).topology.regions@.len(),
                0 <= k <= leased@.len(),
            decreases leased@.len() - k,
        {
            let effects = self.ledger_take(leased[k], arena::Input::Instance);
            self.apply(effects);
            k = k + 1;
        }
        Ok(Some(Completion::Done))
    }

    /// Gives up the pages of paged block `block` to their owning ledgers: its last reference is
    /// gone, and every step that may read it ended (the pool waited for their stamps), so its
    /// bytes are due at once; the input that gave them up returns them ([`Self::return_due`]).
    ///
    /// For a page in an epoch-private mutable ledger (`kv_rw`) whose cross-ledger publish into
    /// `kv_ro` is already in flight, releasing marks the flight in `L_ro` and defers releasing
    /// `kv_rw` until `ExternalEnded` so the copy cannot read freed bytes; otherwise any unstarted
    /// publish demand for that page in `L_ro` is cancelled and `kv_rw` releases immediately.
    pub(crate) fn release_pages(&mut self, paged: Option<PageTable>)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self)._ghost_held@ == old(self)._ghost_held@,
            final(self)._ghost_priv@ == old(self)._ghost_priv@,
            final(self)._ghost_commit@ == old(self)._ghost_commit@,
            keeps_outputs(*old(self), *final(self)),
            final(self).workload.now == old(self).workload.now,
            final(self).topology.regions@ == old(self).topology.regions@,
            final(self).workload.groups == old(self).workload.groups,
            final(self).workload.copies == old(self).workload.copies,
            final(self).topology.sessions == old(self).topology.sessions,
            final(self).handoffs.imports == old(self).handoffs.imports,
            final(self).handoffs.imported_sources == old(self).handoffs.imported_sources,
            final(self).workload.owners == old(self).workload.owners,
            final(self).store.cache == old(self).store.cache,
            final(self).handoffs.borrows == old(self).handoffs.borrows,
            final(self).handoffs.lends == old(self).handoffs.lends,
            final(self).paging.placing == old(self).paging.placing,
            final(self).store.blocks@ == old(self).store.blocks@,
    {
        if let Some(paged) = paged {
            let fallback: LedgerId = (paged.ledger, paged.tag);
            let set = paged.set;
            let mut i: usize = 0;
            while i < paged.pages.len()
                invariant
                    self.inv(),
                    self._ghost_held@ == old(self)._ghost_held@,
                    self._ghost_priv@ == old(self)._ghost_priv@,
                    self._ghost_commit@ == old(self)._ghost_commit@,
                    keeps_outputs(*old(self), *self),
                    self.workload.now == old(self).workload.now,
                    self.topology.regions@ == old(self).topology.regions@,
                    self.workload.groups == old(self).workload.groups,
                    self.workload.copies == old(self).workload.copies,
                    self.topology.sessions == old(self).topology.sessions,
                    self.handoffs.imports == old(self).handoffs.imports,
                    self.workload.owners == old(self).workload.owners,
                    self.store.cache == old(self).store.cache,
                    self.handoffs.imported_sources == old(self).handoffs.imported_sources,
                    self.handoffs.borrows == old(self).handoffs.borrows,
                    self.handoffs.lends == old(self).handoffs.lends,
                    self.paging.placing == old(self).paging.placing,
                    self.store.blocks@ == old(self).store.blocks@,
                    0 <= i <= paged.pages@.len(),
                decreases paged.pages@.len() - i,
            {
                if let Location::Page(p) = paged.pages[i] {
                    self.clear_place_unheld(p.arena, p.offset);
                    let ghost pre_places = self.paging.places.map_view();
                    let _ = self.paging.places.remove(&(p.arena, p.offset));
                    proof {
                        reveal(super::extents_unheld_sound);
                        assert forall|q: LedgerId, idx: u32, h: arena::Held|
                            self.paging.ledgers.dom_spec().contains(q)
                                && (#[trigger] self.paging.ledgers.map_view()[q].unheld_contains_spec(idx, h))
                        implies {
                            &&& arena::extents::is_live(h.hold)
                            &&& idx <= 255
                            &&& self.paging.places.dom_spec().contains((idx, h.offset))
                            &&& {
                                let b2 = self.paging.places.map_view()[(idx, h.offset)] as BlockId;
                                &&& super::block_unheld_cached_fields(self.store.blocks@, self.store.cache.vals_spec(), self.handoffs.imported_by_block.dom_spec(), b2)
                                &&& super::block_lists_place(self.store.blocks@[b2 as int].unwrap(), idx, h.offset)
                            }
                        } by {
                            assert((idx, h.offset) != (p.arena, p.offset));
                            assert(pre_places.dom().contains((idx, h.offset)));
                            assert(self.paging.places.map_view()[(idx, h.offset)] == pre_places[(idx, h.offset)]);
                        };
                    }
                    let owner_ledger: LedgerId = if p.arena <= 255 {
                        match self.arena_ledger(p.arena as u8) {
                            Some(lidx) => *self.paging.ledgers.key_at(lidx),
                            None => fallback,
                        }
                    } else {
                        fallback
                    };
                    let ro_partner: Option<LedgerId> = if p.arena <= 255 {
                        match self.immutable_region_for(p.arena as u8) {
                            Some(ro) => match self.arena_ledger(ro) {
                                Some(ro_lidx) => {
                                    let rl = *self.paging.ledgers.key_at(ro_lidx);
                                    if rl.0.0 != owner_ledger.0.0
                                        || rl.0.1 != owner_ledger.0.1
                                        || rl.1 != owner_ledger.1
                                    {
                                        Some(rl)
                                    } else {
                                        None
                                    }
                                }
                                None => None,
                            },
                            None => None,
                        }
                    } else {
                        None
                    };
                    if let Some(ro_ledger) = ro_partner {
                        self.cancel_external_publish_in(ro_ledger, p);
                        let in_flight = match self.paging.ledger_find(ro_ledger) {
                            Some(ro_lidx) => {
                                proof {
                                    self.paging.ledgers.lemma_map_view_at(ro_lidx as int);
                                }
                                self.paging.ledgers.val_at(ro_lidx).has_flight_from(p)
                            }
                            None => false,
                        };
                        if in_flight {
                            let mut one: Vec<Page> = Vec::new();
                            one.push(p);
                            let _ = self.ledger_take(
                                ro_ledger,
                                arena::Input::Release { block: set, pages: one, after: Vec::new() },
                            );
                        } else {
                            let mut one: Vec<Page> = Vec::new();
                            one.push(p);
                            let _ = self.ledger_take(
                                owner_ledger,
                                arena::Input::Release { block: set, pages: one, after: Vec::new() },
                            );
                            self.maybe_unpin_publish(owner_ledger, ro_ledger, set, p);
                        }
                    } else {
                        let mut one: Vec<Page> = Vec::new();
                        one.push(p);
                        let _ = self.ledger_take(
                            owner_ledger,
                            arena::Input::Release { block: set, pages: one, after: Vec::new() },
                        );
                    }
                }
                i = i + 1;
            }
        }
    }

    /// Starts zero-copy page-table repoint flights (`arena::Input::Repoint`) for each page of a
    /// reclaimed duplicate paged block, pointing each source page at its corresponding already-cached
    /// destination page in `dest` while retiring the source page once `Request::Moved` lands.
    pub(crate) fn repoint_pages(&mut self, paged: Option<PageTable>, dest: Vec<Page>)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self)._ghost_held@ == old(self)._ghost_held@,
            final(self)._ghost_priv@ == old(self)._ghost_priv@,
            final(self)._ghost_commit@ == old(self)._ghost_commit@,
            keeps_outputs(*old(self), *final(self)),
            final(self).workload.now == old(self).workload.now,
            final(self).topology.regions@ == old(self).topology.regions@,
            final(self).workload.groups == old(self).workload.groups,
            final(self).workload.copies == old(self).workload.copies,
            final(self).topology.sessions == old(self).topology.sessions,
            final(self).handoffs.imports == old(self).handoffs.imports,
            final(self).handoffs.imported_sources == old(self).handoffs.imported_sources,
            final(self).workload.owners == old(self).workload.owners,
            final(self).store.cache == old(self).store.cache,
            final(self).handoffs.borrows == old(self).handoffs.borrows,
            final(self).handoffs.lends == old(self).handoffs.lends,
            final(self).paging.placing == old(self).paging.placing,
            final(self).store.blocks@ == old(self).store.blocks@,
    {
        if let Some(paged) = paged {
            let fallback: LedgerId = (paged.ledger, paged.tag);
            let set = paged.set;
            let mut i: usize = 0;
            while i < paged.pages.len()
                invariant
                    self.inv(),
                    self._ghost_held@ == old(self)._ghost_held@,
                    self._ghost_priv@ == old(self)._ghost_priv@,
                    self._ghost_commit@ == old(self)._ghost_commit@,
                    keeps_outputs(*old(self), *self),
                    self.workload.now == old(self).workload.now,
                    self.topology.regions@ == old(self).topology.regions@,
                    self.workload.groups == old(self).workload.groups,
                    self.workload.copies == old(self).workload.copies,
                    self.topology.sessions == old(self).topology.sessions,
                    self.handoffs.imports == old(self).handoffs.imports,
                    self.workload.owners == old(self).workload.owners,
                    self.store.cache == old(self).store.cache,
                    self.handoffs.imported_sources == old(self).handoffs.imported_sources,
                    self.handoffs.borrows == old(self).handoffs.borrows,
                    self.handoffs.lends == old(self).handoffs.lends,
                    self.paging.placing == old(self).paging.placing,
                    self.store.blocks@ == old(self).store.blocks@,
                    0 <= i <= paged.pages@.len(),
                decreases paged.pages@.len() - i,
            {
                if let Location::Page(p) = paged.pages[i] {
                    self.clear_place_unheld(p.arena, p.offset);
                    let ghost pre_places = self.paging.places.map_view();
                    let _ = self.paging.places.remove(&(p.arena, p.offset));
                    proof {
                        reveal(super::extents_unheld_sound);
                        assert forall|q: LedgerId, idx: u32, h: arena::Held|
                            self.paging.ledgers.dom_spec().contains(q)
                                && (#[trigger] self.paging.ledgers.map_view()[q].unheld_contains_spec(idx, h))
                        implies {
                            &&& arena::extents::is_live(h.hold)
                            &&& idx <= 255
                            &&& self.paging.places.dom_spec().contains((idx, h.offset))
                            &&& {
                                let b2 = self.paging.places.map_view()[(idx, h.offset)] as BlockId;
                                &&& super::block_unheld_cached_fields(self.store.blocks@, self.store.cache.vals_spec(), self.handoffs.imported_by_block.dom_spec(), b2)
                                &&& super::block_lists_place(self.store.blocks@[b2 as int].unwrap(), idx, h.offset)
                            }
                        } by {
                            assert((idx, h.offset) != (p.arena, p.offset));
                            assert(pre_places.dom().contains((idx, h.offset)));
                            assert(self.paging.places.map_view()[(idx, h.offset)] == pre_places[(idx, h.offset)]);
                        };
                    }
                    let owner_ledger: LedgerId = if p.arena <= 255 {
                        match self.arena_ledger(p.arena as u8) {
                            Some(lidx) => *self.paging.ledgers.key_at(lidx),
                            None => fallback,
                        }
                    } else {
                        fallback
                    };
                    if i < dest.len() {
                        let mut one: Vec<(Page, Page)> = Vec::new();
                        one.push((p, dest[i]));
                        let _ = self.ledger_take(
                            owner_ledger,
                            arena::Input::Repoint { block: set, pages: one },
                        );
                    } else {
                        let mut one: Vec<Page> = Vec::new();
                        one.push(p);
                        let _ = self.ledger_take(
                            owner_ledger,
                            arena::Input::Release { block: set, pages: one, after: Vec::new() },
                        );
                    }
                }
                i = i + 1;
            }
        }
    }

    /// Gives every ledger the `completed` word of group `(client, group)`: retired bytes whose
    /// readers it reaches return, a shortage episode waiting for them asks again, and a ledger
    /// with no question open asks for the moves its allocator wants on its own.
    pub(crate) fn advance_ledgers(&mut self, client: ClientId, group: GroupId, completed: u64)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            held_eq(final(self)._ghost_held@, old(self)._ghost_held@),
            held_eq(final(self)._ghost_priv@, old(self)._ghost_priv@),
            final(self)._ghost_commit@ == old(self)._ghost_commit@,
            keeps_outputs(*old(self), *final(self)),
            final(self).workload.now == old(self).workload.now,
            final(self).topology.regions@.len() == old(self).topology.regions@.len(),
            super::regions_units_le(old(self).topology.regions@, final(self).topology.regions@),
            final(self).workload.groups == old(self).workload.groups,
            final(self).topology.sessions == old(self).topology.sessions,
            super::reclaim_frame(*old(self), *final(self)),
            final(self).workload.owners.dom_spec() =~= old(self).workload.owners.dom_spec(),
            forall|t: (QueueId, RequestId)| #[trigger] final(self).workload.copies.dom_spec().contains(t) ==> (
                old(self).workload.copies.dom_spec().contains(t)
                && final(self).workload.copies.map_view()[t] == old(self).workload.copies.map_view()[t]
            ),
    {
        let mut queues: Vec<LedgerId> = Vec::new();
        let mut i: usize = 0;
        while i < self.paging.ledgers.len()
            invariant
                self.inv(),
                self._ghost_held@ == old(self)._ghost_held@,
                self._ghost_priv@ == old(self)._ghost_priv@,
                self._ghost_commit@ == old(self)._ghost_commit@,
                0 <= i,
            decreases self.paging.ledgers.keys_spec().len() - i,
        {
            queues.push(*self.paging.ledgers.key_at(i));
            i = i + 1;
        }
        let mut k: usize = 0;
        while k < queues.len()
            invariant
                self.inv(),
                held_eq(self._ghost_held@, old(self)._ghost_held@),
                held_eq(self._ghost_priv@, old(self)._ghost_priv@),
                self._ghost_commit@ == old(self)._ghost_commit@,
                keeps_outputs(*old(self), *self),
                self.workload.now == old(self).workload.now,
                self.topology.regions@.len() == old(self).topology.regions@.len(),
                super::regions_units_le(old(self).topology.regions@, self.topology.regions@),
                self.workload.groups == old(self).workload.groups,
                self.topology.sessions == old(self).topology.sessions,
                super::reclaim_frame(*old(self), *self),
                self.workload.owners.dom_spec() =~= old(self).workload.owners.dom_spec(),
                forall|t: (QueueId, RequestId)| #[trigger] self.workload.copies.dom_spec().contains(t) ==> (
                    old(self).workload.copies.dom_spec().contains(t)
                    && self.workload.copies.map_view()[t] == old(self).workload.copies.map_view()[t]
                ),
                0 <= k <= queues@.len(),
            decreases queues@.len() - k,
        {
            let ghost before_step = *self;
            let effects = self.ledger_take(queues[k], arena::Input::Advance { client, group, completed });
            self.apply(effects);
            proof {
                assert(super::reclaim_frame(*old(self), *self));
                let _ = before_step;
            }
            k = k + 1;
        }
        self.retire_ledgers(None);
    }

    /// Flushes all dirty ledgers (`ledger_flush_retired` + `apply`) without invoking target
    /// convergence. When `retire_empty` is `true`, immediately retires flushed closed ledgers
    /// that hold nothing and are unmapped by open sessions; otherwise returns the drained ledger
    /// list so [`Self::return_due`] can converge pending declarative shrink targets before
    /// retiring empty closed ledgers.
    pub(crate) fn flush_dirty_ledgers(&mut self, retire_empty: bool) -> (flushed: Vec<LedgerId>)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            held_eq(final(self)._ghost_held@, old(self)._ghost_held@),
            held_eq(final(self)._ghost_priv@, old(self)._ghost_priv@),
            final(self)._ghost_commit@ == old(self)._ghost_commit@,
            keeps_outputs(*old(self), *final(self)),
            final(self).workload.now == old(self).workload.now,
            final(self).topology.regions@.len() == old(self).topology.regions@.len(),
            final(self).topology.sessions == old(self).topology.sessions,
            super::regions_units_le(old(self).topology.regions@, final(self).topology.regions@),
            super::reclaim_frame(*old(self), *final(self)),
            final(self).workload.owners.dom_spec() =~= old(self).workload.owners.dom_spec(),
    {
        proof {
            reveal(super::dirty_ledgers_wf);
        }
        if self.paging.dirty_ledgers.len() == 0 {
            return Vec::new();
        }
        let mut dirty: Vec<LedgerId> = Vec::with_capacity(self.paging.dirty_ledgers.len());
        let mut i: usize = 0;
        while i < self.paging.dirty_ledgers.len()
            invariant
                self.inv(),
                self.paging.dirty_ledgers.wf(),
                0 <= i <= self.paging.dirty_ledgers.keys_spec().len(),
            decreases self.paging.dirty_ledgers.keys_spec().len() - i,
        {
            dirty.push(*self.paging.dirty_ledgers.key_at(i));
            i = i + 1;
        }
        self.paging.dirty_ledgers = DenseMap::new();
        let mut k: usize = 0;
        while k < dirty.len()
            invariant
                self.inv(),
                held_eq(self._ghost_held@, old(self)._ghost_held@),
                held_eq(self._ghost_priv@, old(self)._ghost_priv@),
                self._ghost_commit@ == old(self)._ghost_commit@,
                keeps_outputs(*old(self), *self),
                self.workload.now == old(self).workload.now,
                self.topology.regions@.len() == old(self).topology.regions@.len(),
                self.topology.sessions == old(self).topology.sessions,
                super::regions_units_le(old(self).topology.regions@, self.topology.regions@),
                super::reclaim_frame(*old(self), *self),
                self.workload.owners.dom_spec() =~= old(self).workload.owners.dom_spec(),
                0 <= k <= dirty@.len(),
            decreases dirty@.len() - k,
        {
            let queue = dirty[k];
            let effects = self.ledger_flush_retired(queue);
            self.apply(effects);
            if retire_empty {
                self.retire_empty_closed_ledger(queue);
            }
            k = k + 1;
        }
        dirty
    }

    /// Retires `queue` when its lessee session is closed, it holds no extents, and no open
    /// session maps any of its arenas.
    fn retire_empty_closed_ledger(&mut self, queue: LedgerId)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            held_eq(final(self)._ghost_held@, old(self)._ghost_held@),
            held_eq(final(self)._ghost_priv@, old(self)._ghost_priv@),
            final(self)._ghost_commit@ == old(self)._ghost_commit@,
            keeps_outputs(*old(self), *final(self)),
            final(self).workload.now == old(self).workload.now,
            final(self).topology.regions@ == old(self).topology.regions@,
            final(self).topology.sessions == old(self).topology.sessions,
            final(self).workload.groups == old(self).workload.groups,
            final(self).workload.owners == old(self).workload.owners,
            final(self).workload.copies == old(self).workload.copies,
            final(self).handoffs.borrows == old(self).handoffs.borrows,
            final(self).paging.placing == old(self).paging.placing,
            final(self).store.blocks@ == old(self).store.blocks@,
    {
        if let Some(lidx) = self.paging.ledger_find(queue) {
            let lessee = self.paging.ledgers.val_at(lidx).lessee();
            if self.topology.sessions_find(lessee.0).is_none()
                && self.paging.ledgers.val_at(lidx).holds_nothing()
                && !self.mapped_by_open(lidx, None)
            {
                let ghost pre_ledgers = self.paging.ledgers.map_view();
                let _ = self.paging.ledgers.remove(&queue);
                if self.paging.held_ends.len() > 0 {
                    self.read_sets.held_ends_recheck = true;
                }
                proof {
                    reveal(super::dirty_ledgers_wf);
                    reveal(super::read_sets_inv_fields);
                    reveal(super::held_ends_sound);
                    super::lemma_extents_unheld_sound_monotone_ledgers(
                        pre_ledgers,
                        self.paging.ledgers.map_view(),
                        self.paging.places.map_view(),
                        self.store.blocks@,
                        self.store.cache.vals_spec(),
                        self.handoffs.imported_by_block.dom_spec(),
                    );
                }
                let _ = self.paging.dirty_ledgers.remove(&queue);
            }
        }
    }

    /// Returns to their allocators the retired bytes no step can read any more without issuing
    /// synthetic `Advance` inputs or scanning clean ledgers (`S9-006`).
    ///
    /// Flushes dirty ledgers via [`Self::flush_dirty_ledgers`], converges any pending background
    /// withdrawal ceilings (`target_units < units`) on unnamed or closed-session regions
    /// (`!has_active_lessee`) — running a bounded reverse tail-cleanup slice
    /// (`converge_target_budgeted`) whenever unheld cached or imported tail blocks still sit above
    /// `target_bytes` — and retires any flushed closed empty ledgers. Active-lessee arenas are
    /// never shrunk asynchronously here so `ledger.arena_bytes` stays synchronized with the
    /// engine allocator's `Completion::Resized` view.
    pub(crate) fn return_due(&mut self)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            held_eq(final(self)._ghost_held@, old(self)._ghost_held@),
            held_eq(final(self)._ghost_priv@, old(self)._ghost_priv@),
            final(self)._ghost_commit@ == old(self)._ghost_commit@,
            keeps_outputs(*old(self), *final(self)),
            final(self).workload.now == old(self).workload.now,
            final(self).topology.regions@.len() == old(self).topology.regions@.len(),
            final(self).topology.sessions == old(self).topology.sessions,
            super::regions_units_le(old(self).topology.regions@, final(self).topology.regions@),
            super::reclaim_frame(*old(self), *final(self)),
            final(self).workload.owners.dom_spec() =~= old(self).workload.owners.dom_spec(),
    {
        // Release any held move ends whose last reading copy or cross-host borrow just ended
        // before flushing dirty ledgers so their retired pages return in the same step.
        self.answer_held_ends();
        let dirty = self.flush_dirty_ledgers(false);
        let mut shrink_targets: Vec<(u8, u64, u32)> = Vec::new();
        let mut ri: usize = 0;
        while ri < self.topology.regions.len()
            invariant
                self.inv(),
                0 <= ri <= self.topology.regions@.len(),
            decreases self.topology.regions@.len() - ri,
        {
            if ri <= 255 {
                let reg = &self.topology.regions[ri];
                if let Some(tu) = reg.target_units() {
                    if tu < reg.units() && !self.has_active_lessee(ri as u8) {
                        let tb = super::util::sat_mul_u64(tu as u64, reg.part_bytes);
                        shrink_targets.push((ri as u8, tb, tu));
                    }
                }
            }
            ri = ri + 1;
        }
        let mut si: usize = 0;
        while si < shrink_targets.len()
            invariant
                self.inv(),
                held_eq(self._ghost_held@, old(self)._ghost_held@),
                held_eq(self._ghost_priv@, old(self)._ghost_priv@),
                self._ghost_commit@ == old(self)._ghost_commit@,
                keeps_outputs(*old(self), *self),
                self.workload.now == old(self).workload.now,
                self.topology.regions@.len() == old(self).topology.regions@.len(),
                self.topology.sessions == old(self).topology.sessions,
                super::regions_units_le(old(self).topology.regions@, self.topology.regions@),
                super::reclaim_frame(*old(self), *self),
                self.workload.owners.dom_spec() =~= old(self).workload.owners.dom_spec(),
                0 <= si <= shrink_targets@.len(),
            decreases shrink_targets@.len() - si,
        {
            let (r, tb, tu) = shrink_targets[si];
            if self.region_reach(r) <= tb {
                let _ = self.try_finish_target_shrink(r, tb, tu);
            } else {
                self.converge_target_budgeted(r, tb, Some(tu), super::arena::extents::LEAF);
                if self.region_reach(r) <= tb {
                    let _ = self.try_finish_target_shrink(r, tb, tu);
                }
            }
            si = si + 1;
        }
        let mut k: usize = 0;
        while k < dirty.len()
            invariant
                self.inv(),
                held_eq(self._ghost_held@, old(self)._ghost_held@),
                held_eq(self._ghost_priv@, old(self)._ghost_priv@),
                self._ghost_commit@ == old(self)._ghost_commit@,
                keeps_outputs(*old(self), *self),
                self.workload.now == old(self).workload.now,
                self.topology.regions@.len() == old(self).topology.regions@.len(),
                self.topology.sessions == old(self).topology.sessions,
                super::regions_units_le(old(self).topology.regions@, self.topology.regions@),
                super::reclaim_frame(*old(self), *self),
                self.workload.owners.dom_spec() =~= old(self).workload.owners.dom_spec(),
                0 <= k <= dirty@.len(),
            decreases dirty@.len() - k,
        {
            self.retire_empty_closed_ledger(dirty[k]);
            k = k + 1;
        }
    }

    /// Whether a session open beside `closing` maps an arena of the ledger at `lidx`: it may take
    /// the ledger's lease, so the ledger stays while it is open.
    fn mapped_by_open(&self, lidx: usize, closing: Option<ClientId>) -> bool
        requires
            self.inv(),
            lidx < self.paging.ledgers.keys_spec().len(),
    {
        let arenas = self.paging.ledgers.val_at(lidx).arenas();
        let mut s: usize = 0;
        while s < self.topology.sessions.len()
            invariant
                self.inv(),
                0 <= s,
            decreases self.topology.sessions.keys_spec().len() - s,
        {
            let client = *self.topology.sessions.key_at(s);
            let other = match closing {
                Some(c) => c != client,
                None => true,
            };
            if other {
                let mut a: usize = 0;
                while a < arenas.len()
                    invariant
                        self.inv(),
                        0 <= a,
                    decreases arenas@.len() - a,
                {
                    let index = arenas[a].index();
                    if index <= 255 && self.maps_arena(client, index as u8) {
                        return true;
                    }
                    a = a + 1;
                }
            }
            s = s + 1;
        }
        false
    }

    /// The ledgers that leave: of a closed session, or of `client` as its session closes, each
    /// once it holds nothing and no other open session maps its arenas. A closed session's
    /// ledger outlives it while blocks of its arenas are held (cached or pinned by other
    /// sessions), so that their release still returns their bytes; its frees go to no
    /// allocator.
    pub(crate) fn retire_ledgers(&mut self, client: Option<ClientId>)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self)._ghost_held@ == old(self)._ghost_held@,
            final(self)._ghost_priv@ == old(self)._ghost_priv@,
            final(self)._ghost_commit@ == old(self)._ghost_commit@,
            keeps_outputs(*old(self), *final(self)),
            final(self).workload.now == old(self).workload.now,
            final(self).topology.regions@ == old(self).topology.regions@,
            final(self).workload.groups == old(self).workload.groups,
            final(self).workload.owners == old(self).workload.owners,
            final(self).workload.copies == old(self).workload.copies,
            final(self).topology.sessions == old(self).topology.sessions,
            final(self).paging.placing == old(self).paging.placing,
            final(self).handoffs.borrows == old(self).handoffs.borrows,
            final(self).store.blocks@ == old(self).store.blocks@,
    {
        // The closing session's queue pairs name no page set any more: every ledger hears it
        // first, and states the sets only they fixed movable again to its lessee's allocator.
        if let Some(c) = client {
            let mut every: Vec<LedgerId> = Vec::new();
            let mut q: usize = 0;
            while q < self.paging.ledgers.len()
                invariant
                    self.inv(),
                    0 <= q,
                decreases self.paging.ledgers.keys_spec().len() - q,
            {
                every.push(*self.paging.ledgers.key_at(q));
                q = q + 1;
            }
            let mut e: usize = 0;
            while e < every.len()
                invariant
                    self.inv(),
                    self._ghost_held@ == old(self)._ghost_held@,
                    self._ghost_priv@ == old(self)._ghost_priv@,
                    self._ghost_commit@ == old(self)._ghost_commit@,
                    keeps_outputs(*old(self), *self),
                    self.workload.now == old(self).workload.now,
                    self.topology.regions@ == old(self).topology.regions@,
                    self.workload.groups == old(self).workload.groups,
                    self.workload.owners == old(self).workload.owners,
                    self.workload.copies == old(self).workload.copies,
                    self.topology.sessions == old(self).topology.sessions,
                    self.paging.placing == old(self).paging.placing,
                    self.handoffs.borrows == old(self).handoffs.borrows,
                    self.store.blocks@ == old(self).store.blocks@,
                    0 <= e <= every@.len(),
                decreases every@.len() - e,
            {
                // A close makes no placement, move end or shortage.
                let _ = self.ledger_take(every[e], arena::Input::Close { client: c });
                e = e + 1;
            }
        }
        let mut queues: Vec<LedgerId> = Vec::new();
        let mut q: usize = 0;
        while q < self.paging.ledgers.len()
            invariant
                self.inv(),
                self._ghost_held@ == old(self)._ghost_held@,
                self._ghost_priv@ == old(self)._ghost_priv@,
                self._ghost_commit@ == old(self)._ghost_commit@,
                keeps_outputs(*old(self), *self),
                self.workload.now == old(self).workload.now,
                self.topology.regions@ == old(self).topology.regions@,
                self.workload.groups == old(self).workload.groups,
                self.workload.owners == old(self).workload.owners,
                self.workload.copies == old(self).workload.copies,
                self.topology.sessions == old(self).topology.sessions,
                self.paging.placing == old(self).paging.placing,
                self.handoffs.borrows == old(self).handoffs.borrows,
                self.store.blocks@ == old(self).store.blocks@,
                0 <= q,
            decreases self.paging.ledgers.keys_spec().len() - q,
        {
            let queue = *self.paging.ledgers.key_at(q);
            // A ledger goes with its lessee's session, whichever session's admission made it.
            let lessee = self.paging.ledgers.val_at(q).lessee();
            let closed = match client {
                Some(c) => lessee.0 == c,
                None => self.topology.sessions_find(lessee.0).is_none(),
            };
            // It stays while a session that maps its arenas is open: that session takes its
            // lease (`Lease`).
            if closed && self.paging.ledgers.val_at(q).holds_nothing() && !self.mapped_by_open(q, client) {
                queues.push(queue);
            }
            q = q + 1;
        }
        let mut r: usize = 0;
        while r < queues.len()
            invariant
                self.inv(),
                self._ghost_held@ == old(self)._ghost_held@,
                self._ghost_priv@ == old(self)._ghost_priv@,
                self._ghost_commit@ == old(self)._ghost_commit@,
                keeps_outputs(*old(self), *self),
                self.workload.now == old(self).workload.now,
                self.topology.regions@ == old(self).topology.regions@,
                self.workload.groups == old(self).workload.groups,
                self.workload.owners == old(self).workload.owners,
                self.workload.copies == old(self).workload.copies,
                self.topology.sessions == old(self).topology.sessions,
                self.paging.placing == old(self).paging.placing,
                self.handoffs.borrows == old(self).handoffs.borrows,
                self.store.blocks@ == old(self).store.blocks@,
                0 <= r <= queues@.len(),
            decreases queues@.len() - r,
        {
            let ghost pre_ledgers = self.paging.ledgers.map_view();
            let _ = self.paging.ledgers.remove(&queues[r]);
            if self.paging.held_ends.len() > 0 {
                self.read_sets.held_ends_recheck = true;
            }
            proof {
                reveal(super::dirty_ledgers_wf);
                reveal(super::read_sets_inv_fields);
                reveal(super::held_ends_sound);
                super::lemma_extents_unheld_sound_monotone_ledgers(
                    pre_ledgers,
                    self.paging.ledgers.map_view(),
                    self.paging.places.map_view(),
                    self.store.blocks@,
                    self.store.cache.vals_spec(),
                    self.handoffs.imported_by_block.dom_spec(),
                );
            }
            let _ = self.paging.dirty_ledgers.remove(&queues[r]);
            r = r + 1;
        }
    }
}

/// Hash key for [`Page`] inside verified move composition (`S9-011`).
#[derive(Clone, Copy, PartialEq, Eq)]
struct PageKey(u32, u64, u64);

impl TableKey for PageKey {
    closed spec fn spec_hash(self) -> u64 {
        let h1 = spec_mix64(self.0 as u64);
        spec_mix64(h1 ^ spec_mix64(self.1) ^ spec_mix64(self.2))
    }

    fn key_hash(&self) -> (res: u64) {
        let h1 = mix64(self.0 as u64);
        mix64(h1 ^ mix64(self.1) ^ mix64(self.2))
    }

    fn key_eq(&self, other: &Self) -> (res: bool) {
        self.0 == other.0 && self.1 == other.1 && self.2 == other.2
    }
}

/// Spec predicate: page `vp` was arrived at by some move `a` and departed from by a later move `b`.
pub(crate) open spec fn page_vacated_in(moves: Seq<(Page, Location)>, vp: Page) -> bool {
    exists|a: int, b: int|
        #![trigger moves[a], moves[b]]
        0 <= a < b < moves.len()
            && moves[a].1 == Location::Page(vp)
            && moves[b].0 == vp
}

/// The moves of one answer as copies, and the places they vacate on the way: a move of a page
/// that an earlier move of the answer brings to its place continues that move, so the page is
/// copied once, from its first place to its last, and a page brought back to its first place is
/// not copied. Verified inside `verus!` using [`DenseMap`] (`S9-011`).
pub(crate) fn composed(moves: Vec<(Page, Location)>) -> (res: (Vec<(Page, Location)>, Vec<Page>))
    ensures
        res.0@.len() + res.1@.len() <= moves@.len(),
        forall|vi: int| 0 <= vi < res.1@.len() ==> page_vacated_in(moves@, #[trigger] res.1@[vi]),
        (forall|i: int, j: int|
            0 <= i < moves@.len() && 0 <= j < moves@.len() && i != j ==> moves@[i].0 != moves@[j].0)
            ==> (forall|vi: int, vj: int|
                0 <= vi < res.1@.len() && 0 <= vj < res.1@.len() && vi != vj
                    ==> res.1@[vi] != res.1@[vj]),
        forall|ci: int| 0 <= ci < res.0@.len() ==> {
            let cp = #[trigger] res.0@[ci];
            &&& cp.1 != Location::Page(cp.0)
            &&& exists|a: int, b: int|
                0 <= a <= b < moves@.len() && moves@[a].0 == cp.0 && moves@[b].1 == cp.1
        },
{
    let n = moves.len();
    let mut copies: Vec<Option<(Page, Location)>> = Vec::with_capacity(n);
    let mut vacated: Vec<Page> = Vec::new();
    let ghost mut vacated_at: Seq<int> = Seq::empty();
    let mut arriving: DenseMap<PageKey, usize> = DenseMap::new();
    let mut i: usize = 0;
    while i < n
        invariant
            n == moves@.len(),
            0 <= i <= n,
            copies@.len() + vacated@.len() == i,
            vacated_at.len() == vacated@.len(),
            arriving.wf(),
            forall|vi: int| 0 <= vi < vacated@.len() ==> {
                &&& 0 <= #[trigger] vacated_at[vi] < i
                &&& moves@[vacated_at[vi]].0 == vacated@[vi]
                &&& exists|a: int| 0 <= a < vacated_at[vi] && moves@[a].1 == Location::Page(vacated@[vi])
            },
            forall|a: int, b: int| 0 <= a < b < vacated_at.len() ==> vacated_at[a] < vacated_at[b],
            forall|k: PageKey| #[trigger] arriving.dom_spec().contains(k) ==> {
                let idx = arriving.map_view()[k];
                &&& idx < copies@.len()
                &&& exists|a: int| 0 <= a < i && moves@[a].1 == Location::Page(Page { arena: k.0, offset: k.1, bytes: k.2 })
            },
            forall|ci: int| 0 <= ci < copies@.len() ==> match #[trigger] copies@[ci] {
                None => true,
                Some(cp) => cp.1 != Location::Page(cp.0) && exists|a: int, b: int|
                    0 <= a <= b < i && moves@[a].0 == cp.0 && moves@[b].1 == cp.1,
            },
        decreases n - i,
    {
        let (page, to) = moves[i];
        let at = PageKey(page.arena, page.offset, page.bytes);
        let found: Option<(usize, Page)> = match arriving.remove(&at) {
            Some(index) => match copies[index] {
                Some((first, _)) => Some((index, first)),
                None => None,
            },
            None => None,
        };
        match found {
            Some((index, first)) => {
                proof {
                    let a = choose|a: int|
                        0 <= a < i
                            && moves@[a].1 == Location::Page(Page { arena: at.0, offset: at.1, bytes: at.2 });
                    assert(Page { arena: at.0, offset: at.1, bytes: at.2 } == page);
                    assert(moves@[a].1 == Location::Page(page));
                    vacated_at = vacated_at.push(i as int);
                }
                vacated.push(page);
                let back_to_first = match to {
                    Location::Page(dst) => {
                        dst.arena == first.arena
                            && dst.offset == first.offset
                            && dst.bytes == first.bytes
                    }
                    _ => false,
                };
                if back_to_first {
                    copies.set(index, None);
                } else {
                    copies.set(index, Some((first, to)));
                    if let Location::Page(last) = to {
                        let lk = PageKey(last.arena, last.offset, last.bytes);
                        let _ = arriving.insert(lk, index);
                        proof {
                            assert(Page { arena: lk.0, offset: lk.1, bytes: lk.2 } == last);
                            assert(moves@[i as int].1 == Location::Page(last));
                        }
                    }
                }
                proof {
                    if !back_to_first {
                        let old_cp = copies@[index as int];
                        assert(old_cp == Some((first, to)));
                    }
                }
            }
            None => {
                let next_idx = copies.len();
                let same_place = match to {
                    Location::Page(dst) => {
                        dst.arena == page.arena
                            && dst.offset == page.offset
                            && dst.bytes == page.bytes
                    }
                    _ => false,
                };
                if same_place {
                    copies.push(None);
                } else {
                    copies.push(Some((page, to)));
                    if let Location::Page(last) = to {
                        let lk = PageKey(last.arena, last.offset, last.bytes);
                        let _ = arriving.insert(lk, next_idx);
                        proof {
                            assert(Page { arena: lk.0, offset: lk.1, bytes: lk.2 } == last);
                            assert(moves@[i as int].1 == Location::Page(last));
                        }
                    }
                }
            }
        }
        i = i + 1;
    }

    let mut out: Vec<(Page, Location)> = Vec::with_capacity(copies.len());
    let mut j: usize = 0;
    while j < copies.len()
        invariant
            0 <= j <= copies@.len(),
            out@.len() <= j,
            forall|ci: int| 0 <= ci < copies@.len() ==> match #[trigger] copies@[ci] {
                None => true,
                Some(cp) => cp.1 != Location::Page(cp.0) && exists|a: int, b: int|
                    0 <= a <= b < moves@.len() && moves@[a].0 == cp.0 && moves@[b].1 == cp.1,
            },
            forall|oi: int| 0 <= oi < out@.len() ==> {
                let cp = #[trigger] out@[oi];
                &&& cp.1 != Location::Page(cp.0)
                &&& exists|a: int, b: int|
                    0 <= a <= b < moves@.len() && moves@[a].0 == cp.0 && moves@[b].1 == cp.1
            },
        decreases copies@.len() - j,
    {
        if let Some(cp) = copies[j] {
            out.push(cp);
        }
        j = j + 1;
    }
    let res = (out, vacated);
    proof {
        assert forall|vi: int| 0 <= vi < res.1@.len() implies page_vacated_in(moves@, #[trigger] res.1@[vi]) by {
            let vp = res.1@[vi];
            let b = vacated_at[vi];
            let a = choose|a: int| 0 <= a < b && moves@[a].1 == Location::Page(vp);
            assert(0 <= a < b < moves@.len() && moves@[a].1 == Location::Page(vp) && moves@[b].0 == vp);
        };
        if forall|a: int, b: int|
            0 <= a < moves@.len() && 0 <= b < moves@.len() && a != b ==> moves@[a].0 != moves@[b].0
        {
            assert forall|vi: int, vj: int|
                0 <= vi < res.1@.len() && 0 <= vj < res.1@.len() && vi != vj
                implies res.1@[vi] != res.1@[vj]
            by {
                if vi < vj {
                    assert(vacated_at[vi] < vacated_at[vj]);
                } else {
                    assert(vacated_at[vj] < vacated_at[vi]);
                }
            };
        }
    }
    res
}

} // verus!

impl arena::Allocate {
    /// The question as its queue-pair completion states it.
    pub fn stated(&self) -> Completion {
        Completion::Upcall {
            question: self.id(),
            migrate: false,
            demands: self.demands().iter().map(|(_, d)| *d).collect(),
            held: self.held().map(<[Page]>::to_vec),
            arena: self.arena(),
        }
    }

    /// The allocator's offsets for the demands, in order: answering consumes the question.
    pub fn answer(self, offsets: Vec<Option<u64>>) -> super::Input {
        let owner = self.owner();
        let ledger = self.ledger;
        super::Input::Reply(Reply {
            ledger,
            owner,
            input: self.answer_ledger(offsets),
            vacated: Vec::new(),
        })
    }
}

impl arena::Migrate {
    /// The question as its queue-pair completion states it.
    pub fn stated(&self) -> Completion {
        Completion::Upcall {
            question: self.id(),
            migrate: true,
            demands: self.unplaced().iter().map(|(_, d)| *d).collect(),
            held: None,
            arena: self.arena(),
        }
    }

    /// The allocator's moves, in the order it wants them carried out: answering consumes the
    /// question. The moves are composed before the ledger checks them ([`composed`]).
    pub fn answer(self, moves: Vec<(Page, Location)>) -> super::Input {
        let owner = self.owner();
        let ledger = self.ledger;
        let (copies, vacated) = composed(moves);
        super::Input::Reply(Reply {
            ledger,
            owner,
            input: self.answer_ledger(copies),
            vacated,
        })
    }
}

impl arena::Move {
    /// The batches of the owner's session stated to write the page when the move was accepted:
    /// the copy starts after them.
    pub fn after(&self) -> Stamps {
        self.stamps()
            .iter()
            .filter(|stamp| stamp.0 == self.owner().0)
            .map(|stamp| (stamp.1, stamp.2))
            .collect()
    }

    /// The move as its queue-pair completion states it.
    pub fn stated(&self) -> Completion {
        if self.is_repoint() {
            if let Location::Page(to) = self.to() {
                return Completion::Repoint {
                    id: self.id(),
                    page: self.page(),
                    to,
                    after: self.after(),
                };
            }
        }
        Completion::Move {
            id: self.id(),
            page: self.page(),
            to: self.to(),
            after: self.after(),
        }
    }

    /// The move ended, `ok` when it was carried out, with `after` the stamps of the last batches
    /// of the owner's session launched with the page's old place: reporting consumes the move.
    pub fn finished(self, ok: bool, after: Stamps) -> super::Input {
        let owner = self.owner();
        let ledger = self.ledger;
        let after = after
            .into_iter()
            .map(|(group, sequence)| (owner.0, group, sequence))
            .collect();
        super::Input::Reply(Reply {
            ledger,
            owner,
            input: self.finished_ledger(ok, after),
            vacated: Vec::new(),
        })
    }
}

impl BufferPool {
    /// The tokens of every question the ledgers have open and every move they have in flight
    /// ([`arena::Arenas::outstanding`]), for a backend that resumes the pool from an image
    /// ([`BufferPool::resume`]), and for a handover that holds a successor's pool to its
    /// predecessor's.
    pub fn outstanding(&self) -> Vec<Output> {
        let mut outstanding = Vec::new();
        for (name, ledger) in self.paging.ledgers.iter() {
            let tag_arena = self.upcall_arena(*name, ledger.lessee(), ledger.first_arena());
            for output in ledger.outstanding() {
                match output {
                    arena::Output::Allocate(question) => {
                        outstanding.push(Output::Allocate(question.with_arena(tag_arena)));
                    }
                    arena::Output::Migrate(question) => {
                        outstanding.push(Output::Migrate(question.with_arena(tag_arena)));
                    }
                    // A move whose end the pool holds for its block's copies was ended by its
                    // workers already, and its token was consumed then: none goes back.
                    arena::Output::Move(inner)
                        if self
                            .paging
                            .held_ends
                            .iter()
                            .any(|held| held.ledger == *name && held.id == inner.id()) => {}
                    // A move made before the lease passed is carried out by the workers of the
                    // lessee that named it, which the image states: its token goes back to them.
                    arena::Output::Move(inner) => outstanding.push(Output::Move(inner)),
                    _ => {}
                }
            }
        }
        outstanding
    }
}

impl BufferPool {
    /// The queue pair that holds the lease of the ledger holding arena region `arena`, if such a
    /// ledger exists: the lessee whose allocator the ledger asks from now on. A backend reads it
    /// after a `Request::Lease { arena }` to learn whether the lease passed
    /// (the pool leaves the lessee as it was when it refuses the lease).
    pub fn lessee_of(&self, arena: u32) -> Option<QueueId> {
        let region = u8::try_from(arena).ok()?;
        let index = self.arena_ledger(region)?;
        Some(self.paging.ledgers.val_at(index).lessee())
    }
}

//! The buffer pool: the blocks of one deployment on one host, with their
//! holders.
//!
//! The buffer pool is the data plane for every memory a request holds. It
//! holds tables and performs what the schedulers ask on their queue pairs
//! ([`crate::storage`]); it makes no choice a policy could make
//! differently. It is one value changed through `&mut self` on one thread,
//! so a handler is one atomic step, and what is not atomic is three steps:
//! taken, due, finished ([`Deferred`], [`Copy`]).
//!
//! Every live block lives in a Verus-verified table (`blocks: Vec<Option<Block>>`,
//! addressed by `BlockId = usize` with explicit reference count `refs: u32`).
//! [`BufferPool::reclaim`] is the only code that returns a block's memory, on its last
//! reference (`refs == 1`): a block of a class of the model's contexts gives its pages back to
//! the arena ledger that placed them ([`pages`]), any other block its runs to its region.
//!
//! The rules R1 to R11 of the design are guards of this module; each is
//! marked where it stands. The design model is `tools/verification/buffer-pool`,
//! mirrored 1-to-1 in [`spec`].

pub mod arena;
mod blocks;
mod bridge;
mod cache;
mod copies;
pub mod expand;
mod handoffs;
mod holds;
pub mod image;
mod invariants;
mod lends;
mod machine;
mod maintenance;
#[cfg(any(test, feature = "verification"))]
pub mod model;
mod outbox;
mod owners;
mod pages;
mod proofs;
mod region;
mod sessions;
mod settle;
pub mod spec;
mod state;
mod take;
mod tasks;
mod topology;
mod types;
mod util;
mod workload;

pub use machine::{Input, Output, PoolView, SpanEvent};
pub use pages::{Allocate, Migrate, Move, Reply};

use std::time::Duration;
use vstd::prelude::*;

use crate::collections::{DenseMap, FifoQueue};
use crate::key::Key;
use crate::storage::{Completion, GroupId, OwnerId, RequestId, Segments};

/// A kind of block, as a session states it in its layout; the pool keeps
/// its host region by the pool's number of that region.
pub use crate::storage::Class;

pub use expand::{DualExpandPolicy, DualSide, ExpandInput, ExpandOutput, ExpandRule};
pub use image::{FORMATS, Snapshot};
pub use lends::{ImportWork, LentBlocks, NamedPage, REVOKING, Revoke, Revoked};
pub use state::{
    TailReclaimEntry, TailReclaimPlan, allows_switch_reclaim_bound, reclaimable_tail_order,
    safe_reclaim_bound,
};
pub use types::{Block, ClientId, Encoding, Group, ImportSourceKey, Memories, QueueId, Validity};

pub(crate) use invariants::sync_immutable_partners;
#[cfg(verus_keep_ghost)]
pub(crate) use invariants::*;
#[cfg(verus_keep_ghost)]
pub(crate) use proofs::*;
pub(crate) use types::{
    BlockId, Copy, Deadline, Deferred, Entry, Held, ImportSourceTuple, LEDGER_MUTABLE,
    LEDGER_SHARED, LedgerId, MUTABLE_LEDGER_FIRST_ID, Owner, Taken, Target, table_get,
    table_insert, table_remove,
};
#[cfg(verus_keep_ghost)]
pub(crate) use types::{table_has_pos, table_lookup_spec, table_sorted};

use arena::Arenas;
use pages::{Placing, UnpublishedItem, UnpublishedKey};
use region::Region;
#[cfg(verus_keep_ghost)]
use util::ranges_wf;

verus! {

/// The buffer pool of one deployment on one host.
pub struct BufferPool {
    /// Arena of live blocks (`None` for freed slots).
    pub(crate) blocks: Vec<Option<Block>>,
    /// Free-list of reusable [`BlockId`] indices in `blocks`.
    pub(crate) free_blocks: Vec<BlockId>,
    /// Per session, its classes and which of them holds stored trajectories.
    pub(crate) classes: DenseMap<ClientId, (Vec<Class>, u8)>,
    pub(crate) regions: Vec<Region>,
    /// The names of the memory spaces the sessions stated, by number.
    pub(crate) spaces: Vec<String>,
    /// The memories the sessions stated, by their bit in a block's validity; at most 64.
    pub(crate) memories: Vec<(String, Option<u32>)>,
    /// Per memory space, the sorted disjoint byte ranges in no region: the free quota.
    pub(crate) quota: Vec<Vec<(u64, u64)>>,
    /// Per memory space, its segment table.
    pub(crate) segments: Vec<Segments>,
    /// Cached keys, O(1) indexed by [`Key`].
    pub(crate) cache: DenseMap<Key, Entry>,
    pub(crate) owners: DenseMap<(ClientId, OwnerId), Owner>,
    pub(crate) groups: DenseMap<(ClientId, GroupId), Group>,
    /// By the request that started each.
    pub(crate) copies: DenseMap<(QueueId, RequestId), Vec<Copy>>,
    /// The tasks whose request is not responded to yet, with the keys done so far.
    pub(crate) responses: DenseMap<(QueueId, RequestId), Vec<Key>>,
    /// The epoch of each open session.
    pub(crate) sessions: DenseMap<ClientId, u64>,
    /// Per epoch, whether it is on trial; an epoch whose update was rolled back is absent.
    pub(crate) trial: DenseMap<u64, bool>,
    /// Per queue pair, the highest owner number and the highest request number taken.
    pub(crate) numbers: DenseMap<QueueId, (u64, u64)>,
    /// How long a transfer and a put to the remote store may take, in nanoseconds.
    pub(crate) limits: (u64, u64),
    /// The host's monotonic clock as last told, in nanoseconds.
    pub(crate) now: u64,
    /// The completions produced and not yet written to their queue pairs.
    pub(crate) completions: FifoQueue<(QueueId, RequestId, Completion)>,
    /// The tasks to start and the tasks to stop.
    pub(crate) started: FifoQueue<(QueueId, RequestId)>,
    pub(crate) stopped: FifoQueue<(QueueId, RequestId)>,
    /// The host copies each move of the KV program holds while it reads them.
    pub(crate) holds: DenseMap<u64, Vec<BlockId>>,
    /// The lent owners, each with the end of its lease and the number, in its session, of the
    /// queue pair whose `Lend` took effect, which the lend's end is told to
    /// ([`Completion::Returned`]).
    pub(crate) lends: DenseMap<(ClientId, OwnerId), (u64, u16)>,
    /// What each import keeps until its task starts and ends.
    pub(crate) imports: DenseMap<(QueueId, RequestId), lends::Import>,
    /// Session-scoped cross-layout import deduplication index: maps an immutable source block
    /// imported into `(dst_client, dst_group, dst_class)` to its target [`BlockId`] without
    /// touching `self.cache`.
    pub(crate) imported_sources: DenseMap<ImportSourceKey, BlockId>,
    /// O(1) reverse index of [`Self::imported_sources`], mapping each indexed [`BlockId`] back
    /// to its unique [`ImportSourceKey`] (guaranteed unique by `imp <= 1`).
    pub(crate) imported_by_block: DenseMap<BlockId, ImportSourceKey>,
    /// Monotonic counter assigning each newly created [`Block`] a unique `uid` (`>= 1`).
    pub(crate) next_block_uid: u64,
    /// The blocks of a lend another host's Storage Server borrowed.
    pub(crate) borrows: DenseMap<(u64, ClientId, OwnerId), Vec<BlockId>>,

    /// Handoff span lifecycle events produced by the machine for the backend to emit.
    pub(crate) spans: FifoQueue<SpanEvent>,
    /// Per ledger identity `(owner_queue, tag)`, the ledger of its arenas and allocator questions.
    pub(crate) ledgers: DenseMap<LedgerId, Arenas>,
    /// Ledgers that recorded a retirement since the last [`Self::return_due`] flush (`S9-006`).
    pub(crate) dirty_ledgers: DenseMap<LedgerId, ()>,
    /// The page sets asked of a ledger and not yet placed or short, by number.
    pub(crate) placing: DenseMap<u64, Placing>,
    /// The paged block that holds each place `(arena, offset)` placed for it.
    pub(crate) places: DenseMap<(u32, u64), u64>,
    /// The number of the next page set.
    pub(crate) next_set: usize,
    /// Peer-space quota ranges `(borrower_region, lender_space, offset, bytes)` borrowed by a
    /// dual-arena region so `(arena_rw, arena_ro)` share one physical budget and return
    /// exact original byte intervals on shrink or close.
    pub(crate) dual_borrowed: Vec<(u8, u8, u64, u64)>,
    /// Units past `reserved` mapped by each open session `(client, region)` for device regions.
    pub(crate) mapped: DenseMap<(ClientId, u8), u32>,
    /// Transient retry map for committed blocks whose publish relocation to `arena_ro` found no
    /// room and waits for `arena_ro` to grow or free pages, keyed by `(block, page_index, arena)`
    /// for O(1) lookup, update, deduplication, and removal.
    pub(crate) unpublished: DenseMap<UnpublishedKey, UnpublishedItem>,
    /// The allocators' questions, moves, freed places and refusals, for the backend.
    pub(crate) asked: FifoQueue<Output>,
    /// Control responses queued by the [`crate::Machine`] interface.
    pub(crate) responses_out: FifoQueue<Output>,
    /// The trace id of each import's request.
    pub(crate) traces: DenseMap<(QueueId, RequestId), u64>,
    /// Active bounded-step O(N) maintenance item being advanced across [`Self::step_maintenance`]
    /// slices, if any.
    pub(crate) active_maintenance: Option<maintenance::Maintenance>,
    /// FIFO queue of pending bounded-step O(N) maintenance items (`List`, shrinking `Resize`,
    /// batch `Evict`, `CommitUpdate`, `RollBack`, `EvictRegion`).
    pub(crate) pending_maintenance: FifoQueue<maintenance::Maintenance>,
    /// Zero-cost ghost ledger of block references temporarily held in local variables during
    /// multi-step transitions (always empty at public boundaries, enforced by [`Self::safe_inv`]).
    #[allow(dead_code)]
    pub(crate) ghost_held: Ghost<spec_fn(BlockId) -> nat>,
    /// Zero-cost ghost ledger of in-flight private destination ownership (freshly allocated blocks
    /// or popped private copy targets; always empty at public boundaries).
    #[allow(dead_code)]
    pub(crate) ghost_priv: Ghost<spec_fn(BlockId) -> nat>,
    /// Zero-cost ghost ledger of in-flight waiting `Deferred::Commit` tokens (always empty at
    /// public boundaries).
    #[allow(dead_code)]
    pub(crate) ghost_commit: Ghost<spec_fn(BlockId) -> nat>,
    /// Zero-cost ghost marker naming the session currently being torn down between group removal
    /// and owner removal inside `close` (always `None` at public boundaries).
    #[allow(dead_code)]
    pub(crate) ghost_closing: Ghost<Option<ClientId>>,
}

impl BufferPool {
    /// Spec accessor for the host monotonic clock (`self.now`).
    pub open(crate) spec fn now_spec(&self) -> u64 {
        self.now
    }

    /// Spec accessor for the per-client session epochs (`self.sessions`).
    pub open(crate) spec fn sessions_spec(&self) -> DenseMap<ClientId, u64> {
        self.sessions
    }

    /// Spec accessor for the number of regions (`self.regions@.len()`).
    pub open(crate) spec fn num_regions_spec(&self) -> nat {
        self.regions@.len()
    }

    /// Spec predicate for concrete P8 fill-copy disjointness across all in-flight copies.
    pub closed spec fn fill_copies_disjoint_spec(&self) -> bool {
        copies_fill_disjoint(self.copies.map_view())
    }

    /// Spec predicate for strictly ascending owner block tables (`table_sorted`).
    pub closed spec fn owner_tables_sorted_spec(&self) -> bool {
        owner_tables_wf(self.owners.map_view())
    }

    /// Spec predicate: `epoch` is not on trial if present in `self.trial`.
    pub closed spec fn trial_cleared_spec(&self, epoch: u64) -> bool {
        self.trial.dom_spec().contains(epoch) ==> !self.trial.map_view()[epoch]
    }

    /// Spec predicate: no device or host cache copy retains `Some(epoch)` as its trial maker (P5).
    pub closed spec fn cache_clears_epoch_spec(&self, epoch: u64) -> bool {
        forall|k: Key|
            #![trigger self.cache.map_view()[k]]
            self.cache.dom_spec().contains(k) ==> {
                let e = self.cache.map_view()[k];
                &&& (forall|d: int| 0 <= d < e.device@.len() ==> (#[trigger] e.device@[d]).1 != Some(epoch))
                &&& match e.host {
                    Some((_, m, _)) => m != Some(epoch),
                    None => true,
                }
            }
    }

    /// Structural representation invariant (regions, quota, disjoint live runs, table wf,
    /// sorted owner tables, fill-copy disjointness, ledgers wf) without refcount balance.
    pub open(crate) spec fn struct_inv(&self) -> bool {
        &&& self.regions@.len() <= 255
        &&& self.memories@.len() <= Memories::CAPACITY
        &&& forall|i: int| 0 <= i < self.regions@.len() ==>
            (#[trigger] self.regions@[i]).wf(i as u8)
        &&& forall|i: int| 0 <= i < self.quota@.len() ==>
            ranges_wf((#[trigger] self.quota@[i])@)
        &&& forall|bid: int| 0 <= bid < self.blocks@.len() ==>
            match #[trigger] self.blocks@[bid] {
                None => true,
                Some(b) => b.wf(self.regions@),
            }
        &&& blocks_disjoint(self.blocks@)
        &&& self.classes.wf()
        &&& self.cache.wf()
        &&& self.owners.wf()
        &&& owner_tables_wf(self.owners.map_view())
        &&& self.groups.wf()
        &&& self.copies.wf()
        &&& copies_fill_disjoint(self.copies.map_view())
        &&& self.responses.wf()
        &&& self.sessions.wf()
        &&& self.trial.wf()
        &&& self.numbers.wf()
        &&& self.holds.wf()
        &&& self.lends.wf()
        &&& self.imports.wf()
        &&& self.imported_sources.wf()
        &&& imported_by_block_wf(
            self.imported_sources.map_view(),
            self.imported_by_block,
        )
        &&& self.borrows.wf()
        &&& self.traces.wf()
        &&& self.completions.wf()
        &&& self.started.wf()
        &&& self.stopped.wf()
        &&& self.spans.wf()
        &&& self.responses_out.wf()
        &&& self.ledgers.wf()
        &&& forall|q: LedgerId| #[trigger] self.ledgers.dom_spec().contains(q) ==> self.ledgers.map_view()[q].wf()
        &&& dirty_ledgers_wf(self.dirty_ledgers)
        &&& immutable_partners_wf(self.regions@, self.groups.vals_spec())
        &&& self.placing.wf()
        &&& self.places.wf()
        &&& self.mapped.wf()
        &&& self.unpublished.wf()
        &&& self.asked.wf()
        &&& pending_maintenance_wf(self.pending_maintenance)
    }

    /// Exact 8-table principal reference count for `bid`.
    pub open(crate) spec fn principal_refs(&self, bid: BlockId) -> nat {
        principal_refs_fields(
            self.cache.vals_spec(),
            self.owners.vals_spec(),
            self.groups.vals_spec(),
            self.holds.vals_spec(),
            self.borrows.vals_spec(),
            self.placing.vals_spec(),
            self.copies.vals_spec(),
            self.imported_sources.vals_spec(),
            bid,
        )
    }

    /// Exact 8-table reference-count balance across every `BlockId` (including in-flight
    /// temporary references tracked in `ghost_held`).
    pub open(crate) spec fn refs_balanced(&self) -> bool {
        refs_balanced_fields(
            self.blocks@,
            self.ghost_held@,
            self.cache.vals_spec(),
            self.owners.vals_spec(),
            self.groups.vals_spec(),
            self.holds.vals_spec(),
            self.borrows.vals_spec(),
            self.placing.vals_spec(),
            self.copies.vals_spec(),
            self.imported_sources.vals_spec(),
        )
    }

    /// Concrete P1 (Isolation) and P2 (Integrity) role exclusivity, cache entry well-formedness,
    /// deferred commit isolation, slot-copy uniqueness, fill-copy cache targeting, and memory bounds.
    pub open(crate) spec fn roles_inv(&self) -> bool {
        &&& roles_ok_fields(
            self.cache.vals_spec(),
            self.owners.vals_spec(),
            self.groups.vals_spec(),
            self.holds.vals_spec(),
            self.copies.vals_spec(),
            self.imported_sources.vals_spec(),
            self.ghost_held@,
            self.ghost_priv@,
            self.ghost_commit@,
        )
        &&& cache_entries_wf(self.cache.vals_spec(), self.blocks@)
        &&& deferred_commits_wf(
            self.groups.vals_spec(),
            self.owners.vals_spec(),
            self.owners.map_view(),
            self.blocks@,
        )
        &&& slot_copies_wf(self.copies.map_view(), self.owners.map_view())
        &&& fill_copies_cache_wf(self.copies.vals_spec(), self.cache.vals_spec())
        &&& owners_priv_valid_wf(self.owners.vals_spec(), self.blocks@)
        &&& copies_valid_mem_wf(self.copies.vals_spec(), self.blocks@)
        &&& memories_indices_wf(self.groups.vals_spec(), self.regions@)
        &&& sessions_meta_wf(
            self.sessions.map_view(),
            self.trial.map_view(),
            self.groups.map_view(),
            self.owners.map_view(),
            self.copies.map_view(),
            self.imports.dom_spec(),
            self.ghost_closing@,
        )
        &&& pins_visible_wf(self.owners.map_view(), self.cache.map_view(), self.sessions.map_view())
        &&& fills_visible_wf(self.copies.map_view(), self.cache.map_view(), self.sessions.map_view())
        &&& imported_sources_wf(
            self.imported_sources.keys_spec(),
            self.imported_sources.vals_spec(),
            self.blocks@,
            self.owners.map_view(),
            self.sessions.map_view(),
        )
    }

    /// No session is part-way through `close` (between the removal of its groups and of its
    /// owners); holds at every public boundary, as part of [`Self::safe_inv`].
    pub open(crate) spec fn closing_idle(&self) -> bool {
        self.ghost_closing@ is None
    }

    /// No open session belongs to engine epoch `epoch`.
    pub open(crate) spec fn epoch_unopened(&self, epoch: u64) -> bool {
        forall|c: ClientId|
            #[trigger] self.sessions.dom_spec().contains(c) ==> self.sessions.map_view()[c] != epoch
    }

    /// Core verified inductive invariant of [`BufferPool`]: structural well-formedness, exact
    /// 8-table refcount balance, full region unit coverage (`free ∪ held == member`), and P1/P2
    /// role isolation and integrity.
    pub open(crate) spec fn inv(&self) -> bool {
        &&& self.struct_inv()
        &&& self.refs_balanced()
        &&& regions_covered(self.regions@, self.blocks@)
        &&& self.roles_inv()
    }

    /// Quiescent public safety invariant enforced across every external [`BufferPool`] and
    /// [`crate::Machine`] boundary: `self.inv()` with zero unattached in-flight ghost tokens
    /// and no session mid-teardown (so every live owner belongs to a live group).
    pub open(crate) spec fn safe_inv(&self) -> bool {
        &&& self.inv()
        &&& self.closing_idle()
        &&& ghost_held_empty_map(self.ghost_held@)
        &&& ghost_held_empty_map(self.ghost_priv@)
        &&& ghost_held_empty_map(self.ghost_commit@)
    }

    /// Helper lemma: any `bid` with `principal_refs(bid) + held_at(ghost_held, bid) > 0` is a live
    /// arena block.
    pub(crate) proof fn lemma_held_is_live(&self, bid: BlockId)
        requires
            self.refs_balanced(),
            self.principal_refs(bid) + held_at(self.ghost_held@, bid) > 0,
        ensures
            (bid as int) < self.blocks@.len(),
            self.blocks@[bid as int].is_some(),
            self.blocks@[bid as int].unwrap().refs > 0,
    {
        assert(block_refs_ok_fields(
            self.blocks@,
            self.ghost_held@,
            self.cache.vals_spec(),
            self.owners.vals_spec(),
            self.groups.vals_spec(),
            self.holds.vals_spec(),
            self.borrows.vals_spec(),
            self.placing.vals_spec(),
            self.copies.vals_spec(),
            self.imported_sources.vals_spec(),
            bid,
        ));
    }

    /// Concrete safety properties (P3 conservation/disjointness + P7 region capacity identity).
    pub open(crate) spec fn concrete_safety(&self) -> bool {
        &&& forall|r: int| 0 <= r < self.regions@.len() ==> {
            let reg = #[trigger] self.regions@[r];
            &&& reg.free_units_spec() <= reg.units_spec()
            &&& reg.free_set().disjoint(reg.outside_set())
        }
        &&& blocks_disjoint(self.blocks@)
        &&& forall|bid: int, k: int|
            0 <= bid < self.blocks@.len()
                && self.blocks@[bid].is_some()
                && 0 <= k < self.blocks@[bid].unwrap().runs@.len()
            ==> {
                let run = #[trigger] self.blocks@[bid].unwrap().runs@[k];
                &&& (run.region as int) < self.regions@.len()
                &&& self.regions@[run.region as int].free_set().disjoint(run.unit_set())
                &&& self.regions@[run.region as int].outside_set().disjoint(run.unit_set())
            }
    }

    /// Concrete safety theorem: `self.inv()` implies `self.concrete_safety()` (P3 + P7).
    pub proof fn lemma_inv_implies_concrete_safety(&self)
        requires
            self.inv(),
        ensures
            self.concrete_safety(),
    {
    }

    /// A buffer pool without regions or sessions. `limits` is how long a
    /// transfer and a put to the remote store may take, in nanoseconds.
    pub fn new(limits: (u64, u64)) -> (res: Self)
        ensures
            res.safe_inv(),
            res.now_spec() == 0,
            res.num_regions_spec() == 0,
            spec::spec_init(res.spec_view()),
    {
        let res = Self {
            blocks: Vec::new(),
            free_blocks: Vec::new(),
            classes: DenseMap::new(),
            regions: Vec::new(),
            spaces: Vec::new(),
            memories: Vec::new(),
            quota: Vec::new(),
            segments: Vec::new(),
            cache: DenseMap::new(),
            owners: DenseMap::new(),
            groups: DenseMap::new(),
            copies: DenseMap::new(),
            responses: DenseMap::new(),
            sessions: DenseMap::new(),
            trial: DenseMap::new(),
            numbers: DenseMap::new(),
            limits,
            now: 0,
            completions: FifoQueue::new(),
            started: FifoQueue::new(),
            stopped: FifoQueue::new(),
            holds: DenseMap::new(),
            lends: DenseMap::new(),
            imports: DenseMap::new(),
            imported_sources: DenseMap::new(),
            imported_by_block: DenseMap::new(),
            next_block_uid: 1,
            borrows: DenseMap::new(),
            spans: FifoQueue::new(),
            responses_out: FifoQueue::new(),
            traces: DenseMap::new(),
            ledgers: DenseMap::new(),
            dirty_ledgers: DenseMap::new(),
            placing: DenseMap::new(),
            places: DenseMap::new(),
            next_set: 0,
            dual_borrowed: Vec::new(),
            mapped: DenseMap::new(),
            unpublished: DenseMap::new(),
            asked: FifoQueue::new(),
            active_maintenance: None,
            pending_maintenance: FifoQueue::new(),
            ghost_held: Ghost(held_empty()),
            ghost_priv: Ghost(held_empty()),
            ghost_commit: Ghost(held_empty()),
            ghost_closing: Ghost(None),
        };
        proof {
            // An empty pool has no cache entries, so no device copy to check.
            reveal(pins_visible_wf);
            reveal(fills_visible_wf);
            reveal(imported_sources_wf);
            reveal(imported_by_block_wf);
            reveal(pending_maintenance_wf);
            reveal(dirty_ledgers_wf);
            reveal(immutable_partners_wf);
            res.lemma_new_refines_spec_safety();
        }
        res
    }

    /// Bounds every task that starts from now on by `transfer_ns` and `put_ns` in nanoseconds.
    pub fn set_deadlines_ns(&mut self, transfer_ns: u64, put_ns: u64)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            keeps_held(*old(self), *final(self)),
            keeps_outputs(*old(self), *final(self)),
            final(self).now_spec() == old(self).now_spec(),
            final(self).num_regions_spec() == old(self).num_regions_spec(),
            final(self).spec_view() == old(self).spec_view(),
    {
        self.limits = (transfer_ns, put_ns);
    }

    /// Whether deferred work waits for a group's `completed` word.
    pub fn deferred(&self) -> bool
        requires
            self.inv(),
    {
        let mut i: usize = 0;
        while i < self.groups.len()
            invariant
                self.inv(),
                0 <= i <= self.groups.keys_spec().len(),
            decreases self.groups.keys_spec().len() - i,
        {
            if self.groups.val_at(i).deferred.len() > 0 {
                return true;
            }
            i = i + 1;
        }
        false
    }

    /// The host's monotonic clock as last told, in nanoseconds.
    pub fn now(&self) -> (res: u64)
        ensures
            res == self.now_spec(),
    {
        self.now
    }


}

} // verus!

impl BufferPool {
    /// Bounds every task that starts from now on by the `transfer` and `put` deadlines; a task
    /// that is already running keeps its deadline.
    pub fn set_deadlines(&mut self, transfer: Duration, put: Duration) {
        let transfer_ns = u64::try_from(transfer.as_nanos()).unwrap_or(u64::MAX);
        let put_ns = u64::try_from(put.as_nanos()).unwrap_or(u64::MAX);
        self.set_deadlines_ns(transfer_ns, put_ns);
    }
}

#[cfg(test)]
mod tests;

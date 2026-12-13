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
mod handoffs;
mod holds;
mod image;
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
#[cfg(verus_keep_ghost)]
pub mod refinement;
mod region;
mod sessions;
mod settle;
pub mod spec;
mod state;
mod swap;
mod take;
mod tasks;
mod topology;
mod types;
mod util;
mod workload;

pub use arena::{Allocate, Migrate, Move};
pub use machine::{Input, Output, PoolView, SpanEvent};
pub use pages::Reply;
pub use sessions::Reserved;

use vstd::prelude::*;

#[cfg(verus_keep_ghost)]
use crate::collections::DenseMap;
#[cfg(verus_keep_ghost)]
use crate::key::Key;
#[cfg(verus_keep_ghost)]
use crate::storage::{GroupId, OwnerId, RequestId};

/// A kind of block, as a session states it in its layout; the pool keeps
/// its host region by the pool's number of that region.
pub use crate::storage::Class;

pub use image::{FORMATS, Snapshot};
pub use lends::{ImportWork, LentBlocks, LentRead, NamedPage, REVOKING, Revoke, Revoked, TRANSFERRED};
pub use state::{
    TailReclaimEntry, allows_switch_reclaim_bound, reclaimable_tail_order, safe_reclaim_bound,
};
pub use types::{ClientId, Memories, QueueId, Validity};

#[cfg(verus_keep_ghost)]
pub(crate) use invariants::*;
pub(crate) use invariants::{ReadSets, sync_immutable_partners};
#[cfg(verus_keep_ghost)]
pub use invariants::{
    borrow_released_frame, borrower_gone_frame, borrows_preserved, borrows_unchanged_frame,
    live_copies_preserved,
};
#[cfg(verus_keep_ghost)]
pub(crate) use proofs::*;
pub(crate) use types::{
    Block, BlockId, Copy, Deadline, Deferred, Encoding, Entry, Group, Held, ImportSourceKey,
    LEDGER_MUTABLE, LEDGER_SHARED, LedgerId, MUTABLE_LEDGER_FIRST_ID, Owner, Taken, Target,
    table_get, table_insert, table_remove,
};
#[cfg(verus_keep_ghost)]
pub(crate) use types::{table_has_pos, table_lookup_spec, table_sorted};

use blocks::BlockStore;
use handoffs::Handoffs;
use outbox::Outbox;
use pages::Paging;
use topology::Topology;
use workload::Workload;

verus! {

/// The buffer pool of one deployment on one host.
pub struct BufferPool {
    /// Block arena, free-list, monotonic block identity, shared key cache, and host-copy holds.
    pub(crate) store: BlockStore,
    /// Regions, memory spaces, quotas, segment tables, sessions, classes, and trial state.
    pub(crate) topology: Topology,
    /// Active owners, groups, queue numbering, in-flight copies, responses, clock, and maintenance.
    pub(crate) workload: Workload,
    /// Cross-session/cross-host lends, imports, import-dedup indices, borrows, and traces.
    pub(crate) handoffs: Handoffs,
    /// Arena ledgers, dirty-ledger set, in-flight placements, place ownership, and publish retries.
    pub(crate) paging: Paging,
    /// Outbound FIFO queues for completions, task starts/stops, spans, ledger tokens, and replies.
    pub(crate) outbox: Outbox,
    /// Derived O(1) read-set refcount indices and held-move-end recheck gate (rebuilt on restore).
    pub(crate) read_sets: ReadSets,
    /// Zero-cost ghost ledger of block references temporarily held in local variables during
    /// multi-step transitions (always empty at public boundaries, enforced by [`Self::safe_inv`]).
    pub(crate) _ghost_held: Ghost<spec_fn(BlockId) -> nat>,
    /// Zero-cost ghost ledger of in-flight private destination ownership (freshly allocated blocks
    /// or popped private copy targets; always empty at public boundaries).
    pub(crate) _ghost_priv: Ghost<spec_fn(BlockId) -> nat>,
    /// Zero-cost ghost ledger of in-flight waiting `Deferred::Commit` tokens (always empty at
    /// public boundaries).
    pub(crate) _ghost_commit: Ghost<spec_fn(BlockId) -> nat>,
    /// Zero-cost ghost marker naming the session currently being torn down between group removal
    /// and owner removal inside `close` (always `None` at public boundaries).
    pub(crate) _ghost_closing: Ghost<Option<ClientId>>,
}

impl BufferPool {
    /// Spec accessor for the host monotonic clock (`self.workload.now`).
    pub open(crate) spec fn now_spec(&self) -> u64 {
        self.workload.now
    }

    /// Spec accessor for the per-client session epochs (`self.topology.sessions`).
    pub open(crate) spec fn sessions_spec(&self) -> DenseMap<ClientId, u64> {
        self.topology.sessions
    }

    /// Spec accessor for the number of regions (`self.topology.regions@.len()`).
    pub open(crate) spec fn num_regions_spec(&self) -> nat {
        self.topology.regions@.len()
    }

    /// Spec predicate for concrete P8 fill-copy disjointness across all in-flight copies.
    pub closed spec fn fill_copies_disjoint_spec(&self) -> bool {
        copies_fill_disjoint(self.workload.copies.map_view())
    }

    /// Spec predicate for strictly ascending owner block tables (`table_sorted`).
    pub closed spec fn owner_tables_sorted_spec(&self) -> bool {
        owner_tables_wf(self.workload.owners.map_view())
    }

    /// Spec predicate: `epoch` is not on trial if present in `self.topology.trial`.
    pub closed spec fn trial_cleared_spec(&self, epoch: u64) -> bool {
        self.topology.trial.dom_spec().contains(epoch) ==> !self.topology.trial.map_view()[epoch]
    }

    /// Spec predicate: no device or host cache copy retains `Some(epoch)` as its trial maker (P5).
    pub closed spec fn cache_clears_epoch_spec(&self, epoch: u64) -> bool {
        forall|k: Key|
            #![trigger self.store.cache.map_view()[k]]
            self.store.cache.dom_spec().contains(k) ==> {
                let e = self.store.cache.map_view()[k];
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
        &&& self.topology.wf()
        &&& self.store.wf(self.topology.regions@)
        &&& self.workload.wf()
        &&& self.handoffs.wf()
        &&& self.paging.wf()
        &&& self.outbox.wf()
        &&& immutable_partners_wf(self.topology.regions@, self.workload.groups.vals_spec())
    }

    /// Exact 8-table principal reference count for `bid`.
    pub open(crate) spec fn principal_refs(&self, bid: BlockId) -> nat {
        principal_refs_fields(
            self.store.cache.vals_spec(),
            self.workload.owners.vals_spec(),
            self.workload.groups.vals_spec(),
            self.store.holds.vals_spec(),
            self.handoffs.borrows.vals_spec(),
            self.paging.placing.vals_spec(),
            self.workload.copies.vals_spec(),
            self.handoffs.imported_sources.vals_spec(),
            bid,
        )
    }

    /// Exact 8-table reference-count balance across every `BlockId` (including in-flight
    /// temporary references tracked in `ghost_held`).
    pub open(crate) spec fn refs_balanced(&self) -> bool {
        refs_balanced_fields(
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
        )
    }

    /// Concrete P1 (Isolation) and P2 (Integrity) role exclusivity, cache entry well-formedness,
    /// deferred commit isolation, slot-copy uniqueness, fill-copy cache targeting, and memory bounds.
    pub open(crate) spec fn roles_inv(&self) -> bool {
        &&& roles_ok_fields(
            self.store.cache.vals_spec(),
            self.workload.owners.vals_spec(),
            self.workload.groups.vals_spec(),
            self.store.holds.vals_spec(),
            self.workload.copies.vals_spec(),
            self.handoffs.imported_sources.vals_spec(),
            self._ghost_held@,
            self._ghost_priv@,
            self._ghost_commit@,
        )
        &&& cache_entries_wf(self.store.cache.vals_spec(), self.store.blocks@)
        &&& deferred_commits_wf(
            self.workload.groups.vals_spec(),
            self.workload.owners.vals_spec(),
            self.workload.owners.map_view(),
            self.store.blocks@,
        )
        &&& slot_copies_wf(self.workload.copies.map_view(), self.workload.owners.map_view())
        &&& fill_copies_cache_wf(self.workload.copies.vals_spec(), self.store.cache.vals_spec())
        &&& owners_priv_valid_wf(self.workload.owners.vals_spec(), self.store.blocks@)
        &&& copies_valid_mem_wf(self.workload.copies.vals_spec(), self.store.blocks@)
        &&& memories_indices_wf(self.workload.groups.vals_spec(), self.topology.regions@)
        &&& sessions_meta_wf(
            self.topology.sessions.map_view(),
            self.topology.trial.map_view(),
            self.workload.groups.map_view(),
            self.workload.owners.map_view(),
            self.workload.copies.map_view(),
            self.handoffs.imports.dom_spec(),
            self._ghost_closing@,
        )
        &&& pins_visible_wf(self.workload.owners.map_view(), self.store.cache.map_view(), self.topology.sessions.map_view())
        &&& fills_visible_wf(self.workload.copies.map_view(), self.store.cache.map_view(), self.topology.sessions.map_view())
        &&& imported_sources_wf(
            self.handoffs.imported_sources.keys_spec(),
            self.handoffs.imported_sources.vals_spec(),
            self.store.blocks@,
            self.workload.owners.map_view(),
            self.topology.sessions.map_view(),
        )
        &&& host_blocks_lent_wf(
            self.workload.owners.map_view(),
            self.handoffs.lends.dom_spec(),
            self.store.blocks@,
            self.topology.regions@,
        )
        &&& lends::transfers_held(
            self.handoffs.transfers,
            self.handoffs.borrows,
            self.topology.sessions,
        )
    }

    /// No session is part-way through `close` (between the removal of its groups and of its
    /// owners); holds at every public boundary, as part of [`Self::safe_inv`].
    pub open(crate) spec fn closing_idle(&self) -> bool {
        self._ghost_closing@ is None
    }

    /// No open session belongs to engine epoch `epoch`.
    pub open(crate) spec fn epoch_unopened(&self, epoch: u64) -> bool {
        forall|c: ClientId|
            #[trigger] self.topology.sessions.dom_spec().contains(c) ==> self.topology.sessions.map_view()[c] != epoch
    }

    /// Soundness of the O(1) read-set refcount indices, held-move-end recheck gate, and unheld
    /// imported-source index ([`ReadSets`]).
    pub open(crate) spec fn read_sets_inv(&self) -> bool {
        read_sets_inv_fields(
            self.store.blocks,
            self.workload.copies,
            self.handoffs.borrows,
            self.paging.held_ends,
            self.paging.ledgers,
            self.handoffs.imported_sources,
            self.read_sets,
        )
    }

    /// Core verified inductive invariant of [`BufferPool`]: structural well-formedness, exact
    /// 8-table refcount balance, full region unit coverage (`free ∪ held == member`), and P1/P2
    /// role isolation and integrity.
    pub open(crate) spec fn inv(&self) -> bool {
        &&& self.struct_inv()
        &&& self.refs_balanced()
        &&& regions_covered(self.topology.regions@, self.store.blocks@)
        &&& self.roles_inv()
        &&& extents_unheld_sound(
            self.paging.ledgers.map_view(),
            self.paging.places.map_view(),
            self.store.blocks@,
            self.store.cache.vals_spec(),
            self.handoffs.imported_by_block.dom_spec(),
        )
        &&& self.read_sets_inv()
    }

    /// Quiescent public safety invariant enforced across every external [`BufferPool`] and
    /// [`crate::Machine`] boundary: `self.inv()` with zero unattached in-flight ghost tokens
    /// and no session mid-teardown (so every live owner belongs to a live group).
    pub open(crate) spec fn safe_inv(&self) -> bool {
        &&& self.inv()
        &&& self.closing_idle()
        &&& ghost_held_empty_map(self._ghost_held@)
        &&& ghost_held_empty_map(self._ghost_priv@)
        &&& ghost_held_empty_map(self._ghost_commit@)
    }

    /// Helper lemma: any `bid` with `principal_refs(bid) + held_at(ghost_held, bid) > 0` is a live
    /// arena block.
    pub(crate) proof fn lemma_held_is_live(&self, bid: BlockId)
        requires
            self.refs_balanced(),
            self.principal_refs(bid) + held_at(self._ghost_held@, bid) > 0,
        ensures
            (bid as int) < self.store.blocks@.len(),
            self.store.blocks@[bid as int].is_some(),
            self.store.blocks@[bid as int].unwrap().refs > 0,
    {
        assert(block_refs_ok_fields(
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
            bid,
        ));
    }

    /// Concrete safety properties (P3 conservation/disjointness + P7 region capacity identity).
    pub open(crate) spec fn concrete_safety(&self) -> bool {
        &&& forall|r: int| 0 <= r < self.topology.regions@.len() ==> {
            let reg = #[trigger] self.topology.regions@[r];
            &&& reg.free_units_spec() <= reg.units_spec()
            &&& reg.free_set().disjoint(reg.outside_set())
        }
        &&& blocks_disjoint(self.store.blocks@)
        &&& forall|bid: int, k: int|
            0 <= bid < self.store.blocks@.len()
                && self.store.blocks@[bid].is_some()
                && 0 <= k < self.store.blocks@[bid].unwrap().runs@.len()
            ==> {
                let run = #[trigger] self.store.blocks@[bid].unwrap().runs@[k];
                &&& (run.region as int) < self.topology.regions@.len()
                &&& self.topology.regions@[run.region as int].free_set().disjoint(run.unit_set())
                &&& self.topology.regions@[run.region as int].outside_set().disjoint(run.unit_set())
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
            store: BlockStore::new(),
            topology: Topology::new(),
            workload: Workload::new(limits),
            handoffs: Handoffs::new(),
            paging: Paging::new(),
            outbox: Outbox::new(),
            read_sets: ReadSets::new(),
            _ghost_held: Ghost(held_empty()),
            _ghost_priv: Ghost(held_empty()),
            _ghost_commit: Ghost(held_empty()),
            _ghost_closing: Ghost(None),
        };
        proof {
            // An empty pool has no cache entries, so no device copy to check.
            reveal(pins_visible_wf);
            reveal(fills_visible_wf);
            reveal(imported_sources_wf);
            reveal(imported_by_block_wf);
            reveal(host_blocks_lent_wf);
            reveal(pending_maintenance_wf);
            reveal(dirty_ledgers_wf);
            reveal(immutable_partners_wf);
            reveal(trial_keys_wf);
            reveal(non_paged_keys_wf);
            reveal(free_blocks_wf);
            reveal(extents_unheld_sound);
            // No lend is transferred yet.
            lends::lemma_transfers_wf_empty(res.handoffs.borrows.dom_spec(), res.topology.sessions.dom_spec());
            lends::lemma_transfers_held(res.handoffs.transfers, res.handoffs.borrows, res.topology.sessions);
            assert(res.handoffs.transfers@ =~= Seq::empty());
            reveal(read_sets_inv_fields);
            reveal(read_set_map_pos);
            reveal(read_sets_sound);
            reveal(held_ends_sound);
            reveal(unheld_imported_sound);
            res.lemma_new_refines_spec_safety();
        }
        res
    }

    /// Bounds every task that starts from now on by `transfer_ns` and `put_ns` in nanoseconds.
    pub(crate) fn set_deadlines_ns(&mut self, transfer_ns: u64, put_ns: u64)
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
        self.workload.limits = (transfer_ns, put_ns);
    }

    /// Whether deferred work waits for a group's `completed` word.
    #[cfg(any(verus_keep_ghost, test, feature = "verification"))]
    pub fn deferred(&self) -> bool
        requires
            self.inv(),
    {
        self.workload.has_deferred()
    }

    /// The host's monotonic clock as last told, in nanoseconds.
    pub fn now(&self) -> (res: u64)
        ensures
            res == self.now_spec(),
    {
        self.workload.now
    }


}

} // verus!

#[cfg(test)]
mod tests;

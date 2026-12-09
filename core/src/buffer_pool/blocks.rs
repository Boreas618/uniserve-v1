//! Arena block storage readers, mutators, allocation, and reference-counted reclamation.

use vstd::prelude::*;

#[cfg(verus_keep_ghost)]
use crate::collections::{
    lemma_seq_sum_at, lemma_seq_sum_ext, lemma_seq_sum_remove, lemma_seq_sum_update, seq_sum,
};
use crate::key::Key;
use crate::storage::Page;

use super::BufferPool;
use super::arena;
#[cfg(verus_keep_ghost)]
use super::image::{blocks_state, same_state};
#[cfg(verus_keep_ghost)]
use super::invariants::*;
use super::pages::PageTable;
#[cfg(verus_keep_ghost)]
use super::proofs::*;
use super::region::Run;
use super::types::*;
use super::util;
use super::util::sat_add_u32;

verus! {

impl BufferPool {
    // -------------------------------------------------------------------------
    // Arena readers & mutators
    // -------------------------------------------------------------------------

    pub(crate) fn block_refs(&self, id: BlockId) -> (res: u32)
        ensures
            res == if (id as int) < self.blocks@.len() {
                match self.blocks@[id as int] {
                    Some(b) => b.refs,
                    None => 0u32,
                }
            } else {
                0u32
            },
    {
        if id < self.blocks.len() {
            match &self.blocks[id] {
                Some(b) => b.refs,
                None => 0,
            }
        } else {
            0
        }
    }

    /// Spec form of [`Self::block_region`].
    pub(crate) open spec fn block_region_spec(&self, id: BlockId) -> u8 {
        if (id as int) < self.blocks@.len() {
            match self.blocks@[id as int] {
                Some(b) => b.region_spec(),
                None => 0,
            }
        } else {
            0
        }
    }

    pub(crate) fn block_region(&self, id: BlockId) -> (res: u8)
        ensures
            res == self.block_region_spec(id),
    {
        if id < self.blocks.len() {
            match &self.blocks[id] {
                Some(b) => b.region(),
                None => 0,
            }
        } else {
            0
        }
    }

    /// The representation a block's bytes hold ([`Block::encoding`]); zero for no live block.
    pub(crate) fn block_encoding(&self, id: BlockId) -> Encoding {
        if id < self.blocks.len() {
            match &self.blocks[id] {
                Some(b) => b.encoding,
                None => ([0u8; 32], [0u8; 32]),
            }
        } else {
            ([0u8; 32], [0u8; 32])
        }
    }

    /// The key a block is cached under ([`Block::cached`]); `None` for no live block, or one no
    /// cache entry holds.
    pub(crate) fn block_key(&self, id: BlockId) -> Option<Key> {
        if id < self.blocks.len() {
            match &self.blocks[id] {
                Some(b) => b.cached,
                None => None,
            }
        } else {
            None
        }
    }

    /// Whether a block holds pages of an arena: a block of a context class.
    pub(crate) fn block_paged(&self, id: BlockId) -> bool {
        if id < self.blocks.len() {
            match &self.blocks[id] {
                Some(b) => b.paged.is_some(),
                None => false,
            }
        } else {
            false
        }
    }

    /// The ledger whose arenas hold a paged block's pages, by its name in the pool, and the
    /// page set the ledger knows the block by.
    pub(crate) fn block_page_set(&self, id: BlockId) -> Option<(LedgerId, usize)> {
        if id < self.blocks.len() {
            match &self.blocks[id] {
                Some(b) => match &b.paged {
                    Some(paged) => Some(((paged.ledger, paged.tag), paged.set)),
                    None => None,
                },
                None => None,
            }
        } else {
            None
        }
    }

    /// Whether a page of block `id` is in a move another queue pair's workers carry out than
    /// `queue`'s: only the carrier's tables are repointed at its end, so `queue` may neither pin
    /// nor copy the block until the move ended.
    pub(crate) fn moved_elsewhere(&self, queue: QueueId, id: BlockId) -> bool
        requires
            self.inv(),
    {
        match self.block_page_set(id) {
            Some((ledger, set)) => match self.ledger_find(ledger) {
                Some(lidx) => self.ledgers.val_at(lidx).isolated(set, queue),
                None => false,
            },
            None => false,
        }
    }

    /// The tables, or a copy, of queue pair `queue` name the pages of block `id` (a pin of its
    /// key, or a clone that reads it): when the block is paged and `queue` does not hold its
    /// ledger's lease, `queue` names its page set, which fixes it until `queue`'s session closes
    /// ([`arena::Input::Pin`]).
    pub(crate) fn pin_pages(&mut self, queue: QueueId, id: BlockId)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            held_eq(final(self).ghost_held@, old(self).ghost_held@),
            held_eq(final(self).ghost_priv@, old(self).ghost_priv@),
            final(self).ghost_commit@ == old(self).ghost_commit@,
            keeps_outputs(*old(self), *final(self)),
            final(self).now == old(self).now,
            final(self).regions@.len() == old(self).regions@.len(),
            final(self).sessions == old(self).sessions,
            final(self).imports.dom_spec().subset_of(old(self).imports.dom_spec()),
            final(self).copies.dom_spec().subset_of(old(self).copies.dom_spec()),
    {
        if let Some((ledger, set)) = self.block_page_set(id) {
            let effects = self.ledger_take(ledger, arena::Input::Pin { queue, block: set });
            self.apply(effects);
        }
    }

    pub(crate) fn block_units(&self, id: BlockId) -> u32 {
        if id < self.blocks.len() {
            match &self.blocks[id] {
                Some(b) => b.units(),
                None => 0,
            }
        } else {
            0
        }
    }

    /// Spec form of [`Self::block_valid`].
    pub(crate) open spec fn block_valid_spec(&self, id: BlockId) -> Validity {
        if (id as int) < self.blocks@.len() {
            match self.blocks@[id as int] {
                Some(b) => b.valid,
                None => Validity::NOWHERE,
            }
        } else {
            Validity::NOWHERE
        }
    }

    pub(crate) fn block_valid(&self, id: BlockId) -> (res: Validity)
        ensures
            res == self.block_valid_spec(id),
    {
        if id < self.blocks.len() {
            match &self.blocks[id] {
                Some(b) => b.valid,
                None => Validity::NOWHERE,
            }
        } else {
            Validity::NOWHERE
        }
    }

    /// Whether block `id` is live and committed ([`Block::committed`]).
    pub(crate) fn block_committed(&self, id: BlockId) -> (res: bool)
        ensures
            res == ((id as int) < self.blocks@.len() && self.blocks@[id as int].is_some()
                && self.blocks@[id as int].unwrap().committed),
    {
        if id < self.blocks.len() {
            match &self.blocks[id] {
                Some(b) => b.committed,
                None => false,
            }
        } else {
            false
        }
    }

    pub(crate) fn block_cached(&self, id: BlockId) -> Option<Key> {
        if id < self.blocks.len() {
            match &self.blocks[id] {
                Some(b) => b.cached,
                None => None,
            }
        } else {
            None
        }
    }

    pub(crate) fn block_owned(&self, id: BlockId) -> u32 {
        if id < self.blocks.len() {
            match &self.blocks[id] {
                Some(b) => b.owned,
                None => 0,
            }
        } else {
            0
        }
    }

    pub(crate) fn block_class(&self, id: BlockId) -> Option<u8> {
        if id < self.blocks.len() {
            match &self.blocks[id] {
                Some(b) => b.class,
                None => None,
            }
        } else {
            None
        }
    }

    /// The place of a run of units of its region, as the queue pairs state places: the region's
    /// number as the arena's, in the bytes of one rank's part of its units.
    pub(crate) fn run_page(&self, run: Run) -> Page {
        let part = if (run.region() as usize) < self.regions.len() {
            self.regions[run.region() as usize].part_bytes
        } else {
            0
        };
        Page {
            arena: run.region() as u32,
            offset: util::sat_mul_u64(run.first() as u64, part),
            bytes: util::sat_mul_u64(run.count() as u64, part),
        }
    }

    /// A block's places, as the queue pairs state them: a paged block's pages that lie in its
    /// arena, then its runs, which a crossing into a group of another memory takes in a region
    /// that group receives the class in; a block of a region its runs.
    pub(crate) fn block_stated(&self, id: BlockId) -> Vec<Page> {
        let mut out: Vec<Page> = Vec::new();
        if id >= self.blocks.len() {
            return out;
        }
        if let Some(b) = &self.blocks[id] {
            if let Some(paged) = &b.paged {
                let mut i: usize = 0;
                while i < paged.pages.len()
                    invariant
                        0 <= i <= paged.pages@.len(),
                    decreases paged.pages@.len() - i,
                {
                    if let crate::storage::Location::Page(p) = paged.pages[i] {
                        out.push(p);
                    }
                    i = i + 1;
                }
            }
            let mut i: usize = 0;
            while i < b.runs.len()
                invariant
                    0 <= i <= b.runs@.len(),
                decreases b.runs@.len() - i,
            {
                out.push(self.run_page(b.runs[i]));
                i = i + 1;
            }
        }
        out
    }

    pub(crate) fn block_regions(&self, id: BlockId) -> Vec<u8> {
        if id < self.blocks.len() {
            match &self.blocks[id] {
                Some(b) => b.regions(),
                None => Vec::new(),
            }
        } else {
            Vec::new()
        }
    }

    /// Whether a block can be committed under a key: a block of a region holds one run, a paged
    /// block its placed pages and no run a crossing added.
    pub(crate) fn block_committable(&self, id: BlockId) -> (res: bool)
        ensures
            res ==> (id as int) < self.blocks@.len()
                && self.blocks@[id as int].is_some()
                && self.blocks@[id as int].unwrap().has_storage_spec(),
    {
        if id < self.blocks.len() {
            match &self.blocks[id] {
                Some(b) => match &b.paged {
                    Some(paged) => b.runs.len() == 0 && paged.pages.len() > 0,
                    None => b.runs.len() == 1,
                },
                None => false,
            }
        } else {
            false
        }
    }

    pub(crate) fn block_single_run(&self, id: BlockId) -> Option<Page> {
        if id < self.blocks.len() {
            match &self.blocks[id] {
                Some(b) if b.runs.len() == 1 => Some(self.run_page(b.runs[0])),
                _ => None,
            }
        } else {
            None
        }
    }

    /// Increments the reference count of a live arena block (saturating at `u32::MAX`).
    pub(crate) fn retain_block(&mut self, id: BlockId)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            keeps_outputs(*old(self), *final(self)),
            final(self).now == old(self).now,
            final(self).regions@ == old(self).regions@,
            final(self).groups == old(self).groups,
            final(self).cache == old(self).cache,
            final(self).owners == old(self).owners,
            final(self).copies == old(self).copies,
            final(self).sessions == old(self).sessions,
            final(self).imports == old(self).imports,
            final(self).imported_sources == old(self).imported_sources,
            final(self).ghost_priv@ == old(self).ghost_priv@,
            final(self).ghost_commit@ == old(self).ghost_commit@,
            final(self).blocks@.len() == old(self).blocks@.len(),
            forall|b: int| 0 <= b < final(self).blocks@.len() ==> {
                &&& final(self).blocks@[b].is_some() == old(self).blocks@[b].is_some()
                &&& (old(self).blocks@[b].is_some() ==> {
                    &&& final(self).blocks@[b].unwrap().valid == old(self).blocks@[b].unwrap().valid
                    &&& final(self).blocks@[b].unwrap().runs@ == old(self).blocks@[b].unwrap().runs@
                    &&& final(self).blocks@[b].unwrap().paged == old(self).blocks@[b].unwrap().paged
                })
            },
            ((id as int) < old(self).blocks@.len() && old(self).blocks@[id as int].is_some())
                ==> held_eq(final(self).ghost_held@, held_inc(old(self).ghost_held@, id, 1)),
            !((id as int) < old(self).blocks@.len() && old(self).blocks@[id as int].is_some())
                ==> final(self).ghost_held@ == old(self).ghost_held@,
    {
        if id < self.blocks.len() {
            let ghost pre_blocks = self.blocks@;
            let ghost pre_gh = self.ghost_held@;
            let mut slot = self.blocks[id].take();
            let ghost mut retained = false;
            if let Some(mut b) = slot {
                b.refs = sat_add_u32(b.refs, 1);
                slot = Some(b);
                proof {
                    retained = true;
                }
            }
            self.blocks.set(id, slot);
            proof {
                if retained {
                    lemma_regions_covered_same_runs(self.regions@, pre_blocks, self.blocks@);
                    self.ghost_held = Ghost(held_inc(pre_gh, id, 1));
                    assert forall|bid: BlockId| #[trigger] block_refs_ok_fields(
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
                    ) by {
                        assert(block_refs_ok_fields(
                            pre_blocks,
                            pre_gh,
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
                    };
                    assert forall|b: BlockId| #[trigger] held_at(self.ghost_priv@, b) <= held_at(self.ghost_held@, b)
                        && held_at(self.ghost_commit@, b) <= held_at(self.ghost_held@, b)
                    by {
                        assert(block_roles_ok_fields(
                            self.cache.vals_spec(),
                            self.owners.vals_spec(),
                            self.groups.vals_spec(),
                            self.holds.vals_spec(),
                            self.copies.vals_spec(),
                            self.imported_sources.vals_spec(),
                            pre_gh,
                            self.ghost_priv@,
                            self.ghost_commit@,
                            b,
                        ));
                    };
                    lemma_roles_ok_ghost_held_monotone(
                        self.cache.vals_spec(),
                        self.owners.vals_spec(),
                        self.groups.vals_spec(),
                        self.holds.vals_spec(),
                        self.copies.vals_spec(),
                        self.imported_sources.vals_spec(),
                        pre_gh,
                        self.ghost_held@,
                        self.ghost_priv@,
                        self.ghost_commit@,
                    );
                    lemma_blocks_meta_preserves_roles_inv(
                        pre_blocks,
                        self.blocks@,
                        self.cache.vals_spec(),
                        self.owners.vals_spec(),
                        self.owners.map_view(),
                        self.groups.vals_spec(),
                        self.copies.vals_spec(),
                    );
                    lemma_blocks_meta_preserves_imported_sources(
                        pre_blocks,
                        self.blocks@,
                        self.imported_sources.keys_spec(),
                        self.imported_sources.vals_spec(),
                        self.owners.map_view(),
                        self.sessions.map_view(),
                    );
                } else {
                    assert(self.blocks@ =~= pre_blocks);
                }
            }
        }
    }

    /// Increments `owned` of a live arena block.
    pub(crate) fn own_block(&mut self, id: BlockId)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self).ghost_held@ == old(self).ghost_held@,
            final(self).ghost_priv@ == old(self).ghost_priv@,
            final(self).ghost_commit@ == old(self).ghost_commit@,
            keeps_outputs(*old(self), *final(self)),
            final(self).now == old(self).now,
            final(self).regions@ == old(self).regions@,
            final(self).groups == old(self).groups,
            final(self).owners == old(self).owners,
            final(self).cache == old(self).cache,
            final(self).holds == old(self).holds,
            final(self).borrows == old(self).borrows,
            final(self).placing == old(self).placing,
            final(self).copies == old(self).copies,
            final(self).sessions == old(self).sessions,
            final(self).imports == old(self).imports,
            final(self).imported_sources == old(self).imported_sources,
            final(self).blocks@.len() == old(self).blocks@.len(),
            forall|b: int| 0 <= b < final(self).blocks@.len() ==> {
                &&& final(self).blocks@[b].is_some() == old(self).blocks@[b].is_some()
                &&& (old(self).blocks@[b].is_some() ==> {
                    &&& final(self).blocks@[b].unwrap().valid == old(self).blocks@[b].unwrap().valid
                    &&& final(self).blocks@[b].unwrap().runs@ == old(self).blocks@[b].unwrap().runs@
                    &&& final(self).blocks@[b].unwrap().paged == old(self).blocks@[b].unwrap().paged
                })
            },
    {
        if id < self.blocks.len() {
            let ghost pre_blocks = self.blocks@;
            let mut slot = self.blocks[id].take();
            if let Some(mut b) = slot {
                b.owned = sat_add_u32(b.owned, 1);
                slot = Some(b);
            }
            self.blocks.set(id, slot);
            proof {
                lemma_regions_covered_same_runs(self.regions@, pre_blocks, self.blocks@);
                assert forall|bid: BlockId| #[trigger] block_refs_ok_fields(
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
                ) by {
                    assert(block_refs_ok_fields(
                        pre_blocks,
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
                };
                lemma_blocks_meta_preserves_roles_inv(
                    pre_blocks,
                    self.blocks@,
                    self.cache.vals_spec(),
                    self.owners.vals_spec(),
                    self.owners.map_view(),
                    self.groups.vals_spec(),
                    self.copies.vals_spec(),
                );
                lemma_blocks_meta_preserves_imported_sources(
                    pre_blocks,
                    self.blocks@,
                    self.imported_sources.keys_spec(),
                    self.imported_sources.vals_spec(),
                    self.owners.map_view(),
                    self.sessions.map_view(),
                );
            }
        }
    }

    /// Decrements `owned` of a live arena block (saturating at 0).
    pub(crate) fn disown_block(&mut self, id: BlockId)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self).ghost_held@ == old(self).ghost_held@,
            final(self).ghost_priv@ == old(self).ghost_priv@,
            final(self).ghost_commit@ == old(self).ghost_commit@,
            keeps_outputs(*old(self), *final(self)),
            final(self).now == old(self).now,
            final(self).regions@ == old(self).regions@,
            final(self).groups == old(self).groups,
            final(self).owners == old(self).owners,
            final(self).cache == old(self).cache,
            final(self).holds == old(self).holds,
            final(self).borrows == old(self).borrows,
            final(self).placing == old(self).placing,
            final(self).copies == old(self).copies,
            final(self).classes == old(self).classes,
            final(self).sessions == old(self).sessions,
            final(self).imports == old(self).imports,
            final(self).imported_sources == old(self).imported_sources,
            final(self).blocks@.len() == old(self).blocks@.len(),
            forall|b: int| 0 <= b < final(self).blocks@.len() ==> {
                &&& final(self).blocks@[b].is_some() == old(self).blocks@[b].is_some()
                &&& (old(self).blocks@[b].is_some() ==> {
                    &&& final(self).blocks@[b].unwrap().valid == old(self).blocks@[b].unwrap().valid
                    &&& final(self).blocks@[b].unwrap().runs@ == old(self).blocks@[b].unwrap().runs@
                    &&& final(self).blocks@[b].unwrap().paged == old(self).blocks@[b].unwrap().paged
                })
            },
    {
        if id < self.blocks.len() {
            let ghost pre_blocks = self.blocks@;
            let mut slot: Option<Block> = None;
            self.blocks.set_and_swap(id, &mut slot);
            if let Some(mut b) = slot {
                if b.owned > 0 {
                    b.owned = b.owned - 1;
                }
                slot = Some(b);
            }
            self.blocks.set(id, slot);
            proof {
                lemma_regions_covered_same_runs(self.regions@, pre_blocks, self.blocks@);
                assert forall|bid: BlockId| #[trigger] block_refs_ok_fields(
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
                ) by {
                    assert(block_refs_ok_fields(
                        pre_blocks,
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
                };
                lemma_blocks_meta_preserves_roles_inv(
                    pre_blocks,
                    self.blocks@,
                    self.cache.vals_spec(),
                    self.owners.vals_spec(),
                    self.owners.map_view(),
                    self.groups.vals_spec(),
                    self.copies.vals_spec(),
                );
                lemma_blocks_meta_preserves_imported_sources(
                    pre_blocks,
                    self.blocks@,
                    self.imported_sources.keys_spec(),
                    self.imported_sources.vals_spec(),
                    self.owners.map_view(),
                    self.sessions.map_view(),
                );
            }
        }
    }

    /// Updates `valid` of a live arena block (clearing validity is allowed only when the block
    /// is an uncached private in-flight write or a host-cached block).
    pub(crate) fn set_block_valid(&mut self, id: BlockId, valid: Validity)
        requires
            old(self).inv(),
            ((id as int) < old(self).blocks@.len()
                && old(self).blocks@[id as int].is_some()
                && old(self).blocks@[id as int].unwrap().valid.nonempty_spec()
                && !valid.nonempty_spec())
                ==> (held_at(old(self).ghost_priv@, id) >= 1
                    || seq_sum(old(self).cache.vals_spec(), f_entry_host_refs(id)) == 1),
        ensures
            final(self).sessions == old(self).sessions,
            final(self).inv(),
            final(self).ghost_held@ == old(self).ghost_held@,
            final(self).ghost_priv@ == old(self).ghost_priv@,
            final(self).ghost_commit@ == old(self).ghost_commit@,
            keeps_pending_commits(*old(self), *final(self)),
            keeps_outputs(*old(self), *final(self)),
            final(self).now == old(self).now,
            final(self).regions@ == old(self).regions@,
            final(self).groups == old(self).groups,
            final(self).owners == old(self).owners,
            final(self).cache == old(self).cache,
            final(self).holds == old(self).holds,
            final(self).borrows == old(self).borrows,
            final(self).placing == old(self).placing,
            final(self).copies == old(self).copies,
            final(self).imported_sources == old(self).imported_sources,
            final(self).blocks@.len() == old(self).blocks@.len(),
            forall|b: int| 0 <= b < final(self).blocks@.len() && b != id as int ==>
                final(self).blocks@[b] == old(self).blocks@[b],
            forall|b: int| 0 <= b < final(self).blocks@.len() ==> {
                &&& final(self).blocks@[b].is_some() == old(self).blocks@[b].is_some()
                &&& (old(self).blocks@[b].is_some() ==> {
                    &&& final(self).blocks@[b].unwrap().runs@ == old(self).blocks@[b].unwrap().runs@
                    &&& final(self).blocks@[b].unwrap().paged == old(self).blocks@[b].unwrap().paged
                })
            },
            ((id as int) < final(self).blocks@.len() && final(self).blocks@[id as int].is_some())
                ==> final(self).blocks@[id as int].unwrap().valid == valid,
    {
        if id < self.blocks.len() {
            let ghost pre_blocks = self.blocks@;
            let mut slot = self.blocks[id].take();
            if let Some(mut b) = slot {
                b.valid = valid;
                slot = Some(b);
            }
            self.blocks.set(id, slot);
            proof {
                lemma_regions_covered_same_runs(self.regions@, pre_blocks, self.blocks@);
                assert forall|bid: BlockId| #[trigger] block_refs_ok_fields(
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
                ) by {
                    assert(block_refs_ok_fields(
                        pre_blocks,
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
                };
                if valid.nonempty_spec()
                    || pre_blocks[id as int].is_none()
                    || !pre_blocks[id as int].unwrap().valid.nonempty_spec()
                {
                    lemma_blocks_meta_preserves_roles_inv(
                        pre_blocks,
                        self.blocks@,
                        self.cache.vals_spec(),
                        self.owners.vals_spec(),
                        self.owners.map_view(),
                        self.groups.vals_spec(),
                        self.copies.vals_spec(),
                    );
                    lemma_blocks_meta_preserves_imported_sources(
                        pre_blocks,
                        self.blocks@,
                        self.imported_sources.keys_spec(),
                        self.imported_sources.vals_spec(),
                        self.owners.map_view(),
                        self.sessions.map_view(),
                    );
                } else {
                    assert(block_roles_ok_fields(
                        self.cache.vals_spec(),
                        self.owners.vals_spec(),
                        self.groups.vals_spec(),
                        self.holds.vals_spec(),
                        self.copies.vals_spec(),
                        self.imported_sources.vals_spec(),
                        self.ghost_held@,
                        self.ghost_priv@,
                        self.ghost_commit@,
                        id,
                    ));
                    assert(cache_entries_wf(self.cache.vals_spec(), self.blocks@)) by {
                        assert forall|ci: int| 0 <= ci < self.cache.vals_spec().len() implies {
                            let dev = (#[trigger] self.cache.vals_spec()[ci]).device@;
                            &&& forall|d: int| 0 <= d < dev.len() ==> {
                                let bid = (#[trigger] dev[d]).0;
                                (bid as int) < self.blocks@.len()
                                    && self.blocks@[bid as int].is_some()
                                    && self.blocks@[bid as int].unwrap().valid.nonempty_spec()
                                    && self.blocks@[bid as int].unwrap().has_storage_spec()
                            }
                            &&& forall|d1: int, d2: int|
                                #![trigger dev[d1], dev[d2]]
                                0 <= d1 < d2 < dev.len() ==> {
                                    let b1 = dev[d1].0;
                                    let b2 = dev[d2].0;
                                    self.blocks@[b1 as int].unwrap().region_spec()
                                        != self.blocks@[b2 as int].unwrap().region_spec()
                                }
                        } by {
                            let dev = self.cache.vals_spec()[ci].device@;
                            assert forall|d: int| 0 <= d < dev.len() implies dev[d].0 != id by {
                                if dev[d].0 == id {
                                    lemma_seq_sum_at(dev, d, f_device_refs(id));
                                    lemma_seq_sum_at(self.cache.vals_spec(), ci, f_entry_device_refs(id));
                                }
                            };
                        };
                    };
                    assert(deferred_commits_wf(
                        self.groups.vals_spec(),
                        self.owners.vals_spec(),
                        self.owners.map_view(),
                        self.blocks@,
                    )) by {
                        assert forall|gi: int, di: int|
                            0 <= gi < self.groups.vals_spec().len()
                                && 0 <= di < (#[trigger] self.groups.vals_spec()[gi]).deferred@.len()
                        implies deferred_item_wf(
                            self.owners.vals_spec(),
                            self.owners.map_view(),
                            self.blocks@,
                            (#[trigger] self.groups.vals_spec()[gi].deferred@[di]).1,
                        ) by {
                            let d = self.groups.vals_spec()[gi].deferred@[di].1;
                            assert(deferred_item_wf(self.owners.vals_spec(), self.owners.map_view(), pre_blocks, d));
                            match d {
                                Deferred::Commit { block, .. } => {
                                    if block == id {
                                        lemma_seq_sum_at(
                                            self.groups.vals_spec()[gi].deferred@,
                                            di,
                                            f_deferred_pair_commit_refs(id),
                                        );
                                        lemma_seq_sum_at(
                                            self.groups.vals_spec(),
                                            gi,
                                            f_group_commit_refs(id),
                                        );
                                    }
                                }
                                _ => {}
                            }
                        };
                    };
                    assert(owners_priv_valid_wf(self.owners.vals_spec(), self.blocks@)) by {
                        assert forall|oi: int, cls: int, j: int|
                            0 <= oi < self.owners.vals_spec().len()
                                && 0 <= cls < (#[trigger] self.owners.vals_spec()[oi]).tables@.len()
                                && 0 <= j < (#[trigger] self.owners.vals_spec()[oi].tables@[cls])@.len()
                        implies match (#[trigger] self.owners.vals_spec()[oi].tables@[cls]@[j]).1 {
                            Held::Private(bid) => (bid as int) < self.blocks@.len()
                                && self.blocks@[bid as int].is_some()
                                && self.blocks@[bid as int].unwrap().valid.nonempty_spec(),
                            Held::Shared(_) => true,
                        } by {
                            match self.owners.vals_spec()[oi].tables@[cls]@[j].1 {
                                Held::Private(bid) => {
                                    if bid == id {
                                        lemma_seq_sum_at(
                                            self.owners.vals_spec()[oi].tables@[cls]@,
                                            j,
                                            f_held_priv_refs(id),
                                        );
                                        lemma_seq_sum_at(
                                            self.owners.vals_spec()[oi].tables@,
                                            cls,
                                            f_owner_table_priv_refs(id),
                                        );
                                        lemma_seq_sum_at(
                                            self.owners.vals_spec(),
                                            oi,
                                            f_owner_priv_refs(id),
                                        );
                                    }
                                }
                                Held::Shared(_) => {}
                            }
                        };
                    };
                    assert(copies_valid_mem_wf(self.copies.vals_spec(), self.blocks@)) by {
                        assert forall|ti: int, ci: int|
                            0 <= ti < self.copies.vals_spec().len()
                                && 0 <= ci < (#[trigger] self.copies.vals_spec()[ti])@.len()
                        implies {
                            let cp = (#[trigger] self.copies.vals_spec()[ti]@[ci]);
                            match cp.to {
                                Target::Owner { key, .. } => {
                                    &&& cp.memory.0 != 0
                                    &&& (key.is_some() && !cp.fill ==> (cp.write as int) < self.blocks@.len()
                                        && self.blocks@[cp.write as int].is_some()
                                        && self.blocks@[cp.write as int].unwrap().has_storage_spec())
                                }
                                Target::Import { .. } => {
                                    &&& (cp.write as int) < self.blocks@.len()
                                    && self.blocks@[cp.write as int].is_some()
                                    && self.blocks@[cp.write as int].unwrap().valid.nonempty_spec()
                                    && self.blocks@[cp.write as int].unwrap().has_storage_spec()
                                }
                                _ => true,
                            }
                        } by {
                            let cp = self.copies.vals_spec()[ti]@[ci];
                            match cp.to {
                                Target::Import { .. } => {
                                    if cp.write == id {
                                        assert(!cp.fill);
                                        lemma_seq_sum_at(
                                            self.copies.vals_spec()[ti]@,
                                            ci,
                                            f_copy_priv_write_refs(id),
                                        );
                                        lemma_seq_sum_at(
                                            self.copies.vals_spec(),
                                            ti,
                                            f_copy_list_priv_write_refs(id),
                                        );
                                    }
                                }
                                _ => {}
                            }
                        };
                    };
                    assert(imported_sources_wf(
                        self.imported_sources.keys_spec(),
                        self.imported_sources.vals_spec(),
                        self.blocks@,
                        self.owners.map_view(),
                        self.sessions.map_view(),
                    )) by {
                        reveal(imported_sources_wf);
                        self.imported_sources.lemma_wf_lens();
                        assert forall|i: int| 0 <= i < self.imported_sources.keys_spec().len() implies
                            imported_entry_wf(
                                #[trigger] self.imported_sources.keys_spec()[i],
                                self.imported_sources.vals_spec()[i],
                                self.blocks@,
                                self.owners.map_view(),
                                self.sessions.map_view(),
                            )
                        by {
                            let key = self.imported_sources.keys_spec()[i];
                            let bid = self.imported_sources.vals_spec()[i];
                            assert(imported_entry_wf(
                                key,
                                bid,
                                pre_blocks,
                                self.owners.map_view(),
                                self.sessions.map_view(),
                            ));
                            if bid == id {
                                lemma_seq_sum_at(self.imported_sources.vals_spec(), i, f_bid_count(id));
                            }
                            assert(bid != id);
                        };
                    };
                }
            }
        }
    }

    /// Updates `cached` of a live arena block (requires only `struct_inv` so `recount` may call it).
    pub(crate) fn set_block_cached(&mut self, id: BlockId, cached: Option<Key>)
        requires
            old(self).struct_inv(),
        ensures
            final(self).sessions == old(self).sessions,
            final(self).struct_inv(),
            old(self).refs_balanced() ==> final(self).refs_balanced(),
            regions_covered(old(self).regions@, old(self).blocks@)
                ==> regions_covered(final(self).regions@, final(self).blocks@),
            old(self).roles_inv() ==> final(self).roles_inv(),
            final(self).ghost_held@ == old(self).ghost_held@,
            final(self).ghost_priv@ == old(self).ghost_priv@,
            final(self).ghost_commit@ == old(self).ghost_commit@,
            same_state(*old(self), *final(self)),
            keeps_outputs(*old(self), *final(self)),
            final(self).now == old(self).now,
            final(self).regions@ == old(self).regions@,
            final(self).groups == old(self).groups,
            final(self).owners == old(self).owners,
            final(self).cache == old(self).cache,
            final(self).holds == old(self).holds,
            final(self).borrows == old(self).borrows,
            final(self).placing == old(self).placing,
            final(self).copies == old(self).copies,
            final(self).imported_sources == old(self).imported_sources,
            final(self).blocks@.len() == old(self).blocks@.len(),
            forall|b: int| 0 <= b < final(self).blocks@.len() ==> {
                &&& final(self).blocks@[b].is_some() == old(self).blocks@[b].is_some()
                &&& (final(self).blocks@[b].is_some() ==> {
                    &&& final(self).blocks@[b].unwrap().refs == old(self).blocks@[b].unwrap().refs
                    &&& final(self).blocks@[b].unwrap().valid == old(self).blocks@[b].unwrap().valid
                    &&& final(self).blocks@[b].unwrap().runs@ == old(self).blocks@[b].unwrap().runs@
                    &&& final(self).blocks@[b].unwrap().paged == old(self).blocks@[b].unwrap().paged
                })
            },
    {
        if id < self.blocks.len() {
            let ghost pre_blocks = self.blocks@;
            let mut slot = self.blocks[id].take();
            if let Some(mut b) = slot {
                b.cached = cached;
                slot = Some(b);
            }
            self.blocks.set(id, slot);
            proof {
                assert(blocks_state(self.blocks@) =~= blocks_state(old(self).blocks@));
                if regions_covered(old(self).regions@, pre_blocks) {
                    lemma_regions_covered_same_runs(self.regions@, pre_blocks, self.blocks@);
                }
                if old(self).refs_balanced() {
                    assert forall|bid: BlockId| #[trigger] block_refs_ok_fields(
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
                    ) by {
                        assert(block_refs_ok_fields(
                            pre_blocks,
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
                    };
                }
                if old(self).roles_inv() {
                    lemma_blocks_meta_preserves_roles_inv(
                        pre_blocks,
                        self.blocks@,
                        self.cache.vals_spec(),
                        self.owners.vals_spec(),
                        self.owners.map_view(),
                        self.groups.vals_spec(),
                        self.copies.vals_spec(),
                    );
                    lemma_blocks_meta_preserves_imported_sources(
                        pre_blocks,
                        self.blocks@,
                        self.imported_sources.keys_spec(),
                        self.imported_sources.vals_spec(),
                        self.owners.map_view(),
                        self.sessions.map_view(),
                    );
                }
            }
        }
    }

    /// Marks a live arena block committed ([`Block::committed`]): a commit left it with its owner
    /// as a duplicate of a cached key, its bytes final.
    pub(crate) fn set_block_committed(&mut self, id: BlockId)
        requires
            old(self).struct_inv(),
        ensures
            final(self).sessions == old(self).sessions,
            final(self).struct_inv(),
            old(self).refs_balanced() ==> final(self).refs_balanced(),
            regions_covered(old(self).regions@, old(self).blocks@)
                ==> regions_covered(final(self).regions@, final(self).blocks@),
            old(self).roles_inv() ==> final(self).roles_inv(),
            final(self).ghost_held@ == old(self).ghost_held@,
            final(self).ghost_priv@ == old(self).ghost_priv@,
            final(self).ghost_commit@ == old(self).ghost_commit@,
            final(self).same_but_blocks(&*old(self)),
            keeps_outputs(*old(self), *final(self)),
            final(self).now == old(self).now,
            final(self).regions@ == old(self).regions@,
            final(self).groups == old(self).groups,
            final(self).owners == old(self).owners,
            final(self).cache == old(self).cache,
            final(self).holds == old(self).holds,
            final(self).borrows == old(self).borrows,
            final(self).placing == old(self).placing,
            final(self).copies == old(self).copies,
            final(self).imported_sources == old(self).imported_sources,
            final(self).blocks@.len() == old(self).blocks@.len(),
            (id as int) < final(self).blocks@.len() && final(self).blocks@[id as int].is_some()
                ==> final(self).blocks@[id as int].unwrap().committed,
            forall|b: int| 0 <= b < final(self).blocks@.len() ==> {
                &&& final(self).blocks@[b].is_some() == old(self).blocks@[b].is_some()
                &&& (final(self).blocks@[b].is_some() ==> {
                    &&& final(self).blocks@[b].unwrap().refs == old(self).blocks@[b].unwrap().refs
                    &&& final(self).blocks@[b].unwrap().valid == old(self).blocks@[b].unwrap().valid
                    &&& final(self).blocks@[b].unwrap().runs@ == old(self).blocks@[b].unwrap().runs@
                    &&& final(self).blocks@[b].unwrap().paged == old(self).blocks@[b].unwrap().paged
                    &&& final(self).blocks@[b].unwrap().encoding == old(self).blocks@[b].unwrap().encoding
                    &&& final(self).blocks@[b].unwrap().cached == old(self).blocks@[b].unwrap().cached
                    &&& final(self).blocks@[b].unwrap().owned == old(self).blocks@[b].unwrap().owned
                    &&& final(self).blocks@[b].unwrap().class == old(self).blocks@[b].unwrap().class
                })
            },
    {
        if id < self.blocks.len() {
            let ghost pre_blocks = self.blocks@;
            let mut slot = self.blocks[id].take();
            if let Some(mut b) = slot {
                b.committed = true;
                slot = Some(b);
            }
            self.blocks.set(id, slot);
            proof {
                if regions_covered(old(self).regions@, pre_blocks) {
                    lemma_regions_covered_same_runs(self.regions@, pre_blocks, self.blocks@);
                }
                if old(self).refs_balanced() {
                    assert forall|bid: BlockId| #[trigger] block_refs_ok_fields(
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
                    ) by {
                        assert(block_refs_ok_fields(
                            pre_blocks,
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
                    };
                }
                if old(self).roles_inv() {
                    lemma_blocks_meta_preserves_roles_inv(
                        pre_blocks,
                        self.blocks@,
                        self.cache.vals_spec(),
                        self.owners.vals_spec(),
                        self.owners.map_view(),
                        self.groups.vals_spec(),
                        self.copies.vals_spec(),
                    );
                    lemma_blocks_meta_preserves_imported_sources(
                        pre_blocks,
                        self.blocks@,
                        self.imported_sources.keys_spec(),
                        self.imported_sources.vals_spec(),
                        self.owners.map_view(),
                        self.sessions.map_view(),
                    );
                }
            }
        }
    }

    /// Sets `owned` of a live arena block directly (for `recount`).
    pub(crate) fn set_block_owned(&mut self, id: BlockId, owned: u32)
        requires
            old(self).struct_inv(),
        ensures
            final(self).struct_inv(),
            old(self).refs_balanced() ==> final(self).refs_balanced(),
            regions_covered(old(self).regions@, old(self).blocks@)
                ==> regions_covered(final(self).regions@, final(self).blocks@),
            old(self).roles_inv() ==> final(self).roles_inv(),
            final(self).ghost_held@ == old(self).ghost_held@,
            final(self).ghost_priv@ == old(self).ghost_priv@,
            final(self).ghost_commit@ == old(self).ghost_commit@,
            same_state(*old(self), *final(self)),
            keeps_outputs(*old(self), *final(self)),
            final(self).now == old(self).now,
            final(self).regions@ == old(self).regions@,
            final(self).groups == old(self).groups,
            final(self).cache == old(self).cache,
            final(self).owners == old(self).owners,
            final(self).holds == old(self).holds,
            final(self).borrows == old(self).borrows,
            final(self).placing == old(self).placing,
            final(self).copies == old(self).copies,
            final(self).imported_sources == old(self).imported_sources,
            final(self).blocks@.len() == old(self).blocks@.len(),
            forall|b: int| 0 <= b < final(self).blocks@.len() ==> {
                &&& final(self).blocks@[b].is_some() == old(self).blocks@[b].is_some()
                &&& (final(self).blocks@[b].is_some() ==> {
                    &&& final(self).blocks@[b].unwrap().refs == old(self).blocks@[b].unwrap().refs
                    &&& final(self).blocks@[b].unwrap().valid == old(self).blocks@[b].unwrap().valid
                    &&& final(self).blocks@[b].unwrap().runs@ == old(self).blocks@[b].unwrap().runs@
                    &&& final(self).blocks@[b].unwrap().paged == old(self).blocks@[b].unwrap().paged
                })
            },
    {
        if id < self.blocks.len() {
            let ghost pre_blocks = self.blocks@;
            let mut slot = self.blocks[id].take();
            if let Some(mut b) = slot {
                b.owned = owned;
                slot = Some(b);
            }
            self.blocks.set(id, slot);
            proof {
                assert(blocks_state(self.blocks@) =~= blocks_state(old(self).blocks@));
                if regions_covered(old(self).regions@, pre_blocks) {
                    lemma_regions_covered_same_runs(self.regions@, pre_blocks, self.blocks@);
                }
                if old(self).refs_balanced() {
                    assert forall|bid: BlockId| #[trigger] block_refs_ok_fields(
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
                    ) by {
                        assert(block_refs_ok_fields(
                            pre_blocks,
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
                    };
                }
                if old(self).roles_inv() {
                    lemma_blocks_meta_preserves_roles_inv(
                        pre_blocks,
                        self.blocks@,
                        self.cache.vals_spec(),
                        self.owners.vals_spec(),
                        self.owners.map_view(),
                        self.groups.vals_spec(),
                        self.copies.vals_spec(),
                    );
                    lemma_blocks_meta_preserves_imported_sources(
                        pre_blocks,
                        self.blocks@,
                        self.imported_sources.keys_spec(),
                        self.imported_sources.vals_spec(),
                        self.owners.map_view(),
                        self.sessions.map_view(),
                    );
                }
            }
        }
    }

    /// Sets `refs` of a live arena block directly (must be `>= 1`, for `recount` and `reclaim`).
    pub(crate) fn set_block_refs(&mut self, id: BlockId, refs: u32)
        requires
            old(self).struct_inv(),
            refs > 0,
        ensures
            final(self).sessions == old(self).sessions,
            final(self).imports == old(self).imports,
            final(self).struct_inv(),
            regions_covered(old(self).regions@, old(self).blocks@)
                ==> regions_covered(final(self).regions@, final(self).blocks@),
            old(self).roles_inv() ==> final(self).roles_inv(),
            final(self).ghost_held@ == old(self).ghost_held@,
            final(self).ghost_priv@ == old(self).ghost_priv@,
            final(self).ghost_commit@ == old(self).ghost_commit@,
            same_state(*old(self), *final(self)),
            keeps_outputs(*old(self), *final(self)),
            final(self).now == old(self).now,
            final(self).regions@ == old(self).regions@,
            final(self).groups == old(self).groups,
            final(self).cache == old(self).cache,
            final(self).owners == old(self).owners,
            final(self).holds == old(self).holds,
            final(self).borrows == old(self).borrows,
            final(self).placing == old(self).placing,
            final(self).copies == old(self).copies,
            final(self).imported_sources == old(self).imported_sources,
            final(self).blocks@.len() == old(self).blocks@.len(),
            forall|b: int| 0 <= b < final(self).blocks@.len() && b != id as int ==>
                final(self).blocks@[b] == old(self).blocks@[b],
            (id as int) < old(self).blocks@.len() ==> match old(self).blocks@[id as int] {
                Some(ob) => final(self).blocks@[id as int].is_some()
                    && final(self).blocks@[id as int].unwrap().refs == refs
                    && final(self).blocks@[id as int].unwrap().valid == ob.valid
                    && final(self).blocks@[id as int].unwrap().runs@ == ob.runs@
                    && final(self).blocks@[id as int].unwrap().paged == ob.paged,
                None => final(self).blocks@[id as int].is_none(),
            },
    {
        if id < self.blocks.len() {
            let ghost pre_blocks = self.blocks@;
            let mut slot = self.blocks[id].take();
            if let Some(mut b) = slot {
                b.refs = refs;
                slot = Some(b);
            }
            self.blocks.set(id, slot);
            proof {
                assert(blocks_state(self.blocks@) =~= blocks_state(old(self).blocks@));
                if regions_covered(old(self).regions@, pre_blocks) {
                    lemma_regions_covered_same_runs(self.regions@, pre_blocks, self.blocks@);
                }
                if old(self).roles_inv() {
                    lemma_blocks_meta_preserves_roles_inv(
                        pre_blocks,
                        self.blocks@,
                        self.cache.vals_spec(),
                        self.owners.vals_spec(),
                        self.owners.map_view(),
                        self.groups.vals_spec(),
                        self.copies.vals_spec(),
                    );
                    lemma_blocks_meta_preserves_imported_sources(
                        pre_blocks,
                        self.blocks@,
                        self.imported_sources.keys_spec(),
                        self.imported_sources.vals_spec(),
                        self.owners.map_view(),
                        self.sessions.map_view(),
                    );
                }
            }
        }
    }

    /// Allocates a free slot in `self.blocks` (reusing `self.free_blocks` when possible)
    /// and stores `block` into it, adding `block.refs` temporary ghost references and `1`
    /// in-flight private destination token for the new id.
    fn insert_arena_block(&mut self, block: Block) -> (id: BlockId)
        requires
            old(self).struct_inv(),
            old(self).refs_balanced(),
            regions_covered_except(old(self).regions@, old(self).blocks@, block.runs@),
            old(self).roles_inv(),
            block.wf(old(self).regions@),
            forall|b2: int, k1: int, k2: int|
                0 <= b2 < old(self).blocks@.len()
                    && old(self).blocks@[b2].is_some()
                    && 0 <= k1 < block.runs@.len()
                    && 0 <= k2 < old(self).blocks@[b2].unwrap().runs@.len()
                    && block.runs@[k1].region == old(self).blocks@[b2].unwrap().runs@[k2].region
                ==> block.runs@[k1].unit_set().disjoint(
                    old(self).blocks@[b2].unwrap().runs@[k2].unit_set(),
                ),
        ensures
            final(self).inv(),
            held_eq(final(self).ghost_held@, held_inc(old(self).ghost_held@, id, block.refs as nat)),
            held_eq(final(self).ghost_priv@, held_inc(old(self).ghost_priv@, id, 1)),
            final(self).ghost_commit@ == old(self).ghost_commit@,
            keeps_outputs(*old(self), *final(self)),
            final(self).now == old(self).now,
            final(self).regions@ == old(self).regions@,
            final(self).groups == old(self).groups,
            final(self).owners == old(self).owners,
            final(self).cache == old(self).cache,
            final(self).holds == old(self).holds,
            final(self).borrows == old(self).borrows,
            final(self).placing == old(self).placing,
            final(self).copies == old(self).copies,
            final(self).classes == old(self).classes,
            final(self).sessions == old(self).sessions,
            final(self).imports == old(self).imports,
            id < final(self).blocks@.len(),
            final(self).blocks@[id as int] == Some(block),
            final(self).blocks@.len() >= old(self).blocks@.len(),
            forall|b: int| 0 <= b < old(self).blocks@.len() && old(self).blocks@[b].is_some()
                ==> final(self).blocks@[b] == old(self).blocks@[b],
    {
        let mut reused: Option<BlockId> = None;
        while self.free_blocks.len() > 0
            invariant_except_break
                reused.is_none(),
            invariant
                self.struct_inv(),
                self.refs_balanced(),
                regions_covered_except(self.regions@, self.blocks@, block.runs@),
                self.roles_inv(),
                self.ghost_held@ == old(self).ghost_held@,
                self.ghost_priv@ == old(self).ghost_priv@,
                self.ghost_commit@ == old(self).ghost_commit@,
                keeps_outputs(*old(self), *self),
                self.now == old(self).now,
                self.regions@ == old(self).regions@,
                self.groups == old(self).groups,
                self.owners == old(self).owners,
                self.cache == old(self).cache,
                self.holds == old(self).holds,
                self.borrows == old(self).borrows,
                self.placing == old(self).placing,
                self.copies == old(self).copies,
                self.classes == old(self).classes,
                self.blocks@ == old(self).blocks@,
            ensures
                match reused {
                    Some(slot) => slot < self.blocks@.len() && self.blocks@[slot as int].is_none(),
                    None => true,
                },
            decreases self.free_blocks@.len(),
        {
            if let Some(candidate) = self.free_blocks.pop() {
                if candidate < self.blocks.len() && self.blocks[candidate].is_none() {
                    reused = Some(candidate);
                    break;
                }
            }
        }
        let ghost old_blocks = self.blocks@;
        let ghost pre_gh = self.ghost_held@;
        let ghost pre_gp = self.ghost_priv@;
        let ghost bref = block.refs;
        let id = match reused {
            Some(slot) => {
                self.blocks.set(slot, Some(block));
                slot
            }
            None => {
                let id = self.blocks.len();
                self.blocks.push(Some(block));
                id
            }
        };
        proof {
            self.ghost_held = Ghost(held_inc(pre_gh, id, bref as nat));
            self.ghost_priv = Ghost(held_inc(pre_gp, id, 1));
            assert(regions_covered(self.regions@, self.blocks@)) by {
                assert forall|r: int, u: int|
                    0 <= r < self.regions@.len()
                        && (#[trigger] self.regions@[r].member_set().contains(u))
                        && !self.regions@[r].free_set().contains(u)
                    implies (
                        runs_hold_unit(Seq::empty(), r as u8, u)
                        || exists|bid: int|
                            0 <= bid < self.blocks@.len()
                                && (#[trigger] self.blocks@[bid]).is_some()
                                && runs_hold_unit(self.blocks@[bid].unwrap().runs@, r as u8, u)
                    )
                by {
                    if runs_hold_unit(block.runs@, r as u8, u) {
                        assert(self.blocks@[id as int] == Some(block));
                    } else {
                        let bid = choose|bid: int|
                            0 <= bid < old_blocks.len()
                                && (#[trigger] old_blocks[bid]).is_some()
                                && runs_hold_unit(old_blocks[bid].unwrap().runs@, r as u8, u);
                        assert(bid != id as int);
                        assert(self.blocks@[bid] == old_blocks[bid]);
                    }
                };
            };
            assert(blocks_disjoint(self.blocks@)) by {
                assert forall|b1: int, b2: int, k1: int, k2: int|
                    0 <= b1 < self.blocks@.len()
                        && 0 <= b2 < self.blocks@.len()
                        && b1 != b2
                        && self.blocks@[b1].is_some()
                        && self.blocks@[b2].is_some()
                        && 0 <= k1 < self.blocks@[b1].unwrap().runs@.len()
                        && 0 <= k2 < self.blocks@[b2].unwrap().runs@.len()
                        && self.blocks@[b1].unwrap().runs@[k1].region
                            == self.blocks@[b2].unwrap().runs@[k2].region
                    implies self.blocks@[b1].unwrap().runs@[k1].unit_set().disjoint(
                        self.blocks@[b2].unwrap().runs@[k2].unit_set(),
                    )
                by {
                    if b1 == id as int {
                        assert(self.blocks@[b1].unwrap() == block);
                        assert(self.blocks@[b2] == old_blocks[b2]);
                    } else if b2 == id as int {
                        assert(self.blocks@[b2].unwrap() == block);
                        assert(self.blocks@[b1] == old_blocks[b1]);
                        assert(block.runs@[k2].unit_set().disjoint(
                            old_blocks[b1].unwrap().runs@[k1].unit_set(),
                        ));
                    } else {
                        assert(self.blocks@[b1] == old_blocks[b1]);
                        assert(self.blocks@[b2] == old_blocks[b2]);
                    }
                };
            };
            assert forall|bid: BlockId| #[trigger] block_refs_ok_fields(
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
            ) by {
                assert(block_refs_ok_fields(
                    old_blocks,
                    pre_gh,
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
            };
            assert(roles_ok_fields(
                self.cache.vals_spec(),
                self.owners.vals_spec(),
                self.groups.vals_spec(),
                self.holds.vals_spec(),
                self.copies.vals_spec(),
                self.imported_sources.vals_spec(),
                self.ghost_held@,
                self.ghost_priv@,
                self.ghost_commit@,
            )) by {
                assert forall|bid: BlockId| #[trigger] block_roles_ok_fields(
                    self.cache.vals_spec(),
                    self.owners.vals_spec(),
                    self.groups.vals_spec(),
                    self.holds.vals_spec(),
                    self.copies.vals_spec(),
                    self.imported_sources.vals_spec(),
                    self.ghost_held@,
                    self.ghost_priv@,
                    self.ghost_commit@,
                    bid,
                ) by {
                    assert(block_roles_ok_fields(
                        self.cache.vals_spec(),
                        self.owners.vals_spec(),
                        self.groups.vals_spec(),
                        self.holds.vals_spec(),
                        self.copies.vals_spec(),
                        self.imported_sources.vals_spec(),
                        pre_gh,
                        pre_gp,
                        self.ghost_commit@,
                        bid,
                    ));
                    if bid == id {
                        assert(block_refs_ok_fields(
                            old_blocks,
                            pre_gh,
                            self.cache.vals_spec(),
                            self.owners.vals_spec(),
                            self.groups.vals_spec(),
                            self.holds.vals_spec(),
                            self.borrows.vals_spec(),
                            self.placing.vals_spec(),
                            self.copies.vals_spec(),
                            self.imported_sources.vals_spec(),
                            id,
                        ));
                        lemma_subcounts_from_principal_refs(
                            self.cache.vals_spec(),
                            self.owners.vals_spec(),
                            self.groups.vals_spec(),
                            self.copies.vals_spec(),
                            id,
                        );
                    }
                };
            };
            lemma_blocks_meta_preserves_roles_inv(
                old_blocks,
                self.blocks@,
                self.cache.vals_spec(),
                self.owners.vals_spec(),
                self.owners.map_view(),
                self.groups.vals_spec(),
                self.copies.vals_spec(),
            );
            lemma_blocks_meta_preserves_imported_sources(
                old_blocks,
                self.blocks@,
                self.imported_sources.keys_spec(),
                self.imported_sources.vals_spec(),
                self.owners.map_view(),
                self.sessions.map_view(),
            );
        }
        id
    }

    /// Takes `size` contiguous units from `region` and allocates a new block in the arena.
    pub(crate) fn take_and_alloc_block(
        &mut self,
        region: u8,
        class: u8,
        encoding: Encoding,
        size: u32,
        valid: Validity,
        owned: u32,
    ) -> (res: Option<BlockId>)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            match res {
                Some(id) => {
                    &&& held_eq(final(self).ghost_held@, held_inc(old(self).ghost_held@, id, 1))
                    &&& held_eq(final(self).ghost_priv@, held_inc(old(self).ghost_priv@, id, 1))
                    &&& (id as int) < final(self).blocks@.len()
                    &&& final(self).blocks@[id as int].is_some()
                    &&& final(self).blocks@[id as int].unwrap().valid == valid
                    &&& final(self).blocks@[id as int].unwrap().has_storage_spec()
                }
                None => {
                    &&& final(self).ghost_held@ == old(self).ghost_held@
                    &&& final(self).ghost_priv@ == old(self).ghost_priv@
                }
            },
            final(self).ghost_commit@ == old(self).ghost_commit@,
            keeps_outputs(*old(self), *final(self)),
            final(self).now == old(self).now,
            final(self).regions@.len() == old(self).regions@.len(),
            final(self).groups == old(self).groups,
            final(self).owners == old(self).owners,
            final(self).cache == old(self).cache,
            final(self).holds == old(self).holds,
            final(self).borrows == old(self).borrows,
            final(self).placing == old(self).placing,
            final(self).copies == old(self).copies,
            final(self).classes == old(self).classes,
            final(self).sessions == old(self).sessions,
            final(self).imports == old(self).imports,
            final(self).blocks@.len() >= old(self).blocks@.len(),
            forall|b: int| 0 <= b < old(self).blocks@.len() && old(self).blocks@[b].is_some()
                ==> final(self).blocks@[b] == old(self).blocks@[b],
    {
        let r_idx = region as usize;
        if r_idx >= self.regions.len() || size == 0 {
            return None;
        }
        let ghost old_regions = self.regions@;
        let run = match self.regions[r_idx].take(size) {
            Some(r) => r,
            None => {
                proof {
                    lemma_regions_covered_same_nonfree(old_regions, self.regions@, self.blocks@, r_idx as int);
                    lemma_immutable_partners_wf_frame(old_regions, self.regions@, self.groups.vals_spec(), self.groups.vals_spec());
                }
                return None;
            }
        };
        proof {
            lemma_immutable_partners_wf_frame(old_regions, self.regions@, self.groups.vals_spec(), self.groups.vals_spec());
            // Prove every existing block remains well-formed and disjoint from `run`.
            assert forall|bid: int| 0 <= bid < self.blocks@.len() implies
                match #[trigger] self.blocks@[bid] {
                    None => true,
                    Some(b) => b.wf(self.regions@),
                }
            by {
                if let Some(b) = self.blocks@[bid] {
                    assert forall|k: int| 0 <= k < b.runs@.len() implies {
                        let br = #[trigger] b.runs@[k];
                        &&& (br.region as int) < self.regions@.len()
                        &&& br.wf(
                            br.region,
                            self.regions@[br.region as int].span_spec().0,
                            self.regions@[br.region as int].span_spec().1,
                        )
                        &&& self.regions@[br.region as int].free_set().disjoint(br.unit_set())
                        &&& self.regions@[br.region as int].outside_set().disjoint(br.unit_set())
                    } by {
                        let br = b.runs@[k];
                        if br.region as int == r_idx as int {
                            assert(self.regions@[r_idx as int].free_set().subset_of(
                                old_regions[r_idx as int].free_set(),
                            ));
                        }
                    };
                }
            };
        }
        let mut runs: Vec<Run> = Vec::with_capacity(1);
        runs.push(run);
        let uid = self.next_block_uid;
        if self.next_block_uid < u64::MAX {
            self.next_block_uid = self.next_block_uid + 1;
        }
        let block = Block::new(Some(class), runs, encoding, valid, owned, 1, uid);
        proof {
            assert(block.wf(self.regions@));
            assert(regions_covered_except(self.regions@, self.blocks@, block.runs@)) by {
                assert forall|r: int, u: int|
                    0 <= r < self.regions@.len()
                        && (#[trigger] self.regions@[r].member_set().contains(u))
                        && !self.regions@[r].free_set().contains(u)
                    implies (
                        runs_hold_unit(block.runs@, r as u8, u)
                        || exists|bid: int|
                            0 <= bid < self.blocks@.len()
                                && (#[trigger] self.blocks@[bid]).is_some()
                                && runs_hold_unit(self.blocks@[bid].unwrap().runs@, r as u8, u)
                    )
                by {
                    if r == r_idx as int && run.unit_set().contains(u) {
                        assert(block.runs@[0] == run);
                    } else {
                        assert(old_regions[r].member_set().contains(u));
                        assert(!old_regions[r].free_set().contains(u));
                    }
                };
            };
            assert forall|b2: int, k1: int, k2: int|
                0 <= b2 < self.blocks@.len()
                    && self.blocks@[b2].is_some()
                    && 0 <= k1 < block.runs@.len()
                    && 0 <= k2 < self.blocks@[b2].unwrap().runs@.len()
                    && block.runs@[k1].region == self.blocks@[b2].unwrap().runs@[k2].region
                implies block.runs@[k1].unit_set().disjoint(
                    self.blocks@[b2].unwrap().runs@[k2].unit_set(),
                )
            by {
                assert(k1 == 0);
                assert(run.unit_set().subset_of(old_regions[r_idx as int].free_set()));
                assert(old_regions[r_idx as int].free_set().disjoint(
                    self.blocks@[b2].unwrap().runs@[k2].unit_set(),
                ));
            };
        }
        Some(self.insert_arena_block(block))
    }

    /// Takes a slot row from `slots` and allocates a new slot block in the arena (`owned = 1`).
    pub(crate) fn take_row_and_alloc_block(&mut self, slots: u8) -> (res: Option<(BlockId, u32)>)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            match res {
                Some((id, _)) => {
                    &&& held_eq(final(self).ghost_held@, held_inc(old(self).ghost_held@, id, 1))
                    &&& held_eq(final(self).ghost_priv@, held_inc(old(self).ghost_priv@, id, 1))
                    &&& (id as int) < final(self).blocks@.len()
                    &&& final(self).blocks@[id as int].is_some()
                }
                None => {
                    &&& final(self).ghost_held@ == old(self).ghost_held@
                    &&& final(self).ghost_priv@ == old(self).ghost_priv@
                }
            },
            final(self).ghost_commit@ == old(self).ghost_commit@,
            keeps_outputs(*old(self), *final(self)),
            final(self).now == old(self).now,
            final(self).regions@.len() == old(self).regions@.len(),
            final(self).groups == old(self).groups,
            final(self).owners == old(self).owners,
            final(self).blocks@.len() >= old(self).blocks@.len(),
            forall|b: int| 0 <= b < old(self).blocks@.len() && old(self).blocks@[b].is_some()
                ==> final(self).blocks@[b] == old(self).blocks@[b],
    {
        let r_idx = slots as usize;
        if r_idx >= self.regions.len() {
            return None;
        }
        let ghost old_regions = self.regions@;
        let run = match self.regions[r_idx].take_row() {
            Some(r) => r,
            None => {
                proof {
                    lemma_regions_covered_same_nonfree(old_regions, self.regions@, self.blocks@, r_idx as int);
                    lemma_immutable_partners_wf_frame(old_regions, self.regions@, self.groups.vals_spec(), self.groups.vals_spec());
                }
                return None;
            }
        };
        let slot_unit = run.first();
        proof {
            lemma_immutable_partners_wf_frame(old_regions, self.regions@, self.groups.vals_spec(), self.groups.vals_spec());
            assert forall|bid: int| 0 <= bid < self.blocks@.len() implies
                match #[trigger] self.blocks@[bid] {
                    None => true,
                    Some(b) => b.wf(self.regions@),
                }
            by {
                if let Some(b) = self.blocks@[bid] {
                    assert forall|k: int| 0 <= k < b.runs@.len() implies {
                        let br = #[trigger] b.runs@[k];
                        &&& (br.region as int) < self.regions@.len()
                        &&& br.wf(
                            br.region,
                            self.regions@[br.region as int].span_spec().0,
                            self.regions@[br.region as int].span_spec().1,
                        )
                        &&& self.regions@[br.region as int].free_set().disjoint(br.unit_set())
                        &&& self.regions@[br.region as int].outside_set().disjoint(br.unit_set())
                    } by {
                        let br = b.runs@[k];
                        if br.region as int == r_idx as int {
                            assert(self.regions@[r_idx as int].free_set().subset_of(
                                old_regions[r_idx as int].free_set(),
                            ));
                        }
                    };
                }
            };
        }
        let mut runs: Vec<Run> = Vec::with_capacity(1);
        runs.push(run);
        let uid = self.next_block_uid;
        if self.next_block_uid < u64::MAX {
            self.next_block_uid = self.next_block_uid + 1;
        }
        let block = Block::new(None, runs, ([0u8; 32], [0u8; 32]), Validity::Everywhere, 1, 1, uid);
        proof {
            assert(block.wf(self.regions@));
            assert(regions_covered_except(self.regions@, self.blocks@, block.runs@)) by {
                assert forall|r: int, u: int|
                    0 <= r < self.regions@.len()
                        && (#[trigger] self.regions@[r].member_set().contains(u))
                        && !self.regions@[r].free_set().contains(u)
                    implies (
                        runs_hold_unit(block.runs@, r as u8, u)
                        || exists|bid: int|
                            0 <= bid < self.blocks@.len()
                                && (#[trigger] self.blocks@[bid]).is_some()
                                && runs_hold_unit(self.blocks@[bid].unwrap().runs@, r as u8, u)
                    )
                by {
                    if r == r_idx as int && run.unit_set().contains(u) {
                        assert(block.runs@[0] == run);
                    } else {
                        assert(old_regions[r].member_set().contains(u));
                        assert(!old_regions[r].free_set().contains(u));
                    }
                };
            };
            assert forall|b2: int, k1: int, k2: int|
                0 <= b2 < self.blocks@.len()
                    && self.blocks@[b2].is_some()
                    && 0 <= k1 < block.runs@.len()
                    && 0 <= k2 < self.blocks@[b2].unwrap().runs@.len()
                    && block.runs@[k1].region == self.blocks@[b2].unwrap().runs@[k2].region
                implies block.runs@[k1].unit_set().disjoint(
                    self.blocks@[b2].unwrap().runs@[k2].unit_set(),
                )
            by {
                assert(k1 == 0);
                assert(run.unit_set().subset_of(old_regions[r_idx as int].free_set()));
                assert(old_regions[r_idx as int].free_set().disjoint(
                    self.blocks@[b2].unwrap().runs@[k2].unit_set(),
                ));
            };
        }
        let bid = self.insert_arena_block(block);
        Some((bid, slot_unit))
    }

    /// Takes `size` contiguous units from `region` and appends that run to existing arena block `id`.
    #[verifier::spinoff_prover]
    pub(crate) fn take_and_append_run(&mut self, id: BlockId, region: u8, size: u32) -> (ok: bool)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self).ghost_held@ == old(self).ghost_held@,
            final(self).ghost_priv@ == old(self).ghost_priv@,
            final(self).ghost_commit@ == old(self).ghost_commit@,
            keeps_outputs(*old(self), *final(self)),
            final(self).now == old(self).now,
            final(self).regions@.len() == old(self).regions@.len(),
            final(self).groups == old(self).groups,
            final(self).blocks@.len() == old(self).blocks@.len(),
            forall|b: int| 0 <= b < final(self).blocks@.len() ==>
                final(self).blocks@[b].is_some() == old(self).blocks@[b].is_some(),
    {
        let r_idx = region as usize;
        if id >= self.blocks.len() || self.blocks[id].is_none() || r_idx >= self.regions.len() || size == 0 {
            return false;
        }
        let ghost old_regions = self.regions@;
        let ghost old_blocks = self.blocks@;
        let run = match self.regions[r_idx].take(size) {
            Some(r) => r,
            None => {
                proof {
                    lemma_regions_covered_same_nonfree(old_regions, self.regions@, self.blocks@, r_idx as int);
                    lemma_immutable_partners_wf_frame(old_regions, self.regions@, self.groups.vals_spec(), self.groups.vals_spec());
                }
                return false;
            }
        };
        let mut slot = self.blocks[id].take();
        if let Some(mut b) = slot {
            b.runs.push(run);
            slot = Some(b);
        }
        self.blocks.set(id, slot);
        proof {
            lemma_immutable_partners_wf_frame(old_regions, self.regions@, self.groups.vals_spec(), self.groups.vals_spec());
            assert(run.unit_set().subset_of(old_regions[r_idx as int].free_set()));
            assert(regions_covered(self.regions@, self.blocks@)) by {
                assert forall|r: int, u: int|
                    0 <= r < self.regions@.len()
                        && (#[trigger] self.regions@[r].member_set().contains(u))
                        && !self.regions@[r].free_set().contains(u)
                    implies (
                        runs_hold_unit(Seq::empty(), r as u8, u)
                        || exists|bid: int|
                            0 <= bid < self.blocks@.len()
                                && (#[trigger] self.blocks@[bid]).is_some()
                                && runs_hold_unit(self.blocks@[bid].unwrap().runs@, r as u8, u)
                    )
                by {
                    if r == r_idx as int && run.unit_set().contains(u) {
                        let new_b = self.blocks@[id as int].unwrap();
                        assert(new_b.runs@[new_b.runs@.len() - 1] == run);
                        assert(runs_hold_unit(new_b.runs@, r as u8, u));
                    } else {
                        assert(old_regions[r].member_set().contains(u));
                        assert(!old_regions[r].free_set().contains(u));
                        let bid = choose|bid: int|
                            0 <= bid < old_blocks.len()
                                && (#[trigger] old_blocks[bid]).is_some()
                                && runs_hold_unit(old_blocks[bid].unwrap().runs@, r as u8, u);
                        assert(self.blocks@[bid].is_some());
                        if bid == id as int {
                            let k = choose|k: int|
                                0 <= k < old_blocks[bid].unwrap().runs@.len()
                                    && (#[trigger] old_blocks[bid].unwrap().runs@[k]).region == r as u8
                                    && old_blocks[bid].unwrap().runs@[k].unit_set().contains(u);
                            assert(self.blocks@[bid].unwrap().runs@[k] == old_blocks[bid].unwrap().runs@[k]);
                        }
                    }
                };
            };
            assert forall|bid: int| 0 <= bid < self.blocks@.len() implies
                match #[trigger] self.blocks@[bid] {
                    None => true,
                    Some(b) => b.wf(self.regions@),
                }
            by {
                if let Some(b) = self.blocks@[bid] {
                    assert forall|k: int| 0 <= k < b.runs@.len() implies {
                        let br = #[trigger] b.runs@[k];
                        &&& (br.region as int) < self.regions@.len()
                        &&& br.wf(
                            br.region,
                            self.regions@[br.region as int].span_spec().0,
                            self.regions@[br.region as int].span_spec().1,
                        )
                        &&& self.regions@[br.region as int].free_set().disjoint(br.unit_set())
                        &&& self.regions@[br.region as int].outside_set().disjoint(br.unit_set())
                    } by {
                        let br = b.runs@[k];
                        if bid == id as int && k == b.runs@.len() - 1 {
                            assert(br == run);
                        } else if br.region as int == r_idx as int {
                            assert(self.regions@[r_idx as int].free_set().subset_of(
                                old_regions[r_idx as int].free_set(),
                            ));
                        }
                    };
                    assert forall|i: int, j: int|
                        0 <= i < j < b.runs@.len() && b.runs@[i].region == b.runs@[j].region
                        implies b.runs@[i].unit_set().disjoint(b.runs@[j].unit_set())
                    by {
                        if bid == id as int && j == b.runs@.len() - 1 {
                            assert(b.runs@[j] == run);
                            let prev = old_blocks[id as int].unwrap().runs@[i];
                            assert(prev == b.runs@[i]);
                            assert(old_regions[r_idx as int].free_set().disjoint(prev.unit_set()));
                        }
                    };
                }
            };
            assert(blocks_disjoint(self.blocks@)) by {
                assert forall|b1: int, b2: int, k1: int, k2: int|
                    0 <= b1 < self.blocks@.len()
                        && 0 <= b2 < self.blocks@.len()
                        && b1 != b2
                        && self.blocks@[b1].is_some()
                        && self.blocks@[b2].is_some()
                        && 0 <= k1 < self.blocks@[b1].unwrap().runs@.len()
                        && 0 <= k2 < self.blocks@[b2].unwrap().runs@.len()
                        && self.blocks@[b1].unwrap().runs@[k1].region
                            == self.blocks@[b2].unwrap().runs@[k2].region
                    implies self.blocks@[b1].unwrap().runs@[k1].unit_set().disjoint(
                        self.blocks@[b2].unwrap().runs@[k2].unit_set(),
                    )
                by {
                    if b1 == id as int && k1 == self.blocks@[b1].unwrap().runs@.len() - 1 {
                        assert(self.blocks@[b1].unwrap().runs@[k1] == run);
                        assert(old_regions[r_idx as int].free_set().disjoint(
                            old_blocks[b2].unwrap().runs@[k2].unit_set(),
                        ));
                    } else if b2 == id as int && k2 == self.blocks@[b2].unwrap().runs@.len() - 1 {
                        assert(self.blocks@[b2].unwrap().runs@[k2] == run);
                        assert(old_regions[r_idx as int].free_set().disjoint(
                            old_blocks[b1].unwrap().runs@[k1].unit_set(),
                        ));
                    }
                };
            };
            assert forall|bid: BlockId| #[trigger] block_refs_ok_fields(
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
            ) by {
                assert(block_refs_ok_fields(
                    old_blocks,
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
            };
            lemma_blocks_meta_preserves_roles_inv(
                old_blocks,
                self.blocks@,
                self.cache.vals_spec(),
                self.owners.vals_spec(),
                self.owners.map_view(),
                self.groups.vals_spec(),
                self.copies.vals_spec(),
            );
            lemma_blocks_meta_preserves_imported_sources(
                old_blocks,
                self.blocks@,
                self.imported_sources.keys_spec(),
                self.imported_sources.vals_spec(),
                self.owners.map_view(),
                self.sessions.map_view(),
            );
        }
        true
    }

    /// R2: runs return to a region only here, and only with the last
    /// reference to the block; otherwise the block lives on with its other
    /// holders.
    ///
    /// A closed region drains: no session names it, so no hit may find a copy in it and no block
    /// takes its units again. A cached block of a closed region whose other holders let go of it
    /// leaves the cache with them, and the units a block of a closed region returns leave the
    /// region, their bytes back in its memory space's quota. So a closed region's units count
    /// exactly the units its live blocks hold, and once none does it is retired
    /// ([`Self::retired`]).
    #[verifier::spinoff_prover]
    pub(crate) fn reclaim(&mut self, id: BlockId)
        requires
            old(self).inv(),
            held_at(old(self).ghost_held@, id) >= 1,
            held_at(old(self).ghost_priv@, id) < held_at(old(self).ghost_held@, id),
            held_at(old(self).ghost_commit@, id) < held_at(old(self).ghost_held@, id),
        ensures
            forall|b: BlockId| #[trigger] device_copies_kept(old(self).cache.map_view(), final(self).cache.map_view(), b),
            final(self).inv(),
            held_eq(final(self).ghost_held@, held_dec(old(self).ghost_held@, id, 1)),
            final(self).ghost_priv@ == old(self).ghost_priv@,
            final(self).ghost_commit@ == old(self).ghost_commit@,
            keeps_pending_commits(*old(self), *final(self)),
            keeps_outputs(*old(self), *final(self)),
            final(self).now == old(self).now,
            final(self).regions@.len() == old(self).regions@.len(),
            regions_units_le(old(self).regions@, final(self).regions@),
            final(self).groups == old(self).groups,
            final(self).owners == old(self).owners,
            final(self).copies == old(self).copies,
            final(self).sessions == old(self).sessions,
            final(self).imports == old(self).imports,
            final(self).imported_sources.dom_spec().subset_of(old(self).imported_sources.dom_spec()),
            final(self).blocks@.len() == old(self).blocks@.len(),
            forall|b: BlockId| #[trigger] held_at(final(self).ghost_held@, b) >= 1 ==> {
                &&& (b as int) < final(self).blocks@.len()
                &&& final(self).blocks@[b as int].is_some()
                &&& old(self).blocks@[b as int].is_some()
                &&& final(self).blocks@[b as int].unwrap().valid == old(self).blocks@[b as int].unwrap().valid
                &&& final(self).blocks@[b as int].unwrap().runs@ == old(self).blocks@[b as int].unwrap().runs@
                &&& final(self).blocks@[b as int].unwrap().paged == old(self).blocks@[b as int].unwrap().paged
                &&& seq_sum(final(self).cache.vals_spec(), f_entry_device_refs(b))
                    == seq_sum(old(self).cache.vals_spec(), f_entry_device_refs(b))
                &&& seq_sum(final(self).cache.vals_spec(), f_entry_host_refs(b))
                    == seq_sum(old(self).cache.vals_spec(), f_entry_host_refs(b))
            },
    {
        proof {
            // The cache so far keeps every copy it had.
            lemma_kept_refl(self.cache.map_view());
        }
        proof {
            self.lemma_held_is_live(id);
        }
        if id >= self.blocks.len() {
            return;
        }
        let refs = match &self.blocks[id] {
            Some(b) => b.refs,
            None => return,
        };
        if refs == u32::MAX {
            // Sticky `u32::MAX` saturation: keep block alive, consume the caller's ghost ref.
            let ghost pre_gh = self.ghost_held@;
            proof {
                self.ghost_held = Ghost(held_dec(pre_gh, id, 1));
                assert forall|bid: BlockId| #[trigger] block_refs_ok_fields(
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
                ) by {
                    assert(block_refs_ok_fields(
                        self.blocks@,
                        pre_gh,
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
                };
                assert forall|b: BlockId| #[trigger] held_at(self.ghost_priv@, b) <= held_at(self.ghost_held@, b)
                    && held_at(self.ghost_commit@, b) <= held_at(self.ghost_held@, b)
                by {
                    assert(block_roles_ok_fields(
                        self.cache.vals_spec(),
                        self.owners.vals_spec(),
                        self.groups.vals_spec(),
                        self.holds.vals_spec(),
                        self.copies.vals_spec(),
                        self.imported_sources.vals_spec(),
                        pre_gh,
                        self.ghost_priv@,
                        self.ghost_commit@,
                        b,
                    ));
                };
                lemma_roles_ok_ghost_held_monotone(
                    self.cache.vals_spec(),
                    self.owners.vals_spec(),
                    self.groups.vals_spec(),
                    self.holds.vals_spec(),
                    self.copies.vals_spec(),
                    self.imported_sources.vals_spec(),
                    pre_gh,
                    self.ghost_held@,
                    self.ghost_priv@,
                    self.ghost_commit@,
                );
                assert forall|b: BlockId| held_at(self.ghost_held@, b) >= 1 implies
                    (b as int) < self.blocks@.len() && self.blocks@[b as int].is_some()
                by {
                    self.lemma_held_is_live(b);
                };
            }
            return;
        }
        if refs > 1 {
            let ghost pre_blocks = self.blocks@;
            let ghost pre_gh = self.ghost_held@;
            self.set_block_refs(id, refs - 1);
            proof {
                self.ghost_held = Ghost(held_dec(pre_gh, id, 1));
                assert forall|bid: BlockId| #[trigger] block_refs_ok_fields(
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
                ) by {
                    assert(block_refs_ok_fields(
                        pre_blocks,
                        pre_gh,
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
                };
                assert forall|b: BlockId| #[trigger] held_at(self.ghost_priv@, b) <= held_at(self.ghost_held@, b)
                    && held_at(self.ghost_commit@, b) <= held_at(self.ghost_held@, b)
                by {
                    assert(block_roles_ok_fields(
                        self.cache.vals_spec(),
                        self.owners.vals_spec(),
                        self.groups.vals_spec(),
                        self.holds.vals_spec(),
                        self.copies.vals_spec(),
                        self.imported_sources.vals_spec(),
                        pre_gh,
                        self.ghost_priv@,
                        self.ghost_commit@,
                        b,
                    ));
                };
                lemma_roles_ok_ghost_held_monotone(
                    self.cache.vals_spec(),
                    self.owners.vals_spec(),
                    self.groups.vals_spec(),
                    self.holds.vals_spec(),
                    self.copies.vals_spec(),
                    self.imported_sources.vals_spec(),
                    pre_gh,
                    self.ghost_held@,
                    self.ghost_priv@,
                    self.ghost_commit@,
                );
                assert forall|b: BlockId| held_at(self.ghost_held@, b) >= 1 implies
                    (b as int) < self.blocks@.len() && self.blocks@[b as int].is_some()
                by {
                    self.lemma_held_is_live(b);
                };
            }
            // The holder left was the cache (in a closed region) or a stale import-dedup entry:
            // let go of that last reference too so the block frees immediately.
            if refs != 2 || (!self.uncache_closed(id) && !self.unimport_stale(id)) {
                return;
            }
        }
        // Last reference: its runs go back to their regions, its pages to their ledger.
        self.reclaim_last(id);
        proof {
            assert forall|b: BlockId| held_at(self.ghost_held@, b) >= 1 implies
                (b as int) < self.blocks@.len() && self.blocks@[b as int].is_some()
            by {
                self.lemma_held_is_live(b);
            };
        }
    }

    /// Reclaims the final reference to live block `id` (`refs == 1`): clears its slot,
    /// returns its runs to their regions (and closed regions to quota), and releases its pages.
    fn reclaim_last(&mut self, id: BlockId)
        requires
            old(self).inv(),
            held_at(old(self).ghost_held@, id) >= 1,
            held_at(old(self).ghost_priv@, id) < held_at(old(self).ghost_held@, id),
            held_at(old(self).ghost_commit@, id) < held_at(old(self).ghost_held@, id),
            (id as int) < old(self).blocks@.len(),
            old(self).blocks@[id as int].is_some(),
            old(self).blocks@[id as int].unwrap().refs == 1,
        ensures
            final(self).sessions == old(self).sessions,
            final(self).imports == old(self).imports,
            final(self).imported_sources == old(self).imported_sources,
            final(self).inv(),
            held_eq(final(self).ghost_held@, held_dec(old(self).ghost_held@, id, 1)),
            held_at(final(self).ghost_held@, id) == 0,
            final(self).ghost_priv@ == old(self).ghost_priv@,
            final(self).ghost_commit@ == old(self).ghost_commit@,
            keeps_pending_commits(*old(self), *final(self)),
            keeps_outputs(*old(self), *final(self)),
            final(self).now == old(self).now,
            final(self).regions@.len() == old(self).regions@.len(),
            regions_units_le(old(self).regions@, final(self).regions@),
            final(self).groups == old(self).groups,
            final(self).owners == old(self).owners,
            final(self).copies == old(self).copies,
            final(self).cache == old(self).cache,
            final(self).blocks@.len() == old(self).blocks@.len(),
            forall|b: int| 0 <= b < final(self).blocks@.len() && b != id as int ==>
                final(self).blocks@[b] == old(self).blocks@[b],
    {
        let ghost pre_blocks = self.blocks@;
        let ghost pre_gh = self.ghost_held@;
        proof {
            assert(block_refs_ok_fields(
                pre_blocks,
                pre_gh,
                self.cache.vals_spec(),
                self.owners.vals_spec(),
                self.groups.vals_spec(),
                self.holds.vals_spec(),
                self.borrows.vals_spec(),
                self.placing.vals_spec(),
                self.copies.vals_spec(),
                self.imported_sources.vals_spec(),
                id,
            ));
            assert(held_at(pre_gh, id) >= 1);
            assert(pre_blocks[id as int].is_some() && pre_blocks[id as int].unwrap().refs == 1);
            assert(self.principal_refs(id) == 0 && held_at(pre_gh, id) == 1);
        }
        let taken = crate::collections::vec_replace(&mut self.blocks, id, None);
        self.free_blocks.push(id);
        proof {
            self.ghost_held = Ghost(held_dec(pre_gh, id, 1));
            assert forall|bid: BlockId| #[trigger] block_refs_ok_fields(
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
            ) by {
                assert(block_refs_ok_fields(
                    pre_blocks,
                    pre_gh,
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
            };
            assert forall|b: BlockId|
                held_at(self.ghost_priv@, b) <= held_at(self.ghost_held@, b)
                    && held_at(self.ghost_commit@, b) <= held_at(self.ghost_held@, b)
            by {
                assert(block_roles_ok_fields(
                    self.cache.vals_spec(),
                    self.owners.vals_spec(),
                    self.groups.vals_spec(),
                    self.holds.vals_spec(),
                    self.copies.vals_spec(),
                    self.imported_sources.vals_spec(),
                    pre_gh,
                    self.ghost_priv@,
                    self.ghost_commit@,
                    b,
                ));
            };
            lemma_roles_ok_ghost_held_monotone(
                self.cache.vals_spec(),
                self.owners.vals_spec(),
                self.groups.vals_spec(),
                self.holds.vals_spec(),
                self.copies.vals_spec(),
                self.imported_sources.vals_spec(),
                pre_gh,
                self.ghost_held@,
                self.ghost_priv@,
                self.ghost_commit@,
            );
            lemma_reclaim_last_preserves_roles_inv(
                pre_blocks,
                self.blocks@,
                self.cache.vals_spec(),
                self.owners.vals_spec(),
                self.owners.map_view(),
                self.groups.vals_spec(),
                self.holds.vals_spec(),
                self.borrows.vals_spec(),
                self.placing.vals_spec(),
                self.copies.vals_spec(),
                self.imported_sources.keys_spec(),
                self.imported_sources.vals_spec(),
                self.sessions.map_view(),
                id,
            );
        }
        let block = match taken {
            Some(b) => b,
            None => return,
        };
        let is_row = block.class.is_none();
        let paged = block.paged;
        let runs = block.runs;
        proof {
            assert(runs@.subrange(0, runs@.len() as int) =~= runs@);
            assert(regions_covered_except(self.regions@, self.blocks@, runs@.subrange(0, runs@.len() as int))) by {
                assert forall|r: int, u: int|
                    0 <= r < self.regions@.len()
                        && (#[trigger] self.regions@[r].member_set().contains(u))
                        && !self.regions@[r].free_set().contains(u)
                    implies (
                        runs_hold_unit(runs@.subrange(0, runs@.len() as int), r as u8, u)
                        || exists|bid: int|
                            0 <= bid < self.blocks@.len()
                                && (#[trigger] self.blocks@[bid]).is_some()
                                && runs_hold_unit(self.blocks@[bid].unwrap().runs@, r as u8, u)
                    )
                by {
                    let bid = choose|bid: int|
                        0 <= bid < pre_blocks.len()
                            && (#[trigger] pre_blocks[bid]).is_some()
                            && runs_hold_unit(pre_blocks[bid].unwrap().runs@, r as u8, u);
                    if bid == id as int {
                        assert(pre_blocks[bid].unwrap().runs@ == runs@);
                    } else {
                        assert(self.blocks@[bid] == pre_blocks[bid]);
                    }
                };
            };
        }
        let mut i: usize = 0;
        while i < runs.len()
            invariant
                self.sessions == old(self).sessions,
                self.imports == old(self).imports,
                self.imported_sources == old(self).imported_sources,
                self.struct_inv(),
                self.refs_balanced(),
                regions_covered_except(self.regions@, self.blocks@, runs@.subrange(i as int, runs@.len() as int)),
                self.roles_inv(),
                held_eq(self.ghost_held@, held_dec(old(self).ghost_held@, id, 1)),
                self.ghost_priv@ == old(self).ghost_priv@,
                self.ghost_commit@ == old(self).ghost_commit@,
                keeps_pending_commits(*old(self), *self),
                keeps_outputs(*old(self), *self),
                self.now == old(self).now,
                self.regions@.len() == old(self).regions@.len(),
                regions_units_le(old(self).regions@, self.regions@),
                self.groups == old(self).groups,
                self.owners == old(self).owners,
                self.copies == old(self).copies,
                self.cache == old(self).cache,
                self.blocks@.len() == old(self).blocks@.len(),
                forall|b: int| 0 <= b < self.blocks@.len() && b != id as int ==>
                    self.blocks@[b] == old(self).blocks@[b],
                0 <= i <= runs@.len(),
                forall|k: int| i <= k < runs@.len() ==> {
                    let run = #[trigger] runs@[k];
                    &&& (run.region as int) < self.regions@.len()
                    &&& run.wf(
                        run.region,
                        self.regions@[run.region as int].span_spec().0,
                        self.regions@[run.region as int].span_spec().1,
                    )
                    &&& self.regions@[run.region as int].free_set().disjoint(run.unit_set())
                    &&& self.regions@[run.region as int].outside_set().disjoint(run.unit_set())
                },
                forall|a: int, b: int|
                    #![trigger runs@[a], runs@[b]]
                    i <= a < b < runs@.len() && runs@[a].region == runs@[b].region ==>
                        runs@[a].unit_set().disjoint(runs@[b].unit_set()),
                forall|bid: int, k1: int, k2: int|
                    0 <= bid < self.blocks@.len()
                        && self.blocks@[bid].is_some()
                        && i <= k1 < runs@.len()
                        && 0 <= k2 < self.blocks@[bid].unwrap().runs@.len()
                        && runs@[k1].region == self.blocks@[bid].unwrap().runs@[k2].region
                    ==> runs@[k1].unit_set().disjoint(
                        self.blocks@[bid].unwrap().runs@[k2].unit_set(),
                    ),
            decreases runs@.len() - i,
        {
            let run = runs[i];
            let r_idx = run.region as usize;
            let ghost prev_regions = self.regions@;
            if is_row {
                self.regions[r_idx].give_row(run);
            } else {
                self.regions[r_idx].give(run);
            }
            proof {
                lemma_immutable_partners_wf_frame(prev_regions, self.regions@, self.groups.vals_spec(), self.groups.vals_spec());
                assert(self.regions@[r_idx as int].free_set()
                    =~= prev_regions[r_idx as int].free_set().union(run.unit_set()));
                assert(self.regions@[r_idx as int].outside_set()
                    =~= prev_regions[r_idx as int].outside_set());
                assert(regions_covered_except(
                    self.regions@,
                    self.blocks@,
                    runs@.subrange(i as int + 1, runs@.len() as int),
                )) by {
                    assert forall|r: int, u: int|
                        0 <= r < self.regions@.len()
                            && (#[trigger] self.regions@[r].member_set().contains(u))
                            && !self.regions@[r].free_set().contains(u)
                        implies (
                            runs_hold_unit(runs@.subrange(i as int + 1, runs@.len() as int), r as u8, u)
                            || exists|bid: int|
                                0 <= bid < self.blocks@.len()
                                    && (#[trigger] self.blocks@[bid]).is_some()
                                    && runs_hold_unit(self.blocks@[bid].unwrap().runs@, r as u8, u)
                        )
                    by {
                        assert(prev_regions[r].member_set().contains(u));
                        assert(!prev_regions[r].free_set().contains(u));
                        if runs_hold_unit(runs@.subrange(i as int, runs@.len() as int), r as u8, u) {
                            let k = choose|k: int|
                                0 <= k < runs@.subrange(i as int, runs@.len() as int).len()
                                    && (#[trigger] runs@.subrange(i as int, runs@.len() as int)[k]).region == r as u8
                                    && runs@.subrange(i as int, runs@.len() as int)[k].unit_set().contains(u);
                            if k == 0 {
                                assert(runs@.subrange(i as int, runs@.len() as int)[0] == run);
                                assert(r == r_idx as int && run.unit_set().contains(u));
                                assert(self.regions@[r_idx as int].free_set().contains(u));
                            } else {
                                assert(runs@.subrange(i as int + 1, runs@.len() as int)[k - 1]
                                    == runs@.subrange(i as int, runs@.len() as int)[k]);
                            }
                        }
                    };
                };
                assert forall|bid: int| 0 <= bid < self.blocks@.len() implies
                    match #[trigger] self.blocks@[bid] {
                        None => true,
                        Some(b) => b.wf(self.regions@),
                    }
                by {
                    if let Some(b) = self.blocks@[bid] {
                        assert forall|k: int| 0 <= k < b.runs@.len() implies {
                            let br = #[trigger] b.runs@[k];
                            &&& (br.region as int) < self.regions@.len()
                            &&& br.wf(
                                br.region,
                                self.regions@[br.region as int].span_spec().0,
                                self.regions@[br.region as int].span_spec().1,
                            )
                            &&& self.regions@[br.region as int].free_set().disjoint(br.unit_set())
                            &&& self.regions@[br.region as int].outside_set().disjoint(br.unit_set())
                        } by {
                            let br = b.runs@[k];
                            if br.region as int == r_idx as int {
                                assert(run.unit_set().disjoint(br.unit_set()));
                                assert(prev_regions[r_idx as int].free_set().disjoint(br.unit_set()));
                            }
                        };
                    }
                };
                assert forall|k: int| i + 1 <= k < runs@.len() implies {
                    let rk = #[trigger] runs@[k];
                    &&& (rk.region as int) < self.regions@.len()
                    &&& rk.wf(
                        rk.region,
                        self.regions@[rk.region as int].span_spec().0,
                        self.regions@[rk.region as int].span_spec().1,
                    )
                    &&& self.regions@[rk.region as int].free_set().disjoint(rk.unit_set())
                    &&& self.regions@[rk.region as int].outside_set().disjoint(rk.unit_set())
                } by {
                    let rk = runs@[k];
                    if rk.region as int == r_idx as int {
                        assert(runs@[i as int].unit_set().disjoint(rk.unit_set()));
                    }
                };
            }
            i = i + 1;
        }
        proof {
            assert(runs@.subrange(runs@.len() as int, runs@.len() as int) =~= Seq::<Run>::empty());
            assert(regions_covered(self.regions@, self.blocks@));
        }
        // The units returned to a closed region leave it, their bytes back in its quota.
        let mut j: usize = 0;
        while j < runs.len()
            invariant
                self.sessions == old(self).sessions,
                self.imports == old(self).imports,
                self.imported_sources == old(self).imported_sources,
                self.inv(),
                held_eq(self.ghost_held@, held_dec(old(self).ghost_held@, id, 1)),
                self.ghost_priv@ == old(self).ghost_priv@,
                self.ghost_commit@ == old(self).ghost_commit@,
                keeps_pending_commits(*old(self), *self),
                keeps_outputs(*old(self), *self),
                self.now == old(self).now,
                self.regions@.len() == old(self).regions@.len(),
                regions_units_le(old(self).regions@, self.regions@),
                self.groups == old(self).groups,
                self.owners == old(self).owners,
                self.copies == old(self).copies,
                self.cache == old(self).cache,
                self.blocks@.len() == old(self).blocks@.len(),
                forall|b: int| 0 <= b < self.blocks@.len() && b != id as int ==>
                    self.blocks@[b] == old(self).blocks@[b],
                0 <= j <= runs@.len(),
            decreases runs@.len() - j,
        {
            let region = runs[j].region;
            if (region as usize) < self.regions.len() && self.regions[region as usize].is_closed() {
                self.close_region_and_return_quota(region);
            }
            j = j + 1;
        }
        self.release_pages(paged);
    }

    /// Takes block `id` out of the cache when it is a copy of a closed region whose only holder
    /// left is the cache (its count of references is 1 and a cache entry names it): the copy
    /// leaves its entry, the entry goes with its last copy, and the block names no key. Returns
    /// whether it did; the caller then drops the block's last reference. Nothing else changes.
    #[verifier::spinoff_prover]
    fn uncache_closed(&mut self, id: BlockId) -> (res: bool)
        requires
            old(self).inv(),
        ensures
            res ==> forall|b: BlockId| #[trigger] device_copies_kept(old(self).cache.map_view(), final(self).cache.map_view(), b),
            final(self).sessions == old(self).sessions,
            final(self).imports == old(self).imports,
            final(self).imported_sources == old(self).imported_sources,
            final(self).inv(),
            res ==> (
                held_at(old(self).ghost_held@, id) == 0
                && held_eq(final(self).ghost_held@, held_inc(old(self).ghost_held@, id, 1))
                && (id as int) < final(self).blocks@.len()
                && final(self).blocks@[id as int].is_some()
                && final(self).blocks@[id as int].unwrap().refs == 1
            ),
            !res ==> final(self).ghost_held@ == old(self).ghost_held@
                && final(self).cache == old(self).cache,
            forall|b: BlockId| b != id ==>
                seq_sum(final(self).cache.vals_spec(), f_entry_device_refs(b))
                    == seq_sum(old(self).cache.vals_spec(), f_entry_device_refs(b))
                && seq_sum(final(self).cache.vals_spec(), f_entry_host_refs(b))
                    == seq_sum(old(self).cache.vals_spec(), f_entry_host_refs(b)),
            final(self).ghost_priv@ == old(self).ghost_priv@,
            final(self).ghost_commit@ == old(self).ghost_commit@,
            keeps_outputs(*old(self), *final(self)),
            final(self).now == old(self).now,
            final(self).regions@ == old(self).regions@,
            final(self).groups == old(self).groups,
            final(self).owners == old(self).owners,
            final(self).copies == old(self).copies,
            final(self).blocks@.len() == old(self).blocks@.len(),
            forall|b: int| 0 <= b < final(self).blocks@.len() ==> {
                &&& final(self).blocks@[b].is_some() == old(self).blocks@[b].is_some()
                &&& (old(self).blocks@[b].is_some() ==> {
                    &&& final(self).blocks@[b].unwrap().valid == old(self).blocks@[b].unwrap().valid
                    &&& final(self).blocks@[b].unwrap().runs@ == old(self).blocks@[b].unwrap().runs@
                    &&& final(self).blocks@[b].unwrap().paged == old(self).blocks@[b].unwrap().paged
                })
            },
    {
        if self.block_refs(id) != 1 {
            return false;
        }
        let key = match self.block_cached(id) {
            Some(key) => key,
            None => return false,
        };
        if !self.block_in_closed_region(id) {
            return false;
        }
        let cidx = match self.cache_find(&key) {
            Some(i) => i,
            None => return false,
        };
        let mut dev_at: Option<usize> = None;
        let mut i: usize = 0;
        let dev_len = self.cache.val_at(cidx).device.len();
        while i < dev_len
            invariant_except_break
                dev_at.is_none(),
            invariant
                self.inv(),
                self.ghost_held@ == old(self).ghost_held@,
                self.blocks@ == old(self).blocks@,
                self.cache == old(self).cache,
                self.imported_sources == old(self).imported_sources,
                cidx < self.cache.keys_spec().len(),
                dev_len == self.cache.vals_spec()[cidx as int].device@.len(),
                0 <= i <= dev_len,
            ensures
                match dev_at {
                    Some(at) => at < self.cache.vals_spec()[cidx as int].device@.len()
                        && self.cache.vals_spec()[cidx as int].device@[at as int].0 == id,
                    None => true,
                },
            decreases dev_len - i,
        {
            if self.cache.val_at(cidx).device[i].0 == id {
                dev_at = Some(i);
                break;
            }
            i = i + 1;
        }
        let host_at = match self.cache.val_at(cidx).host {
            Some((hid, _, _)) => dev_at.is_none() && hid == id,
            None => false,
        };
        if dev_at.is_none() && !host_at {
            return false;
        }
        // The cache's copy of `id` is the block's only reference: it leaves the cache (the
        // entry has that copy, so the eviction always finds it).
        if self.cache_evict_at(cidx, dev_at).is_none() {
            return false;
        }
        self.set_block_cached(id, None);
        true
    }

    /// A paged block of class `class`, valid in `valid`, whose pages `paged` names: held by the
    /// owner's table and by its placement (`refs == 2`), private to the owner.
    pub(crate) fn alloc_paged_block(
        &mut self,
        class: u8,
        encoding: Encoding,
        valid: Validity,
        paged: PageTable,
    ) -> (id: BlockId)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            held_eq(final(self).ghost_held@, held_inc(old(self).ghost_held@, id, 2)),
            held_eq(final(self).ghost_priv@, held_inc(old(self).ghost_priv@, id, 1)),
            final(self).ghost_commit@ == old(self).ghost_commit@,
            keeps_outputs(*old(self), *final(self)),
            final(self).now == old(self).now,
            final(self).regions@ == old(self).regions@,
            final(self).groups == old(self).groups,
            final(self).owners == old(self).owners,
            final(self).cache == old(self).cache,
            final(self).holds == old(self).holds,
            final(self).borrows == old(self).borrows,
            final(self).placing == old(self).placing,
            final(self).copies == old(self).copies,
            final(self).classes == old(self).classes,
            final(self).sessions == old(self).sessions,
            final(self).imports == old(self).imports,
            id < final(self).blocks@.len(),
            final(self).blocks@[id as int].is_some(),
            final(self).blocks@[id as int].unwrap().valid == valid,
            final(self).blocks@[id as int].unwrap().has_storage_spec(),
            final(self).blocks@.len() >= old(self).blocks@.len(),
            forall|b: int| 0 <= b < old(self).blocks@.len() && old(self).blocks@[b].is_some()
                ==> final(self).blocks@[b] == old(self).blocks@[b],
    {
        let uid = self.next_block_uid;
        if self.next_block_uid < u64::MAX {
            self.next_block_uid = self.next_block_uid + 1;
        }
        let mut block = Block::new(Some(class), Vec::new(), encoding, valid, 1, 2, uid);
        block.paged = Some(paged);
        self.insert_arena_block(block)
    }

    /// Monotonic unique identity of live block `id` (`0` if absent or saturated).
    pub(crate) fn block_uid(&self, id: BlockId) -> u64 {
        if id < self.blocks.len() {
            match &self.blocks[id] {
                Some(b) => b.uid,
                None => 0,
            }
        } else {
            0
        }
    }


}

} // verus!

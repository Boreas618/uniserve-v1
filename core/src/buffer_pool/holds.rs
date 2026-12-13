//! Host-copy holds for off-pool moves (e.g. remote-store connectors): a hold keeps the host
//! copies it reads while its connector tasks run. A hold is a
//! reference to the block like a pin: eviction skips the block, and no reclaim returns its runs
//! while the hold stands. The holds of one holder end together, with its release.

use vstd::prelude::*;

#[cfg(verus_keep_ghost)]
use crate::collections::{
    lemma_seq_sum_at, lemma_seq_sum_concat, lemma_seq_sum_ext, lemma_seq_sum_push,
    lemma_seq_sum_remove, lemma_seq_sum_swap_remove, lemma_seq_sum_update,
};
use crate::key::Key;

#[cfg(verus_keep_ghost)]
use super::invariants::*;
#[cfg(verus_keep_ghost)]
use super::proofs::lemma_bid_seq_count_suffix_step;
use super::{BlockId, BufferPool};
#[cfg(verus_keep_ghost)]
use crate::collections::seq_sum;

verus! {

impl BufferPool {
    /// Holds for `holder` the host copies of `keys` that every epoch may use:
    /// a copy an epoch on trial made is its own until its update is
    /// committed (R8). Returns, for each key held, the place of its host
    /// block. A key without such a copy is left out.
    pub(crate) fn hold(&mut self, holder: u64, keys: &[Key]) -> (held: Vec<(Key, crate::storage::Page)>)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            super::keeps_held(*old(self), *final(self)),
            super::keeps_outputs(*old(self), *final(self)),
            final(self).now_spec() == old(self).now_spec(),
            final(self).num_regions_spec() == old(self).num_regions_spec(),
    {
        let mut held: Vec<(Key, crate::storage::Page)> = Vec::new();
        let mut i: usize = 0;
        while i < keys.len()
            invariant
                self.inv(),
                held_eq(self._ghost_held@, old(self)._ghost_held@),
                self._ghost_priv@ == old(self)._ghost_priv@,
                self._ghost_commit@ == old(self)._ghost_commit@,
                super::keeps_outputs(*old(self), *self),
                self.workload.now == old(self).workload.now,
                self.topology.regions@.len() == old(self).topology.regions@.len(),
                0 <= i <= keys@.len(),
            decreases keys@.len() - i,
        {
            let key = keys[i];
            let cidx_opt = self.store.cache_find(&key);
            let host_id: Option<BlockId> = match cidx_opt {
                Some(cidx) => match self.store.cache.val_at(cidx).host {
                    Some((block_id, None, _)) if !self.block_in_closed_region(block_id) => {
                        proof {
                            lemma_seq_sum_at(
                                self.store.cache.vals_spec(),
                                cidx as int,
                                f_entry_refs(block_id),
                            );
                            lemma_seq_sum_at(
                                self.store.cache.vals_spec(),
                                cidx as int,
                                f_entry_host_refs(block_id),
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
                                block_id,
                            ));
                            self.lemma_held_is_live(block_id);
                        }
                        Some(block_id)
                    }
                    _ => None,
                },
                None => None,
            };
            if let Some(block_id) = host_id {
                // A host block is one run: its units in every part of its region.
                if let Some(run) = self.block_single_run(block_id) {
                    held.push((key, run));
                    self.retain_block(block_id);
                    // A hold is a holder: the copy is no longer evictable.
                    self.holds_push(holder, block_id);
                }
            }
            i = i + 1;
        }
        held
    }

    /// Ends every hold of `holder`; a block whose last holder this was is
    /// reclaimed. Returns whether the holder held anything.
    pub(crate) fn release_holds(&mut self, holder: u64) -> (changed: bool)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            super::keeps_held(*old(self), *final(self)),
            super::keeps_outputs(*old(self), *final(self)),
            final(self).now_spec() == old(self).now_spec(),
            final(self).num_regions_spec() == old(self).num_regions_spec(),
    {
        let blocks = match self.holds_remove(holder) {
            Some(blocks) => blocks,
            None => return false,
        };
        let ghost after_rm = self._ghost_held@;
        proof {
            assert forall|b: BlockId| #[trigger] held_at(old(self)._ghost_priv@, b) <= held_at(old(self)._ghost_held@, b)
            by {
                assert(super::block_roles_ok_fields(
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
                assert(super::block_roles_ok_fields(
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
        let mut i: usize = 0;
        while i < blocks.len()
            invariant
                self.inv(),
                self._ghost_priv@ == old(self)._ghost_priv@,
                self._ghost_commit@ == old(self)._ghost_commit@,
                super::keeps_outputs(*old(self), *self),
                self.workload.now == old(self).workload.now,
                self.topology.regions@.len() == old(self).topology.regions@.len(),
                0 <= i <= blocks@.len(),
                forall|b: BlockId| #[trigger] held_at(old(self)._ghost_priv@, b) <= held_at(old(self)._ghost_held@, b),
                forall|b: BlockId| #[trigger] held_at(old(self)._ghost_commit@, b) <= held_at(old(self)._ghost_held@, b),
                forall|b: BlockId| #[trigger] held_at(after_rm, b)
                    == held_at(old(self)._ghost_held@, b) + bid_seq_count(blocks@, b),
                forall|b: BlockId| #[trigger] held_at(self._ghost_held@, b)
                    + bid_seq_count(blocks@.subrange(0, i as int), b)
                    == held_at(after_rm, b),
            decreases blocks@.len() - i,
        {
            proof {
                assert(blocks@ =~= blocks@.subrange(0, i as int) + blocks@.subrange(i as int, blocks@.len() as int));
                lemma_seq_sum_concat(
                    blocks@.subrange(0, i as int),
                    blocks@.subrange(i as int, blocks@.len() as int),
                    f_bid_count(blocks@[i as int]),
                );
                lemma_bid_seq_count_suffix_step(blocks@, i as int);
                assert(held_at(self._ghost_held@, blocks@[i as int]) >= 1);
            }
            self.reclaim(blocks[i]);
            proof {
                assert(blocks@.subrange(0, i + 1).drop_last() =~= blocks@.subrange(0, i as int));
                assert(blocks@.subrange(0, i + 1).last() == blocks@[i as int]);
                assert forall|b: BlockId| #[trigger] held_at(self._ghost_held@, b)
                    + bid_seq_count(blocks@.subrange(0, i + 1), b)
                    == held_at(after_rm, b)
                by {
                    lemma_seq_sum_push(blocks@.subrange(0, i as int), blocks@[i as int], f_bid_count(b));
                };
            }
            i = i + 1;
        }
        proof {
            assert(blocks@.subrange(0, blocks@.len() as int) =~= blocks@);
        }
        self.return_due();
        true
    }

    fn holds_push_existing(&mut self, idx: usize, bid: BlockId)
        requires
            old(self).inv(),
            idx < old(self).store.holds.keys_spec().len(),
            held_at(old(self)._ghost_held@, bid) >= 1,
            seq_sum(old(self).store.cache.vals_spec(), f_entry_host_refs(bid)) == 1,
        ensures
            final(self).inv(),
            held_eq(final(self)._ghost_held@, held_dec(old(self)._ghost_held@, bid, 1)),
            final(self)._ghost_priv@ == old(self)._ghost_priv@,
            final(self)._ghost_commit@ == old(self)._ghost_commit@,
            keeps_outputs(*old(self), *final(self)),
            final(self).workload.now == old(self).workload.now,
            final(self).topology.regions@ == old(self).topology.regions@,
            final(self).workload.groups == old(self).workload.groups,
    {
        let ghost pre_holds = self.store.holds.vals_spec();
        let ghost pre_gh = self._ghost_held@;
        let ghost pre_v = pre_holds[idx as int];
        let mut v: Vec<BlockId> = Vec::new();
        self.store.holds.swap_val(idx, &mut v);
        v.push(bid);
        let ghost new_v = v;
        self.store.holds.swap_val(idx, &mut v);
        proof {
            self._ghost_held = Ghost(held_dec(pre_gh, bid, 1));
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
                    pre_holds,
                    self.handoffs.borrows.vals_spec(),
                    self.paging.placing.vals_spec(),
                    self.workload.copies.vals_spec(),
                    self.handoffs.imported_sources.vals_spec(),
                    b,
                ));
                lemma_seq_sum_push(pre_v@, bid, f_bid_count(b));
                assert(self.store.holds.vals_spec() =~= pre_holds.update(idx as int, new_v));
                lemma_seq_sum_update(pre_holds, idx as int, new_v, f_vec_bid_refs(b));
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
                        self.workload.owners.vals_spec(),
                        self.workload.groups.vals_spec(),
                        pre_holds,
                        self.workload.copies.vals_spec(),
                        self.handoffs.imported_sources.vals_spec(),
                        pre_gh,
                        self._ghost_priv@,
                        self._ghost_commit@,
                        b,
                    ));
                    lemma_seq_sum_push(pre_v@, bid, f_bid_count(b));
                    assert(self.store.holds.vals_spec() =~= pre_holds.update(idx as int, new_v));
                    lemma_seq_sum_update(pre_holds, idx as int, new_v, f_vec_bid_refs(b));
                };
            };
        }
    }

    fn holds_push_new(&mut self, holder: u64, bid: BlockId)
        requires
            old(self).inv(),
            !old(self).store.holds.dom_spec().contains(holder),
            held_at(old(self)._ghost_held@, bid) >= 1,
            seq_sum(old(self).store.cache.vals_spec(), f_entry_host_refs(bid)) == 1,
        ensures
            final(self).inv(),
            held_eq(final(self)._ghost_held@, held_dec(old(self)._ghost_held@, bid, 1)),
            final(self)._ghost_priv@ == old(self)._ghost_priv@,
            final(self)._ghost_commit@ == old(self)._ghost_commit@,
            keeps_outputs(*old(self), *final(self)),
            final(self).workload.now == old(self).workload.now,
            final(self).topology.regions@ == old(self).topology.regions@,
            final(self).workload.groups == old(self).workload.groups,
    {
        let ghost pre_holds = self.store.holds.vals_spec();
        let ghost pre_gh = self._ghost_held@;
        let mut v: Vec<BlockId> = Vec::with_capacity(1);
        v.push(bid);
        let ghost new_v = v;
        let _ = self.store.holds.insert(holder, v);
        proof {
            reveal(crate::collections::dense_insert_vals_spec);
            self._ghost_held = Ghost(held_dec(pre_gh, bid, 1));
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
                    pre_holds,
                    self.handoffs.borrows.vals_spec(),
                    self.paging.placing.vals_spec(),
                    self.workload.copies.vals_spec(),
                    self.handoffs.imported_sources.vals_spec(),
                    b,
                ));
                lemma_seq_sum_push(Seq::empty(), bid, f_bid_count(b));
                lemma_seq_sum_push(pre_holds, new_v, f_vec_bid_refs(b));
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
                        self.workload.owners.vals_spec(),
                        self.workload.groups.vals_spec(),
                        pre_holds,
                        self.workload.copies.vals_spec(),
                        self.handoffs.imported_sources.vals_spec(),
                        pre_gh,
                        self._ghost_priv@,
                        self._ghost_commit@,
                        b,
                    ));
                    lemma_seq_sum_push(Seq::empty(), bid, f_bid_count(b));
                    lemma_seq_sum_push(pre_holds, new_v, f_vec_bid_refs(b));
                };
            };
        }
    }

    pub(crate) fn holds_push(&mut self, holder: u64, bid: BlockId)
        requires
            old(self).inv(),
            held_at(old(self)._ghost_held@, bid) >= 1,
            seq_sum(old(self).store.cache.vals_spec(), f_entry_host_refs(bid)) == 1,
        ensures
            final(self).inv(),
            held_eq(final(self)._ghost_held@, held_dec(old(self)._ghost_held@, bid, 1)),
            final(self)._ghost_priv@ == old(self)._ghost_priv@,
            final(self)._ghost_commit@ == old(self)._ghost_commit@,
            keeps_outputs(*old(self), *final(self)),
            final(self).workload.now == old(self).workload.now,
            final(self).topology.regions@ == old(self).topology.regions@,
            final(self).workload.groups == old(self).workload.groups,
    {
        match self.store.holds.find(&holder) {
            Some(idx) => self.holds_push_existing(idx, bid),
            None => self.holds_push_new(holder, bid),
        }
    }

    pub(crate) fn holds_remove(&mut self, holder: u64) -> (res: Option<Vec<BlockId>>)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            match res {
                Some(blks) => forall|b: BlockId| #[trigger] held_at(final(self)._ghost_held@, b)
                    == held_at(old(self)._ghost_held@, b) + bid_seq_count(blks@, b),
                None => final(self)._ghost_held@ == old(self)._ghost_held@,
            },
            final(self)._ghost_priv@ == old(self)._ghost_priv@,
            final(self)._ghost_commit@ == old(self)._ghost_commit@,
            !final(self).store.holds.dom_spec().contains(holder),
            keeps_outputs(*old(self), *final(self)),
            final(self).workload.now == old(self).workload.now,
            final(self).topology.regions@ == old(self).topology.regions@,
            final(self).workload.groups == old(self).workload.groups,
    {
        let ghost pre_holds = self.store.holds.vals_spec();
        let ghost pre_gh = self._ghost_held@;
        let res = self.store.holds.remove(&holder);
        proof {
            reveal(crate::collections::dense_remove_vals_spec);
            if res.is_some() {
                let blks = res.unwrap();
                let idx = choose|idx: int|
                    0 <= idx < pre_holds.len()
                    && old(self).store.holds.keys_spec()[idx] == holder
                    && pre_holds[idx] == blks
                    && self.store.holds.vals_spec() =~= if idx == pre_holds.len() - 1 {
                        pre_holds.drop_last()
                    } else {
                        pre_holds.update(idx, pre_holds.last()).drop_last()
                    };
                self._ghost_held = Ghost(held_map_add(pre_gh, |b: BlockId| bid_seq_count(blks@, b)));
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
                        pre_holds,
                        self.handoffs.borrows.vals_spec(),
                        self.paging.placing.vals_spec(),
                        self.workload.copies.vals_spec(),
                        self.handoffs.imported_sources.vals_spec(),
                        b,
                    ));
                    lemma_seq_sum_swap_remove(pre_holds, idx, f_vec_bid_refs(b));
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
                            self.workload.owners.vals_spec(),
                            self.workload.groups.vals_spec(),
                            pre_holds,
                            self.workload.copies.vals_spec(),
                            self.handoffs.imported_sources.vals_spec(),
                            pre_gh,
                            self._ghost_priv@,
                            self._ghost_commit@,
                            b,
                        ));
                        lemma_seq_sum_swap_remove(pre_holds, idx, f_vec_bid_refs(b));
                    };
                };
            }
        }
        res
    }

}

} // verus!

//! What the KV program's moves hold: a move of host copies into Mooncake Store
//! (`crate::programs`) holds the copies it reads while its connector tasks run. A hold is a
//! reference to the block like a pin: eviction skips the block, and no reclaim returns its runs
//! while the hold stands. The holds of one holder end together, with its release.

use vstd::prelude::*;

#[cfg(verus_keep_ghost)]
use crate::collections::{lemma_seq_sum_at, lemma_seq_sum_concat, lemma_seq_sum_push};
use crate::key::Key;

use super::{BlockId, BufferPool, Memories};
#[cfg(verus_keep_ghost)]
use super::{
    bid_seq_count, block_roles_ok_fields, f_bid_count, f_entry_host_refs, f_entry_refs, held_at,
    held_eq, lemma_bid_seq_count_suffix_step,
};
#[cfg(verus_keep_ghost)]
use crate::collections::seq_sum;

verus! {

impl BufferPool {
    /// Holds for `holder` the host copies of `keys` that every epoch may use:
    /// a copy an epoch on trial made is its own until its update is
    /// committed (R8). Returns, for each key held, the place of its host
    /// block. A key without such a copy is left out.
    pub fn hold(&mut self, holder: u64, keys: &[Key]) -> (held: Vec<(Key, crate::storage::Page)>)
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
                held_eq(self.ghost_held@, old(self).ghost_held@),
                self.ghost_priv@ == old(self).ghost_priv@,
                self.ghost_commit@ == old(self).ghost_commit@,
                super::keeps_outputs(*old(self), *self),
                self.now == old(self).now,
                self.regions@.len() == old(self).regions@.len(),
                0 <= i <= keys@.len(),
            decreases keys@.len() - i,
        {
            let key = keys[i];
            let cidx_opt = self.cache_find(&key);
            let host_id: Option<BlockId> = match cidx_opt {
                Some(cidx) => match self.cache.val_at(cidx).host {
                    Some((block_id, None, _)) => {
                        proof {
                            lemma_seq_sum_at(
                                self.cache.vals_spec(),
                                cidx as int,
                                f_entry_refs(block_id),
                            );
                            lemma_seq_sum_at(
                                self.cache.vals_spec(),
                                cidx as int,
                                f_entry_host_refs(block_id),
                            );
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

    /// The host parts that hold the host copy of `key`, by host and part index: none for a key
    /// without one, and for a copy of groups that state no host parts.
    pub fn held_on(&self, key: &Key) -> Vec<(&str, u32)>
        requires
            self.inv(),
    {
        let mut out: Vec<(&str, u32)> = Vec::new();
        let block_id = match self.cache_get(key) {
            Some(entry) => match entry.host {
                Some((id, _, _)) => id,
                None => return out,
            },
            None => return out,
        };
        let valid = match self.block_valid(block_id).memories() {
            Some(m) => m,
            None => Memories::NONE,
        };
        let parts = valid.to_vec();
        let mut i: usize = 0;
        while i < parts.len()
            invariant
                self.inv(),
                0 <= i <= parts@.len(),
            decreases parts@.len() - i,
        {
            if let Some(found) = self.host_part(parts[i]) {
                out.push(found);
            }
            i = i + 1;
        }
        out
    }

    /// Ends every hold of `holder`; a block whose last holder this was is
    /// reclaimed. Returns whether the holder held anything.
    pub fn release_holds(&mut self, holder: u64) -> (changed: bool)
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
        let ghost after_rm = self.ghost_held@;
        proof {
            assert forall|b: BlockId| #[trigger] held_at(old(self).ghost_priv@, b) <= held_at(old(self).ghost_held@, b)
            by {
                assert(super::block_roles_ok_fields(
                    old(self).cache.vals_spec(),
                    old(self).owners.vals_spec(),
                    old(self).groups.vals_spec(),
                    old(self).holds.vals_spec(),
                    old(self).copies.vals_spec(),
                    old(self).imported_sources.vals_spec(),
                    old(self).ghost_held@,
                    old(self).ghost_priv@,
                    old(self).ghost_commit@,
                    b,
                ));
            };
            assert forall|b: BlockId| #[trigger] held_at(old(self).ghost_commit@, b) <= held_at(old(self).ghost_held@, b)
            by {
                assert(super::block_roles_ok_fields(
                    old(self).cache.vals_spec(),
                    old(self).owners.vals_spec(),
                    old(self).groups.vals_spec(),
                    old(self).holds.vals_spec(),
                    old(self).copies.vals_spec(),
                    old(self).imported_sources.vals_spec(),
                    old(self).ghost_held@,
                    old(self).ghost_priv@,
                    old(self).ghost_commit@,
                    b,
                ));
            };
        }
        let mut i: usize = 0;
        while i < blocks.len()
            invariant
                self.inv(),
                self.ghost_priv@ == old(self).ghost_priv@,
                self.ghost_commit@ == old(self).ghost_commit@,
                super::keeps_outputs(*old(self), *self),
                self.now == old(self).now,
                self.regions@.len() == old(self).regions@.len(),
                0 <= i <= blocks@.len(),
                forall|b: BlockId| #[trigger] held_at(old(self).ghost_priv@, b) <= held_at(old(self).ghost_held@, b),
                forall|b: BlockId| #[trigger] held_at(old(self).ghost_commit@, b) <= held_at(old(self).ghost_held@, b),
                forall|b: BlockId| #[trigger] held_at(after_rm, b)
                    == held_at(old(self).ghost_held@, b) + bid_seq_count(blocks@, b),
                forall|b: BlockId| #[trigger] held_at(self.ghost_held@, b)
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
                assert(held_at(self.ghost_held@, blocks@[i as int]) >= 1);
            }
            self.reclaim(blocks[i]);
            proof {
                assert(blocks@.subrange(0, i + 1).drop_last() =~= blocks@.subrange(0, i as int));
                assert(blocks@.subrange(0, i + 1).last() == blocks@[i as int]);
                assert forall|b: BlockId| #[trigger] held_at(self.ghost_held@, b)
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
}

} // verus!

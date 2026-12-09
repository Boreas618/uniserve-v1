//! Cross-session/cross-host imports, session-scoped import deduplication, lends, borrows, and traces.

use vstd::prelude::*;

use crate::collections::DenseMap;
#[cfg(verus_keep_ghost)]
use crate::collections::{
    lemma_seq_sum_at, lemma_seq_sum_concat, lemma_seq_sum_ext, lemma_seq_sum_push,
    lemma_seq_sum_remove, lemma_seq_sum_swap_remove, lemma_seq_sum_update, lemma_seq_sum_zero,
    seq_sum,
};
use crate::storage::{OwnerId, RequestId};

use super::BufferPool;
#[cfg(verus_keep_ghost)]
use super::invariants::*;
use super::lends;
#[cfg(verus_keep_ghost)]
use super::proofs::*;
use super::types::*;

verus! {

impl BufferPool {
    pub(crate) fn imports_find(&self, task: (QueueId, RequestId)) -> (res: Option<usize>)
        requires
            self.imports.wf(),
        ensures
            match res {
                Some(idx) => idx < self.imports.keys_spec().len()
                    && self.imports.keys_spec()[idx as int] == task
                    && self.imports.dom_spec().contains(task),
                None => !self.imports.dom_spec().contains(task),
            },
    {
        self.imports.find(&task)
    }

    pub(crate) fn imports_insert(&mut self, task: (QueueId, RequestId), imp: lends::Import)
        requires
            old(self).inv(),
            forall|ci: int|
                old(self).copies.dom_spec().contains(task)
                    && 0 <= ci < (#[trigger] old(self).copies.map_view()[task])@.len()
                ==> !is_worker_copy((#[trigger] old(self).copies.map_view()[task]@[ci])),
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
            final(self).copies == old(self).copies,
    {
        let _ = self.imports.insert(task, imp);
    }

    pub(crate) fn imports_remove(&mut self, task: (QueueId, RequestId)) -> Option<lends::Import>
        requires
            old(self).inv(),
        ensures
            final(self).imports.dom_spec().subset_of(old(self).imports.dom_spec()),
            final(self).sessions == old(self).sessions,
            final(self).imported_sources == old(self).imported_sources,
            final(self).inv(),
            final(self).ghost_held@ == old(self).ghost_held@,
            final(self).ghost_priv@ == old(self).ghost_priv@,
            final(self).ghost_commit@ == old(self).ghost_commit@,
            keeps_outputs(*old(self), *final(self)),
            final(self).now == old(self).now,
            final(self).regions@ == old(self).regions@,
            final(self).groups == old(self).groups,
            final(self).owners == old(self).owners,
            final(self).copies == old(self).copies,
            final(self).blocks@ == old(self).blocks@,
    {
        self.imports.remove(&task)
    }

    /// Number of active session-scoped cross-layout import deduplication entries across all open
    /// sessions (read-only observability for tests and verification harnesses).
    pub fn imported_source_count(&self) -> usize
        requires
            self.inv(),
    {
        self.imported_sources.len()
    }

    /// Number of active session-scoped cross-layout import deduplication entries owned by
    /// destination session `client`.
    pub fn imported_sources_for(&self, client: ClientId) -> usize
        requires
            self.inv(),
    {
        let mut count: usize = 0;
        let mut i: usize = 0;
        while i < self.imported_sources.len()
            invariant
                self.imported_sources.wf(),
                0 <= i <= self.imported_sources.keys_spec().len(),
                count <= i,
            decreases self.imported_sources.keys_spec().len() - i,
        {
            if self.imported_sources.key_at(i).client == client {
                count = count + 1;
            }
            i = i + 1;
        }
        count
    }

    /// Looks up the unique [`ImportSourceKey`] indexing `bid` in `self.imported_sources` in O(1).
    pub(crate) fn imported_source_key(&self, bid: BlockId) -> (res: Option<ImportSourceKey>)
        requires
            self.inv(),
        ensures
            match res {
                Some(k) => {
                    &&& self.imported_sources.dom_spec().contains(k)
                    &&& self.imported_sources.map_view()[k] == bid
                    &&& exists|i: int|
                        0 <= i < self.imported_sources.keys_spec().len()
                            && self.imported_sources.keys_spec()[i] == k
                            && self.imported_sources.vals_spec()[i] == bid
                }
                None => forall|i: int|
                    0 <= i < self.imported_sources.keys_spec().len()
                        ==> self.imported_sources.vals_spec()[i] != bid,
            },
    {
        proof {
            reveal(imported_by_block_wf);
        }
        let res = match self.imported_by_block.get(&bid) {
            Some(k) => Some(*k),
            None => None,
        };
        proof {
            self.imported_sources.lemma_wf_lens();
            match res {
                Some(k) => {
                    assert(self.imported_by_block.dom_spec().contains(bid));
                    assert(self.imported_by_block.map_view()[bid] == k);
                    assert(self.imported_sources.dom_spec().contains(k));
                    let i = choose|i: int|
                        0 <= i < self.imported_sources.keys_spec().len()
                            && self.imported_sources.keys_spec()[i] == k;
                    self.imported_sources.lemma_map_view_at(i);
                    assert(self.imported_sources.vals_spec()[i] == bid);
                }
                None => {
                    assert(!self.imported_by_block.dom_spec().contains(bid));
                    assert forall|i: int|
                        0 <= i < self.imported_sources.keys_spec().len()
                    implies self.imported_sources.vals_spec()[i] != bid by {
                        if self.imported_sources.vals_spec()[i] == bid {
                            self.imported_sources.lemma_map_view_at(i);
                            let k = self.imported_sources.keys_spec()[i];
                            assert(self.imported_sources.dom_spec().contains(k));
                            assert(self.imported_sources.map_view()[k] == bid);
                            assert(self.imported_by_block.dom_spec().contains(bid));
                        }
                    };
                }
            }
        }
        res
    }

    /// Looks up a session-scoped cross-layout import deduplication entry by `key`.
    pub(crate) fn imported_sources_find(&self, key: &ImportSourceKey) -> (res: Option<usize>)
        requires
            self.imported_sources.wf(),
        ensures
            match res {
                Some(idx) => idx < self.imported_sources.keys_spec().len()
                    && self.imported_sources.keys_spec()[idx as int] == *key
                    && self.imported_sources.dom_spec().contains(*key)
                    && self.imported_sources.map_view()[*key] == self.imported_sources.vals_spec()[idx as int],
                None => !self.imported_sources.dom_spec().contains(*key),
            },
    {
        let res = self.imported_sources.find(key);
        proof {
            if let Some(idx) = res {
                self.imported_sources.lemma_map_view_at(idx as int);
            }
        }
        res
    }

    /// Inserts `(key, bid)` into `self.imported_sources`, consuming one reference from
    /// `ghost_held(bid)`. The block must be freshly finished (neither private nor cached nor
    /// already indexed) and `key.client` must be an open session.
    pub(crate) fn imported_sources_insert(&mut self, key: ImportSourceKey, bid: BlockId)
        requires
            old(self).inv(),
            !old(self).imported_sources.dom_spec().contains(key),
            old(self).sessions.dom_spec().contains(key.client),
            held_at(old(self).ghost_held@, bid) >= 1,
            held_at(old(self).ghost_priv@, bid) == 0,
            held_at(old(self).ghost_commit@, bid) == 0,
            seq_sum(old(self).cache.vals_spec(), f_entry_device_refs(bid)) == 0,
            seq_sum(old(self).cache.vals_spec(), f_entry_host_refs(bid)) == 0,
            seq_sum(old(self).owners.vals_spec(), f_owner_slot_refs(bid)) == 0,
            seq_sum(old(self).owners.vals_spec(), f_owner_priv_refs(bid)) == 0,
            seq_sum(old(self).owners.vals_spec(), f_owner_shared_refs(bid)) == 0,
            seq_sum(old(self).groups.vals_spec(), f_group_commit_refs(bid)) == 0,
            seq_sum(old(self).copies.vals_spec(), f_copy_list_priv_write_refs(bid)) == 0,
            seq_sum(old(self).copies.vals_spec(), f_copy_list_slot_write_refs(bid)) == 0,
            seq_sum(old(self).imported_sources.vals_spec(), f_bid_count(bid)) == 0,
            (bid as int) < old(self).blocks@.len(),
            old(self).blocks@[bid as int].is_some(),
            old(self).blocks@[bid as int].unwrap().valid.nonempty_spec(),
            old(self).blocks@[bid as int].unwrap().has_storage_spec(),
        ensures
            final(self).inv(),
            held_eq(final(self).ghost_held@, held_dec(old(self).ghost_held@, bid, 1)),
            final(self).ghost_priv@ == old(self).ghost_priv@,
            final(self).ghost_commit@ == old(self).ghost_commit@,
            final(self).imported_sources.dom_spec().contains(key),
            final(self).imported_sources.map_view()[key] == bid,
            forall|k: ImportSourceKey| old(self).imported_sources.dom_spec().contains(k) ==>
                final(self).imported_sources.dom_spec().contains(k)
                && final(self).imported_sources.map_view()[k] == old(self).imported_sources.map_view()[k],
            keeps_pending_commits(*old(self), *final(self)),
            keeps_outputs(*old(self), *final(self)),
            final(self).now == old(self).now,
            final(self).regions@ == old(self).regions@,
            final(self).groups == old(self).groups,
            final(self).owners == old(self).owners,
            final(self).cache == old(self).cache,
            final(self).copies == old(self).copies,
            final(self).sessions == old(self).sessions,
            final(self).imports == old(self).imports,
            final(self).blocks@ == old(self).blocks@,
    {
        let ghost pre_keys = self.imported_sources.keys_spec();
        let ghost pre_vals = self.imported_sources.vals_spec();
        let ghost pre_fwd = self.imported_sources.map_view();
        let ghost pre_rev = self.imported_by_block.map_view();
        let ghost pre_gh = self.ghost_held@;
        proof {
            reveal(imported_by_block_wf);
            self.imported_sources.lemma_wf_lens();
            if pre_rev.dom().contains(bid) {
                let k0 = pre_rev[bid];
                assert(pre_fwd.dom().contains(k0));
                assert(pre_fwd[k0] == bid);
                let j = choose|j: int| 0 <= j < pre_keys.len() && pre_keys[j] == k0;
                self.imported_sources.lemma_map_view_at(j);
                lemma_seq_sum_at(pre_vals, j, f_bid_count(bid));
                assert(false);
            }
        }
        let _ = self.imported_sources.insert(key, bid);
        let _ = self.imported_by_block.insert(bid, key);
        proof {
            reveal(crate::collections::dense_insert_vals_spec);
            reveal(imported_by_block_wf);
            assert(self.imported_sources.map_view() =~= pre_fwd.insert(key, bid));
            assert(self.imported_by_block.map_view() =~= pre_rev.insert(bid, key));
            assert(imported_by_block_wf(
                self.imported_sources.map_view(),
                self.imported_by_block,
            )) by {
                assert forall|k2: ImportSourceKey|
                    #[trigger] self.imported_sources.map_view().dom().contains(k2)
                implies (
                    self.imported_by_block.map_view().dom().contains(self.imported_sources.map_view()[k2])
                    && self.imported_by_block.map_view()[self.imported_sources.map_view()[k2]] == k2
                ) by {
                    if k2 != key {
                        assert(pre_fwd.dom().contains(k2));
                        assert(pre_rev.dom().contains(pre_fwd[k2]));
                        assert(pre_fwd[k2] != bid);
                    }
                };
                assert forall|b2: BlockId|
                    #[trigger] self.imported_by_block.map_view().dom().contains(b2)
                implies (
                    self.imported_sources.map_view().dom().contains(self.imported_by_block.map_view()[b2])
                    && self.imported_sources.map_view()[self.imported_by_block.map_view()[b2]] == b2
                ) by {
                    if b2 != bid {
                        assert(pre_rev.dom().contains(b2));
                        assert(pre_fwd.dom().contains(pre_rev[b2]));
                        assert(pre_rev[b2] != key);
                    }
                };
            };
            self.ghost_held = Ghost(held_dec(pre_gh, bid, 1));
            assert(self.imported_sources.keys_spec() =~= pre_keys.push(key));
            assert(self.imported_sources.vals_spec() =~= pre_vals.push(bid));
            assert forall|b: BlockId| #[trigger] block_refs_ok_fields(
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
                b,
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
                    pre_vals,
                    b,
                ));
                lemma_seq_sum_push(pre_vals, bid, f_bid_count(b));
            };
            assert forall|b: BlockId| #[trigger] block_roles_ok_fields(
                self.cache.vals_spec(),
                self.owners.vals_spec(),
                self.groups.vals_spec(),
                self.holds.vals_spec(),
                self.copies.vals_spec(),
                self.imported_sources.vals_spec(),
                self.ghost_held@,
                self.ghost_priv@,
                self.ghost_commit@,
                b,
            ) by {
                assert(block_roles_ok_fields(
                    self.cache.vals_spec(),
                    self.owners.vals_spec(),
                    self.groups.vals_spec(),
                    self.holds.vals_spec(),
                    self.copies.vals_spec(),
                    pre_vals,
                    pre_gh,
                    self.ghost_priv@,
                    self.ghost_commit@,
                    b,
                ));
                lemma_seq_sum_push(pre_vals, bid, f_bid_count(b));
            };
            reveal(imported_sources_wf);
            assert forall|o: (ClientId, OwnerId)| !#[trigger] owner_pins(self.owners.map_view(), o, bid) by {
                lemma_no_owner_pins(&self.owners, o, bid);
            };
            assert forall|i: int| 0 <= i < self.imported_sources.keys_spec().len() implies
                imported_entry_wf(
                    #[trigger] self.imported_sources.keys_spec()[i],
                    self.imported_sources.vals_spec()[i],
                    self.blocks@,
                    self.owners.map_view(),
                    self.sessions.map_view(),
                )
            by {
                if i < pre_keys.len() {
                    assert(self.imported_sources.keys_spec()[i] == pre_keys[i]);
                    assert(self.imported_sources.vals_spec()[i] == pre_vals[i]);
                    assert(imported_entry_wf(
                        pre_keys[i],
                        pre_vals[i],
                        self.blocks@,
                        self.owners.map_view(),
                        self.sessions.map_view(),
                    ));
                } else {
                    assert(self.imported_sources.keys_spec()[i] == key);
                    assert(self.imported_sources.vals_spec()[i] == bid);
                }
            };
        }
    }

    /// Removes `key` from `self.imported_sources`, transferring its reference into `ghost_held`.
    /// Requires no owner currently mounts the indexed block as `Held::Shared`.
    pub(crate) fn imported_sources_remove(&mut self, key: &ImportSourceKey) -> (res: Option<BlockId>)
        requires
            old(self).inv(),
            old(self).imported_sources.dom_spec().contains(*key) ==>
                seq_sum(
                    old(self).owners.vals_spec(),
                    f_owner_shared_refs(old(self).imported_sources.map_view()[*key]),
                ) == 0,
        ensures
            final(self).inv(),
            !final(self).imported_sources.dom_spec().contains(*key),
            final(self).imported_sources.dom_spec().subset_of(old(self).imported_sources.dom_spec()),
            match res {
                Some(bid) => {
                    &&& old(self).imported_sources.dom_spec().contains(*key)
                    &&& old(self).imported_sources.map_view()[*key] == bid
                    &&& held_eq(final(self).ghost_held@, held_inc(old(self).ghost_held@, bid, 1))
                    &&& held_at(final(self).ghost_priv@, bid) < held_at(final(self).ghost_held@, bid)
                    &&& held_at(final(self).ghost_commit@, bid) < held_at(final(self).ghost_held@, bid)
                }
                None => {
                    &&& !old(self).imported_sources.dom_spec().contains(*key)
                    &&& final(self).ghost_held@ == old(self).ghost_held@
                }
            },
            final(self).ghost_priv@ == old(self).ghost_priv@,
            final(self).ghost_commit@ == old(self).ghost_commit@,
            keeps_pending_commits(*old(self), *final(self)),
            keeps_outputs(*old(self), *final(self)),
            final(self).now == old(self).now,
            final(self).regions@ == old(self).regions@,
            final(self).groups == old(self).groups,
            final(self).owners == old(self).owners,
            final(self).cache == old(self).cache,
            final(self).copies == old(self).copies,
            final(self).sessions == old(self).sessions,
            final(self).imports == old(self).imports,
            final(self).blocks@ == old(self).blocks@,
    {
        let _idx = match self.imported_sources.find(key) {
            Some(i) => i,
            None => return None,
        };
        let ghost pre_keys = self.imported_sources.keys_spec();
        let ghost pre_vals = self.imported_sources.vals_spec();
        let ghost pre_fwd = self.imported_sources.map_view();
        let ghost pre_rev = self.imported_by_block.map_view();
        let ghost pre_gh = self.ghost_held@;
        proof {
            reveal(imported_by_block_wf);
            self.imported_sources.lemma_map_view_at(_idx as int);
        }
        let bid = match self.imported_sources.remove(key) {
            Some(b) => b,
            None => return None,
        };
        let _ = self.imported_by_block.remove(&bid);
        proof {
            reveal(crate::collections::dense_remove_vals_spec);
            assert(self.imported_sources.map_view() =~= pre_fwd.remove(*key));
            assert(self.imported_by_block.map_view() =~= pre_rev.remove(bid));
            assert(imported_by_block_wf(
                self.imported_sources.map_view(),
                self.imported_by_block,
            )) by {
                assert forall|k2: ImportSourceKey|
                    #[trigger] self.imported_sources.map_view().dom().contains(k2)
                implies (
                    self.imported_by_block.map_view().dom().contains(self.imported_sources.map_view()[k2])
                    && self.imported_by_block.map_view()[self.imported_sources.map_view()[k2]] == k2
                ) by {
                    assert(k2 != *key);
                    assert(pre_fwd.dom().contains(k2));
                    assert(pre_rev.dom().contains(pre_fwd[k2]));
                    assert(pre_rev[pre_fwd[k2]] == k2);
                    assert(pre_fwd.dom().contains(*key));
                    assert(pre_fwd[*key] == bid);
                    assert(pre_rev[bid] == *key);
                    assert(pre_fwd[k2] != bid);
                };
                assert forall|b2: BlockId|
                    #[trigger] self.imported_by_block.map_view().dom().contains(b2)
                implies (
                    self.imported_sources.map_view().dom().contains(self.imported_by_block.map_view()[b2])
                    && self.imported_sources.map_view()[self.imported_by_block.map_view()[b2]] == b2
                ) by {
                    assert(b2 != bid);
                    assert(pre_rev.dom().contains(b2));
                    assert(pre_fwd.dom().contains(pre_rev[b2]));
                    assert(pre_fwd[pre_rev[b2]] == b2);
                    assert(pre_rev[b2] != *key);
                };
            };
            let rm_idx = choose|idx: int|
                0 <= idx < pre_vals.len()
                && pre_keys[idx] == *key
                && pre_vals[idx] == bid
                && self.imported_sources.vals_spec() =~= if idx == pre_vals.len() - 1 {
                    pre_vals.drop_last()
                } else {
                    pre_vals.update(idx, pre_vals.last()).drop_last()
                };
            self.ghost_held = Ghost(held_inc(pre_gh, bid, 1));
            assert forall|b: BlockId| #[trigger] block_refs_ok_fields(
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
                b,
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
                    pre_vals,
                    b,
                ));
                lemma_seq_sum_swap_remove(pre_vals, rm_idx, f_bid_count(b));
            };
            assert forall|b: BlockId| #[trigger] block_roles_ok_fields(
                self.cache.vals_spec(),
                self.owners.vals_spec(),
                self.groups.vals_spec(),
                self.holds.vals_spec(),
                self.copies.vals_spec(),
                self.imported_sources.vals_spec(),
                self.ghost_held@,
                self.ghost_priv@,
                self.ghost_commit@,
                b,
            ) by {
                assert(block_roles_ok_fields(
                    self.cache.vals_spec(),
                    self.owners.vals_spec(),
                    self.groups.vals_spec(),
                    self.holds.vals_spec(),
                    self.copies.vals_spec(),
                    pre_vals,
                    pre_gh,
                    self.ghost_priv@,
                    self.ghost_commit@,
                    b,
                ));
                lemma_seq_sum_swap_remove(pre_vals, rm_idx, f_bid_count(b));
            };
            assert(block_roles_ok_fields(
                self.cache.vals_spec(),
                self.owners.vals_spec(),
                self.groups.vals_spec(),
                self.holds.vals_spec(),
                self.copies.vals_spec(),
                pre_vals,
                pre_gh,
                self.ghost_priv@,
                self.ghost_commit@,
                bid,
            ));
            self.imported_sources.lemma_wf_lens();
            reveal(imported_sources_wf);
            assert forall|i: int| 0 <= i < self.imported_sources.keys_spec().len() implies
                imported_entry_wf(
                    #[trigger] self.imported_sources.keys_spec()[i],
                    self.imported_sources.vals_spec()[i],
                    self.blocks@,
                    self.owners.map_view(),
                    self.sessions.map_view(),
                )
            by {
                self.imported_sources.lemma_map_view_at(i);
                let k2 = self.imported_sources.keys_spec()[i];
                assert(old(self).imported_sources.dom_spec().contains(k2));
                let src = choose|j: int| 0 <= j < pre_keys.len() && pre_keys[j] == k2;
                old(self).imported_sources.lemma_map_view_at(src);
                assert(imported_entry_wf(
                    pre_keys[src],
                    pre_vals[src],
                    self.blocks@,
                    self.owners.map_view(),
                    self.sessions.map_view(),
                ));
                assert(self.imported_sources.vals_spec()[i] == pre_vals[src]);
            };
        }
        Some(bid)
    }

    /// Releases a stale `imported_sources` entry when `id` has only that one reference left
    /// (`refs == 1`) and either its predecessor session closed, its destination session closed, or
    /// its region is closed — transferring its reference to `ghost_held` so `reclaim` frees it.
    pub(crate) fn unimport_stale(&mut self, id: BlockId) -> (res: bool)
        requires
            old(self).inv(),
        ensures
            final(self).sessions == old(self).sessions,
            final(self).imports == old(self).imports,
            final(self).imported_sources.dom_spec().subset_of(old(self).imported_sources.dom_spec()),
            final(self).inv(),
            res ==> (
                held_at(old(self).ghost_held@, id) == 0
                && held_eq(final(self).ghost_held@, held_inc(old(self).ghost_held@, id, 1))
                && (id as int) < final(self).blocks@.len()
                && final(self).blocks@[id as int].is_some()
                && final(self).blocks@[id as int].unwrap().refs == 1
            ),
            !res ==> final(self).ghost_held@ == old(self).ghost_held@,
            final(self).cache == old(self).cache,
            final(self).ghost_priv@ == old(self).ghost_priv@,
            final(self).ghost_commit@ == old(self).ghost_commit@,
            keeps_outputs(*old(self), *final(self)),
            final(self).now == old(self).now,
            final(self).regions@ == old(self).regions@,
            final(self).groups == old(self).groups,
            final(self).owners == old(self).owners,
            final(self).copies == old(self).copies,
            final(self).blocks@ == old(self).blocks@,
    {
        if self.block_refs(id) != 1 {
            return false;
        }
        let mut found: Option<ImportSourceKey> = None;
        let mut i: usize = 0;
        while i < self.imported_sources.len()
            invariant
                self.inv(),
                (id as int) < self.blocks@.len()
                    && self.blocks@[id as int].is_some()
                    && self.blocks@[id as int].unwrap().refs == 1,
                0 <= i <= self.imported_sources.keys_spec().len(),
                match found {
                    Some(k) => self.imported_sources.dom_spec().contains(k)
                        && self.imported_sources.map_view()[k] == id,
                    None => true,
                },
            decreases self.imported_sources.keys_spec().len() - i,
        {
            if *self.imported_sources.val_at(i) == id {
                proof {
                    self.imported_sources.lemma_map_view_at(i as int);
                }
                found = Some(*self.imported_sources.key_at(i));
                break;
            }
            i = i + 1;
        }
        let key = match found {
            Some(k) => k,
            None => return false,
        };
        let region_closed = self.block_in_closed_region(id);
        let src_closed = self.sessions_find(key.source_client).is_none();
        let dst_closed = self.sessions_find(key.client).is_none();
        if !src_closed && !dst_closed && !region_closed {
            return false;
        }
        proof {
            self.imported_sources.lemma_wf_lens();
            let idx = choose|idx: int| 0 <= idx < self.imported_sources.keys_spec().len()
                && self.imported_sources.keys_spec()[idx] == key;
            self.imported_sources.lemma_map_view_at(idx);
            lemma_seq_sum_at(self.imported_sources.vals_spec(), idx, f_bid_count(id));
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
                id,
            ));
            lemma_subcounts_from_principal_refs(
                self.cache.vals_spec(),
                self.owners.vals_spec(),
                self.groups.vals_spec(),
                self.copies.vals_spec(),
                id,
            );
            assert(held_at(self.ghost_held@, id) == 0);
            assert(seq_sum(self.owners.vals_spec(), f_owner_shared_refs(id)) == 0);
        }
        let _ = self.imported_sources_remove(&key);
        true
    }

    /// Removes and reclaims every `imported_sources` entry owned by closing session `client`
    /// (`LeakedImportDedupOnClose` prevented), plus any unpinned (`refs == 1`) entry whose
    /// predecessor `source_client == client` is closing.
    pub(crate) fn clear_imported_for_client(&mut self, client: ClientId)
        requires
            old(self).inv(),
            forall|o: OwnerId| !old(self).owners.dom_spec().contains((client, o)),
        ensures
            final(self).inv(),
            held_eq(final(self).ghost_held@, old(self).ghost_held@),
            final(self).ghost_priv@ == old(self).ghost_priv@,
            final(self).ghost_commit@ == old(self).ghost_commit@,
            keeps_outputs(*old(self), *final(self)),
            final(self).now == old(self).now,
            final(self).regions@.len() == old(self).regions@.len(),
            final(self).groups == old(self).groups,
            final(self).owners == old(self).owners,
            final(self).copies == old(self).copies,
            final(self).sessions == old(self).sessions,
            final(self).imports == old(self).imports,
            forall|k: ImportSourceKey|
                final(self).imported_sources.dom_spec().contains(k) ==> k.client != client,
    {
        let mut drop_keys: Vec<ImportSourceKey> = Vec::new();
        let mut i: usize = 0;
        while i < self.imported_sources.len()
            invariant
                self.inv(),
                self.imported_sources == old(self).imported_sources,
                0 <= i <= self.imported_sources.keys_spec().len(),
                forall|j: int| 0 <= j < i && (#[trigger] self.imported_sources.keys_spec()[j]).client == client
                    ==> drop_keys@.contains(self.imported_sources.keys_spec()[j]),
            decreases self.imported_sources.keys_spec().len() - i,
        {
            let key = *self.imported_sources.key_at(i);
            let bid = *self.imported_sources.val_at(i);
            if key.client == client || (key.source_client == client && self.block_refs(bid) == 1) {
                let ghost pre_drop = drop_keys@;
                drop_keys.push(key);
                proof {
                    assert(drop_keys@[pre_drop.len() as int] == key);
                    assert(drop_keys@.contains(key));
                    assert forall|j: int| 0 <= j < i && (#[trigger] self.imported_sources.keys_spec()[j]).client == client
                        implies drop_keys@.contains(self.imported_sources.keys_spec()[j])
                    by {
                        let m = choose|m: int| 0 <= m < pre_drop.len()
                            && pre_drop[m] == self.imported_sources.keys_spec()[j];
                        assert(drop_keys@[m] == self.imported_sources.keys_spec()[j]);
                    };
                }
            }
            i = i + 1;
        }
        let mut k: usize = 0;
        while k < drop_keys.len()
            invariant
                self.inv(),
                held_eq(self.ghost_held@, old(self).ghost_held@),
                self.ghost_priv@ == old(self).ghost_priv@,
                self.ghost_commit@ == old(self).ghost_commit@,
                keeps_outputs(*old(self), *self),
                self.now == old(self).now,
                self.regions@.len() == old(self).regions@.len(),
                self.groups == old(self).groups,
                self.owners == old(self).owners,
                self.copies == old(self).copies,
                self.sessions == old(self).sessions,
                self.imports == old(self).imports,
                self.imported_sources.dom_spec().subset_of(old(self).imported_sources.dom_spec()),
                forall|o: OwnerId| !self.owners.dom_spec().contains((client, o)),
                0 <= k <= drop_keys@.len(),
                forall|m: int| 0 <= m < k && (#[trigger] drop_keys@[m]).client == client
                    ==> !self.imported_sources.dom_spec().contains(drop_keys@[m]),
            decreases drop_keys@.len() - k,
        {
            let key = drop_keys[k];
            if let Some(idx) = self.imported_sources_find(&key) {
                let bid = *self.imported_sources.val_at(idx);
                if key.client == client {
                    proof {
                        self.owners.lemma_wf_lens();
                        reveal(imported_sources_wf);
                        assert forall|oi: int| 0 <= oi < self.owners.vals_spec().len()
                            implies owner_shared_refs(#[trigger] self.owners.vals_spec()[oi], bid) == 0
                        by {
                            self.owners.lemma_map_view_at(oi);
                            let ok = self.owners.keys_spec()[oi];
                            if owner_shared_refs(self.owners.vals_spec()[oi], bid) > 0 {
                                assert(owner_pins(self.owners.map_view(), ok, bid));
                                assert(ok.0 == client);
                                assert(!self.owners.dom_spec().contains((client, ok.1)));
                            }
                        };
                        lemma_seq_sum_zero(self.owners.vals_spec(), f_owner_shared_refs(bid));
                    }
                    if let Some(rm) = self.imported_sources_remove(&key) {
                        self.reclaim(rm);
                    }
                } else if self.block_refs(bid) == 1 {
                    proof {
                        self.imported_sources.lemma_wf_lens();
                        lemma_seq_sum_at(self.imported_sources.vals_spec(), idx as int, f_bid_count(bid));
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
                        lemma_subcounts_from_principal_refs(
                            self.cache.vals_spec(),
                            self.owners.vals_spec(),
                            self.groups.vals_spec(),
                            self.copies.vals_spec(),
                            bid,
                        );
                        assert(seq_sum(self.owners.vals_spec(), f_owner_shared_refs(bid)) == 0);
                    }
                    if let Some(rm) = self.imported_sources_remove(&key) {
                        self.reclaim(rm);
                    }
                }
            }
            k = k + 1;
        }
        proof {
            assert forall|key: ImportSourceKey|
                self.imported_sources.dom_spec().contains(key) implies key.client != client
            by {
                if key.client == client {
                    assert(old(self).imported_sources.dom_spec().contains(key));
                    let j = choose|j: int| 0 <= j < old(self).imported_sources.keys_spec().len()
                        && old(self).imported_sources.keys_spec()[j] == key;
                    assert(drop_keys@.contains(old(self).imported_sources.keys_spec()[j]));
                    let m = choose|m: int| 0 <= m < drop_keys@.len() && drop_keys@[m] == key;
                    assert(!self.imported_sources.dom_spec().contains(drop_keys@[m]));
                }
            };
        }
    }

    /// Reclaims unpinned (`refs == 1`) `imported_sources` entries owned by `client` whose blocks
    /// reside in `region` when an allocation in `region` hits `Shortage`.
    ///
    /// Live owners (`refs >= 2`) keep their blocks undisturbed, other sessions' entries are
    /// untouched, and every freed page emits `Completion::Freed` to `client`'s allocator so
    /// shortage-parked imports and grows wake immediately instead of stranding unheld pre-copy
    /// blocks while the lender session is still open.
    pub(crate) fn evict_client_imported_in_region(&mut self, client: ClientId, region: u8)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            held_eq(final(self).ghost_held@, old(self).ghost_held@),
            final(self).ghost_priv@ == old(self).ghost_priv@,
            final(self).ghost_commit@ == old(self).ghost_commit@,
            keeps_outputs(*old(self), *final(self)),
            final(self).now == old(self).now,
            final(self).regions@.len() == old(self).regions@.len(),
            regions_units_le(old(self).regions@, final(self).regions@),
            final(self).groups == old(self).groups,
            final(self).owners == old(self).owners,
            final(self).copies == old(self).copies,
            final(self).sessions == old(self).sessions,
            final(self).imports == old(self).imports,
    {
        let mut stale: Vec<ImportSourceKey> = Vec::new();
        let mut i: usize = 0;
        while i < self.imported_sources.len()
            invariant
                self.inv(),
                0 <= i <= self.imported_sources.keys_spec().len(),
            decreases self.imported_sources.keys_spec().len() - i,
        {
            let key = *self.imported_sources.key_at(i);
            let bid = *self.imported_sources.val_at(i);
            if key.client == client
                && self.block_refs(bid) == 1
                && self.block_region(bid) == region
            {
                stale.push(key);
            }
            i = i + 1;
        }
        let mut k: usize = 0;
        while k < stale.len()
            invariant
                self.inv(),
                held_eq(self.ghost_held@, old(self).ghost_held@),
                self.ghost_priv@ == old(self).ghost_priv@,
                self.ghost_commit@ == old(self).ghost_commit@,
                keeps_outputs(*old(self), *self),
                self.now == old(self).now,
                self.regions@.len() == old(self).regions@.len(),
                regions_units_le(old(self).regions@, self.regions@),
                self.groups == old(self).groups,
                self.owners == old(self).owners,
                self.copies == old(self).copies,
                self.sessions == old(self).sessions,
                self.imports == old(self).imports,
                0 <= k <= stale@.len(),
            decreases stale@.len() - k,
        {
            let key = stale[k];
            if let Some(idx) = self.imported_sources_find(&key) {
                let bid = *self.imported_sources.val_at(idx);
                if self.block_refs(bid) == 1 {
                    proof {
                        lemma_seq_sum_at(self.imported_sources.vals_spec(), idx as int, f_bid_count(bid));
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
                        lemma_subcounts_from_principal_refs(
                            self.cache.vals_spec(),
                            self.owners.vals_spec(),
                            self.groups.vals_spec(),
                            self.copies.vals_spec(),
                            bid,
                        );
                        assert(seq_sum(self.owners.vals_spec(), f_owner_shared_refs(bid)) == 0);
                    }
                    if let Some(rm) = self.imported_sources_remove(&key) {
                        self.reclaim(rm);
                    }
                }
            }
            k = k + 1;
        }
    }

    pub(crate) fn traces_get(&self, task: (QueueId, RequestId)) -> Option<u64>
        requires
            self.traces.wf(),
    {
        match self.traces.get(&task) {
            Some(v) => Some(*v),
            None => None,
        }
    }

    pub(crate) fn traces_insert(&mut self, task: (QueueId, RequestId), trace: u64)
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
            final(self).copies == old(self).copies,
    {
        let _ = self.traces.insert(task, trace);
    }

    pub(crate) fn traces_remove(&mut self, task: (QueueId, RequestId)) -> Option<u64>
        requires
            old(self).inv(),
        ensures
            final(self).sessions == old(self).sessions,
            final(self).imports == old(self).imports,
            final(self).imported_sources == old(self).imported_sources,
            final(self).inv(),
            final(self).ghost_held@ == old(self).ghost_held@,
            final(self).ghost_priv@ == old(self).ghost_priv@,
            final(self).ghost_commit@ == old(self).ghost_commit@,
            keeps_outputs(*old(self), *final(self)),
            final(self).now == old(self).now,
            final(self).regions@ == old(self).regions@,
            final(self).groups == old(self).groups,
            final(self).owners == old(self).owners,
            final(self).copies == old(self).copies,
            final(self).blocks@ == old(self).blocks@,
            final(self).completions == old(self).completions,
            final(self).asked == old(self).asked,
    {
        self.traces.remove(&task)
    }

    pub(crate) fn lends_find(&self, client: ClientId, owner: OwnerId) -> (res: Option<usize>)
        requires
            self.lends.wf(),
        ensures
            match res {
                Some(idx) => idx < self.lends.keys_spec().len(),
                None => true,
            },
    {
        self.lends.find(&(client, owner))
    }

    pub(crate) fn lends_insert(&mut self, queue: QueueId, owner: OwnerId, deadline: u64)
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
            final(self).blocks@ == old(self).blocks@,
    {
        let _ = self.lends.insert((queue.0, owner), (deadline, queue.1));
    }

    /// Removes the lend of `client`'s owner `owner`; returns the queue pair that lent it, if
    /// one did.
    pub(crate) fn lends_remove(&mut self, client: ClientId, owner: OwnerId) -> Option<QueueId>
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
    {
        match self.lends.remove(&(client, owner)) {
            Some((_, queue)) => Some((client, queue)),
            None => None,
        }
    }

    pub(crate) fn lends_remove_client(&mut self, client: ClientId)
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
            final(self).copies == old(self).copies,
    {
        let mut kept: DenseMap<(ClientId, OwnerId), (u64, u16)> = DenseMap::new();
        let mut i: usize = 0;
        while i < self.lends.len()
            invariant
                self.inv(),
                self.ghost_held@ == old(self).ghost_held@,
                self.ghost_priv@ == old(self).ghost_priv@,
                self.ghost_commit@ == old(self).ghost_commit@,
                keeps_outputs(*old(self), *self),
                kept.wf(),
                0 <= i <= self.lends.keys_spec().len(),
            decreases self.lends.keys_spec().len() - i,
        {
            let k = *self.lends.key_at(i);
            if k.0 != client {
                let d = *self.lends.val_at(i);
                let _ = kept.insert(k, d);
            }
            i = i + 1;
        }
        self.lends = kept;
    }

    pub(crate) fn borrows_insert(
        &mut self,
        key: (u64, ClientId, OwnerId),
        held: Vec<BlockId>,
    ) -> (res: Option<Vec<BlockId>>)
        requires
            old(self).inv(),
            forall|b: BlockId| #[trigger] held_at(old(self).ghost_held@, b) >= bid_seq_count(held@, b),
            forall|b: BlockId| #[trigger] held_at(old(self).ghost_priv@, b) + bid_seq_count(held@, b)
                <= held_at(old(self).ghost_held@, b),
            forall|b: BlockId| #[trigger] held_at(old(self).ghost_commit@, b) + bid_seq_count(held@, b)
                <= held_at(old(self).ghost_held@, b),
        ensures
            final(self).inv(),
            forall|b: BlockId| #[trigger] held_at(final(self).ghost_held@, b) + bid_seq_count(held@, b)
                == held_at(old(self).ghost_held@, b)
                    + match res { Some(prev) => bid_seq_count(prev@, b), None => 0nat },
            final(self).ghost_priv@ == old(self).ghost_priv@,
            final(self).ghost_commit@ == old(self).ghost_commit@,
            !old(self).borrows.dom_spec().contains(key) ==> res.is_none(),
            keeps_outputs(*old(self), *final(self)),
            final(self).now == old(self).now,
            final(self).regions@ == old(self).regions@,
            final(self).groups == old(self).groups,
    {
        let ghost pre_borrows = self.borrows.vals_spec();
        let ghost pre_gh = self.ghost_held@;
        let ghost ins_held = held;
        let res = self.borrows.insert(key, held);
        proof {
            reveal(crate::collections::dense_insert_vals_spec);
            let sub_gh = held_map_sub(pre_gh, |b: BlockId| bid_seq_count(ins_held@, b));
            self.ghost_held = Ghost(if res.is_some() {
                let prev = res.unwrap();
                held_map_add(sub_gh, |b: BlockId| bid_seq_count(prev@, b))
            } else {
                sub_gh
            });
            if !res.is_some() {
                assert forall|b: BlockId| #[trigger] block_refs_ok_fields(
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
                    b,
                ) by {
                    assert(block_refs_ok_fields(
                        self.blocks@,
                        pre_gh,
                        self.cache.vals_spec(),
                        self.owners.vals_spec(),
                        self.groups.vals_spec(),
                        self.holds.vals_spec(),
                        pre_borrows,
                        self.placing.vals_spec(),
                        self.copies.vals_spec(),
                        self.imported_sources.vals_spec(),
                        b,
                    ));
                    lemma_seq_sum_push(pre_borrows, ins_held, f_vec_bid_refs(b));
                };
            } else {
                let prev = res.unwrap();
                let idx = choose|idx: int|
                    0 <= idx < pre_borrows.len()
                    && old(self).borrows.keys_spec()[idx] == key
                    && pre_borrows[idx] == prev
                    && self.borrows.vals_spec() =~= pre_borrows.update(idx, ins_held);
                assert forall|b: BlockId| #[trigger] block_refs_ok_fields(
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
                    b,
                ) by {
                    assert(block_refs_ok_fields(
                        self.blocks@,
                        pre_gh,
                        self.cache.vals_spec(),
                        self.owners.vals_spec(),
                        self.groups.vals_spec(),
                        self.holds.vals_spec(),
                        pre_borrows,
                        self.placing.vals_spec(),
                        self.copies.vals_spec(),
                        self.imported_sources.vals_spec(),
                        b,
                    ));
                    lemma_seq_sum_update(pre_borrows, idx, ins_held, f_vec_bid_refs(b));
                };
            }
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
        }
        res
    }

    pub(crate) fn borrows_remove(
        &mut self,
        key: (u64, ClientId, OwnerId),
    ) -> (res: Option<Vec<BlockId>>)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            match res {
                Some(blks) => forall|b: BlockId| #[trigger] held_at(final(self).ghost_held@, b)
                    == held_at(old(self).ghost_held@, b) + bid_seq_count(blks@, b),
                None => final(self).ghost_held@ == old(self).ghost_held@,
            },
            final(self).ghost_priv@ == old(self).ghost_priv@,
            final(self).ghost_commit@ == old(self).ghost_commit@,
            !final(self).borrows.dom_spec().contains(key),
            keeps_outputs(*old(self), *final(self)),
            final(self).now == old(self).now,
            final(self).regions@ == old(self).regions@,
            final(self).groups == old(self).groups,
    {
        let ghost pre_borrows = self.borrows.vals_spec();
        let ghost pre_gh = self.ghost_held@;
        let res = self.borrows.remove(&key);
        proof {
            reveal(crate::collections::dense_remove_vals_spec);
            old(self).borrows.lemma_wf_lens();
            if res.is_some() {
                let blks = res.unwrap();
                let idx = choose|idx: int|
                    0 <= idx < pre_borrows.len()
                    && old(self).borrows.keys_spec()[idx] == key
                    && pre_borrows[idx] == blks
                    && self.borrows.vals_spec() =~= if idx == pre_borrows.len() - 1 {
                        pre_borrows.drop_last()
                    } else {
                        pre_borrows.update(idx, pre_borrows.last()).drop_last()
                    };
                self.ghost_held = Ghost(held_map_add(pre_gh, |b: BlockId| bid_seq_count(blks@, b)));
                assert forall|b: BlockId| #[trigger] block_refs_ok_fields(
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
                    b,
                ) by {
                    assert(block_refs_ok_fields(
                        self.blocks@,
                        pre_gh,
                        self.cache.vals_spec(),
                        self.owners.vals_spec(),
                        self.groups.vals_spec(),
                        self.holds.vals_spec(),
                        pre_borrows,
                        self.placing.vals_spec(),
                        self.copies.vals_spec(),
                        self.imported_sources.vals_spec(),
                        b,
                    ));
                    lemma_seq_sum_swap_remove(pre_borrows, idx, f_vec_bid_refs(b));
                };
                assert forall|bid: BlockId|
                    held_at(self.ghost_priv@, bid) <= held_at(self.ghost_held@, bid)
                    && held_at(self.ghost_commit@, bid) <= held_at(self.ghost_held@, bid)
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
                        bid,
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
            }
        }
        res
    }


}

} // verus!

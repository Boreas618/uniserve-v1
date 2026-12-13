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
use super::invariants::{read_set_map_add_bids, read_set_map_sub_bids};
use super::lends;
#[cfg(verus_keep_ghost)]
use super::proofs::*;
use super::types::*;

verus! {

/// Cross-session and cross-host handoff tables: lends, imports, session-scoped import
/// deduplication (forward + reverse index), peer borrows, and trace spans owned by [`BufferPool`].
pub(crate) struct Handoffs {
    /// The lent owners, each with the end of its lease and the number, in its session, of the
    /// queue pair whose `Lend` took effect, which the lend's end is told to
    /// ([`crate::storage::Completion::Returned`]).
    pub(crate) lends: DenseMap<(ClientId, OwnerId), (u64, u16)>,
    /// What each import keeps until its task starts and ends.
    pub(crate) imports: DenseMap<(QueueId, RequestId), lends::Import>,
    /// Session-scoped cross-layout import deduplication index: maps an immutable source block
    /// imported into `(dst_client, dst_group, dst_class)` to its target [`BlockId`] without
    /// touching `BlockStore::cache`.
    pub(crate) imported_sources: DenseMap<ImportSourceKey, BlockId>,
    /// O(1) reverse index of [`Self::imported_sources`], mapping each indexed [`BlockId`] back
    /// to its unique [`ImportSourceKey`] (guaranteed unique by `imp <= 1`).
    pub(crate) imported_by_block: DenseMap<BlockId, ImportSourceKey>,
    /// The blocks of a lend another host's Storage Server borrowed.
    pub(crate) borrows: DenseMap<(u64, ClientId, OwnerId), Vec<BlockId>>,
    /// Active streaming follow imports keyed by their request `(queue, request)`.
    /// Holds zero [`BlockId`]s: in-flight copy blocks live in `workload.copies`, so ending or
    /// cancelling a follow structurally leaves zero block references.
    pub(crate) follows: DenseMap<(QueueId, RequestId), lends::Follow>,
    /// Active cross-host streaming follows served by this pool, keyed by `(peer, client, owner)`.
    /// Holds zero [`BlockId`]s: all borrowed source blocks live in [`Self::borrows`].
    pub(crate) peer_follows: DenseMap<(u64, ClientId, OwnerId), lends::PeerFollow>,
    /// The lends transferred to their importing session, each under the lender's name, which
    /// names one transfer at most. Holds zero [`BlockId`]s: each transfer's blocks live in
    /// [`Self::borrows`] under `(TRANSFERRED | to, lender)` ([`lends::Transfer`]); a list, since
    /// a transfer lives from a swapped lend's transfer to its import's end and few stand at once.
    pub(crate) transfers: Vec<((ClientId, OwnerId), lends::Transfer)>,
    /// The trace id of each import's request.
    pub(crate) traces: DenseMap<(QueueId, RequestId), u64>,
}

impl Handoffs {
    /// Structural invariant of lends, imports, bidirectional import-dedup indices, borrows,
    /// streaming follows, and traces.
    pub(crate) open spec fn wf(&self) -> bool {
        &&& self.lends.wf()
        &&& self.imports.wf()
        &&& self.imported_sources.wf()
        &&& imported_by_block_wf(
            self.imported_sources.map_view(),
            self.imported_by_block,
        )
        &&& self.borrows.wf()
        &&& self.follows.wf()
        &&& self.peer_follows.wf()
        &&& self.traces.wf()
    }

    pub(crate) fn new() -> (res: Self)
        ensures
            res.wf(),
            res.lends.dom_spec() =~= Set::empty(),
            res.imports.dom_spec() =~= Set::empty(),
            res.imported_sources.dom_spec() =~= Set::empty(),
            res.imported_sources.keys_spec() =~= Seq::empty(),
            res.imported_sources.vals_spec() =~= Seq::empty(),
            res.imported_by_block.dom_spec() =~= Set::empty(),
            res.borrows.dom_spec() =~= Set::empty(),
            res.borrows.keys_spec() =~= Seq::empty(),
            res.borrows.vals_spec() =~= Seq::empty(),
            res.follows.dom_spec() =~= Set::empty(),
            res.peer_follows.dom_spec() =~= Set::empty(),
            res.transfers@.len() == 0,
            res.traces.dom_spec() =~= Set::empty(),
    {
        let res = Self {
            lends: DenseMap::new(),
            imports: DenseMap::new(),
            imported_sources: DenseMap::new(),
            imported_by_block: DenseMap::new(),
            borrows: DenseMap::new(),
            follows: DenseMap::new(),
            peer_follows: DenseMap::new(),
            transfers: Vec::new(),
            traces: DenseMap::new(),
        };
        proof {
            reveal(imported_by_block_wf);
        }
        res
    }

    pub(crate) fn follows_find(&self, task: (QueueId, RequestId)) -> (res: Option<usize>)
        requires
            self.follows.wf(),
        ensures
            match res {
                Some(idx) => idx < self.follows.keys_spec().len()
                    && self.follows.keys_spec()[idx as int] == task
                    && self.follows.dom_spec().contains(task),
                None => !self.follows.dom_spec().contains(task),
            },
    {
        self.follows.find(&task)
    }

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

    /// Looks up the unique [`ImportSourceKey`] indexing `bid` in `self.imported_sources` in O(1).
    pub(crate) fn imported_source_key(&self, bid: BlockId) -> (res: Option<ImportSourceKey>)
        requires
            self.wf(),
        ensures
            match res {
                Some(k) => {
                    &&& self.imported_by_block.dom_spec().contains(bid)
                    &&& self.imported_sources.dom_spec().contains(k)
                    &&& self.imported_sources.map_view()[k] == bid
                    &&& exists|i: int|
                        0 <= i < self.imported_sources.keys_spec().len()
                            && self.imported_sources.keys_spec()[i] == k
                            && self.imported_sources.vals_spec()[i] == bid
                }
                None => {
                    &&& !self.imported_by_block.dom_spec().contains(bid)
                    &&& forall|i: int|
                        0 <= i < self.imported_sources.keys_spec().len()
                            ==> self.imported_sources.vals_spec()[i] != bid
                }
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

    pub(crate) fn traces_get(&self, task: (QueueId, RequestId)) -> Option<u64>
        requires
            self.traces.wf(),
    {
        match self.traces.get(&task) {
            Some(v) => Some(*v),
            None => None,
        }
    }

    /// The dense index of the lend of `client`'s `owner`; `None` exactly when no such lend stands.
    pub(crate) fn lends_find(&self, client: ClientId, owner: OwnerId) -> (res: Option<usize>)
        requires
            self.lends.wf(),
        ensures
            match res {
                Some(idx) => idx < self.lends.keys_spec().len(),
                None => true,
            },
            res.is_some() == self.lends.dom_spec().contains((client, owner)),
    {
        let res = self.lends.find(&(client, owner));
        proof {
            if let Some(idx) = res {
                self.lends.lemma_map_view_at(idx as int);
            }
        }
        res
    }

    /// Number of active session-scoped import deduplication entries across all open sessions.
    #[cfg(any(verus_keep_ghost, test, feature = "verification"))]
    pub(crate) fn imported_source_count(&self) -> usize
        requires
            self.imported_sources.wf(),
    {
        self.imported_sources.len()
    }

    /// Number of active session-scoped import deduplication entries owned by session `client`.
    #[cfg(any(verus_keep_ghost, test, feature = "verification"))]
    pub(crate) fn imported_sources_for(&self, client: ClientId) -> usize
        requires
            self.imported_sources.wf(),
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
}

impl BufferPool {
    pub(crate) fn imports_insert(&mut self, task: (QueueId, RequestId), imp: lends::Import)
        requires
            old(self).inv(),
            forall|ci: int|
                old(self).workload.copies.dom_spec().contains(task)
                    && 0 <= ci < (#[trigger] old(self).workload.copies.map_view()[task])@.len()
                ==> !is_worker_copy((#[trigger] old(self).workload.copies.map_view()[task]@[ci])),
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
            final(self).workload.copies == old(self).workload.copies,
            final(self).handoffs.borrows == old(self).handoffs.borrows,
            final(self).paging.placing == old(self).paging.placing,
            final(self).store.blocks@ == old(self).store.blocks@,
    {
        let _ = self.handoffs.imports.insert(task, imp);
    }

    pub(crate) fn imports_remove(&mut self, task: (QueueId, RequestId)) -> Option<lends::Import>
        requires
            old(self).inv(),
        ensures
            final(self).handoffs.imports.dom_spec().subset_of(old(self).handoffs.imports.dom_spec()),
            final(self).topology.sessions == old(self).topology.sessions,
            final(self).handoffs.imported_sources == old(self).handoffs.imported_sources,
            final(self).handoffs.borrows == old(self).handoffs.borrows,
            final(self).paging.placing == old(self).paging.placing,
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
            final(self).store.blocks@ == old(self).store.blocks@,
    {
        self.handoffs.imports.remove(&task)
    }

    /// Number of active session-scoped cross-layout import deduplication entries across all open
    /// sessions (read-only observability for tests and verification harnesses).
    #[cfg(any(verus_keep_ghost, test, feature = "verification"))]
    pub fn imported_source_count(&self) -> usize
        requires
            self.inv(),
    {
        self.handoffs.imported_source_count()
    }

    /// Number of active session-scoped cross-layout import deduplication entries owned by
    /// destination session `client`.
    #[cfg(any(verus_keep_ghost, test, feature = "verification"))]
    pub fn imported_sources_for(&self, client: ClientId) -> usize
        requires
            self.inv(),
    {
        self.handoffs.imported_sources_for(client)
    }

    /// Inserts `(key, bid)` into `self.handoffs.imported_sources`, consuming one reference from
    /// `ghost_held(bid)`. The block must be freshly finished (neither private nor cached nor
    /// already indexed) and `key.client` must be an open session.
    pub(crate) fn imported_sources_insert(&mut self, key: ImportSourceKey, bid: BlockId)
        requires
            old(self).inv(),
            !old(self).handoffs.imported_sources.dom_spec().contains(key),
            old(self).topology.sessions.dom_spec().contains(key.client),
            held_at(old(self)._ghost_held@, bid) >= 1,
            held_at(old(self)._ghost_priv@, bid) == 0,
            held_at(old(self)._ghost_commit@, bid) == 0,
            seq_sum(old(self).store.cache.vals_spec(), f_entry_device_refs(bid)) == 0,
            seq_sum(old(self).store.cache.vals_spec(), f_entry_host_refs(bid)) == 0,
            seq_sum(old(self).workload.owners.vals_spec(), f_owner_slot_refs(bid)) == 0,
            seq_sum(old(self).workload.owners.vals_spec(), f_owner_priv_refs(bid)) == 0,
            seq_sum(old(self).workload.owners.vals_spec(), f_owner_shared_refs(bid)) == 0,
            seq_sum(old(self).workload.groups.vals_spec(), f_group_commit_refs(bid)) == 0,
            seq_sum(old(self).workload.copies.vals_spec(), f_copy_list_priv_write_refs(bid)) == 0,
            seq_sum(old(self).workload.copies.vals_spec(), f_copy_list_slot_write_refs(bid)) == 0,
            seq_sum(old(self).handoffs.imported_sources.vals_spec(), f_bid_count(bid)) == 0,
            (bid as int) < old(self).store.blocks@.len(),
            old(self).store.blocks@[bid as int].is_some(),
            old(self).store.blocks@[bid as int].unwrap().valid.nonempty_spec(),
            old(self).store.blocks@[bid as int].unwrap().has_storage_spec(),
        ensures
            final(self).inv(),
            final(self).handoffs.lends == old(self).handoffs.lends,
            held_eq(final(self)._ghost_held@, held_dec(old(self)._ghost_held@, bid, 1)),
            final(self)._ghost_priv@ == old(self)._ghost_priv@,
            final(self)._ghost_commit@ == old(self)._ghost_commit@,
            final(self).handoffs.imported_sources.dom_spec().contains(key),
            final(self).handoffs.imported_sources.map_view()[key] == bid,
            forall|k: ImportSourceKey| old(self).handoffs.imported_sources.dom_spec().contains(k) ==>
                final(self).handoffs.imported_sources.dom_spec().contains(k)
                && final(self).handoffs.imported_sources.map_view()[k] == old(self).handoffs.imported_sources.map_view()[k],
            keeps_pending_commits(*old(self), *final(self)),
            keeps_outputs(*old(self), *final(self)),
            final(self).workload.now == old(self).workload.now,
            final(self).topology.regions@ == old(self).topology.regions@,
            final(self).workload.groups == old(self).workload.groups,
            final(self).workload.owners == old(self).workload.owners,
            final(self).store.cache == old(self).store.cache,
            final(self).workload.copies == old(self).workload.copies,
            final(self).topology.sessions == old(self).topology.sessions,
            final(self).handoffs.imports == old(self).handoffs.imports,
            final(self).handoffs.borrows == old(self).handoffs.borrows,
            final(self).paging.placing == old(self).paging.placing,
            final(self).store.blocks@ == old(self).store.blocks@,
    {
        let ghost pre_keys = self.handoffs.imported_sources.keys_spec();
        let ghost pre_vals = self.handoffs.imported_sources.vals_spec();
        let ghost pre_fwd = self.handoffs.imported_sources.map_view();
        let ghost pre_rev = self.handoffs.imported_by_block.map_view();
        let ghost pre_gh = self._ghost_held@;
        proof {
            reveal(imported_by_block_wf);
            self.handoffs.imported_sources.lemma_wf_lens();
            if pre_rev.dom().contains(bid) {
                let k0 = pre_rev[bid];
                assert(pre_fwd.dom().contains(k0));
                assert(pre_fwd[k0] == bid);
                let j = choose|j: int| 0 <= j < pre_keys.len() && pre_keys[j] == k0;
                self.handoffs.imported_sources.lemma_map_view_at(j);
                lemma_seq_sum_at(pre_vals, j, f_bid_count(bid));
                assert(false);
            }
        }
        let ghost pre_ui = self.read_sets.unheld_imported;
        let _ = self.handoffs.imported_sources.insert(key, bid);
        let _ = self.handoffs.imported_by_block.insert(bid, key);
        let region = self.store.region(bid);
        let is_unheld = self.store.refs(bid) == 1;
        proof {
            reveal(read_sets_inv_fields);
            reveal(unheld_imported_sound);
        }
        if is_unheld {
            self.read_sets.unheld_imported_add((key.client, region), key);
        }
        proof {
            reveal(crate::collections::dense_insert_vals_spec);
            reveal(imported_by_block_wf);
            assert(self.handoffs.imported_sources.map_view() =~= pre_fwd.insert(key, bid));
            assert(self.handoffs.imported_by_block.map_view() =~= pre_rev.insert(bid, key));
            assert(unheld_imported_sound(
                self.store.blocks@,
                self.handoffs.imported_sources,
                self.read_sets.unheld_imported,
            )) by {
                assert forall|k2: ImportSourceKey|
                    #[trigger] self.handoffs.imported_sources.dom_spec().contains(k2)
                implies {
                    let b2 = self.handoffs.imported_sources.map_view()[k2];
                    ((b2 as int) < self.store.blocks@.len()
                        && self.store.blocks@[b2 as int].is_some()
                        && self.store.blocks@[b2 as int].unwrap().refs == 1)
                        ==> unheld_imported_has(
                            self.read_sets.unheld_imported,
                            (k2.client, self.store.blocks@[b2 as int].unwrap().region_spec()),
                            k2,
                        )
                } by {
                    if k2 == key {
                        if self.store.blocks@[bid as int].unwrap().refs == 1 {
                            assert(is_unheld);
                            assert(region == self.store.blocks@[bid as int].unwrap().region_spec());
                            assert(unheld_imported_has(
                                self.read_sets.unheld_imported,
                                (key.client, region),
                                key,
                            ));
                        }
                    } else {
                        assert(pre_fwd.dom().contains(k2));
                        let b2 = pre_fwd[k2];
                        if (b2 as int) < self.store.blocks@.len()
                            && self.store.blocks@[b2 as int].is_some()
                            && self.store.blocks@[b2 as int].unwrap().refs == 1
                        {
                            assert(unheld_imported_has(
                                pre_ui,
                                (k2.client, self.store.blocks@[b2 as int].unwrap().region_spec()),
                                k2,
                            ));
                        }
                    }
                };
            };
            assert(imported_by_block_wf(
                self.handoffs.imported_sources.map_view(),
                self.handoffs.imported_by_block,
            )) by {
                assert forall|k2: ImportSourceKey|
                    #[trigger] self.handoffs.imported_sources.map_view().dom().contains(k2)
                implies (
                    self.handoffs.imported_by_block.map_view().dom().contains(self.handoffs.imported_sources.map_view()[k2])
                    && self.handoffs.imported_by_block.map_view()[self.handoffs.imported_sources.map_view()[k2]] == k2
                ) by {
                    if k2 != key {
                        assert(pre_fwd.dom().contains(k2));
                        assert(pre_rev.dom().contains(pre_fwd[k2]));
                        assert(pre_fwd[k2] != bid);
                    }
                };
                assert forall|b2: BlockId|
                    #[trigger] self.handoffs.imported_by_block.map_view().dom().contains(b2)
                implies (
                    self.handoffs.imported_sources.map_view().dom().contains(self.handoffs.imported_by_block.map_view()[b2])
                    && self.handoffs.imported_sources.map_view()[self.handoffs.imported_by_block.map_view()[b2]] == b2
                ) by {
                    if b2 != bid {
                        assert(pre_rev.dom().contains(b2));
                        assert(pre_fwd.dom().contains(pre_rev[b2]));
                        assert(pre_rev[b2] != key);
                    }
                };
            };
            self._ghost_held = Ghost(held_dec(pre_gh, bid, 1));
            assert(self.handoffs.imported_sources.keys_spec() =~= pre_keys.push(key));
            assert(self.handoffs.imported_sources.vals_spec() =~= pre_vals.push(bid));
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
                    self.paging.placing.vals_spec(),
                    self.workload.copies.vals_spec(),
                    pre_vals,
                    b,
                ));
                lemma_seq_sum_push(pre_vals, bid, f_bid_count(b));
            };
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
                    self.store.holds.vals_spec(),
                    self.workload.copies.vals_spec(),
                    pre_vals,
                    pre_gh,
                    self._ghost_priv@,
                    self._ghost_commit@,
                    b,
                ));
                lemma_seq_sum_push(pre_vals, bid, f_bid_count(b));
            };
            reveal(imported_sources_wf);
            assert forall|o: (ClientId, OwnerId)| !#[trigger] owner_pins(self.workload.owners.map_view(), o, bid) by {
                lemma_no_owner_pins(&self.workload.owners, o, bid);
            };
            assert forall|i: int| 0 <= i < self.handoffs.imported_sources.keys_spec().len() implies
                imported_entry_wf(
                    #[trigger] self.handoffs.imported_sources.keys_spec()[i],
                    self.handoffs.imported_sources.vals_spec()[i],
                    self.store.blocks@,
                    self.workload.owners.map_view(),
                    self.topology.sessions.map_view(),
                )
            by {
                if i < pre_keys.len() {
                    assert(self.handoffs.imported_sources.keys_spec()[i] == pre_keys[i]);
                    assert(self.handoffs.imported_sources.vals_spec()[i] == pre_vals[i]);
                    assert(imported_entry_wf(
                        pre_keys[i],
                        pre_vals[i],
                        self.store.blocks@,
                        self.workload.owners.map_view(),
                        self.topology.sessions.map_view(),
                    ));
                } else {
                    assert(self.handoffs.imported_sources.keys_spec()[i] == key);
                    assert(self.handoffs.imported_sources.vals_spec()[i] == bid);
                }
            };
            super::lemma_extents_unheld_sound_imported_insert(
                self.paging.ledgers.map_view(),
                self.paging.places.map_view(),
                self.store.blocks@,
                self.store.cache.vals_spec(),
                pre_rev.dom(),
                self.handoffs.imported_by_block.dom_spec(),
                bid,
            );
        }
        self.mark_block_unheld(bid);
    }

    /// Removes `key` from `self.handoffs.imported_sources`, transferring its reference into `ghost_held`.
    /// Requires no owner currently mounts the indexed block as `Held::Shared`.
    pub(crate) fn imported_sources_remove(&mut self, key: &ImportSourceKey) -> (res: Option<BlockId>)
        requires
            old(self).inv(),
            old(self).handoffs.imported_sources.dom_spec().contains(*key) ==>
                seq_sum(
                    old(self).workload.owners.vals_spec(),
                    f_owner_shared_refs(old(self).handoffs.imported_sources.map_view()[*key]),
                ) == 0,
        ensures
            final(self).inv(),
            !final(self).handoffs.imported_sources.dom_spec().contains(*key),
            final(self).handoffs.imported_sources.dom_spec().subset_of(old(self).handoffs.imported_sources.dom_spec()),
            match res {
                Some(bid) => {
                    &&& old(self).handoffs.imported_sources.dom_spec().contains(*key)
                    &&& old(self).handoffs.imported_sources.map_view()[*key] == bid
                    &&& held_eq(final(self)._ghost_held@, held_inc(old(self)._ghost_held@, bid, 1))
                    &&& held_at(final(self)._ghost_priv@, bid) < held_at(final(self)._ghost_held@, bid)
                    &&& held_at(final(self)._ghost_commit@, bid) < held_at(final(self)._ghost_held@, bid)
                }
                None => {
                    &&& !old(self).handoffs.imported_sources.dom_spec().contains(*key)
                    &&& final(self)._ghost_held@ == old(self)._ghost_held@
                }
            },
            final(self)._ghost_priv@ == old(self)._ghost_priv@,
            final(self)._ghost_commit@ == old(self)._ghost_commit@,
            keeps_pending_commits(*old(self), *final(self)),
            keeps_outputs(*old(self), *final(self)),
            final(self).workload.now == old(self).workload.now,
            final(self).topology.regions@ == old(self).topology.regions@,
            final(self).workload.groups == old(self).workload.groups,
            final(self).workload.owners == old(self).workload.owners,
            final(self).store.cache == old(self).store.cache,
            final(self).workload.copies == old(self).workload.copies,
            final(self).topology.sessions == old(self).topology.sessions,
            final(self).handoffs.imports == old(self).handoffs.imports,
            final(self).handoffs.borrows == old(self).handoffs.borrows,
            final(self).handoffs.lends == old(self).handoffs.lends,
            final(self).paging.placing == old(self).paging.placing,
            final(self).store.blocks@ == old(self).store.blocks@,
    {
        let _idx = match self.handoffs.imported_sources.find(key) {
            Some(i) => i,
            None => return None,
        };
        let target_bid = *self.handoffs.imported_sources.val_at(_idx);
        self.clear_block_unheld(target_bid);
        let ghost pre_keys = self.handoffs.imported_sources.keys_spec();
        let ghost pre_vals = self.handoffs.imported_sources.vals_spec();
        let ghost pre_fwd = self.handoffs.imported_sources.map_view();
        let ghost pre_rev = self.handoffs.imported_by_block.map_view();
        let ghost pre_gh = self._ghost_held@;
        proof {
            reveal(imported_by_block_wf);
            self.handoffs.imported_sources.lemma_map_view_at(_idx as int);
        }
        let ghost pre_ui = self.read_sets.unheld_imported;
        let bid = match self.handoffs.imported_sources.remove(key) {
            Some(b) => b,
            None => return None,
        };
        let _ = self.handoffs.imported_by_block.remove(&bid);
        let region = self.store.region(bid);
        let bucket_key = (key.client, region);
        proof {
            reveal(read_sets_inv_fields);
            reveal(unheld_imported_sound);
        }
        self.read_sets.unheld_imported_remove(bucket_key, key);
        proof {
            reveal(crate::collections::dense_remove_vals_spec);
            assert(self.handoffs.imported_sources.map_view() =~= pre_fwd.remove(*key));
            assert(self.handoffs.imported_by_block.map_view() =~= pre_rev.remove(bid));
            assert(bid == target_bid);
            assert(unheld_imported_sound(
                self.store.blocks@,
                self.handoffs.imported_sources,
                self.read_sets.unheld_imported,
            )) by {
                assert forall|k2: ImportSourceKey|
                    #[trigger] self.handoffs.imported_sources.dom_spec().contains(k2)
                implies {
                    let b2 = self.handoffs.imported_sources.map_view()[k2];
                    ((b2 as int) < self.store.blocks@.len()
                        && self.store.blocks@[b2 as int].is_some()
                        && self.store.blocks@[b2 as int].unwrap().refs == 1)
                        ==> unheld_imported_has(
                            self.read_sets.unheld_imported,
                            (k2.client, self.store.blocks@[b2 as int].unwrap().region_spec()),
                            k2,
                        )
                } by {
                    assert(k2 != *key);
                    assert(pre_fwd.dom().contains(k2));
                    let b2 = pre_fwd[k2];
                    if (b2 as int) < self.store.blocks@.len()
                        && self.store.blocks@[b2 as int].is_some()
                        && self.store.blocks@[b2 as int].unwrap().refs == 1
                    {
                        assert(unheld_imported_has(
                            pre_ui,
                            (k2.client, self.store.blocks@[b2 as int].unwrap().region_spec()),
                            k2,
                        ));
                    }
                };
            };
            super::lemma_extents_unheld_sound_imported_remove(
                self.paging.ledgers.map_view(),
                self.paging.places.map_view(),
                self.store.blocks@,
                self.store.cache.vals_spec(),
                pre_rev.dom(),
                self.handoffs.imported_by_block.dom_spec(),
                bid,
            );
            assert(imported_by_block_wf(
                self.handoffs.imported_sources.map_view(),
                self.handoffs.imported_by_block,
            )) by {
                assert forall|k2: ImportSourceKey|
                    #[trigger] self.handoffs.imported_sources.map_view().dom().contains(k2)
                implies (
                    self.handoffs.imported_by_block.map_view().dom().contains(self.handoffs.imported_sources.map_view()[k2])
                    && self.handoffs.imported_by_block.map_view()[self.handoffs.imported_sources.map_view()[k2]] == k2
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
                    #[trigger] self.handoffs.imported_by_block.map_view().dom().contains(b2)
                implies (
                    self.handoffs.imported_sources.map_view().dom().contains(self.handoffs.imported_by_block.map_view()[b2])
                    && self.handoffs.imported_sources.map_view()[self.handoffs.imported_by_block.map_view()[b2]] == b2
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
                && self.handoffs.imported_sources.vals_spec() =~= if idx == pre_vals.len() - 1 {
                    pre_vals.drop_last()
                } else {
                    pre_vals.update(idx, pre_vals.last()).drop_last()
                };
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
                    self.workload.owners.vals_spec(),
                    self.workload.groups.vals_spec(),
                    self.store.holds.vals_spec(),
                    self.handoffs.borrows.vals_spec(),
                    self.paging.placing.vals_spec(),
                    self.workload.copies.vals_spec(),
                    pre_vals,
                    b,
                ));
                lemma_seq_sum_swap_remove(pre_vals, rm_idx, f_bid_count(b));
            };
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
                    self.store.holds.vals_spec(),
                    self.workload.copies.vals_spec(),
                    pre_vals,
                    pre_gh,
                    self._ghost_priv@,
                    self._ghost_commit@,
                    b,
                ));
                lemma_seq_sum_swap_remove(pre_vals, rm_idx, f_bid_count(b));
            };
            assert(block_roles_ok_fields(
                self.store.cache.vals_spec(),
                self.workload.owners.vals_spec(),
                self.workload.groups.vals_spec(),
                self.store.holds.vals_spec(),
                self.workload.copies.vals_spec(),
                pre_vals,
                pre_gh,
                self._ghost_priv@,
                self._ghost_commit@,
                bid,
            ));
            self.handoffs.imported_sources.lemma_wf_lens();
            reveal(imported_sources_wf);
            assert forall|i: int| 0 <= i < self.handoffs.imported_sources.keys_spec().len() implies
                imported_entry_wf(
                    #[trigger] self.handoffs.imported_sources.keys_spec()[i],
                    self.handoffs.imported_sources.vals_spec()[i],
                    self.store.blocks@,
                    self.workload.owners.map_view(),
                    self.topology.sessions.map_view(),
                )
            by {
                self.handoffs.imported_sources.lemma_map_view_at(i);
                let k2 = self.handoffs.imported_sources.keys_spec()[i];
                assert(old(self).handoffs.imported_sources.dom_spec().contains(k2));
                let src = choose|j: int| 0 <= j < pre_keys.len() && pre_keys[j] == k2;
                old(self).handoffs.imported_sources.lemma_map_view_at(src);
                assert(imported_entry_wf(
                    pre_keys[src],
                    pre_vals[src],
                    self.store.blocks@,
                    self.workload.owners.map_view(),
                    self.topology.sessions.map_view(),
                ));
                assert(self.handoffs.imported_sources.vals_spec()[i] == pre_vals[src]);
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
            final(self).topology.sessions == old(self).topology.sessions,
            final(self).handoffs.imports == old(self).handoffs.imports,
            final(self).handoffs.imported_sources.dom_spec().subset_of(old(self).handoffs.imported_sources.dom_spec()),
            final(self).inv(),
            res ==> (
                held_at(old(self)._ghost_held@, id) == 0
                && held_eq(final(self)._ghost_held@, held_inc(old(self)._ghost_held@, id, 1))
                && (id as int) < final(self).store.blocks@.len()
                && final(self).store.blocks@[id as int].is_some()
                && final(self).store.blocks@[id as int].unwrap().refs == 1
            ),
            !res ==> final(self)._ghost_held@ == old(self)._ghost_held@,
            final(self).store.cache == old(self).store.cache,
            final(self)._ghost_priv@ == old(self)._ghost_priv@,
            final(self)._ghost_commit@ == old(self)._ghost_commit@,
            keeps_outputs(*old(self), *final(self)),
            final(self).workload.now == old(self).workload.now,
            final(self).topology.regions@ == old(self).topology.regions@,
            final(self).workload.groups == old(self).workload.groups,
            final(self).workload.owners == old(self).workload.owners,
            final(self).workload.copies == old(self).workload.copies,
            final(self).handoffs.borrows == old(self).handoffs.borrows,
            final(self).handoffs.lends == old(self).handoffs.lends,
            final(self).paging.placing == old(self).paging.placing,
            final(self).store.blocks@ == old(self).store.blocks@,
    {
        if self.store.refs(id) != 1 {
            return false;
        }
        // O(1) lookup via the verified reverse index (`imported_by_block`) instead of scanning
        // `imported_sources` on every `reclaim` `refs: 2 -> 1` transition.
        let key = match self.handoffs.imported_source_key(id) {
            Some(k) => k,
            None => return false,
        };
        let region_closed = self.block_in_closed_region(id);
        let src_closed = self.topology.sessions_find(key.source_client).is_none();
        let dst_closed = self.topology.sessions_find(key.client).is_none();
        if !src_closed && !dst_closed && !region_closed {
            return false;
        }
        proof {
            self.handoffs.imported_sources.lemma_wf_lens();
            let idx = choose|idx: int| 0 <= idx < self.handoffs.imported_sources.keys_spec().len()
                && self.handoffs.imported_sources.keys_spec()[idx] == key;
            self.handoffs.imported_sources.lemma_map_view_at(idx);
            lemma_seq_sum_at(self.handoffs.imported_sources.vals_spec(), idx, f_bid_count(id));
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
                id,
            ));
            lemma_subcounts_from_principal_refs(
                self.store.cache.vals_spec(),
                self.workload.owners.vals_spec(),
                self.workload.groups.vals_spec(),
                self.workload.copies.vals_spec(),
                id,
            );
            assert(held_at(self._ghost_held@, id) == 0);
            assert(seq_sum(self.workload.owners.vals_spec(), f_owner_shared_refs(id)) == 0);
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
            forall|o: OwnerId| !old(self).workload.owners.dom_spec().contains((client, o)),
        ensures
            final(self).inv(),
            held_eq(final(self)._ghost_held@, old(self)._ghost_held@),
            final(self)._ghost_priv@ == old(self)._ghost_priv@,
            final(self)._ghost_commit@ == old(self)._ghost_commit@,
            keeps_outputs(*old(self), *final(self)),
            final(self).workload.now == old(self).workload.now,
            final(self).topology.regions@.len() == old(self).topology.regions@.len(),
            final(self).workload.groups == old(self).workload.groups,
            final(self).workload.owners == old(self).workload.owners,
            final(self).workload.copies == old(self).workload.copies,
            final(self).topology.sessions == old(self).topology.sessions,
            final(self).paging.placing == old(self).paging.placing,
            final(self).handoffs.imports == old(self).handoffs.imports,
            forall|k: ImportSourceKey|
                final(self).handoffs.imported_sources.dom_spec().contains(k) ==> k.client != client,
    {
        let mut drop_keys: Vec<ImportSourceKey> = Vec::new();
        let mut i: usize = 0;
        while i < self.handoffs.imported_sources.len()
            invariant
                self.inv(),
                self.handoffs.imported_sources == old(self).handoffs.imported_sources,
                0 <= i <= self.handoffs.imported_sources.keys_spec().len(),
                forall|j: int| 0 <= j < i && (#[trigger] self.handoffs.imported_sources.keys_spec()[j]).client == client
                    ==> drop_keys@.contains(self.handoffs.imported_sources.keys_spec()[j]),
            decreases self.handoffs.imported_sources.keys_spec().len() - i,
        {
            let key = *self.handoffs.imported_sources.key_at(i);
            let bid = *self.handoffs.imported_sources.val_at(i);
            if key.client == client || (key.source_client == client && self.store.refs(bid) == 1) {
                let ghost pre_drop = drop_keys@;
                drop_keys.push(key);
                proof {
                    assert(drop_keys@[pre_drop.len() as int] == key);
                    assert(drop_keys@.contains(key));
                    assert forall|j: int| 0 <= j < i && (#[trigger] self.handoffs.imported_sources.keys_spec()[j]).client == client
                        implies drop_keys@.contains(self.handoffs.imported_sources.keys_spec()[j])
                    by {
                        let m = choose|m: int| 0 <= m < pre_drop.len()
                            && pre_drop[m] == self.handoffs.imported_sources.keys_spec()[j];
                        assert(drop_keys@[m] == self.handoffs.imported_sources.keys_spec()[j]);
                    };
                }
            }
            i = i + 1;
        }
        let mut k: usize = 0;
        while k < drop_keys.len()
            invariant
                self.inv(),
                held_eq(self._ghost_held@, old(self)._ghost_held@),
                self._ghost_priv@ == old(self)._ghost_priv@,
                self._ghost_commit@ == old(self)._ghost_commit@,
                keeps_outputs(*old(self), *self),
                self.workload.now == old(self).workload.now,
                self.topology.regions@.len() == old(self).topology.regions@.len(),
                self.workload.groups == old(self).workload.groups,
                self.workload.owners == old(self).workload.owners,
                self.workload.copies == old(self).workload.copies,
                self.topology.sessions == old(self).topology.sessions,
                self.paging.placing == old(self).paging.placing,
                self.handoffs.imports == old(self).handoffs.imports,
                self.handoffs.imported_sources.dom_spec().subset_of(old(self).handoffs.imported_sources.dom_spec()),
                forall|o: OwnerId| !self.workload.owners.dom_spec().contains((client, o)),
                0 <= k <= drop_keys@.len(),
                forall|m: int| 0 <= m < k && (#[trigger] drop_keys@[m]).client == client
                    ==> !self.handoffs.imported_sources.dom_spec().contains(drop_keys@[m]),
            decreases drop_keys@.len() - k,
        {
            let key = drop_keys[k];
            if let Some(idx) = self.handoffs.imported_sources_find(&key) {
                let bid = *self.handoffs.imported_sources.val_at(idx);
                if key.client == client {
                    proof {
                        self.workload.owners.lemma_wf_lens();
                        reveal(imported_sources_wf);
                        assert forall|oi: int| 0 <= oi < self.workload.owners.vals_spec().len()
                            implies owner_shared_refs(#[trigger] self.workload.owners.vals_spec()[oi], bid) == 0
                        by {
                            self.workload.owners.lemma_map_view_at(oi);
                            let ok = self.workload.owners.keys_spec()[oi];
                            if owner_shared_refs(self.workload.owners.vals_spec()[oi], bid) > 0 {
                                assert(owner_pins(self.workload.owners.map_view(), ok, bid));
                                assert(ok.0 == client);
                                assert(!self.workload.owners.dom_spec().contains((client, ok.1)));
                            }
                        };
                        lemma_seq_sum_zero(self.workload.owners.vals_spec(), f_owner_shared_refs(bid));
                    }
                    if let Some(rm) = self.imported_sources_remove(&key) {
                        self.reclaim(rm);
                    }
                } else if self.store.refs(bid) == 1 {
                    proof {
                        self.handoffs.imported_sources.lemma_wf_lens();
                        lemma_seq_sum_at(self.handoffs.imported_sources.vals_spec(), idx as int, f_bid_count(bid));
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
                        lemma_subcounts_from_principal_refs(
                            self.store.cache.vals_spec(),
                            self.workload.owners.vals_spec(),
                            self.workload.groups.vals_spec(),
                            self.workload.copies.vals_spec(),
                            bid,
                        );
                        assert(seq_sum(self.workload.owners.vals_spec(), f_owner_shared_refs(bid)) == 0);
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
                self.handoffs.imported_sources.dom_spec().contains(key) implies key.client != client
            by {
                if key.client == client {
                    assert(old(self).handoffs.imported_sources.dom_spec().contains(key));
                    let j = choose|j: int| 0 <= j < old(self).handoffs.imported_sources.keys_spec().len()
                        && old(self).handoffs.imported_sources.keys_spec()[j] == key;
                    assert(drop_keys@.contains(old(self).handoffs.imported_sources.keys_spec()[j]));
                    let m = choose|m: int| 0 <= m < drop_keys@.len() && drop_keys@[m] == key;
                    assert(!self.handoffs.imported_sources.dom_spec().contains(drop_keys@[m]));
                }
            };
        }
    }

    /// Removes a stale `(bucket_key, key)` entry from `self.read_sets.unheld_imported` in O(1)
    /// when `key` is no longer an unheld (`refs == 1`) `imported_sources` entry in `bucket_key`.
    fn prune_unheld_imported(&mut self, bucket_key: (ClientId, u8), key: &ImportSourceKey)
        requires
            old(self).inv(),
            old(self).handoffs.imported_sources.dom_spec().contains(*key) ==> {
                let bid = old(self).handoffs.imported_sources.map_view()[*key];
                !((bid as int) < old(self).store.blocks@.len()
                    && old(self).store.blocks@[bid as int].is_some()
                    && old(self).store.blocks@[bid as int].unwrap().refs == 1
                    && (key.client, old(self).store.blocks@[bid as int].unwrap().region_spec())
                        == bucket_key)
            },
        ensures
            final(self).inv(),
            final(self).store == old(self).store,
            final(self).topology == old(self).topology,
            final(self).workload == old(self).workload,
            final(self).handoffs == old(self).handoffs,
            final(self).paging == old(self).paging,
            final(self).outbox == old(self).outbox,
            final(self)._ghost_held@ == old(self)._ghost_held@,
            final(self)._ghost_priv@ == old(self)._ghost_priv@,
            final(self)._ghost_commit@ == old(self)._ghost_commit@,
            final(self)._ghost_closing@ == old(self)._ghost_closing@,
    {
        let ghost pre_ui = self.read_sets.unheld_imported;
        proof {
            reveal(read_sets_inv_fields);
            reveal(unheld_imported_sound);
        }
        self.read_sets.unheld_imported_remove(bucket_key, key);
        proof {
            assert(unheld_imported_sound(
                self.store.blocks@,
                self.handoffs.imported_sources,
                self.read_sets.unheld_imported,
            )) by {
                assert forall|k2: ImportSourceKey|
                    #[trigger] self.handoffs.imported_sources.dom_spec().contains(k2)
                implies {
                    let b2 = self.handoffs.imported_sources.map_view()[k2];
                    ((b2 as int) < self.store.blocks@.len()
                        && self.store.blocks@[b2 as int].is_some()
                        && self.store.blocks@[b2 as int].unwrap().refs == 1)
                        ==> unheld_imported_has(
                            self.read_sets.unheld_imported,
                            (k2.client, self.store.blocks@[b2 as int].unwrap().region_spec()),
                            k2,
                        )
                } by {
                    let b2 = self.handoffs.imported_sources.map_view()[k2];
                    if (b2 as int) < self.store.blocks@.len()
                        && self.store.blocks@[b2 as int].is_some()
                        && self.store.blocks@[b2 as int].unwrap().refs == 1
                    {
                        let bk2 = (k2.client, self.store.blocks@[b2 as int].unwrap().region_spec());
                        assert(unheld_imported_has(pre_ui, bk2, k2));
                        if k2 == *key {
                            assert(bk2 != bucket_key);
                        }
                    }
                };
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
            held_eq(final(self)._ghost_held@, old(self)._ghost_held@),
            final(self)._ghost_priv@ == old(self)._ghost_priv@,
            final(self)._ghost_commit@ == old(self)._ghost_commit@,
            keeps_outputs(*old(self), *final(self)),
            final(self).workload.now == old(self).workload.now,
            final(self).topology.regions@.len() == old(self).topology.regions@.len(),
            regions_units_le(old(self).topology.regions@, final(self).topology.regions@),
            final(self).workload.groups == old(self).workload.groups,
            final(self).workload.owners == old(self).workload.owners,
            final(self).workload.copies == old(self).workload.copies,
            final(self).topology.sessions == old(self).topology.sessions,
            final(self).paging.placing == old(self).paging.placing,
            final(self).handoffs.imports == old(self).handoffs.imports,
            reclaim_frame(*old(self), *final(self)),
    {
        let bucket_key = (client, region);
        proof {
            reveal(read_sets_inv_fields);
            reveal(unheld_imported_sound);
        }
        let bidx = match self.read_sets.unheld_imported.find(&bucket_key) {
            Some(i) => i,
            None => return,
        };
        let mut stale: Vec<ImportSourceKey> = Vec::new();
        {
            proof {
                self.read_sets.unheld_imported.lemma_map_view_at(bidx as int);
            }
            let bucket = self.read_sets.unheld_imported.val_at(bidx);
            let n = bucket.len();
            let mut i: usize = 0;
            while i < n
                invariant
                    bucket.wf(),
                    n == bucket.keys_spec().len(),
                    0 <= i <= n,
                decreases n - i,
            {
                stale.push(*bucket.key_at(i));
                i = i + 1;
            }
        }
        let mut k: usize = 0;
        while k < stale.len()
            invariant
                self.inv(),
                held_eq(self._ghost_held@, old(self)._ghost_held@),
                self._ghost_priv@ == old(self)._ghost_priv@,
                self._ghost_commit@ == old(self)._ghost_commit@,
                keeps_outputs(*old(self), *self),
                self.workload.now == old(self).workload.now,
                self.topology.regions@.len() == old(self).topology.regions@.len(),
                regions_units_le(old(self).topology.regions@, self.topology.regions@),
                self.workload.groups == old(self).workload.groups,
                self.workload.owners == old(self).workload.owners,
                self.workload.copies == old(self).workload.copies,
                self.topology.sessions == old(self).topology.sessions,
                self.paging.placing == old(self).paging.placing,
                self.handoffs.imports == old(self).handoffs.imports,
                reclaim_frame(*old(self), *self),
                0 <= k <= stale@.len(),
            decreases stale@.len() - k,
        {
            let key = stale[k];
            match self.handoffs.imported_sources_find(&key) {
                Some(idx) => {
                    let bid = *self.handoffs.imported_sources.val_at(idx);
                    let r = self.store.refs(bid);
                    let reg = self.store.region(bid);
                    if r == 1 && reg == region {
                        proof {
                            lemma_seq_sum_at(
                                self.handoffs.imported_sources.vals_spec(),
                                idx as int,
                                f_bid_count(bid),
                            );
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
                            lemma_subcounts_from_principal_refs(
                                self.store.cache.vals_spec(),
                                self.workload.owners.vals_spec(),
                                self.workload.groups.vals_spec(),
                                self.workload.copies.vals_spec(),
                                bid,
                            );
                            assert(seq_sum(self.workload.owners.vals_spec(), f_owner_shared_refs(bid)) == 0);
                        }
                        if let Some(rm) = self.imported_sources_remove(&key) {
                            self.reclaim(rm);
                        }
                    } else {
                        proof {
                            self.handoffs.imported_sources.lemma_map_view_at(idx as int);
                            assert(self.handoffs.imported_sources.map_view()[key] == bid);
                            if (bid as int) < self.store.blocks@.len()
                                && self.store.blocks@[bid as int].is_some()
                            {
                                assert(r == self.store.blocks@[bid as int].unwrap().refs);
                                assert(reg == self.store.blocks@[bid as int].unwrap().region_spec());
                                assert(r != 1 || reg != region);
                                assert(r != 1 || (key.client, reg) != (client, region));
                            }
                        }
                        self.prune_unheld_imported((client, region), &key);
                    }
                }
                None => {
                    self.prune_unheld_imported((client, region), &key);
                }
            }
            k = k + 1;
        }
    }

    pub(crate) fn traces_insert(&mut self, task: (QueueId, RequestId), trace: u64)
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
    {
        let _ = self.handoffs.traces.insert(task, trace);
    }

    pub(crate) fn traces_remove(&mut self, task: (QueueId, RequestId)) -> Option<u64>
        requires
            old(self).inv(),
        ensures
            final(self).topology.sessions == old(self).topology.sessions,
            final(self).handoffs.imports == old(self).handoffs.imports,
            final(self).handoffs.imported_sources == old(self).handoffs.imported_sources,
            final(self).handoffs.borrows == old(self).handoffs.borrows,
            final(self).paging.placing == old(self).paging.placing,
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
            final(self).store.blocks@ == old(self).store.blocks@,
            final(self).outbox.completions == old(self).outbox.completions,
            final(self).outbox.asked == old(self).outbox.asked,
    {
        self.handoffs.traces.remove(&task)
    }

    pub(crate) fn lends_insert(&mut self, queue: QueueId, owner: OwnerId, deadline: u64)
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
            final(self).workload.copies == old(self).workload.copies,
            final(self).handoffs.borrows == old(self).handoffs.borrows,
            final(self).paging.placing == old(self).paging.placing,
            final(self).store.blocks@ == old(self).store.blocks@,
    {
        let ghost pre_lends = self.handoffs.lends.dom_spec();
        let _ = self.handoffs.lends.insert((queue.0, owner), (deadline, queue.1));
        proof {
            // More lends keep every owner that names a host block lent.
            lemma_host_blocks_lent(
                self.workload.owners.map_view(),
                pre_lends,
                self.store.blocks@,
                self.topology.regions@,
                self.workload.owners.map_view(),
                self.handoffs.lends.dom_spec(),
                self.store.blocks@,
                self.topology.regions@,
            );
        }
    }

    /// Removes the lend of `client`'s owner `owner`, which is gone already (a lend ends only with
    /// its owner, so that no owner outlives its lend holding a host block); returns the queue pair
    /// that lent it, if one did.
    pub(crate) fn lends_remove(&mut self, client: ClientId, owner: OwnerId) -> Option<QueueId>
        requires
            old(self).inv(),
            !old(self).workload.owners.dom_spec().contains((client, owner)),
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
            final(self).handoffs.borrows == old(self).handoffs.borrows,
            final(self).paging.placing == old(self).paging.placing,
            final(self).store.blocks@ == old(self).store.blocks@,
    {
        let ghost pre_lends = self.handoffs.lends.dom_spec();
        let res = match self.handoffs.lends.remove(&(client, owner)) {
            Some((_, queue)) => Some((client, queue)),
            None => None,
        };
        proof {
            lemma_host_blocks_lent(
                self.workload.owners.map_view(),
                pre_lends,
                self.store.blocks@,
                self.topology.regions@,
                self.workload.owners.map_view(),
                self.handoffs.lends.dom_spec(),
                self.store.blocks@,
                self.topology.regions@,
            );
        }
        res
    }

    /// Removes every lend of session `client`, whose owners are gone already.
    pub(crate) fn lends_remove_client(&mut self, client: ClientId)
        requires
            old(self).inv(),
            forall|o: (ClientId, OwnerId)| #[trigger] old(self).workload.owners.dom_spec().contains(o) ==> o.0 != client,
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
    {
        let mut kept: DenseMap<(ClientId, OwnerId), (u64, u16)> = DenseMap::new();
        let mut i: usize = 0;
        while i < self.handoffs.lends.len()
            invariant
                self.inv(),
                self._ghost_held@ == old(self)._ghost_held@,
                self._ghost_priv@ == old(self)._ghost_priv@,
                self._ghost_commit@ == old(self)._ghost_commit@,
                keeps_outputs(*old(self), *self),
                kept.wf(),
                0 <= i <= self.handoffs.lends.keys_spec().len(),
                self.handoffs.lends == old(self).handoffs.lends,
                forall|j: int| 0 <= j < i && (#[trigger] self.handoffs.lends.keys_spec()[j]).0 != client
                    ==> kept.dom_spec().contains(self.handoffs.lends.keys_spec()[j]),
            decreases self.handoffs.lends.keys_spec().len() - i,
        {
            let k = *self.handoffs.lends.key_at(i);
            if k.0 != client {
                let d = *self.handoffs.lends.val_at(i);
                let _ = kept.insert(k, d);
            }
            i = i + 1;
        }
        let ghost pre_lends = self.handoffs.lends.dom_spec();
        self.handoffs.lends = kept;
        proof {
            // Every lend of another session stays, and no owner of `client` remains.
            old(self).handoffs.lends.lemma_wf_lens();
            assert forall|o: (ClientId, OwnerId)| self.workload.owners.map_view().dom().contains(o)
                implies o.0 != client
            by {
                assert(old(self).workload.owners.dom_spec().contains(o));
            };
            assert forall|o: (ClientId, OwnerId)| pre_lends.contains(o) && o.0 != client
                implies #[trigger] self.handoffs.lends.dom_spec().contains(o)
            by {
                let j = choose|j: int| 0 <= j < old(self).handoffs.lends.keys_spec().len()
                    && old(self).handoffs.lends.keys_spec()[j] == o;
                assert(old(self).handoffs.lends.keys_spec()[j].0 != client);
            };
            lemma_host_blocks_lent(
                self.workload.owners.map_view(),
                pre_lends,
                self.store.blocks@,
                self.topology.regions@,
                self.workload.owners.map_view(),
                self.handoffs.lends.dom_spec(),
                self.store.blocks@,
                self.topology.regions@,
            );
        }
    }

    pub(crate) fn borrows_insert(
        &mut self,
        key: (u64, ClientId, OwnerId),
        held: Vec<BlockId>,
    ) -> (res: Option<Vec<BlockId>>)
        requires
            old(self).inv(),
            forall|b: BlockId| #[trigger] held_at(old(self)._ghost_held@, b) >= bid_seq_count(held@, b),
            forall|b: BlockId| #[trigger] held_at(old(self)._ghost_priv@, b) + bid_seq_count(held@, b)
                <= held_at(old(self)._ghost_held@, b),
            forall|b: BlockId| #[trigger] held_at(old(self)._ghost_commit@, b) + bid_seq_count(held@, b)
                <= held_at(old(self)._ghost_held@, b),
        ensures
            final(self).inv(),
            forall|b: BlockId| #[trigger] held_at(final(self)._ghost_held@, b) + bid_seq_count(held@, b)
                == held_at(old(self)._ghost_held@, b)
                    + match res { Some(prev) => bid_seq_count(prev@, b), None => 0nat },
            final(self)._ghost_priv@ == old(self)._ghost_priv@,
            final(self)._ghost_commit@ == old(self)._ghost_commit@,
            final(self)._ghost_closing@ == old(self)._ghost_closing@,
            !old(self).handoffs.borrows.dom_spec().contains(key) ==> res.is_none(),
            final(self).handoffs.borrows.dom_spec() =~= old(self).handoffs.borrows.dom_spec().insert(key),
            final(self).handoffs.borrows.map_view() =~= old(self).handoffs.borrows.map_view().insert(key, held),
            keeps_outputs(*old(self), *final(self)),
            final(self).workload.now == old(self).workload.now,
            final(self).topology.regions@ == old(self).topology.regions@,
            final(self).topology.sessions == old(self).topology.sessions,
            final(self).workload.groups == old(self).workload.groups,
            final(self).workload.owners == old(self).workload.owners,
            final(self).workload.copies == old(self).workload.copies,
            final(self).store.blocks@ == old(self).store.blocks@,
            final(self).store.cache == old(self).store.cache,
            final(self).store.holds == old(self).store.holds,
            final(self).paging.placing == old(self).paging.placing,
            final(self).handoffs.transfers == old(self).handoffs.transfers,
            final(self).handoffs.imported_sources == old(self).handoffs.imported_sources,
            final(self).handoffs.lends == old(self).handoffs.lends,
    {
        let ghost pre_borrows = self.handoffs.borrows.vals_spec();
        let ghost pre_read_sets = self.read_sets.borrow_counts;
        let ghost pre_overflowed = self.read_sets.borrow_overflowed;
        let ghost pre_recheck = self.read_sets.held_ends_recheck;
        let ghost pre_gh = self._ghost_held@;
        let ghost ins_held = held;
        proof {
            reveal(read_sets_inv_fields);
            reveal(read_sets_sound);
            reveal(held_ends_sound);
        }
        read_set_map_add_bids(
            &self.store.blocks,
            &held,
            &mut self.read_sets.borrow_counts,
            &mut self.read_sets.borrow_overflowed,
        );
        let ghost mid_read_sets = self.read_sets.borrow_counts;
        let ghost mid_overflowed = self.read_sets.borrow_overflowed;
        let res = self.handoffs.borrows.insert(key, held);
        if let Some(ref prev) = res {
            proof {
                reveal(crate::collections::dense_insert_vals_spec);
                reveal(read_sets_sound);
                let idx = choose|idx: int|
                    0 <= idx < pre_borrows.len()
                    && old(self).handoffs.borrows.keys_spec()[idx] == key
                    && pre_borrows[idx] == *prev
                    && self.handoffs.borrows.vals_spec() =~= pre_borrows.update(idx, ins_held);
                if !mid_overflowed {
                    assert(!pre_overflowed);
                    assert forall|s: BlockId|
                        #[trigger] read_set_map_count(self.read_sets.borrow_counts, s)
                            >= bid_list_set_count(self.store.blocks@, prev@, s)
                    by {
                        assert(read_set_map_count(pre_read_sets, s)
                            == seq_sum(pre_borrows, f_bid_list_set_count(self.store.blocks@, s)));
                        lemma_seq_sum_at(pre_borrows, idx, f_bid_list_set_count(self.store.blocks@, s));
                    };
                }
            }
            read_set_map_sub_bids(
                &self.store.blocks,
                prev,
                &mut self.read_sets.borrow_counts,
                self.read_sets.borrow_overflowed,
                &self.read_sets.held_end_sets,
                &mut self.read_sets.held_ends_recheck,
            );
        }
        proof {
            reveal(crate::collections::dense_insert_vals_spec);
            reveal(read_sets_inv_fields);
            reveal(read_sets_sound);
            reveal(held_ends_sound);
            if !res.is_some() {
                assert forall|set: BlockId|
                    seq_sum(self.handoffs.borrows.vals_spec(), f_bid_list_set_count(self.store.blocks@, set))
                        == seq_sum(pre_borrows, f_bid_list_set_count(self.store.blocks@, set))
                            + bid_list_set_count(self.store.blocks@, ins_held@, set)
                by {
                    lemma_seq_sum_push(pre_borrows, ins_held, f_bid_list_set_count(self.store.blocks@, set));
                };
                if !self.read_sets.borrow_overflowed {
                    assert(!pre_overflowed);
                    assert forall|set: BlockId|
                        #[trigger] read_set_map_count(self.read_sets.borrow_counts, set)
                            == seq_sum(self.handoffs.borrows.vals_spec(), f_bid_list_set_count(self.store.blocks@, set))
                    by {
                        assert(read_set_map_count(pre_read_sets, set)
                            == seq_sum(pre_borrows, f_bid_list_set_count(self.store.blocks@, set)));
                    };
                }
                if !self.read_sets.held_ends_recheck {
                    assert forall|i: int| 0 <= i < self.paging.held_ends@.len() implies {
                        let e = #[trigger] self.paging.held_ends@[i];
                        &&& self.paging.ledgers.dom_spec().contains(e.ledger)
                        &&& match self.paging.ledgers.map_view()[e.ledger].spec_flight_set(e.id) {
                            Some(set) => {
                                &&& self.read_sets.held_end_sets.dom_spec().contains(set)
                                &&& (seq_sum(self.workload.copies.vals_spec(), f_copy_list_read_set_count(self.store.blocks@, set)) > 0
                                    || seq_sum(self.handoffs.borrows.vals_spec(), f_bid_list_set_count(self.store.blocks@, set)) > 0)
                            }
                            None => false,
                        }
                    } by {
                        let e = self.paging.held_ends@[i];
                        if let Some(set) = self.paging.ledgers.map_view()[e.ledger].spec_flight_set(e.id) {
                            assert(seq_sum(self.handoffs.borrows.vals_spec(), f_bid_list_set_count(self.store.blocks@, set))
                                >= seq_sum(pre_borrows, f_bid_list_set_count(self.store.blocks@, set)));
                        }
                    };
                }
            } else {
                let prev = res.unwrap();
                let idx = choose|idx: int|
                    0 <= idx < pre_borrows.len()
                    && old(self).handoffs.borrows.keys_spec()[idx] == key
                    && pre_borrows[idx] == prev
                    && self.handoffs.borrows.vals_spec() =~= pre_borrows.update(idx, ins_held);
                assert forall|set: BlockId|
                    seq_sum(self.handoffs.borrows.vals_spec(), f_bid_list_set_count(self.store.blocks@, set))
                        + bid_list_set_count(self.store.blocks@, prev@, set)
                        == seq_sum(pre_borrows, f_bid_list_set_count(self.store.blocks@, set))
                            + bid_list_set_count(self.store.blocks@, ins_held@, set)
                by {
                    lemma_seq_sum_update(pre_borrows, idx, ins_held, f_bid_list_set_count(self.store.blocks@, set));
                };
                if !self.read_sets.borrow_overflowed {
                    assert(!mid_overflowed && !pre_overflowed);
                    assert forall|set: BlockId|
                        #[trigger] read_set_map_count(self.read_sets.borrow_counts, set)
                            == seq_sum(self.handoffs.borrows.vals_spec(), f_bid_list_set_count(self.store.blocks@, set))
                    by {
                        assert(read_set_map_count(pre_read_sets, set)
                            == seq_sum(pre_borrows, f_bid_list_set_count(self.store.blocks@, set)));
                        assert(read_set_map_count(mid_read_sets, set)
                            == read_set_map_count(pre_read_sets, set)
                                + bid_list_set_count(self.store.blocks@, ins_held@, set));
                    };
                }
                if !self.read_sets.held_ends_recheck {
                    assert(!pre_recheck && !mid_overflowed && !pre_overflowed);
                    assert forall|i: int| 0 <= i < self.paging.held_ends@.len() implies {
                        let e = #[trigger] self.paging.held_ends@[i];
                        &&& self.paging.ledgers.dom_spec().contains(e.ledger)
                        &&& match self.paging.ledgers.map_view()[e.ledger].spec_flight_set(e.id) {
                            Some(set) => {
                                &&& self.read_sets.held_end_sets.dom_spec().contains(set)
                                &&& (seq_sum(self.workload.copies.vals_spec(), f_copy_list_read_set_count(self.store.blocks@, set)) > 0
                                    || seq_sum(self.handoffs.borrows.vals_spec(), f_bid_list_set_count(self.store.blocks@, set)) > 0)
                            }
                            None => false,
                        }
                    } by {
                        let e = self.paging.held_ends@[i];
                        if let Some(set) = self.paging.ledgers.map_view()[e.ledger].spec_flight_set(e.id) {
                            assert(self.read_sets.held_end_sets.dom_spec().contains(set));
                            if seq_sum(pre_borrows, f_bid_list_set_count(self.store.blocks@, set)) > 0 {
                                assert(read_set_map_count(pre_read_sets, set) > 0);
                                assert(read_set_map_count(mid_read_sets, set) > 0);
                                assert(read_set_map_count(self.read_sets.borrow_counts, set) > 0);
                            }
                        }
                    };
                }
            }
            let sub_gh = held_map_sub(pre_gh, |b: BlockId| bid_seq_count(ins_held@, b));
            self._ghost_held = Ghost(if res.is_some() {
                let prev = res.unwrap();
                held_map_add(sub_gh, |b: BlockId| bid_seq_count(prev@, b))
            } else {
                sub_gh
            });
            if !res.is_some() {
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
                        pre_borrows,
                        self.paging.placing.vals_spec(),
                        self.workload.copies.vals_spec(),
                        self.handoffs.imported_sources.vals_spec(),
                        b,
                    ));
                    lemma_seq_sum_push(pre_borrows, ins_held, f_vec_bid_refs(b));
                };
            } else {
                let prev = res.unwrap();
                let idx = choose|idx: int|
                    0 <= idx < pre_borrows.len()
                    && old(self).handoffs.borrows.keys_spec()[idx] == key
                    && pre_borrows[idx] == prev
                    && self.handoffs.borrows.vals_spec() =~= pre_borrows.update(idx, ins_held);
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
                        pre_borrows,
                        self.paging.placing.vals_spec(),
                        self.workload.copies.vals_spec(),
                        self.handoffs.imported_sources.vals_spec(),
                        b,
                    ));
                    lemma_seq_sum_update(pre_borrows, idx, ins_held, f_vec_bid_refs(b));
                };
            }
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
        proof {
            // A borrow taken keeps every borrow a transfer record names.
            super::lends::lemma_transfers_held(
                old(self).handoffs.transfers,
                old(self).handoffs.borrows,
                old(self).topology.sessions,
            );
            super::lends::lemma_transfers_wf_frame(
                old(self).handoffs.transfers@,
                old(self).handoffs.borrows.dom_spec(),
                old(self).topology.sessions.dom_spec(),
                self.handoffs.borrows.dom_spec(),
                self.topology.sessions.dom_spec(),
            );
            super::lends::lemma_transfers_held(
                self.handoffs.transfers,
                self.handoffs.borrows,
                self.topology.sessions,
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
            // No transfer record names the borrow: a transfer's borrow ends only with its record.
            forall|i: int| 0 <= i < old(self).handoffs.transfers@.len()
                ==> #[trigger] super::lends::transfer_key(old(self).handoffs.transfers@[i]) != key,
        ensures
            final(self).inv(),
            match res {
                Some(blks) => forall|b: BlockId| #[trigger] held_at(final(self)._ghost_held@, b)
                    == held_at(old(self)._ghost_held@, b) + bid_seq_count(blks@, b),
                None => final(self)._ghost_held@ == old(self)._ghost_held@,
            },
            final(self)._ghost_priv@ == old(self)._ghost_priv@,
            final(self)._ghost_commit@ == old(self)._ghost_commit@,
            !final(self).handoffs.borrows.dom_spec().contains(key),
            borrows_removed_key(old(self).handoffs.borrows, final(self).handoffs.borrows, key),
            match res {
                Some(blks) => old(self).handoffs.borrows.dom_spec().contains(key)
                    && old(self).handoffs.borrows.map_view()[key] == blks,
                None => !old(self).handoffs.borrows.dom_spec().contains(key),
            },
            keeps_outputs(*old(self), *final(self)),
            final(self).workload.now == old(self).workload.now,
            final(self).topology.regions@ == old(self).topology.regions@,
            final(self).topology.sessions == old(self).topology.sessions,
            final(self).workload.groups == old(self).workload.groups,
            final(self).workload.owners == old(self).workload.owners,
            final(self).workload.copies == old(self).workload.copies,
            final(self).store.blocks@ == old(self).store.blocks@,
            final(self).store.cache == old(self).store.cache,
            final(self).store.holds == old(self).store.holds,
            final(self).paging.placing == old(self).paging.placing,
            final(self).handoffs.transfers == old(self).handoffs.transfers,
            final(self).topology.sessions == old(self).topology.sessions,
            final(self).handoffs.imported_sources == old(self).handoffs.imported_sources,
    {
        let ghost pre_borrows = self.handoffs.borrows.vals_spec();
        let ghost pre_read_sets = self.read_sets.borrow_counts;
        let ghost pre_overflowed = self.read_sets.borrow_overflowed;
        let ghost pre_recheck = self.read_sets.held_ends_recheck;
        let ghost pre_gh = self._ghost_held@;
        let res = self.handoffs.borrows.remove(&key);
        if let Some(ref blks) = res {
            proof {
                reveal(crate::collections::dense_remove_vals_spec);
                reveal(read_sets_inv_fields);
                reveal(read_sets_sound);
                reveal(held_ends_sound);
                let idx = choose|idx: int|
                    0 <= idx < pre_borrows.len()
                    && old(self).handoffs.borrows.keys_spec()[idx] == key
                    && pre_borrows[idx] == *blks
                    && self.handoffs.borrows.vals_spec() =~= if idx == pre_borrows.len() - 1 {
                        pre_borrows.drop_last()
                    } else {
                        pre_borrows.update(idx, pre_borrows.last()).drop_last()
                    };
                if !self.read_sets.borrow_overflowed {
                    assert forall|s: BlockId|
                        #[trigger] read_set_map_count(self.read_sets.borrow_counts, s)
                            >= bid_list_set_count(self.store.blocks@, blks@, s)
                    by {
                        assert(read_set_map_count(self.read_sets.borrow_counts, s)
                            == seq_sum(pre_borrows, f_bid_list_set_count(self.store.blocks@, s)));
                        lemma_seq_sum_at(pre_borrows, idx, f_bid_list_set_count(self.store.blocks@, s));
                    };
                }
            }
            read_set_map_sub_bids(
                &self.store.blocks,
                blks,
                &mut self.read_sets.borrow_counts,
                self.read_sets.borrow_overflowed,
                &self.read_sets.held_end_sets,
                &mut self.read_sets.held_ends_recheck,
            );
            if self.handoffs.borrows.len() == 0 && self.read_sets.borrow_overflowed {
                self.read_sets.borrow_counts = DenseMap::new();
                self.read_sets.borrow_overflowed = false;
                proof {
                    reveal(read_set_map_pos);
                }
            }
        }
        proof {
            reveal(crate::collections::dense_remove_vals_spec);
            reveal(read_sets_inv_fields);
            reveal(read_sets_sound);
            reveal(held_ends_sound);
            old(self).handoffs.borrows.lemma_wf_lens();
            if res.is_some() {
                let blks = res.unwrap();
                let idx = choose|idx: int|
                    0 <= idx < pre_borrows.len()
                    && old(self).handoffs.borrows.keys_spec()[idx] == key
                    && pre_borrows[idx] == blks
                    && self.handoffs.borrows.vals_spec() =~= if idx == pre_borrows.len() - 1 {
                        pre_borrows.drop_last()
                    } else {
                        pre_borrows.update(idx, pre_borrows.last()).drop_last()
                    };
                assert forall|set: BlockId|
                    seq_sum(self.handoffs.borrows.vals_spec(), f_bid_list_set_count(self.store.blocks@, set))
                        + bid_list_set_count(self.store.blocks@, blks@, set)
                        == seq_sum(pre_borrows, f_bid_list_set_count(self.store.blocks@, set))
                by {
                    lemma_seq_sum_swap_remove(pre_borrows, idx, f_bid_list_set_count(self.store.blocks@, set));
                };
                if !self.read_sets.borrow_overflowed {
                    if pre_overflowed {
                        self.handoffs.borrows.lemma_wf_lens();
                        assert(self.handoffs.borrows.vals_spec().len() == 0);
                        assert forall|set: BlockId|
                            #[trigger] read_set_map_count(self.read_sets.borrow_counts, set)
                                == seq_sum(self.handoffs.borrows.vals_spec(), f_bid_list_set_count(self.store.blocks@, set))
                        by {
                            assert(self.read_sets.borrow_counts.dom_spec() =~= Set::empty());
                        };
                    } else {
                        assert forall|set: BlockId|
                            #[trigger] read_set_map_count(self.read_sets.borrow_counts, set)
                                == seq_sum(self.handoffs.borrows.vals_spec(), f_bid_list_set_count(self.store.blocks@, set))
                        by {
                            assert(read_set_map_count(pre_read_sets, set)
                                == seq_sum(pre_borrows, f_bid_list_set_count(self.store.blocks@, set)));
                        };
                    }
                }
                if !self.read_sets.held_ends_recheck {
                    assert(!pre_recheck && !pre_overflowed);
                    assert forall|i: int| 0 <= i < self.paging.held_ends@.len() implies {
                        let e = #[trigger] self.paging.held_ends@[i];
                        &&& self.paging.ledgers.dom_spec().contains(e.ledger)
                        &&& match self.paging.ledgers.map_view()[e.ledger].spec_flight_set(e.id) {
                            Some(set) => {
                                &&& self.read_sets.held_end_sets.dom_spec().contains(set)
                                &&& (seq_sum(self.workload.copies.vals_spec(), f_copy_list_read_set_count(self.store.blocks@, set)) > 0
                                    || seq_sum(self.handoffs.borrows.vals_spec(), f_bid_list_set_count(self.store.blocks@, set)) > 0)
                            }
                            None => false,
                        }
                    } by {
                        let e = self.paging.held_ends@[i];
                        if let Some(set) = self.paging.ledgers.map_view()[e.ledger].spec_flight_set(e.id) {
                            assert(self.read_sets.held_end_sets.dom_spec().contains(set));
                            if seq_sum(pre_borrows, f_bid_list_set_count(self.store.blocks@, set)) > 0 {
                                assert(read_set_map_count(pre_read_sets, set) > 0);
                                assert(read_set_map_count(self.read_sets.borrow_counts, set) > 0);
                            }
                        }
                    };
                }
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
                        self.store.holds.vals_spec(),
                        pre_borrows,
                        self.paging.placing.vals_spec(),
                        self.workload.copies.vals_spec(),
                        self.handoffs.imported_sources.vals_spec(),
                        b,
                    ));
                    lemma_seq_sum_swap_remove(pre_borrows, idx, f_vec_bid_refs(b));
                };
                assert forall|bid: BlockId|
                    held_at(self._ghost_priv@, bid) <= held_at(self._ghost_held@, bid)
                    && held_at(self._ghost_commit@, bid) <= held_at(self._ghost_held@, bid)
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
                        bid,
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
        proof {
            // The borrow no record names leaves every borrow a record names.
            assert(self.handoffs.borrows.dom_spec() =~= old(self).handoffs.borrows.dom_spec().remove(key));
            super::lends::lemma_transfers_held(
                old(self).handoffs.transfers,
                old(self).handoffs.borrows,
                old(self).topology.sessions,
            );
            super::lends::lemma_transfers_wf_frame(
                old(self).handoffs.transfers@,
                old(self).handoffs.borrows.dom_spec(),
                old(self).topology.sessions.dom_spec(),
                self.handoffs.borrows.dom_spec(),
                self.topology.sessions.dom_spec(),
            );
            super::lends::lemma_transfers_held(
                self.handoffs.transfers,
                self.handoffs.borrows,
                self.topology.sessions,
            );
        }
        res
    }

    /// Appends `extra` retained blocks onto an existing borrow entry `key` in `self.handoffs.borrows`,
    /// transferring their references from `_ghost_held` into `borrows[key]` without releasing prior
    /// blocks. Used by cross-host streaming follow (`PeerFollow`) under a single borrow lifecycle.
    pub(crate) fn borrows_extend(
        &mut self,
        key: (u64, ClientId, OwnerId),
        extra: Vec<BlockId>,
    )
        requires
            old(self).inv(),
            old(self).handoffs.borrows.dom_spec().contains(key),
            forall|b: BlockId| #[trigger] held_at(old(self)._ghost_held@, b) >= bid_seq_count(extra@, b),
            forall|b: BlockId| #[trigger] held_at(old(self)._ghost_priv@, b) + bid_seq_count(extra@, b)
                <= held_at(old(self)._ghost_held@, b),
            forall|b: BlockId| #[trigger] held_at(old(self)._ghost_commit@, b) + bid_seq_count(extra@, b)
                <= held_at(old(self)._ghost_held@, b),
        ensures
            final(self).inv(),
            forall|b: BlockId| #[trigger] held_at(final(self)._ghost_held@, b) + bid_seq_count(extra@, b)
                == held_at(old(self)._ghost_held@, b),
            final(self)._ghost_priv@ == old(self)._ghost_priv@,
            final(self)._ghost_commit@ == old(self)._ghost_commit@,
            keeps_outputs(*old(self), *final(self)),
            final(self).workload.now == old(self).workload.now,
            final(self).topology.regions@ == old(self).topology.regions@,
            final(self).topology.sessions == old(self).topology.sessions,
            final(self).workload.groups == old(self).workload.groups,
            final(self).workload.owners == old(self).workload.owners,
            final(self).workload.copies == old(self).workload.copies,
            final(self).store.blocks@ == old(self).store.blocks@,
            final(self).paging.placing == old(self).paging.placing,
            final(self).handoffs.borrows.dom_spec() =~= old(self).handoffs.borrows.dom_spec(),
            forall|k2: (u64, ClientId, OwnerId)|
                old(self).handoffs.borrows.dom_spec().contains(k2) && k2 != key ==>
                    final(self).handoffs.borrows.map_view()[k2] == old(self).handoffs.borrows.map_view()[k2],
            final(self).handoffs.borrows.map_view()[key]@ =~= old(self).handoffs.borrows.map_view()[key]@ + extra@,
    {
        let idx = match self.handoffs.borrows.find(&key) {
            Some(i) => i,
            None => return,
        };
        let ghost pre_borrows = self.handoffs.borrows.vals_spec();
        let ghost pre_read_sets = self.read_sets.borrow_counts;
        let ghost pre_overflowed = self.read_sets.borrow_overflowed;
        let ghost pre_gh = self._ghost_held@;
        let ghost pre_entry = pre_borrows[idx as int];
        proof {
            reveal(read_sets_inv_fields);
            reveal(read_sets_sound);
        }
        read_set_map_add_bids(
            &self.store.blocks,
            &extra,
            &mut self.read_sets.borrow_counts,
            &mut self.read_sets.borrow_overflowed,
        );
        let mut held: Vec<BlockId> = Vec::new();
        self.handoffs.borrows.swap_val(idx, &mut held);
        let mut i: usize = 0;
        while i < extra.len()
            invariant
                0 <= i <= extra@.len(),
                held@ =~= pre_entry@ + extra@.subrange(0, i as int),
            decreases extra@.len() - i,
        {
            let b = extra[i];
            held.push(b);
            proof {
                assert(extra@.subrange(0, i as int).push(b) =~= extra@.subrange(0, i + 1));
            }
            i = i + 1;
        }
        proof {
            assert(extra@.subrange(0, extra@.len() as int) =~= extra@);
            assert(held@ =~= pre_entry@ + extra@);
        }
        let ghost new_entry = held;
        self.handoffs.borrows.swap_val(idx, &mut held);
        proof {
            self._ghost_held = Ghost(held_map_sub(pre_gh, |b: BlockId| bid_seq_count(extra@, b)));
            assert(self.handoffs.borrows.vals_spec() =~= pre_borrows.update(idx as int, new_entry));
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
                    pre_borrows,
                    self.paging.placing.vals_spec(),
                    self.workload.copies.vals_spec(),
                    self.handoffs.imported_sources.vals_spec(),
                    b,
                ));
                lemma_seq_sum_concat(pre_entry@, extra@, f_bid_count(b));
                lemma_seq_sum_update(pre_borrows, idx as int, new_entry, f_vec_bid_refs(b));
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
            reveal(read_sets_inv_fields);
            reveal(read_sets_sound);
            reveal(held_ends_sound);
            assert forall|set: BlockId|
                seq_sum(self.handoffs.borrows.vals_spec(), f_bid_list_set_count(self.store.blocks@, set))
                    == seq_sum(pre_borrows, f_bid_list_set_count(self.store.blocks@, set))
                        + bid_list_set_count(self.store.blocks@, extra@, set)
            by {
                lemma_seq_sum_concat(pre_entry@, extra@, f_block_set_weight(self.store.blocks@, set));
                lemma_seq_sum_update(
                    pre_borrows,
                    idx as int,
                    new_entry,
                    f_bid_list_set_count(self.store.blocks@, set),
                );
            };
            if !self.read_sets.borrow_overflowed {
                assert(!pre_overflowed);
                assert forall|set: BlockId|
                    #[trigger] read_set_map_count(self.read_sets.borrow_counts, set)
                        == seq_sum(self.handoffs.borrows.vals_spec(), f_bid_list_set_count(self.store.blocks@, set))
                by {
                    assert(read_set_map_count(pre_read_sets, set)
                        == seq_sum(pre_borrows, f_bid_list_set_count(self.store.blocks@, set)));
                };
            }
            if !self.read_sets.held_ends_recheck {
                assert forall|i: int| 0 <= i < self.paging.held_ends@.len() implies {
                    let e = #[trigger] self.paging.held_ends@[i];
                    &&& self.paging.ledgers.dom_spec().contains(e.ledger)
                    &&& match self.paging.ledgers.map_view()[e.ledger].spec_flight_set(e.id) {
                        Some(set) => {
                            &&& self.read_sets.held_end_sets.dom_spec().contains(set)
                            &&& (seq_sum(self.workload.copies.vals_spec(), f_copy_list_read_set_count(self.store.blocks@, set)) > 0
                                || seq_sum(self.handoffs.borrows.vals_spec(), f_bid_list_set_count(self.store.blocks@, set)) > 0)
                        }
                        None => false,
                    }
                } by {
                    let e = self.paging.held_ends@[i];
                    if let Some(set) = self.paging.ledgers.map_view()[e.ledger].spec_flight_set(e.id) {
                        assert(seq_sum(self.handoffs.borrows.vals_spec(), f_bid_list_set_count(self.store.blocks@, set))
                            >= seq_sum(pre_borrows, f_bid_list_set_count(self.store.blocks@, set)));
                    }
                };
            }
        }
        proof {
            // The borrows keep their keys, so every borrow a transfer record names stands.
            super::lends::lemma_transfers_held(
                old(self).handoffs.transfers,
                old(self).handoffs.borrows,
                old(self).topology.sessions,
            );
            super::lends::lemma_transfers_wf_frame(
                old(self).handoffs.transfers@,
                old(self).handoffs.borrows.dom_spec(),
                old(self).topology.sessions.dom_spec(),
                self.handoffs.borrows.dom_spec(),
                self.topology.sessions.dom_spec(),
            );
            super::lends::lemma_transfers_held(
                self.handoffs.transfers,
                self.handoffs.borrows,
                self.topology.sessions,
            );
        }
    }

    pub(crate) fn follows_insert(&mut self, task: (QueueId, RequestId), follow: lends::Follow)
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
            final(self).workload.copies == old(self).workload.copies,
            final(self).handoffs.borrows == old(self).handoffs.borrows,
            final(self).paging.placing == old(self).paging.placing,
            final(self).store.blocks@ == old(self).store.blocks@,
            final(self).handoffs.follows.dom_spec().contains(task),
    {
        let _ = self.handoffs.follows.insert(task, follow);
    }

    pub(crate) fn follows_remove(&mut self, task: (QueueId, RequestId)) -> Option<lends::Follow>
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            !final(self).handoffs.follows.dom_spec().contains(task),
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
            final(self).handoffs.imports == old(self).handoffs.imports,
            final(self).handoffs.imported_sources == old(self).handoffs.imported_sources,
            final(self).handoffs.borrows == old(self).handoffs.borrows,
            final(self).paging.placing == old(self).paging.placing,
            final(self).store.blocks@ == old(self).store.blocks@,
    {
        self.handoffs.follows.remove(&task)
    }

    pub(crate) fn peer_follows_insert(
        &mut self,
        key: (u64, ClientId, OwnerId),
        follow: lends::PeerFollow,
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
            final(self).workload.copies == old(self).workload.copies,
            final(self).handoffs.borrows == old(self).handoffs.borrows,
            final(self).paging.placing == old(self).paging.placing,
            final(self).store.blocks@ == old(self).store.blocks@,
    {
        let _ = self.handoffs.peer_follows.insert(key, follow);
    }

    pub(crate) fn peer_follows_remove(
        &mut self,
        key: (u64, ClientId, OwnerId),
    ) -> Option<lends::PeerFollow>
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            !final(self).handoffs.peer_follows.dom_spec().contains(key),
            final(self)._ghost_held@ == old(self)._ghost_held@,
            final(self)._ghost_priv@ == old(self)._ghost_priv@,
            final(self)._ghost_commit@ == old(self)._ghost_commit@,
            keeps_outputs(*old(self), *final(self)),
            final(self).workload.now == old(self).workload.now,
            final(self).topology.regions@ == old(self).topology.regions@,
            final(self).topology.sessions == old(self).topology.sessions,
            final(self).workload.groups == old(self).workload.groups,
            final(self).workload.owners == old(self).workload.owners,
            final(self).workload.copies == old(self).workload.copies,
            final(self).store.blocks@ == old(self).store.blocks@,
            final(self).store.cache == old(self).store.cache,
            final(self).store.holds == old(self).store.holds,
            final(self).handoffs.borrows == old(self).handoffs.borrows,
            final(self).handoffs.imported_sources == old(self).handoffs.imported_sources,
            final(self).paging.placing == old(self).paging.placing,
    {
        self.handoffs.peer_follows.remove(&key)
    }

    /// The index in `handoffs.transfers` of the transfer of the lend of `lender`, if one stands.
    pub(crate) fn transfer_index(&self, lender: (ClientId, OwnerId)) -> (res: Option<usize>)
        ensures
            match res {
                Some(i) => i < self.handoffs.transfers@.len() && self.handoffs.transfers@[i as int].0 == lender,
                None => forall|i: int| 0 <= i < self.handoffs.transfers@.len()
                    ==> (#[trigger] self.handoffs.transfers@[i]).0 != lender,
            },
    {
        let mut i: usize = 0;
        while i < self.handoffs.transfers.len()
            invariant
                0 <= i <= self.handoffs.transfers@.len(),
                forall|j: int| 0 <= j < i ==> (#[trigger] self.handoffs.transfers@[j]).0 != lender,
            decreases self.handoffs.transfers@.len() - i,
        {
            let key = self.handoffs.transfers[i].0;
            if key.0 == lender.0 && key.1.0 == lender.1.0 {
                proof {
                    assert(key == lender);
                }
                return Some(i);
            }
            i = i + 1;
        }
        None
    }

    /// The index in `handoffs.transfers` of a transfer to the session `to`, if one stands.
    pub(crate) fn transfer_to_index(&self, to: ClientId) -> (res: Option<usize>)
        ensures
            match res {
                Some(i) => i < self.handoffs.transfers@.len() && self.handoffs.transfers@[i as int].1.to == to,
                None => forall|i: int| 0 <= i < self.handoffs.transfers@.len()
                    ==> (#[trigger] self.handoffs.transfers@[i]).1.to != to,
            },
    {
        let mut i: usize = 0;
        while i < self.handoffs.transfers.len()
            invariant
                0 <= i <= self.handoffs.transfers@.len(),
                forall|j: int| 0 <= j < i ==> (#[trigger] self.handoffs.transfers@[j]).1.to != to,
            decreases self.handoffs.transfers@.len() - i,
        {
            if self.handoffs.transfers[i].1.to == to {
                return Some(i);
            }
            i = i + 1;
        }
        None
    }

    /// Records that the lend of `lender` is transferred to the importing session `transfer.to`
    /// ([`lends::Transfer`]); the record holds no block. The caller records no second transfer
    /// under the same name ([`Self::transfer_index`]).
    pub(crate) fn transfers_insert(&mut self, lender: (ClientId, OwnerId), transfer: lends::Transfer)
        requires
            old(self).inv(),
            old(self).handoffs.borrows.dom_spec().contains(super::lends::transfer_key((lender, transfer))),
            old(self).topology.sessions.dom_spec().contains(transfer.to),
            forall|i: int| 0 <= i < old(self).handoffs.transfers@.len()
                ==> (#[trigger] old(self).handoffs.transfers@[i]).0 != lender,
            super::lends::transfer_classes_wf(transfer),
        ensures
            final(self).handoffs.transfers@ == old(self).handoffs.transfers@.push((lender, transfer)),
            final(self).topology.sessions == old(self).topology.sessions,
            final(self).inv(),
            final(self)._ghost_held@ == old(self)._ghost_held@,
            final(self)._ghost_priv@ == old(self)._ghost_priv@,
            final(self)._ghost_commit@ == old(self)._ghost_commit@,
            final(self)._ghost_closing@ == old(self)._ghost_closing@,
            keeps_outputs(*old(self), *final(self)),
            final(self).workload.now == old(self).workload.now,
            final(self).topology.regions@ == old(self).topology.regions@,
            final(self).workload.groups == old(self).workload.groups,
            final(self).workload.owners == old(self).workload.owners,
            final(self).workload.copies == old(self).workload.copies,
            final(self).store.blocks@ == old(self).store.blocks@,
            final(self).store.cache == old(self).store.cache,
            final(self).store.holds == old(self).store.holds,
            final(self).handoffs.lends == old(self).handoffs.lends,
            final(self).handoffs.imports == old(self).handoffs.imports,
            final(self).handoffs.borrows == old(self).handoffs.borrows,
            final(self).handoffs.imported_sources == old(self).handoffs.imported_sources,
            final(self).paging.placing == old(self).paging.placing,
    {
        let ghost record = (lender, transfer);
        proof {
            super::lends::lemma_transfers_held(
                old(self).handoffs.transfers,
                old(self).handoffs.borrows,
                old(self).topology.sessions,
            );
            super::lends::lemma_transfers_wf_push(
                old(self).handoffs.transfers@,
                old(self).handoffs.borrows.dom_spec(),
                old(self).topology.sessions.dom_spec(),
                record,
            );
        }
        self.handoffs.transfers.push((lender, transfer));
        proof {
            super::lends::lemma_transfers_held(
                self.handoffs.transfers,
                self.handoffs.borrows,
                self.topology.sessions,
            );
        }
    }

    /// Removes the record of the transfer at `index` of `handoffs.transfers`.
    pub(crate) fn transfers_remove(&mut self, index: usize) -> (res: lends::Transfer)
        requires
            old(self).inv(),
            index < old(self).handoffs.transfers@.len(),
        ensures
            final(self).handoffs.transfers@ == old(self).handoffs.transfers@.remove(index as int),
            res == old(self).handoffs.transfers@[index as int].1,
            forall|i: int| 0 <= i < final(self).handoffs.transfers@.len()
                ==> (#[trigger] final(self).handoffs.transfers@[i]).0 != old(self).handoffs.transfers@[index as int].0,
            final(self).topology.sessions == old(self).topology.sessions,
            final(self).inv(),
            final(self)._ghost_held@ == old(self)._ghost_held@,
            final(self)._ghost_priv@ == old(self)._ghost_priv@,
            final(self)._ghost_commit@ == old(self)._ghost_commit@,
            final(self)._ghost_closing@ == old(self)._ghost_closing@,
            keeps_outputs(*old(self), *final(self)),
            final(self).workload.now == old(self).workload.now,
            final(self).topology.regions@ == old(self).topology.regions@,
            final(self).workload.groups == old(self).workload.groups,
            final(self).workload.owners == old(self).workload.owners,
            final(self).workload.copies == old(self).workload.copies,
            final(self).store.blocks@ == old(self).store.blocks@,
            final(self).store.cache == old(self).store.cache,
            final(self).store.holds == old(self).store.holds,
            final(self).handoffs.lends == old(self).handoffs.lends,
            final(self).handoffs.imports == old(self).handoffs.imports,
            final(self).handoffs.borrows == old(self).handoffs.borrows,
            final(self).handoffs.imported_sources == old(self).handoffs.imported_sources,
            final(self).paging.placing == old(self).paging.placing,
    {
        proof {
            super::lends::lemma_transfers_held(
                old(self).handoffs.transfers,
                old(self).handoffs.borrows,
                old(self).topology.sessions,
            );
            super::lends::lemma_transfers_wf_remove(
                old(self).handoffs.transfers@,
                old(self).handoffs.borrows.dom_spec(),
                old(self).topology.sessions.dom_spec(),
                index as int,
            );
        }
        let removed = self.handoffs.transfers.remove(index);
        proof {
            super::lends::lemma_transfers_held(
                self.handoffs.transfers,
                self.handoffs.borrows,
                self.topology.sessions,
            );
        }
        removed.1
    }


}

} // verus!

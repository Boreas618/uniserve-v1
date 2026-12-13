//! Shared key cache lookup, insertion, eviction, and visibility/usability resolution.

use vstd::prelude::*;

#[cfg(verus_keep_ghost)]
use crate::collections::{
    lemma_seq_sum_at, lemma_seq_sum_ext, lemma_seq_sum_push, lemma_seq_sum_remove,
    lemma_seq_sum_swap_remove, lemma_seq_sum_update, seq_sum,
};
use crate::key::Key;
use crate::storage::GroupId;
#[cfg(verus_keep_ghost)]
use crate::storage::{OwnerId, RequestId};

use super::BufferPool;
#[cfg(verus_keep_ghost)]
use super::invariants::*;
#[cfg(verus_keep_ghost)]
use super::proofs::*;
use super::types::*;
use super::util::bytes32_eq;

verus! {

impl BufferPool {
    // -------------------------------------------------------------------------
    // Verified O(1) DenseMap-backed table helpers
    // -------------------------------------------------------------------------

    pub(crate) fn cache_ensure(&mut self, key: Key, class: u8, tokens: u16) -> (idx: usize)
        requires
            old(self).inv(),
        ensures
            // Every device copy stays (P5).
            forall|b: BlockId| #[trigger] device_copies_kept(old(self).store.cache.map_view(), final(self).store.cache.map_view(), b),
            final(self).topology.sessions == old(self).topology.sessions,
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
            final(self).handoffs.imported_sources == old(self).handoffs.imported_sources,
            final(self).handoffs.borrows == old(self).handoffs.borrows,
            final(self).paging.placing == old(self).paging.placing,
            final(self).store.blocks@ == old(self).store.blocks@,
            idx < final(self).store.cache.keys_spec().len(),
            old(self).store.cache.dom_spec().contains(key) ==> final(self).store.cache.keys_spec() == old(self).store.cache.keys_spec()
                && final(self).store.cache.vals_spec() == old(self).store.cache.vals_spec()
                && final(self).store.cache.keys_spec()[idx as int] == key,
            !old(self).store.cache.dom_spec().contains(key) ==> final(self).store.cache.vals_spec()[idx as int].host.is_none()
                && final(self).store.cache.vals_spec()[idx as int].device@.len() == 0,
            forall|b: BlockId|
                seq_sum(final(self).store.cache.vals_spec(), f_entry_device_refs(b))
                    == seq_sum(old(self).store.cache.vals_spec(), f_entry_device_refs(b))
                && seq_sum(final(self).store.cache.vals_spec(), f_entry_host_refs(b))
                    == seq_sum(old(self).store.cache.vals_spec(), f_entry_host_refs(b)),
    {
        proof {
            // The cache so far keeps every copy it had.
            lemma_kept_refl(self.store.cache.map_view());
        }
        let ghost pre_cache = self.store.cache.vals_spec();
        proof {
            self.store.cache.lemma_wf_lens();
        }
        let entry = Entry {
            class,
            device: Vec::new(),
            host: None,
            tokens,
            remote: false,
        };
        let ghost new_e = entry;
        let idx = self.store.cache.insert_or_get_index(key, entry);
        proof {
            if !old(self).store.cache.dom_spec().contains(key) {
                lemma_extents_unheld_sound_cache_push(
                    self.paging.ledgers.map_view(),
                    self.paging.places.map_view(),
                    self.store.blocks@,
                    pre_cache,
                    self.store.cache.vals_spec(),
                    self.handoffs.imported_by_block.dom_spec(),
                );
                assert forall|bid: BlockId| #[trigger] block_refs_ok_fields(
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
                ) by {
                    assert(block_refs_ok_fields(
                        self.store.blocks@,
                        self._ghost_held@,
                        pre_cache,
                        self.workload.owners.vals_spec(),
                        self.workload.groups.vals_spec(),
                        self.store.holds.vals_spec(),
                        self.handoffs.borrows.vals_spec(),
                        self.paging.placing.vals_spec(),
                        self.workload.copies.vals_spec(),
                        self.handoffs.imported_sources.vals_spec(),
                        bid,
                    ));
                    assert(entry_refs(new_e, bid) == 0);
                    lemma_seq_sum_push(pre_cache, new_e, f_entry_refs(bid));
                };
                assert forall|bid: BlockId|
                    seq_sum(self.store.cache.vals_spec(), f_entry_device_refs(bid))
                        == seq_sum(pre_cache, f_entry_device_refs(bid))
                    && seq_sum(self.store.cache.vals_spec(), f_entry_host_refs(bid))
                        == seq_sum(pre_cache, f_entry_host_refs(bid))
                by {
                    lemma_seq_sum_push(pre_cache, new_e, f_entry_device_refs(bid));
                    lemma_seq_sum_push(pre_cache, new_e, f_entry_host_refs(bid));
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
                    assert forall|bid: BlockId| #[trigger] block_roles_ok_fields(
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
                    ) by {
                        assert(block_roles_ok_fields(
                            pre_cache,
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
                    };
                };
                assert(self.store.cache.vals_spec()[idx as int] == new_e);

                // The new entry has no device copies, so pin visibility only
                // concerns the copies already in the map.
                assert(new_e.device@.len() == 0);
                lemma_pins_visible_entry(
                    self.workload.owners.map_view(),
                    old(self).store.cache.map_view(),
                    self.topology.sessions.map_view(),
                    key,
                    new_e,
                );
                assert(self.store.cache.map_view() =~= old(self).store.cache.map_view().insert(key, new_e));
                reveal(trial_keys_wf);
                assert(!entry_has_trial(new_e));
                lemma_trial_keys_wf_update_key(
                    old(self).store.cache.map_view(),
                    self.store.cache.map_view(),
                    old(self).store.trial_keys,
                    self.store.trial_keys,
                    key,
                    new_e,
                );
                lemma_cache_entry_kept(old(self).store.cache.map_view(), key, new_e, None);
                lemma_fills_visible_cache(
                    self.workload.copies.map_view(),
                    old(self).store.cache.map_view(),
                    self.store.cache.map_view(),
                    self.topology.sessions.map_view(),
                    None,
                );
            }
        }
        idx
    }

    /// Marks cache entry `eidx` as acknowledged by the remote store without altering any block refs.
    pub(crate) fn cache_mark_remote(&mut self, eidx: usize)
        requires
            old(self).inv(),
            eidx < old(self).store.cache.keys_spec().len(),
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
        let ghost pre_cache = self.store.cache.vals_spec();
        let ghost pre_map = self.store.cache.map_view();
        let ghost pre_e = pre_cache[eidx as int];
        let mut entry = Entry {
            class: 0,
            device: Vec::new(),
            host: None,
            tokens: 0,
            remote: false,
        };
        let ghost blank = entry;
        self.store.cache.swap_val(eidx, &mut entry);
        entry.remote = true;
        let ghost new_e = entry;
        self.store.cache.swap_val(eidx, &mut entry);
        proof {
            // The device copies are unchanged: every pin stays visible (P5).
            let key = old(self).store.cache.keys_spec()[eidx as int];
            old(self).store.cache.lemma_map_view_at(eidx as int);
            reveal(trial_keys_wf);
            assert(entry_has_trial(new_e) == entry_has_trial(pre_e));
            lemma_trial_keys_wf_update_key(
                pre_map,
                self.store.cache.map_view(),
                old(self).store.trial_keys,
                self.store.trial_keys,
                key,
                new_e,
            );
            lemma_extents_unheld_sound_cache_update(
                self.paging.ledgers.map_view(),
                self.paging.places.map_view(),
                self.store.blocks@,
                pre_cache,
                self.store.cache.vals_spec(),
                self.handoffs.imported_by_block.dom_spec(),
                eidx as int,
            );
            lemma_cache_drop_visible(
                self.workload.owners.map_view(),
                self.workload.copies.map_view(),
                pre_map,
                self.topology.sessions.map_view(),
                key,
                blank,
                new_e,
                None,
                false,
                self.store.cache.map_view(),
            );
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
                    self._ghost_held@,
                    pre_cache,
                    self.workload.owners.vals_spec(),
                    self.workload.groups.vals_spec(),
                    self.store.holds.vals_spec(),
                    self.handoffs.borrows.vals_spec(),
                    self.paging.placing.vals_spec(),
                    self.workload.copies.vals_spec(),
                    self.handoffs.imported_sources.vals_spec(),
                    b,
                ));
                assert(entry_refs(new_e, b) == entry_refs(pre_e, b));
                assert(self.store.cache.vals_spec() =~= pre_cache.update(eidx as int, new_e));
                lemma_seq_sum_update(pre_cache, eidx as int, new_e, f_entry_refs(b));
            };
            assert forall|b: BlockId|
                seq_sum(self.store.cache.vals_spec(), f_entry_device_refs(b))
                    == seq_sum(pre_cache, f_entry_device_refs(b))
                && seq_sum(self.store.cache.vals_spec(), f_entry_host_refs(b))
                    == seq_sum(pre_cache, f_entry_host_refs(b))
            by {
                assert(self.store.cache.vals_spec() =~= pre_cache.update(eidx as int, new_e));
                lemma_seq_sum_update(pre_cache, eidx as int, new_e, f_entry_device_refs(b));
                lemma_seq_sum_update(pre_cache, eidx as int, new_e, f_entry_host_refs(b));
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
                        pre_cache,
                        self.workload.owners.vals_spec(),
                        self.workload.groups.vals_spec(),
                        self.store.holds.vals_spec(),
                        self.workload.copies.vals_spec(),
                        self.handoffs.imported_sources.vals_spec(),
                        self._ghost_held@,
                        self._ghost_priv@,
                        self._ghost_commit@,
                        b,
                    ));
                };
            };
            assert(cache_entries_wf(self.store.cache.vals_spec(), self.store.blocks@)) by {
                assert forall|ci: int| 0 <= ci < self.store.cache.vals_spec().len() implies {
                    let dev = (#[trigger] self.store.cache.vals_spec()[ci]).device@;
                    &&& forall|d: int| 0 <= d < dev.len() ==> {
                        let bid = (#[trigger] dev[d]).0;
                        (bid as int) < self.store.blocks@.len()
                            && self.store.blocks@[bid as int].is_some()
                            && self.store.blocks@[bid as int].unwrap().valid.nonempty_spec()
                            && self.store.blocks@[bid as int].unwrap().has_storage_spec()
                    }
                    &&& forall|d1: int, d2: int|
                        #![trigger dev[d1], dev[d2]]
                        0 <= d1 < d2 < dev.len() ==> {
                            let b1 = dev[d1].0;
                            let b2 = dev[d2].0;
                            self.store.blocks@[b1 as int].unwrap().region_spec()
                                != self.store.blocks@[b2 as int].unwrap().region_spec()
                        }
                } by {
                    assert(self.store.cache.vals_spec()[ci].device@ == pre_cache[ci].device@);
                };
            };
        }
    }

    /// Appends a device copy `(bid, maker)` to `self.store.cache` at `cidx`, transferring 1 reference
    /// from `ghost_held` and 1 private token from `ghost_priv` into `self.store.cache`.
    #[verifier::spinoff_prover]
    pub(crate) fn cache_push_device(&mut self, cidx: usize, bid: BlockId, maker: Option<u64>)
        requires
            old(self).inv(),
            cidx < old(self).store.cache.keys_spec().len(),
            held_at(old(self)._ghost_held@, bid) >= 1,
            held_at(old(self)._ghost_priv@, bid) >= 1,
            (bid as int) < old(self).store.blocks@.len(),
            old(self).store.blocks@[bid as int].is_some(),
            old(self).store.blocks@[bid as int].unwrap().valid.nonempty_spec(),
            old(self).store.blocks@[bid as int].unwrap().has_storage_spec(),
            forall|d: int|
                0 <= d < old(self).store.cache.vals_spec()[cidx as int].device@.len() ==> {
                    let ob = (#[trigger] old(self).store.cache.vals_spec()[cidx as int].device@[d]).0;
                    old(self).store.blocks@[ob as int].unwrap().region_spec()
                        != old(self).store.blocks@[bid as int].unwrap().region_spec()
                },
        ensures
            forall|b: BlockId| b != bid ==> #[trigger] device_copies_kept(old(self).store.cache.map_view(), final(self).store.cache.map_view(), b),
            final(self).inv(),
            held_eq(final(self)._ghost_held@, held_dec(old(self)._ghost_held@, bid, 1)),
            held_eq(final(self)._ghost_priv@, held_dec(old(self)._ghost_priv@, bid, 1)),
            final(self)._ghost_commit@ == old(self)._ghost_commit@,
            seq_sum(final(self).store.cache.vals_spec(), f_entry_device_refs(bid)) == 1,
            forall|b: BlockId|
                seq_sum(final(self).store.cache.vals_spec(), f_entry_device_refs(b))
                    == seq_sum(old(self).store.cache.vals_spec(), f_entry_device_refs(b)) + (if b == bid { 1nat } else { 0nat })
                && seq_sum(final(self).store.cache.vals_spec(), f_entry_host_refs(b))
                    == seq_sum(old(self).store.cache.vals_spec(), f_entry_host_refs(b)),
            keeps_outputs(*old(self), *final(self)),
            final(self).workload.now == old(self).workload.now,
            final(self).topology.regions@ == old(self).topology.regions@,
            final(self).workload.groups == old(self).workload.groups,
            final(self).workload.owners == old(self).workload.owners,
            final(self).workload.copies == old(self).workload.copies,
            final(self).handoffs.borrows == old(self).handoffs.borrows,
            final(self).paging.placing == old(self).paging.placing,
            final(self).store.blocks@ == old(self).store.blocks@,
            final(self).topology.sessions == old(self).topology.sessions,
            // The pushed copy is the block's one device copy.
            forall|k: Key, d: int|
                final(self).store.cache.dom_spec().contains(k) && 0 <= d < final(self).store.cache.map_view()[k].device@.len()
                    && (#[trigger] final(self).store.cache.map_view()[k].device@[d]).0 == bid
                    ==> final(self).store.cache.map_view()[k].device@[d].1 == maker,
    {
        let ghost pre_map = self.store.cache.map_view();
        let ghost pre_cache = self.store.cache.vals_spec();
        let ghost pre_entry = pre_cache[cidx as int];
        let ghost pre_tk = self.store.trial_keys;
        let ghost pre_gh = self._ghost_held@;
        let ghost pre_gp = self._ghost_priv@;
        let key = *self.store.cache.key_at(cidx);
        let mut entry = Entry {
            class: 0,
            device: Vec::new(),
            host: None,
            tokens: 0,
            remote: false,
        };
        self.store.cache.swap_val(cidx, &mut entry);
        entry.device.push((bid, maker));
        let ghost new_entry = entry;
        self.store.cache.swap_val(cidx, &mut entry);
        proof {
            assert(self.store.trial_keys.wf()) by {
                reveal(trial_keys_wf);
            };
        }
        self.store.index_pushed_device(key, bid, maker);
        proof {
            old(self).store.cache.lemma_map_view_at(cidx as int);
            assert(self.store.cache.map_view() =~= pre_map.insert(key, new_entry));
            assert(trial_keys_wf(self.store.cache.map_view(), self.store.trial_keys)) by {
                if entry_has_trial(new_entry) && maker is None {
                    if exists|d: int| 0 <= d < new_entry.device@.len() && (#[trigger] new_entry.device@[d]).1 is Some {
                        let d = choose|d: int| 0 <= d < new_entry.device@.len() && (#[trigger] new_entry.device@[d]).1 is Some;
                        assert(d < pre_entry.device@.len());
                        assert(pre_entry.device@[d] == new_entry.device@[d]);
                    }
                    assert(entry_has_trial(pre_entry));
                    reveal(trial_keys_wf);
                }
                lemma_trial_keys_wf_update_key(
                    pre_map,
                    self.store.cache.map_view(),
                    pre_tk,
                    self.store.trial_keys,
                    key,
                    new_entry,
                );
            };
            lemma_extents_unheld_sound_cache_update(
                self.paging.ledgers.map_view(),
                self.paging.places.map_view(),
                self.store.blocks@,
                pre_cache,
                self.store.cache.vals_spec(),
                self.handoffs.imported_by_block.dom_spec(),
                cidx as int,
            );
            self._ghost_held = Ghost(held_dec(pre_gh, bid, 1));
            self._ghost_priv = Ghost(held_dec(pre_gp, bid, 1));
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
                    pre_cache,
                    self.workload.owners.vals_spec(),
                    self.workload.groups.vals_spec(),
                    self.store.holds.vals_spec(),
                    self.handoffs.borrows.vals_spec(),
                    self.paging.placing.vals_spec(),
                    self.workload.copies.vals_spec(),
                    self.handoffs.imported_sources.vals_spec(),
                    b,
                ));
                lemma_seq_sum_push(pre_entry.device@, (bid, maker), f_device_refs(b));
                assert(self.store.cache.vals_spec() =~= pre_cache.update(cidx as int, new_entry));
                lemma_seq_sum_update(pre_cache, cidx as int, new_entry, f_entry_refs(b));
            };
            assert forall|b: BlockId|
                seq_sum(self.store.cache.vals_spec(), f_entry_device_refs(b))
                    == seq_sum(pre_cache, f_entry_device_refs(b)) + (if b == bid { 1nat } else { 0nat })
                && seq_sum(self.store.cache.vals_spec(), f_entry_host_refs(b))
                    == seq_sum(pre_cache, f_entry_host_refs(b))
            by {
                lemma_seq_sum_push(pre_entry.device@, (bid, maker), f_device_refs(b));
                assert(self.store.cache.vals_spec() =~= pre_cache.update(cidx as int, new_entry));
                lemma_seq_sum_update(pre_cache, cidx as int, new_entry, f_entry_device_refs(b));
                lemma_seq_sum_update(pre_cache, cidx as int, new_entry, f_entry_host_refs(b));
            };
            assert(block_roles_ok_fields(
                pre_cache,
                self.workload.owners.vals_spec(),
                self.workload.groups.vals_spec(),
                self.store.holds.vals_spec(),
                self.workload.copies.vals_spec(),
                self.handoffs.imported_sources.vals_spec(),
                pre_gh,
                pre_gp,
                self._ghost_commit@,
                bid,
            ));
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
                        pre_cache,
                        self.workload.owners.vals_spec(),
                        self.workload.groups.vals_spec(),
                        self.store.holds.vals_spec(),
                        self.workload.copies.vals_spec(),
                        self.handoffs.imported_sources.vals_spec(),
                        pre_gh,
                        pre_gp,
                        self._ghost_commit@,
                        b,
                    ));
                };
            };
            assert(cache_entries_wf(self.store.cache.vals_spec(), self.store.blocks@)) by {
                assert forall|ci: int| 0 <= ci < self.store.cache.vals_spec().len() implies {
                    let dev = (#[trigger] self.store.cache.vals_spec()[ci]).device@;
                    &&& forall|d: int| 0 <= d < dev.len() ==> {
                        let b2 = (#[trigger] dev[d]).0;
                        (b2 as int) < self.store.blocks@.len()
                            && self.store.blocks@[b2 as int].is_some()
                            && self.store.blocks@[b2 as int].unwrap().valid.nonempty_spec()
                            && self.store.blocks@[b2 as int].unwrap().has_storage_spec()
                    }
                    &&& forall|d1: int, d2: int|
                        #![trigger dev[d1], dev[d2]]
                        0 <= d1 < d2 < dev.len() ==> {
                            let b1 = dev[d1].0;
                            let b2 = dev[d2].0;
                            self.store.blocks@[b1 as int].unwrap().region_spec()
                                != self.store.blocks@[b2 as int].unwrap().region_spec()
                        }
                } by {
                    if ci == cidx as int {
                        let dev = self.store.cache.vals_spec()[ci].device@;
                        assert(dev =~= pre_entry.device@.push((bid, maker)));
                        assert forall|d: int| 0 <= d < dev.len() implies {
                            let b2 = (#[trigger] dev[d]).0;
                            (b2 as int) < self.store.blocks@.len()
                                && self.store.blocks@[b2 as int].is_some()
                                && self.store.blocks@[b2 as int].unwrap().valid.nonempty_spec()
                                && self.store.blocks@[b2 as int].unwrap().has_storage_spec()
                        } by {
                            if d < pre_entry.device@.len() {
                                assert(dev[d] == pre_entry.device@[d]);
                            }
                        };
                        assert forall|d1: int, d2: int|
                            #![trigger dev[d1], dev[d2]]
                            0 <= d1 < d2 < dev.len() implies {
                                let b1 = dev[d1].0;
                                let b2 = dev[d2].0;
                                self.store.blocks@[b1 as int].unwrap().region_spec()
                                    != self.store.blocks@[b2 as int].unwrap().region_spec()
                            }
                        by {
                            if d2 < pre_entry.device@.len() {
                                assert(dev[d1] == pre_entry.device@[d1]);
                                assert(dev[d2] == pre_entry.device@[d2]);
                            } else {
                                assert(dev[d1] == pre_entry.device@[d1]);
                                assert(dev[d2].0 == bid);
                            }
                        };
                    } else {
                        assert(self.store.cache.vals_spec()[ci] == pre_cache[ci]);
                    }
                };
            };
            assert(fill_copies_cache_wf(self.workload.copies.vals_spec(), self.store.cache.vals_spec())) by {
                assert forall|ti: int, ci: int|
                    0 <= ti < self.workload.copies.vals_spec().len()
                        && 0 <= ci < (#[trigger] self.workload.copies.vals_spec()[ti])@.len()
                implies {
                    let cp = (#[trigger] self.workload.copies.vals_spec()[ti]@[ci]);
                    cp.fill ==> match cp.to {
                        Target::Owner { key: Some(_), .. } =>
                            seq_sum(self.store.cache.vals_spec(), f_entry_device_refs(cp.write)) == 1,
                        Target::Entry { remote: false, .. } =>
                            seq_sum(self.store.cache.vals_spec(), f_entry_host_refs(cp.write)) == 1
                                && forall|k: int| 0 <= k < self.workload.copies.vals_spec()[ti]@.len()
                                    ==> (#[trigger] self.workload.copies.vals_spec()[ti]@[k]).deadline.is_none(),
                        Target::Memory { .. } => true,
                        _ => false,
                    }
                } by {
                    let cp = self.workload.copies.vals_spec()[ti]@[ci];
                    if cp.fill {
                        match cp.to {
                            Target::Owner { key: Some(_), .. } => {
                                assert(seq_sum(pre_cache, f_entry_device_refs(cp.write)) == 1);
                                assert(block_roles_ok_fields(
                                    pre_cache,
                                    self.workload.owners.vals_spec(),
                                    self.workload.groups.vals_spec(),
                                    self.store.holds.vals_spec(),
                                    self.workload.copies.vals_spec(),
                                    self.handoffs.imported_sources.vals_spec(),
                                    pre_gh,
                                    pre_gp,
                                    self._ghost_commit@,
                                    bid,
                                ));
                                assert(cp.write != bid);
                            }
                            _ => {}
                        }
                    }
                };
            };
        }
        proof {
            // A block held privately is pinned by no owner, so its new device copy is visible to
            // every pinning owner (P5).
            let key = old(self).store.cache.keys_spec()[cidx as int];
            old(self).store.cache.lemma_map_view_at(cidx as int);
            self.store.cache.lemma_map_view_at(cidx as int);
            assert(self.store.cache.map_view() =~= pre_map.insert(key, new_entry));
            assert(new_entry.device@ == pre_map[key].device@.push((bid, maker)));
            assert(block_roles_ok_fields(
                pre_cache,
                self.workload.owners.vals_spec(),
                self.workload.groups.vals_spec(),
                self.store.holds.vals_spec(),
                self.workload.copies.vals_spec(),
                self.handoffs.imported_sources.vals_spec(),
                pre_gh,
                pre_gp,
                self._ghost_commit@,
                bid,
            ));
            assert forall|o: (ClientId, OwnerId)| !#[trigger] owner_pins(self.workload.owners.map_view(), o, bid) by {
                lemma_no_owner_pins(&self.workload.owners, o, bid);
            };
            assert(device_pins_visible(self.workload.owners.map_view(), self.topology.sessions.map_view(), (bid, maker)));
            lemma_pins_visible_push(
                self.workload.owners.map_view(),
                pre_map,
                self.topology.sessions.map_view(),
                key,
                new_entry,
                bid,
                maker,
            );

            // No load fill writes `bid`, which had no device copy, so every load fill stays
            // visible (P5).
            lemma_cache_push_kept(pre_map, key, new_entry, bid, maker);
            assert(seq_sum(pre_cache, f_entry_device_refs(bid)) == 0);
            assert forall|t: (QueueId, RequestId), j: int|
                self.workload.copies.map_view().dom().contains(t) && 0 <= j < self.workload.copies.map_view()[t]@.len()
                    && is_load_fill(#[trigger] self.workload.copies.map_view()[t]@[j])
            implies Some(self.workload.copies.map_view()[t]@[j].write) != Some(bid)
            by {
                lemma_load_fill_refs(self.workload.copies, pre_cache, t, j);
            };
            lemma_fills_visible_cache(
                self.workload.copies.map_view(),
                pre_map,
                self.store.cache.map_view(),
                self.topology.sessions.map_view(),
                Some(bid),
            );
            self.store.cache.lemma_wf_lens();
            assert(seq_sum(self.store.cache.vals_spec(), f_entry_device_refs(bid)) == 1);
            let last = pre_map[key].device@.len() as int;
            assert(self.store.cache.vals_spec()[cidx as int].device@[last] == (bid, maker));
            assert forall|k: Key, d: int|
                self.store.cache.dom_spec().contains(k) && 0 <= d < self.store.cache.map_view()[k].device@.len()
                    && (#[trigger] self.store.cache.map_view()[k].device@[d]).0 == bid
            implies self.store.cache.map_view()[k].device@[d].1 == maker
            by {
                let c2 = choose|c: int| 0 <= c < self.store.cache.keys_spec().len() && self.store.cache.keys_spec()[c] == k;
                self.store.cache.lemma_map_view_at(c2);
                lemma_device_copy_unique(self.store.cache.vals_spec(), bid, cidx as int, last, c2, d);
            };
        }
        self.mark_block_unheld(bid);
    }

    /// Sets the host copy of `self.store.cache` at `cidx` (previously `None`), transferring 1 reference
    /// from `ghost_held` and 1 private token from `ghost_priv` into `self.store.cache` when `host` is `Some((hid, _, _))`.
    #[verifier::spinoff_prover]
    pub(crate) fn cache_set_host(
        &mut self,
        cidx: usize,
        host: Option<(BlockId, Option<u64>, Encoding)>,
    )
        requires
            old(self).inv(),
            cidx < old(self).store.cache.keys_spec().len(),
            old(self).store.cache.vals_spec()[cidx as int].host.is_none(),
            match host {
                Some((hid, _, _)) => held_at(old(self)._ghost_held@, hid) >= 1
                    && held_at(old(self)._ghost_priv@, hid) >= 1,
                None => true,
            },
        ensures
            final(self).topology.sessions == old(self).topology.sessions,
            forall|b: BlockId| #[trigger] device_copies_kept(old(self).store.cache.map_view(), final(self).store.cache.map_view(), b),
            final(self).inv(),
            match host {
                Some((hid, _, _)) => held_eq(final(self)._ghost_held@, held_dec(old(self)._ghost_held@, hid, 1))
                    && held_eq(final(self)._ghost_priv@, held_dec(old(self)._ghost_priv@, hid, 1))
                    && seq_sum(final(self).store.cache.vals_spec(), f_entry_host_refs(hid)) == 1,
                None => final(self)._ghost_held@ == old(self)._ghost_held@
                    && final(self)._ghost_priv@ == old(self)._ghost_priv@,
            },
            forall|b: BlockId|
                seq_sum(final(self).store.cache.vals_spec(), f_entry_device_refs(b))
                    == seq_sum(old(self).store.cache.vals_spec(), f_entry_device_refs(b))
                && seq_sum(final(self).store.cache.vals_spec(), f_entry_host_refs(b))
                    == seq_sum(old(self).store.cache.vals_spec(), f_entry_host_refs(b)) + match host {
                        Some((hid, _, _)) if hid == b => 1nat,
                        _ => 0nat,
                    },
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
        let ghost pre_cache = self.store.cache.vals_spec();
        let ghost pre_map = self.store.cache.map_view();
        let ghost pre_entry = pre_cache[cidx as int];
        let ghost pre_tk = self.store.trial_keys;
        let ghost pre_gh = self._ghost_held@;
        let ghost pre_gp = self._ghost_priv@;
        let key = *self.store.cache.key_at(cidx);
        let mut entry = Entry {
            class: 0,
            device: Vec::new(),
            host: None,
            tokens: 0,
            remote: false,
        };
        let ghost blank = entry;
        self.store.cache.swap_val(cidx, &mut entry);
        entry.host = host;
        let ghost new_entry = entry;
        self.store.cache.swap_val(cidx, &mut entry);
        if let Some((hid, maker, _)) = host {
            if maker.is_some() {
                proof {
                    assert(self.store.trial_keys.wf()) by {
                        reveal(trial_keys_wf);
                    };
                }
                let _ = self.store.trial_keys.insert(key, ());
            }
            let reg = self.store.region(hid);
            self.store.non_paged_add(reg, key);
        }
        proof {
            // The device copies are unchanged: every pin stays visible (P5).
            old(self).store.cache.lemma_map_view_at(cidx as int);
            assert(self.store.cache.map_view() =~= pre_map.insert(key, new_entry));
            assert(trial_keys_wf(self.store.cache.map_view(), self.store.trial_keys)) by {
                assert(self.store.trial_keys.wf()) by {
                    reveal(trial_keys_wf);
                };
                if entry_has_trial(new_entry) {
                    if !match host { Some((_, Some(_), _)) => true, _ => false } {
                        assert(new_entry.device@ == pre_entry.device@);
                        assert(entry_has_trial(pre_entry));
                        reveal(trial_keys_wf);
                    }
                }
                lemma_trial_keys_wf_update_key(
                    pre_map,
                    self.store.cache.map_view(),
                    pre_tk,
                    self.store.trial_keys,
                    key,
                    new_entry,
                );
            };
            lemma_extents_unheld_sound_cache_update(
                self.paging.ledgers.map_view(),
                self.paging.places.map_view(),
                self.store.blocks@,
                pre_cache,
                self.store.cache.vals_spec(),
                self.handoffs.imported_by_block.dom_spec(),
                cidx as int,
            );
            lemma_cache_drop_visible(
                self.workload.owners.map_view(),
                self.workload.copies.map_view(),
                pre_map,
                self.topology.sessions.map_view(),
                key,
                blank,
                new_entry,
                None,
                false,
                self.store.cache.map_view(),
            );
            match host {
                Some((hid, _, _)) => {
                    self._ghost_held = Ghost(held_dec(pre_gh, hid, 1));
                    self._ghost_priv = Ghost(held_dec(pre_gp, hid, 1));
                }
                None => {}
            }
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
                    pre_cache,
                    self.workload.owners.vals_spec(),
                    self.workload.groups.vals_spec(),
                    self.store.holds.vals_spec(),
                    self.handoffs.borrows.vals_spec(),
                    self.paging.placing.vals_spec(),
                    self.workload.copies.vals_spec(),
                    self.handoffs.imported_sources.vals_spec(),
                    b,
                ));
                assert(self.store.cache.vals_spec() =~= pre_cache.update(cidx as int, new_entry));
                lemma_seq_sum_update(pre_cache, cidx as int, new_entry, f_entry_refs(b));
            };
            assert forall|b: BlockId|
                seq_sum(self.store.cache.vals_spec(), f_entry_device_refs(b))
                    == seq_sum(pre_cache, f_entry_device_refs(b))
                && seq_sum(self.store.cache.vals_spec(), f_entry_host_refs(b))
                    == seq_sum(pre_cache, f_entry_host_refs(b)) + match host {
                        Some((hid, _, _)) if hid == b => 1nat,
                        _ => 0nat,
                    }
            by {
                assert(self.store.cache.vals_spec() =~= pre_cache.update(cidx as int, new_entry));
                lemma_seq_sum_update(pre_cache, cidx as int, new_entry, f_entry_device_refs(b));
                lemma_seq_sum_update(pre_cache, cidx as int, new_entry, f_entry_host_refs(b));
            };
            if let Some((hid, _, _)) = host {
                assert(block_roles_ok_fields(
                    pre_cache,
                    self.workload.owners.vals_spec(),
                    self.workload.groups.vals_spec(),
                    self.store.holds.vals_spec(),
                    self.workload.copies.vals_spec(),
                    self.handoffs.imported_sources.vals_spec(),
                    pre_gh,
                    pre_gp,
                    self._ghost_commit@,
                    hid,
                ));
            }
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
                        pre_cache,
                        self.workload.owners.vals_spec(),
                        self.workload.groups.vals_spec(),
                        self.store.holds.vals_spec(),
                        self.workload.copies.vals_spec(),
                        self.handoffs.imported_sources.vals_spec(),
                        pre_gh,
                        pre_gp,
                        self._ghost_commit@,
                        b,
                    ));
                };
            };
            assert(cache_entries_wf(self.store.cache.vals_spec(), self.store.blocks@)) by {
                assert forall|ci: int| 0 <= ci < self.store.cache.vals_spec().len() implies {
                    let dev = (#[trigger] self.store.cache.vals_spec()[ci]).device@;
                    &&& forall|d: int| 0 <= d < dev.len() ==> {
                        let b2 = (#[trigger] dev[d]).0;
                        (b2 as int) < self.store.blocks@.len()
                            && self.store.blocks@[b2 as int].is_some()
                            && self.store.blocks@[b2 as int].unwrap().valid.nonempty_spec()
                            && self.store.blocks@[b2 as int].unwrap().has_storage_spec()
                    }
                    &&& forall|d1: int, d2: int|
                        #![trigger dev[d1], dev[d2]]
                        0 <= d1 < d2 < dev.len() ==> {
                            let b1 = dev[d1].0;
                            let b2 = dev[d2].0;
                            self.store.blocks@[b1 as int].unwrap().region_spec()
                                != self.store.blocks@[b2 as int].unwrap().region_spec()
                        }
                } by {
                    assert(self.store.cache.vals_spec()[ci].device@ == pre_cache[ci].device@);
                };
            };
            assert(fill_copies_cache_wf(self.workload.copies.vals_spec(), self.store.cache.vals_spec())) by {
                assert forall|ti: int, ci: int|
                    0 <= ti < self.workload.copies.vals_spec().len()
                        && 0 <= ci < (#[trigger] self.workload.copies.vals_spec()[ti])@.len()
                implies {
                    let cp = (#[trigger] self.workload.copies.vals_spec()[ti]@[ci]);
                    cp.fill ==> match cp.to {
                        Target::Owner { key: Some(_), .. } =>
                            seq_sum(self.store.cache.vals_spec(), f_entry_device_refs(cp.write)) == 1,
                        Target::Entry { remote: false, .. } =>
                            seq_sum(self.store.cache.vals_spec(), f_entry_host_refs(cp.write)) == 1
                                && forall|k: int| 0 <= k < self.workload.copies.vals_spec()[ti]@.len()
                                    ==> (#[trigger] self.workload.copies.vals_spec()[ti]@[k]).deadline.is_none(),
                        Target::Memory { .. } => true,
                        _ => false,
                    }
                } by {
                    let cp = self.workload.copies.vals_spec()[ti]@[ci];
                    if cp.fill {
                        match cp.to {
                            Target::Entry { remote: false, .. } => {
                                assert(seq_sum(pre_cache, f_entry_host_refs(cp.write)) == 1);
                                match host {
                                    Some((hid, _, _)) => {
                                        assert(block_roles_ok_fields(
                                            pre_cache,
                                            self.workload.owners.vals_spec(),
                                            self.workload.groups.vals_spec(),
                                            self.store.holds.vals_spec(),
                                            self.workload.copies.vals_spec(),
                                            self.handoffs.imported_sources.vals_spec(),
                                            pre_gh,
                                            pre_gp,
                                            self._ghost_commit@,
                                            hid,
                                        ));
                                        assert(cp.write != hid);
                                    }
                                    None => {}
                                }
                            }
                            _ => {}
                        }
                    }
                };
            };
        }
    }

    /// Proves [`cache_entries_wf`] is preserved across updating entry `cidx` (`pre_entry` ->
    /// `new_entry`, dropping at most `dev_at` from `device`) and optionally swap-removing `cidx`.
    proof fn lemma_cache_entries_wf_evict(
        pre_cache: Seq<Entry>,
        mid_cache: Seq<Entry>,
        post_cache: Seq<Entry>,
        blocks: Seq<Option<Block>>,
        cidx: int,
        pre_entry: Entry,
        new_entry: Entry,
        dev_at: Option<usize>,
        empty: bool,
    )
        requires
            cache_entries_wf(pre_cache, blocks),
            0 <= cidx < pre_cache.len(),
            pre_entry == pre_cache[cidx],
            match dev_at {
                Some(at) => (at as int) < pre_entry.device@.len()
                    && new_entry.device@ == pre_entry.device@.remove(at as int),
                None => new_entry.device@ == pre_entry.device@,
            },
            mid_cache =~= pre_cache.update(cidx, new_entry),
            empty ==> post_cache =~= if cidx == mid_cache.len() - 1 {
                mid_cache.drop_last()
            } else {
                mid_cache.update(cidx, mid_cache.last()).drop_last()
            },
            !empty ==> post_cache == mid_cache,
        ensures
            cache_entries_wf(post_cache, blocks),
    {
        assert forall|ci: int| 0 <= ci < post_cache.len() implies {
            let dev = (#[trigger] post_cache[ci]).device@;
            &&& forall|d: int| 0 <= d < dev.len() ==> {
                let bid = (#[trigger] dev[d]).0;
                (bid as int) < blocks.len()
                    && blocks[bid as int].is_some()
                    && blocks[bid as int].unwrap().valid.nonempty_spec()
                    && blocks[bid as int].unwrap().has_storage_spec()
            }
            &&& forall|d1: int, d2: int|
                #![trigger dev[d1], dev[d2]]
                0 <= d1 < d2 < dev.len() ==> {
                    let b1 = dev[d1].0;
                    let b2 = dev[d2].0;
                    blocks[b1 as int].unwrap().region_spec()
                        != blocks[b2 as int].unwrap().region_spec()
                }
        } by {
            let orig = if empty && ci == cidx {
                pre_cache.len() - 1
            } else {
                ci
            };
            if !empty && ci == cidx {
                let dev = post_cache[ci].device@;
                assert(dev == new_entry.device@);
                let pdev = pre_cache[cidx].device@;
                assert forall|d: int| 0 <= d < dev.len() implies {
                    let bid = (#[trigger] dev[d]).0;
                    (bid as int) < blocks.len()
                        && blocks[bid as int].is_some()
                        && blocks[bid as int].unwrap().valid.nonempty_spec()
                        && blocks[bid as int].unwrap().has_storage_spec()
                } by {
                    let pd = match dev_at {
                        Some(at) => if d < at as int { d } else { d + 1 },
                        None => d,
                    };
                    assert(pdev[pd] == dev[d]);
                };
                assert forall|d1: int, d2: int|
                    #![trigger dev[d1], dev[d2]]
                    0 <= d1 < d2 < dev.len() implies {
                        let b1 = dev[d1].0;
                        let b2 = dev[d2].0;
                        blocks[b1 as int].unwrap().region_spec()
                            != blocks[b2 as int].unwrap().region_spec()
                    } by {
                    let pd1 = match dev_at {
                        Some(at) => if d1 < at as int { d1 } else { d1 + 1 },
                        None => d1,
                    };
                    let pd2 = match dev_at {
                        Some(at) => if d2 < at as int { d2 } else { d2 + 1 },
                        None => d2,
                    };
                    assert(pdev[pd1] == dev[d1] && pdev[pd2] == dev[d2]);
                };
            } else {
                assert(post_cache[ci] == pre_cache[orig]);
            }
        };
    }

    /// Removes one device or host block (whose `refs == 1`) from `self.store.cache` at `cidx`, removing
    /// the cache entry if empty, and transfers its 1 reference into `self._ghost_held`.
    #[verifier::spinoff_prover]
    pub(crate) fn cache_evict_at(&mut self, cidx: usize, dev_at: Option<usize>) -> (res: Option<BlockId>)
        requires
            old(self).inv(),
            cidx < old(self).store.cache.keys_spec().len(),
            match dev_at {
                Some(at) => {
                    &&& at < old(self).store.cache.vals_spec()[cidx as int].device@.len()
                    &&& {
                        let bid = old(self).store.cache.vals_spec()[cidx as int].device@[at as int].0;
                        (bid as int) < old(self).store.blocks@.len()
                            && old(self).store.blocks@[bid as int].is_some()
                            && old(self).store.blocks@[bid as int].unwrap().refs == 1
                    }
                }
                None => match old(self).store.cache.vals_spec()[cidx as int].host {
                    Some((hid, _, _)) => (hid as int) < old(self).store.blocks@.len()
                        && old(self).store.blocks@[hid as int].is_some()
                        && old(self).store.blocks@[hid as int].unwrap().refs == 1,
                    None => true,
                },
            },
        ensures
            final(self).inv(),
            match res {
                Some(left) => held_eq(final(self)._ghost_held@, held_inc(old(self)._ghost_held@, left, 1))
                    && held_at(final(self)._ghost_priv@, left) < held_at(final(self)._ghost_held@, left)
                    && held_at(final(self)._ghost_commit@, left) < held_at(final(self)._ghost_held@, left),
                None => final(self)._ghost_held@ == old(self)._ghost_held@,
            },
            final(self)._ghost_priv@ == old(self)._ghost_priv@,
            final(self)._ghost_commit@ == old(self)._ghost_commit@,
            keeps_outputs(*old(self), *final(self)),
            final(self).workload.now == old(self).workload.now,
            final(self).topology.regions@.len() == old(self).topology.regions@.len(),
            final(self).workload.groups == old(self).workload.groups,
            // The copy that leaves is the one at `dev_at` (the host copy when `None`); only the
            // cache changes.
            dev_at.is_some() || old(self).store.cache.vals_spec()[cidx as int].host.is_some() ==> res.is_some(),
            match res {
                Some(left) => {
                    &&& left == match dev_at {
                        Some(at) => old(self).store.cache.vals_spec()[cidx as int].device@[at as int].0,
                        None => old(self).store.cache.vals_spec()[cidx as int].host.unwrap().0,
                    }
                    &&& held_at(old(self)._ghost_held@, left) == 0
                }
                None => true,
            },
            forall|b: BlockId| res != Some(b) ==>
                seq_sum(final(self).store.cache.vals_spec(), f_entry_device_refs(b))
                    == seq_sum(old(self).store.cache.vals_spec(), f_entry_device_refs(b))
                && seq_sum(final(self).store.cache.vals_spec(), f_entry_host_refs(b))
                    == seq_sum(old(self).store.cache.vals_spec(), f_entry_host_refs(b)),
            forall|b: BlockId| #[trigger] device_copies_kept(old(self).store.cache.map_view(), final(self).store.cache.map_view(), b),
            final(self).store.blocks@ == old(self).store.blocks@,
            final(self).topology.regions@ == old(self).topology.regions@,
            final(self).workload.owners == old(self).workload.owners,
            final(self).workload.copies == old(self).workload.copies,
            final(self).topology.sessions == old(self).topology.sessions,
            final(self).handoffs.imported_sources == old(self).handoffs.imported_sources,
            final(self).handoffs.imports == old(self).handoffs.imports,
            final(self).handoffs.borrows == old(self).handoffs.borrows,
            final(self).handoffs.lends == old(self).handoffs.lends,
            final(self).paging.placing == old(self).paging.placing,
    {
        hide(cache_entries_wf);
        proof {
            // The cache so far keeps every copy it had.
            lemma_kept_refl(self.store.cache.map_view());
        }
        if let Some(at) = dev_at {
            let drop_bid = self.store.cache.val_at(cidx).device[at].0;
            self.clear_block_unheld(drop_bid);
        }
        let ghost pre_cache = self.store.cache.vals_spec();
        let ghost pre_map = self.store.cache.map_view();
        let ghost pre_entry = pre_cache[cidx as int];
        let ghost pre_tk = self.store.trial_keys;
        let ghost pre_gh = self._ghost_held@;
        let key = *self.store.cache.key_at(cidx);
        let mut entry = Entry {
            class: 0,
            device: Vec::new(),
            host: None,
            tokens: 0,
            remote: false,
        };
        let ghost blank = entry;
        self.store.cache.swap_val(cidx, &mut entry);
        let left: BlockId = match dev_at {
            Some(at) => entry.device.remove(at).0,
            None => match entry.host.take() {
                Some((hid, _, _)) => hid,
                None => {
                    self.store.cache.swap_val(cidx, &mut entry);
                    proof {
                        assert(self.store.cache.vals_spec() =~= pre_cache);
                        assert(self.store.cache.map_view() == old(self).store.cache.map_view());
                    }
                    return None;
                }
            },
        };
        let empty = entry.device.len() == 0 && entry.host.is_none() && !entry.remote;
        let keep_trial = !empty && super::blocks::BlockStore::entry_has_trial_exec(&entry);
        let check_np = dev_at.is_none() || !self.store.paged(left);
        let reg = if check_np { self.store.region(left) } else { 0u8 };
        let still_in_reg =
            check_np && !empty && self.store.entry_has_non_paged_in_region(&entry, reg);
        let ghost new_entry = entry;
        self.store.cache.swap_val(cidx, &mut entry);
        let ghost mid_cache = self.store.cache.vals_spec();
        if empty {
            let _ = self.store.cache.remove_at(cidx);
        }
        proof {
            assert(self.store.trial_keys.wf()) by {
                reveal(trial_keys_wf);
            };
        }
        if !keep_trial {
            let _ = self.store.trial_keys.remove(&key);
        }
        if check_np && !still_in_reg {
            self.store.non_paged_remove(reg, &key);
        }
        proof {
            // Every device copy the entry keeps is one it had: every pin and every load fill
            // stays visible (P5).
            old(self).store.cache.lemma_map_view_at(cidx as int);
            Self::lemma_cache_entries_wf_evict(
                pre_cache,
                mid_cache,
                self.store.cache.vals_spec(),
                self.store.blocks@,
                cidx as int,
                pre_entry,
                new_entry,
                dev_at,
                empty,
            );
            lemma_extents_unheld_sound_cache_evict(
                self.paging.ledgers.map_view(),
                self.paging.places.map_view(),
                self.store.blocks@,
                pre_cache,
                mid_cache,
                self.store.cache.vals_spec(),
                self.handoffs.imported_by_block.dom_spec(),
                cidx as int,
                dev_at,
                left,
                empty,
            );
            if empty {
                assert(self.store.cache.map_view() =~= pre_map.remove(key));
                lemma_trial_keys_wf_remove_key(
                    pre_map,
                    self.store.cache.map_view(),
                    pre_tk,
                    self.store.trial_keys,
                    key,
                );
            } else {
                assert(self.store.cache.map_view() =~= pre_map.insert(key, new_entry));
                assert(keep_trial ==> self.store.trial_keys.dom_spec().contains(key)) by {
                    reveal(trial_keys_wf);
                    if keep_trial {
                        if exists|d: int| 0 <= d < new_entry.device@.len() && (#[trigger] new_entry.device@[d]).1 is Some {
                            let d = choose|d: int| 0 <= d < new_entry.device@.len() && (#[trigger] new_entry.device@[d]).1 is Some;
                            match dev_at {
                                Some(at) => {
                                    let pd = if d < at as int { d } else { d + 1 };
                                    assert(pre_entry.device@[pd] == new_entry.device@[d]);
                                }
                                None => {
                                    assert(pre_entry.device@[d] == new_entry.device@[d]);
                                }
                            }
                        } else {
                            assert(new_entry.host == pre_entry.host);
                        }
                        assert(entry_has_trial(pre_entry));
                        assert(pre_map.dom().contains(key) && pre_map[key] == pre_entry);
                    }
                };
                lemma_trial_keys_wf_update_key(
                    pre_map,
                    self.store.cache.map_view(),
                    pre_tk,
                    self.store.trial_keys,
                    key,
                    new_entry,
                );
            }
            lemma_cache_drop_visible(
                self.workload.owners.map_view(),
                self.workload.copies.map_view(),
                pre_map,
                self.topology.sessions.map_view(),
                key,
                blank,
                new_entry,
                match dev_at {
                    Some(at) => Some(at as int),
                    None => None,
                },
                empty,
                self.store.cache.map_view(),
            );
        }
        proof {
            self._ghost_held = Ghost(held_inc(pre_gh, left, 1));
            let ghost dev_at_int: Option<int> = match dev_at {
                Some(at) => Some(at as int),
                None => None,
            };
            if dev_at_int.is_none() {
                let (hm, he) = match pre_entry.host {
                    Some((_, m, e)) => (m, e),
                    None => arbitrary(),
                };
                assert(pre_entry.host == Some((left, hm, he)));
            }
            lemma_cache_remove_single_ref_refs(
                self.store.blocks@,
                pre_cache,
                mid_cache,
                self.store.cache.vals_spec(),
                cidx as int,
                pre_entry,
                new_entry,
                dev_at_int,
                empty,
                self.workload.owners.vals_spec(),
                self.workload.groups.vals_spec(),
                self.store.holds.vals_spec(),
                self.handoffs.borrows.vals_spec(),
                self.paging.placing.vals_spec(),
                self.workload.copies.vals_spec(),
                self.handoffs.imported_sources.vals_spec(),
                pre_gh,
                self._ghost_held@,
                left,
            );
            assert(block_roles_ok_fields(
                pre_cache,
                self.workload.owners.vals_spec(),
                self.workload.groups.vals_spec(),
                self.store.holds.vals_spec(),
                self.workload.copies.vals_spec(),
                self.handoffs.imported_sources.vals_spec(),
                pre_gh,
                self._ghost_priv@,
                self._ghost_commit@,
                left,
            ));
            lemma_cache_remove_single_ref_preserves_roles_inv(
                self.store.blocks@,
                pre_cache,
                mid_cache,
                self.store.cache.vals_spec(),
                cidx as int,
                pre_entry,
                new_entry,
                dev_at_int,
                empty,
                self.workload.owners.vals_spec(),
                self.workload.groups.vals_spec(),
                self.store.holds.vals_spec(),
                self.handoffs.borrows.vals_spec(),
                self.paging.placing.vals_spec(),
                self.workload.copies.vals_spec(),
                self.handoffs.imported_sources.vals_spec(),
                pre_gh,
                self._ghost_held@,
                self._ghost_priv@,
                self._ghost_commit@,
                left,
            );
        }
        Some(left)
    }

    /// Removes a key's copy in a region from the cache when nothing else
    /// holds it, and reclaims it. Returns whether it left.
    pub(crate) fn evict_in(&mut self, key: &Key, region: u8) -> bool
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
            final(self).topology.sessions == old(self).topology.sessions,
            final(self).workload.groups == old(self).workload.groups,
            final(self).workload.owners == old(self).workload.owners,
            reclaim_frame(*old(self), *final(self)),
    {
        let cidx = match self.store.cache_find(key) {
            Some(i) => i,
            None => return false,
        };
        let mut dev_at: Option<usize> = None;
        let mut i: usize = 0;
        let dev_len = self.store.cache.val_at(cidx).device.len();
        while i < dev_len
            invariant_except_break
                dev_at.is_none(),
            invariant
                self.inv(),
                self._ghost_held@ == old(self)._ghost_held@,
                self._ghost_priv@ == old(self)._ghost_priv@,
                self._ghost_commit@ == old(self)._ghost_commit@,
                self.store.cache == old(self).store.cache,
                self.store.blocks@ == old(self).store.blocks@,
                keeps_outputs(*old(self), *self),
                cidx < self.store.cache.keys_spec().len(),
                dev_len == self.store.cache.vals_spec()[cidx as int].device@.len(),
                0 <= i <= dev_len,
            ensures
                match dev_at {
                    Some(at) => at < self.store.cache.vals_spec()[cidx as int].device@.len()
                        && {
                            let bid = self.store.cache.vals_spec()[cidx as int].device@[at as int].0;
                            (bid as int) < self.store.blocks@.len()
                                && self.store.blocks@[bid as int].is_some()
                                && self.store.blocks@[bid as int].unwrap().refs == 1
                        },
                    None => true,
                },
            decreases dev_len - i,
        {
            let bid = self.store.cache.val_at(cidx).device[i].0;
            if self.store.region(bid) == region && self.store.refs(bid) == 1 {
                dev_at = Some(i);
                break;
            }
            i = i + 1;
        }
        let host_evict = if dev_at.is_none() {
            match self.store.cache.val_at(cidx).host {
                Some((hid, _, _)) => self.store.region(hid) == region && self.store.refs(hid) == 1,
                None => false,
            }
        } else {
            false
        };
        if dev_at.is_none() && !host_evict {
            return false;
        }
        let left = match self.cache_evict_at(cidx, dev_at) {
            Some(bid) => bid,
            None => return false,
        };
        self.set_block_cached(left, None);
        self.reclaim(left);
        true
    }

    /// Allocates up to `count` new blocks of `size` units each from `region`, as long as its free
    /// runs hold them: a region's blocks take its free units and evict nothing. With
    /// `reservation` `Some((session, number))` the units come from that reservation alone
    /// ([`Region::take_reserved`]); without one, from the free units no reservation holds.
    ///
    /// [`Region::take_reserved`]: super::region::Region::take_reserved
    pub(crate) fn obtain(
        &mut self,
        (region, reservation): (u8, Option<(ClientId, u64)>),
        class: u8,
        encoding: Encoding,
        count: u32,
        size: u32,
        valid: Validity,
    ) -> (blocks: Vec<BlockId>)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            forall|b: BlockId| #[trigger] held_at(final(self)._ghost_held@, b)
                == held_at(old(self)._ghost_held@, b) + bid_seq_count(blocks@, b),
            forall|b: BlockId| #[trigger] held_at(final(self)._ghost_priv@, b)
                == held_at(old(self)._ghost_priv@, b) + bid_seq_count(blocks@, b),
            final(self)._ghost_commit@ == old(self)._ghost_commit@,
            blocks@.len() <= count as nat,
            forall|j: int| 0 <= j < blocks@.len() ==> {
                let bid = #[trigger] blocks@[j];
                &&& (bid as int) < final(self).store.blocks@.len()
                &&& final(self).store.blocks@[bid as int].is_some()
                &&& final(self).store.blocks@[bid as int].unwrap().valid == valid
                &&& final(self).store.blocks@[bid as int].unwrap().has_storage_spec()
            },
            keeps_outputs(*old(self), *final(self)),
            final(self).workload.now == old(self).workload.now,
            final(self).topology.regions@.len() == old(self).topology.regions@.len(),
            final(self).workload.groups == old(self).workload.groups,
            final(self).workload.owners == old(self).workload.owners,
            final(self).store.cache == old(self).store.cache,
            final(self).store.holds == old(self).store.holds,
            final(self).handoffs.borrows == old(self).handoffs.borrows,
            final(self).paging.placing == old(self).paging.placing,
            final(self).workload.copies == old(self).workload.copies,
            final(self).topology.classes == old(self).topology.classes,
            final(self).topology.sessions == old(self).topology.sessions,
            final(self).handoffs.imports == old(self).handoffs.imports,
            final(self).store.blocks@.len() >= old(self).store.blocks@.len(),
            forall|b: int| 0 <= b < old(self).store.blocks@.len() && old(self).store.blocks@[b].is_some()
                ==> final(self).store.blocks@[b] == old(self).store.blocks@[b],
    {
        let mut blocks: Vec<BlockId> = Vec::new();
        let mut n: u32 = 0;
        while n < count
            invariant
                self.inv(),
                forall|b: BlockId| #[trigger] held_at(self._ghost_held@, b)
                    == held_at(old(self)._ghost_held@, b) + bid_seq_count(blocks@, b),
                forall|b: BlockId| #[trigger] held_at(self._ghost_priv@, b)
                    == held_at(old(self)._ghost_priv@, b) + bid_seq_count(blocks@, b),
                self._ghost_commit@ == old(self)._ghost_commit@,
                blocks@.len() == n as nat,
                forall|j: int| 0 <= j < blocks@.len() ==> {
                    let bid = #[trigger] blocks@[j];
                    &&& (bid as int) < self.store.blocks@.len()
                    &&& self.store.blocks@[bid as int].is_some()
                    &&& self.store.blocks@[bid as int].unwrap().valid == valid
                    &&& self.store.blocks@[bid as int].unwrap().has_storage_spec()
                },
                keeps_outputs(*old(self), *self),
                self.workload.now == old(self).workload.now,
                self.topology.regions@.len() == old(self).topology.regions@.len(),
                self.workload.groups == old(self).workload.groups,
                self.workload.owners == old(self).workload.owners,
                self.store.cache == old(self).store.cache,
                self.store.holds == old(self).store.holds,
                self.handoffs.borrows == old(self).handoffs.borrows,
                self.paging.placing == old(self).paging.placing,
                self.workload.copies == old(self).workload.copies,
                self.topology.classes == old(self).topology.classes,
                self.topology.sessions == old(self).topology.sessions,
                self.handoffs.imports == old(self).handoffs.imports,
                self.store.blocks@.len() >= old(self).store.blocks@.len(),
                forall|b: int| 0 <= b < old(self).store.blocks@.len() && old(self).store.blocks@[b].is_some()
                    ==> self.store.blocks@[b] == old(self).store.blocks@[b],
                0 <= n <= count,
            decreases count - n,
        {
            match self.take_and_alloc_block((region, reservation), class, encoding, size, valid, 0) {
                Some(bid) => {
                    let ghost pre_b = blocks@;
                    blocks.push(bid);
                    proof {
                        assert forall|b: BlockId| #[trigger] held_at(self._ghost_held@, b)
                            == held_at(old(self)._ghost_held@, b) + bid_seq_count(blocks@, b)
                        by {
                            lemma_seq_sum_push(pre_b, bid, f_bid_count(b));
                        };
                        assert forall|b: BlockId| #[trigger] held_at(self._ghost_priv@, b)
                            == held_at(old(self)._ghost_priv@, b) + bid_seq_count(blocks@, b)
                        by {
                            lemma_seq_sum_push(pre_b, bid, f_bid_count(b));
                        };
                    }
                }
                None => break,
            }
            n = n + 1;
        }
        blocks
    }

    /// Whether paged block `bid` holds any page still sitting in an epoch-private dual mutable
    /// arena (`kv_rw`, tagged [`LEDGER_MUTABLE`] or where `immutable_region_for(r).is_some()`)
    /// written by a different session (`paged.writer != client`). Each engine epoch maps its own
    /// private `MutableArena`, so another session must never pin or take an unpublished `kv_rw`
    /// block even after the writer session has closed; published blocks whose pages lie in
    /// `ImmutableArena` (`kv_ro`) remain freely shareable across sessions.
    pub(crate) fn block_in_foreign_dual_mutable(&self, client: ClientId, bid: BlockId) -> bool
        requires
            self.inv(),
    {
        if bid >= self.store.blocks.len() {
            return false;
        }
        let paged = match &self.store.blocks[bid] {
            Some(block) => match &block.paged {
                Some(paged) => paged,
                None => return false,
            },
            None => return false,
        };
        if paged.writer == client {
            return false;
        }
        if paged.tag == LEDGER_MUTABLE {
            return true;
        }
        let mut i: usize = 0;
        while i < paged.pages.len()
            invariant
                self.inv(),
                0 <= i <= paged.pages@.len(),
            decreases paged.pages@.len() - i,
        {
            if let crate::storage::Location::Page(p) = paged.pages[i] {
                if p.arena <= 255 && self.immutable_region_for(p.arena as u8).is_some() {
                    return true;
                }
            }
            i = i + 1;
        }
        false
    }

    /// Whether `self.store.cache[cidx]` already holds another device copy (`ob != block`) whose
    /// pages all reside in shared immutable arena `dst`, is not in a closed region, matches
    /// `block`'s representation (`encoding`), covers `block`'s validity (`valid`), and satisfies
    /// visibility: when `client` is `Some(c)`, visible to session `c`; when `client` is `None`,
    /// a permanent non-trial copy (`maker.is_none()`).
    pub(crate) fn entry_has_published_copy_in_arena(
        &self,
        client: Option<ClientId>,
        cidx: usize,
        dst: u8,
        block: BlockId,
    ) -> bool
        requires
            self.inv(),
            cidx < self.store.cache.keys_spec().len(),
    {
        if block >= self.store.blocks.len() || self.store.blocks[block].is_none() {
            return false;
        }
        let wanted_enc = self.store.encoding(block);
        let wanted_valid = self.store.valid(block);
        let entry = self.store.cache.val_at(cidx);
        let mut i: usize = 0;
        while i < entry.device.len()
            invariant
                self.inv(),
                cidx < self.store.cache.keys_spec().len(),
                *entry == self.store.cache.vals_spec()[cidx as int],
                0 <= i <= entry.device@.len(),
            decreases entry.device@.len() - i,
        {
            let (ob, ob_maker) = entry.device[i];
            if ob != block {
                let visible = match client {
                    Some(c) => self.topology.visible(ob_maker, c),
                    None => ob_maker.is_none(),
                };
                if visible
                    && self.block_all_pages_in_arena(ob, dst)
                    && !self.block_in_closed_region(ob)
                {
                    let held_enc = self.store.encoding(ob);
                    if bytes32_eq(&held_enc.0, &wanted_enc.0)
                        && bytes32_eq(&held_enc.1, &wanted_enc.1)
                        && self.store.valid(ob).covers(wanted_valid)
                    {
                        return true;
                    }
                }
            }
            i = i + 1;
        }
        false
    }

    /// Whether `self.store.cache[cidx]` already holds a device copy covering `(client, region,
    /// block)`: either a copy in `region` itself (preserving [`cache_entries_wf`] per-region
    /// uniqueness), or—when `region` is an epoch-private dual mutable arena (`kv_rw`) paired with
    /// shared `kv_ro`—an already-published visible copy in `kv_ro` with matching representation
    /// and covering validity.
    pub(crate) fn entry_has_copy_for(
        &self,
        client: ClientId,
        cidx: usize,
        region: u8,
        block: BlockId,
    ) -> (res: bool)
        requires
            self.inv(),
            cidx < self.store.cache.keys_spec().len(),
        ensures
            !res ==> forall|d: int|
                0 <= d < self.store.cache.vals_spec()[cidx as int].device@.len()
                    ==> self.store.region_spec((#[trigger] self.store.cache.vals_spec()[cidx as int].device@[d]).0) != region,
    {
        if self.store.entry_copy_in_at(cidx, region).is_some() {
            return true;
        }
        if let Some(dst) = self.immutable_region_for(region) {
            if self.store.paged(block)
                && self.entry_has_published_copy_in_arena(Some(client), cidx, dst, block)
            {
                return true;
            }
        }
        false
    }

    /// Checks whether `dst_paged` has the same page count and per-page byte sizes as `src_paged`,
    /// with distinct places and no in-flight move, publish demand, or cross-ledger publish pin on
    /// any destination page in either its owning ledger or its paired immutable ledger (`kv_ro`),
    /// returning the destination pages.
    fn repoint_dest_pages(
        &self,
        src_paged: &super::pages::PageTable,
        dst_paged: &super::pages::PageTable,
    ) -> (res: Option<Vec<crate::storage::Page>>)
        requires
            self.inv(),
            src_paged.pages@.len() > 0,
        ensures
            match res {
                Some(dest) => {
                    &&& dest@.len() > 0
                    &&& forall|j: int| 0 <= j < dest@.len() ==> {
                        let q = #[trigger] dest@[j];
                        &&& (q.arena <= 255 ==> match self.first_arena_ledger_spec(q.arena as u8, 0) {
                            Some(lidx) =>
                                !super::arena::moving_from(self.paging.ledgers.vals_spec()[lidx].view(), q)
                                    && !super::arena::page_pinned(self.paging.ledgers.vals_spec()[lidx].view(), q),
                            None => true,
                        })
                        &&& (q.arena <= 255 && (q.arena as int) < self.topology.regions@.len() ==>
                            match self.topology.regions@[q.arena as int].immutable_partner {
                                Some(ro) => match self.first_arena_ledger_spec(ro, 0) {
                                    Some(ro_lidx) =>
                                        !super::arena::moving_from(self.paging.ledgers.vals_spec()[ro_lidx].view(), q),
                                    None => true,
                                },
                                None => true,
                            })
                    }
                }
                None => true,
            },
    {
        if dst_paged.pages.len() != src_paged.pages.len() {
            return None;
        }
        let dst_fallback: super::LedgerId = (dst_paged.ledger, dst_paged.tag);
        let mut dest_pages: Vec<crate::storage::Page> = Vec::with_capacity(dst_paged.pages.len());
        let mut k: usize = 0;
        while k < dst_paged.pages.len()
            invariant
                self.inv(),
                0 <= k <= dst_paged.pages@.len(),
                dst_paged.pages@.len() == src_paged.pages@.len(),
                src_paged.pages@.len() > 0,
                dest_pages@.len() == k,
                forall|j: int| 0 <= j < dest_pages@.len() ==> {
                    let q = #[trigger] dest_pages@[j];
                    &&& (q.arena <= 255 ==> match self.first_arena_ledger_spec(q.arena as u8, 0) {
                        Some(lidx) =>
                            !super::arena::moving_from(self.paging.ledgers.vals_spec()[lidx].view(), q)
                                && !super::arena::page_pinned(self.paging.ledgers.vals_spec()[lidx].view(), q),
                        None => true,
                    })
                    &&& (q.arena <= 255 && (q.arena as int) < self.topology.regions@.len() ==>
                        match self.topology.regions@[q.arena as int].immutable_partner {
                            Some(ro) => match self.first_arena_ledger_spec(ro, 0) {
                                Some(ro_lidx) =>
                                    !super::arena::moving_from(self.paging.ledgers.vals_spec()[ro_lidx].view(), q),
                                None => true,
                            },
                            None => true,
                        })
                },
            decreases dst_paged.pages@.len() - k,
        {
            match (src_paged.pages[k], dst_paged.pages[k]) {
                (
                    crate::storage::Location::Page(p),
                    crate::storage::Location::Page(q),
                ) if p.bytes == q.bytes
                    && (p.arena != q.arena || p.offset != q.offset) =>
                {
                    let q_lidx = if q.arena <= 255 {
                        match self.arena_ledger(q.arena as u8) {
                            Some(lidx) => Some(lidx),
                            None => self.paging.ledger_find(dst_fallback),
                        }
                    } else {
                        self.paging.ledger_find(dst_fallback)
                    };
                    let q_moving = match q_lidx {
                        Some(lidx) => {
                            proof {
                                self.paging.ledgers.lemma_map_view_at(lidx as int);
                            }
                            let ledger = self.paging.ledgers.val_at(lidx);
                            ledger.has_publish_from_page(q) || ledger.has_page_pin(q)
                        }
                        None => true,
                    };
                    if q_moving {
                        return None;
                    }
                    // Cross-ledger `kv_rw -> kv_ro` publish flights live in the paired immutable
                    // ledger (`ro_ledger`), not `q_ledger`; never repoint onto a `kv_rw` page that
                    // already has an open, queued, or in-flight publish moving it out.
                    if q.arena <= 255 {
                        if let Some(ro_region) = self.immutable_region_for(q.arena as u8) {
                            if let Some(ro_lidx) = self.arena_ledger(ro_region) {
                                proof {
                                    self.paging.ledgers.lemma_map_view_at(ro_lidx as int);
                                }
                                if self.paging.ledgers.val_at(ro_lidx).has_publish_from_page(q) {
                                    return None;
                                }
                            }
                        }
                    }
                    dest_pages.push(q);
                }
                _ => return None,
            }
            k = k + 1;
        }
        Some(dest_pages)
    }

    /// Finds an already-cached device copy (`existing != block`) in `self.store.cache[cidx]`
    /// suitable for zero-copy page-table repointing of paged `block` on `queue`: visible to
    /// `queue.0`, physically residing in `region` or its shared immutable partner `kv_ro`, within
    /// `queue.0`'s mapped extent in every segmented arena, not on host or in a closed/foreign
    /// dual-mutable region, matching `block`'s representation and covering its validity, with
    /// matching page count and byte sizes, not isolated from `queue`, and with no in-flight move
    /// on any destination page.
    pub(crate) fn entry_repoint_target(
        &self,
        queue: QueueId,
        cidx: usize,
        region: u8,
        block: BlockId,
    ) -> (res: Option<(BlockId, Vec<crate::storage::Page>)>)
        requires
            self.inv(),
            cidx < self.store.cache.keys_spec().len(),
        ensures
            match res {
                Some((existing, dest)) => {
                    &&& existing != block
                    &&& (existing as int) < self.store.blocks@.len()
                    &&& self.store.blocks@[existing as int].is_some()
                    &&& !self.on_host_spec(existing)
                    &&& seq_sum(self.store.cache.vals_spec(), f_entry_device_refs(existing)) == 1
                    &&& block_seen_map(
                        self.store.cache.map_view(),
                        self.topology.sessions.map_view(),
                        existing,
                        queue.0,
                    )
                    &&& dest@.len() > 0
                }
                None => true,
            },
    {
        if block >= self.store.blocks.len() {
            return None;
        }
        let Some(src_blk) = &self.store.blocks[block] else {
            return None;
        };
        if src_blk.runs.len() > 0 {
            return None;
        }
        let Some(src_paged) = &src_blk.paged else {
            return None;
        };
        if src_paged.pages.len() == 0 {
            return None;
        }
        let client = queue.0;
        let wanted_enc = self.store.encoding(block);
        let wanted_valid = self.store.valid(block);
        let immutable_dst = self.immutable_region_for(region);
        proof {
            self.store.cache.lemma_wf_lens();
        }
        let entry = self.store.cache.val_at(cidx);
        let mut i: usize = 0;
        while i < entry.device.len()
            invariant
                self.inv(),
                client == queue.0,
                cidx < self.store.cache.keys_spec().len(),
                cidx < self.store.cache.vals_spec().len(),
                *entry == self.store.cache.vals_spec()[cidx as int],
                (block as int) < self.store.blocks@.len(),
                self.store.blocks@[block as int].is_some(),
                *src_blk == self.store.blocks@[block as int].unwrap(),
                src_blk.paged == Some(*src_paged),
                src_paged.pages@.len() > 0,
                0 <= i <= entry.device@.len(),
            decreases entry.device@.len() - i,
        {
            let (ob, ob_maker) = entry.device[i];
            if ob != block
                && self.topology.visible(ob_maker, client)
                && !self.lies_on_host(ob)
                && !self.block_in_closed_region(ob)
                && !self.block_in_foreign_dual_mutable(client, ob)
                && !self.moved_elsewhere(queue, ob)
                && self.block_within_client_mapped(client, ob)
            {
                let in_target_arena = self.block_all_pages_in_arena(ob, region)
                    || match immutable_dst {
                        Some(dst) => self.block_all_pages_in_arena(ob, dst),
                        None => false,
                    };
                let held_enc = self.store.encoding(ob);
                if in_target_arena
                    && bytes32_eq(&held_enc.0, &wanted_enc.0)
                    && bytes32_eq(&held_enc.1, &wanted_enc.1)
                    && self.store.valid(ob).covers(wanted_valid)
                    && ob < self.store.blocks.len()
                {
                    if let Some(dst_blk) = &self.store.blocks[ob] {
                        if let Some(dst_paged) = &dst_blk.paged {
                            if let Some(dest_pages) = self.repoint_dest_pages(src_paged, dst_paged) {
                                proof {
                                    self.store.cache.lemma_wf_lens();
                                    lemma_seq_sum_at(entry.device@, i as int, f_device_refs(ob));
                                    lemma_seq_sum_at(
                                        self.store.cache.vals_spec(),
                                        cidx as int,
                                        f_entry_refs(ob),
                                    );
                                    lemma_seq_sum_at(
                                        self.store.cache.vals_spec(),
                                        cidx as int,
                                        f_entry_device_refs(ob),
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
                                        ob,
                                    ));
                                    self.lemma_held_is_live(ob);
                                    assert forall|kk: Key, d: int|
                                        self.store.cache.map_view().dom().contains(kk)
                                            && 0 <= d < self.store.cache.map_view()[kk].device@.len()
                                            && (#[trigger] self.store.cache.map_view()[kk].device@[d]).0 == ob
                                        implies spec_visible_client(
                                            self.topology.sessions.map_view(),
                                            self.store.cache.map_view()[kk].device@[d].1,
                                            queue.0,
                                        )
                                    by {
                                        let c2 = choose|c: int|
                                            0 <= c < self.store.cache.keys_spec().len()
                                                && self.store.cache.keys_spec()[c] == kk;
                                        self.store.cache.lemma_map_view_at(c2);
                                        lemma_device_copy_unique(
                                            self.store.cache.vals_spec(),
                                            ob,
                                            cidx as int,
                                            i as int,
                                            c2,
                                            d,
                                        );
                                        assert(c2 == cidx as int && d == i as int);
                                        assert(self.store.cache.map_view()[kk] == self.store.cache.vals_spec()[cidx as int]);
                                        assert(self.store.cache.vals_spec()[cidx as int].device@[i as int] == (ob, ob_maker));
                                        assert(self.store.cache.map_view()[kk].device@[d].1 == ob_maker);
                                        assert(client == queue.0);
                                    };
                                }
                                return Some((ob, dest_pages));
                            }
                        }
                    }
                }
            }
            i = i + 1;
        }
        None
    }

    /// The device copy of a key that a group of a session may use.
    pub(crate) fn usable(
        &self,
        client: ClientId,
        group: GroupId,
        class: u8,
        key: &Key,
    ) -> (res: Option<BlockId>)
        requires
            self.inv(),
        ensures
            match res {
                Some(bid) => (bid as int) < self.store.blocks@.len()
                    && self.store.blocks@[bid as int].is_some()
                    && seq_sum(self.store.cache.vals_spec(), f_entry_device_refs(bid)) == 1
                    // The block's one device copy is one `client`'s session sees (P5).
                    && block_seen_map(self.store.cache.map_view(), self.topology.sessions.map_view(), bid, client),
                None => true,
            },
    {
        let region = match self.workload.region(client, group, class) {
            Ok(r) => r,
            Err(_) => return None,
        };
        let memory = self.lies_in(region, self.memory(client, group));
        // A context class's pages lie in arenas that every arena of their memory's mapping
        // addresses: a copy in another session's arena of the group's memory serves it as well
        // (a prefix hit across epochs pins pages of the arena of the epoch that wrote them).
        let paged = self.paged_class(client, class);
        // Only a copy in the group's own representation serves it: another element type, block
        // layout or number of ranks holds the same content in bytes its kernels do not read.
        let wanted = self.topology.representation(client, class);
        let cidx = match self.store.cache_find(key) {
            Some(i) => i,
            None => return None,
        };
        let entry = self.store.cache.val_at(cidx);
        if entry.class != class {
            return None;
        }
        let mut i: usize = 0;
        while i < entry.device.len()
            invariant
                self.inv(),
                cidx < self.store.cache.keys_spec().len(),
                *entry == self.store.cache.vals_spec()[cidx as int],
                0 <= i <= entry.device@.len(),
            decreases entry.device@.len() - i,
        {
            let (bid, maker) = entry.device[i];
            let placed = if paged {
                self.store.paged(bid)
            } else {
                self.store.region(bid) == region
            };
            let held = self.store.encoding(bid);
            if placed
                && bytes32_eq(&held.0, &wanted.0)
                && bytes32_eq(&held.1, &wanted.1)
                && self.store.valid(bid).meets(memory)
                && self.topology.visible(maker, client)
                && !self.block_in_foreign_dual_mutable(client, bid)
                && !self.block_in_closed_region(bid)
            {
                proof {
                    self.store.cache.lemma_wf_lens();
                    lemma_seq_sum_at(entry.device@, i as int, f_device_refs(bid));
                    lemma_seq_sum_at(self.store.cache.vals_spec(), cidx as int, f_entry_refs(bid));
                    lemma_seq_sum_at(self.store.cache.vals_spec(), cidx as int, f_entry_device_refs(bid));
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
                    self.lemma_held_is_live(bid);
                    assert forall|k: Key, d: int|
                        self.store.cache.map_view().dom().contains(k) && 0 <= d < self.store.cache.map_view()[k].device@.len()
                            && (#[trigger] self.store.cache.map_view()[k].device@[d]).0 == bid
                        implies spec_visible_client(self.topology.sessions.map_view(), self.store.cache.map_view()[k].device@[d].1, client)
                    by {
                        let c2 = choose|c: int| 0 <= c < self.store.cache.keys_spec().len() && self.store.cache.keys_spec()[c] == k;
                        self.store.cache.lemma_map_view_at(c2);
                        lemma_device_copy_unique(self.store.cache.vals_spec(), bid, cidx as int, i as int, c2, d);
                    };
                }
                return Some(bid);
            }
            i = i + 1;
        }
        None
    }


}

} // verus!

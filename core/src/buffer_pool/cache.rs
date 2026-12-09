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

    /// O(1) hash lookup in `self.cache`.
    pub(crate) fn cache_find(&self, key: &Key) -> (res: Option<usize>)
        requires
            self.inv(),
        ensures
            match res {
                Some(idx) => idx < self.cache.keys_spec().len()
                    && self.cache.keys_spec()[idx as int] == *key,
                None => !self.cache.dom_spec().contains(*key),
            },
    {
        self.cache.find(key)
    }

    pub(crate) fn cache_get(&self, key: &Key) -> (res: Option<&Entry>)
        requires
            self.inv(),
        ensures
            match res {
                Some(v) => self.cache.dom_spec().contains(*key) && *v == self.cache.map_view()[*key],
                None => !self.cache.dom_spec().contains(*key),
            },
    {
        self.cache.get(key)
    }

    pub(crate) fn cache_ensure(&mut self, key: Key, class: u8, tokens: u16) -> (idx: usize)
        requires
            old(self).inv(),
        ensures
            // Every device copy stays (P5).
            forall|b: BlockId| #[trigger] device_copies_kept(old(self).cache.map_view(), final(self).cache.map_view(), b),
            final(self).sessions == old(self).sessions,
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
            final(self).imported_sources == old(self).imported_sources,
            final(self).blocks@ == old(self).blocks@,
            idx < final(self).cache.keys_spec().len(),
            old(self).cache.dom_spec().contains(key) ==> final(self).cache.keys_spec() == old(self).cache.keys_spec()
                && final(self).cache.vals_spec() == old(self).cache.vals_spec()
                && final(self).cache.keys_spec()[idx as int] == key,
            !old(self).cache.dom_spec().contains(key) ==> final(self).cache.vals_spec()[idx as int].host.is_none()
                && final(self).cache.vals_spec()[idx as int].device@.len() == 0,
            forall|b: BlockId|
                seq_sum(final(self).cache.vals_spec(), f_entry_device_refs(b))
                    == seq_sum(old(self).cache.vals_spec(), f_entry_device_refs(b))
                && seq_sum(final(self).cache.vals_spec(), f_entry_host_refs(b))
                    == seq_sum(old(self).cache.vals_spec(), f_entry_host_refs(b)),
    {
        proof {
            // The cache so far keeps every copy it had.
            lemma_kept_refl(self.cache.map_view());
        }
        let ghost pre_cache = self.cache.vals_spec();
        proof {
            self.cache.lemma_wf_lens();
        }
        let entry = Entry {
            class,
            device: Vec::new(),
            host: None,
            tokens,
            remote: false,
        };
        let ghost new_e = entry;
        let idx = self.cache.insert_or_get_index(key, entry);
        proof {
            if !old(self).cache.dom_spec().contains(key) {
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
                        self.ghost_held@,
                        pre_cache,
                        self.owners.vals_spec(),
                        self.groups.vals_spec(),
                        self.holds.vals_spec(),
                        self.borrows.vals_spec(),
                        self.placing.vals_spec(),
                        self.copies.vals_spec(),
                        self.imported_sources.vals_spec(),
                        bid,
                    ));
                    assert(entry_refs(new_e, bid) == 0);
                    lemma_seq_sum_push(pre_cache, new_e, f_entry_refs(bid));
                };
                assert forall|bid: BlockId|
                    seq_sum(self.cache.vals_spec(), f_entry_device_refs(bid))
                        == seq_sum(pre_cache, f_entry_device_refs(bid))
                    && seq_sum(self.cache.vals_spec(), f_entry_host_refs(bid))
                        == seq_sum(pre_cache, f_entry_host_refs(bid))
                by {
                    lemma_seq_sum_push(pre_cache, new_e, f_entry_device_refs(bid));
                    lemma_seq_sum_push(pre_cache, new_e, f_entry_host_refs(bid));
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
                            pre_cache,
                            self.owners.vals_spec(),
                            self.groups.vals_spec(),
                            self.holds.vals_spec(),
                            self.copies.vals_spec(),
                            self.imported_sources.vals_spec(),
                            self.ghost_held@,
                            self.ghost_priv@,
                            self.ghost_commit@,
                            bid,
                        ));
                    };
                };
                assert(self.cache.vals_spec()[idx as int] == new_e);

                // The new entry has no device copies, so pin visibility only
                // concerns the copies already in the map.
                assert(new_e.device@.len() == 0);
                lemma_pins_visible_entry(
                    self.owners.map_view(),
                    old(self).cache.map_view(),
                    self.sessions.map_view(),
                    key,
                    new_e,
                );
                assert(self.cache.map_view() =~= old(self).cache.map_view().insert(key, new_e));
                lemma_cache_entry_kept(old(self).cache.map_view(), key, new_e, None);
                lemma_fills_visible_cache(
                    self.copies.map_view(),
                    old(self).cache.map_view(),
                    self.cache.map_view(),
                    self.sessions.map_view(),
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
            eidx < old(self).cache.keys_spec().len(),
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
            final(self).blocks@ == old(self).blocks@,
    {
        let ghost pre_cache = self.cache.vals_spec();
        let ghost pre_map = self.cache.map_view();
        let ghost pre_e = pre_cache[eidx as int];
        let mut entry = Entry {
            class: 0,
            device: Vec::new(),
            host: None,
            tokens: 0,
            remote: false,
        };
        let ghost blank = entry;
        self.cache.swap_val(eidx, &mut entry);
        entry.remote = true;
        let ghost new_e = entry;
        self.cache.swap_val(eidx, &mut entry);
        proof {
            // The device copies are unchanged: every pin stays visible (P5).
            let key = old(self).cache.keys_spec()[eidx as int];
            old(self).cache.lemma_map_view_at(eidx as int);
            lemma_cache_drop_visible(
                self.owners.map_view(),
                self.copies.map_view(),
                pre_map,
                self.sessions.map_view(),
                key,
                blank,
                new_e,
                None,
                false,
                self.cache.map_view(),
            );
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
                    self.ghost_held@,
                    pre_cache,
                    self.owners.vals_spec(),
                    self.groups.vals_spec(),
                    self.holds.vals_spec(),
                    self.borrows.vals_spec(),
                    self.placing.vals_spec(),
                    self.copies.vals_spec(),
                    self.imported_sources.vals_spec(),
                    b,
                ));
                assert(entry_refs(new_e, b) == entry_refs(pre_e, b));
                assert(self.cache.vals_spec() =~= pre_cache.update(eidx as int, new_e));
                lemma_seq_sum_update(pre_cache, eidx as int, new_e, f_entry_refs(b));
            };
            assert forall|b: BlockId|
                seq_sum(self.cache.vals_spec(), f_entry_device_refs(b))
                    == seq_sum(pre_cache, f_entry_device_refs(b))
                && seq_sum(self.cache.vals_spec(), f_entry_host_refs(b))
                    == seq_sum(pre_cache, f_entry_host_refs(b))
            by {
                assert(self.cache.vals_spec() =~= pre_cache.update(eidx as int, new_e));
                lemma_seq_sum_update(pre_cache, eidx as int, new_e, f_entry_device_refs(b));
                lemma_seq_sum_update(pre_cache, eidx as int, new_e, f_entry_host_refs(b));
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
                        pre_cache,
                        self.owners.vals_spec(),
                        self.groups.vals_spec(),
                        self.holds.vals_spec(),
                        self.copies.vals_spec(),
                        self.imported_sources.vals_spec(),
                        self.ghost_held@,
                        self.ghost_priv@,
                        self.ghost_commit@,
                        b,
                    ));
                };
            };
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
                    assert(self.cache.vals_spec()[ci].device@ == pre_cache[ci].device@);
                };
            };
        }
    }

    /// Appends a device copy `(bid, maker)` to `self.cache` at `cidx`, transferring 1 reference
    /// from `ghost_held` and 1 private token from `ghost_priv` into `self.cache`.
    #[verifier::spinoff_prover]
    pub(crate) fn cache_push_device(&mut self, cidx: usize, bid: BlockId, maker: Option<u64>)
        requires
            old(self).inv(),
            cidx < old(self).cache.keys_spec().len(),
            held_at(old(self).ghost_held@, bid) >= 1,
            held_at(old(self).ghost_priv@, bid) >= 1,
            (bid as int) < old(self).blocks@.len(),
            old(self).blocks@[bid as int].is_some(),
            old(self).blocks@[bid as int].unwrap().valid.nonempty_spec(),
            old(self).blocks@[bid as int].unwrap().has_storage_spec(),
            forall|d: int|
                0 <= d < old(self).cache.vals_spec()[cidx as int].device@.len() ==> {
                    let ob = (#[trigger] old(self).cache.vals_spec()[cidx as int].device@[d]).0;
                    old(self).blocks@[ob as int].unwrap().region_spec()
                        != old(self).blocks@[bid as int].unwrap().region_spec()
                },
        ensures
            forall|b: BlockId| b != bid ==> #[trigger] device_copies_kept(old(self).cache.map_view(), final(self).cache.map_view(), b),
            final(self).inv(),
            held_eq(final(self).ghost_held@, held_dec(old(self).ghost_held@, bid, 1)),
            held_eq(final(self).ghost_priv@, held_dec(old(self).ghost_priv@, bid, 1)),
            final(self).ghost_commit@ == old(self).ghost_commit@,
            seq_sum(final(self).cache.vals_spec(), f_entry_device_refs(bid)) == 1,
            forall|b: BlockId|
                seq_sum(final(self).cache.vals_spec(), f_entry_device_refs(b))
                    == seq_sum(old(self).cache.vals_spec(), f_entry_device_refs(b)) + (if b == bid { 1nat } else { 0nat })
                && seq_sum(final(self).cache.vals_spec(), f_entry_host_refs(b))
                    == seq_sum(old(self).cache.vals_spec(), f_entry_host_refs(b)),
            keeps_outputs(*old(self), *final(self)),
            final(self).now == old(self).now,
            final(self).regions@ == old(self).regions@,
            final(self).groups == old(self).groups,
            final(self).owners == old(self).owners,
            final(self).copies == old(self).copies,
            final(self).blocks@ == old(self).blocks@,
            final(self).sessions == old(self).sessions,
            // The pushed copy is the block's one device copy.
            forall|k: Key, d: int|
                final(self).cache.dom_spec().contains(k) && 0 <= d < final(self).cache.map_view()[k].device@.len()
                    && (#[trigger] final(self).cache.map_view()[k].device@[d]).0 == bid
                    ==> final(self).cache.map_view()[k].device@[d].1 == maker,
    {
        let ghost pre_map = self.cache.map_view();
        let ghost pre_cache = self.cache.vals_spec();
        let ghost pre_entry = pre_cache[cidx as int];
        let ghost pre_gh = self.ghost_held@;
        let ghost pre_gp = self.ghost_priv@;
        let mut entry = Entry {
            class: 0,
            device: Vec::new(),
            host: None,
            tokens: 0,
            remote: false,
        };
        self.cache.swap_val(cidx, &mut entry);
        entry.device.push((bid, maker));
        let ghost new_entry = entry;
        self.cache.swap_val(cidx, &mut entry);
        proof {
            self.ghost_held = Ghost(held_dec(pre_gh, bid, 1));
            self.ghost_priv = Ghost(held_dec(pre_gp, bid, 1));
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
                    pre_cache,
                    self.owners.vals_spec(),
                    self.groups.vals_spec(),
                    self.holds.vals_spec(),
                    self.borrows.vals_spec(),
                    self.placing.vals_spec(),
                    self.copies.vals_spec(),
                    self.imported_sources.vals_spec(),
                    b,
                ));
                lemma_seq_sum_push(pre_entry.device@, (bid, maker), f_device_refs(b));
                assert(self.cache.vals_spec() =~= pre_cache.update(cidx as int, new_entry));
                lemma_seq_sum_update(pre_cache, cidx as int, new_entry, f_entry_refs(b));
            };
            assert forall|b: BlockId|
                seq_sum(self.cache.vals_spec(), f_entry_device_refs(b))
                    == seq_sum(pre_cache, f_entry_device_refs(b)) + (if b == bid { 1nat } else { 0nat })
                && seq_sum(self.cache.vals_spec(), f_entry_host_refs(b))
                    == seq_sum(pre_cache, f_entry_host_refs(b))
            by {
                lemma_seq_sum_push(pre_entry.device@, (bid, maker), f_device_refs(b));
                assert(self.cache.vals_spec() =~= pre_cache.update(cidx as int, new_entry));
                lemma_seq_sum_update(pre_cache, cidx as int, new_entry, f_entry_device_refs(b));
                lemma_seq_sum_update(pre_cache, cidx as int, new_entry, f_entry_host_refs(b));
            };
            assert(block_roles_ok_fields(
                pre_cache,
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
                        pre_cache,
                        self.owners.vals_spec(),
                        self.groups.vals_spec(),
                        self.holds.vals_spec(),
                        self.copies.vals_spec(),
                        self.imported_sources.vals_spec(),
                        pre_gh,
                        pre_gp,
                        self.ghost_commit@,
                        b,
                    ));
                };
            };
            assert(cache_entries_wf(self.cache.vals_spec(), self.blocks@)) by {
                assert forall|ci: int| 0 <= ci < self.cache.vals_spec().len() implies {
                    let dev = (#[trigger] self.cache.vals_spec()[ci]).device@;
                    &&& forall|d: int| 0 <= d < dev.len() ==> {
                        let b2 = (#[trigger] dev[d]).0;
                        (b2 as int) < self.blocks@.len()
                            && self.blocks@[b2 as int].is_some()
                            && self.blocks@[b2 as int].unwrap().valid.nonempty_spec()
                            && self.blocks@[b2 as int].unwrap().has_storage_spec()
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
                    if ci == cidx as int {
                        let dev = self.cache.vals_spec()[ci].device@;
                        assert(dev =~= pre_entry.device@.push((bid, maker)));
                        assert forall|d: int| 0 <= d < dev.len() implies {
                            let b2 = (#[trigger] dev[d]).0;
                            (b2 as int) < self.blocks@.len()
                                && self.blocks@[b2 as int].is_some()
                                && self.blocks@[b2 as int].unwrap().valid.nonempty_spec()
                                && self.blocks@[b2 as int].unwrap().has_storage_spec()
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
                                self.blocks@[b1 as int].unwrap().region_spec()
                                    != self.blocks@[b2 as int].unwrap().region_spec()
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
                        assert(self.cache.vals_spec()[ci] == pre_cache[ci]);
                    }
                };
            };
            assert(fill_copies_cache_wf(self.copies.vals_spec(), self.cache.vals_spec())) by {
                assert forall|ti: int, ci: int|
                    0 <= ti < self.copies.vals_spec().len()
                        && 0 <= ci < (#[trigger] self.copies.vals_spec()[ti])@.len()
                implies {
                    let cp = (#[trigger] self.copies.vals_spec()[ti]@[ci]);
                    cp.fill ==> match cp.to {
                        Target::Owner { key: Some(_), .. } =>
                            seq_sum(self.cache.vals_spec(), f_entry_device_refs(cp.write)) == 1,
                        Target::Entry { remote: false, .. } =>
                            seq_sum(self.cache.vals_spec(), f_entry_host_refs(cp.write)) == 1
                                && forall|k: int| 0 <= k < self.copies.vals_spec()[ti]@.len()
                                    ==> (#[trigger] self.copies.vals_spec()[ti]@[k]).deadline.is_none(),
                        Target::Memory { .. } => true,
                        _ => false,
                    }
                } by {
                    let cp = self.copies.vals_spec()[ti]@[ci];
                    if cp.fill {
                        match cp.to {
                            Target::Owner { key: Some(_), .. } => {
                                assert(seq_sum(pre_cache, f_entry_device_refs(cp.write)) == 1);
                                assert(block_roles_ok_fields(
                                    pre_cache,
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
            let key = old(self).cache.keys_spec()[cidx as int];
            old(self).cache.lemma_map_view_at(cidx as int);
            self.cache.lemma_map_view_at(cidx as int);
            assert(self.cache.map_view() =~= pre_map.insert(key, new_entry));
            assert(new_entry.device@ == pre_map[key].device@.push((bid, maker)));
            assert(block_roles_ok_fields(
                pre_cache,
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
            assert forall|o: (ClientId, OwnerId)| !#[trigger] owner_pins(self.owners.map_view(), o, bid) by {
                lemma_no_owner_pins(&self.owners, o, bid);
            };
            assert(device_pins_visible(self.owners.map_view(), self.sessions.map_view(), (bid, maker)));
            lemma_pins_visible_push(
                self.owners.map_view(),
                pre_map,
                self.sessions.map_view(),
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
                self.copies.map_view().dom().contains(t) && 0 <= j < self.copies.map_view()[t]@.len()
                    && is_load_fill(#[trigger] self.copies.map_view()[t]@[j])
            implies Some(self.copies.map_view()[t]@[j].write) != Some(bid)
            by {
                lemma_load_fill_refs(self.copies, pre_cache, t, j);
            };
            lemma_fills_visible_cache(
                self.copies.map_view(),
                pre_map,
                self.cache.map_view(),
                self.sessions.map_view(),
                Some(bid),
            );
            self.cache.lemma_wf_lens();
            assert(seq_sum(self.cache.vals_spec(), f_entry_device_refs(bid)) == 1);
            let last = pre_map[key].device@.len() as int;
            assert(self.cache.vals_spec()[cidx as int].device@[last] == (bid, maker));
            assert forall|k: Key, d: int|
                self.cache.dom_spec().contains(k) && 0 <= d < self.cache.map_view()[k].device@.len()
                    && (#[trigger] self.cache.map_view()[k].device@[d]).0 == bid
            implies self.cache.map_view()[k].device@[d].1 == maker
            by {
                let c2 = choose|c: int| 0 <= c < self.cache.keys_spec().len() && self.cache.keys_spec()[c] == k;
                self.cache.lemma_map_view_at(c2);
                lemma_device_copy_unique(self.cache.vals_spec(), bid, cidx as int, last, c2, d);
            };
        }
    }

    /// Sets the host copy of `self.cache` at `cidx` (previously `None`), transferring 1 reference
    /// from `ghost_held` and 1 private token from `ghost_priv` into `self.cache` when `host` is `Some((hid, _, _))`.
    pub(crate) fn cache_set_host(
        &mut self,
        cidx: usize,
        host: Option<(BlockId, Option<u64>, Encoding)>,
    )
        requires
            old(self).inv(),
            cidx < old(self).cache.keys_spec().len(),
            old(self).cache.vals_spec()[cidx as int].host.is_none(),
            match host {
                Some((hid, _, _)) => held_at(old(self).ghost_held@, hid) >= 1
                    && held_at(old(self).ghost_priv@, hid) >= 1,
                None => true,
            },
        ensures
            final(self).sessions == old(self).sessions,
            forall|b: BlockId| #[trigger] device_copies_kept(old(self).cache.map_view(), final(self).cache.map_view(), b),
            final(self).inv(),
            match host {
                Some((hid, _, _)) => held_eq(final(self).ghost_held@, held_dec(old(self).ghost_held@, hid, 1))
                    && held_eq(final(self).ghost_priv@, held_dec(old(self).ghost_priv@, hid, 1))
                    && seq_sum(final(self).cache.vals_spec(), f_entry_host_refs(hid)) == 1,
                None => final(self).ghost_held@ == old(self).ghost_held@
                    && final(self).ghost_priv@ == old(self).ghost_priv@,
            },
            forall|b: BlockId|
                seq_sum(final(self).cache.vals_spec(), f_entry_device_refs(b))
                    == seq_sum(old(self).cache.vals_spec(), f_entry_device_refs(b))
                && seq_sum(final(self).cache.vals_spec(), f_entry_host_refs(b))
                    == seq_sum(old(self).cache.vals_spec(), f_entry_host_refs(b)) + match host {
                        Some((hid, _, _)) if hid == b => 1nat,
                        _ => 0nat,
                    },
            final(self).ghost_commit@ == old(self).ghost_commit@,
            keeps_outputs(*old(self), *final(self)),
            final(self).now == old(self).now,
            final(self).regions@ == old(self).regions@,
            final(self).groups == old(self).groups,
            final(self).owners == old(self).owners,
            final(self).copies == old(self).copies,
            final(self).blocks@ == old(self).blocks@,
    {
        let ghost pre_cache = self.cache.vals_spec();
        let ghost pre_map = self.cache.map_view();
        let ghost pre_entry = pre_cache[cidx as int];
        let ghost pre_gh = self.ghost_held@;
        let ghost pre_gp = self.ghost_priv@;
        let mut entry = Entry {
            class: 0,
            device: Vec::new(),
            host: None,
            tokens: 0,
            remote: false,
        };
        let ghost blank = entry;
        self.cache.swap_val(cidx, &mut entry);
        entry.host = host;
        let ghost new_entry = entry;
        self.cache.swap_val(cidx, &mut entry);
        proof {
            // The device copies are unchanged: every pin stays visible (P5).
            let key = old(self).cache.keys_spec()[cidx as int];
            old(self).cache.lemma_map_view_at(cidx as int);
            lemma_cache_drop_visible(
                self.owners.map_view(),
                self.copies.map_view(),
                pre_map,
                self.sessions.map_view(),
                key,
                blank,
                new_entry,
                None,
                false,
                self.cache.map_view(),
            );
            match host {
                Some((hid, _, _)) => {
                    self.ghost_held = Ghost(held_dec(pre_gh, hid, 1));
                    self.ghost_priv = Ghost(held_dec(pre_gp, hid, 1));
                }
                None => {}
            }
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
                    pre_cache,
                    self.owners.vals_spec(),
                    self.groups.vals_spec(),
                    self.holds.vals_spec(),
                    self.borrows.vals_spec(),
                    self.placing.vals_spec(),
                    self.copies.vals_spec(),
                    self.imported_sources.vals_spec(),
                    b,
                ));
                assert(self.cache.vals_spec() =~= pre_cache.update(cidx as int, new_entry));
                lemma_seq_sum_update(pre_cache, cidx as int, new_entry, f_entry_refs(b));
            };
            assert forall|b: BlockId|
                seq_sum(self.cache.vals_spec(), f_entry_device_refs(b))
                    == seq_sum(pre_cache, f_entry_device_refs(b))
                && seq_sum(self.cache.vals_spec(), f_entry_host_refs(b))
                    == seq_sum(pre_cache, f_entry_host_refs(b)) + match host {
                        Some((hid, _, _)) if hid == b => 1nat,
                        _ => 0nat,
                    }
            by {
                assert(self.cache.vals_spec() =~= pre_cache.update(cidx as int, new_entry));
                lemma_seq_sum_update(pre_cache, cidx as int, new_entry, f_entry_device_refs(b));
                lemma_seq_sum_update(pre_cache, cidx as int, new_entry, f_entry_host_refs(b));
            };
            if let Some((hid, _, _)) = host {
                assert(block_roles_ok_fields(
                    pre_cache,
                    self.owners.vals_spec(),
                    self.groups.vals_spec(),
                    self.holds.vals_spec(),
                    self.copies.vals_spec(),
                    self.imported_sources.vals_spec(),
                    pre_gh,
                    pre_gp,
                    self.ghost_commit@,
                    hid,
                ));
            }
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
                        pre_cache,
                        self.owners.vals_spec(),
                        self.groups.vals_spec(),
                        self.holds.vals_spec(),
                        self.copies.vals_spec(),
                        self.imported_sources.vals_spec(),
                        pre_gh,
                        pre_gp,
                        self.ghost_commit@,
                        b,
                    ));
                };
            };
            assert(cache_entries_wf(self.cache.vals_spec(), self.blocks@)) by {
                assert forall|ci: int| 0 <= ci < self.cache.vals_spec().len() implies {
                    let dev = (#[trigger] self.cache.vals_spec()[ci]).device@;
                    &&& forall|d: int| 0 <= d < dev.len() ==> {
                        let b2 = (#[trigger] dev[d]).0;
                        (b2 as int) < self.blocks@.len()
                            && self.blocks@[b2 as int].is_some()
                            && self.blocks@[b2 as int].unwrap().valid.nonempty_spec()
                            && self.blocks@[b2 as int].unwrap().has_storage_spec()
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
                    assert(self.cache.vals_spec()[ci].device@ == pre_cache[ci].device@);
                };
            };
            assert(fill_copies_cache_wf(self.copies.vals_spec(), self.cache.vals_spec())) by {
                assert forall|ti: int, ci: int|
                    0 <= ti < self.copies.vals_spec().len()
                        && 0 <= ci < (#[trigger] self.copies.vals_spec()[ti])@.len()
                implies {
                    let cp = (#[trigger] self.copies.vals_spec()[ti]@[ci]);
                    cp.fill ==> match cp.to {
                        Target::Owner { key: Some(_), .. } =>
                            seq_sum(self.cache.vals_spec(), f_entry_device_refs(cp.write)) == 1,
                        Target::Entry { remote: false, .. } =>
                            seq_sum(self.cache.vals_spec(), f_entry_host_refs(cp.write)) == 1
                                && forall|k: int| 0 <= k < self.copies.vals_spec()[ti]@.len()
                                    ==> (#[trigger] self.copies.vals_spec()[ti]@[k]).deadline.is_none(),
                        Target::Memory { .. } => true,
                        _ => false,
                    }
                } by {
                    let cp = self.copies.vals_spec()[ti]@[ci];
                    if cp.fill {
                        match cp.to {
                            Target::Entry { remote: false, .. } => {
                                assert(seq_sum(pre_cache, f_entry_host_refs(cp.write)) == 1);
                                match host {
                                    Some((hid, _, _)) => {
                                        assert(block_roles_ok_fields(
                                            pre_cache,
                                            self.owners.vals_spec(),
                                            self.groups.vals_spec(),
                                            self.holds.vals_spec(),
                                            self.copies.vals_spec(),
                                            self.imported_sources.vals_spec(),
                                            pre_gh,
                                            pre_gp,
                                            self.ghost_commit@,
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

    /// Returns the copy of `self.cache` at `cidx` lying in `region` (device or host), if any.
    pub(crate) fn entry_copy_in_at(&self, cidx: usize, region: u8) -> (res: Option<BlockId>)
        requires
            self.inv(),
            cidx < self.cache.keys_spec().len(),
        ensures
            res.is_none() ==> forall|d: int|
                0 <= d < self.cache.vals_spec()[cidx as int].device@.len()
                    ==> self.block_region_spec((#[trigger] self.cache.vals_spec()[cidx as int].device@[d]).0) != region,
    {
        let entry = self.cache.val_at(cidx);
        let mut i: usize = 0;
        while i < entry.device.len()
            invariant
                self.inv(),
                cidx < self.cache.keys_spec().len(),
                *entry == self.cache.vals_spec()[cidx as int],
                0 <= i <= entry.device@.len(),
                forall|d: int| 0 <= d < i ==>
                    self.block_region_spec((#[trigger] entry.device@[d]).0) != region,
            decreases entry.device@.len() - i,
        {
            let bid = entry.device[i].0;
            if self.block_region(bid) == region {
                return Some(bid);
            }
            i = i + 1;
        }
        if let Some((hid, _, _)) = entry.host {
            if self.block_region(hid) == region {
                return Some(hid);
            }
        }
        None
    }

    /// Removes one device or host block (whose `refs == 1`) from `self.cache` at `cidx`, removing
    /// the cache entry if empty, and transfers its 1 reference into `self.ghost_held`.
    #[verifier::spinoff_prover]
    pub(crate) fn cache_evict_at(&mut self, cidx: usize, dev_at: Option<usize>) -> (res: Option<BlockId>)
        requires
            old(self).inv(),
            cidx < old(self).cache.keys_spec().len(),
            match dev_at {
                Some(at) => {
                    &&& at < old(self).cache.vals_spec()[cidx as int].device@.len()
                    &&& {
                        let bid = old(self).cache.vals_spec()[cidx as int].device@[at as int].0;
                        (bid as int) < old(self).blocks@.len()
                            && old(self).blocks@[bid as int].is_some()
                            && old(self).blocks@[bid as int].unwrap().refs == 1
                    }
                }
                None => match old(self).cache.vals_spec()[cidx as int].host {
                    Some((hid, _, _)) => (hid as int) < old(self).blocks@.len()
                        && old(self).blocks@[hid as int].is_some()
                        && old(self).blocks@[hid as int].unwrap().refs == 1,
                    None => true,
                },
            },
        ensures
            final(self).inv(),
            match res {
                Some(left) => held_eq(final(self).ghost_held@, held_inc(old(self).ghost_held@, left, 1))
                    && held_at(final(self).ghost_priv@, left) < held_at(final(self).ghost_held@, left)
                    && held_at(final(self).ghost_commit@, left) < held_at(final(self).ghost_held@, left),
                None => final(self).ghost_held@ == old(self).ghost_held@,
            },
            final(self).ghost_priv@ == old(self).ghost_priv@,
            final(self).ghost_commit@ == old(self).ghost_commit@,
            keeps_outputs(*old(self), *final(self)),
            final(self).now == old(self).now,
            final(self).regions@.len() == old(self).regions@.len(),
            final(self).groups == old(self).groups,
            // The copy that leaves is the one at `dev_at` (the host copy when `None`); only the
            // cache changes.
            dev_at.is_some() || old(self).cache.vals_spec()[cidx as int].host.is_some() ==> res.is_some(),
            match res {
                Some(left) => {
                    &&& left == match dev_at {
                        Some(at) => old(self).cache.vals_spec()[cidx as int].device@[at as int].0,
                        None => old(self).cache.vals_spec()[cidx as int].host.unwrap().0,
                    }
                    &&& held_at(old(self).ghost_held@, left) == 0
                }
                None => true,
            },
            forall|b: BlockId| res != Some(b) ==>
                seq_sum(final(self).cache.vals_spec(), f_entry_device_refs(b))
                    == seq_sum(old(self).cache.vals_spec(), f_entry_device_refs(b))
                && seq_sum(final(self).cache.vals_spec(), f_entry_host_refs(b))
                    == seq_sum(old(self).cache.vals_spec(), f_entry_host_refs(b)),
            forall|b: BlockId| #[trigger] device_copies_kept(old(self).cache.map_view(), final(self).cache.map_view(), b),
            final(self).blocks@ == old(self).blocks@,
            final(self).regions@ == old(self).regions@,
            final(self).owners == old(self).owners,
            final(self).copies == old(self).copies,
            final(self).sessions == old(self).sessions,
            final(self).imported_sources == old(self).imported_sources,
            final(self).imports == old(self).imports,
    {
        proof {
            // The cache so far keeps every copy it had.
            lemma_kept_refl(self.cache.map_view());
        }
        let ghost pre_cache = self.cache.vals_spec();
        let ghost pre_map = self.cache.map_view();
        let ghost pre_entry = pre_cache[cidx as int];
        let ghost pre_gh = self.ghost_held@;
        let mut entry = Entry {
            class: 0,
            device: Vec::new(),
            host: None,
            tokens: 0,
            remote: false,
        };
        let ghost blank = entry;
        self.cache.swap_val(cidx, &mut entry);
        let left: BlockId = match dev_at {
            Some(at) => entry.device.remove(at).0,
            None => match entry.host.take() {
                Some((hid, _, _)) => hid,
                None => {
                    self.cache.swap_val(cidx, &mut entry);
                    proof {
                        assert(self.cache.vals_spec() =~= pre_cache);
                        assert(self.cache.map_view() == old(self).cache.map_view());
                    }
                    return None;
                }
            },
        };
        let empty = entry.device.len() == 0 && entry.host.is_none() && !entry.remote;
        let ghost new_entry = entry;
        self.cache.swap_val(cidx, &mut entry);
        let ghost mid_cache = self.cache.vals_spec();
        if empty {
            let _ = self.cache.remove_at(cidx);
        }
        proof {
            // Every device copy the entry keeps is one it had: every pin and every load fill
            // stays visible (P5).
            let key = old(self).cache.keys_spec()[cidx as int];
            old(self).cache.lemma_map_view_at(cidx as int);
            lemma_cache_drop_visible(
                self.owners.map_view(),
                self.copies.map_view(),
                pre_map,
                self.sessions.map_view(),
                key,
                blank,
                new_entry,
                match dev_at {
                    Some(at) => Some(at as int),
                    None => None,
                },
                empty,
                self.cache.map_view(),
            );
        }
        proof {
            self.ghost_held = Ghost(held_inc(pre_gh, left, 1));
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
                self.blocks@,
                pre_cache,
                mid_cache,
                self.cache.vals_spec(),
                cidx as int,
                pre_entry,
                new_entry,
                dev_at_int,
                empty,
                self.owners.vals_spec(),
                self.groups.vals_spec(),
                self.holds.vals_spec(),
                self.borrows.vals_spec(),
                self.placing.vals_spec(),
                self.copies.vals_spec(),
                self.imported_sources.vals_spec(),
                pre_gh,
                self.ghost_held@,
                left,
            );
            assert(block_roles_ok_fields(
                pre_cache,
                self.owners.vals_spec(),
                self.groups.vals_spec(),
                self.holds.vals_spec(),
                self.copies.vals_spec(),
                self.imported_sources.vals_spec(),
                pre_gh,
                self.ghost_priv@,
                self.ghost_commit@,
                left,
            ));
            lemma_cache_remove_single_ref_preserves_roles_inv(
                self.blocks@,
                pre_cache,
                mid_cache,
                self.cache.vals_spec(),
                cidx as int,
                pre_entry,
                new_entry,
                dev_at_int,
                empty,
                self.owners.vals_spec(),
                self.groups.vals_spec(),
                self.holds.vals_spec(),
                self.borrows.vals_spec(),
                self.placing.vals_spec(),
                self.copies.vals_spec(),
                self.imported_sources.vals_spec(),
                pre_gh,
                self.ghost_held@,
                self.ghost_priv@,
                self.ghost_commit@,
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
            held_eq(final(self).ghost_held@, old(self).ghost_held@),
            final(self).ghost_priv@ == old(self).ghost_priv@,
            final(self).ghost_commit@ == old(self).ghost_commit@,
            keeps_outputs(*old(self), *final(self)),
            final(self).now == old(self).now,
            final(self).regions@.len() == old(self).regions@.len(),
            regions_units_le(old(self).regions@, final(self).regions@),
            final(self).groups == old(self).groups,
    {
        let cidx = match self.cache_find(key) {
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
                self.ghost_priv@ == old(self).ghost_priv@,
                self.ghost_commit@ == old(self).ghost_commit@,
                self.cache == old(self).cache,
                self.blocks@ == old(self).blocks@,
                keeps_outputs(*old(self), *self),
                cidx < self.cache.keys_spec().len(),
                dev_len == self.cache.vals_spec()[cidx as int].device@.len(),
                0 <= i <= dev_len,
            ensures
                match dev_at {
                    Some(at) => at < self.cache.vals_spec()[cidx as int].device@.len()
                        && {
                            let bid = self.cache.vals_spec()[cidx as int].device@[at as int].0;
                            (bid as int) < self.blocks@.len()
                                && self.blocks@[bid as int].is_some()
                                && self.blocks@[bid as int].unwrap().refs == 1
                        },
                    None => true,
                },
            decreases dev_len - i,
        {
            let bid = self.cache.val_at(cidx).device[i].0;
            if self.block_region(bid) == region && self.block_refs(bid) == 1 {
                dev_at = Some(i);
                break;
            }
            i = i + 1;
        }
        let host_evict = if dev_at.is_none() {
            match self.cache.val_at(cidx).host {
                Some((hid, _, _)) => self.block_region(hid) == region && self.block_refs(hid) == 1,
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
    /// runs hold them: a region's blocks take its free units and evict nothing.
    pub(crate) fn obtain(
        &mut self,
        region: u8,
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
            forall|b: BlockId| #[trigger] held_at(final(self).ghost_held@, b)
                == held_at(old(self).ghost_held@, b) + bid_seq_count(blocks@, b),
            forall|b: BlockId| #[trigger] held_at(final(self).ghost_priv@, b)
                == held_at(old(self).ghost_priv@, b) + bid_seq_count(blocks@, b),
            final(self).ghost_commit@ == old(self).ghost_commit@,
            blocks@.len() <= count as nat,
            forall|j: int| 0 <= j < blocks@.len() ==> {
                let bid = #[trigger] blocks@[j];
                &&& (bid as int) < final(self).blocks@.len()
                &&& final(self).blocks@[bid as int].is_some()
                &&& final(self).blocks@[bid as int].unwrap().valid == valid
                &&& final(self).blocks@[bid as int].unwrap().has_storage_spec()
            },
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
        let mut blocks: Vec<BlockId> = Vec::new();
        let mut n: u32 = 0;
        while n < count
            invariant
                self.inv(),
                forall|b: BlockId| #[trigger] held_at(self.ghost_held@, b)
                    == held_at(old(self).ghost_held@, b) + bid_seq_count(blocks@, b),
                forall|b: BlockId| #[trigger] held_at(self.ghost_priv@, b)
                    == held_at(old(self).ghost_priv@, b) + bid_seq_count(blocks@, b),
                self.ghost_commit@ == old(self).ghost_commit@,
                blocks@.len() == n as nat,
                forall|j: int| 0 <= j < blocks@.len() ==> {
                    let bid = #[trigger] blocks@[j];
                    &&& (bid as int) < self.blocks@.len()
                    &&& self.blocks@[bid as int].is_some()
                    &&& self.blocks@[bid as int].unwrap().valid == valid
                    &&& self.blocks@[bid as int].unwrap().has_storage_spec()
                },
                keeps_outputs(*old(self), *self),
                self.now == old(self).now,
                self.regions@.len() == old(self).regions@.len(),
                self.groups == old(self).groups,
                self.owners == old(self).owners,
                self.cache == old(self).cache,
                self.holds == old(self).holds,
                self.borrows == old(self).borrows,
                self.placing == old(self).placing,
                self.copies == old(self).copies,
                self.classes == old(self).classes,
                self.sessions == old(self).sessions,
                self.imports == old(self).imports,
                self.blocks@.len() >= old(self).blocks@.len(),
                forall|b: int| 0 <= b < old(self).blocks@.len() && old(self).blocks@[b].is_some()
                    ==> self.blocks@[b] == old(self).blocks@[b],
                0 <= n <= count,
            decreases count - n,
        {
            match self.take_and_alloc_block(region, class, encoding, size, valid, 0) {
                Some(bid) => {
                    let ghost pre_b = blocks@;
                    blocks.push(bid);
                    proof {
                        assert forall|b: BlockId| #[trigger] held_at(self.ghost_held@, b)
                            == held_at(old(self).ghost_held@, b) + bid_seq_count(blocks@, b)
                        by {
                            lemma_seq_sum_push(pre_b, bid, f_bid_count(b));
                        };
                        assert forall|b: BlockId| #[trigger] held_at(self.ghost_priv@, b)
                            == held_at(old(self).ghost_priv@, b) + bid_seq_count(blocks@, b)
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
        if bid >= self.blocks.len() {
            return false;
        }
        let paged = match &self.blocks[bid] {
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
                Some(bid) => (bid as int) < self.blocks@.len()
                    && self.blocks@[bid as int].is_some()
                    && seq_sum(self.cache.vals_spec(), f_entry_device_refs(bid)) == 1
                    // The block's one device copy is one `client`'s session sees (P5).
                    && block_seen_map(self.cache.map_view(), self.sessions.map_view(), bid, client),
                None => true,
            },
    {
        let region = match self.region(client, group, class) {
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
        let wanted = self.representation(client, class);
        let cidx = match self.cache_find(key) {
            Some(i) => i,
            None => return None,
        };
        let entry = self.cache.val_at(cidx);
        if entry.class != class {
            return None;
        }
        let mut i: usize = 0;
        while i < entry.device.len()
            invariant
                self.inv(),
                cidx < self.cache.keys_spec().len(),
                *entry == self.cache.vals_spec()[cidx as int],
                0 <= i <= entry.device@.len(),
            decreases entry.device@.len() - i,
        {
            let (bid, maker) = entry.device[i];
            let placed = if paged {
                self.block_paged(bid)
            } else {
                self.block_region(bid) == region
            };
            let held = self.block_encoding(bid);
            if placed
                && bytes32_eq(&held.0, &wanted.0)
                && bytes32_eq(&held.1, &wanted.1)
                && self.block_valid(bid).meets(memory)
                && self.visible(maker, client)
                && !self.block_in_foreign_dual_mutable(client, bid)
            {
                proof {
                    self.cache.lemma_wf_lens();
                    lemma_seq_sum_at(entry.device@, i as int, f_device_refs(bid));
                    lemma_seq_sum_at(self.cache.vals_spec(), cidx as int, f_entry_refs(bid));
                    lemma_seq_sum_at(self.cache.vals_spec(), cidx as int, f_entry_device_refs(bid));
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
                        bid,
                    ));
                    self.lemma_held_is_live(bid);
                    assert forall|k: Key, d: int|
                        self.cache.map_view().dom().contains(k) && 0 <= d < self.cache.map_view()[k].device@.len()
                            && (#[trigger] self.cache.map_view()[k].device@[d]).0 == bid
                        implies spec_visible_client(self.sessions.map_view(), self.cache.map_view()[k].device@[d].1, client)
                    by {
                        let c2 = choose|c: int| 0 <= c < self.cache.keys_spec().len() && self.cache.keys_spec()[c] == k;
                        self.cache.lemma_map_view_at(c2);
                        lemma_device_copy_unique(self.cache.vals_spec(), bid, cidx as int, i as int, c2, d);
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

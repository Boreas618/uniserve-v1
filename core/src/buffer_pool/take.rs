//! Direct positional handover of a lent owner's committed blocks (`Request::Take`).
//!
//! Moves each committed block (shared, or a private duplicate a commit left with the lent owner)
//! directly from the lent owner's table into the continuation owner's table at the same position,
//! with zero bytes copied and no window where neither owner holds the block.

use vstd::prelude::*;

use crate::collections::DenseMap;
#[cfg(verus_keep_ghost)]
use crate::collections::{lemma_seq_sum_at, lemma_seq_sum_update, seq_sum};
#[cfg(verus_keep_ghost)]
use crate::key::Key;
use crate::storage::{Cause, Completion, GroupId, OwnerId, Page};

use super::util::bytes32_eq;
use super::{
    BlockId, BufferPool, ClientId, Deferred, Held, Owner, QueueId, Taken, table_get, table_insert,
    table_remove,
};
#[cfg(verus_keep_ghost)]
use super::{
    block_refs_ok_fields, block_roles_ok_fields, block_seen_map, deferred_commits_wf,
    deferred_item_wf, f_device_refs, f_entry_device_refs, f_entry_refs, f_owner_priv_refs,
    f_owner_refs, f_owner_shared_refs, f_owner_slot_refs, f_owner_table_priv_refs,
    f_owner_table_refs, f_owner_table_shared_refs, held_eq, keeps_outputs,
    lemma_device_copy_unique, lemma_host_blocks_lent, lemma_imported_sources_owner_same,
    lemma_imported_sources_owners, lemma_owners_priv_valid_wf_remove,
    lemma_owners_priv_valid_wf_table, lemma_pins_visible_owner_same, lemma_pins_visible_owners,
    lemma_slot_copies_wf_same_slot, owner_names_host, owner_pins, owner_shared_refs,
    owner_table_priv_refs, owner_table_refs, owner_table_shared_refs, owner_tables_wf,
    roles_ok_fields, spec_visible_client, table_has_pos, table_lookup_spec, table_sorted,
};

verus! {

/// Per-block owner sums after `owner_table_transfer` moves `held` at `class` from owner `lidx` to
/// distinct owner `oidx` (where `pos` was vacant): every block's total, slot, private, and shared
/// owner reference sums are unchanged.
proof fn lemma_owner_table_transfer_sums(
    pre: Seq<Owner>,
    mid: Seq<Owner>,
    post: Seq<Owner>,
    lidx: int,
    oidx: int,
    class: int,
    held: Held,
)
    requires
        0 <= lidx < pre.len(),
        0 <= oidx < pre.len(),
        lidx != oidx,
        0 <= class < pre[lidx].tables@.len(),
        0 <= class < pre[oidx].tables@.len(),
        mid =~= pre.update(lidx, mid[lidx]),
        post =~= mid.update(oidx, post[oidx]),
        mid[lidx].tables@ =~= pre[lidx].tables@.update(class, mid[lidx].tables@[class]),
        mid[lidx].slot == pre[lidx].slot,
        post[oidx].tables@ =~= pre[oidx].tables@.update(class, post[oidx].tables@[class]),
        post[oidx].slot == pre[oidx].slot,
        forall|bid: BlockId|
            owner_table_refs(pre[lidx].tables@[class]@, bid)
                == owner_table_refs(mid[lidx].tables@[class]@, bid)
                    + (if held.block_id_spec() == bid { 1nat } else { 0nat }),
        forall|bid: BlockId|
            owner_table_priv_refs(pre[lidx].tables@[class]@, bid)
                == owner_table_priv_refs(mid[lidx].tables@[class]@, bid)
                    + match held { Held::Private(b) if b == bid => 1nat, _ => 0nat },
        forall|bid: BlockId|
            owner_table_shared_refs(pre[lidx].tables@[class]@, bid)
                == owner_table_shared_refs(mid[lidx].tables@[class]@, bid)
                    + match held { Held::Shared(b) if b == bid => 1nat, _ => 0nat },
        forall|bid: BlockId|
            owner_table_refs(post[oidx].tables@[class]@, bid)
                == owner_table_refs(pre[oidx].tables@[class]@, bid)
                    + (if held.block_id_spec() == bid { 1nat } else { 0nat }),
        forall|bid: BlockId|
            owner_table_priv_refs(post[oidx].tables@[class]@, bid)
                == owner_table_priv_refs(pre[oidx].tables@[class]@, bid)
                    + match held { Held::Private(b) if b == bid => 1nat, _ => 0nat },
        forall|bid: BlockId|
            owner_table_shared_refs(post[oidx].tables@[class]@, bid)
                == owner_table_shared_refs(pre[oidx].tables@[class]@, bid)
                    + match held { Held::Shared(b) if b == bid => 1nat, _ => 0nat },
    ensures
        forall|b: BlockId| #[trigger] seq_sum(post, f_owner_refs(b)) == seq_sum(pre, f_owner_refs(b)),
        forall|b: BlockId| #[trigger] seq_sum(post, f_owner_slot_refs(b)) == seq_sum(pre, f_owner_slot_refs(b)),
        forall|b: BlockId| #[trigger] seq_sum(post, f_owner_priv_refs(b)) == seq_sum(pre, f_owner_priv_refs(b)),
        forall|b: BlockId| #[trigger] seq_sum(post, f_owner_shared_refs(b)) == seq_sum(pre, f_owner_shared_refs(b)),
{
    let pre_l = pre[lidx];
    let post_l = mid[lidx];
    let pre_t = pre[oidx];
    let post_t = post[oidx];
    assert(mid[oidx] == pre_t);
    assert forall|b: BlockId|
        #[trigger] seq_sum(post, f_owner_refs(b)) == seq_sum(pre, f_owner_refs(b))
    by {
        lemma_seq_sum_update(pre_l.tables@, class, post_l.tables@[class], f_owner_table_refs(b));
        lemma_seq_sum_update(pre, lidx, post_l, f_owner_refs(b));
        lemma_seq_sum_update(pre_t.tables@, class, post_t.tables@[class], f_owner_table_refs(b));
        lemma_seq_sum_update(mid, oidx, post_t, f_owner_refs(b));
    };
    assert forall|b: BlockId|
        #[trigger] seq_sum(post, f_owner_slot_refs(b)) == seq_sum(pre, f_owner_slot_refs(b))
    by {
        lemma_seq_sum_update(pre, lidx, post_l, f_owner_slot_refs(b));
        lemma_seq_sum_update(mid, oidx, post_t, f_owner_slot_refs(b));
    };
    assert forall|b: BlockId|
        #[trigger] seq_sum(post, f_owner_priv_refs(b)) == seq_sum(pre, f_owner_priv_refs(b))
    by {
        lemma_seq_sum_update(pre_l.tables@, class, post_l.tables@[class], f_owner_table_priv_refs(b));
        lemma_seq_sum_update(pre, lidx, post_l, f_owner_priv_refs(b));
        lemma_seq_sum_update(pre_t.tables@, class, post_t.tables@[class], f_owner_table_priv_refs(b));
        lemma_seq_sum_update(mid, oidx, post_t, f_owner_priv_refs(b));
    };
    assert forall|b: BlockId|
        #[trigger] seq_sum(post, f_owner_shared_refs(b)) == seq_sum(pre, f_owner_shared_refs(b))
    by {
        lemma_seq_sum_update(pre_l.tables@, class, post_l.tables@[class], f_owner_table_shared_refs(b));
        lemma_seq_sum_update(pre, lidx, post_l, f_owner_shared_refs(b));
        lemma_seq_sum_update(pre_t.tables@, class, post_t.tables@[class], f_owner_table_shared_refs(b));
        lemma_seq_sum_update(mid, oidx, post_t, f_owner_shared_refs(b));
    };
}

impl BufferPool {
    /// Collects every block ID currently referenced by any group's deferred `Commit` into a set
    /// once (zero heap allocation when empty), letting callers query `deferred_commits.find(&bid)`
    /// in O(1) per block instead of rescanning every group's deferred queue inside block loops.
    pub(super) fn collect_deferred_commit_blocks(&self) -> (res: DenseMap<BlockId, ()>)
        requires
            self.inv(),
        ensures
            res.wf(),
            forall|gi: int, di: int|
                0 <= gi < self.workload.groups.vals_spec().len()
                    && 0 <= di < (#[trigger] self.workload.groups.vals_spec()[gi]).deferred@.len()
                ==> match (#[trigger] self.workload.groups.vals_spec()[gi].deferred@[di]).1 {
                    Deferred::Commit { block, .. }
                    | Deferred::Seal { block, .. } => res.dom_spec().contains(block),
                    _ => true,
                },
    {
        proof {
            self.workload.groups.lemma_wf_lens();
        }
        let mut set: DenseMap<BlockId, ()> = DenseMap::new();
        let mut gi: usize = 0;
        while gi < self.workload.groups.len()
            invariant
                self.inv(),
                set.wf(),
                0 <= gi <= self.workload.groups.keys_spec().len(),
                forall|g2: int, d2: int|
                    0 <= g2 < gi
                        && 0 <= d2 < (#[trigger] self.workload.groups.vals_spec()[g2]).deferred@.len()
                    ==> match (#[trigger] self.workload.groups.vals_spec()[g2].deferred@[d2]).1 {
                        Deferred::Commit { block, .. }
                        | Deferred::Seal { block, .. } => set.dom_spec().contains(block),
                        _ => true,
                    },
            decreases self.workload.groups.keys_spec().len() - gi,
        {
            let deferred = &self.workload.groups.val_at(gi).deferred;
            let mut di: usize = 0;
            while di < deferred.len()
                invariant
                    self.inv(),
                    set.wf(),
                    gi < self.workload.groups.keys_spec().len(),
                    *deferred == self.workload.groups.vals_spec()[gi as int].deferred,
                    0 <= di <= deferred@.len(),
                    forall|g2: int, d2: int|
                        0 <= g2 < gi
                            && 0 <= d2 < (#[trigger] self.workload.groups.vals_spec()[g2]).deferred@.len()
                        ==> match (#[trigger] self.workload.groups.vals_spec()[g2].deferred@[d2]).1 {
                            Deferred::Commit { block, .. }
                            | Deferred::Seal { block, .. } => set.dom_spec().contains(block),
                            _ => true,
                        },
                    forall|d2: int|
                        0 <= d2 < di ==> match (#[trigger] deferred@[d2]).1 {
                            Deferred::Commit { block, .. }
                            | Deferred::Seal { block, .. } => set.dom_spec().contains(block),
                            _ => true,
                        },
                decreases deferred@.len() - di,
            {
                if let Deferred::Commit { block, .. } | Deferred::Seal { block, .. } = &deferred[di].1 {
                    let _ = set.insert(*block, ());
                }
                di = di + 1;
            }
            gi = gi + 1;
        }
        set
    }

    /// Moves `(pos, held)` directly from owner `lidx`'s table of `class` into the vacant `pos` of
    /// distinct owner `oidx`'s table of `class`. Every block's total, slot, private, and shared
    /// owner counts are unchanged, so `refs_balanced` and `roles_ok` hold without moving through
    /// `ghost_held` or `ghost_priv`.
    #[verifier::spinoff_prover]
    fn owner_table_transfer(
        &mut self,
        lidx: usize,
        oidx: usize,
        class: u8,
        pos: u32,
        Ghost(held): Ghost<Held>,
    )
        requires
            old(self).inv(),
            lidx < old(self).workload.owners.keys_spec().len(),
            oidx < old(self).workload.owners.keys_spec().len(),
            lidx != oidx,
            (class as usize) < old(self).workload.owners.vals_spec()[lidx as int].tables@.len(),
            (class as usize) < old(self).workload.owners.vals_spec()[oidx as int].tables@.len(),
            table_lookup_spec(old(self).workload.owners.vals_spec()[lidx as int].tables@[class as int]@, pos)
                == Some(held),
            !table_has_pos(old(self).workload.owners.vals_spec()[oidx as int].tables@[class as int]@, pos),
            // Host isolation (P9): what a take moves lies on a device.
            !old(self).on_host_spec(held.block_id_spec()),
            match held {
                Held::Private(bid) => forall|gi: int, di: int|
                    0 <= gi < old(self).workload.groups.vals_spec().len()
                        && 0 <= di < (#[trigger] old(self).workload.groups.vals_spec()[gi]).deferred@.len()
                    ==> match (#[trigger] old(self).workload.groups.vals_spec()[gi].deferred@[di]).1 {
                        Deferred::Commit { block, .. }
                        | Deferred::Seal { block, .. } => block != bid,
                        _ => true,
                    },
                Held::Shared(bid) => (
                    block_seen_map(
                        old(self).store.cache.map_view(),
                        old(self).topology.sessions.map_view(),
                        bid,
                        old(self).workload.owners.keys_spec()[oidx as int].0,
                    )
                    && forall|i: int|
                        0 <= i < old(self).handoffs.imported_sources.keys_spec().len()
                            && old(self).handoffs.imported_sources.vals_spec()[i] == bid
                        ==> (#[trigger] old(self).handoffs.imported_sources.keys_spec()[i]).client
                            == old(self).workload.owners.keys_spec()[oidx as int].0
                ),
            },
        ensures
            final(self).inv(),
            final(self)._ghost_held@ == old(self)._ghost_held@,
            final(self)._ghost_priv@ == old(self)._ghost_priv@,
            final(self)._ghost_commit@ == old(self)._ghost_commit@,
            keeps_outputs(*old(self), *final(self)),
            final(self).workload.now == old(self).workload.now,
            final(self).topology.regions@ == old(self).topology.regions@,
            final(self).workload.groups == old(self).workload.groups,
            final(self).store.cache == old(self).store.cache,
            final(self).workload.copies == old(self).workload.copies,
            final(self).handoffs.imported_sources == old(self).handoffs.imported_sources,
            final(self).topology.sessions == old(self).topology.sessions,
            final(self).store.blocks@ == old(self).store.blocks@,
            final(self).workload.owners.keys_spec() == old(self).workload.owners.keys_spec(),
            final(self).workload.owners.vals_spec().len() == old(self).workload.owners.vals_spec().len(),
            (class as usize) < final(self).workload.owners.vals_spec()[lidx as int].tables@.len(),
            (class as usize) < final(self).workload.owners.vals_spec()[oidx as int].tables@.len(),
            forall|p: u32| p != pos ==>
                table_lookup_spec(
                    final(self).workload.owners.vals_spec()[lidx as int].tables@[class as int]@,
                    p,
                ) == table_lookup_spec(
                    old(self).workload.owners.vals_spec()[lidx as int].tables@[class as int]@,
                    p,
                ),
            forall|p: u32| p != pos ==>
                table_has_pos(
                    final(self).workload.owners.vals_spec()[oidx as int].tables@[class as int]@,
                    p,
                ) == table_has_pos(
                    old(self).workload.owners.vals_spec()[oidx as int].tables@[class as int]@,
                    p,
                ),
    {
        let ghost pre_owners = self.workload.owners.vals_spec();
        let ghost pre_owners_map = self.workload.owners.map_view();
        let ghost pre_lender = pre_owners[lidx as int];
        let ghost pre_target = pre_owners[oidx as int];
        let ghost lkey = self.workload.owners.keys_spec()[lidx as int];
        let ghost okey = self.workload.owners.keys_spec()[oidx as int];
        proof {
            self.workload.owners.lemma_map_view_at(lidx as int);
            self.workload.owners.lemma_map_view_at(oidx as int);
        }

        let mut lender = Owner {
            group: GroupId(0),
            slot: 0,
            tables: Vec::new(),
            moving: false,
        };
        self.workload.owners.swap_val(lidx, &mut lender);
        let mut ltbl: Vec<(u32, Held)> = Vec::new();
        lender.tables.set_and_swap(class as usize, &mut ltbl);
        let removed = table_remove(&mut ltbl, pos);
        lender.tables.set_and_swap(class as usize, &mut ltbl);
        let ghost new_lender = lender;
        self.workload.owners.swap_val(lidx, &mut lender);
        let ghost mid_owners = self.workload.owners.vals_spec();
        let ghost mid_owners_map = self.workload.owners.map_view();

        let moved = match removed {
            Some(m) => m,
            None => {
                proof {
                    assert(false);
                }
                return;
            }
        };
        let mut target = Owner {
            group: GroupId(0),
            slot: 0,
            tables: Vec::new(),
            moving: false,
        };
        self.workload.owners.swap_val(oidx, &mut target);
        let mut ttbl: Vec<(u32, Held)> = Vec::new();
        target.tables.set_and_swap(class as usize, &mut ttbl);
        let _prev = table_insert(&mut ttbl, pos, moved);
        target.tables.set_and_swap(class as usize, &mut ttbl);
        let ghost new_target = target;
        self.workload.owners.swap_val(oidx, &mut target);

        proof {
            assert(moved == held);
            assert(_prev.is_none());
            assert(lkey != okey);
            assert(pre_owners_map[lkey] == pre_lender);
            assert(pre_owners_map[okey] == pre_target);
            assert(new_lender.tables@ =~= pre_lender.tables@.update(class as int, new_lender.tables@[class as int]));
            assert(new_target.tables@ =~= pre_target.tables@.update(class as int, new_target.tables@[class as int]));
            assert(mid_owners =~= pre_owners.update(lidx as int, new_lender));
            assert(self.workload.owners.vals_spec() =~= mid_owners.update(oidx as int, new_target));
            assert(mid_owners_map =~= pre_owners_map.insert(lkey, new_lender));
            assert(self.workload.owners.map_view() =~= mid_owners_map.insert(okey, new_target));

            assert(owner_tables_wf(self.workload.owners.map_view())) by {
                assert forall|ok: (ClientId, OwnerId), c: int|
                    self.workload.owners.map_view().dom().contains(ok)
                        && 0 <= c < (#[trigger] self.workload.owners.map_view()[ok].tables@).len()
                implies table_sorted((#[trigger] self.workload.owners.map_view()[ok].tables@[c])@) by {
                    if ok == lkey {
                        if c != class as int {
                            assert(new_lender.tables@[c] == pre_lender.tables@[c]);
                        }
                    } else if ok == okey {
                        if c != class as int {
                            assert(new_target.tables@[c] == pre_target.tables@[c]);
                        }
                    } else {
                        assert(self.workload.owners.map_view()[ok] == pre_owners_map[ok]);
                    }
                };
            };

            lemma_owner_table_transfer_sums(
                pre_owners,
                mid_owners,
                self.workload.owners.vals_spec(),
                lidx as int,
                oidx as int,
                class as int,
                held,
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
                        self._ghost_held@,
                        self._ghost_priv@,
                        self._ghost_commit@,
                        b,
                    ));
                };
            };

            assert(deferred_commits_wf(
                self.workload.groups.vals_spec(),
                self.workload.owners.vals_spec(),
                self.workload.owners.map_view(),
                self.store.blocks@,
            )) by {
                assert forall|gi: int, di: int|
                    0 <= gi < self.workload.groups.vals_spec().len()
                        && 0 <= di < (#[trigger] self.workload.groups.vals_spec()[gi]).deferred@.len()
                implies deferred_item_wf(
                    self.workload.owners.vals_spec(),
                    self.workload.owners.map_view(),
                    self.store.blocks@,
                    (#[trigger] self.workload.groups.vals_spec()[gi].deferred@[di]).1,
                ) by {
                    let d = self.workload.groups.vals_spec()[gi].deferred@[di].1;
                    assert(deferred_item_wf(pre_owners, pre_owners_map, self.store.blocks@, d));
                    match d {
                        Deferred::Commit { queue, owner: co, class: cc, at: ca, block: cb, .. }
                        | Deferred::Seal { queue, owner: co, class: cc, at: ca, block: cb, .. } => {
                            if seq_sum(self.workload.owners.vals_spec(), f_owner_priv_refs(cb)) > 0 {
                                assert(seq_sum(pre_owners, f_owner_priv_refs(cb)) > 0);
                                let dk = (queue.0, co);
                                if dk == lkey {
                                    if cc == class && ca == pos {
                                        assert(held == Held::Private(cb));
                                    }
                                    if cc == class {
                                        assert(ca != pos);
                                    } else {
                                        assert(new_lender.tables@[cc as int] == pre_lender.tables@[cc as int]);
                                    }
                                } else if dk == okey {
                                    if cc == class && ca == pos {
                                        assert(table_lookup_spec(pre_target.tables@[class as int]@, pos) == Some(Held::Private(cb)));
                                        assert(table_has_pos(pre_target.tables@[class as int]@, pos));
                                    }
                                    if cc == class {
                                        assert(ca != pos);
                                    } else {
                                        assert(new_target.tables@[cc as int] == pre_target.tables@[cc as int]);
                                    }
                                } else {
                                    assert(self.workload.owners.map_view()[dk] == pre_owners_map[dk]);
                                }
                            }
                        }
                        _ => {}
                    }
                };
            };

            lemma_slot_copies_wf_same_slot(
                self.workload.copies.map_view(),
                pre_owners_map,
                mid_owners_map,
                lkey,
                new_lender,
            );
            lemma_slot_copies_wf_same_slot(
                self.workload.copies.map_view(),
                mid_owners_map,
                self.workload.owners.map_view(),
                okey,
                new_target,
            );

            lemma_owners_priv_valid_wf_remove(
                pre_owners,
                mid_owners,
                self.store.blocks@,
                lidx as int,
                class as int,
                pos,
            );
            if let Held::Private(bid) = held {
                let pre_ltbl = pre_lender.tables@[class as int]@;
                assert(table_has_pos(pre_ltbl, pos));
                let j = choose|j: int| 0 <= j < pre_ltbl.len() && (#[trigger] pre_ltbl[j]).0 == pos;
                assert(pre_owners[lidx as int].tables@[class as int]@[j] == pre_ltbl[j]);
                assert(pre_ltbl[j].1 == Held::Private(bid));
            }
            lemma_owners_priv_valid_wf_table(
                mid_owners,
                self.workload.owners.vals_spec(),
                self.store.blocks@,
                oidx as int,
                class as int,
                pos,
                held,
            );

            assert forall|b: BlockId| #[trigger] owner_shared_refs(new_lender, b) > 0
                implies owner_shared_refs(pre_owners_map[lkey], b) > 0
            by {
                lemma_seq_sum_update(
                    pre_lender.tables@,
                    class as int,
                    new_lender.tables@[class as int],
                    f_owner_table_shared_refs(b),
                );
            };
            lemma_pins_visible_owner_same(
                pre_owners_map,
                self.store.cache.map_view(),
                self.topology.sessions.map_view(),
                lkey,
                new_lender,
            );
            lemma_imported_sources_owner_same(
                self.handoffs.imported_sources.keys_spec(),
                self.handoffs.imported_sources.vals_spec(),
                self.store.blocks@,
                pre_owners_map,
                self.topology.sessions.map_view(),
                lkey,
                new_lender,
            );
            let added = |b: BlockId| held == Held::Shared(b);
            assert forall|o: (ClientId, OwnerId), b: BlockId| #[trigger] owner_pins(self.workload.owners.map_view(), o, b)
                implies owner_pins(mid_owners_map, o, b) || (o.0 == okey.0 && added(b))
            by {
                if o == okey {
                    lemma_seq_sum_update(
                        pre_target.tables@,
                        class as int,
                        new_target.tables@[class as int],
                        f_owner_table_shared_refs(b),
                    );
                } else {
                    assert(self.workload.owners.map_view()[o] == mid_owners_map[o]);
                }
            };
            lemma_pins_visible_owners(
                mid_owners_map,
                self.workload.owners.map_view(),
                self.store.cache.map_view(),
                self.topology.sessions.map_view(),
                okey.0,
                added,
            );
            lemma_imported_sources_owners(
                self.handoffs.imported_sources.keys_spec(),
                self.handoffs.imported_sources.vals_spec(),
                self.store.blocks@,
                mid_owners_map,
                self.workload.owners.map_view(),
                self.topology.sessions.map_view(),
                okey.0,
                added,
            );

            assert forall|p: u32| p != pos implies
                table_has_pos(new_target.tables@[class as int]@, p)
                    == table_has_pos(pre_target.tables@[class as int]@, p)
            by {
                assert(table_lookup_spec(new_target.tables@[class as int]@, p)
                    == table_lookup_spec(pre_target.tables@[class as int]@, p));
            };

            // The lender's table loses a position and the target's gains one naming a device
            // block: every host block an owner names it named before.
            assert forall|o: (ClientId, OwnerId), c: int, p: u32|
                self.workload.owners.map_view().dom().contains(o)
                    && #[trigger] owner_names_host(self.workload.owners.map_view()[o], c, p, self.store.blocks@, self.topology.regions@)
                implies self.handoffs.lends.dom_spec().contains(o) || (
                    pre_owners_map.dom().contains(o)
                        && owner_names_host(pre_owners_map[o], c, p, self.store.blocks@, self.topology.regions@)
                        && (self.handoffs.lends.dom_spec().contains(o) ==> self.handoffs.lends.dom_spec().contains(o))
                )
            by {
                if o == lkey {
                    if c == class as int {
                        if p != pos {
                            assert(table_lookup_spec(new_lender.tables@[class as int]@, p)
                                == table_lookup_spec(pre_lender.tables@[class as int]@, p));
                        }
                    } else {
                        assert(new_lender.tables@[c] == pre_lender.tables@[c]);
                    }
                } else if o == okey {
                    if c == class as int {
                        if p != pos {
                            assert(table_lookup_spec(new_target.tables@[class as int]@, p)
                                == table_lookup_spec(pre_target.tables@[class as int]@, p));
                        } else {
                            assert(table_lookup_spec(new_target.tables@[class as int]@, pos) == Some(held));
                        }
                    } else {
                        assert(new_target.tables@[c] == pre_target.tables@[c]);
                    }
                } else {
                    assert(self.workload.owners.map_view()[o] == pre_owners_map[o]);
                }
            };
            lemma_host_blocks_lent(
                pre_owners_map,
                self.handoffs.lends.dom_spec(),
                self.store.blocks@,
                self.topology.regions@,
                self.workload.owners.map_view(),
                self.handoffs.lends.dom_spec(),
                self.store.blocks@,
                self.topology.regions@,
            );
        }
    }

    /// Whether the shared block `bid` is a device copy (or same-session imported dedup block) of
    /// class `class` usable by `group` of `client` (in place, in `group`'s region, memory and
    /// representation, and visible to `client`).
    pub(super) fn usable_block(
        &self,
        client: ClientId,
        group: GroupId,
        class: u8,
        bid: BlockId,
    ) -> (res: bool)
        requires
            self.inv(),
        ensures
            res ==> (
                (bid as int) < self.store.blocks@.len()
                && self.store.blocks@[bid as int].is_some()
                && block_seen_map(self.store.cache.map_view(), self.topology.sessions.map_view(), bid, client)
                && forall|i: int|
                    0 <= i < self.handoffs.imported_sources.keys_spec().len()
                        && self.handoffs.imported_sources.vals_spec()[i] == bid
                    ==> (#[trigger] self.handoffs.imported_sources.keys_spec()[i]).client == client
            ),
    {
        let region = match self.workload.region(client, group, class) {
            Ok(r) => r,
            Err(_) => return false,
        };
        let memory = self.lies_in(region, self.memory(client, group));
        let paged = self.paged_class(client, class);
        let wanted = self.topology.representation(client, class);
        let key = match self.store.key(bid) {
            Some(k) => k,
            None => {
                // Not in `cache`: check same-session `imported_sources` in O(1) (`key.client == client`).
                let ik = match self.handoffs.imported_source_key(bid) {
                    Some(k) => k,
                    None => return false,
                };
                let placed = if paged {
                    self.store.paged(bid)
                } else {
                    self.store.region(bid) == region
                };
                let held = self.store.encoding(bid);
                if ik.client == client
                    && ik.class == class
                    && placed
                    && bytes32_eq(&held.0, &wanted.0)
                    && bytes32_eq(&held.1, &wanted.1)
                    && self.store.valid(bid).meets(memory)
                    && !self.block_in_foreign_dual_mutable(client, bid)
                    && !self.block_in_closed_region(bid)
                    && self.block_within_client_mapped(client, bid)
                {
                    proof {
                        self.handoffs.imported_sources.lemma_wf_lens();
                        let ii = choose|i: int|
                            0 <= i < self.handoffs.imported_sources.keys_spec().len()
                                && self.handoffs.imported_sources.keys_spec()[i] == ik;
                        self.handoffs.imported_sources.lemma_map_view_at(ii);
                        assert(self.handoffs.imported_sources.vals_spec()[ii] == bid);
                        lemma_seq_sum_at(
                            self.handoffs.imported_sources.vals_spec(),
                            ii,
                            super::f_bid_count(bid),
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
                        self.lemma_held_is_live(bid);
                        // `imp >= 1 ==> cr == 0`: absent from `cache`, so `block_seen_map` is vacuous.
                        assert forall|k: Key, d: int|
                            self.store.cache.map_view().dom().contains(k)
                                && 0 <= d < self.store.cache.map_view()[k].device@.len()
                                && (#[trigger] self.store.cache.map_view()[k].device@[d]).0 == bid
                            implies spec_visible_client(
                                self.topology.sessions.map_view(),
                                self.store.cache.map_view()[k].device@[d].1,
                                client,
                            )
                        by {
                            self.store.cache.lemma_wf_lens();
                            let c2 = choose|c: int|
                                0 <= c < self.store.cache.keys_spec().len()
                                    && self.store.cache.keys_spec()[c] == k;
                            self.store.cache.lemma_map_view_at(c2);
                            lemma_seq_sum_at(
                                self.store.cache.vals_spec()[c2].device@,
                                d,
                                f_device_refs(bid),
                            );
                            lemma_seq_sum_at(
                                self.store.cache.vals_spec(),
                                c2,
                                f_entry_device_refs(bid),
                            );
                        };
                        // `imp <= 1`: `ii` is the unique entry in `imported_sources` for `bid`.
                        assert forall|j: int|
                            0 <= j < self.handoffs.imported_sources.keys_spec().len()
                                && self.handoffs.imported_sources.vals_spec()[j] == bid
                            implies (#[trigger] self.handoffs.imported_sources.keys_spec()[j]).client == client
                        by {
                            if j != ii {
                                if j < ii {
                                    crate::collections::lemma_seq_sum_two_at(
                                        self.handoffs.imported_sources.vals_spec(),
                                        j,
                                        ii,
                                        super::f_bid_count(bid),
                                    );
                                } else {
                                    crate::collections::lemma_seq_sum_two_at(
                                        self.handoffs.imported_sources.vals_spec(),
                                        ii,
                                        j,
                                        super::f_bid_count(bid),
                                    );
                                }
                            }
                        };
                    }
                    return true;
                }
                return false;
            }
        };
        let cidx = match self.store.cache_find(&key) {
            Some(i) => i,
            None => return false,
        };
        let entry = self.store.cache.val_at(cidx);
        if entry.class != class {
            return false;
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
            let (found, maker) = entry.device[i];
            if found == bid {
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
                    && self.block_within_client_mapped(client, bid)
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
                            self.store.cache.map_view().dom().contains(k)
                                && 0 <= d < self.store.cache.map_view()[k].device@.len()
                                && (#[trigger] self.store.cache.map_view()[k].device@[d]).0 == bid
                            implies spec_visible_client(
                                self.topology.sessions.map_view(),
                                self.store.cache.map_view()[k].device@[d].1,
                                client,
                            )
                        by {
                            let c2 = choose|c: int|
                                0 <= c < self.store.cache.keys_spec().len() && self.store.cache.keys_spec()[c] == k;
                            self.store.cache.lemma_map_view_at(c2);
                            lemma_device_copy_unique(
                                self.store.cache.vals_spec(),
                                bid,
                                cidx as int,
                                i as int,
                                c2,
                                d,
                            );
                        };
                        // `cd == 1 ==> imp == 0`: absent from `imported_sources`.
                        assert forall|j: int|
                            0 <= j < self.handoffs.imported_sources.keys_spec().len()
                                && self.handoffs.imported_sources.vals_spec()[j] == bid
                            implies (#[trigger] self.handoffs.imported_sources.keys_spec()[j]).client == client
                        by {
                            self.handoffs.imported_sources.lemma_wf_lens();
                            lemma_seq_sum_at(
                                self.handoffs.imported_sources.vals_spec(),
                                j,
                                super::f_bid_count(bid),
                            );
                        };
                    }
                    return true;
                }
                return false;
            }
            i = i + 1;
        }
        false
    }

    /// Whether a private committed block `bid` is readable in place by `group` of `client` for
    /// `class` (in `group`'s region, memory and representation).
    pub(super) fn private_usable(
        &self,
        client: ClientId,
        group: GroupId,
        class: u8,
        bid: BlockId,
    ) -> bool
        requires
            self.inv(),
    {
        let region = match self.workload.region(client, group, class) {
            Ok(r) => r,
            Err(_) => return false,
        };
        let memory = self.lies_in(region, self.memory(client, group));
        let paged = self.paged_class(client, class);
        let wanted = self.topology.representation(client, class);
        let placed = if paged {
            self.store.paged(bid)
        } else {
            self.store.region(bid) == region
        };
        let held = self.store.encoding(bid);
        placed
            && bytes32_eq(&held.0, &wanted.0)
            && bytes32_eq(&held.1, &wanted.1)
            && self.store.valid(bid).meets(memory)
            && !self.block_in_foreign_dual_mutable(client, bid)
            && !self.block_in_closed_region(bid)
            && self.block_within_client_mapped(client, bid)
    }

    /// See [`crate::storage::Request::Take`]: moves the lent owner's committed blocks of `class`
    /// from position `at` onward (up to `count`) directly into the asking owner's table at the
    /// same positions, with no byte copied, stopping at the first position not held committed,
    /// not readable in place by the asking group, or moved by another queue pair's workers.
    #[verifier::spinoff_prover]
    pub(crate) fn take_lent(
        &mut self,
        queue: QueueId,
        owner: OwnerId,
        (session, lent): (ClientId, OwnerId),
        (class, at, count): (u8, u32, u32),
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
        let oidx = match self.workload.settled(client, owner) {
            Ok(idx) => idx,
            Err(c) => return Err(c),
        };
        let group = self.workload.owners.val_at(oidx).group;
        if let Err(c) = self.topology.class(client, class) {
            return Err(c);
        }
        if self.handoffs.lends_find(session, lent).is_none() {
            return Ok(Some(Completion::Taken { blocks: Vec::new() }));
        }
        let lidx = match self.workload.owners_find(session, lent) {
            Some(idx) => idx,
            None => return Ok(Some(Completion::Taken { blocks: Vec::new() })),
        };
        if lidx == oidx {
            return Ok(Some(Completion::Taken { blocks: Vec::new() }));
        }
        let lent_group = self.workload.owners.val_at(lidx).group;
        if !self.group_reads_in_place(client, group, session, lent_group) {
            return Ok(Some(Completion::Taken { blocks: Vec::new() }));
        }
        if (class as usize) >= self.workload.owners.val_at(lidx).tables.len() {
            return Ok(Some(Completion::Taken { blocks: Vec::new() }));
        }

        // Collect the leading prefix of committed blocks readable in place and not moved elsewhere.
        let deferred_commits = self.collect_deferred_commit_blocks();
        let mut taken: Vec<Held> = Vec::new();
        let mut off: u32 = 0;
        while off < count
            invariant
                self.inv(),
                *self == *old(self),
                deferred_commits.wf(),
                forall|gi: int, di: int|
                    0 <= gi < self.workload.groups.vals_spec().len()
                        && 0 <= di < (#[trigger] self.workload.groups.vals_spec()[gi]).deferred@.len()
                    ==> match (#[trigger] self.workload.groups.vals_spec()[gi].deferred@[di]).1 {
                        Deferred::Commit { block, .. }
                        | Deferred::Seal { block, .. } => deferred_commits.dom_spec().contains(block),
                        _ => true,
                    },
                oidx < self.workload.owners.keys_spec().len(),
                self.workload.owners.keys_spec()[oidx as int] == (client, owner),
                lidx < self.workload.owners.keys_spec().len(),
                lidx != oidx,
                (class as usize) < self.workload.owners.vals_spec()[lidx as int].tables@.len(),
                0 <= off <= count,
                taken@.len() == off,
                forall|j: int| 0 <= j < taken@.len() ==> {
                    let p = (at + j) as u32;
                    &&& j <= u32::MAX as int - at as int
                    &&& table_lookup_spec(
                        self.workload.owners.vals_spec()[lidx as int].tables@[class as int]@,
                        p,
                    ) == Some(#[trigger] taken@[j])
                    &&& !self.on_host_spec(taken@[j].block_id_spec())
                    &&& match taken@[j] {
                        Held::Private(bid) => forall|gi: int, di: int|
                            0 <= gi < self.workload.groups.vals_spec().len()
                                && 0 <= di < (#[trigger] self.workload.groups.vals_spec()[gi]).deferred@.len()
                            ==> match (#[trigger] self.workload.groups.vals_spec()[gi].deferred@[di]).1 {
                                Deferred::Commit { block, .. }
                                | Deferred::Seal { block, .. } => block != bid,
                                _ => true,
                            },
                        Held::Shared(bid) => (
                            block_seen_map(
                                self.store.cache.map_view(),
                                self.topology.sessions.map_view(),
                                bid,
                                client,
                            )
                            && forall|i: int|
                                0 <= i < self.handoffs.imported_sources.keys_spec().len()
                                    && self.handoffs.imported_sources.vals_spec()[i] == bid
                                ==> (#[trigger] self.handoffs.imported_sources.keys_spec()[i]).client == client
                        ),
                    }
                },
            decreases count - off,
        {
            if off > u32::MAX - at {
                break;
            }
            let pos = at + off;
            proof {
                self.workload.owners.lemma_map_view_at(lidx as int);
            }
            let entry = match table_get(
                self.workload.owners.val_at(lidx).tables[class as usize].as_slice(),
                pos,
            ) {
                Some(h) => h,
                None => break,
            };
            let ok = match entry {
                // A block a swap moved to host memory is read by no step: it is copied back by
                // an import, never taken in place.
                Held::Shared(bid) => {
                    self.usable_block(client, group, class, bid)
                        && !self.moved_elsewhere(queue, bid)
                        && !self.lies_on_host(bid)
                }
                Held::Private(bid) => {
                    self.store.committed(bid)
                        && self.private_usable(client, group, class, bid)
                        && (deferred_commits.is_empty() || deferred_commits.find(&bid).is_none())
                        && !self.moved_elsewhere(queue, bid)
                        && !self.lies_on_host(bid)
                }
            };
            if !ok {
                break;
            }
            taken.push(entry);
            off = off + 1;
        }

        if taken.is_empty() {
            return Ok(Some(Completion::Taken { blocks: Vec::new() }));
        }
        if taken.len() > (u32::MAX as usize)
            || !self.free_positions(client, owner, class, at, taken.len() as u32)
        {
            return Err(Cause::Position);
        }

        // Move each taken position directly from the lent owner's table to the asking owner's.
        proof {
            self.workload.owners.lemma_map_view_at(oidx as int);
            assert forall|j: int| 0 <= j < taken@.len() implies {
                let _h = #[trigger] taken@[j];
                !table_has_pos(
                    self.workload.owners.vals_spec()[oidx as int].tables@[class as int]@,
                    (at + j) as u32,
                )
            } by {
                let p = (at + j) as u32;
                let tbl = self.workload.owners.vals_spec()[oidx as int].tables@[class as int]@;
                if table_has_pos(tbl, p) {
                    let i = choose|i: int| 0 <= i < tbl.len() && (#[trigger] tbl[i]).0 == p;
                    assert(self.workload.owners.map_view()[(client, owner)].tables@[class as int]@[i].0 == p);
                }
            };
        }
        let mut stated: Vec<Vec<Page>> = Vec::with_capacity(taken.len());
        let mut k: usize = 0;
        while k < taken.len()
            invariant
                self.inv(),
                self._ghost_held@ == old(self)._ghost_held@,
                self._ghost_priv@ == old(self)._ghost_priv@,
                self._ghost_commit@ == old(self)._ghost_commit@,
                keeps_outputs(*old(self), *self),
                self.workload.now == old(self).workload.now,
                self.topology.regions@ == old(self).topology.regions@,
                self.workload.groups == old(self).workload.groups,
                self.store.cache == old(self).store.cache,
                self.handoffs.imported_sources == old(self).handoffs.imported_sources,
                self.topology.sessions == old(self).topology.sessions,
                self.workload.owners.keys_spec() == old(self).workload.owners.keys_spec(),
                oidx < self.workload.owners.keys_spec().len(),
                self.workload.owners.keys_spec()[oidx as int] == (client, owner),
                lidx < self.workload.owners.keys_spec().len(),
                lidx != oidx,
                (class as usize) < self.workload.owners.vals_spec()[lidx as int].tables@.len(),
                (class as usize) < self.workload.owners.vals_spec()[oidx as int].tables@.len(),
                0 <= k <= taken@.len(),
                taken@.len() <= u32::MAX as int - at as int,
                forall|j: int| k <= j < taken@.len() ==> {
                    let p = (at + j) as u32;
                    &&& table_lookup_spec(
                        self.workload.owners.vals_spec()[lidx as int].tables@[class as int]@,
                        p,
                    ) == Some(#[trigger] taken@[j])
                    &&& !table_has_pos(
                        self.workload.owners.vals_spec()[oidx as int].tables@[class as int]@,
                        p,
                    )
                    &&& !self.on_host_spec(taken@[j].block_id_spec())
                    &&& match taken@[j] {
                        Held::Private(bid) => forall|gi: int, di: int|
                            0 <= gi < self.workload.groups.vals_spec().len()
                                && 0 <= di < (#[trigger] self.workload.groups.vals_spec()[gi]).deferred@.len()
                            ==> match (#[trigger] self.workload.groups.vals_spec()[gi].deferred@[di]).1 {
                                Deferred::Commit { block, .. }
                                | Deferred::Seal { block, .. } => block != bid,
                                _ => true,
                            },
                        Held::Shared(bid) => (
                            block_seen_map(
                                self.store.cache.map_view(),
                                self.topology.sessions.map_view(),
                                bid,
                                client,
                            )
                            && forall|i: int|
                                0 <= i < self.handoffs.imported_sources.keys_spec().len()
                                    && self.handoffs.imported_sources.vals_spec()[i] == bid
                                ==> (#[trigger] self.handoffs.imported_sources.keys_spec()[i]).client == client
                        ),
                    }
                },
            decreases taken@.len() - k,
        {
            let pos = at + (k as u32);
            let h = taken[k];
            stated.push(self.block_stated(h.block_id()));
            self.owner_table_transfer(lidx, oidx, class, pos, Ghost(h));
            k = k + 1;
        }

        // The queue pair's tables name the taken blocks' pages from now on: a paged block is
        // moved by no allocator but its own lessee's, whose workers alone repoint tables.
        let mut pi: usize = 0;
        while pi < taken.len()
            invariant
                self.inv(),
                held_eq(self._ghost_held@, old(self)._ghost_held@),
                held_eq(self._ghost_priv@, old(self)._ghost_priv@),
                self._ghost_commit@ == old(self)._ghost_commit@,
                keeps_outputs(*old(self), *self),
                self.workload.now == old(self).workload.now,
                self.topology.regions@.len() == old(self).topology.regions@.len(),
                0 <= pi <= taken@.len(),
            decreases taken@.len() - pi,
        {
            self.pin_pages(queue, taken[pi].block_id());
            pi = pi + 1;
        }

        Ok(Some(Completion::Taken { blocks: stated }))
    }
}

} // verus!

//! Deferred stamp settlement, `advance`, and `Commit` sharing transitions.

use vstd::prelude::*;

use crate::collections::FifoQueue;
#[cfg(verus_keep_ghost)]
use crate::collections::{
    lemma_seq_sum_at, lemma_seq_sum_concat, lemma_seq_sum_ext, lemma_seq_sum_insert,
    lemma_seq_sum_push, lemma_seq_sum_remove, lemma_seq_sum_update, lemma_seq_sum_zero, seq_sum,
};
use crate::key::Key;
#[cfg(verus_keep_ghost)]
use crate::storage::RequestId;
use crate::storage::{Cause, Completion, GroupId, OwnerId, Stamps};

use super::BufferPool;
#[cfg(verus_keep_ghost)]
use super::invariants::*;
#[cfg(verus_keep_ghost)]
use super::proofs::*;
use super::types::*;

verus! {

impl BufferPool {
    /// The private block a `Commit` names (R1): its owner's, at a position
    /// no commit waits for, with one run.
    pub(crate) fn committed(
        &mut self,
        queue: QueueId,
        owner: OwnerId,
        class: u8,
        at: u32,
        after: &Stamps,
    ) -> (res: Result<BlockId, Cause>)
        requires
            old(self).inv(),
            ghost_held_empty_map(old(self).ghost_commit@),
        ensures
            final(self).inv(),
            match res {
                Ok(bid) => {
                    &&& held_eq(final(self).ghost_held@, held_inc(old(self).ghost_held@, bid, 1))
                    &&& held_eq(final(self).ghost_commit@, held_inc(old(self).ghost_commit@, bid, 1))
                    &&& (bid as int) < final(self).blocks@.len()
                    &&& final(self).blocks@[bid as int].is_some()
                    &&& final(self).blocks@[bid as int].unwrap().valid.nonempty_spec()
                    &&& final(self).blocks@[bid as int].unwrap().has_storage_spec()
                    &&& owner_priv_at_ok(
                        final(self).owners.vals_spec(),
                        final(self).owners.map_view(),
                        queue.0,
                        owner,
                        class,
                        at,
                        bid,
                    )
                }
                Err(_) => {
                    &&& final(self).ghost_held@ == old(self).ghost_held@
                    &&& final(self).ghost_commit@ == old(self).ghost_commit@
                }
            },
            final(self).ghost_priv@ == old(self).ghost_priv@,
            keeps_outputs(*old(self), *final(self)),
            final(self).now == old(self).now,
            final(self).regions@.len() == old(self).regions@.len(),
            final(self).groups == old(self).groups,
    {
        if let Err(c) = self.settled(queue.0, owner) {
            return Err(c);
        }
        if let Err(c) = self.class(queue.0, class) {
            return Err(c);
        }
        if let Err(c) = self.stamped(queue.0, after) {
            return Err(c);
        }
        let oidx = match self.owners_find(queue.0, owner) {
            Some(i) => i,
            None => return Err(Cause::Owner),
        };
        if (class as usize) >= self.owners.val_at(oidx).tables.len() {
            return Err(Cause::Position);
        }
        let bid = match table_get(self.owners.val_at(oidx).tables[class as usize].as_slice(), at) {
            Some(Held::Private(id)) => id,
            _ => return Err(Cause::Position),
        };
        proof {
            self.owners.lemma_map_view_at(oidx as int);
            let tbl = self.owners.vals_spec()[oidx as int].tables@[class as int]@;
            assert(table_sorted(tbl));
            assert(table_has_pos(tbl, at));
            let j = choose|j: int| 0 <= j < tbl.len() && (#[trigger] tbl[j]).0 == at;
            assert(tbl[j].1 == Held::Private(bid));
            lemma_seq_sum_at(tbl, j, f_held_refs(bid));
            lemma_seq_sum_at(self.owners.vals_spec()[oidx as int].tables@, class as int, f_owner_table_refs(bid));
            lemma_seq_sum_at(self.owners.vals_spec(), oidx as int, f_owner_refs(bid));
            lemma_seq_sum_at(tbl, j, f_held_priv_refs(bid));
            lemma_seq_sum_at(self.owners.vals_spec()[oidx as int].tables@, class as int, f_owner_table_priv_refs(bid));
            lemma_seq_sum_at(self.owners.vals_spec(), oidx as int, f_owner_priv_refs(bid));
            self.lemma_held_is_live(bid);
            assert(self.blocks@[bid as int].unwrap().valid.nonempty_spec());
        }
        // A position whose commit waits is not committed again.
        let mut gi: usize = 0;
        while gi < self.groups.len()
            invariant
                self.inv(),
                self.ghost_held@ == old(self).ghost_held@,
                self.ghost_priv@ == old(self).ghost_priv@,
                self.ghost_commit@ == old(self).ghost_commit@,
                self.blocks@ == old(self).blocks@,
                self.owners == old(self).owners,
                keeps_outputs(*old(self), *self),
                self.now == old(self).now,
                self.regions@ == old(self).regions@,
                self.groups == old(self).groups,
                0 <= gi <= self.groups.keys_spec().len(),
                forall|g2: int, d2: int|
                    0 <= g2 < gi && 0 <= d2 < (#[trigger] self.groups.vals_spec()[g2]).deferred@.len()
                    ==> match (#[trigger] self.groups.vals_spec()[g2].deferred@[d2]).1 {
                        Deferred::Commit { queue: of, owner: other, class: kind, at: position, .. } =>
                            !(of.0 == queue.0 && other.0 == owner.0 && kind == class && position == at),
                        _ => true,
                    },
            decreases self.groups.keys_spec().len() - gi,
        {
            let deferred = &self.groups.val_at(gi).deferred;
            let mut di: usize = 0;
            while di < deferred.len()
                invariant
                    self.inv(),
                    self.ghost_held@ == old(self).ghost_held@,
                    self.ghost_priv@ == old(self).ghost_priv@,
                    self.ghost_commit@ == old(self).ghost_commit@,
                    self.blocks@ == old(self).blocks@,
                    self.owners == old(self).owners,
                    keeps_outputs(*old(self), *self),
                    self.now == old(self).now,
                    self.regions@ == old(self).regions@,
                    self.groups == old(self).groups,
                    gi < self.groups.keys_spec().len(),
                    *deferred == self.groups.vals_spec()[gi as int].deferred,
                    0 <= di <= deferred@.len(),
                    forall|d2: int|
                        0 <= d2 < di ==> match (#[trigger] deferred@[d2]).1 {
                            Deferred::Commit { queue: of, owner: other, class: kind, at: position, .. } =>
                                !(of.0 == queue.0 && other.0 == owner.0 && kind == class && position == at),
                            _ => true,
                        },
                decreases deferred@.len() - di,
            {
                if let Deferred::Commit {
                    queue: of,
                    owner: other,
                    class: kind,
                    at: position,
                    ..
                } = &deferred[di].1
                {
                    if of.0 == queue.0 && other.0 == owner.0 && *kind == class && *position == at {
                        return Err(Cause::Position);
                    }
                }
                di = di + 1;
            }
            gi = gi + 1;
        }
        if !self.block_committable(bid) {
            return Err(Cause::Class);
        }
        proof {
            // Prove no waiting `Deferred::Commit` in `self.groups` targets `bid`.
            self.groups.lemma_wf_lens();
            self.owners.lemma_wf_lens();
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
            assert(seq_sum(self.owners.vals_spec(), f_owner_priv_refs(bid)) == 1);
            assert forall|g2: int| 0 <= g2 < self.groups.vals_spec().len() implies
                f_group_commit_refs(bid)(#[trigger] self.groups.vals_spec()[g2]) == 0
            by {
                let def = self.groups.vals_spec()[g2].deferred@;
                assert forall|d2: int| 0 <= d2 < def.len() implies
                    f_deferred_pair_commit_refs(bid)(#[trigger] def[d2]) == 0
                by {
                    match def[d2].1 {
                        Deferred::Commit { queue: of, owner: other, class: kind, at: position, block: db, .. } => {
                            if db == bid {
                                assert(deferred_item_wf(
                                    self.owners.vals_spec(),
                                    self.owners.map_view(),
                                    self.blocks@,
                                    def[d2].1,
                                ));
                                assert(self.owners.dom_spec().contains((of.0, other)));
                                let oi2 = choose|m: int|
                                    0 <= m < self.owners.keys_spec().len()
                                        && self.owners.keys_spec()[m] == (of.0, other);
                                self.owners.lemma_map_view_at(oi2);
                                let tbl2 = self.owners.vals_spec()[oi2].tables@[kind as int]@;
                                let j2 = choose|m: int| 0 <= m < tbl2.len() && tbl2[m].0 == position;
                                assert(tbl2[j2].1 == Held::Private(bid));
                                let tbl1 = self.owners.vals_spec()[oidx as int].tables@[class as int]@;
                                let j1 = choose|m: int| 0 <= m < tbl1.len() && tbl1[m].0 == at;
                                assert(tbl1[j1].1 == Held::Private(bid));
                                lemma_seq_sum_at(tbl2, j2, f_held_priv_refs(bid));
                                lemma_seq_sum_at(self.owners.vals_spec()[oi2].tables@, kind as int, f_owner_table_priv_refs(bid));
                                lemma_seq_sum_at(tbl1, j1, f_held_priv_refs(bid));
                                lemma_seq_sum_at(self.owners.vals_spec()[oidx as int].tables@, class as int, f_owner_table_priv_refs(bid));
                                if oi2 != oidx as int {
                                    if oi2 < oidx as int {
                                        crate::collections::lemma_seq_sum_two_at(
                                            self.owners.vals_spec(), oi2, oidx as int, f_owner_priv_refs(bid),
                                        );
                                    } else {
                                        crate::collections::lemma_seq_sum_two_at(
                                            self.owners.vals_spec(), oidx as int, oi2, f_owner_priv_refs(bid),
                                        );
                                    }
                                } else if kind != class {
                                    if (kind as int) < (class as int) {
                                        crate::collections::lemma_seq_sum_two_at(
                                            self.owners.vals_spec()[oidx as int].tables@,
                                            kind as int,
                                            class as int,
                                            f_owner_table_priv_refs(bid),
                                        );
                                    } else {
                                        crate::collections::lemma_seq_sum_two_at(
                                            self.owners.vals_spec()[oidx as int].tables@,
                                            class as int,
                                            kind as int,
                                            f_owner_table_priv_refs(bid),
                                        );
                                    }
                                    lemma_seq_sum_at(self.owners.vals_spec(), oidx as int, f_owner_priv_refs(bid));
                                } else if position != at {
                                    assert(j1 != j2);
                                    if j1 < j2 {
                                        crate::collections::lemma_seq_sum_two_at(tbl1, j1, j2, f_held_priv_refs(bid));
                                    } else {
                                        crate::collections::lemma_seq_sum_two_at(tbl1, j2, j1, f_held_priv_refs(bid));
                                    }
                                    lemma_seq_sum_at(self.owners.vals_spec()[oidx as int].tables@, class as int, f_owner_table_priv_refs(bid));
                                    lemma_seq_sum_at(self.owners.vals_spec(), oidx as int, f_owner_priv_refs(bid));
                                } else {
                                    assert(of.0 == queue.0 && other.0 == owner.0 && kind == class && position == at);
                                }
                            }
                        }
                        _ => {}
                    }
                };
                lemma_seq_sum_zero(def, f_deferred_pair_commit_refs(bid));
            };
            lemma_seq_sum_zero(self.groups.vals_spec(), f_group_commit_refs(bid));
        }
        // The waiting commit makes the block private too, whatever its owner does meanwhile (R6).
        self.own_block(bid);
        self.retain_block(bid);
        proof {
            let ghost pre_gc = self.ghost_commit@;
            self.ghost_commit = Ghost(held_inc(pre_gc, bid, 1));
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
                        self.cache.vals_spec(),
                        self.owners.vals_spec(),
                        self.groups.vals_spec(),
                        self.holds.vals_spec(),
                        self.copies.vals_spec(),
                        self.imported_sources.vals_spec(),
                        self.ghost_held@,
                        self.ghost_priv@,
                        pre_gc,
                        b,
                    ));
                };
            };
        }
        Ok(bid)
    }

    /// R3: queues `work` under the first stamp of `after_in` that is not
    /// reached, with the stamps after it as its `rest`; when every stamp is
    /// reached the work takes effect. Consumes `deferred_refs(work, _)` from `ghost_held` and
    /// `deferred_commit_refs(work, _)` from `ghost_commit`.
    pub(crate) fn defer(&mut self, client: ClientId, after_in: Stamps, work: Deferred)
        requires
            old(self).inv(),
            deferred_item_wf(
                old(self).owners.vals_spec(),
                old(self).owners.map_view(),
                old(self).blocks@,
                work,
            ),
            forall|b: BlockId| #[trigger] held_at(old(self).ghost_held@, b) >= deferred_refs(work, b),
            forall|b: BlockId| #[trigger] held_at(old(self).ghost_priv@, b) + deferred_refs(work, b)
                <= held_at(old(self).ghost_held@, b),
            forall|b: BlockId| #[trigger] held_at(old(self).ghost_commit@, b) >= deferred_commit_refs(work, b),
            forall|b: BlockId| #[trigger] held_at(old(self).ghost_commit@, b) + deferred_refs(work, b)
                <= held_at(old(self).ghost_held@, b) + deferred_commit_refs(work, b),
        ensures
            final(self).inv(),
            forall|b: BlockId| #[trigger] held_at(final(self).ghost_held@, b) + deferred_refs(work, b)
                == held_at(old(self).ghost_held@, b),
            forall|b: BlockId| #[trigger] held_at(final(self).ghost_commit@, b) + deferred_commit_refs(work, b)
                == held_at(old(self).ghost_commit@, b),
            held_eq(final(self).ghost_priv@, old(self).ghost_priv@),
            keeps_pending_commits(*old(self), *final(self)),
            keeps_outputs(*old(self), *final(self)),
            final(self).now == old(self).now,
            final(self).regions@.len() == old(self).regions@.len(),
            groups_deferred_weight(final(self).groups.vals_spec())
                <= groups_deferred_weight(old(self).groups.vals_spec()) + after_in@.len() + 1,
            after_in@.len() > 0 ==> groups_deferred_weight(final(self).groups.vals_spec())
                < groups_deferred_weight(old(self).groups.vals_spec()) + after_in@.len() + 1,
    {
        let ghost orig_work = work;
        let mut after = after_in;
        while after.len() > 0
            invariant
                self.inv(),
                work == orig_work,
                self.ghost_held@ == old(self).ghost_held@,
                self.ghost_priv@ == old(self).ghost_priv@,
                self.ghost_commit@ == old(self).ghost_commit@,
                self.owners == old(self).owners,
                self.blocks@ == old(self).blocks@,
                deferred_item_wf(
                    old(self).owners.vals_spec(),
                    old(self).owners.map_view(),
                    old(self).blocks@,
                    orig_work,
                ),
                forall|b: BlockId| #[trigger] held_at(old(self).ghost_held@, b) >= deferred_refs(work, b),
                forall|b: BlockId| #[trigger] held_at(old(self).ghost_priv@, b) + deferred_refs(work, b)
                    <= held_at(old(self).ghost_held@, b),
                forall|b: BlockId| #[trigger] held_at(old(self).ghost_commit@, b) >= deferred_commit_refs(work, b),
                forall|b: BlockId| #[trigger] held_at(old(self).ghost_commit@, b) + deferred_refs(work, b)
                    <= held_at(old(self).ghost_held@, b) + deferred_commit_refs(work, b),
                keeps_outputs(*old(self), *self),
                self.now == old(self).now,
                self.regions@.len() == old(self).regions@.len(),
                self.groups == old(self).groups,
                after@.len() <= after_in@.len(),
            decreases after@.len(),
        {
            if let Some((group, stamp)) = after.pop() {
                if let Some(gidx) = self.groups_find(client, group) {
                    if self.groups.val_at(gidx).completed < stamp {
                        let mut at: usize = 0;
                        let def_len = self.groups.val_at(gidx).deferred.len();
                        while at < def_len && self.groups.val_at(gidx).deferred[at].0 <= stamp
                            invariant
                                self.inv(),
                                work == orig_work,
                                self.ghost_held@ == old(self).ghost_held@,
                                self.ghost_priv@ == old(self).ghost_priv@,
                                self.ghost_commit@ == old(self).ghost_commit@,
                                self.owners == old(self).owners,
                                self.blocks@ == old(self).blocks@,
                                deferred_item_wf(
                                    old(self).owners.vals_spec(),
                                    old(self).owners.map_view(),
                                    old(self).blocks@,
                                    orig_work,
                                ),
                                forall|b: BlockId| #[trigger] held_at(old(self).ghost_held@, b) >= deferred_refs(work, b),
                                forall|b: BlockId| #[trigger] held_at(old(self).ghost_priv@, b) + deferred_refs(work, b)
                                    <= held_at(old(self).ghost_held@, b),
                                forall|b: BlockId| #[trigger] held_at(old(self).ghost_commit@, b) >= deferred_commit_refs(work, b),
                                forall|b: BlockId| #[trigger] held_at(old(self).ghost_commit@, b) + deferred_refs(work, b)
                                    <= held_at(old(self).ghost_held@, b) + deferred_commit_refs(work, b),
                                keeps_outputs(*old(self), *self),
                                self.now == old(self).now,
                                self.regions@ == old(self).regions@,
                                self.groups == old(self).groups,
                                after@.len() < after_in@.len(),
                                gidx < self.groups.keys_spec().len(),
                                self.groups.vals_spec().len() == self.groups.keys_spec().len(),
                                def_len == self.groups.vals_spec()[gidx as int].deferred@.len(),
                                0 <= at <= def_len,
                            decreases def_len - at,
                        {
                            at = at + 1;
                        }
                        let work_set = match work {
                            Deferred::Commit {
                                queue,
                                request,
                                owner,
                                class,
                                at,
                                block,
                                key,
                                tokens,
                                ..
                            } => Deferred::Commit {
                                queue,
                                request,
                                owner,
                                class,
                                at,
                                block,
                                key,
                                tokens,
                                rest: after,
                            },
                            Deferred::Lend {
                                queue,
                                request,
                                owner,
                                lease,
                                ..
                            } => Deferred::Lend {
                                queue,
                                request,
                                owner,
                                lease,
                                rest: after,
                            },
                            Deferred::Finish {
                                queue,
                                request,
                                copy,
                                ok,
                                ..
                            } => Deferred::Finish {
                                queue,
                                request,
                                copy,
                                ok,
                                rest: after,
                            },
                            Deferred::Replicate {
                                queue,
                                request,
                                owner,
                                class,
                                at,
                                block,
                                from,
                                to,
                                ..
                            } => Deferred::Replicate {
                                queue,
                                request,
                                owner,
                                class,
                                at,
                                block,
                                from,
                                to,
                                rest: after,
                            },
                            Deferred::Release { blocks } => Deferred::Release { blocks },
                        };
                        let ghost pre_groups = self.groups.vals_spec();
                        let ghost pre_def = self.groups.vals_spec()[gidx as int].deferred@;
                        let ghost pre_gh = self.ghost_held@;
                        let ghost pre_gc = self.ghost_commit@;
                        let mut grp = Group::new(0, 0, Vec::new());
                        self.groups.swap_val(gidx, &mut grp);
                        let ghost w_weight = deferred_work_weight(work_set);
                        let ghost ins_work = work_set;
                        grp.deferred.insert(at, (stamp, work_set));
                        let ghost new_grp = grp;
                        self.groups.swap_val(gidx, &mut grp);
                        proof {
                            self.ghost_held = Ghost(held_map_sub(pre_gh, |b: BlockId| deferred_refs(orig_work, b)));
                            self.ghost_commit = Ghost(held_map_sub(pre_gc, |b: BlockId| deferred_commit_refs(orig_work, b)));
                            assert(self.groups.vals_spec() =~= pre_groups.update(gidx as int, new_grp));
                            lemma_immutable_partners_wf_frame(self.regions@, self.regions@, pre_groups, self.groups.vals_spec());
                            assert(new_grp.deferred@ =~= pre_def.insert(at as int, (stamp, ins_work)));
                            lemma_deferred_list_weight_insert(pre_def, at as int, (stamp, ins_work));
                            assert(deferred_list_weight(new_grp.deferred@)
                                == deferred_list_weight(pre_def) + w_weight);
                            lemma_groups_weight_update(pre_groups, gidx as int, new_grp);
                            assert(w_weight <= after_in@.len());
                            assert(groups_deferred_weight(self.groups.vals_spec())
                                == groups_deferred_weight(old(self).groups.vals_spec()) + w_weight);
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
                                    pre_groups,
                                    self.holds.vals_spec(),
                                    self.borrows.vals_spec(),
                                    self.placing.vals_spec(),
                                    self.copies.vals_spec(),
                                    self.imported_sources.vals_spec(),
                                    b,
                                ));
                                assert(deferred_refs(ins_work, b) == deferred_refs(orig_work, b));
                                assert(held_at(pre_gh, b) >= deferred_refs(orig_work, b));
                                lemma_seq_sum_insert(pre_def, at as int, (stamp, ins_work), f_deferred_pair_refs(b));
                                lemma_seq_sum_update(pre_groups, gidx as int, new_grp, f_group_refs(b));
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
                                        self.cache.vals_spec(),
                                        self.owners.vals_spec(),
                                        pre_groups,
                                        self.holds.vals_spec(),
                                        self.copies.vals_spec(),
                                        self.imported_sources.vals_spec(),
                                        pre_gh,
                                        self.ghost_priv@,
                                        pre_gc,
                                        b,
                                    ));
                                    assert(held_at(old(self).ghost_priv@, b) + deferred_refs(work, b)
                                        <= held_at(old(self).ghost_held@, b));
                                    assert(held_at(old(self).ghost_commit@, b) >= deferred_commit_refs(work, b));
                                    assert(held_at(old(self).ghost_commit@, b) + deferred_refs(work, b)
                                        <= held_at(old(self).ghost_held@, b) + deferred_commit_refs(work, b));
                                    assert(deferred_refs(ins_work, b) == deferred_refs(orig_work, b));
                                    assert(deferred_commit_refs(ins_work, b) == deferred_commit_refs(orig_work, b));
                                    lemma_seq_sum_insert(pre_def, at as int, (stamp, ins_work), f_deferred_pair_commit_refs(b));
                                    lemma_seq_sum_update(pre_groups, gidx as int, new_grp, f_group_commit_refs(b));
                                };
                            };
                            assert(deferred_commits_wf(
                                self.groups.vals_spec(),
                                self.owners.vals_spec(),
                                self.owners.map_view(),
                                self.blocks@,
                            )) by {
                                assert(orig_work == work);
                                assert(self.owners == old(self).owners && self.blocks@ == old(self).blocks@);
                                assert(deferred_item_wf(
                                    self.owners.vals_spec(),
                                    self.owners.map_view(),
                                    self.blocks@,
                                    orig_work,
                                ));
                                match orig_work {
                                    Deferred::Commit { .. } => {
                                        assert(ins_work is Commit);
                                    }
                                    _ => {}
                                }
                                assert(deferred_item_wf(
                                    self.owners.vals_spec(),
                                    self.owners.map_view(),
                                    self.blocks@,
                                    ins_work,
                                ));
                                assert forall|gi2: int, di2: int|
                                    0 <= gi2 < self.groups.vals_spec().len()
                                        && 0 <= di2 < (#[trigger] self.groups.vals_spec()[gi2]).deferred@.len()
                                implies deferred_item_wf(
                                    self.owners.vals_spec(),
                                    self.owners.map_view(),
                                    self.blocks@,
                                    (#[trigger] self.groups.vals_spec()[gi2].deferred@[di2]).1,
                                ) by {
                                    if gi2 == gidx as int {
                                        if di2 < at as int {
                                            assert(new_grp.deferred@[di2] == pre_def[di2]);
                                        } else if di2 == at as int {
                                            assert(new_grp.deferred@[di2].1 == ins_work);
                                        } else {
                                            assert(new_grp.deferred@[di2] == pre_def[di2 - 1]);
                                        }
                                    } else {
                                        assert(self.groups.vals_spec()[gi2] == pre_groups[gi2]);
                                    }
                                };
                            };
                            assert(memories_indices_wf(self.groups.vals_spec(), self.regions@)) by {
                                assert forall|gi2: int| 0 <= gi2 < self.groups.vals_spec().len() implies
                                    (#[trigger] self.groups.vals_spec()[gi2]).memory < 64
                                by {
                                    if gi2 == gidx as int {
                                        assert(self.groups.vals_spec()[gi2].memory == pre_groups[gi2].memory);
                                    } else {
                                        assert(self.groups.vals_spec()[gi2] == pre_groups[gi2]);
                                    }
                                };
                            };
                        }
                        return;
                    }
                }
            }
        }
        // Every stamp is reached: clear `rest` on `work` before running `effect`
        // so that if `Replicate` waits again its weight is 1.
        let cleared = match work {
            Deferred::Replicate {
                queue,
                request,
                owner,
                class,
                at,
                block,
                from,
                to,
                ..
            } => Deferred::Replicate {
                queue,
                request,
                owner,
                class,
                at,
                block,
                from,
                to,
                rest: Vec::new(),
            },
            other => other,
        };
        proof {
            assert forall|b: BlockId|
                deferred_refs(cleared, b) == deferred_refs(work, b)
                    && deferred_commit_refs(cleared, b) == deferred_commit_refs(work, b)
            by {};
            assert(deferred_item_wf(
                self.owners.vals_spec(),
                self.owners.map_view(),
                self.blocks@,
                cleared,
            ));
        }
        let ghost pre_eff = *self;
        if let Some(waits) = self.effect(client, cleared) {
            let ghost mid_eff = *self;
            self.wait(client, waits);
            proof {
                assert(keeps_pending_commits(pre_eff, *self)) by {
                    assert(keeps_pending_commits(pre_eff, mid_eff));
                    assert(keeps_pending_commits(mid_eff, *self));
                };
            }
        }
    }

    /// Queues a crossing that is due and waits for a copy to end, under stamp 0 of the group
    /// it copies to. Consumes `deferred_refs(work, _)` from `ghost_held`.
    fn wait(&mut self, client: ClientId, work: Deferred)
        requires
            old(self).inv(),
            deferred_work_weight(work) == 1,
            deferred_item_wf(
                old(self).owners.vals_spec(),
                old(self).owners.map_view(),
                old(self).blocks@,
                work,
            ),
            forall|b: BlockId| #[trigger] held_at(old(self).ghost_held@, b) >= deferred_refs(work, b),
            forall|b: BlockId| #[trigger] held_at(old(self).ghost_priv@, b) + deferred_refs(work, b)
                <= held_at(old(self).ghost_held@, b),
            forall|b: BlockId| #[trigger] held_at(old(self).ghost_commit@, b) >= deferred_commit_refs(work, b),
            forall|b: BlockId| #[trigger] held_at(old(self).ghost_commit@, b) + deferred_refs(work, b)
                <= held_at(old(self).ghost_held@, b) + deferred_commit_refs(work, b),
        ensures
            final(self).inv(),
            forall|b: BlockId| #[trigger] held_at(final(self).ghost_held@, b) + deferred_refs(work, b)
                == held_at(old(self).ghost_held@, b),
            forall|b: BlockId| #[trigger] held_at(final(self).ghost_commit@, b) + deferred_commit_refs(work, b)
                == held_at(old(self).ghost_commit@, b),
            final(self).ghost_priv@ == old(self).ghost_priv@,
            keeps_pending_commits(*old(self), *final(self)),
            keeps_outputs(*old(self), *final(self)),
            final(self).now == old(self).now,
            final(self).regions@.len() == old(self).regions@.len(),
            groups_deferred_weight(final(self).groups.vals_spec())
                <= groups_deferred_weight(old(self).groups.vals_spec()) + 1,
    {
        let to = match &work {
            Deferred::Replicate { to, .. } => *to,
            _ => {
                self.drop_deferred(work);
                return;
            }
        };
        if let Some(gidx) = self.groups_find(client, to) {
            proof {
                self.groups.lemma_wf_facts();
            }
            let ghost pre_groups = self.groups.vals_spec();
            let ghost pre_def = self.groups.vals_spec()[gidx as int].deferred@;
            let ghost pre_gh = self.ghost_held@;
            let ghost pre_gc = self.ghost_commit@;
            let ghost ins_work = work;
            let mut grp = Group::new(0, 0, Vec::new());
            self.groups.swap_val(gidx, &mut grp);
            grp.deferred.insert(0, (0, work));
            let ghost new_grp = grp;
            self.groups.swap_val(gidx, &mut grp);
            proof {
                self.ghost_held = Ghost(held_map_sub(pre_gh, |b: BlockId| deferred_refs(ins_work, b)));
                assert(self.groups.vals_spec() =~= pre_groups.update(gidx as int, new_grp));
                lemma_immutable_partners_wf_frame(self.regions@, self.regions@, pre_groups, self.groups.vals_spec());
                assert(new_grp.deferred@ =~= pre_def.insert(0, (0u64, ins_work)));
                lemma_deferred_list_weight_insert(pre_def, 0, (0u64, ins_work));
                lemma_groups_weight_update(pre_groups, gidx as int, new_grp);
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
                        pre_groups,
                        self.holds.vals_spec(),
                        self.borrows.vals_spec(),
                        self.placing.vals_spec(),
                        self.copies.vals_spec(),
                        self.imported_sources.vals_spec(),
                        b,
                    ));
                    lemma_seq_sum_insert(pre_def, 0, (0u64, ins_work), f_deferred_pair_refs(b));
                    lemma_seq_sum_update(pre_groups, gidx as int, new_grp, f_group_refs(b));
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
                            self.cache.vals_spec(),
                            self.owners.vals_spec(),
                            pre_groups,
                            self.holds.vals_spec(),
                            self.copies.vals_spec(),
                            self.imported_sources.vals_spec(),
                            pre_gh,
                            self.ghost_priv@,
                            pre_gc,
                            b,
                        ));
                        assert(deferred_commit_refs(ins_work, b) == 0);
                        lemma_seq_sum_insert(pre_def, 0, (0u64, ins_work), f_deferred_pair_commit_refs(b));
                        lemma_seq_sum_update(pre_groups, gidx as int, new_grp, f_group_commit_refs(b));
                    };
                };
                assert(deferred_commits_wf(
                    self.groups.vals_spec(),
                    self.owners.vals_spec(),
                    self.owners.map_view(),
                    self.blocks@,
                )) by {
                    assert forall|gi2: int, di2: int|
                        0 <= gi2 < self.groups.vals_spec().len()
                            && 0 <= di2 < (#[trigger] self.groups.vals_spec()[gi2]).deferred@.len()
                    implies deferred_item_wf(
                        self.owners.vals_spec(),
                        self.owners.map_view(),
                        self.blocks@,
                        (#[trigger] self.groups.vals_spec()[gi2].deferred@[di2]).1,
                    ) by {
                        if gi2 == gidx as int {
                            if di2 == 0 {
                                assert(new_grp.deferred@[0].1 == ins_work);
                            } else {
                                assert(new_grp.deferred@[di2] == pre_def[di2 - 1]);
                            }
                        } else {
                            assert(self.groups.vals_spec()[gi2] == pre_groups[gi2]);
                        }
                    };
                };
                assert(memories_indices_wf(self.groups.vals_spec(), self.regions@)) by {
                    assert forall|gi2: int| 0 <= gi2 < self.groups.vals_spec().len() implies
                        (#[trigger] self.groups.vals_spec()[gi2]).memory < 64
                    by {
                        if gi2 == gidx as int {
                            assert(self.groups.vals_spec()[gi2].memory == pre_groups[gi2].memory);
                        } else {
                            assert(self.groups.vals_spec()[gi2] == pre_groups[gi2]);
                        }
                    };
                };
            }
        } else {
            self.drop_deferred(work);
        }
    }

    /// Records what a group's workers wrote into its `completed` word.
    pub fn advance(&mut self, client: ClientId, group: GroupId, completed: u64)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            keeps_held(*old(self), *final(self)),
            keeps_outputs(*old(self), *final(self)),
            final(self).now_spec() == old(self).now_spec(),
            final(self).num_regions_spec() == old(self).num_regions_spec(),
    {
        if let Some(gidx) = self.groups_find(client, group) {
            if completed > self.groups.val_at(gidx).completed {
                let ghost pre_groups = self.groups.vals_spec();
                let mut grp = Group::new(0, 0, Vec::new());
                self.groups.swap_val(gidx, &mut grp);
                grp.completed = completed;
                let ghost new_grp = grp;
                self.groups.swap_val(gidx, &mut grp);
                proof {
                    assert(self.groups.vals_spec() =~= pre_groups.update(gidx as int, new_grp));
                    lemma_immutable_partners_wf_frame(self.regions@, self.regions@, pre_groups, self.groups.vals_spec());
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
                            self.cache.vals_spec(),
                            self.owners.vals_spec(),
                            pre_groups,
                            self.holds.vals_spec(),
                            self.borrows.vals_spec(),
                            self.placing.vals_spec(),
                            self.copies.vals_spec(),
                            self.imported_sources.vals_spec(),
                            b,
                        ));
                        assert(self.groups.vals_spec() =~= pre_groups.update(gidx as int, new_grp));
                        lemma_seq_sum_update(pre_groups, gidx as int, new_grp, f_group_refs(b));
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
                                self.cache.vals_spec(),
                                self.owners.vals_spec(),
                                pre_groups,
                                self.holds.vals_spec(),
                                self.copies.vals_spec(),
                                self.imported_sources.vals_spec(),
                                self.ghost_held@,
                                self.ghost_priv@,
                                self.ghost_commit@,
                                b,
                            ));
                            assert(self.groups.vals_spec() =~= pre_groups.update(gidx as int, new_grp));
                            lemma_seq_sum_update(pre_groups, gidx as int, new_grp, f_group_commit_refs(b));
                        };
                    };
                    assert(deferred_commits_wf(
                        self.groups.vals_spec(),
                        self.owners.vals_spec(),
                        self.owners.map_view(),
                        self.blocks@,
                    )) by {
                        assert forall|gi2: int, di2: int|
                            0 <= gi2 < self.groups.vals_spec().len()
                                && 0 <= di2 < (#[trigger] self.groups.vals_spec()[gi2]).deferred@.len()
                        implies deferred_item_wf(
                            self.owners.vals_spec(),
                            self.owners.map_view(),
                            self.blocks@,
                            (#[trigger] self.groups.vals_spec()[gi2].deferred@[di2]).1,
                        ) by {
                            assert(self.groups.vals_spec()[gi2].deferred@ == pre_groups[gi2].deferred@);
                        };
                    };
                    assert(memories_indices_wf(self.groups.vals_spec(), self.regions@)) by {
                        assert forall|gi2: int| 0 <= gi2 < self.groups.vals_spec().len() implies
                            (#[trigger] self.groups.vals_spec()[gi2]).memory < 64
                        by {
                            assert(self.groups.vals_spec()[gi2].memory == pre_groups[gi2].memory);
                        };
                    };
                }
                self.settle();
            }
            // Every ledger learns the group's word, raised or read again: bytes whose readers it
            // reaches return, among them those of the blocks the work just done gave up.
            self.advance_ledgers(client, group, completed);
        }
    }

    /// Does the deferred work whose stamps are reached, until none is left
    /// that can go on: work that ends a copy lets a waiting crossing start. The pages the input
    /// gave up that no step reads any more then return to their allocators
    /// ([`Self::return_due`]).
    pub(crate) fn settle(&mut self)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            held_eq(final(self).ghost_held@, old(self).ghost_held@),
            held_eq(final(self).ghost_priv@, old(self).ghost_priv@),
            held_eq(final(self).ghost_commit@, old(self).ghost_commit@),
            keeps_outputs(*old(self), *final(self)),
            final(self).now == old(self).now,
            final(self).regions@.len() == old(self).regions@.len(),
    {
        self.settle_loop();
        self.return_due();
    }

    fn settle_loop(&mut self)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            held_eq(final(self).ghost_held@, old(self).ghost_held@),
            held_eq(final(self).ghost_priv@, old(self).ghost_priv@),
            held_eq(final(self).ghost_commit@, old(self).ghost_commit@),
            keeps_outputs(*old(self), *final(self)),
            final(self).now == old(self).now,
            final(self).regions@.len() == old(self).regions@.len(),
    {
        let ghost orig_gh = self.ghost_held@;
        let ghost orig_gp = self.ghost_priv@;
        let ghost orig_gc = self.ghost_commit@;
        let mut keep_going = true;
        while keep_going
            invariant
                self.inv(),
                held_eq(self.ghost_held@, orig_gh),
                held_eq(self.ghost_priv@, orig_gp),
                held_eq(self.ghost_commit@, orig_gc),
                keeps_outputs(*old(self), *self),
                self.now == old(self).now,
                self.regions@.len() == old(self).regions@.len(),
            decreases groups_deferred_weight(self.groups.vals_spec()), if keep_going { 1int } else { 0int },
        {
            let ghost start_weight = groups_deferred_weight(self.groups.vals_spec());
            let ghost n_groups = self.groups.keys_spec().len();
            proof {
                assert forall|b: BlockId| #[trigger] held_at(orig_gp, b) <= held_at(orig_gh, b)
                by {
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
                        b,
                    ));
                };
                assert forall|b: BlockId| #[trigger] held_at(orig_gc, b) <= held_at(orig_gh, b)
                by {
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
                        b,
                    ));
                };
            }
            let mut due: FifoQueue<(ClientId, Deferred)> = FifoQueue::new();
            let mut gi: usize = 0;
            while gi < self.groups.len()
                invariant
                    self.inv(),
                    due.wf(),
                    keeps_outputs(*old(self), *self),
                    self.now == old(self).now,
                    self.regions@.len() == old(self).regions@.len(),
                    self.groups.keys_spec().len() == n_groups,
                    0 <= gi <= n_groups,
                    groups_deferred_weight(self.groups.vals_spec()) + due_list_weight(due.view()) == start_weight,
                    held_eq(self.ghost_priv@, orig_gp),
                    forall|b: BlockId| #[trigger] held_at(orig_gp, b) <= held_at(orig_gh, b),
                    forall|b: BlockId| #[trigger] held_at(orig_gc, b) <= held_at(orig_gh, b),
                    forall|b: BlockId| #[trigger] held_at(self.ghost_held@, b)
                        == held_at(orig_gh, b) + seq_sum(due.view(), f_due_pair_refs(b)),
                    forall|b: BlockId| #[trigger] held_at(self.ghost_commit@, b)
                        == held_at(orig_gc, b) + seq_sum(due.view(), f_due_pair_commit_refs(b)),
                    forall|k: int| 0 <= k < due.view().len() ==> deferred_item_wf(
                        self.owners.vals_spec(),
                        self.owners.map_view(),
                        self.blocks@,
                        (#[trigger] due.view()[k]).1,
                    ),
                decreases n_groups - gi,
            {
                let client = self.groups.key_at(gi).0;
                let completed = self.groups.val_at(gi).completed;
                while self.groups.val_at(gi).deferred.len() > 0
                    && self.groups.val_at(gi).deferred[0].0 <= completed
                    invariant
                        self.inv(),
                        due.wf(),
                        keeps_outputs(*old(self), *self),
                        self.now == old(self).now,
                        self.regions@.len() == old(self).regions@.len(),
                        self.groups.keys_spec().len() == n_groups,
                        self.groups.vals_spec().len() == n_groups,
                        gi < n_groups,
                        groups_deferred_weight(self.groups.vals_spec()) + due_list_weight(due.view()) == start_weight,
                        held_eq(self.ghost_priv@, orig_gp),
                        forall|b: BlockId| #[trigger] held_at(orig_gp, b) <= held_at(orig_gh, b),
                        forall|b: BlockId| #[trigger] held_at(orig_gc, b) <= held_at(orig_gh, b),
                        forall|b: BlockId| #[trigger] held_at(self.ghost_held@, b)
                            == held_at(orig_gh, b) + seq_sum(due.view(), f_due_pair_refs(b)),
                        forall|b: BlockId| #[trigger] held_at(self.ghost_commit@, b)
                            == held_at(orig_gc, b) + seq_sum(due.view(), f_due_pair_commit_refs(b)),
                        forall|k: int| 0 <= k < due.view().len() ==> deferred_item_wf(
                            self.owners.vals_spec(),
                            self.owners.map_view(),
                            self.blocks@,
                            (#[trigger] due.view()[k]).1,
                        ),
                    decreases self.groups.vals_spec()[gi as int].deferred@.len(),
                {
                    let ghost pre_groups = self.groups.vals_spec();
                    let ghost pre_def = self.groups.vals_spec()[gi as int].deferred@;
                    let ghost pre_due = due.view();
                    let ghost pre_gh = self.ghost_held@;
                    let ghost pre_gc = self.ghost_commit@;
                    let mut grp = Group::new(0, 0, Vec::new());
                    self.groups.swap_val(gi, &mut grp);
                    let popped = grp.deferred.remove(0);
                    let ghost new_grp = grp;
                    self.groups.swap_val(gi, &mut grp);
                    let ghost pop_w = popped.1;
                    due.push_back((client, popped.1));
                    proof {
                        self.ghost_held = Ghost(held_map_add(pre_gh, |b: BlockId| deferred_refs(pop_w, b)));
                        self.ghost_commit = Ghost(held_map_add(pre_gc, |b: BlockId| deferred_commit_refs(pop_w, b)));
                        assert(self.groups.vals_spec() =~= pre_groups.update(gi as int, new_grp));
                        lemma_immutable_partners_wf_frame(self.regions@, self.regions@, pre_groups, self.groups.vals_spec());
                        assert(new_grp.deferred@ =~= pre_def.remove(0));
                        lemma_deferred_list_weight_remove(pre_def, 0);
                        lemma_groups_weight_update(pre_groups, gi as int, new_grp);
                        assert(due.view().drop_last() =~= pre_due);
                        assert(due.view().last().1 == pop_w);
                        assert(deferred_item_wf(
                            self.owners.vals_spec(),
                            self.owners.map_view(),
                            self.blocks@,
                            pop_w,
                        )) by {
                            assert(pre_groups[gi as int].deferred@[0].1 == pop_w);
                        };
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
                                pre_groups,
                                self.holds.vals_spec(),
                                self.borrows.vals_spec(),
                                self.placing.vals_spec(),
                                self.copies.vals_spec(),
                                self.imported_sources.vals_spec(),
                                b,
                            ));
                            lemma_seq_sum_remove(pre_def, 0, f_deferred_pair_refs(b));
                            lemma_seq_sum_update(pre_groups, gi as int, new_grp, f_group_refs(b));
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
                                    self.cache.vals_spec(),
                                    self.owners.vals_spec(),
                                    pre_groups,
                                    self.holds.vals_spec(),
                                    self.copies.vals_spec(),
                                    self.imported_sources.vals_spec(),
                                    pre_gh,
                                    self.ghost_priv@,
                                    pre_gc,
                                    b,
                                ));
                                lemma_seq_sum_remove(pre_def, 0, f_deferred_pair_commit_refs(b));
                                lemma_seq_sum_update(pre_groups, gi as int, new_grp, f_group_commit_refs(b));
                            };
                        };
                        assert(deferred_commits_wf(
                            self.groups.vals_spec(),
                            self.owners.vals_spec(),
                            self.owners.map_view(),
                            self.blocks@,
                        )) by {
                            assert forall|gi2: int, di2: int|
                                0 <= gi2 < self.groups.vals_spec().len()
                                    && 0 <= di2 < (#[trigger] self.groups.vals_spec()[gi2]).deferred@.len()
                            implies deferred_item_wf(
                                self.owners.vals_spec(),
                                self.owners.map_view(),
                                self.blocks@,
                                (#[trigger] self.groups.vals_spec()[gi2].deferred@[di2]).1,
                            ) by {
                                if gi2 == gi as int {
                                    assert(new_grp.deferred@[di2] == pre_def[di2 + 1]);
                                } else {
                                    assert(self.groups.vals_spec()[gi2] == pre_groups[gi2]);
                                }
                            };
                        };
                        assert(memories_indices_wf(self.groups.vals_spec(), self.regions@)) by {
                            assert forall|gi2: int| 0 <= gi2 < self.groups.vals_spec().len() implies
                                (#[trigger] self.groups.vals_spec()[gi2]).memory < 64
                            by {
                                if gi2 == gi as int {
                                    assert(self.groups.vals_spec()[gi2].memory == pre_groups[gi2].memory);
                                } else {
                                    assert(self.groups.vals_spec()[gi2] == pre_groups[gi2]);
                                }
                            };
                        };
                        assert forall|b: BlockId| #[trigger] held_at(self.ghost_held@, b)
                            == held_at(orig_gh, b) + seq_sum(due.view(), f_due_pair_refs(b))
                        by {
                            lemma_seq_sum_push(pre_due, (client, pop_w), f_due_pair_refs(b));
                        };
                        assert forall|b: BlockId| #[trigger] held_at(self.ghost_commit@, b)
                            == held_at(orig_gc, b) + seq_sum(due.view(), f_due_pair_commit_refs(b))
                        by {
                            lemma_seq_sum_push(pre_due, (client, pop_w), f_due_pair_commit_refs(b));
                        };
                    }
                }
                gi = gi + 1;
            }

            let mut progress = false;
            while due.len() > 0
                invariant
                    self.inv(),
                    due.wf(),
                    keeps_outputs(*old(self), *self),
                    self.now == old(self).now,
                    self.regions@.len() == old(self).regions@.len(),
                    groups_deferred_weight(self.groups.vals_spec()) + due_list_weight(due.view()) <= start_weight,
                    progress ==> groups_deferred_weight(self.groups.vals_spec()) + due_list_weight(due.view()) < start_weight,
                    held_eq(self.ghost_priv@, orig_gp),
                    forall|b: BlockId| #[trigger] held_at(orig_gp, b) <= held_at(orig_gh, b),
                    forall|b: BlockId| #[trigger] held_at(orig_gc, b) <= held_at(orig_gh, b),
                    forall|b: BlockId| #[trigger] held_at(self.ghost_held@, b)
                        == held_at(orig_gh, b) + seq_sum(due.view(), f_due_pair_refs(b)),
                    forall|b: BlockId| #[trigger] held_at(self.ghost_commit@, b)
                        == held_at(orig_gc, b) + seq_sum(due.view(), f_due_pair_commit_refs(b)),
                    forall|k: int| 0 <= k < due.view().len() ==> deferred_item_wf(
                        self.owners.vals_spec(),
                        self.owners.map_view(),
                        self.blocks@,
                        (#[trigger] due.view()[k]).1,
                    ),
                decreases due.view().len(),
            {
                let ghost pre_due = due.view();
                let ghost pre_w = groups_deferred_weight(self.groups.vals_spec());
                if let Some((client, work)) = due.pop_front() {
                    proof {
                        assert(due.view() =~= pre_due.remove(0));
                        lemma_due_list_weight_remove_zero(pre_due);
                        assert(pre_due[0].1 == work);
                        assert(deferred_item_wf(
                            self.owners.vals_spec(),
                            self.owners.map_view(),
                            self.blocks@,
                            work,
                        ));
                        assert forall|k: int| 0 <= k < due.view().len() implies deferred_item_wf(
                            self.owners.vals_spec(),
                            self.owners.map_view(),
                            self.blocks@,
                            (#[trigger] due.view()[k]).1,
                        ) by {
                            assert(due.view()[k] == pre_due[k + 1]);
                        };
                        assert forall|b: BlockId| #[trigger] held_at(self.ghost_held@, b)
                            == held_at(orig_gh, b) + seq_sum(due.view(), f_due_pair_refs(b)) + deferred_refs(work, b)
                        by {
                            lemma_seq_sum_remove(pre_due, 0, f_due_pair_refs(b));
                        };
                        assert forall|b: BlockId| #[trigger] held_at(self.ghost_commit@, b)
                            == held_at(orig_gc, b) + seq_sum(due.view(), f_due_pair_commit_refs(b))
                                + deferred_commit_refs(work, b)
                        by {
                            lemma_seq_sum_remove(pre_due, 0, f_due_pair_commit_refs(b));
                        };
                        assert forall|b: BlockId|
                            seq_sum(due.view(), f_due_pair_commit_refs(b)) <= seq_sum(due.view(), f_due_pair_refs(b))
                        by {
                            crate::collections::lemma_seq_sum_le(
                                due.view(),
                                f_due_pair_commit_refs(b),
                                f_due_pair_refs(b),
                            );
                        };
                    }
                    let rest: Stamps = match &work {
                        Deferred::Commit { rest, .. }
                        | Deferred::Lend { rest, .. }
                        | Deferred::Finish { rest, .. }
                        | Deferred::Replicate { rest, .. } => crate::collections::copy_vec(rest),
                        Deferred::Release { .. } => Vec::new(),
                    };
                    let ghost before_step = *self;
                    if rest.len() > 0 {
                        // The stamp of one group is reached: on to the next.
                        self.defer(client, rest, work);
                        progress = true;
                    } else {
                        match self.effect(client, work) {
                            Some(waits) => {
                                let ghost mid_step = *self;
                                self.wait(client, waits);
                                proof {
                                    assert(keeps_pending_commits(before_step, *self)) by {
                                        assert(keeps_pending_commits(before_step, mid_step));
                                        assert(keeps_pending_commits(mid_step, *self));
                                    };
                                }
                            }
                            None => {
                                progress = true;
                            }
                        }
                    }
                    proof {
                        assert forall|k: int| 0 <= k < due.view().len() implies deferred_item_wf(
                            self.owners.vals_spec(),
                            self.owners.map_view(),
                            self.blocks@,
                            (#[trigger] due.view()[k]).1,
                        ) by {
                            let dk = due.view()[k].1;
                            assert(deferred_item_wf(
                                before_step.owners.vals_spec(),
                                before_step.owners.map_view(),
                                before_step.blocks@,
                                dk,
                            ));
                            match dk {
                                Deferred::Commit { block: bk, .. } => {
                                    lemma_seq_sum_at(due.view(), k, f_due_pair_commit_refs(bk));
                                    assert(held_at(self.ghost_commit@, bk) >= 1);
                                }
                                _ => {}
                            }
                        };
                    }
                }
            }
            keep_going = progress;
        }
    }

    /// Deferred work takes effect: every stamp it waited for is reached.
    /// Returns a crossing that cannot start yet (with `rest` empty, weight 1, keeping its ref).
    #[allow(unused_variables)]
    fn effect(&mut self, client: ClientId, work: Deferred) -> (res: Option<Deferred>)
        requires
            old(self).inv(),
            deferred_item_wf(
                old(self).owners.vals_spec(),
                old(self).owners.map_view(),
                old(self).blocks@,
                work,
            ),
            forall|b: BlockId| #[trigger] held_at(old(self).ghost_held@, b) >= deferred_refs(work, b),
            forall|b: BlockId| #[trigger] held_at(old(self).ghost_priv@, b) + deferred_refs(work, b)
                <= held_at(old(self).ghost_held@, b),
            forall|b: BlockId| #[trigger] held_at(old(self).ghost_commit@, b) >= deferred_commit_refs(work, b),
            forall|b: BlockId| #[trigger] held_at(old(self).ghost_commit@, b) + deferred_refs(work, b)
                <= held_at(old(self).ghost_held@, b) + deferred_commit_refs(work, b),
        ensures
            final(self).inv(),
            forall|b: BlockId| #[trigger] held_at(final(self).ghost_held@, b) + deferred_refs(work, b)
                == held_at(old(self).ghost_held@, b)
                    + match res { Some(w) => deferred_refs(w, b), None => 0nat },
            forall|b: BlockId| #[trigger] held_at(final(self).ghost_commit@, b) + deferred_commit_refs(work, b)
                == held_at(old(self).ghost_commit@, b),
            held_eq(final(self).ghost_priv@, old(self).ghost_priv@),
            keeps_pending_commits(*old(self), *final(self)),
            keeps_outputs(*old(self), *final(self)),
            final(self).now == old(self).now,
            final(self).regions@.len() == old(self).regions@.len(),
            final(self).groups == old(self).groups,
            match res {
                Some(w) => deferred_work_weight(w) == 1
                    && (forall|b: BlockId| deferred_commit_refs(w, b) == 0)
                    && deferred_item_wf(
                        final(self).owners.vals_spec(),
                        final(self).owners.map_view(),
                        final(self).blocks@,
                        w,
                    ),
                None => true,
            },
    {
        let ghost pre_gh = self.ghost_held@;
        let ghost pre_gp = self.ghost_priv@;
        let ghost pre_gc = self.ghost_commit@;
        match work {
            Deferred::Release { blocks } => {
                let mut i: usize = 0;
                while i < blocks.len()
                    invariant
                        self.inv(),
                        keeps_pending_commits(*old(self), *self),
                        keeps_outputs(*old(self), *self),
                        self.now == old(self).now,
                        self.regions@.len() == old(self).regions@.len(),
                        self.groups == old(self).groups,
                        self.ghost_priv@ == pre_gp,
                        self.ghost_commit@ == pre_gc,
                        0 <= i <= blocks@.len(),
                        forall|b: BlockId| #[trigger] held_at(self.ghost_held@, b)
                            + bid_seq_count(blocks@.subrange(0, i as int), b)
                            == held_at(pre_gh, b),
                        forall|b: BlockId| #[trigger] held_at(pre_gh, b) >= bid_seq_count(blocks@, b),
                        forall|b: BlockId| #[trigger] held_at(pre_gp, b) + bid_seq_count(blocks@, b)
                            <= held_at(pre_gh, b),
                        forall|b: BlockId| #[trigger] held_at(pre_gc, b) + bid_seq_count(blocks@, b)
                            <= held_at(pre_gh, b),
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
                            == held_at(pre_gh, b)
                        by {
                            lemma_seq_sum_push(blocks@.subrange(0, i as int), blocks@[i as int], f_bid_count(b));
                        };
                    }
                    i = i + 1;
                }
                proof {
                    assert(blocks@.subrange(0, blocks@.len() as int) =~= blocks@);
                }
                None
            }
            Deferred::Commit {
                queue,
                request,
                owner,
                class,
                at,
                block,
                key,
                tokens,
                ..
            } => {
                let completion = self.share(queue.0, owner, class, at, block, key, tokens);
                self.complete(queue, request, completion);
                None
            }
            Deferred::Finish {
                queue,
                request,
                copy,
                ok,
                ..
            } => {
                let completion = self.finished(queue, copy, ok);
                self.complete(queue, request, completion);
                None
            }
            Deferred::Lend {
                queue,
                request,
                owner,
                lease,
                ..
            } => {
                self.lent(queue, request, owner, lease);
                None
            }
            Deferred::Replicate {
                queue,
                request,
                owner,
                class,
                at,
                block,
                from,
                to,
                ..
            } => {
                let clean = Deferred::Replicate {
                    queue,
                    request,
                    owner,
                    class,
                    at,
                    block,
                    from,
                    to,
                    rest: Vec::new(),
                };
                self.cross(clean)
            }
        }
    }

    /// A commit takes effect: the private block becomes shared under its key.
    /// Consumes the commit's 1 reference to `block` from `ghost_held` and 1 token from `ghost_commit`.
    #[verifier::spinoff_prover]
    #[allow(clippy::too_many_arguments)]
    fn share(
        &mut self,
        client: ClientId,
        owner: OwnerId,
        class: u8,
        at: u32,
        block: BlockId,
        key: Key,
        tokens: u16,
    ) -> Completion
        requires
            old(self).inv(),
            held_at(old(self).ghost_held@, block) >= 1,
            held_at(old(self).ghost_commit@, block) >= 1,
            (block as int) < old(self).blocks@.len(),
            old(self).blocks@[block as int].is_some(),
            old(self).blocks@[block as int].unwrap().valid.nonempty_spec(),
            old(self).blocks@[block as int].unwrap().has_storage_spec(),
            owner_priv_at_ok(
                old(self).owners.vals_spec(),
                old(self).owners.map_view(),
                client,
                owner,
                class,
                at,
                block,
            ),
        ensures
            final(self).inv(),
            held_eq(final(self).ghost_held@, held_dec(old(self).ghost_held@, block, 1)),
            held_eq(final(self).ghost_commit@, held_dec(old(self).ghost_commit@, block, 1)),
            final(self).ghost_priv@ == old(self).ghost_priv@,
            keeps_pending_commits(*old(self), *final(self)),
            keeps_outputs(*old(self), *final(self)),
            final(self).now == old(self).now,
            final(self).regions@.len() == old(self).regions@.len(),
            final(self).groups == old(self).groups,
    {
        let region = self.block_region(block);
        let found_cache = self.cache_find(&key);
        let cached = match found_cache {
            Some(cidx0) => {
                self.cache.val_at(cidx0).class != class
                    || self.entry_copy_in_at(cidx0, region).is_some()
            }
            None => false,
        };
        proof {
            if !cached {
                if let Some(cidx0) = found_cache {
                    assert(forall|d: int|
                        0 <= d < old(self).cache.vals_spec()[cidx0 as int].device@.len()
                            ==> old(self).block_region_spec((#[trigger] old(self).cache.vals_spec()[cidx0 as int].device@[d]).0) != region);
                }
            }
        }
        // The commit's reference passes to the entry, or is let go.
        self.disown_block(block);
        // R4: a key that is cached keeps its block; this one stays private, its bytes as final
        // as the cached block's: it is marked committed, so that its owner's committed positions
        // are read by position (`Request::Owners`, a running owner's import, `Request::Take`).
        if cached {
            proof {
                let ghost pre_gc = self.ghost_commit@;
                assert(block_roles_ok_fields(
                    self.cache.vals_spec(),
                    self.owners.vals_spec(),
                    self.groups.vals_spec(),
                    self.holds.vals_spec(),
                    self.copies.vals_spec(),
                    self.imported_sources.vals_spec(),
                    self.ghost_held@,
                    self.ghost_priv@,
                    pre_gc,
                    block,
                ));
                self.ghost_commit = Ghost(held_dec(pre_gc, block, 1));
                lemma_roles_ok_drop_ghost_commit(
                    self.cache.vals_spec(),
                    self.owners.vals_spec(),
                    self.groups.vals_spec(),
                    self.holds.vals_spec(),
                    self.copies.vals_spec(),
                    self.imported_sources.vals_spec(),
                    self.ghost_held@,
                    self.ghost_priv@,
                    pre_gc,
                    block,
                );
            }
            self.set_block_committed(block);
            self.reclaim(block);
            return Completion::Duplicate;
        }
        let maker = self.made_by(client);
        let cidx = self.cache_ensure(key, class, tokens);
        proof {
            assert forall|d: int|
                0 <= d < self.cache.vals_spec()[cidx as int].device@.len()
            implies {
                let ob = (#[trigger] self.cache.vals_spec()[cidx as int].device@[d]).0;
                self.blocks@[ob as int].unwrap().region_spec()
                    != self.blocks@[block as int].unwrap().region_spec()
            } by {
                if old(self).cache.dom_spec().contains(key) {
                    let cidx0 = found_cache.unwrap();
                    self.cache.lemma_wf_facts();
                    old(self).cache.lemma_wf_facts();
                    assert(self.cache.keys_spec() == old(self).cache.keys_spec());
                    assert(self.cache.vals_spec() == old(self).cache.vals_spec());
                    assert(self.cache.keys_spec()[cidx as int] == key);
                    assert(self.cache.keys_spec()[cidx0 as int] == key);
                    assert(cidx == cidx0);
                    assert(self.cache.vals_spec()[cidx as int] == old(self).cache.vals_spec()[cidx0 as int]);
                    let ob = self.cache.vals_spec()[cidx as int].device@[d].0;
                    assert(old(self).cache.vals_spec()[cidx0 as int].device@[d].0 == ob);
                    assert((ob as int) < old(self).blocks@.len() && old(self).blocks@[ob as int].is_some());
                    assert(old(self).block_region_spec(ob) != region);
                    assert(old(self).block_region_spec(ob) == old(self).blocks@[ob as int].unwrap().region_spec());
                    assert(self.blocks@[ob as int].unwrap().runs@ == old(self).blocks@[ob as int].unwrap().runs@);
                    assert(self.blocks@[ob as int].unwrap().paged == old(self).blocks@[ob as int].unwrap().paged);
                    assert(self.blocks@[ob as int].unwrap().region_spec()
                        == old(self).blocks@[ob as int].unwrap().region_spec());
                    assert(self.blocks@[block as int].unwrap().region_spec() == region);
                }
            };
        }
        // R6: the owner keeps a pin only if its table still holds the block at the position.
        let mut match_oidx: Option<usize> = None;
        if let Some(oidx) = self.owners_find(client, owner) {
            proof {
                self.owners.lemma_map_view_at(oidx as int);
            }
            if (class as usize) < self.owners.val_at(oidx).tables.len() {
                if let Some(Held::Private(other)) =
                    table_get(self.owners.val_at(oidx).tables[class as usize].as_slice(), at)
                {
                    if other == block {
                        match_oidx = Some(oidx);
                    }
                }
            }
        }
        if match_oidx.is_some() {
            self.disown_block(block);
        }
        self.share_commit_swap(client, owner, class, at, block, cidx, maker, match_oidx);
        self.set_block_cached(block, Some(key));
        // Non-trial commits in dual-arena mode (`[rw, ro]`) publish asynchronously into the
        // immutable partner arena via `Move`, leaving trial blocks isolated in `arena_rw`.
        if maker.is_none() {
            self.publish_block_if_dual(owner, class, at, block);
        }
        Completion::Committed
    }

    /// Atomically transitions `block` from waiting-commit private to device-cached shared in
    /// `self.cache[cidx]` and (when `match_oidx` is `Some`) in `(client, owner)`'s `class` table.
    #[verifier::spinoff_prover]
    #[allow(clippy::too_many_arguments, unused_variables)]
    fn share_commit_swap(
        &mut self,
        client: ClientId,
        owner: OwnerId,
        class: u8,
        at: u32,
        block: BlockId,
        cidx: usize,
        maker: Option<u64>,
        match_oidx: Option<usize>,
    )
        requires
            old(self).inv(),
            held_at(old(self).ghost_held@, block) >= 1,
            held_at(old(self).ghost_commit@, block) >= 1,
            (block as int) < old(self).blocks@.len(),
            old(self).blocks@[block as int].is_some(),
            old(self).blocks@[block as int].unwrap().valid.nonempty_spec(),
            old(self).blocks@[block as int].unwrap().has_storage_spec(),
            cidx < old(self).cache.keys_spec().len(),
            // The owner's session sees the new device copy (P5).
            spec_visible_client(old(self).sessions.map_view(), maker, client),
            forall|d: int|
                0 <= d < old(self).cache.vals_spec()[cidx as int].device@.len() ==> {
                    let ob = (#[trigger] old(self).cache.vals_spec()[cidx as int].device@[d]).0;
                    old(self).blocks@[ob as int].unwrap().region_spec()
                        != old(self).blocks@[block as int].unwrap().region_spec()
                },
            owner_priv_at_ok(
                old(self).owners.vals_spec(),
                old(self).owners.map_view(),
                client,
                owner,
                class,
                at,
                block,
            ),
            match match_oidx {
                Some(oidx) => {
                    &&& oidx < old(self).owners.keys_spec().len()
                    &&& old(self).owners.keys_spec()[oidx as int] == (client, owner)
                    &&& (class as usize) < old(self).owners.vals_spec()[oidx as int].tables@.len()
                    &&& table_lookup_spec(
                        old(self).owners.vals_spec()[oidx as int].tables@[class as int]@,
                        at,
                    ) == Some(Held::Private(block))
                }
                None => seq_sum(old(self).owners.vals_spec(), f_owner_priv_refs(block)) == 0,
            },
        ensures
            final(self).inv(),
            held_eq(final(self).ghost_held@, held_dec(old(self).ghost_held@, block, 1)),
            held_eq(final(self).ghost_commit@, held_dec(old(self).ghost_commit@, block, 1)),
            final(self).ghost_priv@ == old(self).ghost_priv@,
            keeps_pending_commits(*old(self), *final(self)),
            keeps_outputs(*old(self), *final(self)),
            final(self).now == old(self).now,
            final(self).regions@ == old(self).regions@,
            final(self).groups == old(self).groups,
            final(self).blocks@ == old(self).blocks@,
    {
        // Atomically transition `block` from waiting-commit private to device-cached shared
        // (updating both the owner table pin and the cache device entry together).
        let ghost pre_owners = self.owners.vals_spec();
        let ghost pre_owners_map = self.owners.map_view();
        let ghost pre_cache = self.cache.vals_spec();
        let ghost pre_entry = pre_cache[cidx as int];
        let ghost pre_gh = self.ghost_held@;
        let ghost pre_gc = self.ghost_commit@;
        proof {
            self.owners.lemma_wf_lens();
            self.cache.lemma_wf_lens();
        }
        let ghost mut new_owner_ghost: Option<(usize, Owner)> = None;
        if let Some(oidx) = match_oidx {
            let mut found = Owner {
                group: GroupId(0),
                slot: 0,
                tables: Vec::new(),
                moving: false,
            };
            self.owners.swap_val(oidx, &mut found);
            if (class as usize) < found.tables.len() {
                let ghost pre_tbl = found.tables@[class as int]@;
                let _prev_h = table_insert(
                    &mut found.tables[class as usize],
                    at,
                    Held::Shared(block),
                );
                proof {
                    assert(_prev_h == Some(Held::Private(block)));
                    assert(pre_tbl == pre_owners[oidx as int].tables@[class as int]@);
                    assert forall|b: BlockId| #[trigger] seq_sum(found.tables@[class as int]@, f_held_refs(b))
                        == seq_sum(pre_owners[oidx as int].tables@[class as int]@, f_held_refs(b))
                    by {
                        assert(owner_table_refs(found.tables@[class as int]@, b)
                            == owner_table_refs(pre_tbl, b));
                    };
                    assert forall|b: BlockId| #[trigger] seq_sum(found.tables@[class as int]@, f_held_priv_refs(b))
                        + (if b == block { 1nat } else { 0nat })
                        == seq_sum(pre_owners[oidx as int].tables@[class as int]@, f_held_priv_refs(b))
                    by {
                        assert(owner_table_priv_refs(found.tables@[class as int]@, b)
                            + (if b == block { 1nat } else { 0nat })
                            == owner_table_priv_refs(pre_tbl, b));
                    };
                    assert forall|b: BlockId| #[trigger] seq_sum(found.tables@[class as int]@, f_held_shared_refs(b))
                        == seq_sum(pre_owners[oidx as int].tables@[class as int]@, f_held_shared_refs(b))
                            + (if b == block { 1nat } else { 0nat })
                    by {
                        assert(owner_table_shared_refs(found.tables@[class as int]@, b)
                            == owner_table_shared_refs(pre_tbl, b)
                                + (if b == block { 1nat } else { 0nat }));
                    };
                }
            }
            proof {
                new_owner_ghost = Some((oidx, found));
            }
            self.owners.swap_val(oidx, &mut found);
        }
        let mut entry = Entry {
            class: 0,
            device: Vec::new(),
            host: None,
            tokens: 0,
            remote: false,
        };
        self.cache.swap_val(cidx, &mut entry);
        entry.device.push((block, maker));
        let ghost new_entry = entry;
        self.cache.swap_val(cidx, &mut entry);
        proof {
            // The block was neither pinned nor a device copy; its one new pin is the sharing
            // owner's, whose session sees its new device copy (P5).
            let pre_map = old(self).cache.map_view();
            let key = old(self).cache.keys_spec()[cidx as int];
            old(self).cache.lemma_map_view_at(cidx as int);
            self.cache.lemma_map_view_at(cidx as int);
            assert(self.cache.map_view() =~= pre_map.insert(key, new_entry));
            assert(block_roles_ok_fields(
                pre_cache,
                pre_owners,
                self.groups.vals_spec(),
                self.holds.vals_spec(),
                self.copies.vals_spec(),
                self.imported_sources.vals_spec(),
                pre_gh,
                self.ghost_priv@,
                pre_gc,
                block,
            ));
            assert forall|o: (ClientId, OwnerId)| !#[trigger] owner_pins(pre_owners_map, o, block) by {
                lemma_no_owner_pins(&old(self).owners, o, block);
            };
            assert forall|k: Key, d: int|
                pre_map.dom().contains(k) && 0 <= d < pre_map[k].device@.len()
            implies (#[trigger] pre_map[k].device@[d]).0 != block
            by {
                let c2 = choose|c: int| 0 <= c < old(self).cache.keys_spec().len() && old(self).cache.keys_spec()[c] == k;
                old(self).cache.lemma_map_view_at(c2);
                if pre_map[k].device@[d].0 == block {
                    lemma_seq_sum_at(pre_cache[c2].device@, d, f_device_refs(block));
                    lemma_seq_sum_at(pre_cache, c2, f_entry_device_refs(block));
                }
            };
            assert forall|o: (ClientId, OwnerId), b: BlockId| #[trigger] owner_pins(self.owners.map_view(), o, b)
                implies owner_pins(pre_owners_map, o, b) || (o == (client, owner) && b == block)
            by {
                if let Some((oidx, new_owner)) = new_owner_ghost {
                    self.owners.lemma_map_view_at(oidx as int);
                    assert(self.owners.map_view() =~= pre_owners_map.insert((client, owner), new_owner));
                    assert(pre_owners_map[(client, owner)] == pre_owners[oidx as int]);
                    if o == (client, owner) {
                        if (class as int) < pre_owners[oidx as int].tables@.len() {
                            assert(new_owner.tables@ =~= pre_owners[oidx as int].tables@.update(
                                class as int,
                                new_owner.tables@[class as int],
                            ));
                            lemma_seq_sum_update(
                                pre_owners[oidx as int].tables@,
                                class as int,
                                new_owner.tables@[class as int],
                                f_owner_table_shared_refs(b),
                            );
                        } else {
                            assert(new_owner == pre_owners[oidx as int]);
                        }
                    } else {
                        assert(self.owners.map_view()[o] == pre_owners_map[o]);
                    }
                } else {
                    assert(self.owners.map_view() == pre_owners_map);
                }
            };
            lemma_pins_visible_share(
                pre_owners_map,
                self.owners.map_view(),
                pre_map,
                self.sessions.map_view(),
                (client, owner),
                key,
                new_entry,
                block,
                maker,
            );
            // `block` was just pushed into `cache` (`cd == 1 ==> imp == 0`), so it is absent from
            // `imported_sources`.
            self.imported_sources.lemma_wf_lens();
            assert forall|i: int|
                0 <= i < self.imported_sources.keys_spec().len()
                    && self.imported_sources.vals_spec()[i] == block
            implies (#[trigger] self.imported_sources.keys_spec()[i]).client == client
            by {
                lemma_seq_sum_at(self.imported_sources.vals_spec(), i, f_bid_count(block));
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
                    block,
                ));
            };
            lemma_imported_sources_owners(
                self.imported_sources.keys_spec(),
                self.imported_sources.vals_spec(),
                self.blocks@,
                pre_owners_map,
                self.owners.map_view(),
                self.sessions.map_view(),
                client,
                |b: BlockId| b == block,
            );
            // No load fill writes `block`, which had no device copy, so every load fill stays
            // visible (P5).
            lemma_cache_push_kept(pre_map, key, new_entry, block, maker);
            assert(seq_sum(pre_cache, f_entry_device_refs(block)) == 0);
            assert forall|t: (QueueId, RequestId), j: int|
                self.copies.map_view().dom().contains(t) && 0 <= j < self.copies.map_view()[t]@.len()
                    && is_load_fill(#[trigger] self.copies.map_view()[t]@[j])
            implies Some(self.copies.map_view()[t]@[j].write) != Some(block)
            by {
                lemma_load_fill_refs(old(self).copies, pre_cache, t, j);
            };
            lemma_fills_visible_cache(
                self.copies.map_view(),
                pre_map,
                self.cache.map_view(),
                self.sessions.map_view(),
                Some(block),
            );
            if let Some((oidx, new_owner)) = new_owner_ghost {
                self.owners.lemma_map_view_at(oidx as int);
                assert(self.owners.map_view() =~= pre_owners_map.insert((client, owner), new_owner));
                assert(pre_owners_map[(client, owner)] == pre_owners[oidx as int]);
                assert(self.owners.vals_spec() =~= pre_owners.update(oidx as int, new_owner));
                assert(new_owner.tables@ =~= pre_owners[oidx as int].tables@.update(
                    class as int,
                    new_owner.tables@[class as int],
                ));
                assert(owner_tables_wf(self.owners.map_view())) by {
                    assert forall|ok: (ClientId, OwnerId), c: int|
                        #![trigger self.owners.map_view()[ok].tables@[c]]
                        self.owners.map_view().dom().contains(ok)
                            && 0 <= c < self.owners.map_view()[ok].tables@.len()
                    implies table_sorted(self.owners.map_view()[ok].tables@[c]@) by {
                        if ok != (client, owner) {
                            assert(self.owners.map_view()[ok].tables@[c] == pre_owners_map[ok].tables@[c]);
                        } else if c != class as int {
                            assert(new_owner.tables@[c] == pre_owners_map[(client, owner)].tables@[c]);
                        } else {
                            assert(table_sorted(new_owner.tables@[class as int]@));
                        }
                    };
                };
            }
            assert(self.cache.vals_spec() =~= pre_cache.update(cidx as int, new_entry));
            assert(new_entry.device@ =~= pre_entry.device@.push((block, maker)));
            self.ghost_held = Ghost(held_dec(pre_gh, block, 1));
            self.ghost_commit = Ghost(held_dec(pre_gc, block, 1));
            lemma_share_swap_refs_and_roles(
                self.blocks@,
                pre_cache,
                self.cache.vals_spec(),
                cidx as int,
                pre_entry,
                new_entry,
                maker,
                pre_owners,
                self.owners.vals_spec(),
                new_owner_ghost,
                class as int,
                block,
                self.groups.vals_spec(),
                self.holds.vals_spec(),
                self.borrows.vals_spec(),
                self.placing.vals_spec(),
                self.copies.vals_spec(),
                self.imported_sources.vals_spec(),
                pre_gh,
                self.ghost_held@,
                self.ghost_priv@,
                pre_gc,
                self.ghost_commit@,
            );
            assert(block_roles_ok_fields(
                pre_cache,
                pre_owners,
                self.groups.vals_spec(),
                self.holds.vals_spec(),
                self.copies.vals_spec(),
                self.imported_sources.vals_spec(),
                pre_gh,
                self.ghost_priv@,
                pre_gc,
                block,
            ));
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
                block,
            ));
            lemma_share_swap_wf(
                self.blocks@,
                pre_cache,
                self.cache.vals_spec(),
                cidx as int,
                pre_entry,
                new_entry,
                maker,
                pre_owners,
                self.owners.vals_spec(),
                pre_owners_map,
                self.owners.map_view(),
                new_owner_ghost,
                client,
                owner,
                class,
                at,
                block,
                self.groups.vals_spec(),
                self.copies.vals_spec(),
                self.copies.map_view(),
                self.ghost_commit@,
            );
        }
    }


}

proof fn lemma_due_list_weight_remove_zero(s: Seq<(ClientId, Deferred)>)
    requires
        s.len() > 0,
    ensures
        due_list_weight(s) == due_list_weight(s.remove(0)) + deferred_work_weight(s[0].1),
    decreases s.len(),
{
    let rem = s.remove(0);
    if s.len() == 1 {
        assert(rem =~= Seq::empty());
        assert(s.drop_last() =~= Seq::empty());
        assert(s.last() == s[0]);
    } else {
        assert(rem.last() == s.last());
        assert(rem.drop_last() =~= s.drop_last().remove(0));
        lemma_due_list_weight_remove_zero(s.drop_last());
    }
}


} // verus!

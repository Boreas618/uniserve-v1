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
    #[verifier::spinoff_prover]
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
            ghost_held_empty_map(old(self)._ghost_commit@),
        ensures
            final(self).inv(),
            match res {
                Ok(bid) => {
                    &&& held_eq(final(self)._ghost_held@, held_inc(old(self)._ghost_held@, bid, 1))
                    &&& held_eq(final(self)._ghost_commit@, held_inc(old(self)._ghost_commit@, bid, 1))
                    &&& (bid as int) < final(self).store.blocks@.len()
                    &&& final(self).store.blocks@[bid as int].is_some()
                    &&& final(self).store.blocks@[bid as int].unwrap().valid.nonempty_spec()
                    &&& final(self).store.blocks@[bid as int].unwrap().has_storage_spec()
                    &&& owner_priv_at_ok(
                        final(self).workload.owners.vals_spec(),
                        final(self).workload.owners.map_view(),
                        queue.0,
                        owner,
                        class,
                        at,
                        bid,
                    )
                }
                Err(_) => {
                    &&& final(self)._ghost_held@ == old(self)._ghost_held@
                    &&& final(self)._ghost_commit@ == old(self)._ghost_commit@
                }
            },
            final(self)._ghost_priv@ == old(self)._ghost_priv@,
            keeps_outputs(*old(self), *final(self)),
            final(self).workload.now == old(self).workload.now,
            final(self).topology.regions@.len() == old(self).topology.regions@.len(),
            final(self).workload.groups == old(self).workload.groups,
    {
        if let Err(c) = self.workload.settled(queue.0, owner) {
            return Err(c);
        }
        if let Err(c) = self.topology.class(queue.0, class) {
            return Err(c);
        }
        if let Err(c) = self.workload.stamped(queue.0, after) {
            return Err(c);
        }
        let oidx = match self.workload.owners_find(queue.0, owner) {
            Some(i) => i,
            None => return Err(Cause::Owner),
        };
        if (class as usize) >= self.workload.owners.val_at(oidx).tables.len() {
            return Err(Cause::Position);
        }
        let bid = match table_get(self.workload.owners.val_at(oidx).tables[class as usize].as_slice(), at) {
            Some(Held::Private(id)) => id,
            _ => return Err(Cause::Position),
        };
        proof {
            self.workload.owners.lemma_map_view_at(oidx as int);
            let tbl = self.workload.owners.vals_spec()[oidx as int].tables@[class as int]@;
            assert(table_sorted(tbl));
            assert(table_has_pos(tbl, at));
            let j = choose|j: int| 0 <= j < tbl.len() && (#[trigger] tbl[j]).0 == at;
            assert(tbl[j].1 == Held::Private(bid));
            lemma_seq_sum_at(tbl, j, f_held_refs(bid));
            lemma_seq_sum_at(self.workload.owners.vals_spec()[oidx as int].tables@, class as int, f_owner_table_refs(bid));
            lemma_seq_sum_at(self.workload.owners.vals_spec(), oidx as int, f_owner_refs(bid));
            lemma_seq_sum_at(tbl, j, f_held_priv_refs(bid));
            lemma_seq_sum_at(self.workload.owners.vals_spec()[oidx as int].tables@, class as int, f_owner_table_priv_refs(bid));
            lemma_seq_sum_at(self.workload.owners.vals_spec(), oidx as int, f_owner_priv_refs(bid));
            self.lemma_held_is_live(bid);
            assert(self.store.blocks@[bid as int].unwrap().valid.nonempty_spec());
        }
        // A position whose commit waits is not committed again.
        let mut gi: usize = 0;
        while gi < self.workload.groups.len()
            invariant
                self.inv(),
                self._ghost_held@ == old(self)._ghost_held@,
                self._ghost_priv@ == old(self)._ghost_priv@,
                self._ghost_commit@ == old(self)._ghost_commit@,
                self.store.blocks@ == old(self).store.blocks@,
                self.workload.owners == old(self).workload.owners,
                keeps_outputs(*old(self), *self),
                self.workload.now == old(self).workload.now,
                self.topology.regions@ == old(self).topology.regions@,
                self.workload.groups == old(self).workload.groups,
                0 <= gi <= self.workload.groups.keys_spec().len(),
                forall|g2: int, d2: int|
                    0 <= g2 < gi && 0 <= d2 < (#[trigger] self.workload.groups.vals_spec()[g2]).deferred@.len()
                    ==> match (#[trigger] self.workload.groups.vals_spec()[g2].deferred@[d2]).1 {
                        Deferred::Commit { queue: of, owner: other, class: kind, at: position, .. }
                        | Deferred::Seal { queue: of, owner: other, class: kind, at: position, .. } =>
                            !(of.0 == queue.0 && other.0 == owner.0 && kind == class && position == at),
                        _ => true,
                    },
            decreases self.workload.groups.keys_spec().len() - gi,
        {
            let deferred = &self.workload.groups.val_at(gi).deferred;
            let mut di: usize = 0;
            while di < deferred.len()
                invariant
                    self.inv(),
                    self._ghost_held@ == old(self)._ghost_held@,
                    self._ghost_priv@ == old(self)._ghost_priv@,
                    self._ghost_commit@ == old(self)._ghost_commit@,
                    self.store.blocks@ == old(self).store.blocks@,
                    self.workload.owners == old(self).workload.owners,
                    keeps_outputs(*old(self), *self),
                    self.workload.now == old(self).workload.now,
                    self.topology.regions@ == old(self).topology.regions@,
                    self.workload.groups == old(self).workload.groups,
                    gi < self.workload.groups.keys_spec().len(),
                    *deferred == self.workload.groups.vals_spec()[gi as int].deferred,
                    0 <= di <= deferred@.len(),
                    forall|d2: int|
                        0 <= d2 < di ==> match (#[trigger] deferred@[d2]).1 {
                            Deferred::Commit { queue: of, owner: other, class: kind, at: position, .. }
                            | Deferred::Seal { queue: of, owner: other, class: kind, at: position, .. } =>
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
                }
                | Deferred::Seal {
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
        if !self.store.committable(bid) {
            return Err(Cause::Class);
        }
        proof {
            // Prove no waiting `Deferred::Commit` in `self.workload.groups` targets `bid`.
            self.workload.groups.lemma_wf_lens();
            self.workload.owners.lemma_wf_lens();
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
            assert(seq_sum(self.workload.owners.vals_spec(), f_owner_priv_refs(bid)) == 1);
            assert forall|g2: int| 0 <= g2 < self.workload.groups.vals_spec().len() implies
                f_group_commit_refs(bid)(#[trigger] self.workload.groups.vals_spec()[g2]) == 0
            by {
                let def = self.workload.groups.vals_spec()[g2].deferred@;
                assert forall|d2: int| 0 <= d2 < def.len() implies
                    f_deferred_pair_commit_refs(bid)(#[trigger] def[d2]) == 0
                by {
                    match def[d2].1 {
                        Deferred::Commit { queue: of, owner: other, class: kind, at: position, block: db, .. }
                        | Deferred::Seal { queue: of, owner: other, class: kind, at: position, block: db, .. } => {
                            if db == bid {
                                assert(deferred_item_wf(
                                    self.workload.owners.vals_spec(),
                                    self.workload.owners.map_view(),
                                    self.store.blocks@,
                                    def[d2].1,
                                ));
                                assert(self.workload.owners.dom_spec().contains((of.0, other)));
                                let oi2 = choose|m: int|
                                    0 <= m < self.workload.owners.keys_spec().len()
                                        && self.workload.owners.keys_spec()[m] == (of.0, other);
                                self.workload.owners.lemma_map_view_at(oi2);
                                let tbl2 = self.workload.owners.vals_spec()[oi2].tables@[kind as int]@;
                                let j2 = choose|m: int| 0 <= m < tbl2.len() && tbl2[m].0 == position;
                                assert(tbl2[j2].1 == Held::Private(bid));
                                let tbl1 = self.workload.owners.vals_spec()[oidx as int].tables@[class as int]@;
                                let j1 = choose|m: int| 0 <= m < tbl1.len() && tbl1[m].0 == at;
                                assert(tbl1[j1].1 == Held::Private(bid));
                                lemma_seq_sum_at(tbl2, j2, f_held_priv_refs(bid));
                                lemma_seq_sum_at(self.workload.owners.vals_spec()[oi2].tables@, kind as int, f_owner_table_priv_refs(bid));
                                lemma_seq_sum_at(tbl1, j1, f_held_priv_refs(bid));
                                lemma_seq_sum_at(self.workload.owners.vals_spec()[oidx as int].tables@, class as int, f_owner_table_priv_refs(bid));
                                if oi2 != oidx as int {
                                    if oi2 < oidx as int {
                                        crate::collections::lemma_seq_sum_two_at(
                                            self.workload.owners.vals_spec(), oi2, oidx as int, f_owner_priv_refs(bid),
                                        );
                                    } else {
                                        crate::collections::lemma_seq_sum_two_at(
                                            self.workload.owners.vals_spec(), oidx as int, oi2, f_owner_priv_refs(bid),
                                        );
                                    }
                                } else if kind != class {
                                    if (kind as int) < (class as int) {
                                        crate::collections::lemma_seq_sum_two_at(
                                            self.workload.owners.vals_spec()[oidx as int].tables@,
                                            kind as int,
                                            class as int,
                                            f_owner_table_priv_refs(bid),
                                        );
                                    } else {
                                        crate::collections::lemma_seq_sum_two_at(
                                            self.workload.owners.vals_spec()[oidx as int].tables@,
                                            class as int,
                                            kind as int,
                                            f_owner_table_priv_refs(bid),
                                        );
                                    }
                                    lemma_seq_sum_at(self.workload.owners.vals_spec(), oidx as int, f_owner_priv_refs(bid));
                                } else if position != at {
                                    assert(j1 != j2);
                                    if j1 < j2 {
                                        crate::collections::lemma_seq_sum_two_at(tbl1, j1, j2, f_held_priv_refs(bid));
                                    } else {
                                        crate::collections::lemma_seq_sum_two_at(tbl1, j2, j1, f_held_priv_refs(bid));
                                    }
                                    lemma_seq_sum_at(self.workload.owners.vals_spec()[oidx as int].tables@, class as int, f_owner_table_priv_refs(bid));
                                    lemma_seq_sum_at(self.workload.owners.vals_spec(), oidx as int, f_owner_priv_refs(bid));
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
            lemma_seq_sum_zero(self.workload.groups.vals_spec(), f_group_commit_refs(bid));
        }
        // The waiting commit makes the block private too, whatever its owner does meanwhile (R6).
        self.own_block(bid);
        self.retain_block(bid);
        proof {
            let ghost pre_gc = self._ghost_commit@;
            self._ghost_commit = Ghost(held_inc(pre_gc, bid, 1));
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
                        self.store.holds.vals_spec(),
                        self.workload.copies.vals_spec(),
                        self.handoffs.imported_sources.vals_spec(),
                        self._ghost_held@,
                        self._ghost_priv@,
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
                old(self).workload.owners.vals_spec(),
                old(self).workload.owners.map_view(),
                old(self).store.blocks@,
                work,
            ),
            forall|b: BlockId| #[trigger] held_at(old(self)._ghost_held@, b) >= deferred_refs(work, b),
            forall|b: BlockId| #[trigger] held_at(old(self)._ghost_priv@, b) + deferred_refs(work, b)
                <= held_at(old(self)._ghost_held@, b),
            forall|b: BlockId| #[trigger] held_at(old(self)._ghost_commit@, b) >= deferred_commit_refs(work, b),
            forall|b: BlockId| #[trigger] held_at(old(self)._ghost_commit@, b) + deferred_refs(work, b)
                <= held_at(old(self)._ghost_held@, b) + deferred_commit_refs(work, b),
        ensures
            final(self).inv(),
            forall|b: BlockId| #[trigger] held_at(final(self)._ghost_held@, b) + deferred_refs(work, b)
                == held_at(old(self)._ghost_held@, b),
            forall|b: BlockId| #[trigger] held_at(final(self)._ghost_commit@, b) + deferred_commit_refs(work, b)
                == held_at(old(self)._ghost_commit@, b),
            held_eq(final(self)._ghost_priv@, old(self)._ghost_priv@),
            keeps_pending_commits(*old(self), *final(self)),
            keeps_outputs(*old(self), *final(self)),
            final(self).workload.now == old(self).workload.now,
            final(self).topology.regions@.len() == old(self).topology.regions@.len(),
            final(self).workload.owners.dom_spec() =~= old(self).workload.owners.dom_spec(),
            groups_deferred_weight(final(self).workload.groups.vals_spec())
                <= groups_deferred_weight(old(self).workload.groups.vals_spec()) + after_in@.len() + 1,
            after_in@.len() > 0 ==> groups_deferred_weight(final(self).workload.groups.vals_spec())
                < groups_deferred_weight(old(self).workload.groups.vals_spec()) + after_in@.len() + 1,
            super::borrows_preserved(*old(self), *final(self)),
            super::live_copies_preserved_except_finish(*old(self), *final(self), work),
            super::closed_sessions_placing_clean(*old(self), *final(self)),
    {
        let ghost orig_work = work;
        let mut after = after_in;
        while after.len() > 0
            invariant
                self.inv(),
                work == orig_work,
                self._ghost_held@ == old(self)._ghost_held@,
                self._ghost_priv@ == old(self)._ghost_priv@,
                self._ghost_commit@ == old(self)._ghost_commit@,
                self.workload.owners == old(self).workload.owners,
                self.store.blocks@ == old(self).store.blocks@,
                self.handoffs.borrows == old(self).handoffs.borrows,
                self.paging.placing == old(self).paging.placing,
                self.workload.copies == old(self).workload.copies,
                deferred_item_wf(
                    old(self).workload.owners.vals_spec(),
                    old(self).workload.owners.map_view(),
                    old(self).store.blocks@,
                    orig_work,
                ),
                forall|b: BlockId| #[trigger] held_at(old(self)._ghost_held@, b) >= deferred_refs(work, b),
                forall|b: BlockId| #[trigger] held_at(old(self)._ghost_priv@, b) + deferred_refs(work, b)
                    <= held_at(old(self)._ghost_held@, b),
                forall|b: BlockId| #[trigger] held_at(old(self)._ghost_commit@, b) >= deferred_commit_refs(work, b),
                forall|b: BlockId| #[trigger] held_at(old(self)._ghost_commit@, b) + deferred_refs(work, b)
                    <= held_at(old(self)._ghost_held@, b) + deferred_commit_refs(work, b),
                keeps_outputs(*old(self), *self),
                self.workload.now == old(self).workload.now,
                self.topology.regions@.len() == old(self).topology.regions@.len(),
                self.workload.groups == old(self).workload.groups,
                after@.len() <= after_in@.len(),
            decreases after@.len(),
        {
            if let Some((group, stamp)) = after.pop() {
                if let Some(gidx) = self.workload.groups_find(client, group) {
                    if self.workload.groups.val_at(gidx).completed < stamp {
                        let mut at: usize = 0;
                        let def_len = self.workload.groups.val_at(gidx).deferred.len();
                        while at < def_len && self.workload.groups.val_at(gidx).deferred[at].0 <= stamp
                            invariant
                                self.inv(),
                                work == orig_work,
                                self._ghost_held@ == old(self)._ghost_held@,
                                self._ghost_priv@ == old(self)._ghost_priv@,
                                self._ghost_commit@ == old(self)._ghost_commit@,
                                self.workload.owners == old(self).workload.owners,
                                self.store.blocks@ == old(self).store.blocks@,
                                self.handoffs.borrows == old(self).handoffs.borrows,
                                self.paging.placing == old(self).paging.placing,
                                self.workload.copies == old(self).workload.copies,
                                deferred_item_wf(
                                    old(self).workload.owners.vals_spec(),
                                    old(self).workload.owners.map_view(),
                                    old(self).store.blocks@,
                                    orig_work,
                                ),
                                forall|b: BlockId| #[trigger] held_at(old(self)._ghost_held@, b) >= deferred_refs(work, b),
                                forall|b: BlockId| #[trigger] held_at(old(self)._ghost_priv@, b) + deferred_refs(work, b)
                                    <= held_at(old(self)._ghost_held@, b),
                                forall|b: BlockId| #[trigger] held_at(old(self)._ghost_commit@, b) >= deferred_commit_refs(work, b),
                                forall|b: BlockId| #[trigger] held_at(old(self)._ghost_commit@, b) + deferred_refs(work, b)
                                    <= held_at(old(self)._ghost_held@, b) + deferred_commit_refs(work, b),
                                keeps_outputs(*old(self), *self),
                                self.workload.now == old(self).workload.now,
                                self.topology.regions@ == old(self).topology.regions@,
                                self.workload.groups == old(self).workload.groups,
                                after@.len() < after_in@.len(),
                                gidx < self.workload.groups.keys_spec().len(),
                                self.workload.groups.vals_spec().len() == self.workload.groups.keys_spec().len(),
                                def_len == self.workload.groups.vals_spec()[gidx as int].deferred@.len(),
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
                            Deferred::Seal {
                                queue,
                                request,
                                owner,
                                class,
                                at,
                                block,
                                ..
                            } => Deferred::Seal {
                                queue,
                                request,
                                owner,
                                class,
                                at,
                                block,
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
                        let ghost pre_groups = self.workload.groups.vals_spec();
                        let ghost pre_def = self.workload.groups.vals_spec()[gidx as int].deferred@;
                        let ghost pre_gh = self._ghost_held@;
                        let ghost pre_gc = self._ghost_commit@;
                        let mut grp = Group::new(0, 0, Vec::new());
                        self.workload.groups.swap_val(gidx, &mut grp);
                        let ghost w_weight = deferred_work_weight(work_set);
                        let ghost ins_work = work_set;
                        grp.deferred.insert(at, (stamp, work_set));
                        let ghost new_grp = grp;
                        self.workload.groups.swap_val(gidx, &mut grp);
                        proof {
                            self._ghost_held = Ghost(held_map_sub(pre_gh, |b: BlockId| deferred_refs(orig_work, b)));
                            self._ghost_commit = Ghost(held_map_sub(pre_gc, |b: BlockId| deferred_commit_refs(orig_work, b)));
                            assert(self.workload.groups.vals_spec() =~= pre_groups.update(gidx as int, new_grp));
                            lemma_immutable_partners_wf_frame(self.topology.regions@, self.topology.regions@, pre_groups, self.workload.groups.vals_spec());
                            assert(new_grp.deferred@ =~= pre_def.insert(at as int, (stamp, ins_work)));
                            lemma_deferred_list_weight_insert(pre_def, at as int, (stamp, ins_work));
                            assert(deferred_list_weight(new_grp.deferred@)
                                == deferred_list_weight(pre_def) + w_weight);
                            lemma_groups_weight_update(pre_groups, gidx as int, new_grp);
                            assert(w_weight <= after_in@.len());
                            assert(groups_deferred_weight(self.workload.groups.vals_spec())
                                == groups_deferred_weight(old(self).workload.groups.vals_spec()) + w_weight);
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
                                    pre_groups,
                                    self.store.holds.vals_spec(),
                                    self.handoffs.borrows.vals_spec(),
                                    self.paging.placing.vals_spec(),
                                    self.workload.copies.vals_spec(),
                                    self.handoffs.imported_sources.vals_spec(),
                                    b,
                                ));
                                assert(deferred_refs(ins_work, b) == deferred_refs(orig_work, b));
                                assert(held_at(pre_gh, b) >= deferred_refs(orig_work, b));
                                lemma_seq_sum_insert(pre_def, at as int, (stamp, ins_work), f_deferred_pair_refs(b));
                                lemma_seq_sum_update(pre_groups, gidx as int, new_grp, f_group_refs(b));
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
                                        pre_groups,
                                        self.store.holds.vals_spec(),
                                        self.workload.copies.vals_spec(),
                                        self.handoffs.imported_sources.vals_spec(),
                                        pre_gh,
                                        self._ghost_priv@,
                                        pre_gc,
                                        b,
                                    ));
                                    assert(held_at(old(self)._ghost_priv@, b) + deferred_refs(work, b)
                                        <= held_at(old(self)._ghost_held@, b));
                                    assert(held_at(old(self)._ghost_commit@, b) >= deferred_commit_refs(work, b));
                                    assert(held_at(old(self)._ghost_commit@, b) + deferred_refs(work, b)
                                        <= held_at(old(self)._ghost_held@, b) + deferred_commit_refs(work, b));
                                    assert(deferred_refs(ins_work, b) == deferred_refs(orig_work, b));
                                    assert(deferred_commit_refs(ins_work, b) == deferred_commit_refs(orig_work, b));
                                    lemma_seq_sum_insert(pre_def, at as int, (stamp, ins_work), f_deferred_pair_commit_refs(b));
                                    lemma_seq_sum_update(pre_groups, gidx as int, new_grp, f_group_commit_refs(b));
                                };
                            };
                            assert(deferred_commits_wf(
                                self.workload.groups.vals_spec(),
                                self.workload.owners.vals_spec(),
                                self.workload.owners.map_view(),
                                self.store.blocks@,
                            )) by {
                                assert(orig_work == work);
                                assert(self.workload.owners == old(self).workload.owners && self.store.blocks@ == old(self).store.blocks@);
                                assert(deferred_item_wf(
                                    self.workload.owners.vals_spec(),
                                    self.workload.owners.map_view(),
                                    self.store.blocks@,
                                    orig_work,
                                ));
                                match orig_work {
                                    Deferred::Commit { .. } => {
                                        assert(ins_work is Commit);
                                    }
                                    Deferred::Seal { .. } => {
                                        assert(ins_work is Seal);
                                    }
                                    _ => {}
                                }
                                assert(deferred_item_wf(
                                    self.workload.owners.vals_spec(),
                                    self.workload.owners.map_view(),
                                    self.store.blocks@,
                                    ins_work,
                                ));
                                assert forall|gi2: int, di2: int|
                                    0 <= gi2 < self.workload.groups.vals_spec().len()
                                        && 0 <= di2 < (#[trigger] self.workload.groups.vals_spec()[gi2]).deferred@.len()
                                implies deferred_item_wf(
                                    self.workload.owners.vals_spec(),
                                    self.workload.owners.map_view(),
                                    self.store.blocks@,
                                    (#[trigger] self.workload.groups.vals_spec()[gi2].deferred@[di2]).1,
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
                                        assert(self.workload.groups.vals_spec()[gi2] == pre_groups[gi2]);
                                    }
                                };
                            };
                            assert(memories_indices_wf(self.workload.groups.vals_spec(), self.topology.regions@)) by {
                                assert forall|gi2: int| 0 <= gi2 < self.workload.groups.vals_spec().len() implies
                                    (#[trigger] self.workload.groups.vals_spec()[gi2]).memory < 64
                                by {
                                    if gi2 == gidx as int {
                                        assert(self.workload.groups.vals_spec()[gi2].memory == pre_groups[gi2].memory);
                                    } else {
                                        assert(self.workload.groups.vals_spec()[gi2] == pre_groups[gi2]);
                                    }
                                };
                            };
                            assert(super::borrows_preserved(*old(self), *self)) by {
                                assert forall|k: (u64, ClientId, OwnerId)|
                                    #[trigger] old(self).handoffs.borrows.dom_spec().contains(k)
                                implies ({
                                    &&& self.handoffs.borrows.dom_spec().contains(k)
                                    &&& forall|bid: BlockId|
                                        bid_seq_count(old(self).handoffs.borrows.map_view()[k]@, bid) > 0 ==> {
                                            &&& bid_seq_count(self.handoffs.borrows.map_view()[k]@, bid) > 0
                                            &&& (bid as int) < old(self).store.blocks@.len()
                                            &&& (bid as int) < self.store.blocks@.len()
                                            &&& old(self).store.blocks@[bid as int].is_some()
                                            &&& self.store.blocks@[bid as int].is_some()
                                            &&& self.store.blocks@[bid as int].unwrap().runs@
                                                == old(self).store.blocks@[bid as int].unwrap().runs@
                                        }
                                }) by {
                                    assert forall|bid: BlockId|
                                        bid_seq_count(old(self).handoffs.borrows.map_view()[k]@, bid) > 0
                                    implies ({
                                        &&& bid_seq_count(self.handoffs.borrows.map_view()[k]@, bid) > 0
                                        &&& (bid as int) < old(self).store.blocks@.len()
                                        &&& (bid as int) < self.store.blocks@.len()
                                        &&& old(self).store.blocks@[bid as int].is_some()
                                        &&& self.store.blocks@[bid as int].is_some()
                                        &&& self.store.blocks@[bid as int].unwrap().runs@
                                            == old(self).store.blocks@[bid as int].unwrap().runs@
                                    }) by {
                                        super::lemma_borrow_bid_live(*old(self), k, bid);
                                    };
                                };
                            };
                            assert(super::live_copies_preserved_except_finish(*old(self), *self, orig_work)) by {
                                assert forall|t: (QueueId, RequestId)|
                                    #[trigger] super::copy_task_live(*old(self), t)
                                        && !super::deferred_is_finish_for(orig_work, t)
                                implies ({
                                    &&& super::copy_task_live(*self, t)
                                    &&& super::copy_list_refs_eq(
                                        old(self).workload.copies.map_view()[t]@,
                                        self.workload.copies.map_view()[t]@,
                                    )
                                    &&& forall|bid: BlockId|
                                        copy_list_refs(old(self).workload.copies.map_view()[t]@, bid) > 0 ==> {
                                            &&& (bid as int) < old(self).store.blocks@.len()
                                            &&& (bid as int) < self.store.blocks@.len()
                                            &&& old(self).store.blocks@[bid as int].is_some()
                                            &&& self.store.blocks@[bid as int].is_some()
                                            &&& self.store.blocks@[bid as int].unwrap().runs@
                                                == old(self).store.blocks@[bid as int].unwrap().runs@
                                        }
                                }) by {
                                    assert(!super::deferred_is_finish_for(ins_work, t));
                                    assert(!super::task_has_deferred_finish(self.workload.groups, t)) by {
                                        if super::task_has_deferred_finish(self.workload.groups, t) {
                                            let gi2 = choose|gi2: int|
                                                0 <= gi2 < self.workload.groups.vals_spec().len()
                                                    && exists|di2: int|
                                                        0 <= di2 < (#[trigger] self.workload.groups.vals_spec()[gi2]).deferred@.len()
                                                            && super::deferred_is_finish_for(
                                                                (#[trigger] self.workload.groups.vals_spec()[gi2].deferred@[di2]).1,
                                                                t,
                                                            );
                                            let di2 = choose|di2: int|
                                                0 <= di2 < self.workload.groups.vals_spec()[gi2].deferred@.len()
                                                    && super::deferred_is_finish_for(
                                                        (#[trigger] self.workload.groups.vals_spec()[gi2].deferred@[di2]).1,
                                                        t,
                                                    );
                                            if gi2 == gidx as int {
                                                if di2 < at as int {
                                                    assert(pre_groups[gi2].deferred@[di2] == new_grp.deferred@[di2]);
                                                } else if di2 == at as int {
                                                    assert(new_grp.deferred@[di2].1 == ins_work);
                                                } else {
                                                    assert(pre_groups[gi2].deferred@[di2 - 1] == new_grp.deferred@[di2]);
                                                }
                                            } else {
                                                assert(pre_groups[gi2] == self.workload.groups.vals_spec()[gi2]);
                                            }
                                            assert(super::task_has_deferred_finish(old(self).workload.groups, t));
                                        }
                                    };
                                    assert forall|bid: BlockId|
                                        copy_list_refs(old(self).workload.copies.map_view()[t]@, bid) > 0
                                    implies ({
                                        &&& (bid as int) < old(self).store.blocks@.len()
                                        &&& (bid as int) < self.store.blocks@.len()
                                        &&& old(self).store.blocks@[bid as int].is_some()
                                        &&& self.store.blocks@[bid as int].is_some()
                                        &&& self.store.blocks@[bid as int].unwrap().runs@
                                            == old(self).store.blocks@[bid as int].unwrap().runs@
                                    }) by {
                                        super::lemma_copy_bid_live(*old(self), t, bid);
                                    };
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
                self.workload.owners.vals_spec(),
                self.workload.owners.map_view(),
                self.store.blocks@,
                cleared,
            ));
        }
        let ghost pre_eff = *self;
        if let Some(waits) = self.effect(cleared) {
            let ghost mid_eff = *self;
            self.wait(client, waits);
            proof {
                assert(keeps_pending_commits(pre_eff, *self)) by {
                    assert(keeps_pending_commits(pre_eff, mid_eff));
                    assert(keeps_pending_commits(mid_eff, *self));
                };
                super::lemma_borrows_preserved_trans(pre_eff, mid_eff, *self);
                super::lemma_live_copies_except_finish_trans(pre_eff, mid_eff, *self, cleared);
            }
        }
        proof {
            assert(super::borrows_preserved(*old(self), *self)) by {
                assert(old(self).handoffs.borrows == pre_eff.handoffs.borrows);
                assert(old(self).store.blocks@ == pre_eff.store.blocks@);
            };
            assert(super::live_copies_preserved_except_finish(*old(self), *self, orig_work)) by {
                assert forall|t: (QueueId, RequestId)|
                    #[trigger] super::copy_task_live(*old(self), t)
                        && !super::deferred_is_finish_for(orig_work, t)
                implies ({
                    &&& super::copy_task_live(*self, t)
                    &&& super::copy_list_refs_eq(
                        old(self).workload.copies.map_view()[t]@,
                        self.workload.copies.map_view()[t]@,
                    )
                    &&& forall|bid: BlockId|
                        copy_list_refs(old(self).workload.copies.map_view()[t]@, bid) > 0 ==> {
                            &&& (bid as int) < old(self).store.blocks@.len()
                            &&& (bid as int) < self.store.blocks@.len()
                            &&& old(self).store.blocks@[bid as int].is_some()
                            &&& self.store.blocks@[bid as int].is_some()
                            &&& self.store.blocks@[bid as int].unwrap().runs@
                                == old(self).store.blocks@[bid as int].unwrap().runs@
                        }
                }) by {
                    assert(super::copy_task_live(pre_eff, t));
                    assert(!super::deferred_is_finish_for(cleared, t));
                };
            };
        }
    }

    /// Queues a crossing that is due and waits for a copy to end, under stamp 0 of the group
    /// it copies to. Consumes `deferred_refs(work, _)` from `ghost_held`.
    fn wait(&mut self, client: ClientId, work: Deferred)
        requires
            old(self).inv(),
            deferred_work_weight(work) == 1,
            deferred_item_wf(
                old(self).workload.owners.vals_spec(),
                old(self).workload.owners.map_view(),
                old(self).store.blocks@,
                work,
            ),
            forall|b: BlockId| #[trigger] held_at(old(self)._ghost_held@, b) >= deferred_refs(work, b),
            forall|b: BlockId| #[trigger] held_at(old(self)._ghost_priv@, b) + deferred_refs(work, b)
                <= held_at(old(self)._ghost_held@, b),
            forall|b: BlockId| #[trigger] held_at(old(self)._ghost_commit@, b) >= deferred_commit_refs(work, b),
            forall|b: BlockId| #[trigger] held_at(old(self)._ghost_commit@, b) + deferred_refs(work, b)
                <= held_at(old(self)._ghost_held@, b) + deferred_commit_refs(work, b),
        ensures
            final(self).inv(),
            forall|b: BlockId| #[trigger] held_at(final(self)._ghost_held@, b) + deferred_refs(work, b)
                == held_at(old(self)._ghost_held@, b),
            forall|b: BlockId| #[trigger] held_at(final(self)._ghost_commit@, b) + deferred_commit_refs(work, b)
                == held_at(old(self)._ghost_commit@, b),
            final(self)._ghost_priv@ == old(self)._ghost_priv@,
            keeps_pending_commits(*old(self), *final(self)),
            keeps_outputs(*old(self), *final(self)),
            final(self).workload.now == old(self).workload.now,
            final(self).topology.regions@.len() == old(self).topology.regions@.len(),
            final(self).workload.owners == old(self).workload.owners,
            groups_deferred_weight(final(self).workload.groups.vals_spec())
                <= groups_deferred_weight(old(self).workload.groups.vals_spec()) + 1,
            super::borrows_preserved(*old(self), *final(self)),
            super::live_copies_preserved(*old(self), *final(self)),
            super::closed_sessions_placing_clean(*old(self), *final(self)),
    {
        let to = match &work {
            Deferred::Replicate { to, .. } => *to,
            _ => {
                self.drop_deferred(work);
                proof {
                    super::lemma_reclaim_frame_preserves(*old(self), *self);
                    super::lemma_reclaim_frame_closed_placing(*old(self), *self);
                }
                return;
            }
        };
        if let Some(gidx) = self.workload.groups_find(client, to) {
            proof {
                self.workload.groups.lemma_wf_facts();
            }
            let ghost pre_groups = self.workload.groups.vals_spec();
            let ghost pre_def = self.workload.groups.vals_spec()[gidx as int].deferred@;
            let ghost pre_gh = self._ghost_held@;
            let ghost pre_gc = self._ghost_commit@;
            let ghost ins_work = work;
            let mut grp = Group::new(0, 0, Vec::new());
            self.workload.groups.swap_val(gidx, &mut grp);
            grp.deferred.insert(0, (0, work));
            let ghost new_grp = grp;
            self.workload.groups.swap_val(gidx, &mut grp);
            proof {
                self._ghost_held = Ghost(held_map_sub(pre_gh, |b: BlockId| deferred_refs(ins_work, b)));
                assert(self.workload.groups.vals_spec() =~= pre_groups.update(gidx as int, new_grp));
                lemma_immutable_partners_wf_frame(self.topology.regions@, self.topology.regions@, pre_groups, self.workload.groups.vals_spec());
                assert(new_grp.deferred@ =~= pre_def.insert(0, (0u64, ins_work)));
                lemma_deferred_list_weight_insert(pre_def, 0, (0u64, ins_work));
                lemma_groups_weight_update(pre_groups, gidx as int, new_grp);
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
                        pre_groups,
                        self.store.holds.vals_spec(),
                        self.handoffs.borrows.vals_spec(),
                        self.paging.placing.vals_spec(),
                        self.workload.copies.vals_spec(),
                        self.handoffs.imported_sources.vals_spec(),
                        b,
                    ));
                    lemma_seq_sum_insert(pre_def, 0, (0u64, ins_work), f_deferred_pair_refs(b));
                    lemma_seq_sum_update(pre_groups, gidx as int, new_grp, f_group_refs(b));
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
                            pre_groups,
                            self.store.holds.vals_spec(),
                            self.workload.copies.vals_spec(),
                            self.handoffs.imported_sources.vals_spec(),
                            pre_gh,
                            self._ghost_priv@,
                            pre_gc,
                            b,
                        ));
                        assert(deferred_commit_refs(ins_work, b) == 0);
                        lemma_seq_sum_insert(pre_def, 0, (0u64, ins_work), f_deferred_pair_commit_refs(b));
                        lemma_seq_sum_update(pre_groups, gidx as int, new_grp, f_group_commit_refs(b));
                    };
                };
                assert(deferred_commits_wf(
                    self.workload.groups.vals_spec(),
                    self.workload.owners.vals_spec(),
                    self.workload.owners.map_view(),
                    self.store.blocks@,
                )) by {
                    assert forall|gi2: int, di2: int|
                        0 <= gi2 < self.workload.groups.vals_spec().len()
                            && 0 <= di2 < (#[trigger] self.workload.groups.vals_spec()[gi2]).deferred@.len()
                    implies deferred_item_wf(
                        self.workload.owners.vals_spec(),
                        self.workload.owners.map_view(),
                        self.store.blocks@,
                        (#[trigger] self.workload.groups.vals_spec()[gi2].deferred@[di2]).1,
                    ) by {
                        if gi2 == gidx as int {
                            if di2 == 0 {
                                assert(new_grp.deferred@[0].1 == ins_work);
                            } else {
                                assert(new_grp.deferred@[di2] == pre_def[di2 - 1]);
                            }
                        } else {
                            assert(self.workload.groups.vals_spec()[gi2] == pre_groups[gi2]);
                        }
                    };
                };
                assert(memories_indices_wf(self.workload.groups.vals_spec(), self.topology.regions@)) by {
                    assert forall|gi2: int| 0 <= gi2 < self.workload.groups.vals_spec().len() implies
                        (#[trigger] self.workload.groups.vals_spec()[gi2]).memory < 64
                    by {
                        if gi2 == gidx as int {
                            assert(self.workload.groups.vals_spec()[gi2].memory == pre_groups[gi2].memory);
                        } else {
                            assert(self.workload.groups.vals_spec()[gi2] == pre_groups[gi2]);
                        }
                    };
                };
                assert(super::borrows_preserved(*old(self), *self)) by {
                    assert forall|k: (u64, ClientId, OwnerId)|
                        #[trigger] old(self).handoffs.borrows.dom_spec().contains(k)
                    implies ({
                        &&& self.handoffs.borrows.dom_spec().contains(k)
                        &&& forall|bid: BlockId|
                            bid_seq_count(old(self).handoffs.borrows.map_view()[k]@, bid) > 0 ==> {
                                &&& bid_seq_count(self.handoffs.borrows.map_view()[k]@, bid) > 0
                                &&& (bid as int) < old(self).store.blocks@.len()
                                &&& (bid as int) < self.store.blocks@.len()
                                &&& old(self).store.blocks@[bid as int].is_some()
                                &&& self.store.blocks@[bid as int].is_some()
                                &&& self.store.blocks@[bid as int].unwrap().runs@
                                    == old(self).store.blocks@[bid as int].unwrap().runs@
                            }
                    }) by {
                        assert forall|bid: BlockId|
                            bid_seq_count(old(self).handoffs.borrows.map_view()[k]@, bid) > 0
                        implies ({
                            &&& bid_seq_count(self.handoffs.borrows.map_view()[k]@, bid) > 0
                            &&& (bid as int) < old(self).store.blocks@.len()
                            &&& (bid as int) < self.store.blocks@.len()
                            &&& old(self).store.blocks@[bid as int].is_some()
                            &&& self.store.blocks@[bid as int].is_some()
                            &&& self.store.blocks@[bid as int].unwrap().runs@
                                == old(self).store.blocks@[bid as int].unwrap().runs@
                        }) by {
                            super::lemma_borrow_bid_live(*old(self), k, bid);
                        };
                    };
                };
                assert(super::live_copies_preserved(*old(self), *self)) by {
                    assert forall|t: (QueueId, RequestId)|
                        #[trigger] super::copy_task_live(*old(self), t)
                    implies ({
                        &&& super::copy_task_live(*self, t)
                        &&& super::copy_list_refs_eq(
                            old(self).workload.copies.map_view()[t]@,
                            self.workload.copies.map_view()[t]@,
                        )
                        &&& forall|bid: BlockId|
                            copy_list_refs(old(self).workload.copies.map_view()[t]@, bid) > 0 ==> {
                                &&& (bid as int) < old(self).store.blocks@.len()
                                &&& (bid as int) < self.store.blocks@.len()
                                &&& old(self).store.blocks@[bid as int].is_some()
                                &&& self.store.blocks@[bid as int].is_some()
                                &&& self.store.blocks@[bid as int].unwrap().runs@
                                    == old(self).store.blocks@[bid as int].unwrap().runs@
                            }
                    }) by {
                        assert(!super::deferred_is_finish_for(ins_work, t));
                        assert(!super::task_has_deferred_finish(self.workload.groups, t)) by {
                            if super::task_has_deferred_finish(self.workload.groups, t) {
                                let gi2 = choose|gi2: int|
                                    0 <= gi2 < self.workload.groups.vals_spec().len()
                                        && exists|di2: int|
                                            0 <= di2 < (#[trigger] self.workload.groups.vals_spec()[gi2]).deferred@.len()
                                                && super::deferred_is_finish_for(
                                                    (#[trigger] self.workload.groups.vals_spec()[gi2].deferred@[di2]).1,
                                                    t,
                                                );
                                let di2 = choose|di2: int|
                                    0 <= di2 < self.workload.groups.vals_spec()[gi2].deferred@.len()
                                        && super::deferred_is_finish_for(
                                            (#[trigger] self.workload.groups.vals_spec()[gi2].deferred@[di2]).1,
                                            t,
                                        );
                                if gi2 == gidx as int {
                                    if di2 == 0 {
                                        assert(new_grp.deferred@[0].1 == ins_work);
                                    } else {
                                        assert(pre_groups[gi2].deferred@[di2 - 1] == new_grp.deferred@[di2]);
                                    }
                                } else {
                                    assert(pre_groups[gi2] == self.workload.groups.vals_spec()[gi2]);
                                }
                                assert(super::task_has_deferred_finish(old(self).workload.groups, t));
                            }
                        };
                        assert forall|bid: BlockId|
                            copy_list_refs(old(self).workload.copies.map_view()[t]@, bid) > 0
                        implies ({
                            &&& (bid as int) < old(self).store.blocks@.len()
                            &&& (bid as int) < self.store.blocks@.len()
                            &&& old(self).store.blocks@[bid as int].is_some()
                            &&& self.store.blocks@[bid as int].is_some()
                            &&& self.store.blocks@[bid as int].unwrap().runs@
                                == old(self).store.blocks@[bid as int].unwrap().runs@
                        }) by {
                            super::lemma_copy_bid_live(*old(self), t, bid);
                        };
                    };
                };
            }
        } else {
            self.drop_deferred(work);
            proof {
                super::lemma_reclaim_frame_preserves(*old(self), *self);
                super::lemma_reclaim_frame_closed_placing(*old(self), *self);
            }
        }
    }

    /// Records what a group's workers wrote into its `completed` word.
    pub(crate) fn advance(&mut self, client: ClientId, group: GroupId, completed: u64)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            keeps_held(*old(self), *final(self)),
            keeps_outputs(*old(self), *final(self)),
            final(self).now_spec() == old(self).now_spec(),
            final(self).num_regions_spec() == old(self).num_regions_spec(),
    {
        if let Some(gidx) = self.workload.groups_find(client, group) {
            if completed > self.workload.groups.val_at(gidx).completed {
                let ghost pre_groups = self.workload.groups.vals_spec();
                let mut grp = Group::new(0, 0, Vec::new());
                self.workload.groups.swap_val(gidx, &mut grp);
                grp.completed = completed;
                let ghost new_grp = grp;
                self.workload.groups.swap_val(gidx, &mut grp);
                proof {
                    assert(self.workload.groups.vals_spec() =~= pre_groups.update(gidx as int, new_grp));
                    lemma_immutable_partners_wf_frame(self.topology.regions@, self.topology.regions@, pre_groups, self.workload.groups.vals_spec());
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
                            self.workload.owners.vals_spec(),
                            pre_groups,
                            self.store.holds.vals_spec(),
                            self.handoffs.borrows.vals_spec(),
                            self.paging.placing.vals_spec(),
                            self.workload.copies.vals_spec(),
                            self.handoffs.imported_sources.vals_spec(),
                            b,
                        ));
                        assert(self.workload.groups.vals_spec() =~= pre_groups.update(gidx as int, new_grp));
                        lemma_seq_sum_update(pre_groups, gidx as int, new_grp, f_group_refs(b));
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
                                pre_groups,
                                self.store.holds.vals_spec(),
                                self.workload.copies.vals_spec(),
                                self.handoffs.imported_sources.vals_spec(),
                                self._ghost_held@,
                                self._ghost_priv@,
                                self._ghost_commit@,
                                b,
                            ));
                            assert(self.workload.groups.vals_spec() =~= pre_groups.update(gidx as int, new_grp));
                            lemma_seq_sum_update(pre_groups, gidx as int, new_grp, f_group_commit_refs(b));
                        };
                    };
                    assert(deferred_commits_wf(
                        self.workload.groups.vals_spec(),
                        self.workload.owners.vals_spec(),
                        self.workload.owners.map_view(),
                        self.store.blocks@,
                    )) by {
                        assert forall|gi2: int, di2: int|
                            0 <= gi2 < self.workload.groups.vals_spec().len()
                                && 0 <= di2 < (#[trigger] self.workload.groups.vals_spec()[gi2]).deferred@.len()
                        implies deferred_item_wf(
                            self.workload.owners.vals_spec(),
                            self.workload.owners.map_view(),
                            self.store.blocks@,
                            (#[trigger] self.workload.groups.vals_spec()[gi2].deferred@[di2]).1,
                        ) by {
                            assert(self.workload.groups.vals_spec()[gi2].deferred@ == pre_groups[gi2].deferred@);
                        };
                    };
                    assert(memories_indices_wf(self.workload.groups.vals_spec(), self.topology.regions@)) by {
                        assert forall|gi2: int| 0 <= gi2 < self.workload.groups.vals_spec().len() implies
                            (#[trigger] self.workload.groups.vals_spec()[gi2]).memory < 64
                        by {
                            assert(self.workload.groups.vals_spec()[gi2].memory == pre_groups[gi2].memory);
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
            held_eq(final(self)._ghost_held@, old(self)._ghost_held@),
            held_eq(final(self)._ghost_priv@, old(self)._ghost_priv@),
            held_eq(final(self)._ghost_commit@, old(self)._ghost_commit@),
            keeps_outputs(*old(self), *final(self)),
            final(self).workload.now == old(self).workload.now,
            final(self).topology.regions@.len() == old(self).topology.regions@.len(),
            final(self).workload.owners.dom_spec() =~= old(self).workload.owners.dom_spec(),
            super::borrows_preserved(*old(self), *final(self)),
            super::live_copies_preserved(*old(self), *final(self)),
            super::closed_sessions_placing_clean(*old(self), *final(self)),
    {
        self.settle_loop();
        let ghost after_loop = *self;
        self.return_due();
        let ghost after_ret = *self;
        proof {
            super::lemma_reclaim_frame_preserves(after_loop, after_ret);
            super::lemma_reclaim_frame_closed_placing(after_loop, after_ret);
            super::lemma_closed_sessions_placing_clean_trans(*old(self), after_loop, after_ret);
            super::lemma_borrows_preserved_trans(*old(self), after_loop, after_ret);
            super::lemma_live_copies_preserved_trans(*old(self), after_loop, after_ret);
        }
        self.advance_all_follows();
        proof {
            super::lemma_closed_sessions_placing_clean_trans(*old(self), after_ret, *self);
            super::lemma_borrows_preserved_trans(*old(self), after_ret, *self);
            super::lemma_live_copies_preserved_trans(*old(self), after_ret, *self);
        }
    }

    fn settle_loop(&mut self)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            held_eq(final(self)._ghost_held@, old(self)._ghost_held@),
            held_eq(final(self)._ghost_priv@, old(self)._ghost_priv@),
            held_eq(final(self)._ghost_commit@, old(self)._ghost_commit@),
            keeps_outputs(*old(self), *final(self)),
            final(self).workload.now == old(self).workload.now,
            final(self).topology.regions@.len() == old(self).topology.regions@.len(),
            final(self).workload.owners.dom_spec() =~= old(self).workload.owners.dom_spec(),
            super::borrows_preserved(*old(self), *final(self)),
            super::live_copies_preserved(*old(self), *final(self)),
            super::closed_sessions_placing_clean(*old(self), *final(self)),
    {
        let ghost orig_gh = self._ghost_held@;
        let ghost orig_gp = self._ghost_priv@;
        let ghost orig_gc = self._ghost_commit@;
        proof {
            super::lemma_preserved_refl(*self);
            super::lemma_closed_sessions_placing_clean_refl(*self);
        }
        let mut keep_going = true;
        while keep_going
            invariant
                self.inv(),
                held_eq(self._ghost_held@, orig_gh),
                held_eq(self._ghost_priv@, orig_gp),
                held_eq(self._ghost_commit@, orig_gc),
                keeps_outputs(*old(self), *self),
                self.workload.now == old(self).workload.now,
                self.topology.regions@.len() == old(self).topology.regions@.len(),
                self.workload.owners.dom_spec() =~= old(self).workload.owners.dom_spec(),
                super::borrows_preserved(*old(self), *self),
                super::live_copies_preserved(*old(self), *self),
                super::closed_sessions_placing_clean(*old(self), *self),
            decreases groups_deferred_weight(self.workload.groups.vals_spec()), if keep_going { 1int } else { 0int },
        {
            let ghost iter_start = *self;
            let ghost start_weight = groups_deferred_weight(self.workload.groups.vals_spec());
            let ghost n_groups = self.workload.groups.keys_spec().len();
            proof {
                assert forall|b: BlockId| #[trigger] held_at(orig_gp, b) <= held_at(orig_gh, b)
                by {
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
                        b,
                    ));
                };
                assert forall|b: BlockId| #[trigger] held_at(orig_gc, b) <= held_at(orig_gh, b)
                by {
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
                        b,
                    ));
                };
            }
            let mut due: FifoQueue<(ClientId, Deferred)> = FifoQueue::new();
            let mut gi: usize = 0;
            while gi < self.workload.groups.len()
                invariant
                    self.inv(),
                    due.wf(),
                    keeps_outputs(*old(self), *self),
                    self.workload.now == old(self).workload.now,
                    self.topology.regions@.len() == old(self).topology.regions@.len(),
                    self.workload.owners.dom_spec() =~= old(self).workload.owners.dom_spec(),
                    self.workload.groups.keys_spec().len() == n_groups,
                    0 <= gi <= n_groups,
                    groups_deferred_weight(self.workload.groups.vals_spec()) + due_list_weight(due.view()) == start_weight,
                    held_eq(self._ghost_priv@, orig_gp),
                    forall|b: BlockId| #[trigger] held_at(orig_gp, b) <= held_at(orig_gh, b),
                    forall|b: BlockId| #[trigger] held_at(orig_gc, b) <= held_at(orig_gh, b),
                    forall|b: BlockId| #[trigger] held_at(self._ghost_held@, b)
                        == held_at(orig_gh, b) + seq_sum(due.view(), f_due_pair_refs(b)),
                    forall|b: BlockId| #[trigger] held_at(self._ghost_commit@, b)
                        == held_at(orig_gc, b) + seq_sum(due.view(), f_due_pair_commit_refs(b)),
                    forall|k: int| 0 <= k < due.view().len() ==> deferred_item_wf(
                        self.workload.owners.vals_spec(),
                        self.workload.owners.map_view(),
                        self.store.blocks@,
                        (#[trigger] due.view()[k]).1,
                    ),
                    self.handoffs.borrows == iter_start.handoffs.borrows,
                    self.store.blocks@ == iter_start.store.blocks@,
                    self.workload.copies == iter_start.workload.copies,
                    self.paging.placing == iter_start.paging.placing,
                    self.topology.sessions == iter_start.topology.sessions,
                    forall|t: (QueueId, RequestId)| #[trigger] super::copy_task_live(iter_start, t) ==>
                        !super::task_has_deferred_finish(self.workload.groups, t),
                    forall|t: (QueueId, RequestId), k: int|
                        #[trigger] super::copy_task_live(iter_start, t) && 0 <= k < due.view().len() ==>
                            !super::deferred_is_finish_for((#[trigger] due.view()[k]).1, t),
                decreases n_groups - gi,
            {
                let client = self.workload.groups.key_at(gi).0;
                let completed = self.workload.groups.val_at(gi).completed;
                while self.workload.groups.val_at(gi).deferred.len() > 0
                    && self.workload.groups.val_at(gi).deferred[0].0 <= completed
                    invariant
                        self.inv(),
                        due.wf(),
                        keeps_outputs(*old(self), *self),
                        self.workload.now == old(self).workload.now,
                        self.topology.regions@.len() == old(self).topology.regions@.len(),
                        self.workload.owners.dom_spec() =~= old(self).workload.owners.dom_spec(),
                        self.workload.groups.keys_spec().len() == n_groups,
                        self.workload.groups.vals_spec().len() == n_groups,
                        gi < n_groups,
                        groups_deferred_weight(self.workload.groups.vals_spec()) + due_list_weight(due.view()) == start_weight,
                        held_eq(self._ghost_priv@, orig_gp),
                        forall|b: BlockId| #[trigger] held_at(orig_gp, b) <= held_at(orig_gh, b),
                        forall|b: BlockId| #[trigger] held_at(orig_gc, b) <= held_at(orig_gh, b),
                        forall|b: BlockId| #[trigger] held_at(self._ghost_held@, b)
                            == held_at(orig_gh, b) + seq_sum(due.view(), f_due_pair_refs(b)),
                        forall|b: BlockId| #[trigger] held_at(self._ghost_commit@, b)
                            == held_at(orig_gc, b) + seq_sum(due.view(), f_due_pair_commit_refs(b)),
                        forall|k: int| 0 <= k < due.view().len() ==> deferred_item_wf(
                            self.workload.owners.vals_spec(),
                            self.workload.owners.map_view(),
                            self.store.blocks@,
                            (#[trigger] due.view()[k]).1,
                        ),
                        self.handoffs.borrows == iter_start.handoffs.borrows,
                        self.store.blocks@ == iter_start.store.blocks@,
                        self.workload.copies == iter_start.workload.copies,
                        self.paging.placing == iter_start.paging.placing,
                        self.topology.sessions == iter_start.topology.sessions,
                        forall|t: (QueueId, RequestId)| #[trigger] super::copy_task_live(iter_start, t) ==>
                            !super::task_has_deferred_finish(self.workload.groups, t),
                        forall|t: (QueueId, RequestId), k: int|
                            #[trigger] super::copy_task_live(iter_start, t) && 0 <= k < due.view().len() ==>
                                !super::deferred_is_finish_for((#[trigger] due.view()[k]).1, t),
                    decreases self.workload.groups.vals_spec()[gi as int].deferred@.len(),
                {
                    let ghost pre_pop_groups = self.workload.groups;
                    let ghost pre_groups = self.workload.groups.vals_spec();
                    let ghost pre_def = self.workload.groups.vals_spec()[gi as int].deferred@;
                    let ghost pre_due = due.view();
                    let ghost pre_gh = self._ghost_held@;
                    let ghost pre_gc = self._ghost_commit@;
                    let mut grp = Group::new(0, 0, Vec::new());
                    self.workload.groups.swap_val(gi, &mut grp);
                    let popped = grp.deferred.remove(0);
                    let ghost new_grp = grp;
                    self.workload.groups.swap_val(gi, &mut grp);
                    let ghost pop_w = popped.1;
                    due.push_back((client, popped.1));
                    proof {
                        self._ghost_held = Ghost(held_map_add(pre_gh, |b: BlockId| deferred_refs(pop_w, b)));
                        self._ghost_commit = Ghost(held_map_add(pre_gc, |b: BlockId| deferred_commit_refs(pop_w, b)));
                        assert(self.workload.groups.vals_spec() =~= pre_groups.update(gi as int, new_grp));
                        lemma_immutable_partners_wf_frame(self.topology.regions@, self.topology.regions@, pre_groups, self.workload.groups.vals_spec());
                        assert(new_grp.deferred@ =~= pre_def.remove(0));
                        lemma_deferred_list_weight_remove(pre_def, 0);
                        lemma_groups_weight_update(pre_groups, gi as int, new_grp);
                        assert(due.view().drop_last() =~= pre_due);
                        assert(due.view().last().1 == pop_w);
                        assert(deferred_item_wf(
                            self.workload.owners.vals_spec(),
                            self.workload.owners.map_view(),
                            self.store.blocks@,
                            pop_w,
                        )) by {
                            assert(pre_groups[gi as int].deferred@[0].1 == pop_w);
                        };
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
                                pre_groups,
                                self.store.holds.vals_spec(),
                                self.handoffs.borrows.vals_spec(),
                                self.paging.placing.vals_spec(),
                                self.workload.copies.vals_spec(),
                                self.handoffs.imported_sources.vals_spec(),
                                b,
                            ));
                            lemma_seq_sum_remove(pre_def, 0, f_deferred_pair_refs(b));
                            lemma_seq_sum_update(pre_groups, gi as int, new_grp, f_group_refs(b));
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
                                    pre_groups,
                                    self.store.holds.vals_spec(),
                                    self.workload.copies.vals_spec(),
                                    self.handoffs.imported_sources.vals_spec(),
                                    pre_gh,
                                    self._ghost_priv@,
                                    pre_gc,
                                    b,
                                ));
                                lemma_seq_sum_remove(pre_def, 0, f_deferred_pair_commit_refs(b));
                                lemma_seq_sum_update(pre_groups, gi as int, new_grp, f_group_commit_refs(b));
                            };
                        };
                        assert(deferred_commits_wf(
                            self.workload.groups.vals_spec(),
                            self.workload.owners.vals_spec(),
                            self.workload.owners.map_view(),
                            self.store.blocks@,
                        )) by {
                            assert forall|gi2: int, di2: int|
                                0 <= gi2 < self.workload.groups.vals_spec().len()
                                    && 0 <= di2 < (#[trigger] self.workload.groups.vals_spec()[gi2]).deferred@.len()
                            implies deferred_item_wf(
                                self.workload.owners.vals_spec(),
                                self.workload.owners.map_view(),
                                self.store.blocks@,
                                (#[trigger] self.workload.groups.vals_spec()[gi2].deferred@[di2]).1,
                            ) by {
                                if gi2 == gi as int {
                                    assert(new_grp.deferred@[di2] == pre_def[di2 + 1]);
                                } else {
                                    assert(self.workload.groups.vals_spec()[gi2] == pre_groups[gi2]);
                                }
                            };
                        };
                        assert(memories_indices_wf(self.workload.groups.vals_spec(), self.topology.regions@)) by {
                            assert forall|gi2: int| 0 <= gi2 < self.workload.groups.vals_spec().len() implies
                                (#[trigger] self.workload.groups.vals_spec()[gi2]).memory < 64
                            by {
                                if gi2 == gi as int {
                                    assert(self.workload.groups.vals_spec()[gi2].memory == pre_groups[gi2].memory);
                                } else {
                                    assert(self.workload.groups.vals_spec()[gi2] == pre_groups[gi2]);
                                }
                            };
                        };
                        assert forall|b: BlockId| #[trigger] held_at(self._ghost_held@, b)
                            == held_at(orig_gh, b) + seq_sum(due.view(), f_due_pair_refs(b))
                        by {
                            lemma_seq_sum_push(pre_due, (client, pop_w), f_due_pair_refs(b));
                        };
                        assert forall|b: BlockId| #[trigger] held_at(self._ghost_commit@, b)
                            == held_at(orig_gc, b) + seq_sum(due.view(), f_due_pair_commit_refs(b))
                        by {
                            lemma_seq_sum_push(pre_due, (client, pop_w), f_due_pair_commit_refs(b));
                        };
                        assert forall|t: (QueueId, RequestId)|
                            #[trigger] super::copy_task_live(iter_start, t)
                        implies !super::task_has_deferred_finish(self.workload.groups, t) by {
                            if super::task_has_deferred_finish(self.workload.groups, t) {
                                let gi2 = choose|gi2: int|
                                    0 <= gi2 < self.workload.groups.vals_spec().len()
                                        && exists|di2: int|
                                            0 <= di2 < (#[trigger] self.workload.groups.vals_spec()[gi2]).deferred@.len()
                                                && super::deferred_is_finish_for(
                                                    (#[trigger] self.workload.groups.vals_spec()[gi2].deferred@[di2]).1,
                                                    t,
                                                );
                                let di2 = choose|di2: int|
                                    0 <= di2 < self.workload.groups.vals_spec()[gi2].deferred@.len()
                                        && super::deferred_is_finish_for(
                                            (#[trigger] self.workload.groups.vals_spec()[gi2].deferred@[di2]).1,
                                            t,
                                        );
                                if gi2 == gi as int {
                                    assert(pre_pop_groups.vals_spec()[gi2].deferred@[di2 + 1] == new_grp.deferred@[di2]);
                                } else {
                                    assert(pre_pop_groups.vals_spec()[gi2] == self.workload.groups.vals_spec()[gi2]);
                                }
                                assert(super::task_has_deferred_finish(pre_pop_groups, t));
                            }
                        };
                        assert forall|t: (QueueId, RequestId), k: int|
                            #[trigger] super::copy_task_live(iter_start, t) && 0 <= k < due.view().len()
                        implies !super::deferred_is_finish_for((#[trigger] due.view()[k]).1, t) by {
                            if k < pre_due.len() {
                                assert(due.view()[k] == pre_due[k]);
                            } else {
                                assert(due.view()[k].1 == pop_w);
                                assert(pre_pop_groups.vals_spec()[gi as int].deferred@[0].1 == pop_w);
                                assert(!super::task_has_deferred_finish(pre_pop_groups, t));
                            }
                        };
                    }
                }
                gi = gi + 1;
            }

            proof {
                assert(super::borrows_preserved(iter_start, *self)) by {
                    assert forall|k: (u64, ClientId, OwnerId)|
                        #[trigger] iter_start.handoffs.borrows.dom_spec().contains(k)
                    implies ({
                        &&& self.handoffs.borrows.dom_spec().contains(k)
                        &&& forall|bid: BlockId|
                            bid_seq_count(iter_start.handoffs.borrows.map_view()[k]@, bid) > 0 ==> {
                                &&& bid_seq_count(self.handoffs.borrows.map_view()[k]@, bid) > 0
                                &&& (bid as int) < iter_start.store.blocks@.len()
                                &&& (bid as int) < self.store.blocks@.len()
                                &&& iter_start.store.blocks@[bid as int].is_some()
                                &&& self.store.blocks@[bid as int].is_some()
                                &&& self.store.blocks@[bid as int].unwrap().runs@
                                    == iter_start.store.blocks@[bid as int].unwrap().runs@
                            }
                    }) by {
                        assert forall|bid: BlockId|
                            bid_seq_count(iter_start.handoffs.borrows.map_view()[k]@, bid) > 0
                        implies ({
                            &&& bid_seq_count(self.handoffs.borrows.map_view()[k]@, bid) > 0
                            &&& (bid as int) < iter_start.store.blocks@.len()
                            &&& (bid as int) < self.store.blocks@.len()
                            &&& iter_start.store.blocks@[bid as int].is_some()
                            &&& self.store.blocks@[bid as int].is_some()
                            &&& self.store.blocks@[bid as int].unwrap().runs@
                                == iter_start.store.blocks@[bid as int].unwrap().runs@
                        }) by {
                            super::lemma_borrow_bid_live(iter_start, k, bid);
                        };
                    };
                };
                assert(super::live_copies_preserved(iter_start, *self)) by {
                    assert forall|t: (QueueId, RequestId)|
                        #[trigger] super::copy_task_live(iter_start, t)
                    implies ({
                        &&& super::copy_task_live(*self, t)
                        &&& super::copy_list_refs_eq(
                            iter_start.workload.copies.map_view()[t]@,
                            self.workload.copies.map_view()[t]@,
                        )
                        &&& forall|bid: BlockId|
                            copy_list_refs(iter_start.workload.copies.map_view()[t]@, bid) > 0 ==> {
                                &&& (bid as int) < iter_start.store.blocks@.len()
                                &&& (bid as int) < self.store.blocks@.len()
                                &&& iter_start.store.blocks@[bid as int].is_some()
                                &&& self.store.blocks@[bid as int].is_some()
                                &&& self.store.blocks@[bid as int].unwrap().runs@
                                    == iter_start.store.blocks@[bid as int].unwrap().runs@
                            }
                    }) by {
                        assert forall|bid: BlockId|
                            copy_list_refs(iter_start.workload.copies.map_view()[t]@, bid) > 0
                        implies ({
                            &&& (bid as int) < iter_start.store.blocks@.len()
                            &&& (bid as int) < self.store.blocks@.len()
                            &&& iter_start.store.blocks@[bid as int].is_some()
                            &&& self.store.blocks@[bid as int].is_some()
                            &&& self.store.blocks@[bid as int].unwrap().runs@
                                == iter_start.store.blocks@[bid as int].unwrap().runs@
                        }) by {
                            super::lemma_copy_bid_live(iter_start, t, bid);
                        };
                    };
                };
            }

            let mut progress = false;
            while due.len() > 0
                invariant
                    self.inv(),
                    due.wf(),
                    keeps_outputs(*old(self), *self),
                    self.workload.now == old(self).workload.now,
                    self.topology.regions@.len() == old(self).topology.regions@.len(),
                    self.workload.owners.dom_spec() =~= old(self).workload.owners.dom_spec(),
                    groups_deferred_weight(self.workload.groups.vals_spec()) + due_list_weight(due.view()) <= start_weight,
                    progress ==> groups_deferred_weight(self.workload.groups.vals_spec()) + due_list_weight(due.view()) < start_weight,
                    held_eq(self._ghost_priv@, orig_gp),
                    forall|b: BlockId| #[trigger] held_at(orig_gp, b) <= held_at(orig_gh, b),
                    forall|b: BlockId| #[trigger] held_at(orig_gc, b) <= held_at(orig_gh, b),
                    forall|b: BlockId| #[trigger] held_at(self._ghost_held@, b)
                        == held_at(orig_gh, b) + seq_sum(due.view(), f_due_pair_refs(b)),
                    forall|b: BlockId| #[trigger] held_at(self._ghost_commit@, b)
                        == held_at(orig_gc, b) + seq_sum(due.view(), f_due_pair_commit_refs(b)),
                    forall|k: int| 0 <= k < due.view().len() ==> deferred_item_wf(
                        self.workload.owners.vals_spec(),
                        self.workload.owners.map_view(),
                        self.store.blocks@,
                        (#[trigger] due.view()[k]).1,
                    ),
                    super::borrows_preserved(iter_start, *self),
                    super::live_copies_preserved(iter_start, *self),
                    super::closed_sessions_placing_clean(iter_start, *self),
                    forall|t: (QueueId, RequestId), k: int|
                        #[trigger] super::copy_task_live(iter_start, t) && 0 <= k < due.view().len() ==>
                            !super::deferred_is_finish_for((#[trigger] due.view()[k]).1, t),
                decreases due.view().len(),
            {
                let ghost pre_due = due.view();
                let ghost pre_w = groups_deferred_weight(self.workload.groups.vals_spec());
                if let Some((client, work)) = due.pop_front() {
                    proof {
                        assert(due.view() =~= pre_due.remove(0));
                        lemma_due_list_weight_remove_zero(pre_due);
                        assert(pre_due[0].1 == work);
                        assert(deferred_item_wf(
                            self.workload.owners.vals_spec(),
                            self.workload.owners.map_view(),
                            self.store.blocks@,
                            work,
                        ));
                        assert forall|k: int| 0 <= k < due.view().len() implies deferred_item_wf(
                            self.workload.owners.vals_spec(),
                            self.workload.owners.map_view(),
                            self.store.blocks@,
                            (#[trigger] due.view()[k]).1,
                        ) by {
                            assert(due.view()[k] == pre_due[k + 1]);
                        };
                        assert forall|b: BlockId| #[trigger] held_at(self._ghost_held@, b)
                            == held_at(orig_gh, b) + seq_sum(due.view(), f_due_pair_refs(b)) + deferred_refs(work, b)
                        by {
                            lemma_seq_sum_remove(pre_due, 0, f_due_pair_refs(b));
                        };
                        assert forall|b: BlockId| #[trigger] held_at(self._ghost_commit@, b)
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
                        | Deferred::Seal { rest, .. }
                        | Deferred::Lend { rest, .. }
                        | Deferred::Finish { rest, .. }
                        | Deferred::Replicate { rest, .. } => crate::collections::copy_vec(rest),
                        Deferred::Release { .. } => Vec::new(),
                    };
                    let ghost before_step = *self;
                    let ghost step_work = work;
                    proof {
                        assert forall|t: (QueueId, RequestId)|
                            #[trigger] super::copy_task_live(iter_start, t)
                        implies !super::deferred_is_finish_for(step_work, t) by {
                            assert(pre_due[0].1 == step_work);
                        };
                        assert forall|t: (QueueId, RequestId), k: int|
                            #[trigger] super::copy_task_live(iter_start, t) && 0 <= k < due.view().len()
                        implies !super::deferred_is_finish_for((#[trigger] due.view()[k]).1, t) by {
                            assert(due.view()[k] == pre_due[k + 1]);
                        };
                    }
                    if rest.len() > 0 {
                        // The stamp of one group is reached: on to the next.
                        self.defer(client, rest, work);
                        proof {
                            super::lemma_closed_sessions_placing_clean_trans(
                                iter_start,
                                before_step,
                                *self,
                            );
                            super::lemma_borrows_preserved_trans(iter_start, before_step, *self);
                            super::lemma_live_copies_preserved_step_except_finish(
                                iter_start,
                                before_step,
                                *self,
                                step_work,
                            );
                        }
                        progress = true;
                    } else {
                        match self.effect(work) {
                            Some(waits) => {
                                let ghost mid_step = *self;
                                self.wait(client, waits);
                                proof {
                                    assert(keeps_pending_commits(before_step, *self)) by {
                                        assert(keeps_pending_commits(before_step, mid_step));
                                        assert(keeps_pending_commits(mid_step, *self));
                                    };
                                    super::lemma_closed_sessions_placing_clean_trans(
                                        before_step,
                                        mid_step,
                                        *self,
                                    );
                                    super::lemma_closed_sessions_placing_clean_trans(
                                        iter_start,
                                        before_step,
                                        *self,
                                    );
                                    super::lemma_borrows_preserved_trans(before_step, mid_step, *self);
                                    super::lemma_borrows_preserved_trans(iter_start, before_step, *self);
                                    super::lemma_live_copies_except_finish_trans(
                                        before_step,
                                        mid_step,
                                        *self,
                                        step_work,
                                    );
                                    super::lemma_live_copies_preserved_step_except_finish(
                                        iter_start,
                                        before_step,
                                        *self,
                                        step_work,
                                    );
                                }
                            }
                            None => {
                                proof {
                                    super::lemma_closed_sessions_placing_clean_trans(
                                        iter_start,
                                        before_step,
                                        *self,
                                    );
                                    super::lemma_borrows_preserved_trans(iter_start, before_step, *self);
                                    super::lemma_live_copies_preserved_step_except_finish(
                                        iter_start,
                                        before_step,
                                        *self,
                                        step_work,
                                    );
                                }
                                progress = true;
                            }
                        }
                    }
                    proof {
                        assert forall|k: int| 0 <= k < due.view().len() implies deferred_item_wf(
                            self.workload.owners.vals_spec(),
                            self.workload.owners.map_view(),
                            self.store.blocks@,
                            (#[trigger] due.view()[k]).1,
                        ) by {
                            let dk = due.view()[k].1;
                            assert(deferred_item_wf(
                                before_step.workload.owners.vals_spec(),
                                before_step.workload.owners.map_view(),
                                before_step.store.blocks@,
                                dk,
                            ));
                            match dk {
                                Deferred::Commit { block: bk, .. }
                                | Deferred::Seal { block: bk, .. } => {
                                    lemma_seq_sum_at(due.view(), k, f_due_pair_commit_refs(bk));
                                    assert(held_at(self._ghost_commit@, bk) >= 1);
                                }
                                _ => {}
                            }
                        };
                    }
                }
            }
            proof {
                super::lemma_closed_sessions_placing_clean_trans(*old(self), iter_start, *self);
                super::lemma_borrows_preserved_trans(*old(self), iter_start, *self);
                super::lemma_live_copies_preserved_trans(*old(self), iter_start, *self);
            }
            keep_going = progress;
        }
    }

    /// Deferred work takes effect: every stamp it waited for is reached.
    /// Returns a crossing that cannot start yet (with `rest` empty, weight 1, keeping its ref).
    fn effect(&mut self, work: Deferred) -> (res: Option<Deferred>)
        requires
            old(self).inv(),
            deferred_item_wf(
                old(self).workload.owners.vals_spec(),
                old(self).workload.owners.map_view(),
                old(self).store.blocks@,
                work,
            ),
            forall|b: BlockId| #[trigger] held_at(old(self)._ghost_held@, b) >= deferred_refs(work, b),
            forall|b: BlockId| #[trigger] held_at(old(self)._ghost_priv@, b) + deferred_refs(work, b)
                <= held_at(old(self)._ghost_held@, b),
            forall|b: BlockId| #[trigger] held_at(old(self)._ghost_commit@, b) >= deferred_commit_refs(work, b),
            forall|b: BlockId| #[trigger] held_at(old(self)._ghost_commit@, b) + deferred_refs(work, b)
                <= held_at(old(self)._ghost_held@, b) + deferred_commit_refs(work, b),
        ensures
            final(self).inv(),
            forall|b: BlockId| #[trigger] held_at(final(self)._ghost_held@, b) + deferred_refs(work, b)
                == held_at(old(self)._ghost_held@, b)
                    + match res { Some(w) => deferred_refs(w, b), None => 0nat },
            forall|b: BlockId| #[trigger] held_at(final(self)._ghost_commit@, b) + deferred_commit_refs(work, b)
                == held_at(old(self)._ghost_commit@, b),
            held_eq(final(self)._ghost_priv@, old(self)._ghost_priv@),
            keeps_pending_commits(*old(self), *final(self)),
            keeps_outputs(*old(self), *final(self)),
            final(self).workload.now == old(self).workload.now,
            final(self).topology.regions@.len() == old(self).topology.regions@.len(),
            final(self).workload.groups == old(self).workload.groups,
            final(self).workload.owners.dom_spec() =~= old(self).workload.owners.dom_spec(),
            match res {
                Some(w) => deferred_work_weight(w) == 1
                    && (forall|b: BlockId| deferred_commit_refs(w, b) == 0)
                    && deferred_item_wf(
                        final(self).workload.owners.vals_spec(),
                        final(self).workload.owners.map_view(),
                        final(self).store.blocks@,
                        w,
                    ),
                None => true,
            },
            super::borrows_preserved(*old(self), *final(self)),
            super::live_copies_preserved_except_finish(*old(self), *final(self), work),
            super::closed_sessions_placing_clean(*old(self), *final(self)),
    {
        let ghost orig_work = work;
        let ghost pre_gh = self._ghost_held@;
        let ghost pre_gp = self._ghost_priv@;
        let ghost pre_gc = self._ghost_commit@;
        match work {
            Deferred::Release { blocks } => {
                let mut i: usize = 0;
                while i < blocks.len()
                    invariant
                        self.inv(),
                        keeps_pending_commits(*old(self), *self),
                        keeps_outputs(*old(self), *self),
                        super::reclaim_frame(*old(self), *self),
                        self.workload.owners.dom_spec() =~= old(self).workload.owners.dom_spec(),
                        self.topology.sessions == old(self).topology.sessions,
                        self.workload.now == old(self).workload.now,
                        self.topology.regions@.len() == old(self).topology.regions@.len(),
                        self.workload.groups == old(self).workload.groups,
                        self._ghost_priv@ == pre_gp,
                        self._ghost_commit@ == pre_gc,
                        0 <= i <= blocks@.len(),
                        forall|b: BlockId| #[trigger] held_at(self._ghost_held@, b)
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
                        assert(held_at(self._ghost_held@, blocks@[i as int]) >= 1);
                    }
                    self.reclaim(blocks[i]);
                    proof {
                        assert(blocks@.subrange(0, i + 1).drop_last() =~= blocks@.subrange(0, i as int));
                        assert(blocks@.subrange(0, i + 1).last() == blocks@[i as int]);
                        assert forall|b: BlockId| #[trigger] held_at(self._ghost_held@, b)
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
                    super::lemma_reclaim_frame_preserves(*old(self), *self);
                    super::lemma_reclaim_frame_closed_placing(*old(self), *self);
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
                let completion = self.share(queue, owner, class, at, block, key, tokens);
                self.complete(queue, request, completion);
                proof {
                    super::lemma_reclaim_frame_preserves(*old(self), *self);
                    super::lemma_reclaim_frame_closed_placing(*old(self), *self);
                }
                None
            }
            Deferred::Seal {
                queue,
                request,
                block,
                ..
            } => {
                let completion = self.seal_block(block);
                self.complete(queue, request, completion);
                proof {
                    super::lemma_reclaim_frame_preserves(*old(self), *self);
                    super::lemma_reclaim_frame_closed_placing(*old(self), *self);
                }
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
                proof {
                    assert forall|t: (QueueId, RequestId)|
                        #[trigger] super::copy_task_live(*old(self), t)
                            && !super::deferred_is_finish_for(orig_work, t)
                    implies ({
                        &&& self.workload.copies.dom_spec().contains(t)
                        &&& self.workload.copies.map_view()[t] == old(self).workload.copies.map_view()[t]
                    }) by {
                        assert(t != (queue, copy));
                    };
                    super::lemma_finished_frame_preserves(*old(self), *self, orig_work);
                }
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
                proof {
                    super::lemma_reclaim_frame_preserves(*old(self), *self);
                    super::lemma_reclaim_frame_closed_placing(*old(self), *self);
                }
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

    /// A seal takes effect: the private block's bytes are final (`Block::committed = true`) without
    /// publishing a shared prefix-cache entry, so handover (`Owners`, `Follow`, `Take`) can copy or
    /// adopt it while the prefix cache stays untouched.
    /// Consumes the seal's 1 reference to `block` from `ghost_held` and 1 token from `ghost_commit`.
    #[verifier::spinoff_prover]
    fn seal_block(&mut self, block: BlockId) -> Completion
        requires
            old(self).inv(),
            held_at(old(self)._ghost_held@, block) >= 1,
            held_at(old(self)._ghost_commit@, block) >= 1,
            (block as int) < old(self).store.blocks@.len(),
            old(self).store.blocks@[block as int].is_some(),
            old(self).store.blocks@[block as int].unwrap().valid.nonempty_spec(),
            old(self).store.blocks@[block as int].unwrap().has_storage_spec(),
        ensures
            final(self).inv(),
            held_eq(final(self)._ghost_held@, held_dec(old(self)._ghost_held@, block, 1)),
            held_eq(final(self)._ghost_commit@, held_dec(old(self)._ghost_commit@, block, 1)),
            final(self)._ghost_priv@ == old(self)._ghost_priv@,
            keeps_pending_commits(*old(self), *final(self)),
            keeps_outputs(*old(self), *final(self)),
            final(self).workload.now == old(self).workload.now,
            final(self).topology.regions@.len() == old(self).topology.regions@.len(),
            final(self).workload.groups == old(self).workload.groups,
            final(self).workload.owners.dom_spec() =~= old(self).workload.owners.dom_spec(),
            final(self).topology.sessions == old(self).topology.sessions,
            super::reclaim_frame(*old(self), *final(self)),
    {
        self.disown_block(block);
        proof {
            let ghost pre_gc = self._ghost_commit@;
            assert(block_roles_ok_fields(
                self.store.cache.vals_spec(),
                self.workload.owners.vals_spec(),
                self.workload.groups.vals_spec(),
                self.store.holds.vals_spec(),
                self.workload.copies.vals_spec(),
                self.handoffs.imported_sources.vals_spec(),
                self._ghost_held@,
                self._ghost_priv@,
                pre_gc,
                block,
            ));
            self._ghost_commit = Ghost(held_dec(pre_gc, block, 1));
            lemma_roles_ok_drop_ghost_commit(
                self.store.cache.vals_spec(),
                self.workload.owners.vals_spec(),
                self.workload.groups.vals_spec(),
                self.store.holds.vals_spec(),
                self.workload.copies.vals_spec(),
                self.handoffs.imported_sources.vals_spec(),
                self._ghost_held@,
                self._ghost_priv@,
                pre_gc,
                block,
            );
        }
        self.set_block_committed(block);
        self.reclaim(block);
        Completion::Done
    }

    /// A commit takes effect: the private block becomes shared under its key.
    /// Consumes the commit's 1 reference to `block` from `ghost_held` and 1 token from `ghost_commit`.
    #[allow(clippy::too_many_arguments)]
    #[verifier::spinoff_prover]
    fn share(
        &mut self,
        queue: QueueId,
        owner: OwnerId,
        class: u8,
        at: u32,
        block: BlockId,
        key: Key,
        tokens: u16,
    ) -> Completion
        requires
            old(self).inv(),
            held_at(old(self)._ghost_held@, block) >= 1,
            held_at(old(self)._ghost_commit@, block) >= 1,
            (block as int) < old(self).store.blocks@.len(),
            old(self).store.blocks@[block as int].is_some(),
            old(self).store.blocks@[block as int].unwrap().valid.nonempty_spec(),
            old(self).store.blocks@[block as int].unwrap().has_storage_spec(),
            owner_priv_at_ok(
                old(self).workload.owners.vals_spec(),
                old(self).workload.owners.map_view(),
                queue.0,
                owner,
                class,
                at,
                block,
            ),
        ensures
            final(self).inv(),
            held_eq(final(self)._ghost_held@, held_dec(old(self)._ghost_held@, block, 1)),
            held_eq(final(self)._ghost_commit@, held_dec(old(self)._ghost_commit@, block, 1)),
            final(self)._ghost_priv@ == old(self)._ghost_priv@,
            keeps_pending_commits(*old(self), *final(self)),
            keeps_outputs(*old(self), *final(self)),
            final(self).workload.now == old(self).workload.now,
            final(self).topology.regions@.len() == old(self).topology.regions@.len(),
            final(self).workload.groups == old(self).workload.groups,
            final(self).workload.owners.dom_spec() =~= old(self).workload.owners.dom_spec(),
            final(self).topology.sessions == old(self).topology.sessions,
            super::reclaim_frame(*old(self), *final(self)),
    {
        let client = queue.0;
        let region = self.store.region(block);
        let found_cache = self.store.cache_find(&key);
        let cached = match found_cache {
            Some(cidx0) => {
                self.store.cache.val_at(cidx0).class != class
                    || self.entry_has_copy_for(client, cidx0, region, block)
            }
            None => false,
        };
        proof {
            if !cached {
                if let Some(cidx0) = found_cache {
                    assert(forall|d: int|
                        0 <= d < old(self).store.cache.vals_spec()[cidx0 as int].device@.len()
                            ==> old(self).store.region_spec((#[trigger] old(self).store.cache.vals_spec()[cidx0 as int].device@[d]).0) != region);
                }
            }
        }
        // The commit's reference passes to the entry, or is let go.
        self.disown_block(block);
        // R4: a key that is cached keeps its block. For sessions supporting zero-copy
        // `Completion::Repoint` (`>= REPOINT`), when the owner still holds `block` privately with
        // no other reader (`refs == 2`) and a compatible cached device copy exists, atomically
        // switch the owner's table position to `Held::Shared(existing)` and repoint `block`'s
        // pages zero-copy before reclaiming `block`. Otherwise keep `block` as a private
        // committed duplicate (R4 fallback).
        if cached {
            if let Some(cidx0) = found_cache {
                if self.topology.repoint_supported(client)
                    && self.store.cache.val_at(cidx0).class == class
                    && self.can_repoint_duplicate_block(queue, block)
                {
                    let mut dup_oidx: Option<usize> = None;
                    if let Some(oidx) = self.workload.owners_find(client, owner) {
                        proof {
                            self.workload.owners.lemma_map_view_at(oidx as int);
                        }
                        if (class as usize) < self.workload.owners.val_at(oidx).tables.len() {
                            if let Some(Held::Private(other)) =
                                table_get(self.workload.owners.val_at(oidx).tables[class as usize].as_slice(), at)
                            {
                                if other == block {
                                    dup_oidx = Some(oidx);
                                }
                            }
                        }
                    }
                    if let Some(oidx) = dup_oidx {
                        if let Some((existing, dest_pages)) =
                            self.entry_repoint_target(queue, cidx0, region, block)
                        {
                            proof {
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
                                    existing,
                                ));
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
                                    block,
                                ));
                            }
                            self.disown_block(block);
                            self.retain_block(existing);
                            self.share_repoint_swap(
                                (client, owner),
                                (class, at),
                                block,
                                existing,
                                oidx,
                            );
                            if let Some((ex_ledger, ex_set)) = self.store.page_set(existing) {
                                let _ = self.ledger_take(
                                    ex_ledger,
                                    super::arena::Input::Pin { queue, block: ex_set },
                                );
                            }
                            self.reclaim(block);
                            self.reclaim_with(block, Some(dest_pages));
                            return Completion::Duplicate;
                        }
                    }
                }
            }
            proof {
                let ghost pre_gc = self._ghost_commit@;
                assert(block_roles_ok_fields(
                    self.store.cache.vals_spec(),
                    self.workload.owners.vals_spec(),
                    self.workload.groups.vals_spec(),
                    self.store.holds.vals_spec(),
                    self.workload.copies.vals_spec(),
                    self.handoffs.imported_sources.vals_spec(),
                    self._ghost_held@,
                    self._ghost_priv@,
                    pre_gc,
                    block,
                ));
                self._ghost_commit = Ghost(held_dec(pre_gc, block, 1));
                lemma_roles_ok_drop_ghost_commit(
                    self.store.cache.vals_spec(),
                    self.workload.owners.vals_spec(),
                    self.workload.groups.vals_spec(),
                    self.store.holds.vals_spec(),
                    self.workload.copies.vals_spec(),
                    self.handoffs.imported_sources.vals_spec(),
                    self._ghost_held@,
                    self._ghost_priv@,
                    pre_gc,
                    block,
                );
            }
            self.set_block_committed(block);
            self.reclaim(block);
            return Completion::Duplicate;
        }
        let maker = self.topology.made_by(client);
        let cidx = self.cache_ensure(key, class, tokens);
        proof {
            assert forall|d: int|
                0 <= d < self.store.cache.vals_spec()[cidx as int].device@.len()
            implies {
                let ob = (#[trigger] self.store.cache.vals_spec()[cidx as int].device@[d]).0;
                self.store.blocks@[ob as int].unwrap().region_spec()
                    != self.store.blocks@[block as int].unwrap().region_spec()
            } by {
                if old(self).store.cache.dom_spec().contains(key) {
                    let cidx0 = found_cache.unwrap();
                    self.store.cache.lemma_wf_facts();
                    old(self).store.cache.lemma_wf_facts();
                    assert(self.store.cache.keys_spec() == old(self).store.cache.keys_spec());
                    assert(self.store.cache.vals_spec() == old(self).store.cache.vals_spec());
                    assert(self.store.cache.keys_spec()[cidx as int] == key);
                    assert(self.store.cache.keys_spec()[cidx0 as int] == key);
                    assert(cidx == cidx0);
                    assert(self.store.cache.vals_spec()[cidx as int] == old(self).store.cache.vals_spec()[cidx0 as int]);
                    let ob = self.store.cache.vals_spec()[cidx as int].device@[d].0;
                    assert(old(self).store.cache.vals_spec()[cidx0 as int].device@[d].0 == ob);
                    assert((ob as int) < old(self).store.blocks@.len() && old(self).store.blocks@[ob as int].is_some());
                    assert(old(self).store.region_spec(ob) != region);
                    assert(old(self).store.region_spec(ob) == old(self).store.blocks@[ob as int].unwrap().region_spec());
                    assert(self.store.blocks@[ob as int].unwrap().runs@ == old(self).store.blocks@[ob as int].unwrap().runs@);
                    assert(self.store.blocks@[ob as int].unwrap().paged == old(self).store.blocks@[ob as int].unwrap().paged);
                    assert(self.store.blocks@[ob as int].unwrap().region_spec()
                        == old(self).store.blocks@[ob as int].unwrap().region_spec());
                    assert(self.store.blocks@[block as int].unwrap().region_spec() == region);
                }
            };
        }
        // R6: the owner keeps a pin only if its table still holds the block at the position.
        let mut match_oidx: Option<usize> = None;
        if let Some(oidx) = self.workload.owners_find(client, owner) {
            proof {
                self.workload.owners.lemma_map_view_at(oidx as int);
            }
            if (class as usize) < self.workload.owners.val_at(oidx).tables.len() {
                if let Some(Held::Private(other)) =
                    table_get(self.workload.owners.val_at(oidx).tables[class as usize].as_slice(), at)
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
        self.share_commit_swap((client, owner), (class, at), block, cidx, maker, match_oidx);
        self.set_block_cached(block, Some(key));
        self.set_block_committed(block);
        // Non-trial commits in dual-arena mode (`[rw, ro]`) publish asynchronously into the
        // immutable partner arena via `Move`, leaving trial blocks isolated in `arena_rw`.
        if maker.is_none() {
            self.publish_block_if_dual(owner, class, at, block);
        }
        Completion::Committed
    }

    /// Atomically transitions `block` from waiting-commit private to device-cached shared in
    /// `self.store.cache[cidx]` and (when `match_oidx` is `Some`) in `(_client, _owner)`'s `class` table.
    #[verifier::spinoff_prover]
    fn share_commit_swap(
        &mut self,
        (_client, _owner): (ClientId, OwnerId),
        (class, at): (u8, u32),
        block: BlockId,
        cidx: usize,
        maker: Option<u64>,
        match_oidx: Option<usize>,
    )
        requires
            old(self).inv(),
            held_at(old(self)._ghost_held@, block) >= 1,
            held_at(old(self)._ghost_commit@, block) >= 1,
            (block as int) < old(self).store.blocks@.len(),
            old(self).store.blocks@[block as int].is_some(),
            old(self).store.blocks@[block as int].unwrap().valid.nonempty_spec(),
            old(self).store.blocks@[block as int].unwrap().has_storage_spec(),
            cidx < old(self).store.cache.keys_spec().len(),
            // The owner's session sees the new device copy (P5).
            spec_visible_client(old(self).topology.sessions.map_view(), maker, _client),
            forall|d: int|
                0 <= d < old(self).store.cache.vals_spec()[cidx as int].device@.len() ==> {
                    let ob = (#[trigger] old(self).store.cache.vals_spec()[cidx as int].device@[d]).0;
                    old(self).store.blocks@[ob as int].unwrap().region_spec()
                        != old(self).store.blocks@[block as int].unwrap().region_spec()
                },
            owner_priv_at_ok(
                old(self).workload.owners.vals_spec(),
                old(self).workload.owners.map_view(),
                _client,
                _owner,
                class,
                at,
                block,
            ),
            match match_oidx {
                Some(oidx) => {
                    &&& oidx < old(self).workload.owners.keys_spec().len()
                    &&& old(self).workload.owners.keys_spec()[oidx as int] == (_client, _owner)
                    &&& (class as usize) < old(self).workload.owners.vals_spec()[oidx as int].tables@.len()
                    &&& table_lookup_spec(
                        old(self).workload.owners.vals_spec()[oidx as int].tables@[class as int]@,
                        at,
                    ) == Some(Held::Private(block))
                }
                None => seq_sum(old(self).workload.owners.vals_spec(), f_owner_priv_refs(block)) == 0,
            },
        ensures
            final(self).inv(),
            held_eq(final(self)._ghost_held@, held_dec(old(self)._ghost_held@, block, 1)),
            held_eq(final(self)._ghost_commit@, held_dec(old(self)._ghost_commit@, block, 1)),
            final(self)._ghost_priv@ == old(self)._ghost_priv@,
            keeps_pending_commits(*old(self), *final(self)),
            keeps_outputs(*old(self), *final(self)),
            final(self).workload.now == old(self).workload.now,
            final(self).topology.regions@ == old(self).topology.regions@,
            final(self).topology.sessions == old(self).topology.sessions,
            final(self).workload.groups == old(self).workload.groups,
            final(self).workload.owners.dom_spec() =~= old(self).workload.owners.dom_spec(),
            final(self).handoffs.borrows == old(self).handoffs.borrows,
            final(self).paging.placing == old(self).paging.placing,
            final(self).workload.copies == old(self).workload.copies,
            final(self).store.blocks@ == old(self).store.blocks@,
    {
        // Atomically transition `block` from waiting-commit private to device-cached shared
        // (updating both the owner table pin and the cache device entry together).
        let _ = block;
        let ghost pre_owners = self.workload.owners.vals_spec();
        let ghost pre_owners_map = self.workload.owners.map_view();
        let ghost pre_cache = self.store.cache.vals_spec();
        let ghost pre_entry = pre_cache[cidx as int];
        let ghost pre_gh = self._ghost_held@;
        let ghost pre_gc = self._ghost_commit@;
        proof {
            self.workload.owners.lemma_wf_lens();
            self.store.cache.lemma_wf_lens();
        }
        let ghost mut new_owner_ghost: Option<(usize, Owner)> = None;
        let ghost pre_host_owners = self.workload.owners.map_view();
        if let Some(oidx) = match_oidx {
            let mut found = Owner {
                group: GroupId(0),
                slot: 0,
                tables: Vec::new(),
                moving: false,
            };
            let ghost okey = self.workload.owners.keys_spec()[oidx as int];
            let ghost pre_found_tables = self.workload.owners.vals_spec()[oidx as int].tables@;
            self.workload.owners.swap_val(oidx, &mut found);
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
            let ghost new_found = found;
            self.workload.owners.swap_val(oidx, &mut found);
            proof {
                // The position keeps its block, now shared: every owner names the blocks it named
                // (P9).
                self.workload.owners.lemma_map_view_at(oidx as int);
                assert(pre_host_owners.dom().contains(okey));
                assert(pre_host_owners[okey].tables@ == pre_found_tables);
                assert(self.workload.owners.map_view() =~= pre_host_owners.insert(okey, new_found));
                assert forall|p: u32| #[trigger] owner_names_host(new_found, class as int, p, self.store.blocks@, self.topology.regions@)
                    implies owner_names_host(pre_host_owners[okey], class as int, p, self.store.blocks@, self.topology.regions@)
                        || self.handoffs.lends.dom_spec().contains(okey)
                by {
                    if (class as int) < pre_found_tables.len() && p != at {
                        assert(table_lookup_spec(new_found.tables@[class as int]@, p)
                            == table_lookup_spec(pre_found_tables[class as int]@, p));
                    }
                };
                lemma_host_blocks_lent_table(
                    pre_host_owners,
                    self.workload.owners.map_view(),
                    okey,
                    new_found,
                    class as int,
                    self.handoffs.lends.dom_spec(),
                    self.store.blocks@,
                    self.topology.regions@,
                );
            }
        }
        let ghost pre_tk = self.store.trial_keys;
        let key = *self.store.cache.key_at(cidx);
        let mut entry = Entry {
            class: 0,
            device: Vec::new(),
            host: None,
            tokens: 0,
            remote: false,
        };
        self.store.cache.swap_val(cidx, &mut entry);
        entry.device.push((block, maker));
        let ghost new_entry = entry;
        self.store.cache.swap_val(cidx, &mut entry);
        if maker.is_some() {
            proof {
                reveal(super::trial_keys_wf);
            }
            let _ = self.store.trial_keys.insert(key, ());
        }
        if !self.store.paged(block) {
            let reg = self.store.region(block);
            self.store.non_paged_add(reg, key);
        }
        proof {
            // The block was neither pinned nor a device copy; its one new pin is the sharing
            // owner's, whose session sees its new device copy (P5).
            let pre_map = old(self).store.cache.map_view();
            let pre_entry = pre_cache[cidx as int];
            old(self).store.cache.lemma_map_view_at(cidx as int);
            self.store.cache.lemma_map_view_at(cidx as int);
            assert(self.store.cache.map_view() =~= pre_map.insert(key, new_entry));
            reveal(super::trial_keys_wf);
            if super::entry_has_trial(new_entry) && maker is None {
                if exists|d: int| 0 <= d < new_entry.device@.len() && (#[trigger] new_entry.device@[d]).1 is Some {
                    let d = choose|d: int| 0 <= d < new_entry.device@.len() && (#[trigger] new_entry.device@[d]).1 is Some;
                    assert(d < pre_entry.device@.len());
                    assert(pre_entry.device@[d] == new_entry.device@[d]);
                }
                assert(super::entry_has_trial(pre_entry));
            }
            super::lemma_trial_keys_wf_update_key(
                pre_map,
                self.store.cache.map_view(),
                pre_tk,
                self.store.trial_keys,
                key,
                new_entry,
            );
            super::lemma_extents_unheld_sound_cache_update(
                self.paging.ledgers.map_view(),
                self.paging.places.map_view(),
                self.store.blocks@,
                pre_cache,
                self.store.cache.vals_spec(),
                self.handoffs.imported_by_block.dom_spec(),
                cidx as int,
            );
            assert(block_roles_ok_fields(
                pre_cache,
                pre_owners,
                self.workload.groups.vals_spec(),
                self.store.holds.vals_spec(),
                self.workload.copies.vals_spec(),
                self.handoffs.imported_sources.vals_spec(),
                pre_gh,
                self._ghost_priv@,
                pre_gc,
                block,
            ));
            assert forall|o: (ClientId, OwnerId)| !#[trigger] owner_pins(pre_owners_map, o, block) by {
                lemma_no_owner_pins(&old(self).workload.owners, o, block);
            };
            assert forall|k: Key, d: int|
                pre_map.dom().contains(k) && 0 <= d < pre_map[k].device@.len()
            implies (#[trigger] pre_map[k].device@[d]).0 != block
            by {
                let c2 = choose|c: int| 0 <= c < old(self).store.cache.keys_spec().len() && old(self).store.cache.keys_spec()[c] == k;
                old(self).store.cache.lemma_map_view_at(c2);
                if pre_map[k].device@[d].0 == block {
                    lemma_seq_sum_at(pre_cache[c2].device@, d, f_device_refs(block));
                    lemma_seq_sum_at(pre_cache, c2, f_entry_device_refs(block));
                }
            };
            assert forall|o: (ClientId, OwnerId), b: BlockId| #[trigger] owner_pins(self.workload.owners.map_view(), o, b)
                implies owner_pins(pre_owners_map, o, b) || (o == (_client, _owner) && b == block)
            by {
                if let Some((oidx, new_owner)) = new_owner_ghost {
                    self.workload.owners.lemma_map_view_at(oidx as int);
                    assert(self.workload.owners.map_view() =~= pre_owners_map.insert((_client, _owner), new_owner));
                    assert(pre_owners_map[(_client, _owner)] == pre_owners[oidx as int]);
                    if o == (_client, _owner) {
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
                        assert(self.workload.owners.map_view()[o] == pre_owners_map[o]);
                    }
                } else {
                    assert(self.workload.owners.map_view() == pre_owners_map);
                }
            };
            lemma_pins_visible_share(
                pre_owners_map,
                self.workload.owners.map_view(),
                pre_map,
                self.topology.sessions.map_view(),
                (_client, _owner),
                key,
                new_entry,
                block,
                maker,
            );
            // `block` was just pushed into `cache` (`cd == 1 ==> imp == 0`), so it is absent from
            // `imported_sources`.
            self.handoffs.imported_sources.lemma_wf_lens();
            assert forall|i: int|
                0 <= i < self.handoffs.imported_sources.keys_spec().len()
                    && self.handoffs.imported_sources.vals_spec()[i] == block
            implies (#[trigger] self.handoffs.imported_sources.keys_spec()[i]).client == _client
            by {
                lemma_seq_sum_at(self.handoffs.imported_sources.vals_spec(), i, f_bid_count(block));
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
                    block,
                ));
            };
            lemma_imported_sources_owners(
                self.handoffs.imported_sources.keys_spec(),
                self.handoffs.imported_sources.vals_spec(),
                self.store.blocks@,
                pre_owners_map,
                self.workload.owners.map_view(),
                self.topology.sessions.map_view(),
                _client,
                |b: BlockId| b == block,
            );
            // No load fill writes `block`, which had no device copy, so every load fill stays
            // visible (P5).
            lemma_cache_push_kept(pre_map, key, new_entry, block, maker);
            assert(seq_sum(pre_cache, f_entry_device_refs(block)) == 0);
            assert forall|t: (QueueId, RequestId), j: int|
                self.workload.copies.map_view().dom().contains(t) && 0 <= j < self.workload.copies.map_view()[t]@.len()
                    && is_load_fill(#[trigger] self.workload.copies.map_view()[t]@[j])
            implies Some(self.workload.copies.map_view()[t]@[j].write) != Some(block)
            by {
                lemma_load_fill_refs(old(self).workload.copies, pre_cache, t, j);
            };
            lemma_fills_visible_cache(
                self.workload.copies.map_view(),
                pre_map,
                self.store.cache.map_view(),
                self.topology.sessions.map_view(),
                Some(block),
            );
            if let Some((oidx, new_owner)) = new_owner_ghost {
                self.workload.owners.lemma_map_view_at(oidx as int);
                assert(self.workload.owners.map_view() =~= pre_owners_map.insert((_client, _owner), new_owner));
                assert(pre_owners_map[(_client, _owner)] == pre_owners[oidx as int]);
                assert(self.workload.owners.vals_spec() =~= pre_owners.update(oidx as int, new_owner));
                assert(new_owner.tables@ =~= pre_owners[oidx as int].tables@.update(
                    class as int,
                    new_owner.tables@[class as int],
                ));
                assert(owner_tables_wf(self.workload.owners.map_view())) by {
                    assert forall|ok: (ClientId, OwnerId), c: int|
                        #![trigger self.workload.owners.map_view()[ok].tables@[c]]
                        self.workload.owners.map_view().dom().contains(ok)
                            && 0 <= c < self.workload.owners.map_view()[ok].tables@.len()
                    implies table_sorted(self.workload.owners.map_view()[ok].tables@[c]@) by {
                        if ok != (_client, _owner) {
                            assert(self.workload.owners.map_view()[ok].tables@[c] == pre_owners_map[ok].tables@[c]);
                        } else if c != class as int {
                            assert(new_owner.tables@[c] == pre_owners_map[(_client, _owner)].tables@[c]);
                        } else {
                            assert(table_sorted(new_owner.tables@[class as int]@));
                        }
                    };
                };
            }
            assert(self.store.cache.vals_spec() =~= pre_cache.update(cidx as int, new_entry));
            assert(new_entry.device@ =~= pre_entry.device@.push((block, maker)));
            self._ghost_held = Ghost(held_dec(pre_gh, block, 1));
            self._ghost_commit = Ghost(held_dec(pre_gc, block, 1));
            lemma_share_swap_refs_and_roles(
                self.store.blocks@,
                pre_cache,
                self.store.cache.vals_spec(),
                cidx as int,
                pre_entry,
                new_entry,
                maker,
                pre_owners,
                self.workload.owners.vals_spec(),
                new_owner_ghost,
                class as int,
                block,
                self.workload.groups.vals_spec(),
                self.store.holds.vals_spec(),
                self.handoffs.borrows.vals_spec(),
                self.paging.placing.vals_spec(),
                self.workload.copies.vals_spec(),
                self.handoffs.imported_sources.vals_spec(),
                pre_gh,
                self._ghost_held@,
                self._ghost_priv@,
                pre_gc,
                self._ghost_commit@,
            );
            assert(block_roles_ok_fields(
                pre_cache,
                pre_owners,
                self.workload.groups.vals_spec(),
                self.store.holds.vals_spec(),
                self.workload.copies.vals_spec(),
                self.handoffs.imported_sources.vals_spec(),
                pre_gh,
                self._ghost_priv@,
                pre_gc,
                block,
            ));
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
                block,
            ));
            lemma_share_swap_wf(
                self.store.blocks@,
                pre_cache,
                self.store.cache.vals_spec(),
                cidx as int,
                pre_entry,
                new_entry,
                maker,
                pre_owners,
                self.workload.owners.vals_spec(),
                pre_owners_map,
                self.workload.owners.map_view(),
                new_owner_ghost,
                _client,
                _owner,
                class,
                at,
                block,
                self.workload.groups.vals_spec(),
                self.workload.copies.vals_spec(),
                self.workload.copies.map_view(),
                self._ghost_commit@,
            );
        }
        self.mark_block_unheld(block);
    }

    /// Whether private paged `block` (with `refs == 2`: owner + commit) has all of its pages in
    /// `queue`'s leased ledger(s) and eligible to start zero-copy `Input::Repoint` flights.
    fn can_repoint_duplicate_block(&self, queue: QueueId, block: BlockId) -> bool
        requires
            self.inv(),
    {
        if block >= self.store.blocks.len() {
            return false;
        }
        let Some(blk) = &self.store.blocks[block] else {
            return false;
        };
        if blk.refs != 2 || blk.runs.len() > 0 {
            return false;
        }
        let Some(paged) = &blk.paged else {
            return false;
        };
        if paged.pages.len() == 0 {
            return false;
        }
        let fallback: super::LedgerId = (paged.ledger, paged.tag);
        let mut i: usize = 0;
        while i < paged.pages.len()
            invariant
                self.inv(),
                0 <= i <= paged.pages@.len(),
            decreases paged.pages@.len() - i,
        {
            let p = match paged.pages[i] {
                crate::storage::Location::Page(p) => p,
                crate::storage::Location::Tier(_) => return false,
            };
            let owner_ledger: super::LedgerId = if p.arena <= 255 {
                match self.arena_ledger(p.arena as u8) {
                    Some(lidx) => *self.paging.ledgers.key_at(lidx),
                    None => fallback,
                }
            } else {
                fallback
            };
            let Some(lidx) = self.paging.ledger_find(owner_ledger) else {
                return false;
            };
            proof {
                self.paging.ledgers.lemma_map_view_at(lidx as int);
            }
            let ledger = self.paging.ledgers.val_at(lidx);
            let lessee = ledger.lessee();
            if lessee.0 != queue.0 || lessee.1 != queue.1 {
                return false;
            }
            if !ledger.can_repoint(paged.set, &paged.pages) {
                return false;
            }
            i = i + 1;
        }
        true
    }

    /// Atomically replaces `(_client, _owner)`'s private position `(class, at)` from
    /// `Held::Private(block)` to `Held::Shared(existing)`, moving `block`'s owner reference into
    /// `_ghost_held` (for immediate reclamation), consuming the caller's retained `_ghost_held`
    /// reference on `existing`, and consuming the commit's `_ghost_commit` token on `block`.
    #[verifier::spinoff_prover]
    fn share_repoint_swap(
        &mut self,
        (_client, _owner): (ClientId, OwnerId),
        (class, at): (u8, u32),
        block: BlockId,
        existing: BlockId,
        oidx: usize,
    )
        requires
            old(self).inv(),
            existing != block,
            held_at(old(self)._ghost_held@, block) >= 1,
            held_at(old(self)._ghost_commit@, block) >= 1,
            held_at(old(self)._ghost_held@, existing) >= 1,
            held_at(old(self)._ghost_priv@, existing) < held_at(old(self)._ghost_held@, existing),
            held_at(old(self)._ghost_commit@, existing) < held_at(old(self)._ghost_held@, existing),
            (existing as int) < old(self).store.blocks@.len(),
            old(self).store.blocks@[existing as int].is_some(),
            !old(self).on_host_spec(existing),
            seq_sum(old(self).store.cache.vals_spec(), f_entry_device_refs(existing)) == 1,
            block_seen_map(
                old(self).store.cache.map_view(),
                old(self).topology.sessions.map_view(),
                existing,
                _client,
            ),
            owner_priv_at_ok(
                old(self).workload.owners.vals_spec(),
                old(self).workload.owners.map_view(),
                _client,
                _owner,
                class,
                at,
                block,
            ),
            oidx < old(self).workload.owners.keys_spec().len(),
            old(self).workload.owners.keys_spec()[oidx as int] == (_client, _owner),
            (class as usize) < old(self).workload.owners.vals_spec()[oidx as int].tables@.len(),
            table_lookup_spec(
                old(self).workload.owners.vals_spec()[oidx as int].tables@[class as int]@,
                at,
            ) == Some(Held::Private(block)),
        ensures
            final(self).inv(),
            held_eq(
                final(self)._ghost_held@,
                held_inc(held_dec(old(self)._ghost_held@, existing, 1), block, 1),
            ),
            held_eq(final(self)._ghost_commit@, held_dec(old(self)._ghost_commit@, block, 1)),
            final(self)._ghost_priv@ == old(self)._ghost_priv@,
            keeps_pending_commits(*old(self), *final(self)),
            keeps_outputs(*old(self), *final(self)),
            final(self).workload.now == old(self).workload.now,
            final(self).topology.regions@ == old(self).topology.regions@,
            final(self).workload.groups == old(self).workload.groups,
            final(self).workload.owners.dom_spec() =~= old(self).workload.owners.dom_spec(),
            final(self).handoffs.borrows == old(self).handoffs.borrows,
            final(self).handoffs.lends == old(self).handoffs.lends,
            final(self).paging.placing == old(self).paging.placing,
            final(self).workload.copies == old(self).workload.copies,
            final(self).store.blocks@ == old(self).store.blocks@,
            final(self).store.cache == old(self).store.cache,
            final(self).topology.sessions == old(self).topology.sessions,
            final(self).handoffs.imports == old(self).handoffs.imports,
            final(self).handoffs.imported_sources == old(self).handoffs.imported_sources,
    {
        let _ = block;
        let ghost pre_owners = self.workload.owners.vals_spec();
        let ghost pre_owners_map = self.workload.owners.map_view();
        let ghost pre_gh = self._ghost_held@;
        let ghost pre_gc = self._ghost_commit@;
        proof {
            self.workload.owners.lemma_wf_lens();
            self.store.cache.lemma_wf_lens();
            self.handoffs.imported_sources.lemma_wf_lens();
        }
        let mut found = Owner {
            group: GroupId(0),
            slot: 0,
            tables: Vec::new(),
            moving: false,
        };
        let ghost okey = self.workload.owners.keys_spec()[oidx as int];
        let ghost pre_found_tables = self.workload.owners.vals_spec()[oidx as int].tables@;
        self.workload.owners.swap_val(oidx, &mut found);
        let ghost pre_tbl = found.tables@[class as int]@;
        let _prev_h = table_insert(
            &mut found.tables[class as usize],
            at,
            Held::Shared(existing),
        );
        proof {
            assert(_prev_h == Some(Held::Private(block)));
            assert(pre_tbl == pre_owners[oidx as int].tables@[class as int]@);
            assert forall|b: BlockId| #[trigger] seq_sum(found.tables@[class as int]@, f_held_refs(b))
                + (if b == block { 1nat } else { 0nat })
                == seq_sum(pre_owners[oidx as int].tables@[class as int]@, f_held_refs(b))
                    + (if b == existing { 1nat } else { 0nat })
            by {
                assert(owner_table_refs(found.tables@[class as int]@, b)
                    + (if b == block { 1nat } else { 0nat })
                    == owner_table_refs(pre_tbl, b)
                        + (if b == existing { 1nat } else { 0nat }));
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
                    + (if b == existing { 1nat } else { 0nat })
            by {
                assert(owner_table_shared_refs(found.tables@[class as int]@, b)
                    == owner_table_shared_refs(pre_tbl, b)
                        + (if b == existing { 1nat } else { 0nat }));
            };
        }
        let ghost new_found = found;
        self.workload.owners.swap_val(oidx, &mut found);
        proof {
            self.workload.owners.lemma_map_view_at(oidx as int);
            assert(_prev_h == Some(Held::Private(block)));
            assert(okey == (_client, _owner));
            assert(self.workload.owners.map_view() =~= pre_owners_map.insert(okey, new_found));
            assert(self.workload.owners.vals_spec() =~= pre_owners.update(oidx as int, new_found));
            assert(new_found.tables@ =~= pre_found_tables.update(class as int, new_found.tables@[class as int]));

            // Sorted tables preserved.
            assert(owner_tables_wf(self.workload.owners.map_view())) by {
                assert forall|ok: (ClientId, OwnerId), c: int|
                    #![trigger self.workload.owners.map_view()[ok].tables@[c]]
                    self.workload.owners.map_view().dom().contains(ok)
                        && 0 <= c < self.workload.owners.map_view()[ok].tables@.len()
                implies table_sorted(self.workload.owners.map_view()[ok].tables@[c]@) by {
                    if ok != okey {
                        assert(self.workload.owners.map_view()[ok].tables@[c] == pre_owners_map[ok].tables@[c]);
                    } else if c != class as int {
                        assert(new_found.tables@[c] == pre_owners_map[okey].tables@[c]);
                    }
                };
            };

            // Host blocks lent invariant preserved: `existing` is not on host (`!on_host_spec(existing)`).
            assert forall|p: u32| #[trigger] owner_names_host(new_found, class as int, p, self.store.blocks@, self.topology.regions@)
                implies owner_names_host(pre_owners_map[okey], class as int, p, self.store.blocks@, self.topology.regions@)
                    || self.handoffs.lends.dom_spec().contains(okey)
            by {
                if p != at {
                    assert(table_lookup_spec(new_found.tables@[class as int]@, p)
                        == table_lookup_spec(pre_found_tables[class as int]@, p));
                } else {
                    assert(table_lookup_spec(new_found.tables@[class as int]@, at) == Some(Held::Shared(existing)));
                    assert(!self.on_host_spec(existing));
                }
            };
            lemma_host_blocks_lent_table(
                pre_owners_map,
                self.workload.owners.map_view(),
                okey,
                new_found,
                class as int,
                self.handoffs.lends.dom_spec(),
                self.store.blocks@,
                self.topology.regions@,
            );

            // Per-block owner refcount deltas.
            assert(owner_table_priv_refs(pre_tbl, block) >= 1);
            assert(owner_table_refs(pre_tbl, block) >= 1);
            lemma_seq_sum_at(pre_found_tables, class as int, f_owner_table_priv_refs(block));
            lemma_seq_sum_at(pre_owners, oidx as int, f_owner_priv_refs(block));
            lemma_seq_sum_at(pre_found_tables, class as int, f_owner_table_refs(block));
            lemma_seq_sum_at(pre_owners, oidx as int, f_owner_refs(block));
            assert forall|b: BlockId|
                #[trigger] seq_sum(self.workload.owners.vals_spec(), f_owner_refs(b))
                    + (if b == block { 1nat } else { 0nat })
                    == seq_sum(pre_owners, f_owner_refs(b))
                        + (if b == existing { 1nat } else { 0nat })
            by {
                lemma_seq_sum_update(pre_owners, oidx as int, new_found, f_owner_refs(b));
                lemma_seq_sum_update(pre_found_tables, class as int, new_found.tables@[class as int], f_owner_table_refs(b));
            };
            assert forall|b: BlockId|
                #[trigger] seq_sum(self.workload.owners.vals_spec(), f_owner_priv_refs(b))
                    + (if b == block { 1nat } else { 0nat })
                    == seq_sum(pre_owners, f_owner_priv_refs(b))
            by {
                lemma_seq_sum_update(pre_owners, oidx as int, new_found, f_owner_priv_refs(b));
                lemma_seq_sum_update(pre_found_tables, class as int, new_found.tables@[class as int], f_owner_table_priv_refs(b));
            };
            assert forall|b: BlockId|
                #[trigger] seq_sum(self.workload.owners.vals_spec(), f_owner_shared_refs(b))
                    == seq_sum(pre_owners, f_owner_shared_refs(b))
                        + (if b == existing { 1nat } else { 0nat })
            by {
                lemma_seq_sum_update(pre_owners, oidx as int, new_found, f_owner_shared_refs(b));
                lemma_seq_sum_update(pre_found_tables, class as int, new_found.tables@[class as int], f_owner_table_shared_refs(b));
            };
            assert forall|b: BlockId|
                #[trigger] seq_sum(self.workload.owners.vals_spec(), f_owner_slot_refs(b))
                    == seq_sum(pre_owners, f_owner_slot_refs(b))
            by {
                lemma_seq_sum_update(pre_owners, oidx as int, new_found, f_owner_slot_refs(b));
            };

            // Update ghost maps.
            self._ghost_held = Ghost(held_inc(held_dec(pre_gh, existing, 1), block, 1));
            self._ghost_commit = Ghost(held_dec(pre_gc, block, 1));

            // Refs invariant holds for every block.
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

            // Roles invariant holds for every block.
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
                    pre_gh,
                    self._ghost_priv@,
                    pre_gc,
                    b,
                ));
            };

            // `pins_visible_wf`, `imported_sources_wf`, `deferred_commits_wf`,
            // `keeps_pending_commits`, and `slot_copies_wf` are preserved by swapping
            // `okey`'s `(class, at)` entry from `Held::Private(block)` to `Held::Shared(existing)`.
            assert(block_roles_ok_fields(
                self.store.cache.vals_spec(),
                pre_owners,
                self.workload.groups.vals_spec(),
                self.store.holds.vals_spec(),
                self.workload.copies.vals_spec(),
                self.handoffs.imported_sources.vals_spec(),
                pre_gh,
                self._ghost_priv@,
                pre_gc,
                block,
            ));
            assert(seq_sum(self.workload.owners.vals_spec(), f_owner_priv_refs(block)) == 0);
            assert forall|i: int|
                0 <= i < self.handoffs.imported_sources.keys_spec().len()
                    && self.handoffs.imported_sources.vals_spec()[i] == existing
            implies (#[trigger] self.handoffs.imported_sources.keys_spec()[i]).client == _client
            by {
                lemma_seq_sum_at(self.handoffs.imported_sources.vals_spec(), i, f_bid_count(existing));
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
                    existing,
                ));
            };
            Self::lemma_share_repoint_swap_side_invariants(
                pre_owners,
                pre_owners_map,
                self.workload.owners.vals_spec(),
                self.workload.owners.map_view(),
                self.store.cache.map_view(),
                self.topology.sessions.map_view(),
                self.workload.groups.vals_spec(),
                self.workload.copies.map_view(),
                self.store.blocks@,
                self._ghost_commit@,
                okey,
                pre_found_tables,
                new_found.tables@,
                class,
                at,
                block,
                existing,
            );
            lemma_imported_sources_owners(
                self.handoffs.imported_sources.keys_spec(),
                self.handoffs.imported_sources.vals_spec(),
                self.store.blocks@,
                pre_owners_map,
                self.workload.owners.map_view(),
                self.topology.sessions.map_view(),
                _client,
                |b: BlockId| b == existing,
            );
            super::lemma_owners_priv_valid_wf_table(
                pre_owners,
                self.workload.owners.vals_spec(),
                self.store.blocks@,
                oidx as int,
                class as int,
                at,
                Held::Shared(existing),
            );
        }
    }


    /// Proves that swapping `okey`'s `(class, at)` table entry from `Held::Private(block)` to
    /// `Held::Shared(existing)` preserves `pins_visible_wf`, `deferred_commits_wf`,
    /// `owner_priv_at_ok` (for `keeps_pending_commits`), and `slot_copies_wf`.
    #[verifier::spinoff_prover]
    proof fn lemma_share_repoint_swap_side_invariants(
        pre_owners: Seq<Owner>,
        pre_owners_map: Map<(ClientId, OwnerId), Owner>,
        post_owners: Seq<Owner>,
        post_owners_map: Map<(ClientId, OwnerId), Owner>,
        cache_map: Map<Key, Entry>,
        sessions_map: Map<ClientId, u64>,
        groups: Seq<Group>,
        copies_map: Map<(QueueId, RequestId), Vec<Copy>>,
        blocks: Seq<Option<Block>>,
        post_gc: spec_fn(BlockId) -> nat,
        okey: (ClientId, OwnerId),
        pre_found_tables: Seq<Vec<(u32, Held)>>,
        new_found_tables: Seq<Vec<(u32, Held)>>,
        class: u8,
        at: u32,
        block: BlockId,
        existing: BlockId,
    )
        requires
            pins_visible_wf(pre_owners_map, cache_map, sessions_map),
            block_seen_map(cache_map, sessions_map, existing, okey.0),
            deferred_commits_wf(groups, pre_owners, pre_owners_map, blocks),
            slot_copies_wf(copies_map, pre_owners_map),
            pre_owners_map.dom().contains(okey),
            post_owners_map.dom() =~= pre_owners_map.dom(),
            forall|o: (ClientId, OwnerId)|
                o != okey && pre_owners_map.dom().contains(o)
                    ==> #[trigger] post_owners_map[o] == pre_owners_map[o],
            pre_found_tables == pre_owners_map[okey].tables@,
            new_found_tables == post_owners_map[okey].tables@,
            post_owners_map[okey].slot == pre_owners_map[okey].slot,
            (class as int) < pre_found_tables.len(),
            new_found_tables =~= pre_found_tables.update(
                class as int,
                new_found_tables[class as int],
            ),
            table_lookup_spec(pre_found_tables[class as int]@, at)
                == Some(Held::Private(block)),
            forall|p: u32|
                p != at ==> table_lookup_spec(new_found_tables[class as int]@, p)
                    == table_lookup_spec(pre_found_tables[class as int]@, p),
            forall|b: BlockId|
                #[trigger] seq_sum(new_found_tables[class as int]@, f_held_shared_refs(b))
                    == seq_sum(pre_found_tables[class as int]@, f_held_shared_refs(b))
                        + (if b == existing { 1nat } else { 0nat }),
            forall|b: BlockId|
                #[trigger] seq_sum(post_owners, f_owner_priv_refs(b))
                    + (if b == block { 1nat } else { 0nat })
                    == seq_sum(pre_owners, f_owner_priv_refs(b)),
            seq_sum(post_owners, f_owner_priv_refs(block)) == 0,
        ensures
            forall|o: (ClientId, OwnerId), b: BlockId|
                #[trigger] owner_pins(post_owners_map, o, b)
                    ==> owner_pins(pre_owners_map, o, b) || (o.0 == okey.0 && b == existing),
            pins_visible_wf(post_owners_map, cache_map, sessions_map),
            deferred_commits_wf(groups, post_owners, post_owners_map, blocks),
            forall|c: ClientId, ow: OwnerId, cls: u8, a: u32, b2: BlockId|
                #![trigger owner_priv_at_ok(post_owners, post_owners_map, c, ow, cls, a, b2)]
                held_at(post_gc, b2) >= 1
                    && owner_priv_at_ok(pre_owners, pre_owners_map, c, ow, cls, a, b2)
                    ==> owner_priv_at_ok(post_owners, post_owners_map, c, ow, cls, a, b2),
            slot_copies_wf(copies_map, post_owners_map),
    {
        assert forall|o: (ClientId, OwnerId), b: BlockId|
            #[trigger] owner_pins(post_owners_map, o, b)
            implies owner_pins(pre_owners_map, o, b) || (o.0 == okey.0 && b == existing)
        by {
            if o == okey {
                lemma_seq_sum_update(
                    pre_found_tables,
                    class as int,
                    new_found_tables[class as int],
                    f_owner_table_shared_refs(b),
                );
            } else {
                assert(post_owners_map[o] == pre_owners_map[o]);
            }
        };
        lemma_pins_visible_owners(
            pre_owners_map,
            post_owners_map,
            cache_map,
            sessions_map,
            okey.0,
            |b: BlockId| b == existing,
        );

        assert(deferred_commits_wf(groups, post_owners, post_owners_map, blocks)) by {
            assert forall|gi: int, di: int|
                0 <= gi < groups.len()
                    && 0 <= di < (#[trigger] groups[gi]).deferred@.len()
            implies deferred_item_wf(
                post_owners,
                post_owners_map,
                blocks,
                (#[trigger] groups[gi].deferred@[di]).1,
            ) by {
                let d = groups[gi].deferred@[di].1;
                assert(deferred_item_wf(pre_owners, pre_owners_map, blocks, d));
                match d {
                    Deferred::Commit { queue: dq, owner: oid, class: c2, at: at2, block: b2, .. } => {
                        if seq_sum(post_owners, f_owner_priv_refs(b2)) > 0 {
                            assert(b2 != block);
                            if (dq.0, oid) == okey && c2 == class && at2 == at {
                                assert(table_lookup_spec(pre_found_tables[class as int]@, at)
                                    == Some(Held::Private(block)));
                            }
                        }
                    }
                    _ => {}
                }
            };
        };

        assert forall|c: ClientId, ow: OwnerId, cls: u8, a: u32, b2: BlockId|
            #![trigger owner_priv_at_ok(post_owners, post_owners_map, c, ow, cls, a, b2)]
            held_at(post_gc, b2) >= 1
                && owner_priv_at_ok(pre_owners, pre_owners_map, c, ow, cls, a, b2)
        implies owner_priv_at_ok(post_owners, post_owners_map, c, ow, cls, a, b2) by {
            if seq_sum(post_owners, f_owner_priv_refs(b2)) > 0 {
                assert(b2 != block);
                if (c, ow) == okey && cls == class && a == at {
                    assert(table_lookup_spec(pre_found_tables[class as int]@, at)
                        == Some(Held::Private(block)));
                }
            }
        };

        assert(slot_copies_wf(copies_map, post_owners_map)) by {
            assert forall|task: (QueueId, RequestId), ci: int|
                copies_map.dom().contains(task)
                    && 0 <= ci < (#[trigger] copies_map[task])@.len()
            implies {
                let cp = (#[trigger] copies_map[task]@[ci]);
                match cp.to {
                    Target::Slot { owner: ow } => {
                        &&& !cp.fill
                        &&& forall|c2: ClientId, o2: OwnerId|
                            #![trigger post_owners_map[(c2, o2)]]
                            post_owners_map.dom().contains((c2, o2))
                                && post_owners_map[(c2, o2)].slot == cp.write
                                ==> c2 == task.0.0 && o2 == ow
                    }
                    _ => true,
                }
            } by {
                let cp = copies_map[task]@[ci];
                match cp.to {
                    Target::Slot { owner: ow } => {
                        assert forall|c2: ClientId, o2: OwnerId|
                            #![trigger post_owners_map[(c2, o2)]]
                            post_owners_map.dom().contains((c2, o2))
                                && post_owners_map[(c2, o2)].slot == cp.write
                        implies c2 == task.0.0 && o2 == ow by {
                            assert(pre_owners_map[(c2, o2)].slot == cp.write);
                        };
                    }
                    _ => {}
                }
            };
        };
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

//! Request dispatch (`take`/`dispatch_online_request`), queue numbering, groups, copies, and responses.

use vstd::prelude::*;

use crate::collections::DenseMap;
#[cfg(verus_keep_ghost)]
use crate::collections::{
    lemma_seq_sum_at, lemma_seq_sum_concat, lemma_seq_sum_ext, lemma_seq_sum_push,
    lemma_seq_sum_remove, lemma_seq_sum_swap_remove, lemma_seq_sum_update, seq_sum,
};
use crate::key::Key;
use crate::storage::{Cause, GroupId, Medium, OwnerId, Request, RequestId};

use super::BufferPool;
use super::invariants::sync_immutable_partners;
#[cfg(verus_keep_ghost)]
use super::invariants::*;
#[cfg(verus_keep_ghost)]
use super::proofs::*;
use super::types::*;

verus! {

impl BufferPool {
    /// Appends `key` to `self.responses` at `ridx`.
    pub(crate) fn responses_push(&mut self, ridx: usize, key: Key)
        requires
            old(self).inv(),
            ridx < old(self).responses.keys_spec().len(),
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
        let mut keys: Vec<Key> = Vec::new();
        self.responses.swap_val(ridx, &mut keys);
        keys.push(key);
        self.responses.swap_val(ridx, &mut keys);
    }

    pub(crate) fn groups_find(&self, client: ClientId, group: GroupId) -> (res: Option<usize>)
        requires
            self.groups.wf(),
        ensures
            match res {
                Some(idx) => idx < self.groups.keys_spec().len()
                    && self.groups.keys_spec()[idx as int] == (client, group),
                None => !self.groups.dom_spec().contains((client, group)),
            },
    {
        self.groups.find(&(client, group))
    }

    /// Drops one deferred work item removed from a closed/replaced group, releasing its refs and
    /// any waiting commit token.
    pub(crate) fn drop_deferred(&mut self, work: Deferred)
        requires
            old(self).inv(),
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
            final(self).groups == old(self).groups,
            final(self).owners == old(self).owners,
            final(self).copies == old(self).copies,
    {
        let ghost pre_gh = self.ghost_held@;
        let ghost pre_gp = self.ghost_priv@;
        let ghost pre_gc = self.ghost_commit@;
        match work {
            Deferred::Release { blocks } => {
                let mut bi: usize = 0;
                while bi < blocks.len()
                    invariant
                        self.inv(),
                        keeps_pending_commits(*old(self), *self),
                        keeps_outputs(*old(self), *self),
                        self.now == old(self).now,
                        self.regions@.len() == old(self).regions@.len(),
                        self.groups == old(self).groups,
                        self.owners == old(self).owners,
                        self.copies == old(self).copies,
                        self.ghost_priv@ == pre_gp,
                        self.ghost_commit@ == pre_gc,
                        0 <= bi <= blocks@.len(),
                        forall|b: BlockId| #[trigger] held_at(self.ghost_held@, b)
                            + bid_seq_count(blocks@.subrange(0, bi as int), b)
                            == held_at(pre_gh, b),
                        forall|b: BlockId| #[trigger] held_at(pre_gh, b) >= bid_seq_count(blocks@, b),
                        forall|b: BlockId| #[trigger] held_at(pre_gp, b) + bid_seq_count(blocks@, b)
                            <= held_at(pre_gh, b),
                        forall|b: BlockId| #[trigger] held_at(pre_gc, b) + bid_seq_count(blocks@, b)
                            <= held_at(pre_gh, b),
                    decreases blocks@.len() - bi,
                {
                    proof {
                        assert(blocks@ =~= blocks@.subrange(0, bi as int) + blocks@.subrange(bi as int, blocks@.len() as int));
                        lemma_seq_sum_concat(
                            blocks@.subrange(0, bi as int),
                            blocks@.subrange(bi as int, blocks@.len() as int),
                            f_bid_count(blocks@[bi as int]),
                        );
                        lemma_bid_seq_count_suffix_step(blocks@, bi as int);
                        assert(held_at(self.ghost_held@, blocks@[bi as int]) >= 1);
                    }
                    self.reclaim(blocks[bi]);
                    proof {
                        assert(blocks@.subrange(0, bi + 1).drop_last() =~= blocks@.subrange(0, bi as int));
                        assert(blocks@.subrange(0, bi + 1).last() == blocks@[bi as int]);
                        assert forall|b: BlockId| #[trigger] held_at(self.ghost_held@, b)
                            + bid_seq_count(blocks@.subrange(0, bi + 1), b)
                            == held_at(pre_gh, b)
                        by {
                            lemma_seq_sum_push(blocks@.subrange(0, bi as int), blocks@[bi as int], f_bid_count(b));
                        };
                    }
                    bi = bi + 1;
                }
                proof {
                    assert(blocks@.subrange(0, blocks@.len() as int) =~= blocks@);
                }
            }
            Deferred::Commit { block, .. } => {
                self.disown_block(block);
                proof {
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
                self.reclaim(block);
            }
            Deferred::Replicate {
                queue,
                request,
                block,
                ..
            } => {
                let _ = self.responses_remove((queue, request));
                self.reclaim(block);
            }
            Deferred::Lend { .. } | Deferred::Finish { .. } => {}
        }
    }

    #[verifier::spinoff_prover]
    pub(crate) fn groups_insert(&mut self, client: ClientId, group: GroupId, found: Group)
        requires
            old(self).inv(),
            old(self).sessions.dom_spec().contains(client),
            found.deferred@.len() == 0,
            found.memory < 64,
        ensures
            final(self).inv(),
            held_eq(final(self).ghost_held@, old(self).ghost_held@),
            held_eq(final(self).ghost_commit@, old(self).ghost_commit@),
            final(self).ghost_priv@ == old(self).ghost_priv@,
            keeps_outputs(*old(self), *final(self)),
            final(self).now == old(self).now,
            final(self).regions@.len() == old(self).regions@.len(),
            final(self).sessions.dom_spec().contains(client),
            final(self).groups.dom_spec() =~= old(self).groups.dom_spec().insert((client, group)),
    {
        let ghost pre_groups = self.groups.vals_spec();
        let ghost pre_gh = self.ghost_held@;
        let ghost pre_gp = self.ghost_priv@;
        let ghost pre_gc = self.ghost_commit@;
        let ghost new_g = found;
        let prev = self.groups.insert((client, group), found);
        let ghost pre_sync_regions = self.regions@;
        sync_immutable_partners(&mut self.regions, &self.groups);
        proof {
            reveal(crate::collections::dense_insert_vals_spec);
            lemma_regions_partner_only_preserves(
                pre_sync_regions,
                self.regions@,
                self.blocks@,
                pre_groups,
            );
        }
        match prev {
            None => {
                proof {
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
                        assert(group_refs(new_g, b) == 0);
                        lemma_seq_sum_push(pre_groups, new_g, f_group_refs(b));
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
                                pre_gp,
                                pre_gc,
                                b,
                            ));
                            assert(group_commit_refs(new_g, b) == 0);
                            lemma_seq_sum_push(pre_groups, new_g, f_group_commit_refs(b));
                        };
                    };
                }
            }
            Some(mut old_g) => {
                proof {
                    let idx = choose|idx: int|
                        0 <= idx < pre_groups.len()
                        && old(self).groups.keys_spec()[idx] == (client, group)
                        && pre_groups[idx] == old_g
                        && self.groups.vals_spec() =~= pre_groups.update(idx, new_g);
                    self.ghost_held = Ghost(held_map_add(pre_gh, |b: BlockId| group_refs(old_g, b)));
                    self.ghost_commit = Ghost(held_map_add(pre_gc, |b: BlockId| group_commit_refs(old_g, b)));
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
                        assert(group_refs(new_g, b) == 0);
                        lemma_seq_sum_update(pre_groups, idx, new_g, f_group_refs(b));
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
                                pre_gp,
                                pre_gc,
                                b,
                            ));
                            assert(group_commit_refs(new_g, b) == 0);
                            lemma_seq_sum_update(pre_groups, idx, new_g, f_group_commit_refs(b));
                            crate::collections::lemma_seq_sum_le(
                                old_g.deferred@,
                                f_deferred_pair_commit_refs(b),
                                f_deferred_pair_refs(b),
                            );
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
                            assert(gi != idx);
                            assert(self.groups.vals_spec()[gi] == pre_groups[gi]);
                        };
                    };
                    assert forall|b: BlockId| #[trigger] held_at(pre_gp, b) <= held_at(pre_gh, b)
                    by {
                        assert(block_roles_ok_fields(
                            self.cache.vals_spec(),
                            self.owners.vals_spec(),
                            pre_groups,
                            self.holds.vals_spec(),
                            self.copies.vals_spec(),
                            self.imported_sources.vals_spec(),
                            pre_gh,
                            pre_gp,
                            pre_gc,
                            b,
                        ));
                    };
                    assert forall|b: BlockId| #[trigger] held_at(pre_gc, b) <= held_at(pre_gh, b)
                    by {
                        assert(block_roles_ok_fields(
                            self.cache.vals_spec(),
                            self.owners.vals_spec(),
                            pre_groups,
                            self.holds.vals_spec(),
                            self.copies.vals_spec(),
                            self.imported_sources.vals_spec(),
                            pre_gh,
                            pre_gp,
                            pre_gc,
                            b,
                        ));
                    };
                }
                while old_g.deferred.len() > 0
                    invariant
                        self.inv(),
                        self.groups.dom_spec() =~= old(self).groups.dom_spec().insert((client, group)),
                        keeps_outputs(*old(self), *self),
                        self.now == old(self).now,
                        self.regions@.len() == old(self).regions@.len(),
                        self.ghost_priv@ == pre_gp,
                        forall|b: BlockId| #[trigger] held_at(pre_gp, b) <= held_at(pre_gh, b),
                        forall|b: BlockId| #[trigger] held_at(pre_gc, b) <= held_at(pre_gh, b),
                        forall|b: BlockId| #[trigger] held_at(self.ghost_held@, b)
                            == held_at(pre_gh, b) + seq_sum(old_g.deferred@, f_deferred_pair_refs(b)),
                        forall|b: BlockId| #[trigger] held_at(self.ghost_commit@, b)
                            == held_at(pre_gc, b) + seq_sum(old_g.deferred@, f_deferred_pair_commit_refs(b)),
                    decreases old_g.deferred@.len(),
                {
                    let ghost pre_def = old_g.deferred@;
                    if let Some((_, work)) = old_g.deferred.pop() {
                        proof {
                            assert(pre_def.drop_last() =~= old_g.deferred@);
                            assert(pre_def.last().1 == work);
                            assert forall|b: BlockId|
                                seq_sum(old_g.deferred@, f_deferred_pair_commit_refs(b))
                                    <= seq_sum(old_g.deferred@, f_deferred_pair_refs(b))
                            by {
                                crate::collections::lemma_seq_sum_le(
                                    old_g.deferred@,
                                    f_deferred_pair_commit_refs(b),
                                    f_deferred_pair_refs(b),
                                );
                            };
                        }
                        self.drop_deferred(work);
                    }
                }
            }
        }
        proof {
            // The inserted group names `client`, and [`sessions_meta_wf`] gives every group's
            // client an open session.
            assert(self.groups.map_view().dom() =~= self.groups.dom_spec());
            assert(self.sessions.map_view().dom() =~= self.sessions.dom_spec());
            assert(self.groups.map_view().dom().contains((client, group)));
        }
    }

    pub(crate) fn groups_remove(&mut self, client: ClientId, group: GroupId) -> (res: Option<Group>)
        requires
            old(self).inv(),
            old(self).ghost_closing@ == Some(client),
        ensures
            final(self).inv(),
            match res {
                Some(g) => (forall|b: BlockId| #[trigger] held_at(final(self).ghost_held@, b)
                    == held_at(old(self).ghost_held@, b) + group_refs(g, b))
                    && (forall|b: BlockId| #[trigger] held_at(final(self).ghost_commit@, b)
                        == held_at(old(self).ghost_commit@, b) + group_commit_refs(g, b)),
                None => final(self).ghost_held@ == old(self).ghost_held@
                    && final(self).ghost_commit@ == old(self).ghost_commit@,
            },
            final(self).ghost_priv@ == old(self).ghost_priv@,
            keeps_outputs(*old(self), *final(self)),
            final(self).now == old(self).now,
            final(self).regions@.len() == old(self).regions@.len(),
            final(self).sessions == old(self).sessions,
            final(self).trial == old(self).trial,
            final(self).owners == old(self).owners,
            final(self).copies == old(self).copies,
            final(self).imports == old(self).imports,
            final(self).groups.dom_spec() =~= old(self).groups.dom_spec().remove((client, group)),
    {
        let ghost pre_groups = self.groups.vals_spec();
        let ghost pre_gh = self.ghost_held@;
        let ghost pre_gc = self.ghost_commit@;
        let res = self.groups.remove(&(client, group));
        let ghost pre_sync_regions = self.regions@;
        if res.is_some() {
            sync_immutable_partners(&mut self.regions, &self.groups);
        }
        proof {
            reveal(crate::collections::dense_remove_vals_spec);
            if res.is_some() {
                lemma_regions_partner_only_preserves(
                    pre_sync_regions,
                    self.regions@,
                    self.blocks@,
                    pre_groups,
                );
                let g = res.unwrap();
                let idx = choose|idx: int|
                    0 <= idx < pre_groups.len()
                    && old(self).groups.keys_spec()[idx] == (client, group)
                    && pre_groups[idx] == g
                    && self.groups.vals_spec() =~= if idx == pre_groups.len() - 1 {
                        pre_groups.drop_last()
                    } else {
                        pre_groups.update(idx, pre_groups.last()).drop_last()
                    };
                self.ghost_held = Ghost(held_map_add(pre_gh, |b: BlockId| group_refs(g, b)));
                self.ghost_commit = Ghost(held_map_add(pre_gc, |b: BlockId| group_commit_refs(g, b)));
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
                    lemma_seq_sum_swap_remove(pre_groups, idx, f_group_refs(b));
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
                        lemma_seq_sum_swap_remove(pre_groups, idx, f_group_commit_refs(b));
                        crate::collections::lemma_seq_sum_le(
                            g.deferred@,
                            f_deferred_pair_commit_refs(b),
                            f_deferred_pair_refs(b),
                        );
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
                        if gi == idx && idx < pre_groups.len() - 1 {
                            assert(self.groups.vals_spec()[gi] == pre_groups[pre_groups.len() - 1]);
                        } else {
                            assert(self.groups.vals_spec()[gi] == pre_groups[gi]);
                        }
                    };
                };
                assert(memories_indices_wf(self.groups.vals_spec(), self.regions@)) by {
                    assert forall|gi: int| 0 <= gi < self.groups.vals_spec().len() implies
                        (#[trigger] self.groups.vals_spec()[gi]).memory < 64
                    by {
                        if gi == idx && idx < pre_groups.len() - 1 {
                            assert(self.groups.vals_spec()[gi] == pre_groups[pre_groups.len() - 1]);
                        } else {
                            assert(self.groups.vals_spec()[gi] == pre_groups[gi]);
                        }
                    };
                };
            }
        }
        res
    }

    /// Sets the host-parts bitmask `part` for `class` on `(client, group)`, extending `group.parts`
    /// with empty entries when needed. Leaves `deferred`, `memory`, `slots`, `regions`, and
    /// `receives` untouched so every pool invariant stays intact.
    #[verifier::spinoff_prover]
    pub(crate) fn groups_set_class_part(
        &mut self,
        client: ClientId,
        group: GroupId,
        class: usize,
        part: Memories,
    )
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
            final(self).sessions == old(self).sessions,
            final(self).groups.keys_spec() == old(self).groups.keys_spec(),
            final(self).groups.dom_spec() == old(self).groups.dom_spec(),
    {
        let Some(gidx) = self.groups_find(client, group) else {
            return;
        };
        let ghost pre_groups = self.groups.vals_spec();
        let mut grp = Group::new(0, 0, Vec::new());
        self.groups.swap_val(gidx, &mut grp);
        while grp.parts.len() <= class
            invariant
                grp.deferred@ == pre_groups[gidx as int].deferred@,
                grp.memory == pre_groups[gidx as int].memory,
                grp.regions@ == pre_groups[gidx as int].regions@,
            decreases (class + 1) - grp.parts@.len(),
        {
            grp.parts.push(Memories::NONE);
        }
        grp.parts.set(class, part);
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
    }

    pub(crate) fn numbers_find(&self, queue: QueueId) -> (res: Option<usize>)
        requires
            self.numbers.wf(),
        ensures
            match res {
                Some(idx) => idx < self.numbers.keys_spec().len(),
                None => true,
            },
    {
        self.numbers.find(&queue)
    }

    pub(crate) fn numbers_remove_client(&mut self, client: ClientId)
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
        let mut kept: DenseMap<QueueId, (u64, u64)> = DenseMap::new();
        let mut i: usize = 0;
        while i < self.numbers.len()
            invariant
                self.inv(),
                self.ghost_held@ == old(self).ghost_held@,
                self.ghost_priv@ == old(self).ghost_priv@,
                self.ghost_commit@ == old(self).ghost_commit@,
                keeps_outputs(*old(self), *self),
                kept.wf(),
                0 <= i <= self.numbers.keys_spec().len(),
            decreases self.numbers.keys_spec().len() - i,
        {
            let q = *self.numbers.key_at(i);
            if q.0 != client {
                let v = *self.numbers.val_at(i);
                let _ = kept.insert(q, v);
            }
            i = i + 1;
        }
        self.numbers = kept;
    }

    pub(crate) fn copies_find(&self, task: (QueueId, RequestId)) -> (res: Option<usize>)
        requires
            self.copies.wf(),
        ensures
            match res {
                Some(idx) => idx < self.copies.keys_spec().len()
                    && self.copies.keys_spec()[idx as int] == task,
                None => !self.copies.dom_spec().contains(task),
            },
    {
        self.copies.find(&task)
    }

    pub(crate) fn copies_insert(&mut self, task: (QueueId, RequestId), copies: Vec<Copy>)
        requires
            old(self).inv(),
            !old(self).copies.dom_spec().contains(task),
            forall|b: BlockId| #[trigger] held_at(old(self).ghost_held@, b) >= copy_list_refs(copies@, b),
            forall|b: BlockId| #[trigger] held_at(old(self).ghost_priv@, b)
                >= copy_list_priv_write_refs(copies@, b),
            forall|b: BlockId| #[trigger] (held_at(old(self).ghost_priv@, b)
                - copy_list_priv_write_refs(copies@, b)) + copy_list_refs(copies@, b)
                <= held_at(old(self).ghost_held@, b),
            forall|b: BlockId| #[trigger] held_at(old(self).ghost_commit@, b) + copy_list_refs(copies@, b)
                <= held_at(old(self).ghost_held@, b),
            forall|b: BlockId| #[trigger] copy_list_slot_write_refs(copies@, b) > 0 ==> (
                copy_list_slot_write_refs(copies@, b) == 1
                && seq_sum(old(self).copies.vals_spec(), f_copy_list_slot_write_refs(b)) == 0
                && seq_sum(old(self).cache.vals_spec(), f_entry_device_refs(b)) == 0
                && seq_sum(old(self).cache.vals_spec(), f_entry_host_refs(b)) == 0
                && seq_sum(old(self).owners.vals_spec(), f_owner_shared_refs(b)) == 0
                && seq_sum(old(self).owners.vals_spec(), f_owner_priv_refs(b)) == 0
                && seq_sum(old(self).copies.vals_spec(), f_copy_list_priv_write_refs(b)) == 0
                && held_at(old(self).ghost_priv@, b) == 0
                && seq_sum(old(self).groups.vals_spec(), f_group_commit_refs(b)) == 0
                && held_at(old(self).ghost_commit@, b) == 0
                && seq_sum(old(self).imported_sources.vals_spec(), f_bid_count(b)) == 0
            ),
            forall|ci: int| 0 <= ci < copies@.len() ==> match (#[trigger] copies@[ci]).to {
                Target::Slot { owner } => !copies@[ci].fill && (
                    forall|c2: ClientId, o2: OwnerId|
                        #![trigger old(self).owners.map_view()[(c2, o2)]]
                        old(self).owners.dom_spec().contains((c2, o2))
                            && old(self).owners.map_view()[(c2, o2)].slot == copies@[ci].write
                            ==> c2 == task.0.0 && o2 == owner
                ),
                _ => true,
            },
            forall|ci: int| 0 <= ci < copies@.len() && (#[trigger] copies@[ci]).fill ==> match copies@[ci].to {
                Target::Owner { key: Some(_), .. } =>
                    seq_sum(old(self).cache.vals_spec(), f_entry_device_refs(copies@[ci].write)) == 1,
                Target::Entry { remote: false, .. } =>
                    seq_sum(old(self).cache.vals_spec(), f_entry_host_refs(copies@[ci].write)) == 1
                        && forall|k: int| 0 <= k < copies@.len()
                            ==> (#[trigger] copies@[k]).deadline.is_none(),
                Target::Memory { .. } => true,
                _ => false,
            },
            forall|ci: int| 0 <= ci < copies@.len() ==> match (#[trigger] copies@[ci]).to {
                Target::Owner { key, .. } => copies@[ci].memory.0 != 0
                    && (key.is_some() && !copies@[ci].fill ==> (copies@[ci].write as int) < old(self).blocks@.len()
                        && old(self).blocks@[copies@[ci].write as int].is_some()
                        && old(self).blocks@[copies@[ci].write as int].unwrap().has_storage_spec()),
                Target::Import { .. } => (copies@[ci].write as int) < old(self).blocks@.len()
                    && old(self).blocks@[copies@[ci].write as int].is_some()
                    && old(self).blocks@[copies@[ci].write as int].unwrap().valid.nonempty_spec()
                    && old(self).blocks@[copies@[ci].write as int].unwrap().has_storage_spec(),
                _ => true,
            },
            copy_list_fill_disjoint(copies@),
            // Every load fill has no deadline and the task's session sees the block it fills (P5).
            forall|ci: int| 0 <= ci < copies@.len() && is_load_fill(#[trigger] copies@[ci])
                ==> copies@[ci].deadline.is_none() && block_seen_map(
                    old(self).cache.map_view(),
                    old(self).sessions.map_view(),
                    copies@[ci].write,
                    task.0.0,
                ),
            forall|i: int, k: (QueueId, RequestId), j: int|
                #![trigger copies@[i], old(self).copies.map_view()[k]@[j]]
                0 <= i < copies@.len()
                    && old(self).copies.dom_spec().contains(k)
                    && k != task
                    && 0 <= j < old(self).copies.map_view()[k]@.len()
                ==> copy_fill_disjoint_pair(copies@[i], old(self).copies.map_view()[k]@[j]),
            forall|b: BlockId| #[trigger] copy_list_worker_read_refs(copies@, b) > 0 ==> (
                seq_sum(old(self).owners.vals_spec(), f_owner_priv_refs(b)) == 0
                && seq_sum(old(self).copies.vals_spec(), f_copy_list_priv_write_refs(b)) == 0
                && held_at(old(self).ghost_priv@, b) == 0
                && seq_sum(old(self).groups.vals_spec(), f_group_commit_refs(b)) == 0
                && held_at(old(self).ghost_commit@, b) == 0
            ),
            forall|b: BlockId| #[trigger] copy_list_put_write_refs(copies@, b) > 0 ==> (
                seq_sum(old(self).copies.vals_spec(), f_copy_list_priv_write_refs(b)) == 0
                && held_at(old(self).ghost_priv@, b) == 0
            ),
            forall|b: BlockId| #[trigger] copy_list_fill_write_refs(copies@, b) > 0 ==> (
                seq_sum(old(self).copies.vals_spec(), f_copy_list_priv_write_refs(b)) == 0
                && held_at(old(self).ghost_priv@, b) == 0
            ),
            forall|ci: int| 0 <= ci < copies@.len() && is_worker_copy(#[trigger] copies@[ci]) ==> {
                &&& old(self).sessions.dom_spec().contains(task.0.0)
                &&& !old(self).imports.dom_spec().contains(task)
                &&& forall|k: int| 0 <= k < copies@.len() ==> (#[trigger] copies@[k]).deadline.is_none()
            },
        ensures
            final(self).inv(),
            forall|b: BlockId| #[trigger] held_at(final(self).ghost_held@, b) + copy_list_refs(copies@, b)
                == held_at(old(self).ghost_held@, b),
            forall|b: BlockId| #[trigger] held_at(final(self).ghost_priv@, b)
                + copy_list_priv_write_refs(copies@, b) == held_at(old(self).ghost_priv@, b),
            final(self).ghost_commit@ == old(self).ghost_commit@,
            keeps_outputs(*old(self), *final(self)),
            final(self).now == old(self).now,
            final(self).regions@ == old(self).regions@,
            final(self).groups == old(self).groups,
            final(self).owners == old(self).owners,
            final(self).cache == old(self).cache,
            final(self).imported_sources == old(self).imported_sources,
            final(self).blocks@ == old(self).blocks@,
            final(self).copies.map_view() =~= old(self).copies.map_view().insert(task, copies),
    {
        let ghost pre = self.copies.map_view();
        let ghost pre_vals = self.copies.vals_spec();
        let ghost pre_gh = self.ghost_held@;
        let ghost pre_gp = self.ghost_priv@;
        let ghost ins_cs = copies;
        let _ = self.copies.insert(task, copies);
        proof {
            reveal(crate::collections::dense_insert_vals_spec);
            self.ghost_held = Ghost(held_map_sub(pre_gh, |b: BlockId| copy_list_refs(ins_cs@, b)));
            self.ghost_priv = Ghost(held_map_sub(pre_gp, |b: BlockId| copy_list_priv_write_refs(ins_cs@, b)));
            let post = self.copies.map_view();
            assert forall|k1: (QueueId, RequestId), k2: (QueueId, RequestId), i1: int, i2: int|
                #![trigger post[k1]@[i1], post[k2]@[i2]]
                post.dom().contains(k1)
                    && post.dom().contains(k2)
                    && k1 != k2
                    && 0 <= i1 < post[k1]@.len()
                    && 0 <= i2 < post[k2]@.len()
                implies copy_fill_disjoint_pair(post[k1]@[i1], post[k2]@[i2])
            by {
                if k1 == task {
                    assert(post[k2] == pre[k2]);
                } else if k2 == task {
                    assert(post[k1] == pre[k1]);
                    assert(copy_fill_disjoint_pair(post[k2]@[i2], pre[k1]@[i1]));
                    let m1 = pre[k1]@[i1].memory.0;
                    let m2 = post[k2]@[i2].memory.0;
                    assert((m1 & m2) == (m2 & m1)) by (bit_vector);
                } else {
                    assert(post[k1] == pre[k1] && post[k2] == pre[k2]);
                }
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
                    self.groups.vals_spec(),
                    self.holds.vals_spec(),
                    self.borrows.vals_spec(),
                    self.placing.vals_spec(),
                    pre_vals,
                    self.imported_sources.vals_spec(),
                    b,
                ));
                lemma_seq_sum_push(pre_vals, ins_cs, f_copy_list_refs(b));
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
                        self.groups.vals_spec(),
                        self.holds.vals_spec(),
                        pre_vals,
                        self.imported_sources.vals_spec(),
                        pre_gh,
                        pre_gp,
                        self.ghost_commit@,
                        b,
                    ));
                    lemma_seq_sum_push(pre_vals, ins_cs, f_copy_list_priv_write_refs(b));
                    lemma_seq_sum_push(pre_vals, ins_cs, f_copy_list_slot_write_refs(b));
                    lemma_seq_sum_push(pre_vals, ins_cs, f_copy_list_worker_read_refs(b));
                    lemma_seq_sum_push(pre_vals, ins_cs, f_copy_list_put_write_refs(b));
                    lemma_seq_sum_push(pre_vals, ins_cs, f_copy_list_fill_write_refs(b));
                };
            };
            assert(sessions_meta_wf(
                self.sessions.map_view(),
                self.trial.map_view(),
                self.groups.map_view(),
                self.owners.map_view(),
                self.copies.map_view(),
                self.imports.dom_spec(),
                self.ghost_closing@,
            )) by {
                assert forall|t2: (QueueId, RequestId), ci: int|
                    self.copies.dom_spec().contains(t2)
                        && 0 <= ci < (#[trigger] self.copies.map_view()[t2])@.len()
                        && is_worker_copy((#[trigger] self.copies.map_view()[t2]@[ci]))
                implies {
                    &&& self.sessions.dom_spec().contains(t2.0.0)
                    &&& !self.imports.dom_spec().contains(t2)
                    &&& forall|k: int| 0 <= k < self.copies.map_view()[t2]@.len()
                        ==> (#[trigger] self.copies.map_view()[t2]@[k]).deadline.is_none()
                } by {
                    if t2 != task {
                        assert(self.copies.map_view()[t2] == pre[t2]);
                    }
                };
            };
            assert(slot_copies_wf(self.copies.map_view(), self.owners.map_view())) by {
                assert forall|t2: (QueueId, RequestId), ci: int|
                    self.copies.dom_spec().contains(t2)
                        && 0 <= ci < (#[trigger] self.copies.map_view()[t2])@.len()
                implies {
                    let cp = (#[trigger] self.copies.map_view()[t2]@[ci]);
                    match cp.to {
                        Target::Slot { owner } => {
                            &&& !cp.fill
                            &&& forall|c2: ClientId, o2: OwnerId|
                                #![trigger self.owners.map_view()[(c2, o2)]]
                                self.owners.dom_spec().contains((c2, o2))
                                    && self.owners.map_view()[(c2, o2)].slot == cp.write
                                    ==> c2 == t2.0.0 && o2 == owner
                        }
                        _ => true,
                    }
                } by {
                    if t2 != task {
                        assert(self.copies.map_view()[t2] == pre[t2]);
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
                    if ti < pre_vals.len() {
                        assert(self.copies.vals_spec()[ti] == pre_vals[ti]);
                    } else {
                        assert(self.copies.vals_spec()[ti] == ins_cs);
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
                            &&& self.blocks@[cp.write as int].is_some()
                            &&& self.blocks@[cp.write as int].unwrap().valid.nonempty_spec()
                        }
                        _ => true,
                    }
                } by {
                    if ti < pre_vals.len() {
                        assert(self.copies.vals_spec()[ti] == pre_vals[ti]);
                    } else {
                        assert(self.copies.vals_spec()[ti] == ins_cs);
                    }
                };
            };
            lemma_fills_visible_insert(pre, self.cache.map_view(), self.sessions.map_view(), task, ins_cs);
            assert(self.copies.map_view() =~= pre.insert(task, ins_cs));
        }
    }

    /// Pops and returns the first copy from `self.copies` at `cidx`, transferring its references
    /// to `ghost_held` (and its private write token, if any, to `ghost_priv`), along with whether
    /// the remaining list is empty.
    #[verifier::spinoff_prover]
    pub(crate) fn copies_pop_first(&mut self, cidx: usize) -> (res: (Copy, bool))
        requires
            old(self).inv(),
            cidx < old(self).copies.keys_spec().len(),
            old(self).copies.vals_spec()[cidx as int]@.len() > 0,
        ensures
            final(self).inv(),
            res.0 == old(self).copies.vals_spec()[cidx as int]@[0],
            forall|b: BlockId| #[trigger] held_at(final(self).ghost_held@, b)
                == held_at(old(self).ghost_held@, b) + copy_refs(res.0, b),
            forall|b: BlockId| #[trigger] held_at(final(self).ghost_priv@, b)
                == held_at(old(self).ghost_priv@, b) + copy_priv_write_refs(res.0, b),
            final(self).ghost_commit@ == old(self).ghost_commit@,
            keeps_outputs(*old(self), *final(self)),
            final(self).now == old(self).now,
            final(self).regions@ == old(self).regions@,
            final(self).groups == old(self).groups,
            final(self).owners == old(self).owners,
            final(self).cache == old(self).cache,
            final(self).blocks@ == old(self).blocks@,
            final(self).copies.dom_spec() == old(self).copies.dom_spec(),
            final(self).copies.keys_spec() == old(self).copies.keys_spec(),
            res.1 ==> final(self).copies.map_view()[old(self).copies.keys_spec()[cidx as int]]@.len() == 0,
    {
        let ghost pre_copies_vals = self.copies.vals_spec();
        let ghost pre_copies_map = self.copies.map_view();
        let ghost tkey = self.copies.keys_spec()[cidx as int];
        let ghost pre_list = pre_copies_vals[cidx as int]@;
        let ghost pre_gh = self.ghost_held@;
        let ghost pre_gp = self.ghost_priv@;
        let mut copy_list: Vec<Copy> = Vec::new();
        self.copies.swap_val(cidx, &mut copy_list);
        let copy = copy_list.remove(0);
        let last = copy_list.len() == 0;
        let ghost new_list = copy_list;
        self.copies.swap_val(cidx, &mut copy_list);
        proof {
            self.ghost_held = Ghost(held_map_add(pre_gh, |b: BlockId| copy_refs(copy, b)));
            self.ghost_priv = Ghost(held_map_add(pre_gp, |b: BlockId| copy_priv_write_refs(copy, b)));
            assert(pre_list[0] == copy);
            assert(new_list@ =~= pre_list.remove(0));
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
                    pre_copies_vals,
                    self.imported_sources.vals_spec(),
                    b,
                ));
                lemma_seq_sum_remove(pre_list, 0, f_copy_refs(b));
                assert(self.copies.vals_spec() =~= pre_copies_vals.update(cidx as int, new_list));
                lemma_seq_sum_update(pre_copies_vals, cidx as int, new_list, f_copy_list_refs(b));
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
                        self.groups.vals_spec(),
                        self.holds.vals_spec(),
                        pre_copies_vals,
                        self.imported_sources.vals_spec(),
                        pre_gh,
                        pre_gp,
                        self.ghost_commit@,
                        b,
                    ));
                    lemma_seq_sum_remove(pre_list, 0, f_copy_priv_write_refs(b));
                    lemma_seq_sum_remove(pre_list, 0, f_copy_slot_write_refs(b));
                    lemma_seq_sum_remove(pre_list, 0, f_copy_worker_read_refs(b));
                    lemma_seq_sum_remove(pre_list, 0, f_copy_put_write_refs(b));
                    lemma_seq_sum_remove(pre_list, 0, f_copy_fill_write_refs(b));
                    assert(self.copies.vals_spec() =~= pre_copies_vals.update(cidx as int, new_list));
                    lemma_seq_sum_update(pre_copies_vals, cidx as int, new_list, f_copy_list_priv_write_refs(b));
                    lemma_seq_sum_update(pre_copies_vals, cidx as int, new_list, f_copy_list_slot_write_refs(b));
                    lemma_seq_sum_update(pre_copies_vals, cidx as int, new_list, f_copy_list_worker_read_refs(b));
                    lemma_seq_sum_update(pre_copies_vals, cidx as int, new_list, f_copy_list_put_write_refs(b));
                    lemma_seq_sum_update(pre_copies_vals, cidx as int, new_list, f_copy_list_fill_write_refs(b));
                };
            };
            self.copies.lemma_map_view_at(cidx as int);
            assert(sessions_meta_wf(
                self.sessions.map_view(),
                self.trial.map_view(),
                self.groups.map_view(),
                self.owners.map_view(),
                self.copies.map_view(),
                self.imports.dom_spec(),
                self.ghost_closing@,
            )) by {
                assert(self.copies.map_view() =~= pre_copies_map.insert(tkey, new_list));
                assert(pre_copies_map[tkey]@ =~= pre_list) by {
                    old(self).copies.lemma_map_view_at(cidx as int);
                };
                assert forall|t2: (QueueId, RequestId), ci: int|
                    self.copies.dom_spec().contains(t2)
                        && 0 <= ci < (#[trigger] self.copies.map_view()[t2])@.len()
                        && is_worker_copy((#[trigger] self.copies.map_view()[t2]@[ci]))
                implies {
                    &&& self.sessions.dom_spec().contains(t2.0.0)
                    &&& !self.imports.dom_spec().contains(t2)
                    &&& forall|k: int| 0 <= k < self.copies.map_view()[t2]@.len()
                        ==> (#[trigger] self.copies.map_view()[t2]@[k]).deadline.is_none()
                } by {
                    if t2 == tkey {
                        assert(self.copies.map_view()[t2]@[ci] == pre_copies_map[t2]@[ci + 1]);
                        assert forall|k: int| 0 <= k < self.copies.map_view()[t2]@.len() implies
                            (#[trigger] self.copies.map_view()[t2]@[k]).deadline.is_none()
                        by {
                            assert(self.copies.map_view()[t2]@[k] == pre_copies_map[t2]@[k + 1]);
                        };
                    } else {
                        assert(self.copies.map_view()[t2] == pre_copies_map[t2]);
                    }
                };
            };
            assert(slot_copies_wf(self.copies.map_view(), self.owners.map_view())) by {
                assert(self.copies.map_view() =~= pre_copies_map.insert(tkey, new_list));
                assert(pre_copies_map[tkey]@ =~= pre_list) by {
                    old(self).copies.lemma_map_view_at(cidx as int);
                };
                assert forall|t2: (QueueId, RequestId), ci: int|
                    self.copies.dom_spec().contains(t2)
                        && 0 <= ci < (#[trigger] self.copies.map_view()[t2])@.len()
                implies {
                    let cp = (#[trigger] self.copies.map_view()[t2]@[ci]);
                    match cp.to {
                        Target::Slot { owner } => {
                            &&& !cp.fill
                            &&& forall|c2: ClientId, o2: OwnerId|
                                #![trigger self.owners.map_view()[(c2, o2)]]
                                self.owners.dom_spec().contains((c2, o2))
                                    && self.owners.map_view()[(c2, o2)].slot == cp.write
                                    ==> c2 == t2.0.0 && o2 == owner
                        }
                        _ => true,
                    }
                } by {
                    if t2 == tkey {
                        assert(self.copies.map_view()[t2]@[ci] == pre_copies_map[t2]@[ci + 1]);
                    } else {
                        assert(self.copies.map_view()[t2] == pre_copies_map[t2]);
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
                    if ti == cidx as int {
                        assert(self.copies.vals_spec()[ti]@[ci] == pre_copies_vals[ti]@[ci + 1]);
                        assert forall|k: int| 0 <= k < self.copies.vals_spec()[ti]@.len() implies
                            self.copies.vals_spec()[ti]@[k] == pre_copies_vals[ti]@[k + 1]
                        by {};
                    } else {
                        assert(self.copies.vals_spec()[ti] == pre_copies_vals[ti]);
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
                            &&& self.blocks@[cp.write as int].is_some()
                            &&& self.blocks@[cp.write as int].unwrap().valid.nonempty_spec()
                        }
                        _ => true,
                    }
                } by {
                    if ti == cidx as int {
                        assert(self.copies.vals_spec()[ti]@[ci] == pre_copies_vals[ti]@[ci + 1]);
                    } else {
                        assert(self.copies.vals_spec()[ti] == pre_copies_vals[ti]);
                    }
                };
            };
            // The list only lost its first copy: every load fill stays visible (P5).
            old(self).copies.lemma_map_view_at(cidx as int);
            lemma_fills_visible_pop(pre_copies_map, self.cache.map_view(), self.sessions.map_view(), tkey, new_list);
            assert(self.copies.map_view() =~= pre_copies_map.insert(tkey, new_list));
        }
        (copy, last)
    }

    pub(crate) fn copies_remove(&mut self, task: (QueueId, RequestId)) -> (res: Option<Vec<Copy>>)
        requires
            old(self).inv(),
        ensures
            final(self).sessions == old(self).sessions,
            final(self).imports == old(self).imports,
            final(self).inv(),
            old(self).copies.dom_spec().contains(task)
                ==> res == Some(old(self).copies.map_view()[task]),
            !old(self).copies.dom_spec().contains(task) ==> res.is_none(),
            match res {
                Some(cs) => (forall|b: BlockId| #[trigger] held_at(final(self).ghost_held@, b)
                    == held_at(old(self).ghost_held@, b) + copy_list_refs(cs@, b))
                    && (forall|b: BlockId| #[trigger] held_at(final(self).ghost_priv@, b)
                        == held_at(old(self).ghost_priv@, b) + copy_list_priv_write_refs(cs@, b)),
                None => final(self).ghost_held@ == old(self).ghost_held@
                    && final(self).ghost_priv@ == old(self).ghost_priv@,
            },
            final(self).ghost_commit@ == old(self).ghost_commit@,
            keeps_outputs(*old(self), *final(self)),
            final(self).now == old(self).now,
            final(self).regions@ == old(self).regions@,
            final(self).groups == old(self).groups,
            final(self).owners == old(self).owners,
            final(self).cache == old(self).cache,
            final(self).blocks@ == old(self).blocks@,
            final(self).copies.map_view() =~= old(self).copies.map_view().remove(task),
    {
        let ghost pre_vals = self.copies.vals_spec();
        let ghost pre_map = self.copies.map_view();
        let ghost pre_gh = self.ghost_held@;
        let ghost pre_gp = self.ghost_priv@;
        let res = self.copies.remove(&task);
        proof {
            reveal(crate::collections::dense_remove_vals_spec);
            if res.is_some() {
                let cs = res.unwrap();
                let idx = choose|idx: int|
                    0 <= idx < pre_vals.len()
                    && old(self).copies.keys_spec()[idx] == task
                    && pre_vals[idx] == cs
                    && self.copies.vals_spec() =~= if idx == pre_vals.len() - 1 {
                        pre_vals.drop_last()
                    } else {
                        pre_vals.update(idx, pre_vals.last()).drop_last()
                    };
                self.ghost_held = Ghost(held_map_add(pre_gh, |b: BlockId| copy_list_refs(cs@, b)));
                self.ghost_priv = Ghost(held_map_add(pre_gp, |b: BlockId| copy_list_priv_write_refs(cs@, b)));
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
                        pre_vals,
                        self.imported_sources.vals_spec(),
                        b,
                    ));
                    lemma_seq_sum_swap_remove(pre_vals, idx, f_copy_list_refs(b));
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
                            self.groups.vals_spec(),
                            self.holds.vals_spec(),
                            pre_vals,
                            self.imported_sources.vals_spec(),
                            pre_gh,
                            pre_gp,
                            self.ghost_commit@,
                            b,
                        ));
                        lemma_seq_sum_swap_remove(pre_vals, idx, f_copy_list_priv_write_refs(b));
                        lemma_seq_sum_swap_remove(pre_vals, idx, f_copy_list_slot_write_refs(b));
                        lemma_seq_sum_swap_remove(pre_vals, idx, f_copy_list_worker_read_refs(b));
                        lemma_seq_sum_swap_remove(pre_vals, idx, f_copy_list_put_write_refs(b));
                        lemma_seq_sum_swap_remove(pre_vals, idx, f_copy_list_fill_write_refs(b));
                        crate::collections::lemma_seq_sum_le(
                            cs@,
                            f_copy_priv_write_refs(b),
                            f_copy_refs(b),
                        );
                    };
                };
                assert(sessions_meta_wf(
                    self.sessions.map_view(),
                    self.trial.map_view(),
                    self.groups.map_view(),
                    self.owners.map_view(),
                    self.copies.map_view(),
                    self.imports.dom_spec(),
                    self.ghost_closing@,
                )) by {
                    assert(self.copies.map_view() =~= pre_map.remove(task));
                    assert forall|t2: (QueueId, RequestId), ci: int|
                        self.copies.dom_spec().contains(t2)
                            && 0 <= ci < (#[trigger] self.copies.map_view()[t2])@.len()
                            && is_worker_copy((#[trigger] self.copies.map_view()[t2]@[ci]))
                    implies {
                        &&& self.sessions.dom_spec().contains(t2.0.0)
                        &&& !self.imports.dom_spec().contains(t2)
                        &&& forall|k: int| 0 <= k < self.copies.map_view()[t2]@.len()
                            ==> (#[trigger] self.copies.map_view()[t2]@[k]).deadline.is_none()
                    } by {
                        assert(self.copies.map_view()[t2] == pre_map[t2]);
                    };
                };
                assert(slot_copies_wf(self.copies.map_view(), self.owners.map_view())) by {
                    assert(self.copies.map_view() =~= pre_map.remove(task));
                    assert forall|t2: (QueueId, RequestId), ci: int|
                        self.copies.dom_spec().contains(t2)
                            && 0 <= ci < (#[trigger] self.copies.map_view()[t2])@.len()
                    implies {
                        let cp = (#[trigger] self.copies.map_view()[t2]@[ci]);
                        match cp.to {
                            Target::Slot { owner } => {
                                &&& !cp.fill
                                &&& forall|c2: ClientId, o2: OwnerId|
                                    #![trigger self.owners.map_view()[(c2, o2)]]
                                    self.owners.dom_spec().contains((c2, o2))
                                        && self.owners.map_view()[(c2, o2)].slot == cp.write
                                        ==> c2 == t2.0.0 && o2 == owner
                            }
                            _ => true,
                        }
                    } by {
                        assert(pre_map.dom().contains(t2));
                        assert(self.copies.map_view()[t2] == pre_map[t2]);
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
                        if ti == idx && idx < pre_vals.len() - 1 {
                            assert(self.copies.vals_spec()[ti] == pre_vals[pre_vals.len() - 1]);
                        } else {
                            assert(self.copies.vals_spec()[ti] == pre_vals[ti]);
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
                                &&& self.blocks@[cp.write as int].is_some()
                                &&& self.blocks@[cp.write as int].unwrap().valid.nonempty_spec()
                            }
                            _ => true,
                        }
                    } by {
                        if ti == idx && idx < pre_vals.len() - 1 {
                            assert(self.copies.vals_spec()[ti] == pre_vals[pre_vals.len() - 1]);
                        } else {
                            assert(self.copies.vals_spec()[ti] == pre_vals[ti]);
                        }
                    };
                };
            }
            // The task's copies leave: every remaining load fill stays visible (P5).
            lemma_fills_visible_remove(pre_map, self.cache.map_view(), self.sessions.map_view(), task);
            assert(self.copies.map_view() =~= pre_map.remove(task));
        }
        res
    }

    pub(crate) fn responses_find(&self, task: (QueueId, RequestId)) -> (res: Option<usize>)
        requires
            self.responses.wf(),
        ensures
            match res {
                Some(idx) => idx < self.responses.keys_spec().len(),
                None => true,
            },
    {
        self.responses.find(&task)
    }

    pub(crate) fn responses_insert(&mut self, task: (QueueId, RequestId), keys: Vec<Key>)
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
            final(self).blocks@ == old(self).blocks@,
    {
        let _ = self.responses.insert(task, keys);
    }

    pub(crate) fn responses_ensure_empty(&mut self, task: (QueueId, RequestId))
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
        let _ = self.responses.insert_or_get_index(task, Vec::new());
    }

    pub(crate) fn responses_remove(&mut self, task: (QueueId, RequestId)) -> Option<Vec<Key>>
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
    {
        self.responses.remove(&task)
    }

    /// Takes one request of a queue pair and produces its completion: now,
    /// when its stamps are reached, or when its task ends.
    /// Takes one queue-pair request synchronously (running any maintenance work to completion).
    ///
    /// Delegates to [`Self::take_budgeted`] with `usize::MAX` so synchronous and bounded-step
    /// execution share one unified path.
    pub fn take(&mut self, queue: QueueId, id: RequestId, request: Request)
        requires
            old(self).safe_inv(),
        ensures
            final(self).inv(),
            keeps_held(*old(self), *final(self)),
            keeps_outputs(*old(self), *final(self)),
            final(self).now_spec() == old(self).now_spec(),
            final(self).num_regions_spec() == old(self).num_regions_spec(),
    {
        self.take_budgeted(queue, id, request, usize::MAX);
    }

    /// Dispatches one fast-path online request after R1 numbering succeeded.
    pub(crate) fn dispatch_online_request(
        &mut self,
        queue: QueueId,
        id: RequestId,
        request: Request,
    ) -> Taken
        requires
            old(self).safe_inv(),
            old(self).sessions.dom_spec().contains(queue.0),
            !old(self).copies.dom_spec().contains((queue, id)),
            !old(self).imports.dom_spec().contains((queue, id)),
        ensures
            final(self).inv(),
            keeps_held(*old(self), *final(self)),
            keeps_outputs(*old(self), *final(self)),
            final(self).now == old(self).now,
            final(self).regions@.len() == old(self).regions@.len(),
    {
        match request {
            Request::Attach { owner, group } => self.attach(queue, owner, group),
            Request::Detach { owner, after } => self.detach(queue, owner, &after),
            Request::Grow { group, stamp, items } => self.grow(queue, id, group, stamp, items.as_slice()),
            // An answer or a move's end reaches the pool only as the token it answers
            // (`Input::Reply`): the Storage Server consumes the token it holds.
            Request::Reply { .. } | Request::Moved { .. } => Err(Cause::Request),
            Request::Instance => self.instance(queue),
            Request::Lease { arena } => self.lease(queue, arena),
            Request::Owners => Ok(Some(self.owners_of(queue.0))),
            Request::Take {
                owner,
                session,
                lent,
                class,
                at,
                count,
            } => self.take_lent(queue, owner, session, lent, class, at, count),
            Request::Pin {
                owner,
                class,
                at,
                keys,
            } => self.pin(queue, owner, class, at, keys.as_slice()),
            Request::Release {
                owner,
                class,
                at,
                count,
                after,
            } => self.release(queue, owner, class, at, count, &after),
            Request::Commit {
                owner,
                class,
                at,
                key,
                tokens,
                after,
            } => match self.commit_imported(queue, owner, class, at, key, tokens, &after) {
                Ok(Some(completion)) => Ok(Some(completion)),
                Err(cause) => Err(cause),
                Ok(None) => match self.committed(queue, owner, class, at, &after) {
                    Err(cause) => Err(cause),
                    Ok(block) => {
                        let commit = Deferred::Commit {
                            queue,
                            request: id,
                            owner,
                            class,
                            at,
                            block,
                            key,
                            tokens,
                            rest: Vec::new(),
                        };
                        self.defer(queue.0, after, commit);
                        Ok(None)
                    }
                },
            },
            Request::Evict { .. } | Request::List | Request::Resize { .. } => Err(Cause::Request),
            Request::Clone {
                owner,
                class,
                at,
                key,
            } => self.clone_block(queue, id, owner, class, at, key),
            Request::Load {
                owner,
                class,
                at,
                keys,
            } => self.load(queue, id, owner, class, at, keys.as_slice()),
            Request::Store {
                group,
                keys,
                tier: Medium::Remote,
            } => {
                if self.groups_find(queue.0, group).is_none() {
                    Err(Cause::Group)
                } else {
                    self.put(queue, id, keys.as_slice())
                }
            }
            Request::Store { group, keys, tier } => {
                self.store(queue, id, group, keys.as_slice(), tier)
            }
            Request::Save { owner, key, units } => self.save(queue, id, owner, key, units),
            Request::Restore { owner, key } => self.restore(queue, id, owner, key),
            Request::Finish { copy, ok, after } => self.finish(queue, id, copy, ok, after),
            Request::Lend {
                owner,
                lease,
                after,
            } => self.lend(queue, id, owner, lease, after),
            Request::Import {
                owner,
                tables,
                lender,
                push,
                transport,
                trace,
            } => {
                if trace != 0 {
                    self.traces_insert((queue, id), trace);
                }
                self.import(queue, id, owner, tables.as_slice(), (lender, push, transport))
            }
            Request::Prefetch {
                group,
                class,
                units,
                keys,
                deadline,
            } => self.prefetch(queue, id, group, class, units, keys.as_slice(), deadline),
            Request::Replicate {
                owner,
                class,
                at,
                from,
                group,
                after,
            } => self.replicate(queue, id, (owner, class, at), from, group, after),
        }
    }

    /// R1: a request's number is above every number its queue pair's
    /// requests had, its queue pair is of an open session, and no in-flight task already uses
    /// `(queue, id)` (guarding against `ClientId` reuse while a closed session's task runs).
    pub(crate) fn numbered(&mut self, queue: QueueId, id: RequestId) -> (res: Result<(), Cause>)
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
            final(self).sessions == old(self).sessions,
            final(self).imported_sources == old(self).imported_sources,
            final(self).imports == old(self).imports,
            res.is_ok() ==> (
                final(self).sessions.dom_spec().contains(queue.0)
                && !final(self).copies.dom_spec().contains((queue, id))
                && !final(self).imports.dom_spec().contains((queue, id))
            ),
    {
        if self.sessions_find(queue.0).is_none() {
            return Err(Cause::Request);
        }
        if self.copies_find((queue, id)).is_some() || self.imports_find((queue, id)).is_some() {
            return Err(Cause::Request);
        }
        match self.numbers_find(queue) {
            Some(idx) => {
                let (own_max, req_max) = *self.numbers.val_at(idx);
                if id.0 <= req_max {
                    return Err(Cause::Request);
                }
                self.numbers.set_val(idx, (own_max, id.0));
                Ok(())
            }
            None => {
                if id.0 == 0 {
                    return Err(Cause::Request);
                }
                let _ = self.numbers.insert(queue, (0, id.0));
                Ok(())
            }
        }
    }

    /// Looks up the owner named by a request (scoped to its session, R1), refusing lent or
    /// importing owners; returns the owner's index in `self.owners`.
    pub(crate) fn settled(&self, client: ClientId, owner: OwnerId) -> (res: Result<usize, Cause>)
        requires
            self.owners.wf(),
        ensures
            match res {
                Ok(idx) => idx < self.owners.keys_spec().len()
                    && self.owners.keys_spec()[idx as int] == (client, owner),
                Err(_) => true,
            },
    {
        match self.owners_find(client, owner) {
            Some(idx) => {
                if self.owners.val_at(idx).moving {
                    Err(Cause::Owner)
                } else {
                    Ok(idx)
                }
            }
            None => Err(Cause::Owner),
        }
    }


}

} // verus!

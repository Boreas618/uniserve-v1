#[cfg(verus_keep_ghost)]
use vstd::arithmetic::div_mod::*;
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use vstd::set_lib::*;

use crate::collections::FifoQueue;

#[cfg(verus_keep_ghost)]
use super::spec::*;
use super::types::*;

verus! {

impl Contexts {
    proof fn lemma_alloc_block_counts(
        old_blocks: Seq<Block>,
        new_blocks: Seq<Block>,
        b: int,
        g: usize,
        num_groups: nat,
    )
        requires
            new_blocks.len() == old_blocks.len(),
            0 <= b < old_blocks.len(),
            num_groups <= usize::MAX as nat,
            (g as int) < num_groups as int,
            old_blocks[b].state == BlockState::Free,
            new_blocks[b].state != BlockState::Free,
            new_blocks[b].group == Some(g),
            forall|i: int| 0 <= i < old_blocks.len() && i != b ==> new_blocks[i] == old_blocks[i],
        ensures
            blocks_free_set(new_blocks).len() + 1 == blocks_free_set(old_blocks).len(),
            forall|gg: int| 0 <= gg < num_groups as int ==> {
                if gg == g as int {
                    (#[trigger] blocks_used_in_group(new_blocks, gg)).len()
                        == blocks_used_in_group(old_blocks, gg).len() + 1
                } else {
                    (#[trigger] blocks_used_in_group(new_blocks, gg)).len()
                        == blocks_used_in_group(old_blocks, gg).len()
                }
            },
    {
        let n = old_blocks.len();
        lemma_idx_range_finite(n);
        let old_f = blocks_free_set(old_blocks);
        let new_f = blocks_free_set(new_blocks);
        assert(old_f.subset_of(idx_range(n)));
        lemma_len_subset(old_f, idx_range(n));
        assert(old_f.contains(b));
        assert(!new_f.contains(b));
        assert(new_f =~= old_f.remove(b));

        assert forall|gg: int| 0 <= gg < num_groups as int implies {
            if gg == g as int {
                (#[trigger] blocks_used_in_group(new_blocks, gg)).len()
                    == blocks_used_in_group(old_blocks, gg).len() + 1
            } else {
                (#[trigger] blocks_used_in_group(new_blocks, gg)).len()
                    == blocks_used_in_group(old_blocks, gg).len()
            }
        } by {
            let old_s = blocks_used_in_group(old_blocks, gg);
            let new_s = blocks_used_in_group(new_blocks, gg);
            assert(old_s.subset_of(idx_range(n)));
            lemma_len_subset(old_s, idx_range(n));
            if gg == g as int {
                assert(!old_s.contains(b));
                assert(new_s =~= old_s.insert(b));
            } else {
                assert(new_s =~= old_s) by {
                    assert forall|i: int| new_s.contains(i) <==> old_s.contains(i) by {
                        if i == b {
                            assert(old_blocks[b].state == BlockState::Free);
                            assert(new_blocks[b].group == Some(g));
                            assert(g != gg as usize);
                        }
                    };
                };
            }
        };
    }

    proof fn lemma_free_block_counts(
        old_blocks: Seq<Block>,
        new_blocks: Seq<Block>,
        b: int,
        g: usize,
        num_groups: nat,
    )
        requires
            new_blocks.len() == old_blocks.len(),
            0 <= b < old_blocks.len(),
            num_groups <= usize::MAX as nat,
            (g as int) < num_groups as int,
            old_blocks[b].state != BlockState::Free,
            old_blocks[b].group == Some(g),
            new_blocks[b].state == BlockState::Free,
            forall|i: int| 0 <= i < old_blocks.len() && i != b ==> new_blocks[i] == old_blocks[i],
        ensures
            blocks_free_set(new_blocks).len() == blocks_free_set(old_blocks).len() + 1,
            forall|gg: int| 0 <= gg < num_groups as int ==> {
                if gg == g as int {
                    (#[trigger] blocks_used_in_group(new_blocks, gg)).len() + 1
                        == blocks_used_in_group(old_blocks, gg).len()
                } else {
                    (#[trigger] blocks_used_in_group(new_blocks, gg)).len()
                        == blocks_used_in_group(old_blocks, gg).len()
                }
            },
    {
        let n = old_blocks.len();
        lemma_idx_range_finite(n);
        let old_f = blocks_free_set(old_blocks);
        let new_f = blocks_free_set(new_blocks);
        assert(old_f.subset_of(idx_range(n)));
        lemma_len_subset(old_f, idx_range(n));
        assert(!old_f.contains(b));
        assert(new_f =~= old_f.insert(b));

        assert forall|gg: int| 0 <= gg < num_groups as int implies {
            if gg == g as int {
                (#[trigger] blocks_used_in_group(new_blocks, gg)).len() + 1
                    == blocks_used_in_group(old_blocks, gg).len()
            } else {
                (#[trigger] blocks_used_in_group(new_blocks, gg)).len()
                    == blocks_used_in_group(old_blocks, gg).len()
            }
        } by {
            let old_s = blocks_used_in_group(old_blocks, gg);
            let new_s = blocks_used_in_group(new_blocks, gg);
            assert(old_s.subset_of(idx_range(n)));
            lemma_len_subset(old_s, idx_range(n));
            if gg == g as int {
                assert(old_s.contains(b));
                assert(new_s =~= old_s.remove(b));
            } else {
                assert(new_s =~= old_s) by {
                    assert forall|i: int| new_s.contains(i) <==> old_s.contains(i) by {
                        if i == b {
                            assert(new_blocks[b].state == BlockState::Free);
                            assert(old_blocks[b].group == Some(g));
                            assert(g != gg as usize);
                        }
                    };
                };
            }
        };
    }

    pub(super) proof fn lemma_same_group_nonfree_counts(
        old_blocks: Seq<Block>,
        new_blocks: Seq<Block>,
        b: int,
        num_groups: nat,
    )
        requires
            new_blocks.len() == old_blocks.len(),
            0 <= b < old_blocks.len(),
            old_blocks[b].state != BlockState::Free,
            new_blocks[b].state != BlockState::Free,
            new_blocks[b].group == old_blocks[b].group,
            forall|i: int| 0 <= i < old_blocks.len() && i != b ==> new_blocks[i] == old_blocks[i],
        ensures
            blocks_free_set(new_blocks) =~= blocks_free_set(old_blocks),
            forall|gg: int| 0 <= gg < num_groups as int ==>
                (#[trigger] blocks_used_in_group(new_blocks, gg)) =~= blocks_used_in_group(old_blocks, gg),
    {
    }

    proof fn lemma_unheld_block_not_in_req(old_m: &Self, new_m: &Self, b: int)
        requires
            old_m.wf(),
            new_m.config_wf(),
            0 <= b < old_m.blocks@.len(),
            new_m.blocks@.len() == old_m.blocks@.len(),
            new_m.reqs@ == old_m.reqs@,
            new_m.decls@ == old_m.decls@,
            new_m.num_indices == old_m.num_indices,
            forall|r: int| 0 <= r < old_m.reqs@.len() ==> !old_m.spec_holds(r, b),
        ensures
            forall|r: int, bb: int| 0 <= r < new_m.reqs@.len() && 0 <= bb < new_m.blocks@.len() ==>
                new_m.spec_holds(r, bb) == old_m.spec_holds(r, bb),
            forall|r: int| 0 <= r < new_m.reqs@.len() ==> {
                let req = #[trigger] new_m.reqs@[r];
                &&& forall|c: int, k: int| 0 <= c < new_m.decls@.len() && 0 <= k < new_m.num_indices as int ==>
                    req.tab@[c]@[k] != Some(b as usize)
                &&& forall|c: int| 0 <= c < new_m.decls@.len() ==>
                    req.live@[c] != Some(b as usize)
            },
    {
        assert forall|r: int, bb: int| 0 <= r < new_m.reqs@.len() && 0 <= bb < new_m.blocks@.len()
            implies new_m.spec_holds(r, bb) == old_m.spec_holds(r, bb)
        by {};
        assert forall|r: int| 0 <= r < new_m.reqs@.len() implies {
            let req = #[trigger] new_m.reqs@[r];
            &&& forall|c: int, k: int| 0 <= c < new_m.decls@.len() && 0 <= k < new_m.num_indices as int ==>
                req.tab@[c]@[k] != Some(b as usize)
            &&& forall|c: int| 0 <= c < new_m.decls@.len() ==>
                req.live@[c] != Some(b as usize)
        } by {
            assert(!old_m.spec_holds(r, b));
        };
    }

    proof fn lemma_unheld_block_change_step_inv(old_m: &Self, new_m: &Self, b: int)
        requires
            old_m.wf(),
            new_m.config_wf(),
            0 <= b < old_m.blocks@.len(),
            new_m.blocks@.len() == old_m.blocks@.len(),
            forall|i: int| 0 <= i < old_m.blocks@.len() && i != b ==> new_m.blocks@[i] == old_m.blocks@[i],
            new_m.reqs@ == old_m.reqs@,
            new_m.decls@ == old_m.decls@,
            new_m.ver == old_m.ver,
            new_m.block_size == old_m.block_size,
            new_m.max_len == old_m.max_len,
            new_m.num_indices == old_m.num_indices,
            forall|r: int| 0 <= r < old_m.reqs@.len() ==> !old_m.spec_holds(r, b),
        ensures
            new_m.step_inv(),
    {
        Self::lemma_unheld_block_not_in_req(old_m, new_m, b);
        reveal(Contexts::step_inv);
        assert forall|r: int| 0 <= r < new_m.reqs@.len() implies match (#[trigger] new_m.reqs@[r]).step {
            None => true,
            Some(s) =>
                s.forwarded ==> (
                    forall|c: int, i: int|
                        0 <= c < new_m.decls@.len()
                        && new_m.decls@[c].kind == Kind::Append
                        && (s.base as int) <= i < (s.top as int) ==>
                        match #[trigger] new_m.reqs@[r].tab@[c]@[block_of(i, new_m.block_size as int)] {
                            Some(bb) => new_m.blocks@[bb as int].val@[slot_of(i, new_m.block_size as int)]
                                == Some(pos_content(
                                    new_m.ver as nat,
                                    c as nat,
                                    new_m.decls@[c].by_content,
                                    s.inputs@,
                                    i,
                                )),
                            None => false,
                        }
                ),
        } by {
            if let Some(s) = new_m.reqs@[r].step {
                if s.forwarded {
                    assert forall|c: int, i: int|
                        0 <= c < new_m.decls@.len()
                        && new_m.decls@[c].kind == Kind::Append
                        && (s.base as int) <= i < (s.top as int)
                    implies match #[trigger] new_m.reqs@[r].tab@[c]@[block_of(i, new_m.block_size as int)] {
                        Some(bb) => new_m.blocks@[bb as int].val@[slot_of(i, new_m.block_size as int)]
                            == Some(pos_content(
                                new_m.ver as nat,
                                c as nat,
                                new_m.decls@[c].by_content,
                                s.inputs@,
                                i,
                            )),
                        None => false,
                    } by {
                        lemma_div_mod_bounds(i, new_m.block_size as int, new_m.max_len as int, new_m.num_indices as int);
                        let k = block_of(i, new_m.block_size as int);
                        assert(new_m.reqs@[r].tab@[c]@[k] != Some(b as usize));
                    };
                }
            }
        };
    }

    proof fn lemma_unheld_block_change_content_inv(old_m: &Self, new_m: &Self, b: int)
        requires
            old_m.wf(),
            new_m.config_wf(),
            0 <= b < old_m.blocks@.len(),
            new_m.blocks@.len() == old_m.blocks@.len(),
            forall|i: int| 0 <= i < old_m.blocks@.len() && i != b ==> new_m.blocks@[i] == old_m.blocks@[i],
            new_m.reqs@ == old_m.reqs@,
            new_m.decls@ == old_m.decls@,
            new_m.ver == old_m.ver,
            new_m.block_size == old_m.block_size,
            new_m.max_len == old_m.max_len,
            new_m.num_indices == old_m.num_indices,
            forall|r: int| 0 <= r < old_m.reqs@.len() ==> !old_m.spec_holds(r, b),
        ensures
            new_m.content_inv(),
    {
        Self::lemma_unheld_block_not_in_req(old_m, new_m, b);
        reveal(Contexts::content_inv);
        assert forall|r: int| 0 <= r < new_m.reqs@.len() && (#[trigger] new_m.reqs@[r]).state == RequestState::Running
        implies {
            let req = new_m.reqs@[r];
            forall|c: int, i: int|
                0 <= c < new_m.decls@.len()
                && new_m.decls@[c].kind == Kind::Append
                && 0 <= i < req.n as int ==>
                match #[trigger] req.tab@[c]@[block_of(i, new_m.block_size as int)] {
                    Some(bb) => new_m.blocks@[bb as int].val@[slot_of(i, new_m.block_size as int)]
                        == Some(pos_content(
                            new_m.ver as nat,
                            c as nat,
                            new_m.decls@[c].by_content,
                            req.rec@,
                            i,
                        )),
                    None => true,
                }
        } by {
            let req = new_m.reqs@[r];
            assert forall|c: int, i: int|
                0 <= c < new_m.decls@.len()
                && new_m.decls@[c].kind == Kind::Append
                && 0 <= i < req.n as int
            implies match #[trigger] req.tab@[c]@[block_of(i, new_m.block_size as int)] {
                Some(bb) => new_m.blocks@[bb as int].val@[slot_of(i, new_m.block_size as int)]
                    == Some(pos_content(
                        new_m.ver as nat,
                        c as nat,
                        new_m.decls@[c].by_content,
                        req.rec@,
                        i,
                    )),
                None => true,
            } by {
                lemma_div_mod_bounds(i, new_m.block_size as int, new_m.max_len as int, new_m.num_indices as int);
                let k = block_of(i, new_m.block_size as int);
                assert(req.tab@[c]@[k] != Some(b as usize));
            };
        };
    }

    proof fn lemma_unheld_block_change_priv_unique(old_m: &Self, new_m: &Self, b: int)
        requires
            old_m.wf(),
            new_m.config_wf(),
            0 <= b < old_m.blocks@.len(),
            new_m.blocks@.len() == old_m.blocks@.len(),
            forall|i: int| 0 <= i < old_m.blocks@.len() && i != b ==> new_m.blocks@[i] == old_m.blocks@[i],
            new_m.reqs@ == old_m.reqs@,
            new_m.decls@ == old_m.decls@,
            new_m.num_indices == old_m.num_indices,
            forall|r: int| 0 <= r < old_m.reqs@.len() ==> !old_m.spec_holds(r, b),
        ensures
            new_m.priv_unique(),
    {
        Self::lemma_unheld_block_not_in_req(old_m, new_m, b);
        reveal(Contexts::priv_unique);
    }

    /// Modular proof lemma: changing one unheld block `b` while preserving `block_inv` and `count_inv`
    /// preserves all request-side invariants (`req_inv`, `step_inv`, `content_inv`, `retained_inv`, `priv_unique`).
    proof fn lemma_unheld_block_change_preserves_wf(old_m: &Self, new_m: &Self, b: int)
        requires
            old_m.wf(),
            new_m.config_wf(),
            new_m.block_inv(),
            new_m.count_inv(),
            0 <= b < old_m.blocks@.len(),
            new_m.blocks@.len() == old_m.blocks@.len(),
            forall|i: int| 0 <= i < old_m.blocks@.len() && i != b ==> new_m.blocks@[i] == old_m.blocks@[i],
            new_m.reqs@ == old_m.reqs@,
            new_m.decls@ == old_m.decls@,
            new_m.caps@ == old_m.caps@,
            new_m.ver == old_m.ver,
            new_m.ever == old_m.ever,
            new_m.block_size == old_m.block_size,
            new_m.max_len == old_m.max_len,
            new_m.num_indices == old_m.num_indices,
            forall|r: int| 0 <= r < old_m.reqs@.len() ==> !old_m.spec_holds(r, b),
        ensures
            new_m.wf(),
    {
        Self::lemma_unheld_block_not_in_req(old_m, new_m, b);
        assert(new_m.req_inv());
        Self::lemma_unheld_block_change_step_inv(old_m, new_m, b);
        Self::lemma_unheld_block_change_content_inv(old_m, new_m, b);
        assert(new_m.retained_inv()) by {
            reveal(Contexts::retained_inv);
        };
        Self::lemma_unheld_block_change_priv_unique(old_m, new_m, b);
    }

    fn find_free(&self) -> (res: Option<usize>)
        requires
            self.config_wf(),
            self.count_inv(),
        ensures
            match res {
                Some(b) => (b as int) < self.blocks@.len() && self.blocks@[b as int].state == BlockState::Free,
                None => self.free_count == 0,
            },
    {
        let nb = self.blocks.len();
        let mut i: usize = 0;
        while i < nb
            invariant
                0 <= i <= nb,
                nb == self.blocks@.len(),
                forall|j: int| 0 <= j < i as int ==> self.blocks@[j].state != BlockState::Free,
            decreases nb - i,
        {
            if matches!(self.blocks[i].state, BlockState::Free) {
                return Some(i);
            }
            i = i + 1;
        }
        proof {
            assert(self.free_set() =~= Set::<int>::empty());
            assert(self.free_set().len() == 0);
        }
        None
    }

    pub(super) fn lookup_shared(&self, g: usize, key: &BlockKey) -> (res: Option<usize>)
        requires
            (g as int) < self.caps@.len(),
        ensures
            match res {
                Some(b) => {
                    &&& (b as int) < self.blocks@.len()
                    &&& self.blocks@[b as int].state == BlockState::Shared
                    &&& self.blocks@[b as int].group == Some(g)
                    &&& match self.blocks@[b as int].key {
                        Some(k) => k.spec_view() == key.spec_view(),
                        None => false,
                    }
                }
                None => !self.has_shared_key(g, key.spec_view()),
            },
    {
        let nb = self.blocks.len();
        let mut i: usize = 0;
        while i < nb
            invariant
                0 <= i <= nb,
                nb == self.blocks@.len(),
                forall|b: int| 0 <= b < i as int ==>
                    !(self.blocks@[b].state == BlockState::Shared
                      && self.blocks@[b].group == Some(g)
                      && match self.blocks@[b].key {
                          Some(k) => k.spec_view() == key.spec_view(),
                          None => false,
                      }),
            decreases nb - i,
        {
            if matches!(self.blocks[i].state, BlockState::Shared) {
                if let Some(bg) = self.blocks[i].group {
                    if bg == g {
                        if let Some(ref bk) = self.blocks[i].key {
                            if key_eq(bk, key) {
                                return Some(i);
                            }
                        }
                    }
                }
            }
            i = i + 1;
        }
        None
    }

    pub(super) fn alloc_private_block(
        &mut self,
        g: usize,
        val: Ghost<Seq<Option<SpecContent>>>,
    ) -> (b: usize)
        requires
            old(self).wf(),
            (g as int) < old(self).caps@.len(),
            old(self).used@[g as int] < old(self).caps@[g as int],
            old(self).free_count > 0,
            val@.len() == old(self).block_size as int,
        ensures
            final(self).wf(),
            (b as int) < final(self).blocks@.len(),
            old(self).blocks@[b as int].state == BlockState::Free,
            forall|r: int| 0 <= r < old(self).reqs@.len() ==> !old(self).spec_holds(r, b as int),
            final(self).blocks@.len() == old(self).blocks@.len(),
            final(self).blocks@[b as int].state == BlockState::Private,
            final(self).blocks@[b as int].group == Some(g),
            final(self).blocks@[b as int].key.is_none(),
            final(self).blocks@[b as int].val@ == val@,
            forall|i: int| 0 <= i < old(self).blocks@.len() && i != b as int ==>
                final(self).blocks@[i] == old(self).blocks@[i],
            final(self).free_count + 1 == old(self).free_count,
            final(self).used@[g as int] == old(self).used@[g as int] + 1,
            forall|gg: int| 0 <= gg < old(self).caps@.len() && gg != g as int ==>
                final(self).used@[gg] == old(self).used@[gg],
            final(self).reqs@ == old(self).reqs@,
            final(self).decls@ == old(self).decls@,
            final(self).caps@ == old(self).caps@,
            final(self).ver == old(self).ver,
            final(self).ever == old(self).ever,
            final(self).block_size == old(self).block_size,
            final(self).max_len == old(self).max_len,
            final(self).num_indices == old(self).num_indices,
    {
        let b = match self.find_free() {
            Some(idx) => idx,
            None => {
                proof { assert(false); }
                0
            }
        };
        let ghost old_blocks = self.blocks@;
        proof {
            old(self).lemma_wf_implies_isolated();
            assert forall|r: int| 0 <= r < old(self).reqs@.len() implies !old(self).spec_holds(r, b as int) by {
                if old(self).spec_holds(r, b as int) {
                    assert(old(self).blocks@[b as int].state != BlockState::Free);
                }
            };
        }
        self.blocks.set(b, Block {
            state: BlockState::Private,
            group: Some(g),
            key: None,
            val,
        });
        let u = self.used[g];
        self.used.set(g, u + 1);
        self.free_count = self.free_count - 1;
        proof {
            Self::lemma_alloc_block_counts(old_blocks, self.blocks@, b as int, g, self.caps@.len());
            Self::lemma_unheld_block_change_preserves_wf(old(self), self, b as int);
        }
        b
    }

    pub(super) fn alloc_shared_block(&mut self, g: usize, key: BlockKey) -> (b: usize)
        requires
            old(self).wf(),
            (g as int) < old(self).caps@.len(),
            old(self).used@[g as int] < old(self).caps@[g as int],
            old(self).free_count > 0,
            old(self).valid_key(key.spec_view()),
        ensures
            final(self).wf(),
            (b as int) < final(self).blocks@.len(),
            old(self).blocks@[b as int].state == BlockState::Free,
            forall|r: int| 0 <= r < old(self).reqs@.len() ==> !old(self).spec_holds(r, b as int),
            final(self).blocks@.len() == old(self).blocks@.len(),
            final(self).blocks@[b as int].state == BlockState::Shared,
            final(self).blocks@[b as int].group == Some(g),
            final(self).blocks@[b as int].key == Some(key),
            final(self).blocks@[b as int].val@ =~= key_content(key.spec_view(), final(self).block_size as nat),
            forall|i: int| 0 <= i < old(self).blocks@.len() && i != b as int ==>
                final(self).blocks@[i] == old(self).blocks@[i],
            final(self).free_count + 1 == old(self).free_count,
            final(self).used@[g as int] == old(self).used@[g as int] + 1,
            forall|gg: int| 0 <= gg < old(self).caps@.len() && gg != g as int ==>
                final(self).used@[gg] == old(self).used@[gg],
            final(self).reqs@ == old(self).reqs@,
            final(self).decls@ == old(self).decls@,
            final(self).caps@ == old(self).caps@,
            final(self).ver == old(self).ver,
            final(self).ever == old(self).ever,
            final(self).block_size == old(self).block_size,
            final(self).max_len == old(self).max_len,
            final(self).num_indices == old(self).num_indices,
    {
        let b = match self.find_free() {
            Some(idx) => idx,
            None => {
                proof { assert(false); }
                0
            }
        };
        let ghost old_blocks = self.blocks@;
        proof {
            old(self).lemma_wf_implies_isolated();
            assert forall|r: int| 0 <= r < old(self).reqs@.len() implies !old(self).spec_holds(r, b as int) by {
                if old(self).spec_holds(r, b as int) {
                    assert(old(self).blocks@[b as int].state != BlockState::Free);
                }
            };
        }
        let ghost val = key_content(key.spec_view(), self.block_size as nat);
        self.blocks.set(b, Block {
            state: BlockState::Shared,
            group: Some(g),
            key: Some(key),
            val: Ghost(val),
        });
        let u = self.used[g];
        self.used.set(g, u + 1);
        self.free_count = self.free_count - 1;
        proof {
            Self::lemma_alloc_block_counts(old_blocks, self.blocks@, b as int, g, self.caps@.len());
            Self::lemma_unheld_block_change_preserves_wf(old(self), self, b as int);
        }
        b
    }

    fn free_unheld_block(&mut self, b: usize)
        requires
            old(self).wf(),
            (b as int) < old(self).blocks@.len(),
            old(self).blocks@[b as int].state != BlockState::Free,
            forall|r: int| 0 <= r < old(self).reqs@.len() ==> !old(self).spec_holds(r, b as int),
        ensures
            final(self).wf(),
            final(self).blocks@.len() == old(self).blocks@.len(),
            final(self).blocks@[b as int].state == BlockState::Free,
            final(self).blocks@[b as int].group.is_none(),
            final(self).blocks@[b as int].key.is_none(),
            final(self).blocks@[b as int].val@ =~= blank_val(final(self).block_size as nat),
            forall|i: int| 0 <= i < old(self).blocks@.len() && i != b as int ==>
                final(self).blocks@[i] == old(self).blocks@[i],
            final(self).free_count == old(self).free_count + 1,
            match old(self).blocks@[b as int].group {
                Some(g) => {
                    &&& final(self).used@[g as int] + 1 == old(self).used@[g as int]
                    &&& forall|gg: int| 0 <= gg < old(self).caps@.len() && gg != g as int ==>
                        final(self).used@[gg] == old(self).used@[gg]
                }
                None => false,
            },
            final(self).reqs@ == old(self).reqs@,
            final(self).decls@ == old(self).decls@,
            final(self).caps@ == old(self).caps@,
            final(self).ver == old(self).ver,
            final(self).ever == old(self).ever,
            final(self).block_size == old(self).block_size,
            final(self).max_len == old(self).max_len,
            final(self).num_indices == old(self).num_indices,
    {
        let g = match self.blocks[b].group {
            Some(g) => g,
            None => {
                proof { assert(false); }
                0
            }
        };
        let ghost old_blocks = self.blocks@;
        let bs = self.block_size;
        proof {
            let n = old_blocks.len();
            lemma_idx_range_finite(n);
            let old_f = self.free_set();
            assert(old_f.subset_of(idx_range(n)));
            lemma_len_subset(old_f, idx_range(n));
            assert(!old_f.contains(b as int));
            assert(old_f.insert(b as int).subset_of(idx_range(n)));
            lemma_len_subset(old_f.insert(b as int), idx_range(n));
            let old_u = self.group_used_set(g as int);
            assert(old_u.contains(b as int));
            assert(old_u.subset_of(idx_range(n)));
            lemma_len_subset(old_u, idx_range(n));
            assert(old_u.len() >= 1);
        }
        self.blocks.set(b, Block {
            state: BlockState::Free,
            group: None,
            key: None,
            val: Ghost(blank_val(bs as nat)),
        });
        let u = self.used[g];
        self.used.set(g, u - 1);
        self.free_count = self.free_count + 1;
        proof {
            Self::lemma_free_block_counts(old_blocks, self.blocks@, b as int, g, self.caps@.len());
            Self::lemma_unheld_block_change_preserves_wf(old(self), self, b as int);
        }
    }

    pub(super) fn empty_tab(num_ctx: usize, num_indices: usize) -> (res: Vec<Vec<Option<usize>>>)
        ensures
            res@.len() == num_ctx as int,
            forall|c: int| 0 <= c < num_ctx as int ==> {
                &&& (#[trigger] res@[c])@.len() == num_indices as int
                &&& forall|k: int| 0 <= k < num_indices as int ==> res@[c]@[k].is_none()
            },
    {
        let mut tab: Vec<Vec<Option<usize>>> = Vec::new();
        let mut c: usize = 0;
        while c < num_ctx
            invariant
                0 <= c <= num_ctx,
                tab@.len() == c as int,
                forall|cc: int| 0 <= cc < c as int ==> {
                    &&& (#[trigger] tab@[cc])@.len() == num_indices as int
                    &&& forall|k: int| 0 <= k < num_indices as int ==> tab@[cc]@[k].is_none()
                },
            decreases num_ctx - c,
        {
            let mut row: Vec<Option<usize>> = Vec::new();
            let mut k: usize = 0;
            while k < num_indices
                invariant
                    0 <= k <= num_indices,
                    row@.len() == k as int,
                    forall|kk: int| 0 <= kk < k as int ==> row@[kk].is_none(),
                decreases num_indices - k,
            {
                row.push(None);
                k = k + 1;
            }
            tab.push(row);
            c = c + 1;
        }
        tab
    }

    pub(super) fn empty_live(num_ctx: usize) -> (res: Vec<Option<usize>>)
        ensures
            res@.len() == num_ctx as int,
            forall|c: int| 0 <= c < num_ctx as int ==> res@[c].is_none(),
    {
        let mut live: Vec<Option<usize>> = Vec::new();
        let mut c: usize = 0;
        while c < num_ctx
            invariant
                0 <= c <= num_ctx,
                live@.len() == c as int,
                forall|cc: int| 0 <= cc < c as int ==> live@[cc].is_none(),
            decreases num_ctx - c,
        {
            live.push(None);
            c = c + 1;
        }
        live
    }

    pub(super) fn clone_tab(src: &Vec<Vec<Option<usize>>>, num_ctx: usize, num_indices: usize) -> (res: Vec<Vec<Option<usize>>>)
        requires
            src@.len() == num_ctx as int,
            forall|c: int| 0 <= c < num_ctx as int ==> (#[trigger] src@[c])@.len() == num_indices as int,
        ensures
            res@.len() == num_ctx as int,
            forall|c: int| 0 <= c < num_ctx as int ==> {
                &&& (#[trigger] res@[c])@.len() == num_indices as int
                &&& forall|k: int| 0 <= k < num_indices as int ==> res@[c]@[k] == src@[c]@[k]
            },
    {
        let mut out: Vec<Vec<Option<usize>>> = Vec::new();
        let mut c: usize = 0;
        while c < num_ctx
            invariant
                0 <= c <= num_ctx,
                src@.len() == num_ctx as int,
                forall|cc: int| 0 <= cc < num_ctx as int ==> (#[trigger] src@[cc])@.len() == num_indices as int,
                out@.len() == c as int,
                forall|cc: int| 0 <= cc < c as int ==> {
                    &&& (#[trigger] out@[cc])@.len() == num_indices as int
                    &&& forall|k: int| 0 <= k < num_indices as int ==> out@[cc]@[k] == src@[cc]@[k]
                },
            decreases num_ctx - c,
        {
            let mut row: Vec<Option<usize>> = Vec::new();
            let mut k: usize = 0;
            while k < num_indices
                invariant
                    0 <= c < num_ctx,
                    0 <= k <= num_indices,
                    src@.len() == num_ctx as int,
                    src@[c as int]@.len() == num_indices as int,
                    row@.len() == k as int,
                    forall|kk: int| 0 <= kk < k as int ==> row@[kk] == src@[c as int]@[kk],
                decreases num_indices - k,
            {
                row.push(src[c][k]);
                k = k + 1;
            }
            out.push(row);
            c = c + 1;
        }
        out
    }

    fn is_block_held(&self, b: usize) -> (res: bool)
        requires
            self.config_wf(),
            (b as int) < self.blocks@.len(),
        ensures
            res <==> exists|r: int| 0 <= r < self.reqs@.len() && self.spec_holds(r, b as int),
    {
        let nr = self.reqs.len();
        let nc = self.decls.len();
        let ni = self.num_indices;
        let mut r: usize = 0;
        while r < nr
            invariant
                self.config_wf(),
                0 <= r <= nr,
                nr == self.reqs@.len(),
                nc == self.decls@.len(),
                ni == self.num_indices,
                forall|rr: int| 0 <= rr < r as int ==> !self.spec_holds(rr, b as int),
            decreases nr - r,
        {
            let mut c: usize = 0;
            while c < nc
                invariant
                    self.config_wf(),
                    0 <= r < nr,
                    0 <= c <= nc,
                    nr == self.reqs@.len(),
                    nc == self.decls@.len(),
                    ni == self.num_indices,
                    forall|rr: int| 0 <= rr < r as int ==> !self.spec_holds(rr, b as int),
                    forall|cc: int| 0 <= cc < c as int ==> self.reqs@[r as int].live@[cc] != Some(b),
                    forall|cc: int, kk: int| 0 <= cc < c as int && 0 <= kk < ni as int ==>
                        #[trigger] self.reqs@[r as int].tab@[cc]@[kk] != Some(b),
                decreases nc - c,
            {
                if let Some(lb) = self.reqs[r].live[c] {
                    if lb == b {
                        proof {
                            assert(self.spec_holds_live(r as int, b as int));
                            assert(self.spec_holds(r as int, b as int));
                        }
                        return true;
                    }
                }
                let mut k: usize = 0;
                while k < ni
                    invariant
                        self.config_wf(),
                        0 <= r < nr,
                        0 <= c < nc,
                        0 <= k <= ni,
                        nr == self.reqs@.len(),
                        nc == self.decls@.len(),
                        ni == self.num_indices,
                        forall|kk: int| 0 <= kk < k as int ==> self.reqs@[r as int].tab@[c as int]@[kk] != Some(b),
                    decreases ni - k,
                {
                    if let Some(tb) = self.reqs[r].tab[c][k] {
                        if tb == b {
                            proof {
                                assert(self.spec_holds_tab(r as int, b as int));
                                assert(self.spec_holds(r as int, b as int));
                            }
                            return true;
                        }
                    }
                    k = k + 1;
                }
                c = c + 1;
            }
            proof {
                assert(!self.spec_holds_live(r as int, b as int));
                assert forall|cc: int, kk: int|
                    0 <= cc < nc as int && 0 <= kk < ni as int
                implies self.reqs@[r as int].tab@[cc]@[kk] != Some(b) by {};
                assert(!self.spec_holds_tab(r as int, b as int));
                assert(!self.spec_holds(r as int, b as int));
            }
            r = r + 1;
        }
        false
    }

    // -----------------------------------------------------------------------
    // 1. Initialization & Request Arrival
    // -----------------------------------------------------------------------

    /// Fallible verified constructor returning `None` if parameters are invalid or overflow.
    pub fn try_new(
        block_size: usize,
        max_len: usize,
        decls: Vec<ContextDecl>,
        caps: Vec<usize>,
        total_blocks: usize,
    ) -> (res: Option<Self>)
        ensures
            match res {
                Some(m) => {
                    &&& m.wf()
                    &&& spec_init(m)
                    &&& m.coherent()
                    &&& m.retained()
                    &&& m.keyed()
                    &&& m.snapshotted()
                    &&& m.isolated()
                    &&& m.bounded()
                    &&& m.spec_block_size() == block_size
                    &&& m.spec_max_len() == max_len
                    &&& m.spec_decls() == decls@
                    &&& m.spec_caps() == caps@
                    &&& m.spec_blocks().len() == total_blocks as int
                    &&& m.spec_reqs().len() == 0
                    &&& m.spec_ver() == 1
                    &&& m.spec_ever() =~= Set::empty()
                }
                None => true,
            },
    {
        if block_size == 0 || max_len == 0 || caps.is_empty() {
            return None;
        }
        if max_len > usize::MAX - block_size {
            return None;
        }
        let num_indices = (max_len + block_size - 1) / block_size;
        if num_indices > usize::MAX / block_size {
            return None;
        }
        proof {
            lemma_fundamental_div_mod(usize::MAX as int, block_size as int);
            assert(usize::MAX as int == (block_size as int) * (usize::MAX as int / block_size as int) + (usize::MAX as int % block_size as int));
            assert((usize::MAX as int % block_size as int) >= 0) by (nonlinear_arith)
                requires block_size >= 1;
            assert((num_indices as int) * (block_size as int) <= usize::MAX as int) by (nonlinear_arith)
                requires
                    block_size >= 1,
                    num_indices <= usize::MAX / block_size,
                    usize::MAX as int >= (block_size as int) * (usize::MAX as int / block_size as int);
        }

        let ng = caps.len();
        let mut used: Vec<usize> = Vec::new();
        let mut g: usize = 0;
        while g < ng
            invariant
                0 <= g <= ng,
                ng == caps@.len(),
                used@.len() == g as int,
                forall|gg: int| 0 <= gg < g as int ==> used@[gg] == 0,
            decreases ng - g,
        {
            used.push(0);
            g = g + 1;
        }

        let mut blocks: Vec<Block> = Vec::new();
        let mut b: usize = 0;
        while b < total_blocks
            invariant
                0 <= b <= total_blocks,
                blocks@.len() == b as int,
                forall|i: int| 0 <= i < b as int ==> {
                    let blk = #[trigger] blocks@[i];
                    &&& blk.state == BlockState::Free
                    &&& blk.group.is_none()
                    &&& blk.key.is_none()
                    &&& blk.val@ =~= blank_val(block_size as nat)
                },
            decreases total_blocks - b,
        {
            blocks.push(Block {
                state: BlockState::Free,
                group: None,
                key: None,
                val: Ghost(blank_val(block_size as nat)),
            });
            b = b + 1;
        }

        let res = Contexts {
            block_size,
            max_len,
            num_indices,
            decls,
            caps,
            used,
            free_count: total_blocks,
            blocks,
            reqs: Vec::new(),
            ver: 1,
            ever: PrefixSet::new(),
            outputs: FifoQueue::new(),
        };

        proof {
            assert((num_indices as int) * (block_size as int) >= max_len as int) by (nonlinear_arith)
                requires
                    block_size >= 1,
                    max_len >= 1,
                    num_indices as int == ((max_len as int) + (block_size as int) - 1) / (block_size as int);
            lemma_idx_range_finite(total_blocks as nat);
            assert(res.free_set() =~= idx_range(total_blocks as nat));
            assert forall|gg: int| 0 <= gg < res.caps@.len() implies res.group_used_set(gg) =~= Set::<int>::empty() by {};
            reveal(Contexts::step_inv);
            reveal(Contexts::content_inv);
            reveal(Contexts::retained_inv);
            reveal(Contexts::priv_unique);
            assert(res.state_config_wf());
            assert(res.wf());
            assert(spec_init(res)) by {
                assert(res.spec_blocks() == res.blocks@);
                assert(res.spec_used() == res.used@);
                assert(res.spec_caps() == res.caps@);
                assert(res.spec_reqs() == res.reqs@);
            };
            res.lemma_wf_implies_safety();
        }
        Some(res)
    }

    proof fn lemma_add_request_step_inv(old_m: &Self, new_m: &Self, r: int)
        requires
            old_m.wf(),
            new_m.config_wf(),
            r == old_m.reqs@.len(),
            new_m.reqs@.len() == old_m.reqs@.len() + 1,
            forall|i: int| 0 <= i < old_m.reqs@.len() ==> new_m.reqs@[i] == old_m.reqs@[i],
            new_m.reqs@[r].step.is_none(),
            new_m.blocks@ == old_m.blocks@,
            new_m.decls@ == old_m.decls@,
            new_m.ver == old_m.ver,
            new_m.block_size == old_m.block_size,
            new_m.max_len == old_m.max_len,
            new_m.num_indices == old_m.num_indices,
        ensures
            new_m.step_inv(),
    {
        reveal(Contexts::step_inv);
    }

    proof fn lemma_add_request_content_inv(old_m: &Self, new_m: &Self, r: int)
        requires
            old_m.wf(),
            new_m.config_wf(),
            r == old_m.reqs@.len(),
            new_m.reqs@.len() == old_m.reqs@.len() + 1,
            forall|i: int| 0 <= i < old_m.reqs@.len() ==> new_m.reqs@[i] == old_m.reqs@[i],
            new_m.reqs@[r].state == RequestState::Waiting,
            new_m.blocks@ == old_m.blocks@,
            new_m.decls@ == old_m.decls@,
            new_m.ver == old_m.ver,
            new_m.block_size == old_m.block_size,
            new_m.max_len == old_m.max_len,
            new_m.num_indices == old_m.num_indices,
        ensures
            new_m.content_inv(),
    {
        reveal(Contexts::content_inv);
    }

    proof fn lemma_add_request_retained_inv(old_m: &Self, new_m: &Self, r: int)
        requires
            old_m.wf(),
            new_m.config_wf(),
            r == old_m.reqs@.len(),
            new_m.reqs@.len() == old_m.reqs@.len() + 1,
            forall|i: int| 0 <= i < old_m.reqs@.len() ==> new_m.reqs@[i] == old_m.reqs@[i],
            new_m.reqs@[r].state == RequestState::Waiting,
            new_m.decls@ == old_m.decls@,
            new_m.block_size == old_m.block_size,
            new_m.max_len == old_m.max_len,
            new_m.num_indices == old_m.num_indices,
        ensures
            new_m.retained_inv(),
    {
        reveal(Contexts::retained_inv);
    }

    proof fn lemma_add_request_priv_unique(old_m: &Self, new_m: &Self, r: int)
        requires
            old_m.wf(),
            new_m.config_wf(),
            r == old_m.reqs@.len(),
            new_m.reqs@.len() == old_m.reqs@.len() + 1,
            forall|i: int| 0 <= i < old_m.reqs@.len() ==> new_m.reqs@[i] == old_m.reqs@[i],
            forall|c: int, k: int| 0 <= c < new_m.decls@.len() && 0 <= k < new_m.num_indices as int ==>
                new_m.reqs@[r].tab@[c]@[k].is_none(),
            forall|c: int| 0 <= c < new_m.decls@.len() ==> new_m.reqs@[r].live@[c].is_none(),
            new_m.blocks@ == old_m.blocks@,
            new_m.decls@ == old_m.decls@,
            new_m.block_size == old_m.block_size,
            new_m.max_len == old_m.max_len,
            new_m.num_indices == old_m.num_indices,
        ensures
            new_m.priv_unique(),
    {
        reveal(Contexts::priv_unique);
        assert forall|b: int| 0 <= b < new_m.blocks@.len() implies !new_m.spec_holds(r, b) by {};
        assert forall|r1: int, b: int| 0 <= r1 < old_m.reqs@.len() && 0 <= b < new_m.blocks@.len()
            implies new_m.spec_holds(r1, b) == old_m.spec_holds(r1, b)
        by {};
    }

    proof fn lemma_add_request_preserves_wf(old_m: &Self, new_m: &Self, r: int)
        requires
            old_m.wf(),
            new_m.config_wf(),
            new_m.block_inv(),
            new_m.count_inv(),
            new_m.req_inv(),
            r == old_m.reqs@.len(),
            new_m.reqs@.len() == old_m.reqs@.len() + 1,
            forall|i: int| 0 <= i < old_m.reqs@.len() ==> new_m.reqs@[i] == old_m.reqs@[i],
            new_m.reqs@[r].state == RequestState::Waiting,
            new_m.reqs@[r].step.is_none(),
            forall|c: int, k: int| 0 <= c < new_m.decls@.len() && 0 <= k < new_m.num_indices as int ==>
                new_m.reqs@[r].tab@[c]@[k].is_none(),
            forall|c: int| 0 <= c < new_m.decls@.len() ==> new_m.reqs@[r].live@[c].is_none(),
            new_m.blocks@ == old_m.blocks@,
            new_m.decls@ == old_m.decls@,
            new_m.caps@ == old_m.caps@,
            new_m.ver == old_m.ver,
            new_m.ever == old_m.ever,
            new_m.block_size == old_m.block_size,
            new_m.max_len == old_m.max_len,
            new_m.num_indices == old_m.num_indices,
        ensures
            new_m.wf(),
    {
        Self::lemma_add_request_step_inv(old_m, new_m, r);
        Self::lemma_add_request_content_inv(old_m, new_m, r);
        Self::lemma_add_request_retained_inv(old_m, new_m, r);
        Self::lemma_add_request_priv_unique(old_m, new_m, r);
    }

    pub(super) fn add_request(&mut self, home: usize, prompt: Vec<Token>) -> (r: usize)
        requires
            old(self).wf(),
            (home as int) < old(self).caps@.len(),
            1 <= prompt@.len() < old(self).max_len as int,
            old(self).reqs@.len() < usize::MAX as int,
        ensures
            final(self).wf(),
            spec_add_request(*old(self), *final(self), home, prompt@),
            r as int == old(self).reqs@.len(),
            final(self).reqs@.len() == old(self).reqs@.len() + 1,
            final(self).reqs@[r as int].state == RequestState::Waiting,
            final(self).reqs@[r as int].group == home,
            final(self).reqs@[r as int].rec@ == prompt@,
    {
        let r = self.reqs.len();
        let tab = Self::empty_tab(self.decls.len(), self.num_indices);
        let live = Self::empty_live(self.decls.len());
        self.reqs.push(Request {
            state: RequestState::Waiting,
            rec: prompt,
            n: 0,
            group: home,
            tab,
            live,
            step: None,
        });
        proof {
            assert(self.config_wf());
            assert(self.block_inv());
            assert(self.count_inv());
            assert(self.req_inv());
            Self::lemma_add_request_preserves_wf(old(self), self, r as int);
            assert(spec_add_request(*old(self), *self, home, self.reqs@[r as int].rec@)) by {
                reveal(spec_add_request);
                assert(self.spec_reqs() == self.reqs@);
                assert(old(self).spec_reqs() == old(self).reqs@);
                assert(self.spec_reqs()[r as int] == self.reqs@[r as int]);
            };
        }
        r
    }

    // -----------------------------------------------------------------------
    // 2. Release, Preempt, Reclaim, Replace
    // -----------------------------------------------------------------------

    #[verifier::spinoff_prover]
    #[verifier::rlimit(30)]
    fn collect_live_private_blocks(&self, r: usize) -> (res: Vec<usize>)
        requires
            self.wf(),
            (r as int) < self.reqs@.len(),
        ensures
            forall|i: int| 0 <= i < res@.len() ==> {
                let b = (#[trigger] res@[i]) as int;
                &&& 0 <= b < self.blocks@.len()
                &&& self.blocks@[b].state == BlockState::Private
                &&& (exists|cc: int| 0 <= cc < self.decls@.len() && self.reqs@[r as int].live@[cc] == Some(b as usize))
                &&& self.spec_holds(r as int, b)
                &&& forall|r2: int| 0 <= r2 < self.reqs@.len() && r2 != r as int ==> !self.spec_holds(r2, b)
            },
            forall|cc: int| 0 <= cc < self.decls@.len() ==> match #[trigger] self.reqs@[r as int].live@[cc] {
                Some(lb) => exists|i: int| 0 <= i < res@.len() && res@[i] == lb,
                None => true,
            },
            forall|i: int, j: int|
                0 <= i < res@.len() && 0 <= j < res@.len() && i != j ==> res@[i] != res@[j],
    {
        let nc = self.decls.len();
        let mut out: Vec<usize> = Vec::new();
        let mut c: usize = 0;

        while c < nc
            invariant
                self.wf(),
                0 <= c <= nc,
                nc == self.decls@.len(),
                (r as int) < self.reqs@.len(),
                forall|i: int| 0 <= i < out@.len() ==> {
                    let b = (#[trigger] out@[i]) as int;
                    &&& 0 <= b < self.blocks@.len()
                    &&& self.blocks@[b].state == BlockState::Private
                    &&& (exists|cc: int| 0 <= cc < c as int && self.reqs@[r as int].live@[cc] == Some(b as usize))
                    &&& self.spec_holds(r as int, b)
                    &&& forall|r2: int| 0 <= r2 < self.reqs@.len() && r2 != r as int ==> !self.spec_holds(r2, b)
                },
                forall|cc: int| 0 <= cc < c as int ==> match #[trigger] self.reqs@[r as int].live@[cc] {
                    Some(lb) => exists|i: int| 0 <= i < out@.len() && out@[i] == lb,
                    None => true,
                },
                forall|i: int, j: int|
                    0 <= i < out@.len() && 0 <= j < out@.len() && i != j ==> out@[i] != out@[j],
            decreases nc - c,
        {
            if let Some(lb) = self.reqs[r].live[c] {
                let ghost prev_out = out@;
                proof {
                    assert(self.reqs@[r as int].state == RequestState::Running);
                    assert(self.decls@[c as int].kind == Kind::Overwrite);
                    assert((lb as int) < self.blocks@.len());
                    assert(self.blocks@[lb as int].state == BlockState::Private);
                    assert(self.spec_holds_live(r as int, lb as int));
                    assert(self.spec_holds(r as int, lb as int));
                    assert forall|r2: int|
                        0 <= r2 < self.reqs@.len() && r2 != r as int
                    implies !self.spec_holds(r2, lb as int) by {
                        reveal(Contexts::priv_unique);
                    };
                    assert forall|i: int| 0 <= i < out@.len() implies out@[i] != lb by {
                        reveal(Contexts::priv_unique);
                        let cc = choose|cc: int| 0 <= cc < c as int && self.reqs@[r as int].live@[cc] == Some(out@[i]);
                        assert(cc != c as int);
                    };
                }
                out.push(lb);
                proof {
                    assert(out@[prev_out.len() as int] == lb);
                    assert forall|i: int| 0 <= i < out@.len() implies {
                        let b = (#[trigger] out@[i]) as int;
                        &&& 0 <= b < self.blocks@.len()
                        &&& self.blocks@[b].state == BlockState::Private
                        &&& (exists|cc: int| 0 <= cc < (c as int) + 1 && self.reqs@[r as int].live@[cc] == Some(b as usize))
                        &&& self.spec_holds(r as int, b)
                        &&& forall|r2: int| 0 <= r2 < self.reqs@.len() && r2 != r as int ==> !self.spec_holds(r2, b)
                    } by {
                        if i < prev_out.len() {
                            assert(out@[i] == prev_out[i]);
                            let cc = choose|cc: int| 0 <= cc < c as int && self.reqs@[r as int].live@[cc] == Some(prev_out[i]);
                            assert(0 <= cc < (c as int) + 1 && self.reqs@[r as int].live@[cc] == Some(out@[i]));
                        } else {
                            assert(out@[i] == lb);
                            assert(0 <= c as int && (c as int) < (c as int) + 1 && self.reqs@[r as int].live@[c as int] == Some(lb));
                        }
                    };
                    assert forall|i: int, j: int|
                        0 <= i < out@.len() && 0 <= j < out@.len() && i != j
                    implies out@[i] != out@[j] by {
                        if i < prev_out.len() && j < prev_out.len() {
                            assert(out@[i] == prev_out[i] && out@[j] == prev_out[j]);
                        } else if i < prev_out.len() {
                            assert(out@[i] == prev_out[i] && out@[j] == lb);
                        } else {
                            assert(out@[i] == lb && out@[j] == prev_out[j]);
                        }
                    };
                    assert forall|cc: int| 0 <= cc < (c as int) + 1 implies match #[trigger] self.reqs@[r as int].live@[cc] {
                        Some(b2) => exists|i: int| 0 <= i < out@.len() && out@[i] == b2,
                        None => true,
                    } by {
                        if cc < c as int {
                            if let Some(b2) = self.reqs@[r as int].live@[cc] {
                                let i = choose|i: int| 0 <= i < prev_out.len() && prev_out[i] == b2;
                                assert(out@[i] == b2);
                            }
                        } else {
                            assert(out@[prev_out.len() as int] == lb);
                        }
                    };
                }
            } else {
                proof {
                    assert forall|i: int| 0 <= i < out@.len() implies {
                        let b = (#[trigger] out@[i]) as int;
                        &&& 0 <= b < self.blocks@.len()
                        &&& self.blocks@[b].state == BlockState::Private
                        &&& (exists|cc: int| 0 <= cc < (c as int) + 1 && self.reqs@[r as int].live@[cc] == Some(b as usize))
                        &&& self.spec_holds(r as int, b)
                        &&& forall|r2: int| 0 <= r2 < self.reqs@.len() && r2 != r as int ==> !self.spec_holds(r2, b)
                    } by {
                        let cc = choose|cc: int| 0 <= cc < c as int && self.reqs@[r as int].live@[cc] == Some(out@[i]);
                        assert(0 <= cc < (c as int) + 1);
                    };
                }
            }
            c = c + 1;
        }
        out
    }

    #[verifier::spinoff_prover]
    #[verifier::rlimit(30)]
    pub(super) fn collect_private_blocks(&self, r: usize) -> (res: Vec<usize>)
        requires
            self.wf(),
            (r as int) < self.reqs@.len(),
        ensures
            forall|i: int| 0 <= i < res@.len() ==> {
                let b = (#[trigger] res@[i]) as int;
                &&& 0 <= b < self.blocks@.len()
                &&& self.blocks@[b].state == BlockState::Private
                &&& self.spec_holds(r as int, b)
                &&& forall|r2: int| 0 <= r2 < self.reqs@.len() && r2 != r as int ==> !self.spec_holds(r2, b)
            },
            forall|i: int, j: int|
                0 <= i < res@.len() && 0 <= j < res@.len() && i != j ==> res@[i] != res@[j],
            forall|b: int| 0 <= b < self.blocks@.len()
                && self.blocks@[b].state == BlockState::Private
                && self.spec_holds(r as int, b) ==>
                exists|i: int| 0 <= i < res@.len() && res@[i] as int == b,
    {
        let nc = self.decls.len();
        let ni = self.num_indices;
        let mut out = self.collect_live_private_blocks(r);
        let ghost live_len = out@.len();
        let mut c: usize = 0;
        while c < nc
            invariant
                self.wf(),
                0 <= c <= nc,
                nc == self.decls@.len(),
                ni == self.num_indices,
                (r as int) < self.reqs@.len(),
                live_len <= out@.len(),
                forall|i: int| 0 <= i < out@.len() ==> {
                    let b = (#[trigger] out@[i]) as int;
                    &&& 0 <= b < self.blocks@.len()
                    &&& self.blocks@[b].state == BlockState::Private
                    &&& self.spec_holds(r as int, b)
                    &&& forall|r2: int| 0 <= r2 < self.reqs@.len() && r2 != r as int ==> !self.spec_holds(r2, b)
                    &&& (i < live_len ==>
                        exists|cc: int| 0 <= cc < nc as int && self.reqs@[r as int].live@[cc] == Some(b as usize))
                    &&& (i >= live_len ==>
                        exists|cc: int, kk: int| 0 <= cc < c as int && 0 <= kk < ni as int
                            && self.reqs@[r as int].tab@[cc]@[kk] == Some(b as usize))
                },
                forall|cc: int| 0 <= cc < nc as int ==> match #[trigger] self.reqs@[r as int].live@[cc] {
                    Some(lb) => exists|i: int| 0 <= i < out@.len() && out@[i] == lb,
                    None => true,
                },
                forall|cc: int, kk: int| 0 <= cc < c as int && 0 <= kk < ni as int && self.decls@[cc].kind == Kind::Append ==>
                    match #[trigger] self.reqs@[r as int].tab@[cc]@[kk] {
                        Some(tb) => self.blocks@[tb as int].state == BlockState::Private ==>
                            exists|i: int| 0 <= i < out@.len() && out@[i] == tb,
                        None => true,
                    },
                forall|i: int, j: int|
                    0 <= i < out@.len() && 0 <= j < out@.len() && i != j ==> out@[i] != out@[j],
            decreases nc - c,
        {
            if matches!(self.decls[c].kind, Kind::Append) {
                let mut k: usize = 0;
                while k < ni
                    invariant
                        self.wf(),
                        0 <= c < nc,
                        0 <= k <= ni,
                        nc == self.decls@.len(),
                        ni == self.num_indices,
                        self.decls@[c as int].kind == Kind::Append,
                        (r as int) < self.reqs@.len(),
                        live_len <= out@.len(),
                        forall|i: int| 0 <= i < out@.len() ==> {
                            let b = (#[trigger] out@[i]) as int;
                            &&& 0 <= b < self.blocks@.len()
                            &&& self.blocks@[b].state == BlockState::Private
                            &&& self.spec_holds(r as int, b)
                            &&& forall|r2: int| 0 <= r2 < self.reqs@.len() && r2 != r as int ==> !self.spec_holds(r2, b)
                            &&& (i < live_len ==>
                                exists|cc: int| 0 <= cc < nc as int && self.reqs@[r as int].live@[cc] == Some(b as usize))
                            &&& (i >= live_len ==>
                                exists|cc: int, kk: int|
                                    ((0 <= cc < c as int && 0 <= kk < ni as int) || (cc == c as int && 0 <= kk < k as int))
                                    && self.reqs@[r as int].tab@[cc]@[kk] == Some(b as usize))
                        },
                        forall|cc: int| 0 <= cc < nc as int ==> match #[trigger] self.reqs@[r as int].live@[cc] {
                            Some(lb) => exists|i: int| 0 <= i < out@.len() && out@[i] == lb,
                            None => true,
                        },
                        forall|cc: int, kk: int|
                            ((0 <= cc < c as int && 0 <= kk < ni as int) || (cc == c as int && 0 <= kk < k as int))
                            && self.decls@[cc].kind == Kind::Append ==>
                            match #[trigger] self.reqs@[r as int].tab@[cc]@[kk] {
                                Some(tb) => self.blocks@[tb as int].state == BlockState::Private ==>
                                    exists|i: int| 0 <= i < out@.len() && out@[i] == tb,
                                None => true,
                            },
                        forall|i: int, j: int|
                            0 <= i < out@.len() && 0 <= j < out@.len() && i != j ==> out@[i] != out@[j],
                    decreases ni - k,
                {
                    if let Some(tb) = self.reqs[r].tab[c][k] {
                        proof {
                            assert(self.reqs@[r as int].state == RequestState::Running);
                            assert((tb as int) < self.blocks@.len());
                        }
                        if matches!(self.blocks[tb].state, BlockState::Private) {
                            let ghost prev_out = out@;
                            proof {
                                assert(self.spec_holds_tab(r as int, tb as int));
                                assert(self.spec_holds(r as int, tb as int));
                                assert forall|r2: int|
                                    0 <= r2 < self.reqs@.len() && r2 != r as int
                                implies !self.spec_holds(r2, tb as int) by {
                                    reveal(Contexts::priv_unique);
                                };
                                assert forall|i: int| 0 <= i < out@.len() implies out@[i] != tb by {
                                    reveal(Contexts::priv_unique);
                                    if i < live_len {
                                        let cc = choose|cc: int| 0 <= cc < nc as int && self.reqs@[r as int].live@[cc] == Some(out@[i]);
                                        assert(self.reqs@[r as int].tab@[c as int]@[k as int] != Some(out@[i]));
                                    } else {
                                        let (cc, kk) = choose|cc: int, kk: int|
                                            ((0 <= cc < c as int && 0 <= kk < ni as int) || (cc == c as int && 0 <= kk < k as int))
                                            && self.reqs@[r as int].tab@[cc]@[kk] == Some(out@[i]);
                                        assert(!(cc == c as int && kk == k as int));
                                    }
                                };
                            }
                            out.push(tb);
                            proof {
                                assert forall|cc: int| 0 <= cc < nc as int implies match #[trigger] self.reqs@[r as int].live@[cc] {
                                    Some(lb) => exists|i: int| 0 <= i < out@.len() && out@[i] == lb,
                                    None => true,
                                } by {
                                    if let Some(lb) = self.reqs@[r as int].live@[cc] {
                                        let i = choose|i: int| 0 <= i < prev_out.len() && prev_out[i] == lb;
                                        assert(out@[i] == lb);
                                    }
                                };
                                assert forall|cc: int, kk: int|
                                    ((0 <= cc < c as int && 0 <= kk < ni as int) || (cc == c as int && 0 <= kk < (k as int) + 1))
                                    && self.decls@[cc].kind == Kind::Append
                                implies match #[trigger] self.reqs@[r as int].tab@[cc]@[kk] {
                                    Some(tb2) => self.blocks@[tb2 as int].state == BlockState::Private ==>
                                        exists|i: int| 0 <= i < out@.len() && out@[i] == tb2,
                                    None => true,
                                } by {
                                    if cc == c as int && kk == k as int {
                                        assert(out@[prev_out.len() as int] == tb);
                                    } else if let Some(tb2) = self.reqs@[r as int].tab@[cc]@[kk] {
                                        if self.blocks@[tb2 as int].state == BlockState::Private {
                                            let i = choose|i: int| 0 <= i < prev_out.len() && prev_out[i] == tb2;
                                            assert(out@[i] == tb2);
                                        }
                                    }
                                };
                            }
                        }
                    }
                    k = k + 1;
                }
            }
            c = c + 1;
        }
        proof {
            assert forall|b: int| 0 <= b < self.blocks@.len()
                && self.blocks@[b].state == BlockState::Private
                && self.spec_holds(r as int, b)
            implies exists|i: int| 0 <= i < out@.len() && out@[i] as int == b by {
                if self.spec_holds_live(r as int, b) {
                    let cc = choose|cc: int| 0 <= cc < nc as int && self.reqs@[r as int].live@[cc] == Some(b as usize);
                    let i = choose|i: int| 0 <= i < out@.len() && out@[i] == (b as usize);
                    assert(out@[i] as int == b);
                } else {
                    let (cc, kk) = choose|cc: int, kk: int|
                        0 <= cc < nc as int && 0 <= kk < ni as int && self.reqs@[r as int].tab@[cc]@[kk] == Some(b as usize);
                    assert(self.reqs@[r as int].state == RequestState::Running);
                    assert(self.decls@[cc].kind == Kind::Append) by {
                        if self.decls@[cc].kind != Kind::Append {
                            assert(self.decls@[cc].kind == Kind::Overwrite);
                            assert(self.blocks@[b].state == BlockState::Shared);
                        }
                    };
                    let i = choose|i: int| 0 <= i < out@.len() && out@[i] == (b as usize);
                    assert(out@[i] as int == b);
                }
            };
        }
        out
    }

    pub(super) fn free_unheld_list(&mut self, to_free: &Vec<usize>)
        requires
            old(self).wf(),
            forall|i: int| 0 <= i < to_free@.len() ==> {
                let b = (#[trigger] to_free@[i]) as int;
                &&& 0 <= b < old(self).blocks@.len()
                &&& old(self).blocks@[b].state != BlockState::Free
                &&& forall|r: int| 0 <= r < old(self).reqs@.len() ==> !old(self).spec_holds(r, b)
            },
            forall|i: int, j: int|
                0 <= i < to_free@.len() && 0 <= j < to_free@.len() && i != j ==>
                    to_free@[i] != to_free@[j],
        ensures
            final(self).wf(),
            final(self).reqs@ == old(self).reqs@,
            final(self).decls@ == old(self).decls@,
            final(self).caps@ == old(self).caps@,
            final(self).ver == old(self).ver,
            final(self).ever == old(self).ever,
            final(self).block_size == old(self).block_size,
            final(self).max_len == old(self).max_len,
            final(self).num_indices == old(self).num_indices,
            final(self).blocks@.len() == old(self).blocks@.len(),
            forall|i: int| 0 <= i < to_free@.len() ==>
                spec_block_free(final(self).blocks@[to_free@[i] as int], final(self).block_size as nat),
            forall|b: int| 0 <= b < old(self).blocks@.len()
                && (forall|i: int| 0 <= i < to_free@.len() ==> to_free@[i] as int != b) ==>
                final(self).blocks@[b] == old(self).blocks@[b],
    {
        let len = to_free.len();
        let mut i: usize = 0;
        while i < len
            invariant
                self.wf(),
                0 <= i <= len,
                len == to_free@.len(),
                self.reqs@ == old(self).reqs@,
                self.decls@ == old(self).decls@,
                self.caps@ == old(self).caps@,
                self.ver == old(self).ver,
                self.ever == old(self).ever,
                self.block_size == old(self).block_size,
                self.max_len == old(self).max_len,
                self.num_indices == old(self).num_indices,
                self.blocks@.len() == old(self).blocks@.len(),
                forall|j: int| 0 <= j < i as int ==> {
                    let bb = (#[trigger] to_free@[j]) as int;
                    &&& 0 <= bb < self.blocks@.len()
                    &&& spec_block_free(self.blocks@[bb], self.block_size as nat)
                },
                forall|b: int| 0 <= b < old(self).blocks@.len()
                    && (forall|j: int| 0 <= j < i as int ==> to_free@[j] as int != b) ==>
                    self.blocks@[b] == old(self).blocks@[b],
                forall|j: int| i as int <= j < len as int ==> {
                    let b = (#[trigger] to_free@[j]) as int;
                    &&& 0 <= b < self.blocks@.len()
                    &&& self.blocks@[b].state != BlockState::Free
                    &&& forall|r: int| 0 <= r < self.reqs@.len() ==> !self.spec_holds(r, b)
                },
                forall|a: int, b_idx: int|
                    0 <= a < len as int && 0 <= b_idx < len as int && a != b_idx ==>
                        to_free@[a] != to_free@[b_idx],
            decreases len - i,
        {
            let b = to_free[i];
            let ghost pre = *self;
            self.free_unheld_block(b);
            proof {
                assert forall|j: int| 0 <= j < (i as int) + 1 implies {
                    let bb = (#[trigger] to_free@[j]) as int;
                    &&& 0 <= bb < self.blocks@.len()
                    &&& spec_block_free(self.blocks@[bb], self.block_size as nat)
                } by {
                    if j < i as int {
                        assert(to_free@[j] != b);
                    }
                };
                assert forall|bb: int| 0 <= bb < old(self).blocks@.len()
                    && (forall|j: int| 0 <= j < (i as int) + 1 ==> to_free@[j] as int != bb)
                implies self.blocks@[bb] == old(self).blocks@[bb] by {
                    assert(to_free@[i as int] as int != bb);
                    assert(bb != b as int);
                    assert(pre.blocks@[bb] == old(self).blocks@[bb]);
                };
                assert forall|j: int| (i as int) + 1 <= j < len as int implies {
                    let bb = (#[trigger] to_free@[j]) as int;
                    &&& 0 <= bb < self.blocks@.len()
                    &&& self.blocks@[bb].state != BlockState::Free
                    &&& forall|r: int| 0 <= r < self.reqs@.len() ==> !self.spec_holds(r, bb)
                } by {
                    let bb = to_free@[j] as int;
                    assert(to_free@[j] != b);
                    assert forall|r: int| 0 <= r < self.reqs@.len() implies !self.spec_holds(r, bb) by {
                        assert(!pre.spec_holds(r, bb));
                        assert(self.spec_holds(r, bb) == pre.spec_holds(r, bb));
                    };
                };
            }
            i = i + 1;
        }
    }

    pub(super) proof fn lemma_same_blocks_preserves_block_count_inv(pre: &Self, post: &Self)
        requires
            pre.block_inv(),
            pre.count_inv(),
            post.blocks@ == pre.blocks@,
            post.decls@ == pre.decls@,
            post.caps@ == pre.caps@,
            post.used@ == pre.used@,
            post.free_count == pre.free_count,
            post.ver == pre.ver,
            post.ever@ == pre.ever@,
            post.block_size == pre.block_size,
        ensures
            post.block_inv(),
            post.count_inv(),
    {
        assert(post.block_inv()) by {
            assert forall|b: int| 0 <= b < post.blocks@.len() implies {
                let blk = #[trigger] post.blocks@[b];
                &&& blk.val@.len() == post.block_size as int
                &&& match blk.state {
                    BlockState::Free => {
                        &&& blk.group.is_none()
                        &&& blk.key.is_none()
                        &&& blk.val@ =~= blank_val(post.block_size as nat)
                    }
                    BlockState::Private => {
                        &&& match blk.group {
                            Some(g) => (g as int) < post.caps@.len(),
                            None => false,
                        }
                        &&& blk.key.is_none()
                    }
                    BlockState::Shared => {
                        &&& match blk.group {
                            Some(g) => (g as int) < post.caps@.len(),
                            None => false,
                        }
                        &&& match blk.key {
                            Some(k) => {
                                &&& post.valid_key(k.spec_view())
                                &&& blk.val@ =~= key_content(k.spec_view(), post.block_size as nat)
                            }
                            None => false,
                        }
                    }
                }
            } by {
                assert(post.blocks@[b] == pre.blocks@[b]);
                if post.blocks@[b].state == BlockState::Shared {
                    let k = post.blocks@[b].key.unwrap();
                    assert(pre.valid_key(k.spec_view()));
                    assert(post.valid_key(k.spec_view()));
                }
            };
        };
        assert(post.count_inv()) by {
            assert(post.free_set() =~= pre.free_set());
            assert forall|g: int| 0 <= g < post.caps@.len() implies {
                &&& post.used@[g] as nat == post.group_used_set(g).len()
                &&& post.used@[g] <= post.caps@[g]
            } by {
                assert(post.group_used_set(g) =~= pre.group_used_set(g));
            };
        };
    }

    #[verifier::spinoff_prover]
    #[verifier::rlimit(30)]
    pub(super) proof fn lemma_release_set_wf(pre: &Self, post: &Self, r: int)
        requires
            pre.wf(),
            0 <= r < pre.reqs@.len(),
            post.reqs@.len() == pre.reqs@.len(),
            forall|r2: int| 0 <= r2 < pre.reqs@.len() && r2 != r ==> post.reqs@[r2] == pre.reqs@[r2],
            post.blocks@ == pre.blocks@,
            post.decls@ == pre.decls@,
            post.caps@ == pre.caps@,
            post.used@ == pre.used@,
            post.free_count == pre.free_count,
            post.ver == pre.ver,
            post.ever == pre.ever,
            post.outputs == pre.outputs,
            post.block_size == pre.block_size,
            post.max_len == pre.max_len,
            post.num_indices == pre.num_indices,
            post.reqs@[r].state != RequestState::Running,
            post.reqs@[r].n == 0,
            post.reqs@[r].step.is_none(),
            post.reqs@[r].group < post.caps@.len(),
            post.reqs@[r].rec@.len() >= 1,
            post.reqs@[r].state != RequestState::Done ==> post.reqs@[r].rec@.len() < post.max_len as int,
            post.reqs@[r].tab@.len() == post.decls@.len(),
            post.reqs@[r].live@.len() == post.decls@.len(),
            forall|c: int| 0 <= c < post.decls@.len() ==> (#[trigger] post.reqs@[r].tab@[c])@.len() == post.num_indices as int,
            forall|c: int, k: int| 0 <= c < post.decls@.len() && 0 <= k < post.num_indices as int ==>
                post.reqs@[r].tab@[c]@[k].is_none(),
            forall|c: int| 0 <= c < post.decls@.len() ==> post.reqs@[r].live@[c].is_none(),
        ensures
            post.wf(),
            forall|b: int| 0 <= b < post.blocks@.len() ==> !post.spec_holds(r, b),
            forall|r2: int, b: int| 0 <= r2 < post.reqs@.len() && r2 != r && 0 <= b < post.blocks@.len() ==>
                post.spec_holds(r2, b) == pre.spec_holds(r2, b),
    {
        Self::lemma_same_blocks_preserves_block_count_inv(pre, post);
        assert(post.state_config_wf()) by {
            assert forall|rr: int| 0 <= rr < post.reqs@.len() implies {
                let req = #[trigger] post.reqs@[rr];
                &&& req.group < post.caps@.len()
                &&& req.tab@.len() == post.decls@.len()
                &&& req.live@.len() == post.decls@.len()
                &&& forall|c: int| 0 <= c < post.decls@.len() ==>
                    (#[trigger] req.tab@[c])@.len() == post.num_indices as int
            } by {
                if rr != r {
                    assert(post.reqs@[rr] == pre.reqs@[rr]);
                }
            };
        };
        assert(post.req_inv()) by {
            assert forall|rr: int| 0 <= rr < post.reqs@.len() implies {
                let req = #[trigger] post.reqs@[rr];
                &&& req.rec@.len() >= 1
                &&& req.state != RequestState::Done ==> req.rec@.len() < post.max_len as int
                &&& req.state != RequestState::Running ==> {
                    &&& req.n == 0
                    &&& req.step.is_none()
                    &&& forall|c: int, k: int|
                        0 <= c < post.decls@.len() && 0 <= k < post.num_indices as int ==>
                            req.tab@[c]@[k].is_none()
                    &&& forall|c: int|
                        0 <= c < post.decls@.len() ==> req.live@[c].is_none()
                }
                &&& req.state == RequestState::Running ==> {
                    &&& (req.n as int) < req.rec@.len()
                    &&& (req.n as int) < post.max_len as int
                    &&& forall|c: int| 0 <= c < post.decls@.len() && post.decls@[c].kind == Kind::Append ==> {
                        &&& req.live@[c].is_none()
                        &&& forall|k: int| 0 <= k < post.num_indices as int ==>
                            match #[trigger] req.tab@[c]@[k] {
                                Some(b) => {
                                    &&& (b as int) < post.blocks@.len()
                                    &&& post.blocks@[b as int].state != BlockState::Free
                                    &&& post.blocks@[b as int].group == Some(req.group)
                                    &&& ((k + 1) * (post.block_size as int) > req.n as int ==>
                                        post.blocks@[b as int].state == BlockState::Private)
                                    &&& (req.step.is_none() ==>
                                        k * (post.block_size as int) < req.n as int)
                                }
                                None => true,
                            }
                    }
                    &&& forall|c: int| 0 <= c < post.decls@.len() && post.decls@[c].kind == Kind::Overwrite ==> {
                        &&& match req.live@[c] {
                            Some(lb) => {
                                &&& (lb as int) < post.blocks@.len()
                                &&& post.blocks@[lb as int].state == BlockState::Private
                                &&& post.blocks@[lb as int].group == Some(req.group)
                            }
                            None => false,
                        }
                        &&& forall|k: int| 0 <= k < post.num_indices as int ==>
                            match #[trigger] req.tab@[c]@[k] {
                                Some(b) => {
                                    &&& (b as int) < post.blocks@.len()
                                    &&& post.blocks@[b as int].state == BlockState::Shared
                                    &&& post.blocks@[b as int].group == Some(req.group)
                                }
                                None => true,
                            }
                    }
                }
            } by {
                if rr != r {
                    assert(post.reqs@[rr] == pre.reqs@[rr]);
                }
            };
        };
        assert(post.step_inv()) by {
            reveal(Contexts::step_inv);
            assert forall|rr: int| 0 <= rr < post.reqs@.len() && (#[trigger] post.reqs@[rr]).step.is_some() implies {
                let req = post.reqs@[rr];
                let s = req.step.unwrap();
                let plen: int = if req.rec@.len() < s.top as int { req.rec@.len() as int } else { s.top as int };
                &&& req.state == RequestState::Running
                &&& s.base == req.n
                &&& s.base < s.top
                &&& s.top <= post.max_len
                &&& s.inputs@.len() == s.top as int
                &&& s.inputs@.subrange(0, plen) =~= req.rec@.subrange(0, plen)
                &&& s.blocks@.len() == post.decls@.len()
                &&& forall|c: int| 0 <= c < post.decls@.len() ==> (#[trigger] s.blocks@[c])@.len() == post.num_indices as int
                &&& forall|c: int, k: int|
                    0 <= c < post.decls@.len()
                    && post.decls@[c].kind == Kind::Append
                    && 0 <= k < post.num_indices as int ==> {
                        &&& s.blocks@[c]@[k] == req.tab@[c]@[k]
                        &&& (step_index(k, s.base as int, s.top as int, post.block_size as int) ==>
                            match req.tab@[c]@[k] {
                                Some(b) => (b as int) < post.blocks@.len()
                                    && post.blocks@[b as int].state == BlockState::Private,
                                None => false,
                            })
                    }
                &&& s.forwarded ==> (
                    forall|c: int, i: int|
                        0 <= c < post.decls@.len()
                        && post.decls@[c].kind == Kind::Append
                        && (s.base as int) <= i < (s.top as int) ==>
                        match #[trigger] req.tab@[c]@[block_of(i, post.block_size as int)] {
                            Some(b) => post.blocks@[b as int].val@[slot_of(i, post.block_size as int)]
                                == Some(pos_content(post.ver as nat, c as nat, post.decls@[c].by_content, s.inputs@, i)),
                            None => false,
                        }
                )
            } by {
                assert(rr != r);
                assert(post.reqs@[rr] == pre.reqs@[rr]);
            };
        };
        assert(post.content_inv()) by {
            reveal(Contexts::content_inv);
            let bs = post.block_size as int;
            assert forall|rr: int| 0 <= rr < post.reqs@.len() && (#[trigger] post.reqs@[rr]).state == RequestState::Running implies {
                let req = post.reqs@[rr];
                &&& forall|c: int, i: int|
                    0 <= c < post.decls@.len()
                    && post.decls@[c].kind == Kind::Append
                    && 0 <= i < req.n as int ==>
                    match #[trigger] req.tab@[c]@[block_of(i, bs)] {
                        Some(b) => post.blocks@[b as int].val@[slot_of(i, bs)]
                            == Some(pos_content(post.ver as nat, c as nat, post.decls@[c].by_content, req.rec@, i)),
                        None => true,
                    }
                &&& forall|c: int|
                    0 <= c < post.decls@.len()
                    && post.decls@[c].kind == Kind::Overwrite ==>
                    match req.live@[c] {
                        Some(lb) => match req.step {
                            Some(s) if s.forwarded =>
                                post.blocks@[lb as int].val@[0]
                                    == Some(state_at(post.ver as nat, c as nat, s.inputs@, s.top as int)),
                            _ =>
                                post.blocks@[lb as int].val@[0]
                                    == Some(state_at(post.ver as nat, c as nat, req.rec@, req.n as int)),
                        },
                        None => false,
                    }
            } by {
                assert(rr != r);
                assert(post.reqs@[rr] == pre.reqs@[rr]);
            };
        };
        assert(post.retained_inv()) by {
            reveal(Contexts::retained_inv);
            assert forall|rr: int| 0 <= rr < post.reqs@.len() && (#[trigger] post.reqs@[rr]).state == RequestState::Running implies {
                let req = post.reqs@[rr];
                forall|c: int, i: int|
                    0 <= c < post.decls@.len()
                    && post.decls@[c].kind == Kind::Append
                    && 0 <= i < req.n as int
                    && reads_pos(post.decls@[c].window as nat, req.n as nat, i as nat) ==>
                    (#[trigger] req.tab@[c]@[block_of(i, post.block_size as int)]).is_some()
            } by {
                assert(rr != r);
                assert(post.reqs@[rr] == pre.reqs@[rr]);
            };
        };
        assert forall|b: int| 0 <= b < post.blocks@.len() implies !post.spec_holds(r, b) by {
            assert(!post.spec_holds_tab(r, b));
            assert(!post.spec_holds_live(r, b));
        };
        assert forall|r2: int, b: int| 0 <= r2 < post.reqs@.len() && r2 != r && 0 <= b < post.blocks@.len()
            implies post.spec_holds(r2, b) == pre.spec_holds(r2, b)
        by {
            assert(post.reqs@[r2] == pre.reqs@[r2]);
            assert(post.spec_holds_tab(r2, b) == pre.spec_holds_tab(r2, b));
            assert(post.spec_holds_live(r2, b) == pre.spec_holds_live(r2, b));
        };
        assert(post.priv_unique()) by {
            reveal(Contexts::priv_unique);
            assert forall|r1: int, r2: int, b: int|
                0 <= r1 < post.reqs@.len() && 0 <= r2 < post.reqs@.len() && 0 <= b < post.blocks@.len()
                && post.blocks@[b].state == BlockState::Private
                && #[trigger] post.spec_holds(r1, b) && #[trigger] post.spec_holds(r2, b)
            implies r1 == r2 by {
                assert(r1 != r && r2 != r);
                assert(pre.spec_holds(r1, b));
                assert(pre.spec_holds(r2, b));
            };
            assert forall|rr: int, c1: int, c2: int, k1: int, k2: int|
                0 <= rr < post.reqs@.len() && 0 <= c1 < post.decls@.len() && 0 <= c2 < post.decls@.len()
                && 0 <= k1 < post.num_indices as int && 0 <= k2 < post.num_indices as int
            implies match #[trigger] post.reqs@[rr].tab@[c1]@[k1] {
                Some(b) => (#[trigger] post.reqs@[rr].tab@[c2]@[k2] == Some(b)
                    && (b as int) < post.blocks@.len()
                    && post.blocks@[b as int].state == BlockState::Private)
                    ==> (c1 == c2 && k1 == k2),
                None => true,
            } by {
                if rr != r {
                    assert(post.reqs@[rr] == pre.reqs@[rr]);
                }
            };
            assert forall|rr: int, c1: int, c2: int, k: int|
                0 <= rr < post.reqs@.len() && 0 <= c1 < post.decls@.len() && 0 <= c2 < post.decls@.len()
                && 0 <= k < post.num_indices as int
            implies match #[trigger] post.reqs@[rr].live@[c1] {
                Some(lb) => #[trigger] post.reqs@[rr].tab@[c2]@[k] != Some(lb),
                None => true,
            } by {
                if rr != r {
                    assert(post.reqs@[rr] == pre.reqs@[rr]);
                }
            };
        };
    }

    pub(super) fn release_request(&mut self, r: usize) -> (freed: Vec<usize>)
        requires
            old(self).wf(),
            (r as int) < old(self).reqs@.len(),
            old(self).reqs@[r as int].state != RequestState::Done,
        ensures
            final(self).wf(),
            final(self).reqs@.len() == old(self).reqs@.len(),
            final(self).reqs@[r as int].state == RequestState::Waiting,
            final(self).reqs@[r as int].n == 0,
            final(self).reqs@[r as int].step.is_none(),
            final(self).reqs@[r as int].rec@ == old(self).reqs@[r as int].rec@,
            final(self).reqs@[r as int].group == old(self).reqs@[r as int].group,
            spec_req_empty_cells(final(self).reqs@[r as int], final(self).decls@.len() as int, final(self).num_indices as int),
            forall|r2: int| 0 <= r2 < old(self).reqs@.len() && r2 != r as int ==>
                final(self).reqs@[r2] == old(self).reqs@[r2],
            final(self).decls@ == old(self).decls@,
            final(self).caps@ == old(self).caps@,
            final(self).ver == old(self).ver,
            final(self).ever == old(self).ever,
            final(self).block_size == old(self).block_size,
            final(self).max_len == old(self).max_len,
            final(self).num_indices == old(self).num_indices,
            final(self).blocks@.len() == old(self).blocks@.len(),
            forall|b: int| 0 <= b < old(self).blocks@.len() ==> {
                if old(self).blocks@[b].state == BlockState::Private && old(self).spec_holds(r as int, b) {
                    spec_block_free(#[trigger] final(self).blocks@[b], final(self).block_size as nat)
                } else {
                    final(self).blocks@[b] == old(self).blocks@[b]
                }
            },
    {
        let to_free = self.collect_private_blocks(r);
        let rec_copy = clone_tokens(&self.reqs[r].rec);
        let g = self.reqs[r].group;
        let new_req = Request {
            state: RequestState::Waiting,
            rec: rec_copy,
            n: 0,
            group: g,
            tab: Self::empty_tab(self.decls.len(), self.num_indices),
            live: Self::empty_live(self.decls.len()),
            step: None,
        };
        let ghost pre = *self;
        self.reqs.set(r, new_req);
        proof {
            Self::lemma_release_set_wf(&pre, self, r as int);
        }
        self.free_unheld_list(&to_free);
        proof {
            assert forall|b: int| 0 <= b < old(self).blocks@.len() implies {
                if old(self).blocks@[b].state == BlockState::Private && old(self).spec_holds(r as int, b) {
                    spec_block_free(#[trigger] self.blocks@[b], self.block_size as nat)
                } else {
                    self.blocks@[b] == old(self).blocks@[b]
                }
            } by {
                if old(self).blocks@[b].state == BlockState::Private && old(self).spec_holds(r as int, b) {
                    let i = choose|i: int| 0 <= i < to_free@.len() && to_free@[i] as int == b;
                    assert(spec_block_free(self.blocks@[to_free@[i] as int], self.block_size as nat));
                } else {
                    assert forall|i: int| 0 <= i < to_free@.len() implies to_free@[i] as int != b by {
                        if to_free@[i] as int == b {
                            assert(old(self).blocks@[b].state == BlockState::Private && old(self).spec_holds(r as int, b));
                        }
                    };
                }
            };
        }
        to_free
    }

    pub(super) fn preempt_inner(&mut self, r: usize) -> (res: Option<Vec<usize>>)
        requires
            old(self).wf(),
            (r as int) < old(self).reqs@.len(),
        ensures
            final(self).wf(),
            res.is_some() ==> spec_preempt(*old(self), *final(self), r),
            res.is_none() ==> spec_stutter(*old(self), *final(self)),
            res.is_some() ==> {
                &&& old(self).reqs@[r as int].state == RequestState::Running
                &&& old(self).reqs@[r as int].step.is_none()
                &&& final(self).reqs@[r as int].state == RequestState::Waiting
                &&& final(self).reqs@[r as int].n == 0
            },
    {
        if !matches!(self.reqs[r].state, RequestState::Running) || self.reqs[r].step.is_some() {
            return None;
        }
        let freed = self.release_request(r);
        proof {
            assert(spec_preempt(*old(self), *self, r)) by {
                reveal(spec_preempt);
                assert(self.spec_reqs() == self.reqs@);
                assert(self.spec_blocks() == self.blocks@);
            };
        }
        Some(freed)
    }

    pub(super) fn reclaim(&mut self, b: usize) -> (ok: bool)
        requires
            old(self).wf(),
            (b as int) < old(self).blocks@.len(),
        ensures
            final(self).wf(),
            ok ==> spec_reclaim(*old(self), *final(self), b),
            !ok ==> spec_stutter(*old(self), *final(self)),
            ok ==> {
                &&& old(self).blocks@[b as int].state == BlockState::Shared
                &&& final(self).blocks@[b as int].state == BlockState::Free
            },
    {
        if !matches!(self.blocks[b].state, BlockState::Shared) {
            return false;
        }
        if self.is_block_held(b) {
            return false;
        }
        self.free_unheld_block(b);
        proof {
            assert(spec_reclaim(*old(self), *self, b)) by {
                reveal(spec_reclaim);
                assert(self.spec_blocks() == self.blocks@);
                assert(self.spec_blocks()[b as int] == self.blocks@[b as int]);
            };
        }
        true
    }

    proof fn lemma_replace_loop_step_blocks(
        init: Contexts,
        pre: Contexts,
        post: Contexts,
        r: int,
    )
        requires
            init.wf(),
            pre.wf(),
            post.wf(),
            pre.decls@ == init.decls@,
            post.decls@ == init.decls@,
            pre.block_size == init.block_size,
            post.block_size == init.block_size,
            pre.num_indices == init.num_indices,
            post.num_indices == init.num_indices,
            pre.blocks@.len() == init.blocks@.len(),
            post.blocks@.len() == init.blocks@.len(),
            pre.reqs@.len() == init.reqs@.len(),
            post.reqs@.len() == init.reqs@.len(),
            0 <= r < init.reqs@.len(),
            pre.reqs@[r] == init.reqs@[r],
            init.reqs@[r].state == RequestState::Running,
            forall|b: int| 0 <= b < init.blocks@.len() ==> {
                if init.blocks@[b].state == BlockState::Private
                    && exists|rr: int| 0 <= rr < r && init.reqs@[rr].state == RequestState::Running && init.spec_holds(rr, b)
                {
                    spec_block_free(#[trigger] pre.blocks@[b], init.block_size as nat)
                } else {
                    pre.blocks@[b] == init.blocks@[b]
                }
            },
            forall|b: int| 0 <= b < init.blocks@.len() ==> {
                if pre.blocks@[b].state == BlockState::Private && pre.spec_holds(r, b) {
                    spec_block_free(#[trigger] post.blocks@[b], init.block_size as nat)
                } else {
                    post.blocks@[b] == pre.blocks@[b]
                }
            },
        ensures
            forall|b: int| 0 <= b < init.blocks@.len() ==> {
                if init.blocks@[b].state == BlockState::Private
                    && exists|rr: int| 0 <= rr < r + 1 && init.reqs@[rr].state == RequestState::Running && init.spec_holds(rr, b)
                {
                    spec_block_free(#[trigger] post.blocks@[b], init.block_size as nat)
                } else {
                    post.blocks@[b] == init.blocks@[b]
                }
            },
    {
        reveal(Contexts::priv_unique);
        assert forall|b: int| 0 <= b < init.blocks@.len() implies {
            if init.blocks@[b].state == BlockState::Private
                && exists|rr: int| 0 <= rr < r + 1 && init.reqs@[rr].state == RequestState::Running && init.spec_holds(rr, b)
            {
                spec_block_free(#[trigger] post.blocks@[b], init.block_size as nat)
            } else {
                post.blocks@[b] == init.blocks@[b]
            }
        } by {
            assert(pre.spec_holds(r, b) == init.spec_holds(r, b)) by {
                assert(pre.spec_holds_tab(r, b) == init.spec_holds_tab(r, b));
                assert(pre.spec_holds_live(r, b) == init.spec_holds_live(r, b));
            };
            if init.blocks@[b].state == BlockState::Private
                && exists|rr: int| 0 <= rr < r + 1 && init.reqs@[rr].state == RequestState::Running && init.spec_holds(rr, b)
            {
                let rr = choose|rr: int| 0 <= rr < r + 1 && init.reqs@[rr].state == RequestState::Running && init.spec_holds(rr, b);
                if rr < r {
                    assert(spec_block_free(pre.blocks@[b], init.block_size as nat));
                    assert(pre.blocks@[b].state == BlockState::Free);
                    assert(post.blocks@[b] == pre.blocks@[b]);
                } else {
                    assert(rr == r);
                    assert(!(exists|r0: int| 0 <= r0 < r && init.reqs@[r0].state == RequestState::Running && init.spec_holds(r0, b))) by {
                        if exists|r0: int| 0 <= r0 < r && init.reqs@[r0].state == RequestState::Running && init.spec_holds(r0, b) {
                            let r0 = choose|r0: int| 0 <= r0 < r && init.reqs@[r0].state == RequestState::Running && init.spec_holds(r0, b);
                            assert(r0 == r);
                        }
                    };
                    assert(pre.blocks@[b] == init.blocks@[b]);
                    assert(pre.blocks@[b].state == BlockState::Private && pre.spec_holds(r, b));
                }
            } else {
                assert(pre.blocks@[b] == init.blocks@[b]);
                if pre.blocks@[b].state == BlockState::Private && pre.spec_holds(r, b) {
                    assert(0 <= r < r + 1 && init.reqs@[r].state == RequestState::Running && init.spec_holds(r, b));
                }
                assert(post.blocks@[b] == pre.blocks@[b]);
            }
        };
    }

    pub(super) fn replace_inner(&mut self, new_decls: Option<Vec<ContextDecl>>) -> (res: Option<(usize, Vec<usize>)>)
        requires
            old(self).wf(),
            old(self).ver < usize::MAX,
        ensures
            final(self).wf(),
            res.is_some() ==> spec_replace(
                *old(self),
                *final(self),
                match new_decls {
                    Some(ds) => Some(ds@),
                    None => None,
                },
            ),
            res.is_none() ==> spec_stutter(*old(self), *final(self)),
            res.is_some() ==> {
                &&& final(self).ver == old(self).ver + 1
                &&& forall|r: int| 0 <= r < final(self).reqs@.len() ==>
                    final(self).reqs@[r].state != RequestState::Running
            },
    {
        let ghost new_decls_spec: Option<Seq<ContextDecl>> = match &new_decls {
            Some(ds) => Some(ds@),
            None => None,
        };
        let nr = self.reqs.len();
        let mut r: usize = 0;
        while r < nr
            invariant
                self.wf(),
                0 <= r <= nr,
                nr == self.reqs@.len(),
                forall|rr: int| 0 <= rr < r as int ==> self.reqs@[rr].step.is_none(),
            decreases nr - r,
        {
            if self.reqs[r].step.is_some() {
                return None;
            }
            r = r + 1;
        }

        let mut freed: Vec<usize> = Vec::new();
        r = 0;
        while r < nr
            invariant
                self.wf(),
                old(self).wf(),
                0 <= r <= nr,
                nr == self.reqs@.len(),
                nr == old(self).reqs@.len(),
                self.decls@ == old(self).decls@,
                self.caps@ == old(self).caps@,
                self.ver == old(self).ver,
                self.ever == old(self).ever,
                self.block_size == old(self).block_size,
                self.max_len == old(self).max_len,
                self.num_indices == old(self).num_indices,
                self.blocks@.len() == old(self).blocks@.len(),
                self.ver < usize::MAX,
                forall|rr: int| 0 <= rr < r as int ==> self.reqs@[rr].state != RequestState::Running,
                forall|rr: int| 0 <= rr < nr as int ==> old(self).reqs@[rr].step.is_none(),
                forall|rr: int| 0 <= rr < nr as int ==> self.reqs@[rr].step.is_none(),
                forall|rr: int| r as int <= rr < nr as int ==> self.reqs@[rr] == old(self).reqs@[rr],
                forall|rr: int| 0 <= rr < r as int ==> {
                    let old_r = old(self).reqs@[rr];
                    let cur_r = #[trigger] self.reqs@[rr];
                    &&& cur_r.state == (if old_r.state == RequestState::Running { RequestState::Waiting } else { old_r.state })
                    &&& cur_r.rec@ == old_r.rec@
                    &&& cur_r.n == 0
                    &&& cur_r.group == old_r.group
                    &&& cur_r.step.is_none()
                    &&& spec_req_empty_cells(cur_r, self.decls@.len() as int, self.num_indices as int)
                },
                forall|b: int| 0 <= b < old(self).blocks@.len() ==> {
                    if old(self).blocks@[b].state == BlockState::Private
                        && exists|rr: int| 0 <= rr < r as int && old(self).reqs@[rr].state == RequestState::Running && old(self).spec_holds(rr, b)
                    {
                        spec_block_free(#[trigger] self.blocks@[b], self.block_size as nat)
                    } else {
                        self.blocks@[b] == old(self).blocks@[b]
                    }
                },
            decreases nr - r,
        {
            if matches!(self.reqs[r].state, RequestState::Running) {
                let ghost pre_r = *self;
                let req_freed = self.release_request(r);
                append_usizes(&mut freed, &req_freed);
                proof {
                    Self::lemma_replace_loop_step_blocks(*old(self), pre_r, *self, r as int);
                }
            } else {
                proof {
                    assert(self.reqs@[r as int].state != RequestState::Running);
                    assert(spec_req_empty_cells(self.reqs@[r as int], self.decls@.len() as int, self.num_indices as int));
                    assert forall|b: int| 0 <= b < old(self).blocks@.len() implies {
                        if old(self).blocks@[b].state == BlockState::Private
                            && exists|rr: int| 0 <= rr < (r as int) + 1 && old(self).reqs@[rr].state == RequestState::Running && old(self).spec_holds(rr, b)
                        {
                            spec_block_free(#[trigger] self.blocks@[b], self.block_size as nat)
                        } else {
                            self.blocks@[b] == old(self).blocks@[b]
                        }
                    } by {
                        if old(self).blocks@[b].state == BlockState::Private
                            && exists|rr: int| 0 <= rr < (r as int) + 1 && old(self).reqs@[rr].state == RequestState::Running && old(self).spec_holds(rr, b)
                        {
                            let rr = choose|rr: int| 0 <= rr < (r as int) + 1 && old(self).reqs@[rr].state == RequestState::Running && old(self).spec_holds(rr, b);
                            assert(rr < r as int);
                        }
                    };
                }
            }
            r = r + 1;
        }

        let ghost pre_bump = *self;
        self.ver = self.ver + 1;
        if let Some(decls) = new_decls {
            let new_nc = decls.len();
            let ni = self.num_indices;
            self.decls = decls;
            let mut new_reqs: Vec<Request> = Vec::new();
            let mut ri: usize = 0;
            while ri < nr
                invariant
                    0 <= ri <= nr,
                    nr == self.reqs@.len(),
                    new_nc == self.decls@.len(),
                    ni == self.num_indices,
                    pre_bump.wf(),
                    self.reqs@ == pre_bump.reqs@,
                    self.blocks@ == pre_bump.blocks@,
                    self.caps@ == pre_bump.caps@,
                    self.used@ == pre_bump.used@,
                    self.free_count == pre_bump.free_count,
                    self.ever == pre_bump.ever,
                    self.outputs == pre_bump.outputs,
                    self.block_size == pre_bump.block_size,
                    self.max_len == pre_bump.max_len,
                    self.num_indices == pre_bump.num_indices,
                    self.ver == pre_bump.ver + 1,
                    forall|rr: int| 0 <= rr < nr as int ==> pre_bump.reqs@[rr].state != RequestState::Running,
                    new_reqs@.len() == ri as int,
                    forall|rr: int| 0 <= rr < ri as int ==> {
                        let req = #[trigger] new_reqs@[rr];
                        &&& req.state == pre_bump.reqs@[rr].state
                        &&& req.state != RequestState::Running
                        &&& req.rec@ == pre_bump.reqs@[rr].rec@
                        &&& req.n == 0
                        &&& req.group == pre_bump.reqs@[rr].group
                        &&& req.step.is_none()
                        &&& req.tab@.len() == new_nc as int
                        &&& req.live@.len() == new_nc as int
                        &&& forall|c: int| 0 <= c < new_nc as int ==> (#[trigger] req.tab@[c])@.len() == ni as int
                        &&& forall|c: int, k: int| 0 <= c < new_nc as int && 0 <= k < ni as int ==> req.tab@[c]@[k].is_none()
                        &&& forall|c: int| 0 <= c < new_nc as int ==> req.live@[c].is_none()
                    },
                decreases nr - ri,
            {
                let rec_copy = clone_tokens(&self.reqs[ri].rec);
                let st = self.reqs[ri].state;
                let grp = self.reqs[ri].group;
                let tab = Self::empty_tab(new_nc, ni);
                let live = Self::empty_live(new_nc);
                new_reqs.push(Request {
                    state: st,
                    rec: rec_copy,
                    n: 0,
                    group: grp,
                    tab,
                    live,
                    step: None,
                });
                ri = ri + 1;
            }
            self.reqs = new_reqs;
        }
        proof {
            assert(self.state_config_wf());
            assert(self.config_wf());
            assert(self.block_inv()) by {
                assert forall|b: int| 0 <= b < self.blocks@.len() implies {
                    let blk = #[trigger] self.blocks@[b];
                    &&& blk.val@.len() == self.block_size as int
                    &&& match blk.state {
                        BlockState::Free => {
                            &&& blk.group.is_none()
                            &&& blk.key.is_none()
                            &&& blk.val@ =~= blank_val(self.block_size as nat)
                        }
                        BlockState::Private => {
                            &&& match blk.group {
                                Some(g) => (g as int) < self.caps@.len(),
                                None => false,
                            }
                            &&& blk.key.is_none()
                        }
                        BlockState::Shared => {
                            &&& match blk.group {
                                Some(g) => (g as int) < self.caps@.len(),
                                None => false,
                            }
                            &&& match blk.key {
                                Some(k) => {
                                    &&& self.valid_key(k.spec_view())
                                    &&& blk.val@ =~= key_content(k.spec_view(), self.block_size as nat)
                                }
                                None => false,
                            }
                        }
                    }
                } by {
                    let blk = self.blocks@[b];
                    assert(blk == pre_bump.blocks@[b]);
                    if blk.state == BlockState::Shared {
                        let k = blk.key.unwrap();
                        assert(pre_bump.valid_key(k.spec_view()));
                        assert(k.spec_view().ver <= pre_bump.ver as nat);
                        assert(k.spec_view().ver < self.ver as nat);
                        assert(self.valid_key(k.spec_view()));
                    }
                };
            };
            assert(self.count_inv());
            assert(self.req_inv());
            assert(self.step_inv()) by {
                reveal(Contexts::step_inv);
            };
            assert(self.content_inv()) by {
                reveal(Contexts::content_inv);
            };
            assert(self.retained_inv()) by {
                reveal(Contexts::retained_inv);
            };
            assert(self.priv_unique()) by {
                reveal(Contexts::priv_unique);
            };
            assert(spec_replace(*old(self), *self, new_decls_spec)) by {
                reveal(spec_replace);
                assert(self.spec_reqs() == self.reqs@);
                assert(self.spec_blocks() == self.blocks@);
                assert(self.spec_decls() == self.decls@);
            };
        }
        Some((self.ver, freed))
    }

    // -----------------------------------------------------------------------
    // 3. Admit (`Admit(r)`)
    // -----------------------------------------------------------------------

    pub(super) fn make_block_key(&self, c: usize, rec: &Vec<Token>, k: usize) -> (key: BlockKey)
        requires
            self.config_wf(),
            (c as int) < self.decls@.len(),
            self.decls@[c as int].kind == Kind::Append,
            (k as int) < self.num_indices as int,
            ((k as int) + 1) * (self.block_size as int) <= rec@.len(),
        ensures
            key.spec_view() == block_key_spec(
                self.ver as nat,
                c as nat,
                self.decls@[c as int].by_content,
                rec@,
                k as int,
                self.block_size as int,
            ),
    {
        let bs = self.block_size;
        proof {
            assert((k as int) * (bs as int) >= 0) by (nonlinear_arith) requires k >= 0, bs >= 1;
            assert((k as int) * (bs as int) + (bs as int) == ((k as int) + 1) * (bs as int)) by (nonlinear_arith)
                requires k >= 0, bs >= 1;
            assert(((k as int) + 1) * (bs as int) <= (self.num_indices as int) * (bs as int)) by (nonlinear_arith)
                requires (k as int) < self.num_indices as int, bs >= 1;
        }
        let end = (k + 1) * bs;
        if self.decls[c].by_content {
            let start = k * bs;
            let toks = slice_tokens(rec, start, end);
            BlockKey { ver: self.ver, ctx: c, form: KeyForm::Content, tokens: toks }
        } else {
            let toks = slice_tokens(rec, 0, end);
            BlockKey { ver: self.ver, ctx: c, form: KeyForm::Prefix, tokens: toks }
        }
    }

    pub(super) fn make_snap_key(&self, c: usize, rec: &Vec<Token>, d: usize) -> (key: BlockKey)
        requires
            self.config_wf(),
            (c as int) < self.decls@.len(),
            self.decls@[c as int].kind == Kind::Overwrite,
            (d as int) <= rec@.len(),
        ensures
            key.spec_view() == snap_key_spec(self.ver as nat, c as nat, rec@, d as int),
    {
        let toks = slice_tokens(rec, 0, d);
        BlockKey { ver: self.ver, ctx: c, form: KeyForm::Snapshot, tokens: toks }
    }

}

} // verus!

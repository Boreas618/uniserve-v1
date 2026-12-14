//! Shared block lifecycle and host tier: `Reclaim`, `Store`, `Load`, `Demote`, `TierLearned` and `TierEvict` (`Contexts.tla` `Store`, `Load`,
//! `Demote`, `TierLearned`), and the query of the tier blocks a waiting request would map once
//! they are loaded.
//!
//! The tier holds copies of shared blocks whose store completed, under the digests the layer
//! itself published them under, and the blocks the pool states its tier holds (another
//! scheduler stored them), with their ghost contents. A block of the tier counts in a group
//! only once the pool loaded it there and the layer took `Load`: admission looks prefixes up in
//! the group's shared blocks alone (`Start`), so a load that never completed is never counted as
//! computed (E1 B6), and a request starts from the deepest position every context reaches there
//! (E1 B24).

use vstd::prelude::*;

use crate::collections::DenseMap;
use crate::key::Key;

use super::keys::{DigestScope, RecordChain, block_digest, snap_digest};
#[cfg(verus_keep_ghost)]
use super::keys::{spec_block_digest, spec_snap_digest};
#[cfg(verus_keep_ghost)]
use super::ops_basic::lemma_learned_preserves;
#[cfg(verus_keep_ghost)]
use super::safety::*;
use super::safety::{dec_unheld_named, inc_unheld_named};
#[cfg(verus_keep_ghost)]
use super::spec::*;
use super::types::*;

verus! {

/// An input that changes nothing but the tier, to one that is keyed, keeps the invariant.
proof fn lemma_tier_frame(pre: Contexts, post: Contexts)
    requires
        pre.state_wf(),
        spec_same_dims(pre, post),
        post.computation == pre.computation,
        post.ever@ == pre.ever@,
        post.pubs@ == pre.pubs@,
        post.skipped@ == pre.skipped@,
        spec_shared_same(pre, post),
        post.reqs@ == pre.reqs@,
        tier_wf(post.tier),
        tier_inv(post.tier.map_view(), post.ever@, post.block_size as nat),
    ensures
        post.state_wf(),
        spec_recorded(pre, post),
        spec_handoff_keeps(pre, post),
{
    lemma_shared_same_views(pre, post);
    lemma_shared_inv_same(pre, post);
    assert(post.config_wf());
    assert(post.req_inv());
    assert(post.step_inv()) by {
        reveal(Contexts::step_inv);
    };
    assert(post.content_inv()) by {
        reveal(Contexts::content_inv);
    };
    assert(post.retained_inv()) by {
        reveal(Contexts::retained_inv);
    };
    assert(post.snap_inv()) by {
        reveal(Contexts::snap_inv);
    };
    assert forall|rr: int| 0 <= rr < pre.reqs@.len() && rr < post.reqs@.len()
        && (#[trigger] pre.reqs@[rr]).state != RequestState::Free
        && post.reqs@[rr].state != RequestState::Free implies {
        &&& post.reqs@[rr].rec@.len() >= pre.reqs@[rr].rec@.len()
        &&& post.reqs@[rr].rec@.subrange(0, pre.reqs@[rr].rec@.len() as int) =~= pre.reqs@[rr].rec@
    } by {};
}

/// The tier with the copy of a keyed shared block of a committed prefix is keyed.
proof fn lemma_tier_insert(pre: Contexts, g: int, x: Key)
    requires
        pre.state_wf(),
        pre.has(g, x),
    ensures
        tier_inv(pre.tier.map_view().insert(x, tier_copy(pre.entry(g, x))), pre.ever@, pre.block_size as nat),
{
    reveal(tier_inv);
    let t = pre.tier.map_view().insert(x, tier_copy(pre.entry(g, x)));
    let b = pre.block_size as nat;
    assert forall|d: Key| #[trigger] t.contains_key(d) implies {
        let e = t[d];
        &&& e.val@.len() == b as int
        &&& e.val@ =~= key_content(e.spec_key(), b)
        &&& e.form != KeyForm::Content ==> pre.ever@.contains(e.tokens@)
    } by {
        if d == x {
            assert(tier_copy(pre.entry(g, x)).spec_key() == pre.entry(g, x).spec_key());
        } else {
            assert(pre.tier.map_view().contains_key(d));
        }
    };
}

/// `Store` preserves the invariant, C7 and C11: the tier gains the copy of a keyed block.
proof fn lemma_store_preserves(pre: Contexts, post: Contexts, group: usize, block: usize)
    requires
        pre.state_wf(),
        tier_wf(post.tier),
        spec_store(pre, post, group, block),
    ensures
        post.state_wf(),
        spec_recorded(pre, post),
        spec_handoff_keeps(pre, post),
{
    reveal(spec_store);
    let x = choose|x: Key| #[trigger] pre.has(group as int, x) && pre.entry(group as int, x).id == Some(block) && {
        &&& !pre.tier.map_view().contains_key(x)
        &&& post.tier.map_view() == pre.tier.map_view().insert(x, tier_copy(pre.entry(group as int, x)))
    };
    lemma_tier_insert(pre, group as int, x);
    lemma_tier_frame(pre, post);
}

/// `Load` is `Learned` of the tier's block under its own key: the group gains a block that
/// holds the content its key names, of a prefix already committed.
proof fn lemma_load_learned(pre: Contexts, post: Contexts, group: usize, block: usize, digest: Key)
    requires
        pre.state_wf(),
        spec_load(pre, post, group, block, digest),
    ensures
        spec_learned(pre, post, group, block, pre.tier.map_view()[digest].spec_key(), digest),
{
    reveal(spec_load);
    reveal(spec_learned);
    reveal(tier_inv);
    let e = pre.tier.map_view()[digest];
    let key = e.spec_key();
    let g = group as int;
    assert(post.entry(g, digest) == loaded_copy(e, block));
    if key.form != KeyForm::Content {
        assert(pre.ever@.contains(key.tokens));
        assert(pre.ever@.insert(key.tokens) =~= pre.ever@);
    }
    assert forall|x: Key| #[trigger] post.has(g, x) <==> (pre.has(g, x) || x == digest) by {};
    assert forall|x: Key| pre.has(g, x) implies #[trigger] post.entry(g, x) == pre.entry(g, x) by {
        assert(x != digest);
    };
}

/// `Load` preserves the invariant, C7 and C11.
proof fn lemma_load_preserves(pre: Contexts, post: Contexts, group: usize, block: usize, digest: Key)
    requires
        pre.state_wf(),
        spec_load(pre, post, group, block, digest),
    ensures
        post.state_wf(),
        spec_recorded(pre, post),
        spec_handoff_keeps(pre, post),
{
    lemma_load_learned(pre, post, group, block, digest);
    reveal(spec_load);
    reveal(spec_learned);
    lemma_learned_preserves(pre, post, group, block, pre.tier.map_view()[digest].spec_key(), digest);
}

/// `Demote` preserves the invariant, C7 and C11: it is `Reclaim` of the block, the tier keeping
/// its copy.
proof fn lemma_demote_preserves(pre: Contexts, post: Contexts, block: usize)
    requires
        pre.state_wf(),
        tier_wf(post.tier),
        spec_demote(pre, post, block),
    ensures
        post.state_wf(),
        spec_recorded(pre, post),
        spec_handoff_keeps(pre, post),
{
    reveal(spec_demote);
    let (g, x) = choose|g: int, x: Key| #[trigger] pre.has(g, x) && pre.entry(g, x).id == Some(block) && {
        &&& forall|rr: int| 0 <= rr < pre.reqs@.len() && pre.reqs@[rr].group as int == g ==> !#[trigger] pre.holds(rr, x)
        &&& spec_shared_same_except(pre, post, g)
        &&& post.shared@[g].map_view() == pre.shared@[g].map_view().remove(x)
        &&& post.tier.map_view() == if pre.tier.map_view().contains_key(x) {
                pre.tier.map_view()
            } else {
                pre.tier.map_view().insert(x, tier_copy(pre.entry(g, x)))
            }
    };

    // The state with the block reclaimed and the tier as it was.
    let mid = Contexts { tier: pre.tier, ..post };
    assert(spec_reclaim(pre, mid, block)) by {
        reveal(spec_reclaim);
        assert(mid.shared@ == post.shared@);
        assert forall|gg: int| 0 <= gg < pre.shared@.len() && gg != g implies
            #[trigger] spec_group_same(pre, mid, gg)
        by {
            assert(spec_group_same(pre, post, gg));
        };
        assert(spec_same_config(pre, mid));
        assert(pre.has(g, x) && pre.entry(g, x).id == Some(block));
    };
    lemma_reclaim_preserves(pre, mid, block);

    if !pre.tier.map_view().contains_key(x) {
        lemma_tier_insert(pre, g, x);
    }
    assert(tier_inv(post.tier.map_view(), post.ever@, post.block_size as nat));
    lemma_tier_frame(mid, post);
    assert(spec_recorded(pre, post)) by {
        assert forall|rr: int| 0 <= rr < pre.reqs@.len() && rr < post.reqs@.len()
            && (#[trigger] pre.reqs@[rr]).state != RequestState::Free
            && post.reqs@[rr].state != RequestState::Free implies {
            &&& post.reqs@[rr].rec@.len() >= pre.reqs@[rr].rec@.len()
            &&& post.reqs@[rr].rec@.subrange(0, pre.reqs@[rr].rec@.len() as int) =~= pre.reqs@[rr].rec@
        } by {};
    };
}

/// `TierLearned` preserves the invariant, C7 and C11: the tier gains a block that holds the
/// content its key names, the key's prefix taken as committed by its publisher (as `Learned`
/// takes it), and nothing else changes but the committed prefixes, which only grow.
proof fn lemma_tier_learned_preserves(pre: Contexts, post: Contexts, key: SpecKey, digest: Key)
    requires
        pre.state_wf(),
        tier_wf(post.tier),
        spec_tier_learned(pre, post, key, digest),
    ensures
        post.state_wf(),
        spec_recorded(pre, post),
        spec_handoff_keeps(pre, post),
{
    reveal(spec_tier_learned);
    let b = pre.block_size as nat;

    // The state with the committed prefixes grown and the tier as it was: every block it knows
    // is `pre`'s, so it keeps the invariant.
    let mid = Contexts { ever: post.ever, ..pre };
    assert(pre.ever@.subset_of(mid.ever@));
    assert(mid.shared_inv()) by {
        assert forall|g: int, d: Key| #[trigger] mid.has(g, d) implies {
            let e = mid.entry(g, d);
            &&& e.val@.len() == b as int
            &&& e.val@ =~= key_content(e.spec_key(), b)
            &&& e.form != KeyForm::Content ==> mid.ever@.contains(e.tokens@)
        } by {
            assert(pre.has(g, d));
        };
        assert forall|g1: int, d1: Key, g2: int, d2: Key|
            #[trigger] mid.has(g1, d1) && #[trigger] mid.has(g2, d2)
            && mid.entry(g1, d1).id.is_some()
            && mid.entry(g1, d1).id == mid.entry(g2, d2).id implies g1 == g2 && d1 == d2
        by {
            assert(pre.has(g1, d1) && pre.has(g2, d2));
        };
    };
    lemma_holders_kept(pre, mid);
    lemma_idle_frame(pre, mid);

    // The tier: `pre`'s blocks stay keyed under the grown prefixes, and the new one holds what
    // its key names.
    lemma_tier_ever(pre.tier.map_view(), pre.ever@, post.ever@, b);
    assert(tier_inv(post.tier.map_view(), post.ever@, b)) by {
        reveal(tier_inv);
        assert forall|d: Key| #[trigger] post.tier.map_view().contains_key(d) implies {
            let e = post.tier.map_view()[d];
            &&& e.val@.len() == b as int
            &&& e.val@ =~= key_content(e.spec_key(), b)
            &&& e.form != KeyForm::Content ==> post.ever@.contains(e.tokens@)
        } by {
            if d != digest {
                assert(pre.tier.map_view().contains_key(d));
                assert(post.tier.map_view()[d] == pre.tier.map_view()[d]);
            }
        };
    };

    assert(spec_shared_same(mid, post)) by {
        assert forall|gg: int| 0 <= gg < mid.shared@.len() implies #[trigger] spec_group_same(mid, post, gg) by {
            assert(spec_group_same(pre, post, gg));
        };
    };
    lemma_tier_frame(mid, post);

    assert forall|rr: int| 0 <= rr < pre.reqs@.len() && rr < post.reqs@.len()
        && (#[trigger] pre.reqs@[rr]).state != RequestState::Free
        && post.reqs@[rr].state != RequestState::Free implies {
        &&& post.reqs@[rr].rec@.len() >= pre.reqs@[rr].rec@.len()
        &&& post.reqs@[rr].rec@.subrange(0, pre.reqs@[rr].rec@.len() as int) =~= pre.reqs@[rr].rec@
    } by {};
}

/// `TierEvict` preserves the invariant, C7 and C11: dropping an entry from the host tier keeps
/// every remaining tier entry keyed and leaves all shared groups, requests and prefixes unchanged.
proof fn lemma_tier_evict_preserves(pre: Contexts, post: Contexts, digest: Key)
    requires
        pre.state_wf(),
        tier_wf(post.tier),
        spec_tier_evict(pre, post, digest),
    ensures
        post.state_wf(),
        spec_recorded(pre, post),
        spec_handoff_keeps(pre, post),
{
    reveal(spec_tier_evict);
    assert(tier_inv(post.tier.map_view(), post.ever@, post.block_size as nat)) by {
        reveal(tier_inv);
        assert forall|d: Key| #[trigger] post.tier.map_view().contains_key(d) implies {
            let e = post.tier.map_view()[d];
            &&& e.val@.len() == post.block_size as int
            &&& e.val@ =~= key_content(e.spec_key(), post.block_size as nat)
            &&& e.form != KeyForm::Content ==> post.ever@.contains(e.tokens@)
        } by {
            assert(pre.tier.map_view().contains_key(d));
            assert(post.tier.map_view()[d] == pre.tier.map_view()[d]);
        };
    };
    lemma_tier_frame(pre, post);
}

/// `Reclaim` preserves the invariant, C7 and C11: the dropped block is one no request of its
/// group holds.
pub(crate) proof fn lemma_reclaim_preserves(pre: Contexts, post: Contexts, block: usize)
    requires
        pre.state_wf(),
        spec_reclaim(pre, post, block),
    ensures
        post.state_wf(),
        spec_recorded(pre, post),
        spec_handoff_keeps(pre, post),
{
    reveal(spec_reclaim);
    let (g, x) = choose|g: int, x: Key| #[trigger] pre.has(g, x) && pre.entry(g, x).id == Some(block) && {
        &&& forall|rr: int| 0 <= rr < pre.reqs@.len() && pre.reqs@[rr].group as int == g ==> !#[trigger] pre.holds(rr, x)
        &&& spec_shared_same_except(pre, post, g)
        &&& post.shared@[g].map_view() == pre.shared@[g].map_view().remove(x)
    };

    // `post` knows every block `pre` knows but the reclaimed one, unchanged.
    assert forall|gg: int, d: Key| #[trigger] post.has(gg, d) implies
        pre.has(gg, d) && post.entry(gg, d) == pre.entry(gg, d)
    by {
        if gg != g {
            assert(spec_group_same(pre, post, gg));
        }
    };
    assert forall|gg: int, d: Key| #[trigger] pre.has(gg, d) && (gg != g || d != x) implies post.has(gg, d) by {
        if gg != g {
            assert(spec_group_same(pre, post, gg));
        }
    };

    assert forall|gg: int, d: Key| #[trigger] post.has(gg, d) implies {
        let e = post.entry(gg, d);
        &&& e.val@.len() == post.block_size as int
        &&& e.val@ =~= key_content(e.spec_key(), post.block_size as nat)
        &&& e.form != KeyForm::Content ==> post.ever@.contains(e.tokens@)
    } by {
        assert(pre.has(gg, d));
    };
    assert forall|g1: int, d1: Key, g2: int, d2: Key|
        #[trigger] post.has(g1, d1) && #[trigger] post.has(g2, d2)
        && post.entry(g1, d1).id.is_some()
        && post.entry(g1, d1).id == post.entry(g2, d2).id implies g1 == g2 && d1 == d2
    by {
        assert(pre.has(g1, d1) && pre.has(g2, d2));
    };
    assert(post.shared_inv());

    // No request of the group holds the reclaimed block, so every block a running request
    // holds is still known.
    assert forall|r: int, c: int, k: int|
        0 <= r < pre.reqs@.len() && pre.reqs@[r].state == RequestState::Running
        && 0 <= c < pre.decls@.len() && 0 <= k < pre.num_indices as int implies
        match #[trigger] pre.reqs@[r].tab@[c]@[k] {
            Cell::Shared(d) => post.has(pre.reqs@[r].group as int, d),
            _ => true,
        }
    by {
        assert(pre.reqs@[r] == pre.reqs@[r]);
        match pre.reqs@[r].tab@[c]@[k] {
            Cell::Shared(d) => {
                assert(pre.has(pre.reqs@[r].group as int, d));
                if pre.reqs@[r].group as int == g && d == x {
                    assert(pre.holds(r, x));
                }
            },
            _ => {},
        }
    };
    assert(spec_holders_kept(pre, post));
    lemma_idle_frame(pre, post);

    assert forall|rr: int| 0 <= rr < pre.reqs@.len() && rr < post.reqs@.len()
        && (#[trigger] pre.reqs@[rr]).state != RequestState::Free
        && post.reqs@[rr].state != RequestState::Free implies {
        &&& post.reqs@[rr].rec@.len() >= pre.reqs@[rr].rec@.len()
        &&& post.reqs@[rr].rec@.subrange(0, pre.reqs@[rr].rec@.len() as int) =~= pre.reqs@[rr].rec@
    } by {};
}


impl Contexts {
    /// Whether some running request of group `g` holds the shared block under `digest` (O(1) via
    /// the verified exact holder index).
    pub(crate) fn group_holds(&self, g: usize, digest: &Key) -> (res: bool)
        requires
            self.state_wf(),
            self.held_inv(),
            (g as int) < self.shared@.len(),
        ensures
            res <==> self.held@[g as int].dom_spec().contains(*digest),
            !res ==> forall|rr: int| 0 <= rr < self.reqs@.len() && self.reqs@[rr].group as int == g as int
                ==> !#[trigger] self.holds(rr, *digest),
    {
        proof {
            reveal(Contexts::held_inv);
            reveal(Contexts::group_held_ok);
            assert(Contexts::group_held_ok(
                self.held@[g as int],
                self.holders@[g as int],
                self.reqs@.len() as int,
                self.decls@.len() as int,
                self.num_indices as int,
            ));
            assert(self.group_holders_match(g as int, self.holders@[g as int]));
        }
        if self.held[g].contains_key(digest) {
            true
        } else {
            proof {
                assert(!self.holders@[g as int].dom().contains(*digest));
                assert forall|rr: int| 0 <= rr < self.reqs@.len() && self.reqs@[rr].group as int == g as int
                    implies !#[trigger] self.holds(rr, *digest)
                by {
                    let req = self.reqs@[rr];
                    assert(self.reqs@[rr] == req);
                    if self.holds(rr, *digest) {
                        let (c, k) = choose|c: int, k: int|
                            0 <= c < self.decls@.len()
                            && 0 <= k < self.num_indices as int
                            && #[trigger] self.reqs@[rr].tab@[c]@[k] == Cell::Shared(*digest);
                        if req.state == RequestState::Running {
                            assert(self.reqs@[rr].tab@[c]@[k] == Cell::Shared(*digest));
                            assert(self.holders@[g as int].dom().contains(*digest));
                        } else {
                            assert(req.tab@[c]@[k] == Cell::Empty);
                        }
                    }
                };
            }
            false
        }
    }

    /// `Input::Reclaim`.
    pub(crate) fn reclaim(&mut self, block: usize)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            spec_reclaim(*old(self), *final(self), block) || spec_stutter(*old(self), *final(self)),
    {
        let (g, digest) = match self.find_block(block) {
            Some(found) => found,
            None => {
                self.emit(Output::Rejected { reason: "reclaim: unknown block" });
                return;
            },
        };
        if self.group_holds(g, &digest) {
            self.emit(Output::Rejected { reason: "reclaim: block held" });
            return;
        }

        let mut map = DenseMap::new();
        self.shared.set_and_swap(g, &mut map);
        let removed = map.remove(&digest);
        self.shared.set_and_swap(g, &mut map);

        proof {
            reveal(Contexts::id_index_inv);
            reveal(Contexts::held_inv);
        }
        let _ = self.by_id.remove(&block);
        if let Some(entry) = removed {
            let at = (entry.computation, entry.ctx);
            proof {
                let gi = g as int;
                assert(old(self).has(gi, digest) && old(self).entry(gi, digest) == entry);
                assert(entry.id == Some(block));
                assert(Contexts::group_unheld_ok(
                    old(self).unheld_named@[gi],
                    old(self).shared@[gi].map_view(),
                    old(self).held@[gi].map_view(),
                ));
                assert(Contexts::unheld_of(old(self).shared@[gi].map_view(), old(self).held@[gi].map_view(), at).contains(digest));
                lemma_group_unheld_can_dec(
                    old(self).unheld_named@[gi],
                    old(self).shared@[gi].map_view(),
                    old(self).held@[gi].map_view(),
                    digest,
                    at,
                );
            }
            let mut unheld_map = DenseMap::new();
            self.unheld_named.set_and_swap(g, &mut unheld_map);
            dec_unheld_named(&mut unheld_map, at);
            self.unheld_named.set_and_swap(g, &mut unheld_map);
            if matches!(entry.form, KeyForm::Tail) {
                proof {
                    reveal(Contexts::tail_count_inv);
                    lemma_group_tails_remove(
                        old(self).shared@[g as int].map_view(),
                        self.shared@[g as int].map_view(),
                        digest,
                    );
                }
                let cur = self.tail_count[g];
                self.tail_count.set(g, cur - 1);
            }
            proof {
                let gi = g as int;
                assert forall|k: (Key, usize)| k != at implies
                    #[trigger] Contexts::unheld_of(self.shared@[gi].map_view(), self.held@[gi].map_view(), k)
                        =~= Contexts::unheld_of(old(self).shared@[gi].map_view(), old(self).held@[gi].map_view(), k)
                by {};
                assert(Contexts::unheld_of(self.shared@[gi].map_view(), self.held@[gi].map_view(), at)
                    =~= Contexts::unheld_of(old(self).shared@[gi].map_view(), old(self).held@[gi].map_view(), at).remove(digest));
                lemma_group_unheld_remove_key(
                    old(self).unheld_named@[gi],
                    self.unheld_named@[gi],
                    old(self).shared@[gi].map_view(),
                    self.shared@[gi].map_view(),
                    old(self).held@[gi].map_view(),
                    self.held@[gi].map_view(),
                    digest,
                    at,
                );
                assert(self.tail_count_inv()) by {
                    reveal(Contexts::tail_count_inv);
                    lemma_group_tails_remove(
                        old(self).shared@[gi].map_view(),
                        self.shared@[gi].map_view(),
                        digest,
                    );
                    assert forall|gg: int| 0 <= gg < self.shared@.len() implies
                        #[trigger] self.tail_count@[gg] as nat == Contexts::group_tails_of(self.shared@[gg].map_view()).len()
                    by {
                        if gg != gi {
                            assert(self.shared@[gg] == old(self).shared@[gg]);
                            assert(self.tail_count@[gg] == old(self).tail_count@[gg]);
                        }
                    };
                };
            }
        } else {
            proof {
                assert(false);
            }
        }

        proof {
            reveal(spec_reclaim);
            reveal(Contexts::id_index_inv);
            let gi = g as int;
            assert forall|gg: int| 0 <= gg < self.shared@.len() implies (#[trigger] self.shared@[gg]).wf() by {
                if gg != gi {
                    assert(self.shared@[gg] == old(self).shared@[gg]);
                }
            };
            assert forall|gg: int| 0 <= gg < old(self).shared@.len() && gg != gi implies
                #[trigger] spec_group_same(*old(self), *self, gg)
            by {
                assert(self.shared@[gg] == old(self).shared@[gg]);
            };
            assert(old(self).has(gi, digest));
            assert(spec_reclaim(*old(self), *self, block));
            lemma_reclaim_preserves(*old(self), *self, block);

            assert forall|id: usize| #[trigger] self.by_id.map_view().contains_key(id) implies {
                let pair = self.by_id.map_view()[id];
                let gg = pair.0 as int;
                let d = pair.1;
                &&& 0 <= gg < self.shared@.len()
                &&& self.has(gg, d)
                &&& self.entry(gg, d).id == Some(id)
            } by {
                assert(id != block);
                assert(old(self).by_id.map_view().contains_key(id));
                let pair = old(self).by_id.map_view()[id];
                let gg = pair.0 as int;
                let d = pair.1;
                assert(old(self).has(gg, d) && old(self).entry(gg, d).id == Some(id));
                assert(!(gg == gi && d == digest)) by {
                    if gg == gi && d == digest {
                        assert(old(self).entry(gi, digest).id == Some(block));
                    }
                };
                assert(self.has(gg, d) && self.entry(gg, d).id == Some(id));
            };
            assert forall|gg: int, d: Key| #[trigger] self.has(gg, d) && self.entry(gg, d).id.is_some() implies {
                let id = self.entry(gg, d).id.unwrap();
                &&& self.by_id.map_view().contains_key(id)
                &&& self.by_id.map_view()[id] == (gg as usize, d)
            } by {
                assert(old(self).has(gg, d) && old(self).entry(gg, d) == self.entry(gg, d));
                assert(!(gg == gi && d == digest));
                let id = old(self).entry(gg, d).id.unwrap();
                assert(id != block) by {
                    if id == block {
                        assert(old(self).shared_inv());
                    }
                };
            };
            assert(self.id_index_inv());
            assert forall|gg: int| 0 <= gg < self.shared@.len() implies Contexts::group_unheld_ok(
                #[trigger] self.unheld_named@[gg],
                self.shared@[gg].map_view(),
                self.held@[gg].map_view(),
            ) by {
                if gg != gi {
                    assert(self.unheld_named@[gg] == old(self).unheld_named@[gg]);
                    assert(self.shared@[gg] == old(self).shared@[gg]);
                    assert(self.held@[gg] == old(self).held@[gg]);
                    assert(Contexts::group_unheld_ok(
                        old(self).unheld_named@[gg],
                        old(self).shared@[gg].map_view(),
                        old(self).held@[gg].map_view(),
                    ));
                }
            };
            lemma_held_inv_same_reqs(*old(self), *self);
            lemma_snap_slot_same_reqs(*old(self), *self);
            lemma_digests_same_reqs(*old(self), *self);
            lemma_free_hint_same_reqs(*old(self), *self);
        }
        let ghost mid = *self;
        self.emit(Output::Reclaimed { group: g, block, digest });
        proof {
            lemma_stutter_keeps(*old(self), mid, *self);
            reveal(spec_reclaim);
        }
    }


    /// `Input::Store`.
    pub(crate) fn store(&mut self, group: usize, block: usize)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            spec_store(*old(self), *final(self), group, block) || spec_stutter(*old(self), *final(self)),
    {
        proof {
            reveal(tier_wf);
        }
        let (g, digest) = match self.find_block(block) {
            Some(found) => found,
            None => {
                self.emit(Output::Rejected { reason: "store: unknown block" });
                return;
            },
        };
        if g != group {
            self.emit(Output::Rejected { reason: "store: block of another group" });
            return;
        }
        if self.tier.contains_key(&digest) {
            self.emit(Output::Rejected { reason: "store: tier holds the digest" });
            return;
        }

        // The tier's copy carries the block's key and content; it names no pool identity.
        let copy = match self.shared[g].get(&digest) {
            Some(e) => Shared { computation: e.computation, ctx: e.ctx, form: e.form, id: None, fenced: false, tokens: e.tokens, val: e.val },
            None => {
                proof {
                    assert(false);
                }
                return;
            },
        };
        proof {
            assert(copy == tier_copy(old(self).entry(g as int, digest)));
        }
        let _ = self.tier.insert(digest, copy);

        proof {
            reveal(spec_store);
            assert(spec_store(*old(self), *self, group, block));
            lemma_store_preserves(*old(self), *self, group, block);
            lemma_id_index_frame(*old(self), *self);
            lemma_held_inv_same_reqs(*old(self), *self);
            lemma_snap_slot_same_reqs(*old(self), *self);
            lemma_digests_same_reqs(*old(self), *self);
            lemma_tail_count_same_shared(*old(self), *self);
            lemma_free_hint_same_reqs(*old(self), *self);
        }
        let ghost mid = *self;
        self.emit(Output::Stored { group, block, digest });
        proof {
            lemma_stutter_keeps(*old(self), mid, *self);
            reveal(spec_store);
        }
    }

    /// `Input::Load`.
    pub(crate) fn load(&mut self, group: usize, block: usize, digest: Key)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            spec_load(*old(self), *final(self), group, block, digest) || spec_stutter(*old(self), *final(self)),
    {
        proof {
            reveal(tier_wf);
        }
        if group >= self.shared.len() {
            self.emit(Output::Rejected { reason: "load: unknown group" });
            return;
        }
        // The buffer pool's identities name one block each.
        if self.find_block(block).is_some() {
            self.emit(Output::Rejected { reason: "load: block already known" });
            return;
        }
        if self.shared[group].contains_key(&digest) {
            self.emit(Output::Rejected { reason: "load: group knows the digest" });
            return;
        }
        let entry = match self.tier.get(&digest) {
            Some(e) => {
                // Context index must be valid for the current declarations.
                if e.ctx >= self.decls.len() {
                    self.emit(Output::Rejected { reason: "load: block of another declaration" });
                    return;
                }
                Shared { computation: e.computation, ctx: e.ctx, form: e.form, id: Some(block), fenced: false, tokens: e.tokens, val: e.val }
            },
            None => {
                self.emit(Output::Rejected { reason: "load: tier lacks the digest" });
                return;
            },
        };
        proof {
            assert(entry == loaded_copy(old(self).tier.map_view()[digest], block));
        }

        let entry_at = (entry.computation, entry.ctx);
        let entry_is_tail = matches!(entry.form, KeyForm::Tail);
        let mut map = DenseMap::new();
        self.shared.set_and_swap(group, &mut map);
        let _ = map.insert(digest, entry);
        self.shared.set_and_swap(group, &mut map);
        if entry_is_tail {
            let _shared_len = self.shared[group].len();
            proof {
                reveal(Contexts::tail_count_inv);
                lemma_tail_count_can_inc(
                    old(self).shared@[group as int].map_view(),
                    self.shared@[group as int],
                    digest,
                    entry,
                    self.tail_count@[group as int],
                );
            }
            let cur = self.tail_count[group];
            self.tail_count.set(group, cur + 1);
        }

        proof {
            reveal(Contexts::id_index_inv);
            reveal(Contexts::held_inv);
            assert(self.held@[group as int].wf()) by {
                reveal(Contexts::group_held_ok);
                assert(Contexts::group_held_ok(
                    old(self).held@[group as int],
                    old(self).holders@[group as int],
                    old(self).reqs@.len() as int,
                    old(self).decls@.len() as int,
                    old(self).num_indices as int,
                ));
            };
        }
        let _ = self.by_id.insert(block, (group, digest));
        if !self.held[group].contains_key(&digest) {
            let _shared_len = self.shared[group].len();
            proof {
                let g = group as int;
                assert(Contexts::group_unheld_ok(
                    old(self).unheld_named@[g],
                    old(self).shared@[g].map_view(),
                    old(self).held@[g].map_view(),
                ));
                assert(!Contexts::unheld_of(old(self).shared@[g].map_view(), old(self).held@[g].map_view(), entry_at).contains(digest));
                assert(Contexts::unheld_of(self.shared@[g].map_view(), self.held@[g].map_view(), entry_at)
                    =~= Contexts::unheld_of(old(self).shared@[g].map_view(), old(self).held@[g].map_view(), entry_at).insert(digest));
                lemma_group_unheld_can_inc(
                    old(self).unheld_named@[g],
                    old(self).shared@[g].map_view(),
                    self.shared@[g],
                    old(self).held@[g].map_view(),
                    self.held@[g].map_view(),
                    digest,
                    entry_at,
                );
            }
            let mut unheld_map = DenseMap::new();
            self.unheld_named.set_and_swap(group, &mut unheld_map);
            inc_unheld_named(&mut unheld_map, entry_at);
            self.unheld_named.set_and_swap(group, &mut unheld_map);
            proof {
                let g = group as int;
                assert forall|k: (Key, usize)| k != entry_at implies
                    #[trigger] Contexts::unheld_of(self.shared@[g].map_view(), self.held@[g].map_view(), k)
                        =~= Contexts::unheld_of(old(self).shared@[g].map_view(), old(self).held@[g].map_view(), k)
                by {};
                lemma_group_unheld_add_key(
                    old(self).unheld_named@[g],
                    self.unheld_named@[g],
                    old(self).shared@[g].map_view(),
                    self.shared@[g].map_view(),
                    old(self).held@[g].map_view(),
                    self.held@[g].map_view(),
                    digest,
                    entry_at,
                );
            }
        } else {
            proof {
                let g = group as int;
                assert(Contexts::group_unheld_ok(
                    old(self).unheld_named@[g],
                    old(self).shared@[g].map_view(),
                    old(self).held@[g].map_view(),
                ));
                assert forall|k: (Key, usize)|
                    #[trigger] Contexts::unheld_of(self.shared@[g].map_view(), self.held@[g].map_view(), k)
                        =~= Contexts::unheld_of(old(self).shared@[g].map_view(), old(self).held@[g].map_view(), k)
                by {};
                lemma_group_unheld_unchanged(
                    self.unheld_named@[g],
                    old(self).shared@[g].map_view(),
                    self.shared@[g].map_view(),
                    old(self).held@[g].map_view(),
                    self.held@[g].map_view(),
                );
            }
        }

        proof {
            reveal(spec_load);
            reveal(Contexts::id_index_inv);
            let g = group as int;
            assert forall|gg: int| 0 <= gg < self.shared@.len() implies (#[trigger] self.shared@[gg]).wf() by {
                if gg != g {
                    assert(self.shared@[gg] == old(self).shared@[gg]);
                }
            };
            assert forall|gg: int| 0 <= gg < old(self).shared@.len() && gg != g implies
                #[trigger] spec_group_same(*old(self), *self, gg)
            by {
                assert(self.shared@[gg] == old(self).shared@[gg]);
            };
            assert(spec_load(*old(self), *self, group, block, digest));
            lemma_load_preserves(*old(self), *self, group, block, digest);

            assert forall|id: usize| #[trigger] self.by_id.map_view().contains_key(id) implies {
                let pair = self.by_id.map_view()[id];
                let gg = pair.0 as int;
                let d = pair.1;
                &&& 0 <= gg < self.shared@.len()
                &&& self.has(gg, d)
                &&& self.entry(gg, d).id == Some(id)
            } by {
                if id == block {
                    assert(self.by_id.map_view()[id] == (group, digest));
                    assert(self.has(g, digest) && self.entry(g, digest).id == Some(block));
                } else {
                    assert(old(self).by_id.map_view().contains_key(id));
                    let pair = old(self).by_id.map_view()[id];
                    let gg = pair.0 as int;
                    let d = pair.1;
                    assert(old(self).has(gg, d) && old(self).entry(gg, d).id == Some(id));
                    assert(!(gg == g && d == digest));
                    assert(self.has(gg, d) && self.entry(gg, d).id == Some(id));
                }
            };
            assert forall|gg: int, d: Key| #[trigger] self.has(gg, d) && self.entry(gg, d).id.is_some() implies {
                let id = self.entry(gg, d).id.unwrap();
                &&& self.by_id.map_view().contains_key(id)
                &&& self.by_id.map_view()[id] == (gg as usize, d)
            } by {
                if gg == g && d == digest {
                    assert(self.entry(gg, d).id == Some(block));
                    assert(self.by_id.map_view()[block] == (group, digest));
                } else {
                    assert(old(self).has(gg, d) && old(self).entry(gg, d) == self.entry(gg, d));
                    let id = old(self).entry(gg, d).id.unwrap();
                    assert(old(self).by_id.map_view().contains_key(id));
                    assert(old(self).by_id.map_view()[id] == (gg as usize, d));
                    assert(id != block) by {
                        if id == block {
                            assert(old(self).entry(gg, d).id == Some(block));
                        }
                    };
                }
            };
            assert(self.id_index_inv());
            assert forall|gg: int| 0 <= gg < self.shared@.len() implies Contexts::group_unheld_ok(
                #[trigger] self.unheld_named@[gg],
                self.shared@[gg].map_view(),
                self.held@[gg].map_view(),
            ) by {
                if gg != g {
                    assert(self.unheld_named@[gg] == old(self).unheld_named@[gg]);
                    assert(self.shared@[gg] == old(self).shared@[gg]);
                    assert(self.held@[gg] == old(self).held@[gg]);
                    assert(Contexts::group_unheld_ok(
                        old(self).unheld_named@[gg],
                        old(self).shared@[gg].map_view(),
                        old(self).held@[gg].map_view(),
                    ));
                }
            };
            lemma_held_inv_same_reqs(*old(self), *self);
            lemma_snap_slot_same_reqs(*old(self), *self);
            lemma_digests_same_reqs(*old(self), *self);
            assert(self.tail_count_inv()) by {
                reveal(Contexts::tail_count_inv);
                lemma_group_tails_insert(
                    old(self).shared@[g].map_view(),
                    self.shared@[g].map_view(),
                    digest,
                    entry,
                );
                assert forall|gg: int| 0 <= gg < self.shared@.len() implies
                    #[trigger] self.tail_count@[gg] as nat == Contexts::group_tails_of(self.shared@[gg].map_view()).len()
                by {
                    if gg != g {
                        assert(self.shared@[gg] == old(self).shared@[gg]);
                        assert(self.tail_count@[gg] == old(self).tail_count@[gg]);
                    }
                };
            };
            lemma_free_hint_same_reqs(*old(self), *self);
        }
        let ghost mid = *self;
        self.emit(Output::Loaded { group, block, digest });
        proof {
            lemma_stutter_keeps(*old(self), mid, *self);
            reveal(spec_load);
        }
    }

    /// `Input::TierLearned`.
    pub(crate) fn tier_learned(&mut self, key: BlockKey)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            spec_tier_learned(*old(self), *final(self), key.spec_view(), key.spec_digest())
                || spec_stutter(*old(self), *final(self)),
    {
        proof {
            reveal(tier_wf);
        }
        // Context index must be valid for the current declarations.
        if key.ctx >= self.decls.len() {
            self.emit(Output::Rejected { reason: "tier learned: key out of range" });
            return;
        }
        // A tail is cloned only from the group that kept it; the tier holds none it did not store.
        if matches!(key.form, KeyForm::Tail) {
            self.emit(Output::Rejected { reason: "tier learned: a tail" });
            return;
        }
        let digest = key.digest;
        if self.tier.contains_key(&digest) {
            self.emit(Output::Rejected { reason: "tier learned: tier holds the digest" });
            return;
        }

        // The block holds the content its key names; a prefix or a snapshot is of a prefix its
        // publisher committed (as `Learned` takes a block the pool states).
        if !matches!(key.form, KeyForm::Content) {
            self.ever = Ghost(self.ever@.insert(key.tokens@));
        }
        let copy = Shared {
            computation: key.computation,
            ctx: key.ctx,
            form: key.form,
            id: None,
            fenced: false,
            tokens: key.tokens,
            val: Ghost(key_content(key.spec_view(), self.block_size as nat)),
        };
        let _ = self.tier.insert(digest, copy);

        proof {
            reveal(spec_tier_learned);
            assert(spec_tier_learned(*old(self), *self, key.spec_view(), key.spec_digest()));
            lemma_tier_learned_preserves(*old(self), *self, key.spec_view(), key.spec_digest());
            lemma_id_index_frame(*old(self), *self);
            lemma_held_inv_same_reqs(*old(self), *self);
            lemma_snap_slot_same_reqs(*old(self), *self);
            lemma_digests_same_reqs(*old(self), *self);
            lemma_tail_count_same_shared(*old(self), *self);
            lemma_free_hint_same_reqs(*old(self), *self);
        }
        let ghost mid = *self;
        self.emit(Output::TierLearned { digest });
        proof {
            lemma_stutter_keeps(*old(self), mid, *self);
            reveal(spec_tier_learned);
        }
    }

    /// `Input::TierEvict`.
    pub(crate) fn tier_evict(&mut self, digest: Key)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            spec_tier_evict(*old(self), *final(self), digest)
                || spec_stutter(*old(self), *final(self)),
    {
        proof {
            reveal(tier_wf);
        }
        if !self.tier.contains_key(&digest) {
            self.emit(Output::Rejected { reason: "tier evict: tier does not hold the digest" });
            return;
        }
        let _ = self.tier.remove(&digest);

        proof {
            reveal(spec_tier_evict);
            assert(spec_tier_evict(*old(self), *self, digest));
            lemma_tier_evict_preserves(*old(self), *self, digest);
            lemma_id_index_frame(*old(self), *self);
            lemma_held_inv_same_reqs(*old(self), *self);
            lemma_snap_slot_same_reqs(*old(self), *self);
            lemma_digests_same_reqs(*old(self), *self);
            lemma_tail_count_same_shared(*old(self), *self);
            lemma_free_hint_same_reqs(*old(self), *self);
        }
        let ghost mid = *self;
        self.emit(Output::TierEvicted { digest });
        proof {
            lemma_stutter_keeps(*old(self), mid, *self);
            reveal(spec_tier_evict);
        }
    }

    /// `Input::Demote`.
    pub(crate) fn demote(&mut self, block: usize)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            spec_demote(*old(self), *final(self), block) || spec_stutter(*old(self), *final(self)),
    {
        proof {
            reveal(tier_wf);
        }
        let (g, digest) = match self.find_block(block) {
            Some(found) => found,
            None => {
                self.emit(Output::Rejected { reason: "demote: unknown block" });
                return;
            },
        };
        if self.group_holds(g, &digest) {
            self.emit(Output::Rejected { reason: "demote: block held" });
            return;
        }

        // The tier keeps the block's copy, unless it holds the digest already.
        if !self.tier.contains_key(&digest) {
            let copy = match self.shared[g].get(&digest) {
                Some(e) => Shared { computation: e.computation, ctx: e.ctx, form: e.form, id: None, fenced: false, tokens: e.tokens, val: e.val },
                None => {
                    proof {
                        assert(false);
                    }
                    return;
                },
            };
            proof {
                assert(copy == tier_copy(old(self).entry(g as int, digest)));
            }
            let _ = self.tier.insert(digest, copy);
        }

        let mut map = DenseMap::new();
        self.shared.set_and_swap(g, &mut map);
        let removed = map.remove(&digest);
        self.shared.set_and_swap(g, &mut map);

        proof {
            reveal(Contexts::id_index_inv);
            reveal(Contexts::held_inv);
        }
        let _ = self.by_id.remove(&block);
        if let Some(entry) = removed {
            let at = (entry.computation, entry.ctx);
            proof {
                let gi = g as int;
                assert(old(self).has(gi, digest) && old(self).entry(gi, digest) == entry);
                assert(entry.id == Some(block));
                assert(Contexts::group_unheld_ok(
                    old(self).unheld_named@[gi],
                    old(self).shared@[gi].map_view(),
                    old(self).held@[gi].map_view(),
                ));
                assert(Contexts::unheld_of(old(self).shared@[gi].map_view(), old(self).held@[gi].map_view(), at).contains(digest));
                lemma_group_unheld_can_dec(
                    old(self).unheld_named@[gi],
                    old(self).shared@[gi].map_view(),
                    old(self).held@[gi].map_view(),
                    digest,
                    at,
                );
            }
            let mut unheld_map = DenseMap::new();
            self.unheld_named.set_and_swap(g, &mut unheld_map);
            dec_unheld_named(&mut unheld_map, at);
            self.unheld_named.set_and_swap(g, &mut unheld_map);
            if matches!(entry.form, KeyForm::Tail) {
                proof {
                    reveal(Contexts::tail_count_inv);
                    lemma_group_tails_remove(
                        old(self).shared@[g as int].map_view(),
                        self.shared@[g as int].map_view(),
                        digest,
                    );
                }
                let cur = self.tail_count[g];
                self.tail_count.set(g, cur - 1);
            }
            proof {
                let gi = g as int;
                assert forall|k: (Key, usize)| k != at implies
                    #[trigger] Contexts::unheld_of(self.shared@[gi].map_view(), self.held@[gi].map_view(), k)
                        =~= Contexts::unheld_of(old(self).shared@[gi].map_view(), old(self).held@[gi].map_view(), k)
                by {};
                assert(Contexts::unheld_of(self.shared@[gi].map_view(), self.held@[gi].map_view(), at)
                    =~= Contexts::unheld_of(old(self).shared@[gi].map_view(), old(self).held@[gi].map_view(), at).remove(digest));
                lemma_group_unheld_remove_key(
                    old(self).unheld_named@[gi],
                    self.unheld_named@[gi],
                    old(self).shared@[gi].map_view(),
                    self.shared@[gi].map_view(),
                    old(self).held@[gi].map_view(),
                    self.held@[gi].map_view(),
                    digest,
                    at,
                );
                assert(self.tail_count_inv()) by {
                    reveal(Contexts::tail_count_inv);
                    lemma_group_tails_remove(
                        old(self).shared@[gi].map_view(),
                        self.shared@[gi].map_view(),
                        digest,
                    );
                    assert forall|gg: int| 0 <= gg < self.shared@.len() implies
                        #[trigger] self.tail_count@[gg] as nat == Contexts::group_tails_of(self.shared@[gg].map_view()).len()
                    by {
                        if gg != gi {
                            assert(self.shared@[gg] == old(self).shared@[gg]);
                            assert(self.tail_count@[gg] == old(self).tail_count@[gg]);
                        }
                    };
                };
            }
        } else {
            proof {
                assert(false);
            }
        }

        proof {
            reveal(spec_demote);
            reveal(Contexts::id_index_inv);
            let gi = g as int;
            assert forall|gg: int| 0 <= gg < self.shared@.len() implies (#[trigger] self.shared@[gg]).wf() by {
                if gg != gi {
                    assert(self.shared@[gg] == old(self).shared@[gg]);
                }
            };
            assert forall|gg: int| 0 <= gg < old(self).shared@.len() && gg != gi implies
                #[trigger] spec_group_same(*old(self), *self, gg)
            by {
                assert(self.shared@[gg] == old(self).shared@[gg]);
            };
            assert(old(self).has(gi, digest));
            assert(spec_demote(*old(self), *self, block));
            lemma_demote_preserves(*old(self), *self, block);

            assert forall|id: usize| #[trigger] self.by_id.map_view().contains_key(id) implies {
                let pair = self.by_id.map_view()[id];
                let gg = pair.0 as int;
                let d = pair.1;
                &&& 0 <= gg < self.shared@.len()
                &&& self.has(gg, d)
                &&& self.entry(gg, d).id == Some(id)
            } by {
                assert(id != block);
                assert(old(self).by_id.map_view().contains_key(id));
                let pair = old(self).by_id.map_view()[id];
                let gg = pair.0 as int;
                let d = pair.1;
                assert(old(self).has(gg, d) && old(self).entry(gg, d).id == Some(id));
                assert(!(gg == gi && d == digest)) by {
                    if gg == gi && d == digest {
                        assert(old(self).entry(gi, digest).id == Some(block));
                    }
                };
                assert(self.has(gg, d) && self.entry(gg, d).id == Some(id));
            };
            assert forall|gg: int, d: Key| #[trigger] self.has(gg, d) && self.entry(gg, d).id.is_some() implies {
                let id = self.entry(gg, d).id.unwrap();
                &&& self.by_id.map_view().contains_key(id)
                &&& self.by_id.map_view()[id] == (gg as usize, d)
            } by {
                assert(old(self).has(gg, d) && old(self).entry(gg, d) == self.entry(gg, d));
                assert(!(gg == gi && d == digest));
                let id = old(self).entry(gg, d).id.unwrap();
                assert(id != block) by {
                    if id == block {
                        assert(old(self).shared_inv());
                    }
                };
            };
            assert(self.id_index_inv());
            assert forall|gg: int| 0 <= gg < self.shared@.len() implies Contexts::group_unheld_ok(
                #[trigger] self.unheld_named@[gg],
                self.shared@[gg].map_view(),
                self.held@[gg].map_view(),
            ) by {
                if gg != gi {
                    assert(self.unheld_named@[gg] == old(self).unheld_named@[gg]);
                    assert(self.shared@[gg] == old(self).shared@[gg]);
                    assert(self.held@[gg] == old(self).held@[gg]);
                    assert(Contexts::group_unheld_ok(
                        old(self).unheld_named@[gg],
                        old(self).shared@[gg].map_view(),
                        old(self).held@[gg].map_view(),
                    ));
                }
            };
            lemma_held_inv_same_reqs(*old(self), *self);
            lemma_snap_slot_same_reqs(*old(self), *self);
            lemma_digests_same_reqs(*old(self), *self);
            lemma_free_hint_same_reqs(*old(self), *self);
        }
        let ghost mid = *self;
        self.emit(Output::Demoted { group: g, block, digest });
        proof {
            lemma_stutter_keeps(*old(self), mid, *self);
            reveal(spec_demote);
        }
    }
}

impl Contexts {
    /// Whether the host tier holds a block under `digest`.
    pub(crate) fn tier_holds(&self, digest: &Key) -> (res: bool)
        requires
            self.wf(),
        ensures
            res <==> self.tier.dom_spec().contains(*digest),
    {
        proof {
            reveal(tier_wf);
        }
        self.tier.contains_key(digest)
    }

    /// The digest of request `r`'s own key for block `k` of appended context `c`, or for the
    /// snapshot at depth `k * B` of overwritten context `c` (what admission looks up); `None`
    /// for a request not registered or a block past its record.
    pub(crate) fn own_digest(&self, r: usize, c: usize, k: usize) -> (res: Option<Key>)
        requires
            self.wf(),
        ensures
            match res {
                Some(x) => {
                    &&& (r as int) < self.reqs@.len()
                    &&& (c as int) < self.decls@.len()
                    &&& self.reqs@[r as int].state != RequestState::Free
                    &&& (self.decls@[c as int].kind == Kind::Append ==>
                        x.0@ == spec_block_digest(
                            self.computation,
                            c as nat,
                            self.decls@[c as int].by_content,
                            self.decls@[c as int].after as nat,
                            self.reqs@[r as int].salt@,
                            self.reqs@[r as int].rec@,
                            self.reqs@[r as int].inputs@,
                            k as int,
                            self.block_size as nat,
                        ))
                    &&& (self.decls@[c as int].kind == Kind::Overwrite ==>
                        x.0@ == spec_snap_digest(
                            self.computation,
                            c as nat,
                            self.reqs@[r as int].salt@,
                            self.reqs@[r as int].rec@,
                            self.reqs@[r as int].inputs@,
                            (k as int) * (self.block_size as int),
                            self.block_size as nat,
                        ))
                },
                None => true,
            },
    {
        if r >= self.reqs.len() || c >= self.decls.len() {
            return None;
        }
        let req = &self.reqs[r];
        if matches!(req.state, RequestState::Free) {
            return None;
        }
        let b = self.block_size;
        let len = req.rec.len();
        let decl = &self.decls[c];
        proof {
            assert(self.reqs@[r as int] == *req);
            assert(spec_chain_ok(*req, b as nat));
        }
        match decl.kind {
            Kind::Append => {
                let end = match k.checked_add(1) {
                    Some(e) => e,
                    None => return None,
                };
                let end = match end.checked_mul(b) {
                    Some(e) => e,
                    None => return None,
                };
                let end = match end.checked_add(decl.after) {
                    Some(e) => e,
                    None => return None,
                };
                if end > len {
                    return None;
                }
                let rec_chain = RecordChain {
                    tokens: req.rec.as_slice(),
                    inputs: req.inputs.as_slice(),
                    chain: &req.chain,
                    _salt: Ghost(req.salt@),
                };
                Some(block_digest(
                    DigestScope { computation: self.computation, ctx: c, block_size: b },
                    decl.by_content,
                    decl.after,
                    &rec_chain,
                    k,
                ))
            },
            Kind::Overwrite => {
                let d = match k.checked_mul(b) {
                    Some(d) => d,
                    None => return None,
                };
                if d > len {
                    return None;
                }
                Some(snap_digest(
                    DigestScope { computation: self.computation, ctx: c, block_size: b },
                    &req.chain,
                    d,
                    Ghost((req.salt@, req.rec@, req.inputs@)),
                ))
            },
        }
    }
}

/// Whether `x` is the exact digest of cell `j` of context `c` for request `r` (`block_digest`
/// for `Kind::Append`, `snap_digest` at depth `j * B` for `Kind::Overwrite`).
spec fn tier_digest_ok(s: Contexts, r: int, c: int, j: int, x: Key) -> bool {
    &&& (s.decls@[c].kind == Kind::Append ==>
        x.0@ == spec_block_digest(
            s.computation,
            c as nat,
            s.decls@[c].by_content,
            s.decls@[c].after as nat,
            s.reqs@[r].salt@,
            s.reqs@[r].rec@,
            s.reqs@[r].inputs@,
            j,
            s.block_size as nat,
        ))
    &&& (s.decls@[c].kind == Kind::Overwrite ==>
        x.0@ == spec_snap_digest(
            s.computation,
            c as nat,
            s.reqs@[r].salt@,
            s.reqs@[r].rec@,
            s.reqs@[r].inputs@,
            j * (s.block_size as int),
            s.block_size as nat,
        ))
}

/// Every precomputed appended digest in `pre` matches `spec_block_digest` for `(s, r)`.
spec fn tier_pre_ok(s: Contexts, r: int, pre: Option<&Vec<Vec<Key>>>) -> bool {
    match pre {
        Some(p) => {
            &&& p@.len() == s.decls@.len()
            &&& forall|cc: int, kk: int| 0 <= cc < p@.len() && 0 <= kk < p@[cc]@.len()
                ==> (#[trigger] p@[cc]@[kk]).0@ == spec_block_digest(
                    s.computation,
                    cc as nat,
                    s.decls@[cc].by_content,
                    s.decls@[cc].after as nat,
                    s.reqs@[r].salt@,
                    s.reqs@[r].rec@,
                    s.reqs@[r].inputs@,
                    kk,
                    s.block_size as nat,
                )
        },
        None => true,
    }
}

/// Every cached digest in `cached[0..count]` matches `tier_digest_ok` for `(s, r)`.
spec fn tier_cache_ok(s: Contexts, r: int, cached: Seq<Vec<Option<Key>>>, count: int) -> bool {
    &&& cached.len() == count
    &&& forall|cc: int, j: int| 0 <= cc < count && 0 <= j < cached[cc]@.len() ==>
        match #[trigger] cached[cc]@[j] {
            Some(x) => tier_digest_ok(s, r, cc, j, x),
            None => true,
        }
}

/// Every entry pushed to `hits` satisfies the element clause of `spec_tier_hits_ok`.
spec fn tier_hits_elems_ok(s: Contexts, r: int, hits: Seq<(usize, usize, Key)>) -> bool {
    forall|i: int| 0 <= i < hits.len() ==> {
        let (cc, idx, x) = #[trigger] hits[i];
        &&& 0 <= cc < s.decls@.len()
        &&& (idx as int) < s.num_indices as int
        &&& !s.has(s.reqs@[r].group as int, x)
        &&& s.tier.map_view().contains_key(x)
        &&& (s.decls@[cc as int].kind == Kind::Append ==>
            tier_digest_ok(s, r, cc as int, idx as int, x))
        &&& (s.decls@[cc as int].kind == Kind::Overwrite ==>
            tier_digest_ok(s, r, cc as int, idx as int + 1, x))
    }
}

/// Whether depth `depth` reaches past the latest missing block `missing` of an appended
/// context of window `window`, in blocks of `b` positions: the window no longer reads it.
pub fn passes(missing: Option<usize>, depth: usize, window: usize, b: usize) -> bool {
    match missing {
        None => true,
        Some(m) => {
            if window == 0 || m == usize::MAX {
                return false;
            }
            let end = match (m + 1).checked_mul(b) {
                Some(end) => end,
                None => return false,
            };
            end <= depth && window <= depth - end
        },
    }
}

/// Deepest reachable block index `target` in `0 .. cap` where `reachable[target]` holds
/// (`reachable[0]` is always `true`).
pub(super) fn deepest_reachable(reachable: &[bool], cap: usize) -> (target: usize)
    requires
        1 <= cap <= reachable@.len(),
    ensures
        target < cap,
{
    let mut target: usize = cap - 1;
    while target > 0 && !reachable[target]
        invariant
            target < cap,
            cap <= reachable@.len(),
        decreases target,
    {
        target = target - 1;
    }
    target
}

/// Deepest block-aligned prefix hit depth (in tokens) reached by EVERY context in `decls` for a
/// prompt of `len` tokens in blocks of `block_size` positions, given per-context presence flags:
/// - for `Kind::Append`: `present[c][k]` states whether block `k` (`0 <= k < (len - 1) / block_size`)
///   is resident (on device or host tier) or expected; sliding-window contexts (`window > 0`) ignore
///   missing blocks outside the trailing `window` tokens via [`passes`];
/// - for `Kind::Overwrite`: `present[c][j]` states whether the snapshot at depth `j * block_size`
///   (`1 <= j <= (len - 1) / block_size`) is resident or expected.
///
/// Shares the exact reachability rule ([`passes`] + [`deepest_reachable`]) with
/// [`Contexts::tier_hits`], so routing hit depth and admission/tier-load depth never diverge.
pub fn prefix_hit_depth(
    decls: &[ContextDecl],
    block_size: usize,
    len: usize,
    present: &[Vec<bool>],
) -> (depth: usize) {
    if len == 0 || block_size == 0 || decls.len() == 0 || present.len() < decls.len() {
        return 0;
    }
    let depths = (len - 1) / block_size + 1;
    if depths <= 1 {
        return 0;
    }
    let mut reachable: Vec<bool> = Vec::with_capacity(depths);
    while reachable.len() < depths
        invariant
            reachable@.len() <= depths,
        decreases depths - reachable@.len(),
    {
        reachable.push(true);
    }

    let mut cap: usize = depths;
    let mut c: usize = 0;
    while c < decls.len()
        invariant
            1 <= cap <= depths,
            reachable@.len() == depths,
            0 <= c <= decls@.len(),
            present@.len() >= decls@.len(),
        decreases decls@.len() - c,
    {
        let window = decls[c].window;
        if matches!(decls[c].kind, Kind::Append) {
            let mut missing: Option<usize> = None;
            let mut k: usize = 0;
            while k + 1 < cap
                invariant
                    1 <= cap <= depths,
                    k < cap,
                    reachable@.len() == depths,
                    (c as int) < decls@.len(),
                    present@.len() >= decls@.len(),
                decreases cap - k,
            {
                let found = k < present[c].len() && present[c][k];
                if !found {
                    if window == 0 {
                        cap = k + 1;
                        break;
                    }
                    missing = Some(k);
                }
                if let Some(depth) = (k + 1).checked_mul(block_size) {
                    if !passes(missing, depth, window, block_size) {
                        reachable.set(k + 1, false);
                    }
                } else {
                    reachable.set(k + 1, false);
                }
                k = k + 1;
            }
        } else {
            let mut j: usize = 1;
            while j < cap
                invariant
                    1 <= cap <= depths,
                    1 <= j <= cap,
                    reachable@.len() == depths,
                    (c as int) < decls@.len(),
                    present@.len() >= decls@.len(),
                decreases cap - j,
            {
                let found = j < present[c].len() && present[c][j];
                if !found {
                    reachable.set(j, false);
                }
                j = j + 1;
            }
        }
        if cap <= 1 {
            return 0;
        }
        c = c + 1;
    }

    let target = deepest_reachable(reachable.as_slice(), cap);
    match target.checked_mul(block_size) {
        Some(depth) => depth,
        None => 0,
    }
}

impl Contexts {
    /// The blocks and snapshots of waiting request `request`'s own keys that its group lacks and
    /// the host tier holds, through the deepest block-aligned depth every context reaches in the
    /// group's shared blocks and the tier together, as `(context, index, digest)`: the cell of
    /// the request's table admission maps each to (block `index` of an appended context, the
    /// snapshot at depth `(index + 1) * B` of an overwritten one, as [`Output::Admitted`] names
    /// them). Empty when that depth is no deeper than the one the group alone gives (`Start`),
    /// the request does not wait, or it skips reading the prefix cache.
    /// Once the pool loaded them all (`Input::Load`), admission starts at that depth; loads of
    /// only some of them count nothing deeper than every context reaches.
    pub fn tier_hits(&self, request: usize) -> (hits: Vec<(usize, usize, Key)>)
        requires
            self.wf(),
        ensures
            self.spec_tier_hits_ok(request, hits@),
    {
        hide(spec_block_digest);
        hide(spec_snap_digest);
        hide(crate::collections::seqs_to_map);
        proof {
            reveal(tier_wf);
            assert(self.tier.wf());
        }
        if request >= self.reqs.len() || self.tier.len() == 0 {
            return Vec::new();
        }
        // A request that skips reading the prefix cache reads none of the tier either.
        if !matches!(self.reqs[request].state, RequestState::Waiting)
            || self.reqs[request].skip_reading_prefix_cache
        {
            return Vec::new();
        }
        let b = self.block_size;
        let len = self.reqs[request].rec.len();
        let group = self.reqs[request].group;
        if len == 0 || b == 0 || group >= self.shared.len() {
            return Vec::new();
        }
        let depths = (len - 1) / b + 1;
        proof {
            assert(self.reqs@[request as int].rec@.len() < self.max_len as int);
            assert(depths >= 1) by (nonlinear_arith)
                requires len >= 1, b >= 1, depths as int == (len as int - 1) / (b as int) + 1;
            assert(((depths - 1) as int) * (b as int) <= len as int - 1) by (nonlinear_arith)
                requires len >= 1, b >= 1, depths as int == (len as int - 1) / (b as int) + 1;
            assert((depths - 1) as int <= self.num_indices as int) by (nonlinear_arith)
                requires
                    b >= 1,
                    ((depths - 1) as int) * (b as int) < (self.num_indices as int) * (b as int),
                    depths >= 1;
            assert(self.shared@[group as int].map_view().dom() =~= self.shared@[group as int].dom_spec()) by {
                reveal(crate::collections::seqs_to_map);
            };
            assert(self.tier.map_view().dom() =~= self.tier.dom_spec()) by {
                reveal(crate::collections::seqs_to_map);
            };
        }
        if depths <= 1 {
            return Vec::new();
        }

        // Borrow precomputed appended block digests in place (zero clone) when still valid for
        // the current declaration.
        let precomputed: Option<&Vec<Vec<Key>>> = match &self.reqs[request].digests {
            Some(d) => {
                proof {
                    reveal(Contexts::digests_inv);
                    assert(self.reqs@[request as int].digests == Some(*d));
                }
                d.blocks_ref(
                    self.computation,
                    &self.decls,
                    Ghost(self.reqs@[request as int].salt@),
                    Ghost(self.reqs@[request as int].rec@),
                    Ghost(self.reqs@[request as int].inputs@),
                    Ghost(self.block_size as nat),
                )
            },
            None => None,
        };

        // `with[j]` / `alone[j]`: every context scanned reaches depth `j * b` with the tier, or
        // in the group alone. `cap` upper-bounds reachable depths across all contexts (shrunk
        // immediately on the first miss of any unbounded context or out-of-range block).
        let mut with: Vec<bool> = Vec::with_capacity(depths);
        let mut alone: Vec<bool> = Vec::with_capacity(depths);
        while with.len() < depths
            invariant
                with@.len() == alone@.len(),
                with@.len() <= depths,
            decreases depths - with@.len(),
        {
            with.push(true);
            alone.push(true);
        }

        let nc = self.decls.len();
        // Per-context digests computed in pass 1 so pass 2 never re-hashes SHA-256. Empty for an
        // appended context already covered by `precomputed`.
        let mut cached: Vec<Vec<Option<Key>>> = Vec::with_capacity(nc);
        let mut cap: usize = depths;
        let mut c: usize = 0;
        while c < nc
            invariant
                self.wf(),
                self.tier.wf(),
                self.tier.keys_spec().len() > 0,
                self.shared@[group as int].map_view().dom() == self.shared@[group as int].dom_spec(),
                self.tier.map_view().dom() == self.tier.dom_spec(),
                (request as int) < self.reqs@.len(),
                self.reqs@[request as int].state == RequestState::Waiting,
                !self.reqs@[request as int].skip_reading_prefix_cache,
                group == self.reqs@[request as int].group,
                (group as int) < self.shared@.len(),
                nc == self.decls@.len(),
                depths >= 2,
                1 <= cap <= depths,
                (depths - 1) as int <= self.num_indices as int,
                b == self.block_size,
                b >= 1,
                with@.len() == depths,
                alone@.len() == depths,
                0 <= c <= nc,
                tier_pre_ok(*self, request as int, precomputed),
                tier_cache_ok(*self, request as int, cached@, c as int),
            decreases nc - c,
        {
            let window = self.decls[c].window;
            if matches!(self.decls[c].kind, Kind::Append) {
                let has_pre = match precomputed {
                    Some(p) => cap - 1 <= p[c].len(),
                    None => false,
                };
                let mut row: Vec<Option<Key>> = if has_pre { Vec::new() } else { Vec::with_capacity(cap - 1) };
                // The latest block missing each way: a depth is reached unless its window
                // still reads it (an earlier one it does not read either).
                let mut missing_with: Option<usize> = None;
                let mut missing_alone: Option<usize> = None;
                let mut k: usize = 0;
                while k + 1 < cap
                    invariant
                        self.wf(),
                        self.tier.wf(),
                        (request as int) < self.reqs@.len(),
                        self.reqs@[request as int].state == RequestState::Waiting,
                        group == self.reqs@[request as int].group,
                        (group as int) < self.shared@.len(),
                        nc == self.decls@.len(),
                        (c as int) < nc,
                        self.decls@[c as int].kind == Kind::Append,
                        1 <= cap <= depths,
                        k < cap,
                        b == self.block_size,
                        b >= 1,
                        with@.len() == depths,
                        alone@.len() == depths,
                        tier_pre_ok(*self, request as int, precomputed),
                        forall|j: int| 0 <= j < row@.len() ==> match #[trigger] row@[j] {
                            Some(x) => tier_digest_ok(*self, request as int, c as int, j, x),
                            None => true,
                        },
                        !has_pre ==> row@.len() == k,
                        has_pre ==> row@.len() == 0,
                    decreases cap - k,
                {
                    let opt = match precomputed {
                        Some(p) => {
                            if k < p[c].len() {
                                Some(p[c][k])
                            } else {
                                self.own_digest(request, c, k)
                            }
                        },
                        None => self.own_digest(request, c, k),
                    };
                    let x = match opt {
                        Some(x) => x,
                        None => {
                            // No depth at or past `(k + 1) * b` can be reached; truncate `cap` so
                            // `with[k + 1 ..]` is never mistaken for reachable.
                            cap = k + 1;
                            break;
                        },
                    };
                    let (present, readable) = match self.shared[group].get(&x) {
                        Some(entry) => (true, !entry.fenced),
                        None => (false, false),
                    };
                    if !readable {
                        missing_alone = Some(k);
                        if present || !self.tier.contains_key(&x) {
                            if window == 0 {
                                // Unbounded context: no depth past `k * b` is reachable with or
                                // without the tier, so stop hashing immediately.
                                cap = k + 1;
                                break;
                            }
                            missing_with = Some(k);
                        }
                    }
                    if !has_pre {
                        row.push(Some(x));
                    }
                    if let Some(depth) = (k + 1).checked_mul(b) {
                        if !passes(missing_with, depth, window, b) {
                            with.set(k + 1, false);
                        }
                        if !passes(missing_alone, depth, window, b) {
                            alone.set(k + 1, false);
                        }
                    }
                    k = k + 1;
                }
                cached.push(row);
            } else {
                let mut row: Vec<Option<Key>> = Vec::with_capacity(cap);
                row.push(None);
                let mut j: usize = 1;
                while j < cap
                    invariant
                        self.wf(),
                        self.tier.wf(),
                        (request as int) < self.reqs@.len(),
                        self.reqs@[request as int].state == RequestState::Waiting,
                        group == self.reqs@[request as int].group,
                        (group as int) < self.shared@.len(),
                        nc == self.decls@.len(),
                        (c as int) < nc,
                        self.decls@[c as int].kind == Kind::Overwrite,
                        1 <= cap <= depths,
                        1 <= j <= cap,
                        b == self.block_size,
                        with@.len() == depths,
                        alone@.len() == depths,
                        row@.len() == j,
                        forall|jj: int| 0 <= jj < row@.len() ==> match #[trigger] row@[jj] {
                            Some(x) => tier_digest_ok(*self, request as int, c as int, jj, x),
                            None => true,
                        },
                    decreases cap - j,
                {
                    let opt = self.own_digest(request, c, j);
                    row.push(opt);
                    match opt {
                        Some(x) => {
                            let (present, readable) = match self.shared[group].get(&x) {
                                Some(entry) => (true, !entry.fenced),
                                None => (false, false),
                            };
                            if !readable {
                                alone.set(j, false);
                                if present || !self.tier.contains_key(&x) {
                                    with.set(j, false);
                                }
                            }
                        },
                        None => {
                            with.set(j, false);
                            alone.set(j, false);
                        },
                    }
                    j = j + 1;
                }
                cached.push(row);
            }
            if cap <= 1 {
                return Vec::new();
            }
            c = c + 1;
        }

        // The deepest depth each way within `0 .. cap` (every context reaches depth 0).
        let target = deepest_reachable(with.as_slice(), cap);
        let start = deepest_reachable(alone.as_slice(), cap);
        if target <= start {
            return Vec::new();
        }
        let depth = match target.checked_mul(b) {
            Some(depth) => depth,
            None => return Vec::new(),
        };

        // What depth `target * b` reads that the group lacks: reuse precomputed or pass-1 cached
        // digests directly without re-hashing SHA-256.
        let mut hits: Vec<(usize, usize, Key)> = Vec::new();
        let mut c: usize = 0;
        while c < nc
            invariant
                self.wf(),
                self.tier.wf(),
                self.tier.keys_spec().len() > 0,
                self.shared@[group as int].map_view().dom() == self.shared@[group as int].dom_spec(),
                self.tier.map_view().dom() == self.tier.dom_spec(),
                (request as int) < self.reqs@.len(),
                self.reqs@[request as int].state == RequestState::Waiting,
                !self.reqs@[request as int].skip_reading_prefix_cache,
                group == self.reqs@[request as int].group,
                (group as int) < self.shared@.len(),
                nc == self.decls@.len(),
                0 <= c <= nc,
                1 <= target < cap,
                cap <= depths,
                (depths - 1) as int <= self.num_indices as int,
                b == self.block_size,
                tier_pre_ok(*self, request as int, precomputed),
                tier_cache_ok(*self, request as int, cached@, nc as int),
                tier_hits_elems_ok(*self, request as int, hits@),
            decreases nc - c,
        {
            let window = self.decls[c].window;
            if matches!(self.decls[c].kind, Kind::Append) {
                let mut k: usize = 0;
                while k < target
                    invariant
                        self.wf(),
                        self.tier.wf(),
                        self.tier.keys_spec().len() > 0,
                        self.shared@[group as int].map_view().dom() == self.shared@[group as int].dom_spec(),
                        self.tier.map_view().dom() == self.tier.dom_spec(),
                        (request as int) < self.reqs@.len(),
                        self.reqs@[request as int].state == RequestState::Waiting,
                        !self.reqs@[request as int].skip_reading_prefix_cache,
                        group == self.reqs@[request as int].group,
                        (group as int) < self.shared@.len(),
                        nc == self.decls@.len(),
                        0 <= c < nc,
                        self.decls@[c as int].kind == Kind::Append,
                        0 <= k <= target,
                        1 <= target < cap,
                        cap <= depths,
                        (depths - 1) as int <= self.num_indices as int,
                        b == self.block_size,
                        tier_pre_ok(*self, request as int, precomputed),
                        tier_cache_ok(*self, request as int, cached@, nc as int),
                        tier_hits_elems_ok(*self, request as int, hits@),
                    decreases target - k,
                {
                    if passes(Some(k), depth, window, b) {
                        k = k + 1;
                        continue;
                    }
                    let opt = match precomputed {
                        Some(p) => {
                            if k < p[c].len() {
                                Some(p[c][k])
                            } else if k < cached[c].len() {
                                cached[c][k]
                            } else {
                                None
                            }
                        },
                        None => {
                            if k < cached[c].len() {
                                cached[c][k]
                            } else {
                                None
                            }
                        },
                    };
                    if let Some(x) = opt {
                        if !self.shared[group].contains_key(&x) && self.tier.contains_key(&x) {
                            hits.push((c, k, x));
                        }
                    }
                    k = k + 1;
                }
            } else if target < cached[c].len() {
                if let Some(x) = cached[c][target] {
                    // The snapshot at depth `target * B` is the cell at index `target - 1`.
                    if !self.shared[group].contains_key(&x) && self.tier.contains_key(&x) {
                        hits.push((c, target - 1, x));
                    }
                }
            }
            c = c + 1;
        }
        hits
    }
}

} // verus!

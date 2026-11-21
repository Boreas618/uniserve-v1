#[cfg(verus_keep_ghost)]
use vstd::arithmetic::div_mod::*;
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use vstd::set_lib::*;

#[cfg(verus_keep_ghost)]
use crate::machine::Machine;

#[cfg(verus_keep_ghost)]
use super::spec::*;
#[cfg(verus_keep_ghost)]
use super::types::*;

verus! {

// ---------------------------------------------------------------------------
// Set-cardinality and count-invariant preservation helpers
// ---------------------------------------------------------------------------

proof fn lemma_union_len_bound(a: Set<int>, b: Set<int>)
    ensures
        a.union(b).len() <= a.len() + b.len(),
    decreases b.len(),
{
    if b.is_empty() {
        assert(a.union(b) =~= a);
    } else {
        let x = b.choose();
        let b2 = b.remove(x);
        lemma_union_len_bound(a, b2);
        assert(a.union(b) =~= a.union(b2).insert(x));
        if a.union(b2).contains(x) {
            assert(a.union(b) =~= a.union(b2));
        }
    }
}

proof fn lemma_disjoint_union_len(a: Set<int>, b: Set<int>)
    requires
        a.disjoint(b),
    ensures
        a.union(b).len() == a.len() + b.len(),
    decreases b.len(),
{
    if b.is_empty() {
        assert(a.union(b) =~= a);
    } else {
        let x = b.choose();
        let b2 = b.remove(x);
        assert(a.disjoint(b2));
        lemma_disjoint_union_len(a, b2);
        assert(!a.union(b2).contains(x));
        assert(a.union(b) =~= a.union(b2).insert(x));
    }
}

proof fn lemma_spec_shrink_preserves_count_inv(pre: Contexts, post: Contexts)
    requires
        pre.state_wf(),
        post.caps@ == pre.caps@,
        post.blocks@.len() == pre.blocks@.len(),
        spec_counters_match(post),
        forall|b: int| 0 <= b < post.blocks@.len() && post.blocks@[b].state != BlockState::Free ==> (
            pre.blocks@[b].state != BlockState::Free
            && post.blocks@[b].group == pre.blocks@[b].group
        ),
    ensures
        post.count_inv(),
{
    let nb = pre.blocks@.len();
    lemma_idx_range_finite(nb);
    assert forall|g: int| 0 <= g < post.caps@.len() implies
        post.used@[g] as nat == post.group_used_set(g).len()
        && post.used@[g] <= post.caps@[g]
    by {
        let pre_u = pre.group_used_set(g);
        let post_u = post.group_used_set(g);
        lemma_len_subset(pre_u, idx_range(nb));
        assert(post_u.subset_of(pre_u)) by {
            assert forall|b: int| post_u.contains(b) implies pre_u.contains(b) by {
                assert(idx_range(nb).contains(b));
                assert(0 <= b < nb as int);
            };
        };
        lemma_len_subset(post_u, pre_u);
        assert(pre.used@[g] as nat == pre_u.len());
        assert(pre.used@[g] <= pre.caps@[g]);
    };
}

proof fn lemma_spec_alloc_preserves_count_inv(pre: Contexts, post: Contexts, g_alloc: int)
    requires
        pre.state_wf(),
        post.caps@ == pre.caps@,
        post.blocks@.len() == pre.blocks@.len(),
        spec_counters_match(post),
        0 <= g_alloc < pre.caps@.len(),
        spec_room(pre, g_alloc, spec_alloc_set(pre, post).len()),
        forall|b: int| 0 <= b < post.blocks@.len() && pre.blocks@[b].state == BlockState::Free
            && post.blocks@[b].state != BlockState::Free ==>
            post.blocks@[b].group == Some(g_alloc as usize),
        forall|b: int| 0 <= b < post.blocks@.len() && pre.blocks@[b].state != BlockState::Free
            && post.blocks@[b].state != BlockState::Free ==>
            post.blocks@[b].group == pre.blocks@[b].group,
    ensures
        post.count_inv(),
{
    let nb = pre.blocks@.len();
    lemma_idx_range_finite(nb);
    let alloc = spec_alloc_set(pre, post);
    lemma_len_subset(alloc, idx_range(nb));
    assert forall|g: int| 0 <= g < post.caps@.len() implies
        post.used@[g] as nat == post.group_used_set(g).len()
        && post.used@[g] <= post.caps@[g]
    by {
        let pre_u = pre.group_used_set(g);
        let post_u = post.group_used_set(g);
        lemma_len_subset(pre_u, idx_range(nb));
        if g == g_alloc {
            lemma_union_len_bound(pre_u, alloc);
            assert(post_u.subset_of(pre_u.union(alloc))) by {
                assert forall|b: int| post_u.contains(b) implies pre_u.union(alloc).contains(b) by {
                    assert(idx_range(nb).contains(b));
                    assert(0 <= b < nb as int);
                    if pre.blocks@[b].state == BlockState::Free {
                        assert(alloc.contains(b));
                    } else {
                        assert(pre_u.contains(b));
                    }
                };
            };
            lemma_len_subset(post_u, pre_u.union(alloc));
            assert(post_u.len() <= pre_u.len() + alloc.len());
            assert(pre_u.len() + alloc.len() <= pre.caps@[g] as nat);
        } else {
            assert(post_u.subset_of(pre_u)) by {
                assert forall|b: int| post_u.contains(b) implies pre_u.contains(b) by {
                    assert(idx_range(nb).contains(b));
                    assert(0 <= b < nb as int);
                    assert(pre.blocks@[b].state != BlockState::Free);
                };
            };
            lemma_len_subset(post_u, pre_u);
            assert(pre.used@[g] as nat == pre_u.len());
            assert(pre.used@[g] <= pre.caps@[g]);
        }
    };
}

/// Proves `spec_room(pre, g, spec_alloc_set(pre, post).len())` from an allocation phase `pre -> mid`
/// followed by optional freeing `mid -> post`.
pub(super) proof fn lemma_alloc_phase_implies_room(pre: Contexts, mid: Contexts, post: Contexts, g: int)
    requires
        pre.state_wf(),
        mid.state_wf(),
        post.state_wf(),
        mid.caps@ == pre.caps@,
        post.caps@ == pre.caps@,
        mid.blocks@.len() == pre.blocks@.len(),
        post.blocks@.len() == pre.blocks@.len(),
        0 <= g < pre.caps@.len(),
        forall|b: int| 0 <= b < pre.blocks@.len() && pre.blocks@[b].state != BlockState::Free ==> (
            mid.blocks@[b].state != BlockState::Free
            && mid.blocks@[b].group == pre.blocks@[b].group
        ),
        forall|b: int| 0 <= b < pre.blocks@.len()
            && pre.blocks@[b].state == BlockState::Free
            && post.blocks@[b].state != BlockState::Free ==> (
            mid.blocks@[b].state != BlockState::Free
            && mid.blocks@[b].group == Some(g as usize)
        ),
    ensures
        spec_room(pre, g, spec_alloc_set(pre, post).len()),
{
    let nb = pre.blocks@.len();
    lemma_idx_range_finite(nb);
    let pre_u = pre.group_used_set(g);
    let mid_u = mid.group_used_set(g);
    let pre_f = pre.free_set();
    let alloc = spec_alloc_set(pre, post);
    lemma_len_subset(pre_u, idx_range(nb));
    lemma_len_subset(mid_u, idx_range(nb));
    lemma_len_subset(pre_f, idx_range(nb));
    lemma_len_subset(alloc, idx_range(nb));
    assert(alloc.subset_of(pre_f)) by {
        assert forall|b: int| alloc.contains(b) implies pre_f.contains(b) by {
            assert(idx_range(nb).contains(b));
        };
    };
    lemma_len_subset(alloc, pre_f);
    assert(pre_u.disjoint(alloc)) by {
        assert forall|b: int| pre_u.contains(b) implies !alloc.contains(b) by {
            assert(idx_range(nb).contains(b));
        };
    };
    lemma_disjoint_union_len(pre_u, alloc);
    assert(pre_u.union(alloc).subset_of(mid_u)) by {
        assert forall|b: int| pre_u.union(alloc).contains(b) implies mid_u.contains(b) by {
            assert(idx_range(nb).contains(b));
            if pre_u.contains(b) {
                assert(mid.blocks@[b].state != BlockState::Free);
                assert(mid.blocks@[b].group == Some(g as usize));
            } else {
                assert(alloc.contains(b));
                assert(mid.blocks@[b].state != BlockState::Free);
                assert(mid.blocks@[b].group == Some(g as usize));
            }
        };
    };
    lemma_len_subset(pre_u.union(alloc), mid_u);
    assert(pre_u.len() + alloc.len() <= mid_u.len());
    assert(mid.used@[g] as nat == mid_u.len());
    assert(mid.used@[g] <= mid.caps@[g]);
}

proof fn lemma_same_rec_recorded(pre: Contexts, post: Contexts)
    requires
        forall|r: int| 0 <= r < pre.reqs@.len() && r < post.reqs@.len() ==>
            post.reqs@[r].rec@ == pre.reqs@[r].rec@,
    ensures
        spec_recorded(pre, post),
{
    assert forall|r: int|
        #![trigger pre.spec_reqs()[r]]
        0 <= r < pre.spec_reqs().len() && r < post.spec_reqs().len()
    implies {
        let old_rec = pre.spec_reqs()[r].rec@;
        let new_rec = post.spec_reqs()[r].rec@;
        &&& new_rec.len() >= old_rec.len()
        &&& new_rec.subrange(0, old_rec.len() as int) =~= old_rec
    } by {
        assert(pre.spec_reqs()[r] == pre.reqs@[r]);
        assert(post.spec_reqs()[r] == post.reqs@[r]);
        let old_rec = pre.reqs@[r].rec@;
        assert(old_rec.subrange(0, old_rec.len() as int) =~= old_rec);
    };
}

// ---------------------------------------------------------------------------
// Initiation & per-action inductive invariant preservation (`ContextsProofs.tla`)
// ---------------------------------------------------------------------------

/// Initiation: `spec_init(s) ==> spec_inv(s)` and state safety invariants C1–C6, C9, C10, C12.
pub proof fn lemma_contexts_init_implies_inv(s: Contexts)
    requires
        spec_init(s),
    ensures
        spec_inv(s),
        s.coherent(),
        s.retained(),
        s.keyed(),
        s.snapshotted(),
        s.isolated(),
        s.bounded(),
        s.reserved(),
        s.published(),
        s.released(),
{
    let nb = s.blocks@.len();
    lemma_idx_range_finite(nb);
    assert(s.free_set() =~= idx_range(nb)) by {
        assert forall|b: int| s.free_set().contains(b) <==> idx_range(nb).contains(b) by {
            if idx_range(nb).contains(b) {
                assert(0 <= b < nb as int);
                assert(s.blocks@[b].state == BlockState::Free);
            }
        };
    };
    assert forall|g: int| 0 <= g < s.caps@.len() implies s.group_used_set(g) =~= Set::<int>::empty() by {
        assert forall|b: int| !s.group_used_set(g).contains(b) by {
            if s.group_used_set(g).contains(b) {
                assert(idx_range(nb).contains(b));
                assert(s.blocks@[b].state == BlockState::Free);
            }
        };
    };
    assert(s.state_config_wf());
    assert(s.block_inv());
    assert(s.count_inv());
    assert(s.req_inv());
    assert(s.step_inv()) by { reveal(Contexts::step_inv); };
    assert(s.content_inv()) by { reveal(Contexts::content_inv); };
    assert(s.retained_inv()) by { reveal(Contexts::retained_inv); };
    assert(s.priv_unique()) by { reveal(Contexts::priv_unique); };
    s.lemma_wf_implies_safety();
}

// ---------------------------------------------------------------------------
// Stutter
// ---------------------------------------------------------------------------

proof fn lemma_spec_stutter_not_fault(pre: Contexts, post: Contexts)
    requires
        spec_stutter(pre, post),
    ensures
        !spec_fault(pre, post),
{
    reveal(spec_fault);
    if spec_fault(pre, post) {
        let r = choose|r: int| 0 <= r < pre.reqs@.len() && spec_fault_lost(pre, r);
        assert(pre.reqs@[r].steps@.len() >= 1);
        assert(post.reqs@[r].steps@.len() == 0);
        assert(post.reqs@[r] == pre.reqs@[r]);
    }
}

proof fn lemma_spec_stutter_core(pre: Contexts, post: Contexts)
    requires
        spec_inv(pre),
        spec_stutter(pre, post),
    ensures
        post.state_config_wf(),
        post.block_inv(),
        post.count_inv(),
        post.req_inv(),
{
    assert(post.state_config_wf());
    assert(post.block_inv()) by {
        assert forall|b: int| 0 <= b < post.blocks@.len() implies {
            let blk = #[trigger] post.blocks@[b];
            blk.state == BlockState::Shared ==> match blk.key {
                Some(k) => post.valid_key(k.spec_view()),
                None => false,
            }
        } by {
            let blk = post.blocks@[b];
            if blk.state == BlockState::Shared {
                assert(pre.blocks@[b] == blk);
                let k = blk.key.unwrap();
                assert(pre.valid_key(k.spec_view()));
            }
        };
    };
    assert(post.count_inv()) by {
        assert(post.free_set() =~= pre.free_set());
        assert forall|g: int| 0 <= g < post.caps@.len() implies
            post.group_used_set(g) =~= pre.group_used_set(g)
        by {};
    };
    assert(post.req_inv());
}

proof fn lemma_spec_stutter_opaque(pre: Contexts, post: Contexts)
    requires
        spec_inv(pre),
        spec_stutter(pre, post),
    ensures
        post.step_inv(),
        post.content_inv(),
        post.retained_inv(),
        post.priv_unique(),
{
    assert(post.step_inv()) by { reveal(Contexts::step_inv); };
    assert(post.content_inv()) by { reveal(Contexts::content_inv); };
    assert(post.retained_inv()) by { reveal(Contexts::retained_inv); };
    assert(post.priv_unique()) by {
        reveal(Contexts::priv_unique);
        assert forall|rr: int, bb: int| 0 <= rr < post.reqs@.len() && 0 <= bb < post.blocks@.len()
            implies post.spec_holds(rr, bb) == pre.spec_holds(rr, bb)
        by {
            assert(post.spec_holds_tab(rr, bb) == pre.spec_holds_tab(rr, bb));
            assert(post.spec_holds_live(rr, bb) == pre.spec_holds_live(rr, bb));
        };
    };
}

proof fn lemma_spec_stutter_preserves_inv(pre: Contexts, post: Contexts)
    requires
        spec_inv(pre),
        spec_stutter(pre, post),
    ensures
        spec_inv(post),
        spec_handoff_keeps(pre, post),
        spec_fault_keeps(pre, post),
        spec_recorded(pre, post),
{
    lemma_spec_stutter_core(pre, post);
    lemma_spec_stutter_opaque(pre, post);
    lemma_spec_stutter_not_fault(pre, post);
    lemma_same_rec_recorded(pre, post);
}

// ---------------------------------------------------------------------------
// AddRequest
// ---------------------------------------------------------------------------

proof fn lemma_spec_add_request_not_fault(
    pre: Contexts,
    post: Contexts,
    home: usize,
    prompt: Seq<Token>,
)
    requires
        spec_add_request(pre, post, home, prompt),
    ensures
        !spec_fault(pre, post),
{
    reveal(spec_add_request);
    reveal(spec_fault);
}

proof fn lemma_spec_add_request_core(
    pre: Contexts,
    post: Contexts,
    home: usize,
    prompt: Seq<Token>,
)
    requires
        spec_inv(pre),
        spec_add_request(pre, post, home, prompt),
    ensures
        post.state_config_wf(),
        post.block_inv(),
        post.count_inv(),
        post.req_inv(),
        spec_handoff_keeps(pre, post),
        spec_recorded(pre, post),
{
    reveal(spec_add_request);
    assert(post.state_config_wf());
    assert(post.block_inv()) by {
        assert forall|b: int| 0 <= b < post.blocks@.len() implies {
            let blk = #[trigger] post.blocks@[b];
            blk.state == BlockState::Shared ==> match blk.key {
                Some(k) => post.valid_key(k.spec_view()),
                None => false,
            }
        } by {
            let blk = post.blocks@[b];
            if blk.state == BlockState::Shared {
                assert(pre.blocks@[b] == blk);
                let k = blk.key.unwrap();
                assert(pre.valid_key(k.spec_view()));
            }
        };
    };
    assert(post.count_inv()) by {
        assert(post.free_set() =~= pre.free_set());
        assert forall|g: int| 0 <= g < post.caps@.len() implies
            post.group_used_set(g) =~= pre.group_used_set(g)
        by {};
    };
    assert(post.req_inv());
    lemma_same_rec_recorded(pre, post);
}

proof fn lemma_spec_add_request_opaque(
    pre: Contexts,
    post: Contexts,
    home: usize,
    prompt: Seq<Token>,
)
    requires
        spec_inv(pre),
        spec_add_request(pre, post, home, prompt),
    ensures
        post.step_inv(),
        post.content_inv(),
        post.retained_inv(),
        post.priv_unique(),
{
    reveal(spec_add_request);
    let r = pre.reqs@.len() as int;
    assert(post.step_inv()) by { reveal(Contexts::step_inv); };
    assert(post.content_inv()) by { reveal(Contexts::content_inv); };
    assert(post.retained_inv()) by { reveal(Contexts::retained_inv); };
    assert(post.priv_unique()) by {
        reveal(Contexts::priv_unique);
        assert forall|rr: int, bb: int| 0 <= rr < pre.reqs@.len() && 0 <= bb < post.blocks@.len()
            implies post.spec_holds(rr, bb) == pre.spec_holds(rr, bb)
        by {
            assert(post.reqs@[rr] == pre.reqs@[rr]);
            assert(post.spec_holds_tab(rr, bb) == pre.spec_holds_tab(rr, bb));
            assert(post.spec_holds_live(rr, bb) == pre.spec_holds_live(rr, bb));
        };
        assert forall|bb: int| 0 <= bb < post.blocks@.len() implies !post.spec_holds(r, bb) by {
            assert(!post.spec_holds_tab(r, bb));
            assert(!post.spec_holds_live(r, bb));
        };
    };
}

proof fn lemma_spec_add_request_preserves_inv(
    pre: Contexts,
    post: Contexts,
    home: usize,
    prompt: Seq<Token>,
)
    requires
        spec_inv(pre),
        spec_add_request(pre, post, home, prompt),
    ensures
        spec_inv(post),
        spec_handoff_keeps(pre, post),
        spec_fault_keeps(pre, post),
        spec_recorded(pre, post),
{
    lemma_spec_add_request_core(pre, post, home, prompt);
    lemma_spec_add_request_opaque(pre, post, home, prompt);
    lemma_spec_add_request_not_fault(pre, post, home, prompt);
}

// ---------------------------------------------------------------------------
// Admit
// ---------------------------------------------------------------------------

proof fn lemma_spec_admit_not_fault(pre: Contexts, post: Contexts, r: usize)
    requires
        spec_admit(pre, post, r),
    ensures
        !spec_fault(pre, post),
{
    reveal(spec_admit);
    reveal(spec_fault);
    if spec_fault(pre, post) {
        assert(!spec_fault_lost(pre, r as int));
        assert(post.reqs@[r as int] == pre.reqs@[r as int]);
    }
}

proof fn lemma_spec_admit_nonfree_unchanged(pre: Contexts, post: Contexts, r: usize)
    requires
        spec_inv(pre),
        spec_admit(pre, post, r),
    ensures
        forall|b: int| 0 <= b < pre.blocks@.len() && pre.blocks@[b].state != BlockState::Free ==>
            (#[trigger] post.blocks@[b]) == pre.blocks@[b],
{
    reveal(spec_admit);
    let nc = pre.decls@.len() as int;
    let nb = pre.blocks@.len() as int;
    assert forall|b: int| 0 <= b < nb && pre.blocks@[b].state != BlockState::Free implies
        (#[trigger] post.blocks@[b]) == pre.blocks@[b]
    by {
        assert(!(exists|c: int| 0 <= c < nc && post.reqs@[r as int].live@[c] == Some(b as usize))) by {
            if exists|c: int| 0 <= c < nc && post.reqs@[r as int].live@[c] == Some(b as usize) {
                let c = choose|c: int| 0 <= c < nc && post.reqs@[r as int].live@[c] == Some(b as usize);
                assert(pre.decls@[c].kind == Kind::Overwrite);
                assert(pre.blocks@[b].state == BlockState::Free);
            }
        };
    };
}

proof fn lemma_spec_admit_block_count(pre: Contexts, post: Contexts, r: usize)
    requires
        spec_inv(pre),
        spec_admit(pre, post, r),
    ensures
        post.state_config_wf(),
        post.block_inv(),
        post.count_inv(),
        spec_handoff_keeps(pre, post),
        spec_recorded(pre, post),
{
    lemma_spec_admit_nonfree_unchanged(pre, post, r);
    reveal(spec_admit);
    let nc = pre.decls@.len() as int;
    let bs = pre.block_size as int;
    let nb = pre.blocks@.len() as int;
    let g = pre.reqs@[r as int].group;

    assert(post.spec_reqs() == post.reqs@);
    assert(post.spec_blocks() == post.blocks@);
    assert(post.state_config_wf());
    assert forall|b: int| 0 <= b < nb && pre.blocks@[b].state == BlockState::Free
        && post.blocks@[b].state != BlockState::Free implies
        post.blocks@[b].group == Some(g)
    by {
        let c = choose|c: int| 0 <= c < nc && post.reqs@[r as int].live@[c] == Some(b as usize);
        assert(pre.decls@[c].kind == Kind::Overwrite);
    };
    lemma_spec_alloc_preserves_count_inv(pre, post, g as int);

    assert(post.block_inv()) by {
        assert forall|b: int| 0 <= b < nb implies {
            let blk = #[trigger] post.blocks@[b];
            &&& blk.val@.len() == bs
            &&& match blk.state {
                BlockState::Free => blk.group.is_none() && blk.key.is_none() && blk.val@ =~= blank_val(bs as nat),
                BlockState::Private => {
                    &&& match blk.group { Some(bg) => (bg as int) < post.caps@.len(), None => false }
                    &&& blk.key.is_none()
                }
                BlockState::Shared => {
                    &&& match blk.group { Some(bg) => (bg as int) < post.caps@.len(), None => false }
                    &&& match blk.key { Some(k) => post.valid_key(k.spec_view()) && blk.val@ =~= key_content(k.spec_view(), bs as nat), None => false }
                }
            }
        } by {
            if exists|c: int| 0 <= c < nc && post.reqs@[r as int].live@[c] == Some(b as usize) {
                let c = choose|c: int| 0 <= c < nc && post.reqs@[r as int].live@[c] == Some(b as usize);
                assert(pre.decls@[c].kind == Kind::Overwrite);
            } else {
                assert(post.blocks@[b] == pre.blocks@[b]);
                if pre.blocks@[b].state == BlockState::Shared {
                    let k = pre.blocks@[b].key.unwrap();
                    assert(pre.valid_key(k.spec_view()));
                }
            }
        };
    };
    lemma_same_rec_recorded(pre, post);
}

#[verifier::rlimit(30)]
proof fn lemma_spec_admit_req(pre: Contexts, post: Contexts, r: usize)
    requires
        spec_inv(pre),
        spec_admit(pre, post, r),
    ensures
        post.req_inv(),
{
    lemma_spec_admit_nonfree_unchanged(pre, post, r);
    reveal(spec_admit);
    let nc = pre.decls@.len() as int;
    let ni = pre.num_indices as int;
    let bs = pre.block_size as int;
    let nb = pre.blocks@.len() as int;
    let g = pre.reqs@[r as int].group;
    let d = post.reqs@[r as int].n;

    assert(post.spec_reqs() == post.reqs@);
    assert(post.spec_blocks() == post.blocks@);
    assert(post.req_inv()) by {
        assert forall|rr: int| 0 <= rr < post.reqs@.len() && (#[trigger] post.reqs@[rr]).state == RequestState::Running implies {
            let req = post.reqs@[rr];
            &&& (req.n as int) < req.rec@.len()
            &&& (req.n as int) < post.max_len as int
            &&& req.steps@.len() <= post.max_in_flight as nat
            &&& spec_upper(req) <= post.max_len as int
            &&& forall|c: int| 0 <= c < nc && post.decls@[c].kind == Kind::Append ==> {
                &&& req.live@[c].is_none()
                &&& forall|k: int| 0 <= k < ni ==>
                    match #[trigger] req.tab@[c]@[k] {
                        Some(b) => {
                            &&& (b as int) < nb
                            &&& post.blocks@[b as int].state != BlockState::Free
                            &&& post.blocks@[b as int].group == Some(req.group)
                            &&& k * bs < spec_upper(req)
                            &&& ((k + 1) * bs > req.n as int ==> post.blocks@[b as int].state == BlockState::Private)
                        }
                        None => true,
                    }
            }
            &&& forall|c: int| 0 <= c < nc && post.decls@[c].kind == Kind::Overwrite ==> {
                &&& match req.live@[c] {
                    Some(lb) => (lb as int) < nb && post.blocks@[lb as int].state == BlockState::Private
                        && post.blocks@[lb as int].group == Some(req.group),
                    None => false,
                }
                &&& forall|k: int| 0 <= k < ni ==>
                    match #[trigger] req.tab@[c]@[k] {
                        Some(b) => (b as int) < nb && post.blocks@[b as int].state == BlockState::Shared
                            && post.blocks@[b as int].group == Some(req.group),
                        None => true,
                    }
            }
        } by {
            if rr == r as int {
                assert(spec_sum_bounds(post.reqs@[rr].steps@) == 0);
                assert(spec_upper(post.reqs@[rr]) == d as int);
                assert forall|c: int, k: int| 0 <= c < nc && post.decls@[c].kind == Kind::Append && 0 <= k < ni implies
                    match #[trigger] post.reqs@[rr].tab@[c]@[k] {
                        Some(b) => (b as int) < nb && post.blocks@[b as int].state == BlockState::Shared
                            && post.blocks@[b as int].group == Some(g)
                            && (k + 1) * bs <= d as int && k * bs < d as int,
                        None => true,
                    }
                by {
                    if let Some(b) = post.reqs@[rr].tab@[c]@[k] {
                        assert((k + 1) * bs <= d as int);
                        assert(k * bs < (k + 1) * bs) by (nonlinear_arith) requires bs >= 1;
                        assert(pre.blocks@[b as int].state == BlockState::Shared);
                        assert(post.blocks@[b as int] == pre.blocks@[b as int]);
                    }
                };
                assert forall|c: int, k: int| 0 <= c < nc && post.decls@[c].kind == Kind::Overwrite && 0 <= k < ni implies
                    match #[trigger] post.reqs@[rr].tab@[c]@[k] {
                        Some(b) => (b as int) < nb && post.blocks@[b as int].state == BlockState::Shared
                            && post.blocks@[b as int].group == Some(g),
                        None => true,
                    }
                by {
                    if let Some(b) = post.reqs@[rr].tab@[c]@[k] {
                        assert(pre.blocks@[b as int].state == BlockState::Shared);
                        assert(post.blocks@[b as int] == pre.blocks@[b as int]);
                    }
                };
            } else {
                assert(post.reqs@[rr] == pre.reqs@[rr]);
                assert forall|c: int, k: int| 0 <= c < nc && 0 <= k < ni implies
                    match #[trigger] post.reqs@[rr].tab@[c]@[k] {
                        Some(b) => (b as int) < nb && post.blocks@[b as int] == pre.blocks@[b as int],
                        None => true,
                    }
                by {
                    if let Some(b) = post.reqs@[rr].tab@[c]@[k] {
                        if pre.decls@[c].kind == Kind::Append {} else { assert(pre.decls@[c].kind == Kind::Overwrite); }
                        assert((b as int) < nb);
                        assert(pre.blocks@[b as int].state != BlockState::Free);
                        assert(post.blocks@[b as int] == pre.blocks@[b as int]);
                    }
                };
                assert forall|c: int| 0 <= c < nc implies
                    match #[trigger] post.reqs@[rr].live@[c] {
                        Some(lb) => (lb as int) < nb && post.blocks@[lb as int] == pre.blocks@[lb as int],
                        None => true,
                    }
                by {
                    if let Some(lb) = post.reqs@[rr].live@[c] {
                        assert(pre.decls@[c].kind == Kind::Overwrite);
                        assert((lb as int) < nb);
                        assert(pre.blocks@[lb as int].state == BlockState::Private);
                        assert(post.blocks@[lb as int] == pre.blocks@[lb as int]);
                    }
                };
            }
        };
    };
}

proof fn lemma_spec_admit_step(pre: Contexts, post: Contexts, r: usize)
    requires
        spec_inv(pre),
        spec_admit(pre, post, r),
    ensures
        post.step_inv(),
{
    lemma_spec_admit_nonfree_unchanged(pre, post, r);
    reveal(spec_admit);
    reveal(Contexts::step_inv);
    let nc = pre.decls@.len() as int;
    let ni = pre.num_indices as int;
    let bs = pre.block_size as int;
    let nb = pre.blocks@.len() as int;
    let d = post.reqs@[r as int].n as int;
    assert(post.spec_reqs() == post.reqs@);
    assert(post.spec_blocks() == post.blocks@);

    assert forall|rr: int| 0 <= rr < post.reqs@.len() && (#[trigger] post.reqs@[rr]).state == RequestState::Running implies {
        let req = post.reqs@[rr];
        &&& forall|c: int, k: int|
            0 <= c < nc && post.decls@[c].kind == Kind::Append && 0 <= k < ni
            && step_index(k, req.n as int, spec_upper(req), bs) ==>
            match #[trigger] req.tab@[c]@[k] {
                Some(b) => (b as int) < nb && post.blocks@[b as int].state == BlockState::Private,
                None => false,
            }
        &&& forall|i: int, j: int|
            0 <= j < i < req.steps@.len() && req.steps@[i].forwarded ==> req.steps@[j].forwarded
        &&& forall|j: int| 0 <= j < req.steps@.len() ==> {
            let s = #[trigger] req.steps@[j];
            let step_top_bound = req.n as int + spec_sum_bounds(req.steps@.subrange(0, j + 1)) as int;
            &&& 1 <= s.bound <= post.max_bound
            &&& s.blocks@.len() == nc
            &&& forall|c: int| 0 <= c < nc ==> (#[trigger] s.blocks@[c])@.len() == ni
            &&& forall|c: int, k: int|
                0 <= c < nc && post.decls@[c].kind == Kind::Append && 0 <= k < ni
                && step_index(k, req.n as int, step_top_bound, bs) ==>
                (#[trigger] s.blocks@[c]@[k]) == req.tab@[c]@[k]
            &&& s.forwarded ==> {
                let prev_n = if j == 0 { req.n as int } else { req.steps@[j - 1].committed_pos as int };
                let prev_rec = if j == 0 { req.rec@ } else { req.steps@[j - 1].out@ };
                &&& s.base as int == prev_n
                &&& s.top as int == s.base as int + s.bound as int
                &&& s.base < s.committed_pos
                &&& s.committed_pos <= s.top
                &&& s.inputs@.len() == s.top as int
                &&& s.out@.len() >= prev_rec.len()
                &&& (s.committed_pos as int) < s.out@.len()
                &&& s.out@.subrange(0, prev_rec.len() as int) =~= prev_rec
                &&& s.out@.subrange(0, s.committed_pos as int) =~= s.inputs@.subrange(0, s.committed_pos as int)
            }
        }
    } by {
        if rr == r as int {
            assert(spec_sum_bounds(post.reqs@[rr].steps@) == 0);
            assert(spec_upper(post.reqs@[rr]) == d);
            lemma_fundamental_div_mod(d, bs);
            assert forall|c: int, k: int|
                0 <= c < nc && post.decls@[c].kind == Kind::Append && 0 <= k < ni
                && step_index(k, d, d, bs)
            implies false by {
                let q = d / bs;
                assert(q * bs == d);
                assert(false) by (nonlinear_arith)
                    requires bs >= 1, q * bs == d, k * bs < d, (k + 1) * bs > d;
            };
        } else {
            assert(post.reqs@[rr] == pre.reqs@[rr]);
            let req = post.reqs@[rr];
            assert forall|c: int, k: int|
                0 <= c < nc && post.decls@[c].kind == Kind::Append && 0 <= k < ni
                && step_index(k, req.n as int, spec_upper(req), bs)
            implies match #[trigger] req.tab@[c]@[k] {
                Some(b) => (b as int) < nb && post.blocks@[b as int].state == BlockState::Private,
                None => false,
            } by {
                let b = pre.reqs@[rr].tab@[c]@[k].unwrap();
                assert(pre.blocks@[b as int].state == BlockState::Private);
                assert(post.blocks@[b as int] == pre.blocks@[b as int]);
            };
        }
    };
}

#[verifier::rlimit(30)]
proof fn lemma_spec_admit_content(pre: Contexts, post: Contexts, r: usize)
    requires
        spec_inv(pre),
        spec_admit(pre, post, r),
    ensures
        post.content_inv(),
{
    lemma_spec_admit_nonfree_unchanged(pre, post, r);
    reveal(spec_admit);
    reveal(Contexts::content_inv);
    reveal(Contexts::step_inv);
    let nc = pre.decls@.len() as int;
    let ni = pre.num_indices as int;
    let bs = pre.block_size as int;
    let nb = pre.blocks@.len() as int;
    let d = post.reqs@[r as int].n;
    let rec = pre.reqs@[r as int].rec@;
    assert(post.spec_reqs() == post.reqs@);
    assert(post.spec_blocks() == post.blocks@);

    assert forall|rr: int| 0 <= rr < post.reqs@.len() && (#[trigger] post.reqs@[rr]).state == RequestState::Running implies {
        let req = post.reqs@[rr];
        let dn = spec_dev_n(req);
        let drec = spec_dev_rec(req);
        &&& forall|c: int, i: int|
            0 <= c < nc && post.decls@[c].kind == Kind::Append && 0 <= i < dn ==>
            match #[trigger] req.tab@[c]@[block_of(i, bs)] {
                Some(b) => post.blocks@[b as int].val@[slot_of(i, bs)]
                    == Some(pos_content(post.ver as nat, c as nat, post.decls@[c].by_content, drec, i)),
                None => true,
            }
        &&& forall|c: int|
            0 <= c < nc && post.decls@[c].kind == Kind::Overwrite ==>
            match req.live@[c] {
                Some(lb) =>
                    post.blocks@[lb as int].val@[0] == Some(state_at(post.ver as nat, c as nat, drec, dn)),
                None => false,
            }
    } by {
        if rr == r as int {
            assert(spec_ran_count(post.reqs@[rr].steps@) == 0);
            assert(spec_dev_n(post.reqs@[rr]) == d as int);
            assert(spec_dev_rec(post.reqs@[rr]) == rec);
            assert forall|c: int, i: int|
                0 <= c < nc && post.decls@[c].kind == Kind::Append && 0 <= i < d as int
            implies match #[trigger] post.reqs@[rr].tab@[c]@[block_of(i, bs)] {
                Some(b) => post.blocks@[b as int].val@[slot_of(i, bs)]
                    == Some(pos_content(post.ver as nat, c as nat, post.decls@[c].by_content, rec, i)),
                None => true,
            } by {
                lemma_div_mod_bounds(i, bs, post.max_len as int, ni);
                let k = block_of(i, bs);
                if let Some(b) = post.reqs@[rr].tab@[c]@[k] {
                    assert((k + 1) * bs <= d as int);
                    let key = block_key_spec(pre.ver as nat, c as nat, pre.decls@[c].by_content, rec, k, bs);
                    assert(pre.blocks@[b as int].val@ =~= key_content(key, bs as nat));
                    lemma_block_key_content_match(pre.ver as nat, c as nat, pre.decls@[c].by_content, rec, k, bs);
                    assert(post.blocks@[b as int] == pre.blocks@[b as int]);
                }
            };
            assert forall|c: int| 0 <= c < nc && post.decls@[c].kind == Kind::Overwrite implies {
                match #[trigger] post.reqs@[rr].live@[c] {
                    Some(lb) => post.blocks@[lb as int].val@[0] == Some(state_at(post.ver as nat, c as nat, rec, d as int)),
                    None => false,
                }
            } by {
                let lb = post.reqs@[rr].live@[c].unwrap();
                assert(post.blocks@[lb as int].val@ =~= live_val_seq(bs as nat, state_at(pre.ver as nat, c as nat, rec, d as int)));
                assert(post.blocks@[lb as int].val@[0] == Some(state_at(pre.ver as nat, c as nat, rec, d as int)));
            };
        } else {
            assert(post.reqs@[rr] == pre.reqs@[rr]);
            lemma_step_chain_bounds(pre.reqs@[rr], pre.max_len as int);
            let dn = spec_dev_n(post.reqs@[rr]);
            let drec = spec_dev_rec(post.reqs@[rr]);
            assert forall|c: int, i: int|
                0 <= c < nc && post.decls@[c].kind == Kind::Append && 0 <= i < dn
            implies match #[trigger] post.reqs@[rr].tab@[c]@[block_of(i, bs)] {
                Some(b) => post.blocks@[b as int].val@[slot_of(i, bs)]
                    == Some(pos_content(post.ver as nat, c as nat, post.decls@[c].by_content, drec, i)),
                None => true,
            } by {
                lemma_div_mod_bounds(i, bs, post.max_len as int, ni);
                let k = block_of(i, bs);
                if let Some(b) = post.reqs@[rr].tab@[c]@[k] {
                    assert((b as int) < nb);
                    assert(pre.blocks@[b as int].state != BlockState::Free);
                    assert(post.blocks@[b as int] == pre.blocks@[b as int]);
                }
            };
            assert forall|c: int| 0 <= c < nc && post.decls@[c].kind == Kind::Overwrite implies {
                let lb = post.reqs@[rr].live@[c].unwrap();
                post.blocks@[lb as int] == pre.blocks@[lb as int]
            } by {
                let lb = post.reqs@[rr].live@[c].unwrap();
                assert((lb as int) < nb);
                assert(pre.blocks@[lb as int].state == BlockState::Private);
                assert(post.blocks@[lb as int] == pre.blocks@[lb as int]);
            };
        }
    };
}

#[verifier::rlimit(30)]
proof fn lemma_spec_admit_retained_priv(pre: Contexts, post: Contexts, r: usize)
    requires
        spec_inv(pre),
        spec_admit(pre, post, r),
    ensures
        post.retained_inv(),
        post.priv_unique(),
{
    lemma_spec_admit_nonfree_unchanged(pre, post, r);
    reveal(spec_admit);
    let nc = pre.decls@.len() as int;
    let ni = pre.num_indices as int;
    let bs = pre.block_size as int;
    let nb = pre.blocks@.len() as int;
    let d = post.reqs@[r as int].n;

    assert(post.retained_inv()) by {
        reveal(Contexts::retained_inv);
        assert forall|c: int, i: int|
            0 <= c < nc && post.decls@[c].kind == Kind::Append && 0 <= i < d as int
            && reads_pos(post.decls@[c].window as nat, d as nat, i as nat)
        implies (#[trigger] post.reqs@[r as int].tab@[c]@[block_of(i, bs)]).is_some() by {
            lemma_div_mod_bounds(i, bs, post.max_len as int, ni);
            let k = block_of(i, bs);
            let q = (d as int) / bs;
            lemma_fundamental_div_mod(d as int, bs);
            assert(q * bs == d as int);
            assert(k < q) by (nonlinear_arith)
                requires bs >= 1, k * bs <= i < q * bs;
            assert((k + 1) * bs <= q * bs) by (nonlinear_arith)
                requires bs >= 1, k < q;
        };
    };

    assert(post.priv_unique()) by {
        reveal(Contexts::priv_unique);
        pre.lemma_wf_implies_isolated();
        assert forall|rr: int, bb: int|
            0 <= rr < post.reqs@.len() && rr != r as int && 0 <= bb < nb
        implies post.spec_holds(rr, bb) == pre.spec_holds(rr, bb) by {
            assert(post.reqs@[rr] == pre.reqs@[rr]);
            assert(post.spec_holds_tab(rr, bb) == pre.spec_holds_tab(rr, bb));
            assert(post.spec_holds_live(rr, bb) == pre.spec_holds_live(rr, bb));
        };
        assert forall|bb: int| 0 <= bb < nb && post.blocks@[bb].state == BlockState::Private
            && post.spec_holds(r as int, bb)
        implies post.spec_holds_live(r as int, bb) && pre.blocks@[bb].state == BlockState::Free by {
            if post.spec_holds_tab(r as int, bb) {
                let (c, k) = choose|c: int, k: int| 0 <= c < nc && 0 <= k < ni
                    && post.reqs@[r as int].tab@[c]@[k] == Some(bb as usize);
                assert(pre.blocks@[bb].state == BlockState::Shared);
                assert(post.blocks@[bb] == pre.blocks@[bb]);
            }
            let c = choose|c: int| 0 <= c < nc && post.reqs@[r as int].live@[c] == Some(bb as usize);
            assert(pre.decls@[c].kind == Kind::Overwrite);
        };
        assert forall|r1: int, r2: int, bb: int|
            0 <= r1 < post.reqs@.len() && 0 <= r2 < post.reqs@.len() && 0 <= bb < nb
            && post.blocks@[bb].state == BlockState::Private
            && #[trigger] post.spec_holds(r1, bb) && #[trigger] post.spec_holds(r2, bb)
        implies r1 == r2 by {
            if r1 == r as int && r2 != r as int {
                assert(pre.blocks@[bb].state == BlockState::Free);
                assert(pre.spec_holds(r2, bb));
            } else if r2 == r as int && r1 != r as int {
                assert(pre.blocks@[bb].state == BlockState::Free);
                assert(pre.spec_holds(r1, bb));
            } else if r1 != r as int && r2 != r as int {
                assert(pre.blocks@[bb].state == BlockState::Private);
            }
        };
        assert forall|c1: int, c2: int, k: int|
            0 <= c1 < nc && 0 <= c2 < nc && 0 <= k < ni
        implies match #[trigger] post.reqs@[r as int].live@[c1] {
            Some(lb) => #[trigger] post.reqs@[r as int].tab@[c2]@[k] != Some(lb),
            None => true,
        } by {
            if let Some(lb) = post.reqs@[r as int].live@[c1] {
                assert(pre.blocks@[lb as int].state == BlockState::Free);
                if let Some(tb) = post.reqs@[r as int].tab@[c2]@[k] {
                    assert(pre.blocks@[tb as int].state == BlockState::Shared);
                }
            }
        };
    };
}

proof fn lemma_spec_admit_preserves_inv(pre: Contexts, post: Contexts, r: usize)
    requires
        spec_inv(pre),
        spec_admit(pre, post, r),
    ensures
        spec_inv(post),
        spec_handoff_keeps(pre, post),
        spec_fault_keeps(pre, post),
        spec_recorded(pre, post),
{
    lemma_spec_admit_block_count(pre, post, r);
    lemma_spec_admit_req(pre, post, r);
    lemma_spec_admit_step(pre, post, r);
    lemma_spec_admit_content(pre, post, r);
    lemma_spec_admit_retained_priv(pre, post, r);
    lemma_spec_admit_not_fault(pre, post, r);
}

// ---------------------------------------------------------------------------
// Pick
// ---------------------------------------------------------------------------

proof fn lemma_spec_pick_not_fault(pre: Contexts, post: Contexts, r: usize, bound: usize)
    requires
        spec_pick(pre, post, r, bound),
    ensures
        !spec_fault(pre, post),
{
    reveal(spec_pick);
    reveal(spec_fault);
    if spec_fault(pre, post) {
        assert(post.reqs@[r as int].steps@.len() >= 1);
        if spec_fault_lost(pre, r as int) {
            assert(post.reqs@[r as int].steps@.len() == 0);
        } else {
            assert(pre.reqs@[r as int].steps@.len() == 0);
            assert(post.reqs@[r as int] == pre.reqs@[r as int]);
        }
    }
}

proof fn lemma_spec_pick_nonfree_unchanged(pre: Contexts, post: Contexts, r: usize, bound: usize)
    requires
        spec_inv(pre),
        spec_pick(pre, post, r, bound),
    ensures
        forall|b: int| 0 <= b < pre.blocks@.len() && pre.blocks@[b].state != BlockState::Free ==>
            (#[trigger] post.blocks@[b]) == pre.blocks@[b],
{
    reveal(spec_pick);
    let nc = pre.decls@.len() as int;
    let ni = pre.num_indices as int;
    let nb = pre.blocks@.len() as int;
    let from = spec_upper(pre.reqs@[r as int]);
    let top = from + (bound as int);
    assert forall|b: int| 0 <= b < nb && pre.blocks@[b].state != BlockState::Free implies
        (#[trigger] post.blocks@[b]) == pre.blocks@[b]
    by {
        assert(!(exists|c: int, idx: int|
            0 <= c < nc && 0 <= idx < ni
            && spec_pick_need(pre, r as int, from, top, c, idx)
            && post.reqs@[r as int].tab@[c]@[idx] == Some(b as usize))) by {
            if exists|c: int, idx: int|
                0 <= c < nc && 0 <= idx < ni
                && spec_pick_need(pre, r as int, from, top, c, idx)
                && post.reqs@[r as int].tab@[c]@[idx] == Some(b as usize)
            {
                let (c, idx) = choose|c: int, idx: int|
                    0 <= c < nc && 0 <= idx < ni
                    && spec_pick_need(pre, r as int, from, top, c, idx)
                    && post.reqs@[r as int].tab@[c]@[idx] == Some(b as usize);
                assert(pre.blocks@[b].state == BlockState::Free);
            }
        };
    };
}

#[verifier::rlimit(30)]
proof fn lemma_spec_pick_core(pre: Contexts, post: Contexts, r: usize, bound: usize)
    requires
        spec_inv(pre),
        spec_pick(pre, post, r, bound),
    ensures
        post.state_config_wf(),
        post.block_inv(),
        post.count_inv(),
        post.req_inv(),
        spec_handoff_keeps(pre, post),
        spec_recorded(pre, post),
{
    lemma_spec_pick_nonfree_unchanged(pre, post, r, bound);
    reveal(spec_pick);
    let nc = pre.decls@.len() as int;
    let ni = pre.num_indices as int;
    let bs = pre.block_size as int;
    let nb = pre.blocks@.len() as int;
    let old_req = pre.reqs@[r as int];
    let g = old_req.group;
    let base = old_req.n as int;
    let from = spec_upper(old_req);
    let top = from + (bound as int);

    assert(post.state_config_wf());
    assert forall|b: int| 0 <= b < nb && pre.blocks@[b].state == BlockState::Free
        && post.blocks@[b].state != BlockState::Free implies
        post.blocks@[b].group == Some(g)
    by {
        let (c, idx) = choose|c: int, idx: int|
            0 <= c < nc && 0 <= idx < ni
            && spec_pick_need(pre, r as int, from, top, c, idx)
            && post.reqs@[r as int].tab@[c]@[idx] == Some(b as usize);
        assert(post.blocks@[b].group == Some(g));
    };
    lemma_spec_alloc_preserves_count_inv(pre, post, g as int);

    assert(post.block_inv()) by {
        assert forall|b: int| 0 <= b < nb implies {
            let blk = #[trigger] post.blocks@[b];
            &&& blk.val@.len() == bs
            &&& match blk.state {
                BlockState::Free => blk.group.is_none() && blk.key.is_none() && blk.val@ =~= blank_val(bs as nat),
                BlockState::Private => {
                    &&& match blk.group { Some(bg) => (bg as int) < post.caps@.len(), None => false }
                    &&& blk.key.is_none()
                }
                BlockState::Shared => {
                    &&& match blk.group { Some(bg) => (bg as int) < post.caps@.len(), None => false }
                    &&& match blk.key { Some(bk) => post.valid_key(bk.spec_view()) && blk.val@ =~= key_content(bk.spec_view(), bs as nat), None => false }
                }
            }
        } by {
            if exists|c: int, idx: int|
                0 <= c < nc && 0 <= idx < ni
                && spec_pick_need(pre, r as int, from, top, c, idx)
                && post.reqs@[r as int].tab@[c]@[idx] == Some(b as usize)
            {
                let (c, idx) = choose|c: int, idx: int|
                    0 <= c < nc && 0 <= idx < ni
                    && spec_pick_need(pre, r as int, from, top, c, idx)
                    && post.reqs@[r as int].tab@[c]@[idx] == Some(b as usize);
                assert(pre.blocks@[b].state == BlockState::Free);
            } else {
                assert(post.blocks@[b] == pre.blocks@[b]);
                if pre.blocks@[b].state == BlockState::Shared {
                    let bk = pre.blocks@[b].key.unwrap();
                    assert(pre.valid_key(bk.spec_view()));
                }
            }
        };
    };

    let s_new = post.reqs@[r as int].steps@[old_req.steps@.len() as int];
    assert(post.reqs@[r as int].steps@ =~= old_req.steps@.push(s_new));
    lemma_sum_bounds_push(old_req.steps@, s_new);
    assert(spec_upper(post.reqs@[r as int]) == top);

    assert(post.req_inv()) by {
        assert forall|rr: int| 0 <= rr < post.reqs@.len() && (#[trigger] post.reqs@[rr]).state == RequestState::Running implies {
            let req = post.reqs@[rr];
            &&& (req.n as int) < req.rec@.len()
            &&& (req.n as int) < post.max_len as int
            &&& req.steps@.len() <= post.max_in_flight as nat
            &&& spec_upper(req) <= post.max_len as int
            &&& forall|c: int| 0 <= c < nc && post.decls@[c].kind == Kind::Append ==> {
                &&& req.live@[c].is_none()
                &&& forall|idx: int| 0 <= idx < ni ==>
                    match #[trigger] req.tab@[c]@[idx] {
                        Some(b) => {
                            &&& (b as int) < nb
                            &&& post.blocks@[b as int].state != BlockState::Free
                            &&& post.blocks@[b as int].group == Some(req.group)
                            &&& idx * bs < spec_upper(req)
                            &&& ((idx + 1) * bs > req.n as int ==> post.blocks@[b as int].state == BlockState::Private)
                        }
                        None => true,
                    }
            }
            &&& forall|c: int| 0 <= c < nc && post.decls@[c].kind == Kind::Overwrite ==> {
                &&& match req.live@[c] {
                    Some(lb) => (lb as int) < nb && post.blocks@[lb as int].state == BlockState::Private
                        && post.blocks@[lb as int].group == Some(req.group),
                    None => false,
                }
                &&& forall|idx: int| 0 <= idx < ni ==>
                    match #[trigger] req.tab@[c]@[idx] {
                        Some(b) => (b as int) < nb && post.blocks@[b as int].state == BlockState::Shared
                            && post.blocks@[b as int].group == Some(req.group),
                        None => true,
                    }
            }
        } by {
            if rr == r as int {
                assert forall|c: int, idx: int| 0 <= c < nc && post.decls@[c].kind == Kind::Append && 0 <= idx < ni implies
                    match #[trigger] post.reqs@[rr].tab@[c]@[idx] {
                        Some(b) => (b as int) < nb && post.blocks@[b as int].state != BlockState::Free
                            && post.blocks@[b as int].group == Some(g)
                            && idx * bs < top
                            && ((idx + 1) * bs > base ==> post.blocks@[b as int].state == BlockState::Private),
                        None => true,
                    }
                by {
                    if !spec_pick_need(pre, r as int, from, top, c, idx) {
                        if let Some(b) = post.reqs@[rr].tab@[c]@[idx] {
                            assert(pre.reqs@[rr].tab@[c]@[idx] == Some(b));
                            assert(idx * bs < from);
                            assert(pre.blocks@[b as int].state != BlockState::Free);
                            assert(post.blocks@[b as int] == pre.blocks@[b as int]);
                        }
                    }
                };
            } else {
                assert(post.reqs@[rr] == pre.reqs@[rr]);
            }
        };
    };
    lemma_same_rec_recorded(pre, post);
}

#[verifier::rlimit(30)]
proof fn lemma_spec_pick_step(pre: Contexts, post: Contexts, r: usize, bound: usize)
    requires
        spec_inv(pre),
        spec_pick(pre, post, r, bound),
    ensures
        post.step_inv(),
{
    lemma_spec_pick_nonfree_unchanged(pre, post, r, bound);
    reveal(spec_pick);
    reveal(Contexts::step_inv);
    let nc = pre.decls@.len() as int;
    let ni = pre.num_indices as int;
    let bs = pre.block_size as int;
    let nb = pre.blocks@.len() as int;
    let old_req = pre.reqs@[r as int];
    let old_len = old_req.steps@.len() as int;
    let base = old_req.n as int;
    let from = spec_upper(old_req);
    let top = from + (bound as int);
    assert(post.spec_reqs() == post.reqs@);
    assert(post.spec_blocks() == post.blocks@);

    let s_new = post.reqs@[r as int].steps@[old_len];
    assert(post.reqs@[r as int].steps@ =~= old_req.steps@.push(s_new));
    lemma_sum_bounds_push(old_req.steps@, s_new);
    assert(spec_upper(post.reqs@[r as int]) == top);

    assert forall|rr: int| 0 <= rr < post.reqs@.len() && (#[trigger] post.reqs@[rr]).state == RequestState::Running implies {
        let req = post.reqs@[rr];
        &&& forall|c: int, k: int|
            0 <= c < nc && post.decls@[c].kind == Kind::Append && 0 <= k < ni
            && step_index(k, req.n as int, spec_upper(req), bs) ==>
            match #[trigger] req.tab@[c]@[k] {
                Some(b) => (b as int) < nb && post.blocks@[b as int].state == BlockState::Private,
                None => false,
            }
        &&& forall|i: int, j: int|
            0 <= j < i < req.steps@.len() && req.steps@[i].forwarded ==> req.steps@[j].forwarded
        &&& forall|j: int| 0 <= j < req.steps@.len() ==> {
            let s = #[trigger] req.steps@[j];
            let step_top_bound = req.n as int + spec_sum_bounds(req.steps@.subrange(0, j + 1)) as int;
            &&& 1 <= s.bound <= post.max_bound
            &&& s.blocks@.len() == nc
            &&& forall|c: int| 0 <= c < nc ==> (#[trigger] s.blocks@[c])@.len() == ni
            &&& forall|c: int, k: int|
                0 <= c < nc && post.decls@[c].kind == Kind::Append && 0 <= k < ni
                && step_index(k, req.n as int, step_top_bound, bs) ==>
                (#[trigger] s.blocks@[c]@[k]) == req.tab@[c]@[k]
            &&& s.forwarded ==> {
                let prev_n = if j == 0 { req.n as int } else { req.steps@[j - 1].committed_pos as int };
                let prev_rec = if j == 0 { req.rec@ } else { req.steps@[j - 1].out@ };
                &&& s.base as int == prev_n
                &&& s.top as int == s.base as int + s.bound as int
                &&& s.base < s.committed_pos
                &&& s.committed_pos <= s.top
                &&& s.inputs@.len() == s.top as int
                &&& s.out@.len() >= prev_rec.len()
                &&& (s.committed_pos as int) < s.out@.len()
                &&& s.out@.subrange(0, prev_rec.len() as int) =~= prev_rec
                &&& s.out@.subrange(0, s.committed_pos as int) =~= s.inputs@.subrange(0, s.committed_pos as int)
            }
        }
    } by {
        if rr == r as int {
            let req = post.reqs@[rr];
            assert forall|c: int, idx: int|
                0 <= c < nc && post.decls@[c].kind == Kind::Append && 0 <= idx < ni
                && step_index(idx, base, top, bs)
            implies match #[trigger] req.tab@[c]@[idx] {
                Some(b) => (b as int) < nb && post.blocks@[b as int].state == BlockState::Private,
                None => false,
            } by {
                if idx * bs < from {
                    assert(step_index(idx, base, from, bs));
                    let b = old_req.tab@[c]@[idx].unwrap();
                    assert(pre.blocks@[b as int].state == BlockState::Private);
                    assert(!spec_pick_need(pre, r as int, from, top, c, idx));
                    assert(post.blocks@[b as int] == pre.blocks@[b as int]);
                } else {
                    assert((idx + 1) * bs > idx * bs) by (nonlinear_arith) requires bs >= 1;
                    assert(step_index(idx, from, top, bs));
                    if old_req.tab@[c]@[idx].is_none() {
                        assert(spec_pick_need(pre, r as int, from, top, c, idx));
                    } else {
                        let b = old_req.tab@[c]@[idx].unwrap();
                        assert((idx + 1) * bs > base);
                        assert(pre.blocks@[b as int].state == BlockState::Private);
                        assert(post.blocks@[b as int] == pre.blocks@[b as int]);
                    }
                }
            };
            assert forall|i: int, j: int|
                0 <= j < i < req.steps@.len() && req.steps@[i].forwarded
            implies req.steps@[j].forwarded by {
                assert(i < old_len);
                assert(old_req.steps@[i].forwarded);
                assert(old_req.steps@[j].forwarded);
            };
            assert forall|j: int| 0 <= j < req.steps@.len() implies {
                let s = #[trigger] req.steps@[j];
                let step_top_bound = base + spec_sum_bounds(req.steps@.subrange(0, j + 1)) as int;
                &&& 1 <= s.bound <= post.max_bound
                &&& s.blocks@.len() == nc
                &&& forall|c: int| 0 <= c < nc ==> (#[trigger] s.blocks@[c])@.len() == ni
                &&& forall|c: int, k: int|
                    0 <= c < nc && post.decls@[c].kind == Kind::Append && 0 <= k < ni
                    && step_index(k, base, step_top_bound, bs) ==>
                    (#[trigger] s.blocks@[c]@[k]) == req.tab@[c]@[k]
                &&& s.forwarded ==> {
                    let prev_n = if j == 0 { base } else { req.steps@[j - 1].committed_pos as int };
                    let prev_rec = if j == 0 { req.rec@ } else { req.steps@[j - 1].out@ };
                    &&& s.base as int == prev_n
                    &&& s.top as int == s.base as int + s.bound as int
                    &&& s.base < s.committed_pos
                    &&& s.committed_pos <= s.top
                    &&& s.inputs@.len() == s.top as int
                    &&& s.out@.len() >= prev_rec.len()
                    &&& (s.committed_pos as int) < s.out@.len()
                    &&& s.out@.subrange(0, prev_rec.len() as int) =~= prev_rec
                    &&& s.out@.subrange(0, s.committed_pos as int) =~= s.inputs@.subrange(0, s.committed_pos as int)
                }
            } by {
                if j < old_len {
                    assert(req.steps@.subrange(0, j + 1) =~= old_req.steps@.subrange(0, j + 1));
                    lemma_sum_bounds_subrange_mono(old_req.steps@, j + 1, old_len);
                    assert(old_req.steps@.subrange(0, old_len) =~= old_req.steps@);
                    let step_top_bound = base + spec_sum_bounds(old_req.steps@.subrange(0, j + 1)) as int;
                    assert(step_top_bound <= from);
                    assert forall|c: int, k: int|
                        0 <= c < nc && post.decls@[c].kind == Kind::Append && 0 <= k < ni
                        && step_index(k, base, step_top_bound, bs)
                    implies (#[trigger] req.steps@[j].blocks@[c]@[k]) == req.tab@[c]@[k] by {
                        assert(step_index(k, base, from, bs));
                        assert(old_req.tab@[c]@[k].is_some());
                        assert(!spec_pick_need(pre, r as int, from, top, c, k));
                        assert(req.tab@[c]@[k] == old_req.tab@[c]@[k]);
                    };
                } else {
                    assert(j == old_len);
                    assert(!s_new.forwarded);
                    assert forall|c: int, k: int|
                        0 <= c < nc && post.decls@[c].kind == Kind::Append && 0 <= k < ni
                    implies (#[trigger] s_new.blocks@[c]@[k]) == req.tab@[c]@[k] by {
                        assert(s_new.blocks@[c]@ =~= req.tab@[c]@);
                    };
                }
            };
        } else {
            assert(post.reqs@[rr] == pre.reqs@[rr]);
            let req = post.reqs@[rr];
            assert forall|c: int, idx: int|
                0 <= c < nc && post.decls@[c].kind == Kind::Append && 0 <= idx < ni
                && step_index(idx, req.n as int, spec_upper(req), bs)
            implies match #[trigger] req.tab@[c]@[idx] {
                Some(b) => (b as int) < nb && post.blocks@[b as int].state == BlockState::Private,
                None => false,
            } by {
                let b = pre.reqs@[rr].tab@[c]@[idx].unwrap();
                assert(pre.blocks@[b as int].state == BlockState::Private);
                assert(post.blocks@[b as int] == pre.blocks@[b as int]);
            };
        }
    };
}

#[verifier::spinoff_prover]
#[verifier::rlimit(60)]
proof fn lemma_spec_pick_content(pre: Contexts, post: Contexts, r: usize, bound: usize)
    requires
        spec_inv(pre),
        spec_pick(pre, post, r, bound),
    ensures
        post.content_inv(),
{
    lemma_spec_pick_nonfree_unchanged(pre, post, r, bound);
    reveal(spec_pick);
    reveal(Contexts::content_inv);
    reveal(Contexts::step_inv);
    let nc = pre.decls@.len() as int;
    let ni = pre.num_indices as int;
    let bs = pre.block_size as int;
    let nb = pre.blocks@.len() as int;
    let old_req = pre.reqs@[r as int];
    let old_len = old_req.steps@.len() as int;
    let base = old_req.n as int;
    let from = spec_upper(old_req);
    let top = from + (bound as int);
    assert(post.spec_reqs() == post.reqs@);
    assert(post.spec_blocks() == post.blocks@);

    let s_new = post.reqs@[r as int].steps@[old_len];
    assert(post.reqs@[r as int].steps@ =~= old_req.steps@.push(s_new));
    lemma_ran_count_props(old_req.steps@);
    lemma_ran_count_push_unfwd(old_req.steps@, s_new);
    let rc = spec_ran_count(old_req.steps@) as int;
    assert(rc <= old_len);
    if rc > 0 {
        assert(post.reqs@[r as int].steps@[rc - 1] == old_req.steps@[rc - 1]);
    }
    assert(spec_dev_n(post.reqs@[r as int]) == spec_dev_n(old_req));
    assert(spec_dev_rec(post.reqs@[r as int]) == spec_dev_rec(old_req));

    assert forall|rr: int| 0 <= rr < post.reqs@.len() && (#[trigger] post.reqs@[rr]).state == RequestState::Running implies {
        let req = post.reqs@[rr];
        let dn = spec_dev_n(req);
        let drec = spec_dev_rec(req);
        &&& forall|c: int, i: int|
            0 <= c < nc && post.decls@[c].kind == Kind::Append && 0 <= i < dn ==>
            match #[trigger] req.tab@[c]@[block_of(i, bs)] {
                Some(b) => post.blocks@[b as int].val@[slot_of(i, bs)]
                    == Some(pos_content(post.ver as nat, c as nat, post.decls@[c].by_content, drec, i)),
                None => true,
            }
        &&& forall|c: int|
            0 <= c < nc && post.decls@[c].kind == Kind::Overwrite ==>
            match req.live@[c] {
                Some(lb) =>
                    post.blocks@[lb as int].val@[0] == Some(state_at(post.ver as nat, c as nat, drec, dn)),
                None => false,
            }
    } by {
        lemma_step_chain_bounds(pre.reqs@[rr], pre.max_len as int);
        let dn = spec_dev_n(post.reqs@[rr]);
        let drec = spec_dev_rec(post.reqs@[rr]);
        assert forall|c: int, i: int|
            0 <= c < nc && post.decls@[c].kind == Kind::Append && 0 <= i < dn
        implies match #[trigger] post.reqs@[rr].tab@[c]@[block_of(i, bs)] {
            Some(b) => post.blocks@[b as int].val@[slot_of(i, bs)]
                == Some(pos_content(post.ver as nat, c as nat, post.decls@[c].by_content, drec, i)),
            None => true,
        } by {
            lemma_div_mod_bounds(i, bs, post.max_len as int, ni);
            let idx = block_of(i, bs);
            if rr == r as int {
                if let Some(b) = post.reqs@[rr].tab@[c]@[idx] {
                    assert(!spec_pick_need(pre, r as int, from, top, c, idx)) by {
                        if spec_pick_need(pre, r as int, from, top, c, idx) {
                            assert(idx * bs <= i < dn);
                            assert(dn <= from);
                            assert((idx + 1) * bs > from);
                            if from > base {
                                assert(step_index(idx, base, from, bs));
                                assert(old_req.tab@[c]@[idx].is_some());
                            } else {
                                assert(dn == base);
                                reveal(Contexts::retained_inv);
                                let last_i = base - 1;
                                assert(0 <= last_i < base);
                                lemma_div_mod_bounds(last_i, bs, pre.max_len as int, ni);
                                lemma_fundamental_div_mod(last_i, bs);
                                assert(block_of(last_i, bs) == idx) by (nonlinear_arith)
                                    requires bs >= 1, idx * bs <= i < base, (idx + 1) * bs > base,
                                        last_i == base - 1, last_i == (last_i / bs) * bs + (last_i % bs),
                                        0 <= last_i % bs < bs;
                                assert(reads_pos(pre.decls@[c].window as nat, base as nat, last_i as nat));
                                assert(old_req.tab@[c]@[idx].is_some());
                            }
                        }
                    };
                    assert(old_req.tab@[c]@[idx] == Some(b));
                    assert((b as int) < nb);
                    assert(pre.blocks@[b as int].state != BlockState::Free);
                    assert(post.blocks@[b as int] == pre.blocks@[b as int]);
                }
            } else {
                assert(post.reqs@[rr] == pre.reqs@[rr]);
                if let Some(b) = post.reqs@[rr].tab@[c]@[idx] {
                    assert((b as int) < nb);
                    assert(pre.blocks@[b as int].state != BlockState::Free);
                    assert(post.blocks@[b as int] == pre.blocks@[b as int]);
                }
            }
        };
        assert forall|c: int| 0 <= c < nc && post.decls@[c].kind == Kind::Overwrite implies {
            let lb = post.reqs@[rr].live@[c].unwrap();
            post.blocks@[lb as int] == pre.blocks@[lb as int]
        } by {
            if rr != r as int {
                assert(post.reqs@[rr] == pre.reqs@[rr]);
            }
            let lb = post.reqs@[rr].live@[c].unwrap();
            assert((lb as int) < nb);
            assert(pre.blocks@[lb as int].state == BlockState::Private);
            assert(post.blocks@[lb as int] == pre.blocks@[lb as int]);
        };
    };
}

#[verifier::spinoff_prover]
proof fn lemma_spec_pick_retained_priv(pre: Contexts, post: Contexts, r: usize, bound: usize)
    requires
        spec_inv(pre),
        spec_pick(pre, post, r, bound),
    ensures
        post.retained_inv(),
        post.priv_unique(),
{
    lemma_spec_pick_nonfree_unchanged(pre, post, r, bound);
    reveal(spec_pick);
    let nc = pre.decls@.len() as int;
    let ni = pre.num_indices as int;
    let bs = pre.block_size as int;
    let nb = pre.blocks@.len() as int;
    let base = pre.reqs@[r as int].n as int;
    let from = spec_upper(pre.reqs@[r as int]);
    let top = from + (bound as int);

    assert(post.retained_inv()) by {
        reveal(Contexts::retained_inv);
        assert forall|c: int, i: int|
            0 <= c < nc && post.decls@[c].kind == Kind::Append && 0 <= i < base
            && reads_pos(post.decls@[c].window as nat, base as nat, i as nat)
        implies (#[trigger] post.reqs@[r as int].tab@[c]@[block_of(i, bs)]).is_some() by {
            lemma_div_mod_bounds(i, bs, post.max_len as int, ni);
            let idx = block_of(i, bs);
            assert(pre.reqs@[r as int].tab@[c]@[idx].is_some());
            assert(!spec_pick_need(pre, r as int, from, top, c, idx));
        };
    };

    assert(post.priv_unique()) by {
        reveal(Contexts::priv_unique);
        pre.lemma_wf_implies_isolated();
        assert forall|rr: int, bb: int| 0 <= rr < post.reqs@.len() && rr != r as int && 0 <= bb < nb
            implies post.spec_holds(rr, bb) == pre.spec_holds(rr, bb)
        by {
            assert(post.reqs@[rr] == pre.reqs@[rr]);
            assert(post.spec_holds_tab(rr, bb) == pre.spec_holds_tab(rr, bb));
            assert(post.spec_holds_live(rr, bb) == pre.spec_holds_live(rr, bb));
        };
        assert forall|bb: int| 0 <= bb < nb && post.spec_holds(r as int, bb)
            implies pre.spec_holds(r as int, bb) || pre.blocks@[bb].state == BlockState::Free
        by {
            if post.spec_holds_live(r as int, bb) {
                assert(pre.spec_holds_live(r as int, bb));
            } else {
                let (c, idx) = choose|c: int, idx: int| 0 <= c < nc && 0 <= idx < ni
                    && post.reqs@[r as int].tab@[c]@[idx] == Some(bb as usize);
                if spec_pick_need(pre, r as int, from, top, c, idx) {
                    assert(pre.blocks@[bb].state == BlockState::Free);
                } else {
                    assert(pre.spec_holds_tab(r as int, bb));
                }
            }
        };
        assert forall|r1: int, r2: int, bb: int|
            0 <= r1 < post.reqs@.len() && 0 <= r2 < post.reqs@.len() && 0 <= bb < nb
            && post.blocks@[bb].state == BlockState::Private
            && #[trigger] post.spec_holds(r1, bb) && #[trigger] post.spec_holds(r2, bb)
        implies r1 == r2 by {
            if r1 != r2 {
                if pre.blocks@[bb].state == BlockState::Free {
                    assert(r1 == r as int || r2 == r as int);
                    let other = if r1 == r as int { r2 } else { r1 };
                    assert(pre.spec_holds(other, bb));
                } else {
                    assert(pre.blocks@[bb].state == BlockState::Private);
                    assert(pre.spec_holds(r1, bb));
                    assert(pre.spec_holds(r2, bb));
                }
            }
        };
        assert forall|c1: int, c2: int, k1: int, k2: int|
            0 <= c1 < nc && 0 <= c2 < nc && 0 <= k1 < ni && 0 <= k2 < ni
        implies match #[trigger] post.reqs@[r as int].tab@[c1]@[k1] {
            Some(b) => (#[trigger] post.reqs@[r as int].tab@[c2]@[k2] == Some(b)
                && (b as int) < nb && post.blocks@[b as int].state == BlockState::Private)
                ==> (c1 == c2 && k1 == k2),
            None => true,
        } by {
            if let Some(b) = post.reqs@[r as int].tab@[c1]@[k1] {
                if post.reqs@[r as int].tab@[c2]@[k2] == Some(b)
                    && post.blocks@[b as int].state == BlockState::Private
                    && (c1 != c2 || k1 != k2)
                {
                    let n1 = spec_pick_need(pre, r as int, from, top, c1, k1);
                    let n2 = spec_pick_need(pre, r as int, from, top, c2, k2);
                    if n1 && !n2 {
                        assert(pre.blocks@[b as int].state == BlockState::Free);
                        assert(pre.reqs@[r as int].tab@[c2]@[k2] == Some(b));
                        assert(pre.spec_holds_tab(r as int, b as int));
                    } else if !n1 && n2 {
                        assert(pre.blocks@[b as int].state == BlockState::Free);
                        assert(pre.reqs@[r as int].tab@[c1]@[k1] == Some(b));
                        assert(pre.spec_holds_tab(r as int, b as int));
                    } else if !n1 && !n2 {
                        assert(pre.blocks@[b as int].state == BlockState::Private);
                    }
                }
            }
        };
        assert forall|c1: int, c2: int, idx: int|
            0 <= c1 < nc && 0 <= c2 < nc && 0 <= idx < ni
        implies match #[trigger] post.reqs@[r as int].live@[c1] {
            Some(lb) => #[trigger] post.reqs@[r as int].tab@[c2]@[idx] != Some(lb),
            None => true,
        } by {
            if let Some(lb) = post.reqs@[r as int].live@[c1] {
                assert(pre.spec_holds_live(r as int, lb as int));
                assert(pre.blocks@[lb as int].state != BlockState::Free);
                if spec_pick_need(pre, r as int, from, top, c2, idx) {
                    let b = post.reqs@[r as int].tab@[c2]@[idx].unwrap();
                    assert(pre.blocks@[b as int].state == BlockState::Free);
                }
            }
        };
    };
}

proof fn lemma_spec_pick_preserves_inv(pre: Contexts, post: Contexts, r: usize, bound: usize)
    requires
        spec_inv(pre),
        spec_pick(pre, post, r, bound),
    ensures
        spec_inv(post),
        spec_handoff_keeps(pre, post),
        spec_fault_keeps(pre, post),
        spec_recorded(pre, post),
{
    lemma_spec_pick_core(pre, post, r, bound);
    lemma_spec_pick_step(pre, post, r, bound);
    lemma_spec_pick_content(pre, post, r, bound);
    lemma_spec_pick_retained_priv(pre, post, r, bound);
    lemma_spec_pick_not_fault(pre, post, r, bound);
}

// ---------------------------------------------------------------------------
// Forward
// ---------------------------------------------------------------------------

proof fn lemma_spec_forward_not_fault(
    pre: Contexts,
    post: Contexts,
    r: usize,
    tokens: Seq<Token>,
)
    requires
        spec_forward(pre, post, r, tokens),
    ensures
        !spec_fault(pre, post),
{
    reveal(spec_forward);
    reveal(spec_fault);
    if spec_fault(pre, post) {
        assert(spec_fault_lost(pre, r as int));
        assert(post.reqs@[r as int].steps@.len() == 0);
    }
}

#[verifier::spinoff_prover]
#[verifier::rlimit(40)]
proof fn lemma_spec_forward_range_bounds(
    pre: Contexts,
    post: Contexts,
    r: usize,
    tokens: Seq<Token>,
)
    requires
        spec_inv(pre),
        spec_forward(pre, post, r, tokens),
    ensures
        ({
            let old_req = pre.reqs@[r as int];
            let post_req = post.reqs@[r as int];
            let rc = spec_ran_count(old_req.steps@) as int;
            let s = old_req.steps@[rc];
            let s2 = post_req.steps@[rc];
            let base = spec_dev_n(old_req);
            let top = base + (s.bound as int);
            let dev = spec_dev_rec(old_req);
            let l = dev.len() as int;
            let m: int = if top < l { top } else { l + (tokens.len() as int) - 1 };
            let out: Seq<Token> = if top < l { dev } else { dev + tokens };
            let step_top_rc = old_req.n as int + spec_sum_bounds(old_req.steps@.subrange(0, rc + 1)) as int;
            &&& 0 <= rc < old_req.steps@.len()
            &&& old_req.n as int <= base
            &&& base < l
            &&& base < m
            &&& m <= top
            &&& top <= step_top_rc
            &&& step_top_rc <= spec_upper(old_req)
            &&& spec_upper(old_req) <= pre.max_len as int
            &&& m < out.len()
            &&& out.len() >= dev.len()
            &&& out.subrange(0, dev.len() as int) =~= dev
            &&& post_req.steps@ =~= old_req.steps@.update(rc, s2)
            &&& spec_sum_bounds(post_req.steps@) == spec_sum_bounds(old_req.steps@)
            &&& spec_upper(post_req) == spec_upper(old_req)
            &&& spec_ran_count(post_req.steps@) == (rc + 1) as nat
            &&& spec_dev_n(post_req) == m
            &&& spec_dev_rec(post_req) =~= out
            &&& (forall|i: int, j: int|
                0 <= j < i < post_req.steps@.len() && post_req.steps@[i].forwarded ==>
                    post_req.steps@[j].forwarded)
        }),
{
    reveal(spec_forward);
    reveal(Contexts::step_inv);
    let old_req = pre.reqs@[r as int];
    let post_req = post.reqs@[r as int];
    let rc = spec_ran_count(old_req.steps@) as int;
    let s = old_req.steps@[rc];
    let s2 = post_req.steps@[rc];
    let base = spec_dev_n(old_req);
    let top = base + (s.bound as int);
    let dev = spec_dev_rec(old_req);
    let l = dev.len() as int;
    let m: int = if top < l { top } else { l + (tokens.len() as int) - 1 };
    let out: Seq<Token> = if top < l { dev } else { dev + tokens };

    lemma_step_chain_bounds(old_req, pre.max_len as int);
    lemma_ran_count_props(old_req.steps@);
    let sub_rc1 = old_req.steps@.subrange(0, rc + 1);
    assert(sub_rc1.drop_last() =~= old_req.steps@.subrange(0, rc));
    assert(sub_rc1.last() == s);
    if rc == 0 {
        assert(old_req.steps@.subrange(0, 0) =~= Seq::empty());
        assert(base == old_req.n as int);
    } else {
        assert(base == old_req.steps@[rc - 1].committed_pos as int);
        assert(base <= old_req.n as int + spec_sum_bounds(old_req.steps@.subrange(0, rc)) as int);
    }
    assert(top <= old_req.n as int + spec_sum_bounds(sub_rc1) as int);
    lemma_sum_bounds_subrange_mono(old_req.steps@, rc + 1, old_req.steps@.len() as int);
    assert(old_req.steps@.subrange(0, old_req.steps@.len() as int) =~= old_req.steps@);

    assert(post_req.steps@ =~= old_req.steps@.update(rc, s2));
    lemma_sum_bounds_update(old_req.steps@, rc, s2);
    lemma_ran_count_update_fwd(old_req.steps@, rc, s2);
    assert(out.subrange(0, dev.len() as int) =~= dev);
}

proof fn lemma_spec_forward_only_r_priv(
    pre: Contexts,
    post: Contexts,
    r: usize,
    tokens: Seq<Token>,
)
    requires
        spec_inv(pre),
        spec_forward(pre, post, r, tokens),
    ensures
        forall|b: int| 0 <= b < pre.blocks@.len()
            && !(pre.blocks@[b].state == BlockState::Private && pre.spec_holds(r as int, b)) ==>
            (#[trigger] post.blocks@[b]).val@ =~= pre.blocks@[b].val@,
{
    lemma_spec_forward_range_bounds(pre, post, r, tokens);
    reveal(spec_forward);
    reveal(Contexts::step_inv);
    let nc = pre.decls@.len() as int;
    let ni = pre.num_indices as int;
    let bs = pre.block_size as int;
    let nb = pre.blocks@.len() as int;
    let old_req = pre.reqs@[r as int];
    let rc = spec_ran_count(old_req.steps@) as int;
    let s = old_req.steps@[rc];
    let base = spec_dev_n(old_req);
    let top = base + (s.bound as int);
    let step_top_rc = old_req.n as int + spec_sum_bounds(old_req.steps@.subrange(0, rc + 1)) as int;

    assert forall|b: int| 0 <= b < nb
        && !(pre.blocks@[b].state == BlockState::Private && pre.spec_holds(r as int, b))
    implies (#[trigger] post.blocks@[b]).val@ =~= pre.blocks@[b].val@ by {
        assert forall|j: int| 0 <= j < bs implies post.blocks@[b].val@[j] == pre.blocks@[b].val@[j] by {
            assert(!(exists|c: int, k: int|
                0 <= c < nc && pre.decls@[c].kind == Kind::Append && 0 <= k < ni
                && s.blocks@[c]@[k] == Some(b as usize)
                && base <= k * bs + j < top)) by {
                if exists|c: int, k: int|
                    0 <= c < nc && pre.decls@[c].kind == Kind::Append && 0 <= k < ni
                    && s.blocks@[c]@[k] == Some(b as usize)
                    && base <= k * bs + j < top
                {
                    let (c, k) = choose|c: int, k: int|
                        0 <= c < nc && pre.decls@[c].kind == Kind::Append && 0 <= k < ni
                        && s.blocks@[c]@[k] == Some(b as usize)
                        && base <= k * bs + j < top;
                    assert(step_index(k, old_req.n as int, step_top_rc, bs)) by (nonlinear_arith)
                        requires bs >= 1, 0 <= j < bs, old_req.n as int <= base,
                            base <= k * bs + j < top, top <= step_top_rc;
                    assert(step_index(k, old_req.n as int, spec_upper(old_req), bs));
                    assert(old_req.tab@[c]@[k] == Some(b as usize));
                    assert(pre.blocks@[b].state == BlockState::Private);
                    assert(pre.spec_holds_tab(r as int, b));
                }
            };
            assert(!(j == 0 && exists|c: int|
                0 <= c < nc && pre.decls@[c].kind == Kind::Overwrite
                && old_req.live@[c] == Some(b as usize))) by {
                if j == 0 && exists|c: int|
                    0 <= c < nc && pre.decls@[c].kind == Kind::Overwrite
                    && old_req.live@[c] == Some(b as usize)
                {
                    let c = choose|c: int|
                        0 <= c < nc && pre.decls@[c].kind == Kind::Overwrite
                        && old_req.live@[c] == Some(b as usize);
                    assert(pre.spec_holds_live(r as int, b));
                }
            };
        };
    };
}

proof fn lemma_spec_forward_core(
    pre: Contexts,
    post: Contexts,
    r: usize,
    tokens: Seq<Token>,
)
    requires
        spec_inv(pre),
        spec_forward(pre, post, r, tokens),
    ensures
        post.state_config_wf(),
        post.block_inv(),
        post.count_inv(),
        post.req_inv(),
        spec_handoff_keeps(pre, post),
        spec_recorded(pre, post),
{
    lemma_spec_forward_range_bounds(pre, post, r, tokens);
    lemma_spec_forward_only_r_priv(pre, post, r, tokens);
    reveal(spec_forward);
    let nc = pre.decls@.len() as int;
    let ni = pre.num_indices as int;
    let nb = pre.blocks@.len() as int;

    assert(post.state_config_wf()) by {
        assert(post.spec_reqs() == post.reqs@);
        assert(pre.spec_reqs() == pre.reqs@);
        assert forall|c: int| 0 <= c < nc implies (#[trigger] post.reqs@[r as int].tab@[c])@.len() == ni by {
            assert(post.spec_reqs()[r as int].tab@[c]@.len() == ni);
        };
    };
    assert(post.count_inv()) by {
        assert(post.free_set() =~= pre.free_set());
        assert forall|g: int| 0 <= g < post.caps@.len() implies
            post.group_used_set(g) =~= pre.group_used_set(g)
        by {};
    };
    assert(post.block_inv()) by {
        assert forall|b: int| 0 <= b < nb && pre.blocks@[b].state != BlockState::Private implies
            post.blocks@[b].val@ =~= pre.blocks@[b].val@
        by {};
        assert forall|b: int| 0 <= b < nb && post.blocks@[b].state == BlockState::Shared implies
            post.valid_key(post.blocks@[b].key.unwrap().spec_view())
        by {
            assert(pre.valid_key(pre.blocks@[b].key.unwrap().spec_view()));
        };
    };
    assert(post.req_inv()) by {
        assert(post.spec_reqs() == post.reqs@);
        assert(pre.spec_reqs() == pre.reqs@);
        assert forall|c: int, k: int| 0 <= c < nc && 0 <= k < ni implies
            post.reqs@[r as int].tab@[c]@[k] == pre.reqs@[r as int].tab@[c]@[k]
        by {
            assert(post.spec_reqs()[r as int].tab@[c]@ =~= pre.spec_reqs()[r as int].tab@[c]@);
        };
    };
    lemma_same_rec_recorded(pre, post);
}

#[verifier::spinoff_prover]
#[verifier::rlimit(30)]
proof fn lemma_spec_forward_step(
    pre: Contexts,
    post: Contexts,
    r: usize,
    tokens: Seq<Token>,
)
    requires
        spec_inv(pre),
        spec_forward(pre, post, r, tokens),
    ensures
        post.step_inv(),
{
    lemma_spec_forward_range_bounds(pre, post, r, tokens);
    reveal(spec_forward);
    reveal(Contexts::step_inv);
    let nc = pre.decls@.len() as int;
    let ni = pre.num_indices as int;
    let bs = pre.block_size as int;
    let nb = pre.blocks@.len() as int;
    let old_req = pre.reqs@[r as int];
    let post_req = post.reqs@[r as int];
    let rc = spec_ran_count(old_req.steps@) as int;
    let s = old_req.steps@[rc];
    let s2 = post_req.steps@[rc];
    assert(post.spec_reqs() == post.reqs@);
    assert(pre.spec_reqs() == pre.reqs@);
    assert(post.spec_blocks() == post.blocks@);

    assert forall|c: int| 0 <= c < nc implies {
        &&& (#[trigger] post_req.tab@[c])@.len() == ni
        &&& (#[trigger] s2.blocks@[c])@.len() == ni
        &&& post_req.tab@[c]@ =~= old_req.tab@[c]@
        &&& s2.blocks@[c]@ =~= s.blocks@[c]@
    } by {
        assert(post.spec_reqs()[r as int].tab@[c]@ =~= pre.spec_reqs()[r as int].tab@[c]@);
        assert(s2.blocks@[c]@ =~= s.blocks@[c]@);
    };

    assert forall|j: int| 0 <= j < post_req.steps@.len() implies {
        let st = #[trigger] post_req.steps@[j];
        let step_top_bound = post_req.n as int + spec_sum_bounds(post_req.steps@.subrange(0, j + 1)) as int;
        &&& 1 <= st.bound <= post.max_bound
        &&& st.blocks@.len() == nc
        &&& forall|c: int| 0 <= c < nc ==> (#[trigger] st.blocks@[c])@.len() == ni
        &&& forall|c: int, k: int|
            0 <= c < nc && post.decls@[c].kind == Kind::Append && 0 <= k < ni
            && step_index(k, post_req.n as int, step_top_bound, bs) ==>
            (#[trigger] st.blocks@[c]@[k]) == post_req.tab@[c]@[k]
        &&& st.forwarded ==> {
            let prev_n = if j == 0 { post_req.n as int } else { post_req.steps@[j - 1].committed_pos as int };
            let prev_rec = if j == 0 { post_req.rec@ } else { post_req.steps@[j - 1].out@ };
            &&& st.base as int == prev_n
            &&& st.top as int == st.base as int + st.bound as int
            &&& st.base < st.committed_pos
            &&& st.committed_pos <= st.top
            &&& st.inputs@.len() == st.top as int
            &&& st.out@.len() >= prev_rec.len()
            &&& (st.committed_pos as int) < st.out@.len()
            &&& st.out@.subrange(0, prev_rec.len() as int) =~= prev_rec
            &&& st.out@.subrange(0, st.committed_pos as int) =~= st.inputs@.subrange(0, st.committed_pos as int)
        }
    } by {
        let st = post_req.steps@[j];
        lemma_sum_bounds_subrange_update(old_req.steps@, rc, s2, j + 1);
        lemma_ran_count_props(old_req.steps@);
        if j == rc {
            assert(st == s2);
            assert forall|c: int, k: int|
                0 <= c < nc && post.decls@[c].kind == Kind::Append && 0 <= k < ni
                && step_index(k, post_req.n as int, post_req.n as int + spec_sum_bounds(post_req.steps@.subrange(0, j + 1)) as int, bs)
            implies (#[trigger] s2.blocks@[c]@[k]) == post_req.tab@[c]@[k] by {
                assert(s2.blocks@[c]@[k] == s.blocks@[c]@[k]);
                assert(s.blocks@[c]@[k] == old_req.tab@[c]@[k]);
                assert(post_req.tab@[c]@[k] == old_req.tab@[c]@[k]);
            };
        } else {
            assert(st == old_req.steps@[j]);
            assert forall|c: int, k: int|
                0 <= c < nc && post.decls@[c].kind == Kind::Append && 0 <= k < ni
                && step_index(k, post_req.n as int, post_req.n as int + spec_sum_bounds(post_req.steps@.subrange(0, j + 1)) as int, bs)
            implies (#[trigger] st.blocks@[c]@[k]) == post_req.tab@[c]@[k] by {
                assert(st.blocks@[c]@[k] == old_req.tab@[c]@[k]);
                assert(post_req.tab@[c]@[k] == old_req.tab@[c]@[k]);
            };
            if st.forwarded {
                assert(j < rc);
                if j > 0 {
                    assert(post_req.steps@[j - 1] == old_req.steps@[j - 1]);
                }
            }
        }
    };
}

#[verifier::spinoff_prover]
#[verifier::rlimit(80)]
proof fn lemma_spec_forward_content_r(
    pre: Contexts,
    post: Contexts,
    r: usize,
    tokens: Seq<Token>,
)
    requires
        spec_inv(pre),
        spec_forward(pre, post, r, tokens),
    ensures
        ({
            let nc = post.decls@.len() as int;
            let bs = post.block_size as int;
            let req = post.reqs@[r as int];
            let dn = spec_dev_n(req);
            let drec = spec_dev_rec(req);
            &&& forall|c: int, i: int|
                0 <= c < nc && post.decls@[c].kind == Kind::Append && 0 <= i < dn ==>
                match #[trigger] req.tab@[c]@[block_of(i, bs)] {
                    Some(b) => post.blocks@[b as int].val@[slot_of(i, bs)]
                        == Some(pos_content(post.ver as nat, c as nat, post.decls@[c].by_content, drec, i)),
                    None => true,
                }
            &&& forall|c: int|
                0 <= c < nc && post.decls@[c].kind == Kind::Overwrite ==>
                match req.live@[c] {
                    Some(lb) =>
                        post.blocks@[lb as int].val@[0] == Some(state_at(post.ver as nat, c as nat, drec, dn)),
                    None => false,
                }
        }),
{
    lemma_spec_forward_range_bounds(pre, post, r, tokens);
    reveal(spec_forward);
    reveal(Contexts::content_inv);
    reveal(Contexts::step_inv);
    reveal(Contexts::priv_unique);
    let nc = pre.decls@.len() as int;
    let ni = pre.num_indices as int;
    let bs = pre.block_size as int;
    let old_req = pre.reqs@[r as int];
    let post_req = post.reqs@[r as int];
    let rc = spec_ran_count(old_req.steps@) as int;
    let s = old_req.steps@[rc];
    let s2 = post_req.steps@[rc];
    let base = spec_dev_n(old_req);
    let top = base + (s.bound as int);
    let dev = spec_dev_rec(old_req);
    let m = spec_dev_n(post_req);
    let out = spec_dev_rec(post_req);
    let step_top_rc = old_req.n as int + spec_sum_bounds(old_req.steps@.subrange(0, rc + 1)) as int;
    assert(post.spec_reqs() == post.reqs@);
    assert(pre.spec_reqs() == pre.reqs@);
    assert(post.spec_blocks() == post.blocks@);

    assert forall|c: int, k: int| 0 <= c < nc && 0 <= k < ni implies
        post_req.tab@[c]@[k] == old_req.tab@[c]@[k]
    by {
        assert(post.spec_reqs()[r as int].tab@[c]@ =~= pre.spec_reqs()[r as int].tab@[c]@);
    };

    assert forall|c: int, i: int|
        0 <= c < nc && post.decls@[c].kind == Kind::Append && 0 <= i < m
    implies match #[trigger] post_req.tab@[c]@[block_of(i, bs)] {
        Some(b) => post.blocks@[b as int].val@[slot_of(i, bs)]
            == Some(pos_content(post.ver as nat, c as nat, post.decls@[c].by_content, out, i)),
        None => true,
    } by {
        lemma_div_mod_bounds(i, bs, post.max_len as int, ni);
        let k = block_of(i, bs);
        let j = slot_of(i, bs);
        assert(k * bs + j == i);
        if let Some(b) = post_req.tab@[c]@[k] {
            if i < base {
                assert(!(exists|c2: int, k2: int|
                    0 <= c2 < nc && pre.decls@[c2].kind == Kind::Append && 0 <= k2 < ni
                    && s.blocks@[c2]@[k2] == Some(b)
                    && base <= k2 * bs + j < top)) by {
                    if exists|c2: int, k2: int|
                        0 <= c2 < nc && pre.decls@[c2].kind == Kind::Append && 0 <= k2 < ni
                        && s.blocks@[c2]@[k2] == Some(b)
                        && base <= k2 * bs + j < top
                    {
                        let (c2, k2) = choose|c2: int, k2: int|
                            0 <= c2 < nc && pre.decls@[c2].kind == Kind::Append && 0 <= k2 < ni
                            && s.blocks@[c2]@[k2] == Some(b)
                            && base <= k2 * bs + j < top;
                        assert(step_index(k2, old_req.n as int, step_top_rc, bs)) by (nonlinear_arith)
                            requires bs >= 1, 0 <= j < bs, old_req.n as int <= base,
                                base <= k2 * bs + j < top, top <= step_top_rc;
                        assert(step_index(k2, old_req.n as int, spec_upper(old_req), bs));
                        assert(old_req.tab@[c2]@[k2] == Some(b));
                        assert(pre.blocks@[b as int].state == BlockState::Private);
                        assert(c2 == c && k2 == k);
                        assert(k2 * bs + j == i < base);
                    }
                };
                assert(!(exists|c2: int|
                    0 <= c2 < nc && pre.decls@[c2].kind == Kind::Overwrite
                    && old_req.live@[c2] == Some(b)));
                assert(post.blocks@[b as int].val@[j] == pre.blocks@[b as int].val@[j]);
                assert(pre.blocks@[b as int].val@[j]
                    == Some(pos_content(pre.ver as nat, c as nat, pre.decls@[c].by_content, dev, i)));
                if pre.decls@[c].by_content {
                    assert(out.subrange(0, dev.len() as int)[i] == dev[i]);
                    assert(out[i] == dev[i]);
                } else {
                    assert(out.subrange(0, i + 1) =~= dev.subrange(0, i + 1));
                }
            } else {
                assert(base <= i < top);
                assert(step_index(k, old_req.n as int, step_top_rc, bs)) by (nonlinear_arith)
                    requires bs >= 1, 0 <= j < bs, k * bs + j == i,
                        old_req.n as int <= base, base <= i < top, top <= step_top_rc;
                assert(s.blocks@[c]@[k] == old_req.tab@[c]@[k]);
                assert(s.blocks@[c]@[k] == Some(b));
                assert(post.blocks@[b as int].val@[j]
                    == Some(pos_content(pre.ver as nat, c as nat, pre.decls@[c].by_content, s2.inputs@, i)));
                if pre.decls@[c].by_content {
                    assert(s2.inputs@.subrange(0, m)[i] == out.subrange(0, m)[i]);
                    assert(s2.inputs@[i] == out[i]);
                } else {
                    assert(s2.inputs@.subrange(0, i + 1) =~= out.subrange(0, i + 1));
                }
            }
        }
    };
    assert forall|c: int|
        0 <= c < nc && post.decls@[c].kind == Kind::Overwrite
    implies match #[trigger] post_req.live@[c] {
        Some(lb) => post.blocks@[lb as int].val@[0] == Some(state_at(post.ver as nat, c as nat, out, m)),
        None => false,
    } by {
        let lb = post_req.live@[c].unwrap();
        assert(!(exists|c2: int, k2: int|
            0 <= c2 < nc && pre.decls@[c2].kind == Kind::Append && 0 <= k2 < ni
            && s.blocks@[c2]@[k2] == Some(lb)
            && base <= k2 * bs + 0 < top)) by {
            if exists|c2: int, k2: int|
                0 <= c2 < nc && pre.decls@[c2].kind == Kind::Append && 0 <= k2 < ni
                && s.blocks@[c2]@[k2] == Some(lb)
                && base <= k2 * bs + 0 < top
            {
                let (c2, k2) = choose|c2: int, k2: int|
                    0 <= c2 < nc && pre.decls@[c2].kind == Kind::Append && 0 <= k2 < ni
                    && s.blocks@[c2]@[k2] == Some(lb)
                    && base <= k2 * bs + 0 < top;
                assert(step_index(k2, old_req.n as int, step_top_rc, bs)) by (nonlinear_arith)
                    requires bs >= 1, old_req.n as int <= base,
                        base <= k2 * bs < top, top <= step_top_rc;
                assert(old_req.tab@[c2]@[k2] == Some(lb));
            }
        };
        assert(post.blocks@[lb as int].val@[0]
            == Some(state_at(pre.ver as nat, c as nat, s2.inputs@, m)));
        assert(s2.inputs@.subrange(0, m) =~= out.subrange(0, m));
    };
}

#[verifier::spinoff_prover]
#[verifier::rlimit(40)]
proof fn lemma_spec_forward_content_other(
    pre: Contexts,
    post: Contexts,
    r: usize,
    tokens: Seq<Token>,
    rr: int,
)
    requires
        spec_inv(pre),
        spec_forward(pre, post, r, tokens),
        0 <= rr < post.reqs@.len(),
        rr != r as int,
        post.reqs@[rr].state == RequestState::Running,
    ensures
        ({
            let nc = post.decls@.len() as int;
            let bs = post.block_size as int;
            let req = post.reqs@[rr];
            let dn = spec_dev_n(req);
            let drec = spec_dev_rec(req);
            &&& forall|c: int, i: int|
                0 <= c < nc && post.decls@[c].kind == Kind::Append && 0 <= i < dn ==>
                match #[trigger] req.tab@[c]@[block_of(i, bs)] {
                    Some(b) => post.blocks@[b as int].val@[slot_of(i, bs)]
                        == Some(pos_content(post.ver as nat, c as nat, post.decls@[c].by_content, drec, i)),
                    None => true,
                }
            &&& forall|c: int|
                0 <= c < nc && post.decls@[c].kind == Kind::Overwrite ==>
                match req.live@[c] {
                    Some(lb) =>
                        post.blocks@[lb as int].val@[0] == Some(state_at(post.ver as nat, c as nat, drec, dn)),
                    None => false,
                }
        }),
{
    lemma_spec_forward_only_r_priv(pre, post, r, tokens);
    reveal(spec_forward);
    reveal(Contexts::content_inv);
    reveal(Contexts::step_inv);
    reveal(Contexts::priv_unique);
    let nc = pre.decls@.len() as int;
    let ni = pre.num_indices as int;
    let bs = pre.block_size as int;
    assert(post.spec_reqs() == post.reqs@);
    assert(pre.spec_reqs() == pre.reqs@);
    assert(post.reqs@[rr] == pre.reqs@[rr]);
    lemma_step_chain_bounds(pre.reqs@[rr], pre.max_len as int);
    let dn = spec_dev_n(post.reqs@[rr]);
    let drec = spec_dev_rec(post.reqs@[rr]);
    assert forall|c: int, i: int|
        0 <= c < nc && post.decls@[c].kind == Kind::Append && 0 <= i < dn
    implies match #[trigger] post.reqs@[rr].tab@[c]@[block_of(i, bs)] {
        Some(b) => post.blocks@[b as int].val@[slot_of(i, bs)]
            == Some(pos_content(post.ver as nat, c as nat, post.decls@[c].by_content, drec, i)),
        None => true,
    } by {
        lemma_div_mod_bounds(i, bs, post.max_len as int, ni);
        let k = block_of(i, bs);
        if let Some(b) = post.reqs@[rr].tab@[c]@[k] {
            assert(pre.spec_holds_tab(rr, b as int));
            assert(pre.spec_holds(rr, b as int));
            assert(!(pre.blocks@[b as int].state == BlockState::Private && pre.spec_holds(r as int, b as int)));
            assert(post.blocks@[b as int].val@ =~= pre.blocks@[b as int].val@);
        }
    };
    assert forall|c: int| 0 <= c < nc && post.decls@[c].kind == Kind::Overwrite implies {
        let lb = post.reqs@[rr].live@[c].unwrap();
        post.blocks@[lb as int].val@ =~= pre.blocks@[lb as int].val@
    } by {
        let lb = post.reqs@[rr].live@[c].unwrap();
        assert(pre.spec_holds_live(rr, lb as int));
        assert(pre.spec_holds(rr, lb as int));
        assert(!(pre.blocks@[lb as int].state == BlockState::Private && pre.spec_holds(r as int, lb as int)));
    };
}

proof fn lemma_spec_forward_content(
    pre: Contexts,
    post: Contexts,
    r: usize,
    tokens: Seq<Token>,
)
    requires
        spec_inv(pre),
        spec_forward(pre, post, r, tokens),
    ensures
        post.content_inv(),
{
    reveal(Contexts::content_inv);
    let nc = post.decls@.len() as int;
    let bs = post.block_size as int;
    assert forall|rr: int| 0 <= rr < post.reqs@.len() && (#[trigger] post.reqs@[rr]).state == RequestState::Running implies {
        let req = post.reqs@[rr];
        let dn = spec_dev_n(req);
        let drec = spec_dev_rec(req);
        &&& forall|c: int, i: int|
            0 <= c < nc && post.decls@[c].kind == Kind::Append && 0 <= i < dn ==>
            match #[trigger] req.tab@[c]@[block_of(i, bs)] {
                Some(b) => post.blocks@[b as int].val@[slot_of(i, bs)]
                    == Some(pos_content(post.ver as nat, c as nat, post.decls@[c].by_content, drec, i)),
                None => true,
            }
        &&& forall|c: int|
            0 <= c < nc && post.decls@[c].kind == Kind::Overwrite ==>
            match req.live@[c] {
                Some(lb) =>
                    post.blocks@[lb as int].val@[0] == Some(state_at(post.ver as nat, c as nat, drec, dn)),
                None => false,
            }
    } by {
        if rr == r as int {
            lemma_spec_forward_content_r(pre, post, r, tokens);
        } else {
            lemma_spec_forward_content_other(pre, post, r, tokens, rr);
        }
    };
}

proof fn lemma_spec_forward_retained_priv(
    pre: Contexts,
    post: Contexts,
    r: usize,
    tokens: Seq<Token>,
)
    requires
        spec_inv(pre),
        spec_forward(pre, post, r, tokens),
    ensures
        post.retained_inv(),
        post.priv_unique(),
{
    reveal(spec_forward);
    let nc = pre.decls@.len() as int;
    let ni = pre.num_indices as int;
    let bs = pre.block_size as int;
    let nb = pre.blocks@.len() as int;
    assert(post.spec_reqs() == post.reqs@);
    assert(pre.spec_reqs() == pre.reqs@);
    assert forall|c: int, k: int| 0 <= c < nc && 0 <= k < ni implies
        post.reqs@[r as int].tab@[c]@[k] == pre.reqs@[r as int].tab@[c]@[k]
    by {
        assert(post.spec_reqs()[r as int].tab@[c]@ =~= pre.spec_reqs()[r as int].tab@[c]@);
    };
    assert(post.retained_inv()) by {
        reveal(Contexts::retained_inv);
        assert forall|c: int, i: int|
            0 <= c < nc && post.decls@[c].kind == Kind::Append && 0 <= i < post.reqs@[r as int].n as int
            && reads_pos(post.decls@[c].window as nat, post.reqs@[r as int].n as nat, i as nat)
        implies (#[trigger] post.reqs@[r as int].tab@[c]@[block_of(i, bs)]).is_some() by {
            lemma_div_mod_bounds(i, bs, post.max_len as int, ni);
            let k = block_of(i, bs);
            assert(post.reqs@[r as int].tab@[c]@[k] == pre.reqs@[r as int].tab@[c]@[k]);
        };
    };
    assert(post.priv_unique()) by {
        reveal(Contexts::priv_unique);
        assert forall|rr: int, bb: int| 0 <= rr < post.reqs@.len() && 0 <= bb < nb
            implies post.spec_holds(rr, bb) == pre.spec_holds(rr, bb)
        by {
            if rr != r as int {
                assert(post.reqs@[rr] == pre.reqs@[rr]);
            }
            assert(post.spec_holds_tab(rr, bb) == pre.spec_holds_tab(rr, bb));
            assert(post.spec_holds_live(rr, bb) == pre.spec_holds_live(rr, bb));
        };
    };
}

proof fn lemma_spec_forward_preserves_inv(
    pre: Contexts,
    post: Contexts,
    r: usize,
    tokens: Seq<Token>,
)
    requires
        spec_inv(pre),
        spec_forward(pre, post, r, tokens),
    ensures
        spec_inv(post),
        spec_handoff_keeps(pre, post),
        spec_fault_keeps(pre, post),
        spec_recorded(pre, post),
{
    lemma_spec_forward_core(pre, post, r, tokens);
    lemma_spec_forward_step(pre, post, r, tokens);
    lemma_spec_forward_content(pre, post, r, tokens);
    lemma_spec_forward_retained_priv(pre, post, r, tokens);
    lemma_spec_forward_not_fault(pre, post, r, tokens);
}

// ---------------------------------------------------------------------------
// Discard
// ---------------------------------------------------------------------------

proof fn lemma_spec_discard_not_fault(pre: Contexts, post: Contexts, r: usize)
    requires
        spec_discard(pre, post, r),
    ensures
        !spec_fault(pre, post),
{
    reveal(spec_discard);
    reveal(spec_fault);
    if spec_fault(pre, post) {
        assert(spec_fault_lost(pre, r as int));
        assert(post.reqs@[r as int].state == RequestState::Done);
    }
}

proof fn lemma_spec_discard_other_blocks(pre: Contexts, post: Contexts, r: usize)
    requires
        spec_inv(pre),
        spec_discard(pre, post, r),
    ensures
        forall|rr: int, b: int|
            0 <= rr < post.reqs@.len() && rr != r as int && 0 <= b < pre.blocks@.len() && #[trigger] pre.spec_holds(rr, b)
            ==> post.blocks@[b] == pre.blocks@[b],
{
    reveal(spec_discard);
    reveal(Contexts::priv_unique);
    assert forall|rr: int, b: int|
        0 <= rr < post.reqs@.len() && rr != r as int && 0 <= b < pre.blocks@.len() && #[trigger] pre.spec_holds(rr, b)
    implies post.blocks@[b] == pre.blocks@[b] by {
        if pre.blocks@[b].state == BlockState::Private && pre.spec_holds(r as int, b) {
            assert(rr == r as int);
        }
    };
}

proof fn lemma_spec_discard_block_count(pre: Contexts, post: Contexts, r: usize)
    requires
        spec_inv(pre),
        spec_discard(pre, post, r),
    ensures
        post.state_config_wf(),
        post.block_inv(),
        post.count_inv(),
        spec_handoff_keeps(pre, post),
        spec_recorded(pre, post),
{
    reveal(spec_discard);
    let nb = pre.blocks@.len() as int;
    assert(post.spec_reqs() == post.reqs@);
    assert(post.spec_blocks() == post.blocks@);

    assert(post.state_config_wf());
    lemma_spec_shrink_preserves_count_inv(pre, post);
    assert(post.block_inv()) by {
        assert forall|b: int| 0 <= b < nb && post.blocks@[b].state == BlockState::Shared implies
            post.valid_key(post.blocks@[b].key.unwrap().spec_view())
        by {
            assert(post.blocks@[b] == pre.blocks@[b]);
            assert(pre.valid_key(pre.blocks@[b].key.unwrap().spec_view()));
        };
    };
    lemma_same_rec_recorded(pre, post);
}

#[verifier::spinoff_prover]
#[verifier::rlimit(60)]
proof fn lemma_spec_discard_req(pre: Contexts, post: Contexts, r: usize)
    requires
        spec_inv(pre),
        spec_discard(pre, post, r),
    ensures
        post.req_inv(),
{
    lemma_spec_discard_other_blocks(pre, post, r);
    reveal(spec_discard);
    let nc = pre.decls@.len() as int;
    let ni = pre.num_indices as int;
    let nb = pre.blocks@.len() as int;
    assert(post.spec_reqs() == post.reqs@);
    assert(post.spec_blocks() == post.blocks@);

    assert(post.req_inv()) by {
        assert forall|rr: int| 0 <= rr < post.reqs@.len() && rr != r as int && (#[trigger] post.reqs@[rr]).state == RequestState::Running implies {
            let req = post.reqs@[rr];
            &&& forall|c: int, k: int| 0 <= c < nc && 0 <= k < ni ==>
                match #[trigger] req.tab@[c]@[k] {
                    Some(b) => (b as int) < nb && post.blocks@[b as int] == pre.blocks@[b as int],
                    None => true,
                }
            &&& forall|c: int| 0 <= c < nc ==>
                match #[trigger] req.live@[c] {
                    Some(lb) => (lb as int) < nb && post.blocks@[lb as int] == pre.blocks@[lb as int],
                    None => true,
                }
        } by {
            assert(post.reqs@[rr] == pre.reqs@[rr]);
            assert forall|c: int, k: int| 0 <= c < nc && 0 <= k < ni implies
                match #[trigger] post.reqs@[rr].tab@[c]@[k] {
                    Some(b) => (b as int) < nb && post.blocks@[b as int] == pre.blocks@[b as int],
                    None => true,
                }
            by {
                if let Some(b) = post.reqs@[rr].tab@[c]@[k] {
                    if pre.decls@[c].kind == Kind::Append {} else { assert(pre.decls@[c].kind == Kind::Overwrite); }
                    assert((b as int) < nb);
                    assert(pre.spec_holds_tab(rr, b as int));
                    assert(pre.spec_holds(rr, b as int));
                }
            };
            assert forall|c: int| 0 <= c < nc implies
                match #[trigger] post.reqs@[rr].live@[c] {
                    Some(lb) => (lb as int) < nb && post.blocks@[lb as int] == pre.blocks@[lb as int],
                    None => true,
                }
            by {
                if let Some(lb) = post.reqs@[rr].live@[c] {
                    assert(pre.decls@[c].kind == Kind::Overwrite);
                    assert((lb as int) < nb);
                    assert(pre.spec_holds_live(rr, lb as int));
                    assert(pre.spec_holds(rr, lb as int));
                }
            };
        };
    };
}

#[verifier::rlimit(30)]
proof fn lemma_spec_discard_step_content(pre: Contexts, post: Contexts, r: usize)
    requires
        spec_inv(pre),
        spec_discard(pre, post, r),
    ensures
        post.step_inv(),
        post.content_inv(),
{
    lemma_spec_discard_other_blocks(pre, post, r);
    reveal(spec_discard);
    let nc = pre.decls@.len() as int;
    let ni = pre.num_indices as int;
    let bs = pre.block_size as int;
    let nb = pre.blocks@.len() as int;

    assert(post.step_inv()) by {
        reveal(Contexts::step_inv);
        assert forall|rr: int| 0 <= rr < post.reqs@.len() && (#[trigger] post.reqs@[rr]).state == RequestState::Running implies {
            let req = post.reqs@[rr];
            forall|c: int, k: int|
                0 <= c < nc && post.decls@[c].kind == Kind::Append && 0 <= k < ni
                && step_index(k, req.n as int, spec_upper(req), bs) ==>
                match #[trigger] req.tab@[c]@[k] {
                    Some(b) => (b as int) < nb && post.blocks@[b as int].state == BlockState::Private,
                    None => false,
                }
        } by {
            assert(rr != r as int);
            assert(post.reqs@[rr] == pre.reqs@[rr]);
            let req = post.reqs@[rr];
            assert forall|c: int, k: int|
                0 <= c < nc && post.decls@[c].kind == Kind::Append && 0 <= k < ni
                && step_index(k, req.n as int, spec_upper(req), bs)
            implies match #[trigger] req.tab@[c]@[k] {
                Some(b) => (b as int) < nb && post.blocks@[b as int].state == BlockState::Private,
                None => false,
            } by {
                let b = pre.reqs@[rr].tab@[c]@[k].unwrap();
                assert(pre.spec_holds_tab(rr, b as int));
                assert(pre.spec_holds(rr, b as int));
            };
        };
    };

    assert(post.content_inv()) by {
        reveal(Contexts::content_inv);
        reveal(Contexts::step_inv);
        assert forall|rr: int| 0 <= rr < post.reqs@.len() && (#[trigger] post.reqs@[rr]).state == RequestState::Running implies {
            let req = post.reqs@[rr];
            let dn = spec_dev_n(req);
            let drec = spec_dev_rec(req);
            &&& forall|c: int, i: int|
                0 <= c < nc && post.decls@[c].kind == Kind::Append && 0 <= i < dn ==>
                match #[trigger] req.tab@[c]@[block_of(i, bs)] {
                    Some(b) => post.blocks@[b as int].val@[slot_of(i, bs)]
                        == Some(pos_content(post.ver as nat, c as nat, post.decls@[c].by_content, drec, i)),
                    None => true,
                }
            &&& forall|c: int|
                0 <= c < nc && post.decls@[c].kind == Kind::Overwrite ==>
                match req.live@[c] {
                    Some(lb) =>
                        post.blocks@[lb as int].val@[0] == Some(state_at(post.ver as nat, c as nat, drec, dn)),
                    None => false,
                }
        } by {
            assert(rr != r as int);
            assert(post.reqs@[rr] == pre.reqs@[rr]);
            lemma_step_chain_bounds(pre.reqs@[rr], pre.max_len as int);
            let dn = spec_dev_n(post.reqs@[rr]);
            let drec = spec_dev_rec(post.reqs@[rr]);
            assert forall|c: int, i: int|
                0 <= c < nc && post.decls@[c].kind == Kind::Append && 0 <= i < dn
            implies match #[trigger] post.reqs@[rr].tab@[c]@[block_of(i, bs)] {
                Some(b) => post.blocks@[b as int].val@[slot_of(i, bs)]
                    == Some(pos_content(post.ver as nat, c as nat, post.decls@[c].by_content, drec, i)),
                None => true,
            } by {
                lemma_div_mod_bounds(i, bs, post.max_len as int, ni);
                let k = block_of(i, bs);
                if let Some(b) = post.reqs@[rr].tab@[c]@[k] {
                    assert(pre.spec_holds_tab(rr, b as int));
                    assert(pre.spec_holds(rr, b as int));
                }
            };
            assert forall|c: int| 0 <= c < nc && post.decls@[c].kind == Kind::Overwrite implies {
                let lb = post.reqs@[rr].live@[c].unwrap();
                post.blocks@[lb as int] == pre.blocks@[lb as int]
            } by {
                let lb = post.reqs@[rr].live@[c].unwrap();
                assert(pre.spec_holds_live(rr, lb as int));
                assert(pre.spec_holds(rr, lb as int));
            };
        };
    };
}

proof fn lemma_spec_discard_retained_priv(pre: Contexts, post: Contexts, r: usize)
    requires
        spec_inv(pre),
        spec_discard(pre, post, r),
    ensures
        post.retained_inv(),
        post.priv_unique(),
{
    reveal(spec_discard);
    let nb = pre.blocks@.len() as int;
    assert(post.retained_inv()) by { reveal(Contexts::retained_inv); };
    assert(post.priv_unique()) by {
        reveal(Contexts::priv_unique);
        assert forall|rr: int, bb: int| 0 <= rr < post.reqs@.len() && rr != r as int && 0 <= bb < nb
            implies post.spec_holds(rr, bb) == pre.spec_holds(rr, bb)
        by {
            assert(post.reqs@[rr] == pre.reqs@[rr]);
            assert(post.spec_holds_tab(rr, bb) == pre.spec_holds_tab(rr, bb));
            assert(post.spec_holds_live(rr, bb) == pre.spec_holds_live(rr, bb));
        };
        assert forall|bb: int| 0 <= bb < nb implies !post.spec_holds(r as int, bb) by {
            assert(!post.spec_holds_tab(r as int, bb));
            assert(!post.spec_holds_live(r as int, bb));
        };
    };
}

proof fn lemma_spec_discard_preserves_inv(pre: Contexts, post: Contexts, r: usize)
    requires
        spec_inv(pre),
        spec_discard(pre, post, r),
    ensures
        spec_inv(post),
        spec_handoff_keeps(pre, post),
        spec_fault_keeps(pre, post),
        spec_recorded(pre, post),
{
    lemma_spec_discard_block_count(pre, post, r);
    lemma_spec_discard_req(pre, post, r);
    lemma_spec_discard_step_content(pre, post, r);
    lemma_spec_discard_retained_priv(pre, post, r);
    lemma_spec_discard_not_fault(pre, post, r);
}

// ---------------------------------------------------------------------------
// Preempt
// ---------------------------------------------------------------------------

proof fn lemma_spec_preempt_not_fault(pre: Contexts, post: Contexts, r: usize)
    requires
        spec_preempt(pre, post, r),
    ensures
        !spec_fault(pre, post),
{
    reveal(spec_preempt);
    reveal(spec_fault);
    if spec_fault(pre, post) {
        assert(!spec_fault_lost(pre, r as int));
        assert(post.reqs@[r as int] == pre.reqs@[r as int]);
    }
}

proof fn lemma_spec_preempt_other_blocks(pre: Contexts, post: Contexts, r: usize)
    requires
        spec_inv(pre),
        spec_preempt(pre, post, r),
    ensures
        forall|rr: int, b: int|
            0 <= rr < post.reqs@.len() && rr != r as int && 0 <= b < pre.blocks@.len() && #[trigger] pre.spec_holds(rr, b)
            ==> post.blocks@[b] == pre.blocks@[b],
{
    reveal(spec_preempt);
    reveal(Contexts::priv_unique);
    assert forall|rr: int, b: int|
        0 <= rr < post.reqs@.len() && rr != r as int && 0 <= b < pre.blocks@.len() && #[trigger] pre.spec_holds(rr, b)
    implies post.blocks@[b] == pre.blocks@[b] by {
        if pre.blocks@[b].state == BlockState::Private && pre.spec_holds(r as int, b) {
            assert(rr == r as int);
        }
    };
}

proof fn lemma_spec_preempt_block_count(pre: Contexts, post: Contexts, r: usize)
    requires
        spec_inv(pre),
        spec_preempt(pre, post, r),
    ensures
        post.state_config_wf(),
        post.block_inv(),
        post.count_inv(),
        spec_handoff_keeps(pre, post),
        spec_recorded(pre, post),
{
    reveal(spec_preempt);
    let nb = pre.blocks@.len() as int;
    assert(post.spec_reqs() == post.reqs@);
    assert(post.spec_blocks() == post.blocks@);

    assert(post.state_config_wf());
    lemma_spec_shrink_preserves_count_inv(pre, post);
    assert(post.block_inv()) by {
        assert forall|b: int| 0 <= b < nb && post.blocks@[b].state == BlockState::Shared implies
            post.valid_key(post.blocks@[b].key.unwrap().spec_view())
        by {
            assert(post.blocks@[b] == pre.blocks@[b]);
            assert(pre.valid_key(pre.blocks@[b].key.unwrap().spec_view()));
        };
    };
    lemma_same_rec_recorded(pre, post);
}

#[verifier::spinoff_prover]
#[verifier::rlimit(60)]
proof fn lemma_spec_preempt_req(pre: Contexts, post: Contexts, r: usize)
    requires
        spec_inv(pre),
        spec_preempt(pre, post, r),
    ensures
        post.req_inv(),
{
    lemma_spec_preempt_other_blocks(pre, post, r);
    reveal(spec_preempt);
    let nc = pre.decls@.len() as int;
    let ni = pre.num_indices as int;
    let nb = pre.blocks@.len() as int;
    assert(post.spec_reqs() == post.reqs@);
    assert(post.spec_blocks() == post.blocks@);

    assert(post.req_inv()) by {
        assert forall|rr: int| 0 <= rr < post.reqs@.len() && rr != r as int && (#[trigger] post.reqs@[rr]).state == RequestState::Running implies {
            let req = post.reqs@[rr];
            &&& forall|c: int, k: int| 0 <= c < nc && 0 <= k < ni ==>
                match #[trigger] req.tab@[c]@[k] {
                    Some(b) => (b as int) < nb && post.blocks@[b as int] == pre.blocks@[b as int],
                    None => true,
                }
            &&& forall|c: int| 0 <= c < nc ==>
                match #[trigger] req.live@[c] {
                    Some(lb) => (lb as int) < nb && post.blocks@[lb as int] == pre.blocks@[lb as int],
                    None => true,
                }
        } by {
            assert(post.reqs@[rr] == pre.reqs@[rr]);
            assert forall|c: int, k: int| 0 <= c < nc && 0 <= k < ni implies
                match #[trigger] post.reqs@[rr].tab@[c]@[k] {
                    Some(b) => (b as int) < nb && post.blocks@[b as int] == pre.blocks@[b as int],
                    None => true,
                }
            by {
                if let Some(b) = post.reqs@[rr].tab@[c]@[k] {
                    if pre.decls@[c].kind == Kind::Append {} else { assert(pre.decls@[c].kind == Kind::Overwrite); }
                    assert((b as int) < nb);
                    assert(pre.spec_holds_tab(rr, b as int));
                    assert(pre.spec_holds(rr, b as int));
                }
            };
            assert forall|c: int| 0 <= c < nc implies
                match #[trigger] post.reqs@[rr].live@[c] {
                    Some(lb) => (lb as int) < nb && post.blocks@[lb as int] == pre.blocks@[lb as int],
                    None => true,
                }
            by {
                if let Some(lb) = post.reqs@[rr].live@[c] {
                    assert(pre.decls@[c].kind == Kind::Overwrite);
                    assert((lb as int) < nb);
                    assert(pre.spec_holds_live(rr, lb as int));
                    assert(pre.spec_holds(rr, lb as int));
                }
            };
        };
    };
}

#[verifier::rlimit(30)]
proof fn lemma_spec_preempt_step_content(pre: Contexts, post: Contexts, r: usize)
    requires
        spec_inv(pre),
        spec_preempt(pre, post, r),
    ensures
        post.step_inv(),
        post.content_inv(),
{
    lemma_spec_preempt_other_blocks(pre, post, r);
    reveal(spec_preempt);
    let nc = pre.decls@.len() as int;
    let ni = pre.num_indices as int;
    let bs = pre.block_size as int;
    let nb = pre.blocks@.len() as int;

    assert(post.step_inv()) by {
        reveal(Contexts::step_inv);
        assert forall|rr: int| 0 <= rr < post.reqs@.len() && (#[trigger] post.reqs@[rr]).state == RequestState::Running implies {
            let req = post.reqs@[rr];
            forall|c: int, k: int|
                0 <= c < nc && post.decls@[c].kind == Kind::Append && 0 <= k < ni
                && step_index(k, req.n as int, spec_upper(req), bs) ==>
                match #[trigger] req.tab@[c]@[k] {
                    Some(b) => (b as int) < nb && post.blocks@[b as int].state == BlockState::Private,
                    None => false,
                }
        } by {
            assert(rr != r as int);
            assert(post.reqs@[rr] == pre.reqs@[rr]);
            let req = post.reqs@[rr];
            assert forall|c: int, k: int|
                0 <= c < nc && post.decls@[c].kind == Kind::Append && 0 <= k < ni
                && step_index(k, req.n as int, spec_upper(req), bs)
            implies match #[trigger] req.tab@[c]@[k] {
                Some(b) => (b as int) < nb && post.blocks@[b as int].state == BlockState::Private,
                None => false,
            } by {
                let b = pre.reqs@[rr].tab@[c]@[k].unwrap();
                assert(pre.spec_holds_tab(rr, b as int));
                assert(pre.spec_holds(rr, b as int));
            };
        };
    };

    assert(post.content_inv()) by {
        reveal(Contexts::content_inv);
        reveal(Contexts::step_inv);
        assert forall|rr: int| 0 <= rr < post.reqs@.len() && (#[trigger] post.reqs@[rr]).state == RequestState::Running implies {
            let req = post.reqs@[rr];
            let dn = spec_dev_n(req);
            let drec = spec_dev_rec(req);
            &&& forall|c: int, i: int|
                0 <= c < nc && post.decls@[c].kind == Kind::Append && 0 <= i < dn ==>
                match #[trigger] req.tab@[c]@[block_of(i, bs)] {
                    Some(b) => post.blocks@[b as int].val@[slot_of(i, bs)]
                        == Some(pos_content(post.ver as nat, c as nat, post.decls@[c].by_content, drec, i)),
                    None => true,
                }
            &&& forall|c: int|
                0 <= c < nc && post.decls@[c].kind == Kind::Overwrite ==>
                match req.live@[c] {
                    Some(lb) =>
                        post.blocks@[lb as int].val@[0] == Some(state_at(post.ver as nat, c as nat, drec, dn)),
                    None => false,
                }
        } by {
            assert(rr != r as int);
            assert(post.reqs@[rr] == pre.reqs@[rr]);
            lemma_step_chain_bounds(pre.reqs@[rr], pre.max_len as int);
            let dn = spec_dev_n(post.reqs@[rr]);
            let drec = spec_dev_rec(post.reqs@[rr]);
            assert forall|c: int, i: int|
                0 <= c < nc && post.decls@[c].kind == Kind::Append && 0 <= i < dn
            implies match #[trigger] post.reqs@[rr].tab@[c]@[block_of(i, bs)] {
                Some(b) => post.blocks@[b as int].val@[slot_of(i, bs)]
                    == Some(pos_content(post.ver as nat, c as nat, post.decls@[c].by_content, drec, i)),
                None => true,
            } by {
                lemma_div_mod_bounds(i, bs, post.max_len as int, ni);
                let k = block_of(i, bs);
                if let Some(b) = post.reqs@[rr].tab@[c]@[k] {
                    assert(pre.spec_holds_tab(rr, b as int));
                    assert(pre.spec_holds(rr, b as int));
                }
            };
            assert forall|c: int| 0 <= c < nc && post.decls@[c].kind == Kind::Overwrite implies {
                let lb = post.reqs@[rr].live@[c].unwrap();
                post.blocks@[lb as int] == pre.blocks@[lb as int]
            } by {
                let lb = post.reqs@[rr].live@[c].unwrap();
                assert(pre.spec_holds_live(rr, lb as int));
                assert(pre.spec_holds(rr, lb as int));
            };
        };
    };
}

proof fn lemma_spec_preempt_retained_priv(pre: Contexts, post: Contexts, r: usize)
    requires
        spec_inv(pre),
        spec_preempt(pre, post, r),
    ensures
        post.retained_inv(),
        post.priv_unique(),
{
    reveal(spec_preempt);
    let nb = pre.blocks@.len() as int;
    assert(post.retained_inv()) by { reveal(Contexts::retained_inv); };
    assert(post.priv_unique()) by {
        reveal(Contexts::priv_unique);
        assert forall|rr: int, bb: int| 0 <= rr < post.reqs@.len() && rr != r as int && 0 <= bb < nb
            implies post.spec_holds(rr, bb) == pre.spec_holds(rr, bb)
        by {
            assert(post.reqs@[rr] == pre.reqs@[rr]);
            assert(post.spec_holds_tab(rr, bb) == pre.spec_holds_tab(rr, bb));
            assert(post.spec_holds_live(rr, bb) == pre.spec_holds_live(rr, bb));
        };
        assert forall|bb: int| 0 <= bb < nb implies !post.spec_holds(r as int, bb) by {
            assert(!post.spec_holds_tab(r as int, bb));
            assert(!post.spec_holds_live(r as int, bb));
        };
    };
}

proof fn lemma_spec_preempt_preserves_inv(pre: Contexts, post: Contexts, r: usize)
    requires
        spec_inv(pre),
        spec_preempt(pre, post, r),
    ensures
        spec_inv(post),
        spec_handoff_keeps(pre, post),
        spec_fault_keeps(pre, post),
        spec_recorded(pre, post),
{
    lemma_spec_preempt_block_count(pre, post, r);
    lemma_spec_preempt_req(pre, post, r);
    lemma_spec_preempt_step_content(pre, post, r);
    lemma_spec_preempt_retained_priv(pre, post, r);
    lemma_spec_preempt_not_fault(pre, post, r);
}

// ---------------------------------------------------------------------------
// Reclaim
// ---------------------------------------------------------------------------

proof fn lemma_spec_reclaim_not_fault(pre: Contexts, post: Contexts, b: usize)
    requires
        spec_reclaim(pre, post, b),
    ensures
        !spec_fault(pre, post),
{
    reveal(spec_reclaim);
    reveal(spec_fault);
    if spec_fault(pre, post) {
        let r = choose|r: int| 0 <= r < pre.reqs@.len() && spec_fault_lost(pre, r);
        assert(pre.reqs@[r].steps@.len() >= 1);
        assert(post.reqs@[r].steps@.len() == 0);
        assert(post.reqs@[r] == pre.reqs@[r]);
    }
}

proof fn lemma_spec_reclaim_core(pre: Contexts, post: Contexts, b: usize)
    requires
        spec_inv(pre),
        spec_reclaim(pre, post, b),
    ensures
        post.state_config_wf(),
        post.block_inv(),
        post.count_inv(),
        post.req_inv(),
        spec_handoff_keeps(pre, post),
        spec_recorded(pre, post),
{
    reveal(spec_reclaim);
    let nc = pre.decls@.len() as int;
    let ni = pre.num_indices as int;
    let nb = pre.blocks@.len() as int;

    assert(post.state_config_wf());
    lemma_spec_shrink_preserves_count_inv(pre, post);
    assert(post.block_inv()) by {
        assert forall|i: int| 0 <= i < nb && post.blocks@[i].state == BlockState::Shared implies
            post.valid_key(post.blocks@[i].key.unwrap().spec_view())
        by {
            assert(i != b as int);
            assert(pre.valid_key(pre.blocks@[i].key.unwrap().spec_view()));
        };
    };
    assert(post.req_inv()) by {
        assert forall|rr: int, c: int, k: int|
            0 <= rr < post.reqs@.len() && 0 <= c < nc && 0 <= k < ni
        implies post.reqs@[rr].tab@[c]@[k] != Some(b) by {
            if post.reqs@[rr].tab@[c]@[k] == Some(b) {
                assert(pre.spec_holds_tab(rr, b as int));
                assert(pre.spec_holds(rr, b as int));
            }
        };
        assert forall|rr: int, c: int| 0 <= rr < post.reqs@.len() && 0 <= c < nc
            implies post.reqs@[rr].live@[c] != Some(b)
        by {
            if post.reqs@[rr].live@[c] == Some(b) {
                assert(pre.spec_holds_live(rr, b as int));
                assert(pre.spec_holds(rr, b as int));
            }
        };
    };
    lemma_same_rec_recorded(pre, post);
}

proof fn lemma_spec_reclaim_opaque(pre: Contexts, post: Contexts, b: usize)
    requires
        spec_inv(pre),
        spec_reclaim(pre, post, b),
    ensures
        post.step_inv(),
        post.content_inv(),
        post.retained_inv(),
        post.priv_unique(),
{
    reveal(spec_reclaim);
    let nc = pre.decls@.len() as int;
    let ni = pre.num_indices as int;
    let bs = pre.block_size as int;
    let nb = pre.blocks@.len() as int;

    assert(post.step_inv()) by {
        reveal(Contexts::step_inv);
        assert forall|rr: int| 0 <= rr < post.reqs@.len() && (#[trigger] post.reqs@[rr]).state == RequestState::Running implies {
            let req = post.reqs@[rr];
            forall|c: int, k: int|
                0 <= c < nc && post.decls@[c].kind == Kind::Append && 0 <= k < ni
                && step_index(k, req.n as int, spec_upper(req), bs) ==>
                match #[trigger] req.tab@[c]@[k] {
                    Some(bb) => (bb as int) < nb && post.blocks@[bb as int].state == BlockState::Private,
                    None => false,
                }
        } by {
            let req = post.reqs@[rr];
            assert forall|c: int, k: int|
                0 <= c < nc && post.decls@[c].kind == Kind::Append && 0 <= k < ni
                && step_index(k, req.n as int, spec_upper(req), bs)
            implies match #[trigger] req.tab@[c]@[k] {
                Some(bb) => (bb as int) < nb && post.blocks@[bb as int].state == BlockState::Private,
                None => false,
            } by {
                let bb = pre.reqs@[rr].tab@[c]@[k].unwrap();
                assert(bb != b);
            };
        };
    };
    assert(post.content_inv()) by {
        reveal(Contexts::content_inv);
        reveal(Contexts::step_inv);
        assert forall|rr: int| 0 <= rr < post.reqs@.len() && (#[trigger] post.reqs@[rr]).state == RequestState::Running implies {
            let req = post.reqs@[rr];
            let dn = spec_dev_n(req);
            let drec = spec_dev_rec(req);
            &&& forall|c: int, i: int|
                0 <= c < nc && post.decls@[c].kind == Kind::Append && 0 <= i < dn ==>
                match #[trigger] req.tab@[c]@[block_of(i, bs)] {
                    Some(bb) => post.blocks@[bb as int].val@[slot_of(i, bs)]
                        == Some(pos_content(post.ver as nat, c as nat, post.decls@[c].by_content, drec, i)),
                    None => true,
                }
            &&& forall|c: int|
                0 <= c < nc && post.decls@[c].kind == Kind::Overwrite ==>
                match req.live@[c] {
                    Some(lb) =>
                        post.blocks@[lb as int].val@[0] == Some(state_at(post.ver as nat, c as nat, drec, dn)),
                    None => false,
                }
        } by {
            lemma_step_chain_bounds(pre.reqs@[rr], pre.max_len as int);
            let dn = spec_dev_n(post.reqs@[rr]);
            let drec = spec_dev_rec(post.reqs@[rr]);
            assert forall|c: int, i: int|
                0 <= c < nc && post.decls@[c].kind == Kind::Append && 0 <= i < dn
            implies match #[trigger] post.reqs@[rr].tab@[c]@[block_of(i, bs)] {
                Some(bb) => post.blocks@[bb as int].val@[slot_of(i, bs)]
                    == Some(pos_content(post.ver as nat, c as nat, post.decls@[c].by_content, drec, i)),
                None => true,
            } by {
                lemma_div_mod_bounds(i, bs, post.max_len as int, ni);
                let k = block_of(i, bs);
                if let Some(bb) = post.reqs@[rr].tab@[c]@[k] {
                    assert(bb != b) by {
                        if bb == b {
                            assert(pre.spec_holds_tab(rr, b as int));
                            assert(pre.spec_holds(rr, b as int));
                        }
                    };
                }
            };
            assert forall|c: int| 0 <= c < nc && post.decls@[c].kind == Kind::Overwrite implies {
                let lb = post.reqs@[rr].live@[c].unwrap();
                lb != b
            } by {
                let lb = post.reqs@[rr].live@[c].unwrap();
                if lb == b {
                    assert(pre.spec_holds_live(rr, b as int));
                    assert(pre.spec_holds(rr, b as int));
                }
            };
        };
    };
    assert(post.retained_inv()) by { reveal(Contexts::retained_inv); };
    assert(post.priv_unique()) by {
        reveal(Contexts::priv_unique);
        assert forall|rr: int, bb: int| 0 <= rr < post.reqs@.len() && 0 <= bb < nb
            implies post.spec_holds(rr, bb) == pre.spec_holds(rr, bb)
        by {
            assert(post.spec_holds_tab(rr, bb) == pre.spec_holds_tab(rr, bb));
            assert(post.spec_holds_live(rr, bb) == pre.spec_holds_live(rr, bb));
        };
    };
}

proof fn lemma_spec_reclaim_preserves_inv(pre: Contexts, post: Contexts, b: usize)
    requires
        spec_inv(pre),
        spec_reclaim(pre, post, b),
    ensures
        spec_inv(post),
        spec_handoff_keeps(pre, post),
        spec_fault_keeps(pre, post),
        spec_recorded(pre, post),
{
    lemma_spec_reclaim_core(pre, post, b);
    lemma_spec_reclaim_opaque(pre, post, b);
    lemma_spec_reclaim_not_fault(pre, post, b);
}

// ---------------------------------------------------------------------------
// Replace
// ---------------------------------------------------------------------------

proof fn lemma_spec_replace_preserves_inv(
    pre: Contexts,
    post: Contexts,
    new_decls: Option<Seq<ContextDecl>>,
)
    requires
        spec_inv(pre),
        spec_replace(pre, post, new_decls),
    ensures
        spec_inv(post),
        spec_handoff_keeps(pre, post),
        spec_fault_keeps(pre, post),
        spec_recorded(pre, post),
{
    reveal(spec_replace);
    let nb = pre.blocks@.len() as int;
    assert(post.state_config_wf());
    lemma_spec_shrink_preserves_count_inv(pre, post);
    assert(post.block_inv()) by {
        assert forall|b: int| 0 <= b < nb && post.blocks@[b].state == BlockState::Shared implies
            post.valid_key(post.blocks@[b].key.unwrap().spec_view())
        by {
            assert(post.blocks@[b] == pre.blocks@[b]);
            let k = pre.blocks@[b].key.unwrap();
            assert(pre.valid_key(k.spec_view()));
            assert((k.ver as nat) <= (pre.ver as nat));
            assert((k.ver as nat) < (post.ver as nat));
        };
    };
    assert(post.req_inv());
    assert(post.step_inv()) by { reveal(Contexts::step_inv); };
    assert(post.content_inv()) by { reveal(Contexts::content_inv); };
    assert(post.retained_inv()) by { reveal(Contexts::retained_inv); };
    assert(post.priv_unique()) by {
        reveal(Contexts::priv_unique);
        assert forall|rr: int, bb: int| 0 <= rr < post.reqs@.len() && 0 <= bb < nb
            implies !post.spec_holds(rr, bb)
        by {
            assert(!post.spec_holds_tab(rr, bb));
            assert(!post.spec_holds_live(rr, bb));
        };
    };
    assert(!spec_fault(pre, post)) by {
        reveal(spec_fault);
    };
    lemma_same_rec_recorded(pre, post);
}

// ---------------------------------------------------------------------------
// Fault
// ---------------------------------------------------------------------------

#[verifier::rlimit(30)]
proof fn lemma_spec_fault_kept_blocks(pre: Contexts, post: Contexts)
    requires
        spec_inv(pre),
        spec_fault(pre, post),
    ensures
        forall|r: int, b: int|
            0 <= r < pre.reqs@.len() && 0 <= b < pre.blocks@.len()
            && !spec_fault_invalid(pre, r)
            && #[trigger] post.spec_holds(r, b) ==> (
                pre.spec_holds(r, b)
                && post.blocks@[b].state == pre.blocks@[b].state
                && post.blocks@[b].group == pre.blocks@[b].group
            ),
{
    reveal(spec_fault);
    reveal(Contexts::priv_unique);
    let nc = pre.decls@.len() as int;
    let ni = pre.num_indices as int;
    let bs = pre.block_size as int;
    let nb = pre.blocks@.len() as int;
    let nr = pre.reqs@.len() as int;

    assert forall|r: int, b: int|
        0 <= r < nr && 0 <= b < nb
        && !spec_fault_invalid(pre, r)
        && #[trigger] post.spec_holds(r, b)
    implies (
        pre.spec_holds(r, b)
        && post.blocks@[b].state == pre.blocks@[b].state
        && post.blocks@[b].group == pre.blocks@[b].group
    ) by {
        assert(pre.spec_holds(r, b)) by {
            if post.spec_holds_live(r, b) {
                assert(pre.spec_holds_live(r, b));
            } else {
                let (c, k) = choose|c: int, k: int| 0 <= c < nc && 0 <= k < ni
                    && post.reqs@[r].tab@[c]@[k] == Some(b as usize);
                assert(pre.reqs@[r].tab@[c]@[k] == Some(b as usize));
                assert(pre.spec_holds_tab(r, b));
            }
        };
        assert(!(pre.blocks@[b].state == BlockState::Private
            && exists|r2: int| 0 <= r2 < nr && spec_fault_invalid(pre, r2) && pre.spec_holds(r2, b))) by {
            if pre.blocks@[b].state == BlockState::Private
                && exists|r2: int| 0 <= r2 < nr && spec_fault_invalid(pre, r2) && pre.spec_holds(r2, b)
            {
                let r2 = choose|r2: int| 0 <= r2 < nr && spec_fault_invalid(pre, r2) && pre.spec_holds(r2, b);
                assert(r2 == r);
            }
        };
        assert(!(exists|r2: int, c2: int, k2: int|
            0 <= r2 < nr && spec_fault_kept(pre, r2)
            && 0 <= c2 < nc && pre.decls@[c2].kind == Kind::Append
            && 0 <= k2 < ni && k2 * bs >= pre.reqs@[r2].n as int
            && pre.reqs@[r2].tab@[c2]@[k2] == Some(b as usize))) by {
            if exists|r2: int, c2: int, k2: int|
                0 <= r2 < nr && spec_fault_kept(pre, r2)
                && 0 <= c2 < nc && pre.decls@[c2].kind == Kind::Append
                && 0 <= k2 < ni && k2 * bs >= pre.reqs@[r2].n as int
                && pre.reqs@[r2].tab@[c2]@[k2] == Some(b as usize)
            {
                let (r2, c2, k2) = choose|r2: int, c2: int, k2: int|
                    0 <= r2 < nr && spec_fault_kept(pre, r2)
                    && 0 <= c2 < nc && pre.decls@[c2].kind == Kind::Append
                    && 0 <= k2 < ni && k2 * bs >= pre.reqs@[r2].n as int
                    && pre.reqs@[r2].tab@[c2]@[k2] == Some(b as usize);
                assert((k2 + 1) * bs > pre.reqs@[r2].n as int) by (nonlinear_arith)
                    requires bs >= 1, k2 * bs >= pre.reqs@[r2].n as int;
                assert(pre.blocks@[b].state == BlockState::Private);
                assert(pre.spec_holds_tab(r2, b));
                assert(pre.spec_holds(r2, b));
                assert(r2 == r);
                if post.spec_holds_live(r, b) {
                    let lc = choose|lc: int| 0 <= lc < nc && pre.reqs@[r].live@[lc] == Some(b as usize);
                    assert(pre.reqs@[r].tab@[c2]@[k2] != Some(b as usize));
                } else {
                    let (c1, k1) = choose|c1: int, k1: int| 0 <= c1 < nc && 0 <= k1 < ni
                        && post.reqs@[r].tab@[c1]@[k1] == Some(b as usize);
                    assert(pre.reqs@[r].tab@[c1]@[k1] == Some(b as usize));
                    assert(c1 == c2 && k1 == k2);
                    assert(post.reqs@[r].tab@[c2]@[k2].is_none());
                }
            }
        };
    };
}

proof fn lemma_spec_fault_block_count(pre: Contexts, post: Contexts)
    requires
        spec_inv(pre),
        spec_fault(pre, post),
    ensures
        post.state_config_wf(),
        post.block_inv(),
        post.count_inv(),
        spec_handoff_keeps(pre, post),
        spec_fault_keeps(pre, post),
        spec_recorded(pre, post),
{
    reveal(spec_fault);
    let bs = pre.block_size as int;
    let nb = pre.blocks@.len() as int;
    assert(post.spec_reqs() == post.reqs@);
    assert(post.spec_blocks() == post.blocks@);

    assert(post.state_config_wf());
    lemma_spec_shrink_preserves_count_inv(pre, post);

    assert(post.block_inv()) by {
        assert forall|b: int| 0 <= b < nb implies {
            let blk = #[trigger] post.blocks@[b];
            &&& blk.val@.len() == bs
            &&& match blk.state {
                BlockState::Free => blk.group.is_none() && blk.key.is_none() && blk.val@ =~= blank_val(bs as nat),
                BlockState::Private => {
                    &&& match blk.group { Some(bg) => (bg as int) < post.caps@.len(), None => false }
                    &&& blk.key.is_none()
                }
                BlockState::Shared => {
                    &&& match blk.group { Some(bg) => (bg as int) < post.caps@.len(), None => false }
                    &&& match blk.key { Some(k) => post.valid_key(k.spec_view()) && blk.val@ =~= key_content(k.spec_view(), bs as nat), None => false }
                }
            }
        } by {
            let ob = pre.blocks@[b];
            let pb = post.blocks@[b];
            if pb.state == BlockState::Shared {
                assert(ob.state == BlockState::Shared);
                assert(pb.val@ =~= ob.val@);
                assert(pre.valid_key(ob.key.unwrap().spec_view()));
            }
        };
    };
    lemma_same_rec_recorded(pre, post);
}

proof fn lemma_spec_fault_kept_append_val_eq(
    pre: Contexts,
    post: Contexts,
    r: int,
    c: int,
    i: int,
    b: usize,
)
    requires
        spec_inv(pre),
        spec_fault(pre, post),
        0 <= r < post.reqs@.len(),
        post.reqs@[r].state == RequestState::Running,
        0 <= c < post.decls@.len(),
        post.decls@[c].kind == Kind::Append,
        0 <= i < post.reqs@[r].n as int,
        post.reqs@[r].tab@[c]@[block_of(i, post.block_size as int)] == Some(b),
    ensures
        !spec_fault_invalid(pre, r),
        pre.reqs@[r].state == RequestState::Running,
        pre.reqs@[r].n == post.reqs@[r].n,
        pre.reqs@[r].rec@ == post.reqs@[r].rec@,
        pre.reqs@[r].tab@[c]@[block_of(i, pre.block_size as int)] == Some(b),
        (b as int) < pre.blocks@.len(),
        post.blocks@[b as int].val@[slot_of(i, post.block_size as int)]
            == pre.blocks@[b as int].val@[slot_of(i, pre.block_size as int)],
{
    lemma_spec_fault_kept_blocks(pre, post);
    reveal(spec_fault);
    reveal(Contexts::priv_unique);
    let nc = pre.decls@.len() as int;
    let ni = pre.num_indices as int;
    let bs = pre.block_size as int;
    let nr = pre.reqs@.len() as int;
    assert(post.spec_reqs() == post.reqs@);
    assert(post.spec_blocks() == post.blocks@);
    assert(!spec_fault_invalid(pre, r));
    assert(pre.reqs@[r].state == RequestState::Running);
    lemma_div_mod_bounds(i, bs, post.max_len as int, ni);
    let k = block_of(i, bs);
    let j = slot_of(i, bs);
    assert(pre.reqs@[r].tab@[c]@[k] == Some(b));
    assert((b as int) < pre.blocks@.len());
    assert(post.spec_holds_tab(r, b as int));
    assert(post.spec_holds(r, b as int));
    assert(post.blocks@[b as int].state != BlockState::Free);
    assert(!(exists|r2: int, c2: int, k2: int|
        0 <= r2 < nr && spec_fault_kept(pre, r2)
        && 0 <= c2 < nc && pre.decls@[c2].kind == Kind::Append
        && 0 <= k2 < ni
        && pre.reqs@[r2].tab@[c2]@[k2] == Some(b)
        && pre.blocks@[b as int].state == BlockState::Private
        && k2 * bs + j >= pre.reqs@[r2].n as int)) by {
        if exists|r2: int, c2: int, k2: int|
            0 <= r2 < nr && spec_fault_kept(pre, r2)
            && 0 <= c2 < nc && pre.decls@[c2].kind == Kind::Append
            && 0 <= k2 < ni
            && pre.reqs@[r2].tab@[c2]@[k2] == Some(b)
            && pre.blocks@[b as int].state == BlockState::Private
            && k2 * bs + j >= pre.reqs@[r2].n as int
        {
            let (r2, c2, k2) = choose|r2: int, c2: int, k2: int|
                0 <= r2 < nr && spec_fault_kept(pre, r2)
                && 0 <= c2 < nc && pre.decls@[c2].kind == Kind::Append
                && 0 <= k2 < ni
                && pre.reqs@[r2].tab@[c2]@[k2] == Some(b)
                && pre.blocks@[b as int].state == BlockState::Private
                && k2 * bs + j >= pre.reqs@[r2].n as int;
            assert(pre.spec_holds_tab(r2, b as int));
            assert(pre.spec_holds(r2, b as int));
            assert(r2 == r);
            assert(c2 == c && k2 == k);
            assert(k * bs + j == i < pre.reqs@[r].n as int);
        }
    };
}

proof fn lemma_spec_fault_kept_live_val_eq(
    pre: Contexts,
    post: Contexts,
    r: int,
    c: int,
)
    requires
        spec_inv(pre),
        spec_fault(pre, post),
        0 <= r < post.reqs@.len(),
        post.reqs@[r].state == RequestState::Running,
        0 <= c < post.decls@.len(),
        post.decls@[c].kind == Kind::Overwrite,
    ensures
        !spec_fault_invalid(pre, r),
        pre.reqs@[r].state == RequestState::Running,
        pre.reqs@[r].n == post.reqs@[r].n,
        pre.reqs@[r].rec@ == post.reqs@[r].rec@,
        spec_ran_count(pre.reqs@[r].steps@) == 0,
        post.reqs@[r].live@[c].is_some(),
        post.reqs@[r].live@[c] == pre.reqs@[r].live@[c],
        ({
            let lb = post.reqs@[r].live@[c].unwrap() as int;
            &&& 0 <= lb < pre.blocks@.len()
            &&& post.blocks@[lb].val@[0] == pre.blocks@[lb].val@[0]
        }),
{
    lemma_spec_fault_kept_blocks(pre, post);
    reveal(spec_fault);
    reveal(Contexts::priv_unique);
    let nc = pre.decls@.len() as int;
    let ni = pre.num_indices as int;
    let bs = pre.block_size as int;
    let nr = pre.reqs@.len() as int;
    assert(post.spec_reqs() == post.reqs@);
    assert(post.spec_blocks() == post.blocks@);
    assert(!spec_fault_invalid(pre, r));
    assert(pre.reqs@[r].state == RequestState::Running);
    assert(pre.has_overwritten_spec());
    if spec_fault_lost(pre, r) {
        assert(spec_ran_count(pre.reqs@[r].steps@) == 0);
    } else {
        assert(pre.reqs@[r].steps@.len() == 0);
        assert(spec_ran_count(pre.reqs@[r].steps@) == 0);
    }
    let lb = post.reqs@[r].live@[c].unwrap();
    assert((lb as int) < pre.blocks@.len());
    assert(post.spec_holds_live(r, lb as int));
    assert(post.spec_holds(r, lb as int));
    assert(post.blocks@[lb as int].state == BlockState::Private);
    assert(!(exists|r2: int, c2: int, k2: int|
        0 <= r2 < nr && spec_fault_kept(pre, r2)
        && 0 <= c2 < nc && pre.decls@[c2].kind == Kind::Append
        && 0 <= k2 < ni
        && pre.reqs@[r2].tab@[c2]@[k2] == Some(lb)
        && pre.blocks@[lb as int].state == BlockState::Private
        && k2 * bs + 0 >= pre.reqs@[r2].n as int)) by {
        if exists|r2: int, c2: int, k2: int|
            0 <= r2 < nr && spec_fault_kept(pre, r2)
            && 0 <= c2 < nc && pre.decls@[c2].kind == Kind::Append
            && 0 <= k2 < ni
            && pre.reqs@[r2].tab@[c2]@[k2] == Some(lb)
            && pre.blocks@[lb as int].state == BlockState::Private
            && k2 * bs + 0 >= pre.reqs@[r2].n as int
        {
            let (r2, c2, k2) = choose|r2: int, c2: int, k2: int|
                0 <= r2 < nr && spec_fault_kept(pre, r2)
                && 0 <= c2 < nc && pre.decls@[c2].kind == Kind::Append
                && 0 <= k2 < ni
                && pre.reqs@[r2].tab@[c2]@[k2] == Some(lb)
                && pre.blocks@[lb as int].state == BlockState::Private
                && k2 * bs + 0 >= pre.reqs@[r2].n as int;
            assert(pre.spec_holds_tab(r2, lb as int));
            assert(pre.spec_holds(r2, lb as int));
            assert(r2 == r);
        }
    };
}

#[verifier::rlimit(30)]
proof fn lemma_spec_fault_req_at(pre: Contexts, post: Contexts, r: int)
    requires
        spec_inv(pre),
        spec_fault(pre, post),
        0 <= r < pre.reqs@.len(),
        forall|rr: int, b: int|
            0 <= rr < pre.reqs@.len() && 0 <= b < pre.blocks@.len()
            && !spec_fault_invalid(pre, rr)
            && #[trigger] post.spec_holds(rr, b) ==> (
                pre.spec_holds(rr, b)
                && post.blocks@[b].state == pre.blocks@[b].state
                && post.blocks@[b].group == pre.blocks@[b].group
            ),
    ensures
        ({
            let nc = post.decls@.len() as int;
            let ni = post.num_indices as int;
            let bs = post.block_size as int;
            let nb = post.blocks@.len() as int;
            let req = post.reqs@[r];
            &&& req.rec@.len() >= 1
            &&& req.state != RequestState::Done ==> req.rec@.len() < post.max_len as int
            &&& req.state != RequestState::Running ==> {
                &&& req.n == 0
                &&& req.steps@.len() == 0
                &&& forall|c: int, k: int| 0 <= c < nc && 0 <= k < ni ==> req.tab@[c]@[k].is_none()
                &&& forall|c: int| 0 <= c < nc ==> req.live@[c].is_none()
            }
            &&& req.state == RequestState::Running ==> {
                &&& (req.n as int) < req.rec@.len()
                &&& (req.n as int) < post.max_len as int
                &&& req.steps@.len() <= post.max_in_flight as nat
                &&& spec_upper(req) <= post.max_len as int
                &&& forall|c: int| 0 <= c < nc && post.decls@[c].kind == Kind::Append ==> {
                    &&& req.live@[c].is_none()
                    &&& forall|k: int| 0 <= k < ni ==>
                        match #[trigger] req.tab@[c]@[k] {
                            Some(b) => {
                                &&& (b as int) < nb
                                &&& post.blocks@[b as int].state != BlockState::Free
                                &&& post.blocks@[b as int].group == Some(req.group)
                                &&& k * bs < spec_upper(req)
                                &&& ((k + 1) * bs > req.n as int ==> post.blocks@[b as int].state == BlockState::Private)
                            }
                            None => true,
                        }
                }
                &&& forall|c: int| 0 <= c < nc && post.decls@[c].kind == Kind::Overwrite ==> {
                    &&& match req.live@[c] {
                        Some(lb) => (lb as int) < nb && post.blocks@[lb as int].state == BlockState::Private
                            && post.blocks@[lb as int].group == Some(req.group),
                        None => false,
                    }
                    &&& forall|k: int| 0 <= k < ni ==>
                        match #[trigger] req.tab@[c]@[k] {
                            Some(b) => (b as int) < nb && post.blocks@[b as int].state == BlockState::Shared
                                && post.blocks@[b as int].group == Some(req.group),
                            None => true,
                        }
                }
            }
        }),
{
    let nc = pre.decls@.len() as int;
    let ni = pre.num_indices as int;
    let bs = pre.block_size as int;
    let nb = pre.blocks@.len() as int;
    assert(
        post.decls@ == pre.decls@
        && post.num_indices == pre.num_indices
        && post.block_size == pre.block_size
        && post.max_len == pre.max_len
        && post.max_in_flight == pre.max_in_flight
        && post.blocks@.len() == pre.blocks@.len()
        && post.reqs@.len() == pre.reqs@.len()
        && post.reqs@[r].tab@.len() == nc
        && post.reqs@[r].live@.len() == nc
        && (forall|c: int| 0 <= c < nc ==> (#[trigger] post.reqs@[r].tab@[c])@.len() == ni)
        && (if spec_fault_invalid(pre, r) {
            &&& post.reqs@[r].state == RequestState::Waiting
            &&& post.reqs@[r].rec@ == pre.reqs@[r].rec@
            &&& post.reqs@[r].n == 0
            &&& post.reqs@[r].group == pre.reqs@[r].group
            &&& post.reqs@[r].steps@.len() == 0
            &&& spec_req_empty_cells(post.reqs@[r], nc, ni)
        } else if spec_fault_kept(pre, r) {
            &&& post.reqs@[r].state == RequestState::Running
            &&& post.reqs@[r].rec@ == pre.reqs@[r].rec@
            &&& post.reqs@[r].n == pre.reqs@[r].n
            &&& post.reqs@[r].group == pre.reqs@[r].group
            &&& post.reqs@[r].live@ == pre.reqs@[r].live@
            &&& post.reqs@[r].steps@.len() == 0
            &&& forall|c: int, k: int| 0 <= c < nc && 0 <= k < ni ==> {
                if pre.decls@[c].kind == Kind::Append && k * bs >= pre.reqs@[r].n as int {
                    (#[trigger] post.reqs@[r].tab@[c]@[k]).is_none()
                } else {
                    (#[trigger] post.reqs@[r].tab@[c]@[k]) == pre.reqs@[r].tab@[c]@[k]
                }
            }
        } else {
            post.reqs@[r] == pre.reqs@[r]
        })
    ) by {
        reveal(spec_fault);
        assert(post.spec_reqs()[r] == post.reqs@[r]);
    };

    if post.reqs@[r].state == RequestState::Running {
        assert(!spec_fault_invalid(pre, r));
        assert(pre.reqs@[r].state == RequestState::Running);
        assert(post.reqs@[r].steps@.len() == 0);
        assert(spec_sum_bounds(post.reqs@[r].steps@) == 0);
        assert(spec_upper(post.reqs@[r]) == post.reqs@[r].n as int);
        assert forall|c: int, k: int| 0 <= c < nc && 0 <= k < ni implies
            match #[trigger] post.reqs@[r].tab@[c]@[k] {
                Some(b) => (b as int) < nb
                    && post.blocks@[b as int].state == pre.blocks@[b as int].state
                    && post.blocks@[b as int].group == pre.blocks@[b as int].group
                    && (pre.decls@[c].kind == Kind::Append ==> k * bs < post.reqs@[r].n as int),
                None => true,
            }
        by {
            if let Some(b) = post.reqs@[r].tab@[c]@[k] {
                assert(pre.reqs@[r].tab@[c]@[k] == Some(b));
                if pre.decls@[c].kind == Kind::Append {
                    if spec_fault_kept(pre, r) {
                        assert(k * bs < pre.reqs@[r].n as int);
                    } else {
                        assert(pre.reqs@[r].steps@.len() == 0);
                        assert(spec_sum_bounds(pre.reqs@[r].steps@) == 0);
                        assert(spec_upper(pre.reqs@[r]) == pre.reqs@[r].n as int);
                        assert(k * bs < pre.reqs@[r].n as int);
                    }
                } else {
                    assert(pre.decls@[c].kind == Kind::Overwrite);
                }
                assert((b as int) < nb);
                assert(post.spec_holds_tab(r, b as int));
                assert(post.spec_holds(r, b as int));
            }
        };
        assert forall|c: int| 0 <= c < nc implies
            match #[trigger] post.reqs@[r].live@[c] {
                Some(lb) => (lb as int) < nb && post.blocks@[lb as int].state == pre.blocks@[lb as int].state
                    && post.blocks@[lb as int].group == pre.blocks@[lb as int].group,
                None => true,
            }
        by {
            if let Some(lb) = post.reqs@[r].live@[c] {
                assert(pre.reqs@[r].live@[c] == Some(lb));
                assert(pre.decls@[c].kind == Kind::Overwrite);
                assert((lb as int) < nb);
                assert(post.spec_holds_live(r, lb as int));
                assert(post.spec_holds(r, lb as int));
            }
        };
    }
}

proof fn lemma_spec_fault_req(pre: Contexts, post: Contexts)
    requires
        spec_inv(pre),
        spec_fault(pre, post),
    ensures
        post.req_inv(),
{
    lemma_spec_fault_kept_blocks(pre, post);
    assert(
        post.reqs@.len() == pre.reqs@.len()
        && post.decls@ == pre.decls@
        && post.num_indices == pre.num_indices
        && post.block_size == pre.block_size
        && post.max_len == pre.max_len
        && post.max_in_flight == pre.max_in_flight
        && post.blocks@.len() == pre.blocks@.len()
    ) by {
        reveal(spec_fault);
    };
    let nc = post.decls@.len() as int;
    let ni = post.num_indices as int;
    let bs = post.block_size as int;
    let nb = post.blocks@.len() as int;
    let nr = post.reqs@.len() as int;

    assert(post.req_inv()) by {
        assert forall|r: int| 0 <= r < nr implies {
            let req = #[trigger] post.reqs@[r];
            &&& req.rec@.len() >= 1
            &&& req.state != RequestState::Done ==> req.rec@.len() < post.max_len as int
            &&& req.state != RequestState::Running ==> {
                &&& req.n == 0
                &&& req.steps@.len() == 0
                &&& forall|c: int, k: int| 0 <= c < nc && 0 <= k < ni ==> req.tab@[c]@[k].is_none()
                &&& forall|c: int| 0 <= c < nc ==> req.live@[c].is_none()
            }
            &&& req.state == RequestState::Running ==> {
                &&& (req.n as int) < req.rec@.len()
                &&& (req.n as int) < post.max_len as int
                &&& req.steps@.len() <= post.max_in_flight as nat
                &&& spec_upper(req) <= post.max_len as int
                &&& forall|c: int| 0 <= c < nc && post.decls@[c].kind == Kind::Append ==> {
                    &&& req.live@[c].is_none()
                    &&& forall|k: int| 0 <= k < ni ==>
                        match #[trigger] req.tab@[c]@[k] {
                            Some(b) => {
                                &&& (b as int) < nb
                                &&& post.blocks@[b as int].state != BlockState::Free
                                &&& post.blocks@[b as int].group == Some(req.group)
                                &&& k * bs < spec_upper(req)
                                &&& ((k + 1) * bs > req.n as int ==> post.blocks@[b as int].state == BlockState::Private)
                            }
                            None => true,
                        }
                }
                &&& forall|c: int| 0 <= c < nc && post.decls@[c].kind == Kind::Overwrite ==> {
                    &&& match req.live@[c] {
                        Some(lb) => (lb as int) < nb && post.blocks@[lb as int].state == BlockState::Private
                            && post.blocks@[lb as int].group == Some(req.group),
                        None => false,
                    }
                    &&& forall|k: int| 0 <= k < ni ==>
                        match #[trigger] req.tab@[c]@[k] {
                            Some(b) => (b as int) < nb && post.blocks@[b as int].state == BlockState::Shared
                                && post.blocks@[b as int].group == Some(req.group),
                            None => true,
                        }
                }
            }
        } by {
            lemma_spec_fault_req_at(pre, post, r);
        };
    };
}

proof fn lemma_spec_fault_step(pre: Contexts, post: Contexts)
    requires
        spec_inv(pre),
        spec_fault(pre, post),
    ensures
        post.step_inv(),
{
    lemma_spec_fault_kept_blocks(pre, post);
    reveal(spec_fault);
    reveal(Contexts::step_inv);
    let nc = pre.decls@.len() as int;
    let ni = pre.num_indices as int;
    let bs = pre.block_size as int;
    let nb = pre.blocks@.len() as int;
    let nr = pre.reqs@.len() as int;
    assert(post.spec_reqs() == post.reqs@);
    assert(post.spec_blocks() == post.blocks@);

    assert forall|r: int| 0 <= r < nr && (#[trigger] post.reqs@[r]).state == RequestState::Running implies {
        let req = post.reqs@[r];
        &&& req.steps@.len() == 0
        &&& forall|c: int, k: int|
            0 <= c < nc && post.decls@[c].kind == Kind::Append && 0 <= k < ni
            && step_index(k, req.n as int, spec_upper(req), bs) ==>
            match #[trigger] req.tab@[c]@[k] {
                Some(b) => (b as int) < nb && post.blocks@[b as int].state == BlockState::Private,
                None => false,
            }
    } by {
        assert(!spec_fault_invalid(pre, r));
        assert(pre.reqs@[r].state == RequestState::Running);
        assert(post.reqs@[r].steps@.len() == 0);
        assert(spec_sum_bounds(post.reqs@[r].steps@) == 0);
        assert(spec_upper(post.reqs@[r]) == post.reqs@[r].n as int);
        assert(post.reqs@[r].n == pre.reqs@[r].n);
        assert forall|c: int, k: int|
            0 <= c < nc && post.decls@[c].kind == Kind::Append && 0 <= k < ni
            && step_index(k, post.reqs@[r].n as int, post.reqs@[r].n as int, bs)
        implies match #[trigger] post.reqs@[r].tab@[c]@[k] {
            Some(b) => (b as int) < nb && post.blocks@[b as int].state == BlockState::Private,
            None => false,
        } by {
            assert(k * bs < pre.reqs@[r].n as int);
            assert(pre.reqs@[r].n as int <= spec_upper(pre.reqs@[r]));
            assert(step_index(k, pre.reqs@[r].n as int, spec_upper(pre.reqs@[r]), bs));
            assert(post.reqs@[r].tab@[c]@[k] == pre.reqs@[r].tab@[c]@[k]);
            let b = pre.reqs@[r].tab@[c]@[k].unwrap();
            assert(post.spec_holds_tab(r, b as int));
            assert(post.spec_holds(r, b as int));
            assert(post.blocks@[b as int].state == BlockState::Private);
        };
    };
}

#[verifier::rlimit(30)]
proof fn lemma_spec_fault_content(pre: Contexts, post: Contexts)
    requires
        spec_inv(pre),
        spec_fault(pre, post),
    ensures
        post.content_inv(),
{
    lemma_spec_fault_step(pre, post);
    reveal(Contexts::content_inv);
    reveal(Contexts::step_inv);
    let nc = pre.decls@.len() as int;
    let bs = pre.block_size as int;
    let nr = pre.reqs@.len() as int;
    assert(post.reqs@.len() == nr && post.decls@ == pre.decls@ && post.ver == pre.ver && post.block_size == pre.block_size) by {
        reveal(spec_fault);
    };

    assert forall|r: int| 0 <= r < nr && (#[trigger] post.reqs@[r]).state == RequestState::Running implies {
        let req = post.reqs@[r];
        let dn = spec_dev_n(req);
        let drec = spec_dev_rec(req);
        &&& forall|c: int, i: int|
            0 <= c < nc && post.decls@[c].kind == Kind::Append && 0 <= i < dn ==>
            match #[trigger] req.tab@[c]@[block_of(i, bs)] {
                Some(b) => post.blocks@[b as int].val@[slot_of(i, bs)]
                    == Some(pos_content(post.ver as nat, c as nat, post.decls@[c].by_content, drec, i)),
                None => true,
            }
        &&& forall|c: int|
            0 <= c < nc && post.decls@[c].kind == Kind::Overwrite ==>
            match req.live@[c] {
                Some(lb) =>
                    post.blocks@[lb as int].val@[0] == Some(state_at(post.ver as nat, c as nat, drec, dn)),
                None => false,
            }
    } by {
        assert(post.reqs@[r].steps@.len() == 0 && pre.reqs@[r].state == RequestState::Running) by {
            reveal(spec_fault);
            if pre.reqs@[r].steps@.len() >= 1 {
                assert(spec_fault_lost(pre, r));
            }
        };
        assert(spec_ran_count(post.reqs@[r].steps@) == 0);
        assert(spec_dev_n(post.reqs@[r]) == post.reqs@[r].n as int);
        assert(spec_dev_rec(post.reqs@[r]) == post.reqs@[r].rec@);
        lemma_step_chain_bounds(pre.reqs@[r], pre.max_len as int);
        let pre_dn = spec_dev_n(pre.reqs@[r]);
        let pre_drec = spec_dev_rec(pre.reqs@[r]);
        assert forall|c: int, i: int|
            0 <= c < nc && post.decls@[c].kind == Kind::Append && 0 <= i < post.reqs@[r].n as int
        implies match #[trigger] post.reqs@[r].tab@[c]@[block_of(i, bs)] {
            Some(b) => post.blocks@[b as int].val@[slot_of(i, bs)]
                == Some(pos_content(post.ver as nat, c as nat, post.decls@[c].by_content, post.reqs@[r].rec@, i)),
            None => true,
        } by {
            if let Some(b) = post.reqs@[r].tab@[c]@[block_of(i, bs)] {
                lemma_spec_fault_kept_append_val_eq(pre, post, r, c, i, b);
                assert(i < pre_dn);
                assert(pre.blocks@[b as int].val@[slot_of(i, bs)]
                    == Some(pos_content(pre.ver as nat, c as nat, pre.decls@[c].by_content, pre_drec, i)));
                if pre.decls@[c].by_content {
                    assert(pre_drec.subrange(0, pre.reqs@[r].rec@.len() as int)[i] == pre.reqs@[r].rec@[i]);
                    assert(pre_drec[i] == pre.reqs@[r].rec@[i]);
                } else {
                    assert(pre_drec.subrange(0, i + 1) =~= pre.reqs@[r].rec@.subrange(0, i + 1));
                }
            }
        };
        assert forall|c: int| 0 <= c < nc && post.decls@[c].kind == Kind::Overwrite implies
            match #[trigger] post.reqs@[r].live@[c] {
                Some(lb) => post.blocks@[lb as int].val@[0]
                    == Some(state_at(post.ver as nat, c as nat, post.reqs@[r].rec@, post.reqs@[r].n as int)),
                None => false,
            }
        by {
            lemma_spec_fault_kept_live_val_eq(pre, post, r, c);
            assert(spec_dev_n(pre.reqs@[r]) == pre.reqs@[r].n as int);
            assert(spec_dev_rec(pre.reqs@[r]) == pre.reqs@[r].rec@);
        };
    };
}

proof fn lemma_spec_fault_retained(pre: Contexts, post: Contexts)
    requires
        spec_inv(pre),
        spec_fault(pre, post),
    ensures
        post.retained_inv(),
{
    reveal(spec_fault);
    reveal(Contexts::retained_inv);
    let nc = pre.decls@.len() as int;
    let ni = pre.num_indices as int;
    let bs = pre.block_size as int;
    let nr = pre.reqs@.len() as int;
    assert(post.spec_reqs() == post.reqs@);

    assert forall|r: int| 0 <= r < nr && (#[trigger] post.reqs@[r]).state == RequestState::Running implies {
        let req = post.reqs@[r];
        forall|c: int, i: int|
            0 <= c < nc && post.decls@[c].kind == Kind::Append && 0 <= i < req.n as int
            && reads_pos(post.decls@[c].window as nat, req.n as nat, i as nat) ==>
            (#[trigger] req.tab@[c]@[block_of(i, bs)]).is_some()
    } by {
        assert(!spec_fault_invalid(pre, r));
        assert(pre.reqs@[r].state == RequestState::Running);
        assert forall|c: int, i: int|
            0 <= c < nc && post.decls@[c].kind == Kind::Append && 0 <= i < post.reqs@[r].n as int
            && reads_pos(post.decls@[c].window as nat, post.reqs@[r].n as nat, i as nat)
        implies (#[trigger] post.reqs@[r].tab@[c]@[block_of(i, bs)]).is_some() by {
            lemma_div_mod_bounds(i, bs, post.max_len as int, ni);
            let k = block_of(i, bs);
            assert(k * bs <= i < post.reqs@[r].n as int);
            assert(post.reqs@[r].tab@[c]@[k] == pre.reqs@[r].tab@[c]@[k]);
        };
    };
}

#[verifier::rlimit(30)]
proof fn lemma_spec_fault_priv(pre: Contexts, post: Contexts)
    requires
        spec_inv(pre),
        spec_fault(pre, post),
    ensures
        post.priv_unique(),
{
    lemma_spec_fault_kept_blocks(pre, post);
    reveal(spec_fault);
    reveal(Contexts::priv_unique);
    let nc = pre.decls@.len() as int;
    let ni = pre.num_indices as int;
    let nb = pre.blocks@.len() as int;
    let nr = pre.reqs@.len() as int;
    assert(post.spec_reqs() == post.reqs@);
    assert(post.spec_blocks() == post.blocks@);

    assert forall|r: int, b: int| 0 <= r < nr && 0 <= b < nb && #[trigger] post.spec_holds(r, b)
        implies !spec_fault_invalid(pre, r) && pre.spec_holds(r, b)
            && post.blocks@[b].state == pre.blocks@[b].state
    by {
        assert(!spec_fault_invalid(pre, r)) by {
            if spec_fault_invalid(pre, r) {
                assert(!post.spec_holds_live(r, b));
                assert(!post.spec_holds_tab(r, b));
            }
        };
    };
    assert forall|r: int, c1: int, c2: int, k1: int, k2: int|
        0 <= r < nr && 0 <= c1 < nc && 0 <= c2 < nc && 0 <= k1 < ni && 0 <= k2 < ni
    implies match #[trigger] post.reqs@[r].tab@[c1]@[k1] {
        Some(b) => (#[trigger] post.reqs@[r].tab@[c2]@[k2] == Some(b)
            && (b as int) < nb && post.blocks@[b as int].state == BlockState::Private)
            ==> (c1 == c2 && k1 == k2),
        None => true,
    } by {
        if let Some(b) = post.reqs@[r].tab@[c1]@[k1] {
            if post.reqs@[r].tab@[c2]@[k2] == Some(b) && (b as int) < nb && post.blocks@[b as int].state == BlockState::Private {
                assert(post.spec_holds_tab(r, b as int));
                assert(post.spec_holds(r, b as int));
                assert(!spec_fault_invalid(pre, r));
                assert(pre.blocks@[b as int].state == BlockState::Private);
                assert(pre.reqs@[r].tab@[c1]@[k1] == Some(b));
                assert(pre.reqs@[r].tab@[c2]@[k2] == Some(b));
            }
        }
    };
    assert forall|r: int, c1: int, c2: int|
        0 <= r < nr && 0 <= c1 < nc && 0 <= c2 < nc && c1 != c2
    implies match #[trigger] post.reqs@[r].live@[c1] {
        Some(b) => #[trigger] post.reqs@[r].live@[c2] != Some(b),
        None => true,
    } by {
        if let Some(b) = post.reqs@[r].live@[c1] {
            assert(!spec_fault_invalid(pre, r));
            assert(pre.reqs@[r].live@[c1] == Some(b));
            assert(post.reqs@[r].live@[c2] == pre.reqs@[r].live@[c2]);
        }
    };
    assert forall|r: int, c1: int, c2: int, k: int|
        0 <= r < nr && 0 <= c1 < nc && 0 <= c2 < nc && 0 <= k < ni
    implies match #[trigger] post.reqs@[r].live@[c1] {
        Some(b) => #[trigger] post.reqs@[r].tab@[c2]@[k] != Some(b),
        None => true,
    } by {
        if let Some(b) = post.reqs@[r].live@[c1] {
            assert(!spec_fault_invalid(pre, r));
            assert(pre.reqs@[r].live@[c1] == Some(b));
            if post.reqs@[r].tab@[c2]@[k] == Some(b) {
                assert(pre.reqs@[r].tab@[c2]@[k] == Some(b));
            }
        }
    };
}

proof fn lemma_spec_fault_preserves_inv(pre: Contexts, post: Contexts)
    requires
        spec_inv(pre),
        spec_fault(pre, post),
    ensures
        spec_inv(post),
        spec_handoff_keeps(pre, post),
        spec_fault_keeps(pre, post),
        spec_recorded(pre, post),
{
    lemma_spec_fault_block_count(pre, post);
    lemma_spec_fault_req(pre, post);
    lemma_spec_fault_step(pre, post);
    lemma_spec_fault_content(pre, post);
    lemma_spec_fault_retained(pre, post);
    lemma_spec_fault_priv(pre, post);
}

// ---------------------------------------------------------------------------
// Move
// ---------------------------------------------------------------------------

proof fn lemma_spec_move_not_fault(pre: Contexts, post: Contexts, r: usize, g2: usize)
    requires
        spec_move(pre, post, r, g2),
    ensures
        !spec_fault(pre, post),
{
    reveal(spec_move);
    reveal(spec_fault);
    if spec_fault(pre, post) {
        assert(post.reqs@[r as int].group == pre.reqs@[r as int].group);
    }
}

proof fn lemma_spec_move_other_blocks(pre: Contexts, post: Contexts, r: usize, g2: usize)
    requires
        spec_inv(pre),
        spec_move(pre, post, r, g2),
        pre.reqs@[r as int].state == RequestState::Running,
    ensures
        forall|rr: int, b: int|
            0 <= rr < post.reqs@.len() && rr != r as int && 0 <= b < pre.blocks@.len() && #[trigger] pre.spec_holds(rr, b)
            ==> post.blocks@[b] == pre.blocks@[b],
{
    reveal(spec_move);
    reveal(Contexts::priv_unique);
    pre.lemma_wf_implies_isolated();
    let nb = pre.blocks@.len() as int;
    assert forall|rr: int, b: int|
        0 <= rr < post.reqs@.len() && rr != r as int && 0 <= b < nb && #[trigger] pre.spec_holds(rr, b)
    implies post.blocks@[b] == pre.blocks@[b] by {
        assert(pre.blocks@[b].state != BlockState::Free);
        if pre.blocks@[b].state == BlockState::Private && pre.spec_holds(r as int, b) {
            assert(rr == r as int);
        }
    };
}

#[verifier::spinoff_prover]
#[verifier::rlimit(30)]
proof fn lemma_spec_move_count(pre: Contexts, post: Contexts, r: usize, g2: usize)
    requires
        spec_inv(pre),
        spec_move(pre, post, r, g2),
    ensures
        post.state_config_wf(),
        post.count_inv(),
        spec_handoff_keeps(pre, post),
        spec_recorded(pre, post),
{
    reveal(spec_move);
    let nb = pre.blocks@.len() as int;
    assert(post.spec_reqs() == post.reqs@);
    assert(post.spec_blocks() == post.blocks@);

    assert(post.state_config_wf());

    if pre.reqs@[r as int].state == RequestState::Waiting {
        assert(post.count_inv()) by {
            assert(post.free_set() =~= pre.free_set());
            assert forall|g: int| 0 <= g < post.caps@.len() implies
                post.used@[g] as nat == post.group_used_set(g).len()
                && post.used@[g] <= post.caps@[g]
            by {
                assert(post.group_used_set(g) =~= pre.group_used_set(g));
                assert(pre.used@[g] as nat == pre.group_used_set(g).len());
                assert(post.used@[g] == pre.used@[g]);
            };
        };
    } else {
        assert forall|b: int| 0 <= b < nb && pre.blocks@[b].state == BlockState::Free
            && post.blocks@[b].state != BlockState::Free implies
            post.blocks@[b].group == Some(g2)
        by {};
        assert forall|b: int| 0 <= b < nb && pre.blocks@[b].state != BlockState::Free
            && post.blocks@[b].state != BlockState::Free implies
            post.blocks@[b].group == pre.blocks@[b].group
        by {};
        lemma_spec_alloc_preserves_count_inv(pre, post, g2 as int);
    }
    lemma_same_rec_recorded(pre, post);
}

proof fn lemma_spec_move_block_at(pre: Contexts, post: Contexts, r: usize, g2: usize, b: int)
    requires
        spec_inv(pre),
        spec_move(pre, post, r, g2),
        0 <= b < pre.blocks@.len(),
    ensures
        ({
            let bs = post.block_size as int;
            let blk = post.blocks@[b];
            &&& blk.val@.len() == bs
            &&& match blk.state {
                BlockState::Free => blk.group.is_none() && blk.key.is_none() && blk.val@ =~= blank_val(bs as nat),
                BlockState::Private => {
                    &&& match blk.group { Some(bg) => (bg as int) < post.caps@.len(), None => false }
                    &&& blk.key.is_none()
                }
                BlockState::Shared => {
                    &&& match blk.group { Some(bg) => (bg as int) < post.caps@.len(), None => false }
                    &&& match blk.key { Some(k) => post.valid_key(k.spec_view()) && blk.val@ =~= key_content(k.spec_view(), bs as nat), None => false }
                }
            }
        }),
{
    reveal(spec_move);
    let nc = pre.decls@.len() as int;
    let ni = pre.num_indices as int;
    let bs = pre.block_size as int;
    let nb = pre.blocks@.len() as int;
    assert(post.spec_reqs() == post.reqs@);
    assert(post.spec_blocks() == post.blocks@);

    let ob = pre.blocks@[b];
    let pb = post.blocks@[b];
    if pre.reqs@[r as int].state == RequestState::Waiting {
        assert(pb == ob);
        if pb.state == BlockState::Shared {
            assert(pre.valid_key(ob.key.unwrap().spec_view()));
        }
    } else if ob.state == BlockState::Free && pb.state == BlockState::Shared {
        let (c, k, src) = choose|c: int, k: int, src: usize|
            0 <= c < nc && 0 <= k < ni
            && pre.reqs@[r as int].tab@[c]@[k] == Some(src)
            && (src as int) < nb
            && pre.blocks@[src as int].state == BlockState::Shared
            && pre.blocks@[src as int].key.is_some()
            && !pre.has_shared_key(g2, pre.blocks@[src as int].key.unwrap().spec_view())
            && spec_shared_matches(post, g2, b as usize, pre.blocks@[src as int].key.unwrap().spec_view())
            && pb.val@ == pre.blocks@[src as int].val@;
        let sk = pre.blocks@[src as int].key.unwrap().spec_view();
        assert(pre.valid_key(sk));
        assert(post.valid_key(pb.key.unwrap().spec_view()));
        assert(pb.val@ =~= key_content(pb.key.unwrap().spec_view(), bs as nat));
    } else if pb.state == BlockState::Shared {
        assert(pb == ob);
        assert(pre.valid_key(ob.key.unwrap().spec_view()));
    }
}

proof fn lemma_spec_move_block(pre: Contexts, post: Contexts, r: usize, g2: usize)
    requires
        spec_inv(pre),
        spec_move(pre, post, r, g2),
    ensures
        post.block_inv(),
{
    assert(post.blocks@.len() == pre.blocks@.len()) by { reveal(spec_move); };
    let nb = pre.blocks@.len() as int;
    let bs = post.block_size as int;
    assert forall|b: int| 0 <= b < nb implies {
        let blk = #[trigger] post.blocks@[b];
        &&& blk.val@.len() == bs
        &&& match blk.state {
            BlockState::Free => blk.group.is_none() && blk.key.is_none() && blk.val@ =~= blank_val(bs as nat),
            BlockState::Private => {
                &&& match blk.group { Some(bg) => (bg as int) < post.caps@.len(), None => false }
                &&& blk.key.is_none()
            }
            BlockState::Shared => {
                &&& match blk.group { Some(bg) => (bg as int) < post.caps@.len(), None => false }
                &&& match blk.key { Some(k) => post.valid_key(k.spec_view()) && blk.val@ =~= key_content(k.spec_view(), bs as nat), None => false }
            }
        }
    } by {
        lemma_spec_move_block_at(pre, post, r, g2, b);
    };
}

#[verifier::rlimit(30)]
proof fn lemma_spec_move_req(pre: Contexts, post: Contexts, r: usize, g2: usize)
    requires
        spec_inv(pre),
        spec_move(pre, post, r, g2),
    ensures
        post.req_inv(),
{
    reveal(spec_move);
    let nc = pre.decls@.len() as int;
    let ni = pre.num_indices as int;
    let bs = pre.block_size as int;
    let nb = pre.blocks@.len() as int;
    assert(post.spec_reqs() == post.reqs@);
    assert(post.spec_blocks() == post.blocks@);

    if pre.reqs@[r as int].state == RequestState::Waiting {
        assert(post.req_inv());
    } else {
        lemma_spec_move_other_blocks(pre, post, r, g2);
        assert(post.req_inv()) by {
            assert forall|rr: int| 0 <= rr < post.reqs@.len() && (#[trigger] post.reqs@[rr]).state == RequestState::Running implies {
                let req = post.reqs@[rr];
                &&& (req.n as int) < req.rec@.len()
                &&& (req.n as int) < post.max_len as int
                &&& req.steps@.len() <= post.max_in_flight as nat
                &&& spec_upper(req) <= post.max_len as int
                &&& forall|c: int| 0 <= c < nc && post.decls@[c].kind == Kind::Append ==> {
                    &&& req.live@[c].is_none()
                    &&& forall|k: int| 0 <= k < ni ==>
                        match #[trigger] req.tab@[c]@[k] {
                            Some(b) => {
                                &&& (b as int) < nb
                                &&& post.blocks@[b as int].state != BlockState::Free
                                &&& post.blocks@[b as int].group == Some(req.group)
                                &&& k * bs < spec_upper(req)
                                &&& ((k + 1) * bs > req.n as int ==> post.blocks@[b as int].state == BlockState::Private)
                            }
                            None => true,
                        }
                }
                &&& forall|c: int| 0 <= c < nc && post.decls@[c].kind == Kind::Overwrite ==> {
                    &&& match req.live@[c] {
                        Some(lb) => (lb as int) < nb && post.blocks@[lb as int].state == BlockState::Private
                            && post.blocks@[lb as int].group == Some(req.group),
                        None => false,
                    }
                    &&& forall|k: int| 0 <= k < ni ==>
                        match #[trigger] req.tab@[c]@[k] {
                            Some(b) => (b as int) < nb && post.blocks@[b as int].state == BlockState::Shared
                                && post.blocks@[b as int].group == Some(req.group),
                            None => true,
                        }
                }
            } by {
                if rr == r as int {
                    assert(spec_sum_bounds(pre.reqs@[r as int].steps@) == 0);
                    assert(spec_sum_bounds(post.reqs@[r as int].steps@) == 0);
                    assert(spec_upper(post.reqs@[r as int]) == spec_upper(pre.reqs@[r as int]));
                    assert forall|c: int, k: int| 0 <= c < nc && 0 <= k < ni implies
                        match #[trigger] post.reqs@[rr].tab@[c]@[k] {
                            Some(b) => {
                                let ob = pre.reqs@[r as int].tab@[c]@[k].unwrap();
                                &&& (b as int) < nb
                                &&& (ob as int) < nb
                                &&& post.blocks@[b as int].state == pre.blocks@[ob as int].state
                                &&& post.blocks@[b as int].group == Some(g2)
                            }
                            None => true,
                        }
                    by {
                        if let Some(b) = post.reqs@[rr].tab@[c]@[k] {
                            let ob = pre.reqs@[r as int].tab@[c]@[k].unwrap();
                            if pre.decls@[c].kind == Kind::Append {} else { assert(pre.decls@[c].kind == Kind::Overwrite); }
                            assert((ob as int) < nb);
                        }
                    };
                } else {
                    assert(post.reqs@[rr] == pre.reqs@[rr]);
                    assert forall|c: int, k: int| 0 <= c < nc && 0 <= k < ni implies
                        match #[trigger] post.reqs@[rr].tab@[c]@[k] {
                            Some(b) => (b as int) < nb && post.blocks@[b as int] == pre.blocks@[b as int],
                            None => true,
                        }
                    by {
                        if let Some(b) = post.reqs@[rr].tab@[c]@[k] {
                            if pre.decls@[c].kind == Kind::Append {} else { assert(pre.decls@[c].kind == Kind::Overwrite); }
                            assert((b as int) < nb);
                            assert(pre.spec_holds_tab(rr, b as int));
                            assert(pre.spec_holds(rr, b as int));
                        }
                    };
                    assert forall|c: int| 0 <= c < nc implies
                        match #[trigger] post.reqs@[rr].live@[c] {
                            Some(lb) => (lb as int) < nb && post.blocks@[lb as int] == pre.blocks@[lb as int],
                            None => true,
                        }
                    by {
                        if let Some(lb) = post.reqs@[rr].live@[c] {
                            assert(pre.decls@[c].kind == Kind::Overwrite);
                            assert((lb as int) < nb);
                            assert(pre.spec_holds_live(rr, lb as int));
                            assert(pre.spec_holds(rr, lb as int));
                        }
                    };
                }
            };
        };
    }
}

#[verifier::rlimit(30)]
proof fn lemma_spec_move_step(pre: Contexts, post: Contexts, r: usize, g2: usize)
    requires
        spec_inv(pre),
        spec_move(pre, post, r, g2),
    ensures
        post.step_inv(),
{
    reveal(spec_move);
    reveal(Contexts::step_inv);
    let nc = pre.decls@.len() as int;
    let ni = pre.num_indices as int;
    let bs = pre.block_size as int;
    let nb = pre.blocks@.len() as int;
    assert(post.spec_reqs() == post.reqs@);
    assert(post.spec_blocks() == post.blocks@);

    if pre.reqs@[r as int].state == RequestState::Waiting {
    } else {
        lemma_spec_move_other_blocks(pre, post, r, g2);
        assert forall|rr: int| 0 <= rr < post.reqs@.len() && (#[trigger] post.reqs@[rr]).state == RequestState::Running implies {
            let req = post.reqs@[rr];
            &&& forall|c: int, k: int|
                0 <= c < nc && post.decls@[c].kind == Kind::Append && 0 <= k < ni
                && step_index(k, req.n as int, spec_upper(req), bs) ==>
                match #[trigger] req.tab@[c]@[k] {
                    Some(b) => (b as int) < nb && post.blocks@[b as int].state == BlockState::Private,
                    None => false,
                }
            &&& forall|i: int, j: int|
                0 <= j < i < req.steps@.len() && req.steps@[i].forwarded ==> req.steps@[j].forwarded
            &&& forall|j: int| 0 <= j < req.steps@.len() ==> {
                let s = #[trigger] req.steps@[j];
                let step_top_bound = req.n as int + spec_sum_bounds(req.steps@.subrange(0, j + 1)) as int;
                &&& 1 <= s.bound <= post.max_bound
                &&& s.blocks@.len() == nc
                &&& forall|c: int| 0 <= c < nc ==> (#[trigger] s.blocks@[c])@.len() == ni
                &&& forall|c: int, k: int|
                    0 <= c < nc && post.decls@[c].kind == Kind::Append && 0 <= k < ni
                    && step_index(k, req.n as int, step_top_bound, bs) ==>
                    (#[trigger] s.blocks@[c]@[k]) == req.tab@[c]@[k]
                &&& s.forwarded ==> {
                    let prev_n = if j == 0 { req.n as int } else { req.steps@[j - 1].committed_pos as int };
                    let prev_rec = if j == 0 { req.rec@ } else { req.steps@[j - 1].out@ };
                    &&& s.base as int == prev_n
                    &&& s.top as int == s.base as int + s.bound as int
                    &&& s.base < s.committed_pos
                    &&& s.committed_pos <= s.top
                    &&& s.inputs@.len() == s.top as int
                    &&& s.out@.len() >= prev_rec.len()
                    &&& (s.committed_pos as int) < s.out@.len()
                    &&& s.out@.subrange(0, prev_rec.len() as int) =~= prev_rec
                    &&& s.out@.subrange(0, s.committed_pos as int) =~= s.inputs@.subrange(0, s.committed_pos as int)
                }
            }
        } by {
            if rr == r as int {
                assert(spec_sum_bounds(pre.reqs@[r as int].steps@) == 0);
                assert(spec_sum_bounds(post.reqs@[r as int].steps@) == 0);
                assert(spec_upper(post.reqs@[r as int]) == spec_upper(pre.reqs@[r as int]));
                assert forall|c: int, k: int|
                    0 <= c < nc && post.decls@[c].kind == Kind::Append && 0 <= k < ni
                    && step_index(k, post.reqs@[r as int].n as int, spec_upper(post.reqs@[r as int]), bs)
                implies match #[trigger] post.reqs@[r as int].tab@[c]@[k] {
                    Some(b) => (b as int) < nb && post.blocks@[b as int].state == BlockState::Private,
                    None => false,
                } by {
                    let ob = pre.reqs@[r as int].tab@[c]@[k].unwrap();
                    assert(pre.blocks@[ob as int].state == BlockState::Private);
                    let b = post.reqs@[r as int].tab@[c]@[k].unwrap();
                    assert(post.blocks@[b as int].state == BlockState::Private);
                };
            } else {
                assert(post.reqs@[rr] == pre.reqs@[rr]);
                let req = post.reqs@[rr];
                assert forall|c: int, k: int|
                    0 <= c < nc && post.decls@[c].kind == Kind::Append && 0 <= k < ni
                    && step_index(k, req.n as int, spec_upper(req), bs)
                implies match #[trigger] req.tab@[c]@[k] {
                    Some(b) => (b as int) < nb && post.blocks@[b as int].state == BlockState::Private,
                    None => false,
                } by {
                    let b = pre.reqs@[rr].tab@[c]@[k].unwrap();
                    assert((b as int) < nb);
                    assert(pre.spec_holds_tab(rr, b as int));
                    assert(pre.spec_holds(rr, b as int));
                };
            }
        };
    }
}

#[verifier::rlimit(30)]
proof fn lemma_spec_move_content(pre: Contexts, post: Contexts, r: usize, g2: usize)
    requires
        spec_inv(pre),
        spec_move(pre, post, r, g2),
    ensures
        post.content_inv(),
{
    reveal(spec_move);
    reveal(Contexts::content_inv);
    reveal(Contexts::step_inv);
    let nc = pre.decls@.len() as int;
    let ni = pre.num_indices as int;
    let bs = pre.block_size as int;
    let nb = pre.blocks@.len() as int;
    assert(post.spec_reqs() == post.reqs@);
    assert(post.spec_blocks() == post.blocks@);

    if pre.reqs@[r as int].state == RequestState::Waiting {
    } else {
        lemma_spec_move_other_blocks(pre, post, r, g2);
        assert forall|rr: int| 0 <= rr < post.reqs@.len() && (#[trigger] post.reqs@[rr]).state == RequestState::Running implies {
            let req = post.reqs@[rr];
            let dn = spec_dev_n(req);
            let drec = spec_dev_rec(req);
            &&& forall|c: int, i: int|
                0 <= c < nc && post.decls@[c].kind == Kind::Append && 0 <= i < dn ==>
                match #[trigger] req.tab@[c]@[block_of(i, bs)] {
                    Some(b) => post.blocks@[b as int].val@[slot_of(i, bs)]
                        == Some(pos_content(post.ver as nat, c as nat, post.decls@[c].by_content, drec, i)),
                    None => true,
                }
            &&& forall|c: int|
                0 <= c < nc && post.decls@[c].kind == Kind::Overwrite ==>
                match req.live@[c] {
                    Some(lb) =>
                        post.blocks@[lb as int].val@[0] == Some(state_at(post.ver as nat, c as nat, drec, dn)),
                    None => false,
                }
        } by {
            lemma_step_chain_bounds(pre.reqs@[rr], pre.max_len as int);
            if rr == r as int {
                assert(spec_ran_count(pre.reqs@[r as int].steps@) == 0);
                assert(spec_ran_count(post.reqs@[r as int].steps@) == 0);
                assert(spec_dev_n(post.reqs@[r as int]) == spec_dev_n(pre.reqs@[r as int]));
                assert(spec_dev_rec(post.reqs@[r as int]) == spec_dev_rec(pre.reqs@[r as int]));
            } else {
                assert(post.reqs@[rr] == pre.reqs@[rr]);
            }
            let dn = spec_dev_n(post.reqs@[rr]);
            let drec = spec_dev_rec(post.reqs@[rr]);
            assert forall|c: int, i: int|
                0 <= c < nc && post.decls@[c].kind == Kind::Append && 0 <= i < dn
            implies match #[trigger] post.reqs@[rr].tab@[c]@[block_of(i, bs)] {
                Some(b) => post.blocks@[b as int].val@[slot_of(i, bs)]
                    == Some(pos_content(post.ver as nat, c as nat, post.decls@[c].by_content, drec, i)),
                None => true,
            } by {
                lemma_div_mod_bounds(i, bs, post.max_len as int, ni);
                let k = block_of(i, bs);
                if let Some(b) = post.reqs@[rr].tab@[c]@[k] {
                    if rr == r as int {
                        let ob = pre.reqs@[r as int].tab@[c]@[k].unwrap();
                        assert((ob as int) < nb);
                        assert(post.blocks@[b as int].val@ == pre.blocks@[ob as int].val@);
                    } else {
                        assert((b as int) < nb);
                        assert(pre.spec_holds_tab(rr, b as int));
                        assert(pre.spec_holds(rr, b as int));
                    }
                }
            };
            if rr == r as int {
                assert forall|c: int| 0 <= c < nc && post.decls@[c].kind == Kind::Overwrite implies {
                    match #[trigger] post.reqs@[rr].live@[c] {
                        Some(nlb) => post.blocks@[nlb as int].val@[0]
                            == Some(state_at(post.ver as nat, c as nat, drec, dn)),
                        None => false,
                    }
                } by {
                    let olb = pre.reqs@[r as int].live@[c].unwrap();
                    let nlb = post.reqs@[r as int].live@[c].unwrap();
                    assert((olb as int) < nb);
                    assert(post.blocks@[nlb as int].val@ == pre.blocks@[olb as int].val@);
                };
            } else {
                assert forall|c: int| 0 <= c < nc && post.decls@[c].kind == Kind::Overwrite implies {
                    let lb = post.reqs@[rr].live@[c].unwrap();
                    post.blocks@[lb as int] == pre.blocks@[lb as int]
                } by {
                    let lb = post.reqs@[rr].live@[c].unwrap();
                    assert((lb as int) < nb);
                    assert(pre.spec_holds_live(rr, lb as int));
                    assert(pre.spec_holds(rr, lb as int));
                };
            }
        };
    }
}

proof fn lemma_spec_move_retained(pre: Contexts, post: Contexts, r: usize, g2: usize)
    requires
        spec_inv(pre),
        spec_move(pre, post, r, g2),
    ensures
        post.retained_inv(),
{
    reveal(spec_move);
    reveal(Contexts::retained_inv);
    let nc = pre.decls@.len() as int;
    let ni = pre.num_indices as int;
    let bs = pre.block_size as int;
    assert(post.spec_reqs() == post.reqs@);

    if pre.reqs@[r as int].state == RequestState::Waiting {
    } else {
        assert forall|c: int, i: int|
            0 <= c < nc && post.decls@[c].kind == Kind::Append && 0 <= i < post.reqs@[r as int].n as int
            && reads_pos(post.decls@[c].window as nat, post.reqs@[r as int].n as nat, i as nat)
        implies (#[trigger] post.reqs@[r as int].tab@[c]@[block_of(i, bs)]).is_some() by {
            lemma_div_mod_bounds(i, bs, post.max_len as int, ni);
            let k = block_of(i, bs);
            assert(pre.reqs@[r as int].tab@[c]@[k].is_some());
        };
    }
}

#[verifier::spinoff_prover]
#[verifier::rlimit(80)]
proof fn lemma_spec_move_priv(pre: Contexts, post: Contexts, r: usize, g2: usize)
    requires
        spec_inv(pre),
        spec_move(pre, post, r, g2),
    ensures
        post.priv_unique(),
{
    reveal(spec_move);
    reveal(spec_move_priv_distinct);
    reveal(Contexts::priv_unique);
    let nc = pre.decls@.len() as int;
    let ni = pre.num_indices as int;
    let nb = pre.blocks@.len() as int;
    assert(post.spec_reqs() == post.reqs@);
    assert(post.spec_blocks() == post.blocks@);

    if pre.reqs@[r as int].state == RequestState::Waiting {
        assert forall|rr: int, bb: int| 0 <= rr < post.reqs@.len() && 0 <= bb < nb
            implies post.spec_holds(rr, bb) == pre.spec_holds(rr, bb)
        by {
            if rr != r as int {
                assert(post.reqs@[rr] == pre.reqs@[rr]);
            }
            assert(post.spec_holds_tab(rr, bb) == pre.spec_holds_tab(rr, bb));
            assert(post.spec_holds_live(rr, bb) == pre.spec_holds_live(rr, bb));
        };
    } else {
        lemma_spec_move_other_blocks(pre, post, r, g2);
        pre.lemma_wf_implies_isolated();
        assert forall|rr: int, bb: int| 0 <= rr < post.reqs@.len() && rr != r as int && 0 <= bb < nb
            implies post.spec_holds(rr, bb) == pre.spec_holds(rr, bb)
        by {
            assert(post.reqs@[rr] == pre.reqs@[rr]);
            assert(post.spec_holds_tab(rr, bb) == pre.spec_holds_tab(rr, bb));
            assert(post.spec_holds_live(rr, bb) == pre.spec_holds_live(rr, bb));
        };
        assert forall|bb: int| 0 <= bb < nb && post.blocks@[bb].state == BlockState::Private
            && post.spec_holds(r as int, bb)
        implies pre.blocks@[bb].state == BlockState::Free by {
            if post.spec_holds_live(r as int, bb) {
                let c = choose|c: int| 0 <= c < nc && post.reqs@[r as int].live@[c] == Some(bb as usize);
                assert(pre.decls@[c].kind == Kind::Overwrite);
            } else {
                let (c, k) = choose|c: int, k: int| 0 <= c < nc && 0 <= k < ni
                    && post.reqs@[r as int].tab@[c]@[k] == Some(bb as usize);
                let ob = pre.reqs@[r as int].tab@[c]@[k].unwrap();
                if pre.decls@[c].kind == Kind::Append {} else { assert(pre.decls@[c].kind == Kind::Overwrite); }
                assert((ob as int) < nb);
                assert(pre.blocks@[ob as int].state == BlockState::Private);
            }
        };
        assert forall|r1: int, r2: int, bb: int|
            0 <= r1 < post.reqs@.len() && 0 <= r2 < post.reqs@.len() && 0 <= bb < nb
            && post.blocks@[bb].state == BlockState::Private
            && #[trigger] post.spec_holds(r1, bb) && #[trigger] post.spec_holds(r2, bb)
        implies r1 == r2 by {
            if r1 != r2 {
                if r1 == r as int {
                    assert(pre.blocks@[bb].state == BlockState::Free);
                    assert(pre.spec_holds(r2, bb));
                } else if r2 == r as int {
                    assert(pre.blocks@[bb].state == BlockState::Free);
                    assert(pre.spec_holds(r1, bb));
                } else {
                    assert(pre.spec_holds(r1, bb));
                    assert(pre.spec_holds(r2, bb));
                    assert(post.blocks@[bb] == pre.blocks@[bb]);
                }
            }
        };
        assert forall|rr: int, c1: int, c2: int, k1: int, k2: int|
            0 <= rr < post.reqs@.len() && 0 <= c1 < nc && 0 <= c2 < nc && 0 <= k1 < ni && 0 <= k2 < ni
        implies match #[trigger] post.reqs@[rr].tab@[c1]@[k1] {
            Some(b) => (#[trigger] post.reqs@[rr].tab@[c2]@[k2] == Some(b)
                && (b as int) < nb && post.blocks@[b as int].state == BlockState::Private)
                ==> (c1 == c2 && k1 == k2),
            None => true,
        } by {
            if let Some(b) = post.reqs@[rr].tab@[c1]@[k1] {
                if post.reqs@[rr].tab@[c2]@[k2] == Some(b) && (b as int) < nb && post.blocks@[b as int].state == BlockState::Private {
                    if rr != r as int {
                        assert(post.reqs@[rr] == pre.reqs@[rr]);
                        assert(pre.spec_holds_tab(rr, b as int));
                        assert(pre.spec_holds(rr, b as int));
                        assert(post.blocks@[b as int] == pre.blocks@[b as int]);
                    }
                }
            }
        };
        assert forall|rr: int, c1: int, c2: int|
            0 <= rr < post.reqs@.len() && 0 <= c1 < nc && 0 <= c2 < nc && c1 != c2
        implies match #[trigger] post.reqs@[rr].live@[c1] {
            Some(b) => #[trigger] post.reqs@[rr].live@[c2] != Some(b),
            None => true,
        } by {
            if rr != r as int {
                assert(post.reqs@[rr] == pre.reqs@[rr]);
            }
        };
        assert forall|rr: int, c1: int, c2: int, k: int|
            0 <= rr < post.reqs@.len() && 0 <= c1 < nc && 0 <= c2 < nc && 0 <= k < ni
        implies match #[trigger] post.reqs@[rr].live@[c1] {
            Some(b) => #[trigger] post.reqs@[rr].tab@[c2]@[k] != Some(b),
            None => true,
        } by {
            if rr != r as int {
                assert(post.reqs@[rr] == pre.reqs@[rr]);
            }
        };
    }
}

proof fn lemma_spec_move_preserves_inv(pre: Contexts, post: Contexts, r: usize, g2: usize)
    requires
        spec_inv(pre),
        spec_move(pre, post, r, g2),
    ensures
        spec_inv(post),
        spec_handoff_keeps(pre, post),
        spec_fault_keeps(pre, post),
        spec_recorded(pre, post),
{
    lemma_spec_move_count(pre, post, r, g2);
    lemma_spec_move_block(pre, post, r, g2);
    lemma_spec_move_req(pre, post, r, g2);
    lemma_spec_move_step(pre, post, r, g2);
    lemma_spec_move_content(pre, post, r, g2);
    lemma_spec_move_retained(pre, post, r, g2);
    lemma_spec_move_priv(pre, post, r, g2);
    lemma_spec_move_not_fault(pre, post, r, g2);
}

// ---------------------------------------------------------------------------
// Commit
// ---------------------------------------------------------------------------

proof fn lemma_spec_commit_not_fault(
    pre: Contexts,
    post: Contexts,
    r: usize,
    take_snaps: Seq<bool>,
)
    requires
        spec_inv(pre),
        spec_commit(pre, post, r, take_snaps),
    ensures
        !spec_fault(pre, post),
{
    reveal(spec_commit);
    reveal(spec_fault);
    reveal(Contexts::step_inv);
    let old_req = pre.reqs@[r as int];
    let s = old_req.steps@[0];
    let m: int = s.committed_pos as int;
    let r2: Seq<Token> = s.out@;
    let done: bool = r2.len() >= pre.max_len as int;
    assert(m > old_req.n as int);
    if spec_fault(pre, post) {
        assert(spec_fault_lost(pre, r as int));
        if done {
            assert(post.reqs@[r as int].state == RequestState::Done);
        } else {
            assert(post.reqs@[r as int].n as int == m);
        }
    }
}

proof fn lemma_spec_commit_other_blocks(
    pre: Contexts,
    post: Contexts,
    r: usize,
    take_snaps: Seq<bool>,
)
    requires
        spec_inv(pre),
        spec_commit(pre, post, r, take_snaps),
    ensures
        forall|rr: int, b: int|
            0 <= rr < post.reqs@.len() && rr != r as int && 0 <= b < pre.blocks@.len() && #[trigger] pre.spec_holds(rr, b)
            ==> post.blocks@[b] == pre.blocks@[b],
{
    reveal(spec_commit);
    reveal(Contexts::priv_unique);
    pre.lemma_wf_implies_isolated();
    let nc = pre.decls@.len() as int;
    let ni = pre.num_indices as int;
    let nb = pre.blocks@.len() as int;
    assert forall|rr: int, b: int|
        0 <= rr < post.reqs@.len() && rr != r as int && 0 <= b < nb && #[trigger] pre.spec_holds(rr, b)
    implies post.blocks@[b] == pre.blocks@[b] by {
        assert(pre.blocks@[b].state != BlockState::Free);
        if pre.blocks@[b].state == BlockState::Private {
            assert(!pre.spec_holds(r as int, b));
            assert(!(exists|c: int, k: int| 0 <= c < nc && 0 <= k < ni && pre.reqs@[r as int].tab@[c]@[k] == Some(b as usize))) by {
                if exists|c: int, k: int| 0 <= c < nc && 0 <= k < ni && pre.reqs@[r as int].tab@[c]@[k] == Some(b as usize) {
                    assert(pre.spec_holds_tab(r as int, b));
                }
            };
        }
        assert(post.blocks@[b].val@ =~= pre.blocks@[b].val@);
    };
}

proof fn lemma_spec_commit_arith(
    pre: Contexts,
    post: Contexts,
    r: usize,
    take_snaps: Seq<bool>,
)
    requires
        spec_inv(pre),
        spec_commit(pre, post, r, take_snaps),
    ensures
        ({
            let bs = pre.block_size as int;
            let old_req = pre.reqs@[r as int];
            let post_req = post.reqs@[r as int];
            let s = old_req.steps@[0];
            let rest = old_req.steps@.subrange(1, old_req.steps@.len() as int);
            let m: int = s.committed_pos as int;
            let r2: Seq<Token> = s.out@;
            let reserved: int = m + spec_sum_bounds(rest) as int;
            let written: int = spec_written_max(m, rest);
            let qb: int = (m / bs) * bs;
            let boundary: int = if qb > s.base as int { qb } else { 0 };
            let done: bool = r2.len() >= pre.max_len as int;
            &&& s.base == old_req.n
            &&& (s.base as int) < m
            &&& m <= (s.top as int)
            &&& m < r2.len()
            &&& m <= reserved
            &&& reserved <= spec_upper(old_req)
            &&& reserved <= pre.max_len as int
            &&& m <= spec_dev_n(old_req)
            &&& spec_dev_n(old_req) <= written
            &&& spec_dev_n(old_req) <= spec_upper(old_req)
            &&& r2.len() >= old_req.rec@.len()
            &&& r2.subrange(0, old_req.rec@.len() as int) =~= old_req.rec@
            &&& r2.len() <= spec_dev_rec(old_req).len()
            &&& spec_dev_rec(old_req).subrange(0, r2.len() as int) =~= r2
            &&& r2.subrange(0, m) =~= s.inputs@.subrange(0, m)
            &&& boundary <= m
            &&& (boundary > 0 ==> (boundary >= bs && (boundary as nat) % (bs as nat) == 0))
            &&& forall|p: Seq<Token>| pre.ever@.contains(p) ==> post.ever@.contains(p)
            &&& forall|d: int| 1 <= d <= m ==> post.ever@.contains(r2.subrange(0, d))
            &&& (!done ==> (
                spec_upper(post_req) == reserved
                && spec_dev_n(post_req) == spec_dev_n(old_req)
                && spec_dev_rec(post_req) =~= spec_dev_rec(old_req)
            ))
        }),
{
    reveal(spec_commit);
    reveal(Contexts::step_inv);
    let bs = pre.block_size as int;
    let old_req = pre.reqs@[r as int];
    let post_req = post.reqs@[r as int];
    let s = old_req.steps@[0];
    let rest = old_req.steps@.subrange(1, old_req.steps@.len() as int);
    let m: int = s.committed_pos as int;
    let r2: Seq<Token> = s.out@;
    let reserved: int = m + spec_sum_bounds(rest) as int;
    let written: int = spec_written_max(m, rest);
    let qb: int = (m / bs) * bs;
    let boundary: int = if qb > s.base as int { qb } else { 0 };
    let done: bool = r2.len() >= pre.max_len as int;

    lemma_step_chain_bounds(old_req, pre.max_len as int);
    lemma_sum_bounds_tail(old_req.steps@);
    lemma_ran_count_tail_fwd(old_req.steps@);
    lemma_ran_count_props(old_req.steps@);
    lemma_written_max_props(m, rest);

    let rc = spec_ran_count(old_req.steps@) as int;
    assert(rc >= 1);
    assert(s.top as int == old_req.n as int + s.bound as int);
    assert(reserved <= spec_upper(old_req));
    if rc == 1 {
        assert(spec_dev_n(old_req) == m);
        assert(spec_dev_n(old_req) <= written);
        if !done {
            assert(post_req.steps@ =~= rest);
            assert(spec_ran_count(post_req.steps@) == 0);
            assert(spec_dev_n(post_req) == m);
            assert(spec_dev_rec(post_req) =~= r2);
        }
    } else {
        assert(rc >= 2);
        let last_fwd = old_req.steps@[rc - 1];
        assert(rest[rc - 2] == last_fwd);
        assert(rest[rc - 2].forwarded);
        assert((last_fwd.top as int) <= written);
        assert((last_fwd.committed_pos as int) <= (last_fwd.top as int));
        assert(spec_dev_n(old_req) <= written);
        if !done {
            assert(post_req.steps@ =~= rest);
            assert(spec_ran_count(post_req.steps@) == (rc - 1) as nat);
            assert(post_req.steps@[rc - 2] == last_fwd);
            assert(spec_dev_n(post_req) == spec_dev_n(old_req));
            assert(spec_dev_rec(post_req) =~= spec_dev_rec(old_req));
        }
    }
    if !done {
        assert(post_req.steps@ =~= rest);
        assert(spec_sum_bounds(post_req.steps@) == spec_sum_bounds(rest));
        assert(spec_upper(post_req) == reserved);
    }
    assert(boundary <= m && (boundary > 0 ==> (boundary >= bs && (boundary as nat) % (bs as nat) == 0))) by {
        assert(qb <= m) by (nonlinear_arith) requires bs >= 1, m >= 0, qb == (m / bs) * bs;
        lemma_block_slot_roundtrip(m / bs, 0, bs);
        if qb > s.base as int {
            assert(m / bs >= 1) by (nonlinear_arith) requires bs >= 1, s.base >= 0, (m / bs) * bs > s.base as int;
            assert(qb >= bs) by (nonlinear_arith) requires bs >= 1, m / bs >= 1, qb == (m / bs) * bs;
        }
    };
    lemma_add_prefixes_props(pre.ever@, r2, m as nat);
}

proof fn lemma_spec_commit_block_group(
    pre: Contexts,
    post: Contexts,
    r: usize,
    take_snaps: Seq<bool>,
    b: int,
)
    requires
        spec_inv(pre),
        spec_commit(pre, post, r, take_snaps),
        0 <= b < pre.blocks@.len(),
    ensures
        pre.blocks@[b].state == BlockState::Free && post.blocks@[b].state != BlockState::Free ==>
            post.blocks@[b].group == Some(pre.reqs@[r as int].group),
        pre.blocks@[b].state != BlockState::Free && post.blocks@[b].state != BlockState::Free ==>
            post.blocks@[b].group == pre.blocks@[b].group,
{
    lemma_spec_commit_arith(pre, post, r, take_snaps);
    reveal(spec_commit);
    let nc = pre.decls@.len() as int;
    let ni = pre.num_indices as int;
    let old_req = pre.reqs@[r as int];
    let s = old_req.steps@[0];
    let rest = old_req.steps@.subrange(1, old_req.steps@.len() as int);
    let g = old_req.group;
    let m: int = s.committed_pos as int;
    let r2: Seq<Token> = s.out@;
    let reserved: int = m + spec_sum_bounds(rest) as int;
    let done: bool = r2.len() >= pre.max_len as int;
    assert(pre.spec_reqs() == pre.reqs@);
    assert(pre.spec_blocks() == pre.blocks@);
    assert(pre.spec_decls() == pre.decls@);
    assert(post.spec_blocks() == post.blocks@);

    let ob = pre.spec_blocks()[b];
    let pb = post.spec_blocks()[b];
    if ob.state != BlockState::Free && pb.state != BlockState::Free {
        let is_pub = exists|c: int, k: int|
            0 <= c < nc && 0 <= k < ni
            && old_req.tab@[c]@[k] == Some(b as usize)
            && spec_commit_full(pre, r as int, c, k, m)
            && !spec_commit_dup(pre, r as int, c, k, m, r2);
        let is_freed_append = exists|c: int, k: int|
            0 <= c < nc && 0 <= k < ni
            && old_req.tab@[c]@[k] == Some(b as usize)
            && (spec_commit_dropped(pre, r as int, c, k, m, reserved)
                || spec_commit_dup(pre, r as int, c, k, m, r2));
        let is_own_freed = if done {
            ob.state == BlockState::Private && pre.spec_holds(r as int, b) && !is_pub
        } else {
            is_freed_append
        };
        assert(!is_own_freed);
        if is_pub {
            let (c, k) = choose|c: int, k: int|
                0 <= c < nc && 0 <= k < ni
                && old_req.tab@[c]@[k] == Some(b as usize)
                && spec_commit_full(pre, r as int, c, k, m)
                && !spec_commit_dup(pre, r as int, c, k, m, r2);
            assert(pre.decls@[c].kind == Kind::Append);
            assert(ob.group == Some(g));
        } else {
            assert(pb.group == ob.group);
        }
    }
}

proof fn lemma_spec_commit_basic(
    pre: Contexts,
    post: Contexts,
    r: usize,
    take_snaps: Seq<bool>,
)
    requires
        spec_inv(pre),
        spec_commit(pre, post, r, take_snaps),
    ensures
        spec_same_config(pre, post),
        post.ver == pre.ver,
        spec_counters_match(post),
        (r as int) < pre.reqs@.len(),
        post.reqs@.len() == pre.reqs@.len(),
        spec_room(pre, pre.reqs@[r as int].group as int, spec_alloc_set(pre, post).len()),
        post.reqs@[r as int].group == pre.reqs@[r as int].group,
        post.reqs@[r as int].tab@.len() == pre.decls@.len(),
        post.reqs@[r as int].live@.len() == pre.decls@.len()
            || post.reqs@[r as int].live@ == pre.reqs@[r as int].live@,
        forall|c: int| 0 <= c < pre.decls@.len() ==> (#[trigger] post.reqs@[r as int].tab@[c])@.len() == pre.num_indices as int,
        forall|rr: int| 0 <= rr < pre.reqs@.len() && rr != r as int ==> (#[trigger] post.reqs@[rr]) == pre.reqs@[rr],
        spec_recorded(pre, post),
{
    lemma_spec_commit_arith(pre, post, r, take_snaps);
    reveal(spec_commit);
    assert(pre.spec_reqs() == pre.reqs@);
    assert(post.spec_reqs() == post.reqs@);
    assert forall|rr: int|
        #![trigger pre.spec_reqs()[rr]]
        0 <= rr < pre.spec_reqs().len() && rr < post.spec_reqs().len()
    implies {
        let old_rec = pre.spec_reqs()[rr].rec@;
        let new_rec = post.spec_reqs()[rr].rec@;
        &&& new_rec.len() >= old_rec.len()
        &&& new_rec.subrange(0, old_rec.len() as int) =~= old_rec
    } by {
        if rr != r as int {
            let old_rec = pre.reqs@[rr].rec@;
            assert(old_rec.subrange(0, old_rec.len() as int) =~= old_rec);
        }
    };
}

proof fn lemma_spec_commit_count(
    pre: Contexts,
    post: Contexts,
    r: usize,
    take_snaps: Seq<bool>,
)
    requires
        spec_inv(pre),
        spec_commit(pre, post, r, take_snaps),
    ensures
        post.state_config_wf(),
        post.count_inv(),
        spec_handoff_keeps(pre, post),
        spec_recorded(pre, post),
{
    lemma_spec_commit_basic(pre, post, r, take_snaps);
    let nb = pre.blocks@.len() as int;
    let g = pre.reqs@[r as int].group;
    assert forall|b: int| 0 <= b < nb && pre.blocks@[b].state == BlockState::Free
        && post.blocks@[b].state != BlockState::Free implies
        post.blocks@[b].group == Some(g)
    by {
        lemma_spec_commit_block_group(pre, post, r, take_snaps, b);
    };
    assert forall|b: int| 0 <= b < nb && pre.blocks@[b].state != BlockState::Free
        && post.blocks@[b].state != BlockState::Free implies
        post.blocks@[b].group == pre.blocks@[b].group
    by {
        lemma_spec_commit_block_group(pre, post, r, take_snaps, b);
    };
    assert(post.reqs@[r as int].live@.len() == post.decls@.len());
    assert(post.state_config_wf());
    assert(spec_handoff_keeps(pre, post));
    lemma_spec_alloc_preserves_count_inv(pre, post, g as int);
}

#[verifier::rlimit(80)]
proof fn lemma_spec_commit_block_at(
    pre: Contexts,
    post: Contexts,
    r: usize,
    take_snaps: Seq<bool>,
    b: int,
)
    requires
        spec_inv(pre),
        spec_commit(pre, post, r, take_snaps),
        0 <= b < pre.blocks@.len(),
    ensures
        ({
            let bs = post.block_size as int;
            let blk = post.blocks@[b];
            &&& blk.val@.len() == bs
            &&& match blk.state {
                BlockState::Free => blk.group.is_none() && blk.key.is_none() && blk.val@ =~= blank_val(bs as nat),
                BlockState::Private => {
                    &&& match blk.group { Some(bg) => (bg as int) < post.caps@.len(), None => false }
                    &&& blk.key.is_none()
                }
                BlockState::Shared => {
                    &&& match blk.group { Some(bg) => (bg as int) < post.caps@.len(), None => false }
                    &&& match blk.key { Some(k) => post.valid_key(k.spec_view()) && blk.val@ =~= key_content(k.spec_view(), bs as nat), None => false }
                }
            }
        }),
{
    lemma_spec_commit_arith(pre, post, r, take_snaps);
    reveal(spec_commit);
    let nc = pre.decls@.len() as int;
    let ni = pre.num_indices as int;
    let bs = pre.block_size as int;
    let old_req = pre.reqs@[r as int];
    let s = old_req.steps@[0];
    let rest = old_req.steps@.subrange(1, old_req.steps@.len() as int);
    let g = old_req.group;
    let m: int = s.committed_pos as int;
    let r2: Seq<Token> = s.out@;
    let reserved: int = m + spec_sum_bounds(rest) as int;
    let done: bool = r2.len() >= pre.max_len as int;
    let qb: int = (m / bs) * bs;
    let boundary: int = if qb > s.base as int { qb } else { 0 };
    let drec = spec_dev_rec(old_req);
    assert(pre.spec_reqs() == pre.reqs@);
    assert(pre.spec_blocks() == pre.blocks@);
    assert(pre.spec_decls() == pre.decls@);
    assert(post.spec_blocks() == post.blocks@);
    assert(post.spec_ever() == post.ever@);

    let ob = pre.spec_blocks()[b];
    let pb = post.spec_blocks()[b];
    let is_pub = exists|c: int, k: int|
        0 <= c < nc && 0 <= k < ni
        && old_req.tab@[c]@[k] == Some(b as usize)
        && spec_commit_full(pre, r as int, c, k, m)
        && !spec_commit_dup(pre, r as int, c, k, m, r2);
    let is_freed_append = exists|c: int, k: int|
        0 <= c < nc && 0 <= k < ni
        && old_req.tab@[c]@[k] == Some(b as usize)
        && (spec_commit_dropped(pre, r as int, c, k, m, reserved)
            || spec_commit_dup(pre, r as int, c, k, m, r2));
    let is_own_freed = if done {
        ob.state == BlockState::Private && pre.spec_holds(r as int, b) && !is_pub
    } else {
        is_freed_append
    };
    if ob.state == BlockState::Free && pb.state != BlockState::Free {
        let c = choose|c: int|
            0 <= c < nc && take_snaps[c]
            && !pre.has_shared_key(g, snap_key_spec(pre.ver as nat, c as nat, r2, boundary))
            && spec_shared_matches(post, g, b as usize, snap_key_spec(pre.ver as nat, c as nat, r2, boundary))
            && pb.val@ =~= key_content(snap_key_spec(pre.ver as nat, c as nat, r2, boundary), bs as nat);
        assert(boundary > 0);
        assert(boundary <= m);
        lemma_add_prefixes_props(pre.ever@, r2, m as nat);
        assert(add_prefixes(pre.ever@, r2, m as nat).contains(r2.subrange(0, boundary)));
        assert(post.ever@.contains(r2.subrange(0, boundary)));
        assert(post.valid_key(pb.key.unwrap().spec_view()));
    } else if ob.state != BlockState::Free && pb.state == BlockState::Shared && is_pub {
        assert(!is_own_freed);
        let (c, k) = choose|c: int, k: int|
            0 <= c < nc && 0 <= k < ni
            && old_req.tab@[c]@[k] == Some(b as usize)
            && spec_commit_full(pre, r as int, c, k, m)
            && !spec_commit_dup(pre, r as int, c, k, m, r2);
        let key = block_key_spec(pre.ver as nat, c as nat, pre.decls@[c].by_content, r2, k, bs);
        assert(pb.key.is_some());
        assert(pb.key.unwrap().spec_view() == key);
        assert(k * bs >= 0) by (nonlinear_arith) requires k >= 0, bs >= 1;
        lemma_block_slot_roundtrip(k + 1, 0, bs);
        assert(post.valid_key(key)) by {
            assert((k + 1) * bs <= m);
            assert(m <= r2.len());
            assert((k + 1) * bs >= bs) by (nonlinear_arith) requires k >= 0, bs >= 1;
            assert((k + 1) * bs - k * bs == bs) by (nonlinear_arith) requires bs >= 1;
            assert(((k + 1) * bs) % bs == 0);
        };
        lemma_block_key_content_match(pre.ver as nat, c as nat, pre.decls@[c].by_content, r2, k, bs);
        assert(pb.val@.len() == bs);
        assert forall|j: int| 0 <= j < bs implies pb.val@[j] == key_content(key, bs as nat)[j] by {
            reveal(Contexts::content_inv);
            let pos = k * bs + j;
            lemma_block_slot_roundtrip(k, j, bs);
            assert(pos < m);
            assert(pos < spec_dev_n(old_req));
            assert(ob.val@[j] == Some(pos_content(pre.ver as nat, c as nat, pre.decls@[c].by_content, drec, pos)));
            if pre.decls@[c].by_content {
                assert(drec.subrange(0, r2.len() as int)[pos] == r2[pos]);
                assert(drec[pos] == r2[pos]);
            } else {
                assert(drec.subrange(0, pos + 1) =~= r2.subrange(0, pos + 1));
            }
        };
        assert(pb.val@ =~= key_content(key, bs as nat));
    } else if pb.state == BlockState::Shared {
        assert(ob.state != BlockState::Free);
        assert(!is_own_freed);
        assert(!is_pub);
        assert(ob.state == BlockState::Shared);
        assert(pb.val@ =~= ob.val@);
        assert(pre.valid_key(ob.key.unwrap().spec_view()));
    }
}

proof fn lemma_spec_commit_block(
    pre: Contexts,
    post: Contexts,
    r: usize,
    take_snaps: Seq<bool>,
)
    requires
        spec_inv(pre),
        spec_commit(pre, post, r, take_snaps),
    ensures
        post.block_inv(),
{
    assert(post.blocks@.len() == pre.blocks@.len()) by { reveal(spec_commit); };
    let nb = pre.blocks@.len() as int;
    let bs = post.block_size as int;
    assert forall|b: int| 0 <= b < nb implies {
        let blk = #[trigger] post.blocks@[b];
        &&& blk.val@.len() == bs
        &&& match blk.state {
            BlockState::Free => blk.group.is_none() && blk.key.is_none() && blk.val@ =~= blank_val(bs as nat),
            BlockState::Private => {
                &&& match blk.group { Some(bg) => (bg as int) < post.caps@.len(), None => false }
                &&& blk.key.is_none()
            }
            BlockState::Shared => {
                &&& match blk.group { Some(bg) => (bg as int) < post.caps@.len(), None => false }
                &&& match blk.key { Some(k) => post.valid_key(k.spec_view()) && blk.val@ =~= key_content(k.spec_view(), bs as nat), None => false }
            }
        }
    } by {
        lemma_spec_commit_block_at(pre, post, r, take_snaps, b);
    };
}

proof fn lemma_spec_commit_r_append_cell(
    pre: Contexts,
    post: Contexts,
    r: usize,
    take_snaps: Seq<bool>,
    c: int,
    k: int,
    b: usize,
)
    requires
        spec_inv(pre),
        spec_commit(pre, post, r, take_snaps),
        post.reqs@[r as int].state == RequestState::Running,
        0 <= c < post.decls@.len(),
        post.decls@[c].kind == Kind::Append,
        0 <= k < post.num_indices as int,
        post.reqs@[r as int].tab@[c]@[k] == Some(b),
    ensures
        (b as int) < post.blocks@.len(),
        post.blocks@[b as int].state != BlockState::Free,
        post.blocks@[b as int].group == Some(post.reqs@[r as int].group),
        k * (post.block_size as int) < spec_upper(post.reqs@[r as int]),
        ((k + 1) * (post.block_size as int) > post.reqs@[r as int].n as int ==>
            post.blocks@[b as int].state == BlockState::Private),
{
    lemma_spec_commit_arith(pre, post, r, take_snaps);
    reveal(spec_commit);
    reveal(Contexts::priv_unique);
    let nc = pre.decls@.len() as int;
    let ni = pre.num_indices as int;
    let bs = pre.block_size as int;
    let nb = pre.blocks@.len() as int;
    let old_req = pre.reqs@[r as int];
    let s = old_req.steps@[0];
    let rest = old_req.steps@.subrange(1, old_req.steps@.len() as int);
    let g = old_req.group;
    let m: int = s.committed_pos as int;
    let r2: Seq<Token> = s.out@;
    let reserved: int = m + spec_sum_bounds(rest) as int;
    assert(pre.spec_reqs() == pre.reqs@);
    assert(pre.spec_blocks() == pre.blocks@);
    assert(pre.spec_decls() == pre.decls@);
    assert(post.spec_reqs() == post.reqs@);
    assert(post.spec_blocks() == post.blocks@);
    assert(post.spec_reqs()[r as int].tab@[c]@[k] == Some(b));
    assert(!spec_commit_dropped(pre, r as int, c, k, m, reserved) && !pre.commit_unheld(c, k, m));
    let done: bool = r2.len() >= pre.max_len as int;
    assert(!done);
    assert(post.reqs@[r as int].n as int == m);
    assert(spec_upper(post.reqs@[r as int]) == reserved);
    assert((old_req.n as int) < m);
    if spec_commit_dup(pre, r as int, c, k, m, r2) {
        assert((b as int) < nb);
        assert(post.spec_blocks()[b as int] == post.blocks@[b as int]);
        assert(pre.blocks@[b as int].state == BlockState::Shared);
        assert(!(exists|c2: int, k2: int|
            0 <= c2 < nc && 0 <= k2 < ni
            && old_req.tab@[c2]@[k2] == Some(b)
            && (spec_commit_dropped(pre, r as int, c2, k2, m, reserved)
                || spec_commit_dup(pre, r as int, c2, k2, m, r2))));
        assert(!(exists|c2: int, k2: int|
            0 <= c2 < nc && 0 <= k2 < ni
            && old_req.tab@[c2]@[k2] == Some(b)
            && spec_commit_full(pre, r as int, c2, k2, m)
            && !spec_commit_dup(pre, r as int, c2, k2, m, r2)));
        assert(post.blocks@[b as int].state == BlockState::Shared);
        assert(post.blocks@[b as int].group == Some(g));
        assert((k + 1) * bs <= m);
        assert(k * bs < (k + 1) * bs) by (nonlinear_arith) requires bs >= 1;
    } else {
        assert(old_req.tab@[c]@[k] == Some(b));
        assert((b as int) < nb);
        assert(post.spec_blocks()[b as int] == post.blocks@[b as int]);
        if pre.blocks@[b as int].state == BlockState::Private {
            assert(k * bs < reserved);
            assert(!(exists|c2: int, k2: int|
                0 <= c2 < nc && 0 <= k2 < ni
                && old_req.tab@[c2]@[k2] == Some(b)
                && (spec_commit_dropped(pre, r as int, c2, k2, m, reserved)
                    || spec_commit_dup(pre, r as int, c2, k2, m, r2)))) by {
                if exists|c2: int, k2: int|
                    0 <= c2 < nc && 0 <= k2 < ni
                    && old_req.tab@[c2]@[k2] == Some(b)
                    && (spec_commit_dropped(pre, r as int, c2, k2, m, reserved)
                        || spec_commit_dup(pre, r as int, c2, k2, m, r2))
                {
                    let (c2, k2) = choose|c2: int, k2: int|
                        0 <= c2 < nc && 0 <= k2 < ni
                        && old_req.tab@[c2]@[k2] == Some(b)
                        && (spec_commit_dropped(pre, r as int, c2, k2, m, reserved)
                            || spec_commit_dup(pre, r as int, c2, k2, m, r2));
                    assert(c2 == c && k2 == k);
                }
            };
            if (k + 1) * bs > m {
                assert(!(exists|c2: int, k2: int|
                    0 <= c2 < nc && 0 <= k2 < ni
                    && old_req.tab@[c2]@[k2] == Some(b)
                    && spec_commit_full(pre, r as int, c2, k2, m)
                    && !spec_commit_dup(pre, r as int, c2, k2, m, r2))) by {
                    if exists|c2: int, k2: int|
                        0 <= c2 < nc && 0 <= k2 < ni
                        && old_req.tab@[c2]@[k2] == Some(b)
                        && spec_commit_full(pre, r as int, c2, k2, m)
                        && !spec_commit_dup(pre, r as int, c2, k2, m, r2)
                    {
                        let (c2, k2) = choose|c2: int, k2: int|
                            0 <= c2 < nc && 0 <= k2 < ni
                            && old_req.tab@[c2]@[k2] == Some(b)
                            && spec_commit_full(pre, r as int, c2, k2, m)
                            && !spec_commit_dup(pre, r as int, c2, k2, m, r2);
                        assert(c2 == c && k2 == k);
                    }
                };
                assert(post.blocks@[b as int].state == BlockState::Private);
            }
        } else {
            assert(pre.blocks@[b as int].state == BlockState::Shared);
            assert(!(exists|c2: int, k2: int|
                0 <= c2 < nc && 0 <= k2 < ni
                && old_req.tab@[c2]@[k2] == Some(b)
                && (spec_commit_dropped(pre, r as int, c2, k2, m, reserved)
                    || spec_commit_dup(pre, r as int, c2, k2, m, r2))));
            assert(!(exists|c2: int, k2: int|
                0 <= c2 < nc && 0 <= k2 < ni
                && old_req.tab@[c2]@[k2] == Some(b)
                && spec_commit_full(pre, r as int, c2, k2, m)
                && !spec_commit_dup(pre, r as int, c2, k2, m, r2)));
            assert(post.blocks@[b as int].state == BlockState::Shared);
            assert(post.blocks@[b as int].group == Some(g));
            assert((k + 1) * bs <= old_req.n as int);
            assert(k * bs < (k + 1) * bs) by (nonlinear_arith) requires bs >= 1;
        }
    }
}

proof fn lemma_spec_commit_r_live_cell(
    pre: Contexts,
    post: Contexts,
    r: usize,
    take_snaps: Seq<bool>,
    c: int,
)
    requires
        spec_inv(pre),
        spec_commit(pre, post, r, take_snaps),
        post.reqs@[r as int].state == RequestState::Running,
        0 <= c < post.decls@.len(),
        post.decls@[c].kind == Kind::Overwrite,
    ensures
        post.reqs@[r as int].live@[c].is_some(),
        ({
            let lb = post.reqs@[r as int].live@[c].unwrap() as int;
            &&& 0 <= lb < post.blocks@.len()
            &&& post.blocks@[lb].state == BlockState::Private
            &&& post.blocks@[lb].group == Some(post.reqs@[r as int].group)
            &&& post.blocks@[lb].val@[0] == Some(state_at(
                post.ver as nat,
                c as nat,
                spec_dev_rec(post.reqs@[r as int]),
                spec_dev_n(post.reqs@[r as int]),
            ))
        }),
{
    lemma_spec_commit_arith(pre, post, r, take_snaps);
    reveal(spec_commit);
    reveal(Contexts::priv_unique);
    reveal(Contexts::content_inv);
    let nc = pre.decls@.len() as int;
    let ni = pre.num_indices as int;
    let nb = pre.blocks@.len() as int;
    let old_req = pre.reqs@[r as int];
    let s = old_req.steps@[0];
    let r2: Seq<Token> = s.out@;
    let done: bool = r2.len() >= pre.max_len as int;
    assert(!done);
    assert(post.spec_reqs() == post.reqs@);
    assert(post.spec_blocks() == post.blocks@);
    let lb = post.reqs@[r as int].live@[c].unwrap();
    assert((lb as int) < nb);
    assert(old_req.live@[c] == Some(lb));
    assert(!(exists|c2: int, k2: int| 0 <= c2 < nc && 0 <= k2 < ni && old_req.tab@[c2]@[k2] == Some(lb)));
    assert(post.blocks@[lb as int].state == BlockState::Private);
    assert(post.blocks@[lb as int].group == Some(old_req.group));
    assert(post.blocks@[lb as int].val@[0] == pre.blocks@[lb as int].val@[0]);
    assert(pre.blocks@[lb as int].val@[0] == Some(state_at(
        pre.ver as nat,
        c as nat,
        spec_dev_rec(old_req),
        spec_dev_n(old_req),
    )));
    assert(spec_dev_rec(post.reqs@[r as int]) =~= spec_dev_rec(old_req));
    assert(spec_dev_n(post.reqs@[r as int]) == spec_dev_n(old_req));
}

proof fn lemma_spec_commit_r_ow_cell(
    pre: Contexts,
    post: Contexts,
    r: usize,
    take_snaps: Seq<bool>,
    c: int,
    k: int,
    b: usize,
)
    requires
        spec_inv(pre),
        spec_commit(pre, post, r, take_snaps),
        post.reqs@[r as int].state == RequestState::Running,
        0 <= c < post.decls@.len(),
        post.decls@[c].kind == Kind::Overwrite,
        0 <= k < post.num_indices as int,
        post.reqs@[r as int].tab@[c]@[k] == Some(b),
    ensures
        (b as int) < post.blocks@.len(),
        post.blocks@[b as int].state == BlockState::Shared,
        post.blocks@[b as int].group == Some(post.reqs@[r as int].group),
{
    lemma_spec_commit_arith(pre, post, r, take_snaps);
    reveal(spec_commit);
    let nc = pre.decls@.len() as int;
    let ni = pre.num_indices as int;
    let bs = pre.block_size as int;
    let nb = pre.blocks@.len() as int;
    let old_req = pre.reqs@[r as int];
    let s = old_req.steps@[0];
    let rest = old_req.steps@.subrange(1, old_req.steps@.len() as int);
    let g = old_req.group;
    let m: int = s.committed_pos as int;
    let r2: Seq<Token> = s.out@;
    let reserved: int = m + spec_sum_bounds(rest) as int;
    let qb: int = (m / bs) * bs;
    let boundary: int = if qb > s.base as int { qb } else { 0 };
    assert(pre.spec_reqs() == pre.reqs@);
    assert(pre.spec_blocks() == pre.blocks@);
    assert(pre.spec_decls() == pre.decls@);
    assert(post.spec_reqs() == post.reqs@);
    assert(post.spec_blocks() == post.blocks@);
    if take_snaps[c] && (k + 1) * bs == boundary {
        assert((b as int) < nb);
        assert(post.blocks@[b as int].state == BlockState::Shared);
        assert(post.blocks@[b as int].group == Some(g));
    } else {
        assert(old_req.tab@[c]@[k] == Some(b));
        assert((b as int) < nb);
        assert(pre.blocks@[b as int].state == BlockState::Shared);
        assert(!(exists|c2: int, k2: int|
            0 <= c2 < nc && 0 <= k2 < ni
            && old_req.tab@[c2]@[k2] == Some(b)
            && (spec_commit_dropped(pre, r as int, c2, k2, m, reserved)
                || spec_commit_dup(pre, r as int, c2, k2, m, r2))));
        assert(!(exists|c2: int, k2: int|
            0 <= c2 < nc && 0 <= k2 < ni
            && old_req.tab@[c2]@[k2] == Some(b)
            && spec_commit_full(pre, r as int, c2, k2, m)
            && !spec_commit_dup(pre, r as int, c2, k2, m, r2)));
        assert(post.blocks@[b as int].state == BlockState::Shared);
        assert(post.blocks@[b as int].group == Some(g));
    }
}

#[verifier::rlimit(30)]
proof fn lemma_spec_commit_req(
    pre: Contexts,
    post: Contexts,
    r: usize,
    take_snaps: Seq<bool>,
)
    requires
        spec_inv(pre),
        spec_commit(pre, post, r, take_snaps),
    ensures
        post.req_inv(),
{
    lemma_spec_commit_arith(pre, post, r, take_snaps);
    lemma_spec_commit_other_blocks(pre, post, r, take_snaps);
    let nc = pre.decls@.len() as int;
    let ni = pre.num_indices as int;
    let bs = pre.block_size as int;
    let nb = pre.blocks@.len() as int;
    assert(
        post.reqs@.len() == pre.reqs@.len()
        && post.decls@ == pre.decls@
        && post.max_len == pre.max_len
        && post.max_in_flight == pre.max_in_flight
        && post.block_size == pre.block_size
        && post.num_indices == pre.num_indices
        && post.blocks@.len() == pre.blocks@.len()
        && post.reqs@[r as int].rec@.len() >= 1
        && (post.reqs@[r as int].state == RequestState::Done ==> (
            post.reqs@[r as int].n == 0
            && post.reqs@[r as int].steps@.len() == 0
            && spec_req_empty_cells(post.reqs@[r as int], nc, ni)
        ))
        && (post.reqs@[r as int].state != RequestState::Done ==> (
            post.reqs@[r as int].state == RequestState::Running
            && (post.reqs@[r as int].n as int) < post.reqs@[r as int].rec@.len()
            && post.reqs@[r as int].rec@.len() < post.max_len as int
            && (post.reqs@[r as int].n as int) < post.max_len as int
            && post.reqs@[r as int].steps@.len() <= post.max_in_flight as nat
            && spec_upper(post.reqs@[r as int]) <= post.max_len as int
            && post.reqs@[r as int].live@ == pre.reqs@[r as int].live@
        ))
        && forall|rr: int| 0 <= rr < pre.reqs@.len() && rr != r as int ==> (#[trigger] post.reqs@[rr]) == pre.reqs@[rr]
    ) by {
        reveal(spec_commit);
    };

    assert(post.req_inv()) by {
        assert forall|rr: int| 0 <= rr < post.reqs@.len() && (#[trigger] post.reqs@[rr]).state == RequestState::Running implies {
            let req = post.reqs@[rr];
            &&& (req.n as int) < req.rec@.len()
            &&& (req.n as int) < post.max_len as int
            &&& req.steps@.len() <= post.max_in_flight as nat
            &&& spec_upper(req) <= post.max_len as int
            &&& forall|c: int| 0 <= c < nc && post.decls@[c].kind == Kind::Append ==> {
                &&& req.live@[c].is_none()
                &&& forall|k: int| 0 <= k < ni ==>
                    match #[trigger] req.tab@[c]@[k] {
                        Some(b) => {
                            &&& (b as int) < nb
                            &&& post.blocks@[b as int].state != BlockState::Free
                            &&& post.blocks@[b as int].group == Some(req.group)
                            &&& k * bs < spec_upper(req)
                            &&& ((k + 1) * bs > req.n as int ==> post.blocks@[b as int].state == BlockState::Private)
                        }
                        None => true,
                    }
            }
            &&& forall|c: int| 0 <= c < nc && post.decls@[c].kind == Kind::Overwrite ==> {
                &&& match req.live@[c] {
                    Some(lb) => (lb as int) < nb && post.blocks@[lb as int].state == BlockState::Private
                        && post.blocks@[lb as int].group == Some(req.group),
                    None => false,
                }
                &&& forall|k: int| 0 <= k < ni ==>
                    match #[trigger] req.tab@[c]@[k] {
                        Some(b) => (b as int) < nb && post.blocks@[b as int].state == BlockState::Shared
                            && post.blocks@[b as int].group == Some(req.group),
                        None => true,
                    }
            }
        } by {
            if rr == r as int {
                assert forall|c: int, k: int| 0 <= c < nc && post.decls@[c].kind == Kind::Append && 0 <= k < ni implies
                    match #[trigger] post.reqs@[rr].tab@[c]@[k] {
                        Some(b) => (b as int) < nb && post.blocks@[b as int].state != BlockState::Free
                            && post.blocks@[b as int].group == Some(post.reqs@[rr].group)
                            && k * bs < spec_upper(post.reqs@[rr])
                            && ((k + 1) * bs > post.reqs@[rr].n as int ==> post.blocks@[b as int].state == BlockState::Private),
                        None => true,
                    }
                by {
                    if let Some(b) = post.reqs@[rr].tab@[c]@[k] {
                        lemma_spec_commit_r_append_cell(pre, post, r, take_snaps, c, k, b);
                    }
                };
                assert forall|c: int| 0 <= c < nc && post.decls@[c].kind == Kind::Overwrite implies {
                    match #[trigger] post.reqs@[rr].live@[c] {
                        Some(lb) => (lb as int) < nb && post.blocks@[lb as int].state == BlockState::Private
                            && post.blocks@[lb as int].group == Some(post.reqs@[rr].group),
                        None => false,
                    }
                } by {
                    lemma_spec_commit_r_live_cell(pre, post, r, take_snaps, c);
                };
                assert forall|c: int, k: int| 0 <= c < nc && post.decls@[c].kind == Kind::Overwrite && 0 <= k < ni implies
                    match #[trigger] post.reqs@[rr].tab@[c]@[k] {
                        Some(b) => (b as int) < nb && post.blocks@[b as int].state == BlockState::Shared
                            && post.blocks@[b as int].group == Some(post.reqs@[rr].group),
                        None => true,
                    }
                by {
                    if let Some(b) = post.reqs@[rr].tab@[c]@[k] {
                        lemma_spec_commit_r_ow_cell(pre, post, r, take_snaps, c, k, b);
                    }
                };
            } else {
                assert(post.reqs@[rr] == pre.reqs@[rr]);
                assert forall|c: int, k: int| 0 <= c < nc && 0 <= k < ni implies
                    match #[trigger] post.reqs@[rr].tab@[c]@[k] {
                        Some(b) => (b as int) < nb && post.blocks@[b as int] == pre.blocks@[b as int],
                        None => true,
                    }
                by {
                    if let Some(b) = post.reqs@[rr].tab@[c]@[k] {
                        if pre.decls@[c].kind == Kind::Append {} else { assert(pre.decls@[c].kind == Kind::Overwrite); }
                        assert((b as int) < nb);
                        assert(pre.spec_holds_tab(rr, b as int));
                        assert(pre.spec_holds(rr, b as int));
                    }
                };
                assert forall|c: int| 0 <= c < nc implies
                    match #[trigger] post.reqs@[rr].live@[c] {
                        Some(lb) => (lb as int) < nb && post.blocks@[lb as int] == pre.blocks@[lb as int],
                        None => true,
                    }
                by {
                    if let Some(lb) = post.reqs@[rr].live@[c] {
                        assert(pre.decls@[c].kind == Kind::Overwrite);
                        assert((lb as int) < nb);
                        assert(pre.spec_holds_live(rr, lb as int));
                        assert(pre.spec_holds(rr, lb as int));
                    }
                };
            }
        };
    };
}

#[verifier::spinoff_prover]
#[verifier::rlimit(40)]
proof fn lemma_spec_commit_step(
    pre: Contexts,
    post: Contexts,
    r: usize,
    take_snaps: Seq<bool>,
)
    requires
        spec_inv(pre),
        spec_commit(pre, post, r, take_snaps),
    ensures
        post.step_inv(),
{
    lemma_spec_commit_arith(pre, post, r, take_snaps);
    lemma_spec_commit_other_blocks(pre, post, r, take_snaps);
    reveal(spec_commit);
    reveal(Contexts::step_inv);
    reveal(Contexts::priv_unique);
    let nc = pre.decls@.len() as int;
    let ni = pre.num_indices as int;
    let bs = pre.block_size as int;
    let nb = pre.blocks@.len() as int;
    let old_req = pre.reqs@[r as int];
    let s = old_req.steps@[0];
    let rest = old_req.steps@.subrange(1, old_req.steps@.len() as int);
    let m: int = s.committed_pos as int;
    let r2: Seq<Token> = s.out@;
    let reserved: int = m + spec_sum_bounds(rest) as int;
    let done: bool = r2.len() >= pre.max_len as int;
    assert(post.spec_reqs() == post.reqs@);
    assert(post.spec_blocks() == post.blocks@);

    assert forall|rr: int| 0 <= rr < post.reqs@.len() && (#[trigger] post.reqs@[rr]).state == RequestState::Running implies {
        let req = post.reqs@[rr];
        &&& forall|c: int, k: int|
            0 <= c < nc && post.decls@[c].kind == Kind::Append && 0 <= k < ni
            && step_index(k, req.n as int, spec_upper(req), bs) ==>
            match #[trigger] req.tab@[c]@[k] {
                Some(b) => (b as int) < nb && post.blocks@[b as int].state == BlockState::Private,
                None => false,
            }
        &&& forall|i: int, j: int|
            0 <= j < i < req.steps@.len() && req.steps@[i].forwarded ==> req.steps@[j].forwarded
        &&& forall|j: int| 0 <= j < req.steps@.len() ==> {
            let st = #[trigger] req.steps@[j];
            let step_top_bound = req.n as int + spec_sum_bounds(req.steps@.subrange(0, j + 1)) as int;
            &&& 1 <= st.bound <= post.max_bound
            &&& st.blocks@.len() == nc
            &&& forall|c: int| 0 <= c < nc ==> (#[trigger] st.blocks@[c])@.len() == ni
            &&& forall|c: int, k: int|
                0 <= c < nc && post.decls@[c].kind == Kind::Append && 0 <= k < ni
                && step_index(k, req.n as int, step_top_bound, bs) ==>
                (#[trigger] st.blocks@[c]@[k]) == req.tab@[c]@[k]
            &&& st.forwarded ==> {
                let prev_n = if j == 0 { req.n as int } else { req.steps@[j - 1].committed_pos as int };
                let prev_rec = if j == 0 { req.rec@ } else { req.steps@[j - 1].out@ };
                &&& st.base as int == prev_n
                &&& st.top as int == st.base as int + st.bound as int
                &&& st.base < st.committed_pos
                &&& st.committed_pos <= st.top
                &&& st.inputs@.len() == st.top as int
                &&& st.out@.len() >= prev_rec.len()
                &&& (st.committed_pos as int) < st.out@.len()
                &&& st.out@.subrange(0, prev_rec.len() as int) =~= prev_rec
                &&& st.out@.subrange(0, st.committed_pos as int) =~= st.inputs@.subrange(0, st.committed_pos as int)
            }
        }
    } by {
        if rr == r as int {
            assert(!done);
            let req = post.reqs@[r as int];
            assert(req.steps@ =~= rest);
            assert(req.n as int == m);
            assert(spec_upper(req) == reserved);
            assert forall|c: int, k: int|
                0 <= c < nc && post.decls@[c].kind == Kind::Append && 0 <= k < ni
                && step_index(k, m, reserved, bs)
            implies (
                req.tab@[c]@[k] == old_req.tab@[c]@[k]
                && match #[trigger] req.tab@[c]@[k] {
                    Some(b) => (b as int) < nb && post.blocks@[b as int].state == BlockState::Private,
                    None => false,
                }
            ) by {
                assert(step_index(k, old_req.n as int, spec_upper(old_req), bs));
                let b = old_req.tab@[c]@[k].unwrap();
                assert(pre.blocks@[b as int].state == BlockState::Private);
                assert((k + 1) * bs > m);
                assert(k * bs < reserved);
                assert(!pre.commit_unheld(c, k, m));
                assert(!spec_commit_dropped(pre, r as int, c, k, m, reserved));
                assert(!spec_commit_full(pre, r as int, c, k, m));
                assert(!spec_commit_dup(pre, r as int, c, k, m, r2));
                assert(req.tab@[c]@[k] == Some(b));
                lemma_spec_commit_r_append_cell(pre, post, r, take_snaps, c, k, b);
            };
            assert forall|i: int, j: int|
                0 <= j < i < req.steps@.len() && req.steps@[i].forwarded
            implies req.steps@[j].forwarded by {
                assert(req.steps@[i] == old_req.steps@[i + 1]);
                assert(req.steps@[j] == old_req.steps@[j + 1]);
            };
            assert forall|j: int| 0 <= j < req.steps@.len() implies {
                let st = #[trigger] req.steps@[j];
                let step_top_bound = m + spec_sum_bounds(req.steps@.subrange(0, j + 1)) as int;
                &&& 1 <= st.bound <= post.max_bound
                &&& st.blocks@.len() == nc
                &&& forall|c: int| 0 <= c < nc ==> (#[trigger] st.blocks@[c])@.len() == ni
                &&& forall|c: int, k: int|
                    0 <= c < nc && post.decls@[c].kind == Kind::Append && 0 <= k < ni
                    && step_index(k, m, step_top_bound, bs) ==>
                    (#[trigger] st.blocks@[c]@[k]) == req.tab@[c]@[k]
                &&& st.forwarded ==> {
                    let prev_n = if j == 0 { m } else { req.steps@[j - 1].committed_pos as int };
                    let prev_rec = if j == 0 { r2 } else { req.steps@[j - 1].out@ };
                    &&& st.base as int == prev_n
                    &&& st.top as int == st.base as int + st.bound as int
                    &&& st.base < st.committed_pos
                    &&& st.committed_pos <= st.top
                    &&& st.inputs@.len() == st.top as int
                    &&& st.out@.len() >= prev_rec.len()
                    &&& (st.committed_pos as int) < st.out@.len()
                    &&& st.out@.subrange(0, prev_rec.len() as int) =~= prev_rec
                    &&& st.out@.subrange(0, st.committed_pos as int) =~= st.inputs@.subrange(0, st.committed_pos as int)
                }
            } by {
                let st = req.steps@[j];
                assert(st == old_req.steps@[j + 1]);
                let step_top_bound = m + spec_sum_bounds(req.steps@.subrange(0, j + 1)) as int;
                assert(req.steps@.subrange(0, j + 1) =~= rest.subrange(0, j + 1));
                lemma_sum_bounds_tail_subrange(old_req.steps@, j + 2);
                lemma_sum_bounds_subrange_mono(rest, j + 1, rest.len() as int);
                assert(rest.subrange(0, rest.len() as int) =~= rest);
                let pre_step_top = old_req.n as int + spec_sum_bounds(old_req.steps@.subrange(0, j + 2)) as int;
                assert(step_top_bound <= pre_step_top);
                assert(step_top_bound <= reserved);
                assert forall|c: int, k: int|
                    0 <= c < nc && post.decls@[c].kind == Kind::Append && 0 <= k < ni
                    && step_index(k, m, step_top_bound, bs)
                implies (#[trigger] st.blocks@[c]@[k]) == req.tab@[c]@[k] by {
                    assert(step_index(k, old_req.n as int, pre_step_top, bs));
                    assert(step_index(k, m, reserved, bs));
                    assert(st.blocks@[c]@[k] == old_req.tab@[c]@[k]);
                    assert(req.tab@[c]@[k] == old_req.tab@[c]@[k]);
                };
                if st.forwarded {
                    if j == 0 {
                        assert(old_req.steps@[0].committed_pos as int == m);
                        assert(old_req.steps@[0].out@ == r2);
                    } else {
                        assert(req.steps@[j - 1] == old_req.steps@[j]);
                    }
                }
            };
        } else {
            assert(post.reqs@[rr] == pre.reqs@[rr]);
            let req = post.reqs@[rr];
            assert forall|c: int, k: int|
                0 <= c < nc && post.decls@[c].kind == Kind::Append && 0 <= k < ni
                && step_index(k, req.n as int, spec_upper(req), bs)
            implies match #[trigger] req.tab@[c]@[k] {
                Some(b) => (b as int) < nb && post.blocks@[b as int].state == BlockState::Private,
                None => false,
            } by {
                let b = pre.reqs@[rr].tab@[c]@[k].unwrap();
                assert((b as int) < nb);
                assert(pre.spec_holds_tab(rr, b as int));
                assert(pre.spec_holds(rr, b as int));
            };
        }
    };
}

proof fn lemma_spec_commit_r_append_content_at(
    pre: Contexts,
    post: Contexts,
    r: usize,
    take_snaps: Seq<bool>,
    c: int,
    i: int,
    b: usize,
)
    requires
        spec_inv(pre),
        spec_commit(pre, post, r, take_snaps),
        (r as int) < post.reqs@.len(),
        post.reqs@[r as int].state == RequestState::Running,
        0 <= c < post.decls@.len(),
        post.decls@[c].kind == Kind::Append,
        0 <= i < spec_dev_n(post.reqs@[r as int]),
        post.reqs@[r as int].tab@[c]@[block_of(i, post.block_size as int)] == Some(b),
    ensures
        post.blocks@[b as int].val@[slot_of(i, post.block_size as int)]
            == Some(pos_content(
                post.ver as nat,
                c as nat,
                post.decls@[c].by_content,
                spec_dev_rec(post.reqs@[r as int]),
                i,
            )),
{
    lemma_spec_commit_arith(pre, post, r, take_snaps);
    reveal(spec_commit);
    reveal(Contexts::content_inv);
    reveal(Contexts::priv_unique);
    let nc = pre.decls@.len() as int;
    let ni = pre.num_indices as int;
    let bs = pre.block_size as int;
    let nb = pre.blocks@.len() as int;
    let old_req = pre.reqs@[r as int];
    let s = old_req.steps@[0];
    let rest = old_req.steps@.subrange(1, old_req.steps@.len() as int);
    let m: int = s.committed_pos as int;
    let r2: Seq<Token> = s.out@;
    let reserved: int = m + spec_sum_bounds(rest) as int;
    let written: int = spec_written_max(m, rest);
    let done: bool = r2.len() >= pre.max_len as int;
    let dn = spec_dev_n(old_req);
    let drec = spec_dev_rec(old_req);
    assert(pre.spec_reqs() == pre.reqs@);
    assert(pre.spec_blocks() == pre.blocks@);
    assert(pre.spec_decls() == pre.decls@);
    assert(post.spec_reqs() == post.reqs@);
    assert(post.spec_blocks() == post.blocks@);
    assert(!done);
    assert(spec_dev_n(post.reqs@[r as int]) == dn);
    assert(spec_dev_rec(post.reqs@[r as int]) =~= drec);
    assert(dn <= written);
    assert(dn <= pre.max_len as int);

    lemma_div_mod_bounds(i, bs, post.max_len as int, ni);
    let k = block_of(i, bs);
    let j = slot_of(i, bs);
    assert(k * bs + j == i);
    assert(post.spec_reqs()[r as int].tab@[c]@[k] == Some(b));
    assert(!spec_commit_dropped(pre, r as int, c, k, m, reserved) && !pre.commit_unheld(c, k, m));
    if spec_commit_dup(pre, r as int, c, k, m, r2) {
        let key = block_key_spec(pre.ver as nat, c as nat, pre.decls@[c].by_content, r2, k, bs);
        assert((b as int) < nb);
        assert(post.spec_blocks()[b as int] == post.blocks@[b as int]);
        assert(pre.blocks@[b as int].state == BlockState::Shared);
        assert(pre.blocks@[b as int].val@ =~= key_content(key, bs as nat));
        lemma_block_key_content_match(pre.ver as nat, c as nat, pre.decls@[c].by_content, r2, k, bs);
        assert(!(exists|c2: int, k2: int|
            0 <= c2 < nc && 0 <= k2 < ni
            && (#[trigger] old_req.tab@[c2]@[k2]) == Some(b)
            && (spec_commit_dropped(pre, r as int, c2, k2, m, reserved)
                || spec_commit_dup(pre, r as int, c2, k2, m, r2))));
        assert(!(exists|c2: int, k2: int|
            0 <= c2 < nc && 0 <= k2 < ni
            && (#[trigger] old_req.tab@[c2]@[k2]) == Some(b)
            && spec_commit_full(pre, r as int, c2, k2, m)
            && !spec_commit_dup(pre, r as int, c2, k2, m, r2)));
        assert(post.blocks@[b as int].val@[j] == pre.blocks@[b as int].val@[j]);
        assert(i < (k + 1) * bs <= m < r2.len());
        if pre.decls@[c].by_content {
            assert(drec.subrange(0, r2.len() as int)[i] == r2[i]);
            assert(drec[i] == r2[i]);
        } else {
            assert(drec.subrange(0, i + 1) =~= r2.subrange(0, i + 1));
        }
    } else {
        assert(old_req.tab@[c]@[k] == Some(b));
        assert((b as int) < nb);
        assert(post.spec_blocks()[b as int] == post.blocks@[b as int]);
        assert(post.blocks@[b as int].val@[j] == pre.blocks@[b as int].val@[j]) by {
            assert(!(exists|c2: int, k2: int|
                0 <= c2 < nc && 0 <= k2 < ni
                && (#[trigger] old_req.tab@[c2]@[k2]) == Some(b)
                && (spec_commit_dropped(pre, r as int, c2, k2, m, reserved)
                    || spec_commit_dup(pre, r as int, c2, k2, m, r2)))) by {
                if exists|c2: int, k2: int|
                    0 <= c2 < nc && 0 <= k2 < ni
                    && (#[trigger] old_req.tab@[c2]@[k2]) == Some(b)
                    && (spec_commit_dropped(pre, r as int, c2, k2, m, reserved)
                        || spec_commit_dup(pre, r as int, c2, k2, m, r2))
                {
                    let (c2, k2) = choose|c2: int, k2: int|
                        0 <= c2 < nc && 0 <= k2 < ni
                        && old_req.tab@[c2]@[k2] == Some(b)
                        && (spec_commit_dropped(pre, r as int, c2, k2, m, reserved)
                            || spec_commit_dup(pre, r as int, c2, k2, m, r2));
                    assert(pre.blocks@[b as int].state == BlockState::Private);
                    assert(c2 == c && k2 == k);
                }
            };
            let is_pub = exists|c2: int, k2: int|
                0 <= c2 < nc && 0 <= k2 < ni
                && (#[trigger] old_req.tab@[c2]@[k2]) == Some(b)
                && spec_commit_full(pre, r as int, c2, k2, m)
                && !spec_commit_dup(pre, r as int, c2, k2, m, r2);
            if is_pub {
                assert(post.blocks@[b as int].val@ == pre.blocks@[b as int].val@);
            } else {
                assert(!(exists|c2: int, k2: int|
                    0 <= c2 < nc && pre.decls@[c2].kind == Kind::Append && 0 <= k2 < ni
                    && (#[trigger] old_req.tab@[c2]@[k2]) == Some(b)
                    && pre.blocks@[b as int].state == BlockState::Private
                    && written <= k2 * bs + j
                    && k2 * bs + j < s.top as int)) by {
                    if exists|c2: int, k2: int|
                        0 <= c2 < nc && pre.decls@[c2].kind == Kind::Append && 0 <= k2 < ni
                        && (#[trigger] old_req.tab@[c2]@[k2]) == Some(b)
                        && pre.blocks@[b as int].state == BlockState::Private
                        && written <= k2 * bs + j
                        && k2 * bs + j < s.top as int
                    {
                        let (c2, k2) = choose|c2: int, k2: int|
                            0 <= c2 < nc && pre.decls@[c2].kind == Kind::Append && 0 <= k2 < ni
                            && old_req.tab@[c2]@[k2] == Some(b)
                            && pre.blocks@[b as int].state == BlockState::Private
                            && written <= k2 * bs + j
                            && k2 * bs + j < s.top as int;
                        assert(c2 == c && k2 == k);
                        assert(k2 * bs + j == i < dn <= written);
                    }
                };
            }
        };
        assert(pre.blocks@[b as int].val@[j]
            == Some(pos_content(pre.ver as nat, c as nat, pre.decls@[c].by_content, drec, i)));
    }
}

#[verifier::rlimit(30)]
proof fn lemma_spec_commit_content(
    pre: Contexts,
    post: Contexts,
    r: usize,
    take_snaps: Seq<bool>,
)
    requires
        spec_inv(pre),
        spec_commit(pre, post, r, take_snaps),
    ensures
        post.content_inv(),
{
    lemma_spec_commit_other_blocks(pre, post, r, take_snaps);
    reveal(Contexts::content_inv);
    reveal(Contexts::step_inv);
    let nc = pre.decls@.len() as int;
    let ni = pre.num_indices as int;
    let bs = pre.block_size as int;
    let nb = pre.blocks@.len() as int;
    assert(
        post.reqs@.len() == pre.reqs@.len()
        && post.decls@ == pre.decls@
        && post.ver == pre.ver
        && post.block_size == pre.block_size
        && post.max_len == pre.max_len
        && post.num_indices == pre.num_indices
        && forall|rr: int| 0 <= rr < pre.reqs@.len() && rr != r as int ==> (#[trigger] post.reqs@[rr]) == pre.reqs@[rr]
    ) by {
        reveal(spec_commit);
    };

    assert forall|rr: int| 0 <= rr < post.reqs@.len() && (#[trigger] post.reqs@[rr]).state == RequestState::Running implies {
        let req = post.reqs@[rr];
        let dn = spec_dev_n(req);
        let drec = spec_dev_rec(req);
        &&& forall|c: int, i: int|
            0 <= c < nc && post.decls@[c].kind == Kind::Append && 0 <= i < dn ==>
            match #[trigger] req.tab@[c]@[block_of(i, bs)] {
                Some(b) => post.blocks@[b as int].val@[slot_of(i, bs)]
                    == Some(pos_content(post.ver as nat, c as nat, post.decls@[c].by_content, drec, i)),
                None => true,
            }
        &&& forall|c: int|
            0 <= c < nc && post.decls@[c].kind == Kind::Overwrite ==>
            match req.live@[c] {
                Some(lb) =>
                    post.blocks@[lb as int].val@[0] == Some(state_at(post.ver as nat, c as nat, drec, dn)),
                None => false,
            }
    } by {
        let dn = spec_dev_n(post.reqs@[rr]);
        let drec = spec_dev_rec(post.reqs@[rr]);
        if rr == r as int {
            assert forall|c: int, i: int|
                0 <= c < nc && post.decls@[c].kind == Kind::Append && 0 <= i < dn
            implies match #[trigger] post.reqs@[rr].tab@[c]@[block_of(i, bs)] {
                Some(b) => post.blocks@[b as int].val@[slot_of(i, bs)]
                    == Some(pos_content(post.ver as nat, c as nat, post.decls@[c].by_content, drec, i)),
                None => true,
            } by {
                if let Some(b) = post.reqs@[rr].tab@[c]@[block_of(i, bs)] {
                    lemma_spec_commit_r_append_content_at(pre, post, r, take_snaps, c, i, b);
                }
            };
            assert forall|c: int| 0 <= c < nc && post.decls@[c].kind == Kind::Overwrite implies
                match #[trigger] post.reqs@[rr].live@[c] {
                    Some(lb) => post.blocks@[lb as int].val@[0]
                        == Some(state_at(post.ver as nat, c as nat, drec, dn)),
                    None => false,
                }
            by {
                lemma_spec_commit_r_live_cell(pre, post, r, take_snaps, c);
            };
        } else {
            assert(post.reqs@[rr] == pre.reqs@[rr]);
            lemma_step_chain_bounds(pre.reqs@[rr], pre.max_len as int);
            assert forall|c: int, i: int|
                0 <= c < nc && post.decls@[c].kind == Kind::Append && 0 <= i < dn
            implies match #[trigger] post.reqs@[rr].tab@[c]@[block_of(i, bs)] {
                Some(b) => post.blocks@[b as int].val@[slot_of(i, bs)]
                    == Some(pos_content(post.ver as nat, c as nat, post.decls@[c].by_content, drec, i)),
                None => true,
            } by {
                lemma_div_mod_bounds(i, bs, post.max_len as int, ni);
                let k = block_of(i, bs);
                if let Some(b) = post.reqs@[rr].tab@[c]@[k] {
                    assert((b as int) < nb);
                    assert(pre.spec_holds_tab(rr, b as int));
                    assert(pre.spec_holds(rr, b as int));
                }
            };
            assert forall|c: int| 0 <= c < nc && post.decls@[c].kind == Kind::Overwrite implies {
                let lb = post.reqs@[rr].live@[c].unwrap();
                post.blocks@[lb as int] == pre.blocks@[lb as int]
            } by {
                let lb = post.reqs@[rr].live@[c].unwrap();
                assert((lb as int) < nb);
                assert(pre.spec_holds_live(rr, lb as int));
                assert(pre.spec_holds(rr, lb as int));
            };
        }
    };
}

proof fn lemma_spec_commit_retained(
    pre: Contexts,
    post: Contexts,
    r: usize,
    take_snaps: Seq<bool>,
)
    requires
        spec_inv(pre),
        spec_commit(pre, post, r, take_snaps),
    ensures
        post.retained_inv(),
{
    lemma_spec_commit_arith(pre, post, r, take_snaps);
    reveal(spec_commit);
    reveal(Contexts::retained_inv);
    reveal(Contexts::step_inv);
    let nc = pre.decls@.len() as int;
    let ni = pre.num_indices as int;
    let bs = pre.block_size as int;
    let old_req = pre.reqs@[r as int];
    let s = old_req.steps@[0];
    let rest = old_req.steps@.subrange(1, old_req.steps@.len() as int);
    let m: int = s.committed_pos as int;
    let r2: Seq<Token> = s.out@;
    let reserved: int = m + spec_sum_bounds(rest) as int;
    let done: bool = r2.len() >= pre.max_len as int;
    assert(post.spec_reqs() == post.reqs@);

    if !done {
        assert forall|c: int, i: int|
            0 <= c < nc && post.decls@[c].kind == Kind::Append && 0 <= i < m
            && reads_pos(post.decls@[c].window as nat, m as nat, i as nat)
        implies (#[trigger] post.reqs@[r as int].tab@[c]@[block_of(i, bs)]).is_some() by {
            lemma_div_mod_bounds(i, bs, post.max_len as int, ni);
            let k = block_of(i, bs);
            assert(k * bs <= i < (k + 1) * bs);
            assert(k * bs < reserved);
            assert(!pre.commit_unheld(c, k, m));
            assert(!spec_commit_dropped(pre, r as int, c, k, m, reserved));
            if i < old_req.n as int {
                assert(reads_pos(pre.decls@[c].window as nat, old_req.n as nat, i as nat));
                assert(old_req.tab@[c]@[k].is_some());
            } else {
                assert(step_index(k, old_req.n as int, spec_upper(old_req), bs));
                assert(old_req.tab@[c]@[k].is_some());
            }
        };
    }
}

proof fn lemma_spec_commit_priv_cell_origin(
    pre: Contexts,
    post: Contexts,
    r: usize,
    take_snaps: Seq<bool>,
    rr: int,
    c: int,
    k: int,
    b: usize,
)
    requires
        spec_inv(pre),
        spec_commit(pre, post, r, take_snaps),
        0 <= rr < post.reqs@.len(),
        0 <= c < post.decls@.len(),
        0 <= k < post.num_indices as int,
        post.reqs@[rr].tab@[c]@[k] == Some(b),
        (b as int) < post.blocks@.len(),
        post.blocks@[b as int].state == BlockState::Private,
    ensures
        pre.blocks@[b as int].state == BlockState::Private,
        pre.reqs@[rr].tab@[c]@[k] == Some(b),
{
    reveal(spec_commit);
    let bs = pre.block_size as int;
    let old_req = pre.reqs@[r as int];
    let s = old_req.steps@[0];
    let m: int = s.committed_pos as int;
    let r2: Seq<Token> = s.out@;
    let qb: int = (m / bs) * bs;
    let boundary: int = if qb > s.base as int { qb } else { 0 };
    assert(pre.spec_reqs() == pre.reqs@);
    assert(pre.spec_blocks() == pre.blocks@);
    assert(post.spec_reqs() == post.reqs@);
    assert(post.spec_blocks() == post.blocks@);

    assert(pre.blocks@[b as int].state == BlockState::Private) by {
        if pre.blocks@[b as int].state == BlockState::Free {
            assert(post.blocks@[b as int].state == BlockState::Shared);
        }
    };
    if rr == r as int {
        if pre.decls@[c].kind == Kind::Append {
            assert(!spec_commit_dup(pre, r as int, c, k, m, r2));
        } else {
            assert(!(take_snaps[c] && (k + 1) * bs == boundary));
        }
    } else {
        assert(post.reqs@[rr] == pre.reqs@[rr]);
    }
}

proof fn lemma_spec_commit_priv_holds_origin(
    pre: Contexts,
    post: Contexts,
    r: usize,
    take_snaps: Seq<bool>,
    rr: int,
    bb: int,
)
    requires
        spec_inv(pre),
        spec_commit(pre, post, r, take_snaps),
        0 <= rr < post.reqs@.len(),
        0 <= bb < post.blocks@.len(),
        post.blocks@[bb].state == BlockState::Private,
        post.spec_holds(rr, bb),
    ensures
        pre.blocks@[bb].state == BlockState::Private,
        pre.spec_holds(rr, bb),
{
    let nc = pre.decls@.len() as int;
    let ni = pre.num_indices as int;
    assert(post.decls@ == pre.decls@ && post.num_indices == pre.num_indices && post.blocks@.len() == pre.blocks@.len()) by {
        reveal(spec_commit);
    };
    if post.spec_holds_live(rr, bb) {
        reveal(spec_commit);
        assert(post.spec_reqs() == post.reqs@);
        assert(post.spec_blocks() == post.blocks@);
        assert(pre.blocks@[bb].state == BlockState::Private) by {
            if pre.blocks@[bb].state == BlockState::Free {
                assert(post.blocks@[bb].state == BlockState::Shared);
            }
        };
        if rr != r as int {
            assert(post.reqs@[rr] == pre.reqs@[rr]);
        }
        assert(pre.spec_holds_live(rr, bb));
    } else {
        let (c, k) = choose|c: int, k: int| 0 <= c < nc && 0 <= k < ni
            && post.reqs@[rr].tab@[c]@[k] == Some(bb as usize);
        lemma_spec_commit_priv_cell_origin(pre, post, r, take_snaps, rr, c, k, bb as usize);
        assert(pre.spec_holds_tab(rr, bb));
    }
}

#[verifier::rlimit(30)]
proof fn lemma_spec_commit_priv(
    pre: Contexts,
    post: Contexts,
    r: usize,
    take_snaps: Seq<bool>,
)
    requires
        spec_inv(pre),
        spec_commit(pre, post, r, take_snaps),
    ensures
        post.priv_unique(),
{
    reveal(Contexts::priv_unique);
    let nc = pre.decls@.len() as int;
    let ni = pre.num_indices as int;
    let nb = pre.blocks@.len() as int;
    assert(
        post.reqs@.len() == pre.reqs@.len()
        && post.decls@ == pre.decls@
        && post.num_indices == pre.num_indices
        && post.blocks@.len() == pre.blocks@.len()
        && post.reqs@[r as int].tab@.len() == nc
        && post.reqs@[r as int].live@.len() == nc
        && (forall|c: int| 0 <= c < nc ==> (#[trigger] post.reqs@[r as int].tab@[c])@.len() == ni)
        && (forall|rr: int| 0 <= rr < pre.reqs@.len() && rr != r as int ==> (#[trigger] post.reqs@[rr]) == pre.reqs@[rr])
        && (post.reqs@[r as int].state == RequestState::Done
            ==> forall|c: int| 0 <= c < nc ==> (#[trigger] post.reqs@[r as int].live@[c]).is_none())
        && (post.reqs@[r as int].state != RequestState::Done
            ==> (post.reqs@[r as int].state == RequestState::Running
                && post.reqs@[r as int].live@ == pre.reqs@[r as int].live@))
    ) by {
        reveal(spec_commit);
    };

    assert forall|r1: int, r2: int, bb: int|
        0 <= r1 < post.reqs@.len() && 0 <= r2 < post.reqs@.len() && 0 <= bb < nb
        && post.blocks@[bb].state == BlockState::Private
        && #[trigger] post.spec_holds(r1, bb) && #[trigger] post.spec_holds(r2, bb)
    implies r1 == r2 by {
        lemma_spec_commit_priv_holds_origin(pre, post, r, take_snaps, r1, bb);
        lemma_spec_commit_priv_holds_origin(pre, post, r, take_snaps, r2, bb);
    };
    assert forall|rr: int, c1: int, c2: int, k1: int, k2: int|
        0 <= rr < post.reqs@.len() && 0 <= c1 < nc && 0 <= c2 < nc && 0 <= k1 < ni && 0 <= k2 < ni
    implies match #[trigger] post.reqs@[rr].tab@[c1]@[k1] {
        Some(b) => (#[trigger] post.reqs@[rr].tab@[c2]@[k2] == Some(b)
            && (b as int) < nb && post.blocks@[b as int].state == BlockState::Private)
            ==> (c1 == c2 && k1 == k2),
        None => true,
    } by {
        if let Some(b) = post.reqs@[rr].tab@[c1]@[k1] {
            if post.reqs@[rr].tab@[c2]@[k2] == Some(b) && (b as int) < nb && post.blocks@[b as int].state == BlockState::Private {
                lemma_spec_commit_priv_cell_origin(pre, post, r, take_snaps, rr, c1, k1, b);
                lemma_spec_commit_priv_cell_origin(pre, post, r, take_snaps, rr, c2, k2, b);
            }
        }
    };
    assert forall|rr: int, c1: int, c2: int|
        0 <= rr < post.reqs@.len() && 0 <= c1 < nc && 0 <= c2 < nc
    implies match #[trigger] post.reqs@[rr].live@[c1] {
        Some(lb) => #[trigger] post.reqs@[rr].live@[c2] == Some(lb) ==> c1 == c2,
        None => true,
    } by {
        if let Some(lb) = post.reqs@[rr].live@[c1] {
            if post.reqs@[rr].live@[c2] == Some(lb) {
                if rr == r as int {
                    assert(post.reqs@[r as int].live@[c1] == Some(lb));
                    assert(post.reqs@[r as int].state != RequestState::Done);
                    assert(post.reqs@[r as int].live@ == pre.reqs@[r as int].live@);
                }
            }
        }
    };
    assert forall|rr: int, c1: int, c2: int, k: int|
        0 <= rr < post.reqs@.len() && 0 <= c1 < nc && 0 <= c2 < nc && 0 <= k < ni
    implies match #[trigger] post.reqs@[rr].live@[c1] {
        Some(lb) => #[trigger] post.reqs@[rr].tab@[c2]@[k] != Some(lb),
        None => true,
    } by {
        if let Some(lb) = post.reqs@[rr].live@[c1] {
            if rr == r as int && post.reqs@[rr].tab@[c2]@[k] == Some(lb) {
                assert(post.reqs@[r as int].live@[c1] == Some(lb));
                assert(post.reqs@[r as int].state != RequestState::Done);
                assert(post.reqs@[r as int].state == RequestState::Running);
                assert(post.reqs@[r as int].live@ == pre.reqs@[r as int].live@);
                assert(pre.reqs@[r as int].live@[c1] == Some(lb));
                assert(pre.decls@[c1].kind == Kind::Overwrite);
                lemma_spec_commit_r_live_cell(pre, post, r, take_snaps, c1);
                lemma_spec_commit_priv_cell_origin(pre, post, r, take_snaps, rr, c2, k, lb);
            }
        }
    };
}

proof fn lemma_spec_commit_preserves_inv(
    pre: Contexts,
    post: Contexts,
    r: usize,
    take_snaps: Seq<bool>,
)
    requires
        spec_inv(pre),
        spec_commit(pre, post, r, take_snaps),
    ensures
        spec_inv(post),
        spec_handoff_keeps(pre, post),
        spec_fault_keeps(pre, post),
        spec_recorded(pre, post),
{
    lemma_spec_commit_count(pre, post, r, take_snaps);
    lemma_spec_commit_block(pre, post, r, take_snaps);
    lemma_spec_commit_req(pre, post, r, take_snaps);
    lemma_spec_commit_step(pre, post, r, take_snaps);
    lemma_spec_commit_content(pre, post, r, take_snaps);
    lemma_spec_commit_retained(pre, post, r, take_snaps);
    lemma_spec_commit_priv(pre, post, r, take_snaps);
    lemma_spec_commit_not_fault(pre, post, r, take_snaps);
}

// ---------------------------------------------------------------------------
// Master inductive safety theorem (C1–C12)
// ---------------------------------------------------------------------------

/// Master inductive safety theorem (`ContextsProofs.tla`): every `spec_next` or `spec_stutter`
/// transition from a valid state preserves `spec_inv` and establishes all 12 safety properties
/// C1–C12 (`Coherent`, `Retained`, `Keyed`, `Snapshotted`, `Isolated`, `Bounded`, `HandoffKeeps`,
/// `FaultKeeps`, `Reserved`, `Published`, `Recorded`, `Released`).
pub proof fn lemma_contexts_next_preserves_inv(pre: Contexts, post: Contexts)
    requires
        spec_inv(pre),
        spec_next(pre, post) || spec_stutter(pre, post),
    ensures
        spec_inv(post),
        post.coherent(),
        post.retained(),
        post.keyed(),
        post.snapshotted(),
        post.isolated(),
        post.bounded(),
        post.reserved(),
        post.published(),
        post.released(),
        spec_handoff_keeps(pre, post),
        spec_fault_keeps(pre, post),
        spec_recorded(pre, post),
{
    if spec_stutter(pre, post) {
        lemma_spec_stutter_preserves_inv(pre, post);
    } else if exists|home: usize, prompt: Seq<Token>| spec_add_request(pre, post, home, prompt) {
        let (home, prompt) = choose|home: usize, prompt: Seq<Token>|
            spec_add_request(pre, post, home, prompt);
        lemma_spec_add_request_preserves_inv(pre, post, home, prompt);
    } else if exists|r: usize| spec_admit(pre, post, r) {
        let r = choose|r: usize| spec_admit(pre, post, r);
        lemma_spec_admit_preserves_inv(pre, post, r);
    } else if exists|r: usize, bound: usize| spec_pick(pre, post, r, bound) {
        let (r, bound) = choose|r: usize, bound: usize|
            spec_pick(pre, post, r, bound);
        lemma_spec_pick_preserves_inv(pre, post, r, bound);
    } else if exists|r: usize, tokens: Seq<Token>| spec_forward(pre, post, r, tokens) {
        let (r, tokens) = choose|r: usize, tokens: Seq<Token>|
            spec_forward(pre, post, r, tokens);
        lemma_spec_forward_preserves_inv(pre, post, r, tokens);
    } else if exists|r: usize, take_snaps: Seq<bool>|
        spec_commit(pre, post, r, take_snaps)
    {
        let (r, take_snaps) =
            choose|r: usize, take_snaps: Seq<bool>|
                spec_commit(pre, post, r, take_snaps);
        lemma_spec_commit_preserves_inv(pre, post, r, take_snaps);
    } else if exists|r: usize| spec_discard(pre, post, r) {
        let r = choose|r: usize| spec_discard(pre, post, r);
        lemma_spec_discard_preserves_inv(pre, post, r);
    } else if exists|r: usize| spec_preempt(pre, post, r) {
        let r = choose|r: usize| spec_preempt(pre, post, r);
        lemma_spec_preempt_preserves_inv(pre, post, r);
    } else if exists|b: usize| spec_reclaim(pre, post, b) {
        let b = choose|b: usize| spec_reclaim(pre, post, b);
        lemma_spec_reclaim_preserves_inv(pre, post, b);
    } else if exists|decls: Option<Seq<ContextDecl>>| spec_replace(pre, post, decls) {
        let decls = choose|decls: Option<Seq<ContextDecl>>| spec_replace(pre, post, decls);
        lemma_spec_replace_preserves_inv(pre, post, decls);
    } else if spec_fault(pre, post) {
        lemma_spec_fault_preserves_inv(pre, post);
    } else {
        let (r, g2) = choose|r: usize, g2: usize| spec_move(pre, post, r, g2);
        lemma_spec_move_preserves_inv(pre, post, r, g2);
    }
    post.lemma_wf_implies_safety();
}

/// Every step of `Contexts::spec_step` refines `Contexts.tla`'s `Next` action or stuttering.
pub proof fn lemma_spec_step_implies_next_or_stutter(pre: Contexts, post: Contexts, input: Input)
    requires
        Contexts::spec_step(pre, post, input),
    ensures
        spec_next(pre, post) || spec_stutter(pre, post),
{
    if !spec_stutter(pre, post) {
        match input {
            Input::AddRequest { home, prompt } => {
                assert(spec_add_request(pre, post, home, prompt@));
            }
            Input::Admit { request } => {
                assert(spec_admit(pre, post, request));
            }
            Input::Pick { request, bound } => {
                assert(spec_pick(pre, post, request, bound));
            }
            Input::Forward { request, tokens } => {
                assert(spec_forward(pre, post, request, tokens@));
            }
            Input::Commit { request, snapshots: _ } => {
                let take_snaps = choose|take_snaps: Seq<bool>|
                    spec_commit(pre, post, request, take_snaps);
                assert(spec_commit(pre, post, request, take_snaps));
            }
            Input::Discard { request } => {
                assert(spec_discard(pre, post, request));
            }
            Input::Preempt { request } => {
                assert(spec_preempt(pre, post, request));
            }
            Input::Reclaim { block } => {
                assert(spec_reclaim(pre, post, block));
            }
            Input::Fault => {
                assert(spec_fault(pre, post));
            }
            Input::Replace { decls } => {
                let ds = match decls {
                    Some(d) => Some(d@),
                    None => None,
                };
                assert(spec_replace(pre, post, ds));
            }
            Input::MoveGroup { request, group } => {
                assert(spec_move(pre, post, request, group));
            }
        }
    }
}

/// Every `Machine::take` step from a valid `Contexts` state preserves `spec_inv` and establishes
/// all 12 `ContextSafety.tla` properties C1–C12 (`Coherent`, `Retained`, `Keyed`, `Snapshotted`,
/// `Isolated`, `Bounded`, `HandoffKeeps`, `FaultKeeps`, `Reserved`, `Published`, `Recorded`,
/// `Released`).
pub proof fn lemma_take_preserves_safety(pre: Contexts, post: Contexts, input: Input)
    requires
        pre.inv(),
        Contexts::spec_step(pre, post, input),
    ensures
        spec_inv(post),
        post.coherent(),
        post.retained(),
        post.keyed(),
        post.snapshotted(),
        post.isolated(),
        post.bounded(),
        post.reserved(),
        post.published(),
        post.released(),
        spec_handoff_keeps(pre, post),
        spec_fault_keeps(pre, post),
        spec_recorded(pre, post),
{
    lemma_spec_step_implies_next_or_stutter(pre, post, input);
    lemma_contexts_next_preserves_inv(pre, post);
}

} // verus!

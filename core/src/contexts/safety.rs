//! Spec-level safety: the invariant implies C1–C12, and the lemmas the actions share to carry
//! it across a transition.

use vstd::prelude::*;

use crate::collections::DenseMap;
use crate::key::Key;

#[cfg(verus_keep_ghost)]
use super::keys::*;
#[cfg(verus_keep_ghost)]
use super::spec::*;
use super::types::*;

verus! {

// ---------------------------------------------------------------------------
// Positions and digests
// ---------------------------------------------------------------------------

/// A position below `ni` blocks of `b` lies in one of them, at one of its `b` slots.
pub(crate) proof fn lemma_block_in_range(i: int, b: int, ni: int)
    requires
        b >= 1,
        0 <= i,
        i < ni * b,
    ensures
        0 <= block_of(i, b) < ni,
        0 <= slot_of(i, b) < b,
        block_of(i, b) * b + slot_of(i, b) == i,
        block_of(i, b) * b <= i < (block_of(i, b) + 1) * b,
{
    assert(i == (i / b) * b + (i % b)) by (nonlinear_arith)
        requires b >= 1, i >= 0;
    assert(0 <= i % b < b) by (nonlinear_arith)
        requires b >= 1, i >= 0;
    assert(0 <= i / b) by (nonlinear_arith)
        requires b >= 1, i >= 0;
    assert((i / b) * b <= i && i < (i / b + 1) * b) by (nonlinear_arith)
        requires b >= 1, i >= 0, i == (i / b) * b + (i % b), 0 <= i % b < b;
    assert(i / b < ni) by (nonlinear_arith)
        requires b >= 1, i >= 0, i < ni * b, (i / b) * b <= i;
}

/// A block whose positions all lie before `n` is one of the first `n / b`; a block at or past
/// `n / b` ends past `n`.
pub(crate) proof fn lemma_block_past(k: int, n: int, b: int)
    requires
        b >= 1,
        n >= 0,
        k >= n / b,
    ensures
        (k + 1) * b > n,
{
    assert(n == (n / b) * b + (n % b) && 0 <= n % b < b) by (nonlinear_arith)
        requires b >= 1, n >= 0;
    assert((k + 1) * b >= (n / b + 1) * b) by (nonlinear_arith)
        requires b >= 1, k >= n / b;
    assert((n / b + 1) * b == (n / b) * b + b) by (nonlinear_arith);
}

/// The digest of block `k` depends only on the tokens through the block and the `after` tokens
/// past it: it is the same over any record extending them.
pub(crate) proof fn lemma_block_digest_extend(
    ver: nat,
    c: nat,
    by_content: bool,
    after: nat,
    salt: Seq<u8>,
    s1: Seq<Token>,
    s2: Seq<Token>,
    x: Seq<Placeholder>,
    k: int,
    b: nat,
)
    requires
        b >= 1,
        k >= 0,
        (k + 1) * (b as int) + (after as int) <= s1.len(),
        s1.len() <= s2.len(),
        s2.subrange(0, s1.len() as int) == s1,
    ensures
        spec_block_digest(ver, c, by_content, after, salt, s1, x, k, b)
            == spec_block_digest(ver, c, by_content, after, salt, s2, x, k, b),
{
    let bi = b as int;
    assert(k * bi >= 0) by (nonlinear_arith)
        requires k >= 0, bi >= 1;
    assert(k * bi + bi == (k + 1) * bi) by (nonlinear_arith);
    assert forall|i: int| 0 <= i < s1.len() implies s2[i] == s1[i] by {
        assert(s2.subrange(0, s1.len() as int)[i] == s1[i]);
    };
    if by_content {
        let kk = (k + 1) as nat;
        assert(((kk - 1) * b) as int == k * bi && (kk * b) as int == (k + 1) * bi) by (nonlinear_arith)
            requires kk as int == k + 1, bi == b as int, k >= 0;
        assert(s1.subrange(k * bi, (k + 1) * bi) =~= s2.subrange(k * bi, (k + 1) * bi));
        assert(spec_block_words(s1, x, kk, b) == spec_block_words(s2, x, kk, b));
    } else {
        let kk = (k + 1) as nat;
        assert((kk * b) as int == (k + 1) * bi) by (nonlinear_arith)
            requires kk as int == k + 1, bi == b as int;
        assert(s1.subrange(0, (kk * b) as int) =~= s2.subrange(0, (kk * b) as int));
        lemma_chain_prefix(salt, s1, s2, x, kk, b);
        assert(s1.subrange((k + 1) * bi, (k + 1) * bi + after as int)
            =~= s2.subrange((k + 1) * bi, (k + 1) * bi + after as int));
    }
}

/// The digest of a snapshot at depth `d` is the same over any record extending the first `d`
/// tokens.
pub(crate) proof fn lemma_snap_digest_extend(ver: nat, c: nat, salt: Seq<u8>, s1: Seq<Token>, s2: Seq<Token>, x: Seq<Placeholder>, d: int, b: nat)
    requires
        b >= 1,
        0 <= d <= s1.len(),
        s1.len() <= s2.len(),
        s2.subrange(0, s1.len() as int) == s1,
    ensures
        spec_snap_digest(ver, c, salt, s1, x, d, b) == spec_snap_digest(ver, c, salt, s2, x, d, b),
{
    let bi = b as int;
    let q = d / bi;
    assert(0 <= q && q * bi <= d) by (nonlinear_arith)
        requires bi >= 1, d >= 0, q == d / bi;
    let qn = q as nat;
    assert((qn * b) as int == q * bi) by (nonlinear_arith)
        requires qn as int == q, bi == b as int;
    assert forall|i: int| 0 <= i < s1.len() implies s2[i] == s1[i] by {
        assert(s2.subrange(0, s1.len() as int)[i] == s1[i]);
    };
    assert(s1.subrange(0, (qn * b) as int) =~= s2.subrange(0, (qn * b) as int));
    lemma_chain_prefix(salt, s1, s2, x, qn, b);
}

// ---------------------------------------------------------------------------
// Steps in flight
// ---------------------------------------------------------------------------

/// What `step_inv` states of step `j` of `req` once it ran: it ran from the position the step
/// before it left, over its bound, and left that step's record and the tokens it reported.
pub open(crate) spec fn spec_ran_step(req: Request, j: int) -> bool {
    let s = req.steps@[j];
    &&& s.base as int == spec_prev_n(req, j)
    &&& s.top as int == s.base as int + s.bound as int
    &&& s.base < s.committed_pos
    &&& s.committed_pos <= s.top
    &&& s.record@ == spec_prev_record(req, j) + s.out@
    &&& (s.committed_pos as int) < s.record@.len()
}

/// Through the first `k` steps that ran, each from the position the one before it left: the
/// position and the record the `k`-th leaves extend the request's own, lie within its
/// reservation, and extend what every earlier step left.
#[verifier::spinoff_prover]
#[verifier::rlimit(60)]
pub(crate) proof fn lemma_step_chain_prefix(req: Request, k: int)
    requires
        (req.n as int) < req.rec@.len(),
        0 <= k <= spec_ran_count(req.steps@) as int,
        forall|i: int, j: int|
            0 <= j < i < req.steps@.len() && req.steps@[i].forwarded ==> req.steps@[j].forwarded,
        forall|j: int| 0 <= j < req.steps@.len() && (#[trigger] req.steps@[j]).forwarded ==> spec_ran_step(req, j),
    ensures
        req.n as int <= spec_prev_n(req, k),
        spec_prev_n(req, k) <= req.n as int + spec_sum_bounds(req.steps@.subrange(0, k)) as int,
        spec_prev_n(req, k) <= spec_upper(req),
        spec_prev_n(req, k) < spec_prev_record(req, k).len(),
        req.rec@.len() <= spec_prev_record(req, k).len(),
        spec_prev_record(req, k).subrange(0, req.rec@.len() as int) == req.rec@,
        forall|j: int| 0 <= j < k ==> {
            let s = #[trigger] req.steps@[j];
            &&& req.n as int <= s.base as int
            &&& (s.top as int) <= req.n as int + spec_sum_bounds(req.steps@.subrange(0, j + 1)) as int
            &&& (s.top as int) <= spec_upper(req)
            &&& (s.committed_pos as int) <= spec_prev_n(req, k)
            &&& s.record@.len() <= spec_prev_record(req, k).len()
            &&& spec_prev_record(req, k).subrange(0, s.record@.len() as int) == s.record@
        },
    decreases k,
{
    lemma_ran_count_props(req.steps@);
    let len = req.steps@.len() as int;
    lemma_sum_bounds_subrange_mono(req.steps@, k, len);
    assert(req.steps@.subrange(0, len) =~= req.steps@);
    if k == 0 {
        assert(req.steps@.subrange(0, 0) =~= Seq::<Step>::empty());
        assert(req.rec@.subrange(0, req.rec@.len() as int) =~= req.rec@);
    } else {
        lemma_step_chain_prefix(req, k - 1);
        let s = req.steps@[k - 1];
        assert(s.forwarded);
        assert(spec_ran_step(req, k - 1));
        let prev = spec_prev_record(req, k - 1);
        let cur = s.record@;
        assert(spec_prev_record(req, k) == cur);
        assert(spec_prev_n(req, k) == s.committed_pos as int);
        assert(s.base as int == spec_prev_n(req, k - 1));
        assert(req.steps@.subrange(0, k).drop_last() =~= req.steps@.subrange(0, k - 1));
        assert(req.steps@.subrange(0, k).last() == s);
        assert(spec_sum_bounds(req.steps@.subrange(0, k))
            == spec_sum_bounds(req.steps@.subrange(0, k - 1)) + s.bound as nat);
        assert(prev.len() <= cur.len());
        assert(cur.subrange(0, req.rec@.len() as int) =~= req.rec@) by {
            assert forall|i: int| 0 <= i < req.rec@.len() implies cur[i] == req.rec@[i] by {
                assert(prev.subrange(0, req.rec@.len() as int)[i] == req.rec@[i]);
            };
        };
        assert forall|j: int| 0 <= j < k implies {
            let sj = #[trigger] req.steps@[j];
            &&& req.n as int <= sj.base as int
            &&& (sj.top as int) <= req.n as int + spec_sum_bounds(req.steps@.subrange(0, j + 1)) as int
            &&& (sj.top as int) <= spec_upper(req)
            &&& (sj.committed_pos as int) <= spec_prev_n(req, k)
            &&& sj.record@.len() <= spec_prev_record(req, k).len()
            &&& spec_prev_record(req, k).subrange(0, sj.record@.len() as int) == sj.record@
        } by {
            let sj = req.steps@[j];
            lemma_sum_bounds_subrange_mono(req.steps@, j + 1, len);
            if j < k - 1 {
                assert((sj.committed_pos as int) <= spec_prev_n(req, k - 1));
                assert((sj.committed_pos as int) <= s.base as int);
                assert(sj.record@.len() <= prev.len());
                assert forall|i: int| 0 <= i < sj.record@.len() implies cur[i] == sj.record@[i] by {
                    assert(prev.subrange(0, sj.record@.len() as int)[i] == sj.record@[i]);
                };
                assert(cur.subrange(0, sj.record@.len() as int) =~= sj.record@);
            } else {
                assert(j == k - 1);
                assert(sj == s);
                assert(req.n as int <= s.base as int);
                assert((s.top as int) <= req.n as int + spec_sum_bounds(req.steps@.subrange(0, k)) as int);
                assert(cur.subrange(0, cur.len() as int) =~= cur);
            }
        };
    }
}

/// The device's progress (`DevN`, `DevRec`) extends the request's committed position and record,
/// within its reservation, and every step that ran lies within it.
pub(crate) proof fn lemma_step_chain(req: Request)
    requires
        (req.n as int) < req.rec@.len(),
        forall|i: int, j: int|
            0 <= j < i < req.steps@.len() && req.steps@[i].forwarded ==> req.steps@[j].forwarded,
        forall|j: int| 0 <= j < req.steps@.len() && (#[trigger] req.steps@[j]).forwarded ==> spec_ran_step(req, j),
    ensures
        spec_ran_count(req.steps@) <= req.steps@.len(),
        spec_dev_n(req) == spec_prev_n(req, spec_ran_count(req.steps@) as int),
        spec_dev_rec(req) == spec_prev_record(req, spec_ran_count(req.steps@) as int),
        req.n as int <= spec_dev_n(req),
        spec_dev_n(req) <= spec_upper(req),
        spec_dev_n(req) < spec_dev_rec(req).len(),
        req.rec@.len() <= spec_dev_rec(req).len(),
        spec_dev_rec(req).subrange(0, req.rec@.len() as int) == req.rec@,
        forall|j: int| 0 <= j < spec_ran_count(req.steps@) ==> {
            let s = #[trigger] req.steps@[j];
            &&& s.forwarded
            &&& req.n as int <= s.base as int
            &&& (s.top as int) <= spec_upper(req)
            &&& (s.committed_pos as int) <= spec_dev_n(req)
            &&& s.record@.len() <= spec_dev_rec(req).len()
            &&& spec_dev_rec(req).subrange(0, s.record@.len() as int) == s.record@
        },
{
    lemma_ran_count_props(req.steps@);
    lemma_step_chain_prefix(req, spec_ran_count(req.steps@) as int);
}

/// `lemma_step_chain` for a running request of a state satisfying `req_inv` and `step_inv`;
/// the device's progress also lies within `max_len`.
pub(crate) proof fn lemma_step_chain_of(s: Contexts, r: int)
    requires
        s.req_inv(),
        s.step_inv(),
        0 <= r < s.reqs@.len(),
        s.reqs@[r].state == RequestState::Running,
    ensures
        forall|i: int, j: int|
            0 <= j < i < s.reqs@[r].steps@.len() && s.reqs@[r].steps@[i].forwarded
                ==> s.reqs@[r].steps@[j].forwarded,
        forall|j: int| 0 <= j < s.reqs@[r].steps@.len() && (#[trigger] s.reqs@[r].steps@[j]).forwarded
            ==> spec_ran_step(s.reqs@[r], j),
        spec_ran_count(s.reqs@[r].steps@) <= s.reqs@[r].steps@.len(),
        (s.reqs@[r].n as int) < s.reqs@[r].rec@.len(),
        spec_upper(s.reqs@[r]) <= s.max_len as int,
        s.reqs@[r].n as int <= spec_dev_n(s.reqs@[r]),
        spec_dev_n(s.reqs@[r]) <= spec_upper(s.reqs@[r]),
        spec_dev_n(s.reqs@[r]) < spec_dev_rec(s.reqs@[r]).len(),
        s.reqs@[r].rec@.len() <= spec_dev_rec(s.reqs@[r]).len(),
        spec_dev_rec(s.reqs@[r]).subrange(0, s.reqs@[r].rec@.len() as int) == s.reqs@[r].rec@,
        forall|j: int| 0 <= j < spec_ran_count(s.reqs@[r].steps@) ==> {
            let st = #[trigger] s.reqs@[r].steps@[j];
            &&& st.forwarded
            &&& s.reqs@[r].n as int <= st.base as int
            &&& (st.top as int) <= spec_upper(s.reqs@[r])
            &&& (st.committed_pos as int) <= spec_dev_n(s.reqs@[r])
            &&& st.record@.len() <= spec_dev_rec(s.reqs@[r]).len()
            &&& spec_dev_rec(s.reqs@[r]).subrange(0, st.record@.len() as int) == st.record@
        },
{
    reveal(Contexts::step_inv);
    let req = s.reqs@[r];
    assert forall|j: int| 0 <= j < req.steps@.len() && (#[trigger] req.steps@[j]).forwarded implies
        spec_ran_step(req, j)
    by {
        assert(req.steps@[j] == req.steps@[j]);
    };
    lemma_step_chain(req);
}

// ---------------------------------------------------------------------------
// The shared-block catalogue
// ---------------------------------------------------------------------------

/// `shared_inv` depends only on the shared blocks, `ever` and the block size.
pub(crate) proof fn lemma_shared_inv_frame(a: Contexts, b: Contexts)
    requires
        a.shared_inv(),
        b.shared@ == a.shared@,
        b.ever@ == a.ever@,
        b.block_size == a.block_size,
    ensures
        b.shared_inv(),
{
    assert forall|g: int, d: Key| #[trigger] b.has(g, d) implies {
        let e = b.entry(g, d);
        &&& e.val@.len() == b.block_size as int
        &&& e.val@ =~= key_content(e.spec_key(), b.block_size as nat)
        &&& e.form != KeyForm::Content ==> b.ever@.contains(e.tokens@)
    } by {
        assert(a.has(g, d));
    };
    assert forall|g1: int, d1: Key, g2: int, d2: Key|
        #[trigger] b.has(g1, d1) && #[trigger] b.has(g2, d2)
        && b.entry(g1, d1).id.is_some()
        && b.entry(g1, d1).id == b.entry(g2, d2).id implies g1 == g2 && d1 == d2
    by {
        assert(a.has(g1, d1) && a.has(g2, d2));
    };
}

/// Under `spec_shared_same`, every group knows the same shared blocks under the same digests.
pub(crate) proof fn lemma_shared_same_views(pre: Contexts, post: Contexts)
    requires
        spec_shared_same(pre, post),
        post.shared@.len() == pre.shared@.len(),
    ensures
        forall|g: int| 0 <= g < pre.shared@.len() ==>
            #[trigger] post.shared@[g].map_view() == pre.shared@[g].map_view(),
        forall|g: int, x: Key| #[trigger] post.has(g, x) == pre.has(g, x),
        forall|g: int, x: Key| 0 <= g < pre.shared@.len() ==> #[trigger] post.entry(g, x) == pre.entry(g, x),
        forall|g: int, bytes: Seq<u8>| #[trigger] post.found(g, bytes) == pre.found(g, bytes),
{
    assert forall|g: int| 0 <= g < pre.shared@.len() implies
        #[trigger] post.shared@[g].map_view() == pre.shared@[g].map_view()
    by {
        assert(spec_group_same(pre, post, g));
    };
    assert forall|g: int, bytes: Seq<u8>| #[trigger] post.found(g, bytes) == pre.found(g, bytes) by {
        if post.found(g, bytes) {
            let d = choose|d: Key| d.0@ == bytes && #[trigger] post.has(g, d);
            assert(pre.has(g, d));
        }
        if pre.found(g, bytes) {
            let d = choose|d: Key| d.0@ == bytes && #[trigger] pre.has(g, d);
            assert(post.has(g, d));
        }
    };
}

/// `shared_inv` holds of a state whose groups know the same shared blocks, with the same `ever`.
pub(crate) proof fn lemma_shared_inv_same(pre: Contexts, post: Contexts)
    requires
        pre.shared_inv(),
        spec_shared_same(pre, post),
        post.shared@.len() == pre.shared@.len(),
        post.ever@ == pre.ever@,
        post.block_size == pre.block_size,
    ensures
        post.shared_inv(),
{
    lemma_shared_same_views(pre, post);
    assert forall|g: int, d: Key| #[trigger] post.has(g, d) implies {
        let e = post.entry(g, d);
        &&& e.val@.len() == post.block_size as int
        &&& e.val@ =~= key_content(e.spec_key(), post.block_size as nat)
        &&& e.form != KeyForm::Content ==> post.ever@.contains(e.tokens@)
    } by {
        assert(pre.has(g, d));
    };
    assert forall|g1: int, d1: Key, g2: int, d2: Key|
        #[trigger] post.has(g1, d1) && #[trigger] post.has(g2, d2)
        && post.entry(g1, d1).id.is_some()
        && post.entry(g1, d1).id == post.entry(g2, d2).id implies g1 == g2 && d1 == d2
    by {
        assert(pre.has(g1, d1) && pre.has(g2, d2));
    };
}

/// A stutter from `mid` to `post` changes no view an action's spec takes of its post-state:
/// an action spec relating `pre` to `mid` relates `pre` to `post` (reveal it after this).
pub(crate) proof fn lemma_stutter_keeps(pre: Contexts, mid: Contexts, post: Contexts)
    requires
        spec_stutter(mid, post),
    ensures
        post.shared@.len() == mid.shared@.len(),
        forall|g: int| 0 <= g < mid.shared@.len() ==>
            #[trigger] post.shared@[g].map_view() == mid.shared@[g].map_view(),
        forall|g: int| 0 <= g < mid.shared@.len() ==>
            (#[trigger] spec_group_same(pre, post, g)) == spec_group_same(pre, mid, g),
        forall|g: int, x: Key| #[trigger] post.has(g, x) == mid.has(g, x),
        forall|g: int, x: Key| 0 <= g < mid.shared@.len() ==> #[trigger] post.entry(g, x) == mid.entry(g, x),
        forall|g: int, bytes: Seq<u8>| #[trigger] post.found(g, bytes) == mid.found(g, bytes),
{
    lemma_shared_same_views(mid, post);
}

// ---------------------------------------------------------------------------
// Carrying the invariant across a transition
// ---------------------------------------------------------------------------

/// A request slot that is not running and holds nothing, in the layer's shape: what
/// `config_wf` and `req_inv` ask of a request that is not running.
pub open(crate) spec fn spec_idle(s: Contexts, q: Request) -> bool {
    let b = s.block_size as nat;
    &&& q.state != RequestState::Running
    &&& (q.group as int) < s.shared@.len()
    &&& spec_req_shape(q, s.decls@.len() as int, s.num_indices as int, b)
    &&& q.state != RequestState::Free ==> q.rec@.len() >= 1 && spec_chain_ok(q, b)
    &&& q.state == RequestState::Waiting ==> q.rec@.len() < s.max_len as int
    &&& q.n == 0
    &&& q.steps@.len() == 0
    &&& spec_cells_released(q, b)
}

/// Every shared block a running request of `pre` holds is one its group knows in `post`.
pub open(crate) spec fn spec_holders_kept(pre: Contexts, post: Contexts) -> bool {
    forall|r: int, c: int, k: int|
        0 <= r < pre.reqs@.len() && pre.reqs@[r].state == RequestState::Running
        && 0 <= c < pre.decls@.len() && 0 <= k < pre.num_indices as int ==>
        match #[trigger] pre.reqs@[r].tab@[c]@[k] {
            Cell::Shared(d) => post.has(pre.reqs@[r].group as int, d),
            _ => true,
        }
}

/// `spec_holders_kept` when every shared block `pre` knows `post` knows too.
pub(crate) proof fn lemma_holders_kept(pre: Contexts, post: Contexts)
    requires
        pre.req_inv(),
        forall|g: int, x: Key| #[trigger] pre.has(g, x) ==> post.has(g, x),
    ensures
        spec_holders_kept(pre, post),
{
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
            },
            _ => {},
        }
    };
}

/// Request `q` keeps every snapshot `p` holds as `p` held it: it runs only if `p` ran, with the
/// same isolation key, inputs and snapshot cells, at least `p`'s committed positions, and a
/// record that extends `p`'s.
pub(crate) open spec fn spec_snaps_kept(decls: Seq<ContextDecl>, ni: int, p: Request, q: Request) -> bool {
    q.state == RequestState::Running ==> {
        &&& p.state == RequestState::Running
        &&& q.salt@ == p.salt@
        &&& q.inputs@ == p.inputs@
        &&& p.n <= q.n
        &&& p.rec@.len() <= q.rec@.len()
        &&& q.rec@.subrange(0, p.rec@.len() as int) == p.rec@
        &&& forall|c: int, k: int|
            0 <= c < decls.len() && decls[c].kind == Kind::Overwrite && 0 <= k < ni
            ==> #[trigger] q.tab@[c]@[k] == p.tab@[c]@[k]
    }
}

/// `snap_inv` holds of `post` when its configuration and version are `pre`'s and every request
/// of `post` that runs keeps the snapshots it held in `pre` (`spec_snaps_kept`): a snapshot lies
/// at most at the committed positions, so the record's extension keeps its digest.
pub(crate) proof fn lemma_snap_frame(pre: Contexts, post: Contexts)
    requires
        pre.state_wf(),
        post.block_size == pre.block_size,
        post.num_indices == pre.num_indices,
        post.decls@ == pre.decls@,
        post.ver == pre.ver,
        forall|r: int| 0 <= r < post.reqs@.len() && (#[trigger] post.reqs@[r]).state == RequestState::Running ==> {
            &&& r < pre.reqs@.len()
            &&& spec_snaps_kept(pre.decls@, pre.num_indices as int, pre.reqs@[r], post.reqs@[r])
        },
    ensures
        post.snap_inv(),
{
    reveal(Contexts::snap_inv);
    let b = pre.block_size as int;
    assert forall|r: int| 0 <= r < post.reqs@.len() && (#[trigger] post.reqs@[r]).state == RequestState::Running implies {
        let req = post.reqs@[r];
        forall|c: int, k: int|
            0 <= c < post.decls@.len()
            && post.decls@[c].kind == Kind::Overwrite
            && 0 <= k < post.num_indices as int ==>
            match #[trigger] req.tab@[c]@[k] {
                Cell::Shared(d) => {
                    &&& (k + 1) * (post.block_size as int) <= req.n as int
                    &&& d.0@ == spec_snap_digest(
                        post.ver as nat,
                        c as nat,
                        req.salt@,
                        req.rec@,
                        req.inputs@,
                        (k + 1) * (post.block_size as int),
                        post.block_size as nat,
                    )
                },
                _ => true,
            }
    } by {
        let p = pre.reqs@[r];
        let q = post.reqs@[r];
        assert(spec_snaps_kept(pre.decls@, pre.num_indices as int, p, q));
        assert(pre.reqs@[r] == p);
        assert((p.n as int) < p.rec@.len());
        assert forall|c: int, k: int|
            0 <= c < post.decls@.len()
            && post.decls@[c].kind == Kind::Overwrite
            && 0 <= k < post.num_indices as int implies
            match #[trigger] q.tab@[c]@[k] {
                Cell::Shared(d) => {
                    &&& (k + 1) * b <= q.n as int
                    &&& d.0@ == spec_snap_digest(post.ver as nat, c as nat, q.salt@, q.rec@, q.inputs@, (k + 1) * b, b as nat)
                },
                _ => true,
            }
        by {
            assert(q.tab@[c]@[k] == p.tab@[c]@[k]);
            match p.tab@[c]@[k] {
                Cell::Shared(d) => {
                    assert((k + 1) * b <= p.n as int);
                    assert(d.0@ == spec_snap_digest(pre.ver as nat, c as nat, p.salt@, p.rec@, p.inputs@, (k + 1) * b, b as nat));
                    assert(0 <= (k + 1) * b) by (nonlinear_arith) requires k >= 0, b >= 1;
                    lemma_snap_digest_extend(pre.ver as nat, c as nat, p.salt@, p.rec@, q.rec@, p.inputs@, (k + 1) * b, b as nat);
                },
                _ => {},
            }
        };
    };
}

/// A tier whose blocks are keyed and of committed prefixes under `e1` is so under every larger
/// set of committed prefixes `e2`.
pub(crate) proof fn lemma_tier_ever(tier: Map<Key, Shared>, e1: Set<Seq<Token>>, e2: Set<Seq<Token>>, b: nat)
    requires
        tier_inv(tier, e1, b),
        e1.subset_of(e2),
    ensures
        tier_inv(tier, e2, b),
{
    reveal(tier_inv);
    assert forall|d: Key| #[trigger] tier.contains_key(d) implies {
        let e = tier[d];
        &&& e.val@.len() == b as int
        &&& e.val@ =~= key_content(e.spec_key(), b)
        &&& e.form != KeyForm::Content ==> e2.contains(e.tokens@)
    } by {
        let e = tier[d];
        if e.form != KeyForm::Content {
            assert(e1.contains(e.tokens@));
        }
    };
}

/// The invariant holds of `post` when the configuration and version are `pre`'s, the published
/// keys only grow, `post`'s
/// shared blocks satisfy `shared_inv` and still include every one a running request holds, and
/// every request of `post` is either unchanged from `pre` or idle (`spec_idle`).
pub(crate) proof fn lemma_idle_frame(pre: Contexts, post: Contexts)
    requires
        pre.state_wf(),
        spec_same_config(pre, post),
        pre.ever@.subset_of(post.ever@),
        pre.pubs@.subset_of(post.pubs@),
        post.ver == pre.ver,
        post.shared_inv(),
        spec_holders_kept(pre, post),
        forall|r: int| 0 <= r < post.reqs@.len() ==>
            (r < pre.reqs@.len() && (#[trigger] post.reqs@[r]) == pre.reqs@[r]) || spec_idle(post, post.reqs@[r]),
    ensures
        post.state_wf(),
{
    let b = pre.block_size as int;
    let nc = pre.decls@.len() as int;
    let ni = pre.num_indices as int;
    reveal(Contexts::step_inv);
    reveal(Contexts::content_inv);
    reveal(Contexts::retained_inv);
    lemma_tier_ever(pre.tier.map_view(), pre.ever@, post.ever@, pre.block_size as nat);

    assert forall|r: int| 0 <= r < post.reqs@.len() implies {
        let req = #[trigger] post.reqs@[r];
        &&& (req.group as int) < post.shared@.len()
        &&& spec_req_shape(req, post.decls@.len() as int, post.num_indices as int, post.block_size as nat)
        &&& req.state != RequestState::Free ==> {
            &&& req.rec@.len() >= 1
            &&& spec_chain_ok(req, post.block_size as nat)
        }
    } by {
        if r < pre.reqs@.len() && post.reqs@[r] == pre.reqs@[r] {
            assert(pre.reqs@[r] == post.reqs@[r]);
        }
    };
    assert(post.config_wf());

    assert forall|r: int| 0 <= r < post.reqs@.len() implies {
        let req = #[trigger] post.reqs@[r];
        &&& (req.state == RequestState::Waiting || req.state == RequestState::Running)
            ==> req.rec@.len() < post.max_len as int
        &&& req.state != RequestState::Running ==> {
            &&& req.n == 0
            &&& req.steps@.len() == 0
            &&& spec_cells_released(req, post.block_size as nat)
        }
        &&& req.state == RequestState::Running ==> {
            &&& (req.n as int) < req.rec@.len()
            &&& (req.n as int) < post.max_len as int
            &&& req.steps@.len() <= post.max_in_flight as nat
            &&& spec_upper(req) <= post.max_len as int
            &&& forall|c: int| 0 <= c < post.decls@.len() ==> {
                let d = #[trigger] post.decls@[c];
                &&& d.kind == Kind::Append ==> !req.live@[c] && req.lval@[c].is_none()
                &&& d.kind == Kind::Overwrite ==> req.live@[c] && req.lval@[c].is_some()
            }
            &&& forall|c: int, k: int| 0 <= c < post.decls@.len() && 0 <= k < post.num_indices as int ==>
                match #[trigger] req.tab@[c]@[k] {
                    Cell::Empty => true,
                    Cell::Own => post.decls@[c].kind == Kind::Append
                        && k * b < spec_upper_c(req, post.decls@[c].ahead as nat),
                    Cell::Shared(d) => post.has(req.group as int, d)
                        && (post.decls@[c].kind == Kind::Append ==> (k + 1) * b <= req.n as int),
                }
            &&& forall|c: int, k: int| 0 <= c < post.decls@.len() && 0 <= k < post.num_indices as int
                && #[trigger] req.tab@[c]@[k] != Cell::Own ==> req.pval@[c][k] =~= blank_val(post.block_size as nat)
        }
    } by {
        if r < pre.reqs@.len() && post.reqs@[r] == pre.reqs@[r] {
            let req = pre.reqs@[r];
            assert(pre.reqs@[r] == req);
            if req.state == RequestState::Running {
                assert forall|c: int, k: int| 0 <= c < nc && 0 <= k < ni implies
                    match #[trigger] req.tab@[c]@[k] {
                        Cell::Empty => true,
                        Cell::Own => post.decls@[c].kind == Kind::Append
                            && k * b < spec_upper_c(req, post.decls@[c].ahead as nat),
                        Cell::Shared(d) => post.has(req.group as int, d)
                            && (post.decls@[c].kind == Kind::Append ==> (k + 1) * b <= req.n as int),
                    }
                by {
                    assert(pre.reqs@[r].tab@[c]@[k] == req.tab@[c]@[k]);
                };
                // C13: the published key of a private block stays published.
                assert forall|c: int, k: int| 0 <= c < nc && 0 <= k < ni && #[trigger] req.tab@[c]@[k] == Cell::Own
                    implies spec_filled_cell(post, req, c, k)
                by {
                    assert(pre.reqs@[r].tab@[c]@[k] == req.tab@[c]@[k]);
                    assert(spec_filled_cell(pre, req, c, k));
                    assert(spec_own_digest(pre, req, c, k) == spec_own_digest(post, req, c, k));
                    if pre.pubs@.contains(spec_own_digest(pre, req, c, k)) {
                        assert(post.pubs@.contains(spec_own_digest(post, req, c, k)));
                    }
                };
            }
        }
    };
    assert(post.req_inv());

    assert(post.step_inv()) by {
        assert forall|r: int| 0 <= r < post.reqs@.len() && (#[trigger] post.reqs@[r]).state == RequestState::Running
            implies r < pre.reqs@.len() && post.reqs@[r] == pre.reqs@[r]
        by {};
    };
    assert(post.content_inv()) by {
        assert forall|r: int| 0 <= r < post.reqs@.len() && (#[trigger] post.reqs@[r]).state == RequestState::Running
            implies r < pre.reqs@.len() && post.reqs@[r] == pre.reqs@[r]
        by {};
    };
    assert(post.retained_inv()) by {
        assert forall|r: int| 0 <= r < post.reqs@.len() && (#[trigger] post.reqs@[r]).state == RequestState::Running
            implies r < pre.reqs@.len() && post.reqs@[r] == pre.reqs@[r]
        by {};
    };
    assert(post.snap_inv()) by {
        reveal(Contexts::snap_inv);
        assert forall|r: int| 0 <= r < post.reqs@.len() && (#[trigger] post.reqs@[r]).state == RequestState::Running
            implies r < pre.reqs@.len() && post.reqs@[r] == pre.reqs@[r]
        by {};
    };
}

// ---------------------------------------------------------------------------
// The invariant implies C1–C6, C9, C10, C12, C13 and C15
// ---------------------------------------------------------------------------

impl Contexts {
    /// C1–C6, C9, C10, C12, C13 and C15 follow from the invariant.
    pub(crate) proof fn lemma_wf_implies_safety(&self)
        requires
            self.state_wf(),
        ensures
            self.coherent(),
            self.retained(),
            self.keyed(),
            self.snapshotted(),
            self.isolated(),
            self.placement(),
            self.reserved(),
            self.published(),
            self.released(),
            self.salt_isolated(),
            self.filled(),
    {
        self.lemma_wf_implies_filled();
        self.lemma_wf_implies_coherent();
        self.lemma_wf_implies_retained();
        self.lemma_wf_implies_isolated();
        self.lemma_wf_implies_released();
        self.lemma_wf_implies_salt_isolated();
    }

    /// C15: an appended block a running request holds is named by its own block key
    /// (`content_inv`), a snapshot by its own snapshot key (`snap_inv`).
    proof fn lemma_wf_implies_salt_isolated(&self)
        requires
            self.state_wf(),
        ensures
            self.salt_isolated(),
    {
        reveal(Contexts::content_inv);
        reveal(Contexts::snap_inv);
        assert forall|r: int| 0 <= r < self.reqs@.len() && (#[trigger] self.reqs@[r]).state == RequestState::Running implies {
            let req = self.reqs@[r];
            forall|c: int, k: int|
                0 <= c < self.decls@.len() && 0 <= k < self.num_indices as int ==>
                match #[trigger] req.tab@[c]@[k] {
                    Cell::Shared(d) => d.0@ == if self.decls@[c].kind == Kind::Append {
                        spec_block_digest(
                            self.ver as nat,
                            c as nat,
                            self.decls@[c].by_content,
                            self.decls@[c].after as nat,
                            req.salt@,
                            req.rec@,
                            req.inputs@,
                            k,
                            self.block_size as nat,
                        )
                    } else {
                        spec_snap_digest(
                            self.ver as nat,
                            c as nat,
                            req.salt@,
                            req.rec@,
                            req.inputs@,
                            (k + 1) * (self.block_size as int),
                            self.block_size as nat,
                        )
                    },
                    _ => true,
                }
        } by {
            let req = self.reqs@[r];
            assert forall|c: int, k: int| 0 <= c < self.decls@.len() && 0 <= k < self.num_indices as int implies
                match #[trigger] req.tab@[c]@[k] {
                    Cell::Shared(d) => d.0@ == if self.decls@[c].kind == Kind::Append {
                        spec_block_digest(
                            self.ver as nat,
                            c as nat,
                            self.decls@[c].by_content,
                            self.decls@[c].after as nat,
                            req.salt@,
                            req.rec@,
                            req.inputs@,
                            k,
                            self.block_size as nat,
                        )
                    } else {
                        spec_snap_digest(
                            self.ver as nat,
                            c as nat,
                            req.salt@,
                            req.rec@,
                            req.inputs@,
                            (k + 1) * (self.block_size as int),
                            self.block_size as nat,
                        )
                    },
                    _ => true,
                }
            by {
                // Every context is appended or overwritten.
                if self.decls@[c].kind != Kind::Append {
                    assert(self.decls@[c].kind == Kind::Overwrite);
                }
            };
        };
    }

    /// C1: the device's record extends each running request's own, and every position it reads
    /// holds the content of the device's record.
    proof fn lemma_wf_implies_coherent(&self)
        requires
            self.state_wf(),
        ensures
            self.coherent(),
    {
        let b = self.block_size as int;
        reveal(Contexts::content_inv);
        assert forall|r: int| 0 <= r < self.reqs@.len() && (#[trigger] self.reqs@[r]).state == RequestState::Running implies {
            let req = self.reqs@[r];
            let dn = spec_dev_n(req);
            let drec = spec_dev_rec(req);
            &&& drec.len() >= req.rec@.len()
            &&& drec.subrange(0, req.rec@.len() as int) =~= req.rec@
            &&& req.n as int <= dn
            &&& forall|c: int, i: int|
                0 <= c < self.decls@.len()
                && self.decls@[c].kind == Kind::Append
                && 0 <= i < dn
                && reads_pos(self.decls@[c].window as nat, req.n as nat, i as nat) ==>
                match #[trigger] req.tab@[c]@[block_of(i, b)] {
                    Cell::Empty => true,
                    Cell::Own => {
                        &&& i + 1 + (self.decls@[c].after as int) <= drec.len()
                        &&& req.pval@[c][block_of(i, b)][slot_of(i, b)] == Some(pos_content(
                            self.ver as nat,
                            c as nat,
                            self.decls@[c].by_content,
                            self.decls@[c].after as nat,
                            drec,
                            i,
                        ))
                    }
                    Cell::Shared(d) => {
                        &&& self.has(req.group as int, d)
                        &&& d.0@ == spec_block_digest(
                            self.ver as nat,
                            c as nat,
                            self.decls@[c].by_content,
                            self.decls@[c].after as nat,
                            req.salt@,
                            drec,
                            req.inputs@,
                            block_of(i, b),
                            self.block_size as nat,
                        )
                    }
                }
            &&& forall|c: int|
                0 <= c < self.decls@.len() && self.decls@[c].kind == Kind::Overwrite ==> {
                    &&& req.live@[c]
                    &&& dn <= drec.len()
                    &&& #[trigger] req.lval@[c] == Some(state_at(self.ver as nat, c as nat, drec, dn))
                }
        } by {
            let req = self.reqs@[r];
            lemma_step_chain_of(*self, r);
            let dn = spec_dev_n(req);
            let drec = spec_dev_rec(req);
            assert forall|c: int, i: int|
                0 <= c < self.decls@.len()
                && self.decls@[c].kind == Kind::Append
                && 0 <= i < dn
                && reads_pos(self.decls@[c].window as nat, req.n as nat, i as nat) implies
                match #[trigger] req.tab@[c]@[block_of(i, b)] {
                    Cell::Empty => true,
                    Cell::Own => {
                        &&& i + 1 + (self.decls@[c].after as int) <= drec.len()
                        &&& req.pval@[c][block_of(i, b)][slot_of(i, b)] == Some(pos_content(
                            self.ver as nat,
                            c as nat,
                            self.decls@[c].by_content,
                            self.decls@[c].after as nat,
                            drec,
                            i,
                        ))
                    }
                    Cell::Shared(d) => {
                        &&& self.has(req.group as int, d)
                        &&& d.0@ == spec_block_digest(
                            self.ver as nat,
                            c as nat,
                            self.decls@[c].by_content,
                            self.decls@[c].after as nat,
                            req.salt@,
                            drec,
                            req.inputs@,
                            block_of(i, b),
                            self.block_size as nat,
                        )
                    }
                }
            by {
                let decl = self.decls@[c];
                let k = block_of(i, b);
                assert(self.decl_ok(decl));
                lemma_block_in_range(i, b, self.num_indices as int);
                match req.tab@[c]@[k] {
                    Cell::Shared(d) => {
                        assert((k + 1) * b <= req.n as int);
                        lemma_block_digest_extend(
                            self.ver as nat,
                            c as nat,
                            decl.by_content,
                            decl.after as nat,
                            req.salt@,
                            req.rec@,
                            drec,
                            req.inputs@,
                            k,
                            self.block_size as nat,
                        );
                    },
                    _ => {},
                }
            };
            assert(drec.subrange(0, req.rec@.len() as int) =~= req.rec@);
        };
    }

    /// C2: every committed position a running request's window reads is mapped.
    proof fn lemma_wf_implies_retained(&self)
        requires
            self.state_wf(),
        ensures
            self.retained(),
    {
        let b = self.block_size as int;
        reveal(Contexts::content_inv);
        reveal(Contexts::retained_inv);
        assert forall|r: int| 0 <= r < self.reqs@.len() && (#[trigger] self.reqs@[r]).state == RequestState::Running implies {
            let req = self.reqs@[r];
            forall|c: int, i: int|
                0 <= c < self.decls@.len()
                && self.decls@[c].kind == Kind::Append
                && 0 <= i < req.n as int
                && reads_pos(self.decls@[c].window as nat, req.n as nat, i as nat) ==>
                match #[trigger] req.tab@[c]@[block_of(i, b)] {
                    Cell::Empty => false,
                    Cell::Own => req.pval@[c][block_of(i, b)][slot_of(i, b)].is_some(),
                    Cell::Shared(d) => self.has(req.group as int, d),
                }
        } by {
            let req = self.reqs@[r];
            lemma_step_chain_of(*self, r);
            assert forall|c: int, i: int|
                0 <= c < self.decls@.len()
                && self.decls@[c].kind == Kind::Append
                && 0 <= i < req.n as int
                && reads_pos(self.decls@[c].window as nat, req.n as nat, i as nat) implies
                match #[trigger] req.tab@[c]@[block_of(i, b)] {
                    Cell::Empty => false,
                    Cell::Own => req.pval@[c][block_of(i, b)][slot_of(i, b)].is_some(),
                    Cell::Shared(d) => self.has(req.group as int, d),
                }
            by {
                lemma_block_in_range(i, b, self.num_indices as int);
            };
        };
    }

    /// C5 (and C9, C6): a position not private to a request holds nothing it wrote, a shared
    /// block a request holds is one its group knows, and every step's positions are reserved
    /// and placed before it runs.
    proof fn lemma_wf_implies_isolated(&self)
        requires
            self.state_wf(),
        ensures
            self.isolated(),
            self.reserved(),
            self.placement(),
    {
        reveal(Contexts::step_inv);
        let nc = self.decls@.len() as int;
        let ni = self.num_indices as int;
        assert forall|r: int, c: int, k: int|
            0 <= r < self.reqs@.len() && 0 <= c < nc && 0 <= k < ni
            && #[trigger] self.reqs@[r].tab@[c]@[k] != Cell::Own implies
            self.reqs@[r].pval@[c][k] =~= blank_val(self.block_size as nat)
        by {
            assert(self.reqs@[r] == self.reqs@[r]);
        };
        assert forall|r: int, c: int|
            0 <= r < self.reqs@.len() && 0 <= c < nc && !(#[trigger] self.reqs@[r].live@[c]) implies
            self.reqs@[r].lval@[c].is_none()
        by {
            let req = self.reqs@[r];
            assert(self.reqs@[r] == req);
            if req.state == RequestState::Running {
                let d = self.decls@[c];
                assert(d == self.decls@[c]);
                if d.kind == Kind::Overwrite {
                    assert(req.live@[c]);
                } else {
                    assert(d.kind == Kind::Append);
                    assert(req.lval@[c].is_none());
                }
            } else {
                assert(req.lval@.len() == nc);
                assert(req.lval@[c].is_none());
            }
        };
        assert forall|r: int, c: int, k: int|
            0 <= r < self.reqs@.len() && 0 <= c < nc && 0 <= k < ni implies
            match #[trigger] self.reqs@[r].tab@[c]@[k] {
                Cell::Shared(d) => self.has(self.reqs@[r].group as int, d),
                _ => true,
            }
        by {
            assert(self.reqs@[r] == self.reqs@[r]);
        };
        assert forall|r: int, j: int|
            0 <= r < self.reqs@.len() && 0 <= j < self.reqs@[r].steps@.len()
            && (#[trigger] self.reqs@[r].steps@[j]).forwarded implies self.reqs@[r].steps@[j].placed
        by {
            assert(self.reqs@[r] == self.reqs@[r]);
        };
    }

    /// C13: `req_inv` states of every private block of a running request that `spec_filled_cell`
    /// holds, which for a request that writes and a block within its committed positions is that
    /// the block's key is published.
    proof fn lemma_wf_implies_filled(&self)
        requires
            self.state_wf(),
        ensures
            self.filled(),
    {
        assert forall|r: int, c: int, k: int|
            0 <= r < self.reqs@.len() && self.reqs@[r].state == RequestState::Running && !self.reqs@[r].no_write
            && 0 <= c < self.decls@.len() && 0 <= k < self.num_indices as int
            && #[trigger] self.reqs@[r].tab@[c]@[k] == Cell::Own
            && (k + 1) * (self.block_size as int) <= self.reqs@[r].n as int
            implies self.pubs@.contains(spec_own_digest(*self, self.reqs@[r], c, k))
        by {
            assert(spec_filled_cell(*self, self.reqs@[r], c, k));
        };
    }

    /// C12: a request holds private positions only through its reservation, and none once it is
    /// not running.
    proof fn lemma_wf_implies_released(&self)
        requires
            self.state_wf(),
        ensures
            self.released(),
    {
        let nc = self.decls@.len() as int;
        let ni = self.num_indices as int;
        assert forall|r: int| 0 <= r < self.reqs@.len() implies {
            let req = #[trigger] self.reqs@[r];
            &&& req.state != RequestState::Running ==> {
                &&& req.steps@.len() == 0
                &&& forall|c: int, k: int| 0 <= c < nc && 0 <= k < ni ==> #[trigger] req.tab@[c]@[k] != Cell::Own
            }
            &&& req.state == RequestState::Running ==>
                forall|c: int, k: int|
                    0 <= c < nc && 0 <= k < ni && #[trigger] req.tab@[c]@[k] == Cell::Own ==>
                    k * (self.block_size as int) < spec_upper_c(req, self.decls@[c].ahead as nat)
        } by {
            let req = self.reqs@[r];
            if req.state != RequestState::Running {
                assert forall|c: int, k: int| 0 <= c < nc && 0 <= k < ni implies
                    #[trigger] req.tab@[c]@[k] != Cell::Own
                by {
                    assert(req.tab@[c]@[k] == Cell::Empty);
                };
            }
        };
    }
}

// ---------------------------------------------------------------------------
// O(1) reverse block-id and holder-count index helpers
// ---------------------------------------------------------------------------

/// Whether `m` records `cell` (`(request, ctx, block_index)`) as holding digest `d`.
pub open(crate) spec fn has_holder(
    m: Map<Key, Set<(int, int, int)>>,
    d: Key,
    cell: (int, int, int),
) -> bool {
    m.dom().contains(d) && m[d].contains(cell)
}

/// Ghost update of a group's holder map when cell `cell` acquires `Cell::Shared(d)`.
pub open(crate) spec fn holders_insert(
    m: Map<Key, Set<(int, int, int)>>,
    d: Key,
    cell: (int, int, int),
) -> Map<Key, Set<(int, int, int)>> {
    if m.dom().contains(d) {
        m.insert(d, m[d].insert(cell))
    } else {
        m.insert(d, set![cell])
    }
}

/// Ghost update of a group's holder map when cell `cell` releases `Cell::Shared(d)`.
/// `keep_key` is true when `held[d]` stays present (either count > 1 or saturated at `usize::MAX`).
pub open(crate) spec fn holders_remove(
    m: Map<Key, Set<(int, int, int)>>,
    d: Key,
    cell: (int, int, int),
    keep_key: bool,
) -> Map<Key, Set<(int, int, int)>> {
    if keep_key {
        m.insert(d, m[d].remove(cell))
    } else {
        m.remove(d)
    }
}

/// `id_index_inv` holds across any step that leaves `by_id` and all `Some(id)` entries in `shared`
/// unchanged (including steps that only add `id: None` entries).
pub(crate) proof fn lemma_id_index_frame(pre: Contexts, post: Contexts)
    requires
        pre.id_index_inv(),
        post.by_id == pre.by_id,
        post.shared@.len() == pre.shared@.len(),
        forall|g: int, d: Key| #[trigger] post.has(g, d) && post.entry(g, d).id.is_some() ==>
            pre.has(g, d) && pre.entry(g, d).id == post.entry(g, d).id,
        forall|g: int, d: Key| #[trigger] pre.has(g, d) && pre.entry(g, d).id.is_some() ==>
            post.has(g, d) && post.entry(g, d).id == pre.entry(g, d).id,
    ensures
        post.id_index_inv(),
{
    reveal(Contexts::id_index_inv);
    assert forall|id: usize| #[trigger] post.by_id.map_view().contains_key(id) implies {
        let pair = post.by_id.map_view()[id];
        let g = pair.0 as int;
        let d = pair.1;
        &&& 0 <= g < post.shared@.len()
        &&& post.has(g, d)
        &&& post.entry(g, d).id == Some(id)
    } by {
        assert(pre.by_id.map_view().contains_key(id));
        let pair = pre.by_id.map_view()[id];
        let g = pair.0 as int;
        let d = pair.1;
        assert(pre.has(g, d) && pre.entry(g, d).id == Some(id));
        assert(post.has(g, d) && post.entry(g, d).id == Some(id));
    };
    assert forall|g: int, d: Key| #[trigger] post.has(g, d) && post.entry(g, d).id.is_some() implies {
        let id = post.entry(g, d).id.unwrap();
        &&& post.by_id.map_view().contains_key(id)
        &&& post.by_id.map_view()[id] == (g as usize, d)
    } by {
        assert(pre.has(g, d) && pre.entry(g, d).id == post.entry(g, d).id);
    };
}

/// `held_inv` holds across any step that leaves `reqs`, `decls`, `num_indices`, `shared.len()`,
/// `held`, `holders` unchanged and keeps every `unheld_named[g].wf()`.
pub(crate) proof fn lemma_held_inv_same_reqs(pre: Contexts, post: Contexts)
    requires
        pre.held_inv(),
        post.shared@.len() == pre.shared@.len(),
        post.decls@ == pre.decls@,
        post.num_indices == pre.num_indices,
        post.reqs@ == pre.reqs@,
        post.held@ == pre.held@,
        post.holders@ == pre.holders@,
        post.unheld_named@ == pre.unheld_named@
            || (post.unheld_named@.len() == post.shared@.len()
                && forall|g: int| 0 <= g < post.shared@.len() ==> (#[trigger] post.unheld_named@[g]).wf()),
    ensures
        post.held_inv(),
{
    reveal(Contexts::held_inv);
    assert forall|g: int| 0 <= g < post.shared@.len() implies {
        &&& Contexts::group_held_ok(#[trigger] post.held@[g], post.holders@[g])
        &&& post.group_holders_match(g, post.holders@[g])
    } by {
        assert(Contexts::group_held_ok(pre.held@[g], pre.holders@[g]));
        assert(pre.group_holders_match(g, pre.holders@[g]));
        assert forall|r: int, c: int, k: int|
            0 <= r < post.reqs@.len()
            && post.reqs@[r].state == RequestState::Running
            && post.reqs@[r].group as int == g
            && 0 <= c < post.decls@.len()
            && 0 <= k < post.num_indices as int implies
            match #[trigger] post.reqs@[r].tab@[c]@[k] {
                Cell::Shared(d) => post.holders@[g].dom().contains(d) && post.holders@[g][d].contains((r, c, k)),
                _ => true,
            }
        by {
            assert(pre.reqs@[r].tab@[c]@[k] == post.reqs@[r].tab@[c]@[k]);
        };
        assert forall|d: Key, cell: (int, int, int)|
            post.holders@[g].dom().contains(d) && #[trigger] post.holders@[g][d].contains(cell) implies
            post.cell_holds_shared(g, d, cell.0, cell.1, cell.2)
        by {
            assert(pre.holders@[g].dom().contains(d) && pre.holders@[g][d].contains(cell));
            assert(pre.cell_holds_shared(g, d, cell.0, cell.1, cell.2));
        };
    };
    assert forall|g: int| 0 <= g < post.shared@.len() implies (#[trigger] post.unheld_named@[g]).wf() by {
        if post.unheld_named@ == pre.unheld_named@ {
            assert(pre.unheld_named@[g].wf());
        }
    };
}

/// `snap_slot_inv` holds across any step that leaves `decls`, `num_indices`, and `reqs` unchanged.
pub(crate) proof fn lemma_snap_slot_same_reqs(pre: Contexts, post: Contexts)
    requires
        pre.snap_slot_inv(),
        post.decls@ == pre.decls@,
        post.num_indices == pre.num_indices,
        post.reqs@ == pre.reqs@,
    ensures
        post.snap_slot_inv(),
{
    reveal(Contexts::snap_slot_inv);
}

/// `snap_slot_inv` holds across any step that leaves `decls` and `num_indices` unchanged and
/// preserves `snap_slot` and every `Kind::Overwrite` cell of every running request in `post`.
pub(crate) proof fn lemma_snap_slot_frame(pre: Contexts, post: Contexts)
    requires
        pre.snap_slot_inv(),
        post.decls@ == pre.decls@,
        post.num_indices == pre.num_indices,
        forall|r: int| 0 <= r < post.reqs@.len() && (#[trigger] post.reqs@[r]).state == RequestState::Running ==> {
            &&& r < pre.reqs@.len()
            &&& pre.reqs@[r].state == RequestState::Running
            &&& post.reqs@[r].snap_slot@ == pre.reqs@[r].snap_slot@
            &&& forall|c: int, k: int|
                0 <= c < post.decls@.len()
                && post.decls@[c].kind == Kind::Overwrite
                && 0 <= k < post.num_indices as int
                ==> (#[trigger] post.reqs@[r].tab@[c]@[k]) == pre.reqs@[r].tab@[c]@[k]
        },
    ensures
        post.snap_slot_inv(),
{
    reveal(Contexts::snap_slot_inv);
    assert forall|r: int| 0 <= r < post.reqs@.len() && (#[trigger] post.reqs@[r]).state == RequestState::Running implies {
        let req = post.reqs@[r];
        &&& req.snap_slot@.len() == post.decls@.len()
        &&& forall|c: int, k: int|
            0 <= c < post.decls@.len()
            && post.decls@[c].kind == Kind::Overwrite
            && 0 <= k < post.num_indices as int
            && (#[trigger] req.tab@[c]@[k]) != Cell::Empty
            ==> req.snap_slot@[c] == Some(k as usize)
    } by {
        assert(pre.reqs@[r].state == RequestState::Running);
        assert forall|c: int, k: int|
            0 <= c < post.decls@.len()
            && post.decls@[c].kind == Kind::Overwrite
            && 0 <= k < post.num_indices as int
            && (#[trigger] post.reqs@[r].tab@[c]@[k]) != Cell::Empty
        implies post.reqs@[r].snap_slot@[c] == Some(k as usize) by {
            assert(pre.reqs@[r].tab@[c]@[k] == post.reqs@[r].tab@[c]@[k]);
        };
    };
}

/// `held_inv` holds across any step that leaves `decls`, `num_indices`, `shared.len()`, `held`,
/// `holders`, `unheld_named` unchanged and preserves every running request's `(group, Shared cells)`.
pub(crate) proof fn lemma_held_inv_frame(pre: Contexts, post: Contexts)
    requires
        pre.held_inv(),
        post.shared@.len() == pre.shared@.len(),
        post.decls@ == pre.decls@,
        post.num_indices == pre.num_indices,
        post.held@ == pre.held@,
        post.holders@ == pre.holders@,
        post.unheld_named@ == pre.unheld_named@,
        forall|r: int, c: int, k: int|
            0 <= r < post.reqs@.len()
            && post.reqs@[r].state == RequestState::Running
            && 0 <= c < post.decls@.len()
            && 0 <= k < post.num_indices as int ==>
            match #[trigger] post.reqs@[r].tab@[c]@[k] {
                Cell::Shared(d) => pre.cell_holds_shared(post.reqs@[r].group as int, d, r, c, k),
                _ => true,
            },
        forall|g: int, d: Key, r: int, c: int, k: int|
            #[trigger] pre.cell_holds_shared(g, d, r, c, k) ==> post.cell_holds_shared(g, d, r, c, k),
    ensures
        post.held_inv(),
{
    reveal(Contexts::held_inv);
    assert forall|g: int| 0 <= g < post.shared@.len() implies {
        &&& Contexts::group_held_ok(#[trigger] post.held@[g], post.holders@[g])
        &&& post.group_holders_match(g, post.holders@[g])
    } by {
        assert(Contexts::group_held_ok(pre.held@[g], pre.holders@[g]));
        assert(pre.group_holders_match(g, pre.holders@[g]));
        assert forall|r: int, c: int, k: int|
            0 <= r < post.reqs@.len()
            && post.reqs@[r].state == RequestState::Running
            && post.reqs@[r].group as int == g
            && 0 <= c < post.decls@.len()
            && 0 <= k < post.num_indices as int implies
            match #[trigger] post.reqs@[r].tab@[c]@[k] {
                Cell::Shared(d) => post.holders@[g].dom().contains(d) && post.holders@[g][d].contains((r, c, k)),
                _ => true,
            }
        by {
            match post.reqs@[r].tab@[c]@[k] {
                Cell::Shared(d) => {
                    assert(pre.cell_holds_shared(g, d, r, c, k));
                    assert(pre.reqs@[r].tab@[c]@[k] == Cell::Shared(d));
                },
                _ => {},
            }
        };
        assert forall|d: Key, cell: (int, int, int)|
            post.holders@[g].dom().contains(d) && #[trigger] post.holders@[g][d].contains(cell) implies
            post.cell_holds_shared(g, d, cell.0, cell.1, cell.2)
        by {
            assert(pre.holders@[g].dom().contains(d) && pre.holders@[g][d].contains(cell));
            assert(pre.cell_holds_shared(g, d, cell.0, cell.1, cell.2));
        };
    };
    assert forall|g: int| 0 <= g < post.shared@.len() implies (#[trigger] post.unheld_named@[g]).wf() by {
        assert(pre.unheld_named@[g].wf());
    };
}

/// Increments the count of unheld named blocks for context `ctx` in `map`.
pub(super) fn inc_unheld_named(map: &mut DenseMap<usize, usize>, ctx: usize)
    requires
        old(map).wf(),
    ensures
        final(map).wf(),
{
    let next = match map.get(&ctx) {
        Some(&cnt) => if cnt < usize::MAX { cnt + 1 } else { usize::MAX },
        None => 1,
    };
    let _ = map.insert(ctx, next);
}

/// Decrements the count of unheld named blocks for context `ctx` in `map`.
pub(super) fn dec_unheld_named(map: &mut DenseMap<usize, usize>, ctx: usize)
    requires
        old(map).wf(),
    ensures
        final(map).wf(),
{
    match map.get(&ctx) {
        Some(&cnt) => {
            if cnt <= 1 {
                let _ = map.remove(&ctx);
            } else {
                let _ = map.insert(ctx, cnt - 1);
            }
        },
        None => {},
    }
}

/// Records that cell `cell` (`(request, ctx, block_index)`) now holds `Cell::Shared(d)` in its
/// group, updating both `held` and `unheld_named` in O(1).
pub(super) fn inc_held_cell(
    held: &mut DenseMap<Key, usize>,
    unheld_named: &mut DenseMap<usize, usize>,
    shared: &DenseMap<Key, Shared>,
    holders: &mut Ghost<Map<Key, Set<(int, int, int)>>>,
    d: Key,
    Ghost(cell): Ghost<(int, int, int)>,
)
    requires
        Contexts::group_held_ok(*old(held), old(holders)@),
        old(unheld_named).wf(),
        shared.wf(),
        !has_holder(old(holders)@, d, cell),
    ensures
        Contexts::group_held_ok(*final(held), final(holders)@),
        final(unheld_named).wf(),
        final(holders)@ == holders_insert(old(holders)@, d, cell),
        has_holder(final(holders)@, d, cell),
        forall|d2: Key, x: (int, int, int)| #[trigger] has_holder(final(holders)@, d2, x) ==>
            (d2 == d && x == cell) || has_holder(old(holders)@, d2, x),
        forall|d2: Key, x: (int, int, int)| #[trigger] has_holder(old(holders)@, d2, x) ==>
            has_holder(final(holders)@, d2, x),
{
    let ghost old_h = holders@;
    match held.get(&d) {
        None => {
            let _ = held.insert(d, 1);
            if let Some(entry) = shared.get(&d) {
                if entry.id.is_some() {
                    dec_unheld_named(unheld_named, entry.ctx);
                }
            }
            *holders = Ghost(holders_insert(old_h, d, cell));
            proof {
                assert(!old_h.dom().contains(d));
                let s = set![cell];
                assert(s.finite());
                assert(s.len() == 1) by {
                    assert(s =~= Set::<(int, int, int)>::empty().insert(cell));
                };
                assert(holders@[d] == s);
                assert forall|d2: Key| #[trigger] holders@.dom().contains(d2) implies {
                    let sd = holders@[d2];
                    &&& sd.finite()
                    &&& held.map_view().contains_key(d2)
                    &&& {
                        let cnt = held.map_view()[d2];
                        &&& cnt >= 1
                        &&& (cnt < usize::MAX ==> sd.len() > 0 && cnt as nat == sd.len())
                    }
                } by {
                    if d2 != d {
                        assert(old_h.dom().contains(d2));
                    }
                };
                assert forall|d2: Key| #[trigger] held.map_view().contains_key(d2) implies
                    holders@.dom().contains(d2)
                by {
                    if d2 != d {
                        assert(old(held).map_view().contains_key(d2));
                    }
                };
            }
        },
        Some(&cnt) => {
            let next = if cnt < usize::MAX - 1 { cnt + 1 } else { usize::MAX };
            let _ = held.insert(d, next);
            *holders = Ghost(holders_insert(old_h, d, cell));
            proof {
                assert(old_h.dom().contains(d));
                let s0 = old_h[d];
                let s1 = s0.insert(cell);
                assert(s0.finite());
                assert(!s0.contains(cell));
                assert(s1.finite());
                assert(s1.len() == s0.len() + 1);
                assert(holders@[d] == s1);
                assert forall|d2: Key| #[trigger] holders@.dom().contains(d2) implies {
                    let sd = holders@[d2];
                    &&& sd.finite()
                    &&& held.map_view().contains_key(d2)
                    &&& {
                        let c2 = held.map_view()[d2];
                        &&& c2 >= 1
                        &&& (c2 < usize::MAX ==> sd.len() > 0 && c2 as nat == sd.len())
                    }
                } by {
                    if d2 != d {
                        assert(old_h.dom().contains(d2));
                    }
                };
                assert forall|d2: Key| #[trigger] held.map_view().contains_key(d2) implies
                    holders@.dom().contains(d2)
                by {
                    if d2 != d {
                        assert(old(held).map_view().contains_key(d2));
                    }
                };
            }
        },
    }
}

/// Records that cell `cell` (`(request, ctx, block_index)`) no longer holds `Cell::Shared(d)` in
/// its group, updating both `held` and `unheld_named` in O(1).
pub(super) fn dec_held_cell(
    held: &mut DenseMap<Key, usize>,
    unheld_named: &mut DenseMap<usize, usize>,
    shared: &DenseMap<Key, Shared>,
    holders: &mut Ghost<Map<Key, Set<(int, int, int)>>>,
    d: Key,
    Ghost(cell): Ghost<(int, int, int)>,
)
    requires
        Contexts::group_held_ok(*old(held), old(holders)@),
        old(unheld_named).wf(),
        shared.wf(),
        has_holder(old(holders)@, d, cell),
    ensures
        Contexts::group_held_ok(*final(held), final(holders)@),
        final(unheld_named).wf(),
        !has_holder(final(holders)@, d, cell),
        forall|d2: Key, x: (int, int, int)| #[trigger] has_holder(final(holders)@, d2, x) ==>
            (d2 != d || x != cell) && has_holder(old(holders)@, d2, x),
        forall|d2: Key, x: (int, int, int)| (d2 != d || x != cell) && #[trigger] has_holder(old(holders)@, d2, x) ==>
            has_holder(final(holders)@, d2, x),
{
    let ghost old_h = holders@;
    let cnt = match held.get(&d) {
        Some(&c) => c,
        None => {
            // Unreachable under `group_held_ok`: `old_h.dom().contains(d)` implies `held` has `d`.
            proof {
                assert(old(held).map_view().contains_key(d));
            }
            0
        },
    };
    if cnt == usize::MAX {
        *holders = Ghost(holders_remove(old_h, d, cell, true));
        proof {
            let s0 = old_h[d];
            let s1 = s0.remove(cell);
            assert(s0.finite());
            assert(s1.finite());
            assert forall|d2: Key| #[trigger] holders@.dom().contains(d2) implies {
                let sd = holders@[d2];
                &&& sd.finite()
                &&& held.map_view().contains_key(d2)
                &&& {
                    let c2 = held.map_view()[d2];
                    &&& c2 >= 1
                    &&& (c2 < usize::MAX ==> sd.len() > 0 && c2 as nat == sd.len())
                }
            } by {
                if d2 != d {
                    assert(old_h.dom().contains(d2));
                }
            };
            assert forall|d2: Key| #[trigger] held.map_view().contains_key(d2) implies
                holders@.dom().contains(d2)
            by {
                if d2 != d {
                    assert(old(held).map_view().contains_key(d2));
                }
            };
        }
    } else if cnt <= 1 {
        let _ = held.remove(&d);
        if let Some(entry) = shared.get(&d) {
            if entry.id.is_some() {
                inc_unheld_named(unheld_named, entry.ctx);
            }
        }
        *holders = Ghost(holders_remove(old_h, d, cell, false));
        proof {
            let s0 = old_h[d];
            let s1 = s0.remove(cell);
            assert(s0.finite() && s0.len() == 1);
            assert(s1.finite() && s1.len() == 0);
            assert forall|x: (int, int, int)| x != cell implies !s0.contains(x) by {
                if s0.contains(x) {
                    assert(s1.contains(x));
                    assert(s1.len() >= 1) by {
                        assert(s1.remove(x).insert(x) =~= s1);
                    };
                }
            };
            assert forall|d2: Key| #[trigger] holders@.dom().contains(d2) implies {
                let sd = holders@[d2];
                &&& sd.finite()
                &&& held.map_view().contains_key(d2)
                &&& {
                    let c2 = held.map_view()[d2];
                    &&& c2 >= 1
                    &&& (c2 < usize::MAX ==> sd.len() > 0 && c2 as nat == sd.len())
                }
            } by {
                assert(d2 != d && old_h.dom().contains(d2));
            };
            assert forall|d2: Key| #[trigger] held.map_view().contains_key(d2) implies
                holders@.dom().contains(d2)
            by {
                assert(d2 != d && old(held).map_view().contains_key(d2));
            };
        }
    } else {
        let _ = held.insert(d, cnt - 1);
        *holders = Ghost(holders_remove(old_h, d, cell, true));
        proof {
            let s0 = old_h[d];
            let s1 = s0.remove(cell);
            assert(s0.finite() && s0.len() == cnt as nat);
            assert(s1.finite() && s1.len() == (cnt - 1) as nat);
            assert forall|d2: Key| #[trigger] holders@.dom().contains(d2) implies {
                let sd = holders@[d2];
                &&& sd.finite()
                &&& held.map_view().contains_key(d2)
                &&& {
                    let c2 = held.map_view()[d2];
                    &&& c2 >= 1
                    &&& (c2 < usize::MAX ==> sd.len() > 0 && c2 as nat == sd.len())
                }
            } by {
                if d2 != d {
                    assert(old_h.dom().contains(d2));
                }
            };
            assert forall|d2: Key| #[trigger] held.map_view().contains_key(d2) implies
                holders@.dom().contains(d2)
            by {
                if d2 != d {
                    assert(old(held).map_view().contains_key(d2));
                }
            };
        }
    }
}


} // verus!

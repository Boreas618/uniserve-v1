//! Spec-level safety: the invariant implies C1–C16, and the lemmas the actions share to carry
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

/// `x / b` counts the whole blocks of `b` positions in `x`.
pub(crate) proof fn lemma_div_floor(x: int, b: int)
    requires
        x >= 0,
        b >= 1,
    ensures
        x / b >= 0,
        (x / b) * b <= x,
        x < (x / b) * b + b,
        x < (x / b + 1) * b,
{
    let q = x / b;
    assert(x == q * b + x % b && 0 <= x % b < b && 0 <= q) by (nonlinear_arith)
        requires
            b >= 1,
            x >= 0,
            q == x / b,
    ;
    assert((q + 1) * b == q * b + b) by (nonlinear_arith);
}

/// Block `k2` starts no earlier than block `k`.
pub(crate) proof fn lemma_mul_le(k: int, k2: int, b: int)
    requires
        0 <= k <= k2,
        b >= 0,
    ensures
        k * b <= k2 * b,
{
    assert(k * b <= k2 * b) by (nonlinear_arith)
        requires
            0 <= k <= k2,
            b >= 0,
    ;
}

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
    computation: Key,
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
        s2.subrange(0, s1.len() as int) =~= s1,
    ensures
        spec_block_digest(computation, c, by_content, after, salt, s1, x, k, b)
            == spec_block_digest(computation, c, by_content, after, salt, s2, x, k, b),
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
pub(crate) proof fn lemma_snap_digest_extend(computation: Key, c: nat, salt: Seq<u8>, s1: Seq<Token>, s2: Seq<Token>, x: Seq<Placeholder>, d: int, b: nat)
    requires
        b >= 1,
        0 <= d <= s1.len(),
        s1.len() <= s2.len(),
        s2.subrange(0, s1.len() as int) == s1,
    ensures
        spec_snap_digest(computation, c, salt, s1, x, d, b) == spec_snap_digest(computation, c, salt, s2, x, d, b),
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

/// `snap_inv` holds of `post` when its configuration and computation are `pre`'s and every request
/// of `post` that runs keeps the snapshots it held in `pre` (`spec_snaps_kept`): a snapshot lies
/// at most at the committed positions, so the record's extension keeps its digest.
pub(crate) proof fn lemma_snap_frame(pre: Contexts, post: Contexts)
    requires
        pre.state_wf(),
        post.block_size == pre.block_size,
        post.num_indices == pre.num_indices,
        post.decls@ == pre.decls@,
        post.computation == pre.computation,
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
                        post.computation,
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
                    &&& d.0@ == spec_snap_digest(post.computation, c as nat, q.salt@, q.rec@, q.inputs@, (k + 1) * b, b as nat)
                },
                _ => true,
            }
        by {
            assert(q.tab@[c]@[k] == p.tab@[c]@[k]);
            match p.tab@[c]@[k] {
                Cell::Shared(d) => {
                    assert((k + 1) * b <= p.n as int);
                    assert(d.0@ == spec_snap_digest(pre.computation, c as nat, p.salt@, p.rec@, p.inputs@, (k + 1) * b, b as nat));
                    assert(0 <= (k + 1) * b) by (nonlinear_arith) requires k >= 0, b >= 1;
                    lemma_snap_digest_extend(pre.computation, c as nat, p.salt@, p.rec@, q.rec@, p.inputs@, (k + 1) * b, b as nat);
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

/// The invariant holds of `post` when the configuration and computation are `pre`'s, the published
/// and skipped keys only grow, `post`'s
/// shared blocks satisfy `shared_inv` and still include every one a running request holds, and
/// every request of `post` is either unchanged from `pre` or idle (`spec_idle`).
pub(crate) proof fn lemma_idle_frame(pre: Contexts, post: Contexts)
    requires
        pre.state_wf(),
        spec_same_config(pre, post),
        pre.ever@.subset_of(post.ever@),
        pre.pubs@.subset_of(post.pubs@),
        pre.skipped@.subset_of(post.skipped@),
        post.computation == pre.computation,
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
                    if pre.skipped@.contains(spec_own_digest(pre, req, c, k)) {
                        assert(post.skipped@.contains(spec_own_digest(post, req, c, k)));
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
// The invariant implies C1–C6, C9, C10, C12–C16
// ---------------------------------------------------------------------------

impl Contexts {
    /// C1–C6, C9, C10, C12–C16 follow from the invariant.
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
            self.windowed(),
            tier_inv(self.tier.map_view(), self.ever@, self.block_size as nat),
    {
        self.lemma_wf_implies_filled();
        self.lemma_wf_implies_coherent();
        self.lemma_wf_implies_retained();
        self.lemma_wf_implies_isolated();
        self.lemma_wf_implies_released();
        self.lemma_wf_implies_salt_isolated();
        assert(self.windowed()) by {
            assert forall|r: int, c: int, k: int|
                0 <= r < self.reqs@.len()
                && (#[trigger] self.reqs@[r]).state == RequestState::Running
                && 0 <= c < self.decls@.len()
                && self.decls@[c].kind == Kind::Append
                && self.decls@[c].window > 0
                && 0 <= k < self.num_indices as int
            implies match #[trigger] self.reqs@[r].tab@[c]@[k] {
                Cell::Shared(_) => (k + 1) * (self.block_size as int) + (self.decls@[c].window as int) > self.reqs@[r].n as int,
                _ => true,
            } by {
                assert(self.reqs@[r] == self.reqs@[r]);
            };
        };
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
                            self.computation,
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
                            self.computation,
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
                            self.computation,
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
                            self.computation,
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
                            self.computation,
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
                            self.computation,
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
                    &&& #[trigger] req.lval@[c] == Some(state_at(self.computation, c as nat, drec, dn))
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
                            self.computation,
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
                            self.computation,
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
                            self.computation,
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
            implies (self.pubs@.contains(spec_own_digest(*self, self.reqs@[r], c, k))
                || self.skipped@.contains(spec_own_digest(*self, self.reqs@[r], c, k)))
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
/// `keep_key` is true when `held[d]` stays present (count > 1).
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
/// `held`, `holders` unchanged and preserves `group_unheld_ok` on every group.
pub(crate) proof fn lemma_held_inv_same_reqs(pre: Contexts, post: Contexts)
    requires
        pre.held_inv(),
        post.shared@.len() == pre.shared@.len(),
        post.decls@ == pre.decls@,
        post.num_indices == pre.num_indices,
        post.reqs@ == pre.reqs@,
        post.held@ == pre.held@,
        post.holders@ == pre.holders@,
        (post.unheld_named@ == pre.unheld_named@ && post.shared@ == pre.shared@)
            || (post.unheld_named@.len() == post.shared@.len()
                && forall|g: int| 0 <= g < post.shared@.len() ==> Contexts::group_unheld_ok(
                    #[trigger] post.unheld_named@[g],
                    post.shared@[g].map_view(),
                    post.held@[g].map_view(),
                )),
    ensures
        post.held_inv(),
{
    reveal(Contexts::held_inv);
    assert forall|g: int| 0 <= g < post.shared@.len() implies {
        &&& Contexts::group_held_ok(
            #[trigger] post.held@[g],
            post.holders@[g],
            post.reqs@.len() as int,
            post.decls@.len() as int,
            post.num_indices as int,
        )
        &&& post.group_holders_match(g, post.holders@[g])
    } by {
        assert(Contexts::group_held_ok(
            pre.held@[g],
            pre.holders@[g],
            pre.reqs@.len() as int,
            pre.decls@.len() as int,
            pre.num_indices as int,
        ));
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
    assert forall|g: int| 0 <= g < post.shared@.len() implies Contexts::group_unheld_ok(
        #[trigger] post.unheld_named@[g],
        post.shared@[g].map_view(),
        post.held@[g].map_view(),
    ) by {
        if post.unheld_named@ == pre.unheld_named@ && post.shared@ == pre.shared@ {
            assert(Contexts::group_unheld_ok(
                pre.unheld_named@[g],
                pre.shared@[g].map_view(),
                pre.held@[g].map_view(),
            ));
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

/// `digests_inv` holds across any step that leaves `block_size` and `reqs` unchanged.
pub(crate) proof fn lemma_digests_same_reqs(pre: Contexts, post: Contexts)
    requires
        pre.digests_inv(),
        post.block_size == pre.block_size,
        post.reqs@ == pre.reqs@,
    ensures
        post.digests_inv(),
{
    reveal(Contexts::digests_inv);
}

/// `digests_inv` holds across any step that leaves `block_size` unchanged and either keeps a
/// request's `(salt, rec, inputs, digests)` in a Waiting/Running state or clears `digests` to
/// `None`.
pub(crate) proof fn lemma_digests_frame(pre: Contexts, post: Contexts)
    requires
        pre.digests_inv(),
        post.block_size == pre.block_size,
        forall|r: int| 0 <= r < post.reqs@.len() && (#[trigger] post.reqs@[r]).digests.is_some() ==> {
            &&& r < pre.reqs@.len()
            &&& post.reqs@[r].digests == pre.reqs@[r].digests
            &&& (post.reqs@[r].state == pre.reqs@[r].state
                || post.reqs@[r].state == RequestState::Waiting
                || post.reqs@[r].state == RequestState::Running)
            &&& post.reqs@[r].salt@ == pre.reqs@[r].salt@
            &&& post.reqs@[r].rec@ == pre.reqs@[r].rec@
            &&& post.reqs@[r].inputs@ == pre.reqs@[r].inputs@
        },
    ensures
        post.digests_inv(),
{
    reveal(Contexts::digests_inv);
    assert forall|r: int| 0 <= r < post.reqs@.len() implies match (#[trigger] post.reqs@[r]).digests {
        Some(d) => {
            &&& (post.reqs@[r].state == RequestState::Waiting
                || post.reqs@[r].state == RequestState::Running)
            &&& d.spec_for(
                post.reqs@[r].salt@,
                post.reqs@[r].rec@,
                post.reqs@[r].inputs@,
                post.block_size as nat,
            )
        },
        None => true,
    } by {
        if post.reqs@[r].digests.is_some() {
            assert(pre.reqs@[r].digests == post.reqs@[r].digests);
        }
    };
}

/// `tail_count_inv` holds across any step that leaves `shared` and `tail_count` unchanged.
pub(crate) proof fn lemma_tail_count_same_shared(pre: Contexts, post: Contexts)
    requires
        pre.tail_count_inv(),
        post.shared@ == pre.shared@,
        post.tail_count@ == pre.tail_count@,
    ensures
        post.tail_count_inv(),
{
    reveal(Contexts::tail_count_inv);
}

/// `group_tails_of` has the same cardinality whenever two maps agree on which keys carry `Tail`.
pub(crate) proof fn lemma_group_tails_same(old_map: Map<Key, Shared>, new_map: Map<Key, Shared>)
    requires
        forall|d: Key| #[trigger] old_map.contains_key(d) && old_map[d].form == KeyForm::Tail
            <==> new_map.contains_key(d) && new_map[d].form == KeyForm::Tail,
    ensures
        Contexts::group_tails_of(new_map) =~= Contexts::group_tails_of(old_map),
{
}

/// Inserting a fresh key `(d, e)` into `old_map` adds 1 to `group_tails_of` iff `e.form == Tail`.
pub(crate) proof fn lemma_group_tails_insert(
    old_map: Map<Key, Shared>,
    new_map: Map<Key, Shared>,
    d: Key,
    e: Shared,
)
    requires
        !old_map.contains_key(d),
        new_map == old_map.insert(d, e),
    ensures
        Contexts::group_tails_of(new_map).len()
            == Contexts::group_tails_of(old_map).len() + if e.form == KeyForm::Tail { 1nat } else { 0nat },
{
    let s0 = Contexts::group_tails_of(old_map);
    let s1 = Contexts::group_tails_of(new_map);
    if e.form == KeyForm::Tail {
        assert(!s0.contains(d));
        assert(s1 =~= s0.insert(d));
        vstd::set::lemma_set_insert_len(s0, d);
    } else {
        assert(s1 =~= s0);
    }
}

/// After inserting a fresh `Tail` key into `new_shared`, `old_count` is strictly below `usize::MAX`.
pub(crate) proof fn lemma_tail_count_can_inc(
    old_map: Map<Key, Shared>,
    new_shared: DenseMap<Key, Shared>,
    d: Key,
    e: Shared,
    old_count: usize,
)
    requires
        new_shared.wf(),
        !old_map.contains_key(d),
        new_shared.map_view() == old_map.insert(d, e),
        e.form == KeyForm::Tail,
        old_count as nat == Contexts::group_tails_of(old_map).len(),
        new_shared.keys_spec().len() <= usize::MAX,
    ensures
        old_count < usize::MAX,
{
    lemma_group_tails_insert(old_map, new_shared.map_view(), d, e);
    let s1 = Contexts::group_tails_of(new_shared.map_view());
    assert(new_shared.map_view().dom() =~= new_shared.keys_spec().to_set());
    new_shared.keys_spec().lemma_cardinality_of_set();
    new_shared.map_view().dom().lemma_len_filter(|k: Key| new_shared.map_view()[k].form == KeyForm::Tail);
    assert(s1.len() <= new_shared.map_view().dom().len());
    assert(old_count as nat + 1 == s1.len());
}

/// Removing an existing key `d` from `old_map` subtracts 1 from `group_tails_of` iff `old_map[d].form == Tail`.
pub(crate) proof fn lemma_group_tails_remove(
    old_map: Map<Key, Shared>,
    new_map: Map<Key, Shared>,
    d: Key,
)
    requires
        old_map.contains_key(d),
        new_map == old_map.remove(d),
    ensures
        old_map[d].form == KeyForm::Tail ==> Contexts::group_tails_of(old_map).len() >= 1,
        Contexts::group_tails_of(new_map).len()
            == Contexts::group_tails_of(old_map).len() - if old_map[d].form == KeyForm::Tail { 1nat } else { 0nat },
{
    let s0 = Contexts::group_tails_of(old_map);
    let s1 = Contexts::group_tails_of(new_map);
    if old_map[d].form == KeyForm::Tail {
        assert(s0.contains(d));
        assert(s1 =~= s0.remove(d));
        vstd::set::lemma_set_remove_len(s0, d);
    } else {
        assert(s1 =~= s0);
    }
}

/// `free_hint_inv` holds across any step that leaves `reqs` and `free_hint` unchanged.
pub(crate) proof fn lemma_free_hint_same_reqs(pre: Contexts, post: Contexts)
    requires
        pre.free_hint_inv(),
        post.free_hint == pre.free_hint,
        post.reqs@ == pre.reqs@,
    ensures
        post.free_hint_inv(),
{
    reveal(Contexts::free_hint_inv);
}

/// `free_hint_inv` holds across any step that keeps `free_hint`, keeps `reqs.len()`, and turns no
/// non-`Free` slot into `Free`.
pub(crate) proof fn lemma_free_hint_frame(pre: Contexts, post: Contexts)
    requires
        pre.free_hint_inv(),
        post.free_hint == pre.free_hint,
        post.reqs@.len() == pre.reqs@.len(),
        forall|i: int| 0 <= i < pre.reqs@.len() && (#[trigger] pre.reqs@[i]).state != RequestState::Free ==>
            post.reqs@[i].state != RequestState::Free,
    ensures
        post.free_hint_inv(),
{
    reveal(Contexts::free_hint_inv);
    assert forall|i: int| 0 <= i < post.free_hint as int implies
        (#[trigger] post.reqs@[i]).state != RequestState::Free
    by {
        assert(pre.reqs@[i].state != RequestState::Free);
    };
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

/// `held_inv` holds across any step that leaves `decls`, `num_indices`, `shared`, `held`,
/// `holders`, `unheld_named` unchanged, preserves every running request's `(group, Shared cells)`,
/// and keeps `cells_fit` (automatically satisfied when `reqs.len()` is unchanged).
pub(crate) proof fn lemma_held_inv_frame(pre: Contexts, post: Contexts)
    requires
        pre.held_inv(),
        post.shared@ == pre.shared@,
        post.decls@ == pre.decls@,
        post.num_indices == pre.num_indices,
        post.held@ == pre.held@,
        post.holders@ == pre.holders@,
        post.unheld_named@ == pre.unheld_named@,
        post.reqs@.len() == pre.reqs@.len()
            || (post.reqs@.len() > pre.reqs@.len()
                && Contexts::cells_fit(post.reqs@.len() as int, post.decls@.len() as int)),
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
    reveal(Contexts::group_held_ok);
    assert(Contexts::cells_fit(post.reqs@.len() as int, post.decls@.len() as int));
    assert forall|g: int| 0 <= g < post.shared@.len() implies {
        &&& Contexts::group_held_ok(
            #[trigger] post.held@[g],
            post.holders@[g],
            post.reqs@.len() as int,
            post.decls@.len() as int,
            post.num_indices as int,
        )
        &&& post.group_holders_match(g, post.holders@[g])
    } by {
        assert(Contexts::group_held_ok(
            pre.held@[g],
            pre.holders@[g],
            pre.reqs@.len() as int,
            pre.decls@.len() as int,
            pre.num_indices as int,
        ));
        assert(pre.group_holders_match(g, pre.holders@[g]));
        assert forall|d: Key| #[trigger] post.holders@[g].dom().contains(d) implies {
            let s = post.holders@[g][d];
            &&& s.finite()
            &&& post.held@[g].map_view().contains_key(d)
            &&& post.held@[g].map_view()[d] >= 1
            &&& post.held@[g].map_view()[d] as nat == s.len()
            &&& forall|cell: (int, int, int)| #[trigger] s.contains(cell) ==>
                0 <= cell.0 < post.reqs@.len()
                && 0 <= cell.1 < post.decls@.len()
                && 0 <= cell.2 < post.num_indices as int
        } by {
            assert(pre.holders@[g].dom().contains(d));
        };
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
    assert forall|g: int| 0 <= g < post.shared@.len() implies Contexts::group_unheld_ok(
        #[trigger] post.unheld_named@[g],
        post.shared@[g].map_view(),
        post.held@[g].map_view(),
    ) by {
        assert(Contexts::group_unheld_ok(
            pre.unheld_named@[g],
            pre.shared@[g].map_view(),
            pre.held@[g].map_view(),
        ));
    };
}

/// Any set of `(request, ctx, index)` cells lying inside `0..reqs × 0..decls × 0..indices` has
/// cardinality strictly below `u128::MAX` under `cells_fit(reqs, decls)` and `indices <= usize::MAX`.
pub(crate) proof fn lemma_cells_card_lt_max(
    s: Set<(int, int, int)>,
    reqs: int,
    decls: int,
    indices: int,
)
    requires
        Contexts::cells_fit(reqs, decls),
        0 <= reqs,
        0 <= decls,
        0 <= indices <= usize::MAX as int,
        forall|cell: (int, int, int)| #[trigger] s.contains(cell) ==>
            0 <= cell.0 < reqs && 0 <= cell.1 < decls && 0 <= cell.2 < indices,
    ensures
        s.len() < u128::MAX as nat,
{
    if reqs == 0 || decls == 0 || indices == 0 {
        assert(s =~= Set::empty());
    } else {
        let f = |cell: (int, int, int)| (cell.0 * decls + cell.1) * indices + cell.2;
        assert(s.injective_on(f)) by {
            assert forall|a: (int, int, int), b: (int, int, int)|
                s.contains(a) && s.contains(b) && f(a) == f(b) implies a == b
            by {
                assert(a.0 == b.0 && a.1 == b.1 && a.2 == b.2) by (nonlinear_arith)
                    requires
                        0 <= a.0 < reqs && 0 <= a.1 < decls && 0 <= a.2 < indices,
                        0 <= b.0 < reqs && 0 <= b.1 < decls && 0 <= b.2 < indices,
                        (a.0 * decls + a.1) * indices + a.2 == (b.0 * decls + b.1) * indices + b.2;
            };
        };
        let img = s.map(f);
        let prod = reqs * decls * indices;
        assert(usize::MAX as int <= u64::MAX as int);
        assert(0 <= prod && prod < u128::MAX as int) by (nonlinear_arith)
            requires
                reqs > 0,
                decls > 0,
                indices > 0,
                prod == reqs * decls * indices,
                reqs * decls <= usize::MAX as int,
                indices <= usize::MAX as int,
                usize::MAX as int <= u64::MAX as int,
                u64::MAX as int == 0xffff_ffff_ffff_ffffint,
                u128::MAX as int == 0xffff_ffff_ffff_ffff_ffff_ffff_ffff_ffffint;
        let rng = vstd::set_lib::set_int_range(0, prod);
        vstd::set_lib::lemma_int_range(0, prod);
        assert(img.subset_of(rng)) by {
            broadcast use vstd::set::Set::lemma_map_contains;
            assert forall|y: int| #[trigger] img.contains(y) implies rng.contains(y) by {
                let a = choose|a: (int, int, int)| s.contains(a) && f(a) == y;
                assert(0 <= (a.0 * decls + a.1) * indices + a.2 < reqs * decls * indices) by (nonlinear_arith)
                    requires
                        0 <= a.0 < reqs,
                        0 <= a.1 < decls,
                        0 <= a.2 < indices;
            };
        };
        vstd::set_lib::lemma_map_size(s, img, f);
        vstd::set_lib::lemma_len_subset(img, rng);
    }
}

/// The unheld named blocks under `(computation, ctx)` cannot outnumber the entries stored in `shared`.
pub(crate) proof fn lemma_unheld_of_len_le_shared(
    shared: DenseMap<Key, Shared>,
    held: Map<Key, u128>,
    at: (Key, usize),
)
    requires
        shared.wf(),
    ensures
        Contexts::unheld_of(shared.map_view(), held, at).len() <= shared.keys_spec().len(),
{
    let dom = shared.map_view().dom();
    let f = |d: Key| Contexts::named_at(shared.map_view(), d) == Some(at) && !held.contains_key(d);
    assert(dom =~= shared.keys_spec().to_set());
    dom.lemma_len_filter(f);
    shared.keys_spec().lemma_cardinality_of_set();
}

/// Inserting an unnamed (`id: None`) shared block at a fresh digest preserves `group_unheld_ok`.
pub(crate) proof fn lemma_group_unheld_insert_unnamed(
    unheld: DenseMap<(Key, usize), usize>,
    shared0: Map<Key, Shared>,
    shared1: Map<Key, Shared>,
    held: Map<Key, u128>,
    d: Key,
    entry: Shared,
)
    requires
        Contexts::group_unheld_ok(unheld, shared0, held),
        !shared0.contains_key(d),
        entry.id.is_none(),
        shared1 =~= shared0.insert(d, entry),
    ensures
        Contexts::group_unheld_ok(unheld, shared1, held),
{
    reveal(Contexts::group_unheld_ok);
    assert forall|at: (Key, usize)|
        #[trigger] Contexts::unheld_of(shared1, held, at).len() == Contexts::count_at(unheld.map_view(), at)
    by {
        assert(Contexts::unheld_of(shared1, held, at) =~= Contexts::unheld_of(shared0, held, at));
    };
}

/// Preserves `group_unheld_ok` when `named_at` agrees on every digest and `held` is unchanged.
pub(crate) proof fn lemma_group_unheld_same_named(
    unheld: DenseMap<(Key, usize), usize>,
    shared0: Map<Key, Shared>,
    shared1: Map<Key, Shared>,
    held: Map<Key, u128>,
)
    requires
        Contexts::group_unheld_ok(unheld, shared0, held),
        forall|d: Key| #[trigger] Contexts::named_at(shared1, d) == Contexts::named_at(shared0, d),
    ensures
        Contexts::group_unheld_ok(unheld, shared1, held),
{
    reveal(Contexts::group_unheld_ok);
    assert forall|at: (Key, usize)|
        #[trigger] Contexts::unheld_of(shared1, held, at).len() == Contexts::count_at(unheld.map_view(), at)
    by {
        assert forall|d: Key|
            Contexts::unheld_of(shared1, held, at).contains(d)
                <==> Contexts::unheld_of(shared0, held, at).contains(d)
        by {
            assert(Contexts::named_at(shared1, d) == Contexts::named_at(shared0, d));
        };
        assert(Contexts::unheld_of(shared1, held, at) =~= Contexts::unheld_of(shared0, held, at));
    };
}

/// Preserves `group_unheld_ok` when `unheld_of` is identical for every `(computation, ctx)`.
pub(crate) proof fn lemma_group_unheld_unchanged(
    unheld: DenseMap<(Key, usize), usize>,
    shared0: Map<Key, Shared>,
    shared1: Map<Key, Shared>,
    held0: Map<Key, u128>,
    held1: Map<Key, u128>,
)
    requires
        Contexts::group_unheld_ok(unheld, shared0, held0),
        forall|at: (Key, usize)|
            #[trigger] Contexts::unheld_of(shared1, held1, at) =~= Contexts::unheld_of(shared0, held0, at),
    ensures
        Contexts::group_unheld_ok(unheld, shared1, held1),
{
    reveal(Contexts::group_unheld_ok);
    assert forall|at: (Key, usize)|
        #[trigger] Contexts::unheld_of(shared1, held1, at).len() == Contexts::count_at(unheld.map_view(), at)
    by {
        assert(Contexts::unheld_of(shared1, held1, at) =~= Contexts::unheld_of(shared0, held0, at));
    };
}

/// Preserves `group_unheld_ok` when an empty `unheld` matches an empty `shared` map.
pub(crate) proof fn lemma_group_unheld_empty(
    unheld: DenseMap<(Key, usize), usize>,
    shared: Map<Key, Shared>,
    held: Map<Key, u128>,
)
    requires
        unheld.wf(),
        unheld.map_view() == Map::<(Key, usize), usize>::empty(),
        shared == Map::<Key, Shared>::empty(),
    ensures
        Contexts::group_unheld_ok(unheld, shared, held),
{
    reveal(Contexts::group_unheld_ok);
    assert forall|at: (Key, usize)|
        #[trigger] Contexts::unheld_of(shared, held, at).len() == Contexts::count_at(unheld.map_view(), at)
    by {
        assert(Contexts::unheld_of(shared, held, at) =~= Set::<Key>::empty());
    };
}

/// Derives `count_at(unheld, at) < usize::MAX` when `d` newly enters `unheld_of(shared1, held, at)`.
pub(crate) proof fn lemma_group_unheld_can_inc(
    unheld: DenseMap<(Key, usize), usize>,
    shared0: Map<Key, Shared>,
    shared1: DenseMap<Key, Shared>,
    held0: Map<Key, u128>,
    held1: Map<Key, u128>,
    d: Key,
    at: (Key, usize),
)
    requires
        Contexts::group_unheld_ok(unheld, shared0, held0),
        shared1.wf(),
        shared1.keys_spec().len() <= usize::MAX as nat,
        !Contexts::unheld_of(shared0, held0, at).contains(d),
        Contexts::unheld_of(shared1.map_view(), held1, at) =~= Contexts::unheld_of(shared0, held0, at).insert(d),
    ensures
        unheld.wf(),
        Contexts::count_at(unheld.map_view(), at) < usize::MAX as nat,
        forall|k: (Key, usize)| #[trigger] unheld.map_view().contains_key(k) ==> unheld.map_view()[k] >= 1,
{
    reveal(Contexts::group_unheld_ok);
    let s0 = Contexts::unheld_of(shared0, held0, at);
    let s1 = Contexts::unheld_of(shared1.map_view(), held1, at);
    vstd::set::lemma_set_insert_len(s0, d);
    lemma_unheld_of_len_le_shared(shared1, held1, at);
    assert(s0.len() + 1 == s1.len());
}

/// Derives `count_at(unheld, at) >= 1` when `d` is currently in `unheld_of(shared, held, at)`.
pub(crate) proof fn lemma_group_unheld_can_dec(
    unheld: DenseMap<(Key, usize), usize>,
    shared: Map<Key, Shared>,
    held: Map<Key, u128>,
    d: Key,
    at: (Key, usize),
)
    requires
        Contexts::group_unheld_ok(unheld, shared, held),
        Contexts::unheld_of(shared, held, at).contains(d),
    ensures
        unheld.wf(),
        Contexts::count_at(unheld.map_view(), at) >= 1,
        forall|k: (Key, usize)| #[trigger] unheld.map_view().contains_key(k) ==> unheld.map_view()[k] >= 1,
{
    reveal(Contexts::group_unheld_ok);
    let s0 = Contexts::unheld_of(shared, held, at);
    vstd::set::lemma_set_remove_len(s0, d);
}

/// Preserves `group_unheld_ok` when exactly one fresh digest `d` enters `unheld_of(..., at)` and
/// `unheld[at]` was incremented by 1.
pub(crate) proof fn lemma_group_unheld_add_key(
    unheld0: DenseMap<(Key, usize), usize>,
    unheld1: DenseMap<(Key, usize), usize>,
    shared0: Map<Key, Shared>,
    shared1: Map<Key, Shared>,
    held0: Map<Key, u128>,
    held1: Map<Key, u128>,
    d: Key,
    at: (Key, usize),
)
    requires
        Contexts::group_unheld_ok(unheld0, shared0, held0),
        unheld1.wf(),
        forall|k: (Key, usize)| Contexts::count_at(unheld1.map_view(), k)
            == Contexts::count_at(unheld0.map_view(), k) + (if k == at { 1nat } else { 0nat }),
        forall|k: (Key, usize)| #[trigger] unheld1.map_view().contains_key(k) ==> unheld1.map_view()[k] >= 1,
        !Contexts::unheld_of(shared0, held0, at).contains(d),
        Contexts::unheld_of(shared1, held1, at) =~= Contexts::unheld_of(shared0, held0, at).insert(d),
        forall|k: (Key, usize)| k != at ==>
            #[trigger] Contexts::unheld_of(shared1, held1, k) =~= Contexts::unheld_of(shared0, held0, k),
    ensures
        Contexts::group_unheld_ok(unheld1, shared1, held1),
{
    reveal(Contexts::group_unheld_ok);
    assert forall|k: (Key, usize)|
        #[trigger] Contexts::unheld_of(shared1, held1, k).len() == Contexts::count_at(unheld1.map_view(), k)
    by {
        let s0 = Contexts::unheld_of(shared0, held0, k);
        let s1 = Contexts::unheld_of(shared1, held1, k);
        if k == at {
            vstd::set::lemma_set_insert_len(s0, d);
            assert(s1 =~= s0.insert(d));
        } else {
            assert(s1 =~= s0);
        }
    };
}

/// Preserves `group_unheld_ok` when exactly one digest `d` leaves `unheld_of(..., at)` and
/// `unheld[at]` was decremented by 1.
pub(crate) proof fn lemma_group_unheld_remove_key(
    unheld0: DenseMap<(Key, usize), usize>,
    unheld1: DenseMap<(Key, usize), usize>,
    shared0: Map<Key, Shared>,
    shared1: Map<Key, Shared>,
    held0: Map<Key, u128>,
    held1: Map<Key, u128>,
    d: Key,
    at: (Key, usize),
)
    requires
        Contexts::group_unheld_ok(unheld0, shared0, held0),
        unheld1.wf(),
        forall|k: (Key, usize)| Contexts::count_at(unheld1.map_view(), k)
            == if k == at { (Contexts::count_at(unheld0.map_view(), k) - 1) as nat } else { Contexts::count_at(unheld0.map_view(), k) },
        forall|k: (Key, usize)| #[trigger] unheld1.map_view().contains_key(k) ==> unheld1.map_view()[k] >= 1,
        Contexts::unheld_of(shared0, held0, at).contains(d),
        Contexts::unheld_of(shared1, held1, at) =~= Contexts::unheld_of(shared0, held0, at).remove(d),
        forall|k: (Key, usize)| k != at ==>
            #[trigger] Contexts::unheld_of(shared1, held1, k) =~= Contexts::unheld_of(shared0, held0, k),
    ensures
        Contexts::group_unheld_ok(unheld1, shared1, held1),
{
    reveal(Contexts::group_unheld_ok);
    assert forall|k: (Key, usize)|
        #[trigger] Contexts::unheld_of(shared1, held1, k).len() == Contexts::count_at(unheld1.map_view(), k)
    by {
        let s0 = Contexts::unheld_of(shared0, held0, k);
        let s1 = Contexts::unheld_of(shared1, held1, k);
        if k == at {
            vstd::set::lemma_set_remove_len(s0, d);
            assert(s1 =~= s0.remove(d));
        } else {
            assert(s1 =~= s0);
        }
    };
}

/// Checks `Contexts::cells_fit(requests, contexts)` without overflow.
pub(super) fn cells_fit_exec(requests: usize, contexts: usize) -> (res: bool)
    ensures
        res <==> Contexts::cells_fit(requests as int, contexts as int),
{
    if contexts == 0 {
        proof {
            assert((requests as int) * (contexts as int) == 0) by (nonlinear_arith)
                requires contexts == 0;
        }
        return true;
    }
    let res = requests <= usize::MAX / contexts;
    proof {
        assert(res <==> (requests as int) * (contexts as int) <= usize::MAX as int) by (nonlinear_arith)
            requires
                contexts >= 1,
                res <==> (requests as int) <= (usize::MAX as int) / (contexts as int);
    }
    res
}

/// Increments the exact count of unheld named blocks for `(computation, ctx)` in `map`.
pub(super) fn inc_unheld_named(map: &mut DenseMap<(Key, usize), usize>, at: (Key, usize))
    requires
        old(map).wf(),
        Contexts::count_at(old(map).map_view(), at) < usize::MAX as nat,
        forall|k: (Key, usize)| #[trigger] old(map).map_view().contains_key(k) ==> old(map).map_view()[k] >= 1,
    ensures
        final(map).wf(),
        forall|k: (Key, usize)| Contexts::count_at(final(map).map_view(), k)
            == Contexts::count_at(old(map).map_view(), k) + (if k == at { 1nat } else { 0nat }),
        forall|k: (Key, usize)| #[trigger] final(map).map_view().contains_key(k) ==> final(map).map_view()[k] >= 1,
{
    let next = match map.get(&at) {
        Some(&cnt) => cnt + 1,
        None => 1,
    };
    let _ = map.insert(at, next);
}

/// Decrements the exact count of unheld named blocks for `(computation, ctx)` in `map`.
pub(super) fn dec_unheld_named(map: &mut DenseMap<(Key, usize), usize>, at: (Key, usize))
    requires
        old(map).wf(),
        Contexts::count_at(old(map).map_view(), at) >= 1,
        forall|k: (Key, usize)| #[trigger] old(map).map_view().contains_key(k) ==> old(map).map_view()[k] >= 1,
    ensures
        final(map).wf(),
        forall|k: (Key, usize)| Contexts::count_at(final(map).map_view(), k)
            == if k == at { (Contexts::count_at(old(map).map_view(), k) - 1) as nat } else { Contexts::count_at(old(map).map_view(), k) },
        forall|k: (Key, usize)| #[trigger] final(map).map_view().contains_key(k) ==> final(map).map_view()[k] >= 1,
{
    match map.get(&at) {
        Some(&cnt) => {
            if cnt <= 1 {
                let _ = map.remove(&at);
            } else {
                let _ = map.insert(at, cnt - 1);
            }
        },
        None => {},
    }
}

/// Records that cell `cell` (`(request, ctx, block_index)`) now holds `Cell::Shared(d)` in its
/// group, updating both `held` and `unheld_named` in O(1) without saturation.
pub(super) fn inc_held_cell(
    group: &mut GroupHeld,
    shared: &DenseMap<Key, Shared>,
    d: Key,
    Ghost(cell): Ghost<(int, int, int)>,
    Ghost(bounds): Ghost<(int, int, int)>,
)
    requires
        Contexts::group_held_ok(old(group).held, old(group).holders@, bounds.0, bounds.1, bounds.2),
        Contexts::group_unheld_ok(old(group).unheld, shared.map_view(), old(group).held.map_view()),
        shared.wf(),
        !has_holder(old(group).holders@, d, cell),
        0 <= cell.0 < bounds.0 && 0 <= cell.1 < bounds.1 && 0 <= cell.2 < bounds.2,
    ensures
        Contexts::group_held_ok(final(group).held, final(group).holders@, bounds.0, bounds.1, bounds.2),
        Contexts::group_unheld_ok(final(group).unheld, shared.map_view(), final(group).held.map_view()),
        final(group).holders@ == holders_insert(old(group).holders@, d, cell),
        has_holder(final(group).holders@, d, cell),
        forall|d2: Key, x: (int, int, int)| #[trigger] has_holder(final(group).holders@, d2, x) ==>
            (d2 == d && x == cell) || has_holder(old(group).holders@, d2, x),
        forall|d2: Key, x: (int, int, int)| #[trigger] has_holder(old(group).holders@, d2, x) ==>
            has_holder(final(group).holders@, d2, x),
{
    let ghost old_h = group.holders@;
    let ghost old_held = group.held;
    let ghost old_unheld = group.unheld;
    proof {
        reveal(Contexts::group_held_ok);
    }
    match group.held.get(&d) {
        None => {
            let _ = group.held.insert(d, 1);
            if let Some(entry) = shared.get(&d) {
                if entry.id.is_some() {
                    let at = (entry.computation, entry.ctx);
                    proof {
                        assert(Contexts::unheld_of(shared.map_view(), old_held.map_view(), at).contains(d));
                        lemma_group_unheld_can_dec(old_unheld, shared.map_view(), old_held.map_view(), d, at);
                    }
                    dec_unheld_named(&mut group.unheld, at);
                    proof {
                        assert forall|k: (Key, usize)| k != at implies
                            #[trigger] Contexts::unheld_of(shared.map_view(), group.held.map_view(), k)
                                =~= Contexts::unheld_of(shared.map_view(), old_held.map_view(), k)
                        by {};
                        assert(Contexts::unheld_of(shared.map_view(), group.held.map_view(), at)
                            =~= Contexts::unheld_of(shared.map_view(), old_held.map_view(), at).remove(d));
                        lemma_group_unheld_remove_key(
                            old_unheld, group.unheld, shared.map_view(), shared.map_view(),
                            old_held.map_view(), group.held.map_view(), d, at,
                        );
                    }
                } else {
                    proof {
                        assert forall|k: (Key, usize)|
                            #[trigger] Contexts::unheld_of(shared.map_view(), group.held.map_view(), k)
                                =~= Contexts::unheld_of(shared.map_view(), old_held.map_view(), k)
                        by {};
                        lemma_group_unheld_unchanged(
                            group.unheld, shared.map_view(), shared.map_view(),
                            old_held.map_view(), group.held.map_view(),
                        );
                    }
                }
            } else {
                proof {
                    assert forall|k: (Key, usize)|
                        #[trigger] Contexts::unheld_of(shared.map_view(), group.held.map_view(), k)
                            =~= Contexts::unheld_of(shared.map_view(), old_held.map_view(), k)
                    by {};
                    lemma_group_unheld_unchanged(
                        group.unheld, shared.map_view(), shared.map_view(),
                        old_held.map_view(), group.held.map_view(),
                    );
                }
            }
            group.holders = Ghost(holders_insert(old_h, d, cell));
            proof {
                assert(!old_h.dom().contains(d));
                let s = set![cell];
                assert(s.finite());
                assert(s.len() == 1) by {
                    assert(s =~= Set::<(int, int, int)>::empty().insert(cell));
                };
                assert(group.holders@[d] == s);
                assert forall|d2: Key| #[trigger] group.holders@.dom().contains(d2) implies {
                    let sd = group.holders@[d2];
                    &&& sd.finite()
                    &&& group.held.map_view().contains_key(d2)
                    &&& group.held.map_view()[d2] >= 1
                    &&& group.held.map_view()[d2] as nat == sd.len()
                    &&& forall|x: (int, int, int)| #[trigger] sd.contains(x) ==>
                        0 <= x.0 < bounds.0 && 0 <= x.1 < bounds.1 && 0 <= x.2 < bounds.2
                } by {
                    if d2 != d {
                        assert(old_h.dom().contains(d2));
                    }
                };
                assert forall|d2: Key| #[trigger] group.held.map_view().contains_key(d2) implies
                    group.holders@.dom().contains(d2)
                by {
                    if d2 != d {
                        assert(old(group).held.map_view().contains_key(d2));
                    }
                };
            }
        },
        Some(&cnt) => {
            proof {
                assert(old_h.dom().contains(d));
                let s0 = old_h[d];
                let s1 = s0.insert(cell);
                assert(!s0.contains(cell));
                vstd::set::lemma_set_insert_len(s0, cell);
                assert(s1.len() == s0.len() + 1);
                lemma_cells_card_lt_max(s1, bounds.0, bounds.1, bounds.2);
                assert(cnt < u128::MAX);
            }
            let _ = group.held.insert(d, cnt + 1);
            group.holders = Ghost(holders_insert(old_h, d, cell));
            proof {
                let s0 = old_h[d];
                let s1 = s0.insert(cell);
                assert(group.holders@[d] == s1);
                assert forall|d2: Key| #[trigger] group.holders@.dom().contains(d2) implies {
                    let sd = group.holders@[d2];
                    &&& sd.finite()
                    &&& group.held.map_view().contains_key(d2)
                    &&& group.held.map_view()[d2] >= 1
                    &&& group.held.map_view()[d2] as nat == sd.len()
                    &&& forall|x: (int, int, int)| #[trigger] sd.contains(x) ==>
                        0 <= x.0 < bounds.0 && 0 <= x.1 < bounds.1 && 0 <= x.2 < bounds.2
                } by {
                    if d2 != d {
                        assert(old_h.dom().contains(d2));
                    }
                };
                assert forall|d2: Key| #[trigger] group.held.map_view().contains_key(d2) implies
                    group.holders@.dom().contains(d2)
                by {
                    if d2 != d {
                        assert(old(group).held.map_view().contains_key(d2));
                    }
                };
                assert forall|k: (Key, usize)|
                    #[trigger] Contexts::unheld_of(shared.map_view(), group.held.map_view(), k)
                        =~= Contexts::unheld_of(shared.map_view(), old_held.map_view(), k)
                by {};
                lemma_group_unheld_unchanged(
                    group.unheld, shared.map_view(), shared.map_view(),
                    old_held.map_view(), group.held.map_view(),
                );
            }
        },
    }
}

/// Records that cell `cell` (`(request, ctx, block_index)`) no longer holds `Cell::Shared(d)` in
/// its group, updating both `held` and `unheld_named` in O(1) without saturation.
pub(super) fn dec_held_cell(
    group: &mut GroupHeld,
    shared: &DenseMap<Key, Shared>,
    d: Key,
    Ghost(cell): Ghost<(int, int, int)>,
    Ghost(bounds): Ghost<(int, int, int)>,
)
    requires
        Contexts::group_held_ok(old(group).held, old(group).holders@, bounds.0, bounds.1, bounds.2),
        Contexts::group_unheld_ok(old(group).unheld, shared.map_view(), old(group).held.map_view()),
        shared.wf(),
        has_holder(old(group).holders@, d, cell),
    ensures
        Contexts::group_held_ok(final(group).held, final(group).holders@, bounds.0, bounds.1, bounds.2),
        Contexts::group_unheld_ok(final(group).unheld, shared.map_view(), final(group).held.map_view()),
        !has_holder(final(group).holders@, d, cell),
        forall|d2: Key, x: (int, int, int)| #[trigger] has_holder(final(group).holders@, d2, x) ==>
            (d2 != d || x != cell) && has_holder(old(group).holders@, d2, x),
        forall|d2: Key, x: (int, int, int)| (d2 != d || x != cell) && #[trigger] has_holder(old(group).holders@, d2, x) ==>
            has_holder(final(group).holders@, d2, x),
{
    let ghost old_h = group.holders@;
    let ghost old_held = group.held;
    let ghost old_unheld = group.unheld;
    proof {
        reveal(Contexts::group_held_ok);
    }
    let found = group.held.find(&d);
    let (idx, cnt) = match found {
        Some(i) => {
            proof {
                group.held.lemma_map_view_at(i as int);
            }
            (i, *group.held.val_at(i))
        },
        None => {
            proof {
                assert(old(group).held.map_view().contains_key(d));
            }
            return;
        },
    };
    if cnt <= 1 {
        let _ = group.held.remove_at(idx);
        if let Some(entry) = shared.get(&d) {
            if entry.id.is_some() {
                let at = (entry.computation, entry.ctx);
                let _shared_len = shared.len();
                proof {
                    assert(!Contexts::unheld_of(shared.map_view(), old_held.map_view(), at).contains(d));
                    assert(Contexts::unheld_of(shared.map_view(), group.held.map_view(), at)
                        =~= Contexts::unheld_of(shared.map_view(), old_held.map_view(), at).insert(d));
                    lemma_group_unheld_can_inc(
                        old_unheld, shared.map_view(), *shared, old_held.map_view(), group.held.map_view(), d, at,
                    );
                }
                inc_unheld_named(&mut group.unheld, at);
                proof {
                    assert forall|k: (Key, usize)| k != at implies
                        #[trigger] Contexts::unheld_of(shared.map_view(), group.held.map_view(), k)
                            =~= Contexts::unheld_of(shared.map_view(), old_held.map_view(), k)
                    by {};
                    lemma_group_unheld_add_key(
                        old_unheld, group.unheld, shared.map_view(), shared.map_view(),
                        old_held.map_view(), group.held.map_view(), d, at,
                    );
                }
            } else {
                proof {
                    assert forall|k: (Key, usize)|
                        #[trigger] Contexts::unheld_of(shared.map_view(), group.held.map_view(), k)
                            =~= Contexts::unheld_of(shared.map_view(), old_held.map_view(), k)
                    by {};
                    lemma_group_unheld_unchanged(
                        group.unheld, shared.map_view(), shared.map_view(),
                        old_held.map_view(), group.held.map_view(),
                    );
                }
            }
        } else {
            proof {
                assert forall|k: (Key, usize)|
                    #[trigger] Contexts::unheld_of(shared.map_view(), group.held.map_view(), k)
                        =~= Contexts::unheld_of(shared.map_view(), old_held.map_view(), k)
                by {};
                lemma_group_unheld_unchanged(
                    group.unheld, shared.map_view(), shared.map_view(),
                    old_held.map_view(), group.held.map_view(),
                );
            }
        }
        group.holders = Ghost(holders_remove(old_h, d, cell, false));
        proof {
            let s0 = old_h[d];
            let s1 = s0.remove(cell);
            assert(s0.len() == 1);
            vstd::set::lemma_set_remove_len(s0, cell);
            assert(s1.len() == 0);
            assert forall|x: (int, int, int)| x != cell implies !s0.contains(x) by {
                if s0.contains(x) {
                    assert(s1.contains(x));
                    vstd::set::lemma_set_remove_len(s1, x);
                }
            };
            assert forall|d2: Key| #[trigger] group.holders@.dom().contains(d2) implies {
                let sd = group.holders@[d2];
                &&& sd.finite()
                &&& group.held.map_view().contains_key(d2)
                &&& group.held.map_view()[d2] >= 1
                &&& group.held.map_view()[d2] as nat == sd.len()
                &&& forall|x: (int, int, int)| #[trigger] sd.contains(x) ==>
                    0 <= x.0 < bounds.0 && 0 <= x.1 < bounds.1 && 0 <= x.2 < bounds.2
            } by {
                assert(d2 != d && old_h.dom().contains(d2));
            };
            assert forall|d2: Key| #[trigger] group.held.map_view().contains_key(d2) implies
                group.holders@.dom().contains(d2)
            by {
                assert(d2 != d && old(group).held.map_view().contains_key(d2));
            };
        }
    } else {
        group.held.set_val(idx, cnt - 1);
        group.holders = Ghost(holders_remove(old_h, d, cell, true));
        proof {
            let s0 = old_h[d];
            let s1 = s0.remove(cell);
            vstd::set::lemma_set_remove_len(s0, cell);
            assert(s1.len() == (cnt - 1) as nat);
            assert forall|d2: Key| #[trigger] group.holders@.dom().contains(d2) implies {
                let sd = group.holders@[d2];
                &&& sd.finite()
                &&& group.held.map_view().contains_key(d2)
                &&& group.held.map_view()[d2] >= 1
                &&& group.held.map_view()[d2] as nat == sd.len()
                &&& forall|x: (int, int, int)| #[trigger] sd.contains(x) ==>
                    0 <= x.0 < bounds.0 && 0 <= x.1 < bounds.1 && 0 <= x.2 < bounds.2
            } by {
                if d2 != d {
                    assert(old_h.dom().contains(d2));
                }
            };
            assert forall|d2: Key| #[trigger] group.held.map_view().contains_key(d2) implies
                group.holders@.dom().contains(d2)
            by {
                if d2 != d {
                    assert(old(group).held.map_view().contains_key(d2));
                }
            };
            assert forall|k: (Key, usize)|
                #[trigger] Contexts::unheld_of(shared.map_view(), group.held.map_view(), k)
                    =~= Contexts::unheld_of(shared.map_view(), old_held.map_view(), k)
            by {};
            lemma_group_unheld_unchanged(
                group.unheld, shared.map_view(), shared.map_view(),
                old_held.map_view(), group.held.map_view(),
            );
        }
    }
}


} // verus!

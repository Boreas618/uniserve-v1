//! Lost steps: `Fault`.
//!
//! `fault` drops every step in flight. A request whose overwritten value a lost step already
//! settled in place starts again from what it can map (its cells are released); every other
//! request that lost steps keeps running at its committed positions and gives up the positions
//! past them. `move_group` changes a request's group at a step boundary, copying to the new
//! group every shared block the request holds that the group does not know.

use vstd::prelude::*;

#[cfg(verus_keep_ghost)]
use crate::key::Key;

#[cfg(verus_keep_ghost)]
use super::keys::spec_block_digest;
#[cfg(verus_keep_ghost)]
use super::ops_basic::lemma_wf_active_bounds;
use super::ops_reserve::upper_through;
#[cfg(verus_keep_ghost)]
use super::safety::{
    has_holder, lemma_digests_frame, lemma_free_hint_frame, lemma_held_inv_frame,
    lemma_id_index_frame, lemma_snap_frame, lemma_snap_slot_frame, lemma_tail_count_same_shared,
    spec_snaps_kept,
};
#[cfg(verus_keep_ghost)]
use super::spec::*;
use super::types::*;

verus! {

// ---------------------------------------------------------------------------
// The invariant, one request at a time
// ---------------------------------------------------------------------------

/// `Contexts::req_inv` for one request `req` of `s`.
pub(super) open spec fn req_body(s: Contexts, req: Request) -> bool {
    let b = s.block_size as int;
    &&& (req.state == RequestState::Waiting || req.state == RequestState::Running)
        ==> req.rec@.len() < s.max_len as int
    &&& req.state != RequestState::Running ==> {
        &&& req.n == 0
        &&& req.steps@.len() == 0
        &&& spec_cells_released(req, s.block_size as nat)
    }
    &&& req.state == RequestState::Running ==> {
        &&& (req.n as int) < req.rec@.len()
        &&& (req.n as int) < s.max_len as int
        &&& req.steps@.len() <= s.max_in_flight as nat
        &&& spec_upper(req) <= s.max_len as int
        &&& forall|c: int| 0 <= c < s.decls@.len() ==> {
            let d = #[trigger] s.decls@[c];
            &&& d.kind == Kind::Append ==> !req.live@[c] && req.lval@[c].is_none()
            &&& d.kind == Kind::Overwrite ==> req.live@[c] && req.lval@[c].is_some()
        }
        &&& forall|c: int, k: int| 0 <= c < s.decls@.len() && 0 <= k < s.num_indices as int ==>
            match #[trigger] req.tab@[c]@[k] {
                Cell::Empty => true,
                Cell::Own => s.decls@[c].kind == Kind::Append
                    && k * b < spec_upper_c(req, s.decls@[c].ahead as nat)
                    && spec_filled_cell(s, req, c, k),
                Cell::Shared(d) => s.has(req.group as int, d)
                    && (s.decls@[c].kind == Kind::Append ==> {
                        &&& (k + 1) * b <= req.n as int
                        &&& s.decls@[c].window == 0
                            || (k + 1) * b + (s.decls@[c].window as int) > req.n as int
                    }),
            }
        &&& forall|c: int, k: int| 0 <= c < s.decls@.len() && 0 <= k < s.num_indices as int
            && #[trigger] req.tab@[c]@[k] != Cell::Own ==> req.pval@[c][k] =~= blank_val(s.block_size as nat)
    }
}

/// `Contexts::step_inv` for one running request `req`, under the declarations `decls`, `ni`
/// block indices of `b` positions and the length limit `max_len`.
pub(super) open spec fn step_body(decls: Seq<ContextDecl>, ni: usize, b: usize, max_len: usize, req: Request) -> bool {
    &&& forall|c: int, k: int|
        0 <= c < decls.len()
        && decls[c].kind == Kind::Append
        && 0 <= k < ni as int
        && step_index(k, req.n as int, spec_upper_c(req, decls[c].ahead as nat), b as int) ==>
        #[trigger] req.tab@[c]@[k] == Cell::Own
    &&& forall|i: int, j: int|
        0 <= j < i < req.steps@.len() && req.steps@[i].forwarded ==> req.steps@[j].forwarded
    &&& forall|i: int, j: int|
        0 <= j < i < req.steps@.len() && req.steps@[i].placed ==> req.steps@[j].placed
    &&& forall|j: int| 0 <= j < req.steps@.len() ==> {
        let s = #[trigger] req.steps@[j];
        let prev_rec = spec_prev_record(req, j);
        &&& 1 <= s.bound <= max_len
        &&& !s.placed ==> s.bound <= s.asked && s.asked <= max_len
        &&& s.forwarded ==> s.placed
        &&& !s.forwarded ==> s.out@.len() == 0
        &&& s.forwarded ==> {
            &&& s.base as int == spec_prev_n(req, j)
            &&& s.top as int == s.base as int + s.bound as int
            &&& s.base < s.committed_pos
            &&& s.committed_pos <= s.top
            &&& s.inputs@.len() == s.top as int + 1
            &&& s.record@ =~= prev_rec + s.out@
            &&& (s.committed_pos as int) < s.record@.len()
            &&& s.record@.subrange(0, s.committed_pos as int) =~= s.inputs@.subrange(0, s.committed_pos as int)
        }
    }
}

/// `Contexts::content_inv` for one running request `req`, under the declarations `decls` of
/// version `ver` and `ni` block indices of `b` positions.
pub(super) open spec fn content_body(decls: Seq<ContextDecl>, ni: usize, b: usize, ver: usize, req: Request) -> bool {
    let dn = spec_dev_n(req);
    let drec = spec_dev_rec(req);
    &&& forall|c: int, i: int|
        0 <= c < decls.len()
        && decls[c].kind == Kind::Append
        && 0 <= i < dn
        && #[trigger] req.tab@[c]@[block_of(i, b as int)] == Cell::Own ==>
        req.pval@[c][block_of(i, b as int)][slot_of(i, b as int)] == Some(pos_content(
            ver as nat,
            c as nat,
            decls[c].by_content,
            decls[c].after as nat,
            drec,
            i,
        ))
    &&& forall|c: int, k: int|
        0 <= c < decls.len()
        && decls[c].kind == Kind::Append
        && 0 <= k < ni as int ==>
        match #[trigger] req.tab@[c]@[k] {
            Cell::Shared(d) => d.0@ == spec_block_digest(
                ver as nat,
                c as nat,
                decls[c].by_content,
                decls[c].after as nat,
                req.salt@,
                req.rec@, req.inputs@,
                k,
                b as nat,
            ),
            _ => true,
        }
    &&& forall|c: int|
        0 <= c < decls.len() && decls[c].kind == Kind::Overwrite ==>
        #[trigger] req.lval@[c] == Some(state_at(ver as nat, c as nat, drec, dn))
}

/// `Contexts::retained_inv` for one running request `req`, under the declarations `decls` and
/// blocks of `b` positions.
pub(super) open spec fn retained_body(decls: Seq<ContextDecl>, b: usize, req: Request) -> bool {
    forall|c: int, i: int|
        0 <= c < decls.len()
        && decls[c].kind == Kind::Append
        && 0 <= i < req.n as int
        && reads_pos(decls[c].window as nat, req.n as nat, i as nat) ==>
        #[trigger] req.tab@[c]@[block_of(i, b as int)] != Cell::Empty
}

pub(super) proof fn lemma_req_inv(s: Contexts)
    ensures
        s.req_inv() <==> forall|r: int| 0 <= r < s.reqs@.len() ==> req_body(s, #[trigger] s.reqs@[r]),
{
}

pub(super) proof fn lemma_step_inv(s: Contexts)
    ensures
        s.step_inv() <==> forall|r: int|
            0 <= r < s.reqs@.len() && (#[trigger] s.reqs@[r]).state == RequestState::Running ==>
            step_body(s.decls@, s.num_indices, s.block_size, s.max_len, s.reqs@[r]),
{
    reveal(Contexts::step_inv);
}

pub(super) proof fn lemma_content_inv(s: Contexts)
    ensures
        s.content_inv() <==> forall|r: int|
            0 <= r < s.reqs@.len() && (#[trigger] s.reqs@[r]).state == RequestState::Running ==>
            content_body(s.decls@, s.num_indices, s.block_size, s.ver, s.reqs@[r]),
{
    reveal(Contexts::content_inv);
}

pub(super) proof fn lemma_retained_inv(s: Contexts)
    ensures
        s.retained_inv() <==> forall|r: int|
            0 <= r < s.reqs@.len() && (#[trigger] s.reqs@[r]).state == RequestState::Running ==>
            retained_body(s.decls@, s.block_size, s.reqs@[r]),
{
    reveal(Contexts::retained_inv);
}

/// `config_wf` for one request `req` of `s`.
pub(super) open spec fn config_body(s: Contexts, req: Request) -> bool {
    &&& (req.group as int) < s.shared@.len()
    &&& spec_req_shape(req, s.decls@.len() as int, s.num_indices as int, s.block_size as nat)
    &&& req.state != RequestState::Free ==> {
        &&& req.rec@.len() >= 1
        &&& spec_chain_ok(req, s.block_size as nat)
    }
}

/// `post` keeps `pre`'s configuration and has the same groups and slots; every request of
/// `post` satisfies its part of `config_wf`.
pub(super) proof fn lemma_config_wf(pre: Contexts, post: Contexts)
    requires
        pre.config_wf(),
        spec_same_config(pre, post),
        post.ver == pre.ver,
        forall|r: int| 0 <= r < post.reqs@.len() ==> config_body(post, #[trigger] post.reqs@[r]),
    ensures
        post.config_wf(),
{
    assert forall|c: int| 0 <= c < post.decls@.len() implies post.decl_ok(#[trigger] post.decls@[c]) by {
        assert(pre.decl_ok(pre.decls@[c]));
    };
}

// ---------------------------------------------------------------------------
// Arithmetic of blocks
// ---------------------------------------------------------------------------

/// Position `i` below `ni` blocks of `b` lies in block `i / b`, at slot `i % b`.
proof fn lemma_block_of(i: int, b: int, ni: int)
    requires
        b >= 1,
        0 <= i,
        i < ni * b,
    ensures
        0 <= block_of(i, b) < ni,
        0 <= slot_of(i, b) < b,
        block_of(i, b) * b + slot_of(i, b) == i,
        block_of(i, b) * b <= i,
{
    assert(i == (i / b) * b + (i % b) && 0 <= i % b < b && 0 <= i / b) by (nonlinear_arith)
        requires
            b >= 1,
            i >= 0,
    ;
    assert(i / b < ni) by (nonlinear_arith)
        requires
            b >= 1,
            i >= 0,
            i < ni * b,
            i == (i / b) * b + (i % b),
            0 <= i % b < b,
    ;
}

/// Block `k` ends at or before position `n` exactly when `k < n / b`; block `n / b` starts at
/// `n - n % b`.
pub(super) proof fn lemma_below(k: int, n: int, b: int)
    requires
        b >= 1,
        0 <= k,
        0 <= n,
    ensures
        (k < n / b) <==> ((k + 1) * b <= n),
        (k + 1) * b == k * b + b,
        (n / b) * b == n - n % b,
        0 <= n % b < b,
        0 <= n / b,
{
    assert((k + 1) * b == k * b + b) by (nonlinear_arith);
    let q = n / b;
    assert(n == q * b + (n % b) && 0 <= n % b < b && 0 <= q) by (nonlinear_arith)
        requires
            b >= 1,
            n >= 0,
            q == n / b,
    ;
    if k < q {
        assert((k + 1) * b <= q * b) by (nonlinear_arith)
            requires
                b >= 1,
                k + 1 <= q,
        ;
    } else {
        assert((k + 1) * b >= (q + 1) * b) by (nonlinear_arith)
            requires
                b >= 1,
                k >= q,
        ;
        assert((q + 1) * b == q * b + b) by (nonlinear_arith);
    }
}

/// Block `k2` starts no earlier than block `k`.
proof fn lemma_block_order(k: int, k2: int, b: int)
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

// ---------------------------------------------------------------------------
// Fault
// ---------------------------------------------------------------------------

/// Running request `p` has steps in flight.
spec fn fault_lost(p: Request) -> bool {
    p.state == RequestState::Running && p.steps@.len() > 0
}

/// Running request `p` has steps in flight on `group`, which a fault of the group loses
/// (`Fault(g)`'s `lost`).
spec fn fault_hit(p: Request, group: usize) -> bool {
    fault_lost(p) && p.group == group
}

/// A lost step of `p` that ran settled an overwritten value in place: `p` starts again
/// (`Fault`'s `invalid`).
spec fn fault_invalid(pre: Contexts, p: Request) -> bool {
    fault_lost(p) && spec_ran_count(p.steps@) > 0 && pre.has_overwritten_spec()
}

/// Cell `(c, k)` of a kept request `p` is an appended block at or past its committed positions
/// (`Fault`'s `past`): `p` no longer holds it.
spec fn fault_past(pre: Contexts, p: Request, c: int, k: int) -> bool {
    pre.decls@[c].kind == Kind::Append && k * (pre.block_size as int) >= p.n as int
}

/// The cell `(c, k)` kept request `p` holds once the fault is handled.
spec fn fault_cell(pre: Contexts, p: Request, c: int, k: int) -> Cell {
    if fault_past(pre, p, c, k) {
        Cell::Empty
    } else {
        p.tab@[c]@[k]
    }
}

/// The private contents kept request `p` holds once the fault is handled: nothing at or past
/// its committed positions.
spec fn fault_pval(pre: Contexts, p: Request) -> Seq<Seq<Seq<Option<SpecContent>>>> {
    let b = pre.block_size as int;
    Seq::new(
        pre.decls@.len(),
        |c: int|
            Seq::new(
                pre.num_indices as nat,
                |k: int|
                    if fault_past(pre, p, c, k) {
                        blank_val(pre.block_size as nat)
                    } else {
                        Seq::new(
                            pre.block_size as nat,
                            |j: int| if k * b + j >= p.n as int { None } else { p.pval@[c][k][j] },
                        )
                    },
            ),
    )
}

/// `q` is lost request `p` restarted (`spec_fault`, `invalid`).
spec fn fault_reset_req(pre: Contexts, p: Request, q: Request) -> bool {
    &&& q.state == RequestState::Waiting
    &&& q.n == 0
    &&& q.steps@.len() == 0
    &&& spec_same_record(q, p)
    &&& spec_req_shape(q, pre.decls@.len() as int, pre.num_indices as int, pre.block_size as nat)
    &&& spec_cells_released(q, pre.block_size as nat)
}

/// `q` is lost request `p` kept at its committed positions (`spec_fault`, `kept`).
spec fn fault_kept_req(pre: Contexts, p: Request, q: Request) -> bool {
    let b = pre.block_size as int;
    let nc = pre.decls@.len() as int;
    let ni = pre.num_indices as int;
    &&& q.state == RequestState::Running
    &&& q.n == p.n
    &&& q.steps@.len() == 0
    &&& spec_same_record(q, p)
    &&& q.live@ == p.live@
    &&& q.lval@ == p.lval@
    &&& spec_req_shape(q, nc, ni, pre.block_size as nat)
    &&& forall|c: int, k: int| 0 <= c < nc && 0 <= k < ni ==> {
        let past = pre.decls@[c].kind == Kind::Append && k * b >= p.n as int;
        &&& #[trigger] q.tab@[c]@[k] == if past { Cell::Empty } else { p.tab@[c]@[k] }
        &&& past ==> q.pval@[c][k] == blank_val(pre.block_size as nat)
        &&& !past ==> forall|j: int| 0 <= j < b ==>
            #[trigger] q.pval@[c][k][j] == if k * b + j >= p.n as int { None } else { p.pval@[c][k][j] }
    }
}

/// What a fault of `group` makes of request `p`.
spec fn fault_req(pre: Contexts, p: Request, q: Request, group: usize) -> bool {
    if !fault_hit(p, group) {
        q == p
    } else if fault_invalid(pre, p) {
        fault_reset_req(pre, p, q)
    } else {
        fault_kept_req(pre, p, q)
    }
}

/// `spec_fault` of `group` without its enabling condition.
spec fn fault_post(pre: Contexts, post: Contexts, group: usize) -> bool {
    &&& spec_same_config(pre, post)
    &&& post.ver == pre.ver
    &&& post.ever@ == pre.ever@
    &&& post.pubs@ == pre.pubs@
    &&& spec_shared_same(pre, post)
    &&& post.reqs@.len() == pre.reqs@.len()
    &&& forall|r: int| 0 <= r < pre.reqs@.len() ==> fault_req(pre, #[trigger] pre.reqs@[r], post.reqs@[r], group)
}

/// `cur` keeps `pre`'s configuration, catalogue, version, history, outputs and slot count.
spec fn fault_frame(pre: Contexts, cur: Contexts) -> bool {
    &&& cur.block_size == pre.block_size
    &&& cur.max_len == pre.max_len
    &&& cur.max_bound == pre.max_bound
    &&& cur.max_in_flight == pre.max_in_flight
    &&& cur.max_ahead == pre.max_ahead
    &&& cur.num_indices == pre.num_indices
    &&& cur.decls@ == pre.decls@
    &&& cur.shared@ == pre.shared@
    &&& cur.by_id == pre.by_id
    &&& cur.tail_count@ == pre.tail_count@
    &&& cur.free_hint == pre.free_hint
    &&& cur.held_inv()
    &&& cur.snap_slot_inv()
    &&& cur.tier == pre.tier
    &&& cur.ver == pre.ver
    &&& cur.ever@ == pre.ever@
    &&& cur.pubs@ == pre.pubs@
    &&& cur.outputs == pre.outputs
    &&& cur.reqs@.len() == pre.reqs@.len()
}

/// The cells of kept request `p` before `(c, k)` in row-major order are those the fault
/// leaves; the others and every other field are `p`'s, without its steps.
spec fn fault_keep_upto(pre: Contexts, p: Request, q: Request, c: int, k: int) -> bool {
    let nc = pre.decls@.len() as int;
    let ni = pre.num_indices as int;
    &&& q.state == p.state
    &&& q.n == p.n
    &&& q.steps@.len() == 0
    &&& q.digests == p.digests
    &&& spec_same_record(q, p)
    &&& q.live@ == p.live@
    &&& q.pval@ == p.pval@
    &&& q.lval@ == p.lval@
    &&& q.tab@.len() == nc
    &&& forall|c2: int| 0 <= c2 < nc ==> (#[trigger] q.tab@[c2])@.len() == ni
    &&& forall|c2: int, k2: int| 0 <= c2 < nc && 0 <= k2 < ni ==>
        #[trigger] q.tab@[c2]@[k2] == if c2 < c || (c2 == c && k2 < k) {
            fault_cell(pre, p, c2, k2)
        } else {
            p.tab@[c2]@[k2]
        }
}

proof fn lemma_fault_spec(pre: Contexts, post: Contexts, group: usize)
    ensures
        spec_fault(pre, post, group) <==> (fault_post(pre, post, group) && exists|r: int|
            0 <= r < pre.reqs@.len() && fault_hit(#[trigger] pre.reqs@[r], group)),
{
    reveal(spec_fault);
}

/// A fault followed by a change of the output queue alone is a fault.
proof fn lemma_fault_stutter(pre: Contexts, mid: Contexts, post: Contexts, group: usize)
    requires
        spec_fault(pre, mid, group),
        spec_stutter(mid, post),
    ensures
        spec_fault(pre, post, group),
{
    lemma_fault_spec(pre, mid, group);
    lemma_fault_spec(pre, post, group);
    assert forall|g: int| 0 <= g < pre.shared@.len() implies #[trigger] spec_group_same(pre, post, g) by {
        assert(spec_group_same(pre, mid, g));
        assert(spec_group_same(mid, post, g));
    };
}

/// Whether a lost request starts again depends on whether its oldest step ran.
proof fn lemma_fault_ran(pre: Contexts, r: int)
    requires
        pre.step_inv(),
        0 <= r < pre.reqs@.len(),
        fault_lost(pre.reqs@[r]),
    ensures
        (spec_ran_count(pre.reqs@[r].steps@) > 0) <==> pre.reqs@[r].steps@[0].forwarded,
{
    lemma_step_inv(pre);
    lemma_ran_count_props(pre.reqs@[r].steps@);
}

/// Groups of `post` know exactly the shared blocks of `pre`'s.
proof fn lemma_has_same(pre: Contexts, post: Contexts)
    requires
        spec_same_config(pre, post),
        spec_shared_same(pre, post),
    ensures
        forall|g: int, d: Key| #[trigger] post.has(g, d) == pre.has(g, d),
        forall|g: int, d: Key| post.has(g, d) ==> #[trigger] post.entry(g, d) == pre.entry(g, d),
{
    assert forall|g: int, d: Key| #[trigger] post.has(g, d) == pre.has(g, d) by {
        if 0 <= g < pre.shared@.len() {
            assert(spec_group_same(pre, post, g));
        }
    };
    assert forall|g: int, d: Key| post.has(g, d) implies #[trigger] post.entry(g, d) == pre.entry(g, d) by {
        assert(spec_group_same(pre, post, g));
    };
}

/// `shared_inv` holds of a state whose groups know what `pre`'s know, with `pre`'s history.
proof fn lemma_shared_same_inv(pre: Contexts, post: Contexts)
    requires
        pre.shared_inv(),
        post.block_size == pre.block_size,
        post.ever@ == pre.ever@,
        post.pubs@ == pre.pubs@,
        forall|g: int, d: Key| #[trigger] post.has(g, d) == pre.has(g, d),
        forall|g: int, d: Key| post.has(g, d) ==> #[trigger] post.entry(g, d) == pre.entry(g, d),
    ensures
        post.shared_inv(),
{
    assert forall|g: int, d: Key| #[trigger] post.has(g, d) implies {
        let e = post.entry(g, d);
        &&& e.val@.len() == post.block_size as int
        &&& e.val@ =~= key_content(e.spec_key(), post.block_size as nat)
        &&& e.form != KeyForm::Content ==> post.ever@.contains(e.tokens@)
    } by {
        assert(pre.has(g, d));
        assert(post.entry(g, d) == pre.entry(g, d));
    };
    assert forall|g1: int, d1: Key, g2: int, d2: Key|
        #[trigger] post.has(g1, d1) && #[trigger] post.has(g2, d2)
        && post.entry(g1, d1).id.is_some()
        && post.entry(g1, d1).id == post.entry(g2, d2).id implies g1 == g2 && d1 == d2
    by {
        assert(pre.has(g1, d1) && pre.has(g2, d2));
        assert(post.entry(g1, d1) == pre.entry(g1, d1));
        assert(post.entry(g2, d2) == pre.entry(g2, d2));
    };
}

/// The device's progress of a running request extends its own: the record of every step that
/// ran extends the request's record, past its committed positions.
proof fn lemma_dev_prefix(p: Request, decls: Seq<ContextDecl>, ni: usize, b: usize, max_len: usize)
    requires
        step_body(decls, ni, b, max_len, p),
    ensures
        spec_dev_n(p) >= p.n as int,
        spec_dev_rec(p).len() >= p.rec@.len(),
        spec_dev_rec(p).subrange(0, p.rec@.len() as int) =~= p.rec@,
{
    lemma_ran_count_props(p.steps@);
    let rc = spec_ran_count(p.steps@) as int;
    if rc > 0 {
        lemma_dev_prefix_at(p, decls, ni, b, max_len, rc - 1);
    }
}

proof fn lemma_dev_prefix_at(
    p: Request,
    decls: Seq<ContextDecl>,
    ni: usize,
    b: usize,
    max_len: usize,
    j: int,
)
    requires
        step_body(decls, ni, b, max_len, p),
        0 <= j < p.steps@.len(),
        p.steps@[j].forwarded,
    ensures
        p.steps@[j].committed_pos as int > p.n as int,
        p.steps@[j].record@.len() >= p.rec@.len(),
        p.steps@[j].record@.subrange(0, p.rec@.len() as int) =~= p.rec@,
    decreases j,
{
    let s = p.steps@[j];
    if j > 0 {
        assert(p.steps@[j - 1].forwarded);
        lemma_dev_prefix_at(p, decls, ni, b, max_len, j - 1);
        let prev = p.steps@[j - 1].record@;
        assert(s.record@ =~= prev + s.out@);
        assert(s.record@.subrange(0, p.rec@.len() as int) =~= prev.subrange(0, p.rec@.len() as int));
    } else {
        assert(s.record@ =~= p.rec@ + s.out@);
        assert(s.record@.subrange(0, p.rec@.len() as int) =~= p.rec@);
    }
}

/// The content of a position computed over a record extending `rec` is the content computed
/// over `rec`, while the position and the tokens past it it depends on lie in `rec`.
proof fn lemma_pos_content_prefix(
    ver: nat,
    c: nat,
    by_content: bool,
    after: nat,
    drec: Seq<Token>,
    rec: Seq<Token>,
    i: int,
)
    requires
        0 <= i,
        i + 1 + after <= rec.len(),
        rec.len() <= drec.len(),
        drec.subrange(0, rec.len() as int) =~= rec,
    ensures
        pos_content(ver, c, by_content, after, drec, i) == pos_content(ver, c, by_content, after, rec, i),
{
    assert(drec[i] == drec.subrange(0, rec.len() as int)[i]);
    assert(drec.subrange(0, i + 1 + after) =~= rec.subrange(0, i + 1 + after)) by {
        assert forall|x: int| 0 <= x < i + 1 + after implies #[trigger] drec.subrange(0, i + 1 + after)[x]
            == rec.subrange(0, i + 1 + after)[x] by {
            assert(drec.subrange(0, rec.len() as int)[x] == rec[x]);
        };
    };
    assert(seq![drec[i]] =~= seq![rec[i]]);
}

/// A kept request satisfies every part of the invariant after the fault.
proof fn lemma_fault_kept(pre: Contexts, post: Contexts, r: int)
    requires
        pre.state_wf(),
        spec_same_config(pre, post),
        post.ver == pre.ver,
        post.pubs@ == pre.pubs@,
        forall|g: int, d: Key| #[trigger] post.has(g, d) == pre.has(g, d),
        0 <= r < pre.reqs@.len(),
        r < post.reqs@.len(),
        fault_lost(pre.reqs@[r]),
        !fault_invalid(pre, pre.reqs@[r]),
        fault_kept_req(pre, pre.reqs@[r], post.reqs@[r]),
    ensures
        req_body(post, post.reqs@[r]),
        step_body(post.decls@, post.num_indices, post.block_size, post.max_len, post.reqs@[r]),
        content_body(post.decls@, post.num_indices, post.block_size, post.ver, post.reqs@[r]),
        retained_body(post.decls@, post.block_size, post.reqs@[r]),
{
    let p = pre.reqs@[r];
    let q = post.reqs@[r];
    let b = pre.block_size as int;
    let nc = pre.decls@.len() as int;
    let ni = pre.num_indices as int;
    let n = p.n as int;

    lemma_req_inv(pre);
    lemma_step_inv(pre);
    lemma_content_inv(pre);
    lemma_retained_inv(pre);
    assert(req_body(pre, p));
    assert(step_body(pre.decls@, pre.num_indices, pre.block_size, pre.max_len, p));
    assert(content_body(pre.decls@, pre.num_indices, pre.block_size, pre.ver, p));
    assert(retained_body(pre.decls@, pre.block_size, p));

    // `q` holds no step: its reservation and the device's progress are its own positions.
    assert(spec_sum_bounds(q.steps@) == 0);
    assert(spec_ran_count(q.steps@) == 0);
    assert(spec_dev_n(q) == n);
    assert(spec_dev_rec(q) == q.rec@);
    assert forall|a: nat| #[trigger] spec_upper_c(q, a) == n by {};
    assert forall|a: nat| #[trigger] spec_upper_c(p, a) >= n by {};

    // Committed positions lie inside the blocks.
    assert(n < pre.max_len as int);
    assert((pre.max_len as int) <= ni * b);

    // `req_inv`.
    assert forall|c: int, k: int| 0 <= c < nc && 0 <= k < ni implies
        match #[trigger] q.tab@[c]@[k] {
            Cell::Empty => true,
            Cell::Own => post.decls@[c].kind == Kind::Append
                && k * b < spec_upper_c(q, post.decls@[c].ahead as nat),
            Cell::Shared(d) => post.has(q.group as int, d)
                && (post.decls@[c].kind == Kind::Append ==> (k + 1) * b <= q.n as int),
        }
    by {
        assert(q.tab@[c]@[k] == fault_cell(pre, p, c, k));
        let _ = p.tab@[c]@[k];
    };
    assert forall|c: int, k: int| 0 <= c < nc && 0 <= k < ni && #[trigger] q.tab@[c]@[k] != Cell::Own implies
        q.pval@[c][k] =~= blank_val(post.block_size as nat)
    by {
        assert(q.tab@[c]@[k] == fault_cell(pre, p, c, k));
        if !fault_past(pre, p, c, k) {
            assert(p.tab@[c]@[k] != Cell::Own);
            assert(p.pval@[c][k] =~= blank_val(pre.block_size as nat));
            assert forall|j: int| 0 <= j < b implies q.pval@[c][k][j] == blank_val(pre.block_size as nat)[j] by {
                assert(q.pval@[c][k][j] == if k * b + j >= n { None } else { p.pval@[c][k][j] });
            };
        }
    };
    // C13: a private block the fault keeps is one the request held, at the same committed
    // positions and record.
    assert forall|c: int, k: int| 0 <= c < nc && 0 <= k < ni && #[trigger] q.tab@[c]@[k] == Cell::Own implies
        spec_filled_cell(post, q, c, k)
    by {
        assert(q.tab@[c]@[k] == fault_cell(pre, p, c, k));
        assert(p.tab@[c]@[k] == Cell::Own);
        assert(spec_filled_cell(pre, p, c, k));
        assert(spec_own_digest(pre, p, c, k) == spec_own_digest(post, q, c, k));
    };
    assert(req_body(post, q));

    // `step_inv`: the block holding the next position stays private (C9).
    assert forall|c: int, k: int|
        0 <= c < nc && post.decls@[c].kind == Kind::Append && 0 <= k < ni
        && step_index(k, q.n as int, spec_upper_c(q, post.decls@[c].ahead as nat), b) implies
        #[trigger] q.tab@[c]@[k] == Cell::Own
    by {
        assert(spec_upper_c(q, post.decls@[c].ahead as nat) == n);
        assert(spec_upper_c(p, pre.decls@[c].ahead as nat) >= n);
        assert(step_index(k, n, spec_upper_c(p, pre.decls@[c].ahead as nat), b));
        assert(p.tab@[c]@[k] == Cell::Own);
        assert(q.tab@[c]@[k] == fault_cell(pre, p, c, k));
    };
    assert(step_body(post.decls@, post.num_indices, post.block_size, post.max_len, q));

    // `content_inv`: what the request keeps is what the device computed over its record.
    lemma_dev_prefix(p, pre.decls@, pre.num_indices, pre.block_size, pre.max_len);
    assert forall|c: int, i: int|
        0 <= c < nc
        && post.decls@[c].kind == Kind::Append
        && 0 <= i < spec_dev_n(q)
        && #[trigger] q.tab@[c]@[block_of(i, b)] == Cell::Own implies
        q.pval@[c][block_of(i, b)][slot_of(i, b)] == Some(pos_content(
            post.ver as nat,
            c as nat,
            post.decls@[c].by_content,
            post.decls@[c].after as nat,
            spec_dev_rec(q),
            i,
        ))
    by {
        lemma_block_of(i, b, ni);
        let k = block_of(i, b);
        let j = slot_of(i, b);
        assert(q.tab@[c]@[k] == fault_cell(pre, p, c, k));
        assert(!fault_past(pre, p, c, k));
        assert(q.pval@[c][k][j] == if k * b + j >= n { None } else { p.pval@[c][k][j] });
        assert(p.tab@[c]@[block_of(i, b)] == Cell::Own);
        assert(pre.decl_ok(pre.decls@[c]));
        lemma_pos_content_prefix(
            pre.ver as nat,
            c as nat,
            pre.decls@[c].by_content,
            pre.decls@[c].after as nat,
            spec_dev_rec(p),
            p.rec@,
            i,
        );
    };
    assert forall|c: int, k: int|
        0 <= c < nc && post.decls@[c].kind == Kind::Append && 0 <= k < ni implies
        match #[trigger] q.tab@[c]@[k] {
            Cell::Shared(d) => d.0@ == spec_block_digest(
                post.ver as nat,
                c as nat,
                post.decls@[c].by_content,
                post.decls@[c].after as nat,
                q.salt@,
                q.rec@, q.inputs@,
                k,
                post.block_size as nat,
            ),
            _ => true,
        }
    by {
        assert(q.tab@[c]@[k] == fault_cell(pre, p, c, k));
        let _ = p.tab@[c]@[k];
    };
    assert forall|c: int| 0 <= c < nc && post.decls@[c].kind == Kind::Overwrite implies
        #[trigger] q.lval@[c] == Some(state_at(post.ver as nat, c as nat, spec_dev_rec(q), spec_dev_n(q)))
    by {
        // A kept request with an overwritten context has no step that ran.
        assert(pre.has_overwritten_spec());
        assert(spec_ran_count(p.steps@) == 0);
        assert(p.lval@[c] == Some(state_at(pre.ver as nat, c as nat, spec_dev_rec(p), spec_dev_n(p))));
    };
    assert(content_body(post.decls@, post.num_indices, post.block_size, post.ver, q));

    // `retained_inv`: the blocks of the committed positions are kept.
    assert forall|c: int, i: int|
        0 <= c < nc
        && post.decls@[c].kind == Kind::Append
        && 0 <= i < q.n as int
        && reads_pos(post.decls@[c].window as nat, q.n as nat, i as nat) implies
        #[trigger] q.tab@[c]@[block_of(i, b)] != Cell::Empty
    by {
        lemma_block_of(i, b, ni);
        let k = block_of(i, b);
        assert(q.tab@[c]@[k] == fault_cell(pre, p, c, k));
        assert(!fault_past(pre, p, c, k));
        assert(p.tab@[c]@[block_of(i, b)] != Cell::Empty);
    };
    assert(retained_body(post.decls@, post.block_size, q));
}

/// Fault preserves the invariant, and it costs a running request only its own positions unless
/// a step that ran overwrote a value in place (C8); no record changes (C11).
proof fn lemma_fault_preserves(pre: Contexts, post: Contexts, group: usize)
    requires
        pre.state_wf(),
        spec_fault(pre, post, group),
    ensures
        post.state_wf(),
        spec_fault_keeps(pre, post),
        spec_recorded(pre, post),
{
    lemma_fault_spec(pre, post, group);
    // A request the fault keeps running keeps its snapshots: it drops appended cells alone.
    assert forall|r: int| 0 <= r < post.reqs@.len() && (#[trigger] post.reqs@[r]).state == RequestState::Running implies {
        &&& r < pre.reqs@.len()
        &&& spec_snaps_kept(pre.decls@, pre.num_indices as int, pre.reqs@[r], post.reqs@[r])
    } by {
        let p = pre.reqs@[r];
        let q = post.reqs@[r];
        assert(fault_req(pre, p, q, group));
        assert(q.rec@.subrange(0, p.rec@.len() as int) =~= p.rec@);
        if fault_hit(p, group) && !fault_invalid(pre, p) {
            assert(fault_kept_req(pre, p, q));
        }
    };
    lemma_snap_frame(pre, post);
    lemma_has_same(pre, post);
    lemma_shared_same_inv(pre, post);
    lemma_req_inv(pre);
    lemma_req_inv(post);
    lemma_step_inv(pre);
    lemma_step_inv(post);
    lemma_content_inv(pre);
    lemma_content_inv(post);
    lemma_retained_inv(pre);
    lemma_retained_inv(post);

    assert forall|r: int| 0 <= r < post.reqs@.len() implies {
        &&& config_body(post, #[trigger] post.reqs@[r])
        &&& req_body(post, post.reqs@[r])
        &&& post.reqs@[r].state == RequestState::Running ==> {
            &&& step_body(post.decls@, post.num_indices, post.block_size, post.max_len, post.reqs@[r])
            &&& content_body(post.decls@, post.num_indices, post.block_size, post.ver, post.reqs@[r])
            &&& retained_body(post.decls@, post.block_size, post.reqs@[r])
        }
    } by {
        let p = pre.reqs@[r];
        let q = post.reqs@[r];
        assert(fault_req(pre, p, q, group));
        assert(config_body(pre, p));
        assert(req_body(pre, p));
        if fault_hit(p, group) && !fault_invalid(pre, p) {
            lemma_fault_kept(pre, post, r);
        }
    };

    lemma_config_wf(pre, post);

    assert forall|r: int|
        0 <= r < pre.reqs@.len() && r < post.reqs@.len()
        && (#[trigger] pre.reqs@[r]).state == RequestState::Running
        && (spec_ran_count(pre.reqs@[r].steps@) == 0 || !pre.has_overwritten_spec()) implies
        post.reqs@[r].state == RequestState::Running && post.reqs@[r].n == pre.reqs@[r].n
    by {
        assert(fault_req(pre, pre.reqs@[r], post.reqs@[r], group));
    };
    assert forall|r: int|
        0 <= r < pre.reqs@.len() && r < post.reqs@.len()
        && (#[trigger] pre.reqs@[r]).state != RequestState::Free
        && post.reqs@[r].state != RequestState::Free implies {
        &&& post.reqs@[r].rec@.len() >= pre.reqs@[r].rec@.len()
        &&& post.reqs@[r].rec@.subrange(0, pre.reqs@[r].rec@.len() as int) =~= pre.reqs@[r].rec@
    } by {
        assert(fault_req(pre, pre.reqs@[r], post.reqs@[r], group));
        assert(post.reqs@[r].rec@ == pre.reqs@[r].rec@);
    };
}


impl Contexts {
    // -----------------------------------------------------------------------
    // Fault
    // -----------------------------------------------------------------------

    /// `Input::Fault { group }`: every step in flight on `group` is lost (a function trapped in
    /// it, or a rank of the group was lost). When some context is overwritten in place, a
    /// request of the group with a lost step that ran has lost the value that step settled: it
    /// starts again and releases every cell. Every other request of the group that lost steps
    /// keeps running at its committed positions and releases the appended blocks at or past
    /// them; a request of another group is untouched. Emits `FaultRecovered` listing both and
    /// every `(request, context, index)` cell released, or `Rejected` when no step is in flight
    /// on the group. Accepted whenever it is enabled.
    pub(crate) fn fault(&mut self, group: usize)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            spec_fault(*old(self), *final(self), group) || spec_stutter(*old(self), *final(self)),
            spec_fault_enabled(*old(self), group) ==> spec_fault(*old(self), *final(self), group),
    {
        let overwritten = self.fault_overwritten();
        let ghost pre = *self;
        let nr = self.reqs.len();
        let mut reset: Vec<usize> = Vec::new();
        let mut kept: Vec<usize> = Vec::new();
        let mut released: Vec<(usize, usize, usize)> = Vec::new();

        let mut r: usize = 0;
        while r < nr
            invariant
                pre.wf(),
                fault_frame(pre, *self),
                nr == pre.reqs@.len(),
                0 <= r <= nr,
                overwritten == pre.has_overwritten_spec(),
                forall|rr: int| 0 <= rr < r ==> fault_req(pre, pre.reqs@[rr], #[trigger] self.reqs@[rr], group),
                forall|rr: int| 0 <= rr < r ==> (#[trigger] self.reqs@[rr]).digests == pre.reqs@[rr].digests,
                forall|rr: int| r <= rr < nr ==> #[trigger] self.reqs@[rr] == pre.reqs@[rr],
                (reset@.len() == 0 && kept@.len() == 0) <==>
                    forall|rr: int| 0 <= rr < r ==> !fault_hit(#[trigger] pre.reqs@[rr], group),
                (reset@.len() == 0 && kept@.len() == 0) ==> *self == pre,
                (reset@.len() > 0 || kept@.len() > 0) ==>
                    exists|rr: int| 0 <= rr < r && fault_hit(#[trigger] pre.reqs@[rr], group),
            decreases nr - r,
        {
            let lost = matches!(self.reqs[r].state, RequestState::Running) && self.reqs[r].steps.len() > 0
                && self.reqs[r].group == group;
            if lost {
                proof {
                    lemma_fault_ran(pre, r as int);
                }
                // Only a step that ran can have settled an overwritten value; steps run in order.
                if overwritten && self.reqs[r].steps[0].forwarded {
                    self.fault_reset_request(r, &mut released, Ghost(pre));
                    reset.push(r);
                } else {
                    self.fault_keep_request(r, &mut released, Ghost(pre));
                    kept.push(r);
                }
            }
            r = r + 1;
        }

        if reset.is_empty() && kept.is_empty() {
            self.emit(Output::Rejected { reason: "fault: no step in flight on the group" });
            return;
        }

        proof {
            assert forall|g: int| 0 <= g < pre.shared@.len() implies #[trigger] spec_group_same(pre, *self, g) by {};
            assert(fault_post(pre, *self, group));
            lemma_fault_spec(pre, *self, group);
            lemma_fault_preserves(pre, *self, group);
            lemma_id_index_frame(pre, *self);
            assert forall|rr: int| 0 <= rr < self.reqs@.len() && (#[trigger] self.reqs@[rr]).digests.is_some() implies {
                &&& rr < pre.reqs@.len()
                &&& self.reqs@[rr].digests == pre.reqs@[rr].digests
                &&& self.reqs@[rr].state == pre.reqs@[rr].state
                &&& self.reqs@[rr].salt@ == pre.reqs@[rr].salt@
                &&& self.reqs@[rr].rec@ == pre.reqs@[rr].rec@
                &&& self.reqs@[rr].inputs@ == pre.reqs@[rr].inputs@
            } by {
                assert(fault_req(pre, pre.reqs@[rr], self.reqs@[rr], group));
                if fault_hit(pre.reqs@[rr], group) {
                    assert(pre.reqs@[rr].digests.is_none()) by {
                        reveal(Contexts::digests_inv);
                        assert(pre.reqs@[rr].state == RequestState::Running);
                    };
                }
            };
            lemma_digests_frame(pre, *self);
            lemma_tail_count_same_shared(pre, *self);
            assert forall|i: int| 0 <= i < pre.reqs@.len() && (#[trigger] pre.reqs@[i]).state != RequestState::Free implies
                self.reqs@[i].state != RequestState::Free
            by {
                assert(fault_req(pre, pre.reqs@[i], self.reqs@[i], group));
            };
            lemma_free_hint_frame(pre, *self);
        }
        let ghost mid = *self;
        self.emit(Output::FaultRecovered { reset, kept, released });
        proof {
            lemma_fault_stutter(pre, mid, *self, group);
        }
    }

    /// Whether some declared context is overwritten in place (`Overwritten # {}`).
    pub(super) fn fault_overwritten(&self) -> (res: bool)
        ensures
            res == self.has_overwritten_spec(),
    {
        let nc = self.decls.len();
        let mut c: usize = 0;
        while c < nc
            invariant
                0 <= c <= nc,
                nc == self.decls@.len(),
                forall|c2: int| 0 <= c2 < c ==> self.decls@[c2].kind != Kind::Overwrite,
            decreases nc - c,
        {
            if matches!(self.decls[c].kind, Kind::Overwrite) {
                return true;
            }
            c = c + 1;
        }
        false
    }

    /// Restarts lost request `r`: it waits with its record and releases every cell, each added
    /// to `released` as `(r, context, index)`.
    fn fault_reset_request(
        &mut self,
        r: usize,
        released: &mut Vec<(usize, usize, usize)>,
        Ghost(pre): Ghost<Contexts>,
    )
        requires
            pre.wf(),
            fault_frame(pre, *old(self)),
            (r as int) < pre.reqs@.len(),
            old(self).reqs@[r as int] == pre.reqs@[r as int],
            pre.reqs@[r as int].state == RequestState::Running,
        ensures
            fault_frame(pre, *final(self)),
            forall|rr: int| 0 <= rr < pre.reqs@.len() && rr != r as int ==>
                #[trigger] final(self).reqs@[rr] == old(self).reqs@[rr],
            final(self).reqs@[r as int].digests == old(self).reqs@[r as int].digests,
            fault_reset_req(pre, pre.reqs@[r as int], final(self).reqs@[r as int]),
    {
        proof {
            lemma_wf_active_bounds(pre, r as int);
        }
        let cells = self.release_cells(r);
        let ghost after_rel = *self;
        self.reqs[r].state = RequestState::Waiting;
        self.reqs[r].n = 0;
        self.reqs[r].steps.clear();
        proof {
            assert forall|rr: int, c: int, k: int|
                0 <= rr < self.reqs@.len()
                && self.reqs@[rr].state == RequestState::Running
                && 0 <= c < self.decls@.len()
                && 0 <= k < self.num_indices as int implies
                match #[trigger] self.reqs@[rr].tab@[c]@[k] {
                    Cell::Shared(d) => after_rel.cell_holds_shared(self.reqs@[rr].group as int, d, rr, c, k),
                    _ => true,
                }
            by {
                assert(rr != r as int);
                assert(self.reqs@[rr] == after_rel.reqs@[rr]);
            };
            assert forall|gg: int, d: Key, rr: int, c: int, k: int|
                #[trigger] after_rel.cell_holds_shared(gg, d, rr, c, k) implies self.cell_holds_shared(gg, d, rr, c, k)
            by {
                if rr == r as int {
                    assert(after_rel.reqs@[r as int].tab@[c]@[k] == Cell::Empty);
                } else {
                    assert(self.reqs@[rr] == after_rel.reqs@[rr]);
                }
            };
            lemma_held_inv_frame(after_rel, *self);
            assert forall|rr: int|
                0 <= rr < self.reqs@.len() && (#[trigger] self.reqs@[rr]).state == RequestState::Running
            implies {
                &&& rr < old(self).reqs@.len()
                &&& old(self).reqs@[rr].state == RequestState::Running
                &&& self.reqs@[rr].snap_slot@ == old(self).reqs@[rr].snap_slot@
                &&& forall|c: int, k: int|
                    0 <= c < self.decls@.len()
                    && self.decls@[c].kind == Kind::Overwrite
                    && 0 <= k < self.num_indices as int
                    ==> (#[trigger] self.reqs@[rr].tab@[c]@[k]) == old(self).reqs@[rr].tab@[c]@[k]
            } by {
                assert(rr != r as int);
                assert(self.reqs@[rr] == after_rel.reqs@[rr]);
                assert(after_rel.reqs@[rr] == old(self).reqs@[rr]);
            };
            lemma_snap_slot_frame(*old(self), *self);
        }

        let mut i: usize = 0;
        while i < cells.len()
            invariant
                0 <= i <= cells@.len(),
            decreases cells@.len() - i,
        {
            let (c, k) = cells[i];
            released.push((r, c, k));
            i = i + 1;
        }
    }

    /// Keeps lost request `r` at its committed positions: its steps go, the appended blocks at
    /// or past its committed positions are released (each added to `released` as
    /// `(r, context, index)`), and its private slots past them are cleared.
    fn fault_keep_request(
        &mut self,
        r: usize,
        released: &mut Vec<(usize, usize, usize)>,
        Ghost(pre): Ghost<Contexts>,
    )
        requires
            pre.state_wf(),
            fault_frame(pre, *old(self)),
            (r as int) < pre.reqs@.len(),
            old(self).reqs@[r as int] == pre.reqs@[r as int],
            fault_lost(pre.reqs@[r as int]),
        ensures
            fault_frame(pre, *final(self)),
            forall|rr: int| 0 <= rr < pre.reqs@.len() && rr != r as int ==>
                #[trigger] final(self).reqs@[rr] == old(self).reqs@[rr],
            final(self).reqs@[r as int].digests == old(self).reqs@[r as int].digests,
            fault_kept_req(pre, pre.reqs@[r as int], final(self).reqs@[r as int]),
    {
        let ghost p = pre.reqs@[r as int];
        proof {
            lemma_req_inv(pre);
            assert(req_body(pre, p));
            assert(pre.decls@.len() == p.tab@.len());
        }
        let b = self.block_size;
        let nc = self.decls.len();
        let ni = self.num_indices;
        let n = self.reqs[r].n;

        // The lost steps reserved each appended context through `Upper(r)` and its `ahead`:
        // the request holds no private block from there on.
        let upper = upper_through(&self.reqs[r], self.reqs[r].steps.len());
        proof {
            assert(p.steps@.subrange(0, p.steps@.len() as int) =~= p.steps@);
        }
        let ghost before_steps = *self;
        self.reqs[r].steps.clear();
        proof {
            assert forall|rr: int, c: int, k: int|
                0 <= rr < self.reqs@.len()
                && self.reqs@[rr].state == RequestState::Running
                && 0 <= c < self.decls@.len()
                && 0 <= k < self.num_indices as int implies
                match #[trigger] self.reqs@[rr].tab@[c]@[k] {
                    Cell::Shared(d) => before_steps.cell_holds_shared(self.reqs@[rr].group as int, d, rr, c, k),
                    _ => true,
                }
            by {
                if rr != r as int {
                    assert(self.reqs@[rr] == before_steps.reqs@[rr]);
                } else {
                    assert(self.reqs@[rr].tab@ == before_steps.reqs@[rr].tab@);
                }
            };
            assert forall|gg: int, d: Key, rr: int, c: int, k: int|
                #[trigger] before_steps.cell_holds_shared(gg, d, rr, c, k) implies self.cell_holds_shared(gg, d, rr, c, k)
            by {
                if rr != r as int {
                    assert(self.reqs@[rr] == before_steps.reqs@[rr]);
                } else {
                    assert(self.reqs@[rr].tab@ == before_steps.reqs@[rr].tab@);
                }
            };
            lemma_held_inv_frame(before_steps, *self);
            assert forall|rr: int|
                0 <= rr < self.reqs@.len() && (#[trigger] self.reqs@[rr]).state == RequestState::Running
            implies {
                &&& rr < before_steps.reqs@.len()
                &&& before_steps.reqs@[rr].state == RequestState::Running
                &&& self.reqs@[rr].snap_slot@ == before_steps.reqs@[rr].snap_slot@
                &&& forall|c: int, k: int|
                    0 <= c < self.decls@.len()
                    && self.decls@[c].kind == Kind::Overwrite
                    && 0 <= k < self.num_indices as int
                    ==> (#[trigger] self.reqs@[rr].tab@[c]@[k]) == before_steps.reqs@[rr].tab@[c]@[k]
            } by {
                if rr != r as int {
                    assert(self.reqs@[rr] == before_steps.reqs@[rr]);
                } else {
                    assert(self.reqs@[rr].tab@ == before_steps.reqs@[rr].tab@);
                    assert(self.reqs@[rr].snap_slot@ == before_steps.reqs@[rr].snap_slot@);
                }
            };
            lemma_snap_slot_frame(before_steps, *self);
        }

        let mut c: usize = 0;
        while c < nc
            invariant
                pre.state_wf(),
                req_body(pre, p),
                fault_frame(pre, *self),
                (r as int) < pre.reqs@.len(),
                p == pre.reqs@[r as int],
                fault_lost(p),
                b == pre.block_size,
                nc == pre.decls@.len(),
                ni == pre.num_indices,
                n == p.n,
                upper as int == spec_upper(p),
                0 <= c <= nc,
                forall|rr: int| 0 <= rr < pre.reqs@.len() && rr != r as int ==>
                    #[trigger] self.reqs@[rr] == old(self).reqs@[rr],
                fault_keep_upto(pre, p, self.reqs@[r as int], c as int, 0),
            decreases nc - c,
        {
            if matches!(self.decls[c].kind, Kind::Append) {
                proof {
                    assert(pre.decl_ok(pre.decls@[c as int]));
                    lemma_below(0, n as int, b as int);
                }
                let reach = upper + self.decls[c].ahead;

                // Blocks below `n / b` hold committed positions only: they stay.
                let mut k: usize = n / b;
                let mut pos: usize = n - n % b;
                proof {
                    assert forall|k2: int| 0 <= k2 < k as int implies !fault_past(pre, p, c as int, k2) by {
                        lemma_below(k2, n as int, b as int);
                    };
                }
                while k < ni && pos < reach
                    invariant
                        req_body(pre, p),
                        fault_frame(pre, *self),
                        (r as int) < pre.reqs@.len(),
                        p == pre.reqs@[r as int],
                        fault_lost(p),
                        b == pre.block_size,
                        b >= 1,
                        nc == pre.decls@.len(),
                        ni == pre.num_indices,
                        n == p.n,
                        0 <= c < nc,
                        pre.decls@[c as int].kind == Kind::Append,
                        reach as int == spec_upper_c(p, pre.decls@[c as int].ahead as nat),
                        (reach as int) + (b as int) <= usize::MAX as int,
                        pos as int == (k as int) * (b as int),
                        forall|rr: int| 0 <= rr < pre.reqs@.len() && rr != r as int ==>
                            #[trigger] self.reqs@[rr] == old(self).reqs@[rr],
                        fault_keep_upto(pre, p, self.reqs@[r as int], c as int, k as int),
                    decreases ni - k,
                {
                    let ghost before = self.reqs@[r as int];
                    let ghost before_state = *self;
                    if pos >= n && matches!(self.reqs[r].tab[c][k], Cell::Own) {
                        self.reqs[r].tab[c].set(k, Cell::Empty);
                        released.push((r, c, k));
                        proof {
                            assert forall|rr: int, c2: int, k2: int|
                                0 <= rr < self.reqs@.len()
                                && self.reqs@[rr].state == RequestState::Running
                                && 0 <= c2 < self.decls@.len()
                                && 0 <= k2 < self.num_indices as int implies
                                match #[trigger] self.reqs@[rr].tab@[c2]@[k2] {
                                    Cell::Shared(d) => before_state.cell_holds_shared(self.reqs@[rr].group as int, d, rr, c2, k2),
                                    _ => true,
                                }
                            by {
                                if rr != r as int {
                                    assert(self.reqs@[rr] == before_state.reqs@[rr]);
                                } else if c2 != c as int || k2 != k as int {
                                    assert(self.reqs@[rr].tab@[c2]@[k2] == before_state.reqs@[rr].tab@[c2]@[k2]);
                                }
                            };
                            assert forall|gg: int, d: Key, rr: int, c2: int, k2: int|
                                #[trigger] before_state.cell_holds_shared(gg, d, rr, c2, k2) implies self.cell_holds_shared(gg, d, rr, c2, k2)
                            by {
                                if rr != r as int {
                                    assert(self.reqs@[rr] == before_state.reqs@[rr]);
                                } else if c2 == c as int && k2 == k as int {
                                    assert(before_state.reqs@[rr].tab@[c2]@[k2] == Cell::Own);
                                } else {
                                    assert(self.reqs@[rr].tab@[c2]@[k2] == before_state.reqs@[rr].tab@[c2]@[k2]);
                                }
                            };
                            lemma_held_inv_frame(before_state, *self);
                            assert forall|rr: int|
                                0 <= rr < self.reqs@.len() && (#[trigger] self.reqs@[rr]).state == RequestState::Running
                            implies {
                                &&& rr < before_state.reqs@.len()
                                &&& before_state.reqs@[rr].state == RequestState::Running
                                &&& self.reqs@[rr].snap_slot@ == before_state.reqs@[rr].snap_slot@
                                &&& forall|c2: int, k2: int|
                                    0 <= c2 < self.decls@.len()
                                    && self.decls@[c2].kind == Kind::Overwrite
                                    && 0 <= k2 < self.num_indices as int
                                    ==> (#[trigger] self.reqs@[rr].tab@[c2]@[k2]) == before_state.reqs@[rr].tab@[c2]@[k2]
                            } by {
                                if rr != r as int {
                                    assert(self.reqs@[rr] == before_state.reqs@[rr]);
                                } else {
                                    assert(self.reqs@[rr].snap_slot@ == before_state.reqs@[rr].snap_slot@);
                                    assert forall|c2: int, k2: int|
                                        0 <= c2 < self.decls@.len()
                                        && self.decls@[c2].kind == Kind::Overwrite
                                        && 0 <= k2 < self.num_indices as int
                                    implies (#[trigger] self.reqs@[rr].tab@[c2]@[k2]) == before_state.reqs@[rr].tab@[c2]@[k2] by {
                                        assert(c2 != c as int);
                                        assert(self.reqs@[rr].tab@[c2]@[k2] == before_state.reqs@[rr].tab@[c2]@[k2]);
                                    };
                                }
                            };
                            lemma_snap_slot_frame(before_state, *self);
                        }
                    }
                    proof {
                        // A block at or past the committed positions holds no shared block.
                        lemma_below(k as int, n as int, b as int);
                        let cell = p.tab@[c as int]@[k as int];
                        assert(before.tab@[c as int]@[k as int] == cell);
                        if pos >= n {
                            assert(!(cell is Shared));
                        }
                    }
                    k = k + 1;
                    pos = pos + b;
                }

                // Past the reach the request held no block of the context.
                proof {
                    let q = self.reqs@[r as int];
                    assert forall|k2: int| k as int <= k2 < ni as int implies
                        fault_cell(pre, p, c as int, k2) == p.tab@[c as int]@[k2]
                    by {
                        if fault_past(pre, p, c as int, k2) {
                            lemma_block_order(k as int, k2, b as int);
                            lemma_below(k2, n as int, b as int);
                            let cell = p.tab@[c as int]@[k2];
                            assert(!(cell is Shared));
                            assert(cell != Cell::Own);
                        }
                    };
                    assert(fault_keep_upto(pre, p, q, c as int + 1, 0));
                }
            }
            c = c + 1;
        }

        let ghost before_pval = *self;
        self.reqs[r].pval = Ghost(fault_pval(pre, p));
        proof {
            assert forall|rr: int, c2: int, k2: int|
                0 <= rr < self.reqs@.len()
                && self.reqs@[rr].state == RequestState::Running
                && 0 <= c2 < self.decls@.len()
                && 0 <= k2 < self.num_indices as int implies
                match #[trigger] self.reqs@[rr].tab@[c2]@[k2] {
                    Cell::Shared(d) => before_pval.cell_holds_shared(self.reqs@[rr].group as int, d, rr, c2, k2),
                    _ => true,
                }
            by {
                if rr != r as int {
                    assert(self.reqs@[rr] == before_pval.reqs@[rr]);
                } else {
                    assert(self.reqs@[rr].tab@ == before_pval.reqs@[rr].tab@);
                }
            };
            assert forall|gg: int, d: Key, rr: int, c2: int, k2: int|
                #[trigger] before_pval.cell_holds_shared(gg, d, rr, c2, k2) implies self.cell_holds_shared(gg, d, rr, c2, k2)
            by {
                if rr != r as int {
                    assert(self.reqs@[rr] == before_pval.reqs@[rr]);
                } else {
                    assert(self.reqs@[rr].tab@ == before_pval.reqs@[rr].tab@);
                }
            };
            lemma_held_inv_frame(before_pval, *self);
            assert forall|rr: int|
                0 <= rr < self.reqs@.len() && (#[trigger] self.reqs@[rr]).state == RequestState::Running
            implies {
                &&& rr < before_pval.reqs@.len()
                &&& before_pval.reqs@[rr].state == RequestState::Running
                &&& self.reqs@[rr].snap_slot@ == before_pval.reqs@[rr].snap_slot@
                &&& forall|c2: int, k2: int|
                    0 <= c2 < self.decls@.len()
                    && self.decls@[c2].kind == Kind::Overwrite
                    && 0 <= k2 < self.num_indices as int
                    ==> (#[trigger] self.reqs@[rr].tab@[c2]@[k2]) == before_pval.reqs@[rr].tab@[c2]@[k2]
            } by {
                if rr != r as int {
                    assert(self.reqs@[rr] == before_pval.reqs@[rr]);
                } else {
                    assert(self.reqs@[rr].tab@ == before_pval.reqs@[rr].tab@);
                    assert(self.reqs@[rr].snap_slot@ == before_pval.reqs@[rr].snap_slot@);
                }
            };
            lemma_snap_slot_frame(before_pval, *self);
        }

        proof {
            let q = self.reqs@[r as int];
            assert forall|c2: int, k2: int| 0 <= c2 < nc as int && 0 <= k2 < ni as int implies
                (#[trigger] q.pval@[c2][k2]).len() == b as int
            by {};
        }
    }

}

} // verus!

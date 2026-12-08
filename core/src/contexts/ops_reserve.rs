//! Reservations: `Pick`, `Placed`, `Short`, `Withdraw`.
//!
//! `pick` queues a step of a running request and reserves its positions: the `bound` positions
//! past `Upper(r)` and, in each appended context, the context's `ahead` past them. Every empty
//! cell of a block holding one of those positions becomes private; the buffer pool is asked to
//! place their pages (`Output::Picked`). `placed` records the pool's answer for the oldest
//! reservation it was asked to place. `short` (the pool could not place what it was asked) and
//! `withdraw` (the schedule takes the newest step back) drop steps that have not run and release
//! every private block past the reservation of the steps that stay.
//!
//! Each operation touches only the cells it can change: `pick` the blocks from the one holding
//! `Upper(r)` to the end of the new reservation, `short`/`withdraw` the blocks from the one
//! holding the new reservation end to the end of the old one.

use vstd::prelude::*;

#[cfg(verus_keep_ghost)]
use super::keys::spec_block_digest;
use super::ops_basic::vacant_request;
#[cfg(verus_keep_ghost)]
use super::safety::*;
#[cfg(verus_keep_ghost)]
use super::spec::*;
use super::types::*;

verus! {

// ---------------------------------------------------------------------------
// The invariant, one request at a time
// ---------------------------------------------------------------------------

/// `Contexts::req_inv` for one request `req` of `s`.
spec fn req_body(s: Contexts, req: Request) -> bool {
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

/// What `Contexts::step_inv` states of step `j` of the running request `req` of `s`.
spec fn step_entry(s: Contexts, req: Request, j: int) -> bool {
    let st = req.steps@[j];
    let prev_rec = spec_prev_record(req, j);
    &&& 1 <= st.bound <= s.max_len
    &&& !st.placed ==> st.bound <= st.asked && st.asked <= s.max_len
    &&& st.forwarded ==> st.placed
    &&& !st.forwarded ==> st.out@.len() == 0
    &&& st.forwarded ==> {
        &&& st.base as int == spec_prev_n(req, j)
        &&& st.top as int == st.base as int + st.bound as int
        &&& st.base < st.committed_pos
        &&& st.committed_pos <= st.top
        &&& st.inputs@.len() == st.top as int + 1
        &&& st.record@ =~= prev_rec + st.out@
        &&& (st.committed_pos as int) < st.record@.len()
        &&& st.record@.subrange(0, st.committed_pos as int) =~= st.inputs@.subrange(0, st.committed_pos as int)
    }
}

/// `Contexts::step_inv` for one running request `req` of `s`.
spec fn step_body(s: Contexts, req: Request) -> bool {
    let b = s.block_size as int;
    &&& forall|c: int, k: int|
        0 <= c < s.decls@.len()
        && s.decls@[c].kind == Kind::Append
        && 0 <= k < s.num_indices as int
        && step_index(k, req.n as int, spec_upper_c(req, s.decls@[c].ahead as nat), b) ==>
        #[trigger] req.tab@[c]@[k] == Cell::Own
    &&& forall|i: int, j: int|
        0 <= j < i < req.steps@.len() && req.steps@[i].forwarded ==> req.steps@[j].forwarded
    &&& forall|i: int, j: int|
        0 <= j < i < req.steps@.len() && req.steps@[i].placed ==> req.steps@[j].placed
    &&& forall|j: int| #![trigger req.steps@[j]] 0 <= j < req.steps@.len() ==> step_entry(s, req, j)
}

/// `Contexts::content_inv` for one running request `req` of `s`.
spec fn content_body(s: Contexts, req: Request) -> bool {
    let dn = spec_dev_n(req);
    let drec = spec_dev_rec(req);
    let b = s.block_size as int;
    &&& forall|c: int, i: int|
        0 <= c < s.decls@.len()
        && s.decls@[c].kind == Kind::Append
        && 0 <= i < dn
        && #[trigger] req.tab@[c]@[block_of(i, b)] == Cell::Own ==>
        req.pval@[c][block_of(i, b)][slot_of(i, b)] == Some(pos_content(
            s.ver as nat,
            c as nat,
            s.decls@[c].by_content,
            s.decls@[c].after as nat,
            drec,
            i,
        ))
    &&& forall|c: int, k: int|
        0 <= c < s.decls@.len()
        && s.decls@[c].kind == Kind::Append
        && 0 <= k < s.num_indices as int ==>
        match #[trigger] req.tab@[c]@[k] {
            Cell::Shared(d) => d.0@ == spec_block_digest(
                s.ver as nat,
                c as nat,
                s.decls@[c].by_content,
                s.decls@[c].after as nat,
                req.salt@,
                req.rec@, req.inputs@,
                k,
                s.block_size as nat,
            ),
            _ => true,
        }
    &&& forall|c: int|
        0 <= c < s.decls@.len() && s.decls@[c].kind == Kind::Overwrite ==>
        #[trigger] req.lval@[c] == Some(state_at(s.ver as nat, c as nat, drec, dn))
}

/// `Contexts::retained_inv` for one running request `req` of `s`.
spec fn retained_body(s: Contexts, req: Request) -> bool {
    forall|c: int, i: int|
        0 <= c < s.decls@.len()
        && s.decls@[c].kind == Kind::Append
        && 0 <= i < req.n as int
        && reads_pos(s.decls@[c].window as nat, req.n as nat, i as nat) ==>
        #[trigger] req.tab@[c]@[block_of(i, s.block_size as int)] != Cell::Empty
}

proof fn lemma_req_inv(s: Contexts)
    ensures
        s.req_inv() <==> forall|r: int| 0 <= r < s.reqs@.len() ==> req_body(s, #[trigger] s.reqs@[r]),
{
}

proof fn lemma_step_inv(s: Contexts)
    ensures
        s.step_inv() <==> forall|r: int|
            0 <= r < s.reqs@.len() && (#[trigger] s.reqs@[r]).state == RequestState::Running ==>
            step_body(s, s.reqs@[r]),
{
    reveal(Contexts::step_inv);
}

proof fn lemma_content_inv(s: Contexts)
    ensures
        s.content_inv() <==> forall|r: int|
            0 <= r < s.reqs@.len() && (#[trigger] s.reqs@[r]).state == RequestState::Running ==>
            content_body(s, s.reqs@[r]),
{
    reveal(Contexts::content_inv);
}

proof fn lemma_retained_inv(s: Contexts)
    ensures
        s.retained_inv() <==> forall|r: int|
            0 <= r < s.reqs@.len() && (#[trigger] s.reqs@[r]).state == RequestState::Running ==>
            retained_body(s, s.reqs@[r]),
{
    reveal(Contexts::retained_inv);
}

/// `post` differs from `pre` in running request `r` alone (the frame every reservation keeps).
spec fn reserve_frame(pre: Contexts, post: Contexts, r: int) -> bool {
    &&& spec_same_config(pre, post)
    &&& post.ver == pre.ver
    &&& post.ever@ == pre.ever@
    &&& post.pubs@ == pre.pubs@
    &&& spec_shared_same(pre, post)
    &&& 0 <= r < pre.reqs@.len()
    &&& spec_others_same(pre, post, r)
    &&& pre.reqs@[r].state == RequestState::Running
}

/// The invariant holds of `post` when it differs from `pre` in running request `r` alone, which
/// keeps running at its committed positions with its record, in the layer's shape, and satisfies
/// its part of every invariant. Such a transition also satisfies C7 (`HandoffKeeps`), C8
/// (`FaultKeeps`) and C11 (`Recorded`).
proof fn lemma_reserve_frame(pre: Contexts, post: Contexts, r: int)
    requires
        pre.state_wf(),
        reserve_frame(pre, post, r),
        post.reqs@[r].state == RequestState::Running,
        post.reqs@[r].n == pre.reqs@[r].n,
        spec_same_record(post.reqs@[r], pre.reqs@[r]),
        spec_req_shape(post.reqs@[r], pre.decls@.len() as int, pre.num_indices as int, pre.block_size as nat),
        req_body(post, post.reqs@[r]),
        step_body(post, post.reqs@[r]),
        content_body(post, post.reqs@[r]),
        retained_body(post, post.reqs@[r]),
        forall|c: int, k: int|
            0 <= c < pre.decls@.len() && pre.decls@[c].kind == Kind::Overwrite && 0 <= k < pre.num_indices as int
            ==> #[trigger] post.reqs@[r].tab@[c]@[k] == pre.reqs@[r].tab@[c]@[k],
    ensures
        post.state_wf(),
        spec_handoff_keeps(pre, post),
        spec_fault_keeps(pre, post),
        spec_recorded(pre, post),
{
    // The request keeps its snapshots, its committed positions and its record.
    assert forall|rr: int| 0 <= rr < post.reqs@.len() && (#[trigger] post.reqs@[rr]).state == RequestState::Running implies {
        &&& rr < pre.reqs@.len()
        &&& spec_snaps_kept(pre.decls@, pre.num_indices as int, pre.reqs@[rr], post.reqs@[rr])
    } by {
        if rr != r {
            assert(post.reqs@[rr] == pre.reqs@[rr]);
            assert(pre.reqs@[rr].rec@.subrange(0, pre.reqs@[rr].rec@.len() as int) =~= pre.reqs@[rr].rec@);
        } else {
            assert(post.reqs@[r].rec@.subrange(0, pre.reqs@[r].rec@.len() as int) =~= pre.reqs@[r].rec@);
        }
    };
    lemma_snap_frame(pre, post);
    lemma_shared_same_views(pre, post);
    lemma_req_inv(pre);
    lemma_step_inv(pre);
    lemma_content_inv(pre);
    lemma_retained_inv(pre);
    lemma_req_inv(post);
    lemma_step_inv(post);
    lemma_content_inv(post);
    lemma_retained_inv(post);

    assert forall|c: int| 0 <= c < post.decls@.len() implies post.decl_ok(#[trigger] post.decls@[c]) by {
        assert(pre.decl_ok(pre.decls@[c]));
    };
    assert forall|rr: int| 0 <= rr < post.reqs@.len() implies {
        let req = #[trigger] post.reqs@[rr];
        &&& (req.group as int) < post.shared@.len()
        &&& spec_req_shape(req, post.decls@.len() as int, post.num_indices as int, post.block_size as nat)
        &&& req.state != RequestState::Free ==> {
            &&& req.rec@.len() >= 1
            &&& spec_chain_ok(req, post.block_size as nat)
        }
    } by {
        assert(pre.reqs@[rr] == pre.reqs@[rr]);
        if rr != r {
            assert(post.reqs@[rr] == pre.reqs@[rr]);
        }
    };
    assert(post.config_wf());
    lemma_shared_inv_same(pre, post);

    assert forall|rr: int| 0 <= rr < post.reqs@.len() implies req_body(post, #[trigger] post.reqs@[rr]) by {
        if rr != r {
            assert(post.reqs@[rr] == pre.reqs@[rr]);
            assert(req_body(pre, pre.reqs@[rr]));
        }
    };
    assert forall|rr: int|
        0 <= rr < post.reqs@.len() && (#[trigger] post.reqs@[rr]).state == RequestState::Running implies
        step_body(post, post.reqs@[rr])
    by {
        if rr != r {
            assert(post.reqs@[rr] == pre.reqs@[rr]);
            assert(step_body(pre, pre.reqs@[rr]));
        }
    };
    assert forall|rr: int|
        0 <= rr < post.reqs@.len() && (#[trigger] post.reqs@[rr]).state == RequestState::Running implies
        content_body(post, post.reqs@[rr])
    by {
        if rr != r {
            assert(post.reqs@[rr] == pre.reqs@[rr]);
            assert(content_body(pre, pre.reqs@[rr]));
        }
    };
    assert forall|rr: int|
        0 <= rr < post.reqs@.len() && (#[trigger] post.reqs@[rr]).state == RequestState::Running implies
        retained_body(post, post.reqs@[rr])
    by {
        if rr != r {
            assert(post.reqs@[rr] == pre.reqs@[rr]);
            assert(retained_body(pre, pre.reqs@[rr]));
        }
    };

    assert forall|rr: int| 0 <= rr < pre.reqs@.len() && rr < post.reqs@.len() implies {
        &&& post.reqs@[rr].state == (#[trigger] pre.reqs@[rr]).state
        &&& post.reqs@[rr].n == pre.reqs@[rr].n
        &&& post.reqs@[rr].group == pre.reqs@[rr].group
        &&& post.reqs@[rr].rec@ == pre.reqs@[rr].rec@
    } by {
        if rr != r {
            assert(post.reqs@[rr] == pre.reqs@[rr]);
        }
    };
    assert forall|rr: int| 0 <= rr < pre.reqs@.len() && rr < post.reqs@.len()
        && (#[trigger] pre.reqs@[rr]).state != RequestState::Free
        && post.reqs@[rr].state != RequestState::Free implies {
        &&& post.reqs@[rr].rec@.len() >= pre.reqs@[rr].rec@.len()
        &&& post.reqs@[rr].rec@.subrange(0, pre.reqs@[rr].rec@.len() as int) =~= pre.reqs@[rr].rec@
    } by {
        assert(post.reqs@[rr].rec@ == pre.reqs@[rr].rec@);
    };
}

// ---------------------------------------------------------------------------
// Arithmetic of blocks and steps
// ---------------------------------------------------------------------------

/// Block `n / b` starts at or before position `n`.
proof fn lemma_floor(n: int, b: int)
    requires
        b >= 1,
        n >= 0,
    ensures
        0 <= n / b,
        (n / b) * b <= n,
{
    assert(n == (n / b) * b + n % b && 0 <= n % b && 0 <= n / b) by (nonlinear_arith)
        requires
            b >= 1,
            n >= 0,
    ;
}

/// A block before block `n / b` ends at or before position `n`.
proof fn lemma_before(k: int, n: int, b: int)
    requires
        b >= 1,
        n >= 0,
        0 <= k < n / b,
    ensures
        (k + 1) * b <= n,
        k * b < n,
{
    lemma_floor(n, b);
    assert((k + 1) * b <= (n / b) * b) by (nonlinear_arith)
        requires
            b >= 1,
            k + 1 <= n / b,
    ;
    assert(k * b < (k + 1) * b) by (nonlinear_arith)
        requires
            b >= 1,
    ;
}

/// Block `k2` starts no earlier than block `k`.
proof fn lemma_mul_le(k: int, k2: int, b: int)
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

/// The number of steps that ran is at most the number of steps.
proof fn lemma_ran_count_le(steps: Seq<Step>)
    ensures
        spec_ran_count(steps) <= steps.len(),
    decreases steps.len(),
{
    if steps.len() > 0 {
        lemma_ran_count_le(steps.drop_last());
    }
}

/// The number of steps that ran depends only on which steps ran.
proof fn lemma_ran_count_same(s1: Seq<Step>, s2: Seq<Step>)
    requires
        s1.len() == s2.len(),
        forall|j: int| 0 <= j < s1.len() ==> s1[j].forwarded == s2[j].forwarded,
    ensures
        spec_ran_count(s1) == spec_ran_count(s2),
    decreases s1.len(),
{
    if s1.len() > 0 {
        let d1 = s1.drop_last();
        let d2 = s2.drop_last();
        assert forall|j: int| 0 <= j < d1.len() implies d1[j].forwarded == d2[j].forwarded by {
            assert(d1[j] == s1[j] && d2[j] == s2[j]);
        };
        lemma_ran_count_same(d1, d2);
        assert(s1.last().forwarded == s2.last().forwarded);
    }
}

/// Dropping steps that have not run leaves the steps that ran.
proof fn lemma_ran_count_trim(steps: Seq<Step>, keep: int)
    requires
        0 <= keep <= steps.len(),
        forall|j: int| keep <= j < steps.len() ==> !(#[trigger] steps[j]).forwarded,
    ensures
        spec_ran_count(steps.subrange(0, keep)) == spec_ran_count(steps),
    decreases steps.len(),
{
    if keep < steps.len() {
        let d = steps.drop_last();
        assert(!steps.last().forwarded);
        assert(d.subrange(0, keep) =~= steps.subrange(0, keep));
        assert forall|j: int| keep <= j < d.len() implies !(#[trigger] d[j]).forwarded by {
            assert(d[j] == steps[j]);
        };
        lemma_ran_count_trim(d, keep);
    } else {
        assert(steps.subrange(0, keep) =~= steps);
    }
}

// ---------------------------------------------------------------------------
// Pick
// ---------------------------------------------------------------------------

/// Cell `cell` of block `k` once every empty block holding one of the positions `from .. reach`
/// is private.
spec fn reserve_at(cell: Cell, k: int, b: int, from: int, reach: int) -> Cell {
    if cell == Cell::Empty && step_index(k, from, reach, b) {
        Cell::Own
    } else {
        cell
    }
}

/// Cell `cell` of block `k` of a context declared `d` once a step's positions `from .. top` are
/// reserved (in an appended context through its `ahead` past them).
spec fn reserved_cell(d: ContextDecl, cell: Cell, k: int, b: int, from: int, top: int) -> Cell {
    if d.kind == Kind::Append {
        reserve_at(cell, k, b, from, top + d.ahead as int)
    } else {
        cell
    }
}

/// What `Pick` does to the request's steps: one more step that has not run is queued, so the
/// reservation grows by its bound while the device's progress stays.
proof fn lemma_reserve_steps(pre: Contexts, post: Contexts, r: usize, bound: usize)
    requires
        pre.state_wf(),
        spec_reserve(pre, post, r, bound),
    ensures
        ({
            let p = pre.reqs@[r as int];
            let q = post.reqs@[r as int];
            &&& q.steps@ == p.steps@.push(q.steps@[p.steps@.len() as int])
            &&& spec_upper(q) == spec_upper(p) + bound as int
            &&& spec_dev_n(q) == spec_dev_n(p)
            &&& spec_dev_rec(q) == spec_dev_rec(p)
            &&& p.n as int <= spec_dev_n(p)
            &&& spec_dev_n(p) <= spec_upper(p)
            &&& forall|j: int| 0 <= j <= p.steps@.len() ==>
                spec_prev_record(q, j) == spec_prev_record(p, j) && spec_prev_n(q, j) == spec_prev_n(p, j)
        }),
{
    reveal(spec_reserve);
    let p = pre.reqs@[r as int];
    let q = post.reqs@[r as int];
    let len = p.steps@.len() as int;
    let t = q.steps@[len];
    assert(q.steps@ =~= p.steps@.push(t));
    lemma_sum_bounds_push(p.steps@, t);
    lemma_ran_count_push_unfwd(p.steps@, t);
    lemma_step_chain_of(pre, r as int);

    let m = spec_ran_count(p.steps@) as int;
    if m > 0 {
        assert(q.steps@[m - 1] == p.steps@[m - 1]);
    }
    assert forall|j: int| 0 <= j <= len implies
        spec_prev_record(q, j) == spec_prev_record(p, j) && spec_prev_n(q, j) == spec_prev_n(p, j)
    by {
        if j > 0 {
            assert(q.steps@[j - 1] == p.steps@[j - 1]);
        }
    };
}

/// `Pick` keeps the request's part of `req_inv`: a block it reserves lies past the committed
/// positions and within the new reservation, which reaches past every block reserved before.
proof fn lemma_reserve_req(pre: Contexts, post: Contexts, r: usize, bound: usize)
    requires
        pre.state_wf(),
        spec_reserve(pre, post, r, bound),
    ensures
        req_body(post, post.reqs@[r as int]),
        spec_req_shape(post.reqs@[r as int], pre.decls@.len() as int, pre.num_indices as int, pre.block_size as nat),
{
    reveal(spec_reserve);
    lemma_reserve_steps(pre, post, r, bound);
    lemma_req_inv(pre);
    lemma_shared_same_views(pre, post);
    let p = pre.reqs@[r as int];
    let q = post.reqs@[r as int];
    let b = pre.block_size as int;
    let from = spec_upper(p);
    let top = from + bound as int;
    assert(req_body(pre, p));
    assert(spec_req_shape(p, pre.decls@.len() as int, pre.num_indices as int, pre.block_size as nat));

    assert forall|c: int, k: int| 0 <= c < post.decls@.len() && 0 <= k < post.num_indices as int implies
        match #[trigger] q.tab@[c]@[k] {
            Cell::Empty => true,
            Cell::Own => post.decls@[c].kind == Kind::Append
                && k * b < spec_upper_c(q, post.decls@[c].ahead as nat)
                && spec_filled_cell(post, q, c, k),
            Cell::Shared(d) => post.has(q.group as int, d)
                && (post.decls@[c].kind == Kind::Append ==> {
                    &&& (k + 1) * b <= q.n as int
                    &&& post.decls@[c].window == 0
                        || (k + 1) * b + (post.decls@[c].window as int) > q.n as int
                }),
        }
    by {
        let ahead = pre.decls@[c].ahead as nat;
        assert(spec_upper_c(q, ahead) == top + ahead as int);
        assert(spec_upper_c(p, ahead) <= from + ahead as int);
        assert(p.tab@[c]@[k] == p.tab@[c]@[k]);
    };
    assert forall|c: int, k: int| 0 <= c < post.decls@.len() && 0 <= k < post.num_indices as int
        && #[trigger] q.tab@[c]@[k] != Cell::Own implies q.pval@[c][k] =~= blank_val(post.block_size as nat)
    by {
        assert(p.tab@[c]@[k] == q.tab@[c]@[k]);
    };
}

/// `Pick` keeps the request's part of `step_inv`: C9 holds of the new reservation, since every
/// block past the old one it reaches was empty (a shared appended block holds committed
/// positions only) and is now private; the new step has neither been placed nor run.
proof fn lemma_reserve_step(pre: Contexts, post: Contexts, r: usize, bound: usize)
    requires
        pre.state_wf(),
        spec_reserve(pre, post, r, bound),
    ensures
        step_body(post, post.reqs@[r as int]),
{
    reveal(spec_reserve);
    lemma_reserve_steps(pre, post, r, bound);
    lemma_req_inv(pre);
    lemma_step_inv(pre);
    let p = pre.reqs@[r as int];
    let q = post.reqs@[r as int];
    let b = pre.block_size as int;
    let len = p.steps@.len() as int;
    let from = spec_upper(p);
    let top = from + bound as int;
    assert(req_body(pre, p));
    assert(step_body(pre, p));

    assert forall|c: int, k: int|
        0 <= c < post.decls@.len()
        && post.decls@[c].kind == Kind::Append
        && 0 <= k < post.num_indices as int
        && step_index(k, q.n as int, spec_upper_c(q, post.decls@[c].ahead as nat), b) implies
        #[trigger] q.tab@[c]@[k] == Cell::Own
    by {
        let ahead = pre.decls@[c].ahead as nat;
        assert(spec_upper_c(q, ahead) == top + ahead as int);
        assert((k + 1) * b == k * b + b) by (nonlinear_arith);
        if k * b < spec_upper_c(p, ahead) {
            assert(step_index(k, p.n as int, spec_upper_c(p, ahead), b));
            assert(p.tab@[c]@[k] == Cell::Own);
        } else {
            assert(step_index(k, from, top + ahead as int, b));
            match p.tab@[c]@[k] {
                Cell::Shared(_) => {
                    assert((k + 1) * b <= p.n as int);
                },
                _ => {},
            }
        }
    };
    assert forall|a: int, j: int| 0 <= j < a < q.steps@.len() && q.steps@[a].forwarded implies
        q.steps@[j].forwarded
    by {
        assert(a < len);
        assert(q.steps@[a] == p.steps@[a] && q.steps@[j] == p.steps@[j]);
    };
    assert forall|a: int, j: int| 0 <= j < a < q.steps@.len() && q.steps@[a].placed implies
        q.steps@[j].placed
    by {
        assert(a < len);
        assert(q.steps@[a] == p.steps@[a] && q.steps@[j] == p.steps@[j]);
    };
    assert forall|j: int| 0 <= j < q.steps@.len() implies step_entry(post, q, j) by {
        if j < len {
            assert(q.steps@[j] == p.steps@[j]);
            assert(step_entry(pre, p, j));
        }
    };
}

/// `Pick` keeps the request's part of `content_inv`: a block it reserves starts at or past the
/// old reservation, past the device's progress, so no position the invariant reads is new.
proof fn lemma_reserve_content(pre: Contexts, post: Contexts, r: usize, bound: usize)
    requires
        pre.state_wf(),
        spec_reserve(pre, post, r, bound),
    ensures
        content_body(post, post.reqs@[r as int]),
{
    reveal(spec_reserve);
    lemma_reserve_steps(pre, post, r, bound);
    lemma_req_inv(pre);
    lemma_step_inv(pre);
    lemma_content_inv(pre);
    let p = pre.reqs@[r as int];
    let q = post.reqs@[r as int];
    let b = pre.block_size as int;
    let ni = pre.num_indices as int;
    let from = spec_upper(p);
    let top = from + bound as int;
    assert(req_body(pre, p));
    assert(step_body(pre, p));
    assert(content_body(pre, p));

    assert forall|c: int, i: int|
        0 <= c < post.decls@.len()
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
        lemma_block_in_range(i, b, ni);
        let k = block_of(i, b);
        let ahead = pre.decls@[c].ahead as nat;
        if p.tab@[c]@[k] != Cell::Own {
            // A block `Pick` makes private starts at or past the old reservation's end.
            assert(step_index(k, from, top + ahead as int, b));
            if k * b < spec_upper_c(p, ahead) {
                assert(step_index(k, p.n as int, spec_upper_c(p, ahead), b));
            }
            assert(false);
        }
    };
    assert forall|c: int, k: int|
        0 <= c < post.decls@.len()
        && post.decls@[c].kind == Kind::Append
        && 0 <= k < post.num_indices as int implies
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
        assert(p.tab@[c]@[k] == p.tab@[c]@[k]);
    };
}

/// `Pick` keeps the request's part of `retained_inv`: it only makes empty cells private.
proof fn lemma_reserve_retained(pre: Contexts, post: Contexts, r: usize, bound: usize)
    requires
        pre.state_wf(),
        spec_reserve(pre, post, r, bound),
    ensures
        retained_body(post, post.reqs@[r as int]),
{
    reveal(spec_reserve);
    lemma_req_inv(pre);
    lemma_retained_inv(pre);
    let p = pre.reqs@[r as int];
    let q = post.reqs@[r as int];
    let b = pre.block_size as int;
    let ni = pre.num_indices as int;
    assert(req_body(pre, p));
    assert(retained_body(pre, p));

    assert forall|c: int, i: int|
        0 <= c < post.decls@.len()
        && post.decls@[c].kind == Kind::Append
        && 0 <= i < q.n as int
        && reads_pos(post.decls@[c].window as nat, q.n as nat, i as nat) implies
        #[trigger] q.tab@[c]@[block_of(i, post.block_size as int)] != Cell::Empty
    by {
        lemma_block_in_range(i, b, ni);
        assert(p.tab@[c]@[block_of(i, b)] != Cell::Empty);
    };
}

/// `Pick` preserves the invariant, and satisfies C7 (`HandoffKeeps`), C8 (`FaultKeeps`) and C11
/// (`Recorded`): no request changes groups, state, committed positions or record.
pub(crate) proof fn lemma_reserve_preserves(pre: Contexts, post: Contexts, r: usize, bound: usize)
    requires
        pre.state_wf(),
        spec_reserve(pre, post, r, bound),
    ensures
        post.state_wf(),
        spec_handoff_keeps(pre, post),
        spec_fault_keeps(pre, post),
        spec_recorded(pre, post),
{
    lemma_reserve_req(pre, post, r, bound);
    lemma_reserve_step(pre, post, r, bound);
    lemma_reserve_content(pre, post, r, bound);
    lemma_reserve_retained(pre, post, r, bound);
    reveal(spec_reserve);
    lemma_reserve_frame(pre, post, r as int);
}

// ---------------------------------------------------------------------------
// Placed
// ---------------------------------------------------------------------------

/// What `Placed` does to the request's steps: the oldest unplaced step, which has not run, is
/// placed; which steps ran, their records and the reservation are unchanged.
proof fn lemma_placed_steps(pre: Contexts, post: Contexts, r: usize, through: usize)
    requires
        pre.state_wf(),
        spec_placed(pre, post, r, through),
    ensures
        ({
            let p = pre.reqs@[r as int];
            let q = post.reqs@[r as int];
            let i = spec_placed_count(p.steps@) as int;
            &&& 0 <= i < p.steps@.len()
            &&& !p.steps@[i].placed
            &&& !p.steps@[i].forwarded
            &&& forall|j: int| 0 <= j < i ==> (#[trigger] p.steps@[j]).placed
            &&& forall|j: int| i < j < p.steps@.len() ==> !(#[trigger] p.steps@[j]).placed
            &&& forall|j: int| 0 <= j < p.steps@.len() ==> (#[trigger] q.steps@[j]).forwarded == p.steps@[j].forwarded
            &&& spec_upper(q) == spec_upper(p)
            &&& forall|a: nat| #[trigger] spec_upper_c(q, a) == spec_upper_c(p, a)
            &&& spec_dev_n(q) == spec_dev_n(p)
            &&& spec_dev_rec(q) == spec_dev_rec(p)
            &&& forall|j: int| 0 <= j <= p.steps@.len() ==>
                spec_prev_record(q, j) == spec_prev_record(p, j) && spec_prev_n(q, j) == spec_prev_n(p, j)
        }),
{
    reveal(spec_placed);
    lemma_step_inv(pre);
    let p = pre.reqs@[r as int];
    let q = post.reqs@[r as int];
    let i = spec_placed_count(p.steps@) as int;
    let len = p.steps@.len() as int;
    let t = q.steps@[i];
    assert(step_body(pre, p));
    lemma_placed_count_props(p.steps@);
    assert(step_entry(pre, p, i));

    assert(q.steps@ =~= p.steps@.update(i, t));
    lemma_sum_bounds_update(p.steps@, i, t);
    lemma_ran_count_same(p.steps@, q.steps@);
    lemma_ran_count_le(p.steps@);

    let m = spec_ran_count(p.steps@) as int;
    if m > 0 {
        assert(q.steps@[m - 1].committed_pos == p.steps@[m - 1].committed_pos);
        assert(q.steps@[m - 1].record@ == p.steps@[m - 1].record@);
    }
    assert forall|j: int| 0 <= j <= len implies
        spec_prev_record(q, j) == spec_prev_record(p, j) && spec_prev_n(q, j) == spec_prev_n(p, j)
    by {
        if j > 0 {
            assert(q.steps@[j - 1].committed_pos == p.steps@[j - 1].committed_pos);
            assert(q.steps@[j - 1].record@ == p.steps@[j - 1].record@);
        }
    };
}

/// `Placed` keeps the request's part of `step_inv`: the placed steps stay a prefix (the step it
/// places is the oldest unplaced one) and every step keeps what the invariant states of it.
proof fn lemma_placed_step(pre: Contexts, post: Contexts, r: usize, through: usize)
    requires
        pre.state_wf(),
        spec_placed(pre, post, r, through),
    ensures
        step_body(post, post.reqs@[r as int]),
{
    reveal(spec_placed);
    lemma_placed_steps(pre, post, r, through);
    lemma_step_inv(pre);
    let p = pre.reqs@[r as int];
    let q = post.reqs@[r as int];
    let i = spec_placed_count(p.steps@) as int;
    assert(step_body(pre, p));

    assert forall|c: int, k: int|
        0 <= c < post.decls@.len()
        && post.decls@[c].kind == Kind::Append
        && 0 <= k < post.num_indices as int
        && step_index(k, q.n as int, spec_upper_c(q, post.decls@[c].ahead as nat), pre.block_size as int) implies
        #[trigger] q.tab@[c]@[k] == Cell::Own
    by {
        assert(spec_upper_c(q, pre.decls@[c].ahead as nat) == spec_upper_c(p, pre.decls@[c].ahead as nat));
        assert(p.tab@[c]@[k] == q.tab@[c]@[k]);
    };
    assert forall|a: int, j: int| 0 <= j < a < q.steps@.len() && q.steps@[a].forwarded implies
        q.steps@[j].forwarded
    by {
        assert(q.steps@[a].forwarded == p.steps@[a].forwarded);
        assert(q.steps@[j].forwarded == p.steps@[j].forwarded);
    };
    assert forall|a: int, j: int| 0 <= j < a < q.steps@.len() && q.steps@[a].placed implies
        q.steps@[j].placed
    by {
        if a > i {
            assert(q.steps@[a] == p.steps@[a]);
        } else if a == i {
            assert(q.steps@[j] == p.steps@[j]);
        } else {
            assert(q.steps@[a] == p.steps@[a]);
            assert(q.steps@[j] == p.steps@[j]);
        }
    };
    assert forall|j: int| 0 <= j < q.steps@.len() implies step_entry(post, q, j) by {
        assert(step_entry(pre, p, j));
        if j != i {
            assert(q.steps@[j] == p.steps@[j]);
        }
    };
}

/// `Placed` preserves the invariant, and satisfies C7, C8 and C11: nothing but one step's
/// `placed` flag changes.
pub(crate) proof fn lemma_placed_preserves(pre: Contexts, post: Contexts, r: usize, through: usize)
    requires
        pre.state_wf(),
        spec_placed(pre, post, r, through),
    ensures
        post.state_wf(),
        spec_handoff_keeps(pre, post),
        spec_fault_keeps(pre, post),
        spec_recorded(pre, post),
{
    lemma_placed_steps(pre, post, r, through);
    lemma_placed_step(pre, post, r, through);
    reveal(spec_placed);
    lemma_req_inv(pre);
    lemma_content_inv(pre);
    lemma_retained_inv(pre);
    lemma_shared_same_views(pre, post);
    let p = pre.reqs@[r as int];
    let q = post.reqs@[r as int];
    assert(req_body(pre, p));
    assert(content_body(pre, p));
    assert(retained_body(pre, p));
    assert(spec_req_shape(p, pre.decls@.len() as int, pre.num_indices as int, pre.block_size as nat));

    // No cell and no private content changes, and the reservation is the same.
    assert forall|c: int, k: int| 0 <= c < post.decls@.len() && 0 <= k < post.num_indices as int implies
        #[trigger] q.tab@[c]@[k] == p.tab@[c]@[k] && q.pval@[c][k] == p.pval@[c][k]
    by {};
    assert(req_body(post, q)) by {
        assert forall|c: int, k: int| 0 <= c < post.decls@.len() && 0 <= k < post.num_indices as int implies
            match #[trigger] q.tab@[c]@[k] {
                Cell::Empty => true,
                Cell::Own => post.decls@[c].kind == Kind::Append
                    && k * (post.block_size as int) < spec_upper_c(q, post.decls@[c].ahead as nat)
                    && spec_filled_cell(post, q, c, k),
                Cell::Shared(d) => post.has(q.group as int, d)
                    && (post.decls@[c].kind == Kind::Append ==> {
                        &&& (k + 1) * (post.block_size as int) <= q.n as int
                        &&& post.decls@[c].window == 0
                            || (k + 1) * (post.block_size as int) + (post.decls@[c].window as int) > q.n as int
                    }),
            }
        by {
            assert(spec_upper_c(q, pre.decls@[c].ahead as nat) == spec_upper_c(p, pre.decls@[c].ahead as nat));
            assert(p.tab@[c]@[k] == q.tab@[c]@[k]);
        };
    };
    lemma_reserve_frame(pre, post, r as int);
}

// ---------------------------------------------------------------------------
// Short and Withdraw: dropping steps that have not run
// ---------------------------------------------------------------------------

/// Cell `cell` of block `k` once the private blocks starting in `end .. limit` are released.
spec fn release_at(cell: Cell, k: int, b: int, end: int, limit: int) -> Cell {
    if cell == Cell::Own && k * b >= end && k * b < limit {
        Cell::Empty
    } else {
        cell
    }
}

/// The end of a context's reservation past `upper` positions: with a step in flight (`any`), the
/// context's `ahead` past them.
spec fn reach_of(upper: int, any: bool, ahead: usize) -> int {
    upper + if any { ahead as int } else { 0 }
}

/// Cell `cell` of block `k` of a context declared `d` once a reservation through `upper` (with
/// steps in flight when `any`) shrinks to one through `kept_upper` (when `kept_any`).
spec fn released_cell(
    d: ContextDecl,
    cell: Cell,
    k: int,
    b: int,
    kept_upper: int,
    kept_any: bool,
    upper: int,
    any: bool,
) -> Cell {
    if d.kind == Kind::Append {
        release_at(cell, k, b, reach_of(kept_upper, kept_any, d.ahead), reach_of(upper, any, d.ahead))
    } else {
        cell
    }
}

/// Whether `Trim` releases cell `(c, k)` of `p` when its first `keep` steps stay
/// (`spec_trim`'s `gone`).
spec fn trim_gone(s: Contexts, p: Request, keep: int, c: int, k: int) -> bool {
    let upper = p.n as int + spec_sum_bounds(p.steps@.subrange(0, keep)) as int;
    &&& s.decls@[c].kind == Kind::Append
    &&& p.tab@[c]@[k] == Cell::Own
    &&& k * (s.block_size as int) >= upper + if keep > 0 { s.decls@[c].ahead as int } else { 0 }
}

/// `p`'s private contents once `Trim` keeps its first `keep` steps: a released block is blank.
spec fn trim_pval(s: Contexts, p: Request, keep: int) -> Seq<Seq<Seq<Option<SpecContent>>>> {
    Seq::new(
        s.decls@.len(),
        |c: int|
            Seq::new(
                s.num_indices as nat,
                |k: int|
                    if trim_gone(s, p, keep, c, k) {
                        blank_val(s.block_size as nat)
                    } else {
                        p.pval@[c][k]
                    },
            ),
    )
}

/// What `Trim` does to the request's steps when the steps it drops have not run: the
/// reservation shrinks to the kept steps' (in every context), the steps that ran and the
/// device's progress stay.
proof fn lemma_trim_steps(pre: Contexts, post: Contexts, r: int, keep: int)
    requires
        pre.state_wf(),
        reserve_frame(pre, post, r),
        spec_trim(pre, pre.reqs@[r], post.reqs@[r], keep),
        forall|j: int| keep <= j < pre.reqs@[r].steps@.len() ==> !(#[trigger] pre.reqs@[r].steps@[j]).forwarded,
    ensures
        ({
            let p = pre.reqs@[r];
            let q = post.reqs@[r];
            &&& spec_upper(q) == p.n as int + spec_sum_bounds(p.steps@.subrange(0, keep)) as int
            &&& spec_upper(q) <= spec_upper(p)
            &&& forall|a: nat| #[trigger] spec_upper_c(q, a) == spec_upper(q) + if keep > 0 { a as int } else { 0 }
            &&& forall|a: nat| #[trigger] spec_upper_c(q, a) <= spec_upper_c(p, a)
            &&& spec_dev_n(q) == spec_dev_n(p)
            &&& spec_dev_rec(q) == spec_dev_rec(p)
            &&& forall|j: int| 0 <= j < keep ==> #[trigger] q.steps@[j] == p.steps@[j]
            &&& forall|j: int| 0 <= j <= keep ==>
                spec_prev_record(q, j) == spec_prev_record(p, j) && spec_prev_n(q, j) == spec_prev_n(p, j)
        }),
{
    let p = pre.reqs@[r];
    let q = post.reqs@[r];
    let len = p.steps@.len() as int;
    let kept = p.steps@.subrange(0, keep);
    lemma_sum_bounds_subrange_mono(p.steps@, keep, len);
    assert(p.steps@.subrange(0, len) =~= p.steps@);
    lemma_ran_count_trim(p.steps@, keep);
    lemma_ran_count_le(kept);

    let m = spec_ran_count(p.steps@) as int;
    if m > 0 {
        assert(q.steps@[m - 1] == p.steps@[m - 1]);
    }
    assert forall|j: int| 0 <= j <= keep implies
        spec_prev_record(q, j) == spec_prev_record(p, j) && spec_prev_n(q, j) == spec_prev_n(p, j)
    by {
        if j > 0 {
            assert(q.steps@[j - 1] == p.steps@[j - 1]);
        }
    };
}

/// `Trim` keeps the request's part of `req_inv`: a private block that stays lies before the
/// kept reservation's end, and a released one is blank.
proof fn lemma_trim_req(pre: Contexts, post: Contexts, r: int, keep: int)
    requires
        pre.state_wf(),
        reserve_frame(pre, post, r),
        spec_trim(pre, pre.reqs@[r], post.reqs@[r], keep),
        forall|j: int| keep <= j < pre.reqs@[r].steps@.len() ==> !(#[trigger] pre.reqs@[r].steps@[j]).forwarded,
    ensures
        req_body(post, post.reqs@[r]),
{
    lemma_trim_steps(pre, post, r, keep);
    lemma_req_inv(pre);
    lemma_shared_same_views(pre, post);
    let p = pre.reqs@[r];
    let q = post.reqs@[r];
    let b = pre.block_size as int;
    assert(req_body(pre, p));

    assert forall|c: int, k: int| 0 <= c < post.decls@.len() && 0 <= k < post.num_indices as int implies
        match #[trigger] q.tab@[c]@[k] {
            Cell::Empty => true,
            Cell::Own => post.decls@[c].kind == Kind::Append
                && k * b < spec_upper_c(q, post.decls@[c].ahead as nat)
                && spec_filled_cell(post, q, c, k),
            Cell::Shared(d) => post.has(q.group as int, d)
                && (post.decls@[c].kind == Kind::Append ==> {
                    &&& (k + 1) * b <= q.n as int
                    &&& post.decls@[c].window == 0
                        || (k + 1) * b + (post.decls@[c].window as int) > q.n as int
                }),
        }
    by {
        let ahead = pre.decls@[c].ahead as nat;
        assert(spec_upper_c(q, ahead) == spec_upper(q) + if keep > 0 { ahead as int } else { 0 });
        assert(p.tab@[c]@[k] == p.tab@[c]@[k]);
        if q.tab@[c]@[k] == Cell::Own {
            // A private block that stays is one the request held, at the same committed
            // positions and record.
            assert(p.tab@[c]@[k] == Cell::Own);
            assert(spec_filled_cell(pre, p, c, k));
            assert(spec_own_digest(pre, p, c, k) == spec_own_digest(post, q, c, k));
        }
    };
    assert forall|c: int, k: int| 0 <= c < post.decls@.len() && 0 <= k < post.num_indices as int
        && #[trigger] q.tab@[c]@[k] != Cell::Own implies q.pval@[c][k] =~= blank_val(post.block_size as nat)
    by {
        assert(p.tab@[c]@[k] == p.tab@[c]@[k]);
    };
}

/// `Trim` keeps the request's part of `step_inv`: the kept reservation lies within the old one,
/// whose blocks were private, and those blocks stay; the kept steps are a prefix of the old ones.
proof fn lemma_trim_step(pre: Contexts, post: Contexts, r: int, keep: int)
    requires
        pre.state_wf(),
        reserve_frame(pre, post, r),
        spec_trim(pre, pre.reqs@[r], post.reqs@[r], keep),
        forall|j: int| keep <= j < pre.reqs@[r].steps@.len() ==> !(#[trigger] pre.reqs@[r].steps@[j]).forwarded,
    ensures
        step_body(post, post.reqs@[r]),
{
    lemma_trim_steps(pre, post, r, keep);
    lemma_step_inv(pre);
    let p = pre.reqs@[r];
    let q = post.reqs@[r];
    let b = pre.block_size as int;
    assert(step_body(pre, p));

    assert forall|c: int, k: int|
        0 <= c < post.decls@.len()
        && post.decls@[c].kind == Kind::Append
        && 0 <= k < post.num_indices as int
        && step_index(k, q.n as int, spec_upper_c(q, post.decls@[c].ahead as nat), b) implies
        #[trigger] q.tab@[c]@[k] == Cell::Own
    by {
        let ahead = pre.decls@[c].ahead as nat;
        assert(spec_upper_c(q, ahead) <= spec_upper_c(p, ahead));
        assert(spec_upper_c(q, ahead) == spec_upper(q) + if keep > 0 { ahead as int } else { 0 });
        assert(step_index(k, p.n as int, spec_upper_c(p, ahead), b));
        assert(p.tab@[c]@[k] == Cell::Own);
    };
    assert forall|a: int, j: int| 0 <= j < a < q.steps@.len() && q.steps@[a].forwarded implies
        q.steps@[j].forwarded
    by {
        assert(q.steps@[a] == p.steps@[a] && q.steps@[j] == p.steps@[j]);
    };
    assert forall|a: int, j: int| 0 <= j < a < q.steps@.len() && q.steps@[a].placed implies
        q.steps@[j].placed
    by {
        assert(q.steps@[a] == p.steps@[a] && q.steps@[j] == p.steps@[j]);
    };
    assert forall|j: int| 0 <= j < q.steps@.len() implies step_entry(post, q, j) by {
        assert(q.steps@[j] == p.steps@[j]);
        assert(step_entry(pre, p, j));
    };
}

/// `Trim` keeps the request's part of `content_inv`: the device's progress is unchanged (the
/// steps it drops have not run), and a private block that stays keeps its contents.
proof fn lemma_trim_content(pre: Contexts, post: Contexts, r: int, keep: int)
    requires
        pre.state_wf(),
        reserve_frame(pre, post, r),
        spec_trim(pre, pre.reqs@[r], post.reqs@[r], keep),
        forall|j: int| keep <= j < pre.reqs@[r].steps@.len() ==> !(#[trigger] pre.reqs@[r].steps@[j]).forwarded,
    ensures
        content_body(post, post.reqs@[r]),
{
    lemma_trim_steps(pre, post, r, keep);
    lemma_req_inv(pre);
    lemma_content_inv(pre);
    lemma_step_chain_of(pre, r);
    let p = pre.reqs@[r];
    let q = post.reqs@[r];
    let b = pre.block_size as int;
    let ni = pre.num_indices as int;
    assert(req_body(pre, p));
    assert(content_body(pre, p));

    assert forall|c: int, i: int|
        0 <= c < post.decls@.len()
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
        // The device's progress lies within `Upper(r) <= max_len`, inside the table.
        lemma_block_in_range(i, b, ni);
        let k = block_of(i, b);
        assert(q.tab@[c]@[k] == if trim_gone(pre, p, keep, c, k) { Cell::Empty } else { p.tab@[c]@[k] });
        assert(p.tab@[c]@[k] == Cell::Own);
    };
    assert forall|c: int, k: int|
        0 <= c < post.decls@.len()
        && post.decls@[c].kind == Kind::Append
        && 0 <= k < post.num_indices as int implies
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
        assert(p.tab@[c]@[k] == p.tab@[c]@[k]);
    };
}

/// `Trim` keeps the request's part of `retained_inv`: a released block starts at or past the
/// kept reservation's end, past every committed position.
proof fn lemma_trim_retained(pre: Contexts, post: Contexts, r: int, keep: int)
    requires
        pre.state_wf(),
        reserve_frame(pre, post, r),
        spec_trim(pre, pre.reqs@[r], post.reqs@[r], keep),
        forall|j: int| keep <= j < pre.reqs@[r].steps@.len() ==> !(#[trigger] pre.reqs@[r].steps@[j]).forwarded,
    ensures
        retained_body(post, post.reqs@[r]),
{
    lemma_trim_steps(pre, post, r, keep);
    lemma_req_inv(pre);
    lemma_retained_inv(pre);
    let p = pre.reqs@[r];
    let q = post.reqs@[r];
    let b = pre.block_size as int;
    let ni = pre.num_indices as int;
    assert(req_body(pre, p));
    assert(retained_body(pre, p));

    assert forall|c: int, i: int|
        0 <= c < post.decls@.len()
        && post.decls@[c].kind == Kind::Append
        && 0 <= i < q.n as int
        && reads_pos(post.decls@[c].window as nat, q.n as nat, i as nat) implies
        #[trigger] q.tab@[c]@[block_of(i, post.block_size as int)] != Cell::Empty
    by {
        lemma_block_in_range(i, b, ni);
        let ahead = pre.decls@[c].ahead as nat;
        assert(spec_upper_c(q, ahead) == spec_upper(q) + if keep > 0 { ahead as int } else { 0 });
        assert(p.tab@[c]@[block_of(i, b)] != Cell::Empty);
    };
}

/// `Trim` keeping the first `keep` steps of running request `r`, when every step it drops has
/// not run, preserves the invariant and satisfies C7, C8 and C11.
proof fn lemma_trim_preserves(pre: Contexts, post: Contexts, r: int, keep: int)
    requires
        pre.state_wf(),
        reserve_frame(pre, post, r),
        spec_trim(pre, pre.reqs@[r], post.reqs@[r], keep),
        forall|j: int| keep <= j < pre.reqs@[r].steps@.len() ==> !(#[trigger] pre.reqs@[r].steps@[j]).forwarded,
    ensures
        post.state_wf(),
        spec_handoff_keeps(pre, post),
        spec_fault_keeps(pre, post),
        spec_recorded(pre, post),
{
    lemma_trim_req(pre, post, r, keep);
    lemma_trim_step(pre, post, r, keep);
    lemma_trim_content(pre, post, r, keep);
    lemma_trim_retained(pre, post, r, keep);
    lemma_reserve_frame(pre, post, r);
}

/// `Short` preserves the invariant, and satisfies C7, C8 and C11: the steps it drops were not
/// placed, so none ran (C6).
pub(crate) proof fn lemma_short_preserves(pre: Contexts, post: Contexts, r: usize)
    requires
        pre.state_wf(),
        spec_short(pre, post, r),
    ensures
        post.state_wf(),
        spec_handoff_keeps(pre, post),
        spec_fault_keeps(pre, post),
        spec_recorded(pre, post),
{
    reveal(spec_short);
    lemma_step_inv(pre);
    let p = pre.reqs@[r as int];
    let keep = spec_placed_count(p.steps@) as int;
    assert(step_body(pre, p));
    lemma_placed_count_props(p.steps@);
    assert forall|j: int| keep <= j < p.steps@.len() implies !(#[trigger] p.steps@[j]).forwarded by {
        assert(step_entry(pre, p, j));
    };
    lemma_trim_preserves(pre, post, r as int, keep);
}

/// `Withdraw` preserves the invariant, and satisfies C7, C8 and C11: the step it drops has not
/// run.
pub(crate) proof fn lemma_withdraw_preserves(pre: Contexts, post: Contexts, r: usize)
    requires
        pre.state_wf(),
        spec_withdraw(pre, post, r),
    ensures
        post.state_wf(),
        spec_handoff_keeps(pre, post),
        spec_fault_keeps(pre, post),
        spec_recorded(pre, post),
{
    reveal(spec_withdraw);
    let p = pre.reqs@[r as int];
    let keep = p.steps@.len() - 1;
    assert forall|j: int| keep <= j < p.steps@.len() implies !(#[trigger] p.steps@[j]).forwarded by {
        assert(p.steps@[j] == p.steps@.last());
    };
    lemma_trim_preserves(pre, post, r as int, keep);
}

// ---------------------------------------------------------------------------
// Executable helpers
// ---------------------------------------------------------------------------

/// `req`'s committed positions and the bound of its first `count` steps (`Upper(r)` when `count`
/// is every step).
pub(super) fn upper_through(req: &Request, count: usize) -> (upper: usize)
    requires
        count <= req.steps@.len(),
        spec_upper(*req) <= usize::MAX as int,
    ensures
        upper as int == req.n as int + spec_sum_bounds(req.steps@.subrange(0, count as int)) as int,
{
    let ghost steps = req.steps@;
    let mut upper = req.n;
    let mut j: usize = 0;
    proof {
        assert(steps.subrange(0, 0).len() == 0);
    }
    while j < count
        invariant
            steps == req.steps@,
            count <= steps.len(),
            0 <= j <= count,
            upper as int == req.n as int + spec_sum_bounds(steps.subrange(0, j as int)) as int,
            spec_upper(*req) <= usize::MAX as int,
        decreases count - j,
    {
        // Every partial sum lies within `Upper(r)`, so adding the next bound does not overflow.
        proof {
            lemma_sum_bounds_subrange_mono(steps, j as int + 1, steps.len() as int);
            assert(steps.subrange(0, j as int + 1).drop_last() =~= steps.subrange(0, j as int));
            assert(steps.subrange(0, steps.len() as int) =~= steps);
        }
        upper = upper + req.steps[j].bound;
        j = j + 1;
    }
    upper
}

/// The number of `steps` the pool placed (`spec_placed_count`): the placed steps form a prefix.
fn placed_count(steps: &Vec<Step>) -> (i: usize)
    requires
        forall|a: int, j: int| 0 <= j < a < steps@.len() && steps@[a].placed ==> steps@[j].placed,
    ensures
        i as nat == spec_placed_count(steps@),
        i <= steps@.len(),
{
    proof {
        lemma_placed_count_props(steps@);
    }
    let mut i: usize = 0;
    while i < steps.len() && steps[i].placed
        invariant
            i <= steps@.len(),
            forall|j: int| 0 <= j < i ==> (#[trigger] steps@[j]).placed,
            spec_placed_count(steps@) <= steps@.len(),
            forall|j: int| 0 <= j < spec_placed_count(steps@) as int ==> (#[trigger] steps@[j]).placed,
            forall|j: int| spec_placed_count(steps@) as int <= j < steps@.len() ==> !(#[trigger] steps@[j]).placed,
        decreases steps@.len() - i,
    {
        i = i + 1;
    }
    proof {
        let pc = spec_placed_count(steps@) as int;
        if pc < i as int {
            assert(steps@[pc].placed);
        }
        if (i as int) < pc {
            assert(steps@[i as int].placed);
        }
    }
    i
}

/// Makes private every empty cell of `row` (blocks of `b` positions) at a block holding one of
/// the positions `from .. reach`. Visits only those blocks.
fn reserve_row(row: &mut Vec<Cell>, b: usize, ni: usize, from: usize, reach: usize)
    requires
        b >= 1,
        old(row)@.len() == ni,
        (reach as int) + (b as int) <= usize::MAX,
    ensures
        final(row)@.len() == ni,
        forall|k: int| 0 <= k < ni ==>
            #[trigger] final(row)@[k] == reserve_at(old(row)@[k], k, b as int, from as int, reach as int),
{
    let ghost before = row@;

    // The blocks before the one holding `from` hold no position from it on.
    let mut k: usize = from / b;
    proof {
        lemma_floor(from as int, b as int);
        assert forall|k2: int| 0 <= k2 < k implies !step_index(k2, from as int, reach as int, b as int) by {
            lemma_before(k2, from as int, b as int);
        };
    }
    let mut pos: usize = k * b;

    while k < ni && pos < reach
        invariant
            b >= 1,
            row@.len() == ni,
            before.len() == ni,
            (reach as int) + (b as int) <= usize::MAX,
            k as int >= from as int / b as int,
            pos as int == k as int * b as int,
            forall|k2: int| 0 <= k2 < k && k2 < ni ==>
                #[trigger] row@[k2] == reserve_at(before[k2], k2, b as int, from as int, reach as int),
            forall|k2: int| k <= k2 < ni ==> #[trigger] row@[k2] == before[k2],
        decreases ni - k,
    {
        // Block `k` starts before `reach` and ends past `from`: it holds one of the positions.
        proof {
            lemma_block_past(k as int, from as int, b as int);
            assert(step_index(k as int, from as int, reach as int, b as int));
            assert((k as int + 1) * (b as int) == pos as int + b as int) by (nonlinear_arith)
                requires
                    pos as int == k as int * b as int,
            ;
        }
        if matches!(row[k], Cell::Empty) {
            row.set(k, Cell::Own);
        }
        k = k + 1;
        pos = pos + b;
    }

    // Past the loop every block starts at or past `reach`.
    proof {
        assert forall|k2: int| 0 <= k2 < ni implies
            #[trigger] row@[k2] == reserve_at(before[k2], k2, b as int, from as int, reach as int)
        by {
            if k2 >= k {
                lemma_mul_le(k as int, k2, b as int);
            }
        };
    }
}

/// Reserves positions `from .. top` in `tab` (rows of `ni` blocks of `b` positions, one per
/// context of `decls`): in each appended context, every empty cell of a block holding one of
/// them or of the context's `ahead` past them becomes private. Returns, per appended context,
/// the position through which the pool must place its pages (`(context, top + ahead)`).
fn reserve_table(
    tab: &mut Vec<Vec<Cell>>,
    decls: &Vec<ContextDecl>,
    b: usize,
    ni: usize,
    from: usize,
    top: usize,
) -> (reserve: Vec<(usize, usize)>)
    requires
        b >= 1,
        old(tab)@.len() == decls@.len(),
        forall|c: int| 0 <= c < old(tab)@.len() ==> (#[trigger] old(tab)@[c])@.len() == ni,
        forall|c: int| 0 <= c < decls@.len() ==>
            (top as int) + ((#[trigger] decls@[c]).ahead as int) + (b as int) <= usize::MAX,
    ensures
        final(tab)@.len() == old(tab)@.len(),
        forall|c: int| 0 <= c < final(tab)@.len() ==> (#[trigger] final(tab)@[c])@.len() == ni,
        forall|c: int, k: int| 0 <= c < decls@.len() && 0 <= k < ni ==>
            #[trigger] final(tab)@[c]@[k]
                == reserved_cell(decls@[c], old(tab)@[c]@[k], k, b as int, from as int, top as int),
{
    let ghost before = tab@;
    let nc = decls.len();
    let mut reserve: Vec<(usize, usize)> = Vec::new();
    let mut c: usize = 0;
    while c < nc
        invariant
            b >= 1,
            nc == decls@.len(),
            before.len() == nc,
            tab@.len() == nc,
            forall|c2: int| 0 <= c2 < nc ==> (#[trigger] before[c2])@.len() == ni,
            forall|c2: int| 0 <= c2 < nc ==> (#[trigger] tab@[c2])@.len() == ni,
            forall|c2: int| 0 <= c2 < nc ==>
                (top as int) + ((#[trigger] decls@[c2]).ahead as int) + (b as int) <= usize::MAX,
            forall|c2: int, k: int| 0 <= c2 < nc && 0 <= k < ni ==>
                #[trigger] tab@[c2]@[k] == if c2 < c {
                    reserved_cell(decls@[c2], before[c2]@[k], k, b as int, from as int, top as int)
                } else {
                    before[c2]@[k]
                },
        decreases nc - c,
    {
        if matches!(decls[c].kind, Kind::Append) {
            let reach = top + decls[c].ahead;

            // Take the context's row out of the table so its cells change in place.
            let mut row: Vec<Cell> = Vec::new();
            tab.set_and_swap(c, &mut row);
            reserve_row(&mut row, b, ni, from, reach);
            tab.set_and_swap(c, &mut row);
            reserve.push((c, reach));
        }
        c = c + 1;
    }
    reserve
}

/// Whether `release_row` empties cell `cell` of block `k` (blocks of `b` positions): a private
/// block starting in `end .. limit`.
spec fn freed_at(cell: Cell, k: int, b: int, end: int, limit: int) -> bool {
    cell == Cell::Own && k * b >= end && k * b < limit
}

/// Whether `release_table` empties cell `cell` of block `k` of a context declared `d` when a
/// reservation through `upper` (with steps in flight when `any`) shrinks to one through
/// `kept_upper` (when `kept_any`).
spec fn table_freed(
    d: ContextDecl,
    cell: Cell,
    k: int,
    b: int,
    kept_upper: int,
    kept_any: bool,
    upper: int,
    any: bool,
) -> bool {
    d.kind == Kind::Append && freed_at(cell, k, b, reach_of(kept_upper, kept_any, d.ahead), reach_of(upper, any, d.ahead))
}

/// The position in context `c` of `s` from which `Trim(r, keep)` on `p` hands the cells it
/// empties to `dropped` rather than `released`: when it drops a reservation the pool has not
/// placed (`split`: a `Short`, or a `Withdraw` of an unplaced step), the lowest watermark of the
/// unplaced steps (`spec_short_mark`); otherwise past every position, so every emptied cell is
/// released.
spec fn trim_mark(s: Contexts, p: Request, keep: int, split: bool, c: int) -> int {
    if split {
        spec_short_mark(s, p, c)
    } else {
        usize::MAX as int
    }
}

proof fn lemma_push_contains<A>(s: Seq<A>, a: A, x: A)
    ensures
        s.push(a).contains(x) <==> (s.contains(x) || x == a),
{
    if s.push(a).contains(x) {
        let k = choose|k: int| 0 <= k < s.push(a).len() && s.push(a)[k] == x;
        if k < s.len() {
            assert(s[k] == x);
        }
    }
    if s.contains(x) {
        let k = choose|k: int| 0 <= k < s.len() && s[k] == x;
        assert(s.push(a)[k] == x);
    }
    if x == a {
        assert(s.push(a)[s.len() as int] == x);
    }
}

/// The lowest watermark (`spec_low_mark`) of `steps[lo..]` in an appended context of `ahead`.
/// Every one of those steps is a reservation the pool has not placed, so it lies within the
/// length limit `max_len`, which leaves room for `ahead` past it.
fn low_mark(steps: &Vec<Step>, lo: usize, ahead: usize, Ghost(max_len): Ghost<usize>) -> (m: usize)
    requires
        lo < steps@.len(),
        (max_len as int) + (ahead as int) <= usize::MAX,
        forall|j: int| lo <= j < steps@.len() ==>
            (#[trigger] steps@[j]).bound <= steps@[j].asked && steps@[j].asked <= max_len,
    ensures
        m as int == spec_low_mark(steps@, lo as int, steps@.len() as int, ahead as nat),
{
    let count = steps.len();
    let first = &steps[lo];
    let mut m = first.asked - first.bound + if first.pipelined { ahead } else { 0 };
    let mut j = lo + 1;
    while j < count
        invariant
            count == steps@.len(),
            lo < j <= steps@.len(),
            (max_len as int) + (ahead as int) <= usize::MAX,
            forall|i: int| lo <= i < steps@.len() ==>
                (#[trigger] steps@[i]).bound <= steps@[i].asked && steps@[i].asked <= max_len,
            m as int == spec_low_mark(steps@, lo as int, j as int, ahead as nat),
        decreases steps@.len() - j,
    {
        let s = &steps[j];
        let w = s.asked - s.bound + if s.pipelined { ahead } else { 0 };
        if w < m {
            m = w;
        }
        j = j + 1;
    }
    m
}

/// Each context's `unplaced_mark` for running request `req` of slot `r` of `s`: the lowest
/// watermark of its steps the pool has not placed, past every position when it placed every
/// one. A commit or a discard of `req` lists the private blocks it empties at or past it as
/// `dropped`.
pub(crate) fn unplaced_marks(
    req: &Request,
    decls: &Vec<ContextDecl>,
    Ghost(s): Ghost<Contexts>,
    Ghost(r): Ghost<int>,
) -> (marks: Vec<usize>)
    requires
        s.state_wf(),
        0 <= r < s.reqs@.len(),
        s.reqs@[r].state == RequestState::Running,
        *req == s.reqs@[r],
        decls@ == s.decls@,
    ensures
        unplaced_marked(s, *req, marks@),
{
    let ghost p = *req;
    proof {
        lemma_step_inv(s);
        assert(step_body(s, p));
        lemma_placed_count_props(p.steps@);
        // Every step past the placed prefix is an unplaced reservation within the length limit.
        assert forall|j: int| spec_placed_count(p.steps@) as int <= j < p.steps@.len() implies
            (#[trigger] p.steps@[j]).bound <= p.steps@[j].asked && p.steps@[j].asked <= s.max_len
        by {
            assert(step_entry(s, p, j));
        };
    }
    let unplaced = placed_count(&req.steps);
    let any = unplaced < req.steps.len();
    let mut marks: Vec<usize> = Vec::new();
    let mut c: usize = 0;
    while c < decls.len()
        invariant
            c <= decls@.len(),
            marks@.len() == c,
            decls@ == s.decls@,
            *req == p,
            unplaced as nat == spec_placed_count(p.steps@),
            any == ((unplaced as int) < p.steps@.len()),
            forall|j: int| unplaced <= j < p.steps@.len() ==>
                (#[trigger] p.steps@[j]).bound <= p.steps@[j].asked && p.steps@[j].asked <= s.max_len,
            s.config_wf(),
            forall|c2: int| 0 <= c2 < c ==> #[trigger] marks@[c2] as int == unplaced_mark(s, p, c2),
        decreases decls@.len() - c,
    {
        let mark = if any {
            proof {
                assert(s.decl_ok(s.decls@[c as int]));
            }
            low_mark(&req.steps, unplaced, decls[c].ahead, Ghost(s.max_len))
        } else {
            usize::MAX
        };
        marks.push(mark);
        c = c + 1;
    }
    proof {
        reveal(unplaced_marked);
    }
    marks
}

/// A block index past `usize::MAX / b` starts past every position.
proof fn lemma_past_every_position(k: int, b: int)
    requires
        b >= 1,
        k > (usize::MAX as int) / b,
    ensures
        k * b > usize::MAX as int,
{
    let m = usize::MAX as int;
    assert(m == (m / b) * b + m % b) by {
        vstd::arithmetic::div_mod::lemma_fundamental_div_mod(m, b);
    };
    assert(m % b < b) by {
        vstd::arithmetic::div_mod::lemma_mod_bound(m, b);
    };
    assert(k * b >= (m / b + 1) * b) by (nonlinear_arith)
        requires
            k >= m / b + 1,
            b >= 1,
    ;
    assert((m / b + 1) * b == (m / b) * b + b) by (nonlinear_arith);
}

/// A block index up to `usize::MAX / b` starts at a position a `usize` holds.
proof fn lemma_within_every_position(k: int, b: int)
    requires
        b >= 1,
        0 <= k <= (usize::MAX as int) / b,
    ensures
        k * b <= usize::MAX as int,
{
    let m = usize::MAX as int;
    assert(m == (m / b) * b + m % b) by {
        vstd::arithmetic::div_mod::lemma_fundamental_div_mod(m, b);
    };
    assert(m % b >= 0) by {
        vstd::arithmetic::div_mod::lemma_mod_bound(m, b);
    };
    assert(k * b <= (m / b) * b) by (nonlinear_arith)
        requires
            k <= m / b,
            b >= 1,
    ;
}

/// Splits the cells `emptied` a commit or a discard of request `p` (of `pre`) empties at each
/// context's mark (`marks`, its `unplaced_mark`): a block of an appended context starting at or
/// past it only an unplaced reservation made private, and the pool holds it only until it
/// answers that reservation's `Grow`, so it is `dropped`; every other cell the pool holds
/// whatever it answers, and is `released`. Returns `(released, dropped)`.
pub(crate) fn split_emptied(
    emptied: Vec<(usize, usize)>,
    marks: &Vec<usize>,
    decls: &Vec<ContextDecl>,
    b: usize,
    Ghost(pre): Ghost<Contexts>,
    Ghost(p): Ghost<Request>,
) -> (res: (Vec<(usize, usize)>, Vec<(usize, usize)>))
    requires
        b >= 1,
        b == pre.block_size,
        decls@ == pre.decls@,
        unplaced_marked(pre, p, marks@),
    ensures
        unplaced_split(pre, p, emptied@, res.0@, res.1@),
{
    proof {
        reveal(unplaced_marked);
    }
    let ghost all = emptied@;
    let mut released: Vec<(usize, usize)> = Vec::new();
    let mut dropped: Vec<(usize, usize)> = Vec::new();
    let mut i: usize = 0;
    while i < emptied.len()
        invariant
            b >= 1,
            b == pre.block_size,
            decls@ == pre.decls@,
            marks@.len() == decls@.len(),
            forall|c: int| 0 <= c < marks@.len() ==> #[trigger] marks@[c] as int == unplaced_mark(pre, p, c),
            emptied@ == all,
            i <= all.len(),
            forall|x: (usize, usize)| #[trigger] released@.contains(x)
                <==> (all.subrange(0, i as int).contains(x) && !unplaced_only(pre, p, x.0 as int, x.1 as int)),
            forall|x: (usize, usize)| #[trigger] dropped@.contains(x)
                <==> (all.subrange(0, i as int).contains(x) && unplaced_only(pre, p, x.0 as int, x.1 as int)),
        decreases all.len() - i,
    {
        let (c, k) = emptied[i];
        // Whether block `k` of an appended context `c` starts at or past the context's mark,
        // without overflow: an index past `usize::MAX / b` starts past every position.
        let held = if c < decls.len() && matches!(decls[c].kind, Kind::Append) {
            proof {
                assert(marks@[c as int] as int == unplaced_mark(pre, p, c as int));
            }
            if k > usize::MAX / b {
                proof {
                    lemma_past_every_position(k as int, b as int);
                }
                true
            } else {
                proof {
                    lemma_within_every_position(k as int, b as int);
                }
                k * b >= marks[c]
            }
        } else {
            false
        };
        proof {
            assert(held == unplaced_only(pre, p, c as int, k as int));
        }
        let ghost rel0 = released@;
        let ghost drop0 = dropped@;
        let ghost seen = all.subrange(0, i as int);
        let ghost next = all.subrange(0, i as int + 1);
        proof {
            assert(next =~= seen.push((c, k)));
            assert forall|x: (usize, usize)| next.contains(x) <==> (seen.contains(x) || x == (c, k)) by {
                lemma_push_contains(seen, (c, k), x);
            };
        }
        if held {
            dropped.push((c, k));
            proof {
                assert forall|x: (usize, usize)| #[trigger] dropped@.contains(x) <==> (drop0.contains(x) || x == (c, k)) by {
                    lemma_push_contains(drop0, (c, k), x);
                };
            }
        } else {
            released.push((c, k));
            proof {
                assert forall|x: (usize, usize)| #[trigger] released@.contains(x) <==> (rel0.contains(x) || x == (c, k)) by {
                    lemma_push_contains(rel0, (c, k), x);
                };
            }
        }
        i = i + 1;
    }
    proof {
        assert(all.subrange(0, all.len() as int) =~= all);
        reveal(unplaced_split);
    }
    (released, dropped)
}

/// Empties every private cell of `row` (blocks of `b` positions) at a block starting in
/// `end .. limit`, adding `(c, index)` to `released` for each block starting before `mark` and
/// to `dropped` for each one starting at or past it. Visits only the blocks from the one holding
/// `end` to the one holding `limit`.
fn release_row(
    row: &mut Vec<Cell>,
    c: usize,
    b: usize,
    ni: usize,
    end: usize,
    limit: usize,
    mark: usize,
    released: &mut Vec<(usize, usize)>,
    dropped: &mut Vec<(usize, usize)>,
)
    requires
        b >= 1,
        old(row)@.len() == ni,
        (limit as int) + (b as int) <= usize::MAX,
    ensures
        final(row)@.len() == ni,
        forall|k: int| 0 <= k < ni ==>
            #[trigger] final(row)@[k] == release_at(old(row)@[k], k, b as int, end as int, limit as int),
        forall|x: (usize, usize)| #[trigger] final(released)@.contains(x) <==> (old(released)@.contains(x) || {
            &&& x.0 == c
            &&& (x.1 as int) < ni
            &&& freed_at(old(row)@[x.1 as int], x.1 as int, b as int, end as int, limit as int)
            &&& (x.1 as int) * (b as int) < mark as int
        }),
        forall|x: (usize, usize)| #[trigger] final(dropped)@.contains(x) <==> (old(dropped)@.contains(x) || {
            &&& x.0 == c
            &&& (x.1 as int) < ni
            &&& freed_at(old(row)@[x.1 as int], x.1 as int, b as int, end as int, limit as int)
            &&& (x.1 as int) * (b as int) >= mark as int
        }),
{
    let ghost before = row@;
    let ghost rel0 = released@;
    let ghost drop0 = dropped@;

    // The blocks before the one holding `end` start before it.
    let mut k: usize = end / b;
    proof {
        lemma_floor(end as int, b as int);
        assert forall|k2: int| 0 <= k2 < k && k2 < ni implies
            #[trigger] row@[k2] == release_at(before[k2], k2, b as int, end as int, limit as int)
        by {
            lemma_before(k2, end as int, b as int);
        };
        assert forall|k2: int| 0 <= k2 < k && k2 < ni implies
            !freed_at(#[trigger] before[k2], k2, b as int, end as int, limit as int)
        by {
            lemma_before(k2, end as int, b as int);
        };
    }
    let mut pos: usize = k * b;

    while k < ni && pos < limit
        invariant
            b >= 1,
            row@.len() == ni,
            before.len() == ni,
            (limit as int) + (b as int) <= usize::MAX,
            pos as int == k as int * b as int,
            forall|k2: int| 0 <= k2 < k && k2 < ni ==>
                #[trigger] row@[k2] == release_at(before[k2], k2, b as int, end as int, limit as int),
            forall|k2: int| k <= k2 < ni ==> #[trigger] row@[k2] == before[k2],
            // The cells listed so far are the emptied ones of the blocks visited, split at `mark`.
            forall|x: (usize, usize)| #[trigger] released@.contains(x) <==> (rel0.contains(x) || {
                &&& x.0 == c
                &&& (x.1 as int) < k
                &&& (x.1 as int) < ni
                &&& freed_at(before[x.1 as int], x.1 as int, b as int, end as int, limit as int)
                &&& (x.1 as int) * (b as int) < mark as int
            }),
            forall|x: (usize, usize)| #[trigger] dropped@.contains(x) <==> (drop0.contains(x) || {
                &&& x.0 == c
                &&& (x.1 as int) < k
                &&& (x.1 as int) < ni
                &&& freed_at(before[x.1 as int], x.1 as int, b as int, end as int, limit as int)
                &&& (x.1 as int) * (b as int) >= mark as int
            }),
        decreases ni - k,
    {
        proof {
            assert((k as int + 1) * (b as int) == pos as int + b as int) by (nonlinear_arith)
                requires
                    pos as int == k as int * b as int,
            ;
        }
        if pos >= end && matches!(row[k], Cell::Own) {
            row.set(k, Cell::Empty);
            let ghost rel1 = released@;
            let ghost drop1 = dropped@;
            if pos < mark {
                released.push((c, k));
                proof {
                    assert forall|x: (usize, usize)| #[trigger] released@.contains(x) <==> (rel1.contains(x) || x == (c, k)) by {
                        lemma_push_contains(rel1, (c, k), x);
                    };
                }
            } else {
                dropped.push((c, k));
                proof {
                    assert forall|x: (usize, usize)| #[trigger] dropped@.contains(x) <==> (drop1.contains(x) || x == (c, k)) by {
                        lemma_push_contains(drop1, (c, k), x);
                    };
                }
            }
        }
        k = k + 1;
        pos = pos + b;
    }

    // Past the loop every block starts at or past `limit`, so none of them is emptied.
    proof {
        assert forall|k2: int| 0 <= k2 < ni implies
            #[trigger] row@[k2] == release_at(before[k2], k2, b as int, end as int, limit as int)
        by {
            if k2 >= k {
                lemma_mul_le(k as int, k2, b as int);
            }
        };
        assert forall|x: (usize, usize)| (x.1 as int) >= k && (x.1 as int) < ni implies
            !freed_at(before[x.1 as int], x.1 as int, b as int, end as int, limit as int)
        by {
            lemma_mul_le(k as int, x.1 as int, b as int);
        };
    }
}

/// Shrinks the reservation recorded in `tab` (rows of `ni` blocks of `b` positions, one per
/// context of `decls`) from `upper` positions (with steps in flight when `any`) to `kept_upper`
/// (when `kept_any`): in each appended context, every private block starting from the new
/// reservation end (its `ahead` past `kept_upper` when `kept_any`) up to the old one becomes
/// empty. Returns the `(context, index)` cells emptied, split at each context's `marks[c]`: those
/// of blocks starting before it are `released`, the others `dropped`.
fn release_table(
    tab: &mut Vec<Vec<Cell>>,
    decls: &Vec<ContextDecl>,
    b: usize,
    ni: usize,
    kept_upper: usize,
    kept_any: bool,
    upper: usize,
    any: bool,
    marks: &Vec<usize>,
) -> (res: (Vec<(usize, usize)>, Vec<(usize, usize)>))
    requires
        b >= 1,
        kept_upper <= upper,
        old(tab)@.len() == decls@.len(),
        marks@.len() == decls@.len(),
        forall|c: int| 0 <= c < old(tab)@.len() ==> (#[trigger] old(tab)@[c])@.len() == ni,
        forall|c: int| 0 <= c < decls@.len() ==>
            (upper as int) + ((#[trigger] decls@[c]).ahead as int) + (b as int) <= usize::MAX,
    ensures
        final(tab)@.len() == old(tab)@.len(),
        forall|c: int| 0 <= c < final(tab)@.len() ==> (#[trigger] final(tab)@[c])@.len() == ni,
        forall|c: int, k: int| 0 <= c < decls@.len() && 0 <= k < ni ==>
            #[trigger] final(tab)@[c]@[k] == released_cell(
                decls@[c],
                old(tab)@[c]@[k],
                k,
                b as int,
                kept_upper as int,
                kept_any,
                upper as int,
                any,
            ),
        forall|x: (usize, usize)| #[trigger] res.0@.contains(x) <==> {
            &&& (x.0 as int) < decls@.len()
            &&& (x.1 as int) < ni
            &&& table_freed(decls@[x.0 as int], old(tab)@[x.0 as int]@[x.1 as int], x.1 as int, b as int,
                kept_upper as int, kept_any, upper as int, any)
            &&& (x.1 as int) * (b as int) < marks@[x.0 as int] as int
        },
        forall|x: (usize, usize)| #[trigger] res.1@.contains(x) <==> {
            &&& (x.0 as int) < decls@.len()
            &&& (x.1 as int) < ni
            &&& table_freed(decls@[x.0 as int], old(tab)@[x.0 as int]@[x.1 as int], x.1 as int, b as int,
                kept_upper as int, kept_any, upper as int, any)
            &&& (x.1 as int) * (b as int) >= marks@[x.0 as int] as int
        },
{
    let ghost before = tab@;
    let nc = decls.len();
    let mut released: Vec<(usize, usize)> = Vec::new();
    let mut dropped: Vec<(usize, usize)> = Vec::new();
    let mut c: usize = 0;
    while c < nc
        invariant
            b >= 1,
            kept_upper <= upper,
            c <= nc,
            nc == decls@.len(),
            marks@.len() == nc,
            before.len() == nc,
            tab@.len() == nc,
            forall|c2: int| 0 <= c2 < nc ==> (#[trigger] before[c2])@.len() == ni,
            forall|c2: int| 0 <= c2 < nc ==> (#[trigger] tab@[c2])@.len() == ni,
            forall|c2: int| 0 <= c2 < nc ==>
                (upper as int) + ((#[trigger] decls@[c2]).ahead as int) + (b as int) <= usize::MAX,
            forall|c2: int, k: int| 0 <= c2 < nc && 0 <= k < ni ==>
                #[trigger] tab@[c2]@[k] == if c2 < c {
                    released_cell(
                        decls@[c2],
                        before[c2]@[k],
                        k,
                        b as int,
                        kept_upper as int,
                        kept_any,
                        upper as int,
                        any,
                    )
                } else {
                    before[c2]@[k]
                },
            forall|x: (usize, usize)| #[trigger] released@.contains(x) <==> {
                &&& (x.0 as int) < c
                &&& (x.1 as int) < ni
                &&& table_freed(decls@[x.0 as int], before[x.0 as int]@[x.1 as int], x.1 as int, b as int,
                    kept_upper as int, kept_any, upper as int, any)
                &&& (x.1 as int) * (b as int) < marks@[x.0 as int] as int
            },
            forall|x: (usize, usize)| #[trigger] dropped@.contains(x) <==> {
                &&& (x.0 as int) < c
                &&& (x.1 as int) < ni
                &&& table_freed(decls@[x.0 as int], before[x.0 as int]@[x.1 as int], x.1 as int, b as int,
                    kept_upper as int, kept_any, upper as int, any)
                &&& (x.1 as int) * (b as int) >= marks@[x.0 as int] as int
            },
        decreases nc - c,
    {
        let ghost rel_c = released@;
        let ghost drop_c = dropped@;
        if matches!(decls[c].kind, Kind::Append) {
            let ahead = decls[c].ahead;
            let end = if kept_any { kept_upper + ahead } else { kept_upper };
            let limit = if any { upper + ahead } else { upper };

            // Take the context's row out of the table so its cells change in place.
            let mut row: Vec<Cell> = Vec::new();
            tab.set_and_swap(c, &mut row);
            proof {
                assert(row@ == before[c as int]@);
                assert(end as int == reach_of(kept_upper as int, kept_any, decls@[c as int].ahead));
                assert(limit as int == reach_of(upper as int, any, decls@[c as int].ahead));
            }
            release_row(&mut row, c, b, ni, end, limit, marks[c], &mut released, &mut dropped);
            tab.set_and_swap(c, &mut row);
        }

        // The cells listed now are those of every context through `c`.
        proof {
            assert forall|x: (usize, usize)| #[trigger] released@.contains(x) <==> {
                &&& (x.0 as int) < c as int + 1
                &&& (x.1 as int) < ni
                &&& table_freed(decls@[x.0 as int], before[x.0 as int]@[x.1 as int], x.1 as int, b as int,
                    kept_upper as int, kept_any, upper as int, any)
                &&& (x.1 as int) * (b as int) < marks@[x.0 as int] as int
            } by {
                assert(rel_c.contains(x) == ({
                    &&& (x.0 as int) < c as int
                    &&& (x.1 as int) < ni
                    &&& table_freed(decls@[x.0 as int], before[x.0 as int]@[x.1 as int], x.1 as int, b as int,
                        kept_upper as int, kept_any, upper as int, any)
                    &&& (x.1 as int) * (b as int) < marks@[x.0 as int] as int
                }));
            };
            assert forall|x: (usize, usize)| #[trigger] dropped@.contains(x) <==> {
                &&& (x.0 as int) < c as int + 1
                &&& (x.1 as int) < ni
                &&& table_freed(decls@[x.0 as int], before[x.0 as int]@[x.1 as int], x.1 as int, b as int,
                    kept_upper as int, kept_any, upper as int, any)
                &&& (x.1 as int) * (b as int) >= marks@[x.0 as int] as int
            } by {
                assert(drop_c.contains(x) == ({
                    &&& (x.0 as int) < c as int
                    &&& (x.1 as int) < ni
                    &&& table_freed(decls@[x.0 as int], before[x.0 as int]@[x.1 as int], x.1 as int, b as int,
                        kept_upper as int, kept_any, upper as int, any)
                    &&& (x.1 as int) * (b as int) >= marks@[x.0 as int] as int
                }));
            };
        }
        c = c + 1;
    }
    (released, dropped)
}

/// `Trim(r, keep)` on running request `req`, taken out of slot `r` of the state `s`: its first
/// `keep` steps stay, and in each appended context every private block at or past the kept
/// reservation's end is released (its contents go). Visits only the blocks between the kept
/// reservation's end and the old one's, past which the request holds no private block.
///
/// Returns the cells emptied as `(released, dropped)`. When `split` (the trim drops a reservation
/// the pool has not placed: a `Short`, or a `Withdraw` of an unplaced step), a cell of a block
/// starting at or past the lowest watermark of the unplaced steps (`trim_mark`) only those
/// reservations made private: the pool holds it only until it answers their `Grow`, and gives it
/// up if it answers short, so it is `dropped`, and every other one `released`. Otherwise every
/// cell emptied is `released`.
fn trim_request(
    req: &mut Request,
    keep: usize,
    split: bool,
    decls: &Vec<ContextDecl>,
    b: usize,
    ni: usize,
    Ghost(s): Ghost<Contexts>,
    Ghost(r): Ghost<int>,
) -> (res: (Vec<(usize, usize)>, Vec<(usize, usize)>))
    requires
        s.state_wf(),
        0 <= r < s.reqs@.len(),
        s.reqs@[r].state == RequestState::Running,
        *old(req) == s.reqs@[r],
        decls@ == s.decls@,
        b == s.block_size,
        ni == s.num_indices,
        keep <= old(req).steps@.len(),
        split ==> spec_placed_count(old(req).steps@) < old(req).steps@.len(),
    ensures
        spec_trim(s, *old(req), *final(req), keep as int),
        final(req).snap_slot@ == old(req).snap_slot@,
        final(req).digests == old(req).digests,
        forall|x: (usize, usize)| #[trigger] res.0@.contains(x) <==> {
            &&& (x.0 as int) < s.decls@.len()
            &&& (x.1 as int) < ni
            &&& trim_gone(s, *old(req), keep as int, x.0 as int, x.1 as int)
            &&& (x.1 as int) * (b as int) < trim_mark(s, *old(req), keep as int, split, x.0 as int)
        },
        forall|x: (usize, usize)| #[trigger] res.1@.contains(x) <==> {
            &&& (x.0 as int) < s.decls@.len()
            &&& (x.1 as int) < ni
            &&& trim_gone(s, *old(req), keep as int, x.0 as int, x.1 as int)
            &&& (x.1 as int) * (b as int) >= trim_mark(s, *old(req), keep as int, split, x.0 as int)
        },
{
    let ghost p = *req;
    let ghost nc = s.decls@.len() as int;
    proof {
        lemma_req_inv(s);
        lemma_step_inv(s);
        assert(req_body(s, p));
        assert(step_body(s, p));
        assert(spec_req_shape(p, nc, ni as int, b as nat));
        lemma_sum_bounds_subrange_mono(p.steps@, keep as int, p.steps@.len() as int);
        assert(p.steps@.subrange(0, p.steps@.len() as int) =~= p.steps@);
        assert forall|c: int| 0 <= c < decls@.len() implies
            spec_upper(p) + ((#[trigger] decls@[c]).ahead as int) + (b as int) <= usize::MAX
        by {
            assert(s.decl_ok(s.decls@[c]));
        };
        // Every step past the placed prefix is an unplaced reservation within the length limit.
        lemma_placed_count_props(p.steps@);
        assert forall|j: int| spec_placed_count(p.steps@) as int <= j < p.steps@.len() implies
            (#[trigger] p.steps@[j]).bound <= p.steps@[j].asked && p.steps@[j].asked <= s.max_len
        by {
            assert(step_entry(s, p, j));
        };
    }

    // The reservations before and after: `Upper(r)` and the kept steps' share of it.
    let count = req.steps.len();
    let kept_upper = upper_through(req, keep);
    let upper = upper_through(req, count);

    // Each context's mark: the lowest watermark of the unplaced steps when the trim drops one,
    // else past every position. The unplaced steps follow the placed prefix.
    let unplaced = placed_count(&req.steps);
    let mut marks: Vec<usize> = Vec::new();
    let mut c: usize = 0;
    while c < decls.len()
        invariant
            c <= decls@.len(),
            marks@.len() == c,
            decls@ == s.decls@,
            *req == p,
            unplaced as nat == spec_placed_count(p.steps@),
            split ==> (unplaced as int) < p.steps@.len(),
            forall|j: int| unplaced <= j < p.steps@.len() ==>
                (#[trigger] p.steps@[j]).bound <= p.steps@[j].asked && p.steps@[j].asked <= s.max_len,
            s.config_wf(),
            forall|c2: int| 0 <= c2 < c ==> #[trigger] marks@[c2] as int == trim_mark(s, p, keep as int, split, c2),
        decreases decls@.len() - c,
    {
        let mark = if split {
            proof {
                assert(s.decl_ok(s.decls@[c as int]));
            }
            low_mark(&req.steps, unplaced, decls[c].ahead, Ghost(s.max_len))
        } else {
            usize::MAX
        };
        marks.push(mark);
        c = c + 1;
    }

    let (released, dropped) = release_table(&mut req.tab, decls, b, ni, kept_upper, keep > 0, upper, count > 0, &marks);
    req.steps.truncate(keep);
    req.pval = Ghost(trim_pval(s, p, keep as int));

    // A private block lies before the old reservation's end (C12), so the blocks released up to
    // it are every private block past the kept reservation's end.
    proof {
        let q = *req;
        assert forall|c: int, k: int| 0 <= c < nc && 0 <= k < ni as int implies {
            let gone = trim_gone(s, p, keep as int, c, k);
            &&& #[trigger] q.tab@[c]@[k] == if gone { Cell::Empty } else { p.tab@[c]@[k] }
            &&& q.pval@[c][k] == if gone { blank_val(s.block_size as nat) } else { p.pval@[c][k] }
            &&& table_freed(s.decls@[c], p.tab@[c]@[k], k, b as int, kept_upper as int, keep > 0, upper as int, count > 0)
                == gone
        } by {
            assert(p.tab@[c]@[k] == p.tab@[c]@[k]);
        };
        assert forall|c: int, k: int| 0 <= c < nc && 0 <= k < ni as int implies
            (#[trigger] q.pval@[c][k]).len() == b as int
        by {
            assert(p.pval@[c][k].len() == b as int);
        };
    }
    (released, dropped)
}

// ---------------------------------------------------------------------------
// The operations
// ---------------------------------------------------------------------------

impl Contexts {
    /// `Upper(r)`: the committed positions of request `request` and the bounds of its steps in
    /// flight, the position the next `Pick` reserves from.
    pub(crate) fn upper_of(&self, request: usize) -> (res: usize)
        requires
            self.wf(),
            request < self.reqs@.len(),
        ensures
            res as int == spec_upper(self.reqs@[request as int]),
    {
        let ghost p = self.reqs@[request as int];
        proof {
            lemma_req_inv(*self);
            assert(req_body(*self, p));
            assert(p.steps@.subrange(0, p.steps@.len() as int) =~= p.steps@);
        }
        upper_through(&self.reqs[request], self.reqs[request].steps.len())
    }

    /// `Input::Pick`: queues a step of running request `request` with `bound` positions past
    /// `Upper(r)` (`1 <= bound <= max_bound`, at most `max_in_flight` steps in flight, through
    /// at most `max_len`). In each appended context every empty cell of a block holding one of
    /// those positions, or of the context's `ahead` past them, becomes private. Emits `Picked`
    /// with the step's positions and, per appended context, the position through which the pool
    /// must place its pages; an input that cannot run is rejected and changes nothing else.
    pub(crate) fn pick(&mut self, request: usize, bound: usize)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            spec_pick(*old(self), *final(self), request, bound) || spec_stutter(*old(self), *final(self)),
            spec_pick_enabled(*old(self), request, bound) ==> spec_pick(*old(self), *final(self), request, bound),
    {
        if request >= self.reqs.len() || !matches!(self.reqs[request].state, RequestState::Running) {
            self.emit(Output::Rejected { reason: "pick: request is not running" });
            return;
        }
        if self.reqs[request].steps.len() >= self.max_in_flight {
            self.emit(Output::Rejected { reason: "pick: steps in flight at the limit" });
            return;
        }
        if bound == 0 || bound > self.max_bound {
            self.emit(Output::Rejected { reason: "pick: bound out of range" });
            return;
        }
        self.reserve(request, bound);
    }

    /// `Input::Import` (P/D disaggregation): running request `request`, with no step in flight,
    /// reserves the positions past its committed ones through `through` (within its record) as
    /// one step, whose bound may exceed `max_bound`: another host computed them, and the step
    /// lands by the ordinary `Forward` (the tokens that host committed past the record) and
    /// `Commit`, which publishes the blocks and snapshots it filled under the layer's own keys.
    /// Emits `Picked` as `Pick` does; an input that cannot run is rejected and changes nothing
    /// else.
    pub(crate) fn import(&mut self, request: usize, through: usize)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            spec_import(*old(self), *final(self), request, through) || spec_stutter(*old(self), *final(self)),
            spec_import_enabled(*old(self), request, through) ==> spec_import(*old(self), *final(self), request, through),
    {
        let ghost pre = *self;
        if request >= self.reqs.len() || !matches!(self.reqs[request].state, RequestState::Running) {
            self.emit(Output::Rejected { reason: "import: request is not running" });
            return;
        }
        if self.reqs[request].steps.len() > 0 {
            self.emit(Output::Rejected { reason: "import: a step is in flight" });
            return;
        }
        let n = self.reqs[request].n;
        if through <= n || through > self.reqs[request].rec.len() {
            self.emit(Output::Rejected { reason: "import: positions outside the record" });
            return;
        }
        proof {
            // The record lies within the length limit, and the window holds at least one step.
            lemma_req_inv(pre);
            assert(req_body(pre, pre.reqs@[request as int]));
            assert(pre.config_wf());
            assert(spec_upper(pre.reqs@[request as int]) == pre.reqs@[request as int].n as int) by {
                assert(pre.reqs@[request as int].steps@.len() == 0);
                reveal_with_fuel(spec_sum_bounds, 1);
            };
        }
        self.reserve(request, through - n);
    }

    /// The reservation of `Pick` and `Import`: a step of `bound` positions past `Upper(r)` of
    /// running request `request`, which has room in its window, unless it would reach past
    /// `max_len` (rejected, nothing else changed).
    fn reserve(&mut self, request: usize, bound: usize)
        requires
            old(self).wf(),
            request < old(self).reqs@.len(),
            old(self).reqs@[request as int].state == RequestState::Running,
            old(self).reqs@[request as int].steps@.len() < old(self).max_in_flight as nat,
            1 <= bound,
        ensures
            final(self).wf(),
            spec_reserve(*old(self), *final(self), request, bound) || spec_stutter(*old(self), *final(self)),
            spec_upper(old(self).reqs@[request as int]) + bound as int <= old(self).max_len as int
                ==> spec_reserve(*old(self), *final(self), request, bound),
    {
        let ghost pre = *self;

        // `Upper(r)` lies within the request's length (`req_inv`), so its sum does not overflow.
        let ghost p = pre.reqs@[request as int];
        proof {
            lemma_req_inv(pre);
            assert(req_body(pre, p));
            assert(p.steps@.subrange(0, p.steps@.len() as int) =~= p.steps@);
        }
        let upper = upper_through(&self.reqs[request], self.reqs[request].steps.len());
        if bound > self.max_len - upper {
            self.emit(Output::Rejected { reason: "reserve: reservation past the request's length" });
            return;
        }
        let top = upper + bound;

        // Reserve the step's positions in place: take the request out of its slot, mark the
        // blocks, queue the step, and put the request back.
        proof {
            assert(spec_req_shape(p, pre.decls@.len() as int, pre.num_indices as int, pre.block_size as nat));
            assert forall|c: int| 0 <= c < pre.decls@.len() implies
                (top as int) + ((#[trigger] pre.decls@[c]).ahead as int) + (pre.block_size as int) <= usize::MAX
            by {
                assert(pre.decl_ok(pre.decls@[c]));
            };
        }
        let mut req = vacant_request();
        self.reqs.set_and_swap(request, &mut req);
        let reserve = reserve_table(&mut req.tab, &self.decls, self.block_size, self.num_indices, upper, top);
        let pipelined = req.steps.len() > 0;
        req.steps.push(
            Step {
                bound,
                asked: top,
                placed: false,
                pipelined,
                forwarded: false,
                base: 0,
                top: 0,
                committed_pos: 0,
                out: Vec::new(),
                inputs: Ghost(Seq::empty()),
                record: Ghost(Seq::empty()),
            },
        );
        self.reqs.set_and_swap(request, &mut req);

        proof {
            assert(spec_reserve(pre, *self, request, bound)) by {
                reveal(spec_reserve);
                assert forall|rr: int| 0 <= rr < pre.reqs@.len() && rr != request as int implies
                    (#[trigger] self.reqs@[rr]) == pre.reqs@[rr]
                by {};
                assert forall|g: int| 0 <= g < pre.shared@.len() implies
                    #[trigger] spec_group_same(pre, *self, g)
                by {};
            };
            lemma_reserve_preserves(pre, *self, request, bound);
            lemma_id_index_frame(pre, *self);
            assert forall|rr: int, c: int, k: int|
                0 <= rr < self.reqs@.len()
                && self.reqs@[rr].state == RequestState::Running
                && 0 <= c < self.decls@.len()
                && 0 <= k < self.num_indices as int implies
                match #[trigger] self.reqs@[rr].tab@[c]@[k] {
                    Cell::Shared(d) => pre.cell_holds_shared(self.reqs@[rr].group as int, d, rr, c, k),
                    _ => true,
                }
            by {
                if rr != request as int {
                    assert(self.reqs@[rr] == pre.reqs@[rr]);
                } else {
                    assert(self.reqs@[rr].tab@[c]@[k] == reserved_cell(pre.decls@[c], pre.reqs@[rr].tab@[c]@[k], k, pre.block_size as int, upper as int, top as int));
                }
            };
            assert forall|g: int, d: crate::key::Key, rr: int, c: int, k: int|
                #[trigger] pre.cell_holds_shared(g, d, rr, c, k) implies self.cell_holds_shared(g, d, rr, c, k)
            by {
                if rr != request as int {
                    assert(self.reqs@[rr] == pre.reqs@[rr]);
                } else {
                    assert(self.reqs@[rr].tab@[c]@[k] == reserved_cell(pre.decls@[c], pre.reqs@[rr].tab@[c]@[k], k, pre.block_size as int, upper as int, top as int));
                }
            };
            lemma_held_inv_frame(pre, *self);
            assert forall|rr: int|
                0 <= rr < self.reqs@.len() && (#[trigger] self.reqs@[rr]).state == RequestState::Running
            implies {
                &&& rr < pre.reqs@.len()
                &&& pre.reqs@[rr].state == RequestState::Running
                &&& self.reqs@[rr].snap_slot@ == pre.reqs@[rr].snap_slot@
                &&& forall|c: int, k: int|
                    0 <= c < self.decls@.len()
                    && self.decls@[c].kind == Kind::Overwrite
                    && 0 <= k < self.num_indices as int
                    ==> (#[trigger] self.reqs@[rr].tab@[c]@[k]) == pre.reqs@[rr].tab@[c]@[k]
            } by {
                if rr != request as int {
                    assert(self.reqs@[rr] == pre.reqs@[rr]);
                } else {
                    assert(self.reqs@[rr].snap_slot@ == pre.reqs@[rr].snap_slot@);
                    assert forall|c: int, k: int|
                        0 <= c < self.decls@.len()
                        && self.decls@[c].kind == Kind::Overwrite
                        && 0 <= k < self.num_indices as int
                    implies (#[trigger] self.reqs@[rr].tab@[c]@[k]) == pre.reqs@[rr].tab@[c]@[k] by {
                        assert(self.reqs@[rr].tab@[c]@[k] == reserved_cell(pre.decls@[c], pre.reqs@[rr].tab@[c]@[k], k, pre.block_size as int, upper as int, top as int));
                    };
                }
            };
            lemma_snap_slot_frame(pre, *self);
            assert forall|rr: int| 0 <= rr < self.reqs@.len() && (#[trigger] self.reqs@[rr]).digests.is_some() implies {
                &&& rr < pre.reqs@.len()
                &&& self.reqs@[rr].digests == pre.reqs@[rr].digests
                &&& self.reqs@[rr].state == pre.reqs@[rr].state
                &&& self.reqs@[rr].salt@ == pre.reqs@[rr].salt@
                &&& self.reqs@[rr].rec@ == pre.reqs@[rr].rec@
                &&& self.reqs@[rr].inputs@ == pre.reqs@[rr].inputs@
            } by {
                if rr != request as int {
                    assert(self.reqs@[rr] == pre.reqs@[rr]);
                }
            };
            lemma_digests_frame(pre, *self);
            lemma_tail_count_same_shared(pre, *self);
            assert forall|i: int| 0 <= i < pre.reqs@.len() && (#[trigger] pre.reqs@[i]).state != RequestState::Free implies
                self.reqs@[i].state != RequestState::Free
            by {
                if i != request as int {
                    assert(self.reqs@[i] == pre.reqs@[i]);
                }
            };
            lemma_free_hint_frame(pre, *self);
        }
        let ghost mid = *self;
        self.emit(Output::Picked { request, base: upper, top, reserve });
        proof {
            lemma_stutter_keeps(pre, mid, *self);
            reveal(spec_reserve);
        }
    }

    /// `Input::Placed`: the pool placed running request `request`'s oldest unplaced
    /// reservation, which it was asked to place through `through` (`Picked::top`). Marks that
    /// step placed and emits `Placed`; an input that names no such reservation is rejected and
    /// changes nothing else.
    pub(crate) fn placed(&mut self, request: usize, through: usize)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            spec_placed(*old(self), *final(self), request, through) || spec_stutter(*old(self), *final(self)),
    {
        let ghost pre = *self;

        if request >= self.reqs.len() || !matches!(self.reqs[request].state, RequestState::Running) {
            self.emit(Output::Rejected { reason: "placed: request is not running" });
            return;
        }

        // The pool answers in the order it was asked: the oldest unplaced step.
        proof {
            lemma_step_inv(pre);
            assert(step_body(pre, pre.reqs@[request as int]));
        }
        let i = placed_count(&self.reqs[request].steps);
        if i >= self.reqs[request].steps.len() {
            self.emit(Output::Rejected { reason: "placed: no reservation waiting to be placed" });
            return;
        }
        if self.reqs[request].steps[i].asked != through {
            self.emit(Output::Rejected { reason: "placed: not the oldest waiting reservation" });
            return;
        }

        let mut req = vacant_request();
        self.reqs.set_and_swap(request, &mut req);
        req.steps[i].placed = true;
        self.reqs.set_and_swap(request, &mut req);

        proof {
            assert(spec_placed(pre, *self, request, through)) by {
                reveal(spec_placed);
                assert forall|rr: int| 0 <= rr < pre.reqs@.len() && rr != request as int implies
                    (#[trigger] self.reqs@[rr]) == pre.reqs@[rr]
                by {};
                assert forall|g: int| 0 <= g < pre.shared@.len() implies
                    #[trigger] spec_group_same(pre, *self, g)
                by {};
            };
            lemma_placed_preserves(pre, *self, request, through);
            lemma_id_index_frame(pre, *self);
            assert forall|rr: int, c: int, k: int|
                0 <= rr < self.reqs@.len()
                && self.reqs@[rr].state == RequestState::Running
                && 0 <= c < self.decls@.len()
                && 0 <= k < self.num_indices as int implies
                match #[trigger] self.reqs@[rr].tab@[c]@[k] {
                    Cell::Shared(d) => pre.cell_holds_shared(self.reqs@[rr].group as int, d, rr, c, k),
                    _ => true,
                }
            by {
                if rr != request as int {
                    assert(self.reqs@[rr] == pre.reqs@[rr]);
                } else {
                    assert(self.reqs@[rr].tab@ == pre.reqs@[rr].tab@);
                }
            };
            assert forall|g: int, d: crate::key::Key, rr: int, c: int, k: int|
                #[trigger] pre.cell_holds_shared(g, d, rr, c, k) implies self.cell_holds_shared(g, d, rr, c, k)
            by {
                if rr != request as int {
                    assert(self.reqs@[rr] == pre.reqs@[rr]);
                } else {
                    assert(self.reqs@[rr].tab@ == pre.reqs@[rr].tab@);
                }
            };
            lemma_held_inv_frame(pre, *self);
            assert forall|rr: int|
                0 <= rr < self.reqs@.len() && (#[trigger] self.reqs@[rr]).state == RequestState::Running
            implies {
                &&& rr < pre.reqs@.len()
                &&& pre.reqs@[rr].state == RequestState::Running
                &&& self.reqs@[rr].snap_slot@ == pre.reqs@[rr].snap_slot@
                &&& forall|c: int, k: int|
                    0 <= c < self.decls@.len()
                    && self.decls@[c].kind == Kind::Overwrite
                    && 0 <= k < self.num_indices as int
                    ==> (#[trigger] self.reqs@[rr].tab@[c]@[k]) == pre.reqs@[rr].tab@[c]@[k]
            } by {
                if rr != request as int {
                    assert(self.reqs@[rr] == pre.reqs@[rr]);
                } else {
                    assert(self.reqs@[rr].tab@ == pre.reqs@[rr].tab@);
                    assert(self.reqs@[rr].snap_slot@ == pre.reqs@[rr].snap_slot@);
                }
            };
            lemma_snap_slot_frame(pre, *self);
            assert forall|rr: int| 0 <= rr < self.reqs@.len() && (#[trigger] self.reqs@[rr]).digests.is_some() implies {
                &&& rr < pre.reqs@.len()
                &&& self.reqs@[rr].digests == pre.reqs@[rr].digests
                &&& self.reqs@[rr].state == pre.reqs@[rr].state
                &&& self.reqs@[rr].salt@ == pre.reqs@[rr].salt@
                &&& self.reqs@[rr].rec@ == pre.reqs@[rr].rec@
                &&& self.reqs@[rr].inputs@ == pre.reqs@[rr].inputs@
            } by {
                if rr != request as int {
                    assert(self.reqs@[rr] == pre.reqs@[rr]);
                }
            };
            lemma_digests_frame(pre, *self);
            lemma_tail_count_same_shared(pre, *self);
            assert forall|i: int| 0 <= i < pre.reqs@.len() && (#[trigger] pre.reqs@[i]).state != RequestState::Free implies
                self.reqs@[i].state != RequestState::Free
            by {
                if i != request as int {
                    assert(self.reqs@[i] == pre.reqs@[i]);
                }
            };
            lemma_free_hint_frame(pre, *self);
        }
        let ghost mid = *self;
        self.emit(Output::Placed { request, through });
        proof {
            lemma_stutter_keeps(pre, mid, *self);
            reveal(spec_placed);
        }
    }

    /// `Input::Short`: the pool could not place running request `request`'s unplaced
    /// reservations. Their steps (none of which ran) are dropped, the placed ones stay, and every
    /// private block past the kept reservation is released. Emits `Withdrawn` with the number of
    /// steps dropped and the cells released; an input with no unplaced reservation is rejected
    /// and changes nothing else.
    pub(crate) fn short(&mut self, request: usize)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            spec_short(*old(self), *final(self), request) || spec_stutter(*old(self), *final(self)),
    {
        let ghost pre = *self;

        if request >= self.reqs.len() || !matches!(self.reqs[request].state, RequestState::Running) {
            self.emit(Output::Rejected { reason: "short: request is not running" });
            return;
        }

        // The placed steps form a prefix; the steps past it are the ones dropped.
        proof {
            lemma_step_inv(pre);
            assert(step_body(pre, pre.reqs@[request as int]));
        }
        let keep = placed_count(&self.reqs[request].steps);
        let count = self.reqs[request].steps.len();
        if keep >= count {
            self.emit(Output::Rejected { reason: "short: no reservation waiting to be placed" });
            return;
        }

        let mut req = vacant_request();
        self.reqs.set_and_swap(request, &mut req);
        proof {
            // The steps past the placed prefix are the unplaced ones.
            lemma_placed_count_props(pre.reqs@[request as int].steps@);
        }
        let (released, dropped) = trim_request(
            &mut req,
            keep,
            true,
            &self.decls,
            self.block_size,
            self.num_indices,
            Ghost(pre),
            Ghost(request as int),
        );
        self.reqs.set_and_swap(request, &mut req);

        // `Withdrawn` releases only the cells of blocks starting below each context's
        // `spec_short_mark`, which the pool holds, and drops the others, which only the dropped
        // reservations made private and the pool gave up when it answered short.
        proof {
            let p = pre.reqs@[request as int];
            assert forall|x: (usize, usize)| #[trigger] released@.contains(x) implies
                (x.1 as int) * (self.block_size as int) < spec_short_mark(pre, p, x.0 as int)
            by {};
            assert forall|x: (usize, usize)| #[trigger] dropped@.contains(x) implies
                (x.1 as int) * (self.block_size as int) >= spec_short_mark(pre, p, x.0 as int)
            by {};
        }

        proof {
            assert(spec_short(pre, *self, request)) by {
                reveal(spec_short);
                assert forall|rr: int| 0 <= rr < pre.reqs@.len() && rr != request as int implies
                    (#[trigger] self.reqs@[rr]) == pre.reqs@[rr]
                by {};
                assert forall|g: int| 0 <= g < pre.shared@.len() implies
                    #[trigger] spec_group_same(pre, *self, g)
                by {};
            };
            lemma_short_preserves(pre, *self, request);
            lemma_id_index_frame(pre, *self);
            assert forall|rr: int, c: int, k: int|
                0 <= rr < self.reqs@.len()
                && self.reqs@[rr].state == RequestState::Running
                && 0 <= c < self.decls@.len()
                && 0 <= k < self.num_indices as int implies
                match #[trigger] self.reqs@[rr].tab@[c]@[k] {
                    Cell::Shared(d) => pre.cell_holds_shared(self.reqs@[rr].group as int, d, rr, c, k),
                    _ => true,
                }
            by {
                if rr != request as int {
                    assert(self.reqs@[rr] == pre.reqs@[rr]);
                } else {
                    assert(self.reqs@[rr].tab@[c]@[k] == if trim_gone(pre, pre.reqs@[rr], keep as int, c, k) { Cell::Empty } else { pre.reqs@[rr].tab@[c]@[k] });
                }
            };
            assert forall|g: int, d: crate::key::Key, rr: int, c: int, k: int|
                #[trigger] pre.cell_holds_shared(g, d, rr, c, k) implies self.cell_holds_shared(g, d, rr, c, k)
            by {
                if rr != request as int {
                    assert(self.reqs@[rr] == pre.reqs@[rr]);
                } else {
                    assert(self.reqs@[rr].tab@[c]@[k] == if trim_gone(pre, pre.reqs@[rr], keep as int, c, k) { Cell::Empty } else { pre.reqs@[rr].tab@[c]@[k] });
                }
            };
            lemma_held_inv_frame(pre, *self);
            assert forall|rr: int|
                0 <= rr < self.reqs@.len() && (#[trigger] self.reqs@[rr]).state == RequestState::Running
            implies {
                &&& rr < pre.reqs@.len()
                &&& pre.reqs@[rr].state == RequestState::Running
                &&& self.reqs@[rr].snap_slot@ == pre.reqs@[rr].snap_slot@
                &&& forall|c: int, k: int|
                    0 <= c < self.decls@.len()
                    && self.decls@[c].kind == Kind::Overwrite
                    && 0 <= k < self.num_indices as int
                    ==> (#[trigger] self.reqs@[rr].tab@[c]@[k]) == pre.reqs@[rr].tab@[c]@[k]
            } by {
                if rr != request as int {
                    assert(self.reqs@[rr] == pre.reqs@[rr]);
                } else {
                    assert(self.reqs@[rr].snap_slot@ == pre.reqs@[rr].snap_slot@);
                    assert forall|c: int, k: int|
                        0 <= c < self.decls@.len()
                        && self.decls@[c].kind == Kind::Overwrite
                        && 0 <= k < self.num_indices as int
                    implies (#[trigger] self.reqs@[rr].tab@[c]@[k]) == pre.reqs@[rr].tab@[c]@[k] by {
                        assert(self.reqs@[rr].tab@[c]@[k] == if trim_gone(pre, pre.reqs@[rr], keep as int, c, k) { Cell::Empty } else { pre.reqs@[rr].tab@[c]@[k] });
                    };
                }
            };
            lemma_snap_slot_frame(pre, *self);
            assert forall|rr: int| 0 <= rr < self.reqs@.len() && (#[trigger] self.reqs@[rr]).digests.is_some() implies {
                &&& rr < pre.reqs@.len()
                &&& self.reqs@[rr].digests == pre.reqs@[rr].digests
                &&& self.reqs@[rr].state == pre.reqs@[rr].state
                &&& self.reqs@[rr].salt@ == pre.reqs@[rr].salt@
                &&& self.reqs@[rr].rec@ == pre.reqs@[rr].rec@
                &&& self.reqs@[rr].inputs@ == pre.reqs@[rr].inputs@
            } by {
                if rr != request as int {
                    assert(self.reqs@[rr] == pre.reqs@[rr]);
                }
            };
            lemma_digests_frame(pre, *self);
            lemma_tail_count_same_shared(pre, *self);
            assert forall|i: int| 0 <= i < pre.reqs@.len() && (#[trigger] pre.reqs@[i]).state != RequestState::Free implies
                self.reqs@[i].state != RequestState::Free
            by {
                if i != request as int {
                    assert(self.reqs@[i] == pre.reqs@[i]);
                }
            };
            lemma_free_hint_frame(pre, *self);
        }
        let ghost mid = *self;
        self.emit(Output::Withdrawn { request, steps: count - keep, released, dropped });
        proof {
            lemma_stutter_keeps(pre, mid, *self);
            reveal(spec_short);
        }
    }

    /// `Input::Withdraw`: running request `request`'s newest step, which has not run, is
    /// dropped, and every private block past the reservation of the steps that stay is emptied.
    /// Emits `Withdrawn` with the cells emptied. Of a placed step every one is `released`: the
    /// pool holds them. Of a step the pool has not placed, the cells only the unplaced
    /// reservations made private (at or past `spec_short_mark`) are `dropped`: the pool holds
    /// them until it answers the reservation's `Grow`, and gives them up if it answers short, so
    /// the caller releases them only once that answer states them placed. An input with no step,
    /// or whose newest step ran, is rejected and changes nothing else.
    pub(crate) fn withdraw(&mut self, request: usize)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            spec_withdraw(*old(self), *final(self), request) || spec_stutter(*old(self), *final(self)),
            spec_withdraw_enabled(*old(self), request) ==> spec_withdraw(*old(self), *final(self), request),
    {
        let ghost pre = *self;

        if request >= self.reqs.len() || !matches!(self.reqs[request].state, RequestState::Running) {
            self.emit(Output::Rejected { reason: "withdraw: request is not running" });
            return;
        }
        let count = self.reqs[request].steps.len();
        if count == 0 {
            self.emit(Output::Rejected { reason: "withdraw: no step in flight" });
            return;
        }
        if self.reqs[request].steps[count - 1].forwarded {
            self.emit(Output::Rejected { reason: "withdraw: the newest step ran" });
            return;
        }
        // The placed steps form a prefix: the newest step is unplaced exactly when some step is.
        let unplaced = !self.reqs[request].steps[count - 1].placed;
        proof {
            lemma_step_inv(pre);
            assert(step_body(pre, pre.reqs@[request as int]));
            lemma_placed_count_props(pre.reqs@[request as int].steps@);
            if unplaced {
                let steps = pre.reqs@[request as int].steps@;
                if spec_placed_count(steps) >= steps.len() {
                    assert(steps[count - 1].placed);
                }
            }
        }

        let mut req = vacant_request();
        self.reqs.set_and_swap(request, &mut req);
        let (released, dropped) = trim_request(
            &mut req,
            count - 1,
            unplaced,
            &self.decls,
            self.block_size,
            self.num_indices,
            Ghost(pre),
            Ghost(request as int),
        );
        self.reqs.set_and_swap(request, &mut req);

        // `Withdrawn` releases only the cells the pool holds whatever it answers, and drops the
        // others, which only an unplaced reservation made private.
        proof {
            let p = pre.reqs@[request as int];
            assert forall|x: (usize, usize)| #[trigger] released@.contains(x) implies
                !unplaced || (x.1 as int) * (self.block_size as int) < spec_short_mark(pre, p, x.0 as int)
            by {};
            // Of a placed step the mark lies past every block: no cell is dropped.
            assert forall|x: (usize, usize)| #[trigger] dropped@.contains(x) implies
                unplaced && (x.1 as int) * (self.block_size as int) >= spec_short_mark(pre, p, x.0 as int)
            by {
                if !unplaced {
                    lemma_mul_le(x.1 as int, pre.num_indices as int - 1, pre.block_size as int);
                    assert((pre.num_indices as int - 1) * (pre.block_size as int)
                        == (pre.num_indices as int) * (pre.block_size as int) - (pre.block_size as int)) by (nonlinear_arith);
                }
            };
        }

        proof {
            assert(spec_withdraw(pre, *self, request)) by {
                reveal(spec_withdraw);
                assert forall|rr: int| 0 <= rr < pre.reqs@.len() && rr != request as int implies
                    (#[trigger] self.reqs@[rr]) == pre.reqs@[rr]
                by {};
                assert forall|g: int| 0 <= g < pre.shared@.len() implies
                    #[trigger] spec_group_same(pre, *self, g)
                by {};
            };
            lemma_withdraw_preserves(pre, *self, request);
            lemma_id_index_frame(pre, *self);
            assert forall|rr: int, c: int, k: int|
                0 <= rr < self.reqs@.len()
                && self.reqs@[rr].state == RequestState::Running
                && 0 <= c < self.decls@.len()
                && 0 <= k < self.num_indices as int implies
                match #[trigger] self.reqs@[rr].tab@[c]@[k] {
                    Cell::Shared(d) => pre.cell_holds_shared(self.reqs@[rr].group as int, d, rr, c, k),
                    _ => true,
                }
            by {
                if rr != request as int {
                    assert(self.reqs@[rr] == pre.reqs@[rr]);
                } else {
                    assert(self.reqs@[rr].tab@[c]@[k] == if trim_gone(pre, pre.reqs@[rr], (count - 1) as int, c, k) { Cell::Empty } else { pre.reqs@[rr].tab@[c]@[k] });
                }
            };
            assert forall|g: int, d: crate::key::Key, rr: int, c: int, k: int|
                #[trigger] pre.cell_holds_shared(g, d, rr, c, k) implies self.cell_holds_shared(g, d, rr, c, k)
            by {
                if rr != request as int {
                    assert(self.reqs@[rr] == pre.reqs@[rr]);
                } else {
                    assert(self.reqs@[rr].tab@[c]@[k] == if trim_gone(pre, pre.reqs@[rr], (count - 1) as int, c, k) { Cell::Empty } else { pre.reqs@[rr].tab@[c]@[k] });
                }
            };
            lemma_held_inv_frame(pre, *self);
            assert forall|rr: int|
                0 <= rr < self.reqs@.len() && (#[trigger] self.reqs@[rr]).state == RequestState::Running
            implies {
                &&& rr < pre.reqs@.len()
                &&& pre.reqs@[rr].state == RequestState::Running
                &&& self.reqs@[rr].snap_slot@ == pre.reqs@[rr].snap_slot@
                &&& forall|c: int, k: int|
                    0 <= c < self.decls@.len()
                    && self.decls@[c].kind == Kind::Overwrite
                    && 0 <= k < self.num_indices as int
                    ==> (#[trigger] self.reqs@[rr].tab@[c]@[k]) == pre.reqs@[rr].tab@[c]@[k]
            } by {
                if rr != request as int {
                    assert(self.reqs@[rr] == pre.reqs@[rr]);
                } else {
                    assert(self.reqs@[rr].snap_slot@ == pre.reqs@[rr].snap_slot@);
                    assert forall|c: int, k: int|
                        0 <= c < self.decls@.len()
                        && self.decls@[c].kind == Kind::Overwrite
                        && 0 <= k < self.num_indices as int
                    implies (#[trigger] self.reqs@[rr].tab@[c]@[k]) == pre.reqs@[rr].tab@[c]@[k] by {
                        assert(self.reqs@[rr].tab@[c]@[k] == if trim_gone(pre, pre.reqs@[rr], (count - 1) as int, c, k) { Cell::Empty } else { pre.reqs@[rr].tab@[c]@[k] });
                    };
                }
            };
            lemma_snap_slot_frame(pre, *self);
            assert forall|rr: int| 0 <= rr < self.reqs@.len() && (#[trigger] self.reqs@[rr]).digests.is_some() implies {
                &&& rr < pre.reqs@.len()
                &&& self.reqs@[rr].digests == pre.reqs@[rr].digests
                &&& self.reqs@[rr].state == pre.reqs@[rr].state
                &&& self.reqs@[rr].salt@ == pre.reqs@[rr].salt@
                &&& self.reqs@[rr].rec@ == pre.reqs@[rr].rec@
                &&& self.reqs@[rr].inputs@ == pre.reqs@[rr].inputs@
            } by {
                if rr != request as int {
                    assert(self.reqs@[rr] == pre.reqs@[rr]);
                }
            };
            lemma_digests_frame(pre, *self);
            lemma_tail_count_same_shared(pre, *self);
            assert forall|i: int| 0 <= i < pre.reqs@.len() && (#[trigger] pre.reqs@[i]).state != RequestState::Free implies
                self.reqs@[i].state != RequestState::Free
            by {
                if i != request as int {
                    assert(self.reqs@[i] == pre.reqs@[i]);
                }
            };
            lemma_free_hint_frame(pre, *self);
        }
        let ghost mid = *self;
        self.emit(Output::Withdrawn { request, steps: 1, released, dropped });
        proof {
            lemma_stutter_keeps(pre, mid, *self);
            reveal(spec_withdraw);
        }
    }
}

} // verus!

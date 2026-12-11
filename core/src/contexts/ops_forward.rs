//! The device computes a step: `Forward`.
//!
//! The oldest step of a running request that has not run runs from the device's progress
//! (`spec_dev_n`, `spec_dev_rec`): it computes positions `base .. top` of every appended context
//! (and the drafter's chain through each context's `ahead`) and settles each overwritten value.
//! The layer records the step as run with the tokens the device reports past the device's
//! record (`Step::out`, the delta only); what the device wrote is ghost.

use vstd::prelude::*;

#[cfg(verus_keep_ghost)]
use crate::key::Key;

#[cfg(verus_keep_ghost)]
use super::keys::*;
use super::ops_basic::vacant_request;
#[cfg(verus_keep_ghost)]
use super::safety::{
    lemma_digests_frame, lemma_free_hint_frame, lemma_held_inv_frame, lemma_id_index_frame,
    lemma_shared_same_views, lemma_snap_frame, lemma_snap_slot_frame, lemma_tail_count_same_shared,
    spec_snaps_kept,
};
#[cfg(verus_keep_ghost)]
use super::spec::*;
use super::types::*;

verus! {

// ---------------------------------------------------------------------------
// Ghost results of a step's run
// ---------------------------------------------------------------------------

/// The tokens the device computed positions `0 ..= top` over (`Step::inputs`, length `top + 1`):
/// the record through the `m` positions that stood, and past them a fixed filler for the
/// proposals the device does not report (no invariant reads a position past `m`).
spec fn forward_inputs(record: Seq<Token>, m: int, top: int) -> Seq<Token> {
    record.subrange(0, m) + Seq::new((top + 1 - m) as nat, |_x: int| 0u32)
}

/// `p`'s private contents after its step runs over `base .. top` in the state `s`: each appended
/// context's positions `base .. top + ahead` hold the content over `record` where they stood
/// (below `m`), over `inputs` past them, and the drafter's chain past `top`.
spec fn forward_pval(
    s: Contexts,
    p: Request,
    base: int,
    top: int,
    m: int,
    record: Seq<Token>,
    inputs: Seq<Token>,
) -> Seq<Seq<Seq<Option<SpecContent>>>> {
    let b = s.block_size as int;
    Seq::new(
        s.decls@.len(),
        |c: int|
            Seq::new(
                s.num_indices as nat,
                |k: int|
                    Seq::new(
                        s.block_size as nat,
                        |j: int|
                            {
                                let decl = s.decls@[c];
                                let x = k * b + j;
                                if decl.kind == Kind::Append && base <= x && x < top + decl.ahead as int {
                                    if x < top {
                                        Some(
                                            pos_content(
                                                s.computation,
                                                c as nat,
                                                decl.by_content,
                                                decl.after as nat,
                                                if x < m { record } else { inputs },
                                                x,
                                            ),
                                        )
                                    } else {
                                        Some(draft_content(s.computation, c as nat))
                                    }
                                } else {
                                    p.pval@[c][k][j]
                                }
                            },
                    ),
            ),
    )
}

/// `p`'s private overwritten values after its step runs: each settles on the state after the `m`
/// positions that stood.
spec fn forward_lval(s: Contexts, p: Request, m: int, inputs: Seq<Token>) -> Seq<Option<SpecContent>> {
    Seq::new(
        s.decls@.len(),
        |c: int|
            if s.decls@[c].kind == Kind::Overwrite {
                Some(state_at(s.computation, c as nat, inputs, m))
            } else {
                p.lval@[c]
            },
    )
}

// ---------------------------------------------------------------------------
// Executable helpers
// ---------------------------------------------------------------------------

/// The number of `steps` that ran (`spec_ran_count`): the forwarded steps form a prefix.
fn ran_count(steps: &Vec<Step>) -> (i: usize)
    requires
        forall|a: int, j: int| 0 <= j < a < steps@.len() && steps@[a].forwarded ==> steps@[j].forwarded,
    ensures
        i as nat == spec_ran_count(steps@),
        i <= steps@.len(),
{
    proof {
        lemma_ran_count_props(steps@);
    }
    let mut i: usize = 0;
    while i < steps.len() && steps[i].forwarded
        invariant
            i <= steps@.len(),
            forall|j: int| 0 <= j < i ==> (#[trigger] steps@[j]).forwarded,
            spec_ran_count(steps@) <= steps@.len(),
            forall|j: int| 0 <= j < spec_ran_count(steps@) as int ==> (#[trigger] steps@[j]).forwarded,
            forall|j: int| spec_ran_count(steps@) as int <= j < steps@.len() ==> !(#[trigger] steps@[j]).forwarded,
        decreases steps@.len() - i,
    {
        i = i + 1;
    }
    proof {
        let rc = spec_ran_count(steps@) as int;
        if rc < i as int {
            assert(steps@[rc].forwarded);
        }
        if (i as int) < rc {
            assert(steps@[i as int].forwarded);
        }
    }
    i
}

/// The length of `req`'s record before its step `ran` (`spec_prev_record`), capped at `cap`:
/// the record and the deltas of the steps before it. Reads only those steps' delta lengths.
fn device_len(req: &Request, ran: usize, cap: usize) -> (len: usize)
    requires
        ran <= req.steps@.len(),
        forall|j: int| 0 <= j < ran ==>
            (#[trigger] req.steps@[j]).record@ == spec_prev_record(*req, j) + req.steps@[j].out@,
    ensures
        len as int == if spec_prev_record(*req, ran as int).len() < cap as int {
            spec_prev_record(*req, ran as int).len() as int
        } else {
            cap as int
        },
{
    let mut len: usize = if req.rec.len() < cap { req.rec.len() } else { cap };
    let mut j: usize = 0;
    while j < ran
        invariant
            j <= ran <= req.steps@.len(),
            forall|a: int| 0 <= a < ran ==>
                (#[trigger] req.steps@[a]).record@ == spec_prev_record(*req, a) + req.steps@[a].out@,
            len <= cap,
            len as int == if spec_prev_record(*req, j as int).len() < cap as int {
                spec_prev_record(*req, j as int).len() as int
            } else {
                cap as int
            },
        decreases ran - j,
    {
        // The record after step `j` is the one before it and the step's delta.
        let d = req.steps[j].out.len();
        len = if d >= cap - len { cap } else { len + d };
        proof {
            assert(spec_prev_record(*req, j + 1) == req.steps@[j as int].record@);
        }
        j = j + 1;
    }
    len
}

// ---------------------------------------------------------------------------
// Spec-level facts and the preservation of the invariant
// ---------------------------------------------------------------------------

/// The steps of a running request that ran form a prefix of its steps in flight.
proof fn lemma_steps_ordered(s: Contexts, r: int)
    requires
        s.step_inv(),
        0 <= r < s.reqs@.len(),
        s.reqs@[r].state == RequestState::Running,
    ensures
        forall|a: int, j: int|
            0 <= j < a < s.reqs@[r].steps@.len() && s.reqs@[r].steps@[a].forwarded
                ==> s.reqs@[r].steps@[j].forwarded,
{
    reveal(Contexts::step_inv);
}

/// The device's progress before step `j` of `p` lies between `p.n` and the bounds of the steps
/// before it, when each of those ran from the progress before it.
proof fn lemma_prev_n_bound(p: Request, j: int)
    requires
        0 <= j <= p.steps@.len(),
        forall|a: int| 0 <= a < j ==> {
            let st = #[trigger] p.steps@[a];
            &&& st.base as int == spec_prev_n(p, a)
            &&& st.top as int == st.base as int + st.bound as int
            &&& st.base < st.committed_pos
            &&& st.committed_pos <= st.top
        },
    ensures
        p.n as int <= spec_prev_n(p, j),
        spec_prev_n(p, j) <= p.n as int + spec_sum_bounds(p.steps@.subrange(0, j)) as int,
    decreases j,
{
    if j > 0 {
        lemma_prev_n_bound(p, j - 1);
        assert(p.steps@.subrange(0, j).drop_last() =~= p.steps@.subrange(0, j - 1));
        assert(p.steps@.subrange(0, j).last() == p.steps@[j - 1]);
    } else {
        assert(p.steps@.subrange(0, 0).len() == 0);
    }
}

/// What the invariant states of the step `Forward` runs (step `i`, the oldest that has not run):
/// the steps before it ran, each extending the record before it by its delta; the device's
/// progress is the one step `i` follows, lies in `n .. dev_rec.len()`, and the step's bound past
/// it stays within the reservation (`Upper(r) <= max_len`).
proof fn lemma_forward_step_facts(s: Contexts, r: int)
    requires
        s.state_wf(),
        0 <= r < s.reqs@.len(),
        s.reqs@[r].state == RequestState::Running,
        (spec_ran_count(s.reqs@[r].steps@) as int) < s.reqs@[r].steps@.len(),
    ensures
        ({
            let p = s.reqs@[r];
            let i = spec_ran_count(p.steps@) as int;
            &&& forall|j: int| 0 <= j < i ==> (#[trigger] p.steps@[j]).forwarded
            &&& forall|j: int| i <= j < p.steps@.len() ==> !(#[trigger] p.steps@[j]).forwarded
            &&& forall|j: int| 0 <= j < i ==>
                (#[trigger] p.steps@[j]).record@ == spec_prev_record(p, j) + p.steps@[j].out@
            &&& spec_dev_n(p) == spec_prev_n(p, i)
            &&& spec_dev_rec(p) == spec_prev_record(p, i)
            &&& p.n as int <= spec_dev_n(p)
            &&& spec_dev_n(p) < spec_dev_rec(p).len()
            &&& spec_dev_n(p) + p.steps@[i].bound as int <= spec_upper(p)
            &&& spec_upper(p) <= s.max_len as int
            &&& 1 <= p.steps@[i].bound
        }),
{
    reveal(Contexts::step_inv);
    let p = s.reqs@[r];
    let i = spec_ran_count(p.steps@) as int;
    let n = p.steps@.len() as int;
    lemma_ran_count_props(p.steps@);

    assert forall|j: int| 0 <= j < i implies
        (#[trigger] p.steps@[j]).record@ == spec_prev_record(p, j) + p.steps@[j].out@
    by {
        assert(p.steps@[j].forwarded);
    };
    assert forall|a: int| 0 <= a < i implies {
        let st = #[trigger] p.steps@[a];
        &&& st.base as int == spec_prev_n(p, a)
        &&& st.top as int == st.base as int + st.bound as int
        &&& st.base < st.committed_pos
        &&& st.committed_pos <= st.top
    } by {
        assert(p.steps@[a].forwarded);
    };
    lemma_prev_n_bound(p, i);

    // `Upper(r)` reaches past every step's bound, in particular past step `i`'s.
    assert(p.steps@.subrange(0, i + 1).drop_last() =~= p.steps@.subrange(0, i));
    assert(p.steps@.subrange(0, i + 1).last() == p.steps@[i]);
    lemma_sum_bounds_subrange_mono(p.steps@, i + 1, n);
    assert(p.steps@.subrange(0, n) =~= p.steps@);

    if i > 0 {
        assert(p.steps@[i - 1].forwarded);
    }
    assert(p.steps@[i].bound >= 1);
}

/// A position's content over a record is its content over any extension of the record, when the
/// record holds the tokens the content reads (`x + 1 + after`).
proof fn lemma_pos_content_extend(
    computation: Key,
    c: nat,
    by_content: bool,
    after: nat,
    s: Seq<Token>,
    d: Seq<Token>,
    x: int,
)
    requires
        0 <= x,
        x + 1 + after <= s.len(),
    ensures
        pos_content(computation, c, by_content, after, s, x) == pos_content(computation, c, by_content, after, s + d, x),
{
    if by_content {
        assert((s + d)[x] == s[x]);
        assert(seq![(s + d)[x]] =~= seq![s[x]]);
    } else {
        assert((s + d).subrange(0, x + 1 + after) =~= s.subrange(0, x + 1 + after));
    }
}

/// The request `Forward` changes keeps everything but the step it records and its private
/// contents: its steps are its old ones with step `i` run, so the device's progress is now step
/// `i`'s, and its reservation (`Upper(r)`) is unchanged.
proof fn lemma_forward_progress(pre: Contexts, post: Contexts, r: usize, tokens: Seq<Token>)
    requires
        pre.state_wf(),
        spec_forward(pre, post, r, tokens),
    ensures
        ({
            let p = pre.reqs@[r as int];
            let q = post.reqs@[r as int];
            let i = spec_ran_count(p.steps@) as int;
            let t = q.steps@[i];
            &&& (r as int) < pre.reqs@.len()
            &&& p.state == RequestState::Running
            &&& 0 <= i < p.steps@.len()
            &&& q.steps@ == p.steps@.update(i, t)
            &&& spec_ran_count(q.steps@) == (i + 1) as nat
            &&& forall|a: int, j: int|
                0 <= j < a < q.steps@.len() && q.steps@[a].forwarded ==> q.steps@[j].forwarded
            &&& spec_upper(q) == spec_upper(p)
            &&& spec_dev_n(q) == t.committed_pos as int
            &&& spec_dev_rec(q) == t.record@
        }),
{
    reveal(spec_forward);
    let p = pre.reqs@[r as int];
    let q = post.reqs@[r as int];
    let i = spec_ran_count(p.steps@) as int;
    let t = q.steps@[i];
    lemma_steps_ordered(pre, r as int);
    assert(q.steps@ =~= p.steps@.update(i, t));
    lemma_ran_count_update_fwd(p.steps@, i, t);
    lemma_sum_bounds_update(p.steps@, i, t);
}

/// The step `Forward` records holds its run: it ran from the progress the step before it left,
/// extends that record by its delta and stops inside it.
proof fn lemma_forward_recorded(pre: Contexts, post: Contexts, r: usize, tokens: Seq<Token>)
    requires
        pre.state_wf(),
        spec_forward(pre, post, r, tokens),
    ensures
        ({
            let p = pre.reqs@[r as int];
            let q = post.reqs@[r as int];
            let i = spec_ran_count(p.steps@) as int;
            let s = p.steps@[i];
            let t = q.steps@[i];
            &&& t.bound == s.bound
            &&& t.placed
            &&& t.forwarded
            &&& t.base as int == spec_dev_n(p)
            &&& t.base as int == spec_prev_n(q, i)
            &&& t.top as int == t.base as int + t.bound as int
            &&& t.base < t.committed_pos
            &&& t.committed_pos <= t.top
            &&& t.inputs@.len() == t.top as int + 1
            &&& spec_prev_record(q, i) == spec_dev_rec(p)
            &&& t.record@ == spec_dev_rec(p) + t.out@
            &&& (t.committed_pos as int) < t.record@.len()
            &&& t.record@.subrange(0, t.committed_pos as int) == t.inputs@.subrange(0, t.committed_pos as int)
        }),
{
    reveal(spec_forward);
    lemma_forward_progress(pre, post, r, tokens);
    lemma_forward_step_facts(pre, r as int);
    let p = pre.reqs@[r as int];
    let q = post.reqs@[r as int];
    let i = spec_ran_count(p.steps@) as int;
    let s = p.steps@[i];
    let t = q.steps@[i];
    let base = spec_dev_n(p);
    let top = base + s.bound as int;
    let dev = spec_dev_rec(p);
    let l = dev.len() as int;

    if i > 0 {
        assert(q.steps@[i - 1] == p.steps@[i - 1]);
    }
    if top < l {
        assert(tokens.len() == 0);
        assert(t.out@ =~= Seq::<Token>::empty());
        assert(dev + t.out@ =~= dev);
    } else {
        assert(t.out@ == tokens);
    }
    assert(t.record@.subrange(0, t.committed_pos as int) =~= t.inputs@.subrange(0, t.committed_pos as int));
}

/// `Forward` preserves `config_wf` and `shared_inv`.
proof fn lemma_forward_config(pre: Contexts, post: Contexts, r: usize, tokens: Seq<Token>)
    requires
        pre.state_wf(),
        spec_forward(pre, post, r, tokens),
    ensures
        post.config_wf(),
        post.shared_inv(),
{
    reveal(spec_forward);
    let p = pre.reqs@[r as int];
    let q = post.reqs@[r as int];
    let nc = pre.decls@.len() as int;
    let ni = pre.num_indices as int;
    lemma_shared_same_views(pre, post);

    assert(spec_req_shape(q, nc, ni, pre.block_size as nat));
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
        if rr != r as int {
            assert(post.reqs@[rr] == pre.reqs@[rr]);
        }
    };
    assert(post.config_wf());

    assert forall|g: int, d: crate::key::Key| #[trigger] post.has(g, d) implies {
        let e = post.entry(g, d);
        &&& e.val@.len() == post.block_size as int
        &&& e.val@ =~= key_content(e.spec_key(), post.block_size as nat)
        &&& e.form != KeyForm::Content ==> post.ever@.contains(e.tokens@)
    } by {
        assert(pre.has(g, d));
    };
    assert forall|g1: int, d1: crate::key::Key, g2: int, d2: crate::key::Key|
        #[trigger] post.has(g1, d1) && #[trigger] post.has(g2, d2)
        && post.entry(g1, d1).id.is_some()
        && post.entry(g1, d1).id == post.entry(g2, d2).id implies g1 == g2 && d1 == d2
    by {
        assert(pre.has(g1, d1) && pre.has(g2, d2));
    };
}

/// `Forward` preserves `req_inv`: every position the step writes lies in a private block of the
/// request (C9: `n <= base` and `top + ahead <= UpperC(r)`), so a block it does not hold stays
/// blank.
proof fn lemma_forward_req(pre: Contexts, post: Contexts, r: usize, tokens: Seq<Token>)
    requires
        pre.state_wf(),
        spec_forward(pre, post, r, tokens),
    ensures
        post.req_inv(),
{
    reveal(spec_forward);
    lemma_shared_same_views(pre, post);
    lemma_forward_step_facts(pre, r as int);
    lemma_forward_progress(pre, post, r, tokens);
    let p = pre.reqs@[r as int];
    let q = post.reqs@[r as int];
    let i = spec_ran_count(p.steps@) as int;
    let base = spec_dev_n(p);
    let top = base + p.steps@[i].bound as int;
    let b = pre.block_size as int;
    let nc = pre.decls@.len() as int;
    let ni = pre.num_indices as int;

    // C9 holds of `p` (step_inv), and every write lies in a private block.
    assert forall|c: int, k: int| 0 <= c < nc && 0 <= k < ni && #[trigger] q.tab@[c]@[k] != Cell::Own implies
        q.pval@[c][k] =~= blank_val(pre.block_size as nat)
    by {
        assert(p.pval@[c][k] =~= blank_val(pre.block_size as nat));
        assert forall|j: int| 0 <= j < b implies #[trigger] q.pval@[c][k][j] == p.pval@[c][k][j] by {
            let decl = pre.decls@[c];
            let x = k * b + j;
            if decl.kind == Kind::Append && base <= x && x < top + decl.ahead as int {
                assert((k + 1) * b == k * b + b) by (nonlinear_arith);
                assert(step_index(k, p.n as int, spec_upper_c(p, decl.ahead as nat), b));
                reveal(Contexts::step_inv);
                assert(p.tab@[c]@[k] == Cell::Own);
            }
        };
    };

    assert forall|rr: int| 0 <= rr < post.reqs@.len() implies {
        let req = #[trigger] post.reqs@[rr];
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
        assert(pre.reqs@[rr] == pre.reqs@[rr]);
        if rr != r as int {
            assert(post.reqs@[rr] == pre.reqs@[rr]);
        } else {
            assert forall|c: int| 0 <= c < post.decls@.len() implies {
                let d = #[trigger] post.decls@[c];
                &&& d.kind == Kind::Append ==> !q.live@[c] && q.lval@[c].is_none()
                &&& d.kind == Kind::Overwrite ==> q.live@[c] && q.lval@[c].is_some()
            } by {
                assert(pre.decls@[c] == post.decls@[c]);
            };
            assert forall|c: int, k: int| 0 <= c < post.decls@.len() && 0 <= k < post.num_indices as int implies
                match #[trigger] q.tab@[c]@[k] {
                    Cell::Empty => true,
                    Cell::Own => post.decls@[c].kind == Kind::Append
                        && k * b < spec_upper_c(q, post.decls@[c].ahead as nat),
                    Cell::Shared(d) => post.has(q.group as int, d)
                        && (post.decls@[c].kind == Kind::Append ==> (k + 1) * b <= q.n as int),
                }
            by {
                assert(p.tab@[c]@[k] == q.tab@[c]@[k]);
            };
        }
    };
}

/// `Forward` preserves `step_inv`: C9 keeps its reservation, the steps that ran stay a prefix,
/// and the step it records holds its run over the record the step before it left.
proof fn lemma_forward_step(pre: Contexts, post: Contexts, r: usize, tokens: Seq<Token>)
    requires
        pre.state_wf(),
        spec_forward(pre, post, r, tokens),
    ensures
        post.step_inv(),
{
    reveal(spec_forward);
    lemma_forward_step_facts(pre, r as int);
    lemma_forward_progress(pre, post, r, tokens);
    lemma_forward_recorded(pre, post, r, tokens);
    reveal(Contexts::step_inv);
    let p = pre.reqs@[r as int];
    let q = post.reqs@[r as int];
    let i = spec_ran_count(p.steps@) as int;
    let b = pre.block_size as int;

    assert forall|rr: int|
        0 <= rr < post.reqs@.len() && (#[trigger] post.reqs@[rr]).state == RequestState::Running implies {
        let req = post.reqs@[rr];
        &&& forall|c: int, k: int|
            0 <= c < post.decls@.len()
            && post.decls@[c].kind == Kind::Append
            && 0 <= k < post.num_indices as int
            && step_index(k, req.n as int, spec_upper_c(req, post.decls@[c].ahead as nat), b) ==>
            #[trigger] req.tab@[c]@[k] == Cell::Own
        &&& forall|a: int, j: int|
            0 <= j < a < req.steps@.len() && req.steps@[a].forwarded ==> req.steps@[j].forwarded
        &&& forall|a: int, j: int|
            0 <= j < a < req.steps@.len() && req.steps@[a].placed ==> req.steps@[j].placed
        &&& forall|j: int| 0 <= j < req.steps@.len() ==> {
            let s = #[trigger] req.steps@[j];
            let prev_rec = spec_prev_record(req, j);
            &&& 1 <= s.bound <= post.max_len
            &&& !s.placed ==> s.bound <= s.asked && s.asked <= post.max_len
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
    } by {
        assert(pre.reqs@[rr] == pre.reqs@[rr]);
        if rr != r as int {
            assert(post.reqs@[rr] == pre.reqs@[rr]);
        } else {
            assert forall|c: int, k: int|
                0 <= c < post.decls@.len()
                && post.decls@[c].kind == Kind::Append
                && 0 <= k < post.num_indices as int
                && step_index(k, q.n as int, spec_upper_c(q, post.decls@[c].ahead as nat), b) implies
                #[trigger] q.tab@[c]@[k] == Cell::Own
            by {
                assert(p.tab@[c]@[k] == q.tab@[c]@[k]);
            };
            assert forall|a: int, j: int|
                0 <= j < a < q.steps@.len() && q.steps@[a].placed implies q.steps@[j].placed
            by {
                assert(p.steps@[i].placed);
                if a != i {
                    assert(q.steps@[a] == p.steps@[a]);
                }
                if j != i {
                    assert(q.steps@[j] == p.steps@[j]);
                }
            };
            assert forall|j: int| 0 <= j < q.steps@.len() implies {
                let s = #[trigger] q.steps@[j];
                let prev_rec = spec_prev_record(q, j);
                &&& 1 <= s.bound <= post.max_len
                &&& !s.placed ==> s.bound <= s.asked && s.asked <= post.max_len
                &&& s.forwarded ==> s.placed
                &&& !s.forwarded ==> s.out@.len() == 0
                &&& s.forwarded ==> {
                    &&& s.base as int == spec_prev_n(q, j)
                    &&& s.top as int == s.base as int + s.bound as int
                    &&& s.base < s.committed_pos
                    &&& s.committed_pos <= s.top
                    &&& s.inputs@.len() == s.top as int + 1
                    &&& s.record@ =~= prev_rec + s.out@
                    &&& (s.committed_pos as int) < s.record@.len()
                    &&& s.record@.subrange(0, s.committed_pos as int) =~= s.inputs@.subrange(0, s.committed_pos as int)
                }
            } by {
                assert(p.steps@[j] == p.steps@[j]);
                if j != i {
                    assert(q.steps@[j] == p.steps@[j]);
                    if 0 < j && j <= i {
                        assert(q.steps@[j - 1] == p.steps@[j - 1]);
                    }
                } else {
                    assert(p.steps@[i].bound <= pre.max_len);
                }
            };
        }
    };
}

/// `Forward` preserves `content_inv`: a position below the old progress keeps its content, since
/// the new device record extends the old one past every token it reads (`x + 1 + after`); one the
/// step computed through the positions that stood holds the content of the record it leaves; each
/// overwritten value is the state after them.
proof fn lemma_forward_content(pre: Contexts, post: Contexts, r: usize, tokens: Seq<Token>)
    requires
        pre.state_wf(),
        spec_forward(pre, post, r, tokens),
    ensures
        post.content_inv(),
{
    reveal(spec_forward);
    lemma_forward_step_facts(pre, r as int);
    lemma_forward_progress(pre, post, r, tokens);
    lemma_forward_recorded(pre, post, r, tokens);
    reveal(Contexts::content_inv);
    let p = pre.reqs@[r as int];
    let q = post.reqs@[r as int];
    let i = spec_ran_count(p.steps@) as int;
    let t = q.steps@[i];
    let base = spec_dev_n(p);
    let top = base + p.steps@[i].bound as int;
    let dev = spec_dev_rec(p);
    let m = t.committed_pos as int;
    let b = pre.block_size as int;
    let ni = pre.num_indices as int;
    let bound_len = (pre.max_len as int) + (pre.max_ahead as int);

    assert forall|rr: int|
        0 <= rr < post.reqs@.len() && (#[trigger] post.reqs@[rr]).state == RequestState::Running implies {
        let req = post.reqs@[rr];
        let dn = spec_dev_n(req);
        let drec = spec_dev_rec(req);
        &&& forall|c: int, x: int|
            0 <= c < post.decls@.len()
            && post.decls@[c].kind == Kind::Append
            && 0 <= x < dn
            && #[trigger] req.tab@[c]@[block_of(x, b)] == Cell::Own ==>
            req.pval@[c][block_of(x, b)][slot_of(x, b)] == Some(pos_content(
                post.computation,
                c as nat,
                post.decls@[c].by_content,
                post.decls@[c].after as nat,
                drec,
                x,
            ))
        &&& forall|c: int, k: int|
            0 <= c < post.decls@.len()
            && post.decls@[c].kind == Kind::Append
            && 0 <= k < post.num_indices as int ==>
            match #[trigger] req.tab@[c]@[k] {
                Cell::Shared(d) => d.0@ == spec_block_digest(
                    post.computation,
                    c as nat,
                    post.decls@[c].by_content,
                    post.decls@[c].after as nat,
                    req.salt@,
                    req.rec@, req.inputs@,
                    k,
                    post.block_size as nat,
                ),
                _ => true,
            }
        &&& forall|c: int|
            0 <= c < post.decls@.len() && post.decls@[c].kind == Kind::Overwrite ==>
            #[trigger] req.lval@[c] == Some(state_at(post.computation, c as nat, drec, dn))
    } by {
        assert(pre.reqs@[rr] == pre.reqs@[rr]);
        if rr != r as int {
            assert(post.reqs@[rr] == pre.reqs@[rr]);
        } else {
            assert forall|c: int, x: int|
                0 <= c < post.decls@.len()
                && post.decls@[c].kind == Kind::Append
                && 0 <= x < m
                && #[trigger] q.tab@[c]@[block_of(x, b)] == Cell::Own implies
                q.pval@[c][block_of(x, b)][slot_of(x, b)] == Some(pos_content(
                    post.computation,
                    c as nat,
                    post.decls@[c].by_content,
                    post.decls@[c].after as nat,
                    t.record@,
                    x,
                ))
            by {
                let decl = pre.decls@[c];
                lemma_div_mod_bounds(x, b, bound_len, ni);
                let k = block_of(x, b);
                let j = slot_of(x, b);
                assert(q.pval@[c][k][j] == if decl.kind == Kind::Append && base <= k * b + j
                    && k * b + j < top + decl.ahead as int
                {
                    if k * b + j < top {
                        Some(pos_content(
                            pre.computation,
                            c as nat,
                            decl.by_content,
                            decl.after as nat,
                            if k * b + j < m { t.record@ } else { t.inputs@ },
                            k * b + j,
                        ))
                    } else {
                        Some(draft_content(pre.computation, c as nat))
                    }
                } else {
                    p.pval@[c][k][j]
                });
                if x < base {
                    // Written by a step that ran before: the record extends past its tokens.
                    assert(p.tab@[c]@[block_of(x, b)] == Cell::Own);
                    assert(p.pval@[c][k][j] == Some(pos_content(
                        pre.computation,
                        c as nat,
                        decl.by_content,
                        decl.after as nat,
                        dev,
                        x,
                    )));
                    assert(pre.decl_ok(decl));
                    lemma_pos_content_extend(
                        pre.computation,
                        c as nat,
                        decl.by_content,
                        decl.after as nat,
                        dev,
                        t.out@,
                        x,
                    );
                }
            };
            assert forall|c: int, k: int|
                0 <= c < post.decls@.len()
                && post.decls@[c].kind == Kind::Append
                && 0 <= k < post.num_indices as int implies
                match #[trigger] q.tab@[c]@[k] {
                    Cell::Shared(d) => d.0@ == spec_block_digest(
                        post.computation,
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
                assert(p.tab@[c]@[k] == q.tab@[c]@[k]);
            };
            assert forall|c: int|
                0 <= c < post.decls@.len() && post.decls@[c].kind == Kind::Overwrite implies
                #[trigger] q.lval@[c] == Some(state_at(post.computation, c as nat, t.record@, m))
            by {
                assert(state_at(pre.computation, c as nat, t.inputs@, m)
                    == state_at(pre.computation, c as nat, t.record@, m));
            };
        }
    };
}

/// `Forward` preserves `retained_inv`: no cell and no committed position changes.
proof fn lemma_forward_retained(pre: Contexts, post: Contexts, r: usize, tokens: Seq<Token>)
    requires
        pre.state_wf(),
        spec_forward(pre, post, r, tokens),
    ensures
        post.retained_inv(),
{
    reveal(spec_forward);
    reveal(Contexts::retained_inv);
    let q = post.reqs@[r as int];
    assert forall|rr: int|
        0 <= rr < post.reqs@.len() && (#[trigger] post.reqs@[rr]).state == RequestState::Running implies {
        let req = post.reqs@[rr];
        forall|c: int, x: int|
            0 <= c < post.decls@.len()
            && post.decls@[c].kind == Kind::Append
            && 0 <= x < req.n as int
            && reads_pos(post.decls@[c].window as nat, req.n as nat, x as nat) ==>
            #[trigger] req.tab@[c]@[block_of(x, post.block_size as int)] != Cell::Empty
    } by {
        assert(pre.reqs@[rr] == pre.reqs@[rr]);
        if rr != r as int {
            assert(post.reqs@[rr] == pre.reqs@[rr]);
        } else {
            assert(q.tab@ == pre.reqs@[rr].tab@);
        }
    };
}

/// `Forward` preserves the invariant, and satisfies C7 (`HandoffKeeps`), C8 (`FaultKeeps`) and
/// C11 (`Recorded`): it moves no request between groups, keeps every request running with its
/// committed positions, and changes no record.
pub(crate) proof fn lemma_forward_preserves(pre: Contexts, post: Contexts, r: usize, tokens: Seq<Token>)
    requires
        pre.state_wf(),
        spec_forward(pre, post, r, tokens),
    ensures
        post.state_wf(),
        spec_handoff_keeps(pre, post),
        spec_fault_keeps(pre, post),
        spec_recorded(pre, post),
{
    lemma_forward_config(pre, post, r, tokens);
    lemma_forward_req(pre, post, r, tokens);
    lemma_forward_step(pre, post, r, tokens);
    lemma_forward_content(pre, post, r, tokens);
    lemma_forward_retained(pre, post, r, tokens);

    reveal(spec_forward);
    // The request keeps its cells, committed positions and record.
    assert forall|rr: int| 0 <= rr < post.reqs@.len() && (#[trigger] post.reqs@[rr]).state == RequestState::Running implies {
        &&& rr < pre.reqs@.len()
        &&& spec_snaps_kept(pre.decls@, pre.num_indices as int, pre.reqs@[rr], post.reqs@[rr])
    } by {
        if rr != r as int {
            assert(post.reqs@[rr] == pre.reqs@[rr]);
        }
        assert(post.reqs@[rr].rec@.subrange(0, pre.reqs@[rr].rec@.len() as int) =~= pre.reqs@[rr].rec@);
    };
    lemma_snap_frame(pre, post);
    assert forall|rr: int| 0 <= rr < pre.reqs@.len() && rr < post.reqs@.len() implies
        post.reqs@[rr].state == (#[trigger] pre.reqs@[rr]).state
        && post.reqs@[rr].n == pre.reqs@[rr].n
        && post.reqs@[rr].group == pre.reqs@[rr].group
        && post.reqs@[rr].rec@ == pre.reqs@[rr].rec@
    by {
        if rr != r as int {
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

/// A step `Forward` ran stays run when only the output queue changes after it.
proof fn lemma_forward_stutter(pre: Contexts, mid: Contexts, post: Contexts, r: usize, tokens: Seq<Token>)
    requires
        spec_forward(pre, mid, r, tokens),
        spec_stutter(mid, post),
    ensures
        spec_forward(pre, post, r, tokens),
{
    reveal(spec_forward);
    assert forall|g: int| 0 <= g < pre.shared@.len() implies #[trigger] spec_group_same(pre, post, g) by {
        assert(spec_group_same(pre, mid, g));
        assert(spec_group_same(mid, post, g));
    };
}

// ---------------------------------------------------------------------------
// The operation
// ---------------------------------------------------------------------------

/// After `forward` updates request `request`'s step and ghost contents in place, `spec_forward`
/// and every invariant of `Contexts::wf` hold of `post`.
proof fn lemma_forward_wf(pre: Contexts, post: Contexts, request: usize, delta: Seq<Token>)
    requires
        pre.wf(),
        (request as int) < pre.reqs@.len(),
        pre.reqs@[request as int].state == RequestState::Running,
        post.shared@ == pre.shared@,
        post.by_id == pre.by_id,
        post.held@ == pre.held@,
        post.holders@ == pre.holders@,
        post.unheld_named@ == pre.unheld_named@,
        post.tail_count@ == pre.tail_count@,
        post.free_hint == pre.free_hint,
        post.decls@ == pre.decls@,
        post.block_size == pre.block_size,
        post.max_len == pre.max_len,
        post.max_bound == pre.max_bound,
        post.max_in_flight == pre.max_in_flight,
        post.max_ahead == pre.max_ahead,
        post.num_indices == pre.num_indices,
        post.computation == pre.computation,
        post.publishing == pre.publishing,
        post.ever@ == pre.ever@,
        post.pubs@ == pre.pubs@,
        post.skipped@ == pre.skipped@,
        post.tier == pre.tier,
        post.outputs == pre.outputs,
        post.reqs@.len() == pre.reqs@.len(),
        forall|rr: int| 0 <= rr < pre.reqs@.len() && rr != request as int ==>
            (#[trigger] post.reqs@[rr]) == pre.reqs@[rr],
        post.reqs@[request as int].state == pre.reqs@[request as int].state,
        post.reqs@[request as int].group == pre.reqs@[request as int].group,
        post.reqs@[request as int].tab@ == pre.reqs@[request as int].tab@,
        post.reqs@[request as int].snap_slot@ == pre.reqs@[request as int].snap_slot@,
        post.reqs@[request as int].digests == pre.reqs@[request as int].digests,
        post.reqs@[request as int].salt@ == pre.reqs@[request as int].salt@,
        post.reqs@[request as int].rec@ == pre.reqs@[request as int].rec@,
        post.reqs@[request as int].inputs@ == pre.reqs@[request as int].inputs@,
        spec_forward(pre, post, request, delta),
    ensures
        post.wf(),
{
    lemma_forward_preserves(pre, post, request, delta);
    lemma_id_index_frame(pre, post);
    assert forall|rr: int, c: int, k: int|
        0 <= rr < post.reqs@.len()
        && post.reqs@[rr].state == RequestState::Running
        && 0 <= c < post.decls@.len()
        && 0 <= k < post.num_indices as int implies
        match #[trigger] post.reqs@[rr].tab@[c]@[k] {
            Cell::Shared(d) => pre.cell_holds_shared(post.reqs@[rr].group as int, d, rr, c, k),
            _ => true,
        }
    by {
        if rr != request as int {
            assert(post.reqs@[rr] == pre.reqs@[rr]);
        } else {
            assert(post.reqs@[rr].tab@ == pre.reqs@[rr].tab@);
        }
    };
    assert forall|g: int, d: crate::key::Key, rr: int, c: int, k: int|
        #[trigger] pre.cell_holds_shared(g, d, rr, c, k) implies post.cell_holds_shared(g, d, rr, c, k)
    by {
        if rr != request as int {
            assert(post.reqs@[rr] == pre.reqs@[rr]);
        } else {
            assert(post.reqs@[rr].tab@ == pre.reqs@[rr].tab@);
        }
    };
    lemma_held_inv_frame(pre, post);
    assert forall|rr: int|
        0 <= rr < post.reqs@.len() && (#[trigger] post.reqs@[rr]).state == RequestState::Running
    implies {
        &&& rr < pre.reqs@.len()
        &&& pre.reqs@[rr].state == RequestState::Running
        &&& post.reqs@[rr].snap_slot@ == pre.reqs@[rr].snap_slot@
        &&& forall|c: int, k: int|
            0 <= c < post.decls@.len()
            && post.decls@[c].kind == Kind::Overwrite
            && 0 <= k < post.num_indices as int
            ==> (#[trigger] post.reqs@[rr].tab@[c]@[k]) == pre.reqs@[rr].tab@[c]@[k]
    } by {
        if rr != request as int {
            assert(post.reqs@[rr] == pre.reqs@[rr]);
        } else {
            assert(post.reqs@[rr].tab@ == pre.reqs@[rr].tab@);
            assert(post.reqs@[rr].snap_slot@ == pre.reqs@[rr].snap_slot@);
        }
    };
    lemma_snap_slot_frame(pre, post);
    assert forall|rr: int| 0 <= rr < post.reqs@.len() && (#[trigger] post.reqs@[rr]).digests.is_some() implies {
        &&& rr < pre.reqs@.len()
        &&& post.reqs@[rr].digests == pre.reqs@[rr].digests
        &&& post.reqs@[rr].state == pre.reqs@[rr].state
        &&& post.reqs@[rr].salt@ == pre.reqs@[rr].salt@
        &&& post.reqs@[rr].rec@ == pre.reqs@[rr].rec@
        &&& post.reqs@[rr].inputs@ == pre.reqs@[rr].inputs@
    } by {
        if rr != request as int {
            assert(post.reqs@[rr] == pre.reqs@[rr]);
        }
    };
    lemma_digests_frame(pre, post);
    lemma_tail_count_same_shared(pre, post);
    assert forall|i: int| 0 <= i < pre.reqs@.len() && (#[trigger] pre.reqs@[i]).state != RequestState::Free implies
        post.reqs@[i].state != RequestState::Free
    by {
        if i != request as int {
            assert(post.reqs@[i] == pre.reqs@[i]);
        }
    };
    lemma_free_hint_frame(pre, post);
}

impl Contexts {
    /// `Input::Forward`: the device ran `request`'s oldest step that had not run, from the
    /// device's progress (`spec_dev_n`, `spec_dev_rec`) through the step's bound, and reports
    /// `tokens`, what the step's record holds past the device's record: none when that record
    /// already reaches past the bound (`top < dev_rec.len()`), else the tokens that stood and the
    /// one sampled after them (`1 ..= top - dev_rec.len() + 1`).
    ///
    /// Records the step as run (`base`, `top`, `committed_pos`, and `tokens` as its delta) and
    /// emits `Forwarded`; the device's writes to the request's private positions and overwritten
    /// values are ghost. An input that cannot run is rejected and changes nothing else. Reads
    /// only the steps that ran (to measure the device's record) and changes only the step it
    /// records.
    #[verifier::spinoff_prover]
    pub(crate) fn forward(&mut self, request: usize, tokens: Vec<Token>)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            spec_forward(*old(self), *final(self), request, tokens@) || spec_stutter(*old(self), *final(self)),
    {
        // The step changes no shared block: the catalogue's invariant is carried, not read.
        hide(Contexts::shared_inv);
        let ghost pre = *self;
        let ghost delta = tokens@;

        if request >= self.reqs.len() || !matches!(self.reqs[request].state, RequestState::Running) {
            self.emit(Output::Rejected { reason: "forward: request is not running" });
            return;
        }

        // The oldest step that has not run must exist and be placed (C6).
        proof {
            lemma_steps_ordered(pre, request as int);
        }
        let i = ran_count(&self.reqs[request].steps);
        if i >= self.reqs[request].steps.len() {
            self.emit(Output::Rejected { reason: "forward: no step left to run" });
            return;
        }
        if !self.reqs[request].steps[i].placed {
            self.emit(Output::Rejected { reason: "forward: step not placed" });
            return;
        }
        proof {
            lemma_forward_step_facts(pre, request as int);
        }
        let ghost p = pre.reqs@[request as int];
        let ghost dev = spec_dev_rec(p);

        // It runs from the device's progress through its bound: `top <= Upper(r) <= max_len`, so
        // `top + 1` does not overflow (`config_wf`).
        let base = if i == 0 {
            self.reqs[request].n
        } else {
            self.reqs[request].steps[i - 1].committed_pos
        };
        let top = base + self.reqs[request].steps[i].bound;
        let cap = top + 1;

        // The device record's length matters only through `top + 1`: past `top` the step computed
        // over recorded tokens alone and reports none.
        let len = device_len(&self.reqs[request], i, cap);
        let behind = len > top;
        let fits = if behind {
            tokens.len() == 0
        } else {
            1 <= tokens.len() && tokens.len() <= cap - len
        };
        if !fits {
            self.emit(Output::Rejected { reason: "forward: tokens do not match the step" });
            return;
        }

        // The positions that stood: through the bound when the record reaches past it, else the
        // record's and the reported ones but the token sampled after them.
        let m = if behind { top } else { len + (tokens.len() - 1) };
        let ghost record = dev + delta;
        let ghost inputs = forward_inputs(record, m as int, top as int);
        proof {
            if behind {
                assert(delta =~= Seq::<Token>::empty());
                assert(record =~= dev);
            }
            assert(inputs.subrange(0, m as int) =~= record.subrange(0, m as int));
        }

        // Record the step as run, in place: take the request out of its slot, replace step `i`
        // (moving the reported delta in), set the ghost contents the device wrote, and put the
        // request back.
        let mut req = vacant_request();
        self.reqs.set_and_swap(request, &mut req);
        proof {
            assert(req == p);
        }
        let ran = Step {
            bound: req.steps[i].bound,
            asked: req.steps[i].asked,
            placed: true,
            pipelined: req.steps[i].pipelined,
            forwarded: true,
            base,
            top,
            committed_pos: m,
            out: tokens,
            inputs: Ghost(inputs),
            record: Ghost(record),
        };
        req.steps.set(i, ran);
        req.pval = Ghost(forward_pval(pre, p, base as int, top as int, m as int, record, inputs));
        req.lval = Ghost(forward_lval(pre, p, m as int, inputs));
        proof {
            // The record, its inputs, its chain and its group are the request's own.
            assert(spec_same_record(req, p));
        }
        self.reqs.set_and_swap(request, &mut req);

        proof {
            assert(spec_forward(pre, *self, request, delta)) by {
                reveal(spec_forward);
                assert forall|rr: int| 0 <= rr < pre.reqs@.len() && rr != request as int implies
                    (#[trigger] self.reqs@[rr]) == pre.reqs@[rr]
                by {};
                assert forall|g: int| 0 <= g < pre.shared@.len() implies
                    #[trigger] spec_group_same(pre, *self, g)
                by {};
            };
            lemma_forward_wf(pre, *self, request, delta);
        }
        let ghost mid = *self;
        self.emit(Output::Forwarded { request });
        proof {
            lemma_forward_stutter(pre, mid, *self, request, delta);
        }
    }
}

} // verus!

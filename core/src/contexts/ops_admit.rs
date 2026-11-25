//! Admission: `Admit`.
//!
//! A waiting request starts at the deepest block-aligned depth inside its record that every
//! context reaches in its group (`Contexts.tla` `Start`). There it maps the shared blocks each
//! appended context still reads and the snapshot of each overwritten context, whose private
//! copy-on-write value it then holds.
//!
//! Reaching is not monotone in the depth (a window reads only its last blocks, and snapshots
//! exist only at the boundaries some request published), so the start is the deepest depth in
//! the intersection of the depths every context reaches. Each context's reached depths are
//! found by one upward scan of the record's block-aligned depths: one digest per block (or
//! snapshot) and one catalogue lookup each. Mapping then writes only the cells it maps.

#[cfg(verus_keep_ghost)]
use vstd::arithmetic::div_mod::*;
use vstd::prelude::*;

use crate::key::Key;

use super::keys::{block_digest, snap_digest};
#[cfg(verus_keep_ghost)]
use super::keys::{spec_block_digest, spec_chain, spec_snap_digest};
#[cfg(verus_keep_ghost)]
use super::spec::*;
use super::types::*;

verus! {

// ---------------------------------------------------------------------------
// Specification helpers
// ---------------------------------------------------------------------------

/// `d` is `Start(r, g)` of request `r` in its group: block-aligned, inside the record, reached
/// by every context, and the deepest such depth; 0 for a request that skips reading the prefix
/// cache.
spec fn spec_start(s: Contexts, r: int, d: int) -> bool {
    let p = s.reqs@[r];
    let b = s.block_size as int;
    &&& 0 <= d
    &&& d < p.rec@.len()
    &&& d < s.max_len as int
    &&& d % b == 0
    &&& spec_all_reach(s, r, p.group as int, d)
    &&& p.skip_reading_prefix_cache ==> d == 0
    &&& !p.skip_reading_prefix_cache ==> forall|e: int| d < e < p.rec@.len() && e % b == 0
        ==> !#[trigger] spec_all_reach(s, r, p.group as int, e)
}

/// Whether the contexts before `c` of request `r` all reach depth `d` in group `g`.
spec fn reach_before(s: Contexts, r: int, g: int, c: int, d: int) -> bool {
    forall|cc: int| 0 <= cc < c ==> #[trigger] spec_reaches(s, r, g, cc, d)
}

/// Whether group `g` knows block `k` of appended context `c` of request `r` under the digest of
/// its key over the request's record.
spec fn block_found(s: Contexts, r: int, g: int, c: int, k: int) -> bool {
    let b = s.block_size as int;
    let decl = s.decls@[c];
    s.found(g, spec_block_digest(
        s.ver as nat, c as nat, decl.by_content, decl.after as nat, s.reqs@[r].salt@, s.reqs@[r].rec@, s.reqs@[r].inputs@, k, b as nat))
}

/// Whether `cell` is a shared cell under the digest `bytes`.
spec fn shared_under(cell: Cell, bytes: Seq<u8>) -> bool {
    match cell {
        Cell::Shared(x) => x.0@ == bytes,
        _ => false,
    }
}

/// Whether `cell` is the cell `Admit` gives block `k` of context `c` of a request over the
/// record `rec` that starts at depth `d` (the cell clause of `spec_admit`).
spec fn admit_cell(s: Contexts, salt: Seq<u8>, rec: Seq<Token>, inputs: Seq<Placeholder>, c: int, k: int, d: int, cell: Cell) -> bool {
    let b = s.block_size as int;
    let decl = s.decls@[c];
    if decl.kind == Kind::Append {
        if (k + 1) * b <= d && (decl.window == 0 || (k + 1) * b + (decl.window as int) > d) {
            exists|x: Key| cell == Cell::Shared(x) && x.0@ == spec_block_digest(
                s.ver as nat, c as nat, decl.by_content, decl.after as nat, salt, rec, inputs, k, b as nat)
        } else {
            cell == Cell::Empty
        }
    } else if d > 0 && (k + 1) * b == d {
        exists|x: Key| cell == Cell::Shared(x)
            && x.0@ == spec_snap_digest(s.ver as nat, c as nat, salt, rec, inputs, d, b as nat)
    } else {
        cell == Cell::Empty
    }
}

// ---------------------------------------------------------------------------
// Arithmetic of block-aligned depths
// ---------------------------------------------------------------------------

/// Position `x` lies in block `x / b`.
proof fn lemma_floor(x: int, b: int)
    requires
        0 <= x,
        1 <= b,
    ensures
        0 <= x / b,
        (x / b) * b <= x,
        x < (x / b + 1) * b,
{
    lemma_fundamental_div_mod(x, b);
    lemma_mod_pos_bound(x, b);
    lemma_div_pos_is_pos(x, b);
    let q = x / b;
    let m = x % b;
    assert(q * b <= x && x < (q + 1) * b) by (nonlinear_arith)
        requires
            x == b * q + m,
            0 <= m < b,
    ;
}

/// Scaling by a positive block size preserves order.
proof fn lemma_scale(x: int, y: int, b: int)
    requires
        1 <= b,
    ensures
        (x * b <= y * b) == (x <= y),
        (x * b < y * b) == (x < y),
        (x * b == y * b) == (x == y),
{
    assert((x * b <= y * b) == (x <= y)) by (nonlinear_arith)
        requires
            1 <= b,
    ;
    assert((x * b < y * b) == (x < y)) by (nonlinear_arith)
        requires
            1 <= b,
    ;
}

/// A block-aligned depth is its block count times the block size.
proof fn lemma_aligned(d: int, b: int)
    requires
        0 <= d,
        1 <= b,
        d % b == 0,
    ensures
        0 <= d / b,
        (d / b) * b == d,
{
    lemma_fundamental_div_mod(d, b);
    lemma_div_pos_is_pos(d, b);
    let q = d / b;
    assert(q * b == b * q) by (nonlinear_arith);
}

/// Depth `j * b` is block-aligned and its block count is `j`.
proof fn lemma_depth(j: int, b: int)
    requires
        0 <= j,
        1 <= b,
    ensures
        (j * b) % b == 0,
        (j * b) / b == j,
        0 <= j * b,
{
    lemma_mod_multiples_basic(j, b);
    lemma_div_multiples_vanish(j, b);
    assert(b * j == j * b && 0 <= j * b) by (nonlinear_arith)
        requires
            0 <= j,
            1 <= b,
    ;
}

/// A window of `t` positions short of the depth reads block `k` (`(k + 1) * b > t`) exactly
/// from block `t / b` on.
proof fn lemma_window(k: int, b: int, t: int)
    requires
        0 <= k,
        1 <= b,
        0 <= t,
    ensures
        ((k + 1) * b > t) == (k >= t / b),
{
    lemma_floor(t, b);
    lemma_scale(k + 1, t / b + 1, b);
    lemma_scale(k + 1, t / b, b);
}

/// Position `i` below the block-aligned depth `d` lies in a block wholly below `d`.
proof fn lemma_below(i: int, d: int, b: int)
    requires
        0 <= i < d,
        1 <= b,
        d % b == 0,
    ensures
        0 <= i / b,
        (i / b + 1) * b <= d,
        i < (i / b + 1) * b,
{
    lemma_floor(i, b);
    lemma_aligned(d, b);
    lemma_scale(i / b, d / b, b);
    lemma_scale(i / b + 1, d / b, b);
}

/// No block straddles the block-aligned depth `d` (`step_index(k, d, d, b)` is empty).
proof fn lemma_no_straddle(k: int, d: int, b: int)
    requires
        0 <= d,
        1 <= b,
        d % b == 0,
    ensures
        !step_index(k, d, d, b),
{
    lemma_aligned(d, b);
    lemma_scale(k, d / b, b);
    lemma_scale(k + 1, d / b, b);
}

// ---------------------------------------------------------------------------
// Reaching a depth
// ---------------------------------------------------------------------------

/// A digest is found in group `g` exactly when the group's catalogue holds that key.
proof fn lemma_found_key(s: Contexts, g: int, x: Key)
    requires
        0 <= g < s.shared@.len(),
    ensures
        s.found(g, x.0@) == s.shared@[g].dom_spec().contains(x),
        s.has(g, x) == s.shared@[g].dom_spec().contains(x),
{
    if s.found(g, x.0@) {
        let y = choose|y: Key| y.0@ == x.0@ && #[trigger] s.has(g, y);
        assert(y.0@ =~= x.0@);
        assert(y.0 == x.0);
        assert(y == x);
    }
    if s.shared@[g].dom_spec().contains(x) {
        assert(s.has(g, x));
    }
}

/// Every context reaches depth `0`.
proof fn lemma_reaches_zero(s: Contexts, r: int, g: int, c: int)
    requires
        s.block_size >= 1,
    ensures
        spec_reaches(s, r, g, c, 0),
{
    let b = s.block_size as int;
    let decl = s.decls@[c];
    if decl.kind == Kind::Append {
        assert forall|k: int|
            0 <= k && (k + 1) * b <= 0 && (decl.window == 0 || (k + 1) * b + (decl.window as int) > 0) implies
            s.found(g, #[trigger] spec_block_digest(
                s.ver as nat, c as nat, decl.by_content, decl.after as nat, s.reqs@[r].salt@, s.reqs@[r].rec@, s.reqs@[r].inputs@, k, b as nat))
        by {
            lemma_scale(0, k + 1, b);
        };
    }
}

/// `missing` is the block below `k` of appended context `c` of request `r` that decides which
/// depths through `k * b` the context reaches in group `g`: `None` when the group knows every
/// such block, else an unknown one, the deepest when the window is bounded (an unbounded window
/// reads every block, so any unknown one decides).
#[verifier::opaque]
spec fn missing_ok(s: Contexts, r: int, g: int, c: int, k: int, missing: Option<usize>) -> bool {
    match missing {
        None => forall|kk: int| 0 <= kk < k ==> #[trigger] block_found(s, r, g, c, kk),
        Some(m) => {
            &&& m < k
            &&& !block_found(s, r, g, c, m as int)
            &&& s.decls@[c].window > 0
                ==> forall|kk: int| m < kk < k ==> #[trigger] block_found(s, r, g, c, kk)
        },
    }
}

/// Before any block is looked up, no block decides a depth.
proof fn lemma_scan_start(s: Contexts, r: int, g: int, c: int)
    ensures
        missing_ok(s, r, g, c, 0, None),
{
    reveal(missing_ok);
}

/// Whether appended context `c` reaches depth `(k + 1) * b`, given the block below `k + 1`
/// that decides it (`missing_ok`).
proof fn lemma_appended_reach(s: Contexts, r: int, g: int, c: int, k: int, missing: Option<usize>)
    requires
        s.block_size >= 1,
        0 <= c < s.decls@.len(),
        s.decls@[c].kind == Kind::Append,
        0 <= k,
        missing_ok(s, r, g, c, k + 1, missing),
    ensures
        spec_reaches(s, r, g, c, (k + 1) * (s.block_size as int)) == match missing {
            None => true,
            Some(m) => s.decls@[c].window > 0 && (m as int + 1) * (s.block_size as int)
                + (s.decls@[c].window as int) <= (k + 1) * (s.block_size as int),
        },
{
    reveal(missing_ok);
    let b = s.block_size as int;
    let decl = s.decls@[c];
    let w = decl.window as int;
    let rec = s.reqs@[r].rec@;
    let salt = s.reqs@[r].salt@;
    let inputs = s.reqs@[r].inputs@;
    let d = (k + 1) * b;
    match missing {
        None => {
            assert forall|kk: int|
                0 <= kk && (kk + 1) * b <= d && (decl.window == 0 || (kk + 1) * b + w > d) implies
                s.found(g, #[trigger] spec_block_digest(
                    s.ver as nat, c as nat, decl.by_content, decl.after as nat, salt, rec, inputs, kk, b as nat))
            by {
                lemma_scale(kk + 1, k + 1, b);
                assert(block_found(s, r, g, c, kk));
            };
        },
        Some(m) => {
            let m = m as int;
            lemma_scale(m + 1, k + 1, b);
            if w > 0 && (m + 1) * b + w <= d {
                assert forall|kk: int|
                    0 <= kk && (kk + 1) * b <= d && (decl.window == 0 || (kk + 1) * b + w > d) implies
                    s.found(g, #[trigger] spec_block_digest(
                        s.ver as nat, c as nat, decl.by_content, decl.after as nat, salt, rec, inputs, kk, b as nat))
                by {
                    lemma_scale(kk + 1, k + 1, b);
                    lemma_scale(m + 1, kk + 1, b);
                    assert(block_found(s, r, g, c, kk));
                };
            } else {
                // Block `m` is read at depth `d` and unknown.
                assert(!s.found(g, spec_block_digest(
                    s.ver as nat, c as nat, decl.by_content, decl.after as nat, salt, rec, inputs, m, b as nat)));
            }
        },
    }
}

/// The digest `x` of block `k`'s key is in group `g`'s catalogue exactly when the block is
/// found (`block_found`).
proof fn lemma_block_known(s: Contexts, r: int, g: int, c: int, k: int, x: Key)
    requires
        0 <= g < s.shared@.len(),
        x.0@ == spec_block_digest(
            s.ver as nat,
            c as nat,
            s.decls@[c].by_content,
            s.decls@[c].after as nat,
            s.reqs@[r].salt@,
            s.reqs@[r].rec@, s.reqs@[r].inputs@,
            k,
            s.block_size as nat,
        ),
    ensures
        block_found(s, r, g, c, k) == s.shared@[g].dom_spec().contains(x),
{
    lemma_found_key(s, g, x);
}

/// Looking up block `k` extends the block that decides the depths through `k * b` to the one
/// that decides those through `(k + 1) * b`.
proof fn lemma_scan_step(
    s: Contexts,
    r: int,
    g: int,
    c: int,
    k: usize,
    missing: Option<usize>,
    known: bool,
)
    requires
        missing_ok(s, r, g, c, k as int, missing),
        known == block_found(s, r, g, c, k as int),
    ensures
        missing_ok(s, r, g, c, k as int + 1, if known { missing } else { Some(k) }),
{
    reveal(missing_ok);
}

/// With an unbounded window an unknown block below `k` decides every deeper depth too.
proof fn lemma_scan_skip(s: Contexts, r: int, g: int, c: int, k: usize, missing: Option<usize>)
    requires
        missing_ok(s, r, g, c, k as int, missing),
        s.decls@[c].window == 0,
        missing is Some,
    ensures
        missing_ok(s, r, g, c, k as int + 1, missing),
{
    reveal(missing_ok);
}

// ---------------------------------------------------------------------------
// The action's state change, at the spec level
// ---------------------------------------------------------------------------

/// A shared cell under `bytes` is a cell `Cell::Shared(x)` with `x` under `bytes`.
proof fn lemma_shared_exists(cell: Cell, bytes: Seq<u8>)
    requires
        shared_under(cell, bytes),
    ensures
        exists|x: Key| cell == Cell::Shared(x) && x.0@ == bytes,
{
    match cell {
        Cell::Shared(x) => {
            assert(cell == Cell::Shared(x) && x.0@ == bytes);
        },
        _ => {},
    }
}

/// `Admit` keeps `snap_inv`: the snapshot each overwritten context is copied from is the one at
/// the start, under the request's own snapshot key there.
#[verifier::spinoff_prover]
proof fn lemma_admit_snap_inv(pre: Contexts, post: Contexts, r: usize)
    requires
        pre.state_wf(),
        spec_admit(pre, post, r),
    ensures
        post.snap_inv(),
{
    reveal(spec_admit);
    let ri = r as int;
    let q = post.reqs@[ri];
    let b = pre.block_size as int;
    let nc = pre.decls@.len() as int;
    let ni = pre.num_indices as int;
    let d = q.n as int;
    assert forall|rr: int| 0 <= rr < pre.reqs@.len() && rr != ri implies
        #[trigger] post.reqs@[rr] == pre.reqs@[rr]
    by {};
    assert(post.snap_inv()) by {
        reveal(Contexts::snap_inv);
        assert forall|rr: int| 0 <= rr < post.reqs@.len() && (#[trigger] post.reqs@[rr]).state == RequestState::Running implies {
            let req = post.reqs@[rr];
            forall|c: int, k: int|
                0 <= c < post.decls@.len()
                && post.decls@[c].kind == Kind::Overwrite
                && 0 <= k < post.num_indices as int ==>
                match #[trigger] req.tab@[c]@[k] {
                    Cell::Shared(x) => {
                        &&& (k + 1) * (post.block_size as int) <= req.n as int
                        &&& x.0@ == spec_snap_digest(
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
            if rr != ri {
                assert(post.reqs@[rr] == pre.reqs@[rr]);
                assert(pre.reqs@[rr].state == RequestState::Running);
            } else {
                assert forall|c: int, k: int|
                    0 <= c < nc && pre.decls@[c].kind == Kind::Overwrite && 0 <= k < ni implies
                    match #[trigger] q.tab@[c]@[k] {
                        Cell::Shared(x) => {
                            &&& (k + 1) * b <= d
                            &&& x.0@ == spec_snap_digest(pre.ver as nat, c as nat, q.salt@, q.rec@, q.inputs@, (k + 1) * b, b as nat)
                        },
                        _ => true,
                    }
                by {
                    assert(pre.decls@[c].kind != Kind::Append);
                };
            }
        };
    };

}

/// `Admit` preserves the invariant, and with it C7 (`HandoffKeeps`), C8 (`FaultKeeps`) and
/// C11 (`Recorded`): it changes no group, no record and no running request.
pub(crate) proof fn lemma_admit_preserves(pre: Contexts, post: Contexts, r: usize)
    requires
        pre.state_wf(),
        spec_admit(pre, post, r),
    ensures
        post.state_wf(),
        spec_handoff_keeps(pre, post),
        spec_fault_keeps(pre, post),
        spec_recorded(pre, post),
{
    reveal(spec_admit);
    let ri = r as int;
    let p = pre.reqs@[ri];
    let q = post.reqs@[ri];
    let b = pre.block_size as int;
    let nc = pre.decls@.len() as int;
    let ni = pre.num_indices as int;
    let g = p.group as int;
    let d = q.n as int;

    // Every group knows the same shared blocks.
    assert forall|gg: int, x: Key| #[trigger] post.has(gg, x) == pre.has(gg, x) by {
        if 0 <= gg < pre.shared@.len() {
            assert(spec_group_same(pre, post, gg));
        }
    };
    assert forall|gg: int, x: Key| pre.has(gg, x) implies
        #[trigger] post.entry(gg, x) == pre.entry(gg, x)
    by {
        assert(spec_group_same(pre, post, gg));
    };
    assert forall|rr: int| 0 <= rr < pre.reqs@.len() && rr != ri implies
        #[trigger] post.reqs@[rr] == pre.reqs@[rr]
    by {};

    // The admitted request holds no private cell, and every shared cell it holds is one its
    // group knows, below the start for an appended context.
    assert forall|c: int, k: int| 0 <= c < nc && 0 <= k < ni implies
        match #[trigger] q.tab@[c]@[k] {
            Cell::Empty => true,
            Cell::Own => false,
            Cell::Shared(x) => post.has(g, x) && (pre.decls@[c].kind == Kind::Append ==> (k + 1) * b <= d),
        }
    by {
        let decl = pre.decls@[c];
        assert(spec_reaches(pre, ri, g, c, d));
        match q.tab@[c]@[k] {
            Cell::Shared(x) => {
                lemma_found_key(pre, g, x);
                if decl.kind == Kind::Append {
                    assert(pre.found(g, spec_block_digest(
                        pre.ver as nat, c as nat, decl.by_content, decl.after as nat, p.salt@, p.rec@, p.inputs@, k, b as nat)));
                } else {
                    assert(pre.found(g, spec_snap_digest(pre.ver as nat, c as nat, p.salt@, p.rec@, p.inputs@, d, b as nat)));
                }
            },
            _ => {},
        }
    };

    assert(post.config_wf());
    assert(post.shared_inv());
    assert(post.req_inv());

    assert(post.step_inv()) by {
        reveal(Contexts::step_inv);
        assert forall|c: int, k: int| 0 <= c < nc && 0 <= k < ni implies
            !step_index(k, q.n as int, spec_upper_c(q, pre.decls@[c].ahead as nat), b)
        by {
            assert(spec_upper_c(q, pre.decls@[c].ahead as nat) == d);
            lemma_no_straddle(k, d, b);
        };
    };

    assert(post.content_inv()) by {
        reveal(Contexts::content_inv);
        assert forall|c: int, i: int| 0 <= c < nc && 0 <= i < d implies
            #[trigger] q.tab@[c]@[block_of(i, b)] != Cell::Own
        by {
            lemma_below(i, d, b);
            lemma_scale(i / b + 1, ni, b);
        };
    };

    lemma_admit_snap_inv(pre, post, r);

    assert(post.retained_inv()) by {
        reveal(Contexts::retained_inv);
        assert forall|c: int, i: int|
            0 <= c < nc && pre.decls@[c].kind == Kind::Append && 0 <= i < d
            && reads_pos(pre.decls@[c].window as nat, q.n as nat, i as nat) implies
            #[trigger] q.tab@[c]@[block_of(i, b)] != Cell::Empty
        by {
            lemma_below(i, d, b);
            lemma_scale(i / b + 1, ni, b);
        };
    };
}

/// `Admit` followed by a change of the output queue alone is `Admit`.
proof fn lemma_admit_stutter(pre: Contexts, mid: Contexts, post: Contexts, r: usize)
    requires
        spec_admit(pre, mid, r),
        spec_stutter(mid, post),
    ensures
        spec_admit(pre, post, r),
{
    reveal(spec_admit);
    assert forall|gg: int| 0 <= gg < pre.shared@.len() implies
        #[trigger] spec_group_same(pre, post, gg)
    by {
        assert(spec_group_same(pre, mid, gg));
        assert(spec_group_same(mid, post, gg));
    };
}

impl Contexts {
    /// `Input::Admit`: a waiting request starts at `Start(r, g)`, mapping the shared blocks its
    /// contexts read there, with a private copy-on-write value of each overwritten context.
    /// Emits `Admitted` (every shared cell it maps, and the overwritten contexts it holds), or
    /// `Rejected` when the request is unknown or not waiting.
    pub(crate) fn admit(&mut self, request: usize)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            spec_admit(*old(self), *final(self), request) || spec_stutter(*old(self), *final(self)),
    {
        if request >= self.reqs.len() {
            self.emit(Output::Rejected { reason: "admit: unknown request" });
            return;
        }
        if !matches!(self.reqs[request].state, RequestState::Waiting) {
            self.emit(Output::Rejected { reason: "admit: request is not waiting" });
            return;
        }

        // A waiting request holds no step and no cell (`req_inv`).
        let d = self.start_depth(request);
        let group = self.reqs[request].group;
        let ghost pre = *self;
        let (mapped, live) = self.map_prefix(request, d);
        proof {
            lemma_admit_preserves(pre, *self, request);
        }

        let ghost mid = *self;
        self.emit(Output::Admitted { request, group, prefix: d, mapped, live });
        proof {
            lemma_admit_stutter(pre, mid, *self, request);
        }
    }

    /// `Start(r, g)` of waiting request `r` in its group `g`: the deepest block-aligned depth
    /// inside its record that every context reaches.
    fn start_depth(&self, r: usize) -> (d: usize)
        requires
            self.wf(),
            (r as int) < self.reqs@.len(),
            self.reqs@[r as int].state == RequestState::Waiting,
        ensures
            spec_start(*self, r as int, d as int),
    {
        let ghost s = *self;
        let ghost g = self.reqs@[r as int].group as int;
        let b = self.block_size;
        let len = self.reqs[r].rec.len();
        proof {
            lemma_div_pos_is_pos(len - 1, b as int);
        }

        // A request that skips reading the prefix cache starts at depth 0, which every context
        // reaches.
        if self.reqs[r].skip_reading_prefix_cache {
            proof {
                assert forall|cc: int| 0 <= cc < self.decls@.len() implies
                    #[trigger] spec_reaches(s, r as int, g, cc, 0)
                by {
                    lemma_reaches_zero(s, r as int, g, cc);
                };
                assert(spec_all_reach(s, r as int, g, 0));
            }
            return 0;
        }

        // The block-aligned depths inside the record are `0, b, ..., (depths - 1) * b`.
        let depths = (len - 1) / b + 1;

        // `ok[j]`: every context scanned so far reaches depth `j * b`.
        let mut ok: Vec<bool> = Vec::new();
        while ok.len() < depths
            invariant
                ok@.len() <= depths,
                forall|j: int| 0 <= j < ok@.len() ==> #[trigger] ok@[j],
            decreases depths - ok@.len(),
        {
            ok.push(true);
        }

        let nc = self.decls.len();
        let mut c: usize = 0;
        while c < nc
            invariant
                s == *self,
                self.wf(),
                (r as int) < self.reqs@.len(),
                self.reqs@[r as int].state == RequestState::Waiting,
                g == self.reqs@[r as int].group as int,
                b == self.block_size,
                len == self.reqs@[r as int].rec@.len(),
                depths as int == (len as int - 1) / (b as int) + 1,
                0 <= c <= nc,
                nc == self.decls@.len(),
                ok@.len() == depths,
                forall|j: int| 0 <= j < depths
                    ==> #[trigger] ok@[j] == reach_before(s, r as int, g, c as int, j * (b as int)),
            decreases nc - c,
        {
            let ghost before = ok@;
            if matches!(self.decls[c].kind, Kind::Append) {
                self.narrow_appended(r, c, depths, &mut ok);
            } else {
                self.narrow_overwritten(r, c, depths, &mut ok);
            }
            proof {
                assert forall|j: int| 0 <= j < depths implies #[trigger] ok@[j]
                    == reach_before(s, r as int, g, c as int + 1, j * (b as int))
                by {
                    assert(before[j] == reach_before(s, r as int, g, c as int, j * (b as int)));
                    let depth = j * (b as int);
                    if ok@[j] {
                        assert forall|cc: int| 0 <= cc < c as int + 1 implies
                            #[trigger] spec_reaches(s, r as int, g, cc, depth)
                        by {
                            if cc < c as int {
                                assert(reach_before(s, r as int, g, c as int, depth));
                            }
                        };
                    } else if before[j] {
                        assert(!spec_reaches(s, r as int, g, c as int, depth));
                    } else {
                        let cc = choose|cc: int|
                            0 <= cc < c as int && !#[trigger] spec_reaches(s, r as int, g, cc, depth);
                        assert(!spec_reaches(s, r as int, g, cc, depth));
                    }
                };
            }
            c = c + 1;
        }

        // The deepest depth every context reaches; every context reaches depth `0`.
        let mut j: usize = depths - 1;
        while j > 0 && !ok[j]
            invariant
                j < depths,
                ok@.len() == depths,
                forall|jj: int| j < jj < depths ==> !#[trigger] ok@[jj],
            decreases j,
        {
            j = j - 1;
        }

        proof {
            let bi = b as int;
            lemma_floor(len as int - 1, bi);
            lemma_scale(j as int, (len as int - 1) / bi, bi);
            lemma_depth(j as int, bi);
            assert forall|cc: int| 0 <= cc < nc implies spec_reaches(s, r as int, g, cc, 0) by {
                lemma_reaches_zero(s, r as int, g, cc);
            };
            assert(0 * bi == 0);
            assert(reach_before(s, r as int, g, nc as int, 0));
            assert(ok@[0]);
            assert(ok@[j as int]);
            assert(reach_before(s, r as int, g, nc as int, j as int * bi));
            assert(spec_all_reach(s, r as int, g, j as int * bi));
            assert forall|e: int| j as int * bi < e < len && e % bi == 0 implies
                !#[trigger] spec_all_reach(s, r as int, g, e)
            by {
                lemma_aligned(e, bi);
                lemma_div_is_ordered(e, len as int - 1, bi);
                lemma_scale(j as int, e / bi, bi);
                assert(!ok@[e / bi]);
                assert(!reach_before(s, r as int, g, nc as int, e));
            };
        }
        j * b
    }

    /// Narrows `ok` (indexed by the block-aligned depths `j * b` inside the record of request
    /// `r`) to the depths appended context `c` reaches in the request's group. Block `k` enters
    /// the depths from `(k + 1) * b` on, so one upward scan computes each block's digest once
    /// (`scan_block`).
    fn narrow_appended(&self, r: usize, c: usize, depths: usize, ok: &mut Vec<bool>)
        requires
            self.wf(),
            (r as int) < self.reqs@.len(),
            self.reqs@[r as int].state != RequestState::Free,
            (c as int) < self.decls@.len(),
            self.decls@[c as int].kind == Kind::Append,
            depths as int == (self.reqs@[r as int].rec@.len() - 1) / (self.block_size as int) + 1,
            old(ok)@.len() == depths,
        ensures
            final(ok)@.len() == depths,
            forall|j: int| 0 <= j < depths ==> #[trigger] final(ok)@[j] == (old(ok)@[j] && spec_reaches(
                *self, r as int, self.reqs@[r as int].group as int, c as int, j * (self.block_size as int))),
    {
        let ghost s = *self;
        let ghost g = self.reqs@[r as int].group as int;
        let len = self.reqs[r].rec.len();
        let b = self.block_size;
        let w = self.decls[c].window;
        proof {
            lemma_reaches_zero(s, r as int, g, c as int);
            lemma_div_pos_is_pos(len - 1, b as int);
            lemma_floor(len - 1, b as int);
            lemma_scan_start(s, r as int, g, c as int);
        }

        let mut missing: Option<usize> = None;
        let mut k: usize = 0;
        while k + 1 < depths
            invariant
                s == *self,
                (r as int) < self.reqs@.len(),
                g == self.reqs@[r as int].group as int,
                0 <= g < self.shared@.len(),
                self.shared@[g].wf(),
                (c as int) < self.decls@.len(),
                self.decls@[c as int].kind == Kind::Append,
                self.decls@[c as int].after <= 1,
                w == self.decls@[c as int].window,
                spec_chain_ok(self.reqs@[r as int], b as nat),
                len == self.reqs@[r as int].rec@.len(),
                len >= 1,
                b == self.block_size,
                b >= 1,
                depths as int == (len - 1) / (b as int) + 1,
                ((len - 1) / (b as int)) * (b as int) <= len - 1,
                0 <= k < depths,
                ok@.len() == depths,
                missing_ok(s, r as int, g, c as int, k as int, missing),
                match missing {
                    Some(m) => m < k,
                    None => true,
                },
                forall|j: int| 0 <= j < depths ==> #[trigger] ok@[j] == if 1 <= j <= k {
                    old(ok)@[j] && spec_reaches(s, r as int, g, c as int, j * (b as int))
                } else {
                    old(ok)@[j]
                },
            decreases depths - k,
        {
            proof {
                lemma_scale(k as int + 1, (len - 1) / (b as int), b as int);
            }
            missing = self.scan_block(r, c, k, missing);

            // Depth `(k + 1) * b` is reached unless the window still reads an unknown block.
            let depth = (k + 1) * b;
            let reach = match missing {
                None => true,
                Some(m) => {
                    proof {
                        lemma_scale(m as int + 1, k as int + 1, b as int);
                    }
                    w > 0 && w <= depth - (m + 1) * b
                },
            };
            proof {
                lemma_appended_reach(s, r as int, g, c as int, k as int, missing);
            }
            if !reach {
                ok.set(k + 1, false);
            }
            k = k + 1;
        }
    }

    /// Looks up block `k` of appended context `c` of request `r` in the request's group:
    /// returns the block that decides the depths through `(k + 1) * b` (`missing_ok`) from the
    /// one that decides those through `k * b`. With an unbounded window and an unknown block
    /// already found, no deeper depth is reached and no digest is computed.
    fn scan_block(&self, r: usize, c: usize, k: usize, missing: Option<usize>) -> (res: Option<usize>)
        requires
            (r as int) < self.reqs@.len(),
            (self.reqs@[r as int].group as int) < self.shared@.len(),
            self.shared@[self.reqs@[r as int].group as int].wf(),
            (c as int) < self.decls@.len(),
            self.decls@[c as int].kind == Kind::Append,
            self.decls@[c as int].after <= 1,
            self.block_size >= 1,
            spec_chain_ok(self.reqs@[r as int], self.block_size as nat),
            (k as int + 1) * (self.block_size as int) < self.reqs@[r as int].rec@.len(),
            missing_ok(*self, r as int, self.reqs@[r as int].group as int, c as int, k as int, missing),
            match missing {
                Some(m) => m < k,
                None => true,
            },
        ensures
            missing_ok(*self, r as int, self.reqs@[r as int].group as int, c as int, k as int + 1, res),
            match res {
                Some(m) => m <= k,
                None => true,
            },
    {
        let ghost g = self.reqs@[r as int].group as int;
        if self.decls[c].window == 0 && missing.is_some() {
            proof {
                lemma_scan_skip(*self, r as int, g, c as int, k, missing);
            }
            return missing;
        }

        let req = &self.reqs[r];
        let decl = &self.decls[c];
        let rec = req.rec.as_slice();
        let x = block_digest(self.ver, c, decl.by_content, decl.after, Ghost(req.salt@), rec, req.inputs.as_slice(), &req.chain, k, self.block_size);
        let known = self.shared[req.group].contains_key(&x);
        proof {
            lemma_block_known(*self, r as int, g, c as int, k as int, x);
            lemma_scan_step(*self, r as int, g, c as int, k, missing, known);
        }
        if known {
            missing
        } else {
            Some(k)
        }
    }

    /// Narrows `ok` (indexed by the block-aligned depths `j * b` inside the record of request
    /// `r`) to the depths overwritten context `c` reaches in the request's group: depth `0`, and
    /// each depth whose snapshot the group knows. A depth an earlier context does not reach
    /// needs no lookup.
    fn narrow_overwritten(&self, r: usize, c: usize, depths: usize, ok: &mut Vec<bool>)
        requires
            self.wf(),
            (r as int) < self.reqs@.len(),
            self.reqs@[r as int].state != RequestState::Free,
            (c as int) < self.decls@.len(),
            self.decls@[c as int].kind == Kind::Overwrite,
            depths as int == (self.reqs@[r as int].rec@.len() - 1) / (self.block_size as int) + 1,
            old(ok)@.len() == depths,
        ensures
            final(ok)@.len() == depths,
            forall|j: int| 0 <= j < depths ==> #[trigger] final(ok)@[j] == (old(ok)@[j] && spec_reaches(
                *self, r as int, self.reqs@[r as int].group as int, c as int, j * (self.block_size as int))),
    {
        let ghost s = *self;
        let ghost g = self.reqs@[r as int].group as int;
        let req = &self.reqs[r];
        let group = req.group;
        let rec = req.rec.as_slice();
        let len = rec.len();
        let b = self.block_size;
        let ver = self.ver;
        proof {
            lemma_reaches_zero(s, r as int, g, c as int);
            lemma_div_pos_is_pos(len - 1, b as int);
            lemma_floor(len - 1, b as int);
        }

        let mut j: usize = 1;
        while j < depths
            invariant
                s == *self,
                (r as int) < self.reqs@.len(),
                *req == self.reqs@[r as int],
                g == req.group as int,
                group == req.group,
                0 <= g < self.shared@.len(),
                self.shared@[g].wf(),
                (c as int) < self.decls@.len(),
                self.decls@[c as int].kind == Kind::Overwrite,
                rec@ == req.rec@,
                len == rec@.len(),
                len >= 1,
                spec_chain_ok(*req, b as nat),
                b == self.block_size,
                b >= 1,
                ver == self.ver,
                depths as int == (len - 1) / (b as int) + 1,
                ((len - 1) / (b as int)) * (b as int) <= len - 1,
                1 <= j <= depths,
                ok@.len() == depths,
                forall|jj: int| 0 <= jj < depths ==> #[trigger] ok@[jj] == if 1 <= jj < j {
                    old(ok)@[jj] && spec_reaches(s, r as int, g, c as int, jj * (b as int))
                } else {
                    old(ok)@[jj]
                },
            decreases depths - j,
        {
            proof {
                lemma_scale(j as int, (len - 1) / (b as int), b as int);
                lemma_scale(1, j as int, b as int);
            }
            if ok[j] {
                let x = snap_digest(ver, c, Ghost(req.salt@), rec, req.inputs.as_slice(), &req.chain, j * b, b);
                let known = self.shared[group].contains_key(&x);
                proof {
                    lemma_found_key(s, g, x);
                }
                if !known {
                    ok.set(j, false);
                }
            }
            j = j + 1;
        }
    }

    /// Admits waiting request `r` at the start depth `d`: its cells become those `Admit` maps,
    /// in place. Returns the shared cells it maps (`(context, index, digest)`) and the
    /// overwritten contexts whose private value it holds.
    fn map_prefix(&mut self, r: usize, d: usize) -> (res: (Vec<(usize, usize, Key)>, Vec<usize>))
        requires
            old(self).wf(),
            (r as int) < old(self).reqs@.len(),
            old(self).reqs@[r as int].state == RequestState::Waiting,
            old(self).reqs@[r as int].steps@.len() == 0,
            spec_start(*old(self), r as int, d as int),
        ensures
            spec_admit(*old(self), *final(self), r),
            final(self).outputs == old(self).outputs,
    {
        let ghost pre = *self;

        // The request leaves its slot while its cells change; a placeholder holds the slot.
        let mut req = Request {
            state: RequestState::Free,
            rec: Vec::new(),
            inputs: Vec::new(),
            salt: Ghost(Seq::empty()),
            skip_reading_prefix_cache: false,
            no_write: false,
            n: 0,
            group: 0,
            chain: Vec::new(),
            tab: Vec::new(),
            live: Vec::new(),
            steps: Vec::new(),
            pval: Ghost(Seq::empty()),
            lval: Ghost(Seq::empty()),
        };
        self.reqs.set_and_swap(r, &mut req);
        let res = self.admit_cells(&mut req, d);
        req.state = RequestState::Running;
        req.n = d;
        self.reqs.set_and_swap(r, &mut req);

        proof {
            reveal(spec_admit);
            assert forall|gg: int| 0 <= gg < pre.shared@.len() implies
                #[trigger] spec_group_same(pre, *self, gg)
            by {};
        }
        res
    }

    /// Sets the cells of request `req` (taken out of its slot, waiting with no cell) to those
    /// `Admit` gives it at the start depth `d`, and its private overwritten values. Touches only
    /// the cells it maps. Returns those cells (`(context, index, digest)`) and the overwritten
    /// contexts.
    fn admit_cells(&self, req: &mut Request, d: usize) -> (res: (Vec<(usize, usize, Key)>, Vec<usize>))
        requires
            self.block_size >= 1,
            (self.num_indices as int) * (self.block_size as int) >= self.max_len as int,
            forall|c: int| 0 <= c < self.decls@.len() ==> self.decl_ok(#[trigger] self.decls@[c]),
            spec_req_shape(
                *old(req),
                self.decls@.len() as int,
                self.num_indices as int,
                self.block_size as nat,
            ),
            spec_chain_ok(*old(req), self.block_size as nat),
            spec_cells_released(*old(req), self.block_size as nat),
            (d as int) < old(req).rec@.len(),
            (d as int) < self.max_len as int,
            (d as int) % (self.block_size as int) == 0,
        ensures
            final(req).state == old(req).state,
            final(req).n == old(req).n,
            spec_same_record(*final(req), *old(req)),
            final(req).steps@ == old(req).steps@,
            final(req).pval@ == old(req).pval@,
            spec_req_shape(
                *final(req),
                self.decls@.len() as int,
                self.num_indices as int,
                self.block_size as nat,
            ),
            forall|c: int, k: int| 0 <= c < self.decls@.len() && 0 <= k < self.num_indices as int ==>
                admit_cell(*self, old(req).salt@, old(req).rec@, old(req).inputs@, c, k, d as int, #[trigger] final(req).tab@[c]@[k]),
            forall|c: int| 0 <= c < self.decls@.len() ==>
                (#[trigger] final(req).live@[c]) == (self.decls@[c].kind == Kind::Overwrite),
            forall|c: int| 0 <= c < self.decls@.len() ==> #[trigger] final(req).lval@[c]
                == if self.decls@[c].kind == Kind::Overwrite {
                    Some(state_at(self.ver as nat, c as nat, old(req).rec@, d as int))
                } else {
                    None
                },
    {
        let ghost s = *self;
        let ghost p = *req;
        let ghost ni = self.num_indices as int;
        let b = self.block_size;
        let nc = self.decls.len();
        proof {
            lemma_aligned(d as int, b as int);
            lemma_scale((d / b) as int, ni, b as int);
        }

        // The blocks wholly below the start.
        let top = d / b;
        let mut mapped: Vec<(usize, usize, Key)> = Vec::new();
        let mut live: Vec<usize> = Vec::new();
        let mut c: usize = 0;
        while c < nc
            invariant
                s == *self,
                b == self.block_size,
                b >= 1,
                nc == self.decls@.len(),
                ni == self.num_indices as int,
                forall|cc: int| 0 <= cc < nc ==> self.decl_ok(#[trigger] self.decls@[cc]),
                top as int == (d as int) / (b as int),
                (top as int) * (b as int) == d as int,
                (top as int) < ni,
                (d as int) < p.rec@.len(),
                spec_chain_ok(p, b as nat),
                0 <= c <= nc,
                req.state == p.state,
                req.n == p.n,
                spec_same_record(*req, p),
                req.steps@ == p.steps@,
                req.pval@ == p.pval@,
                spec_req_shape(*req, nc as int, ni, b as nat),
                forall|cc: int, k: int| 0 <= cc < c && 0 <= k < ni ==>
                    admit_cell(s, p.salt@, p.rec@, p.inputs@, cc, k, d as int, #[trigger] req.tab@[cc]@[k]),
                forall|cc: int, k: int| c <= cc < nc && 0 <= k < ni
                    ==> #[trigger] req.tab@[cc]@[k] == Cell::Empty,
                forall|cc: int| 0 <= cc < c
                    ==> (#[trigger] req.live@[cc]) == (self.decls@[cc].kind == Kind::Overwrite),
                forall|cc: int| c <= cc < nc ==> !(#[trigger] req.live@[cc]),
                forall|cc: int| 0 <= cc < c ==> #[trigger] req.lval@[cc]
                    == if self.decls@[cc].kind == Kind::Overwrite {
                        Some(state_at(self.ver as nat, cc as nat, p.rec@, d as int))
                    } else {
                        None
                    },
                forall|cc: int| c <= cc < nc ==> (#[trigger] req.lval@[cc]).is_none(),
            decreases nc - c,
        {
            // Context `c`'s row leaves the table while its cells change.
            let mut row: Vec<Cell> = Vec::new();
            req.tab.set_and_swap(c, &mut row);

            if matches!(self.decls[c].kind, Kind::Append) {
                // The window reads block `k` at the start when `(k + 1) * b + w > d`: from
                // block `lo` on.
                let w = self.decls[c].window;
                let lo = if w == 0 || w >= d { 0 } else { (d - w) / b };
                proof {
                    if w > 0 && w < d {
                        lemma_div_is_ordered((d - w) as int, d as int, b as int);
                    }
                }
                self.map_blocks(Ghost(req.salt@), req.rec.as_slice(), req.inputs.as_slice(), &req.chain, c, lo, top, &mut row, &mut mapped);
                proof {
                    assert forall|k: int| 0 <= k < ni implies
                        admit_cell(s, p.salt@, p.rec@, p.inputs@, c as int, k, d as int, #[trigger] row@[k])
                    by {
                        lemma_scale(k + 1, top as int, b as int);
                        lemma_scale(0, k + 1, b as int);
                        if w > 0 && w < d {
                            lemma_window(k, b as int, (d - w) as int);
                        }
                        if lo <= k < top {
                            lemma_shared_exists(row@[k], spec_block_digest(
                                s.ver as nat,
                                c as nat,
                                s.decls@[c as int].by_content,
                                s.decls@[c as int].after as nat,
                                p.salt@,
                                p.rec@, p.inputs@,
                                k,
                                (s.block_size as int) as nat,
                            ));
                        }
                    };
                }
            } else {
                // The overwritten value is copied from the snapshot at the start (or initial).
                if d > 0 {
                    proof {
                        // A start past position 0 is at least one block deep.
                        assert(top >= 1) by (nonlinear_arith)
                            requires (top as int) * (b as int) == d as int, d > 0;
                    }
                    let x = snap_digest(self.ver, c, Ghost(req.salt@), req.rec.as_slice(), req.inputs.as_slice(), &req.chain, d, b);
                    row.set(top - 1, Cell::Shared(x));
                    mapped.push((c, top - 1, x));
                }
                req.live.set(c, true);
                let ghost value = state_at(self.ver as nat, c as nat, req.rec@, d as int);
                req.lval = Ghost(req.lval@.update(c as int, Some(value)));
                live.push(c);
                proof {
                    assert forall|k: int| 0 <= k < ni implies
                        admit_cell(s, p.salt@, p.rec@, p.inputs@, c as int, k, d as int, #[trigger] row@[k])
                    by {
                        lemma_scale(k + 1, top as int, b as int);
                        if d > 0 && k == top - 1 {
                            lemma_shared_exists(row@[k], spec_snap_digest(
                                s.ver as nat,
                                c as nat,
                                p.salt@,
                                p.rec@, p.inputs@,
                                d as int,
                                (s.block_size as int) as nat,
                            ));
                        }
                    };
                }
            }

            let ghost done = row@;
            req.tab.set_and_swap(c, &mut row);
            proof {
                assert(req.tab@[c as int]@ == done);
            }
            c = c + 1;
        }
        (mapped, live)
    }

    /// Maps blocks `lo .. top` of appended context `c` of a request over the record `rec` with
    /// chain values `chain`: each cell of `row` becomes the shared block under its key's
    /// digest, recorded in `mapped` as `(c, k, digest)`.
    fn map_blocks(
        &self,
        Ghost(salt): Ghost<Seq<u8>>,
        rec: &[Token],
        inputs: &[Placeholder],
        chain: &Vec<Key>,
        c: usize,
        lo: usize,
        top: usize,
        row: &mut Vec<Cell>,
        mapped: &mut Vec<(usize, usize, Key)>,
    )
        requires
            self.block_size >= 1,
            (c as int) < self.decls@.len(),
            self.decls@[c as int].after <= 1,
            lo <= top,
            (top as int) <= old(row)@.len(),
            (top as int) * (self.block_size as int) < rec@.len(),
            chain@.len() == (rec@.len() as int) / (self.block_size as int) + 1,
            forall|j: int| 0 <= j < chain@.len()
                ==> (#[trigger] chain@[j]).0@ == spec_chain(salt, rec@, inputs@, j as nat, self.block_size as nat),
        ensures
            final(row)@.len() == old(row)@.len(),
            forall|k: int| 0 <= k < old(row)@.len() ==> if lo <= k < top {
                shared_under(#[trigger] final(row)@[k], spec_block_digest(
                    self.ver as nat,
                    c as nat,
                    self.decls@[c as int].by_content,
                    self.decls@[c as int].after as nat,
                    salt,
                    rec@,
                    inputs@,
                    k,
                    self.block_size as nat,
                ))
            } else {
                final(row)@[k] == old(row)@[k]
            },
    {
        let b = self.block_size;
        let ver = self.ver;
        let by_content = self.decls[c].by_content;
        let after = self.decls[c].after;
        let mut k = lo;
        while k < top
            invariant
                b == self.block_size,
                b >= 1,
                ver == self.ver,
                (c as int) < self.decls@.len(),
                by_content == self.decls@[c as int].by_content,
                after == self.decls@[c as int].after,
                after <= 1,
                lo <= k <= top,
                (top as int) <= row@.len(),
                row@.len() == old(row)@.len(),
                (top as int) * (b as int) < rec@.len(),
                chain@.len() == (rec@.len() as int) / (b as int) + 1,
                forall|j: int| 0 <= j < chain@.len()
                    ==> (#[trigger] chain@[j]).0@ == spec_chain(salt, rec@, inputs@, j as nat, b as nat),
                forall|kk: int| 0 <= kk < row@.len() ==> if lo <= kk < k {
                    shared_under(#[trigger] row@[kk], spec_block_digest(
                        ver as nat,
                        c as nat,
                        by_content,
                        after as nat,
                        salt,
                        rec@,
                    inputs@,
                        kk,
                        b as nat,
                    ))
                } else {
                    row@[kk] == old(row)@[kk]
                },
            decreases top - k,
        {
            proof {
                lemma_scale(k as int + 1, top as int, b as int);
            }
            let x = block_digest(ver, c, by_content, after, Ghost(salt), rec, inputs, chain, k, b);
            row.set(k, Cell::Shared(x));
            mapped.push((c, k, x));
            k = k + 1;
        }
    }
}

} // verus!

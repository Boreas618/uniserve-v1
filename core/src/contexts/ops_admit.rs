//! Admission: `Admit`, and the tails it continues from: `KeepTail`.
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
//!
//! A request that leaves while its committed positions end inside a block (a drain migrates it,
//! the schedule preempts it) keeps that partial last block of every context as a tail
//! (`KeepTail`), under a key of the tail's own form over its committed prefix. A request that
//! continues the same tokens and whose start `d` every context reaches continues further, to the
//! deepest depth inside the next block at which its group holds a tail of every context: each
//! context's block at `d` becomes a private copy of the tail (a clone), so only the copy is ever
//! written and no request holds a tail itself. Only a declaration whose every context is
//! appended, with neither `content` nor `after`, keeps tails: an overwritten context's value
//! lies at block boundaries alone.

#[cfg(verus_keep_ghost)]
use vstd::arithmetic::div_mod::*;
use vstd::prelude::*;

use crate::collections::DenseMap;
use crate::key::Key;

use super::keys::{DigestScope, RecordChain, block_digest, snap_digest, tail_digest};
#[cfg(verus_keep_ghost)]
use super::keys::{spec_block_digest, spec_chain, spec_snap_digest, spec_tail_digest};
use super::ops_basic::vacant_request;
use super::safety::inc_held_cell;
#[cfg(verus_keep_ghost)]
use super::safety::*;
#[cfg(verus_keep_ghost)]
use super::spec::*;
use super::types::*;

verus! {

/// Shared cells mapped, overwritten contexts made live, and tails cloned by admission.
type MappedPrefix = (Vec<(usize, usize, Key)>, Vec<usize>, Vec<(usize, usize, Key)>);

/// Target start depth, tail end depth, and group index for [`Contexts::admit_cells`].
#[derive(Clone, Copy)]
struct AdmitSpan {
    d: usize,
    e: usize,
    g: usize,
}

/// Borrowed request slices, block digest memo, and ghost slot bounds for admission mapping.
struct AdmitSource<'a> {
    rec: &'a [Token],
    inputs: &'a [Placeholder],
    chain: &'a Vec<Key>,
    memo: &'a Vec<Key>,
    _salt: Ghost<Seq<u8>>,
    _slot: Ghost<(int, int)>,
}

/// Context index and block/depth bounds for [`Contexts::appended_row`].
#[derive(Clone, Copy)]
struct AdmitRowSpan {
    c: usize,
    d: usize,
    e: usize,
    top: usize,
}

/// Context index and `[lo, top)` block range for [`Contexts::map_blocks`].
#[derive(Clone, Copy)]
struct MapBlocksSpan {
    c: usize,
    lo: usize,
    top: usize,
}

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

/// Whether the appended contexts before `c` of request `r` all reach depth `d` in group `g`.
spec fn appended_reach_before(s: Contexts, r: int, g: int, c: int, d: int) -> bool {
    forall|cc: int| 0 <= cc < c && s.decls@[cc].kind == Kind::Append ==> #[trigger] spec_reaches(s, r, g, cc, d)
}

/// Whether `memo` holds, from block 0 on, the digests of the blocks of appended context `c`
/// (declared `decl`) of a request of isolation key `salt` over the record `rec` with
/// placeholders `x` (`spec_block_digest`): what the admission's scan computed, which its map
/// reuses.
spec fn block_memo(
    computation: Key,
    c: nat,
    decl: ContextDecl,
    salt: Seq<u8>,
    rec: Seq<Token>,
    x: Seq<Placeholder>,
    b: nat,
    memo: Seq<Key>,
) -> bool {
    forall|i: int| 0 <= i < memo.len() ==> (#[trigger] memo[i]).0@
        == spec_block_digest(computation, c, decl.by_content, decl.after as nat, salt, rec, x, i, b)
}

/// Whether `memos` holds one memo per context the layer `s` declares, each over the record of
/// a request of isolation key `salt` (`block_memo`).
spec fn block_memos(s: Contexts, salt: Seq<u8>, rec: Seq<Token>, x: Seq<Placeholder>, memos: Seq<Vec<Key>>) -> bool {
    &&& memos.len() == s.decls@.len()
    &&& forall|c: int| 0 <= c < memos.len() ==> block_memo(
        s.computation, c as nat, s.decls@[c], salt, rec, x, s.block_size as nat, (#[trigger] memos[c])@)
}

/// Whether the appended contexts before `c` of request `r` that keep every block below the
/// depth (window `0`) all reach depth `d` in group `g`.
spec fn history_reach_before(s: Contexts, r: int, g: int, c: int, d: int) -> bool {
    forall|cc: int| 0 <= cc < c && s.decls@[cc].kind == Kind::Append && s.decls@[cc].window == 0
        ==> #[trigger] spec_reaches(s, r, g, cc, d)
}

/// Whether some context before `c` is appended and keeps every block below the depth.
spec fn history_before(s: Contexts, c: int) -> bool {
    exists|cc: int| 0 <= cc < c && #[trigger] s.decls@[cc].kind == Kind::Append && s.decls@[cc].window == 0
}

/// `d` is the reach of request `r` admitted at `start`: block-aligned, inside the record, at
/// least the start, and the deepest depth every appended context without a window reaches in
/// its group. A request that skips reading the prefix cache, or a layer whose appended contexts
/// all have windows, reaches its start.
spec fn spec_reach(s: Contexts, r: int, start: int, d: int) -> bool {
    let p = s.reqs@[r];
    let b = s.block_size as int;
    let nc = s.decls@.len() as int;
    &&& start <= d
    &&& d < p.rec@.len()
    &&& d % b == 0
    &&& (p.skip_reading_prefix_cache || !history_before(s, nc)) ==> d == start
    &&& (!p.skip_reading_prefix_cache && history_before(s, nc)) ==> {
        &&& history_reach_before(s, r, p.group as int, nc, d)
        &&& forall|e: int| d < e < p.rec@.len() && e % b == 0
            ==> !#[trigger] history_reach_before(s, r, p.group as int, nc, e)
    }
}

/// Whether every overwritten context of request `r` reaches depth `d` in group `g`: the group
/// holds a snapshot of each at `d`.
spec fn snapshots_reached(s: Contexts, r: int, g: int, d: int) -> bool {
    forall|cc: int| 0 <= cc < s.decls@.len() && s.decls@[cc].kind == Kind::Overwrite
        ==> #[trigger] spec_reaches(s, r, g, cc, d)
}

/// Every context of `r` reaches depth `d` in `g` when every appended and every overwritten one
/// does.
proof fn lemma_all_reach_at(s: Contexts, r: int, g: int, d: int)
    requires
        appended_reach_before(s, r, g, s.decls@.len() as int, d),
        snapshots_reached(s, r, g, d),
    ensures
        spec_all_reach(s, r, g, d),
{
    assert forall|cc: int| 0 <= cc < s.decls@.len() implies #[trigger] spec_reaches(s, r, g, cc, d) by {
        if s.decls@[cc].kind == Kind::Append {
            assert(appended_reach_before(s, r, g, s.decls@.len() as int, d));
        } else {
            assert(snapshots_reached(s, r, g, d));
        }
    };
}

/// Some context of `r` misses depth `d` in `g` when an appended or an overwritten one does.
proof fn lemma_not_all_reach_at(s: Contexts, r: int, g: int, d: int)
    requires
        !(appended_reach_before(s, r, g, s.decls@.len() as int, d) && snapshots_reached(s, r, g, d)),
    ensures
        !spec_all_reach(s, r, g, d),
{
    if !appended_reach_before(s, r, g, s.decls@.len() as int, d) {
        let cc = choose|cc: int|
            0 <= cc < s.decls@.len() && s.decls@[cc].kind == Kind::Append
            && !#[trigger] spec_reaches(s, r, g, cc, d);
        assert(!spec_reaches(s, r, g, cc, d));
    } else {
        let cc = choose|cc: int|
            0 <= cc < s.decls@.len() && s.decls@[cc].kind == Kind::Overwrite
            && !#[trigger] spec_reaches(s, r, g, cc, d);
        assert(!spec_reaches(s, r, g, cc, d));
    }
}

/// Whether group `g` knows block `k` of appended context `c` of request `r` under the digest of
/// its key over the request's record.
spec fn block_found(s: Contexts, r: int, g: int, c: int, k: int) -> bool {
    let b = s.block_size as int;
    let decl = s.decls@[c];
    s.found_readable(g, spec_block_digest(
        s.computation, c as nat, decl.by_content, decl.after as nat, s.reqs@[r].salt@, s.reqs@[r].rec@, s.reqs@[r].inputs@, k, b as nat))
}

/// Whether `cell` is a shared cell under the digest `bytes`.
spec fn shared_under(cell: Cell, bytes: Seq<u8>) -> bool {
    match cell {
        Cell::Shared(x) => x.0@ == bytes,
        _ => false,
    }
}

/// Whether `cell` is the cell `Admit` gives block `k` of context `c` of a request over the
/// record `rec` that starts at the block-aligned depth `d` and continues from tails to `e` (the
/// cell clause of `spec_admit`).
spec fn admit_cell(s: Contexts, salt: Seq<u8>, rec: Seq<Token>, inputs: Seq<Placeholder>, c: int, k: int, d: int, e: int, cell: Cell) -> bool {
    let b = s.block_size as int;
    let decl = s.decls@[c];
    if decl.kind == Kind::Append {
        if (k + 1) * b <= d && (decl.window == 0 || (k + 1) * b + (decl.window as int) > e) {
            exists|x: Key| cell == Cell::Shared(x) && x.0@ == spec_block_digest(
                s.computation, c as nat, decl.by_content, decl.after as nat, salt, rec, inputs, k, b as nat)
        } else if e > d && k * b == d {
            cell == Cell::Own
        } else {
            cell == Cell::Empty
        }
    } else if d > 0 && (k + 1) * b == d {
        exists|x: Key| cell == Cell::Shared(x)
            && x.0@ == spec_snap_digest(s.computation, c as nat, salt, rec, inputs, d, b as nat)
    } else {
        cell == Cell::Empty
    }
}

// ---------------------------------------------------------------------------
// Arithmetic of block-aligned depths
// ---------------------------------------------------------------------------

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
    lemma_div_floor(t, b);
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
    lemma_div_floor(i, b);
    lemma_aligned(d, b);
    lemma_scale(i / b, d / b, b);
    lemma_scale(i / b + 1, d / b, b);
}

/// A depth `e` inside the block at the block-aligned depth `d` lies in block `d / b`, whose
/// start is `d`.
proof fn lemma_tail_block(d: int, e: int, b: int)
    requires
        0 <= d <= e < d + b,
        1 <= b,
        d % b == 0,
    ensures
        e / b == d / b,
        (e / b) * b == d,
{
    lemma_aligned(d, b);
    let q = d / b;
    assert(e == b * q + (e - d)) by (nonlinear_arith)
        requires q * b == d;
    lemma_fundamental_div_mod_converse(e, b, q, e - d);
}

/// The positions `[d, e)` of the block at the block-aligned depth `d` are its first `e - d`
/// slots.
proof fn lemma_tail_slot(i: int, d: int, e: int, b: int)
    requires
        0 <= d <= i < e < d + b,
        1 <= b,
        d % b == 0,
    ensures
        block_of(i, b) * b == d,
        slot_of(i, b) == i - d,
{
    lemma_tail_block(d, i, b);
    lemma_fundamental_div_mod(i, b);
    assert(slot_of(i, b) == i - d) by (nonlinear_arith)
        requires i == b * (i / b) + i % b, (i / b) * b == d;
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

/// A digest is readable in group `g` exactly when the group's catalogue holds `x` unfenced.
proof fn lemma_found_readable_key(s: Contexts, g: int, x: Key)
    requires
        0 <= g < s.shared@.len(),
    ensures
        s.found_readable(g, x.0@) == (s.shared@[g].dom_spec().contains(x) && !s.shared@[g].map_view()[x].fenced),
        s.readable(g, x) == (s.shared@[g].dom_spec().contains(x) && !s.shared@[g].map_view()[x].fenced),
{
    lemma_found_key(s, g, x);
    if s.found_readable(g, x.0@) {
        let y = choose|y: Key| y.0@ == x.0@ && #[trigger] s.readable(g, y);
        assert(y.0@ =~= x.0@);
        assert(y.0 == x.0);
        assert(y == x);
    }
    if s.shared@[g].dom_spec().contains(x) && !s.shared@[g].map_view()[x].fenced {
        assert(s.readable(g, x));
    }
}

/// A tail digest is readable in group `g` exactly when the group's catalogue holds `x` unfenced
/// as a `Tail`.
proof fn lemma_found_readable_tail_key(s: Contexts, g: int, x: Key)
    requires
        0 <= g < s.shared@.len(),
    ensures
        s.found_readable_tail(g, x.0@) == (s.shared@[g].dom_spec().contains(x)
            && !s.shared@[g].map_view()[x].fenced
            && s.shared@[g].map_view()[x].form == KeyForm::Tail),
{
    lemma_found_readable_key(s, g, x);
    if s.found_readable_tail(g, x.0@) {
        let y = choose|y: Key| y.0@ == x.0@ && #[trigger] s.readable(g, y) && s.entry(g, y).form == KeyForm::Tail;
        assert(y.0@ =~= x.0@);
        assert(y.0 == x.0);
        assert(y == x);
    }
    if s.shared@[g].dom_spec().contains(x) && !s.shared@[g].map_view()[x].fenced && s.shared@[g].map_view()[x].form == KeyForm::Tail {
        assert(s.readable(g, x) && s.entry(g, x).form == KeyForm::Tail);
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
            s.found_readable(g, #[trigger] spec_block_digest(
                s.computation, c as nat, decl.by_content, decl.after as nat, s.reqs@[r].salt@, s.reqs@[r].rec@, s.reqs@[r].inputs@, k, b as nat))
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
                s.found_readable(g, #[trigger] spec_block_digest(
                    s.computation, c as nat, decl.by_content, decl.after as nat, salt, rec, inputs, kk, b as nat))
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
                    s.found_readable(g, #[trigger] spec_block_digest(
                        s.computation, c as nat, decl.by_content, decl.after as nat, salt, rec, inputs, kk, b as nat))
                by {
                    lemma_scale(kk + 1, k + 1, b);
                    lemma_scale(m + 1, kk + 1, b);
                    assert(block_found(s, r, g, c, kk));
                };
            } else {
                // Block `m` is read at depth `d` and unknown or fenced.
                assert(!s.found_readable(g, spec_block_digest(
                    s.computation, c as nat, decl.by_content, decl.after as nat, salt, rec, inputs, m, b as nat)));
            }
        },
    }
}

/// The digest `x` of block `k`'s key is readable in group `g`'s catalogue exactly when the block
/// is found (`block_found`).
proof fn lemma_block_known(s: Contexts, r: int, g: int, c: int, k: int, x: Key)
    requires
        0 <= g < s.shared@.len(),
        x.0@ == spec_block_digest(
            s.computation,
            c as nat,
            s.decls@[c].by_content,
            s.decls@[c].after as nat,
            s.reqs@[r].salt@,
            s.reqs@[r].rec@, s.reqs@[r].inputs@,
            k,
            s.block_size as nat,
        ),
    ensures
        block_found(s, r, g, c, k) == (s.shared@[g].dom_spec().contains(x) && !s.shared@[g].map_view()[x].fenced),
{
    lemma_found_readable_key(s, g, x);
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

/// A state whose every context keeps a tail declares no overwritten context.
proof fn lemma_capable_appended(s: Contexts, c: int)
    requires
        spec_tail_capable(s),
        0 <= c < s.decls@.len(),
    ensures
        s.decls@[c].kind == Kind::Append,
        !s.decls@[c].by_content,
        s.decls@[c].after == 0,
{
}

/// `Admit` keeps `snap_inv`: the snapshot each overwritten context is copied from is the one at
/// the start, under the request's own snapshot key there; a request that continues from tails
/// holds no overwritten context.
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
    let e = q.n as int;
    let d = (e / b) * b;
    lemma_div_floor(e, b);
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
            if rr != ri {
                assert(post.reqs@[rr] == pre.reqs@[rr]);
                assert(pre.reqs@[rr].state == RequestState::Running);
            } else {
                assert forall|c: int, k: int|
                    0 <= c < nc && pre.decls@[c].kind == Kind::Overwrite && 0 <= k < ni implies
                    match #[trigger] q.tab@[c]@[k] {
                        Cell::Shared(x) => {
                            &&& (k + 1) * b <= e
                            &&& x.0@ == spec_snap_digest(pre.computation, c as nat, q.salt@, q.rec@, q.inputs@, (k + 1) * b, b as nat)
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

/// The cells `Admit` gives request `r`: its private cell is each context's block at the start
/// `d` when it continues from tails to `e`; every shared cell it holds is one its group knows,
/// below the start for an appended context and read by its window at `e`; a cell that is not
/// private holds nothing.
spec fn admitted_cells(pre: Contexts, post: Contexts, r: int) -> bool {
    let q = post.reqs@[r];
    let b = pre.block_size as int;
    let e = q.n as int;
    let d = (e / b) * b;
    let g = pre.reqs@[r].group as int;
    &&& forall|c: int, k: int| 0 <= c < pre.decls@.len() && 0 <= k < pre.num_indices as int ==>
        match #[trigger] q.tab@[c]@[k] {
            Cell::Empty => true,
            Cell::Own => e > d && k * b == d && pre.decls@[c].kind == Kind::Append,
            Cell::Shared(x) => post.has(g, x) && (pre.decls@[c].kind == Kind::Append ==> {
                &&& (k + 1) * b <= d
                &&& pre.decls@[c].window == 0 || (k + 1) * b + (pre.decls@[c].window as int) > e
            }),
        }
    &&& forall|c: int, k: int| 0 <= c < pre.decls@.len() && 0 <= k < pre.num_indices as int
        && #[trigger] q.tab@[c]@[k] != Cell::Own ==> q.pval@[c][k] =~= blank_val(b as nat)
}

/// The arithmetic of an admission at `e`: its start `d = (e / b) * b` is block-aligned, `e`
/// lies in the block at `d`, and a request that continues from tails holds no overwritten
/// context.
proof fn lemma_admit_depths(pre: Contexts, post: Contexts, r: usize)
    requires
        pre.state_wf(),
        spec_admit(pre, post, r),
    ensures
        ({
            let b = pre.block_size as int;
            let e = post.reqs@[r as int].n as int;
            let d = (e / b) * b;
            &&& 0 <= d <= e < d + b
            &&& d % b == 0
            &&& d / b == e / b
            &&& e < pre.reqs@[r as int].rec@.len()
            &&& e > d ==> spec_tail_capable(pre)
        }),
{
    reveal(spec_admit);
    let b = pre.block_size as int;
    let e = post.reqs@[r as int].n as int;
    lemma_div_floor(e, b);
    lemma_depth(e / b, b);
    assert((e / b + 1) * b == (e / b) * b + b) by (nonlinear_arith);
}

proof fn lemma_admit_cells(pre: Contexts, post: Contexts, r: usize)
    requires
        pre.state_wf(),
        spec_admit(pre, post, r),
    ensures
        admitted_cells(pre, post, r as int),
{
    reveal(spec_admit);
    lemma_admit_depths(pre, post, r);
    let ri = r as int;
    let p = pre.reqs@[ri];
    let q = post.reqs@[ri];
    let b = pre.block_size as int;
    let nc = pre.decls@.len() as int;
    let ni = pre.num_indices as int;
    let g = p.group as int;
    let e = q.n as int;
    let d = (e / b) * b;
    assert forall|gg: int, x: Key| #[trigger] post.has(gg, x) == pre.has(gg, x) by {
        if 0 <= gg < pre.shared@.len() {
            assert(spec_group_same(pre, post, gg));
        }
    };
    assert forall|c: int, k: int| 0 <= c < nc && 0 <= k < ni implies
        match #[trigger] q.tab@[c]@[k] {
            Cell::Empty => true,
            Cell::Own => e > d && k * b == d && pre.decls@[c].kind == Kind::Append,
            Cell::Shared(x) => post.has(g, x) && (pre.decls@[c].kind == Kind::Append ==> {
                &&& (k + 1) * b <= d
                &&& pre.decls@[c].window == 0 || (k + 1) * b + (pre.decls@[c].window as int) > e
            }),
        }
    by {
        let decl = pre.decls@[c];
        assert(spec_reaches(pre, ri, g, c, d));
        match q.tab@[c]@[k] {
            Cell::Shared(x) => {
                lemma_found_readable_key(pre, g, x);
                if decl.kind == Kind::Append {
                    assert(pre.found_readable(g, spec_block_digest(
                        pre.computation, c as nat, decl.by_content, decl.after as nat, p.salt@, p.rec@, p.inputs@, k, b as nat)));
                } else {
                    assert(pre.found_readable(g, spec_snap_digest(pre.computation, c as nat, p.salt@, p.rec@, p.inputs@, d, b as nat)));
                }
            },
            _ => {},
        }
    };
    // Only the clone's block changed its value, and it is private.
    assert forall|c: int, k: int| 0 <= c < nc && 0 <= k < ni && #[trigger] q.tab@[c]@[k] != Cell::Own implies
        q.pval@[c][k] =~= blank_val(b as nat)
    by {
        assert(p.pval@[c][k] =~= blank_val(b as nat));
        if e > d && k * b == d {
            lemma_capable_appended(pre, c);
            assert((k + 1) * b == d + b) by (nonlinear_arith) requires k * b == d;
            assert(q.tab@[c]@[k] == Cell::Own);
        }
    };
}

/// `Admit` keeps `step_inv`: the admitted request has no step, and the only block straddling
/// its committed positions is its clone.
proof fn lemma_admit_step_inv(pre: Contexts, post: Contexts, r: usize)
    requires
        pre.state_wf(),
        spec_admit(pre, post, r),
        admitted_cells(pre, post, r as int),
    ensures
        post.step_inv(),
{
    reveal(spec_admit);
    reveal(Contexts::step_inv);
    lemma_admit_depths(pre, post, r);
    let ri = r as int;
    let q = post.reqs@[ri];
    let b = pre.block_size as int;
    let nc = pre.decls@.len() as int;
    let ni = pre.num_indices as int;
    let e = q.n as int;
    let d = (e / b) * b;
    assert forall|rr: int| 0 <= rr < pre.reqs@.len() && rr != ri implies
        #[trigger] post.reqs@[rr] == pre.reqs@[rr]
    by {};
    assert forall|c: int, k: int|
        0 <= c < nc
        && pre.decls@[c].kind == Kind::Append
        && 0 <= k < ni
        && step_index(k, q.n as int, spec_upper_c(q, pre.decls@[c].ahead as nat), b) implies
        #[trigger] q.tab@[c]@[k] == Cell::Own
    by {
        assert(spec_upper_c(q, pre.decls@[c].ahead as nat) == e);
        if e == d {
            lemma_no_straddle(k, d, b);
        } else {
            // The only block straddling `e` is the one at `d`.
            lemma_aligned(d, b);
            assert((d / b + 1) * b == d + b) by (nonlinear_arith) requires (d / b) * b == d;
            lemma_scale(k, d / b + 1, b);
            lemma_scale(d / b, k + 1, b);
            assert(k == d / b);
            assert(k * b == d);
            match q.tab@[c]@[k] {
                Cell::Own => {},
                _ => {
                    assert(admit_cell(pre, pre.reqs@[ri].salt@, pre.reqs@[ri].rec@, pre.reqs@[ri].inputs@, c, k, d, e, q.tab@[c]@[k]));
                },
            }
        }
    };
}

/// `Admit` keeps `content_inv`: a clone holds the content of the positions `[d, e)` of the
/// request's own record; an overwritten context's value is the snapshot's at `d = e`.
proof fn lemma_admit_content_inv(pre: Contexts, post: Contexts, r: usize)
    requires
        pre.state_wf(),
        spec_admit(pre, post, r),
        admitted_cells(pre, post, r as int),
    ensures
        post.content_inv(),
{
    reveal(spec_admit);
    reveal(Contexts::content_inv);
    lemma_admit_depths(pre, post, r);
    let ri = r as int;
    let p = pre.reqs@[ri];
    let q = post.reqs@[ri];
    let b = pre.block_size as int;
    let nc = pre.decls@.len() as int;
    let ni = pre.num_indices as int;
    let e = q.n as int;
    let d = (e / b) * b;
    assert forall|rr: int| 0 <= rr < pre.reqs@.len() && rr != ri implies
        #[trigger] post.reqs@[rr] == pre.reqs@[rr]
    by {};
    assert forall|c: int, i: int|
        0 <= c < nc
        && pre.decls@[c].kind == Kind::Append
        && 0 <= i < spec_dev_n(q)
        && #[trigger] q.tab@[c]@[block_of(i, b)] == Cell::Own implies
        q.pval@[c][block_of(i, b)][slot_of(i, b)] == Some(pos_content(
            pre.computation,
            c as nat,
            pre.decls@[c].by_content,
            pre.decls@[c].after as nat,
            spec_dev_rec(q),
            i,
        ))
    by {
        lemma_block_in_range(i, b, ni);
        assert(e > d && block_of(i, b) * b == d);
        if i < d {
            lemma_below(i, d, b);
            lemma_scale(i / b, d / b, b);
            lemma_aligned(d, b);
        }
        lemma_tail_slot(i, d, e, b);
        lemma_capable_appended(pre, c);
        let v = tail_val(pre.computation, c as nat, p.rec@, d, e, b as nat);
        assert(q.pval@[c][block_of(i, b)] == v);
        assert(v[i - d] == Some(pos_content(pre.computation, c as nat, false, 0, p.rec@, i)));
    };
    assert forall|c: int| 0 <= c < nc && pre.decls@[c].kind == Kind::Overwrite implies
        #[trigger] q.lval@[c] == Some(state_at(pre.computation, c as nat, spec_dev_rec(q), spec_dev_n(q)))
    by {
        if e > d {
            lemma_capable_appended(pre, c);
        }
    };
}

/// `Admit` keeps `retained_inv`: every position below `e` the window reads lies in a shared
/// block below `d` or in the clone.
proof fn lemma_admit_retained_inv(pre: Contexts, post: Contexts, r: usize)
    requires
        pre.state_wf(),
        spec_admit(pre, post, r),
        admitted_cells(pre, post, r as int),
    ensures
        post.retained_inv(),
{
    reveal(spec_admit);
    reveal(Contexts::retained_inv);
    lemma_admit_depths(pre, post, r);
    let ri = r as int;
    let p = pre.reqs@[ri];
    let q = post.reqs@[ri];
    let b = pre.block_size as int;
    let nc = pre.decls@.len() as int;
    let ni = pre.num_indices as int;
    let e = q.n as int;
    let d = (e / b) * b;
    assert forall|rr: int| 0 <= rr < pre.reqs@.len() && rr != ri implies
        #[trigger] post.reqs@[rr] == pre.reqs@[rr]
    by {};
    assert forall|c: int, i: int|
        0 <= c < nc && pre.decls@[c].kind == Kind::Append && 0 <= i < e
        && reads_pos(pre.decls@[c].window as nat, q.n as nat, i as nat) implies
        #[trigger] q.tab@[c]@[block_of(i, b)] != Cell::Empty
    by {
        if i < d {
            lemma_below(i, d, b);
            lemma_scale(i / b + 1, ni, b);
            lemma_scale(i / b + 1, d / b, b);
            lemma_aligned(d, b);
            assert(admit_cell(pre, p.salt@, p.rec@, p.inputs@, c, i / b, d, e, q.tab@[c]@[i / b]));
        } else {
            lemma_tail_slot(i, d, e, b);
            lemma_block_in_range(i, b, ni);
            assert(admit_cell(pre, p.salt@, p.rec@, p.inputs@, c, i / b, d, e, q.tab@[c]@[i / b]));
        }
    };
}

/// `Admit` preserves the invariant, and with it C7 (`HandoffKeeps`), C8 (`FaultKeeps`) and
/// C11 (`Recorded`): it changes no group, no record and no running request.
#[verifier::rlimit(40)]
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
    lemma_admit_depths(pre, post, r);
    lemma_admit_cells(pre, post, r);
    reveal(spec_admit);
    let ri = r as int;
    let q = post.reqs@[ri];
    let b = pre.block_size as int;
    let e = q.n as int;
    let d = (e / b) * b;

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

    // A private cell lies in the request's reservation and reaches past its committed
    // positions.
    assert forall|c: int, k: int| 0 <= c < pre.decls@.len() && 0 <= k < pre.num_indices as int
        && #[trigger] q.tab@[c]@[k] == Cell::Own implies {
        &&& pre.decls@[c].kind == Kind::Append
        &&& k * b < spec_upper_c(q, pre.decls@[c].ahead as nat)
        &&& spec_filled_cell(post, q, c, k)
    } by {
        assert(spec_upper_c(q, pre.decls@[c].ahead as nat) == e);
        assert((k + 1) * b == d + b) by (nonlinear_arith) requires k * b == d;
    };

    assert(post.config_wf());
    assert(post.shared_inv());
    assert(post.req_inv());
    lemma_admit_step_inv(pre, post, r);
    lemma_admit_content_inv(pre, post, r);
    lemma_admit_snap_inv(pre, post, r);
    lemma_admit_retained_inv(pre, post, r);
}

/// `Admit` is independent of whether the waiting request carried precomputed `digests` beforehand.
proof fn lemma_admit_same_except_digests(orig: Contexts, pre: Contexts, post: Contexts, r: usize)
    requires
        spec_admit(pre, post, r),
        spec_same_config(orig, pre),
        pre.computation == orig.computation,
        pre.ever@ == orig.ever@,
        pre.pubs@ == orig.pubs@,
        pre.skipped@ == orig.skipped@,
        pre.shared@ == orig.shared@,
        pre.reqs@.len() == orig.reqs@.len(),
        (r as int) < orig.reqs@.len(),
        spec_others_same(orig, pre, r as int),
        pre.reqs@[r as int] == (Request { digests: None, ..orig.reqs@[r as int] }),
    ensures
        spec_admit(orig, post, r),
{
    hide(spec_block_digest);
    hide(spec_snap_digest);
    hide(spec_tail_digest);
    hide(crate::collections::seqs_to_map);
    reveal(spec_admit);
    let ri = r as int;
    let p0 = orig.reqs@[ri];
    let p1 = pre.reqs@[ri];
    let g = p0.group as int;
    assert forall|gg: int| 0 <= gg < orig.shared@.len() implies #[trigger] spec_group_same(orig, post, gg) by {
        assert(spec_group_same(pre, post, gg));
    };
    assert forall|gg: int, bytes: Seq<u8>| #[trigger] orig.found_readable(gg, bytes) == pre.found_readable(gg, bytes) by {
        if orig.found_readable(gg, bytes) {
            let d = choose|d: Key| d.0@ == bytes && #[trigger] orig.readable(gg, d);
            assert(pre.readable(gg, d));
        }
        if pre.found_readable(gg, bytes) {
            let d = choose|d: Key| d.0@ == bytes && #[trigger] pre.readable(gg, d);
            assert(orig.readable(gg, d));
        }
    };
    assert forall|gg: int, bytes: Seq<u8>| #[trigger] orig.found_readable_tail(gg, bytes) == pre.found_readable_tail(gg, bytes) by {
        if orig.found_readable_tail(gg, bytes) {
            let d = choose|d: Key| d.0@ == bytes && #[trigger] orig.readable(gg, d) && orig.entry(gg, d).form == KeyForm::Tail;
            assert(pre.readable(gg, d) && pre.entry(gg, d).form == KeyForm::Tail);
        }
        if pre.found_readable_tail(gg, bytes) {
            let d = choose|d: Key| d.0@ == bytes && #[trigger] pre.readable(gg, d) && pre.entry(gg, d).form == KeyForm::Tail;
            assert(orig.readable(gg, d) && orig.entry(gg, d).form == KeyForm::Tail);
        }
    };
    assert forall|depth: int| #[trigger] spec_all_reach(orig, ri, g, depth) == spec_all_reach(pre, ri, g, depth) by {
        assert forall|c: int| 0 <= c < orig.decls@.len() implies
            #[trigger] spec_reaches(orig, ri, g, c, depth) == spec_reaches(pre, ri, g, c, depth)
        by {
            let decl = orig.decls@[c];
            if decl.kind == Kind::Append {
                assert forall|k: int| 0 <= k && (k + 1) * (orig.block_size as int) <= depth
                    && (decl.window == 0 || (k + 1) * (orig.block_size as int) + (decl.window as int) > depth)
                implies orig.found_readable(g, #[trigger] spec_block_digest(
                    orig.computation, c as nat, decl.by_content, decl.after as nat,
                    p0.salt@, p0.rec@, p0.inputs@, k, orig.block_size as nat,
                )) == pre.found_readable(g, spec_block_digest(
                    pre.computation, c as nat, decl.by_content, decl.after as nat,
                    p1.salt@, p1.rec@, p1.inputs@, k, pre.block_size as nat,
                )) by {};
            }
        };
        if spec_all_reach(orig, ri, g, depth) {
            assert forall|c: int| 0 <= c < pre.decls@.len() implies #[trigger] spec_reaches(pre, ri, g, c, depth) by {
                assert(spec_reaches(orig, ri, g, c, depth));
            };
        }
        if spec_all_reach(pre, ri, g, depth) {
            assert forall|c: int| 0 <= c < orig.decls@.len() implies #[trigger] spec_reaches(orig, ri, g, c, depth) by {
                assert(spec_reaches(pre, ri, g, c, depth));
            };
        }
    };
    assert forall|f: int| #[trigger] spec_tail_hit(orig, ri, g, f) == spec_tail_hit(pre, ri, g, f) by {};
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

/// For an unbounded appended context `c`, once block `m_idx` is missing, no depth `jj * b`
/// with `jj > m_idx` is reached.
proof fn lemma_unbounded_none_past(s: Contexts, r: int, g: int, c: int, m_idx: int, from: int, depths: int)
    requires
        0 <= r < s.reqs@.len(),
        0 <= c < s.decls@.len(),
        s.decls@[c].kind == Kind::Append,
        s.decls@[c].window == 0,
        s.block_size >= 1,
        0 <= m_idx < from,
        !block_found(s, r, g, c, m_idx),
    ensures
        forall|jj: int| from <= jj < depths ==> !#[trigger] spec_reaches(s, r, g, c, jj * (s.block_size as int)),
{
    let b = s.block_size as int;
    assert forall|jj: int| from <= jj < depths implies !#[trigger] spec_reaches(s, r, g, c, jj * b) by {
        lemma_scale(m_idx + 1, jj, b);
        if spec_reaches(s, r, g, c, jj * b) {
            assert(s.found_readable(g, spec_block_digest(
                s.computation, c as nat, s.decls@[c].by_content,
                s.decls@[c].after as nat, s.reqs@[r].salt@,
                s.reqs@[r].rec@, s.reqs@[r].inputs@, m_idx, b as nat,
            )));
        }
    };
}

/// Sets `ok[from..]` to `false` without scanning any further blocks when an unbounded context
/// hits its first missing block.
fn clear_ok_from(ok: &mut Vec<bool>, from: usize)
    ensures
        final(ok)@.len() == old(ok)@.len(),
        forall|j: int| 0 <= j < old(ok)@.len() ==> #[trigger] final(ok)@[j] == if j >= from as int {
            false
        } else {
            old(ok)@[j]
        },
{
    let len = ok.len();
    let mut j: usize = from;
    while j < len
        invariant
            ok@.len() == len,
            len == old(ok)@.len(),
            j >= from,
            forall|jj: int| 0 <= jj < len ==> #[trigger] ok@[jj] == if from as int <= jj < j as int {
                false
            } else {
                old(ok)@[jj]
            },
        decreases if j < len { len - j } else { 0 },
    {
        ok.set(j, false);
        j = j + 1;
    }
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

        // A waiting request holds no step and no cell (`req_inv`). It starts at the deepest
        // block-aligned depth every context reaches, and continues from the tails its group
        // holds inside the next block, if every context holds one. Moving `req.digests` out here
        // avoids cloning every block digest vector right before admission drops them; a request
        // that skips reading the prefix cache (`skip_reading_prefix_cache`, such as an imported
        // continuation) keeps its precomputed digests until its first `Commit` so `land_filled`
        // reuses them without re-hashing every imported block.
        let ghost orig = *self;
        let given = if self.reqs[request].skip_reading_prefix_cache {
            self.empty_memos()
        } else {
            self.take_given_memos(request)
        };
        let ghost pre = *self;
        let (d, reach, memos) = self.start_depth(request, given);
        let e = self.tail_end(request, d);
        let group = self.reqs[request].group;
        let (mapped, live, cloned) = self.map_prefix(request, d, e, &memos);
        proof {
            lemma_admit_preserves(pre, *self, request);
            if !orig.reqs@[request as int].skip_reading_prefix_cache {
                lemma_admit_same_except_digests(orig, pre, *self, request);
            }
        }

        let ghost mid = *self;
        self.emit(Output::Admitted { request, group, prefix: e, reach, mapped, live, cloned });
        proof {
            lemma_admit_stutter(orig, mid, *self, request);
        }
    }

    /// Moves the precomputed digests of waiting request `r` (`Request::digests`) out without
    /// cloning when they match the current declaration; else returns one empty memo per context.
    fn take_given_memos(&mut self, r: usize) -> (memos: Vec<Vec<Key>>)
        requires
            old(self).wf(),
            (r as int) < old(self).reqs@.len(),
            old(self).reqs@[r as int].state == RequestState::Waiting,
        ensures
            final(self).wf(),
            spec_same_config(*old(self), *final(self)),
            final(self).computation == old(self).computation,
            final(self).ever@ == old(self).ever@,
            final(self).pubs@ == old(self).pubs@,
            final(self).skipped@ == old(self).skipped@,
            final(self).shared@ == old(self).shared@,
            final(self).outputs == old(self).outputs,
            final(self).reqs@.len() == old(self).reqs@.len(),
            spec_others_same(*old(self), *final(self), r as int),
            final(self).reqs@[r as int] == (Request { digests: None, ..old(self).reqs@[r as int] }),
            block_memos(*final(self), final(self).reqs@[r as int].salt@, final(self).reqs@[r as int].rec@,
                final(self).reqs@[r as int].inputs@, memos@),
    {
        if self.reqs[r].digests.is_none() {
            return self.empty_memos();
        }
        let ghost pre = *self;
        let ghost p = self.reqs@[r as int];
        let mut req = vacant_request();
        self.reqs.set_and_swap(r, &mut req);
        let digests = req.digests.take();
        self.reqs.set_and_swap(r, &mut req);
        proof {
            assert(self.reqs@[r as int] == (Request { digests: None, ..p }));
            assert(self.config_wf()) by {
                assert forall|rr: int| 0 <= rr < self.reqs@.len() implies {
                    let q = #[trigger] self.reqs@[rr];
                    &&& (q.group as int) < self.shared@.len()
                    &&& spec_req_shape(q, self.decls@.len() as int, self.num_indices as int, self.block_size as nat)
                    &&& q.state != RequestState::Free ==> {
                        &&& q.rec@.len() >= 1
                        &&& spec_chain_ok(q, self.block_size as nat)
                    }
                } by {
                    if rr != r as int {
                        assert(self.reqs@[rr] == pre.reqs@[rr]);
                    }
                };
            };
            lemma_shared_inv_frame(pre, *self);
            assert(self.req_inv()) by {
                assert forall|rr: int| 0 <= rr < self.reqs@.len() implies {
                    let q = #[trigger] self.reqs@[rr];
                    &&& (q.state == RequestState::Waiting || q.state == RequestState::Running)
                        ==> q.rec@.len() < self.max_len as int
                    &&& q.state != RequestState::Running ==> {
                        &&& q.n == 0
                        &&& q.steps@.len() == 0
                        &&& spec_cells_released(q, self.block_size as nat)
                    }
                    &&& q.state == RequestState::Running ==> {
                        &&& (q.n as int) < q.rec@.len()
                        &&& (q.n as int) < self.max_len as int
                        &&& q.steps@.len() <= self.max_in_flight as nat
                        &&& spec_upper(q) <= self.max_len as int
                        &&& forall|c: int| 0 <= c < self.decls@.len() ==> {
                            let d = #[trigger] self.decls@[c];
                            &&& d.kind == Kind::Append ==> !q.live@[c] && q.lval@[c].is_none()
                            &&& d.kind == Kind::Overwrite ==> q.live@[c] && q.lval@[c].is_some()
                        }
                        &&& forall|c: int, k: int| 0 <= c < self.decls@.len() && 0 <= k < self.num_indices as int ==>
                            match #[trigger] q.tab@[c]@[k] {
                                Cell::Empty => true,
                                Cell::Own => self.decls@[c].kind == Kind::Append
                                    && k * (self.block_size as int) < spec_upper_c(q, self.decls@[c].ahead as nat)
                                    && spec_filled_cell(*self, q, c, k),
                                Cell::Shared(d) => self.has(q.group as int, d)
                                    && (self.decls@[c].kind == Kind::Append ==> {
                                        &&& (k + 1) * (self.block_size as int) <= q.n as int
                                        &&& self.decls@[c].window == 0
                                            || (k + 1) * (self.block_size as int) + (self.decls@[c].window as int) > q.n as int
                                    }),
                            }
                        &&& forall|c: int, k: int| 0 <= c < self.decls@.len() && 0 <= k < self.num_indices as int
                            && #[trigger] q.tab@[c]@[k] != Cell::Own ==> q.pval@[c][k] =~= blank_val(self.block_size as nat)
                    }
                } by {
                    if rr != r as int {
                        assert(self.reqs@[rr] == pre.reqs@[rr]);
                    }
                };
            };
            assert(self.step_inv()) by {
                reveal(Contexts::step_inv);
                assert forall|rr: int| 0 <= rr < self.reqs@.len() && (#[trigger] self.reqs@[rr]).state == RequestState::Running implies {
                    self.reqs@[rr] == pre.reqs@[rr]
                } by {
                    assert(rr != r as int);
                };
            };
            assert(self.content_inv()) by {
                reveal(Contexts::content_inv);
                assert forall|rr: int| 0 <= rr < self.reqs@.len() && (#[trigger] self.reqs@[rr]).state == RequestState::Running implies {
                    self.reqs@[rr] == pre.reqs@[rr]
                } by {
                    assert(rr != r as int);
                };
            };
            assert(self.retained_inv()) by {
                reveal(Contexts::retained_inv);
                assert forall|rr: int| 0 <= rr < self.reqs@.len() && (#[trigger] self.reqs@[rr]).state == RequestState::Running implies {
                    self.reqs@[rr] == pre.reqs@[rr]
                } by {
                    assert(rr != r as int);
                };
            };
            assert(self.snap_inv()) by {
                reveal(Contexts::snap_inv);
                assert forall|rr: int| 0 <= rr < self.reqs@.len() && (#[trigger] self.reqs@[rr]).state == RequestState::Running implies {
                    self.reqs@[rr] == pre.reqs@[rr]
                } by {
                    assert(rr != r as int);
                };
            };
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
                assert(rr != r as int);
                assert(self.reqs@[rr] == pre.reqs@[rr]);
            };
            assert forall|gg: int, d: Key, rr: int, c: int, k: int|
                #[trigger] pre.cell_holds_shared(gg, d, rr, c, k) implies self.cell_holds_shared(gg, d, rr, c, k)
            by {
                assert(rr != r as int);
                assert(self.reqs@[rr] == pre.reqs@[rr]);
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
                assert(rr != r as int);
                assert(self.reqs@[rr] == pre.reqs@[rr]);
            };
            lemma_snap_slot_frame(pre, *self);
            assert forall|rr: int| 0 <= rr < self.reqs@.len() && (#[trigger] self.reqs@[rr]).digests.is_some() implies {
                &&& rr < pre.reqs@.len()
                &&& self.reqs@[rr].digests == pre.reqs@[rr].digests
                &&& (self.reqs@[rr].state == pre.reqs@[rr].state
                    || self.reqs@[rr].state == RequestState::Waiting
                    || self.reqs@[rr].state == RequestState::Running)
                &&& self.reqs@[rr].salt@ == pre.reqs@[rr].salt@
                &&& self.reqs@[rr].rec@ == pre.reqs@[rr].rec@
                &&& self.reqs@[rr].inputs@ == pre.reqs@[rr].inputs@
            } by {
                if rr == r as int {
                    assert(self.reqs@[rr].state == RequestState::Running);
                } else {
                    assert(self.reqs@[rr] == pre.reqs@[rr]);
                }
            };
            lemma_digests_frame(pre, *self);
            lemma_tail_count_same_shared(pre, *self);
            assert forall|i: int| 0 <= i < pre.reqs@.len() && (#[trigger] pre.reqs@[i]).state != RequestState::Free implies
                self.reqs@[i].state != RequestState::Free
            by {
                if i != r as int {
                    assert(self.reqs@[i] == pre.reqs@[i]);
                }
            };
            lemma_free_hint_frame(pre, *self);
        }
        let found = match digests {
            Some(d) => {
                proof {
                    reveal(Contexts::digests_inv);
                    assert(pre.reqs@[r as int].digests == Some(d));
                }
                d.into_memos(
                    self.computation,
                    &self.decls,
                    Ghost(p.salt@),
                    Ghost(p.rec@),
                    Ghost(p.inputs@),
                    Ghost(self.block_size as nat),
                )
            },
            None => None,
        };
        match found {
            Some(memos) => memos,
            None => self.empty_memos(),
        }
    }

    /// `Start(r, g)` of waiting request `r` in its group `g`: the deepest block-aligned depth
    /// inside its record that every context reaches; the request's reach (`spec_reach`,
    /// `Output::Admitted`): the deepest block-aligned depth inside its record that every appended
    /// context without a window reaches, whatever the windowed and overwritten contexts hold
    /// there, which a step ending there produces for them; and the digests of the
    /// blocks of each appended context its scan computed or `given` held (`block_memos`), which
    /// mapping the blocks below it reuses rather than hashing each block again.
    #[verifier::spinoff_prover]
    fn start_depth(&self, r: usize, given: Vec<Vec<Key>>) -> (res: (usize, usize, Vec<Vec<Key>>))
        requires
            self.wf(),
            (r as int) < self.reqs@.len(),
            self.reqs@[r as int].state == RequestState::Waiting,
            block_memos(*self, self.reqs@[r as int].salt@, self.reqs@[r as int].rec@,
                self.reqs@[r as int].inputs@, given@),
        ensures
            spec_start(*self, r as int, res.0 as int),
            spec_reach(*self, r as int, res.0 as int, res.1 as int),
            block_memos(*self, self.reqs@[r as int].salt@, self.reqs@[r as int].rec@,
                self.reqs@[r as int].inputs@, res.2@),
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
            return (0, 0, given);
        }

        // The block-aligned depths inside the record are `0, b, ..., (depths - 1) * b`.
        let depths = (len - 1) / b + 1;

        // `ok[j]`: every appended context scanned so far reaches depth `j * b`; `full[j]`: every
        // one of them without a window does. An appended context reaches a depth only when its
        // group knows every block below it (within its window), so each is scanned upward once
        // over all the depths.
        let mut ok: Vec<bool> = Vec::with_capacity(depths);
        let mut full: Vec<bool> = Vec::with_capacity(depths);
        while ok.len() < depths
            invariant
                ok@.len() <= depths,
                full@.len() == ok@.len(),
                forall|j: int| 0 <= j < ok@.len() ==> #[trigger] ok@[j],
                forall|j: int| 0 <= j < full@.len() ==> #[trigger] full@[j],
            decreases depths - ok@.len(),
        {
            ok.push(true);
            full.push(true);
        }
        let mut history = false;

        let nc = self.decls.len();
        let ghost p = self.reqs@[r as int];
        let mut given = given;
        let mut memos: Vec<Vec<Key>> = Vec::new();
        let mut c: usize = 0;
        while c < nc
            invariant
                s == *self,
                self.wf(),
                (r as int) < self.reqs@.len(),
                self.reqs@[r as int].state == RequestState::Waiting,
                p == self.reqs@[r as int],
                g == self.reqs@[r as int].group as int,
                b == self.block_size,
                len == self.reqs@[r as int].rec@.len(),
                depths as int == (len as int - 1) / (b as int) + 1,
                0 <= c <= nc,
                nc == self.decls@.len(),
                ok@.len() == depths,
                forall|j: int| 0 <= j < depths
                    ==> #[trigger] ok@[j] == appended_reach_before(s, r as int, g, c as int, j * (b as int)),
                full@.len() == depths,
                forall|j: int| 0 <= j < depths
                    ==> #[trigger] full@[j] == history_reach_before(s, r as int, g, c as int, j * (b as int)),
                history == history_before(s, c as int),
                memos@.len() == c,
                forall|cc: int| 0 <= cc < c ==> block_memo(
                    s.computation, cc as nat, s.decls@[cc], p.salt@, p.rec@, p.inputs@, b as nat, (#[trigger] memos@[cc])@),
                given@.len() == nc,
                forall|cc: int| c <= cc < nc ==> block_memo(
                    s.computation, cc as nat, s.decls@[cc], p.salt@, p.rec@, p.inputs@, b as nat, (#[trigger] given@[cc])@),
            decreases nc - c,
        {
            let ghost before = ok@;
            let ghost full_before = full@;
            let appended = matches!(self.decls[c].kind, Kind::Append);
            let unbounded = appended && self.decls[c].window == 0;
            // The context's digests start from those given; the scan adds those it computes.
            let mut memo: Vec<Key> = Vec::new();
            given.set_and_swap(c, &mut memo);
            if unbounded {
                // Scanned once into `full`; `ok` takes the same depths, since every depth `ok`
                // held so far `full` held too (each context without a window is appended).
                self.narrow_appended(r, c, depths, &mut full, &mut memo);
                let mut j: usize = 0;
                while j < depths
                    invariant
                        0 <= j <= depths,
                        ok@.len() == depths,
                        full@.len() == depths,
                        forall|i: int| 0 <= i < j ==> #[trigger] ok@[i] == (before[i] && full@[i]),
                        forall|i: int| j <= i < depths ==> #[trigger] ok@[i] == before[i],
                    decreases depths - j,
                {
                    if ok[j] && !full[j] {
                        ok.set(j, false);
                    }
                    j = j + 1;
                }
                history = true;
            } else if appended {
                self.narrow_appended(r, c, depths, &mut ok, &mut memo);
            }
            memos.push(memo);
            proof {
                assert forall|j: int| 0 <= j < depths implies #[trigger] full@[j]
                    == history_reach_before(s, r as int, g, c as int + 1, j * (b as int))
                by {
                    let depth = j * (b as int);
                    assert(full_before[j] == history_reach_before(s, r as int, g, c as int, depth));
                    if full@[j] {
                        assert forall|cc: int| 0 <= cc < c as int + 1 && s.decls@[cc].kind == Kind::Append
                            && s.decls@[cc].window == 0 implies #[trigger] spec_reaches(s, r as int, g, cc, depth)
                        by {
                            if cc < c as int {
                                assert(history_reach_before(s, r as int, g, c as int, depth));
                            }
                        };
                    } else if full_before[j] {
                        assert(unbounded);
                        assert(!spec_reaches(s, r as int, g, c as int, depth));
                    } else {
                        let cc = choose|cc: int|
                            0 <= cc < c as int && s.decls@[cc].kind == Kind::Append && s.decls@[cc].window == 0
                            && !#[trigger] spec_reaches(s, r as int, g, cc, depth);
                        assert(!spec_reaches(s, r as int, g, cc, depth));
                    }
                };
                if unbounded {
                    assert(history_before(s, c as int + 1)) by {
                        assert(s.decls@[c as int].kind == Kind::Append && s.decls@[c as int].window == 0);
                    };
                } else if history {
                    let cc = choose|cc: int|
                        0 <= cc < c as int && #[trigger] s.decls@[cc].kind == Kind::Append && s.decls@[cc].window == 0;
                    assert(0 <= cc < c as int + 1);
                } else {
                    assert(!history_before(s, c as int + 1)) by {
                        if history_before(s, c as int + 1) {
                            let cc = choose|cc: int|
                                0 <= cc < c as int + 1 && #[trigger] s.decls@[cc].kind == Kind::Append
                                && s.decls@[cc].window == 0;
                            if cc < c as int {
                                assert(history_before(s, c as int));
                            }
                        }
                    };
                }
                assert forall|j: int| 0 <= j < depths implies #[trigger] ok@[j]
                    == appended_reach_before(s, r as int, g, c as int + 1, j * (b as int))
                by {
                    let depth = j * (b as int);
                    assert(before[j] == appended_reach_before(s, r as int, g, c as int, depth));
                    if ok@[j] {
                        assert forall|cc: int| 0 <= cc < c as int + 1 && s.decls@[cc].kind == Kind::Append implies
                            #[trigger] spec_reaches(s, r as int, g, cc, depth)
                        by {
                            if cc < c as int {
                                assert(appended_reach_before(s, r as int, g, c as int, depth));
                            }
                        };
                    } else if before[j] {
                        assert(appended);
                        if unbounded {
                            // Every appended context before `c` reaches the depth, so every one
                            // without a window does: `full` held it before the scan.
                            assert(history_reach_before(s, r as int, g, c as int, depth)) by {
                                assert forall|cc: int| 0 <= cc < c as int && s.decls@[cc].kind == Kind::Append
                                    && s.decls@[cc].window == 0 implies #[trigger] spec_reaches(s, r as int, g, cc, depth)
                                by {
                                    assert(appended_reach_before(s, r as int, g, c as int, depth));
                                };
                            };
                            assert(full_before[j]);
                        }
                        assert(!spec_reaches(s, r as int, g, c as int, depth));
                    } else {
                        let cc = choose|cc: int|
                            0 <= cc < c as int && s.decls@[cc].kind == Kind::Append
                            && !#[trigger] spec_reaches(s, r as int, g, cc, depth);
                        assert(!spec_reaches(s, r as int, g, cc, depth));
                    }
                };
            }
            c = c + 1;
        }

        // The deepest depth every context reaches, sought from the deepest down: an overwritten
        // context reaches only the depths its group holds a snapshot at, so the snapshots are
        // looked up only at the depths every appended context reaches, and the deepest depth
        // where every overwritten context also holds one ends the search. A context without a
        // snapshot at a depth moves the search to the next shallower depth, never to `0`
        // unless no deeper common depth exists. Every context reaches depth `0`.
        let mut j: usize = depths - 1;
        let mut reached = false;
        while !reached && j > 0
            invariant
                s == *self,
                self.wf(),
                (r as int) < self.reqs@.len(),
                self.reqs@[r as int].state == RequestState::Waiting,
                g == self.reqs@[r as int].group as int,
                b == self.block_size,
                len == self.reqs@[r as int].rec@.len(),
                depths as int == (len as int - 1) / (b as int) + 1,
                nc == self.decls@.len(),
                ok@.len() == depths,
                forall|jj: int| 0 <= jj < depths
                    ==> #[trigger] ok@[jj] == appended_reach_before(s, r as int, g, nc as int, jj * (b as int)),
                full@.len() == depths,
                forall|jj: int| 0 <= jj < depths
                    ==> #[trigger] full@[jj] == history_reach_before(s, r as int, g, nc as int, jj * (b as int)),
                history == history_before(s, nc as int),
                j < depths,
                reached ==> spec_all_reach(s, r as int, g, j as int * (b as int)),
                forall|jj: int| j < jj < depths ==> !#[trigger] spec_all_reach(s, r as int, g, jj * (b as int)),
            decreases j as int + if reached { 0int } else { 1int },
        {
            proof {
                lemma_div_floor(len as int - 1, b as int);
                lemma_scale(j as int, (len as int - 1) / (b as int), b as int);
                lemma_depth(j as int, b as int);
                lemma_scale(1, j as int, b as int);
            }
            let depth = j * b;
            if ok[j] && self.snapshots_reach(r, depth) {
                proof {
                    lemma_all_reach_at(s, r as int, g, depth as int);
                }
                reached = true;
            } else {
                proof {
                    lemma_not_all_reach_at(s, r as int, g, depth as int);
                }
                j = j - 1;
            }
        }

        proof {
            let bi = b as int;
            lemma_div_floor(len as int - 1, bi);
            lemma_scale(j as int, (len as int - 1) / bi, bi);
            lemma_depth(j as int, bi);
            if !reached {
                assert(j == 0);
                assert forall|cc: int| 0 <= cc < nc implies spec_reaches(s, r as int, g, cc, 0) by {
                    lemma_reaches_zero(s, r as int, g, cc);
                };
                assert(0 * bi == 0);
                assert(spec_all_reach(s, r as int, g, j as int * bi));
            }
            assert(spec_all_reach(s, r as int, g, j as int * bi));
            assert forall|e: int| j as int * bi < e < len && e % bi == 0 implies
                !#[trigger] spec_all_reach(s, r as int, g, e)
            by {
                lemma_aligned(e, bi);
                lemma_div_is_ordered(e, len as int - 1, bi);
                lemma_scale(j as int, e / bi, bi);
                assert(!spec_all_reach(s, r as int, g, (e / bi) * bi));
            };
        }
        // The request's reach: the deepest depth every appended context without a window
        // reaches. It is deeper than the start when an overwritten context holds no snapshot, or
        // a windowed context no blocks, where those blocks end: the positions between are
        // computed again for them alone, and a step ending at the reach leaves both there. The
        // start is such a depth, so the search ends at it at the latest.
        let mut k: usize = depths - 1;
        if history {
            while k > j && !full[k]
                invariant
                    j <= k < depths,
                    full@.len() == depths,
                    forall|jj: int| k < jj < depths ==> !#[trigger] full@[jj],
                decreases k,
            {
                k = k - 1;
            }
        } else {
            k = j;
        }
        proof {
            let bi = b as int;
            lemma_div_floor(len as int - 1, bi);
            lemma_scale(k as int, (len as int - 1) / bi, bi);
            lemma_scale(j as int, k as int, bi);
            lemma_depth(k as int, bi);
            if history {
                // The start: every context reaches it, so every appended one without a window.
                assert(history_reach_before(s, r as int, g, nc as int, j as int * bi)) by {
                    assert forall|cc: int| 0 <= cc < nc && s.decls@[cc].kind == Kind::Append
                        && s.decls@[cc].window == 0 implies #[trigger] spec_reaches(s, r as int, g, cc, j as int * bi)
                    by {
                        assert(spec_all_reach(s, r as int, g, j as int * bi));
                    };
                };
                assert(full@[k as int]);
                assert forall|e: int| k as int * bi < e < len && e % bi == 0 implies
                    !#[trigger] history_reach_before(s, r as int, g, nc as int, e)
                by {
                    lemma_aligned(e, bi);
                    lemma_div_is_ordered(e, len as int - 1, bi);
                    lemma_scale(k as int, e / bi, bi);
                    assert(!full@[e / bi]);
                };
            }
        }
        let reach = k * b;

        (j * b, reach, memos)
    }

    /// One empty memo per declared context (`block_memos`).
    fn empty_memos(&self) -> (memos: Vec<Vec<Key>>)
        ensures
            forall|salt: Seq<u8>, rec: Seq<Token>, x: Seq<Placeholder>| block_memos(*self, salt, rec, x, memos@),
    {
        let nc = self.decls.len();
        let mut memos: Vec<Vec<Key>> = Vec::new();
        while memos.len() < nc
            invariant
                nc == self.decls@.len(),
                memos@.len() <= nc,
                forall|c: int| 0 <= c < memos@.len() ==> (#[trigger] memos@[c])@.len() == 0,
            decreases nc - memos@.len(),
        {
            memos.push(Vec::new());
        }
        memos
    }

    /// Narrows `ok` (indexed by the block-aligned depths `j * b` inside the record of request
    /// `r`) to the depths appended context `c` reaches in the request's group. Block `k` enters
    /// the depths from `(k + 1) * b` on, so one upward scan computes each block's digest once
    /// (`scan_block`).
    fn narrow_appended(&self, r: usize, c: usize, depths: usize, ok: &mut Vec<bool>, memo: &mut Vec<Key>)
        requires
            block_memo(self.computation, c as nat, self.decls@[c as int], self.reqs@[r as int].salt@,
                self.reqs@[r as int].rec@, self.reqs@[r as int].inputs@, self.block_size as nat, old(memo)@),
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
            block_memo(self.computation, c as nat, self.decls@[c as int], self.reqs@[r as int].salt@,
                self.reqs@[r as int].rec@, self.reqs@[r as int].inputs@, self.block_size as nat, final(memo)@),
    {
        hide(spec_block_digest);
        hide(spec_snap_digest);
        hide(spec_tail_digest);
        hide(crate::collections::seqs_to_map);
        let ghost s = *self;
        let ghost g = self.reqs@[r as int].group as int;
        let _len = self.reqs[r].rec.len();
        let b = self.block_size;
        let w = self.decls[c].window;
        proof {
            lemma_reaches_zero(s, r as int, g, c as int);
            lemma_div_pos_is_pos(_len - 1, b as int);
            lemma_div_floor(_len - 1, b as int);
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
                _len == self.reqs@[r as int].rec@.len(),
                _len >= 1,
                b == self.block_size,
                b >= 1,
                depths as int == (_len - 1) / (b as int) + 1,
                ((_len - 1) / (b as int)) * (b as int) <= _len - 1,
                0 <= k < depths,
                ok@.len() == depths,
                missing_ok(s, r as int, g, c as int, k as int, missing),
                match missing {
                    Some(m) => m < k,
                    None => true,
                },
                spec_reaches(s, r as int, g, c as int, 0),
                forall|j: int| 0 <= j < depths ==> #[trigger] ok@[j] == if 1 <= j <= k {
                    old(ok)@[j] && spec_reaches(s, r as int, g, c as int, j * (b as int))
                } else {
                    old(ok)@[j]
                },
                block_memo(s.computation, c as nat, s.decls@[c as int], s.reqs@[r as int].salt@,
                    s.reqs@[r as int].rec@, s.reqs@[r as int].inputs@, b as nat, memo@),
            decreases depths - k,
        {
            proof {
                lemma_scale(k as int + 1, (_len - 1) / (b as int), b as int);
            }
            missing = self.scan_block(r, c, k, missing, memo);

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
                if w == 0 {
                    // Unbounded context: no deeper depth can reach past the missing block.
                    let ghost m_idx = missing.unwrap() as int;
                    clear_ok_from(ok, k + 2);
                    proof {
                        reveal(missing_ok);
                        lemma_unbounded_none_past(s, r as int, g, c as int, m_idx, k as int + 2, depths as int);
                        assert(0 * (b as int) == 0);
                        assert forall|j: int| 0 <= j < depths implies
                            #[trigger] ok@[j] == (old(ok)@[j] && spec_reaches(s, r as int, g, c as int, j * (b as int)))
                        by {
                            if j == 0 {
                                assert(ok@[0] == old(ok)@[0]);
                            } else if j <= k as int {
                                assert(ok@[j] == (old(ok)@[j] && spec_reaches(s, r as int, g, c as int, j * (b as int))));
                            } else if j == k as int + 1 {
                                assert(!spec_reaches(s, r as int, g, c as int, (k as int + 1) * (b as int)));
                            } else {
                                assert(!spec_reaches(s, r as int, g, c as int, j * (b as int)));
                            }
                        };
                    }
                    return;
                }
            }
            k = k + 1;
        }
    }

    /// Looks up block `k` of appended context `c` of request `r` in the request's group:
    /// returns the block that decides the depths through `(k + 1) * b` (`missing_ok`) from the
    /// one that decides those through `k * b`. With an unbounded window and an unknown block
    /// already found, no deeper depth is reached and no digest is computed; a digest `memo`
    /// holds is not computed again.
    fn scan_block(&self, r: usize, c: usize, k: usize, missing: Option<usize>, memo: &mut Vec<Key>) -> (res: Option<usize>)
        requires
            block_memo(self.computation, c as nat, self.decls@[c as int], self.reqs@[r as int].salt@,
                self.reqs@[r as int].rec@, self.reqs@[r as int].inputs@, self.block_size as nat, old(memo)@),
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
            block_memo(self.computation, c as nat, self.decls@[c as int], self.reqs@[r as int].salt@,
                self.reqs@[r as int].rec@, self.reqs@[r as int].inputs@, self.block_size as nat, final(memo)@),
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
        let x = if k < memo.len() {
            memo[k]
        } else {
            let rec_chain = RecordChain {
                tokens: rec,
                inputs: req.inputs.as_slice(),
                chain: &req.chain,
                _salt: Ghost(req.salt@),
            };
            block_digest(
                DigestScope { computation: self.computation, ctx: c, block_size: self.block_size },
                decl.by_content,
                decl.after,
                &rec_chain,
                k,
            )
        };
        let known = match self.shared[req.group].get(&x) {
            Some(entry) => !entry.fenced,
            None => false,
        };
        proof {
            lemma_block_known(*self, r as int, g, c as int, k as int, x);
            lemma_scan_step(*self, r as int, g, c as int, k, missing, known);
        }
        // The scan reaches the blocks in order from block 0 until an unbounded window meets an
        // unknown block, so the memo stays a prefix of the blocks.
        if memo.len() == k {
            memo.push(x);
        }
        if known {
            missing
        } else {
            Some(k)
        }
    }

    /// Whether the group of request `r` holds a snapshot of every overwritten context at the
    /// block-aligned depth `d` inside its record (`snapshots_reached`). Stops at the first
    /// context without one, which computes no further digest.
    fn snapshots_reach(&self, r: usize, d: usize) -> (res: bool)
        requires
            self.wf(),
            (r as int) < self.reqs@.len(),
            self.reqs@[r as int].state != RequestState::Free,
            0 < d < self.reqs@[r as int].rec@.len(),
            d % self.block_size == 0,
        ensures
            res == snapshots_reached(*self, r as int, self.reqs@[r as int].group as int, d as int),
    {
        let ghost s = *self;
        let ghost g = self.reqs@[r as int].group as int;
        let req = &self.reqs[r];
        let group = req.group;
        let ghost rec = req.rec@;
        let b = self.block_size;
        let computation = self.computation;
        let nc = self.decls.len();

        let mut c: usize = 0;
        while c < nc
            invariant
                s == *self,
                (r as int) < self.reqs@.len(),
                *req == self.reqs@[r as int],
                g == req.group as int,
                group == req.group,
                0 <= g < self.shared@.len(),
                self.shared@[g].wf(),
                rec == req.rec@,
                spec_chain_ok(*req, b as nat),
                b == self.block_size,
                b >= 1,
                computation == self.computation,
                nc == self.decls@.len(),
                0 < d < rec.len(),
                0 <= c <= nc,
                forall|cc: int| 0 <= cc < c && s.decls@[cc].kind == Kind::Overwrite
                    ==> #[trigger] spec_reaches(s, r as int, g, cc, d as int),
            decreases nc - c,
        {
            if matches!(self.decls[c].kind, Kind::Overwrite) {
                let x = snap_digest(
                    DigestScope { computation, ctx: c, block_size: b },
                    &req.chain,
                    d,
                    Ghost((req.salt@, rec, req.inputs@)),
                );
                let known = match self.shared[group].get(&x) {
                    Some(entry) => !entry.fenced,
                    None => false,
                };
                proof {
                    lemma_found_readable_key(s, g, x);
                }
                if !known {
                    proof {
                        assert(!spec_reaches(s, r as int, g, c as int, d as int));
                    }
                    return false;
                }
            }
            c = c + 1;
        }
        true
    }

    /// Whether every context the layer declares keeps a tail (`spec_tail_capable`).
    fn tail_capable(&self) -> (res: bool)
        ensures
            res == spec_tail_capable(*self),
    {
        let nc = self.decls.len();
        let mut c: usize = 0;
        while c < nc
            invariant
                c <= nc,
                nc == self.decls@.len(),
                forall|cc: int| 0 <= cc < c ==> {
                    let d = #[trigger] self.decls@[cc];
                    &&& d.kind == Kind::Append
                    &&& !d.by_content
                    &&& d.after == 0
                },
            decreases nc - c,
        {
            let decl = &self.decls[c];
            if !matches!(decl.kind, Kind::Append) || decl.by_content || decl.after != 0 {
                proof {
                    assert(self.decls@[c as int] == *decl);
                }
                return false;
            }
            c = c + 1;
        }
        true
    }

    /// Whether the group of request `r` knows, for every context, a tail under the digest of the
    /// request's own tail key at depth `e`.
    fn tails_found(&self, r: usize, e: usize) -> (res: bool)
        requires
            self.wf(),
            (r as int) < self.reqs@.len(),
            self.reqs@[r as int].state != RequestState::Free,
            (e as int) <= self.reqs@[r as int].rec@.len(),
        ensures
            res == forall|c: int| 0 <= c < self.decls@.len() ==> self.found_readable_tail(
                self.reqs@[r as int].group as int,
                #[trigger] spec_tail_digest(
                    self.computation,
                    c as nat,
                    self.reqs@[r as int].salt@,
                    self.reqs@[r as int].rec@,
                    self.reqs@[r as int].inputs@,
                    e as int,
                    self.block_size as nat,
                ),
            ),
    {
        let req = &self.reqs[r];
        let ghost g = req.group as int;
        let nc = self.decls.len();
        let mut c: usize = 0;
        while c < nc
            invariant
                self.wf(),
                (r as int) < self.reqs@.len(),
                *req == self.reqs@[r as int],
                req.state != RequestState::Free,
                g == req.group as int,
                (e as int) <= req.rec@.len(),
                c <= nc,
                nc == self.decls@.len(),
                forall|cc: int| 0 <= cc < c ==> self.found_readable_tail(
                    g,
                    #[trigger] spec_tail_digest(self.computation, cc as nat, req.salt@, req.rec@, req.inputs@, e as int, self.block_size as nat),
                ),
            decreases nc - c,
        {
            let rec_chain = RecordChain {
                tokens: req.rec.as_slice(),
                inputs: req.inputs.as_slice(),
                chain: &req.chain,
                _salt: Ghost(req.salt@),
            };
            let x = tail_digest(
                DigestScope { computation: self.computation, ctx: c, block_size: self.block_size },
                &rec_chain,
                e,
            );
            let known = match self.shared[req.group].get(&x) {
                Some(entry) => !entry.fenced && matches!(entry.form, KeyForm::Tail),
                None => false,
            };
            proof {
                lemma_found_readable_tail_key(*self, g, x);
            }
            if !known {
                proof {
                    let ci = c as int;
                    let q = self.reqs@[r as int];
                    assert(!self.found_readable_tail(q.group as int, spec_tail_digest(self.computation, ci as nat, q.salt@, q.rec@, q.inputs@, e as int, self.block_size as nat)));
                }
                return false;
            }
            c = c + 1;
        }
        true
    }

    /// The depth `e` waiting request `r`, starting at the block-aligned depth `d`, continues to
    /// from tails: the deepest depth inside the block at `d`, short of the record's last token,
    /// at which its group knows a tail of every context under the request's own tail key; `d`
    /// when there is none, every context does not keep a tail, or the request skips reading the
    /// prefix cache. A tail of a request's own prefix is a migrated or preempted predecessor's
    /// partial last block (`KeepTail`).
    fn tail_end(&self, r: usize, d: usize) -> (e: usize)
        requires
            self.wf(),
            (r as int) < self.reqs@.len(),
            self.reqs@[r as int].state == RequestState::Waiting,
            spec_start(*self, r as int, d as int),
        ensures
            d <= e,
            (e as int) < self.reqs@[r as int].rec@.len(),
            (e as int) < (d as int) + (self.block_size as int),
            e > d ==> spec_tail_hit(*self, r as int, self.reqs@[r as int].group as int, e as int),
            forall|f: int| e < f < (d as int) + (self.block_size as int) && f < self.reqs@[r as int].rec@.len()
                ==> !#[trigger] spec_tail_hit(*self, r as int, self.reqs@[r as int].group as int, f),
    {
        let ghost g = self.reqs@[r as int].group as int;
        let group = self.reqs[r].group;
        proof {
            reveal(Contexts::tail_count_inv);
        }
        if self.reqs[r].skip_reading_prefix_cache || !self.tail_capable()
            || (self.decls.len() > 0 && self.tail_count[group] == 0)
        {
            proof {
                if self.decls@.len() > 0 && self.tail_count@[g] == 0 {
                    assert(Contexts::group_tails_of(self.shared@[g].map_view()).len() == 0);
                    assert forall|f: int| d < f < (d as int) + (self.block_size as int)
                        && f < self.reqs@[r as int].rec@.len()
                        implies !#[trigger] spec_tail_hit(*self, r as int, g, f)
                    by {
                        if spec_tail_hit(*self, r as int, g, f) {
                            let c0: int = 0;
                            let bytes = spec_tail_digest(
                                self.computation,
                                c0 as nat,
                                self.reqs@[r as int].salt@,
                                self.reqs@[r as int].rec@,
                                self.reqs@[r as int].inputs@,
                                f,
                                self.block_size as nat,
                            );
                            assert(0 <= c0 < self.decls@.len());
                            assert(self.found_readable_tail(g, bytes));
                            let dk = choose|dk: Key|
                                dk.0@ == bytes && #[trigger] self.readable(g, dk)
                                && self.entry(g, dk).form == KeyForm::Tail;
                            let tails = Contexts::group_tails_of(self.shared@[g].map_view());
                            assert(tails.contains(dk));
                            vstd::set::lemma_set_remove_len(tails, dk);
                        }
                    };
                }
            }
            return d;
        }
        let len = self.reqs[r].rec.len();
        let b = self.block_size;
        // The deepest candidate lies in the block at `d` and short of the record's last token,
        // which the request's first step computes.
        let mut f = if d + b - 1 < len - 1 { d + b - 1 } else { len - 1 };
        while f > d
            invariant
                self.wf(),
                (r as int) < self.reqs@.len(),
                self.reqs@[r as int].state == RequestState::Waiting,
                g == self.reqs@[r as int].group as int,
                len == self.reqs@[r as int].rec@.len(),
                b == self.block_size,
                spec_tail_capable(*self),
                !self.reqs@[r as int].skip_reading_prefix_cache,
                d <= f,
                (f as int) < (d as int) + (b as int),
                (f as int) < len,
                forall|ff: int| f < ff < (d as int) + (b as int) && ff < len ==> !#[trigger] spec_tail_hit(*self, r as int, g, ff),
            decreases f,
        {
            if self.tails_found(r, f) {
                return f;
            }
            f = f - 1;
        }
        d
    }

    /// Admits waiting request `r` at the start depth `d`, continuing from tails to `e`
    /// (`tail_end`): its cells become those `Admit` maps, in place. Returns the shared cells it
    /// maps (`(context, index, digest)`), the overwritten contexts whose private value it holds,
    /// and the tails it clones (`(context, index, digest)`).
    fn map_prefix(&mut self, r: usize, d: usize, e: usize, memos: &Vec<Vec<Key>>) -> (res: MappedPrefix)
        requires
            block_memos(*old(self), old(self).reqs@[r as int].salt@, old(self).reqs@[r as int].rec@,
                old(self).reqs@[r as int].inputs@, memos@),
            old(self).wf(),
            (r as int) < old(self).reqs@.len(),
            old(self).reqs@[r as int].state == RequestState::Waiting,
            old(self).reqs@[r as int].steps@.len() == 0,
            spec_start(*old(self), r as int, d as int),
            d <= e,
            (e as int) < old(self).reqs@[r as int].rec@.len(),
            (e as int) < (d as int) + (old(self).block_size as int),
            e > d ==> spec_tail_hit(*old(self), r as int, old(self).reqs@[r as int].group as int, e as int),
            forall|f: int| e < f < (d as int) + (old(self).block_size as int) && f < old(self).reqs@[r as int].rec@.len()
                ==> !#[trigger] spec_tail_hit(*old(self), r as int, old(self).reqs@[r as int].group as int, f),
        ensures
            spec_admit(*old(self), *final(self), r),
            final(self).id_index_inv(),
            final(self).held_inv(),
            final(self).snap_slot_inv(),
            final(self).digests_inv(),
            final(self).tail_count_inv(),
            final(self).free_hint_inv(),
            final(self).outputs == old(self).outputs,
    {
        let ghost pre = *self;
        let g = self.reqs[r].group;

        // The request leaves its slot while its cells change; a placeholder holds the slot.
        let mut req = vacant_request();
        self.reqs.set_and_swap(r, &mut req);
        proof {
            reveal(Contexts::held_inv);
            assert(pre.held_inv());
        }
        let mut group = GroupHeld {
            held: DenseMap::new(),
            unheld: DenseMap::new(),
            holders: Ghost(self.holders@[g as int]),
        };
        self.held.set_and_swap(g, &mut group.held);
        self.unheld_named.set_and_swap(g, &mut group.unheld);
        proof {
            assert(Contexts::group_held_ok(
                group.held,
                group.holders@,
                pre.reqs@.len() as int,
                pre.decls@.len() as int,
                pre.num_indices as int,
            ));
            assert(pre.group_holders_match(g as int, group.holders@));
            assert(Contexts::group_unheld_ok(
                group.unheld,
                self.shared@[g as int].map_view(),
                group.held.map_view(),
            ));
            assert forall|d2: Key, cell: (int, int, int)|
                #[trigger] has_holder(group.holders@, d2, cell) implies cell.0 != r as int
            by {
                assert(pre.cell_holds_shared(g as int, d2, cell.0, cell.1, cell.2));
            };
        }

        let res = self.admit_cells(
            &mut req,
            AdmitSpan { d, e, g },
            memos,
            &mut group,
            Ghost((r as int, pre.reqs@.len() as int)),
        );
        // The digests hashed beforehand served this admission; a request that skipped reading
        // the prefix cache keeps them until its first `Commit` so `land_filled` reuses them.
        if !req.skip_reading_prefix_cache {
            req.digests = None;
        }
        req.state = RequestState::Running;
        req.n = e;
        req.published = e;
        self.held.set_and_swap(g, &mut group.held);
        self.unheld_named.set_and_swap(g, &mut group.unheld);
        self.holders = Ghost(self.holders@.update(g as int, group.holders@));
        self.reqs.set_and_swap(r, &mut req);

        proof {
            reveal(spec_admit);
            reveal(Contexts::held_inv);
            lemma_tail_block(d as int, e as int, self.block_size as int);
            assert(pre.reqs@[r as int].rec@.len() < pre.max_len as int);
            assert forall|gg: int| 0 <= gg < pre.shared@.len() implies
                #[trigger] spec_group_same(pre, *self, gg)
            by {};
            lemma_id_index_frame(pre, *self);
            assert forall|gg: int| 0 <= gg < self.shared@.len() implies {
                &&& Contexts::group_held_ok(
                    #[trigger] self.held@[gg],
                    self.holders@[gg],
                    self.reqs@.len() as int,
                    self.decls@.len() as int,
                    self.num_indices as int,
                )
                &&& self.group_holders_match(gg, self.holders@[gg])
            } by {
                if gg == g as int {
                    assert forall|rr: int, c: int, k: int|
                        0 <= rr < self.reqs@.len()
                        && self.reqs@[rr].state == RequestState::Running
                        && self.reqs@[rr].group as int == gg
                        && 0 <= c < self.decls@.len()
                        && 0 <= k < self.num_indices as int implies
                        match #[trigger] self.reqs@[rr].tab@[c]@[k] {
                            Cell::Shared(dx) => self.holders@[gg].dom().contains(dx) && self.holders@[gg][dx].contains((rr, c, k)),
                            _ => true,
                        }
                    by {
                        if rr == r as int {
                            if let Cell::Shared(dx) = self.reqs@[rr].tab@[c]@[k] {
                                assert(has_holder(self.holders@[gg], dx, (rr, c, k)));
                            }
                        } else {
                            assert(self.reqs@[rr] == pre.reqs@[rr]);
                            assert(pre.reqs@[rr].tab@[c]@[k] == self.reqs@[rr].tab@[c]@[k]);
                            if let Cell::Shared(dx) = self.reqs@[rr].tab@[c]@[k] {
                                assert(has_holder(pre.holders@[gg], dx, (rr, c, k)));
                                assert(has_holder(self.holders@[gg], dx, (rr, c, k)));
                            }
                        }
                    };
                    assert forall|dx: Key, cell: (int, int, int)|
                        self.holders@[gg].dom().contains(dx) && #[trigger] self.holders@[gg][dx].contains(cell) implies
                        self.cell_holds_shared(gg, dx, cell.0, cell.1, cell.2)
                    by {
                        assert(has_holder(self.holders@[gg], dx, cell));
                        if has_holder(pre.holders@[gg], dx, cell) {
                            assert(pre.cell_holds_shared(gg, dx, cell.0, cell.1, cell.2));
                            assert(cell.0 != r as int);
                            assert(self.reqs@[cell.0] == pre.reqs@[cell.0]);
                        } else {
                            assert(cell.0 == r as int);
                            assert(self.reqs@[r as int].group as int == gg);
                        }
                    };
                } else {
                    assert(self.held@[gg] == pre.held@[gg]);
                    assert(self.holders@[gg] == pre.holders@[gg]);
                    assert(self.unheld_named@[gg] == pre.unheld_named@[gg]);
                    assert forall|rr: int, c: int, k: int|
                        0 <= rr < self.reqs@.len()
                        && self.reqs@[rr].state == RequestState::Running
                        && self.reqs@[rr].group as int == gg
                        && 0 <= c < self.decls@.len()
                        && 0 <= k < self.num_indices as int implies
                        match #[trigger] self.reqs@[rr].tab@[c]@[k] {
                            Cell::Shared(dx) => self.holders@[gg].dom().contains(dx) && self.holders@[gg][dx].contains((rr, c, k)),
                            _ => true,
                        }
                    by {
                        assert(rr != r as int);
                        assert(self.reqs@[rr] == pre.reqs@[rr]);
                        assert(pre.reqs@[rr].tab@[c]@[k] == self.reqs@[rr].tab@[c]@[k]);
                    };
                    assert forall|dx: Key, cell: (int, int, int)|
                        self.holders@[gg].dom().contains(dx) && #[trigger] self.holders@[gg][dx].contains(cell) implies
                        self.cell_holds_shared(gg, dx, cell.0, cell.1, cell.2)
                    by {
                        assert(pre.cell_holds_shared(gg, dx, cell.0, cell.1, cell.2));
                        assert(cell.0 != r as int);
                        assert(self.reqs@[cell.0] == pre.reqs@[cell.0]);
                    };
                }
            };
            assert forall|gg: int| 0 <= gg < self.shared@.len() implies Contexts::group_unheld_ok(
                #[trigger] self.unheld_named@[gg],
                self.shared@[gg].map_view(),
                self.held@[gg].map_view(),
            ) by {
                if gg != g as int {
                    assert(self.unheld_named@[gg] == pre.unheld_named@[gg]);
                    assert(self.shared@[gg] == pre.shared@[gg]);
                    assert(self.held@[gg] == pre.held@[gg]);
                    assert(Contexts::group_unheld_ok(
                        pre.unheld_named@[gg],
                        pre.shared@[gg].map_view(),
                        pre.held@[gg].map_view(),
                    ));
                }
            };
            assert(self.held_inv());
            assert(self.snap_slot_inv()) by {
                reveal(Contexts::snap_slot_inv);
                assert(pre.snap_slot_inv());
                assert forall|rr: int|
                    0 <= rr < self.reqs@.len() && (#[trigger] self.reqs@[rr]).state == RequestState::Running
                implies {
                    let q = self.reqs@[rr];
                    &&& q.snap_slot@.len() == self.decls@.len()
                    &&& forall|c: int, k: int|
                        0 <= c < self.decls@.len()
                        && self.decls@[c].kind == Kind::Overwrite
                        && 0 <= k < self.num_indices as int
                        && (#[trigger] q.tab@[c]@[k]) != Cell::Empty
                        ==> q.snap_slot@[c] == Some(k as usize)
                } by {
                    if rr != r as int {
                        assert(self.reqs@[rr] == pre.reqs@[rr]);
                        assert(pre.reqs@[rr].state == RequestState::Running);
                    }
                };
            };
            assert forall|rr: int| 0 <= rr < self.reqs@.len() && (#[trigger] self.reqs@[rr]).digests.is_some() implies {
                &&& rr < pre.reqs@.len()
                &&& self.reqs@[rr].digests == pre.reqs@[rr].digests
                &&& (self.reqs@[rr].state == pre.reqs@[rr].state
                    || self.reqs@[rr].state == RequestState::Waiting
                    || self.reqs@[rr].state == RequestState::Running)
                &&& self.reqs@[rr].salt@ == pre.reqs@[rr].salt@
                &&& self.reqs@[rr].rec@ == pre.reqs@[rr].rec@
                &&& self.reqs@[rr].inputs@ == pre.reqs@[rr].inputs@
            } by {
                if rr == r as int {
                    assert(self.reqs@[rr].state == RequestState::Running);
                } else {
                    assert(self.reqs@[rr] == pre.reqs@[rr]);
                }
            };
            lemma_digests_frame(pre, *self);
            lemma_tail_count_same_shared(pre, *self);
            assert forall|i: int| 0 <= i < pre.reqs@.len() && (#[trigger] pre.reqs@[i]).state != RequestState::Free implies
                self.reqs@[i].state != RequestState::Free
            by {
                if i != r as int {
                    assert(self.reqs@[i] == pre.reqs@[i]);
                }
            };
            lemma_free_hint_frame(pre, *self);
        }
        res
    }

    /// Sets the cells of request `req` (taken out of its slot, waiting with no cell) to those
    /// `Admit` gives it at the start depth `span.d`, continuing from tails to `span.e`, and its
    /// private overwritten values. Touches only the cells it maps. Returns those cells (`(context,
    /// index, digest)`), the overwritten contexts, and the tails each context's private block at
    /// `span.d` clones (`(context, index, digest)`).
    fn admit_cells(
        &self,
        req: &mut Request,
        span: AdmitSpan,
        memos: &Vec<Vec<Key>>,
        group: &mut GroupHeld,
        Ghost(slot): Ghost<(int, int)>,
    ) -> (res: MappedPrefix)
        requires
            block_memos(*self, old(req).salt@, old(req).rec@, old(req).inputs@, memos@),
            self.block_size >= 1,
            (self.num_indices as int) * (self.block_size as int) >= self.max_len as int,
            forall|c: int| 0 <= c < self.decls@.len() ==> self.decl_ok(#[trigger] self.decls@[c]),
            (span.g as int) < self.shared@.len(),
            self.shared@[span.g as int].wf(),
            0 <= slot.0 < slot.1,
            Contexts::group_held_ok(old(group).held, old(group).holders@, slot.1, self.decls@.len() as int, self.num_indices as int),
            Contexts::group_unheld_ok(old(group).unheld, self.shared@[span.g as int].map_view(), old(group).held.map_view()),
            forall|d2: Key, cell: (int, int, int)|
                #[trigger] has_holder(old(group).holders@, d2, cell) ==> cell.0 != slot.0,
            spec_req_shape(
                *old(req),
                self.decls@.len() as int,
                self.num_indices as int,
                self.block_size as nat,
            ),
            spec_chain_ok(*old(req), self.block_size as nat),
            spec_cells_released(*old(req), self.block_size as nat),
            (span.d as int) < old(req).rec@.len(),
            (span.d as int) < self.max_len as int,
            (span.d as int) % (self.block_size as int) == 0,
            span.d <= span.e,
            (span.e as int) < old(req).rec@.len(),
            (span.e as int) < (span.d as int) + (self.block_size as int),
            span.e > span.d ==> spec_tail_capable(*self),
        ensures
            final(req).state == old(req).state,
            final(req).n == old(req).n,
            spec_same_record(*final(req), *old(req)),
            final(req).steps@ == old(req).steps@,
            final(req).digests == old(req).digests,
            Contexts::group_held_ok(final(group).held, final(group).holders@, slot.1, self.decls@.len() as int, self.num_indices as int),
            Contexts::group_unheld_ok(final(group).unheld, self.shared@[span.g as int].map_view(), final(group).held.map_view()),
            forall|d2: Key, cell: (int, int, int)|
                #[trigger] has_holder(final(group).holders@, d2, cell) ==>
                has_holder(old(group).holders@, d2, cell)
                    || (cell.0 == slot.0 && 0 <= cell.1 < self.decls@.len() && 0 <= cell.2 < self.num_indices as int
                        && final(req).tab@[cell.1]@[cell.2] == Cell::Shared(d2)),
            forall|d2: Key, cell: (int, int, int)|
                #[trigger] has_holder(old(group).holders@, d2, cell) ==>
                has_holder(final(group).holders@, d2, cell),
            forall|cc: int, kk: int| 0 <= cc < self.decls@.len() && 0 <= kk < self.num_indices as int ==>
                match #[trigger] final(req).tab@[cc]@[kk] {
                    Cell::Shared(d2) => has_holder(final(group).holders@, d2, (slot.0, cc, kk)),
                    _ => true,
                },
            forall|c: int, k: int| 0 <= c < self.decls@.len() && 0 <= k < self.num_indices as int ==>
                #[trigger] final(req).pval@[c][k] == if span.e > span.d && k * (self.block_size as int) == span.d as int {
                    tail_val(self.computation, c as nat, old(req).rec@, span.d as int, span.e as int, self.block_size as nat)
                } else {
                    old(req).pval@[c][k]
                },
            spec_req_shape(
                *final(req),
                self.decls@.len() as int,
                self.num_indices as int,
                self.block_size as nat,
            ),
            forall|c: int, k: int| 0 <= c < self.decls@.len() && 0 <= k < self.num_indices as int ==>
                admit_cell(*self, old(req).salt@, old(req).rec@, old(req).inputs@, c, k, span.d as int, span.e as int, #[trigger] final(req).tab@[c]@[k]),
            forall|c: int| 0 <= c < self.decls@.len() ==>
                (#[trigger] final(req).live@[c]) == (self.decls@[c].kind == Kind::Overwrite),
            forall|c: int| 0 <= c < self.decls@.len() ==> #[trigger] final(req).lval@[c]
                == if self.decls@[c].kind == Kind::Overwrite {
                    Some(state_at(self.computation, c as nat, old(req).rec@, span.d as int))
                } else {
                    None
                },
            final(req).snap_slot@.len() == self.decls@.len(),
            forall|c: int, k: int|
                0 <= c < self.decls@.len()
                && self.decls@[c].kind == Kind::Overwrite
                && 0 <= k < self.num_indices as int
                && (#[trigger] final(req).tab@[c]@[k]) != Cell::Empty
                ==> final(req).snap_slot@[c] == Some(k as usize),
    {
        let d = span.d;
        let e = span.e;
        let g = span.g;
        let ghost r = slot.0;
        let ghost reqs_len = slot.1;
        let ghost s = *self;
        let ghost p = *req;
        let ghost h0 = group.holders@;
        let ghost ni = self.num_indices as int;
        let b = self.block_size;
        let nc = self.decls.len();
        let shared_g = &self.shared[g];
        proof {
            lemma_aligned(d as int, b as int);
            lemma_scale((d / b) as int, ni, b as int);
            lemma_tail_block(d as int, e as int, b as int);
        }

        // The blocks wholly below the start; a tail continues the block at the start.
        let top = d / b;
        let mut mapped: Vec<(usize, usize, Key)> = Vec::new();
        let mut live: Vec<usize> = Vec::new();
        let mut cloned: Vec<(usize, usize, Key)> = Vec::new();
        let mut snap_slot: Vec<Option<usize>> = Vec::with_capacity(nc);
        let mut c: usize = 0;
        while c < nc
            invariant
                s == *self,
                b == self.block_size,
                b >= 1,
                nc == self.decls@.len(),
                ni == self.num_indices as int,
                (g as int) < self.shared@.len(),
                *shared_g == self.shared@[g as int],
                shared_g.wf(),
                0 <= r < reqs_len,
                Contexts::group_held_ok(group.held, group.holders@, reqs_len, nc as int, ni),
                Contexts::group_unheld_ok(group.unheld, shared_g.map_view(), group.held.map_view()),
                forall|d2: Key, cell: (int, int, int)|
                    #[trigger] has_holder(h0, d2, cell) ==> cell.0 != r,
                forall|d2: Key, cell: (int, int, int)|
                    #[trigger] has_holder(group.holders@, d2, cell) ==>
                    has_holder(h0, d2, cell)
                        || (cell.0 == r && 0 <= cell.1 < c && 0 <= cell.2 < ni
                            && req.tab@[cell.1]@[cell.2] == Cell::Shared(d2)),
                forall|d2: Key, cell: (int, int, int)|
                    #[trigger] has_holder(h0, d2, cell) ==>
                    has_holder(group.holders@, d2, cell),
                forall|cc: int, kk: int| 0 <= cc < c && 0 <= kk < ni ==>
                    match #[trigger] req.tab@[cc]@[kk] {
                        Cell::Shared(d2) => has_holder(group.holders@, d2, (r, cc, kk)),
                        _ => true,
                    },
                forall|cc: int| 0 <= cc < nc ==> self.decl_ok(#[trigger] self.decls@[cc]),
                top as int == (d as int) / (b as int),
                top as int == (e as int) / (b as int),
                (top as int) * (b as int) == d as int,
                (top as int) < ni,
                (d as int) < p.rec@.len(),
                d <= e,
                (e as int) < p.rec@.len(),
                (e as int) < (d as int) + (b as int),
                e > d ==> spec_tail_capable(s),
                spec_chain_ok(p, b as nat),
                0 <= c <= nc,
                req.state == p.state,
                req.n == p.n,
                spec_same_record(*req, p),
                req.steps@ == p.steps@,
                req.digests == p.digests,
                spec_req_shape(*req, nc as int, ni, b as nat),
                req.pval@ == p.pval@,
                forall|cc: int, k: int| 0 <= cc < c && 0 <= k < ni ==>
                    admit_cell(s, p.salt@, p.rec@, p.inputs@, cc, k, d as int, e as int, #[trigger] req.tab@[cc]@[k]),
                forall|cc: int, k: int| c <= cc < nc && 0 <= k < ni
                    ==> #[trigger] req.tab@[cc]@[k] == Cell::Empty,
                forall|cc: int| 0 <= cc < c
                    ==> (#[trigger] req.live@[cc]) == (self.decls@[cc].kind == Kind::Overwrite),
                forall|cc: int| c <= cc < nc ==> !(#[trigger] req.live@[cc]),
                forall|cc: int| 0 <= cc < c ==> #[trigger] req.lval@[cc]
                    == if self.decls@[cc].kind == Kind::Overwrite {
                        Some(state_at(self.computation, cc as nat, p.rec@, d as int))
                    } else {
                        None
                    },
                forall|cc: int| c <= cc < nc ==> (#[trigger] req.lval@[cc]).is_none(),
                snap_slot@.len() == c,
                forall|cc: int, k: int|
                    0 <= cc < c
                    && self.decls@[cc].kind == Kind::Overwrite
                    && 0 <= k < ni
                    && (#[trigger] req.tab@[cc]@[k]) != Cell::Empty
                    ==> snap_slot@[cc] == Some(k as usize),
                block_memos(s, p.salt@, p.rec@, p.inputs@, memos@),
            decreases nc - c,
        {
            // Context `c`'s row leaves the table while its cells change.
            let mut row: Vec<Cell> = Vec::new();
            req.tab.set_and_swap(c, &mut row);
            let ghost hc = group.holders@;

            if matches!(self.decls[c].kind, Kind::Append) {
                let src = AdmitSource {
                    rec: req.rec.as_slice(),
                    inputs: req.inputs.as_slice(),
                    chain: &req.chain,
                    memo: &memos[c],
                    _salt: Ghost(req.salt@),
                    _slot: Ghost((r, reqs_len)),
                };
                let clone = self.appended_row(
                    &src,
                    AdmitRowSpan { c, d, e, top },
                    &mut row,
                    &mut mapped,
                    shared_g,
                    group,
                );
                if let Some(x) = clone {
                    cloned.push((c, top, x));
                }
                snap_slot.push(None);
            } else {
                // A declaration with an overwritten context keeps no tail: the request starts
                // at `d`.
                proof {
                    if e > d {
                        assert(s.decls@[c as int].kind == Kind::Append);
                    }
                }
                // The overwritten value is copied from the snapshot at the start (or initial).
                if d > 0 {
                    proof {
                        // A start past position 0 is at least one block deep.
                        assert(top >= 1) by (nonlinear_arith)
                            requires (top as int) * (b as int) == d as int, d > 0;
                    }
                    let x = snap_digest(
                        DigestScope { computation: self.computation, ctx: c, block_size: b },
                        &req.chain,
                        d,
                        Ghost((req.salt@, req.rec@, req.inputs@)),
                    );
                    row.set(top - 1, Cell::Shared(x));
                    inc_held_cell(
                        group,
                        shared_g,
                        x,
                        Ghost((r, c as int, (top - 1) as int)),
                        Ghost((reqs_len, nc as int, ni)),
                    );
                    mapped.push((c, top - 1, x));
                    snap_slot.push(Some(top - 1));
                } else {
                    snap_slot.push(None);
                }
                req.live.set(c, true);
                let ghost value = state_at(self.computation, c as nat, req.rec@, d as int);
                req.lval = Ghost(req.lval@.update(c as int, Some(value)));
                live.push(c);
                proof {
                    assert forall|k: int| 0 <= k < ni implies
                        admit_cell(s, p.salt@, p.rec@, p.inputs@, c as int, k, d as int, e as int, #[trigger] row@[k])
                    by {
                        lemma_scale(k + 1, top as int, b as int);
                        if d > 0 && k == top - 1 {
                            lemma_shared_exists(row@[k], spec_snap_digest(
                                s.computation,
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
                assert forall|d2: Key, cell: (int, int, int)|
                    #[trigger] has_holder(group.holders@, d2, cell) implies
                    has_holder(h0, d2, cell)
                        || (cell.0 == r && 0 <= cell.1 < c + 1 && 0 <= cell.2 < ni
                            && req.tab@[cell.1]@[cell.2] == Cell::Shared(d2))
                by {
                    if !has_holder(hc, d2, cell) {
                        assert(cell.0 == r && cell.1 == c as int && 0 <= cell.2 < ni && done[cell.2] == Cell::Shared(d2));
                    }
                };
                assert forall|cc: int, kk: int| 0 <= cc < c + 1 && 0 <= kk < ni implies
                    match #[trigger] req.tab@[cc]@[kk] {
                        Cell::Shared(d2) => has_holder(group.holders@, d2, (r, cc, kk)),
                        _ => true,
                    }
                by {
                    if cc < c as int {
                        if let Cell::Shared(d2) = req.tab@[cc]@[kk] {
                            assert(has_holder(hc, d2, (r, cc, kk)));
                            assert(has_holder(group.holders@, d2, (r, cc, kk)));
                        }
                    } else {
                        assert(req.tab@[cc]@[kk] == done[kk]);
                    }
                };
            }
            c = c + 1;
        }

        // Each context's block at the start continues as a private copy of the tail its group
        // holds under the digest of the request's own tail key at `e` (a clone): it holds the
        // content of the positions `[d, e)`, which that digest names (H1).
        let ghost clones = Seq::new(nc as nat, |cc: int| Seq::new(ni as nat, |k: int|
            if e > d && k * (b as int) == d as int {
                tail_val(s.computation, cc as nat, p.rec@, d as int, e as int, b as nat)
            } else {
                p.pval@[cc][k]
            }
        ));
        req.pval = Ghost(clones);
        proof {
            assert forall|cc: int, k: int| 0 <= cc < nc && 0 <= k < ni implies
                (#[trigger] req.pval@[cc][k]).len() == b as int
            by {};
        }
        req.snap_slot = snap_slot;
        (mapped, live, cloned)
    }

    /// The row `Admit` gives appended context `span.c` of a request over `src`, starting at the
    /// block-aligned depth `span.d` (block `span.top`) and continuing from tails to `span.e`: the
    /// shared blocks below `span.d` the window reads at `span.e` (recorded in `mapped`), and the
    /// private block at `span.d` when `span.e > span.d`, whose tail digest it returns.
    fn appended_row(
        &self,
        src: &AdmitSource<'_>,
        span: AdmitRowSpan,
        row: &mut Vec<Cell>,
        mapped: &mut Vec<(usize, usize, Key)>,
        shared_g: &DenseMap<Key, Shared>,
        group: &mut GroupHeld,
    ) -> (clone: Option<Key>)
        requires
            block_memo(self.computation, span.c as nat, self.decls@[span.c as int], src._salt@, src.rec@, src.inputs@, self.block_size as nat, src.memo@),
            self.block_size >= 1,
            (span.c as int) < self.decls@.len(),
            self.decls@[span.c as int].kind == Kind::Append,
            self.decls@[span.c as int].after <= 1,
            (span.top as int) * (self.block_size as int) == span.d as int,
            span.top as int == (span.e as int) / (self.block_size as int),
            (span.top as int) < old(row)@.len(),
            old(row)@.len() == self.num_indices as int,
            forall|k: int| 0 <= k < old(row)@.len() ==> #[trigger] old(row)@[k] == Cell::Empty,
            span.d <= span.e,
            (span.e as int) < src.rec@.len(),
            (span.e as int) < (span.d as int) + (self.block_size as int),
            src.chain@.len() == (src.rec@.len() as int) / (self.block_size as int) + 1,
            forall|j: int| 0 <= j < src.chain@.len()
                ==> (#[trigger] src.chain@[j]).0@ == spec_chain(src._salt@, src.rec@, src.inputs@, j as nat, self.block_size as nat),
            0 <= src._slot@.0 < src._slot@.1,
            Contexts::group_held_ok(old(group).held, old(group).holders@, src._slot@.1, self.decls@.len() as int, self.num_indices as int),
            Contexts::group_unheld_ok(old(group).unheld, shared_g.map_view(), old(group).held.map_view()),
            shared_g.wf(),
            forall|d2: Key, cell: (int, int, int)|
                #[trigger] has_holder(old(group).holders@, d2, cell) ==> !(cell.0 == src._slot@.0 && cell.1 == span.c as int),
        ensures
            final(row)@.len() == old(row)@.len(),
            forall|k: int| 0 <= k < self.num_indices as int ==>
                admit_cell(*self, src._salt@, src.rec@, src.inputs@, span.c as int, k, span.d as int, span.e as int, #[trigger] final(row)@[k]),
            (span.e > span.d) == clone.is_some(),
            Contexts::group_held_ok(final(group).held, final(group).holders@, src._slot@.1, self.decls@.len() as int, self.num_indices as int),
            Contexts::group_unheld_ok(final(group).unheld, shared_g.map_view(), final(group).held.map_view()),
            forall|d2: Key, cell: (int, int, int)|
                #[trigger] has_holder(final(group).holders@, d2, cell) ==>
                has_holder(old(group).holders@, d2, cell)
                    || (cell.0 == src._slot@.0 && cell.1 == span.c as int && 0 <= cell.2 < self.num_indices as int
                        && final(row)@[cell.2] == Cell::Shared(d2)),
            forall|d2: Key, cell: (int, int, int)|
                #[trigger] has_holder(old(group).holders@, d2, cell) ==>
                has_holder(final(group).holders@, d2, cell),
            forall|kk: int| 0 <= kk < self.num_indices as int ==>
                match #[trigger] final(row)@[kk] {
                    Cell::Shared(d2) => has_holder(final(group).holders@, d2, (src._slot@.0, span.c as int, kk)),
                    _ => true,
                },
    {
        let c = span.c;
        let d = span.d;
        let e = span.e;
        let top = span.top;
        let rec = src.rec;
        let inputs = src.inputs;
        let chain = src.chain;
        let ghost salt = src._salt@;
        let b = self.block_size;
        let ghost ni = self.num_indices as int;
        // The window reads block `k` at the request's committed positions `e` when
        // `(k + 1) * b + w > e`: from block `lo` on.
        let w = self.decls[c].window;
        let lo = if w == 0 || w >= e { 0 } else { (e - w) / b };
        proof {
            if w > 0 && w < e {
                lemma_div_is_ordered((e - w) as int, e as int, b as int);
            }
        }
        self.map_blocks(
            src,
            MapBlocksSpan { c, lo, top },
            row,
            mapped,
            shared_g,
            group,
        );

        let mut clone: Option<Key> = None;
        if e > d {
            let rec_chain = RecordChain {
                tokens: rec,
                inputs,
                chain,
                _salt: Ghost(salt),
            };
            let x = tail_digest(
                DigestScope { computation: self.computation, ctx: c, block_size: b },
                &rec_chain,
                e,
            );
            row.set(top, Cell::Own);
            clone = Some(x);
        }
        proof {
            assert forall|k: int| 0 <= k < ni implies
                admit_cell(*self, salt, rec@, inputs@, c as int, k, d as int, e as int, #[trigger] row@[k])
            by {
                lemma_scale(k + 1, top as int, b as int);
                lemma_scale(k, top as int, b as int);
                lemma_scale(0, k + 1, b as int);
                if w > 0 && w < e {
                    lemma_window(k, b as int, (e - w) as int);
                }
                if lo <= k < top {
                    lemma_shared_exists(row@[k], spec_block_digest(
                        self.computation,
                        c as nat,
                        self.decls@[c as int].by_content,
                        self.decls@[c as int].after as nat,
                        salt,
                        rec@,
                        inputs@,
                        k,
                        b as nat,
                    ));
                }
            };
        }
        clone
    }

    /// Maps blocks `span.lo .. span.top` of appended context `span.c` of a request over `src`:
    /// each cell of `row` becomes the shared block under its key's digest, recorded in `mapped`
    /// as `(c, k, digest)`.
    fn map_blocks(
        &self,
        src: &AdmitSource<'_>,
        span: MapBlocksSpan,
        row: &mut Vec<Cell>,
        mapped: &mut Vec<(usize, usize, Key)>,
        shared_g: &DenseMap<Key, Shared>,
        group: &mut GroupHeld,
    )
        requires
            block_memo(self.computation, span.c as nat, self.decls@[span.c as int], src._salt@, src.rec@, src.inputs@, self.block_size as nat, src.memo@),
            self.block_size >= 1,
            (span.c as int) < self.decls@.len(),
            self.decls@[span.c as int].after <= 1,
            span.lo <= span.top,
            (span.top as int) <= old(row)@.len(),
            old(row)@.len() == self.num_indices as int,
            (span.top as int) * (self.block_size as int) < src.rec@.len(),
            src.chain@.len() == (src.rec@.len() as int) / (self.block_size as int) + 1,
            forall|j: int| 0 <= j < src.chain@.len()
                ==> (#[trigger] src.chain@[j]).0@ == spec_chain(src._salt@, src.rec@, src.inputs@, j as nat, self.block_size as nat),
            0 <= src._slot@.0 < src._slot@.1,
            Contexts::group_held_ok(old(group).held, old(group).holders@, src._slot@.1, self.decls@.len() as int, self.num_indices as int),
            Contexts::group_unheld_ok(old(group).unheld, shared_g.map_view(), old(group).held.map_view()),
            shared_g.wf(),
            forall|d2: Key, cell: (int, int, int)|
                #[trigger] has_holder(old(group).holders@, d2, cell) ==>
                !(cell.0 == src._slot@.0 && cell.1 == span.c as int && span.lo <= cell.2 < span.top),
        ensures
            final(row)@.len() == old(row)@.len(),
            Contexts::group_held_ok(final(group).held, final(group).holders@, src._slot@.1, self.decls@.len() as int, self.num_indices as int),
            Contexts::group_unheld_ok(final(group).unheld, shared_g.map_view(), final(group).held.map_view()),
            forall|d2: Key, cell: (int, int, int)|
                #[trigger] has_holder(final(group).holders@, d2, cell) ==>
                has_holder(old(group).holders@, d2, cell)
                    || (cell.0 == src._slot@.0 && cell.1 == span.c as int && span.lo <= cell.2 < span.top
                        && final(row)@[cell.2] == Cell::Shared(d2)),
            forall|d2: Key, cell: (int, int, int)|
                #[trigger] has_holder(old(group).holders@, d2, cell) ==>
                has_holder(final(group).holders@, d2, cell),
            forall|kk: int| span.lo <= kk < span.top ==>
                match #[trigger] final(row)@[kk] {
                    Cell::Shared(d2) => has_holder(final(group).holders@, d2, (src._slot@.0, span.c as int, kk)),
                    _ => true,
                },
            forall|k: int| 0 <= k < old(row)@.len() ==> if span.lo <= k < span.top {
                shared_under(#[trigger] final(row)@[k], spec_block_digest(
                    self.computation,
                    span.c as nat,
                    self.decls@[span.c as int].by_content,
                    self.decls@[span.c as int].after as nat,
                    src._salt@,
                    src.rec@,
                    src.inputs@,
                    k,
                    self.block_size as nat,
                ))
            } else {
                final(row)@[k] == old(row)@[k]
            },
    {
        let c = span.c;
        let lo = span.lo;
        let top = span.top;
        let rec = src.rec;
        let inputs = src.inputs;
        let chain = src.chain;
        let memo = src.memo;
        let ghost salt = src._salt@;
        let ghost r = src._slot@.0;
        let ghost reqs_len = src._slot@.1;
        let ghost h0 = group.holders@;
        let b = self.block_size;
        let computation = self.computation;
        let by_content = self.decls[c].by_content;
        let after = self.decls[c].after;
        let mut k = lo;
        while k < top
            invariant
                b == self.block_size,
                b >= 1,
                computation == self.computation,
                (c as int) < self.decls@.len(),
                by_content == self.decls@[c as int].by_content,
                after == self.decls@[c as int].after,
                after <= 1,
                lo <= k <= top,
                (top as int) <= row@.len(),
                row@.len() == old(row)@.len(),
                old(row)@.len() == self.num_indices as int,
                0 <= r < reqs_len,
                (top as int) * (b as int) < rec@.len(),
                chain@.len() == (rec@.len() as int) / (b as int) + 1,
                forall|j: int| 0 <= j < chain@.len()
                    ==> (#[trigger] chain@[j]).0@ == spec_chain(salt, rec@, inputs@, j as nat, b as nat),
                Contexts::group_held_ok(group.held, group.holders@, reqs_len, self.decls@.len() as int, self.num_indices as int),
                Contexts::group_unheld_ok(group.unheld, shared_g.map_view(), group.held.map_view()),
                shared_g.wf(),
                forall|d2: Key, cell: (int, int, int)|
                    #[trigger] has_holder(h0, d2, cell) ==>
                    !(cell.0 == r && cell.1 == c as int && lo <= cell.2 < top),
                forall|d2: Key, cell: (int, int, int)|
                    #[trigger] has_holder(group.holders@, d2, cell) ==>
                    has_holder(h0, d2, cell)
                        || (cell.0 == r && cell.1 == c as int && lo <= cell.2 < k
                            && row@[cell.2] == Cell::Shared(d2)),
                forall|d2: Key, cell: (int, int, int)|
                    #[trigger] has_holder(h0, d2, cell) ==>
                    has_holder(group.holders@, d2, cell),
                forall|kk: int| lo <= kk < k ==>
                    match #[trigger] row@[kk] {
                        Cell::Shared(d2) => has_holder(group.holders@, d2, (r, c as int, kk)),
                        _ => true,
                    },
                forall|kk: int| 0 <= kk < row@.len() ==> if lo <= kk < k {
                    shared_under(#[trigger] row@[kk], spec_block_digest(
                        computation,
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
                block_memo(computation, c as nat, self.decls@[c as int], salt, rec@, inputs@, b as nat, memo@),
            decreases top - k,
        {
            proof {
                lemma_scale(k as int + 1, top as int, b as int);
            }
            // The admission's scan computed the digest of every block below the start depth it
            // found; a block the memo lacks is hashed here.
            let x = if k < memo.len() {
                memo[k]
            } else {
                let rec_chain = RecordChain {
                    tokens: rec,
                    inputs,
                    chain,
                    _salt: Ghost(salt),
                };
                block_digest(
                    DigestScope { computation, ctx: c, block_size: b },
                    by_content,
                    after,
                    &rec_chain,
                    k,
                )
            };
            row.set(k, Cell::Shared(x));
            inc_held_cell(
                group,
                shared_g,
                x,
                Ghost((r, c as int, k as int)),
                Ghost((reqs_len, self.decls@.len() as int, self.num_indices as int)),
            );
            mapped.push((c, k, x));
            k = k + 1;
        }
    }
}

// ---------------------------------------------------------------------------
// Keeping a tail
// ---------------------------------------------------------------------------

/// A tail over `n` tokens, `n` inside a block, holds the `n - (n / b) * b` positions past the
/// block's start.
proof fn lemma_tail_slots(n: int, b: int)
    requires
        0 <= n,
        1 <= b,
        n % b != 0,
    ensures
        tail_slots(n, b) == n - (n / b) * b,
        0 < n - (n / b) * b < b,
{
    lemma_fundamental_div_mod(n, b);
    lemma_mod_pos_bound(n, b);
    lemma_fundamental_div_mod(n - 1, b);
    lemma_mod_pos_bound(n - 1, b);
    let q = n / b;
    let m = n % b;
    // `n - 1 = q * b + (m - 1)` with `0 <= m - 1 < b`: its quotient is `q` and its remainder
    // `m - 1`. The converse lemma states the quotient on the left of the product (`q * b`).
    assert(n - 1 == b * q + (m - 1)) by (nonlinear_arith)
        requires n == b * q + m;
    assert(q * b == b * q) by (nonlinear_arith);
    lemma_fundamental_div_mod_converse(n - 1, b, q, m - 1);
}

/// The tail entry `KeepTail` adds holds what its key names.
proof fn lemma_tail_entry_keyed(pre: Contexts, p: Request, c: int, e: Shared)
    requires
        pre.block_size >= 1,
        keep_tail_entry(pre, p, c, e),
        0 < p.n as int <= p.rec@.len(),
        (p.n as int) % (pre.block_size as int) != 0,
    ensures
        e.val@.len() == pre.block_size as int,
        e.val@ =~= key_content(e.spec_key(), pre.block_size as nat),
{
    let b = pre.block_size as int;
    let n = p.n as int;
    let d = (n / b) * b;
    lemma_tail_slots(n, b);
    let key = e.spec_key();
    assert(key.tokens.len() == n);
    assert forall|j: int| 0 <= j < b implies #[trigger] e.val@[j] == key_content(key, b as nat)[j] by {
        if j < n - d {
            assert(key.tokens.subrange(0, n - (n - d) + j + 1) =~= p.rec@.subrange(0, d + j + 1));
        }
    };
}

/// `KeepTail` preserves the invariant, C7 and C11: the group gains tails that hold the content
/// their keys name, of a prefix the request committed, under no identity of the pool, and no
/// request changes.
pub(crate) proof fn lemma_keep_tail_preserves(pre: Contexts, post: Contexts, r: usize)
    requires
        pre.state_wf(),
        spec_keep_tail(pre, post, r),
    ensures
        post.state_wf(),
        spec_recorded(pre, post),
        spec_handoff_keeps(pre, post),
{
    reveal(spec_keep_tail);
    let p = pre.reqs@[r as int];
    let g = p.group as int;
    let b = pre.block_size as nat;
    assert(pre.reqs@[r as int].state == RequestState::Running);
    assert((p.n as int) < p.rec@.len());
    assert(p.n as int > 0) by {
        assert(0int % (b as int) == 0);
    };

    // Every other group's blocks are unchanged.
    assert forall|gg: int, x: Key| gg != g && 0 <= gg < pre.shared@.len() implies
        (#[trigger] post.has(gg, x)) == pre.has(gg, x) && post.entry(gg, x) == pre.entry(gg, x)
    by {
        assert(spec_group_same(pre, post, gg));
    };
    assert forall|gg: int, x: Key| #[trigger] pre.has(gg, x) implies post.has(gg, x) by {
        if gg != g {
            assert(post.has(gg, x) == pre.has(gg, x));
        }
    };

    assert forall|gg: int, d: Key| #[trigger] post.has(gg, d) implies {
        let e = post.entry(gg, d);
        &&& e.val@.len() == b as int
        &&& e.val@ =~= key_content(e.spec_key(), b)
        &&& e.form != KeyForm::Content ==> post.ever@.contains(e.tokens@)
    } by {
        if gg != g {
            assert(post.has(gg, d) == pre.has(gg, d) && post.entry(gg, d) == pre.entry(gg, d));
            assert(pre.has(gg, d));
        } else if pre.has(g, d) {
            assert(post.entry(g, d) == pre.entry(g, d));
        } else {
            let c = choose|c: int| 0 <= c < pre.decls@.len() && d.0@ == keep_tail_digest(pre, p, c)
                && #[trigger] keep_tail_entry(pre, p, c, post.entry(g, d));
            lemma_tail_entry_keyed(pre, p, c, post.entry(g, d));
        }
    };
    assert forall|g1: int, d1: Key, g2: int, d2: Key|
        #[trigger] post.has(g1, d1) && #[trigger] post.has(g2, d2)
        && post.entry(g1, d1).id.is_some()
        && post.entry(g1, d1).id == post.entry(g2, d2).id implies g1 == g2 && d1 == d2
    by {
        // A tail has no identity of the pool: two blocks sharing one are blocks of `pre`.
        if g1 != g {
            assert(post.has(g1, d1) == pre.has(g1, d1) && post.entry(g1, d1) == pre.entry(g1, d1));
        } else if !pre.has(g1, d1) {
            let c = choose|c: int| 0 <= c < pre.decls@.len() && d1.0@ == keep_tail_digest(pre, p, c)
                && #[trigger] keep_tail_entry(pre, p, c, post.entry(g1, d1));
        }
        if g2 != g {
            assert(post.has(g2, d2) == pre.has(g2, d2) && post.entry(g2, d2) == pre.entry(g2, d2));
        } else if !pre.has(g2, d2) {
            let c = choose|c: int| 0 <= c < pre.decls@.len() && d2.0@ == keep_tail_digest(pre, p, c)
                && #[trigger] keep_tail_entry(pre, p, c, post.entry(g2, d2));
        }
    };
    assert(post.shared_inv());

    lemma_holders_kept(pre, post);
    lemma_idle_frame(pre, post);

    assert forall|rr: int| 0 <= rr < pre.reqs@.len() && rr < post.reqs@.len()
        && (#[trigger] pre.reqs@[rr]).state != RequestState::Free
        && post.reqs@[rr].state != RequestState::Free implies {
        &&& post.reqs@[rr].rec@.len() >= pre.reqs@[rr].rec@.len()
        &&& post.reqs@[rr].rec@.subrange(0, pre.reqs@[rr].rec@.len() as int) =~= pre.reqs@[rr].rec@
    } by {};
}

/// `KeepTail` followed by a change of the output queue alone is `KeepTail`.
proof fn lemma_keep_tail_stutter(pre: Contexts, mid: Contexts, post: Contexts, r: usize)
    requires
        spec_keep_tail(pre, mid, r),
        spec_stutter(mid, post),
    ensures
        spec_keep_tail(pre, post, r),
{
    reveal(spec_keep_tail);
    lemma_stutter_keeps(pre, mid, post);
    assert forall|gg: int| 0 <= gg < pre.shared@.len() && gg != pre.reqs@[r as int].group as int implies
        #[trigger] spec_group_same(pre, post, gg)
    by {
        assert(spec_group_same(pre, mid, gg));
        assert(spec_group_same(mid, post, gg));
    };
}

/// After the tails of the contexts before `c`, group `g` of `post` knows what it knew in `pre`
/// and the tail of each of those contexts, each new one the tail entry of its context.
#[verifier::opaque]
spec fn tails_kept(pre: Contexts, post: Contexts, p: Request, g: int, c: int) -> bool {
    &&& forall|x: Key| #[trigger] post.has(g, x) <==>
        (pre.has(g, x) || exists|cc: int| 0 <= cc < c && x.0@ == #[trigger] keep_tail_digest(pre, p, cc))
    &&& forall|x: Key| pre.has(g, x) ==> #[trigger] post.entry(g, x) == pre.entry(g, x)
    &&& forall|x: Key| #[trigger] post.has(g, x) && !pre.has(g, x) ==>
        exists|cc: int| 0 <= cc < c && x.0@ == keep_tail_digest(pre, p, cc)
            && #[trigger] keep_tail_entry(pre, p, cc, post.entry(g, x))
}

/// Keeping the tail of context `c`, under digest `x`: the group gains it as the context's tail
/// entry unless it knew `x` already.
proof fn lemma_tails_kept_step(
    pre: Contexts,
    before: Contexts,
    after: Contexts,
    p: Request,
    g: int,
    c: int,
    x: Key,
    entry: Shared,
)
    requires
        0 <= c,
        0 <= g < before.shared@.len(),
        after.shared@.len() == before.shared@.len(),
        tails_kept(pre, before, p, g, c),
        x.0@ == keep_tail_digest(pre, p, c),
        before.has(g, x) ==> after.shared@[g].map_view() == before.shared@[g].map_view(),
        !before.has(g, x) ==> {
            &&& after.shared@[g].map_view() == before.shared@[g].map_view().insert(x, entry)
            &&& keep_tail_entry(pre, p, c, entry)
        },
    ensures
        tails_kept(pre, after, p, g, c + 1),
{
    reveal(tails_kept);
    // The group's catalogue gains `x` at most: every other key keeps its block.
    assert forall|y: Key| #[trigger] after.has(g, y) == (before.has(g, y) || y == x) by {
        if y == x && before.has(g, x) {
            assert(after.shared@[g].map_view() == before.shared@[g].map_view());
        }
    };
    assert forall|y: Key| before.has(g, y) && y != x implies #[trigger] after.entry(g, y) == before.entry(g, y) by {
        if !before.has(g, x) {
            assert(after.shared@[g].map_view() == before.shared@[g].map_view().insert(x, entry));
        }
    };
    assert(before.has(g, x) ==> after.entry(g, x) == before.entry(g, x));
    assert forall|y: Key| #[trigger] after.has(g, y) <==>
        (pre.has(g, y) || exists|cc: int| 0 <= cc < c + 1 && y.0@ == #[trigger] keep_tail_digest(pre, p, cc))
    by {
        if y.0@ == keep_tail_digest(pre, p, c) {
            assert(y.0@ =~= x.0@);
            assert(y.0 == x.0);
            assert(y == x);
        }
        if exists|cc: int| 0 <= cc < c + 1 && y.0@ == #[trigger] keep_tail_digest(pre, p, cc) {
            let cc = choose|cc: int| 0 <= cc < c + 1 && y.0@ == #[trigger] keep_tail_digest(pre, p, cc);
            if cc == c {
                assert(y.0@ =~= x.0@);
                assert(y.0 == x.0);
                assert(y == x);
            } else {
                assert(before.has(g, y));
            }
        }
    };
    assert forall|y: Key| pre.has(g, y) implies #[trigger] after.entry(g, y) == pre.entry(g, y) by {
        assert(before.has(g, y));
        assert(before.entry(g, y) == pre.entry(g, y));
    };
    assert forall|y: Key| #[trigger] after.has(g, y) && !pre.has(g, y) implies
        exists|cc: int| 0 <= cc < c + 1 && y.0@ == keep_tail_digest(pre, p, cc)
            && #[trigger] keep_tail_entry(pre, p, cc, after.entry(g, y))
    by {
        if before.has(g, y) {
            let cc = choose|cc: int| 0 <= cc < c && y.0@ == keep_tail_digest(pre, p, cc)
                && #[trigger] keep_tail_entry(pre, p, cc, before.entry(g, y));
            assert(after.entry(g, y) == before.entry(g, y));
        } else {
            assert(y == x);
            assert(after.entry(g, y) == entry);
            assert(keep_tail_entry(pre, p, c, after.entry(g, y)));
        }
    };
}

impl Contexts {
    /// `Input::KeepTail`: running request `request`, whose committed positions end inside a
    /// block, publishes that partial last block of every context its group does not know as a
    /// tail, under the digest of its tail key, holding the block's committed positions. The
    /// request keeps its cells: the blocks stay its own, and the pool keeps a read-only copy
    /// under the tail's key once it commits it. Emits `TailKept`, or `Rejected` when the request
    /// is unknown or not running, writes nothing, publication is paused, ends at a block
    /// boundary, or a context keeps no tail.
    pub(crate) fn keep_tail(&mut self, request: usize)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            spec_keep_tail(*old(self), *final(self), request) || spec_stutter(*old(self), *final(self)),
    {
        if request >= self.reqs.len() {
            self.emit(Output::Rejected { reason: "keep tail: unknown request" });
            return;
        }
        if !matches!(self.reqs[request].state, RequestState::Running)
            || self.reqs[request].no_write
            || !self.publishing
        {
            self.emit(Output::Rejected {
                reason: "keep tail: request is not running, writes nothing, or publication is paused",
            });
            return;
        }
        let b = self.block_size;
        let n = self.reqs[request].n;
        if n % b == 0 {
            self.emit(Output::Rejected { reason: "keep tail: committed positions end at a block boundary" });
            return;
        }
        if !self.tail_capable() {
            self.emit(Output::Rejected { reason: "keep tail: a context keeps no tail" });
            return;
        }

        let ghost pre = *self;
        let ghost p = self.reqs@[request as int];
        let ghost g = p.group as int;
        let group = self.reqs[request].group;
        let index = n / b;
        proof {
            assert((p.n as int) < p.rec@.len());
            lemma_div_floor(n as int, b as int);
        }
        // The block's start: `index * b <= n`.
        let d = index * b;

        // The request committed its first `n` positions.
        self.ever = Ghost(self.ever@.insert(p.rec@.subrange(0, n as int)));
        // Each tail the group did not know goes to the pool under its key.
        self.pubs = Ghost(keep_tail_pubs(pre, p));
        proof {
            reveal(tails_kept);
            assert(tails_kept(pre, *self, p, g, 0));
            lemma_tail_count_same_shared(pre, *self);
        }

        let mut published: Vec<(usize, usize, BlockKey)> = Vec::new();
        let nc = self.decls.len();
        let mut c: usize = 0;
        while c < nc
            invariant
                spec_same_config(pre, *self),
                self.computation == pre.computation,
                self.reqs@ == pre.reqs@,
                self.by_id == pre.by_id,
                self.held@ == pre.held@,
                self.holders@ == pre.holders@,
                self.unheld_named@ == pre.unheld_named@,
                self.free_hint == pre.free_hint,
                self.tail_count_inv(),
                self.outputs == pre.outputs,
                self.ever@ == pre.ever@.insert(p.rec@.subrange(0, p.n as int)),
                self.pubs@ == keep_tail_pubs(pre, p),
                self.skipped@ == pre.skipped@,
                (request as int) < pre.reqs@.len(),
                p == pre.reqs@[request as int],
                p.state != RequestState::Free,
                g == p.group as int,
                group as int == g,
                0 <= g < pre.shared@.len(),
                n == p.n,
                b == pre.block_size,
                b >= 1,
                (n as int) < p.rec@.len(),
                spec_chain_ok(p, b as nat),
                index as int == (n as int) / (b as int),
                d as int == (index as int) * (b as int),
                c <= nc,
                nc == pre.decls@.len(),
                spec_shared_same_except(pre, *self, g),
                tails_kept(pre, *self, p, g, c as int),
            decreases nc - c,
        {
            let req = &self.reqs[request];
            let rec_chain = RecordChain {
                tokens: req.rec.as_slice(),
                inputs: req.inputs.as_slice(),
                chain: &req.chain,
                _salt: Ghost(req.salt@),
            };
            let x = tail_digest(
                DigestScope { computation: self.computation, ctx: c, block_size: b },
                &rec_chain,
                n,
            );
            let ghost before = *self;
            let known = self.shared[group].contains_key(&x);
            proof {
                lemma_found_key(before, g, x);
            }
            let tokens = Ghost(p.rec@.subrange(0, n as int));
            let entry = Shared {
                computation: self.computation,
                ctx: c,
                form: KeyForm::Tail,
                id: None,
                fenced: false,
                tokens,
                val: Ghost(tail_val(self.computation, c as nat, p.rec@, d as int, n as int, b as nat)),
            };
            let ghost kept = entry;
            if !known {
                let mut map = DenseMap::new();
                self.shared.set_and_swap(group, &mut map);
                let _ = map.insert(x, entry);
                self.shared.set_and_swap(group, &mut map);
                let _shared_len = self.shared[group].len();
                proof {
                    reveal(Contexts::tail_count_inv);
                    lemma_tail_count_can_inc(
                        before.shared@[g].map_view(),
                        self.shared@[g],
                        x,
                        kept,
                        before.tail_count@[g],
                    );
                }
                let cur = self.tail_count[group];
                self.tail_count.set(group, cur + 1);
                published.push((c, index, BlockKey { computation: self.computation, ctx: c, form: KeyForm::Tail, digest: x, tokens }));
                proof {
                    assert(self.tail_count_inv()) by {
                        reveal(Contexts::tail_count_inv);
                        lemma_group_tails_insert(
                            before.shared@[g].map_view(),
                            self.shared@[g].map_view(),
                            x,
                            kept,
                        );
                        assert forall|gg: int| 0 <= gg < self.shared@.len() implies
                            #[trigger] self.tail_count@[gg] as nat == Contexts::group_tails_of(self.shared@[gg].map_view()).len()
                        by {
                            if gg != g {
                                assert(self.shared@[gg] == before.shared@[gg]);
                                assert(self.tail_count@[gg] == before.tail_count@[gg]);
                            }
                        };
                    };
                    assert forall|gg: int| 0 <= gg < self.shared@.len() implies (#[trigger] self.shared@[gg]).wf() by {
                        if gg != g {
                            assert(self.shared@[gg] == before.shared@[gg]);
                        }
                    };
                    assert forall|gg: int| 0 <= gg < pre.shared@.len() && gg != g implies
                        #[trigger] spec_group_same(pre, *self, gg)
                    by {
                        assert(self.shared@[gg] == before.shared@[gg]);
                        assert(spec_group_same(pre, before, gg));
                    };
                }
            }
            proof {
                lemma_tails_kept_step(pre, before, *self, p, g, c as int, x, kept);
            }
            c = c + 1;
        }

        proof {
            reveal(spec_keep_tail);
            reveal(tails_kept);
            assert(spec_keep_tail(pre, *self, request));
            lemma_keep_tail_preserves(pre, *self, request);
            assert forall|gg: int, d: Key| #[trigger] self.has(gg, d) && self.entry(gg, d).id.is_some() implies
                pre.has(gg, d) && pre.entry(gg, d).id == self.entry(gg, d).id
            by {
                if gg != g {
                    assert(spec_group_same(pre, *self, gg));
                } else if !pre.has(g, d) {
                    let cc = choose|cc: int| 0 <= cc < nc && d.0@ == keep_tail_digest(pre, p, cc)
                        && #[trigger] keep_tail_entry(pre, p, cc, self.entry(g, d));
                }
            };
            assert forall|gg: int, d: Key| #[trigger] pre.has(gg, d) && pre.entry(gg, d).id.is_some() implies
                self.has(gg, d) && self.entry(gg, d).id == pre.entry(gg, d).id
            by {
                if gg != g {
                    assert(spec_group_same(pre, *self, gg));
                }
            };
            lemma_id_index_frame(pre, *self);
            reveal(Contexts::held_inv);
            assert forall|gg: int| 0 <= gg < self.shared@.len() implies Contexts::group_unheld_ok(
                #[trigger] self.unheld_named@[gg],
                self.shared@[gg].map_view(),
                self.held@[gg].map_view(),
            ) by {
                assert(self.unheld_named@[gg] == pre.unheld_named@[gg]);
                assert(self.held@[gg] == pre.held@[gg]);
                assert(Contexts::group_unheld_ok(
                    pre.unheld_named@[gg],
                    pre.shared@[gg].map_view(),
                    pre.held@[gg].map_view(),
                ));
                assert forall|d: Key|
                    #[trigger] Contexts::named_at(self.shared@[gg].map_view(), d)
                        == Contexts::named_at(pre.shared@[gg].map_view(), d)
                by {
                    if gg != g {
                        assert(spec_group_same(pre, *self, gg));
                        if self.has(gg, d) {
                            assert(pre.has(gg, d) && pre.entry(gg, d) == self.entry(gg, d));
                        }
                        if pre.has(gg, d) {
                            assert(self.has(gg, d) && self.entry(gg, d) == pre.entry(gg, d));
                        }
                    } else {
                        if pre.has(g, d) {
                            assert(self.has(g, d) && self.entry(g, d) == pre.entry(g, d));
                        } else if self.has(g, d) && self.entry(g, d).id.is_some() {
                            assert(pre.has(g, d));
                        }
                    }
                };
                lemma_group_unheld_same_named(
                    self.unheld_named@[gg],
                    pre.shared@[gg].map_view(),
                    self.shared@[gg].map_view(),
                    self.held@[gg].map_view(),
                );
            };
            lemma_held_inv_same_reqs(pre, *self);
            lemma_snap_slot_same_reqs(pre, *self);
            lemma_digests_same_reqs(pre, *self);
            lemma_free_hint_same_reqs(pre, *self);
        }
        let ghost mid = *self;
        self.emit(Output::TailKept { request, tokens: n - d, published });
        proof {
            lemma_keep_tail_stutter(pre, mid, *self, request);
        }
    }
}

} // verus!

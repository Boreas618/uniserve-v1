//! A step lands: `Commit`.
//!
//! The oldest step of a running request (`steps[0]`, forwarded) lands: the request's record
//! becomes the record the step left, its committed positions become the step's, and every cell
//! the landing can change is walked once, from the committed positions less the window (below
//! them every cell is shared or empty: `req_inv`, Filled and Windowed) to the end of the old
//! reservation. A private block the kept positions newly fill is published under its key; one
//! whose key the group's catalogue holds already (a duplicate) is handed the pool under that key
//! all the same and stays the request's own. A block the window passed is dropped, a private
//! block past what the steps still in flight reserve is emptied, and each listed overwritten
//! context takes a snapshot at the block boundary the step crossed, releasing the snapshot it
//! held before: a request holds at most one snapshot of each overwritten context.
//!
//! Of the cells emptied, those whose pages the pool holds whatever it answers are `released`. A
//! block at or past the lowest watermark of the steps the pool has not placed (`unplaced_mark`)
//! only such a reservation made private: the pool holds it from the moment it takes the
//! reservation's `Grow` until it answers, and gives it up if it answers short. A commit can land
//! before the caller read that answer, so it lists such a block `dropped`, for the caller to
//! release once the answer states the reservation placed and to forget if it states it short.
//!
//! A duplicate costs pages: from the commit until the request ends or its window passes it, the
//! request's own copy is held beside the group's block of the same key (at most the request's
//! own filled blocks). The commit does not swap the request onto the group's block (release its
//! own pages, then pin the group's): under a pool that several sessions share, the group's block
//! can be gone by the time the pin reaches the pool, and the request would have given up its own
//! copy of positions it still reads.

#[cfg(verus_keep_ghost)]
use vstd::arithmetic::div_mod::*;
use vstd::prelude::*;

use crate::collections::DenseMap;
use crate::key::Key;

use super::keys;
#[cfg(verus_keep_ghost)]
use super::keys::*;
#[cfg(verus_keep_ghost)]
use super::ops_basic::spec_active_bounds;
use super::ops_basic::vacant_request;
use super::ops_reserve::{split_emptied, sum_step_bounds, unplaced_marks};
use super::safety::{dec_held_cell, inc_held_cell};
#[cfg(verus_keep_ghost)]
use super::safety::{
    has_holder, lemma_block_digest_extend, lemma_digests_frame, lemma_digests_same_reqs,
    lemma_div_floor, lemma_free_hint_frame, lemma_free_hint_same_reqs, lemma_group_tails_same,
    lemma_group_unheld_insert_unnamed, lemma_group_unheld_same_named, lemma_held_inv_frame,
    lemma_held_inv_same_reqs, lemma_id_index_frame, lemma_snap_digest_extend,
    lemma_snap_slot_frame, lemma_snap_slot_same_reqs, lemma_tier_ever,
};
#[cfg(verus_keep_ghost)]
use super::spec::*;
use super::types::*;

mod catalogue;
mod preservation;

// The parts hold only proofs, which are erased outside Verus.
#[cfg(verus_keep_ghost)]
pub(crate) use {catalogue::*, preservation::*};

verus! {

// ---------------------------------------------------------------------------
// The cells a commit walks and the catalogue it builds
// ---------------------------------------------------------------------------

/// Request `r` is running and its oldest step has run: `Commit(r)` is enabled.
pub open(crate) spec fn commit_landing(pre: Contexts, r: int) -> bool {
    &&& 0 <= r < pre.reqs@.len()
    &&& pre.reqs@[r].state == RequestState::Running
    &&& pre.reqs@[r].steps@.len() > 0
    &&& pre.reqs@[r].steps@[0].forwarded
}

/// The first block index of appended context `c` a commit of `p` can change. Every block
/// below it lies within `commit_from` less the window: under Filled and Windowed it is shared
/// (and stays, the window not passing it), empty, or a private block an earlier commit handed
/// the pool already.
pub open(crate) spec fn commit_lo(pre: Contexts, p: Request, c: int) -> int {
    let w = pre.decls@[c].window as int;
    let n = commit_from(pre, p, c);
    (if n >= w { n - w } else { 0 }) / (pre.block_size as int)
}

/// One past the last block index of appended context `c` a commit of `p` can change: the end
/// of the old reservation (`UpperC`), past which no cell is held.
pub open(crate) spec fn commit_hi(pre: Contexts, p: Request, c: int) -> int {
    let b = pre.block_size as int;
    (spec_upper_c(p, pre.decls@[c].ahead as nat) + b - 1) / b
}

/// Whether cell `(c2, k2)` comes before cell `(c, k)` in the order a commit walks them.
pub open(crate) spec fn commit_before(c2: int, k2: int, c: int, k: int) -> bool {
    c2 < c || (c2 == c && k2 < k)
}

/// The catalogue `map` of the landing request's group once a commit walked every cell before
/// `(c, k)`: the group's shared blocks, the fresh filled blocks walked, and the new snapshots of
/// the contexts walked, each new one the entry `spec_commit` names. Freshness is judged
/// against the group's catalogue before the commit.
#[verifier::opaque]
pub open(crate) spec fn commit_map_at(
    pre: Contexts,
    p: Request,
    snaps: Seq<usize>,
    map: Map<Key, Shared>,
    c: int,
    k: int,
) -> bool {
    let g = p.group as int;
    let nc = pre.decls@.len() as int;
    let ni = pre.num_indices as int;
    &&& forall|x: Key| #[trigger] map.contains_key(x) <==> (
        pre.has(g, x)
        || (exists|c2: int, k2: int|
            0 <= c2 < nc && 0 <= k2 < ni && commit_before(c2, k2, c, k)
            && #[trigger] commit_fresh(pre, p, c2, k2) && x.0@ == commit_pub_bytes(pre, p, c2, k2))
        || (exists|c2: int|
            0 <= c2 < nc && c2 < c && #[trigger] commit_new_snap(pre, p, snaps, c2)
            && x.0@ == commit_snap_bytes(pre, p, c2)))
    &&& forall|x: Key| pre.has(g, x) ==> #[trigger] map[x] == pre.entry(g, x)
    &&& forall|x: Key| #[trigger] map.contains_key(x) && !pre.has(g, x) ==> (
        (exists|c2: int, k2: int|
            0 <= c2 < nc && 0 <= k2 < ni && commit_before(c2, k2, c, k)
            && #[trigger] commit_fresh(pre, p, c2, k2) && x.0@ == commit_pub_bytes(pre, p, c2, k2)
            && commit_fresh_entry(pre, p, c2, k2, map[x]))
        || (exists|c2: int|
            0 <= c2 < nc && c2 < c && #[trigger] commit_new_snap(pre, p, snaps, c2)
            && x.0@ == commit_snap_bytes(pre, p, c2) && commit_snap_entry(pre, p, c2, map[x])))
}

/// The keys a commit inserted into the catalogue `map` of group `g` so far, `inserted`: the
/// catalogue is the group's before the commit and those keys, none of which it held. A filled
/// block whose key `map` holds is a duplicate exactly when its key is not one of them (the
/// group held it before the commit); one this commit inserted for an earlier block of the same
/// key is published with it. Opaque, so that the walk carries it without unfolding its
/// quantifiers over the catalogue beside `commit_map_at`'s.
#[verifier::opaque]
pub open(crate) spec fn commit_inserted(pre: Contexts, g: int, map: Map<Key, Shared>, inserted: Set<Key>) -> bool {
    &&& forall|x: Key| #[trigger] map.contains_key(x) <==> (pre.has(g, x) || inserted.contains(x))
    &&& forall|x: Key| #[trigger] inserted.contains(x) ==> !pre.has(g, x)
}

/// Inserting a key the group did not hold, and recording it as inserted, keeps
/// `commit_inserted`.
proof fn lemma_inserted_push(pre: Contexts, g: int, m0: Map<Key, Shared>, ins0: Set<Key>, d: Key, e: Shared)
    requires
        commit_inserted(pre, g, m0, ins0),
        !m0.contains_key(d),
    ensures
        commit_inserted(pre, g, m0.insert(d, e), ins0.insert(d)),
{
    reveal(commit_inserted);
}

/// The private values of the landed request whose cells are `tab`: an `Own` block keeps what
/// it held but the positions `commit_clear` drops; every other block holds nothing.
pub open(crate) spec fn commit_pval(
    pre: Contexts,
    p: Request,
    tab: Seq<Vec<Cell>>,
) -> Seq<Seq<Seq<Option<SpecContent>>>> {
    let b = pre.block_size as nat;
    Seq::new(
        pre.decls@.len(),
        |c: int| Seq::new(
            pre.num_indices as nat,
            |k: int| if tab[c]@[k] == Cell::Own {
                Seq::new(b, |j: int| if commit_clear(pre, p, c, k, j) { None } else { p.pval@[c][k][j] })
            } else {
                blank_val(b)
            },
        ),
    )
}

/// What the commit of `r` leaves in `post`, cell by cell and entry by entry: the facts
/// `lemma_commit_refines` turns into `spec_commit`.
pub open(crate) spec fn commit_landed(
    pre: Contexts,
    post: Contexts,
    r: int,
    snaps: Seq<usize>,
    adopted: Seq<CellRange>,
) -> bool {
    let p = pre.reqs@[r];
    let q = post.reqs@[r];
    let s = p.steps@[0];
    let r2 = s.record@;
    let m = s.committed_pos as int;
    let b = pre.block_size as nat;
    let nc = pre.decls@.len() as int;
    let ni = pre.num_indices as int;
    &&& spec_same_config(pre, post)
    &&& post.computation == pre.computation
    &&& spec_others_same(pre, post, r)
    &&& spec_shared_same_except(pre, post, p.group as int)
    &&& commit_map_at(pre, p, snaps, post.shared@[p.group as int].map_view(), nc, 0)
    &&& post.ever@ == add_prefixes(pre.ever@, r2, (m + 1) as nat)
    &&& post.pubs@ == commit_pubs(pre, p, snaps)
    &&& post.skipped@ == commit_skipped(pre, p)
    &&& q.rec@ == r2
    &&& q.inputs@ == p.inputs@
    &&& q.salt@ == p.salt@
    &&& q.skip_reading_prefix_cache == p.skip_reading_prefix_cache
    &&& q.no_write == p.no_write
    &&& q.group == p.group
    &&& spec_chain_ok(q, b)
    &&& spec_req_shape(q, nc, ni, b)
    &&& if r2.len() >= pre.max_len as int {
        &&& q.state == RequestState::Done
        &&& q.n == 0
        &&& q.published == 0
        &&& q.steps@.len() == 0
        &&& spec_cells_released(q, b)
    } else {
        &&& q.state == RequestState::Running
        &&& q.n as int == m
        &&& q.published as int == commit_published(pre, p)
        &&& q.steps@ == commit_rest(p)
        &&& q.live@ == p.live@
        &&& q.lval@ == p.lval@
        &&& forall|c: int, k: int| 0 <= c < nc && 0 <= k < ni ==>
            commit_cell(pre, p, snaps, adopted, c, k, #[trigger] q.tab@[c]@[k])
        &&& q.pval@ == commit_pval(pre, p, q.tab@)
    }
}

// ---------------------------------------------------------------------------
// Facts of the state a commit lands in
// ---------------------------------------------------------------------------

/// Keys are compared by their digests' bytes (H1): equal bytes are the same key.
pub(crate) proof fn lemma_key_ext(x: Key, y: Key)
    requires
        x.0@ == y.0@,
    ensures
        x == y,
{
    assert(x.0@ =~= y.0@);
    assert(x.0 == y.0);
}

/// What the invariant states of the landing step of running request `r`.
pub(crate) proof fn lemma_landing(pre: Contexts, r: int)
    requires
        pre.state_wf(),
        commit_landing(pre, r),
    ensures
        ({
            let p = pre.reqs@[r];
            let s = p.steps@[0];
            let b = pre.block_size as nat;
            &&& s.base == p.n
            &&& s.top as int == p.n as int + s.bound as int
            &&& p.n < s.committed_pos
            &&& s.committed_pos <= s.top
            &&& s.record@ =~= p.rec@ + s.out@
            &&& (s.committed_pos as int) < s.record@.len()
            &&& 1 <= s.bound <= pre.max_len
            &&& spec_sum_bounds(p.steps@) == s.bound as nat + spec_sum_bounds(commit_rest(p))
            &&& spec_upper(p) <= pre.max_len as int
            &&& p.rec@.len() >= 1
            &&& (p.rec@.len() as int) < pre.max_len as int
            &&& spec_chain_ok(p, b)
            &&& spec_req_shape(p, pre.decls@.len() as int, pre.num_indices as int, b)
            &&& (p.group as int) < pre.shared@.len()
            &&& pre.shared@[p.group as int].wf()
        }),
{
    reveal(Contexts::step_inv);
    let p = pre.reqs@[r];
    assert(pre.reqs@[r] == p);
    let s = p.steps@[0];
    assert(p.steps@[0] == s);
    lemma_sum_bounds_tail(p.steps@);
}

/// Every step that ran leaves a record that extends the landing step's, and a committed
/// position at or past its, within the bounds of the steps through it.
proof fn lemma_records_extend(p: Request, j: int)
    requires
        0 <= j < p.steps@.len(),
        forall|i: int| 0 <= i <= j ==> (#[trigger] p.steps@[i]).forwarded,
        forall|i: int| 0 <= i < p.steps@.len() && (#[trigger] p.steps@[i]).forwarded ==> {
            &&& p.steps@[i].record@ =~= spec_prev_record(p, i) + p.steps@[i].out@
            &&& p.steps@[i].base as int == spec_prev_n(p, i)
            &&& p.steps@[i].top as int == p.steps@[i].base as int + p.steps@[i].bound as int
            &&& p.steps@[i].base < p.steps@[i].committed_pos
            &&& p.steps@[i].committed_pos <= p.steps@[i].top
        },
    ensures
        p.steps@[j].record@.len() >= p.steps@[0].record@.len(),
        p.steps@[j].record@.subrange(0, p.steps@[0].record@.len() as int) =~= p.steps@[0].record@,
        p.steps@[j].committed_pos >= p.steps@[0].committed_pos,
        p.steps@[j].committed_pos as int <= p.n as int + spec_sum_bounds(p.steps@.subrange(0, j + 1)),
    decreases j,
{
    assert(p.steps@.subrange(0, j + 1).drop_last() =~= p.steps@.subrange(0, j));
    assert(p.steps@.subrange(0, j + 1).last() == p.steps@[j]);
    if j == 0 {
        assert(p.steps@.subrange(0, 0) =~= Seq::<Step>::empty());
    }
    if j > 0 {
        lemma_records_extend(p, j - 1);
        let prev = p.steps@[j - 1].record@;
        let cur = p.steps@[j].record@;
        let first = p.steps@[0].record@;
        assert(p.steps@[j].forwarded);
        assert(cur =~= prev + p.steps@[j].out@);
        assert forall|i: int| 0 <= i < first.len() implies cur[i] == first[i] by {
            assert(cur[i] == prev[i]);
            assert(prev.subrange(0, first.len() as int)[i] == first[i]);
        };
    }
}

/// The device's progress of landing request `r` is at or past what the step commits, over a
/// record extending the one it leaves; the request the commit leaves running has the same
/// progress; and the positions the steps that ran wrote reach past it.
pub(crate) proof fn lemma_commit_dev(pre: Contexts, r: int, q: Request)
    requires
        pre.state_wf(),
        commit_landing(pre, r),
    ensures
        ({
            let p = pre.reqs@[r];
            let s = p.steps@[0];
            let rest = commit_rest(p);
            &&& spec_dev_n(p) >= s.committed_pos as int
            &&& spec_dev_n(p) <= spec_upper(p)
            &&& spec_dev_rec(p).len() >= s.record@.len()
            &&& spec_dev_rec(p).subrange(0, s.record@.len() as int) =~= s.record@
            &&& forall|ahead: nat| #[trigger] spec_written_max(s.committed_pos as int, rest, ahead) >= spec_dev_n(p)
            &&& (q.n == s.committed_pos && q.rec@ == s.record@ && q.steps@ == rest) ==> {
                &&& spec_dev_n(q) == spec_dev_n(p)
                &&& spec_dev_rec(q) == spec_dev_rec(p)
            }
        }),
{
    reveal(Contexts::step_inv);
    let p = pre.reqs@[r];
    assert(pre.reqs@[r] == p);
    let s = p.steps@[0];
    let rest = commit_rest(p);
    let len = p.steps@.len() as int;

    lemma_ran_count_props(p.steps@);
    lemma_ran_count_tail_fwd(p.steps@);
    let rc = spec_ran_count(p.steps@) as int;
    assert(rc >= 1);
    assert forall|i: int| 0 <= i < len && (#[trigger] p.steps@[i]).forwarded implies {
        &&& p.steps@[i].record@ =~= spec_prev_record(p, i) + p.steps@[i].out@
        &&& p.steps@[i].base as int == spec_prev_n(p, i)
        &&& p.steps@[i].top as int == p.steps@[i].base as int + p.steps@[i].bound as int
        &&& p.steps@[i].base < p.steps@[i].committed_pos
        &&& p.steps@[i].committed_pos <= p.steps@[i].top
    } by {};
    lemma_records_extend(p, rc - 1);
    lemma_sum_bounds_subrange_mono(p.steps@, rc, len);
    assert(p.steps@.subrange(0, len) =~= p.steps@);
    assert(spec_dev_n(p) == p.steps@[rc - 1].committed_pos as int);
    assert(spec_dev_rec(p) == p.steps@[rc - 1].record@);
    assert(p.steps@[rc - 1].committed_pos <= p.steps@[rc - 1].top);

    // The steps that ran past the landing one wrote through their top and `ahead`.
    assert forall|ahead: nat| #[trigger] spec_written_max(s.committed_pos as int, rest, ahead) >= spec_dev_n(p) by {
        lemma_written_max_props(s.committed_pos as int, rest, ahead);
        if rc >= 2 {
            assert(rest[rc - 2] == p.steps@[rc - 1]);
        }
    };

    if q.n == s.committed_pos && q.rec@ == s.record@ && q.steps@ == rest {
        assert(spec_ran_count(q.steps@) == (rc - 1) as nat);
        if rc >= 2 {
            assert(q.steps@[rc - 2] == p.steps@[rc - 1]);
        }
    }
}

/// A cell of appended context `c` outside `commit_lo .. commit_hi` is no block the kept
/// positions newly fill, and the commit leaves it as it is: a private block there lies within
/// the committed positions (a duplicate an earlier commit kept, or a block a request that writes
/// nothing filled), which no window passes there.
pub(crate) proof fn lemma_commit_outside(
    pre: Contexts,
    r: int,
    snaps: Seq<usize>,
    adopted: Seq<CellRange>,
    c: int,
    k: int,
)
    requires
        pre.state_wf(),
        commit_landing(pre, r),
        0 <= c < pre.decls@.len(),
        pre.decls@[c].kind == Kind::Append,
        0 <= k < pre.num_indices as int,
        k < commit_lo(pre, pre.reqs@[r], c) || k >= commit_hi(pre, pre.reqs@[r], c),
    ensures
        !commit_full(pre, pre.reqs@[r], c, k),
        commit_cell(pre, pre.reqs@[r], snaps, adopted, c, k, pre.reqs@[r].tab@[c]@[k]),
{
    let p = pre.reqs@[r];
    assert(pre.reqs@[r] == p);
    lemma_landing(pre, r);
    let b = pre.block_size as int;
    let n = p.n as int;
    let f = commit_from(pre, p, c);
    let w = pre.decls@[c].window as int;
    let u = spec_upper_c(p, pre.decls@[c].ahead as nat);
    let x = if f >= w { f - w } else { 0 };
    let lo = commit_lo(pre, p, c);
    let hi = commit_hi(pre, p, c);
    assert(lo == x / b);
    assert(f <= n && (w > 0 ==> f == n));
    assert(u >= n);

    // `hi` is the least block index whose first position is at or past the reservation's end,
    // and `lo` the greatest whose block ends within `f - w`.
    lemma_div_floor(u + b - 1, b);
    lemma_div_floor(x, b);
    assert(hi * b >= u);
    assert(k < lo ==> (k + 1) * b <= x) by (nonlinear_arith)
        requires b >= 1, x >= 0, lo * b <= x, k >= 0;
    assert(k >= hi ==> k * b >= u) by (nonlinear_arith)
        requires b >= 1, hi * b >= u;
    assert(k * b + b == (k + 1) * b) by (nonlinear_arith);

    let cell = p.tab@[c]@[k];
    assert(cell == p.tab@[c]@[k]);
    match cell {
        Cell::Empty => {},
        Cell::Own => {
            assert(k * b < u && spec_filled_cell(pre, p, c, k));
            // Past the reservation no block is private, so the block lies below `lo`: within
            // the committed positions (a duplicate, or a block of a request that writes
            // nothing), which no window reads past. It stays, neither dropped nor handed the
            // pool again.
            assert(k < lo);
            assert((k + 1) * b <= f);
            assert(w == 0);
            assert(!commit_passed(pre, p, c, k));
            assert(n <= commit_reserved(pre, p, c));
            assert(!commit_dropped(pre, p, c, k));
            assert(!commit_full(pre, p, c, k));
        },
        Cell::Shared(d) => {
            assert((k + 1) * b <= n);
            assert(w == 0 || (k + 1) * b + w > n);
            assert(!commit_passed(pre, p, c, k));
        },
    }
}

/// A block `k` in the untouched middle of a sliding window (`k < commit_from / b`, still within
/// the window after advancing to `kept`) is neither passed by the window nor taken by the commit
/// nor dropped: it stays unchanged and adds nothing to the catalogue.
#[verifier::spinoff_prover]
proof fn lemma_commit_window_mid(
    pre: Contexts,
    r: int,
    snaps: Seq<usize>,
    adopted: Seq<CellRange>,
    c: int,
    k: int,
)
    requires
        pre.state_wf(),
        commit_landing(pre, r),
        0 <= c < pre.decls@.len(),
        pre.decls@[c].kind == Kind::Append,
        0 <= k < pre.num_indices as int,
        k < commit_from(pre, pre.reqs@[r], c) / (pre.block_size as int),
        pre.decls@[c].window == 0
            || (pre.reqs@[r].steps@[0].committed_pos as int) < pre.decls@[c].window as int
            || k >= ((pre.reqs@[r].steps@[0].committed_pos as int) - pre.decls@[c].window as int)
                / (pre.block_size as int),
    ensures
        !commit_full(pre, pre.reqs@[r], c, k),
        commit_cell(pre, pre.reqs@[r], snaps, adopted, c, k, pre.reqs@[r].tab@[c]@[k]),
{
    let p = pre.reqs@[r];
    assert(pre.reqs@[r] == p);
    lemma_landing(pre, r);
    let b = pre.block_size as int;
    let n = p.n as int;
    let f = commit_from(pre, p, c);
    let w = pre.decls@[c].window as int;
    let kept = p.steps@[0].committed_pos as int;

    lemma_div_floor(f, b);
    assert((k + 1) * b <= f) by (nonlinear_arith)
        requires b >= 1, k < f / b, (f / b) * b <= f;
    assert(f <= n);
    assert(k * b < (k + 1) * b) by (nonlinear_arith)
        requires b >= 1;
    assert(n < kept && kept <= commit_reserved(pre, p, c));

    if w > 0 && kept >= w {
        let y = kept - w;
        lemma_div_floor(y, b);
        assert((k + 1) * b > y) by (nonlinear_arith)
            requires b >= 1, k >= y / b, y < (y / b) * b + b;
    }
    assert(!commit_passed(pre, p, c, k));
    assert(!commit_dropped(pre, p, c, k));
    assert(!commit_full(pre, p, c, k));
    assert(!commit_unheld(pre, p, c, k));
}

// ---------------------------------------------------------------------------
// The commit
// ---------------------------------------------------------------------------

/// Opaque per-row active-snapshot invariant: every non-empty cell in overwritten row `row`
/// resides at `slot`. Keeping this opaque avoids 2-variable quantifier instantiations over
/// `req.tab@[cc]@[k]` inside [`Contexts::land`]'s outer `while c < nc` loop.
#[verifier::opaque]
pub(crate) open spec fn row_snap_slot_ok(row: Seq<Cell>, slot: Option<usize>, ni: int) -> bool {
    forall|k: int|
        0 <= k < ni && (#[trigger] row[k]) != Cell::Empty ==> slot == Some(k as usize)
}

/// Shared `held_inv` proof after `land` puts `map`, `held_map`, `unheld_map`, `g_holders`,
/// and updated running request `r` back into `post`.
#[verifier::spinoff_prover]
proof fn lemma_land_held_inv(pre: Contexts, post: Contexts, r: int, g: int)
    requires
        pre.held_inv(),
        0 <= r < pre.reqs@.len(),
        0 <= g < pre.shared@.len(),
        post.reqs@.len() == pre.reqs@.len(),
        post.decls@ == pre.decls@,
        post.num_indices == pre.num_indices,
        post.shared@.len() == pre.shared@.len(),
        post.held@.len() == pre.shared@.len(),
        post.holders@.len() == pre.shared@.len(),
        post.unheld_named@.len() == pre.shared@.len(),
        pre.reqs@[r].state == RequestState::Running,
        pre.reqs@[r].group as int == g,
        post.reqs@[r].state == RequestState::Running,
        post.reqs@[r].group as int == g,
        forall|rr: int| 0 <= rr < pre.reqs@.len() && rr != r ==> (#[trigger] post.reqs@[rr]) == pre.reqs@[rr],
        forall|gg: int| 0 <= gg < pre.shared@.len() && gg != g ==> {
            &&& #[trigger] post.shared@[gg] == pre.shared@[gg]
            &&& post.held@[gg] == pre.held@[gg]
            &&& post.holders@[gg] == pre.holders@[gg]
            &&& post.unheld_named@[gg] == pre.unheld_named@[gg]
        },
        Contexts::group_held_ok(
            post.held@[g],
            post.holders@[g],
            post.reqs@.len() as int,
            post.decls@.len() as int,
            post.num_indices as int,
        ),
        Contexts::group_unheld_ok(
            post.unheld_named@[g],
            post.shared@[g].map_view(),
            post.held@[g].map_view(),
        ),
        forall|d2: Key, cell: (int, int, int)| cell.0 != r && #[trigger] has_holder(post.holders@[g], d2, cell) ==>
            has_holder(pre.holders@[g], d2, cell),
        forall|d2: Key, cell: (int, int, int)| cell.0 != r && #[trigger] has_holder(pre.holders@[g], d2, cell) ==>
            has_holder(post.holders@[g], d2, cell),
        forall|d2: Key, cell: (int, int, int)|
            #[trigger] has_holder(post.holders@[g], d2, cell) && cell.0 == r ==>
            0 <= cell.1 < post.decls@.len()
            && 0 <= cell.2 < post.num_indices as int
            && post.reqs@[r].tab@[cell.1]@[cell.2] == Cell::Shared(d2),
        forall|cc: int, kk: int| 0 <= cc < post.decls@.len() && 0 <= kk < post.num_indices as int ==>
            match #[trigger] post.reqs@[r].tab@[cc]@[kk] {
                Cell::Shared(d2) => has_holder(post.holders@[g], d2, (r, cc, kk)),
                _ => true,
            },
    ensures
        post.held_inv(),
{
    reveal(Contexts::held_inv);
    assert forall|gg: int| 0 <= gg < post.shared@.len() implies {
        &&& Contexts::group_held_ok(
            #[trigger] post.held@[gg],
            post.holders@[gg],
            post.reqs@.len() as int,
            post.decls@.len() as int,
            post.num_indices as int,
        )
        &&& post.group_holders_match(gg, post.holders@[gg])
    } by {
        if gg == g {
            assert(Contexts::group_held_ok(
                pre.held@[gg],
                pre.holders@[gg],
                pre.reqs@.len() as int,
                pre.decls@.len() as int,
                pre.num_indices as int,
            ));
            assert(pre.group_holders_match(gg, pre.holders@[gg]));
            assert forall|rr: int, cc: int, kk: int|
                0 <= rr < post.reqs@.len()
                && post.reqs@[rr].state == RequestState::Running
                && post.reqs@[rr].group as int == gg
                && 0 <= cc < post.decls@.len()
                && 0 <= kk < post.num_indices as int implies
                match #[trigger] post.reqs@[rr].tab@[cc]@[kk] {
                    Cell::Shared(dx) => post.holders@[gg].dom().contains(dx) && post.holders@[gg][dx].contains((rr, cc, kk)),
                    _ => true,
                }
            by {
                if rr == r {
                    if let Cell::Shared(dx) = post.reqs@[rr].tab@[cc]@[kk] {
                        assert(has_holder(post.holders@[gg], dx, (rr, cc, kk)));
                    }
                } else {
                    assert(post.reqs@[rr] == pre.reqs@[rr]);
                    assert(pre.reqs@[rr].tab@[cc]@[kk] == post.reqs@[rr].tab@[cc]@[kk]);
                    if let Cell::Shared(dx) = post.reqs@[rr].tab@[cc]@[kk] {
                        assert(has_holder(pre.holders@[gg], dx, (rr, cc, kk)));
                        assert(has_holder(post.holders@[gg], dx, (rr, cc, kk)));
                    }
                }
            };
            assert forall|dx: Key, cell: (int, int, int)|
                post.holders@[gg].dom().contains(dx) && #[trigger] post.holders@[gg][dx].contains(cell) implies
                post.cell_holds_shared(gg, dx, cell.0, cell.1, cell.2)
            by {
                assert(has_holder(post.holders@[gg], dx, cell));
                if cell.0 != r {
                    assert(has_holder(pre.holders@[gg], dx, cell));
                    assert(pre.cell_holds_shared(gg, dx, cell.0, cell.1, cell.2));
                    assert(post.reqs@[cell.0] == pre.reqs@[cell.0]);
                }
            };
        } else {
            assert(post.shared@[gg] == pre.shared@[gg]);
            assert(Contexts::group_held_ok(
                pre.held@[gg],
                pre.holders@[gg],
                pre.reqs@.len() as int,
                pre.decls@.len() as int,
                pre.num_indices as int,
            ));
            assert(pre.group_holders_match(gg, pre.holders@[gg]));
            assert forall|rr: int, cc: int, kk: int|
                0 <= rr < post.reqs@.len()
                && post.reqs@[rr].state == RequestState::Running
                && post.reqs@[rr].group as int == gg
                && 0 <= cc < post.decls@.len()
                && 0 <= kk < post.num_indices as int implies
                match #[trigger] post.reqs@[rr].tab@[cc]@[kk] {
                    Cell::Shared(dx) => post.holders@[gg].dom().contains(dx) && post.holders@[gg][dx].contains((rr, cc, kk)),
                    _ => true,
                }
            by {
                assert(rr != r);
                assert(post.reqs@[rr] == pre.reqs@[rr]);
                assert(pre.reqs@[rr].tab@[cc]@[kk] == post.reqs@[rr].tab@[cc]@[kk]);
            };
            assert forall|dx: Key, cell: (int, int, int)|
                post.holders@[gg].dom().contains(dx) && #[trigger] post.holders@[gg][dx].contains(cell) implies
                post.cell_holds_shared(gg, dx, cell.0, cell.1, cell.2)
            by {
                assert(pre.holders@[gg].dom().contains(dx) && pre.holders@[gg][dx].contains(cell));
                assert(pre.cell_holds_shared(gg, dx, cell.0, cell.1, cell.2));
                assert(cell.0 != r);
                assert(post.reqs@[cell.0] == pre.reqs@[cell.0]);
            };
        }
    };
    assert forall|gg: int| 0 <= gg < post.shared@.len() implies Contexts::group_unheld_ok(
        #[trigger] post.unheld_named@[gg],
        post.shared@[gg].map_view(),
        post.held@[gg].map_view(),
    ) by {
        if gg != g {
            assert(Contexts::group_unheld_ok(
                pre.unheld_named@[gg],
                pre.shared@[gg].map_view(),
                pre.held@[gg].map_view(),
            ));
        }
    };
}

/// Precomputed block digests for context `c` of request `r` over its pre-commit record.
/// Kept opaque across `land`, `land_row`, `land_range`, and `land_cell` so Z3 only unfolds
/// the digest quantifier inside `land_filled`.
#[verifier::opaque]
spec fn commit_memo_ok(pre: Contexts, r: int, c: int, memo: Seq<Key>) -> bool {
    let p = pre.reqs@[r];
    let decl = pre.decls@[c];
    let b = pre.block_size as int;
    &&& (memo.len() == 0 || memo.len() * b + (decl.after as int) <= p.rec@.len())
    &&& forall|i: int| 0 <= i < memo.len() ==> (#[trigger] memo[i]).0@ == spec_block_digest(
        pre.computation,
        c as nat,
        decl.by_content,
        decl.after as nat,
        p.salt@,
        p.rec@,
        p.inputs@,
        i,
        pre.block_size as nat,
    )
}

/// Precomputed per-context block digest table for request `r` across `land`'s context loop.
#[verifier::opaque]
spec fn commit_memos_ok(pre: Contexts, r: int, memos: Option<Seq<Seq<Key>>>) -> bool {
    match memos {
        Some(m) => {
            &&& m.len() == pre.decls@.len()
            &&& forall|c: int| 0 <= c < m.len() ==> commit_memo_ok(pre, r, c, #[trigger] m[c])
        },
        None => true,
    }
}

proof fn lemma_commit_memo_slice(
    pre: Contexts,
    r: int,
    c: int,
    memos: Option<Seq<Seq<Key>>>,
    memo: Seq<Key>,
)
    requires
        0 <= c < pre.decls@.len(),
        commit_memos_ok(pre, r, memos),
        match memos {
            Some(m) => memo == m[c],
            None => memo.len() == 0,
        },
    ensures
        commit_memo_ok(pre, r, c, memo),
{
    reveal(commit_memos_ok);
    match memos {
        Some(_) => {},
        None => {
            reveal(commit_memo_ok);
        },
    }
}

/// Whether cell `(c, k)` lies in any half-open range of `adopted`.
fn is_adopted(adopted: &[CellRange], c: usize, k: usize) -> (res: bool)
    ensures
        res == commit_adopted(adopted@, c as int, k as int),
{
    let len = adopted.len();
    let mut i: usize = 0;
    while i < len
        invariant
            0 <= i <= len,
            len == adopted@.len(),
            forall|j: int| 0 <= j < i as int ==> !(
                (#[trigger] adopted@[j]).context as int == c as int
                && adopted@[j].start as int <= k as int
                && (k as int) < adopted@[j].end as int
            ),
        decreases len - i,
    {
        let r = adopted[i];
        if r.context == c && r.start <= k && k < r.end {
            return true;
        }
        i = i + 1;
    }
    false
}

/// Read-only commit context shared across [`Contexts::land_row`], [`Contexts::land_range`],
/// [`Contexts::land_cell`], [`Contexts::land_filled`], and [`Contexts::land_snapshot`].
struct CommitEnv<'a> {
    rec: &'a Vec<Token>,
    inputs: &'a Vec<Placeholder>,
    chain: &'a Vec<Key>,
    memo: &'a [Key],
    adopted: &'a [CellRange],
    computation: Key,
    b: usize,
    /// The committed position past which the walk takes the blocks it hands the pool
    /// (`commit_from`); the committed positions `n` for a context it does not walk.
    from: usize,
    /// The request's committed position before this step landed (`p.n`).
    n: usize,
    kept: usize,
    suppress_publish: bool,
    _pre: Ghost<Contexts>,
    _r: Ghost<int>,
    _snaps: Ghost<Seq<usize>>,
}

/// Mutable group catalogue and output accumulators threaded through commit landing.
struct CommitOut {
    map: DenseMap<Key, Shared>,
    published: Vec<(usize, usize, BlockKey)>,
    sealed: Vec<(usize, usize)>,
    released: Vec<(usize, usize)>,
    inserted: DenseMap<Key, ()>,
}

/// Context index and reservation bounds for [`Contexts::land_row`].
#[derive(Clone, Copy)]
struct CommitRowBounds {
    c: usize,
    upper: usize,
    rest_bound: usize,
    rest_len: usize,
}

/// Context index and `[start, end)` sub-range for [`Contexts::land_range`].
#[derive(Clone, Copy)]
struct CommitRange {
    c: usize,
    start: usize,
    end: usize,
    reserved: usize,
}

/// Context index, cell index, and reservation boundary for [`Contexts::land_cell`].
#[derive(Clone, Copy)]
struct CommitCellPos {
    c: usize,
    k: usize,
    reserved: usize,
}

impl Contexts {
    /// `Input::Commit`: lands the oldest step of running `request` (`Contexts.tla` `Commit`),
    /// taking a snapshot of each overwritten context `snapshots` lists at the block boundary the
    /// step crossed, and emits `Output::Committed`. A step whose kept positions cross no block
    /// boundary (a short step, or one whose drafts past the boundary were rejected) takes no
    /// snapshot, whatever `snapshots` lists. Emits `Output::Rejected` and changes nothing else
    /// when the request is not running, its oldest step has not run, or `snapshots` lists a
    /// context that is not overwritten, or any for a request that writes nothing.
    pub(crate) fn commit(&mut self, request: usize, snapshots: Vec<usize>, adopted: Vec<CellRange>)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            spec_commit(*old(self), *final(self), request, snapshots@, adopted@)
                || spec_stutter(*old(self), *final(self)),
    {
        if request >= self.reqs.len() {
            self.emit(Output::Rejected { reason: "commit: no such request" });
            return;
        }

        let landing = {
            let req = &self.reqs[request];
            matches!(req.state, RequestState::Running) && req.steps.len() > 0 && req.steps[0].forwarded
        };
        if !landing {
            self.emit(Output::Rejected { reason: "commit: the request has no step that ran" });
            return;
        }

        // The deepest block boundary the step crossed and committed (`commit_boundary`).
        let b = self.block_size;
        let kept = self.reqs[request].steps[0].committed_pos;
        let base = self.reqs[request].steps[0].base;
        proof {
            assert(((kept / b) as int) * (b as int) <= kept as int) by (nonlinear_arith)
                requires b >= 1;
        }
        let crossed = (kept / b) * b;
        let boundary = if crossed > base { crossed } else { 0 };

        // A request that writes nothing, or a commit while publication is suspended, takes no snapshot.
        if (self.reqs[request].no_write || !self.publishing) && snapshots.len() > 0 {
            self.emit(Output::Rejected { reason: "commit: snapshots disabled while not publishing" });
            return;
        }

        let mask = match self.snapshot_mask(boundary, &snapshots) {
            Some(mask) => mask,
            None => {
                self.emit(Output::Rejected {
                    reason: "commit: a listed snapshot is of no overwritten context",
                });
                return;
            },
        };
        // Each context's mark (`unplaced_mark`), read off the steps before the landing one leaves
        // them: the blocks the commit empties at or past it only an unplaced reservation made
        // private.
        let marks = unplaced_marks(&self.reqs[request], &self.decls, Ghost(*self), Ghost(request as int));
        self.land(request, boundary, &mask, &marks, adopted.as_slice(), Ghost(snapshots@));
    }

    /// The overwritten contexts that take a snapshot at `boundary`, one flag per context: those
    /// `snapshots` lists when the step crossed a boundary, none when it crossed none
    /// (`boundary == 0`); `None` when `snapshots` lists a context that is not overwritten. The
    /// flags are `Contexts.tla`'s `snaps`, which `boundary > 0 \/ snaps = {}` and `snaps
    /// \subseteq Overwritten` constrain.
    fn snapshot_mask(&self, boundary: usize, snapshots: &Vec<usize>) -> (res: Option<Vec<bool>>)
        ensures
            match res {
                Some(mask) => {
                    &&& mask@.len() == self.decls@.len()
                    &&& forall|c: int| 0 <= c < mask@.len() ==> (#[trigger] mask@[c] <==> (
                        self.decls@[c].kind == Kind::Overwrite && snapshots@.contains(c as usize) && boundary > 0))
                },
                None => true,
            },
    {
        let nc = self.decls.len();
        let mut mask: Vec<bool> = Vec::new();
        let mut c: usize = 0;
        while c < nc
            invariant
                0 <= c <= nc,
                nc == self.decls@.len(),
                mask@.len() == c as int,
                forall|cc: int| 0 <= cc < c as int ==> !(#[trigger] mask@[cc]),
            decreases nc - c,
        {
            mask.push(false);
            c = c + 1;
        }

        // Each listed context is overwritten; the flags are the contexts listed so far, when the
        // step crossed a boundary.
        let len = snapshots.len();
        let mut i: usize = 0;
        while i < len
            invariant
                0 <= i <= len,
                len == snapshots@.len(),
                nc == self.decls@.len(),
                mask@.len() == nc as int,
                forall|j: int| 0 <= j < i as int ==> {
                    &&& (#[trigger] snapshots@[j] as int) < nc as int
                    &&& self.decls@[snapshots@[j] as int].kind == Kind::Overwrite
                },
                forall|cc: int| 0 <= cc < nc as int ==>
                    (#[trigger] mask@[cc] <==> (snapshots@.subrange(0, i as int).contains(cc as usize) && boundary > 0)),
            decreases len - i,
        {
            let ctx = snapshots[i];
            if ctx >= nc || !matches!(self.decls[ctx].kind, Kind::Overwrite) {
                return None;
            }
            mask.set(ctx, boundary > 0);
            proof {
                let before = snapshots@.subrange(0, i as int);
                let after = snapshots@.subrange(0, i as int + 1);
                assert(after =~= before.push(ctx));
                assert forall|cc: int| 0 <= cc < nc as int implies
                    (#[trigger] mask@[cc] <==> (after.contains(cc as usize) && boundary > 0))
                by {
                    if after.contains(cc as usize) && cc as usize != ctx {
                        let j = choose|j: int| 0 <= j < after.len() && after[j] == cc as usize;
                        assert(before[j] == cc as usize);
                    }
                    if before.contains(cc as usize) {
                        let j = choose|j: int| 0 <= j < before.len() && before[j] == cc as usize;
                        assert(after[j] == cc as usize);
                    }
                    if cc as usize == ctx {
                        assert(after[i as int] == ctx);
                    }
                };
            }
            i = i + 1;
        }
        proof {
            assert(snapshots@.subrange(0, len as int) =~= snapshots@);
            assert forall|c: int| 0 <= c < mask@.len() implies (#[trigger] mask@[c] <==> (
                self.decls@[c].kind == Kind::Overwrite && snapshots@.contains(c as usize) && boundary > 0))
            by {
                if snapshots@.contains(c as usize) {
                    let j = choose|j: int| 0 <= j < snapshots@.len() && snapshots@[j] == c as usize;
                    assert(snapshots@[j] as int == c);
                }
            };
        }
        Some(mask)
    }

    /// Lands the oldest step of running request `r` (`Contexts.tla` `Commit(r)`): the step
    /// crossed `boundary` (`commit_boundary`), `mask` flags the contexts that take a snapshot
    /// there, and `marks` holds each context's `unplaced_mark`.
    #[verifier::spinoff_prover]
    fn land(
        &mut self,
        r: usize,
        boundary: usize,
        mask: &Vec<bool>,
        marks: &Vec<usize>,
        adopted: &[CellRange],
        snaps: Ghost<Seq<usize>>,
    )
        requires
            old(self).wf(),
            unplaced_marked(*old(self), old(self).reqs@[r as int], marks@),
            commit_landing(*old(self), r as int),
            (old(self).reqs@[r as int].no_write || !old(self).publishing) ==> snaps@.len() == 0,
            boundary as int == commit_boundary(*old(self), old(self).reqs@[r as int]),
            mask@.len() == old(self).decls@.len(),
            forall|c: int| 0 <= c < mask@.len() ==>
                (#[trigger] mask@[c] == commit_snap(*old(self), old(self).reqs@[r as int], snaps@, c)),
        ensures
            final(self).wf(),
            spec_commit(*old(self), *final(self), r, snaps@, adopted@),
    {
        hide(crate::collections::seqs_to_map);
        hide(spec_chain);
        hide(spec_chain_root);
        hide(spec_final);
        let ghost pre = *self;
        let ghost p = self.reqs@[r as int];
        proof {
            lemma_landing(pre, r as int);
        }
        let b = self.block_size;
        let computation = self.computation;
        let nc = self.decls.len();
        let ghost ni = self.num_indices;

        // Take the request out of its slot; it goes back once it landed.
        let mut req = vacant_request();
        self.reqs.set_and_swap(r, &mut req);
        proof {
            assert(req == p);
        }

        // Consume any precomputed prompt block digests retained across `Admit` (for example by an
        // imported continuation with `skip_reading_prefix_cache == true`) before `req.rec` grows
        // so `land_filled` reuses them without re-hashing every prefix block.
        let digests = req.digests.take();
        let memos = match digests {
            Some(d) => {
                proof {
                    reveal(Contexts::digests_inv);
                    assert(pre.reqs@[r as int].digests == Some(d));
                }
                d.into_memos(
                    computation,
                    &self.decls,
                    Ghost(p.salt@),
                    Ghost(p.rec@),
                    Ghost(p.inputs@),
                    Ghost(b as nat),
                )
            },
            None => None,
        };
        let ghost g_memos: Option<Seq<Seq<Key>>> = match &memos {
            Some(m) => Some(Seq::new(m@.len(), |cc: int| m@[cc]@)),
            None => None,
        };
        proof {
            reveal(commit_memos_ok);
            match g_memos {
                Some(m) => {
                    assert forall|cc: int| 0 <= cc < m.len() implies
                        commit_memo_ok(pre, r as int, cc, #[trigger] m[cc])
                    by {
                        reveal(commit_memo_ok);
                    };
                },
                None => {},
            }
        }
        let empty_memo: Vec<Key> = Vec::new();

        // The step leaves the record `rec ++ out` (`r2`); the chain values extend over it.
        let mut landed = req.steps.remove(0);
        let ghost r2 = landed.record@;
        let kept = landed.committed_pos;
        let n = req.n;
        let suppress_publish = req.no_write || !self.publishing;
        req.rec.append(&mut landed.out);
        proof {
            assert(p.steps@.remove(0) =~= commit_rest(p));
            assert(req.rec@ =~= r2);
            let bi = b as int;
            let lq = (p.rec@.len() as int) / bi;
            lemma_div_is_ordered(p.rec@.len() as int, r2.len() as int, bi);
            lemma_div_floor(p.rec@.len() as int, bi);
            assert forall|k: int| 0 <= k < req.chain@.len() implies
                (#[trigger] req.chain@[k]).0@ == spec_chain(req.salt@, req.rec@, req.inputs@, k as nat, b as nat)
            by {
                assert(k * bi <= p.rec@.len()) by (nonlinear_arith)
                    requires 0 <= k, k <= lq, lq * bi <= p.rec@.len(), bi >= 1;
                assert(((k as nat) * (b as nat)) as int == k * bi);
                assert(req.rec@.subrange(0, k * bi) =~= p.rec@.subrange(0, k * bi));
                lemma_chain_prefix(p.salt@, p.rec@, req.rec@, p.inputs@, k as nat, b as nat);
            };
        }
        keys::extend_chain(&mut req.chain, Ghost(req.salt@), req.rec.as_slice(), req.inputs.as_slice(), b);

        // The positions the steps still in flight reserve past the landing one.
        let rest_len = req.steps.len();
        let rest_bound = sum_step_bounds(&req.steps, rest_len, Ghost(pre.max_len as nat));
        proof {
            assert(req.steps@.subrange(0, rest_len as int) =~= req.steps@);
        }
        let upper = n + landed.bound + rest_bound;
        let done = req.rec.len() >= self.max_len;

        // Take the group's catalogue and holder indices out of their slots; they go back once
        // every cell is walked.
        let g = req.group;
        proof {
            assert(
                self.held@.len() == self.shared@.len()
                    && self.holders@.len() == self.shared@.len()
                    && self.unheld_named@.len() == self.shared@.len()
                    && Contexts::group_held_ok(
                        pre.held@[g as int],
                        pre.holders@[g as int],
                        pre.reqs@.len() as int,
                        nc as int,
                        ni as int,
                    )
                    && pre.group_holders_match(g as int, pre.holders@[g as int])
                    && Contexts::group_unheld_ok(
                        pre.unheld_named@[g as int],
                        pre.shared@[g as int].map_view(),
                        pre.held@[g as int].map_view(),
                    )
            ) by {
                reveal(Contexts::held_inv);
                assert(pre.held_inv());
                assert(pre.state_wf());
                assert(0 <= (g as int) < pre.shared@.len());
                assert(self.shared@ == pre.shared@);
                assert(self.held@ == pre.held@);
                assert(self.holders@ == pre.holders@);
                assert(self.unheld_named@ == pre.unheld_named@);
                assert(Contexts::group_held_ok(
                    pre.held@[g as int],
                    pre.holders@[g as int],
                    pre.reqs@.len() as int,
                    pre.decls@.len() as int,
                    pre.num_indices as int,
                ));
                assert(Contexts::group_unheld_ok(
                    pre.unheld_named@[g as int],
                    pre.shared@[g as int].map_view(),
                    pre.held@[g as int].map_view(),
                ));
            };
        }
        let mut out = CommitOut {
            map: DenseMap::new(),
            published: Vec::new(),
            sealed: Vec::new(),
            released: Vec::new(),
            inserted: DenseMap::new(),
        };
        self.shared.set_and_swap(g, &mut out.map);
        let mut group = GroupHeld {
            held: DenseMap::new(),
            unheld: DenseMap::new(),
            holders: Ghost(self.holders@[g as int]),
        };
        self.held.set_and_swap(g, &mut group.held);
        self.unheld_named.set_and_swap(g, &mut group.unheld);
        proof {
            lemma_map_at_start(pre, p, snaps@);
            assert forall|d2: Key, cell: (int, int, int)|
                #[trigger] has_holder(group.holders@, d2, cell) && cell.0 == r as int implies
                0 <= cell.1 < nc && 0 <= cell.2 < ni && req.tab@[cell.1]@[cell.2] == Cell::Shared(d2)
            by {
                assert(pre.cell_holds_shared(g as int, d2, cell.0, cell.1, cell.2));
            };
            assert forall|cc: int, kk: int| 0 <= cc < nc && 0 <= kk < ni implies
                match #[trigger] req.tab@[cc]@[kk] {
                    Cell::Shared(d2) => has_holder(group.holders@, d2, (r as int, cc, kk)),
                    _ => true,
                }
            by {
                assert(pre.reqs@[r as int].tab@[cc]@[kk] == req.tab@[cc]@[kk]);
            };
        }

        proof {
            assert(p.snap_slot@.len() == nc && forall|cc: int|
                0 <= cc < nc && pre.decls@[cc].kind == Kind::Overwrite
                ==> row_snap_slot_ok(#[trigger] p.tab@[cc]@, p.snap_slot@[cc], ni as int)) by {
                reveal(Contexts::snap_slot_inv);
                reveal(row_snap_slot_ok);
                assert(pre.snap_slot_inv());
                assert(pre.reqs@[r as int] == p);
            };
            assert(out.map.map_view() == pre.shared@[g as int].map_view());
            assert(commit_inserted(pre, g as int, out.map.map_view(), out.inserted.dom_spec())) by {
                reveal(commit_inserted);
            };
        }
        let ghost mid = *self;
        let mut c: usize = 0;
        while c < nc
            invariant
                pre.wf(),
                commit_landing(pre, r as int),
                p == pre.reqs@[r as int],
                *self == mid,
                mid.decls@ == pre.decls@,
                0 <= c <= nc,
                nc == pre.decls@.len(),
                ni == pre.num_indices,
                b == pre.block_size,
                computation == pre.computation,
                kept == p.steps@[0].committed_pos,
                n == p.n,
                suppress_publish == (p.no_write || !pre.publishing),
                upper as int == spec_upper(p),
                rest_bound as int == spec_sum_bounds(commit_rest(p)),
                rest_len as int == commit_rest(p).len(),
                boundary as int == commit_boundary(pre, p),
                mask@.len() == nc,
                forall|cc: int| 0 <= cc < mask@.len() ==> (#[trigger] mask@[cc] == commit_snap(pre, p, snaps@, cc)),
                r2 == p.steps@[0].record@,
                req.rec@ == r2,
                req.inputs@ == p.inputs@,
                req.salt@ == p.salt@,
                req.chain@.len() == (r2.len() as int) / (b as int) + 1,
                forall|j: int| 0 <= j < req.chain@.len() ==> (#[trigger] req.chain@[j]).0@ == spec_chain(p.salt@, r2, req.inputs@, j as nat, b as nat),
                req.tab@.len() == nc,
                forall|cc: int| 0 <= cc < nc ==> (#[trigger] req.tab@[cc])@.len() == ni,
                forall|cc: int, k: int| 0 <= cc < c && 0 <= k < ni ==>
                    commit_cell(pre, p, snaps@, adopted@, cc, k, #[trigger] req.tab@[cc]@[k]),
                forall|cc: int| c <= cc < nc ==> (#[trigger] req.tab@[cc])@ == p.tab@[cc]@,
                req.state == p.state,
                req.n == p.n,
                req.published == p.published,
                req.skip_reading_prefix_cache == p.skip_reading_prefix_cache,
                req.no_write == p.no_write,
                req.group == p.group,
                req.steps@ == commit_rest(p),
                req.live@ == p.live@,
                req.digests.is_none(),
                commit_memos_ok(pre, r as int, g_memos),
                match (&memos, g_memos) {
                    (Some(m), Some(gm)) => {
                        &&& m@.len() == nc
                        &&& gm.len() == nc
                        &&& forall|cc: int| 0 <= cc < nc ==> gm[cc] == (#[trigger] m@[cc])@
                    },
                    (None, None) => true,
                    _ => false,
                },
                empty_memo@.len() == 0,
                req.snap_slot@.len() == nc,
                forall|cc: int|
                    0 <= cc < nc && pre.decls@[cc].kind == Kind::Overwrite
                    ==> row_snap_slot_ok(#[trigger] req.tab@[cc]@, req.snap_slot@[cc], ni as int),
                req.pval@ == p.pval@,
                req.lval@ == p.lval@,
                g == p.group,
                out.map.wf(),
                out.inserted.wf(),
                Contexts::group_held_ok(group.held, group.holders@, pre.reqs@.len() as int, nc as int, ni as int),
                Contexts::group_unheld_ok(group.unheld, out.map.map_view(), group.held.map_view()),
                forall|d2: Key, cell: (int, int, int)| cell.0 != r as int && #[trigger] has_holder(group.holders@, d2, cell) ==>
                    has_holder(pre.holders@[g as int], d2, cell),
                forall|d2: Key, cell: (int, int, int)| cell.0 != r as int && #[trigger] has_holder(pre.holders@[g as int], d2, cell) ==>
                    has_holder(group.holders@, d2, cell),
                forall|d2: Key, cell: (int, int, int)|
                    #[trigger] has_holder(group.holders@, d2, cell) && cell.0 == r as int ==>
                    0 <= cell.1 < nc && 0 <= cell.2 < ni && req.tab@[cell.1]@[cell.2] == Cell::Shared(d2),
                forall|cc: int, kk: int| 0 <= cc < nc && 0 <= kk < ni ==>
                    match #[trigger] req.tab@[cc]@[kk] {
                        Cell::Shared(d2) => has_holder(group.holders@, d2, (r as int, cc, kk)),
                        _ => true,
                    },
                commit_map_at(pre, p, snaps@, out.map.map_view(), c as int, 0),
                commit_inserted(pre, g as int, out.map.map_view(), out.inserted.dom_spec()),
            decreases nc - c,
        {
            let ghost pre_tab = req.tab@;
            let ghost pre_snaps = req.snap_slot@;
            let decl = &self.decls[c];
            if matches!(decl.kind, Kind::Append) {
                let mut row: Vec<Cell> = Vec::new();
                req.tab.set_and_swap(c, &mut row);
                let memo: &[Key] = match &memos {
                    Some(m) => m[c].as_slice(),
                    None => empty_memo.as_slice(),
                };
                proof {
                    lemma_commit_memo_slice(pre, r as int, c as int, g_memos, memo@);
                }
                let env = CommitEnv {
                    rec: &req.rec,
                    inputs: &req.inputs,
                    chain: &req.chain,
                    memo,
                    adopted,
                    computation,
                    b,
                    from: if decl.window == 0 && req.published < n { req.published } else { n },
                    n,
                    kept,
                    suppress_publish,
                    _pre: Ghost(pre),
                    _r: Ghost(r as int),
                    _snaps: snaps,
                };
                Self::land_row(
                    decl,
                    &mut row,
                    &env,
                    CommitRowBounds { c, upper, rest_bound, rest_len },
                    &mut out,
                    &mut group,
                );
                req.tab.set_and_swap(c, &mut row);
            } else if mask[c] {
                let prev_snap = req.snap_slot[c];
                let mut row: Vec<Cell> = Vec::new();
                req.tab.set_and_swap(c, &mut row);
                let env = CommitEnv {
                    rec: &req.rec,
                    inputs: &req.inputs,
                    chain: &req.chain,
                    memo: empty_memo.as_slice(),
                    adopted,
                    computation,
                    b,
                    from: n,
                    n,
                    kept,
                    suppress_publish,
                    _pre: Ghost(pre),
                    _r: Ghost(r as int),
                    _snaps: snaps,
                };
                let new_snap = Self::land_snapshot(
                    c,
                    prev_snap,
                    boundary,
                    &mut row,
                    &env,
                    &mut out,
                    &mut group,
                );
                req.tab.set_and_swap(c, &mut row);
                req.snap_slot.set(c, Some(new_snap));
            } else {
                // An overwritten context that takes no snapshot keeps its cells.
                proof {
                    assert forall|k: int| 0 <= k < ni implies
                        commit_cell(pre, p, snaps@, adopted@, c as int, k, #[trigger] req.tab@[c as int]@[k]) by {};
                    lemma_map_at_advance(pre, p, snaps@, out.map.map_view(), c as int, 0, c as int + 1, 0);
                }
            }
            proof {
                assert forall|cc: int, k: int| 0 <= cc < c + 1 && 0 <= k < ni implies
                    commit_cell(pre, p, snaps@, adopted@, cc, k, #[trigger] req.tab@[cc]@[k]) by {};
                assert forall|cc: int|
                    0 <= cc < nc && pre.decls@[cc].kind == Kind::Overwrite
                implies row_snap_slot_ok(#[trigger] req.tab@[cc]@, req.snap_slot@[cc], ni as int) by {
                    if cc != c as int {
                        assert(req.tab@[cc]@ == pre_tab[cc]@);
                        assert(req.snap_slot@[cc] == pre_snaps[cc]);
                    } else if !mask@[c as int] {
                        assert(req.tab@[cc]@ == pre_tab[cc]@);
                        assert(req.snap_slot@[cc] == pre_snaps[cc]);
                    }
                };
                assert forall|cc: int, kk: int| 0 <= cc < nc && 0 <= kk < ni implies
                    match #[trigger] req.tab@[cc]@[kk] {
                        Cell::Shared(d2) => has_holder(group.holders@, d2, (r as int, cc, kk)),
                        _ => true,
                    }
                by {};
            }
            c = c + 1;
        }

        self.shared.set_and_swap(g, &mut out.map);
        self.held.set_and_swap(g, &mut group.held);
        self.unheld_named.set_and_swap(g, &mut group.unheld);
        self.holders = Ghost(self.holders@.update(g as int, group.holders@));
        let published = out.published;
        let sealed = if done { Vec::new() } else { out.sealed };
        let mut released = out.released;

        if done {
            // Put `req` back with its landed `n = kept` while still `Running` so `held_inv()` and
            // `spec_active_bounds` hold for `release_cells(r)`.
            req.n = kept;
            self.reqs.set_and_swap(r, &mut req);
            proof {
                lemma_land_held_inv(pre, *self, r as int, g as int);
                assert(
                    spec_upper(self.reqs@[r as int]) <= self.max_len as int
                        && spec_active_bounds(
                            self.decls@,
                            self.reqs@[r as int].tab@,
                            self.reqs@[r as int].snap_slot@,
                            self.reqs@[r as int].n as int,
                            spec_upper(self.reqs@[r as int]),
                            self.reqs@[r as int].steps@.len() > 0,
                            self.block_size as int,
                            self.num_indices as int,
                        )
                ) by {
                    reveal(row_snap_slot_ok);
                    let qr = self.reqs@[r as int];
                    assert(qr.n == kept && qr.steps@ == commit_rest(p));
                    assert(spec_upper(qr) == kept as int + rest_bound as int);
                    assert(spec_upper(qr) <= pre.max_len as int);
                    assert forall|cc: int, kk: int|
                        0 <= cc < nc && 0 <= kk < ni && (#[trigger] qr.tab@[cc]@[kk]) != Cell::Empty
                    implies {
                        let d = self.decls@[cc];
                        if d.kind == Kind::Overwrite {
                            qr.snap_slot@[cc] == Some(kk as usize)
                        } else {
                            let uc = spec_upper(qr) + if qr.steps@.len() > 0 { d.ahead as int } else { 0 };
                            &&& kk * (b as int) < uc
                            &&& (d.window == 0 || (kk + 1) * (b as int) + (d.window as int) > kept as int)
                        }
                    } by {
                        let d = self.decls@[cc];
                        if d.kind == Kind::Overwrite {
                            assert(row_snap_slot_ok(qr.tab@[cc]@, qr.snap_slot@[cc], ni as int));
                        } else {
                            assert(commit_cell(pre, p, snaps@, adopted@, cc, kk, qr.tab@[cc]@[kk]));
                            assert(commit_reserved(pre, p, cc) == spec_upper(qr) + if qr.steps@.len() > 0 { d.ahead as int } else { 0 });
                            match qr.tab@[cc]@[kk] {
                                Cell::Empty => {},
                                Cell::Own => {
                                    assert(!commit_dropped(pre, p, cc, kk));
                                    assert(!commit_passed(pre, p, cc, kk));
                                    assert(kk * (b as int) < commit_reserved(pre, p, cc));
                                },
                                Cell::Shared(_) => {
                                    assert(!commit_passed(pre, p, cc, kk));
                                    assert((kk + 1) * (b as int) <= kept as int);
                                    assert(kk * (b as int) < (kk + 1) * (b as int)) by (nonlinear_arith)
                                        requires b >= 1;
                                },
                            }
                        }
                    };
                };
            }
            let mut gone = self.release_cells(r);
            released.append(&mut gone);
            let ghost after_rel = *self;
            // The request reached its length: it ends, and the steps behind it go.
            self.reqs[r].state = RequestState::Done;
            self.reqs[r].n = 0;
            self.reqs[r].published = 0;
            self.reqs[r].steps = Vec::new();
            proof {
                assert forall|rr: int, cc: int, kk: int|
                    0 <= rr < self.reqs@.len()
                    && self.reqs@[rr].state == RequestState::Running
                    && 0 <= cc < self.decls@.len()
                    && 0 <= kk < self.num_indices as int implies
                    match #[trigger] self.reqs@[rr].tab@[cc]@[kk] {
                        Cell::Shared(dx) => after_rel.cell_holds_shared(self.reqs@[rr].group as int, dx, rr, cc, kk),
                        _ => true,
                    }
                by {
                    assert(rr != r as int);
                    assert(self.reqs@[rr] == after_rel.reqs@[rr]);
                };
                assert forall|gg: int, dx: Key, rr: int, cc: int, kk: int|
                    #[trigger] after_rel.cell_holds_shared(gg, dx, rr, cc, kk) implies self.cell_holds_shared(gg, dx, rr, cc, kk)
                by {
                    if rr == r as int {
                        assert(after_rel.reqs@[r as int].tab@[cc]@[kk] == Cell::Empty);
                    } else {
                        assert(self.reqs@[rr] == after_rel.reqs@[rr]);
                    }
                };
                lemma_held_inv_frame(after_rel, *self);
                assert forall|rr: int|
                    0 <= rr < self.reqs@.len() && (#[trigger] self.reqs@[rr]).state == RequestState::Running
                implies {
                    &&& rr < pre.reqs@.len()
                    &&& pre.reqs@[rr].state == RequestState::Running
                    &&& self.reqs@[rr].snap_slot@ == pre.reqs@[rr].snap_slot@
                    &&& forall|cc: int, kk: int|
                        0 <= cc < self.decls@.len()
                        && self.decls@[cc].kind == Kind::Overwrite
                        && 0 <= kk < self.num_indices as int
                        ==> (#[trigger] self.reqs@[rr].tab@[cc]@[kk]) == pre.reqs@[rr].tab@[cc]@[kk]
                } by {
                    assert(rr != r as int);
                    assert(self.reqs@[rr] == after_rel.reqs@[rr]);
                    assert(after_rel.reqs@[rr] == pre.reqs@[rr]);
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
                    if rr == r as int {
                        assert(after_rel.reqs@[rr].digests.is_none());
                    } else {
                        assert(self.reqs@[rr] == after_rel.reqs@[rr]);
                        assert(after_rel.reqs@[rr] == pre.reqs@[rr]);
                    }
                };
                lemma_digests_frame(pre, *self);
                assert forall|i: int| 0 <= i < pre.reqs@.len() && (#[trigger] pre.reqs@[i]).state != RequestState::Free implies
                    self.reqs@[i].state != RequestState::Free
                by {
                    if i != r as int {
                        assert(self.reqs@[i] == after_rel.reqs@[i]);
                        assert(after_rel.reqs@[i] == pre.reqs@[i]);
                    }
                };
                lemma_free_hint_frame(pre, *self);
            }
        } else {
            req.n = kept;
            // While publication is suspended a request that writes keeps the watermark it held,
            // so the first commit after publication resumes hands the pool the blocks this one
            // kept private (`commit_published`).
            req.published = if !self.publishing && !req.no_write {
                if req.published < n { req.published } else { n }
            } else {
                kept
            };
            req.pval = Ghost(commit_pval(pre, p, req.tab@));
            self.reqs.set_and_swap(r, &mut req);
            proof {
                lemma_land_held_inv(pre, *self, r as int, g as int);
                assert(self.snap_slot_inv()) by {
                    reveal(Contexts::snap_slot_inv);
                    reveal(row_snap_slot_ok);
                    assert(pre.snap_slot_inv());
                    assert forall|rr: int|
                        0 <= rr < self.reqs@.len() && (#[trigger] self.reqs@[rr]).state == RequestState::Running
                    implies {
                        let q = self.reqs@[rr];
                        &&& q.snap_slot@.len() == self.decls@.len()
                        &&& forall|cc: int, kk: int|
                            0 <= cc < self.decls@.len()
                            && self.decls@[cc].kind == Kind::Overwrite
                            && 0 <= kk < self.num_indices as int
                            && (#[trigger] q.tab@[cc]@[kk]) != Cell::Empty
                            ==> q.snap_slot@[cc] == Some(kk as usize)
                    } by {
                        if rr != r as int {
                            assert(self.reqs@[rr] == pre.reqs@[rr]);
                            assert(pre.reqs@[rr].state == RequestState::Running);
                        } else {
                            assert forall|cc: int, kk: int|
                                0 <= cc < self.decls@.len()
                                && self.decls@[cc].kind == Kind::Overwrite
                                && 0 <= kk < self.num_indices as int
                                && (#[trigger] self.reqs@[rr].tab@[cc]@[kk]) != Cell::Empty
                            implies self.reqs@[rr].snap_slot@[cc] == Some(kk as usize) by {
                                assert(row_snap_slot_ok(self.reqs@[rr].tab@[cc]@, self.reqs@[rr].snap_slot@[cc], ni as int));
                            };
                        }
                    };
                };
                assert forall|rr: int| 0 <= rr < self.reqs@.len() && (#[trigger] self.reqs@[rr]).digests.is_some() implies {
                    &&& rr < pre.reqs@.len()
                    &&& self.reqs@[rr].digests == pre.reqs@[rr].digests
                    &&& self.reqs@[rr].state == pre.reqs@[rr].state
                    &&& self.reqs@[rr].salt@ == pre.reqs@[rr].salt@
                    &&& self.reqs@[rr].rec@ == pre.reqs@[rr].rec@
                    &&& self.reqs@[rr].inputs@ == pre.reqs@[rr].inputs@
                } by {
                    if rr == r as int {
                        assert(self.reqs@[rr].digests.is_none());
                    } else {
                        assert(self.reqs@[rr] == pre.reqs@[rr]);
                    }
                };
                lemma_digests_frame(pre, *self);
                assert forall|i: int| 0 <= i < pre.reqs@.len() && (#[trigger] pre.reqs@[i]).state != RequestState::Free implies
                    self.reqs@[i].state != RequestState::Free
                by {
                    if i != r as int {
                        assert(self.reqs@[i] == pre.reqs@[i]);
                    }
                };
                lemma_free_hint_frame(pre, *self);
            }
        }

        // The cells emptied split at each context's mark: the pool holds those starting below
        // it whatever it answers, and the others only until it answers the unplaced reservation
        // that made them private.
        let ghost emptied = released@;
        let (released, dropped) = split_emptied(released, marks, &self.decls, b, Ghost(pre), Ghost(p));
        proof {
            assert(unplaced_split(pre, p, emptied, released@, dropped@));
        }

        let ghost before_emit = *self;
        // The record holds the token after the positions that stood.
        self.ever = Ghost(add_prefixes(pre.ever@, r2, (kept + 1) as nat));
        // Every block and snapshot the commit took goes to the pool under its key.
        self.pubs = Ghost(commit_pubs(pre, p, snaps@));
        // Any filled block kept private while publication was suspended enters ghost `skipped`.
        self.skipped = Ghost(commit_skipped(pre, p));
        // The pool carries the output in its order: it commits `published`, then releases
        // `released`; `dropped` waits for the pool's answer to the unplaced reservation.
        self.outputs.push_back(Output::Committed {
            request: r,
            committed_pos: kept,
            done,
            published,
            sealed,
            released,
            dropped,
        });

        proof {
            let post = *self;
            assert(spec_others_same(pre, post, r as int));
            assert(spec_shared_same_except(pre, post, p.group as int)) by {
                assert forall|gg: int| 0 <= gg < pre.shared@.len() && gg != p.group as int implies
                    #[trigger] spec_group_same(pre, post, gg) by {
                    assert(post.shared@[gg] == pre.shared@[gg]);
                };
            };
            assert(spec_same_config(pre, post)) by {
                assert forall|gg: int| 0 <= gg < post.shared@.len() implies (#[trigger] post.shared@[gg]).wf() by {
                    if gg != p.group as int {
                        assert(post.shared@[gg] == pre.shared@[gg]);
                    }
                };
            };
            assert(commit_landed(pre, post, r as int, snaps@, adopted@));
            lemma_commit_refines(pre, post, r as int, snaps@, adopted@);
            lemma_commit_preserves(pre, post, r as int, snaps@, adopted@);
            reveal(spec_commit);
            assert forall|gg: int, d: Key| #[trigger] post.has(gg, d) && post.entry(gg, d).id.is_some() implies
                pre.has(gg, d) && pre.entry(gg, d).id == post.entry(gg, d).id
            by {
                if gg != g as int {
                    assert(spec_group_same(pre, post, gg));
                } else if !pre.has(g as int, d) {
                    assert(false);
                }
            };
            assert forall|gg: int, d: Key| #[trigger] pre.has(gg, d) && pre.entry(gg, d).id.is_some() implies
                post.has(gg, d) && post.entry(gg, d).id == pre.entry(gg, d).id
            by {
                if gg != g as int {
                    assert(spec_group_same(pre, post, gg));
                }
            };
            lemma_id_index_frame(pre, post);
            lemma_held_inv_same_reqs(before_emit, post);
            lemma_snap_slot_same_reqs(before_emit, post);
            lemma_digests_same_reqs(before_emit, post);
            lemma_free_hint_same_reqs(before_emit, post);
            Self::lemma_commit_tail_count(pre, post, r, snaps@, adopted@);
        }
    }

    /// `Commit` never inserts a `KeyForm::Tail` block, so `tail_count_inv` is preserved.
proof fn lemma_commit_tail_count(
    pre: Contexts,
    post: Contexts,
    r: usize,
    snaps: Seq<usize>,
    adopted: Seq<CellRange>,
)
    requires
        pre.tail_count_inv(),
        spec_commit(pre, post, r, snaps, adopted),
        post.tail_count@ == pre.tail_count@,
    ensures
        post.tail_count_inv(),
{
    reveal(spec_commit);
    reveal(Contexts::tail_count_inv);
    let g = pre.reqs@[r as int].group as int;
    assert forall|gg: int| 0 <= gg < post.shared@.len() implies
        #[trigger] post.tail_count@[gg] as nat == Contexts::group_tails_of(post.shared@[gg].map_view()).len()
    by {
        if gg != g {
            assert(spec_group_same(pre, post, gg));
            assert(post.shared@[gg].map_view() == pre.shared@[gg].map_view());
            assert(post.tail_count@[gg] == pre.tail_count@[gg]);
        } else {
            assert forall|d: Key|
                (#[trigger] pre.shared@[g].map_view().contains_key(d) && pre.shared@[g].map_view()[d].form == KeyForm::Tail)
                    <==> (post.shared@[g].map_view().contains_key(d) && post.shared@[g].map_view()[d].form == KeyForm::Tail)
            by {
                if pre.has(g, d) {
                    assert(post.has(g, d) && post.entry(g, d) == pre.entry(g, d));
                } else if post.has(g, d) {
                    assert(post.entry(g, d).form != KeyForm::Tail);
                }
            };
            lemma_group_tails_same(pre.shared@[g].map_view(), post.shared@[g].map_view());
        }
    };
}

    /// Walks the cells of appended context `c` across the two active sub-ranges inside
    /// `commit_lo .. commit_hi`: for a sliding window (`w > 0`), the front range sliding out of
    /// the window (`lo .. slide_hi`) and the back advancing range (`adv .. hi`), skipping the
    /// untouched window interior (`slide_hi .. adv`) in O(1); for an unbounded context (`w == 0`),
    /// `lo == slide_hi == adv` so only `adv .. hi` runs.
    #[verifier::spinoff_prover]
    fn land_row(
        decl: &ContextDecl,
        row: &mut Vec<Cell>,
        env: &CommitEnv<'_>,
        bounds: CommitRowBounds,
        out: &mut CommitOut,
        group: &mut GroupHeld,
    )
        requires
            env._pre@.state_wf(),
            commit_landing(env._pre@, env._r@),
            0 <= bounds.c < env._pre@.decls@.len(),
            *decl == env._pre@.decls@[bounds.c as int],
            decl.kind == Kind::Append,
            env.computation == env._pre@.computation,
            env.b == env._pre@.block_size,
            env.from as int == commit_from(env._pre@, env._pre@.reqs@[env._r@], bounds.c as int),
            bounds.upper as int == spec_upper(env._pre@.reqs@[env._r@]),
            env.kept == env._pre@.reqs@[env._r@].steps@[0].committed_pos,
            env.suppress_publish == (env._pre@.reqs@[env._r@].no_write || !env._pre@.publishing),
            bounds.rest_bound as int == spec_sum_bounds(commit_rest(env._pre@.reqs@[env._r@])),
            bounds.rest_len as int == commit_rest(env._pre@.reqs@[env._r@]).len(),
            old(row)@ == env._pre@.reqs@[env._r@].tab@[bounds.c as int]@,
            env.rec@ == env._pre@.reqs@[env._r@].steps@[0].record@,
            env.inputs@ == env._pre@.reqs@[env._r@].inputs@,
            env.chain@.len() == (env.rec@.len() as int) / (env.b as int) + 1,
            forall|j: int| 0 <= j < env.chain@.len() ==> (#[trigger] env.chain@[j]).0@ == spec_chain(env._pre@.reqs@[env._r@].salt@, env.rec@, env.inputs@, j as nat, env.b as nat),
            commit_memo_ok(env._pre@, env._r@, bounds.c as int, env.memo@),
            old(out).map.wf(),
            old(out).inserted.wf(),
            Contexts::group_held_ok(old(group).held, old(group).holders@, env._pre@.reqs@.len() as int, env._pre@.decls@.len() as int, env._pre@.num_indices as int),
            Contexts::group_unheld_ok(old(group).unheld, old(out).map.map_view(), old(group).held.map_view()),
            forall|d2: Key, cell: (int, int, int)|
                #[trigger] has_holder(old(group).holders@, d2, cell) && cell.0 == env._r@ && cell.1 == bounds.c as int ==>
                0 <= cell.2 < env._pre@.num_indices as int && old(row)@[cell.2] == Cell::Shared(d2),
            forall|kk: int| 0 <= kk < env._pre@.num_indices as int ==>
                match #[trigger] old(row)@[kk] {
                    Cell::Shared(d2) => has_holder(old(group).holders@, d2, (env._r@, bounds.c as int, kk)),
                    _ => true,
                },
            commit_map_at(env._pre@, env._pre@.reqs@[env._r@], env._snaps@, old(out).map.map_view(), bounds.c as int, 0),
            commit_inserted(env._pre@, env._pre@.reqs@[env._r@].group as int, old(out).map.map_view(), old(out).inserted.dom_spec()),
        ensures
            final(out).map.wf(),
            final(out).inserted.wf(),
            Contexts::group_held_ok(final(group).held, final(group).holders@, env._pre@.reqs@.len() as int, env._pre@.decls@.len() as int, env._pre@.num_indices as int),
            Contexts::group_unheld_ok(final(group).unheld, final(out).map.map_view(), final(group).held.map_view()),
            forall|d2: Key, cell: (int, int, int)| (cell.0 != env._r@ || cell.1 != bounds.c as int) && #[trigger] has_holder(final(group).holders@, d2, cell) ==>
                has_holder(old(group).holders@, d2, cell),
            forall|d2: Key, cell: (int, int, int)| (cell.0 != env._r@ || cell.1 != bounds.c as int) && #[trigger] has_holder(old(group).holders@, d2, cell) ==>
                has_holder(final(group).holders@, d2, cell),
            forall|d2: Key, cell: (int, int, int)|
                #[trigger] has_holder(final(group).holders@, d2, cell) && cell.0 == env._r@ && cell.1 == bounds.c as int ==>
                0 <= cell.2 < env._pre@.num_indices as int && final(row)@[cell.2] == Cell::Shared(d2),
            forall|kk: int| 0 <= kk < env._pre@.num_indices as int ==>
                match #[trigger] final(row)@[kk] {
                    Cell::Shared(d2) => has_holder(final(group).holders@, d2, (env._r@, bounds.c as int, kk)),
                    _ => true,
                },
            commit_map_at(env._pre@, env._pre@.reqs@[env._r@], env._snaps@, final(out).map.map_view(), bounds.c as int + 1, 0),
            commit_inserted(env._pre@, env._pre@.reqs@[env._r@].group as int, final(out).map.map_view(), final(out).inserted.dom_spec()),
            final(row)@.len() == env._pre@.num_indices,
            forall|k: int| 0 <= k < env._pre@.num_indices as int ==>
                commit_cell(env._pre@, env._pre@.reqs@[env._r@], env._snaps@, env.adopted@, bounds.c as int, k, #[trigger] final(row)@[k]),
    {
        hide(crate::collections::seqs_to_map);
        hide(spec_chain);
        hide(spec_chain_root);
        hide(spec_final);
        let c = bounds.c;
        let upper = bounds.upper;
        let rest_bound = bounds.rest_bound;
        let rest_len = bounds.rest_len;
        let b = env.b;
        let from = env.from;
        let kept = env.kept;
        let ghost pre = env._pre@;
        let ghost r = env._r@;
        let ghost snaps = env._snaps@;
        let ghost p = pre.reqs@[r];
        proof {
            lemma_landing(pre, r);
        }
        let w = decl.window;
        let ahead = decl.ahead;

        let ghost bi = b as int;
        let ghost ni = pre.num_indices as int;
        proof {
            assert(pre.decl_ok(pre.decls@[c as int]));
            assert(spec_upper_c(p, ahead as nat) == upper as int + ahead as int);
            assert(upper as int + ahead as int + bi - 1 <= usize::MAX);
            let x = upper as int + ahead as int + bi - 1;
            lemma_div_floor(x, bi);
            assert(x / bi <= ni) by (nonlinear_arith)
                requires
                    bi >= 1,
                    (x / bi) * bi <= x,
                    x <= ni * bi + bi - 1;
        }
        let lo = (if from >= w { from - w } else { 0 }) / b;
        let adv = from / b;
        let hi = (upper + ahead + b - 1) / b;
        let reserved = kept + rest_bound + if rest_len > 0 { ahead } else { 0 };
        let slide_raw = if w > 0 && kept >= w { (kept - w) / b } else { lo };
        let slide_hi = if slide_raw < adv { slide_raw } else { adv };
        proof {
            assert(reserved as int == commit_reserved(pre, p, c as int));
            assert(lo as int == commit_lo(pre, p, c as int));
            assert(hi as int == commit_hi(pre, p, c as int));
            lemma_div_is_ordered(if from >= w { from - w } else { 0 }, from as int, bi);
            lemma_div_is_ordered(from as int, upper as int + ahead as int + bi - 1, bi);
            if w > 0 && kept >= w {
                lemma_div_is_ordered(if from >= w { from - w } else { 0 }, (kept - w) as int, bi);
            }
            assert(lo <= slide_hi && slide_hi <= adv && adv <= hi && hi <= ni);
        }

        // The cells below `lo` add nothing to the catalogue.
        proof {
            assert forall|k2: int| 0 <= k2 < ni && k2 < lo as int implies !#[trigger] commit_fresh(pre, p, c as int, k2) by {
                lemma_commit_outside(pre, r, snaps, env.adopted@, c as int, k2);
            };
            lemma_map_at_advance(pre, p, snaps, out.map.map_view(), c as int, 0, c as int, lo as int);
        }

        // 1. Front sliding-out sub-range `[lo .. slide_hi)` (0–1 blocks per decode step).
        Self::land_range(
            decl,
            row,
            env,
            CommitRange { c, start: lo, end: slide_hi, reserved },
            out,
            group,
        );

        // 2. Skip the untouched middle of the sliding window `[slide_hi .. adv)` in O(1).
        proof {
            assert forall|k2: int| slide_hi as int <= k2 < adv as int implies {
                &&& !commit_full(pre, p, c as int, k2)
                &&& commit_cell(pre, p, snaps, env.adopted@, c as int, k2, #[trigger] row@[k2])
            } by {
                assert(row@[k2] == p.tab@[c as int]@[k2]);
                lemma_commit_window_mid(pre, r, snaps, env.adopted@, c as int, k2);
            };
            assert forall|c2: int, k2: int|
                0 <= c2 < pre.decls@.len() && 0 <= k2 < ni
                && !commit_before(c2, k2, c as int, slide_hi as int)
                && commit_before(c2, k2, c as int, adv as int)
                && #[trigger] commit_fresh(pre, p, c2, k2) implies
                exists|y: Key| out.map.map_view().contains_key(y) && y.0@ == commit_pub_bytes(pre, p, c2, k2)
            by {
                assert(c2 == c as int && slide_hi as int <= k2 < adv as int);
                lemma_commit_window_mid(pre, r, snaps, env.adopted@, c as int, k2);
            };
            lemma_map_at_advance(pre, p, snaps, out.map.map_view(), c as int, slide_hi as int, c as int, adv as int);
        }

        let ghost mid_row = row@;
        // 3. Back advancing sub-range `[adv .. hi)` (1–step_blocks blocks).
        Self::land_range(
            decl,
            row,
            env,
            CommitRange { c, start: adv, end: hi, reserved },
            out,
            group,
        );

        // The cells outside `[lo .. slide_hi) ∪ [adv .. hi)` stay unchanged and add nothing.
        proof {
            assert forall|k2: int| 0 <= k2 < ni implies commit_cell(pre, p, snaps, env.adopted@, c as int, k2, #[trigger] row@[k2]) by {
                if k2 < lo as int || k2 >= hi as int {
                    assert(row@[k2] == p.tab@[c as int]@[k2]);
                    lemma_commit_outside(pre, r, snaps, env.adopted@, c as int, k2);
                } else if k2 < slide_hi as int {
                    assert(row@[k2] == mid_row[k2]);
                } else if k2 < adv as int {
                    assert(row@[k2] == mid_row[k2]);
                }
            };
            assert forall|c2: int, k2: int|
                0 <= c2 < pre.decls@.len() && 0 <= k2 < ni
                && !commit_before(c2, k2, c as int, hi as int) && commit_before(c2, k2, c as int + 1, 0)
                && #[trigger] commit_fresh(pre, p, c2, k2) implies
                exists|y: Key| out.map.map_view().contains_key(y) && y.0@ == commit_pub_bytes(pre, p, c2, k2)
            by {
                lemma_commit_outside(pre, r, snaps, env.adopted@, c as int, k2);
            };
            lemma_map_at_advance(pre, p, snaps, out.map.map_view(), c as int, hi as int, c as int + 1, 0);
        }
    }

    /// Walks `[span.start .. span.end)` of appended context `span.c` inside `commit_lo .. commit_hi`,
    /// calling [`Self::land_cell`] on each cell and preserving every cell outside `[start .. end)`.
    #[verifier::spinoff_prover]
    fn land_range(
        decl: &ContextDecl,
        row: &mut Vec<Cell>,
        env: &CommitEnv<'_>,
        span: CommitRange,
        out: &mut CommitOut,
        group: &mut GroupHeld,
    )
        requires
            env._pre@.state_wf(),
            commit_landing(env._pre@, env._r@),
            0 <= span.c < env._pre@.decls@.len(),
            *decl == env._pre@.decls@[span.c as int],
            decl.kind == Kind::Append,
            env.computation == env._pre@.computation,
            env.b == env._pre@.block_size,
            env.from as int == commit_from(env._pre@, env._pre@.reqs@[env._r@], span.c as int),
            env.kept == env._pre@.reqs@[env._r@].steps@[0].committed_pos,
            env.suppress_publish == (env._pre@.reqs@[env._r@].no_write || !env._pre@.publishing),
            (env.kept as int) < env.rec@.len(),
            span.reserved as int == commit_reserved(env._pre@, env._pre@.reqs@[env._r@], span.c as int),
            env.kept <= span.reserved,
            commit_lo(env._pre@, env._pre@.reqs@[env._r@], span.c as int) <= span.start,
            span.start <= span.end,
            span.end <= commit_hi(env._pre@, env._pre@.reqs@[env._r@], span.c as int),
            commit_hi(env._pre@, env._pre@.reqs@[env._r@], span.c as int) <= env._pre@.num_indices,
            (env._pre@.num_indices as int) * (env.b as int) <= usize::MAX,
            decl.after <= 1,
            decl.by_content ==> decl.after == 0,
            env.rec@ == env._pre@.reqs@[env._r@].steps@[0].record@,
            env.inputs@ == env._pre@.reqs@[env._r@].inputs@,
            env.chain@.len() == (env.rec@.len() as int) / (env.b as int) + 1,
            forall|j: int| 0 <= j < env.chain@.len() ==> (#[trigger] env.chain@[j]).0@ == spec_chain(env._pre@.reqs@[env._r@].salt@, env.rec@, env.inputs@, j as nat, env.b as nat),
            commit_memo_ok(env._pre@, env._r@, span.c as int, env.memo@),
            old(row)@.len() == env._pre@.num_indices,
            forall|k2: int| span.start as int <= k2 < span.end as int ==>
                (#[trigger] old(row)@[k2]) == env._pre@.reqs@[env._r@].tab@[span.c as int]@[k2],
            old(out).map.wf(),
            old(out).inserted.wf(),
            Contexts::group_held_ok(old(group).held, old(group).holders@, env._pre@.reqs@.len() as int, env._pre@.decls@.len() as int, env._pre@.num_indices as int),
            Contexts::group_unheld_ok(old(group).unheld, old(out).map.map_view(), old(group).held.map_view()),
            forall|d2: Key, cell: (int, int, int)|
                #[trigger] has_holder(old(group).holders@, d2, cell) && cell.0 == env._r@ && cell.1 == span.c as int ==>
                0 <= cell.2 < env._pre@.num_indices as int && old(row)@[cell.2] == Cell::Shared(d2),
            forall|kk: int| 0 <= kk < env._pre@.num_indices as int ==>
                match #[trigger] old(row)@[kk] {
                    Cell::Shared(d2) => has_holder(old(group).holders@, d2, (env._r@, span.c as int, kk)),
                    _ => true,
                },
            commit_map_at(env._pre@, env._pre@.reqs@[env._r@], env._snaps@, old(out).map.map_view(), span.c as int, span.start as int),
            commit_inserted(env._pre@, env._pre@.reqs@[env._r@].group as int, old(out).map.map_view(), old(out).inserted.dom_spec()),
        ensures
            final(row)@.len() == old(row)@.len(),
            forall|k2: int| 0 <= k2 < env._pre@.num_indices as int ==> if span.start as int <= k2 < span.end as int {
                commit_cell(env._pre@, env._pre@.reqs@[env._r@], env._snaps@, env.adopted@, span.c as int, k2, #[trigger] final(row)@[k2])
            } else {
                final(row)@[k2] == old(row)@[k2]
            },
            final(out).map.wf(),
            final(out).inserted.wf(),
            Contexts::group_held_ok(final(group).held, final(group).holders@, env._pre@.reqs@.len() as int, env._pre@.decls@.len() as int, env._pre@.num_indices as int),
            Contexts::group_unheld_ok(final(group).unheld, final(out).map.map_view(), final(group).held.map_view()),
            forall|d2: Key, cell: (int, int, int)| (cell.0 != env._r@ || cell.1 != span.c as int) && #[trigger] has_holder(final(group).holders@, d2, cell) ==>
                has_holder(old(group).holders@, d2, cell),
            forall|d2: Key, cell: (int, int, int)| (cell.0 != env._r@ || cell.1 != span.c as int) && #[trigger] has_holder(old(group).holders@, d2, cell) ==>
                has_holder(final(group).holders@, d2, cell),
            forall|d2: Key, cell: (int, int, int)|
                #[trigger] has_holder(final(group).holders@, d2, cell) && cell.0 == env._r@ && cell.1 == span.c as int ==>
                0 <= cell.2 < env._pre@.num_indices as int && final(row)@[cell.2] == Cell::Shared(d2),
            forall|kk: int| 0 <= kk < env._pre@.num_indices as int ==>
                match #[trigger] final(row)@[kk] {
                    Cell::Shared(d2) => has_holder(final(group).holders@, d2, (env._r@, span.c as int, kk)),
                    _ => true,
                },
            commit_map_at(env._pre@, env._pre@.reqs@[env._r@], env._snaps@, final(out).map.map_view(), span.c as int, span.end as int),
            commit_inserted(env._pre@, env._pre@.reqs@[env._r@].group as int, final(out).map.map_view(), final(out).inserted.dom_spec()),
    {
        hide(crate::collections::seqs_to_map);
        hide(spec_chain);
        hide(spec_chain_root);
        hide(spec_final);
        let c = span.c;
        let start = span.start;
        let end = span.end;
        let reserved = span.reserved;
        let ghost pre = env._pre@;
        let ghost r = env._r@;
        let ghost snaps = env._snaps@;
        let ghost p = pre.reqs@[r];
        let ghost h0 = group.holders@;
        let ghost row0 = row@;
        let ghost ni = pre.num_indices as int;
        let mut k: usize = start;
        while k < end
            invariant
                pre == env._pre@,
                r == env._r@,
                snaps == env._snaps@,
                pre.state_wf(),
                commit_landing(pre, r),
                p == pre.reqs@[r],
                0 <= c < pre.decls@.len(),
                *decl == pre.decls@[c as int],
                decl.kind == Kind::Append,
                env.computation == pre.computation,
                env.b == pre.block_size,
                ni == pre.num_indices as int,
                env.kept == p.steps@[0].committed_pos,
                env.from as int == commit_from(pre, p, c as int),
                env.suppress_publish == (p.no_write || !pre.publishing),
                (env.kept as int) < env.rec@.len(),
                reserved as int == commit_reserved(pre, p, c as int),
                env.kept <= reserved,
                commit_lo(pre, p, c as int) <= start,
                start <= k <= end,
                end <= commit_hi(pre, p, c as int),
                commit_hi(pre, p, c as int) <= ni,
                (ni as int) * (env.b as int) <= usize::MAX,
                decl.after <= 1,
                decl.by_content ==> decl.after == 0,
                env.rec@ == p.steps@[0].record@,
                env.inputs@ == p.inputs@,
                env.chain@.len() == (env.rec@.len() as int) / (env.b as int) + 1,
                forall|j: int| 0 <= j < env.chain@.len() ==> (#[trigger] env.chain@[j]).0@ == spec_chain(p.salt@, env.rec@, env.inputs@, j as nat, env.b as nat),
                commit_memo_ok(pre, r, c as int, env.memo@),
                row@.len() == ni,
                row0.len() == ni,
                forall|k2: int| start as int <= k2 < end as int ==> row0[k2] == p.tab@[c as int]@[k2],
                forall|k2: int| 0 <= k2 < ni ==> if start as int <= k2 < k as int {
                    commit_cell(pre, p, snaps, env.adopted@, c as int, k2, #[trigger] row@[k2])
                } else {
                    row@[k2] == row0[k2]
                },
                out.map.wf(),
                Contexts::group_held_ok(group.held, group.holders@, pre.reqs@.len() as int, pre.decls@.len() as int, ni),
                Contexts::group_unheld_ok(group.unheld, out.map.map_view(), group.held.map_view()),
                forall|d2: Key, cell: (int, int, int)| (cell.0 != r || cell.1 != c as int) && #[trigger] has_holder(group.holders@, d2, cell) ==>
                    has_holder(h0, d2, cell),
                forall|d2: Key, cell: (int, int, int)| (cell.0 != r || cell.1 != c as int) && #[trigger] has_holder(h0, d2, cell) ==>
                    has_holder(group.holders@, d2, cell),
                forall|d2: Key, cell: (int, int, int)|
                    #[trigger] has_holder(group.holders@, d2, cell) && cell.0 == r && cell.1 == c as int ==>
                    0 <= cell.2 < ni && row@[cell.2] == Cell::Shared(d2),
                forall|kk: int| 0 <= kk < ni ==>
                    match #[trigger] row@[kk] {
                        Cell::Shared(d2) => has_holder(group.holders@, d2, (r, c as int, kk)),
                        _ => true,
                    },
                commit_map_at(pre, p, snaps, out.map.map_view(), c as int, k as int),
                out.inserted.wf(),
                commit_inserted(pre, p.group as int, out.map.map_view(), out.inserted.dom_spec()),
            decreases end - k,
        {
            Self::land_cell(decl, row, env, CommitCellPos { c, k, reserved }, out, group);
            k = k + 1;
        }
    }

    /// One step of `land_row`'s walk: lands cell `pos.k` of appended context `pos.c`, with
    /// `commit_lo <= pos.k < commit_hi`. An own block past what the steps in flight reserve, or
    /// out of the window, is dropped; one the kept positions newly fill goes to the pool
    /// (`land_filled`); a shared block the window passed is released; any other cell stays.
    /// Only cell `pos.k` of the row and the holders of `(r, c, k)` change.
    #[verifier::spinoff_prover]
    fn land_cell(
        decl: &ContextDecl,
        row: &mut Vec<Cell>,
        env: &CommitEnv<'_>,
        pos: CommitCellPos,
        out: &mut CommitOut,
        group: &mut GroupHeld,
    )
        requires
            env._pre@.state_wf(),
            commit_landing(env._pre@, env._r@),
            0 <= pos.c < env._pre@.decls@.len(),
            *decl == env._pre@.decls@[pos.c as int],
            decl.kind == Kind::Append,
            env.computation == env._pre@.computation,
            env.b == env._pre@.block_size,
            env.from as int == commit_from(env._pre@, env._pre@.reqs@[env._r@], pos.c as int),
            env.kept == env._pre@.reqs@[env._r@].steps@[0].committed_pos,
            env.suppress_publish == (env._pre@.reqs@[env._r@].no_write || !env._pre@.publishing),
            (env.kept as int) < env.rec@.len(),
            pos.reserved as int == commit_reserved(env._pre@, env._pre@.reqs@[env._r@], pos.c as int),
            env.kept <= pos.reserved,
            commit_lo(env._pre@, env._pre@.reqs@[env._r@], pos.c as int) <= pos.k < commit_hi(env._pre@, env._pre@.reqs@[env._r@], pos.c as int),
            commit_hi(env._pre@, env._pre@.reqs@[env._r@], pos.c as int) <= env._pre@.num_indices,
            (env._pre@.num_indices as int) * (env.b as int) <= usize::MAX,
            decl.after <= 1,
            decl.by_content ==> decl.after == 0,
            env.rec@ == env._pre@.reqs@[env._r@].steps@[0].record@,
            env.inputs@ == env._pre@.reqs@[env._r@].inputs@,
            env.chain@.len() == (env.rec@.len() as int) / (env.b as int) + 1,
            forall|j: int| 0 <= j < env.chain@.len() ==> (#[trigger] env.chain@[j]).0@ == spec_chain(env._pre@.reqs@[env._r@].salt@, env.rec@, env.inputs@, j as nat, env.b as nat),
            commit_memo_ok(env._pre@, env._r@, pos.c as int, env.memo@),
            old(row)@.len() == env._pre@.num_indices,
            old(row)@[pos.k as int] == env._pre@.reqs@[env._r@].tab@[pos.c as int]@[pos.k as int],
            old(out).map.wf(),
            old(out).inserted.wf(),
            Contexts::group_held_ok(old(group).held, old(group).holders@, env._pre@.reqs@.len() as int, env._pre@.decls@.len() as int, env._pre@.num_indices as int),
            Contexts::group_unheld_ok(old(group).unheld, old(out).map.map_view(), old(group).held.map_view()),
            forall|d2: Key, cell: (int, int, int)|
                #[trigger] has_holder(old(group).holders@, d2, cell) && cell.0 == env._r@ && cell.1 == pos.c as int ==>
                0 <= cell.2 < env._pre@.num_indices as int && old(row)@[cell.2] == Cell::Shared(d2),
            forall|kk: int| 0 <= kk < env._pre@.num_indices as int ==>
                match #[trigger] old(row)@[kk] {
                    Cell::Shared(d2) => has_holder(old(group).holders@, d2, (env._r@, pos.c as int, kk)),
                    _ => true,
                },
            commit_map_at(env._pre@, env._pre@.reqs@[env._r@], env._snaps@, old(out).map.map_view(), pos.c as int, pos.k as int),
            commit_inserted(env._pre@, env._pre@.reqs@[env._r@].group as int, old(out).map.map_view(), old(out).inserted.dom_spec()),
        ensures
            final(row)@.len() == old(row)@.len(),
            forall|k2: int| 0 <= k2 < old(row)@.len() && k2 != pos.k ==> #[trigger] final(row)@[k2] == old(row)@[k2],
            commit_cell(env._pre@, env._pre@.reqs@[env._r@], env._snaps@, env.adopted@, pos.c as int, pos.k as int, final(row)@[pos.k as int]),
            final(out).map.wf(),
            final(out).inserted.wf(),
            Contexts::group_held_ok(final(group).held, final(group).holders@, env._pre@.reqs@.len() as int, env._pre@.decls@.len() as int, env._pre@.num_indices as int),
            Contexts::group_unheld_ok(final(group).unheld, final(out).map.map_view(), final(group).held.map_view()),
            forall|d2: Key, cell: (int, int, int)| (cell.0 != env._r@ || cell.1 != pos.c as int) && #[trigger] has_holder(final(group).holders@, d2, cell) ==>
                has_holder(old(group).holders@, d2, cell),
            forall|d2: Key, cell: (int, int, int)| (cell.0 != env._r@ || cell.1 != pos.c as int) && #[trigger] has_holder(old(group).holders@, d2, cell) ==>
                has_holder(final(group).holders@, d2, cell),
            forall|d2: Key, cell: (int, int, int)|
                #[trigger] has_holder(final(group).holders@, d2, cell) && cell.0 == env._r@ && cell.1 == pos.c as int ==>
                0 <= cell.2 < env._pre@.num_indices as int && final(row)@[cell.2] == Cell::Shared(d2),
            forall|kk: int| 0 <= kk < env._pre@.num_indices as int ==>
                match #[trigger] final(row)@[kk] {
                    Cell::Shared(d2) => has_holder(final(group).holders@, d2, (env._r@, pos.c as int, kk)),
                    _ => true,
                },
            commit_map_at(env._pre@, env._pre@.reqs@[env._r@], env._snaps@, final(out).map.map_view(), pos.c as int, pos.k as int + 1),
            commit_inserted(env._pre@, env._pre@.reqs@[env._r@].group as int, final(out).map.map_view(), final(out).inserted.dom_spec()),
    {
        hide(crate::collections::seqs_to_map);
        hide(spec_chain);
        let c = pos.c;
        let k = pos.k;
        let reserved = pos.reserved;
        let b = env.b;
        let from = env.from;
        let kept = env.kept;
        let suppress_publish = env.suppress_publish;
        let ghost pre = env._pre@;
        let ghost r = env._r@;
        let ghost snaps = env._snaps@;
        let ghost p = pre.reqs@[r];
        let ghost bi = b as int;
        let ghost ni = pre.num_indices as int;
        proof {
            lemma_landing(pre, r);
            assert(pre.decl_ok(pre.decls@[c as int]));
        }
        let w = decl.window;
        proof {
            assert(((k + 1) as int) * bi <= ni * bi) by (nonlinear_arith)
                requires (k as int) < ni, bi >= 1;
            assert((k as int) * bi + bi == ((k + 1) as int) * bi) by (nonlinear_arith);
        }
        let ghost m0 = out.map.map_view();
        // Whether the window passed block `k` (`commit_passed`), without overflow.
        let passed = w > 0 && w <= kept && (k + 1) * b <= kept - w;
        proof {
            assert(passed == commit_passed(pre, p, c as int, k as int));
        }
        let cell = row[k];
        match cell {
            Cell::Own => {
                if k * b >= reserved || passed {
                    // Dropped: past what the steps in flight reserve, or out of the window.
                    row.set(k, Cell::Empty);
                    out.released.push((c, k));
                    proof {
                        assert(!commit_full(pre, p, c as int, k as int));
                        lemma_map_at_advance(pre, p, snaps, m0, c as int, k as int, c as int, k as int + 1);
                    }
                } else if !suppress_publish && (k + 1) * b > from && (k + 1) * b <= kept {
                    // Filled by the kept positions and not handed the pool yet (newly filled, or
                    // kept private by a commit while publication was suspended): handed the
                    // pool under its key over `r2` (`land_filled`). A block below `from` is a
                    // duplicate an earlier commit handed the pool already, and a request that
                    // writes nothing keeps its filled blocks as its own.
                    proof {
                        assert(commit_full(pre, p, c as int, k as int));
                        assert((k + 1) * b + decl.after <= env.rec@.len());
                    }
                    let filled = Self::land_filled(decl, c, k, env, out);
                    proof {
                        lemma_group_unheld_same_named(
                            group.unheld,
                            m0,
                            out.map.map_view(),
                            group.held.map_view(),
                        );
                    }
                    row.set(k, filled);
                    if let Cell::Shared(d) = filled {
                        inc_held_cell(
                            group,
                            &out.map,
                            d,
                            Ghost((r, c as int, k as int)),
                            Ghost((pre.reqs@.len() as int, pre.decls@.len() as int, ni)),
                        );
                    }
                } else {
                    // Still reserved and not filled, filled by an earlier commit (a
                    // duplicate), or filled while publication is suppressed: it stays
                    // private. Newly filled suppressed blocks are sealed privately so
                    // pre-copy follow and in-place take can read their finalized bytes
                    // without polluting the shared prefix cache.
                    if suppress_publish && (k + 1) * b > env.n && (k + 1) * b <= kept {
                        out.sealed.push((c, k));
                    }
                    proof {
                        assert(!commit_full(pre, p, c as int, k as int));
                        lemma_map_at_advance(pre, p, snaps, m0, c as int, k as int, c as int, k as int + 1);
                    }
                }
            },
            Cell::Shared(d) => {
                if passed {
                    // Out of the window: the request no longer holds the shared block.
                    row.set(k, Cell::Empty);
                    dec_held_cell(
                        group,
                        &out.map,
                        d,
                        Ghost((r, c as int, k as int)),
                        Ghost((pre.reqs@.len() as int, pre.decls@.len() as int, ni)),
                    );
                    out.released.push((c, k));
                }
                proof {
                    lemma_map_at_advance(pre, p, snaps, m0, c as int, k as int, c as int, k as int + 1);
                }
            },
            Cell::Empty => {
                proof {
                    lemma_map_at_advance(pre, p, snaps, m0, c as int, k as int, c as int, k as int + 1);
                }
            },
        }
        proof {
            assert(commit_cell(pre, p, snaps, env.adopted@, c as int, k as int, row@[k as int]));
        }
    }

    /// Block `k` of appended context `c`, which the kept positions newly fill (`commit_full`),
    /// goes to the pool under its key over `r2` (`published`). When the group's catalogue lacks
    /// the key, the block is published: the catalogue gains it and the cell becomes the shared
    /// block. When the group held the key before the commit, the block is a duplicate: it stays
    /// the request's own (`Own`). When an earlier block of this commit was published under the
    /// same key, this one is published with it. Returns the cell's new value.
    #[verifier::spinoff_prover]
    fn land_filled(
        decl: &ContextDecl,
        c: usize,
        k: usize,
        env: &CommitEnv<'_>,
        out: &mut CommitOut,
    ) -> (cell: Cell)
        requires
            env._pre@.state_wf(),
            commit_landing(env._pre@, env._r@),
            0 <= c < env._pre@.decls@.len(),
            0 <= k < env._pre@.num_indices,
            *decl == env._pre@.decls@[c as int],
            decl.kind == Kind::Append,
            commit_full(env._pre@, env._pre@.reqs@[env._r@], c as int, k as int),
            env.computation == env._pre@.computation,
            env.b == env._pre@.block_size,
            (k + 1) * env.b + decl.after <= env.rec@.len(),
            env.rec@ == env._pre@.reqs@[env._r@].steps@[0].record@,
            env.inputs@ == env._pre@.reqs@[env._r@].inputs@,
            env.chain@.len() == (env.rec@.len() as int) / (env.b as int) + 1,
            forall|j: int| 0 <= j < env.chain@.len() ==> (#[trigger] env.chain@[j]).0@ == spec_chain(env._pre@.reqs@[env._r@].salt@, env.rec@, env.inputs@, j as nat, env.b as nat),
            commit_memo_ok(env._pre@, env._r@, c as int, env.memo@),
            old(out).map.wf(),
            old(out).inserted.wf(),
            commit_map_at(env._pre@, env._pre@.reqs@[env._r@], env._snaps@, old(out).map.map_view(), c as int, k as int),
            commit_inserted(env._pre@, env._pre@.reqs@[env._r@].group as int, old(out).map.map_view(), old(out).inserted.dom_spec()),
        ensures
            final(out).map.wf(),
            final(out).inserted.wf(),
            forall|x: Key| #[trigger] Contexts::named_at(final(out).map.map_view(), x)
                == Contexts::named_at(old(out).map.map_view(), x),
            commit_map_at(env._pre@, env._pre@.reqs@[env._r@], env._snaps@, final(out).map.map_view(), c as int, k as int + 1),
            commit_inserted(env._pre@, env._pre@.reqs@[env._r@].group as int, final(out).map.map_view(), final(out).inserted.dom_spec()),
            commit_cell(env._pre@, env._pre@.reqs@[env._r@], env._snaps@, env.adopted@, c as int, k as int, cell),
    {
        // The invariant's request and catalogue clauses are carried to the lemmas, not read here.
        hide(Contexts::req_inv);
        hide(Contexts::shared_inv);
        let computation = env.computation;
        let b = env.b;
        let ghost pre = env._pre@;
        let ghost r = env._r@;
        let ghost snaps = env._snaps@;
        let ghost p = pre.reqs@[r];
        proof {
            reveal(commit_inserted);
            reveal(commit_kept_dup);
            lemma_landing(pre, r);
            let bi = b as int;
            assert(pre.decl_ok(pre.decls@[c as int]));
            assert(!commit_snap(pre, p, snaps, c as int));
            assert((k as int) * bi < (k as int + 1) * bi) by (nonlinear_arith)
                requires bi >= 1;
            assert(commit_kept(p) <= commit_reserved(pre, p, c as int));
            assert(!commit_dropped(pre, p, c as int, k as int));
            assert(!commit_unheld(pre, p, c as int, k as int));
        }
        let ghost m0 = out.map.map_view();
        let d = if k < env.memo.len() {
            proof {
                reveal(commit_memo_ok);
                assert((k as int + 1) * (b as int) + (decl.after as int) <= p.rec@.len()) by (nonlinear_arith)
                    requires
                        0 <= k,
                        (k as int) < env.memo@.len(),
                        b >= 1,
                        env.memo@.len() * (b as int) + (decl.after as int) <= p.rec@.len();
                assert(env.rec@.subrange(0, p.rec@.len() as int) =~= p.rec@);
                lemma_block_digest_extend(
                    computation,
                    c as nat,
                    decl.by_content,
                    decl.after as nat,
                    p.salt@,
                    p.rec@,
                    env.rec@,
                    p.inputs@,
                    k as int,
                    b as nat,
                );
            }
            env.memo[k]
        } else {
            let rec_chain = keys::RecordChain {
                tokens: env.rec.as_slice(),
                inputs: env.inputs.as_slice(),
                chain: env.chain,
                _salt: Ghost(p.salt@),
            };
            keys::block_digest(
                keys::DigestScope { computation, ctx: c, block_size: b },
                decl.by_content,
                decl.after,
                &rec_chain,
                k,
            )
        };
        let ghost key = block_key_spec(pre.computation, c as nat, decl.by_content, decl.after as nat, env.rec@, k as int, b as int);
        let form = if decl.by_content { KeyForm::Content } else { KeyForm::Prefix };
        let block_key = BlockKey { computation, ctx: c, form, digest: d, tokens: Ghost(key.tokens) };
        let known = out.map.contains_key(&d);
        if known && !out.inserted.contains_key(&d) {
            // A duplicate: the group held the key before the commit. When the pool already holds
            // the group's shared block in place at `(c, k)` (`is_adopted`), the cell becomes
            // `Cell::Shared(d)` so `Contexts` counts this request as a holder; otherwise it stays
            // the request's own private copy (`Cell::Own`).
            out.published.push((c, k, block_key));
            let adopted_cell = is_adopted(env.adopted, c, k);
            proof {
                assert(m0.contains_key(d));
                assert(pre.has(p.group as int, d));
                assert(commit_dup(pre, p, c as int, k as int));
                lemma_map_at_advance(pre, p, snaps, m0, c as int, k as int, c as int, k as int + 1);
            }
            if adopted_cell {
                Cell::Shared(d)
            } else {
                Cell::Own
            }
        } else if known {
            // An earlier block of this commit was published under the same key: this one is
            // published with it.
            out.published.push((c, k, block_key));
            proof {
                assert(m0.contains_key(d));
                assert(!pre.has(p.group as int, d));
                assert forall|y: Key| y.0@ == d.0@ implies !#[trigger] pre.has(p.group as int, y) by {
                    lemma_key_ext(y, d);
                };
                assert(commit_fresh(pre, p, c as int, k as int));
                lemma_map_at_advance(pre, p, snaps, m0, c as int, k as int, c as int, k as int + 1);
            }
            Cell::Shared(d)
        } else {
            let entry = Shared {
                computation,
                ctx: c,
                form,
                id: None,
                fenced: false,
                tokens: Ghost(key.tokens),
                val: Ghost(p.pval@[c as int][k as int]),
            };
            proof {
                lemma_map_at_absent(pre, p, snaps, m0, c as int, k as int, d);
                assert(commit_fresh(pre, p, c as int, k as int));
                assert(commit_fresh_entry(pre, p, c as int, k as int, entry));
                lemma_map_at_publish(pre, p, snaps, m0, c as int, k as int, d, entry);
            }
            let ghost ins0 = out.inserted.dom_spec();
            let _ = out.map.insert(d, entry);
            let _ = out.inserted.insert(d, ());
            proof {
                assert(out.inserted.dom_spec() =~= ins0.insert(d)) by {
                    reveal(crate::collections::seqs_to_map);
                };
                lemma_inserted_push(pre, p.group as int, m0, ins0, d, entry);
            }
            out.published.push((c, k, block_key));
            Cell::Shared(d)
        }
    }

    /// Overwritten context `c` takes its snapshot at `boundary`: the cell of the block ending
    /// there maps the shared block of the snapshot's key, published when the group lacks it, and
    /// every other cell of the context is released (`commit_cell`). The request never reads a
    /// snapshot it holds: a forward continues from its live value, and an admission's restore
    /// copied the mapped snapshot into it before the step that lands ran. Releasing the older
    /// snapshots keeps what a request holds of the context to its live value and one snapshot,
    /// whatever the length of its record, while the snapshots stay in the group's catalogue.
    #[verifier::spinoff_prover]
    fn land_snapshot(
        c: usize,
        prev_snap: Option<usize>,
        boundary: usize,
        row: &mut Vec<Cell>,
        env: &CommitEnv<'_>,
        out: &mut CommitOut,
        group: &mut GroupHeld,
    ) -> (new_snap: usize)
        requires
            env._pre@.state_wf(),
            commit_landing(env._pre@, env._r@),
            0 <= c < env._pre@.decls@.len(),
            commit_snap(env._pre@, env._pre@.reqs@[env._r@], env._snaps@, c as int),
            env.computation == env._pre@.computation,
            env.b == env._pre@.block_size,
            boundary as int == commit_boundary(env._pre@, env._pre@.reqs@[env._r@]),
            old(row)@ == env._pre@.reqs@[env._r@].tab@[c as int]@,
            row_snap_slot_ok(old(row)@, prev_snap, env._pre@.num_indices as int),
            env.rec@ == env._pre@.reqs@[env._r@].steps@[0].record@,
            env.inputs@ == env._pre@.reqs@[env._r@].inputs@,
            env.chain@.len() == (env.rec@.len() as int) / (env.b as int) + 1,
            forall|j: int| 0 <= j < env.chain@.len() ==> (#[trigger] env.chain@[j]).0@ == spec_chain(env._pre@.reqs@[env._r@].salt@, env.rec@, env.inputs@, j as nat, env.b as nat),
            old(out).map.wf(),
            old(out).inserted.wf(),
            Contexts::group_held_ok(old(group).held, old(group).holders@, env._pre@.reqs@.len() as int, env._pre@.decls@.len() as int, env._pre@.num_indices as int),
            Contexts::group_unheld_ok(old(group).unheld, old(out).map.map_view(), old(group).held.map_view()),
            forall|d2: Key, cell: (int, int, int)|
                #[trigger] has_holder(old(group).holders@, d2, cell) && cell.0 == env._r@ && cell.1 == c as int ==>
                0 <= cell.2 < env._pre@.num_indices as int && old(row)@[cell.2] == Cell::Shared(d2),
            forall|kk: int| 0 <= kk < env._pre@.num_indices as int ==>
                match #[trigger] old(row)@[kk] {
                    Cell::Shared(d2) => has_holder(old(group).holders@, d2, (env._r@, c as int, kk)),
                    _ => true,
                },
            commit_map_at(env._pre@, env._pre@.reqs@[env._r@], env._snaps@, old(out).map.map_view(), c as int, 0),
            commit_inserted(env._pre@, env._pre@.reqs@[env._r@].group as int, old(out).map.map_view(), old(out).inserted.dom_spec()),
        ensures
            final(out).map.wf(),
            final(out).inserted.wf(),
            Contexts::group_held_ok(final(group).held, final(group).holders@, env._pre@.reqs@.len() as int, env._pre@.decls@.len() as int, env._pre@.num_indices as int),
            Contexts::group_unheld_ok(final(group).unheld, final(out).map.map_view(), final(group).held.map_view()),
            forall|d2: Key, cell: (int, int, int)| (cell.0 != env._r@ || cell.1 != c as int) && #[trigger] has_holder(final(group).holders@, d2, cell) ==>
                has_holder(old(group).holders@, d2, cell),
            forall|d2: Key, cell: (int, int, int)| (cell.0 != env._r@ || cell.1 != c as int) && #[trigger] has_holder(old(group).holders@, d2, cell) ==>
                has_holder(final(group).holders@, d2, cell),
            forall|d2: Key, cell: (int, int, int)|
                #[trigger] has_holder(final(group).holders@, d2, cell) && cell.0 == env._r@ && cell.1 == c as int ==>
                0 <= cell.2 < env._pre@.num_indices as int && final(row)@[cell.2] == Cell::Shared(d2),
            forall|kk: int| 0 <= kk < env._pre@.num_indices as int ==>
                match #[trigger] final(row)@[kk] {
                    Cell::Shared(d2) => has_holder(final(group).holders@, d2, (env._r@, c as int, kk)),
                    _ => true,
                },
            commit_map_at(env._pre@, env._pre@.reqs@[env._r@], env._snaps@, final(out).map.map_view(), c as int + 1, 0),
            commit_inserted(env._pre@, env._pre@.reqs@[env._r@].group as int, final(out).map.map_view(), final(out).inserted.dom_spec()),
            final(row)@.len() == env._pre@.num_indices,
            forall|k: int| 0 <= k < env._pre@.num_indices as int ==>
                commit_cell(env._pre@, env._pre@.reqs@[env._r@], env._snaps@, env.adopted@, c as int, k, #[trigger] final(row)@[k]),
            row_snap_slot_ok(final(row)@, Some(new_snap), env._pre@.num_indices as int),
    {
        hide(crate::collections::seqs_to_map);
        hide(spec_chain);
        let computation = env.computation;
        let b = env.b;
        let ghost pre = env._pre@;
        let ghost r = env._r@;
        let ghost snaps = env._snaps@;
        let ghost rec = env.rec@;
        let ghost inputs = env.inputs@;
        let ghost p = pre.reqs@[r];
        let ghost h0 = group.holders@;
        proof {
            reveal(row_snap_slot_ok);
            lemma_landing(pre, r);
        }
        let ghost bi = b as int;
        let ghost m = p.steps@[0].committed_pos as int;
        let ghost ni = pre.num_indices as int;
        let ghost q = m / bi;
        proof {
            // The boundary is a positive multiple `q * b` within the committed positions.
            lemma_div_floor(m, bi);
            assert(boundary as int == q * bi);
            lemma_block_slot_roundtrip(q, 0, bi);
            assert((boundary as int) / bi == q);
            assert(q >= 1) by (nonlinear_arith)
                requires bi >= 1, q * bi > 0, q >= 0;
            assert(m <= pre.max_len as int);
            assert(q <= ni) by (nonlinear_arith)
                requires bi >= 1, q * bi <= m, m <= pre.max_len as int, pre.max_len as int <= ni * bi;
        }
        let idx = boundary / b - 1;
        proof {
            assert(((idx + 1) as int) * bi == boundary as int);
        }

        let d = keys::snap_digest(
            keys::DigestScope { computation, ctx: c, block_size: b },
            env.chain,
            boundary,
            Ghost((pre.reqs@[r].salt@, rec, inputs)),
        );
        let ghost m0 = out.map.map_view();
        let ghost tokens = rec.subrange(0, boundary as int);
        proof {
            assert(m0.contains_key(d) == out.map.dom_spec().contains(d)) by {
                reveal(crate::collections::seqs_to_map);
            };
        }
        if out.map.contains_key(&d) {
            // The group holds the snapshot's key: the cell names the group's block, and the
            // request's own checkpoint there goes to the pool under the key all the same, which
            // keeps whichever copy it still holds.
            let snap_key = BlockKey { computation, ctx: c, form: KeyForm::Snapshot, digest: d, tokens: Ghost(tokens) };
            out.published.push((c, idx, snap_key));
            proof {
                assert(m0.contains_key(d));
                lemma_map_at_advance(pre, p, snaps, m0, c as int, 0, c as int + 1, 0);
            }
        } else {
            let entry = Shared {
                computation,
                ctx: c,
                form: KeyForm::Snapshot,
                id: None,
                fenced: false,
                tokens: Ghost(tokens),
                val: Ghost(live_val_seq(b as nat, state_at(computation, c as nat, rec, boundary as int))),
            };
            proof {
                lemma_map_at_absent(pre, p, snaps, m0, c as int, 0, d);
                assert(commit_new_snap(pre, p, snaps, c as int));
                assert(commit_snap_entry(pre, p, c as int, entry));
                lemma_map_at_snapshot(pre, p, snaps, m0, c as int, d, entry);
            }
            let ghost ins0 = out.inserted.dom_spec();
            let _ = out.map.insert(d, entry);
            let _ = out.inserted.insert(d, ());
            proof {
                assert(out.inserted.dom_spec() =~= ins0.insert(d)) by {
                    reveal(crate::collections::seqs_to_map);
                };
                lemma_inserted_push(pre, p.group as int, m0, ins0, d, entry);
                lemma_group_unheld_insert_unnamed(
                    group.unheld,
                    m0,
                    out.map.map_view(),
                    group.held.map_view(),
                    d,
                    entry,
                );
            }
            let snap_key = BlockKey { computation, ctx: c, form: KeyForm::Snapshot, digest: d, tokens: Ghost(tokens) };
            out.published.push((c, idx, snap_key));
        }

        // Release the at-most-one previous snapshot cell in O(1) (`snap_slot_inv`): every other
        // cell is already proved `Cell::Empty`, avoiding an O(num_indices) scan per commit.
        let ghost old_row = row@;
        if let Some(prev) = prev_snap {
            if prev < row.len() && prev != idx {
                let cell = row[prev];
                if !matches!(cell, Cell::Empty) {
                    row.set(prev, Cell::Empty);
                    if let Cell::Shared(old_d) = cell {
                        dec_held_cell(
                            group,
                            &out.map,
                            old_d,
                            Ghost((r, c as int, prev as int)),
                            Ghost((pre.reqs@.len() as int, pre.decls@.len() as int, ni)),
                        );
                    }
                    out.released.push((c, prev));
                }
            }
        }
        proof {
            assert forall|k2: int| 0 <= k2 < ni && k2 != idx as int implies #[trigger] row@[k2] == Cell::Empty by {
                if old_row[k2] != Cell::Empty {
                    assert(prev_snap == Some(k2 as usize));
                }
            };
        }
        if let Cell::Shared(old_d) = row[idx] {
            dec_held_cell(
                group,
                &out.map,
                old_d,
                Ghost((r, c as int, idx as int)),
                Ghost((pre.reqs@.len() as int, pre.decls@.len() as int, ni)),
            );
        }
        proof {
            assert forall|d2: Key| !#[trigger] has_holder(group.holders@, d2, (r, c as int, idx as int)) by {
                if has_holder(group.holders@, d2, (r, c as int, idx as int)) {
                    assert(row@[idx as int] == Cell::Shared(d2));
                }
            };
        }
        row.set(idx, Cell::Shared(d));
        inc_held_cell(
            group,
            &out.map,
            d,
            Ghost((r, c as int, idx as int)),
            Ghost((pre.reqs@.len() as int, pre.decls@.len() as int, ni)),
        );
        proof {
            assert forall|k: int| 0 <= k < ni implies commit_cell(pre, p, snaps, env.adopted@, c as int, k, #[trigger] row@[k]) by {
                if k == idx as int {
                    assert(row@[k] == Cell::Shared(d));
                } else {
                    // Only the block ending at the boundary takes the snapshot.
                    assert((k + 1) * bi != boundary as int) by (nonlinear_arith)
                        requires k != idx as int, ((idx + 1) as int) * bi == boundary as int, bi >= 1;
                    assert(row@[k] == Cell::Empty);
                }
            };
        }
        idx
    }
}

} // verus!

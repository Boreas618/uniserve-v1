//! A step lands: `Commit`.
//!
//! The oldest step of a running request (`steps[0]`, forwarded) lands: the request's record
//! becomes the record the step left, its committed positions become the step's, and every cell
//! the landing can change is walked once, from the committed positions less the window (below
//! them every cell is shared or empty: `req_inv`, Filled and Windowed) to the end of the old
//! reservation. A private block the kept positions newly fill is published under its key; one
//! whose key the group's catalogue holds already (a duplicate) is handed the pool under that key
//! all the same and stays the request's own. A block the window passed is dropped, a private
//! block past what the steps still in flight reserve is released, and each listed overwritten
//! context takes a snapshot at the block boundary the step crossed, releasing the snapshot it
//! held before: a request holds at most one snapshot of each overwritten context.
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

use crate::collections::{DenseMap, TableKey};
use crate::key::Key;

use super::keys;
#[cfg(verus_keep_ghost)]
use super::keys::*;
use super::safety::{dec_held_cell, inc_held_cell};
#[cfg(verus_keep_ghost)]
use super::safety::{
    has_holder, lemma_held_inv_frame, lemma_held_inv_same_reqs, lemma_id_index_frame,
    lemma_snap_digest_extend, lemma_tier_ever,
};
#[cfg(verus_keep_ghost)]
use super::spec::*;
use super::types::*;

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
/// below it lies within the committed positions less the window: under Filled and Windowed
/// it is shared (and stays, the window not passing it) or empty.
pub open(crate) spec fn commit_lo(pre: Contexts, p: Request, c: int) -> int {
    let w = pre.decls@[c].window as int;
    let n = p.n as int;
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
pub open(crate) spec fn commit_inserted(pre: Contexts, g: int, map: Map<Key, Shared>, inserted: Seq<Key>) -> bool {
    &&& forall|x: Key| #[trigger] map.contains_key(x) <==> (pre.has(g, x) || inserted.contains(x))
    &&& forall|x: Key| #[trigger] inserted.contains(x) ==> !pre.has(g, x)
}

/// Inserting a key the group did not hold, and recording it as inserted, keeps
/// `commit_inserted`.
proof fn lemma_inserted_push(pre: Contexts, g: int, m0: Map<Key, Shared>, ins0: Seq<Key>, d: Key, e: Shared)
    requires
        commit_inserted(pre, g, m0, ins0),
        !m0.contains_key(d),
    ensures
        commit_inserted(pre, g, m0.insert(d, e), ins0.push(d)),
{
    reveal(commit_inserted);
    let ins1 = ins0.push(d);
    assert(ins1[ins0.len() as int] == d);
    assert forall|x: Key| ins0.contains(x) implies #[trigger] ins1.contains(x) by {
        let j = choose|j: int| 0 <= j < ins0.len() && ins0[j] == x;
        assert(ins1[j] == x);
    };
    assert forall|x: Key| #[trigger] ins1.contains(x) && x != d implies ins0.contains(x) by {
        let j = choose|j: int| 0 <= j < ins1.len() && ins1[j] == x;
        assert(j < ins0.len());
        assert(ins0[j] == x);
    };
}

/// Whether `keys` holds `d`.
fn holds_key(keys: &Vec<Key>, d: &Key) -> (res: bool)
    ensures
        res <==> keys@.contains(*d),
{
    let n = keys.len();
    let mut i: usize = 0;
    while i < n
        invariant
            i <= n,
            n == keys@.len(),
            forall|j: int| 0 <= j < i ==> keys@[j] != *d,
        decreases n - i,
    {
        if keys[i].key_eq(d) {
            return true;
        }
        i = i + 1;
    }
    false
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
pub open(crate) spec fn commit_landed(pre: Contexts, post: Contexts, r: int, snaps: Seq<usize>) -> bool {
    let p = pre.reqs@[r];
    let q = post.reqs@[r];
    let s = p.steps@[0];
    let r2 = s.record@;
    let m = s.committed_pos as int;
    let b = pre.block_size as nat;
    let nc = pre.decls@.len() as int;
    let ni = pre.num_indices as int;
    &&& spec_same_config(pre, post)
    &&& post.ver == pre.ver
    &&& spec_others_same(pre, post, r)
    &&& spec_shared_same_except(pre, post, p.group as int)
    &&& commit_map_at(pre, p, snaps, post.shared@[p.group as int].map_view(), nc, 0)
    &&& post.ever@ == add_prefixes(pre.ever@, r2, (m + 1) as nat)
    &&& post.pubs@ == commit_pubs(pre, p, snaps)
    &&& q.rec@ == r2
    &&& q.inputs@ == p.inputs@
    &&& q.salt@ == p.salt@
    &&& q.no_write == p.no_write
    &&& q.group == p.group
    &&& spec_chain_ok(q, b)
    &&& spec_req_shape(q, nc, ni, b)
    &&& if r2.len() >= pre.max_len as int {
        &&& q.state == RequestState::Done
        &&& q.n == 0
        &&& q.steps@.len() == 0
        &&& spec_cells_released(q, b)
    } else {
        &&& q.state == RequestState::Running
        &&& q.n as int == m
        &&& q.steps@ == commit_rest(p)
        &&& q.live@ == p.live@
        &&& q.lval@ == p.lval@
        &&& forall|c: int, k: int| 0 <= c < nc && 0 <= k < ni ==>
            commit_cell(pre, p, snaps, c, k, #[trigger] q.tab@[c]@[k])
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

/// `x / b` counts the whole blocks of `b` positions in `x`.
pub(crate) proof fn lemma_div_floor(x: int, b: int)
    requires
        x >= 0,
        b >= 1,
    ensures
        x / b >= 0,
        (x / b) * b <= x,
        x < (x / b) * b + b,
{
    lemma_fundamental_div_mod(x, b);
    lemma_mod_pos_bound(x, b);
    let q = x / b;
    assert(q * b == b * q) by (nonlinear_arith);
    assert(q >= 0) by (nonlinear_arith)
        requires x == b * q + x % b, 0 <= x % b < b, b >= 1, x >= 0;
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

/// A block digest depends on the record's tokens through the block and the `after` past it.
pub(crate) proof fn lemma_block_digest_prefix(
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
        s2.subrange(0, s1.len() as int) =~= s1,
    ensures
        spec_block_digest(ver, c, by_content, after, salt, s1, x, k, b) == spec_block_digest(ver, c, by_content, after, salt, s2, x, k, b),
{
    let bi = b as int;
    let e = (k + 1) * bi;
    assert(k * bi >= 0 && k * bi + bi == e) by (nonlinear_arith)
        requires k >= 0, bi >= 1, e == (k + 1) * bi;
    assert forall|i: int| 0 <= i < s1.len() implies s2[i] == s1[i] by {
        assert(s2.subrange(0, s1.len() as int)[i] == s2[i]);
    };
    if by_content {
        let kk = (k + 1) as nat;
        assert(((kk - 1) * b) as int == k * bi && (kk * b) as int == e) by (nonlinear_arith)
            requires kk as int == k + 1, bi == b as int, k >= 0, e == (k + 1) * bi;
        assert(s1.subrange(k * bi, e) =~= s2.subrange(k * bi, e));
        assert(spec_block_words(s1, x, kk, b) == spec_block_words(s2, x, kk, b));
    } else {
        assert(((k + 1) as nat * b) as int == e) by (nonlinear_arith)
            requires k >= 0, e == (k + 1) * bi, bi == b as int;
        assert(s1.subrange(0, e) =~= s2.subrange(0, e));
        lemma_chain_prefix(salt, s1, s2, x, (k + 1) as nat, b);
        assert(s1.subrange(e, e + after as int) =~= s2.subrange(e, e + after as int));
    }
}

/// A cell of appended context `c` outside `commit_lo .. commit_hi` is no block the kept
/// positions newly fill, and the commit leaves it as it is: a private block there lies within
/// the committed positions (a duplicate an earlier commit kept, or a block a request that writes
/// nothing filled), which no window passes there.
pub(crate) proof fn lemma_commit_outside(pre: Contexts, r: int, snaps: Seq<usize>, c: int, k: int)
    requires
        pre.state_wf(),
        commit_landing(pre, r),
        0 <= c < pre.decls@.len(),
        pre.decls@[c].kind == Kind::Append,
        0 <= k < pre.num_indices as int,
        k < commit_lo(pre, pre.reqs@[r], c) || k >= commit_hi(pre, pre.reqs@[r], c),
    ensures
        !commit_full(pre, pre.reqs@[r], c, k),
        commit_cell(pre, pre.reqs@[r], snaps, c, k, pre.reqs@[r].tab@[c]@[k]),
{
    let p = pre.reqs@[r];
    assert(pre.reqs@[r] == p);
    lemma_landing(pre, r);
    let b = pre.block_size as int;
    let n = p.n as int;
    let w = pre.decls@[c].window as int;
    let u = spec_upper_c(p, pre.decls@[c].ahead as nat);
    let x = if n >= w { n - w } else { 0 };
    let lo = commit_lo(pre, p, c);
    let hi = commit_hi(pre, p, c);
    assert(lo == x / b);
    assert(u >= n);

    // `hi` is the least block index whose first position is at or past the reservation's end,
    // and `lo` the greatest whose block ends within `n - w`.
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
            assert((k + 1) * b <= n);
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

// ---------------------------------------------------------------------------
// The catalogue as the commit walks the cells
// ---------------------------------------------------------------------------

/// Before any cell is walked the catalogue is the group's.
proof fn lemma_map_at_start(pre: Contexts, p: Request, snaps: Seq<usize>)
    requires
        (p.group as int) < pre.shared@.len(),
    ensures
        commit_map_at(pre, p, snaps, pre.shared@[p.group as int].map_view(), 0, 0),
{
    reveal(commit_map_at);
}

/// A key the catalogue walked so far lacks is no key the group had.
proof fn lemma_map_at_absent(
    pre: Contexts,
    p: Request,
    snaps: Seq<usize>,
    map: Map<Key, Shared>,
    c: int,
    k: int,
    d: Key,
)
    requires
        commit_map_at(pre, p, snaps, map, c, k),
        !map.contains_key(d),
    ensures
        !pre.found(p.group as int, d.0@),
{
    reveal(commit_map_at);
    if pre.found(p.group as int, d.0@) {
        let y = choose|y: Key| y.0@ == d.0@ && #[trigger] pre.has(p.group as int, y);
        lemma_key_ext(y, d);
        assert(map.contains_key(y));
    }
}

/// The catalogue is unchanged while the commit walks from `(c, k)` to `(c1, k1)` cells that
/// add no key it lacks.
#[verifier::spinoff_prover]
#[verifier::rlimit(40)]
proof fn lemma_map_at_advance(
    pre: Contexts,
    p: Request,
    snaps: Seq<usize>,
    map: Map<Key, Shared>,
    c: int,
    k: int,
    c1: int,
    k1: int,
)
    requires
        commit_map_at(pre, p, snaps, map, c, k),
        c < c1 || (c == c1 && k <= k1),
        forall|c2: int, k2: int|
            0 <= c2 < pre.decls@.len() && 0 <= k2 < pre.num_indices as int
            && !commit_before(c2, k2, c, k) && commit_before(c2, k2, c1, k1)
            && #[trigger] commit_fresh(pre, p, c2, k2) ==>
            exists|y: Key| map.contains_key(y) && y.0@ == commit_pub_bytes(pre, p, c2, k2),
        forall|c2: int|
            0 <= c2 < pre.decls@.len() && c <= c2 < c1 && #[trigger] commit_new_snap(pre, p, snaps, c2) ==>
            exists|y: Key| map.contains_key(y) && y.0@ == commit_snap_bytes(pre, p, c2),
    ensures
        commit_map_at(pre, p, snaps, map, c1, k1),
{
    reveal(commit_map_at);
    let g = p.group as int;
    let nc = pre.decls@.len() as int;
    let ni = pre.num_indices as int;
    assert forall|x: Key| #[trigger] map.contains_key(x) <==> (
        pre.has(g, x)
        || (exists|c2: int, k2: int|
            0 <= c2 < nc && 0 <= k2 < ni && commit_before(c2, k2, c1, k1)
            && #[trigger] commit_fresh(pre, p, c2, k2) && x.0@ == commit_pub_bytes(pre, p, c2, k2))
        || (exists|c2: int|
            0 <= c2 < nc && c2 < c1 && #[trigger] commit_new_snap(pre, p, snaps, c2)
            && x.0@ == commit_snap_bytes(pre, p, c2)))
    by {
        if exists|c2: int, k2: int|
            0 <= c2 < nc && 0 <= k2 < ni && commit_before(c2, k2, c1, k1)
            && #[trigger] commit_fresh(pre, p, c2, k2) && x.0@ == commit_pub_bytes(pre, p, c2, k2)
        {
            let (c2, k2) = choose|c2: int, k2: int|
                0 <= c2 < nc && 0 <= k2 < ni && commit_before(c2, k2, c1, k1)
                && #[trigger] commit_fresh(pre, p, c2, k2) && x.0@ == commit_pub_bytes(pre, p, c2, k2);
            if !commit_before(c2, k2, c, k) {
                let y = choose|y: Key| map.contains_key(y) && y.0@ == commit_pub_bytes(pre, p, c2, k2);
                lemma_key_ext(x, y);
            }
        }
        if exists|c2: int|
            0 <= c2 < nc && c2 < c1 && #[trigger] commit_new_snap(pre, p, snaps, c2)
            && x.0@ == commit_snap_bytes(pre, p, c2)
        {
            let c2 = choose|c2: int|
                0 <= c2 < nc && c2 < c1 && #[trigger] commit_new_snap(pre, p, snaps, c2)
                && x.0@ == commit_snap_bytes(pre, p, c2);
            if c2 >= c {
                let y = choose|y: Key| map.contains_key(y) && y.0@ == commit_snap_bytes(pre, p, c2);
                lemma_key_ext(x, y);
            }
        }
    };
    assert forall|x: Key| #[trigger] map.contains_key(x) && !pre.has(g, x) implies (
        (exists|c2: int, k2: int|
            0 <= c2 < nc && 0 <= k2 < ni && commit_before(c2, k2, c1, k1)
            && #[trigger] commit_fresh(pre, p, c2, k2) && x.0@ == commit_pub_bytes(pre, p, c2, k2)
            && commit_fresh_entry(pre, p, c2, k2, map[x]))
        || (exists|c2: int|
            0 <= c2 < nc && c2 < c1 && #[trigger] commit_new_snap(pre, p, snaps, c2)
            && x.0@ == commit_snap_bytes(pre, p, c2) && commit_snap_entry(pre, p, c2, map[x])))
    by {
        if exists|c2: int, k2: int|
            0 <= c2 < nc && 0 <= k2 < ni && commit_before(c2, k2, c, k)
            && #[trigger] commit_fresh(pre, p, c2, k2) && x.0@ == commit_pub_bytes(pre, p, c2, k2)
            && commit_fresh_entry(pre, p, c2, k2, map[x])
        {
            let (c2, k2) = choose|c2: int, k2: int|
                0 <= c2 < nc && 0 <= k2 < ni && commit_before(c2, k2, c, k)
                && #[trigger] commit_fresh(pre, p, c2, k2) && x.0@ == commit_pub_bytes(pre, p, c2, k2)
                && commit_fresh_entry(pre, p, c2, k2, map[x]);
            assert(commit_before(c2, k2, c1, k1));
        } else {
            let c2 = choose|c2: int|
                0 <= c2 < nc && c2 < c && #[trigger] commit_new_snap(pre, p, snaps, c2)
                && x.0@ == commit_snap_bytes(pre, p, c2) && commit_snap_entry(pre, p, c2, map[x]);
            assert(c2 < c1);
        }
    };
}

/// Publishing the fresh filled block `(c, k)` under `d` walks it.
#[verifier::spinoff_prover]
#[verifier::rlimit(40)]
proof fn lemma_map_at_publish(
    pre: Contexts,
    p: Request,
    snaps: Seq<usize>,
    map: Map<Key, Shared>,
    c: int,
    k: int,
    d: Key,
    e: Shared,
)
    requires
        commit_map_at(pre, p, snaps, map, c, k),
        0 <= c < pre.decls@.len(),
        0 <= k < pre.num_indices as int,
        !map.contains_key(d),
        commit_fresh(pre, p, c, k),
        d.0@ == commit_pub_bytes(pre, p, c, k),
        commit_fresh_entry(pre, p, c, k, e),
    ensures
        commit_map_at(pre, p, snaps, map.insert(d, e), c, k + 1),
{
    reveal(commit_map_at);
    let g = p.group as int;
    let nc = pre.decls@.len() as int;
    let ni = pre.num_indices as int;
    let m2 = map.insert(d, e);
    assert(!pre.has(g, d));
    assert forall|x: Key| #[trigger] m2.contains_key(x) <==> (
        pre.has(g, x)
        || (exists|c2: int, k2: int|
            0 <= c2 < nc && 0 <= k2 < ni && commit_before(c2, k2, c, k + 1)
            && #[trigger] commit_fresh(pre, p, c2, k2) && x.0@ == commit_pub_bytes(pre, p, c2, k2))
        || (exists|c2: int|
            0 <= c2 < nc && c2 < c && #[trigger] commit_new_snap(pre, p, snaps, c2)
            && x.0@ == commit_snap_bytes(pre, p, c2)))
    by {
        if x == d {
            assert(commit_before(c, k, c, k + 1));
        } else if exists|c2: int, k2: int|
            0 <= c2 < nc && 0 <= k2 < ni && commit_before(c2, k2, c, k + 1)
            && #[trigger] commit_fresh(pre, p, c2, k2) && x.0@ == commit_pub_bytes(pre, p, c2, k2)
        {
            let (c2, k2) = choose|c2: int, k2: int|
                0 <= c2 < nc && 0 <= k2 < ni && commit_before(c2, k2, c, k + 1)
                && #[trigger] commit_fresh(pre, p, c2, k2) && x.0@ == commit_pub_bytes(pre, p, c2, k2);
            if c2 == c && k2 == k {
                lemma_key_ext(x, d);
            } else {
                assert(commit_before(c2, k2, c, k));
            }
        }
    };
    assert forall|x: Key| pre.has(g, x) implies #[trigger] m2[x] == pre.entry(g, x) by {
        assert(x != d);
    };
    assert forall|x: Key| #[trigger] m2.contains_key(x) && !pre.has(g, x) implies (
        (exists|c2: int, k2: int|
            0 <= c2 < nc && 0 <= k2 < ni && commit_before(c2, k2, c, k + 1)
            && #[trigger] commit_fresh(pre, p, c2, k2) && x.0@ == commit_pub_bytes(pre, p, c2, k2)
            && commit_fresh_entry(pre, p, c2, k2, m2[x]))
        || (exists|c2: int|
            0 <= c2 < nc && c2 < c && #[trigger] commit_new_snap(pre, p, snaps, c2)
            && x.0@ == commit_snap_bytes(pre, p, c2) && commit_snap_entry(pre, p, c2, m2[x])))
    by {
        if x == d {
            assert(commit_before(c, k, c, k + 1));
            assert(m2[x] == e);
        } else {
            assert(m2[x] == map[x]);
            if exists|c2: int, k2: int|
                0 <= c2 < nc && 0 <= k2 < ni && commit_before(c2, k2, c, k)
                && #[trigger] commit_fresh(pre, p, c2, k2) && x.0@ == commit_pub_bytes(pre, p, c2, k2)
                && commit_fresh_entry(pre, p, c2, k2, map[x])
            {
                let (c2, k2) = choose|c2: int, k2: int|
                    0 <= c2 < nc && 0 <= k2 < ni && commit_before(c2, k2, c, k)
                    && #[trigger] commit_fresh(pre, p, c2, k2) && x.0@ == commit_pub_bytes(pre, p, c2, k2)
                    && commit_fresh_entry(pre, p, c2, k2, map[x]);
                assert(commit_before(c2, k2, c, k + 1));
            }
        }
    };
}

/// The keys of the catalogue once the new snapshot of overwritten context `c` is taken under
/// `d`: the first conjunct of `commit_map_at` at `(c + 1, 0)`.
#[verifier::spinoff_prover]
proof fn lemma_map_at_snapshot_keys(
    pre: Contexts,
    p: Request,
    snaps: Seq<usize>,
    map: Map<Key, Shared>,
    c: int,
    d: Key,
    e: Shared,
)
    requires
        commit_map_at(pre, p, snaps, map, c, 0),
        0 <= c < pre.decls@.len(),
        pre.decls@[c].kind == Kind::Overwrite,
        !map.contains_key(d),
        commit_new_snap(pre, p, snaps, c),
        d.0@ == commit_snap_bytes(pre, p, c),
        commit_snap_entry(pre, p, c, e),
    ensures
        forall|x: Key| #[trigger] map.insert(d, e).contains_key(x) <==> (
            pre.has(p.group as int, x)
            || (exists|c2: int, k2: int|
                0 <= c2 < pre.decls@.len() as int && 0 <= k2 < pre.num_indices as int
                && commit_before(c2, k2, c + 1, 0)
                && #[trigger] commit_fresh(pre, p, c2, k2) && x.0@ == commit_pub_bytes(pre, p, c2, k2))
            || (exists|c2: int|
                0 <= c2 < pre.decls@.len() as int && c2 < c + 1
                && #[trigger] commit_new_snap(pre, p, snaps, c2)
                && x.0@ == commit_snap_bytes(pre, p, c2))),
{
    reveal(commit_map_at);
    let g = p.group as int;
    let nc = pre.decls@.len() as int;
    let ni = pre.num_indices as int;
    let m2 = map.insert(d, e);
    assert(!pre.has(g, d));
    assert forall|x: Key| #[trigger] m2.contains_key(x) <==> (
        pre.has(g, x)
        || (exists|c2: int, k2: int|
            0 <= c2 < nc && 0 <= k2 < ni && commit_before(c2, k2, c + 1, 0)
            && #[trigger] commit_fresh(pre, p, c2, k2) && x.0@ == commit_pub_bytes(pre, p, c2, k2))
        || (exists|c2: int|
            0 <= c2 < nc && c2 < c + 1 && #[trigger] commit_new_snap(pre, p, snaps, c2)
            && x.0@ == commit_snap_bytes(pre, p, c2)))
    by {
        if x != d {
            if exists|c2: int, k2: int|
                0 <= c2 < nc && 0 <= k2 < ni && commit_before(c2, k2, c + 1, 0)
                && #[trigger] commit_fresh(pre, p, c2, k2) && x.0@ == commit_pub_bytes(pre, p, c2, k2)
            {
                let (c2, k2) = choose|c2: int, k2: int|
                    0 <= c2 < nc && 0 <= k2 < ni && commit_before(c2, k2, c + 1, 0)
                    && #[trigger] commit_fresh(pre, p, c2, k2) && x.0@ == commit_pub_bytes(pre, p, c2, k2);
                assert(c2 != c);
                assert(commit_before(c2, k2, c, 0));
            }
            if exists|c2: int|
                0 <= c2 < nc && c2 < c + 1 && #[trigger] commit_new_snap(pre, p, snaps, c2)
                && x.0@ == commit_snap_bytes(pre, p, c2)
            {
                let c2 = choose|c2: int|
                    0 <= c2 < nc && c2 < c + 1 && #[trigger] commit_new_snap(pre, p, snaps, c2)
                    && x.0@ == commit_snap_bytes(pre, p, c2);
                if c2 == c {
                    lemma_key_ext(x, d);
                }
            }
        }
    };
}

/// The entries the catalogue gains once the new snapshot of overwritten context `c` is taken
/// under `d`: the third conjunct of `commit_map_at` at `(c + 1, 0)`.
#[verifier::spinoff_prover]
proof fn lemma_map_at_snapshot_entries(
    pre: Contexts,
    p: Request,
    snaps: Seq<usize>,
    map: Map<Key, Shared>,
    c: int,
    d: Key,
    e: Shared,
)
    requires
        commit_map_at(pre, p, snaps, map, c, 0),
        0 <= c < pre.decls@.len(),
        pre.decls@[c].kind == Kind::Overwrite,
        !map.contains_key(d),
        commit_new_snap(pre, p, snaps, c),
        d.0@ == commit_snap_bytes(pre, p, c),
        commit_snap_entry(pre, p, c, e),
    ensures
        forall|x: Key| #[trigger] map.insert(d, e).contains_key(x) && !pre.has(p.group as int, x) ==> (
            (exists|c2: int, k2: int|
                0 <= c2 < pre.decls@.len() as int && 0 <= k2 < pre.num_indices as int
                && commit_before(c2, k2, c + 1, 0)
                && #[trigger] commit_fresh(pre, p, c2, k2) && x.0@ == commit_pub_bytes(pre, p, c2, k2)
                && commit_fresh_entry(pre, p, c2, k2, map.insert(d, e)[x]))
            || (exists|c2: int|
                0 <= c2 < pre.decls@.len() as int && c2 < c + 1
                && #[trigger] commit_new_snap(pre, p, snaps, c2)
                && x.0@ == commit_snap_bytes(pre, p, c2)
                && commit_snap_entry(pre, p, c2, map.insert(d, e)[x]))),
{
    reveal(commit_map_at);
    let g = p.group as int;
    let nc = pre.decls@.len() as int;
    let ni = pre.num_indices as int;
    let m2 = map.insert(d, e);
    assert forall|x: Key| #[trigger] m2.contains_key(x) && !pre.has(g, x) implies (
        (exists|c2: int, k2: int|
            0 <= c2 < nc && 0 <= k2 < ni && commit_before(c2, k2, c + 1, 0)
            && #[trigger] commit_fresh(pre, p, c2, k2) && x.0@ == commit_pub_bytes(pre, p, c2, k2)
            && commit_fresh_entry(pre, p, c2, k2, m2[x]))
        || (exists|c2: int|
            0 <= c2 < nc && c2 < c + 1 && #[trigger] commit_new_snap(pre, p, snaps, c2)
            && x.0@ == commit_snap_bytes(pre, p, c2) && commit_snap_entry(pre, p, c2, m2[x])))
    by {
        if x == d {
            assert(m2[x] == e);
        } else {
            assert(m2[x] == map[x]);
            if exists|c2: int, k2: int|
                0 <= c2 < nc && 0 <= k2 < ni && commit_before(c2, k2, c, 0)
                && #[trigger] commit_fresh(pre, p, c2, k2) && x.0@ == commit_pub_bytes(pre, p, c2, k2)
                && commit_fresh_entry(pre, p, c2, k2, map[x])
            {
                let (c2, k2) = choose|c2: int, k2: int|
                    0 <= c2 < nc && 0 <= k2 < ni && commit_before(c2, k2, c, 0)
                    && #[trigger] commit_fresh(pre, p, c2, k2) && x.0@ == commit_pub_bytes(pre, p, c2, k2)
                    && commit_fresh_entry(pre, p, c2, k2, map[x]);
                assert(commit_before(c2, k2, c + 1, 0));
            } else {
                let c2 = choose|c2: int|
                    0 <= c2 < nc && c2 < c && #[trigger] commit_new_snap(pre, p, snaps, c2)
                    && x.0@ == commit_snap_bytes(pre, p, c2) && commit_snap_entry(pre, p, c2, map[x]);
                assert(c2 < c + 1);
            }
        }
    };
}

/// Taking the new snapshot of overwritten context `c` under `d` walks the context.
///
/// Each conjunct of `commit_map_at` that needs the walk is proved by its own lemma in its own
/// solver: proved together, the byte comparisons of both conjuncts' keys with the snapshot and
/// fresh-block digests instantiate the sequence and array axioms against each other, a search
/// whose cost depends on the queries the solver ran before it.
proof fn lemma_map_at_snapshot(
    pre: Contexts,
    p: Request,
    snaps: Seq<usize>,
    map: Map<Key, Shared>,
    c: int,
    d: Key,
    e: Shared,
)
    requires
        commit_map_at(pre, p, snaps, map, c, 0),
        0 <= c < pre.decls@.len(),
        pre.decls@[c].kind == Kind::Overwrite,
        !map.contains_key(d),
        commit_new_snap(pre, p, snaps, c),
        d.0@ == commit_snap_bytes(pre, p, c),
        commit_snap_entry(pre, p, c, e),
    ensures
        commit_map_at(pre, p, snaps, map.insert(d, e), c + 1, 0),
{
    lemma_map_at_snapshot_keys(pre, p, snaps, map, c, d, e);
    lemma_map_at_snapshot_entries(pre, p, snaps, map, c, d, e);
    reveal(commit_map_at);
    let g = p.group as int;
    let m2 = map.insert(d, e);
    assert(!pre.has(g, d));
    assert forall|x: Key| pre.has(g, x) implies #[trigger] m2[x] == pre.entry(g, x) by {
        assert(x != d);
    };
}

// ---------------------------------------------------------------------------
// The commit
// ---------------------------------------------------------------------------

impl Contexts {
    /// `Input::Commit`: lands the oldest step of running `request` (`Contexts.tla` `Commit`),
    /// taking a snapshot of each overwritten context `snapshots` lists at the block boundary the
    /// step crossed, and emits `Output::Committed`. A step whose kept positions cross no block
    /// boundary (a short step, or one whose drafts past the boundary were rejected) takes no
    /// snapshot, whatever `snapshots` lists. Emits `Output::Rejected` and changes nothing else
    /// when the request is not running, its oldest step has not run, or `snapshots` lists a
    /// context that is not overwritten, or any for a request that writes nothing.
    pub(crate) fn commit(&mut self, request: usize, snapshots: Vec<usize>)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            spec_commit(*old(self), *final(self), request, snapshots@) || spec_stutter(*old(self), *final(self)),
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

        // A request that writes nothing takes no snapshot.
        if self.reqs[request].no_write && snapshots.len() > 0 {
            self.emit(Output::Rejected { reason: "commit: a request that writes nothing takes no snapshot" });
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
        self.land(request, boundary, &mask, Ghost(snapshots@));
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
    /// crossed `boundary` (`commit_boundary`) and `mask` flags the contexts that take a
    /// snapshot there.
    #[verifier::spinoff_prover]
    #[verifier::rlimit(80)]
    fn land(&mut self, r: usize, boundary: usize, mask: &Vec<bool>, snaps: Ghost<Seq<usize>>)
        requires
            old(self).wf(),
            commit_landing(*old(self), r as int),
            old(self).reqs@[r as int].no_write ==> snaps@.len() == 0,
            boundary as int == commit_boundary(*old(self), old(self).reqs@[r as int]),
            mask@.len() == old(self).decls@.len(),
            forall|c: int| 0 <= c < mask@.len() ==>
                (#[trigger] mask@[c] == commit_snap(*old(self), old(self).reqs@[r as int], snaps@, c)),
        ensures
            final(self).wf(),
            spec_commit(*old(self), *final(self), r, snaps@),
    {
        let ghost pre = *self;
        let ghost p = self.reqs@[r as int];
        proof {
            lemma_landing(pre, r as int);
        }
        let b = self.block_size;
        let ver = self.ver;
        let nc = self.decls.len();
        let ni = self.num_indices;

        // Take the request out of its slot; it goes back once it landed.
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
        proof {
            assert(req == p);
        }

        // The step leaves the record `rec ++ out` (`r2`); the chain values extend over it.
        let mut landed = req.steps.remove(0);
        let ghost r2 = landed.record@;
        let kept = landed.committed_pos;
        let n = req.n;
        let no_write = req.no_write;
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
        let rest_bound = Self::sum_bounds(&req.steps, Ghost(pre.max_len as nat));
        let rest_len = req.steps.len();
        let upper = n + landed.bound + rest_bound;
        let done = req.rec.len() >= self.max_len;

        // Take the group's catalogue and holder indices out of their slots; they go back once
        // every cell is walked.
        let g = req.group;
        proof {
            reveal(Contexts::held_inv);
            assert(pre.held_inv());
        }
        let mut map: DenseMap<Key, Shared> = DenseMap::new();
        self.shared.set_and_swap(g, &mut map);
        let mut held_map: DenseMap<Key, usize> = DenseMap::new();
        self.held.set_and_swap(g, &mut held_map);
        let mut unheld_map: DenseMap<usize, usize> = DenseMap::new();
        self.unheld_named.set_and_swap(g, &mut unheld_map);
        let mut g_holders: Ghost<Map<Key, Set<(int, int, int)>>> = Ghost(self.holders@[g as int]);
        proof {
            lemma_map_at_start(pre, p, snaps@);
            assert(Contexts::group_held_ok(held_map, g_holders@));
            assert(pre.group_holders_match(g as int, g_holders@));
            assert forall|d2: Key, cell: (int, int, int)|
                #[trigger] has_holder(g_holders@, d2, cell) && cell.0 == r as int implies
                0 <= cell.1 < nc && 0 <= cell.2 < ni && req.tab@[cell.1]@[cell.2] == Cell::Shared(d2)
            by {
                assert(pre.cell_holds_shared(g as int, d2, cell.0, cell.1, cell.2));
            };
            assert forall|cc: int, kk: int| 0 <= cc < nc && 0 <= kk < ni implies
                match #[trigger] req.tab@[cc]@[kk] {
                    Cell::Shared(d2) => has_holder(g_holders@, d2, (r as int, cc, kk)),
                    _ => true,
                }
            by {
                assert(pre.reqs@[r as int].tab@[cc]@[kk] == req.tab@[cc]@[kk]);
            };
        }

        let mut published: Vec<(usize, usize, BlockKey)> = Vec::new();
        let mut released: Vec<(usize, usize)> = Vec::new();
        let mut inserted: Vec<Key> = Vec::new();
        proof {
            reveal(commit_inserted);
            assert(map.map_view() == pre.shared@[g as int].map_view());
            assert(commit_inserted(pre, g as int, map.map_view(), inserted@));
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
                ver == pre.ver,
                kept == p.steps@[0].committed_pos,
                n == p.n,
                no_write == p.no_write,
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
                    commit_cell(pre, p, snaps@, cc, k, #[trigger] req.tab@[cc]@[k]),
                forall|cc: int| c <= cc < nc ==> (#[trigger] req.tab@[cc])@ == p.tab@[cc]@,
                req.state == p.state,
                req.n == p.n,
                req.no_write == p.no_write,
                req.group == p.group,
                req.steps@ == commit_rest(p),
                req.live@ == p.live@,
                req.pval@ == p.pval@,
                req.lval@ == p.lval@,
                g == p.group,
                map.wf(),
                Contexts::group_held_ok(held_map, g_holders@),
                unheld_map.wf(),
                forall|d2: Key, cell: (int, int, int)| cell.0 != r as int && #[trigger] has_holder(g_holders@, d2, cell) ==>
                    has_holder(pre.holders@[g as int], d2, cell),
                forall|d2: Key, cell: (int, int, int)| cell.0 != r as int && #[trigger] has_holder(pre.holders@[g as int], d2, cell) ==>
                    has_holder(g_holders@, d2, cell),
                forall|d2: Key, cell: (int, int, int)|
                    #[trigger] has_holder(g_holders@, d2, cell) && cell.0 == r as int ==>
                    0 <= cell.1 < nc && 0 <= cell.2 < ni && req.tab@[cell.1]@[cell.2] == Cell::Shared(d2),
                forall|cc: int, kk: int| 0 <= cc < nc && 0 <= kk < ni ==>
                    match #[trigger] req.tab@[cc]@[kk] {
                        Cell::Shared(d2) => has_holder(g_holders@, d2, (r as int, cc, kk)),
                        _ => true,
                    },
                commit_map_at(pre, p, snaps@, map.map_view(), c as int, 0),
                commit_inserted(pre, g as int, map.map_view(), inserted@),
            decreases nc - c,
        {
            let decl = &self.decls[c];
            if matches!(decl.kind, Kind::Append) {
                let mut row: Vec<Cell> = Vec::new();
                req.tab.set_and_swap(c, &mut row);
                Self::land_row(
                    decl,
                    c,
                    &mut row,
                    &mut map,
                    &mut held_map,
                    &mut unheld_map,
                    &mut g_holders,
                    &req.rec,
                    &req.inputs,
                    &req.chain,
                    ver,
                    b,
                    n,
                    upper,
                    kept,
                    no_write,
                    rest_bound,
                    rest_len,
                    &mut published,
                    &mut released,
                    &mut inserted,
                    Ghost(pre),
                    Ghost(r as int),
                    snaps,
                );
                req.tab.set_and_swap(c, &mut row);
            } else if mask[c] {
                let mut row: Vec<Cell> = Vec::new();
                req.tab.set_and_swap(c, &mut row);
                Self::land_snapshot(
                    c,
                    &mut row,
                    &mut map,
                    &mut held_map,
                    &mut unheld_map,
                    &mut g_holders,
                    &req.rec,
                    &req.inputs,
                    &req.chain,
                    ver,
                    b,
                    boundary,
                    &mut published,
                    &mut released,
                    &mut inserted,
                    Ghost(pre),
                    Ghost(r as int),
                    snaps,
                );
                req.tab.set_and_swap(c, &mut row);
            } else {
                // An overwritten context that takes no snapshot keeps its cells.
                proof {
                    assert forall|k: int| 0 <= k < ni implies
                        commit_cell(pre, p, snaps@, c as int, k, #[trigger] req.tab@[c as int]@[k]) by {};
                    lemma_map_at_advance(pre, p, snaps@, map.map_view(), c as int, 0, c as int + 1, 0);
                }
            }
            proof {
                assert forall|cc: int, k: int| 0 <= cc < c + 1 && 0 <= k < ni implies
                    commit_cell(pre, p, snaps@, cc, k, #[trigger] req.tab@[cc]@[k]) by {};
                assert forall|cc: int, kk: int| 0 <= cc < nc && 0 <= kk < ni implies
                    match #[trigger] req.tab@[cc]@[kk] {
                        Cell::Shared(d2) => has_holder(g_holders@, d2, (r as int, cc, kk)),
                        _ => true,
                    }
                by {};
            }
            c = c + 1;
        }

        self.shared.set_and_swap(g, &mut map);
        self.held.set_and_swap(g, &mut held_map);
        self.unheld_named.set_and_swap(g, &mut unheld_map);
        self.holders = Ghost(self.holders@.update(g as int, g_holders@));

        if done {
            // Put `req` back while still `Running` so `held_inv()` holds for `release_cells(r)`.
            self.reqs.set_and_swap(r, &mut req);
            proof {
                reveal(Contexts::held_inv);
                assert forall|gg: int| 0 <= gg < self.shared@.len() implies {
                    &&& Contexts::group_held_ok(#[trigger] self.held@[gg], self.holders@[gg])
                    &&& self.group_holders_match(gg, self.holders@[gg])
                } by {
                    if gg == g as int {
                        assert forall|rr: int, cc: int, kk: int|
                            0 <= rr < self.reqs@.len()
                            && self.reqs@[rr].state == RequestState::Running
                            && self.reqs@[rr].group as int == gg
                            && 0 <= cc < self.decls@.len()
                            && 0 <= kk < self.num_indices as int implies
                            match #[trigger] self.reqs@[rr].tab@[cc]@[kk] {
                                Cell::Shared(dx) => self.holders@[gg].dom().contains(dx) && self.holders@[gg][dx].contains((rr, cc, kk)),
                                _ => true,
                            }
                        by {
                            if rr == r as int {
                                if let Cell::Shared(dx) = self.reqs@[rr].tab@[cc]@[kk] {
                                    assert(has_holder(self.holders@[gg], dx, (rr, cc, kk)));
                                }
                            } else {
                                assert(self.reqs@[rr] == pre.reqs@[rr]);
                                assert(pre.reqs@[rr].tab@[cc]@[kk] == self.reqs@[rr].tab@[cc]@[kk]);
                                if let Cell::Shared(dx) = self.reqs@[rr].tab@[cc]@[kk] {
                                    assert(has_holder(pre.holders@[gg], dx, (rr, cc, kk)));
                                    assert(has_holder(self.holders@[gg], dx, (rr, cc, kk)));
                                }
                            }
                        };
                        assert forall|dx: Key, cell: (int, int, int)|
                            self.holders@[gg].dom().contains(dx) && #[trigger] self.holders@[gg][dx].contains(cell) implies
                            self.cell_holds_shared(gg, dx, cell.0, cell.1, cell.2)
                        by {
                            assert(has_holder(self.holders@[gg], dx, cell));
                            if cell.0 != r as int {
                                assert(has_holder(pre.holders@[gg], dx, cell));
                                assert(pre.cell_holds_shared(gg, dx, cell.0, cell.1, cell.2));
                                assert(self.reqs@[cell.0] == pre.reqs@[cell.0]);
                            }
                        };
                    } else {
                        assert(self.held@[gg] == pre.held@[gg]);
                        assert(self.holders@[gg] == pre.holders@[gg]);
                        assert(self.unheld_named@[gg] == pre.unheld_named@[gg]);
                        assert forall|rr: int, cc: int, kk: int|
                            0 <= rr < self.reqs@.len()
                            && self.reqs@[rr].state == RequestState::Running
                            && self.reqs@[rr].group as int == gg
                            && 0 <= cc < self.decls@.len()
                            && 0 <= kk < self.num_indices as int implies
                            match #[trigger] self.reqs@[rr].tab@[cc]@[kk] {
                                Cell::Shared(dx) => self.holders@[gg].dom().contains(dx) && self.holders@[gg][dx].contains((rr, cc, kk)),
                                _ => true,
                            }
                        by {
                            assert(rr != r as int);
                            assert(self.reqs@[rr] == pre.reqs@[rr]);
                            assert(pre.reqs@[rr].tab@[cc]@[kk] == self.reqs@[rr].tab@[cc]@[kk]);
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
                assert forall|gg: int| 0 <= gg < self.shared@.len() implies (#[trigger] self.unheld_named@[gg]).wf() by {
                    if gg != g as int {
                        assert(self.unheld_named@[gg] == pre.unheld_named@[gg]);
                        assert(pre.unheld_named@[gg].wf());
                    }
                };
            }
            let mut gone = self.release_cells(r);
            released.append(&mut gone);
            let ghost after_rel = *self;
            // The request reached its length: it ends, and the steps behind it go.
            self.reqs[r].state = RequestState::Done;
            self.reqs[r].n = 0;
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
            }
        } else {
            req.n = kept;
            req.pval = Ghost(commit_pval(pre, p, req.tab@));
            self.reqs.set_and_swap(r, &mut req);
            proof {
                reveal(Contexts::held_inv);
                assert forall|gg: int| 0 <= gg < self.shared@.len() implies {
                    &&& Contexts::group_held_ok(#[trigger] self.held@[gg], self.holders@[gg])
                    &&& self.group_holders_match(gg, self.holders@[gg])
                } by {
                    if gg == g as int {
                        assert forall|rr: int, cc: int, kk: int|
                            0 <= rr < self.reqs@.len()
                            && self.reqs@[rr].state == RequestState::Running
                            && self.reqs@[rr].group as int == gg
                            && 0 <= cc < self.decls@.len()
                            && 0 <= kk < self.num_indices as int implies
                            match #[trigger] self.reqs@[rr].tab@[cc]@[kk] {
                                Cell::Shared(dx) => self.holders@[gg].dom().contains(dx) && self.holders@[gg][dx].contains((rr, cc, kk)),
                                _ => true,
                            }
                        by {
                            if rr == r as int {
                                if let Cell::Shared(dx) = self.reqs@[rr].tab@[cc]@[kk] {
                                    assert(has_holder(self.holders@[gg], dx, (rr, cc, kk)));
                                }
                            } else {
                                assert(self.reqs@[rr] == pre.reqs@[rr]);
                                assert(pre.reqs@[rr].tab@[cc]@[kk] == self.reqs@[rr].tab@[cc]@[kk]);
                                if let Cell::Shared(dx) = self.reqs@[rr].tab@[cc]@[kk] {
                                    assert(has_holder(pre.holders@[gg], dx, (rr, cc, kk)));
                                    assert(has_holder(self.holders@[gg], dx, (rr, cc, kk)));
                                }
                            }
                        };
                        assert forall|dx: Key, cell: (int, int, int)|
                            self.holders@[gg].dom().contains(dx) && #[trigger] self.holders@[gg][dx].contains(cell) implies
                            self.cell_holds_shared(gg, dx, cell.0, cell.1, cell.2)
                        by {
                            assert(has_holder(self.holders@[gg], dx, cell));
                            if cell.0 != r as int {
                                assert(has_holder(pre.holders@[gg], dx, cell));
                                assert(pre.cell_holds_shared(gg, dx, cell.0, cell.1, cell.2));
                                assert(self.reqs@[cell.0] == pre.reqs@[cell.0]);
                            }
                        };
                    } else {
                        assert(self.held@[gg] == pre.held@[gg]);
                        assert(self.holders@[gg] == pre.holders@[gg]);
                        assert(self.unheld_named@[gg] == pre.unheld_named@[gg]);
                        assert forall|rr: int, cc: int, kk: int|
                            0 <= rr < self.reqs@.len()
                            && self.reqs@[rr].state == RequestState::Running
                            && self.reqs@[rr].group as int == gg
                            && 0 <= cc < self.decls@.len()
                            && 0 <= kk < self.num_indices as int implies
                            match #[trigger] self.reqs@[rr].tab@[cc]@[kk] {
                                Cell::Shared(dx) => self.holders@[gg].dom().contains(dx) && self.holders@[gg][dx].contains((rr, cc, kk)),
                                _ => true,
                            }
                        by {
                            assert(rr != r as int);
                            assert(self.reqs@[rr] == pre.reqs@[rr]);
                            assert(pre.reqs@[rr].tab@[cc]@[kk] == self.reqs@[rr].tab@[cc]@[kk]);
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
                assert forall|gg: int| 0 <= gg < self.shared@.len() implies (#[trigger] self.unheld_named@[gg]).wf() by {
                    if gg != g as int {
                        assert(self.unheld_named@[gg] == pre.unheld_named@[gg]);
                        assert(pre.unheld_named@[gg].wf());
                    }
                };
            }
        }

        let ghost before_emit = *self;
        // The record holds the token after the positions that stood.
        self.ever = Ghost(add_prefixes(pre.ever@, r2, (kept + 1) as nat));
        // Every block and snapshot the commit took goes to the pool under its key.
        self.pubs = Ghost(commit_pubs(pre, p, snaps@));
        // The pool carries the output in its order: it commits `published`, then releases
        // `released`.
        self.outputs.push_back(Output::Committed {
            request: r,
            committed_pos: kept,
            done,
            published,
            released,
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
            assert(commit_landed(pre, post, r as int, snaps@));
            lemma_commit_refines(pre, post, r as int, snaps@);
            lemma_commit_preserves(pre, post, r as int, snaps@);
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
        }
    }

    /// The sum of the bounds of `steps` (`spec_sum_bounds`), at most `cap`.
    fn sum_bounds(steps: &Vec<Step>, Ghost(cap): Ghost<nat>) -> (res: usize)
        requires
            spec_sum_bounds(steps@) <= cap,
            cap <= usize::MAX,
        ensures
            res as int == spec_sum_bounds(steps@),
    {
        let mut sum: usize = 0;
        let mut i: usize = 0;
        while i < steps.len()
            invariant
                0 <= i <= steps@.len(),
                spec_sum_bounds(steps@) <= cap,
                cap <= usize::MAX,
                sum as int == spec_sum_bounds(steps@.subrange(0, i as int)),
            decreases steps@.len() - i,
        {
            proof {
                lemma_sum_bounds_subrange_mono(steps@, i as int + 1, steps@.len() as int);
                assert(steps@.subrange(0, steps@.len() as int) =~= steps@);
                assert(steps@.subrange(0, i as int + 1).drop_last() =~= steps@.subrange(0, i as int));
            }
            sum = sum + steps[i].bound;
            i = i + 1;
        }
        proof {
            assert(steps@.subrange(0, steps@.len() as int) =~= steps@);
        }
        sum
    }

    /// Walks the cells of appended context `c` the landing can change (`commit_lo ..
    /// commit_hi`): drops what the window passed or the steps in flight no longer reserve,
    /// publishes (or maps) the private blocks the kept positions fill, and leaves the others.
    #[verifier::spinoff_prover]
    #[verifier::rlimit(60)]
    fn land_row(
        decl: &ContextDecl,
        c: usize,
        row: &mut Vec<Cell>,
        map: &mut DenseMap<Key, Shared>,
        held_map: &mut DenseMap<Key, usize>,
        unheld_map: &mut DenseMap<usize, usize>,
        g_holders: &mut Ghost<Map<Key, Set<(int, int, int)>>>,
        rec: &Vec<Token>,
        inputs: &Vec<Placeholder>,
        chain: &Vec<Key>,
        ver: usize,
        b: usize,
        n: usize,
        upper: usize,
        kept: usize,
        no_write: bool,
        rest_bound: usize,
        rest_len: usize,
        published: &mut Vec<(usize, usize, BlockKey)>,
        released: &mut Vec<(usize, usize)>,
        inserted: &mut Vec<Key>,
        Ghost(pre): Ghost<Contexts>,
        Ghost(r): Ghost<int>,
        Ghost(snaps): Ghost<Seq<usize>>,
    )
        requires
            pre.state_wf(),
            commit_landing(pre, r),
            0 <= c < pre.decls@.len(),
            *decl == pre.decls@[c as int],
            decl.kind == Kind::Append,
            ver == pre.ver,
            b == pre.block_size,
            n == pre.reqs@[r].n,
            upper as int == spec_upper(pre.reqs@[r]),
            kept == pre.reqs@[r].steps@[0].committed_pos,
            no_write == pre.reqs@[r].no_write,
            rest_bound as int == spec_sum_bounds(commit_rest(pre.reqs@[r])),
            rest_len as int == commit_rest(pre.reqs@[r]).len(),
            old(row)@ == pre.reqs@[r].tab@[c as int]@,
            rec@ == pre.reqs@[r].steps@[0].record@,
            inputs@ == pre.reqs@[r].inputs@,
            chain@.len() == (rec@.len() as int) / (b as int) + 1,
            forall|j: int| 0 <= j < chain@.len() ==> (#[trigger] chain@[j]).0@ == spec_chain(pre.reqs@[r].salt@, rec@, inputs@, j as nat, b as nat),
            old(map).wf(),
            Contexts::group_held_ok(*old(held_map), old(g_holders)@),
            old(unheld_map).wf(),
            forall|d2: Key, cell: (int, int, int)|
                #[trigger] has_holder(old(g_holders)@, d2, cell) && cell.0 == r && cell.1 == c as int ==>
                0 <= cell.2 < pre.num_indices as int && old(row)@[cell.2] == Cell::Shared(d2),
            forall|kk: int| 0 <= kk < pre.num_indices as int ==>
                match #[trigger] old(row)@[kk] {
                    Cell::Shared(d2) => has_holder(old(g_holders)@, d2, (r, c as int, kk)),
                    _ => true,
                },
            commit_map_at(pre, pre.reqs@[r], snaps, old(map).map_view(), c as int, 0),
            commit_inserted(pre, pre.reqs@[r].group as int, old(map).map_view(), old(inserted)@),
        ensures
            final(map).wf(),
            Contexts::group_held_ok(*final(held_map), final(g_holders)@),
            final(unheld_map).wf(),
            forall|d2: Key, cell: (int, int, int)| (cell.0 != r || cell.1 != c as int) && #[trigger] has_holder(final(g_holders)@, d2, cell) ==>
                has_holder(old(g_holders)@, d2, cell),
            forall|d2: Key, cell: (int, int, int)| (cell.0 != r || cell.1 != c as int) && #[trigger] has_holder(old(g_holders)@, d2, cell) ==>
                has_holder(final(g_holders)@, d2, cell),
            forall|d2: Key, cell: (int, int, int)|
                #[trigger] has_holder(final(g_holders)@, d2, cell) && cell.0 == r && cell.1 == c as int ==>
                0 <= cell.2 < pre.num_indices as int && final(row)@[cell.2] == Cell::Shared(d2),
            forall|kk: int| 0 <= kk < pre.num_indices as int ==>
                match #[trigger] final(row)@[kk] {
                    Cell::Shared(d2) => has_holder(final(g_holders)@, d2, (r, c as int, kk)),
                    _ => true,
                },
            commit_map_at(pre, pre.reqs@[r], snaps, final(map).map_view(), c as int + 1, 0),
            commit_inserted(pre, pre.reqs@[r].group as int, final(map).map_view(), final(inserted)@),
            final(row)@.len() == pre.num_indices,
            forall|k: int| 0 <= k < pre.num_indices as int ==>
                commit_cell(pre, pre.reqs@[r], snaps, c as int, k, #[trigger] final(row)@[k]),
    {
        let ghost p = pre.reqs@[r];
        let ghost h0 = g_holders@;
        proof {
            lemma_landing(pre, r);
        }
        let w = decl.window;
        let ahead = decl.ahead;

        // The cells the landing can change: from the committed positions less the window to
        // the end of the old reservation (its `ahead` included, a step being in flight).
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
        let lo = (if n >= w { n - w } else { 0 }) / b;
        let hi = (upper + ahead + b - 1) / b;
        let reserved = kept + rest_bound + if rest_len > 0 { ahead } else { 0 };
        proof {
            assert(reserved as int == commit_reserved(pre, p, c as int));
            assert(lo as int == commit_lo(pre, p, c as int));
            assert(hi as int == commit_hi(pre, p, c as int));
        }

        // The cells below `lo` add nothing to the catalogue.
        proof {
            assert forall|k2: int| 0 <= k2 < ni && k2 < lo as int implies !#[trigger] commit_fresh(pre, p, c as int, k2) by {
                lemma_commit_outside(pre, r, snaps, c as int, k2);
            };
            lemma_map_at_advance(pre, p, snaps, map.map_view(), c as int, 0, c as int, lo as int);
        }

        let mut k: usize = lo;
        while k < hi
            invariant
                pre.state_wf(),
                commit_landing(pre, r),
                p == pre.reqs@[r],
                0 <= c < pre.decls@.len(),
                *decl == pre.decls@[c as int],
                decl.kind == Kind::Append,
                w == decl.window,
                ver == pre.ver,
                b == pre.block_size,
                bi == b as int,
                ni == pre.num_indices as int,
                kept == p.steps@[0].committed_pos,
                n == p.n,
                no_write == p.no_write,
                (kept as int) < rec@.len(),
                reserved as int == commit_reserved(pre, p, c as int),
                kept <= reserved,
                lo as int == commit_lo(pre, p, c as int),
                hi as int == commit_hi(pre, p, c as int),
                hi as int <= ni,
                lo <= k,
                k <= hi || k == lo,
                (ni as int) * bi <= usize::MAX,
                decl.after <= 1,
                decl.by_content ==> decl.after == 0,
                rec@ == p.steps@[0].record@,
                inputs@ == p.inputs@,
                chain@.len() == (rec@.len() as int) / (b as int) + 1,
                forall|j: int| 0 <= j < chain@.len() ==> (#[trigger] chain@[j]).0@ == spec_chain(p.salt@, rec@, inputs@, j as nat, b as nat),
                row@.len() == ni,
                forall|k2: int| 0 <= k2 < ni ==> if lo as int <= k2 < k as int {
                    commit_cell(pre, p, snaps, c as int, k2, #[trigger] row@[k2])
                } else {
                    row@[k2] == p.tab@[c as int]@[k2]
                },
                map.wf(),
                Contexts::group_held_ok(*held_map, g_holders@),
                unheld_map.wf(),
                forall|d2: Key, cell: (int, int, int)| (cell.0 != r || cell.1 != c as int) && #[trigger] has_holder(g_holders@, d2, cell) ==>
                    has_holder(h0, d2, cell),
                forall|d2: Key, cell: (int, int, int)| (cell.0 != r || cell.1 != c as int) && #[trigger] has_holder(h0, d2, cell) ==>
                    has_holder(g_holders@, d2, cell),
                forall|d2: Key, cell: (int, int, int)|
                    #[trigger] has_holder(g_holders@, d2, cell) && cell.0 == r && cell.1 == c as int ==>
                    0 <= cell.2 < ni && row@[cell.2] == Cell::Shared(d2),
                forall|kk: int| 0 <= kk < ni ==>
                    match #[trigger] row@[kk] {
                        Cell::Shared(d2) => has_holder(g_holders@, d2, (r, c as int, kk)),
                        _ => true,
                    },
                commit_map_at(pre, p, snaps, map.map_view(), c as int, k as int),
                commit_inserted(pre, p.group as int, map.map_view(), inserted@),
            decreases hi - k,
        {
            proof {
                assert(((k + 1) as int) * bi <= ni * bi) by (nonlinear_arith)
                    requires (k as int) < ni, bi >= 1;
                assert((k as int) * bi + bi == ((k + 1) as int) * bi) by (nonlinear_arith);
            }
            let ghost m0 = map.map_view();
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
                        released.push((c, k));
                        proof {
                            assert(!commit_full(pre, p, c as int, k as int));
                            lemma_map_at_advance(pre, p, snaps, m0, c as int, k as int, c as int, k as int + 1);
                        }
                    } else if !no_write && (k + 1) * b > n && (k + 1) * b <= kept {
                        // Newly filled by the kept positions: handed the pool under its key over
                        // `r2` (`land_filled`). A block an earlier commit filled is a duplicate it
                        // handed the pool already, and a request that writes nothing keeps its
                        // filled blocks as its own.
                        proof {
                            assert(commit_full(pre, p, c as int, k as int));
                            assert((k + 1) * b + decl.after <= rec@.len());
                        }
                        let filled = Self::land_filled(
                            decl, c, k, map, rec, inputs, chain, ver, b, published, inserted,
                            Ghost(pre), Ghost(r), Ghost(snaps),
                        );
                        row.set(k, filled);
                        if let Cell::Shared(d) = filled {
                            inc_held_cell(held_map, unheld_map, map, g_holders, d, Ghost((r, c as int, k as int)));
                        }
                    } else {
                        // Still reserved and not filled, filled by an earlier commit (a
                        // duplicate), or filled by a request that writes nothing: it stays
                        // private.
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
                        dec_held_cell(held_map, unheld_map, map, g_holders, d, Ghost((r, c as int, k as int)));
                        released.push((c, k));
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
                assert(commit_cell(pre, p, snaps, c as int, k as int, row@[k as int]));
                assert forall|k2: int| 0 <= k2 < ni implies if lo as int <= k2 < k as int + 1 {
                    commit_cell(pre, p, snaps, c as int, k2, #[trigger] row@[k2])
                } else {
                    row@[k2] == p.tab@[c as int]@[k2]
                } by {};
            }
            k = k + 1;
        }

        // The cells past the walk (at or past `hi`) add nothing either.
        proof {
            assert forall|k2: int| 0 <= k2 < ni implies commit_cell(pre, p, snaps, c as int, k2, #[trigger] row@[k2]) by {
                if !(lo as int <= k2 < k as int) {
                    lemma_commit_outside(pre, r, snaps, c as int, k2);
                }
            };
            assert forall|c2: int, k2: int|
                0 <= c2 < pre.decls@.len() && 0 <= k2 < ni
                && !commit_before(c2, k2, c as int, k as int) && commit_before(c2, k2, c as int + 1, 0)
                && #[trigger] commit_fresh(pre, p, c2, k2) implies
                exists|y: Key| map.map_view().contains_key(y) && y.0@ == commit_pub_bytes(pre, p, c2, k2)
            by {
                lemma_commit_outside(pre, r, snaps, c as int, k2);
            };
            lemma_map_at_advance(pre, p, snaps, map.map_view(), c as int, k as int, c as int + 1, 0);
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
        map: &mut DenseMap<Key, Shared>,
        rec: &Vec<Token>,
        inputs: &Vec<Placeholder>,
        chain: &Vec<Key>,
        ver: usize,
        b: usize,
        published: &mut Vec<(usize, usize, BlockKey)>,
        inserted: &mut Vec<Key>,
        Ghost(pre): Ghost<Contexts>,
        Ghost(r): Ghost<int>,
        Ghost(snaps): Ghost<Seq<usize>>,
    ) -> (cell: Cell)
        requires
            pre.state_wf(),
            commit_landing(pre, r),
            0 <= c < pre.decls@.len(),
            0 <= k < pre.num_indices,
            *decl == pre.decls@[c as int],
            decl.kind == Kind::Append,
            commit_full(pre, pre.reqs@[r], c as int, k as int),
            ver == pre.ver,
            b == pre.block_size,
            (k + 1) * b + decl.after <= rec@.len(),
            rec@ == pre.reqs@[r].steps@[0].record@,
            inputs@ == pre.reqs@[r].inputs@,
            chain@.len() == (rec@.len() as int) / (b as int) + 1,
            forall|j: int| 0 <= j < chain@.len() ==> (#[trigger] chain@[j]).0@ == spec_chain(pre.reqs@[r].salt@, rec@, inputs@, j as nat, b as nat),
            old(map).wf(),
            commit_map_at(pre, pre.reqs@[r], snaps, old(map).map_view(), c as int, k as int),
            commit_inserted(pre, pre.reqs@[r].group as int, old(map).map_view(), old(inserted)@),
        ensures
            final(map).wf(),
            commit_map_at(pre, pre.reqs@[r], snaps, final(map).map_view(), c as int, k as int + 1),
            commit_inserted(pre, pre.reqs@[r].group as int, final(map).map_view(), final(inserted)@),
            commit_cell(pre, pre.reqs@[r], snaps, c as int, k as int, cell),
    {
        // The invariant's request and catalogue clauses are carried to the lemmas, not read here.
        hide(Contexts::req_inv);
        hide(Contexts::shared_inv);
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
        let ghost m0 = map.map_view();
        let d = keys::block_digest(ver, c, decl.by_content, decl.after, Ghost(p.salt@), rec.as_slice(), inputs.as_slice(), chain, k, b);
        let ghost key = block_key_spec(pre.ver as nat, c as nat, decl.by_content, decl.after as nat, rec@, k as int, b as int);
        let form = if decl.by_content { KeyForm::Content } else { KeyForm::Prefix };
        let block_key = BlockKey { ver, ctx: c, form, digest: d, tokens: Ghost(key.tokens) };
        let known = map.contains_key(&d);
        if known && !holds_key(inserted, &d) {
            // A duplicate: the group held the key before the commit.
            published.push((c, k, block_key));
            proof {
                assert(m0.contains_key(d));
                assert(pre.has(p.group as int, d));
                assert(commit_dup(pre, p, c as int, k as int));
                lemma_map_at_advance(pre, p, snaps, m0, c as int, k as int, c as int, k as int + 1);
            }
            Cell::Own
        } else if known {
            // An earlier block of this commit was published under the same key: this one is
            // published with it.
            published.push((c, k, block_key));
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
                ver,
                ctx: c,
                form,
                id: None,
                tokens: Ghost(key.tokens),
                val: Ghost(p.pval@[c as int][k as int]),
            };
            proof {
                lemma_map_at_absent(pre, p, snaps, m0, c as int, k as int, d);
                assert(commit_fresh(pre, p, c as int, k as int));
                assert(commit_fresh_entry(pre, p, c as int, k as int, entry));
                lemma_map_at_publish(pre, p, snaps, m0, c as int, k as int, d, entry);
            }
            let ghost ins0 = inserted@;
            let _ = map.insert(d, entry);
            inserted.push(d);
            proof {
                lemma_inserted_push(pre, p.group as int, m0, ins0, d, entry);
            }
            published.push((c, k, block_key));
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
        row: &mut Vec<Cell>,
        map: &mut DenseMap<Key, Shared>,
        held_map: &mut DenseMap<Key, usize>,
        unheld_map: &mut DenseMap<usize, usize>,
        g_holders: &mut Ghost<Map<Key, Set<(int, int, int)>>>,
        rec: &Vec<Token>,
        inputs: &Vec<Placeholder>,
        chain: &Vec<Key>,
        ver: usize,
        b: usize,
        boundary: usize,
        published: &mut Vec<(usize, usize, BlockKey)>,
        released: &mut Vec<(usize, usize)>,
        inserted: &mut Vec<Key>,
        Ghost(pre): Ghost<Contexts>,
        Ghost(r): Ghost<int>,
        Ghost(snaps): Ghost<Seq<usize>>,
    )
        requires
            pre.state_wf(),
            commit_landing(pre, r),
            0 <= c < pre.decls@.len(),
            commit_snap(pre, pre.reqs@[r], snaps, c as int),
            ver == pre.ver,
            b == pre.block_size,
            boundary as int == commit_boundary(pre, pre.reqs@[r]),
            old(row)@ == pre.reqs@[r].tab@[c as int]@,
            rec@ == pre.reqs@[r].steps@[0].record@,
            inputs@ == pre.reqs@[r].inputs@,
            chain@.len() == (rec@.len() as int) / (b as int) + 1,
            forall|j: int| 0 <= j < chain@.len() ==> (#[trigger] chain@[j]).0@ == spec_chain(pre.reqs@[r].salt@, rec@, inputs@, j as nat, b as nat),
            old(map).wf(),
            Contexts::group_held_ok(*old(held_map), old(g_holders)@),
            old(unheld_map).wf(),
            forall|d2: Key, cell: (int, int, int)|
                #[trigger] has_holder(old(g_holders)@, d2, cell) && cell.0 == r && cell.1 == c as int ==>
                0 <= cell.2 < pre.num_indices as int && old(row)@[cell.2] == Cell::Shared(d2),
            forall|kk: int| 0 <= kk < pre.num_indices as int ==>
                match #[trigger] old(row)@[kk] {
                    Cell::Shared(d2) => has_holder(old(g_holders)@, d2, (r, c as int, kk)),
                    _ => true,
                },
            commit_map_at(pre, pre.reqs@[r], snaps, old(map).map_view(), c as int, 0),
            commit_inserted(pre, pre.reqs@[r].group as int, old(map).map_view(), old(inserted)@),
        ensures
            final(map).wf(),
            Contexts::group_held_ok(*final(held_map), final(g_holders)@),
            final(unheld_map).wf(),
            forall|d2: Key, cell: (int, int, int)| (cell.0 != r || cell.1 != c as int) && #[trigger] has_holder(final(g_holders)@, d2, cell) ==>
                has_holder(old(g_holders)@, d2, cell),
            forall|d2: Key, cell: (int, int, int)| (cell.0 != r || cell.1 != c as int) && #[trigger] has_holder(old(g_holders)@, d2, cell) ==>
                has_holder(final(g_holders)@, d2, cell),
            forall|d2: Key, cell: (int, int, int)|
                #[trigger] has_holder(final(g_holders)@, d2, cell) && cell.0 == r && cell.1 == c as int ==>
                0 <= cell.2 < pre.num_indices as int && final(row)@[cell.2] == Cell::Shared(d2),
            forall|kk: int| 0 <= kk < pre.num_indices as int ==>
                match #[trigger] final(row)@[kk] {
                    Cell::Shared(d2) => has_holder(final(g_holders)@, d2, (r, c as int, kk)),
                    _ => true,
                },
            commit_map_at(pre, pre.reqs@[r], snaps, final(map).map_view(), c as int + 1, 0),
            commit_inserted(pre, pre.reqs@[r].group as int, final(map).map_view(), final(inserted)@),
            final(row)@.len() == pre.num_indices,
            forall|k: int| 0 <= k < pre.num_indices as int ==>
                commit_cell(pre, pre.reqs@[r], snaps, c as int, k, #[trigger] final(row)@[k]),
    {
        let ghost p = pre.reqs@[r];
        let ghost h0 = g_holders@;
        proof {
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

        let d = keys::snap_digest(ver, c, Ghost(pre.reqs@[r].salt@), rec.as_slice(), inputs.as_slice(), chain, boundary, b);
        let ghost m0 = map.map_view();
        let ghost tokens = rec@.subrange(0, boundary as int);
        if map.contains_key(&d) {
            // The group holds the snapshot's key: the cell names the group's block, and the
            // request's own checkpoint there goes to the pool under the key all the same, which
            // keeps whichever copy it still holds.
            let snap_key = BlockKey { ver, ctx: c, form: KeyForm::Snapshot, digest: d, tokens: Ghost(tokens) };
            published.push((c, idx, snap_key));
            proof {
                assert(m0.contains_key(d));
                lemma_map_at_advance(pre, p, snaps, m0, c as int, 0, c as int + 1, 0);
            }
        } else {
            let entry = Shared {
                ver,
                ctx: c,
                form: KeyForm::Snapshot,
                id: None,
                tokens: Ghost(tokens),
                val: Ghost(live_val_seq(b as nat, state_at(ver as nat, c as nat, rec@, boundary as int))),
            };
            proof {
                lemma_map_at_absent(pre, p, snaps, m0, c as int, 0, d);
                assert(commit_new_snap(pre, p, snaps, c as int));
                assert(commit_snap_entry(pre, p, c as int, entry));
                lemma_map_at_snapshot(pre, p, snaps, m0, c as int, d, entry);
            }
            let ghost ins0 = inserted@;
            let _ = map.insert(d, entry);
            inserted.push(d);
            proof {
                lemma_inserted_push(pre, p.group as int, m0, ins0, d, entry);
            }
            let snap_key = BlockKey { ver, ctx: c, form: KeyForm::Snapshot, digest: d, tokens: Ghost(tokens) };
            published.push((c, idx, snap_key));
        }

        // Every other snapshot the request holds of the context is released: the pool carries
        // the output's releases after its commits, so the release of the cell at `idx`, which
        // the new snapshot takes, is never reported. An overwritten context's cells are set at
        // the depth the request started from or at a boundary it committed, both at or below its
        // committed positions, while this boundary lies past them.
        let len = row.len();
        let ghost old_row = row@;
        let mut k: usize = 0;
        while k < len
            invariant
                0 <= k <= len,
                len as int == ni,
                old_row.len() == ni,
                row@.len() == ni,
                (idx as int) < ni,
                map.wf(),
                Contexts::group_held_ok(*held_map, g_holders@),
                unheld_map.wf(),
                forall|d2: Key, cell: (int, int, int)| (cell.0 != r || cell.1 != c as int) && #[trigger] has_holder(g_holders@, d2, cell) ==>
                    has_holder(h0, d2, cell),
                forall|d2: Key, cell: (int, int, int)| (cell.0 != r || cell.1 != c as int) && #[trigger] has_holder(h0, d2, cell) ==>
                    has_holder(g_holders@, d2, cell),
                forall|d2: Key, cell: (int, int, int)|
                    #[trigger] has_holder(g_holders@, d2, cell) && cell.0 == r && cell.1 == c as int ==>
                    0 <= cell.2 < ni && row@[cell.2] == Cell::Shared(d2),
                forall|kk: int| 0 <= kk < ni ==>
                    match #[trigger] row@[kk] {
                        Cell::Shared(d2) => has_holder(g_holders@, d2, (r, c as int, kk)),
                        _ => true,
                    },
                forall|k2: int| 0 <= k2 < k as int && k2 != idx as int ==> #[trigger] row@[k2] == Cell::Empty,
                forall|k2: int| k as int <= k2 < ni || k2 == idx as int ==> #[trigger] row@[k2] == old_row[k2],
            decreases len - k,
        {
            if k != idx {
                let cell = row[k];
                if !matches!(cell, Cell::Empty) {
                    row.set(k, Cell::Empty);
                    if let Cell::Shared(old_d) = cell {
                        dec_held_cell(held_map, unheld_map, map, g_holders, old_d, Ghost((r, c as int, k as int)));
                    }
                    released.push((c, k));
                }
            }
            k = k + 1;
        }
        if let Cell::Shared(old_d) = row[idx] {
            dec_held_cell(held_map, unheld_map, map, g_holders, old_d, Ghost((r, c as int, idx as int)));
        }
        proof {
            assert forall|d2: Key| !#[trigger] has_holder(g_holders@, d2, (r, c as int, idx as int)) by {
                if has_holder(g_holders@, d2, (r, c as int, idx as int)) {
                    assert(row@[idx as int] == Cell::Shared(d2));
                }
            };
        }
        row.set(idx, Cell::Shared(d));
        inc_held_cell(held_map, unheld_map, map, g_holders, d, Ghost((r, c as int, idx as int)));
        proof {
            assert forall|k: int| 0 <= k < ni implies commit_cell(pre, p, snaps, c as int, k, #[trigger] row@[k]) by {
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
    }
}

// ---------------------------------------------------------------------------
// Refinement and preservation
// ---------------------------------------------------------------------------

/// The facts the commit establishes are `spec_commit`.
#[verifier::spinoff_prover]
pub(crate) proof fn lemma_commit_refines(pre: Contexts, post: Contexts, r: int, snaps: Seq<usize>)
    requires
        pre.state_wf(),
        0 <= r <= usize::MAX,
        commit_landing(pre, r),
        commit_landed(pre, post, r, snaps),
        pre.reqs@[r].no_write ==> snaps.len() == 0,
    ensures
        spec_commit(pre, post, r as usize, snaps),
{
    reveal(spec_commit);
    reveal(commit_map_at);
    let p = pre.reqs@[r];
    let g = p.group as int;
    lemma_landing(pre, r);
    assert(post.shared@[g].map_view() == post.shared@[g].map_view());
    assert forall|x: Key| #[trigger] post.has(g, x) == post.shared@[g].map_view().contains_key(x) by {};
}

/// C17 WriteAround: a commit of a request that writes nothing publishes nothing. No block it
/// fills is published (`commit_full` excludes it) and it lists no snapshot, so every group's
/// catalogue is the one before the commit.
pub(crate) proof fn lemma_commit_writes_around(pre: Contexts, post: Contexts, r: int, snaps: Seq<usize>)
    requires
        pre.state_wf(),
        0 <= r <= usize::MAX,
        spec_commit(pre, post, r as usize, snaps),
        pre.reqs@[r].no_write,
    ensures
        forall|g: int, x: Key| #[trigger] post.has(g, x) <==> pre.has(g, x),
{
    reveal(spec_commit);
    let p = pre.reqs@[r];
    let g0 = p.group as int;
    lemma_landing(pre, r);
    assert(snaps.len() == 0);
    assert forall|g: int, x: Key| #[trigger] post.has(g, x) <==> pre.has(g, x) by {
        if 0 <= g < pre.shared@.len() && g != g0 {
            assert(spec_group_same(pre, post, g));
        }
        if g == g0 {
            assert forall|c: int, k: int| !#[trigger] commit_fresh(pre, p, c, k) by {};
            assert forall|c: int| !#[trigger] commit_new_snap(pre, p, snaps, c) by {
                assert(!snaps.contains(c as usize));
            };
        }
    };
}

/// The commit of `r` keeps the invariant, and grows the request's record by appending (C11);
/// the request keeps its group (C7).
#[verifier::spinoff_prover]
pub(crate) proof fn lemma_commit_preserves(pre: Contexts, post: Contexts, r: int, snaps: Seq<usize>)
    requires
        pre.state_wf(),
        0 <= r <= usize::MAX,
        spec_commit(pre, post, r as usize, snaps),
    ensures
        post.state_wf(),
        spec_recorded(pre, post),
        spec_handoff_keeps(pre, post),
{
    lemma_commit_config(pre, post, r, snaps);
    lemma_commit_shared_inv(pre, post, r, snaps);
    lemma_commit_req_inv(pre, post, r, snaps);
    lemma_commit_step_inv(pre, post, r, snaps);
    lemma_commit_content_inv(pre, post, r, snaps);
    lemma_commit_retained_inv(pre, post, r, snaps);
    lemma_commit_snap_inv(pre, post, r, snaps);
    reveal(spec_commit);
    lemma_landing(pre, r);
    // The tier is unchanged and the committed prefixes only grow.
    assert(tier_inv(post.tier.map_view(), post.ever@, post.block_size as nat)) by {
        let s = pre.reqs@[r].steps@[0];
        lemma_add_prefixes_props(pre.ever@, s.record@, (s.committed_pos + 1) as nat);
        lemma_tier_ever(pre.tier.map_view(), pre.ever@, post.ever@, pre.block_size as nat);
    };
    assert forall|rr: int| 0 <= rr < pre.reqs@.len() && rr < post.reqs@.len()
        && (#[trigger] pre.reqs@[rr]).state != RequestState::Free
        && post.reqs@[rr].state != RequestState::Free implies {
        &&& post.reqs@[rr].rec@.len() >= pre.reqs@[rr].rec@.len()
        &&& post.reqs@[rr].rec@.subrange(0, pre.reqs@[rr].rec@.len() as int) =~= pre.reqs@[rr].rec@
    } by {
        if rr == r {
            let p = pre.reqs@[r];
            let s = p.steps@[0];
            assert(post.reqs@[r].rec@ =~= p.rec@ + s.out@);
        }
    };
}

/// The commit keeps `snap_inv`: a snapshot the landing request held lies below its old
/// committed positions, whose digest the extended record keeps, and the one it takes lies at the
/// boundary it committed, under its own key over the step's record.
#[verifier::spinoff_prover]
proof fn lemma_commit_snap_inv(pre: Contexts, post: Contexts, r: int, snaps: Seq<usize>)
    requires
        pre.state_wf(),
        0 <= r <= usize::MAX,
        spec_commit(pre, post, r as usize, snaps),
    ensures
        post.snap_inv(),
{
    reveal(spec_commit);
    reveal(Contexts::snap_inv);
    let p = pre.reqs@[r];
    lemma_landing(pre, r);
    assert(pre.reqs@[r] == p);
    let b = pre.block_size as int;
    let nc = pre.decls@.len() as int;
    let ni = pre.num_indices as int;
    let s = p.steps@[0];
    let r2 = s.record@;
    let m = s.committed_pos as int;
    let bd = commit_boundary(pre, p);
    assert(bd <= m) by {
        assert((m / b) * b <= m) by (nonlinear_arith) requires b >= 1, m >= 0;
    };
    assert(r2.subrange(0, p.rec@.len() as int) == p.rec@) by {
        assert(r2.subrange(0, p.rec@.len() as int) =~= p.rec@);
    };
    assert((p.n as int) < p.rec@.len());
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
        if rr != r {
            assert(post.reqs@[rr] == pre.reqs@[rr]);
            assert(pre.reqs@[rr].state == RequestState::Running);
        } else {
            let q = post.reqs@[r];
            assert(q.rec@ == r2);
            assert(q.n as int == m);
            assert forall|c: int, k: int|
                0 <= c < nc && pre.decls@[c].kind == Kind::Overwrite && 0 <= k < ni implies
                match #[trigger] q.tab@[c]@[k] {
                    Cell::Shared(x) => {
                        &&& (k + 1) * b <= m
                        &&& x.0@ == spec_snap_digest(pre.ver as nat, c as nat, q.salt@, r2, q.inputs@, (k + 1) * b, b as nat)
                    },
                    _ => true,
                }
            by {
                let cell = q.tab@[c]@[k];
                assert(commit_cell(pre, p, snaps, c, k, cell));
                if commit_snap(pre, p, snaps, c) && (k + 1) * b == bd {
                } else if commit_snap(pre, p, snaps, c) {
                    // A snapshot held before is released.
                    assert(cell == Cell::Empty);
                } else {
                    assert(cell == p.tab@[c]@[k]);
                    match p.tab@[c]@[k] {
                        Cell::Shared(x) => {
                            assert((k + 1) * b <= p.n as int);
                            assert(0 <= (k + 1) * b) by (nonlinear_arith) requires k >= 0, b >= 1;
                            lemma_snap_digest_extend(pre.ver as nat, c as nat, p.salt@, p.rec@, r2, p.inputs@, (k + 1) * b, b as nat);
                        },
                        _ => {},
                    }
                }
            };
        }
    };
}

/// The commit keeps the configuration and every request's shape and chain.
proof fn lemma_commit_config(pre: Contexts, post: Contexts, r: int, snaps: Seq<usize>)
    requires
        pre.state_wf(),
        0 <= r <= usize::MAX,
        spec_commit(pre, post, r as usize, snaps),
    ensures
        post.config_wf(),
{
    reveal(spec_commit);
    lemma_landing(pre, r);
    assert forall|rr: int| 0 <= rr < post.reqs@.len() implies {
        let req = #[trigger] post.reqs@[rr];
        &&& (req.group as int) < post.shared@.len()
        &&& spec_req_shape(req, post.decls@.len() as int, post.num_indices as int, post.block_size as nat)
        &&& req.state != RequestState::Free ==> {
            &&& req.rec@.len() >= 1
            &&& spec_chain_ok(req, post.block_size as nat)
        }
    } by {
        if rr != r {
            assert(post.reqs@[rr] == pre.reqs@[rr]);
        }
    };
}

/// A filled block the commit publishes holds the content its key over `r2` names.
proof fn lemma_commit_fresh_val(pre: Contexts, r: int, c: int, k: int)
    requires
        pre.state_wf(),
        commit_landing(pre, r),
        0 <= c < pre.decls@.len(),
        0 <= k < pre.num_indices as int,
        commit_full(pre, pre.reqs@[r], c, k),
    ensures
        ({
            let p = pre.reqs@[r];
            let decl = pre.decls@[c];
            let r2 = p.steps@[0].record@;
            let key = block_key_spec(pre.ver as nat, c as nat, decl.by_content, decl.after as nat, r2, k, pre.block_size as int);
            &&& p.pval@[c][k] =~= key_content(key, pre.block_size as nat)
            &&& (key.form == KeyForm::Prefix ==> {
                &&& 1 <= key.tokens.len() <= p.steps@[0].committed_pos as int + 1
                &&& key.tokens == p.steps@[0].record@.subrange(0, key.tokens.len() as int)
            })
        }),
{
    reveal(Contexts::content_inv);
    let p = pre.reqs@[r];
    assert(pre.reqs@[r] == p);
    lemma_landing(pre, r);
    lemma_commit_dev(pre, r, p);
    let decl = pre.decls@[c];
    let s = p.steps@[0];
    let r2 = s.record@;
    let m = s.committed_pos as int;
    let b = pre.block_size as int;
    let drec = spec_dev_rec(p);
    assert(pre.decl_ok(decl));
    assert((k + 1) * b <= m);
    assert(k * b >= 0 && k * b + b == (k + 1) * b) by (nonlinear_arith)
        requires k >= 0, b >= 1;
    lemma_block_key_content_match(pre.ver as nat, c as nat, decl.by_content, decl.after as nat, r2, k, b);
    let key = block_key_spec(pre.ver as nat, c as nat, decl.by_content, decl.after as nat, r2, k, b);
    assert forall|j: int| 0 <= j < b implies p.pval@[c][k][j] == key_content(key, b as nat)[j] by {
        let i = k * b + j;
        lemma_block_slot_roundtrip(k, j, b);
        assert(p.tab@[c]@[block_of(i, b)] == Cell::Own);
        assert(i < spec_dev_n(p));
        assert(p.pval@[c][block_of(i, b)][slot_of(i, b)] == Some(pos_content(
            pre.ver as nat, c as nat, decl.by_content, decl.after as nat, drec, i)));
        // The device's record extends `r2` past the position and the `after` after it.
        assert(i + 1 + (decl.after as int) <= r2.len());
        if decl.by_content {
            assert(drec[i] == drec.subrange(0, r2.len() as int)[i]);
        } else {
            let e = i + 1 + decl.after as int;
            assert(drec.subrange(0, e) =~= r2.subrange(0, e)) by {
                assert forall|t: int| 0 <= t < i + 1 + decl.after as int implies drec[t] == r2[t] by {
                    assert(drec.subrange(0, r2.len() as int)[t] == drec[t]);
                };
            };
        }
        assert(pos_content(pre.ver as nat, c as nat, decl.by_content, decl.after as nat, drec, i)
            == pos_content(pre.ver as nat, c as nat, decl.by_content, decl.after as nat, r2, i));
    };
    assert(p.pval@[c][k].len() == b);
}

/// A key the commit leaves a cell of the request mapping is in the group's catalogue.
proof fn lemma_commit_has(pre: Contexts, post: Contexts, r: int, snaps: Seq<usize>, c: int, k: int, x: Key)
    requires
        pre.state_wf(),
        0 <= r <= usize::MAX,
        spec_commit(pre, post, r as usize, snaps),
        0 <= c < pre.decls@.len(),
        0 <= k < pre.num_indices as int,
        (commit_full(pre, pre.reqs@[r], c, k) && x.0@ == commit_pub_bytes(pre, pre.reqs@[r], c, k))
            || (commit_snap(pre, pre.reqs@[r], snaps, c) && x.0@ == commit_snap_bytes(pre, pre.reqs@[r], c)),
    ensures
        post.has(pre.reqs@[r].group as int, x),
{
    reveal(spec_commit);
    let p = pre.reqs@[r];
    let g = p.group as int;
    if commit_full(pre, p, c, k) && x.0@ == commit_pub_bytes(pre, p, c, k) {
        if pre.found(g, x.0@) {
            let y = choose|y: Key| y.0@ == x.0@ && #[trigger] pre.has(g, y);
            lemma_key_ext(x, y);
        } else {
            assert(commit_fresh(pre, p, c, k));
        }
    } else {
        if pre.found(g, x.0@) {
            let y = choose|y: Key| y.0@ == x.0@ && #[trigger] pre.has(g, y);
            lemma_key_ext(x, y);
        } else {
            assert(commit_new_snap(pre, p, snaps, c));
        }
    }
}

/// The commit keeps C3, C4, C10 and the uniqueness of the pool's identities.
#[verifier::spinoff_prover]
proof fn lemma_commit_shared_inv(pre: Contexts, post: Contexts, r: int, snaps: Seq<usize>)
    requires
        pre.state_wf(),
        0 <= r <= usize::MAX,
        spec_commit(pre, post, r as usize, snaps),
    ensures
        post.shared_inv(),
{
    reveal(spec_commit);
    let p = pre.reqs@[r];
    let g = p.group as int;
    let s = p.steps@[0];
    let r2 = s.record@;
    let m = s.committed_pos as int;
    let b = pre.block_size as int;
    lemma_landing(pre, r);
    lemma_add_prefixes_props(pre.ever@, r2, (m + 1) as nat);

    // An entry the group had keeps what it was; the others are as `pre`.
    assert forall|gg: int, x: Key| #[trigger] post.has(gg, x) && !(gg == g && !pre.has(g, x)) implies
        pre.has(gg, x) && post.entry(gg, x) == pre.entry(gg, x)
    by {
        if gg != g {
            assert(spec_group_same(pre, post, gg));
        }
    };

    assert forall|gg: int, x: Key| #[trigger] post.has(gg, x) implies {
        let e = post.entry(gg, x);
        &&& e.val@.len() == post.block_size as int
        &&& e.val@ =~= key_content(e.spec_key(), post.block_size as nat)
        &&& e.form != KeyForm::Content ==> post.ever@.contains(e.tokens@)
    } by {
        if gg == g && !pre.has(g, x) {
            let e = post.entry(g, x);
            if exists|c: int, k: int| 0 <= c < pre.decls@.len() && 0 <= k < pre.num_indices as int
                && commit_fresh(pre, p, c, k) && x.0@ == commit_pub_bytes(pre, p, c, k)
                && commit_fresh_entry(pre, p, c, k, #[trigger] post.entry(g, x))
            {
                let (c, k) = choose|c: int, k: int| 0 <= c < pre.decls@.len() && 0 <= k < pre.num_indices as int
                    && commit_fresh(pre, p, c, k) && x.0@ == commit_pub_bytes(pre, p, c, k)
                    && commit_fresh_entry(pre, p, c, k, #[trigger] post.entry(g, x));
                lemma_commit_fresh_val(pre, r, c, k);
                let decl = pre.decls@[c];
                let key = block_key_spec(pre.ver as nat, c as nat, decl.by_content, decl.after as nat, r2, k, b);
                assert(e.spec_key() == key);
                if e.form == KeyForm::Prefix {
                    assert(post.ever@.contains(r2.subrange(0, key.tokens.len() as int)));
                }
            } else {
                let c = choose|c: int| 0 <= c < pre.decls@.len() && commit_new_snap(pre, p, snaps, c)
                    && x.0@ == commit_snap_bytes(pre, p, c) && commit_snap_entry(pre, p, c, post.entry(g, x));
                let d = commit_boundary(pre, p);
                lemma_div_floor(m, b);
                assert(d == (m / b) * b);
                assert(1 <= d <= m);
                assert(e.val@ =~= key_content(e.spec_key(), b as nat));
                assert(post.ever@.contains(r2.subrange(0, d)));
            }
        } else {
            assert(pre.has(gg, x));
            assert(post.ever@.contains(pre.entry(gg, x).tokens@) || pre.entry(gg, x).form == KeyForm::Content);
        }
    };

    // A new entry has no identity of the pool, so two that share one are entries of `pre`.
    assert forall|g1: int, d1: Key, g2: int, d2: Key|
        #[trigger] post.has(g1, d1) && #[trigger] post.has(g2, d2)
        && post.entry(g1, d1).id.is_some()
        && post.entry(g1, d1).id == post.entry(g2, d2).id implies g1 == g2 && d1 == d2
    by {
        assert(!(g1 == g && !pre.has(g, d1)));
        assert(!(g2 == g && !pre.has(g, d2)));
        assert(pre.has(g1, d1) && pre.has(g2, d2));
    };
}

/// What the commit leaves in cell `(c, k)` of the request it keeps running.
proof fn lemma_commit_cell(pre: Contexts, post: Contexts, r: int, snaps: Seq<usize>, c: int, k: int)
    requires
        pre.state_wf(),
        0 <= r <= usize::MAX,
        spec_commit(pre, post, r as usize, snaps),
        pre.reqs@[r].steps@[0].record@.len() < pre.max_len as int,
        0 <= c < pre.decls@.len(),
        0 <= k < pre.num_indices as int,
    ensures
        ({
            let p = pre.reqs@[r];
            let q = post.reqs@[r];
            let b = pre.block_size as int;
            let m = p.steps@[0].committed_pos as int;
            let w = pre.decls@[c].window as int;
            let old_cell = p.tab@[c]@[k];
            let cell = q.tab@[c]@[k];
            &&& pre.decls@[c].kind == Kind::Append ==> {
                &&& cell == Cell::Own ==> {
                    &&& old_cell == Cell::Own
                    &&& k * b < commit_reserved(pre, p, c)
                    &&& !commit_passed(pre, p, c, k)
                    &&& ((k + 1) * b > m || p.no_write || (k + 1) * b <= p.n as int || commit_dup(pre, p, c, k))
                }
                &&& (old_cell == Cell::Own && k * b < commit_reserved(pre, p, c) && (k + 1) * b > m) ==> cell == Cell::Own
                &&& cell is Shared ==> {
                    &&& (k + 1) * b <= m
                    &&& w == 0 || (k + 1) * b + w > m
                    &&& post.has(p.group as int, cell->0)
                    &&& (old_cell == cell
                        || (commit_full(pre, p, c, k) && (cell->0).0@ == commit_pub_bytes(pre, p, c, k)))
                }
                &&& (old_cell != Cell::Empty && !commit_passed(pre, p, c, k) && k * b < commit_reserved(pre, p, c))
                    ==> cell != Cell::Empty
            }
            &&& pre.decls@[c].kind == Kind::Overwrite ==> {
                &&& cell != Cell::Own
                &&& cell is Shared ==> post.has(p.group as int, cell->0)
            }
        }),
{
    reveal(spec_commit);
    reveal(commit_kept_dup);
    let p = pre.reqs@[r];
    let q = post.reqs@[r];
    assert(pre.reqs@[r] == p);
    lemma_landing(pre, r);
    let b = pre.block_size as int;
    let m = p.steps@[0].committed_pos as int;
    let old_cell = p.tab@[c]@[k];
    let cell = q.tab@[c]@[k];
    assert(commit_cell(pre, p, snaps, c, k, cell));
    assert(commit_reserved(pre, p, c) >= m);
    assert(k * b + b == (k + 1) * b) by (nonlinear_arith);
    if pre.decls@[c].kind == Kind::Append {
        assert(!commit_snap(pre, p, snaps, c));
        if let Cell::Shared(x) = cell {
            if commit_full(pre, p, c, k) {
                lemma_commit_has(pre, post, r, snaps, c, k, x);
            } else {
                assert(old_cell == cell);
                assert(!commit_passed(pre, p, c, k));
                assert(pre.has(p.group as int, x));
            }
        }
    } else {
        if let Cell::Shared(x) = cell {
            if commit_snap(pre, p, snaps, c) && (k + 1) * b == commit_boundary(pre, p) {
                lemma_commit_has(pre, post, r, snaps, c, k, x);
            } else {
                assert(pre.has(p.group as int, x));
            }
        }
    }
}

/// C13 Filled and C14 Windowed of a private block the commit leaves the request it keeps
/// running: a block within the committed positions is a duplicate, one this commit handed the
/// pool or one an earlier commit did, whose key over the record is published and stays so as
/// the record grows; or a block of a request that writes nothing.
proof fn lemma_commit_filled(pre: Contexts, post: Contexts, r: int, snaps: Seq<usize>, c: int, k: int)
    requires
        pre.state_wf(),
        0 <= r <= usize::MAX,
        spec_commit(pre, post, r as usize, snaps),
        pre.reqs@[r].steps@[0].record@.len() < pre.max_len as int,
        0 <= c < pre.decls@.len(),
        pre.decls@[c].kind == Kind::Append,
        0 <= k < pre.num_indices as int,
        post.reqs@[r].tab@[c]@[k] == Cell::Own,
    ensures
        spec_filled_cell(post, post.reqs@[r], c, k),
{
    reveal(spec_commit);
    let p = pre.reqs@[r];
    let q = post.reqs@[r];
    assert(pre.reqs@[r] == p);
    lemma_landing(pre, r);
    lemma_commit_cell(pre, post, r, snaps, c, k);
    lemma_commit_pubs(pre, p, snaps);
    let b = pre.block_size as int;
    let m = p.steps@[0].committed_pos as int;
    let w = pre.decls@[c].window as int;
    let decl = pre.decls@[c];
    let r2 = p.steps@[0].record@;
    assert(q.n as int == m);
    assert(q.rec@ == r2);
    // The window still reads the block.
    assert(w == 0 || (k + 1) * b + w > m);
    if (k + 1) * b > m || p.no_write {
    } else if (k + 1) * b <= p.n as int {
        // A duplicate an earlier commit kept: its key over the record then is published, and
        // the step's record extends that record.
        assert(p.tab@[c]@[k] == Cell::Own);
        assert(spec_filled_cell(pre, p, c, k));
        assert(pre.decl_ok(decl));
        assert((k + 1) * b + decl.after as int <= p.rec@.len());
        assert(r2.subrange(0, p.rec@.len() as int) =~= p.rec@);
        lemma_block_digest_prefix(pre.ver as nat, c as nat, decl.by_content, decl.after as nat, p.salt@, p.rec@, r2, p.inputs@, k, b as nat);
        assert(spec_own_digest(pre, p, c, k) == spec_own_digest(post, q, c, k));
        assert(pre.pubs@.contains(spec_own_digest(pre, p, c, k)));
        assert(post.pubs@.contains(spec_own_digest(post, q, c, k)));
    } else {
        // A duplicate this commit handed the pool under its key.
        assert(commit_dup(pre, p, c, k));
        assert(commit_pub_bytes(pre, p, c, k) == spec_own_digest(post, q, c, k));
        assert(post.pubs@.contains(commit_pub_bytes(pre, p, c, k)));
    }
}

/// The commit keeps `req_inv`, Filled and Windowed included.
#[verifier::spinoff_prover]
proof fn lemma_commit_req_inv(pre: Contexts, post: Contexts, r: int, snaps: Seq<usize>)
    requires
        pre.state_wf(),
        0 <= r <= usize::MAX,
        spec_commit(pre, post, r as usize, snaps),
    ensures
        post.req_inv(),
{
    reveal(spec_commit);
    let p = pre.reqs@[r];
    let g = p.group as int;
    lemma_landing(pre, r);
    lemma_commit_pubs(pre, p, snaps);
    assert(pre.reqs@[r] == p);

    // The group's catalogue only grows.
    assert forall|gg: int, x: Key| #[trigger] pre.has(gg, x) implies post.has(gg, x) by {
        if gg != g {
            assert(spec_group_same(pre, post, gg));
        }
    };

    assert forall|rr: int| 0 <= rr < post.reqs@.len() implies {
        let req = #[trigger] post.reqs@[rr];
        let b = post.block_size as int;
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
                        && k * b < spec_upper_c(req, post.decls@[c].ahead as nat)
                        && spec_filled_cell(post, req, c, k),
                    Cell::Shared(d) => post.has(req.group as int, d)
                        && (post.decls@[c].kind == Kind::Append ==> {
                            &&& (k + 1) * b <= req.n as int
                            &&& post.decls@[c].window == 0
                                || (k + 1) * b + (post.decls@[c].window as int) > req.n as int
                        }),
                }
            &&& forall|c: int, k: int| 0 <= c < post.decls@.len() && 0 <= k < post.num_indices as int
                && #[trigger] req.tab@[c]@[k] != Cell::Own ==> req.pval@[c][k] =~= blank_val(post.block_size as nat)
        }
    } by {
        if rr != r {
            let req = post.reqs@[rr];
            assert(req == pre.reqs@[rr]);
            if req.state == RequestState::Running {
                assert forall|c: int, k: int| 0 <= c < post.decls@.len() && 0 <= k < post.num_indices as int implies
                    match #[trigger] req.tab@[c]@[k] {
                        Cell::Empty => true,
                        Cell::Own => post.decls@[c].kind == Kind::Append
                            && k * (post.block_size as int) < spec_upper_c(req, post.decls@[c].ahead as nat)
                            && spec_filled_cell(post, req, c, k),
                        Cell::Shared(d) => post.has(req.group as int, d)
                            && (post.decls@[c].kind == Kind::Append ==> {
                                &&& (k + 1) * (post.block_size as int) <= req.n as int
                                &&& post.decls@[c].window == 0
                                    || (k + 1) * (post.block_size as int) + (post.decls@[c].window as int) > req.n as int
                            }),
                    }
                by {
                    if let Cell::Shared(d) = req.tab@[c]@[k] {
                        assert(pre.has(req.group as int, d));
                    }
                    if req.tab@[c]@[k] == Cell::Own {
                        // The published keys only grow.
                        assert(spec_filled_cell(pre, req, c, k));
                        assert(spec_own_digest(pre, req, c, k) == spec_own_digest(post, req, c, k));
                        assert(pre.pubs@.contains(spec_own_digest(pre, req, c, k))
                            ==> post.pubs@.contains(spec_own_digest(post, req, c, k)));
                    }
                };
            }
        } else if p.steps@[0].record@.len() < pre.max_len as int {
            let q = post.reqs@[r];
            let rest = commit_rest(p);
            lemma_sum_bounds_tail(p.steps@);
            assert(spec_upper(q) <= spec_upper(p));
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
                lemma_commit_cell(pre, post, r, snaps, c, k);
                assert(spec_upper_c(q, pre.decls@[c].ahead as nat) == commit_reserved(pre, p, c));
                if q.tab@[c]@[k] == Cell::Own && pre.decls@[c].kind == Kind::Append {
                    lemma_commit_filled(pre, post, r, snaps, c, k);
                }
            };
            assert forall|c: int, k: int| 0 <= c < post.decls@.len() && 0 <= k < post.num_indices as int
                && #[trigger] q.tab@[c]@[k] != Cell::Own implies q.pval@[c][k] =~= blank_val(post.block_size as nat) by {};
        }
    };
}

/// The commit keeps `step_inv`: C9 and the facts of the steps still in flight.
#[verifier::spinoff_prover]
proof fn lemma_commit_step_inv(pre: Contexts, post: Contexts, r: int, snaps: Seq<usize>)
    requires
        pre.state_wf(),
        0 <= r <= usize::MAX,
        spec_commit(pre, post, r as usize, snaps),
    ensures
        post.step_inv(),
{
    reveal(spec_commit);
    reveal(Contexts::step_inv);
    let p = pre.reqs@[r];
    lemma_landing(pre, r);
    assert(pre.reqs@[r] == p);
    assert forall|rr: int| 0 <= rr < post.reqs@.len() && (#[trigger] post.reqs@[rr]).state == RequestState::Running implies {
        let req = post.reqs@[rr];
        let b = post.block_size as int;
        &&& forall|c: int, k: int|
            0 <= c < post.decls@.len()
            && post.decls@[c].kind == Kind::Append
            && 0 <= k < post.num_indices as int
            && step_index(k, req.n as int, spec_upper_c(req, post.decls@[c].ahead as nat), b) ==>
            #[trigger] req.tab@[c]@[k] == Cell::Own
        &&& forall|i: int, j: int|
            0 <= j < i < req.steps@.len() && req.steps@[i].forwarded ==> req.steps@[j].forwarded
        &&& forall|i: int, j: int|
            0 <= j < i < req.steps@.len() && req.steps@[i].placed ==> req.steps@[j].placed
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
        if rr != r {
            assert(post.reqs@[rr] == pre.reqs@[rr]);
        } else {
            let q = post.reqs@[r];
            let rest = commit_rest(p);
            let b = pre.block_size as int;
            let m = p.steps@[0].committed_pos as int;
            lemma_sum_bounds_tail(p.steps@);
            assert forall|j: int| 0 <= j < rest.len() implies #[trigger] rest[j] == p.steps@[j + 1] by {};
            assert forall|j: int| 0 <= j < q.steps@.len() implies
                spec_prev_record(q, j) == spec_prev_record(p, j + 1) && spec_prev_n(q, j) == spec_prev_n(p, j + 1)
            by {
                if j > 0 {
                    assert(q.steps@[j - 1] == p.steps@[j]);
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
                assert(q.steps@[j] == p.steps@[j + 1]);
            };
            assert forall|i: int, j: int| 0 <= j < i < q.steps@.len() && q.steps@[i].forwarded implies q.steps@[j].forwarded by {
                assert(q.steps@[i] == p.steps@[i + 1] && q.steps@[j] == p.steps@[j + 1]);
            };
            assert forall|i: int, j: int| 0 <= j < i < q.steps@.len() && q.steps@[i].placed implies q.steps@[j].placed by {
                assert(q.steps@[i] == p.steps@[i + 1] && q.steps@[j] == p.steps@[j + 1]);
            };
            // C9: a block the steps still in flight reserve past `m` was reserved past `n` and
            // stays private.
            assert forall|c: int, k: int|
                0 <= c < post.decls@.len()
                && post.decls@[c].kind == Kind::Append
                && 0 <= k < post.num_indices as int
                && step_index(k, q.n as int, spec_upper_c(q, post.decls@[c].ahead as nat), b) implies
                #[trigger] q.tab@[c]@[k] == Cell::Own
            by {
                let ahead = pre.decls@[c].ahead as nat;
                assert(spec_upper_c(q, ahead) == commit_reserved(pre, p, c));
                assert(commit_reserved(pre, p, c) <= spec_upper_c(p, ahead));
                assert(step_index(k, p.n as int, spec_upper_c(p, ahead), b));
                assert(p.tab@[c]@[k] == Cell::Own);
                lemma_commit_cell(pre, post, r, snaps, c, k);
            };
        }
    };
}

/// The commit keeps `content_inv`: the request it keeps running has the same device progress,
/// the positions it clears lie past it, and a block it maps is keyed over `r2`.
#[verifier::spinoff_prover]
#[verifier::rlimit(40)]
proof fn lemma_commit_content_inv(pre: Contexts, post: Contexts, r: int, snaps: Seq<usize>)
    requires
        pre.state_wf(),
        0 <= r <= usize::MAX,
        spec_commit(pre, post, r as usize, snaps),
    ensures
        post.content_inv(),
{
    reveal(spec_commit);
    reveal(Contexts::content_inv);
    let p = pre.reqs@[r];
    lemma_landing(pre, r);
    assert(pre.reqs@[r] == p);
    assert forall|rr: int| 0 <= rr < post.reqs@.len() && (#[trigger] post.reqs@[rr]).state == RequestState::Running implies {
        let req = post.reqs@[rr];
        let dn = spec_dev_n(req);
        let drec = spec_dev_rec(req);
        let b = post.block_size as int;
        &&& forall|c: int, i: int|
            0 <= c < post.decls@.len()
            && post.decls@[c].kind == Kind::Append
            && 0 <= i < dn
            && #[trigger] req.tab@[c]@[block_of(i, b)] == Cell::Own ==>
            req.pval@[c][block_of(i, b)][slot_of(i, b)] == Some(pos_content(
                post.ver as nat,
                c as nat,
                post.decls@[c].by_content,
                post.decls@[c].after as nat,
                drec,
                i,
            ))
        &&& forall|c: int, k: int|
            0 <= c < post.decls@.len()
            && post.decls@[c].kind == Kind::Append
            && 0 <= k < post.num_indices as int ==>
            match #[trigger] req.tab@[c]@[k] {
                Cell::Shared(d) => d.0@ == spec_block_digest(
                    post.ver as nat,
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
            #[trigger] req.lval@[c] == Some(state_at(post.ver as nat, c as nat, drec, dn))
    } by {
        if rr != r {
            assert(post.reqs@[rr] == pre.reqs@[rr]);
        } else {
            let q = post.reqs@[r];
            let s = p.steps@[0];
            let r2 = s.record@;
            let m = s.committed_pos as int;
            let b = pre.block_size as int;
            lemma_commit_dev(pre, r, q);
            let dn = spec_dev_n(p);
            let drec = spec_dev_rec(p);
            assert(spec_dev_n(q) == dn && spec_dev_rec(q) == drec);

            assert forall|c: int, i: int|
                0 <= c < post.decls@.len()
                && post.decls@[c].kind == Kind::Append
                && 0 <= i < dn
                && #[trigger] q.tab@[c]@[block_of(i, b)] == Cell::Own implies
                q.pval@[c][block_of(i, b)][slot_of(i, b)] == Some(pos_content(
                    pre.ver as nat,
                    c as nat,
                    pre.decls@[c].by_content,
                    pre.decls@[c].after as nat,
                    drec,
                    i,
                ))
            by {
                let k = block_of(i, b);
                let j = slot_of(i, b);
                assert(i < pre.max_len as int);
                lemma_div_mod_bounds(i, b, pre.max_len as int, ((pre.max_len as int) + b - 1) / b);
                assert(k < pre.num_indices as int) by (nonlinear_arith)
                    requires k * b <= i, i < pre.max_len as int, pre.max_len as int <= pre.num_indices as int * b, b >= 1;
                lemma_commit_cell(pre, post, r, snaps, c, k);
                assert(p.tab@[c]@[k] == Cell::Own);
                let ahead = pre.decls@[c].ahead as nat;
                assert(spec_written_max(m, commit_rest(p), ahead) >= dn);
                assert(!commit_clear(pre, p, c, k, j));
                assert(q.pval@[c][k][j] == p.pval@[c][k][j]);
            };
            assert forall|c: int, k: int|
                0 <= c < post.decls@.len()
                && post.decls@[c].kind == Kind::Append
                && 0 <= k < post.num_indices as int implies
                match #[trigger] q.tab@[c]@[k] {
                    Cell::Shared(d) => d.0@ == spec_block_digest(
                        pre.ver as nat,
                        c as nat,
                        pre.decls@[c].by_content,
                        pre.decls@[c].after as nat,
                        q.salt@,
                        r2,
                        p.inputs@,
                        k,
                        pre.block_size as nat,
                    ),
                    _ => true,
                }
            by {
                lemma_commit_cell(pre, post, r, snaps, c, k);
                if let Cell::Shared(d) = q.tab@[c]@[k] {
                    if p.tab@[c]@[k] == q.tab@[c]@[k] {
                        // A block it held: keyed over the old record, which `r2` extends past it.
                        let decl = pre.decls@[c];
                        assert(pre.decl_ok(decl));
                        assert((k + 1) * b <= p.n as int);
                        assert(k >= 0);
                        lemma_block_digest_prefix(
                            pre.ver as nat, c as nat, decl.by_content, decl.after as nat, p.salt@, p.rec@, r2, p.inputs@, k, b as nat);
                        assert(r2.subrange(0, p.rec@.len() as int) =~= p.rec@);
                    }
                }
            };
        }
    };
}

/// The commit keeps `retained_inv` (C2): what the window reads at `m` was held at `n`, or
/// reserved past it.
#[verifier::spinoff_prover]
proof fn lemma_commit_retained_inv(pre: Contexts, post: Contexts, r: int, snaps: Seq<usize>)
    requires
        pre.state_wf(),
        0 <= r <= usize::MAX,
        spec_commit(pre, post, r as usize, snaps),
    ensures
        post.retained_inv(),
{
    reveal(spec_commit);
    reveal(Contexts::retained_inv);
    reveal(Contexts::step_inv);
    let p = pre.reqs@[r];
    lemma_landing(pre, r);
    assert(pre.reqs@[r] == p);
    assert forall|rr: int| 0 <= rr < post.reqs@.len() && (#[trigger] post.reqs@[rr]).state == RequestState::Running implies {
        let req = post.reqs@[rr];
        forall|c: int, i: int|
            0 <= c < post.decls@.len()
            && post.decls@[c].kind == Kind::Append
            && 0 <= i < req.n as int
            && reads_pos(post.decls@[c].window as nat, req.n as nat, i as nat) ==>
            #[trigger] req.tab@[c]@[block_of(i, post.block_size as int)] != Cell::Empty
    } by {
        if rr != r {
            assert(post.reqs@[rr] == pre.reqs@[rr]);
        } else {
            let q = post.reqs@[r];
            let b = pre.block_size as int;
            let m = p.steps@[0].committed_pos as int;
            assert forall|c: int, i: int|
                0 <= c < post.decls@.len()
                && post.decls@[c].kind == Kind::Append
                && 0 <= i < q.n as int
                && reads_pos(post.decls@[c].window as nat, q.n as nat, i as nat) implies
                #[trigger] q.tab@[c]@[block_of(i, b)] != Cell::Empty
            by {
                let k = block_of(i, b);
                let w = pre.decls@[c].window as int;
                let ahead = pre.decls@[c].ahead as nat;
                lemma_div_mod_bounds(i, b, pre.max_len as int, ((pre.max_len as int) + b - 1) / b);
                assert(k * b <= i < (k + 1) * b);
                assert(pre.max_len as int <= pre.num_indices as int * b);
                assert(k < pre.num_indices as int) by (nonlinear_arith)
                    requires k * b <= i, i < pre.max_len as int, pre.max_len as int <= pre.num_indices as int * b, b >= 1;
                lemma_commit_cell(pre, post, r, snaps, c, k);
                assert(!commit_passed(pre, p, c, k));
                assert(commit_reserved(pre, p, c) >= m);
                if i < p.n as int {
                    assert(reads_pos(w as nat, p.n as nat, i as nat));
                    assert(p.tab@[c]@[block_of(i, b)] != Cell::Empty);
                } else {
                    assert(spec_upper_c(p, ahead) >= spec_upper(p));
                    assert(step_index(k, p.n as int, spec_upper_c(p, ahead), b));
                    assert(p.tab@[c]@[k] == Cell::Own);
                }
            };
        }
    };
}

} // verus!

//! The held ranges of one arena, by offset: an extent tree of one level of leaves.
//!
//! An arena of a large cache holds hundreds of thousands of ranges, and every input that
//! places, moves, retires or returns one changes a few of them. [`Extents`] keeps them in order of
//! offset as a sequence of leaves, each an ordered run of at most [`LEAF`] ranges, as the extent
//! trees of file systems index a file's extents (ext4's `ext4_extent` tree; Mathur et al., "The
//! new ext4 filesystem", OLS 2007): a search descends from the leaves' last offsets to one leaf,
//! and a change rewrites that leaf alone, splitting it in two once it grows past [`LEAF`] ranges
//! and joining it to its successor once both are small. Placing, finding, retiring and
//! dropping a range therefore costs `O(log n + LEAF)` instead of rewriting every range.
//!
//! Each leaf also carries a mark: a leaf that holds a retired range is marked, so returning the
//! ranges of due retirements ([`Extents::compact`]) reads the marked leaves alone.
//!
//! The ledger states its steps over the ranges as one ordered sequence ([`Extents::view`]), so
//! the representation is invisible to its specification. The view of a tree whose leaves are
//! not as stated here (an empty leaf, an unmarked leaf that holds a retired range) is a
//! sequence that is not ordered; the ledger's invariant, which holds every arena's ranges
//! ordered, therefore implies its trees are well formed ([`Extents::lemma_wf`]).

use vstd::prelude::*;

use super::invariants::DueSet;
use super::{Held, Hold, Page};

#[cfg(verus_keep_ghost)]
use super::{
    apart, apart_all, free_in, held_end, is_due, lemma_free_without, lemma_ordered_before,
    lemma_ordered_unique, ordered, page_of,
};

verus! {

/// The most ranges a leaf holds: a leaf that grows past it splits into two halves.
const LEAF: usize = 256;

/// The ranges of a sequence of leaves, leaf after leaf.
pub(crate) open spec fn flat(s: Seq<Vec<Held>>) -> Seq<Held>
    decreases s.len(),
{
    if s.len() == 0 {
        Seq::empty()
    } else {
        flat(s.drop_last()) + s.last()@
    }
}

/// The place in [`flat`] of the first range of leaf `i`.
pub(crate) open spec fn start(s: Seq<Vec<Held>>, i: int) -> int {
    flat(s.take(i)).len() as int
}

/// Whether the hold is a retirement's.
pub(crate) open spec fn is_retired(h: Hold) -> bool {
    match h {
        Hold::Retired { .. } => true,
        _ => false,
    }
}

/// The ranges ordered by offset: leaves in order, each holding between 1 and about [`LEAF`]
/// ranges.
#[derive(Debug)]
pub(crate) struct Extents {
    leaves: Vec<Vec<Held>>,
    /// Per leaf, whether it may hold a retired range: a leaf that holds one is marked.
    retired: Vec<bool>,
}

/// The range that stands in a malformed tree's view: no ordered sequence holds an empty range.
pub(crate) open spec fn malformed() -> Seq<Held> {
    seq![Held { offset: 0, bytes: 0, align: 0, hold: Hold::Live(0) }]
}

/// Leaves that are not empty, one mark each, and every leaf that holds a retired range marked.
pub(crate) open spec fn leaves_wf(leaves: Seq<Vec<Held>>, retired: Seq<bool>) -> bool {
    &&& leaves.len() == retired.len()
    &&& forall|i: int| 0 <= i < leaves.len() ==> (#[trigger] leaves[i])@.len() > 0
    &&& forall|i: int, j: int|
        0 <= i < leaves.len() && 0 <= j < leaves[i]@.len() && !retired[i] ==> !is_retired(
            (#[trigger] leaves[i]@[j]).hold,
        )
}

impl Default for Extents {
    fn default() -> (t: Extents)
        ensures
            t@ == Seq::<Held>::empty(),
    {
        Extents::new()
    }
}

impl View for Extents {
    type V = Seq<Held>;

    /// The ranges, in order of offset; a malformed tree's is not ordered.
    closed spec fn view(&self) -> Seq<Held> {
        if leaves_wf(self.leaves@, self.retired@) {
            flat(self.leaves@)
        } else {
            malformed()
        }
    }
}

// ---------------------------------------------------------------------------------------------
// The ranges of a sequence of leaves
// ---------------------------------------------------------------------------------------------

proof fn lemma_flat_add(a: Seq<Vec<Held>>, b: Seq<Vec<Held>>)
    ensures
        flat(a + b) == flat(a) + flat(b),
    decreases b.len(),
{
    if b.len() == 0 {
        assert(a + b =~= a);
        assert(flat(a) + flat(b) =~= flat(a));
    } else {
        lemma_flat_add(a, b.drop_last());
        assert((a + b).drop_last() =~= a + b.drop_last());
        assert((a + b).last() == b.last());
        assert(flat(a) + flat(b.drop_last()) + b.last()@ =~= flat(a) + (flat(b.drop_last()) + b.last()@));
    }
}

proof fn lemma_flat_one(t: Vec<Held>)
    ensures
        flat(seq![t]) == t@,
{
    let s = seq![t];
    assert(s.drop_last() =~= Seq::<Vec<Held>>::empty());
    assert(flat(s.drop_last()) == Seq::<Held>::empty());
    assert(s.last() == t);
    assert(flat(s) == flat(s.drop_last()) + s.last()@);
    assert(Seq::<Held>::empty() + t@ =~= t@);
}

/// Leaves that stay as they were but leaf `i`, which holds a range and is marked if it holds a
/// retired one, are well formed.
proof fn lemma_leaf_changed(s: Seq<Vec<Held>>, r0: Seq<bool>, i: int, u: Seq<Vec<Held>>, r1: Seq<bool>)
    requires
        leaves_wf(s, r0),
        0 <= i < s.len(),
        u.len() == s.len(),
        r1.len() == r0.len(),
        forall|k: int| 0 <= k < s.len() && k != i ==> u[k] == s[k] && r1[k] == r0[k],
        u[i]@.len() > 0,
        !r1[i] ==> forall|q: int| 0 <= q < u[i]@.len() ==> !is_retired((#[trigger] u[i]@[q]).hold),
    ensures
        leaves_wf(u, r1),
{
    assert forall|k: int| 0 <= k < u.len() implies (#[trigger] u[k])@.len() > 0 by {
        if k != i {
            assert(u[k] == s[k]);
        }
    };
    assert forall|k: int, q: int|
        0 <= k < u.len() && 0 <= q < u[k]@.len() && !r1[k] implies !is_retired((#[trigger] u[k]@[q]).hold) by {
        if k != i {
            assert(u[k] == s[k]);
            assert(r1[k] == r0[k]);
        }
    };
}

proof fn lemma_flat_push(s: Seq<Vec<Held>>, t: Vec<Held>)
    ensures
        flat(s.push(t)) == flat(s) + t@,
{
    assert(s.push(t).drop_last() =~= s);
}

/// The ranges of `s` are those before leaf `i`, then its own, then those after it.
proof fn lemma_flat_at(s: Seq<Vec<Held>>, i: int)
    requires
        0 <= i < s.len(),
    ensures
        flat(s) == flat(s.take(i)) + s[i]@ + flat(s.skip(i + 1)),
{
    assert(s =~= s.take(i) + seq![s[i]] + s.skip(i + 1));
    lemma_flat_add(s.take(i) + seq![s[i]], s.skip(i + 1));
    lemma_flat_add(s.take(i), seq![s[i]]);
    lemma_flat_one(s[i]);
}

/// Range `j` of leaf `i` is range `start(s, i) + j` of the whole, and leaf `i + 1` starts where
/// leaf `i` ends.
proof fn lemma_index(s: Seq<Vec<Held>>, i: int)
    requires
        0 <= i < s.len(),
    ensures
        0 <= start(s, i),
        start(s, i) + s[i]@.len() == start(s, i + 1),
        start(s, i + 1) <= flat(s).len(),
        forall|j: int| 0 <= j < s[i]@.len() ==> flat(s)[start(s, i) + j] == #[trigger] s[i]@[j],
{
    lemma_flat_at(s, i);
    assert(s.take(i + 1).drop_last() =~= s.take(i));
    assert(s.take(i + 1).last() == s[i]);
}

/// Leaves start in order, the last at the end of the whole.
proof fn lemma_start_le(s: Seq<Vec<Held>>, a: int, b: int)
    requires
        0 <= a <= b <= s.len(),
    ensures
        start(s, a) <= start(s, b),
        start(s, s.len() as int) == flat(s).len(),
        start(s, 0) == 0,
{
    assert(s.take(b) =~= s.take(a) + s.subrange(a, b));
    lemma_flat_add(s.take(a), s.subrange(a, b));
    assert(s.take(s.len() as int) =~= s);
    assert(s.take(0) =~= Seq::<Vec<Held>>::empty());
}

/// The ranges of `s` with leaf `i` replaced by `t`.
proof fn lemma_flat_update(s: Seq<Vec<Held>>, i: int, t: Vec<Held>)
    requires
        0 <= i < s.len(),
    ensures
        flat(s.update(i, t)) == flat(s.take(i)) + t@ + flat(s.skip(i + 1)),
        flat(s) == flat(s.take(i)) + s[i]@ + flat(s.skip(i + 1)),
{
    let u = s.update(i, t);
    lemma_flat_at(s, i);
    lemma_flat_at(u, i);
    assert(u.take(i) =~= s.take(i));
    assert(u.skip(i + 1) =~= s.skip(i + 1));
}

/// The ranges of `s` with leaf `i` replaced by the two leaves `l` and `r`.
proof fn lemma_flat_split(s: Seq<Vec<Held>>, i: int, l: Vec<Held>, r: Vec<Held>)
    requires
        0 <= i < s.len(),
    ensures
        flat(s.update(i, l).insert(i + 1, r)) == flat(s.take(i)) + (l@ + r@) + flat(s.skip(i + 1)),
{
    let u = s.update(i, l).insert(i + 1, r);
    assert(u =~= s.take(i) + seq![l, r] + s.skip(i + 1));
    lemma_flat_add(s.take(i) + seq![l, r], s.skip(i + 1));
    lemma_flat_add(s.take(i), seq![l, r]);
    assert(seq![l, r] =~= seq![l].push(r));
    lemma_flat_push(seq![l], r);
    lemma_flat_one(l);
}

/// The ranges of `s` with leaves `i` and `i + 1` replaced by the one leaf `t`.
proof fn lemma_flat_join(s: Seq<Vec<Held>>, i: int, t: Vec<Held>)
    requires
        0 <= i,
        i + 1 < s.len(),
    ensures
        flat(s.update(i, t).remove(i + 1)) == flat(s.take(i)) + t@ + flat(s.skip(i + 2)),
        flat(s) == flat(s.take(i)) + (s[i]@ + s[i + 1]@) + flat(s.skip(i + 2)),
{
    let u = s.update(i, t).remove(i + 1);
    assert(u =~= s.take(i) + seq![t] + s.skip(i + 2));
    lemma_flat_add(s.take(i) + seq![t], s.skip(i + 2));
    lemma_flat_add(s.take(i), seq![t]);
    lemma_flat_one(t);
    let pair = seq![s[i], s[i + 1]];
    assert(s =~= s.take(i) + pair + s.skip(i + 2));
    lemma_flat_add(s.take(i) + pair, s.skip(i + 2));
    lemma_flat_add(s.take(i), pair);
    assert(pair =~= seq![s[i]].push(s[i + 1]));
    lemma_flat_push(seq![s[i]], s[i + 1]);
    lemma_flat_one(s[i]);
}

/// The ranges of `s` without the empty leaf `i`.
proof fn lemma_flat_drop(s: Seq<Vec<Held>>, i: int)
    requires
        0 <= i < s.len(),
        s[i]@.len() == 0,
    ensures
        flat(s.remove(i)) == flat(s),
{
    let u = s.remove(i);
    assert(u =~= s.take(i) + s.skip(i + 1));
    lemma_flat_add(s.take(i), s.skip(i + 1));
    lemma_flat_at(s, i);
    assert(flat(s.take(i)) + s[i]@ =~= flat(s.take(i)));
}

/// An ordered sequence holds its parts in order.
proof fn lemma_ordered_part(p: Seq<Held>, t: Seq<Held>, q: Seq<Held>)
    requires
        ordered(p + t + q),
    ensures
        ordered(t),
{
    let w = p + t + q;
    assert forall|i: int| 0 <= i < t.len() implies (#[trigger] t[i]).bytes > 0 by {
        assert(w[p.len() + i] == t[i]);
    };
    assert forall|i: int, j: int| #![trigger t[i], t[j]] 0 <= i < j < t.len() implies held_end(t[i]) <= t[j].offset as int by {
        assert(w[p.len() + i] == t[i]);
        assert(w[p.len() + j] == t[j]);
    };
}

/// Two ordered sequences, every range of the first ending by `bound` and every range of the
/// second starting at or after it, are ordered one after the other.
proof fn lemma_ordered_concat(a: Seq<Held>, b: Seq<Held>, bound: int)
    requires
        ordered(a),
        ordered(b),
        forall|k: int| 0 <= k < a.len() ==> held_end(#[trigger] a[k]) <= bound,
        forall|k: int| 0 <= k < b.len() ==> bound <= (#[trigger] b[k]).offset as int,
    ensures
        ordered(a + b),
{
    let w = a + b;
    assert forall|i: int| 0 <= i < w.len() implies (#[trigger] w[i]).bytes > 0 by {
        if i >= a.len() {
            assert(w[i] == b[i - a.len()]);
        }
    };
    assert forall|i: int, j: int| #![trigger w[i], w[j]] 0 <= i < j < w.len() implies held_end(w[i]) <= w[j].offset as int by {
        if j < a.len() {
            assert(w[i] == a[i] && w[j] == a[j]);
        } else if i < a.len() {
            assert(w[i] == a[i] && w[j] == b[j - a.len()]);
        } else {
            assert(w[i] == b[i - a.len()] && w[j] == b[j - a.len()]);
        }
    };
}

/// In an ordered whole, the last range of an earlier leaf starts before that of a later one,
/// and every range of a leaf ends by the start of the next leaf's first.
proof fn lemma_leaves_ordered(s: Seq<Vec<Held>>, retired: Seq<bool>, k: int, m: int)
    requires
        leaves_wf(s, retired),
        ordered(flat(s)),
        0 <= k < m < s.len(),
    ensures
        s[k]@.last().offset < s[m]@.last().offset,
        forall|j: int| 0 <= j < s[k]@.len() ==> held_end(#[trigger] s[k]@[j]) <= s[m]@[0].offset as int,
{
    lemma_index(s, k);
    lemma_index(s, m);
    lemma_start_le(s, k + 1, m);
    let w = flat(s);
    let lk = s[k]@.len() - 1;
    let lm = s[m]@.len() - 1;
    assert(s[k]@.len() > 0 && s[m]@.len() > 0);
    assert(w[start(s, k) + lk] == s[k]@[lk]);
    assert(w[start(s, m) + lm] == s[m]@[lm]);
    assert(w[start(s, m) + 0] == s[m]@[0]);
    lemma_ordered_before(w, start(s, k) + lk, start(s, m) + lm);
    assert forall|j: int| 0 <= j < s[k]@.len() implies held_end(#[trigger] s[k]@[j]) <= s[m]@[0].offset as int by {
        assert(w[start(s, k) + j] == s[k]@[j]);
        lemma_ordered_before(w, start(s, k) + j, start(s, m));
    };
}

/// A leaf of an ordered whole is ordered.
proof fn lemma_leaf_ordered(s: Seq<Vec<Held>>, i: int)
    requires
        ordered(flat(s)),
        0 <= i < s.len(),
    ensures
        ordered(s[i]@),
{
    lemma_flat_at(s, i);
    lemma_ordered_part(flat(s.take(i)), s[i]@, flat(s.skip(i + 1)));
}

/// The ordered whole of a well-formed tree after `s[i]` became `t`, where `t` is `s[i]` with one
/// range changed, removed or added in place `j`: `flat(u) == f(flat(s))` at the matching place.
proof fn lemma_update_at(s: Seq<Vec<Held>>, i: int, t: Vec<Held>)
    requires
        0 <= i < s.len(),
    ensures
        flat(s.update(i, t)) == flat(s.take(i)) + t@ + flat(s.skip(i + 1)),
        flat(s) == flat(s.take(i)) + s[i]@ + flat(s.skip(i + 1)),
        start(s, i) == flat(s.take(i)).len(),
{
    lemma_flat_update(s, i, t);
}

/// The proof that `ordered(pre)` and the lower bound of `e`'s offset at `idx` make
/// `pre.insert(idx, e)` ordered, with the ranges of `pre` and `e`.
pub(crate) proof fn lemma_insert(pre: Seq<Held>, idx: int, e: Held)
    requires
        ordered(pre),
        0 <= idx <= pre.len(),
        e.bytes > 0,
        free_in(pre, e.offset as int, e.bytes as int),
        forall|k: int| 0 <= k < idx ==> (#[trigger] pre[k]).offset < e.offset,
        forall|k: int| idx <= k < pre.len() ==> (#[trigger] pre[k]).offset >= e.offset,
    ensures
        ordered(pre.insert(idx, e)),
        pre.insert(idx, e).len() == pre.len() + 1,
        forall|x: Held| pre.insert(idx, e).contains(x) <==> (pre.contains(x) || x == e),
{
    let t = pre.insert(idx, e);
    pre.insert_ensures(idx, e);
    assert forall|i: int| 0 <= i < t.len() implies (#[trigger] t[i]).bytes > 0 by {
        if i < idx {
            assert(t[i] == pre[i]);
        } else if i > idx {
            assert(t[(i - 1) + 1] == pre[i - 1]);
        }
    };
    assert forall|i: int, j: int|
        #![trigger t[i], t[j]]
        0 <= i < j < t.len() implies held_end(t[i]) <= t[j].offset as int by {
        if j < idx {
            assert(t[i] == pre[i] && t[j] == pre[j]);
        } else if j == idx {
            assert(t[i] == pre[i]);
            assert(apart(pre[i], e.offset as int, e.bytes as int));
        } else if i == idx {
            assert(t[(j - 1) + 1] == pre[j - 1]);
            assert(apart(pre[j - 1], e.offset as int, e.bytes as int));
            assert(pre[j - 1].offset >= e.offset);
            assert(pre[j - 1].bytes > 0);
        } else if i < idx {
            assert(t[i] == pre[i]);
            assert(t[(j - 1) + 1] == pre[j - 1]);
            lemma_ordered_before(pre, i, j - 1);
        } else {
            assert(t[(i - 1) + 1] == pre[i - 1]);
            assert(t[(j - 1) + 1] == pre[j - 1]);
            lemma_ordered_before(pre, i - 1, j - 1);
        }
    };
    assert forall|x: Held| t.contains(x) <==> (pre.contains(x) || x == e) by {
        if t.contains(x) {
            let k = choose|k: int| 0 <= k < t.len() && t[k] == x;
            if k < idx {
                assert(pre[k] == x);
            } else if k > idx {
                assert(t[(k - 1) + 1] == pre[k - 1]);
                assert(pre[k - 1] == x);
            }
        }
        if pre.contains(x) {
            let k = choose|k: int| 0 <= k < pre.len() && pre[k] == x;
            if k < idx {
                assert(t[k] == x);
            } else {
                assert(t[k + 1] == x);
            }
        }
        if x == e {
            assert(t[idx] == x);
        }
    };
}

/// `pre` with the hold of range `k` changed is ordered, holds what `pre` held but the old range
/// and holds the new one, and stays inside every bound `pre` was.
pub(crate) proof fn lemma_set_hold(pre: Seq<Held>, k: int, hold: Hold)
    requires
        ordered(pre),
        0 <= k < pre.len(),
    ensures
        ({
            let t = pre.update(k, Held { offset: pre[k].offset, bytes: pre[k].bytes, align: pre[k].align, hold });
            &&& ordered(t)
            &&& forall|bytes: u64| super::bounded(pre, bytes) ==> super::bounded(t, bytes)
            &&& forall|x: Held| #[trigger] t.contains(x) <==> ((pre.contains(x) && x != pre[k]) || x == t[k])
        }),
{
    let t = pre.update(k, Held { offset: pre[k].offset, bytes: pre[k].bytes, align: pre[k].align, hold });
    assert forall|i: int, j: int| #![trigger t[i], t[j]] 0 <= i < j < t.len() implies held_end(t[i]) <= t[j].offset as int by {
        lemma_ordered_before(pre, i, j);
    };
    assert forall|bytes: u64| super::bounded(pre, bytes) implies super::bounded(t, bytes) by {
        assert forall|i: int| 0 <= i < t.len() implies super::within(#[trigger] t[i], bytes) by {
            assert(super::within(pre[i], bytes));
        };
    };
    assert forall|x: Held| #[trigger] t.contains(x) <==> ((pre.contains(x) && x != pre[k]) || x == t[k]) by {
        if t.contains(x) {
            let i = choose|i: int| 0 <= i < t.len() && t[i] == x;
            if i != k {
                assert(pre[i] == x);
                super::lemma_ordered_distinct(pre, i, k);
            }
        }
        if pre.contains(x) && x != pre[k] {
            let i = choose|i: int| 0 <= i < pre.len() && pre[i] == x;
            assert(t[i] == x);
        }
        if x == t[k] {
            assert(t.contains(t[k]));
        }
    };
}

/// `pre` without range `k` is ordered, holds what `pre` held but that range, whose bytes are
/// free in it, and stays inside every bound `pre` was.
pub(crate) proof fn lemma_remove(pre: Seq<Held>, k: int)
    requires
        ordered(pre),
        0 <= k < pre.len(),
    ensures
        ({
            let t = pre.remove(k);
            let gone = pre[k];
            &&& ordered(t)
            &&& forall|bytes: u64| super::bounded(pre, bytes) ==> super::bounded(t, bytes)
            &&& forall|x: Held| #[trigger] t.contains(x) <==> (pre.contains(x) && x != gone)
            &&& free_in(t, gone.offset as int, gone.bytes as int)
        }),
{
    let t = pre.remove(k);
    let gone = pre[k];
    pre.remove_ensures(k);
    assert forall|i: int| 0 <= i < t.len() implies (#[trigger] t[i]).bytes > 0 by {
        if i < k {
            assert(t[i] == pre[i]);
        } else {
            assert(t[i] == pre[i + 1]);
        }
    };
    assert forall|i: int, j: int| #![trigger t[i], t[j]] 0 <= i < j < t.len() implies held_end(t[i]) <= t[j].offset as int by {
        let pi = if i < k { i } else { i + 1 };
        let pj = if j < k { j } else { j + 1 };
        assert(t[i] == pre[pi] && t[j] == pre[pj]);
        lemma_ordered_before(pre, pi, pj);
    };
    assert forall|bytes: u64| super::bounded(pre, bytes) implies super::bounded(t, bytes) by {
        assert forall|i: int| 0 <= i < t.len() implies super::within(#[trigger] t[i], bytes) by {
            if i < k {
                assert(t[i] == pre[i]);
            } else {
                assert(t[i] == pre[i + 1]);
            }
        };
    };
    assert forall|x: Held| #[trigger] t.contains(x) <==> (pre.contains(x) && x != gone) by {
        if t.contains(x) {
            let i = choose|i: int| 0 <= i < t.len() && t[i] == x;
            let pi = if i < k { i } else { i + 1 };
            assert(pre[pi] == x);
            super::lemma_ordered_distinct(pre, pi, k);
        }
        if pre.contains(x) && x != gone {
            let i = choose|i: int| 0 <= i < pre.len() && pre[i] == x;
            if i < k {
                assert(t[i] == x);
            } else {
                assert(i != k);
                assert(t[i - 1] == x);
            }
        }
    };
    assert forall|y: Held| t.contains(y) implies pre.contains(y) && y.offset != gone.offset by {
        let i = choose|i: int| 0 <= i < t.len() && t[i] == y;
        let pi = if i < k { i } else { i + 1 };
        assert(pre[pi] == y);
        super::lemma_ordered_distinct(pre, pi, k);
    };
    assert(pre.contains(gone));
    lemma_free_without(pre, t, gone);
}

fn is_retired_exec(h: Hold) -> (yes: bool)
    ensures
        yes == is_retired(h),
{
    match h {
        Hold::Retired { .. } => true,
        _ => false,
    }
}

/// Whether `leaf` holds a retired range.
fn holds_retired(leaf: &Vec<Held>) -> (yes: bool)
    ensures
        !yes ==> forall|j: int| 0 <= j < leaf@.len() ==> !is_retired((#[trigger] leaf@[j]).hold),
{
    let mut j: usize = 0;
    while j < leaf.len()
        invariant
            0 <= j <= leaf@.len(),
            forall|m: int| 0 <= m < j ==> !is_retired((#[trigger] leaf@[m]).hold),
        decreases leaf@.len() - j,
    {
        if is_retired_exec(leaf[j].hold) {
            return true;
        }
        j = j + 1;
    }
    false
}

/// Every range starts before `x` when every leaf's last does.
proof fn lemma_seek_end(s: Seq<Vec<Held>>, retired: Seq<bool>, x: u64)
    requires
        leaves_wf(s, retired),
        ordered(flat(s)),
        forall|k: int| 0 <= k < s.len() ==> (#[trigger] s[k])@.last().offset < x,
    ensures
        forall|k: int| 0 <= k < flat(s).len() ==> (#[trigger] flat(s)[k]).offset < x,
{
    let w = flat(s);
    lemma_start_le(s, 0, s.len() as int);
    if s.len() == 0 {
        assert(s =~= Seq::<Vec<Held>>::empty());
        assert(w.len() == 0);
    } else {
        let n = s.len() as int;
        lemma_index(s, n - 1);
        lemma_start_le(s, n, n);
        let l = s[n - 1]@.len() - 1;
        assert(w[start(s, n - 1) + l] == s[n - 1]@[l]);
        assert(start(s, n - 1) + l == w.len() - 1);
        assert forall|k: int| 0 <= k < w.len() implies (#[trigger] w[k]).offset < x by {
            if k < w.len() - 1 {
                lemma_ordered_before(w, k, w.len() - 1);
            }
        };
    }
}

/// The first range at or after `x` is place `j` of leaf `i`, the first leaf whose last starts at
/// or after `x`.
proof fn lemma_seek_in(s: Seq<Vec<Held>>, retired: Seq<bool>, x: u64, i: int, j: int)
    requires
        leaves_wf(s, retired),
        ordered(flat(s)),
        0 <= i < s.len(),
        forall|k: int| 0 <= k < i ==> (#[trigger] s[k])@.last().offset < x,
        s[i]@.last().offset >= x,
        0 <= j <= s[i]@.len(),
        forall|k: int| 0 <= k < j ==> (#[trigger] s[i]@[k]).offset < x,
        forall|k: int| j <= k < s[i]@.len() ==> (#[trigger] s[i]@[k]).offset >= x,
    ensures
        j < s[i]@.len(),
        0 <= start(s, i) + j <= flat(s).len(),
        forall|k: int| 0 <= k < start(s, i) + j ==> (#[trigger] flat(s)[k]).offset < x,
        forall|k: int| start(s, i) + j <= k < flat(s).len() ==> (#[trigger] flat(s)[k]).offset >= x,
{
    let w = flat(s);
    let n = s.len() as int;
    let leaf = s[i]@;
    lemma_index(s, i);
    lemma_start_le(s, i + 1, n);
    assert(leaf.len() > 0);
    assert(leaf[leaf.len() - 1].offset >= x);
    let g = start(s, i) + j;
    assert forall|k: int| 0 <= k < g implies (#[trigger] w[k]).offset < x by {
        if k >= start(s, i) {
            assert(w[start(s, i) + (k - start(s, i))] == leaf[k - start(s, i)]);
        } else {
            // `k` lies in a leaf before `i`, whose last range starts before `x`.
            assert(i > 0) by {
                if i == 0 {
                    lemma_start_le(s, 0, 0);
                }
            };
            lemma_index(s, i - 1);
            let p = s[i - 1]@;
            assert(w[start(s, i - 1) + (p.len() - 1)] == p[p.len() - 1]);
            assert(p.last().offset < x);
            if k < start(s, i - 1) + (p.len() - 1) {
                lemma_ordered_before(w, k, start(s, i - 1) + (p.len() - 1));
            }
        }
    };
    assert forall|k: int| g <= k < w.len() implies (#[trigger] w[k]).offset >= x by {
        if k < start(s, i) + leaf.len() {
            assert(w[start(s, i) + (k - start(s, i))] == leaf[k - start(s, i)]);
        } else {
            let l = leaf.len() - 1;
            assert(w[start(s, i) + l] == leaf[l]);
            lemma_ordered_before(w, start(s, i) + l, k);
        }
    };
}

/// The place of the range that starts at `offset`; in an ordered sequence it is the one place.
pub(crate) open spec fn place(s: Seq<Held>, offset: u64) -> int {
    choose|k: int| 0 <= k < s.len() && s[k].offset == offset
}

/// In an ordered sequence, the range at `k` is the one at the place of its offset.
pub(crate) proof fn lemma_place(s: Seq<Held>, k: int)
    requires
        ordered(s),
        0 <= k < s.len(),
    ensures
        place(s, s[k].offset) == k,
{
    let p = place(s, s[k].offset);
    assert(0 <= p < s.len() && s[p].offset == s[k].offset);
    lemma_ordered_unique(s, p, k);
}

impl Extents {
    /// A tree whose view is ordered is well formed, and its view is its leaves' ranges.
    proof fn lemma_wf(&self)
        requires
            ordered(self@),
        ensures
            leaves_wf(self.leaves@, self.retired@),
            self@ == flat(self.leaves@),
    {
        if !leaves_wf(self.leaves@, self.retired@) {
            assert(malformed()[0].bytes == 0);
        }
    }

    /// No range.
    pub(crate) fn new() -> (t: Extents)
        ensures
            t@ == Seq::<Held>::empty(),
    {
        let t = Extents { leaves: Vec::new(), retired: Vec::new() };
        proof {
            assert(leaves_wf(t.leaves@, t.retired@));
        }
        t
    }

    /// Whether no range is held.
    pub(crate) fn is_empty(&self) -> (yes: bool)
        ensures
            ordered(self@) ==> (yes == (self@.len() == 0)),
    {
        proof {
            if ordered(self@) {
                self.lemma_wf();
                if self.leaves@.len() > 0 {
                    lemma_index(self.leaves@, 0);
                    lemma_start_le(self.leaves@, 1, self.leaves@.len() as int);
                } else {
                    assert(self.leaves@ =~= Seq::<Vec<Held>>::empty());
                }
            }
        }
        self.leaves.len() == 0
    }

    /// Number of leaves in this extent tree (spec).
    pub(crate) closed spec fn leaf_count_spec(&self) -> nat {
        self.leaves@.len()
    }

    /// Ranges in leaf `i` (spec).
    pub(crate) closed spec fn leaf_spec(&self, i: int) -> Seq<Held> {
        self.leaves@[i]@
    }

    /// Flat starting index of leaf `i` inside `self@` (spec).
    pub(crate) closed spec fn leaf_start_spec(&self, i: int) -> int {
        start(self.leaves@, i)
    }

    /// Number of leaves in this extent tree.
    pub(crate) fn leaf_count(&self) -> (n: usize)
        ensures
            n as nat == self.leaf_count_spec(),
    {
        self.leaves.len()
    }

    /// Borrowed slice of ranges held in leaf `i`, without copying the tree.
    pub(crate) fn leaf_at(&self, i: usize) -> (leaf: &[Held])
        requires
            (i as nat) < self.leaf_count_spec(),
        ensures
            leaf@ == self.leaf_spec(i as int),
    {
        self.leaves[i].as_slice()
    }

    /// Exposes the exact partition of `self@` into leaves `0..self.leaf_count_spec()` so callers
    /// can scan leaves forward or backward in place without copying `self@`.
    pub(crate) proof fn lemma_leaf_partition(&self)
        requires
            ordered(self@),
        ensures
            self.leaf_start_spec(0) == 0,
            self.leaf_start_spec(self.leaf_count_spec() as int) == self@.len(),
            forall|i: int| 0 <= i < self.leaf_count_spec() ==> {
                &&& 0 <= self.leaf_start_spec(i)
                &&& self.leaf_start_spec(i) + (#[trigger] self.leaf_spec(i)).len() == self.leaf_start_spec(i + 1)
                &&& self.leaf_start_spec(i + 1) <= self@.len()
                &&& forall|j: int| 0 <= j < self.leaf_spec(i).len()
                    ==> self@[self.leaf_start_spec(i) + j] == #[trigger] self.leaf_spec(i)[j]
            },
            forall|a: int, b: int| 0 <= a <= b <= self.leaf_count_spec()
                ==> self.leaf_start_spec(a) <= self.leaf_start_spec(b),
    {
        self.lemma_wf();
        let s = self.leaves@;
        lemma_start_le(s, 0, s.len() as int);
        assert forall|i: int| 0 <= i < s.len() implies {
            &&& 0 <= start(s, i)
            &&& start(s, i) + (#[trigger] s[i]@).len() == start(s, i + 1)
            &&& start(s, i + 1) <= flat(s).len()
            &&& forall|j: int| 0 <= j < s[i]@.len() ==> flat(s)[start(s, i) + j] == #[trigger] s[i]@[j]
        } by {
            lemma_index(s, i);
        };
        assert forall|a: int, b: int| 0 <= a <= b <= s.len() implies start(s, a) <= start(s, b) by {
            lemma_start_le(s, a, b);
        };
    }

    /// Up to `limit` held ranges starting at the first range with `offset >= cursor`, in offset
    /// order, in `O(log n + limit)` time. Returns `(batch, has_more, next_cursor)` where
    /// `has_more` is true iff another range follows `batch` and `next_cursor` is that next
    /// range's offset.
    pub(crate) fn held_from_bounded(&self, cursor: u64, limit: usize) -> (res: (Vec<Held>, bool, u64))
        requires
            ordered(self@),
        ensures
            res.0@.len() <= limit,
    {
        let (mut li, mut lj) = self.seek(cursor);
        let n = self.leaves.len();
        let mut v: Vec<Held> = Vec::new();
        if limit == 0 {
            if li < n {
                let next_off = self.leaves[li][lj].offset;
                return (v, true, next_off);
            }
            return (v, false, cursor);
        }
        while li < n && v.len() < limit
            invariant
                ordered(self@),
                leaves_wf(self.leaves@, self.retired@),
                n == self.leaves@.len(),
                li <= n,
                li < n ==> lj < self.leaves@[li as int]@.len(),
                v@.len() <= limit,
            decreases limit - v@.len(),
        {
            let leaf_len = self.leaves[li].len();
            let e = self.leaves[li][lj];
            v.push(e);
            lj = lj + 1;
            if lj >= leaf_len {
                li = li + 1;
                lj = 0;
            }
        }
        if li < n {
            let next_off = self.leaves[li][lj].offset;
            (v, true, next_off)
        } else {
            (v, false, cursor)
        }
    }

    /// Every held range reaching strictly past `bound_bytes` (`offset + bytes > bound_bytes`),
    /// in offset order, in `O(log n + |tail|)` time without scanning ranges wholly below
    /// `bound_bytes`.
    #[verifier::spinoff_prover]
    pub(crate) fn held_past(&self, bound_bytes: u64) -> (v: Vec<Held>)
        requires
            ordered(self@),
        ensures
            forall|k: int| 0 <= k < v@.len() ==> {
                &&& self@.contains(#[trigger] v@[k])
                &&& held_end(v@[k]) > bound_bytes as int
            },
            forall|k: int| 0 <= k < self@.len() && held_end(#[trigger] self@[k]) > bound_bytes as int
                ==> v@.contains(self@[k]),
    {
        let (i0, j0) = self.seek(bound_bytes);
        let ghost s = self.leaves@;
        let ghost g = start(s, i0 as int) + j0;
        let n = self.leaves.len();
        let mut v: Vec<Held> = Vec::new();
        let ghost mut pushed_pred = false;
        // At most one range starting before `bound_bytes` — the immediate predecessor at `g - 1`
        // — can straddle `bound_bytes`; every earlier range ends by `self@[g - 1].offset < bound_bytes`.
        let pred: Option<Held> = if i0 < n && j0 > 0 {
            let e = self.leaves[i0][j0 - 1];
            proof {
                self.lemma_at(i0 as int, j0 - 1);
            }
            Some(e)
        } else if (i0 < n && i0 > 0) || (i0 == n && n > 0) {
            let p = i0 - 1;
            let l = self.leaves[p].len();
            proof {
                assert(s[p as int]@.len() > 0);
                self.lemma_at(p as int, l - 1);
                lemma_index(s, p as int);
                if i0 < n {
                    lemma_index(s, i0 as int);
                } else {
                    lemma_start_le(s, n as int, n as int);
                }
            }
            Some(self.leaves[p][l - 1])
        } else {
            proof {
                if i0 < n {
                    lemma_start_le(s, 0, 0);
                }
            }
            None
        };
        if let Some(e) = pred {
            if (e.offset as u128) + (e.bytes as u128) > (bound_bytes as u128) {
                v.push(e);
                proof {
                    pushed_pred = true;
                }
            }
        }
        let ghost start_k: int = if pushed_pred { g - 1 } else { g };
        proof {
            assert(0 <= start_k <= g);
            assert(v@ =~= self@.subrange(start_k, g));
            if pushed_pred {
                assert(g > 0 && held_end(self@[g - 1]) > bound_bytes as int);
            } else if g > 0 {
                assert(held_end(self@[g - 1]) <= bound_bytes as int);
            }
        }
        if i0 < n {
            let mut j: usize = j0;
            while j < self.leaves[i0].len()
                invariant
                    ordered(self@),
                    leaves_wf(s, self.retired@),
                    self@ == flat(s),
                    s == self.leaves@,
                    n == s.len(),
                    i0 < n,
                    j0 <= j <= s[i0 as int]@.len(),
                    0 <= start_k <= g,
                    g == start(s, i0 as int) + j0,
                    v@ == self@.subrange(start_k, start(s, i0 as int) + j as int),
                decreases s[i0 as int]@.len() - j,
            {
                let e = self.leaves[i0][j];
                v.push(e);
                proof {
                    self.lemma_at(i0 as int, j as int);
                    assert(self@.subrange(start_k, start(s, i0 as int) + j as int).push(e)
                        =~= self@.subrange(start_k, start(s, i0 as int) + (j + 1) as int));
                }
                j = j + 1;
            }
            proof {
                lemma_index(s, i0 as int);
            }
            let mut li: usize = i0 + 1;
            while li < n
                invariant
                    ordered(self@),
                    leaves_wf(s, self.retired@),
                    self@ == flat(s),
                    s == self.leaves@,
                    n == s.len(),
                    i0 < li <= n,
                    0 <= start_k <= start(s, li as int) <= self@.len(),
                    v@ == self@.subrange(start_k, start(s, li as int)),
                decreases n - li,
            {
                let mut lj: usize = 0;
                while lj < self.leaves[li].len()
                    invariant
                        ordered(self@),
                        leaves_wf(s, self.retired@),
                        self@ == flat(s),
                        s == self.leaves@,
                        n == s.len(),
                        i0 < li < n,
                        0 <= lj <= s[li as int]@.len(),
                        0 <= start_k <= start(s, li as int),
                        start(s, li as int) + lj <= self@.len(),
                        v@ == self@.subrange(start_k, start(s, li as int) + lj as int),
                    decreases s[li as int]@.len() - lj,
                {
                    let e = self.leaves[li][lj];
                    v.push(e);
                    proof {
                        self.lemma_at(li as int, lj as int);
                        assert(self@.subrange(start_k, start(s, li as int) + lj as int).push(e)
                            =~= self@.subrange(start_k, start(s, li as int) + (lj + 1) as int));
                    }
                    lj = lj + 1;
                }
                proof {
                    lemma_index(s, li as int);
                }
                li = li + 1;
            }
            proof {
                lemma_start_le(s, n as int, n as int);
            }
        }
        proof {
            assert(v@ == self@.subrange(start_k, self@.len() as int));
            assert forall|m: int| 0 <= m < v@.len() implies {
                &&& self@.contains(#[trigger] v@[m])
                &&& held_end(v@[m]) > bound_bytes as int
            } by {
                let idx = start_k + m;
                assert(self@[idx] == v@[m]);
                if idx >= g {
                    assert(self@[idx].offset >= bound_bytes);
                    assert(self@[idx].bytes > 0);
                } else {
                    assert(pushed_pred && idx == g - 1);
                }
            };
            assert forall|k: int| 0 <= k < self@.len() && held_end(#[trigger] self@[k]) > bound_bytes as int
                implies v@.contains(self@[k]) by {
                if k < g - 1 {
                    lemma_ordered_before(self@, k, g - 1);
                    assert(self@[g - 1].offset < bound_bytes);
                    assert(false);
                }
                if k == g - 1 {
                    assert(pushed_pred);
                }
                assert(start_k <= k);
                assert(v@[k - start_k] == self@[k]);
            };
        }
        v
    }

    /// The ranges as one ordered vector.
    pub(crate) fn to_vec(&self) -> (v: Vec<Held>)
        ensures
            ordered(self@) ==> v@ == self@,
    {
        proof {
            if ordered(self@) {
                self.lemma_wf();
            }
        }
        let ghost s = self.leaves@;
        let mut v: Vec<Held> = Vec::new();
        let mut i: usize = 0;
        while i < self.leaves.len()
            invariant
                0 <= i <= s.len(),
                s == self.leaves@,
                v@ == flat(s.take(i as int)),
            decreases s.len() - i,
        {
            let mut j: usize = 0;
            while j < self.leaves[i].len()
                invariant
                    0 <= i < s.len(),
                    s == self.leaves@,
                    0 <= j <= s[i as int]@.len(),
                    v@ == flat(s.take(i as int)) + s[i as int]@.subrange(0, j as int),
                decreases s[i as int]@.len() - j,
            {
                v.push(self.leaves[i][j]);
                proof {
                    assert(s[i as int]@.subrange(0, j + 1) =~= s[i as int]@.subrange(0, j as int).push(s[i as int]@[j as int]));
                    assert(v@ =~= flat(s.take(i as int)) + s[i as int]@.subrange(0, j + 1));
                }
                j = j + 1;
            }
            proof {
                assert(s[i as int]@.subrange(0, j as int) =~= s[i as int]@);
                assert(s.take(i + 1).drop_last() =~= s.take(i as int));
                assert(s.take(i + 1).last() == s[i as int]);
            }
            i = i + 1;
        }
        proof {
            assert(s.take(i as int) =~= s);
        }
        v
    }

    /// The tree of the ordered ranges `v`, in leaves of half [`LEAF`] ranges.
    pub(crate) fn from_vec(v: &Vec<Held>) -> (t: Extents)
        requires
            ordered(v@),
        ensures
            t@ == v@,
    {
        let mut leaves: Vec<Vec<Held>> = Vec::new();
        let mut retired: Vec<bool> = Vec::new();
        let mut leaf: Vec<Held> = Vec::new();
        let mut marked = false;
        let mut k: usize = 0;
        while k < v.len()
            invariant
                0 <= k <= v@.len(),
                leaves_wf(leaves@, retired@),
                flat(leaves@) + leaf@ == v@.subrange(0, k as int),
                leaf@.len() < LEAF / 2,
                !marked ==> forall|j: int| 0 <= j < leaf@.len() ==> !is_retired((#[trigger] leaf@[j]).hold),
            decreases v@.len() - k,
        {
            if is_retired_exec(v[k].hold) {
                marked = true;
            }
            leaf.push(v[k]);
            proof {
                assert(v@.subrange(0, k + 1) =~= v@.subrange(0, k as int).push(v@[k as int]));
                assert(flat(leaves@) + leaf@ =~= v@.subrange(0, k + 1));
            }
            if leaf.len() == LEAF / 2 {
                let ghost before = leaves@;
                let mut full: Vec<Held> = Vec::new();
                core::mem::swap(&mut leaf, &mut full);
                leaves.push(full);
                retired.push(marked);
                marked = false;
                proof {
                    lemma_flat_push(before, full);
                    assert(leaves@ =~= before.push(full));
                    assert(retired@.len() == leaves@.len());
                    assert forall|i: int| 0 <= i < leaves@.len() implies (#[trigger] leaves@[i])@.len() > 0 by {
                        if i < before.len() {
                            assert(leaves@[i] == before[i]);
                        }
                    };
                    assert forall|i: int, j: int|
                        0 <= i < leaves@.len() && 0 <= j < leaves@[i]@.len() && !retired@[i] implies !is_retired(
                            (#[trigger] leaves@[i]@[j]).hold,
                        ) by {
                        if i < before.len() {
                            assert(leaves@[i] == before[i]);
                        }
                    };
                    assert(flat(leaves@) + leaf@ =~= flat(leaves@));
                }
            }
            k = k + 1;
        }
        if leaf.len() > 0 {
            let ghost before = leaves@;
            let ghost last = leaf;
            leaves.push(leaf);
            retired.push(marked);
            proof {
                lemma_flat_push(before, last);
                assert(leaves@ =~= before.push(last));
                assert forall|i: int| 0 <= i < leaves@.len() implies (#[trigger] leaves@[i])@.len() > 0 by {
                    if i < before.len() {
                        assert(leaves@[i] == before[i]);
                    }
                };
                assert forall|i: int, j: int|
                    0 <= i < leaves@.len() && 0 <= j < leaves@[i]@.len() && !retired@[i] implies !is_retired(
                        (#[trigger] leaves@[i]@[j]).hold,
                    ) by {
                    if i < before.len() {
                        assert(leaves@[i] == before[i]);
                    }
                };
            }
        } else {
            proof {
                assert(flat(leaves@) + leaf@ =~= flat(leaves@));
            }
        }
        proof {
            assert(v@.subrange(0, k as int) =~= v@);
        }
        Extents { leaves, retired }
    }

    /// The first leaf whose last range starts at or after `x`: every leaf before it lies wholly
    /// before `x`.
    fn leaf_lower(&self, x: u64) -> (i: usize)
        requires
            leaves_wf(self.leaves@, self.retired@),
            ordered(flat(self.leaves@)),
        ensures
            i <= self.leaves@.len(),
            forall|k: int| 0 <= k < i ==> (#[trigger] self.leaves@[k])@.last().offset < x,
            forall|k: int| i <= k < self.leaves@.len() ==> (#[trigger] self.leaves@[k])@.last().offset >= x,
    {
        let ghost s = self.leaves@;
        let mut lo: usize = 0;
        let mut hi: usize = self.leaves.len();
        while lo < hi
            invariant
                0 <= lo <= hi <= s.len(),
                s == self.leaves@,
                leaves_wf(s, self.retired@),
                ordered(flat(s)),
                forall|k: int| 0 <= k < lo ==> (#[trigger] s[k])@.last().offset < x,
                forall|k: int| hi <= k < s.len() ==> (#[trigger] s[k])@.last().offset >= x,
            decreases hi - lo,
        {
            let mid = lo + (hi - lo) / 2;
            let n = self.leaves[mid].len();
            proof {
                assert(s[mid as int]@.len() > 0);
            }
            if self.leaves[mid][n - 1].offset < x {
                proof {
                    assert forall|k: int| 0 <= k < mid + 1 implies (#[trigger] s[k])@.last().offset < x by {
                        if k < mid {
                            lemma_leaves_ordered(s, self.retired@, k, mid as int);
                        }
                    };
                }
                lo = mid + 1;
            } else {
                proof {
                    assert forall|k: int| mid <= k < s.len() implies (#[trigger] s[k])@.last().offset >= x by {
                        if k > mid {
                            lemma_leaves_ordered(s, self.retired@, mid as int, k);
                        }
                    };
                }
                hi = mid;
            }
        }
        lo
    }

    /// Where the first range at or after `x` lies: leaf `i` and place `j` in it, place `g` of the
    /// whole; `i` is the number of leaves, `j` 0 and `g` the number of ranges when every range
    /// starts before `x`.
    fn seek(&self, x: u64) -> (res: (usize, usize))
        requires
            ordered(self@),
        ensures
            leaves_wf(self.leaves@, self.retired@),
            self@ == flat(self.leaves@),
            res.0 <= self.leaves@.len(),
            res.0 < self.leaves@.len() ==> res.1 < self.leaves@[res.0 as int]@.len(),
            res.0 == self.leaves@.len() ==> res.1 == 0 && start(self.leaves@, res.0 as int) == self@.len(),
            0 <= start(self.leaves@, res.0 as int) + res.1 <= self@.len(),
            forall|k: int| 0 <= k < start(self.leaves@, res.0 as int) + res.1 ==> (#[trigger] self@[k]).offset < x,
            forall|k: int| start(self.leaves@, res.0 as int) + res.1 <= k < self@.len() ==> (#[trigger] self@[k]).offset >= x,
    {
        proof {
            self.lemma_wf();
        }
        let ghost s = self.leaves@;
        let ghost w = flat(s);
        let i = self.leaf_lower(x);
        if i == self.leaves.len() {
            proof {
                lemma_seek_end(s, self.retired@, x);
                lemma_start_le(s, i as int, i as int);
            }
            return (i, 0);
        }
        proof {
            lemma_leaf_ordered(s, i as int);
        }
        let j = super::lower(&self.leaves[i], x);
        proof {
            lemma_seek_in(s, self.retired@, x, i as int, j as int);
        }
        (i, j)
    }

    /// The range at place `g` of the whole, which is place `j` of leaf `i`.
    proof fn lemma_at(&self, i: int, j: int)
        requires
            leaves_wf(self.leaves@, self.retired@),
            self@ == flat(self.leaves@),
            0 <= i < self.leaves@.len(),
            0 <= j < self.leaves@[i]@.len(),
        ensures
            0 <= start(self.leaves@, i) + j < self@.len(),
            self@[start(self.leaves@, i) + j] == self.leaves@[i]@[j],
    {
        lemma_index(self.leaves@, i);
        lemma_start_le(self.leaves@, i + 1, self.leaves@.len() as int);
    }

    /// The range that starts at `offset`, and its place, if one does.
    pub(crate) fn find(&self, offset: u64) -> (res: Option<Held>)
        requires
            ordered(self@),
        ensures
            match res {
                Some(e) => 0 <= place(self@, offset) < self@.len() && self@[place(self@, offset)] == e && e.offset == offset,
                None => forall|k: int| 0 <= k < self@.len() ==> (#[trigger] self@[k]).offset != offset,
            },
    {
        let (i, j) = self.seek(offset);
        let ghost g = start(self.leaves@, i as int) + j;
        if i < self.leaves.len() && self.leaves[i][j].offset == offset {
            proof {
                self.lemma_at(i as int, j as int);
                lemma_place(self@, g);
            }
            Some(self.leaves[i][j])
        } else {
            proof {
                if i < self.leaves.len() {
                    self.lemma_at(i as int, j as int);
                }
                assert forall|k: int| 0 <= k < self@.len() implies (#[trigger] self@[k]).offset != offset by {
                    if k > g {
                        lemma_ordered_before(self@, g, k);
                    }
                };
            }
            None
        }
    }

    /// Whether the bytes `[offset, offset + bytes)` meet no range.
    pub(crate) fn fits(&self, offset: u64, bytes: u64) -> (ok: bool)
        requires
            ordered(self@),
            bytes > 0,
        ensures
            ok <==> free_in(self@, offset as int, bytes as int),
    {
        let (i, j) = self.seek(offset);
        let ghost g = start(self.leaves@, i as int) + j;
        let n = self.leaves.len();
        // The range before place `g`, which starts before `offset` and must end by it.
        let left = if i < n && j > 0 {
            let e = self.leaves[i][j - 1];
            proof {
                self.lemma_at(i as int, j - 1);
            }
            e.bytes <= offset - e.offset
        } else if (i < n && i > 0) || (i == n && n > 0) {
            let p = i - 1;
            let l = self.leaves[p].len();
            proof {
                assert(self.leaves@[p as int]@.len() > 0);
                self.lemma_at(p as int, l - 1);
                lemma_index(self.leaves@, p as int);
                if i < n {
                    lemma_index(self.leaves@, i as int);
                } else {
                    lemma_start_le(self.leaves@, n as int, n as int);
                }
            }
            let e = self.leaves[p][l - 1];
            e.bytes <= offset - e.offset
        } else {
            proof {
                if i < n {
                    lemma_start_le(self.leaves@, 0, 0);
                }
            }
            true
        };
        // The range at place `g`, which starts at or after `offset`: the bytes must end by it.
        let right = if i < n {
            proof {
                self.lemma_at(i as int, j as int);
            }
            let e = self.leaves[i][j];
            (offset as u128) + (bytes as u128) <= e.offset as u128
        } else {
            true
        };
        proof {
            let v = self@;
            let idx = g;
            assert(left <==> (idx == 0 || v[idx - 1].bytes <= offset - v[idx - 1].offset));
            assert(right <==> (idx == v.len() || (offset as u128) + (bytes as u128) <= v[idx].offset as u128));
            if left && right {
                assert forall|k: int| 0 <= k < v.len() implies apart(#[trigger] v[k], offset as int, bytes as int) by {
                    if k < idx - 1 {
                        lemma_ordered_before(v, k, idx - 1);
                    } else if k > idx {
                        lemma_ordered_before(v, idx, k);
                    }
                };
            }
            if !left {
                assert(!apart(v[idx - 1], offset as int, bytes as int));
            }
            if !right {
                assert(v[idx].bytes > 0);
                assert(!apart(v[idx], offset as int, bytes as int));
            }
        }
        left && right
    }

    /// The byte after the last range, or 0 with none.
    pub(crate) fn end(&self) -> (end: u64)
        requires
            ordered(self@),
            forall|i: int| 0 <= i < self@.len() ==> held_end(#[trigger] self@[i]) <= u64::MAX as int,
        ensures
            super::within_end(self@, end),
            self@.len() == 0 ==> end == 0,
            self@.len() > 0 ==> end as int == held_end(self@[self@.len() - 1]),
    {
        proof {
            self.lemma_wf();
        }
        let n = self.leaves.len();
        if n == 0 {
            proof {
                assert(self.leaves@ =~= Seq::<Vec<Held>>::empty());
                assert(self@ =~= Seq::<Held>::empty());
            }
            return 0;
        }
        let l = self.leaves[n - 1].len();
        proof {
            assert(self.leaves@[n - 1]@.len() > 0);
            self.lemma_at(n - 1, l - 1);
            lemma_index(self.leaves@, n - 1);
            lemma_start_le(self.leaves@, n as int, n as int);
        }
        let last = self.leaves[n - 1][l - 1];
        proof {
            let s = self@;
            let m = s.len() as int;
            assert(s[m - 1] == last);
            assert forall|i: int| 0 <= i < m implies held_end(#[trigger] s[i]) <= held_end(s[m - 1]) by {
                if i < m - 1 {
                    lemma_ordered_before(s, i, m - 1);
                }
            };
            assert(held_end(last) <= u64::MAX as int);
        }
        last.offset + last.bytes
    }

    /// Splits leaf `i` into two halves; the ranges stay as they were.
    fn split(&mut self, i: usize)
        requires
            leaves_wf(old(self).leaves@, old(self).retired@),
            i < old(self).leaves@.len(),
            i < usize::MAX,
            old(self).leaves@[i as int]@.len() >= 2,
        ensures
            leaves_wf(final(self).leaves@, final(self).retired@),
            flat(final(self).leaves@) == flat(old(self).leaves@),
    {
        let ghost s = self.leaves@;
        let ghost r0 = self.retired@;
        let half = self.leaves[i].len() / 2;
        let mut left: Vec<Held> = Vec::new();
        core::mem::swap(&mut left, &mut self.leaves[i]);
        let ghost whole = left@;
        let right = left.split_off(half);
        let marked = self.retired[i];
        proof {
            assert(whole =~= left@ + right@);
        }
        self.leaves.set(i, left);
        self.leaves.insert(i + 1, right);
        self.retired.insert(i + 1, marked);
        proof {
            let u = self.leaves@;
            assert(u =~= s.update(i as int, left).insert(i + 1, right));
            lemma_flat_split(s, i as int, left, right);
            lemma_flat_at(s, i as int);
            assert(flat(u) =~= flat(s));
            assert(self.retired@ =~= r0.insert(i + 1, marked));
            assert forall|k: int| 0 <= k < u.len() implies (#[trigger] u[k])@.len() > 0 by {
                if k < i {
                    assert(u[k] == s[k]);
                } else if k > i + 1 {
                    assert(u[k] == s[k - 1]);
                }
            };
            assert forall|k: int, j: int|
                0 <= k < u.len() && 0 <= j < u[k]@.len() && !self.retired@[k] implies !is_retired(
                    (#[trigger] u[k]@[j]).hold,
                ) by {
                if k < i {
                    assert(u[k] == s[k]);
                    assert(self.retired@[k] == r0[k]);
                } else if k == i {
                    assert(u[k]@[j] == whole[j]);
                    assert(s[i as int]@[j] == whole[j]);
                } else if k == i + 1 {
                    assert(u[k]@[j] == whole[half + j]);
                    assert(s[i as int]@[half + j] == whole[half + j]);
                } else {
                    assert(u[k] == s[k - 1]);
                    assert(self.retired@[k] == r0[k - 1]);
                }
            };
        }
    }

    /// Adds `e`, whose bytes meet no range, at its place in order.
    pub(crate) fn insert(&mut self, e: Held)
        requires
            ordered(old(self)@),
            e.bytes > 0,
            free_in(old(self)@, e.offset as int, e.bytes as int),
        ensures
            ordered(final(self)@),
            final(self)@.len() == old(self)@.len() + 1,
            forall|x: Held| final(self)@.contains(x) <==> (old(self)@.contains(x) || x == e),
    {
        let ghost pre = self@;
        let (i0, j0) = self.seek(e.offset);
        let ghost s0 = self.leaves@;
        let ghost g = start(s0, i0 as int) + j0;
        let n = self.leaves.len();
        if n == 0 {
            self.insert_first(e);
            proof {
                assert(pre.insert(g, e) =~= seq![e]);
            }
        } else {
            let (i, j) = if i0 < n {
                (i0, j0)
            } else {
                (n - 1, self.leaves[n - 1].len())
            };
            proof {
                lemma_index(self.leaves@, i as int);
                if i0 == n {
                    lemma_start_le(self.leaves@, n as int, n as int);
                }
            }
            let grown = self.insert_in(i, j, e, Ghost(g));
            if grown > LEAF {
                self.split(i);
            }
            proof {
                self.lemma_wf_view();
                assert(pre == flat(s0));
            }
        }
        proof {
            assert(self@ == pre.insert(g, e));
            lemma_insert(pre, g, e);
            assert(pre == old(self)@);
            assert forall|x: Held| #[trigger] self@.contains(x) <==> (old(self)@.contains(x) || x == e) by {
                super::lemma_contains_insert(pre, g, e, x);
            };
        }
    }

    /// Adds `e` to a tree of no leaves.
    fn insert_first(&mut self, e: Held)
        requires
            ordered(old(self)@),
            old(self).leaves@.len() == 0,
        ensures
            final(self)@ == seq![e],
            old(self)@ == Seq::<Held>::empty(),
    {
        proof {
            self.lemma_wf();
            assert(self.leaves@ =~= Seq::<Vec<Held>>::empty());
        }
        let mut leaf: Vec<Held> = Vec::new();
        leaf.push(e);
        self.leaves.push(leaf);
        self.retired.push(is_retired_exec(e.hold));
        proof {
            assert(self.leaves@ =~= seq![leaf]);
            lemma_flat_one(leaf);
            assert(leaf@ =~= seq![e]);
            assert(leaves_wf(self.leaves@, self.retired@));
            self.lemma_wf_view();
        }
    }

    /// Adds `e` at place `j` of leaf `i`, which is place `g` of the whole; returns the leaf's
    /// new number of ranges.
    fn insert_in(&mut self, i: usize, j: usize, e: Held, Ghost(g): Ghost<int>) -> (grown: usize)
        requires
            leaves_wf(old(self).leaves@, old(self).retired@),
            i < old(self).leaves@.len(),
            j <= old(self).leaves@[i as int]@.len(),
            g == start(old(self).leaves@, i as int) + j,
        ensures
            leaves_wf(final(self).leaves@, final(self).retired@),
            flat(final(self).leaves@) == flat(old(self).leaves@).insert(g, e),
            i < final(self).leaves@.len(),
            grown == final(self).leaves@[i as int]@.len(),
            grown >= 2 || final(self).leaves@[i as int]@.len() >= 1,
    {
        let ghost s = self.leaves@;
        let ghost r0 = self.retired@;
        let mut leaf: Vec<Held> = Vec::new();
        core::mem::swap(&mut leaf, &mut self.leaves[i]);
        leaf.insert(j, e);
        let grown = leaf.len();
        self.leaves.set(i, leaf);
        if is_retired_exec(e.hold) {
            self.retired.set(i, true);
        }
        proof {
            let u = self.leaves@;
            assert(u =~= s.update(i as int, leaf));
            lemma_flat_update(s, i as int, leaf);
            assert(flat(u) =~= flat(s).insert(g, e));
            assert(!self.retired@[i as int] ==> forall|q: int| 0 <= q < u[i as int]@.len() ==> !is_retired((#[trigger] u[i as int]@[q]).hold)) by {
                if !self.retired@[i as int] {
                    assert forall|q: int| 0 <= q < u[i as int]@.len() implies !is_retired((#[trigger] u[i as int]@[q]).hold) by {
                        if q < j {
                            assert(u[i as int]@[q] == s[i as int]@[q]);
                        } else if q > j {
                            assert(u[i as int]@[q] == s[i as int]@[q - 1]);
                        }
                    };
                }
            };
            lemma_leaf_changed(s, r0, i as int, u, self.retired@);
        }
        grown
    }

    /// The view of a tree with well-formed leaves is their ranges.
    proof fn lemma_wf_view(&self)
        requires
            leaves_wf(self.leaves@, self.retired@),
        ensures
            self@ == flat(self.leaves@),
    {
    }

    /// Where range `k`, which starts at `offset`, lies: leaf `i`, place `j` in it.
    fn locate(&self, offset: u64, Ghost(k): Ghost<int>) -> (res: (usize, usize))
        requires
            ordered(self@),
            0 <= k < self@.len(),
            self@[k].offset == offset,
        ensures
            leaves_wf(self.leaves@, self.retired@),
            self@ == flat(self.leaves@),
            res.0 < self.leaves@.len(),
            res.1 < self.leaves@[res.0 as int]@.len(),
            k == start(self.leaves@, res.0 as int) + res.1,
            self@[k] == self.leaves@[res.0 as int]@[res.1 as int],
    {
        let (i, j) = self.seek(offset);
        proof {
            let g = start(self.leaves@, i as int) + j;
            if g < k {
                lemma_ordered_before(self@, g, k);
            }
            assert(g == k);
            assert(i < self.leaves@.len()) by {
                if i == self.leaves@.len() {
                    assert(g == self@.len());
                }
            };
            self.lemma_at(i as int, j as int);
        }
        (i, j)
    }

    /// Gives range `k`, which starts at `offset`, the hold `hold`.
    pub(crate) fn set_hold(&mut self, offset: u64, Ghost(k): Ghost<int>, hold: Hold)
        requires
            ordered(old(self)@),
            0 <= k < old(self)@.len(),
            old(self)@[k].offset == offset,
        ensures
            final(self)@ == old(self)@.update(
                k,
                Held { offset: old(self)@[k].offset, bytes: old(self)@[k].bytes, align: old(self)@[k].align, hold },
            ),
            ordered(final(self)@),
            forall|bytes: u64| super::bounded(old(self)@, bytes) ==> super::bounded(final(self)@, bytes),
            forall|x: Held| #[trigger] final(self)@.contains(x) <==> ((old(self)@.contains(x) && x != old(self)@[k]) || x == final(self)@[k]),
    {
        let ghost pre = self@;
        let (i, j) = self.locate(offset, Ghost(k));
        proof {
            lemma_set_hold(pre, k, hold);
        }
        let ghost s = self.leaves@;
        let ghost r0 = self.retired@;
        let mut leaf: Vec<Held> = Vec::new();
        core::mem::swap(&mut leaf, &mut self.leaves[i]);
        let e = leaf[j];
        leaf.set(j, Held { offset: e.offset, bytes: e.bytes, align: e.align, hold });
        self.leaves.set(i, leaf);
        if is_retired_exec(hold) {
            self.retired.set(i, true);
        }
        proof {
            let u = self.leaves@;
            let post = pre.update(k, Held { offset: pre[k].offset, bytes: pre[k].bytes, align: pre[k].align, hold });
            assert(u =~= s.update(i as int, leaf));
            lemma_flat_update(s, i as int, leaf);
            assert(flat(u) =~= post);
            assert(!self.retired@[i as int] ==> forall|q: int| 0 <= q < u[i as int]@.len() ==> !is_retired((#[trigger] u[i as int]@[q]).hold)) by {
                if !self.retired@[i as int] {
                    assert forall|q: int| 0 <= q < u[i as int]@.len() implies !is_retired((#[trigger] u[i as int]@[q]).hold) by {
                        if q != j {
                            assert(u[i as int]@[q] == s[i as int]@[q]);
                        }
                    };
                }
            };
            lemma_leaf_changed(s, r0, i as int, u, self.retired@);
            self.lemma_wf_view();
        }
    }

    /// Takes range `k`, which starts at `offset`, out; its bytes are free in what is left.
    pub(crate) fn remove(&mut self, offset: u64, Ghost(k): Ghost<int>) -> (gone: Held)
        requires
            ordered(old(self)@),
            0 <= k < old(self)@.len(),
            old(self)@[k].offset == offset,
        ensures
            gone == old(self)@[k],
            final(self)@ == old(self)@.remove(k),
            ordered(final(self)@),
            forall|bytes: u64| super::bounded(old(self)@, bytes) ==> super::bounded(final(self)@, bytes),
            forall|x: Held| #[trigger] final(self)@.contains(x) <==> (old(self)@.contains(x) && x != gone),
            free_in(final(self)@, gone.offset as int, gone.bytes as int),
    {
        let ghost pre = self@;
        let (i, j) = self.locate(offset, Ghost(k));
        proof {
            lemma_remove(pre, k);
        }
        let count = self.leaves.len();
        let ghost s = self.leaves@;
        let ghost r0 = self.retired@;
        let mut leaf: Vec<Held> = Vec::new();
        core::mem::swap(&mut leaf, &mut self.leaves[i]);
        let gone = leaf.remove(j);
        let left = leaf.len();
        self.leaves.set(i, leaf);
        proof {
            let u = self.leaves@;
            assert(u =~= s.update(i as int, leaf));
            lemma_flat_update(s, i as int, leaf);
            assert(flat(u) =~= pre.remove(k));
        }
        if left == 0 {
            let ghost u = self.leaves@;
            self.leaves.remove(i);
            self.retired.remove(i);
            proof {
                lemma_flat_drop(u, i as int);
                assert(self.leaves@ =~= u.remove(i as int));
                assert(self.retired@ =~= r0.remove(i as int));
                assert forall|m: int| 0 <= m < self.leaves@.len() implies (#[trigger] self.leaves@[m])@.len() > 0 by {
                    if m < i {
                        assert(self.leaves@[m] == s[m]);
                    } else {
                        assert(self.leaves@[m] == s[m + 1]);
                    }
                };
                assert forall|m: int, q: int|
                    0 <= m < self.leaves@.len() && 0 <= q < self.leaves@[m]@.len() && !self.retired@[m] implies !is_retired(
                        (#[trigger] self.leaves@[m]@[q]).hold,
                    ) by {
                    if m < i {
                        assert(self.leaves@[m] == s[m]);
                        assert(self.retired@[m] == r0[m]);
                    } else {
                        assert(self.leaves@[m] == s[m + 1]);
                        assert(self.retired@[m] == r0[m + 1]);
                    }
                };
            }
        } else {
            proof {
                let u = self.leaves@;
                assert(!r0[i as int] ==> forall|q: int| 0 <= q < u[i as int]@.len() ==> !is_retired((#[trigger] u[i as int]@[q]).hold)) by {
                    if !r0[i as int] {
                        assert forall|q: int| 0 <= q < u[i as int]@.len() implies !is_retired((#[trigger] u[i as int]@[q]).hold) by {
                            if q < j {
                                assert(u[i as int]@[q] == s[i as int]@[q]);
                            } else {
                                assert(u[i as int]@[q] == s[i as int]@[q + 1]);
                            }
                        };
                    }
                };
                lemma_leaf_changed(s, r0, i as int, u, self.retired@);
            }
            // A small leaf joins its successor when both fit in half a leaf.
            if i + 1 < count && left <= LEAF / 2 && self.leaves[i + 1].len() <= LEAF / 2 - left {
                self.join(i);
            }
        }
        proof {
            self.lemma_wf_view();
        }
        gone
    }

    /// Joins leaf `i + 1` to leaf `i`; the ranges stay as they were.
    fn join(&mut self, i: usize)
        requires
            leaves_wf(old(self).leaves@, old(self).retired@),
            i + 1 < old(self).leaves@.len(),
            i + 1 <= usize::MAX,
        ensures
            leaves_wf(final(self).leaves@, final(self).retired@),
            flat(final(self).leaves@) == flat(old(self).leaves@),
    {
        let ghost s = self.leaves@;
        let ghost r0 = self.retired@;
        let mut next = self.leaves.remove(i + 1);
        let marked = self.retired.remove(i + 1);
        let mut leaf: Vec<Held> = Vec::new();
        core::mem::swap(&mut leaf, &mut self.leaves[i]);
        let ghost first = leaf@;
        let ghost second = next@;
        leaf.append(&mut next);
        self.leaves.set(i, leaf);
        if marked {
            self.retired.set(i, true);
        }
        proof {
            let u = self.leaves@;
            assert(first == s[i as int]@);
            assert(second == s[i + 1]@);
            assert(leaf@ =~= first + second);
            assert(u =~= s.update(i as int, leaf).remove(i + 1));
            lemma_flat_join(s, i as int, leaf);
            assert(flat(u) =~= flat(s));
            assert forall|m: int| 0 <= m < u.len() implies (#[trigger] u[m])@.len() > 0 by {
                if m < i {
                    assert(u[m] == s[m]);
                } else if m > i {
                    assert(u[m] == s[m + 1]);
                }
            };
            assert forall|m: int, q: int|
                0 <= m < u.len() && 0 <= q < u[m]@.len() && !self.retired@[m] implies !is_retired(
                    (#[trigger] u[m]@[q]).hold,
                ) by {
                if m < i {
                    assert(u[m] == s[m]);
                    assert(self.retired@[m] == r0[m]);
                } else if m > i {
                    assert(u[m] == s[m + 1]);
                    assert(self.retired@[m] == r0[m + 1]);
                } else {
                    assert(!r0[i as int] && !marked);
                    if q < first.len() {
                        assert(u[m]@[q] == s[i as int]@[q]);
                    } else {
                        assert(u[m]@[q] == s[i + 1]@[q - first.len()]);
                    }
                }
            };
        }
    }

    /// Adds every range of `b`, which is ordered and whose ranges meet none held.
    pub(crate) fn merge(&mut self, b: &Vec<Held>)
        requires
            ordered(old(self)@),
            ordered(b@),
            apart_all(old(self)@, b@),
        ensures
            ordered(final(self)@),
            forall|x: Held| #[trigger] final(self)@.contains(x) <==> (old(self)@.contains(x) || b@.contains(x)),
    {
        let ghost a = self@;
        let mut k: usize = 0;
        while k < b.len()
            invariant
                0 <= k <= b@.len(),
                ordered(a),
                ordered(b@),
                apart_all(a, b@),
                ordered(self@),
                forall|x: Held| #[trigger] self@.contains(x) <==> (a.contains(x) || b@.subrange(0, k as int).contains(x)),
            decreases b@.len() - k,
        {
            let e = b[k];
            let ghost cur = self@;
            proof {
                assert(e.bytes > 0);
                assert forall|m: int| 0 <= m < cur.len() implies apart(#[trigger] cur[m], e.offset as int, e.bytes as int) by {
                    let y = cur[m];
                    assert(cur.contains(y));
                    if a.contains(y) {
                        let p = choose|p: int| 0 <= p < a.len() && a[p] == y;
                        assert(apart(a[p], b@[k as int].offset as int, b@[k as int].bytes as int));
                    } else {
                        assert(b@.subrange(0, k as int).contains(y));
                        let p = choose|p: int| 0 <= p < k && b@.subrange(0, k as int)[p] == y;
                        assert(b@[p] == y);
                        lemma_ordered_before(b@, p, k as int);
                    }
                };
            }
            self.insert(e);
            proof {
                assert(b@.subrange(0, k + 1) =~= b@.subrange(0, k as int).push(e));
                assert forall|x: Held| #[trigger] self@.contains(x) <==> (a.contains(x) || b@.subrange(0, k + 1).contains(x)) by {
                    assert(self@.contains(x) <==> (cur.contains(x) || x == e));
                    assert(cur.contains(x) <==> (a.contains(x) || b@.subrange(0, k as int).contains(x)));
                    vstd::seq_lib::lemma_seq_contains_after_push(b@.subrange(0, k as int), e, x);
                };
            }
            k = k + 1;
        }
        proof {
            assert(b@.subrange(0, k as int) =~= b@);
        }
    }

    /// Drops every range retired under one of the retirements `due`, pushing its page to
    /// `freed`; reads the marked leaves alone.
    pub(super) fn compact(&mut self, due: &Vec<u64>, due_set: &DueSet, index: u32, freed: &mut Vec<Page>)
        requires
            ordered(old(self)@),
            due_set.wf(due@),
        ensures
            ordered(final(self)@),
            forall|x: Held| final(self)@.contains(x) <==> (old(self)@.contains(x) && !is_due(x.hold, due@)),
            forall|x: Held| old(self)@.contains(x) && is_due(x.hold, due@) ==> {
                &&& final(freed)@.contains(page_of(index, x))
                &&& free_in(final(self)@, x.offset as int, x.bytes as int)
            },
            forall|p: Page| #[trigger] final(freed)@.contains(p) ==> old(freed)@.contains(p)
                || exists|x: Held| old(self)@.contains(x) && is_due(x.hold, due@) && p == page_of(index, x),
            forall|p: Page| old(freed)@.contains(p) ==> final(freed)@.contains(p),
    {
        proof {
            self.lemma_wf();
        }
        let ghost w = self@;
        let ghost s = self.leaves@;
        let ghost r = self.retired@;
        let mut old_leaves: Vec<Vec<Held>> = Vec::new();
        let mut old_marks: Vec<bool> = Vec::new();
        core::mem::swap(&mut old_leaves, &mut self.leaves);
        core::mem::swap(&mut old_marks, &mut self.retired);
        let mut i: usize = 0;
        while i < old_leaves.len()
            invariant
                0 <= i <= s.len(),
                old_leaves@.len() == s.len(),
                old_marks@ == r,
                forall|m: int| i <= m < s.len() ==> #[trigger] old_leaves@[m] == s[m],
                leaves_wf(s, r),
                w == flat(s),
                ordered(w),
                due_set.wf(due@),
                leaves_wf(self.leaves@, self.retired@),
                compacted(s, due@, i as int, flat(self.leaves@)),
                forall|x: Held| flat(s.take(i as int)).contains(x) && is_due(x.hold, due@) ==> freed@.contains(page_of(index, x)),
                forall|p: Page| #[trigger] freed@.contains(p) ==> old(freed)@.contains(p)
                    || exists|x: Held| w.contains(x) && is_due(x.hold, due@) && p == page_of(index, x),
                forall|p: Page| old(freed)@.contains(p) ==> freed@.contains(p),
            decreases s.len() - i,
        {
            let mut leaf: Vec<Held> = Vec::new();
            core::mem::swap(&mut leaf, &mut old_leaves[i]);
            let marked = old_marks[i];
            let ghost cur = self.leaves@;
            let ghost src = s[i as int]@;
            proof {
                assert(leaf@ == src);
                lemma_compact_leaf(s, r, i as int);
            }
            let ghost pre_freed = freed@;
            let kept = if marked {
                super::compact(&leaf, due, due_set, index, freed)
            } else {
                proof {
                    assert forall|x: Held| src.contains(x) implies !is_due(x.hold, due@) by {
                        let j = choose|j: int| 0 <= j < src.len() && src[j] == x;
                        assert(!is_retired(s[i as int]@[j].hold));
                    };
                }
                leaf
            };
            proof {
                // The pages freed so far: those of the leaves before, then those of this one.
                assert forall|p: Page| #[trigger] freed@.contains(p) implies old(freed)@.contains(p)
                    || exists|x: Held| w.contains(x) && is_due(x.hold, due@) && p == page_of(index, x) by {
                    if !pre_freed.contains(p) {
                        let x = choose|x: Held| src.contains(x) && is_due(x.hold, due@) && p == page_of(index, x);
                        assert(w.contains(x));
                    }
                };
                assert forall|x: Held| flat(s.take(i + 1)).contains(x) && is_due(x.hold, due@) implies freed@.contains(page_of(index, x)) by {
                    vstd::seq_lib::lemma_seq_concat_contains_all_elements(flat(s.take(i as int)), src, x);
                };
            }
            if kept.len() > 0 {
                // An unmarked leaf held no retired range, and was kept whole.
                let mark = if marked {
                    holds_retired(&kept)
                } else {
                    proof {
                        assert(kept@ == src);
                        assert forall|j: int| 0 <= j < kept@.len() implies !is_retired((#[trigger] kept@[j]).hold) by {
                            assert(kept@[j] == s[i as int]@[j]);
                        };
                    }
                    false
                };
                let ghost kv = kept@;
                self.leaves.push(kept);
                self.retired.push(mark);
                proof {
                    lemma_flat_push(cur, kept);
                    assert(self.leaves@ =~= cur.push(kept));
                    lemma_pushed_wf(cur, self.retired@.drop_last(), kept, mark);
                    assert(self.retired@ =~= self.retired@.drop_last().push(mark));
                    lemma_compact_step(s, r, due@, i as int, flat(cur), kv);
                }
            } else {
                proof {
                    assert(flat(cur) + kept@ =~= flat(cur));
                    lemma_compact_step(s, r, due@, i as int, flat(cur), kept@);
                }
            }
            i = i + 1;
        }
        proof {
            assert(s.take(i as int) =~= s);
            let f = flat(self.leaves@);
            assert(self@ == f);
            assert forall|x: Held| w.contains(x) && is_due(x.hold, due@) implies free_in(f, x.offset as int, x.bytes as int) by {
                assert forall|y: Held| f.contains(y) implies w.contains(y) && y.offset != x.offset by {
                    let a = choose|a: int| 0 <= a < w.len() && w[a] == x;
                    let b = choose|b: int| 0 <= b < w.len() && w[b] == y;
                    if y.offset == x.offset {
                        lemma_ordered_unique(w, a, b);
                    }
                };
                lemma_free_without(w, f, x);
            };
        }
    }
}

/// The ranges `f` kept of the first `i` leaves of `s`: ordered, those not due, all ending by the
/// next leaf's first range.
pub(crate) open spec fn compacted(s: Seq<Vec<Held>>, due: Seq<u64>, i: int, f: Seq<Held>) -> bool {
    &&& ordered(f)
    &&& forall|x: Held| f.contains(x) <==> (flat(s.take(i)).contains(x) && !is_due(x.hold, due))
    &&& forall|k: int| 0 <= k < f.len() && i < s.len() ==> held_end(#[trigger] f[k]) <= s[i]@[0].offset as int
}

/// Leaf `i` of an ordered whole: ordered, its ranges the whole's, the first starting no later
/// than the others, and every range up to it ending by the next leaf's first.
proof fn lemma_compact_leaf(s: Seq<Vec<Held>>, r: Seq<bool>, i: int)
    requires
        leaves_wf(s, r),
        ordered(flat(s)),
        0 <= i < s.len(),
    ensures
        ordered(s[i]@),
        forall|x: Held| s[i]@.contains(x) ==> flat(s).contains(x),
        forall|j: int| 0 <= j < s[i]@.len() ==> s[i]@[0].offset <= (#[trigger] s[i]@[j]).offset,
        flat(s.take(i + 1)) == flat(s.take(i)) + s[i]@,
        i + 1 < s.len() ==> forall|k: int| 0 <= k < flat(s.take(i + 1)).len() ==> held_end(#[trigger] flat(s.take(i + 1))[k])
            <= s[i + 1]@[0].offset as int,
{
    let w = flat(s);
    let src = s[i]@;
    lemma_leaf_ordered(s, i);
    lemma_index(s, i);
    lemma_start_le(s, i + 1, s.len() as int);
    assert(s.take(i + 1).drop_last() =~= s.take(i));
    assert(s.take(i + 1).last() == s[i]);
    assert forall|x: Held| src.contains(x) implies w.contains(x) by {
        let j = choose|j: int| 0 <= j < src.len() && src[j] == x;
        assert(w[start(s, i) + j] == src[j]);
    };
    assert forall|j: int| 0 <= j < src.len() implies src[0].offset <= (#[trigger] src[j]).offset by {
        if j > 0 {
            lemma_ordered_before(src, 0, j);
        }
    };
    if i + 1 < s.len() {
        let t = flat(s.take(i + 1));
        lemma_index(s, i + 1);
        lemma_flat_at(s, i + 1);
        assert(s.take(i + 1) =~= s.take(i + 1));
        assert(w == flat(s.take(i + 1)) + s[i + 1]@ + flat(s.skip(i + 2)));
        assert(w[start(s, i + 1) + 0] == s[i + 1]@[0]);
        assert forall|k: int| 0 <= k < t.len() implies held_end(#[trigger] t[k]) <= s[i + 1]@[0].offset as int by {
            assert(w[k] == t[k]);
            lemma_ordered_before(w, k, start(s, i + 1));
        };
    }
}

/// The ranges kept of the first `i` leaves, then those kept of leaf `i`, are those kept of the
/// first `i + 1`.
proof fn lemma_compact_step(s: Seq<Vec<Held>>, r: Seq<bool>, due: Seq<u64>, i: int, f: Seq<Held>, kept: Seq<Held>)
    requires
        leaves_wf(s, r),
        ordered(flat(s)),
        0 <= i < s.len(),
        compacted(s, due, i, f),
        ordered(kept),
        forall|x: Held| kept.contains(x) <==> (s[i]@.contains(x) && !is_due(x.hold, due)),
    ensures
        compacted(s, due, i + 1, f + kept),
{
    let src = s[i]@;
    lemma_compact_leaf(s, r, i);
    assert forall|k: int| 0 <= k < kept.len() implies src[0].offset as int <= (#[trigger] kept[k]).offset as int by {
        assert(kept.contains(kept[k]));
    };
    lemma_ordered_concat(f, kept, src[0].offset as int);
    let g = f + kept;
    let t1 = flat(s.take(i + 1));
    assert forall|x: Held| g.contains(x) <==> (t1.contains(x) && !is_due(x.hold, due)) by {
        vstd::seq_lib::lemma_seq_concat_contains_all_elements(flat(s.take(i)), src, x);
        vstd::seq_lib::lemma_seq_concat_contains_all_elements(f, kept, x);
    };
    if i + 1 < s.len() {
        assert forall|k: int| 0 <= k < g.len() implies held_end(#[trigger] g[k]) <= s[i + 1]@[0].offset as int by {
            let y = g[k];
            assert(g.contains(y));
            assert(t1.contains(y));
            let q = choose|q: int| 0 <= q < t1.len() && t1[q] == y;
            assert(held_end(t1[q]) <= s[i + 1]@[0].offset as int);
        };
    }
}

/// Leaves with a nonempty leaf pushed, marked if it holds a retired range, stay well formed.
proof fn lemma_pushed_wf(cur: Seq<Vec<Held>>, r: Seq<bool>, leaf: Vec<Held>, mark: bool)
    requires
        leaves_wf(cur, r),
        leaf@.len() > 0,
        !mark ==> forall|j: int| 0 <= j < leaf@.len() ==> !is_retired((#[trigger] leaf@[j]).hold),
    ensures
        leaves_wf(cur.push(leaf), r.push(mark)),
{
    let u = cur.push(leaf);
    let m = r.push(mark);
    assert forall|k: int| 0 <= k < u.len() implies (#[trigger] u[k])@.len() > 0 by {
        if k < cur.len() {
            assert(u[k] == cur[k]);
        }
    };
    assert forall|k: int, q: int| 0 <= k < u.len() && 0 <= q < u[k]@.len() && !m[k] implies !is_retired((#[trigger] u[k]@[q]).hold) by {
        if k < cur.len() {
            assert(u[k] == cur[k]);
            assert(m[k] == r[k]);
        }
    };
}

} // verus!

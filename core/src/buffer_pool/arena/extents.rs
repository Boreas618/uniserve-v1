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
pub(crate) const LEAF: usize = 256;

/// Saturating exclusive end (`offset + bytes`, clamped at `u64::MAX`) of a held range.
pub(crate) open spec fn sat_end_spec(h: Held) -> u64 {
    if held_end(h) <= u64::MAX as int {
        (h.offset + h.bytes) as u64
    } else {
        u64::MAX
    }
}

/// Executable counterpart of [`sat_end_spec`].
fn sat_end_exec(h: Held) -> (end: u64)
    ensures
        end == sat_end_spec(h),
{
    if h.offset <= u64::MAX - h.bytes {
        h.offset + h.bytes
    } else {
        u64::MAX
    }
}

/// Whether `h` is a live hold.
pub(crate) open spec fn is_live(h: Hold) -> bool {
    match h {
        Hold::Live(_) => true,
        _ => false,
    }
}

fn is_live_exec(h: Hold) -> (yes: bool)
    ensures
        yes == is_live(h),
{
    match h {
        Hold::Live(_) => true,
        _ => false,
    }
}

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

/// Whether one of the groups `g` holds the page `p`.
pub(crate) open spec fn in_groups(g: Seq<Vec<Page>>, p: Page) -> bool {
    exists|j: int| 0 <= j < g.len() && (#[trigger] g[j])@.contains(p)
}

/// Pushing a group adds its pages to those the groups hold.
proof fn lemma_in_groups_push(pre: Seq<Vec<Page>>, post: Seq<Vec<Page>>, added: Seq<Page>)
    requires
        post.len() == pre.len() + 1,
        forall|j: int| 0 <= j < pre.len() ==> post[j] == pre[j],
        post[pre.len() as int]@ == added,
    ensures
        forall|p: Page| #[trigger] in_groups(post, p) <==> (in_groups(pre, p) || added.contains(p)),
{
    assert forall|p: Page| #[trigger] in_groups(post, p) <==> (in_groups(pre, p) || added.contains(p)) by {
        if in_groups(post, p) {
            let j = choose|j: int| 0 <= j < post.len() && (#[trigger] post[j])@.contains(p);
            if j < pre.len() {
                assert(pre[j] == post[j]);
            }
        }
        if in_groups(pre, p) {
            let j = choose|j: int| 0 <= j < pre.len() && (#[trigger] pre[j])@.contains(p);
            assert(post[j] == pre[j]);
        }
        if added.contains(p) {
            assert(post[pre.len() as int]@.contains(p));
        }
    };
}

/// The pages of the ranges of `w` retired under one of `due`, in the order of `w`: the pages a
/// compaction of the ranges `w` frees, in the order it frees them. Opaque, so the large proofs
/// that state it reason through the lemmas below.
#[verifier::opaque]
pub(crate) open spec fn due_pages(w: Seq<Held>, due: Seq<u64>, index: u32) -> Seq<Page>
    decreases w.len(),
{
    if w.len() == 0 {
        Seq::empty()
    } else if is_due(w.last().hold, due) {
        due_pages(w.drop_last(), due, index).push(page_of(index, w.last()))
    } else {
        due_pages(w.drop_last(), due, index)
    }
}

/// The pages of `groups`, the last group first and each group's pages in order: the order in
/// which [`append_groups`] appends them. Opaque, as [`due_pages`] is.
#[verifier::opaque]
pub(crate) open spec fn groups_pages(groups: Seq<Vec<Page>>) -> Seq<Page>
    decreases groups.len(),
{
    if groups.len() == 0 {
        Seq::empty()
    } else {
        groups.last()@ + groups_pages(groups.drop_last())
    }
}

/// Pages in strictly ascending order of offset.
pub(crate) open spec fn ascending(pages: Seq<Page>) -> bool {
    forall|a: int, b: int|
        #![trigger pages[a], pages[b]]
        0 <= a < b < pages.len() ==> pages[a].offset < pages[b].offset
}

/// The due pages of a prefix of `w` one range longer: those of the shorter prefix, then the
/// page of range `i` if it is due.
proof fn lemma_due_pages_prefix(w: Seq<Held>, i: int, due: Seq<u64>, index: u32)
    requires
        0 <= i < w.len(),
    ensures
        due_pages(w.subrange(0, i + 1), due, index) == if is_due(w[i].hold, due) {
            due_pages(w.subrange(0, i), due, index).push(page_of(index, w[i]))
        } else {
            due_pages(w.subrange(0, i), due, index)
        },
{
    reveal(due_pages);
    assert(w.subrange(0, i + 1).drop_last() =~= w.subrange(0, i));
}

/// No ranges have no due pages.
proof fn lemma_due_pages_empty(due: Seq<u64>, index: u32)
    ensures
        due_pages(Seq::<Held>::empty(), due, index) == Seq::<Page>::empty(),
{
    reveal(due_pages);
}

/// No groups have no pages.
proof fn lemma_groups_pages_empty()
    ensures
        groups_pages(Seq::<Vec<Page>>::empty()) == Seq::<Page>::empty(),
{
    reveal(groups_pages);
}

/// The due pages of `a` and then `b` are those of `a` and then those of `b`.
proof fn lemma_due_pages_add(a: Seq<Held>, b: Seq<Held>, due: Seq<u64>, index: u32)
    ensures
        due_pages(a + b, due, index) == due_pages(a, due, index) + due_pages(b, due, index),
    decreases b.len(),
{
    reveal(due_pages);
    if b.len() == 0 {
        assert(a + b =~= a);
        assert(due_pages(a, due, index) + due_pages(b, due, index) =~= due_pages(a, due, index));
    } else {
        lemma_due_pages_add(a, b.drop_last(), due, index);
        assert((a + b).drop_last() =~= a + b.drop_last());
        assert((a + b).last() == b.last());
        let head = due_pages(a, due, index);
        let tail = due_pages(b.drop_last(), due, index);
        assert((head + tail).push(page_of(index, b.last())) =~= head + tail.push(page_of(index, b.last())));
    }
}

/// Ranges none of which is due have no due pages.
proof fn lemma_due_pages_none(w: Seq<Held>, due: Seq<u64>, index: u32)
    requires
        forall|x: Held| w.contains(x) ==> !is_due(x.hold, due),
    ensures
        due_pages(w, due, index) == Seq::<Page>::empty(),
    decreases w.len(),
{
    reveal(due_pages);
    if w.len() > 0 {
        let rest = w.drop_last();
        assert(w[w.len() - 1] == w.last());
        assert(w.contains(w.last()));
        assert forall|x: Held| rest.contains(x) implies !is_due(x.hold, due) by {
            let k = choose|k: int| 0 <= k < rest.len() && rest[k] == x;
            assert(w[k] == x);
            assert(w.contains(x));
        };
        lemma_due_pages_none(rest, due, index);
    }
}

/// Every due page of `w` is the page of one of its ranges.
proof fn lemma_due_pages_of(w: Seq<Held>, due: Seq<u64>, index: u32, a: int) -> (k: int)
    requires
        0 <= a < due_pages(w, due, index).len(),
    ensures
        0 <= k < w.len(),
        due_pages(w, due, index)[a] == page_of(index, w[k]),
    decreases w.len(),
{
    reveal(due_pages);
    if w.len() == 0 {
        assert(false);
        0
    } else {
        let rest = due_pages(w.drop_last(), due, index);
        if a < rest.len() {
            let k = lemma_due_pages_of(w.drop_last(), due, index, a);
            assert(w.drop_last()[k] == w[k]);
            k
        } else {
            w.len() - 1
        }
    }
}

/// The due pages of ordered ranges are in ascending order of offset.
proof fn lemma_due_pages_ascending(w: Seq<Held>, due: Seq<u64>, index: u32)
    requires
        ordered(w),
    ensures
        ascending(due_pages(w, due, index)),
    decreases w.len(),
{
    reveal(due_pages);
    if w.len() > 0 {
        let rest = w.drop_last();
        assert(ordered(rest)) by {
            assert forall|i: int| 0 <= i < rest.len() implies (#[trigger] rest[i]).bytes > 0 by {
                assert(rest[i] == w[i]);
            };
            assert forall|i: int, j: int|
                #![trigger rest[i], rest[j]]
                0 <= i < j < rest.len() implies held_end(rest[i]) <= rest[j].offset as int
            by {
                assert(rest[i] == w[i] && rest[j] == w[j]);
            };
        };
        lemma_due_pages_ascending(rest, due, index);
        if is_due(w.last().hold, due) {
            let head = due_pages(rest, due, index);
            let all = head.push(page_of(index, w.last()));
            assert forall|a: int, b: int|
                #![trigger all[a], all[b]]
                0 <= a < b < all.len() implies all[a].offset < all[b].offset
            by {
                if b == head.len() {
                    let k = lemma_due_pages_of(rest, due, index, a);
                    assert(rest[k] == w[k]);
                    lemma_ordered_before(w, k, w.len() - 1);
                } else {
                    assert(all[a] == head[a] && all[b] == head[b]);
                }
            };
        }
    }
}

/// The pages of one more group come before those of the groups before it.
proof fn lemma_groups_pages_push(groups: Seq<Vec<Page>>, group: Vec<Page>)
    ensures
        groups_pages(groups.push(group)) == group@ + groups_pages(groups),
{
    reveal(groups_pages);
    assert(groups.push(group).drop_last() =~= groups);
}

/// The due pages of the leaves of `s` from leaf `a` on: those of leaf `a`, then those of the
/// leaves after it.
proof fn lemma_due_pages_leaf(s: Seq<Vec<Held>>, a: int, due: Seq<u64>, index: u32)
    requires
        0 <= a < s.len(),
    ensures
        due_pages(flat(s.skip(a)), due, index)
            == due_pages(s[a]@, due, index) + due_pages(flat(s.skip(a + 1)), due, index),
{
    assert(s.skip(a) =~= seq![s[a]] + s.skip(a + 1));
    lemma_flat_add(seq![s[a]], s.skip(a + 1));
    lemma_flat_one(s[a]);
    lemma_due_pages_add(s[a]@, flat(s.skip(a + 1)), due, index);
}

/// Leaves `a..b` of `s` that hold no due range add no due pages to the leaves from `a` on.
proof fn lemma_due_pages_clean(s: Seq<Vec<Held>>, a: int, b: int, due: Seq<u64>, index: u32)
    requires
        0 <= a <= b <= s.len(),
        forall|m: int, x: Held| a <= m < b && #[trigger] s[m]@.contains(x) ==> !is_due(x.hold, due),
    ensures
        due_pages(flat(s.skip(a)), due, index) == due_pages(flat(s.skip(b)), due, index),
    decreases b - a,
{
    if a < b {
        lemma_due_pages_leaf(s, a, due, index);
        lemma_due_pages_none(s[a]@, due, index);
        lemma_due_pages_clean(s, a + 1, b, due, index);
        let rest = due_pages(flat(s.skip(a + 1)), due, index);
        assert(Seq::<Page>::empty() + rest =~= rest);
    }
}

/// The due pages of all the leaves of `s`: those of the leaves before `a`, then those of the
/// leaves from `a` on.
proof fn lemma_due_pages_split(s: Seq<Vec<Held>>, a: int, due: Seq<u64>, index: u32)
    requires
        0 <= a <= s.len(),
    ensures
        due_pages(flat(s), due, index)
            == due_pages(flat(s.take(a)), due, index) + due_pages(flat(s.skip(a)), due, index),
{
    assert(s =~= s.take(a) + s.skip(a));
    lemma_flat_add(s.take(a), s.skip(a));
    lemma_due_pages_add(flat(s.take(a)), flat(s.skip(a)), due, index);
}

/// Appends the pages of `groups` to `freed`, the last group first, each group's pages in order.
fn append_groups(freed: &mut Vec<Page>, groups: &Vec<Vec<Page>>)
    ensures
        forall|p: Page| #[trigger] final(freed)@.contains(p) <==> (old(freed)@.contains(p) || in_groups(groups@, p)),
        final(freed)@ == old(freed)@ + groups_pages(groups@),
{
    let ghost pre_app = freed@;
    let ghost g = groups@;
    let mut gi: usize = groups.len();
    proof {
        assert(g.take(g.len() as int) =~= g);
    }
    while gi > 0
        invariant
            gi <= g.len(),
            groups@ == g,
            forall|p: Page| #[trigger] freed@.contains(p)
                <==> (pre_app.contains(p) || exists|j: int| gi <= j < g.len() && (#[trigger] g[j])@.contains(p)),
            freed@ + groups_pages(g.take(gi as int)) == pre_app + groups_pages(g),
        decreases gi,
    {
        gi = gi - 1;
        let ghost before = freed@;
        let mut k: usize = 0;
        while k < groups[gi].len()
            invariant
                gi < g.len(),
                groups@ == g,
                0 <= k <= g[gi as int]@.len(),
                forall|p: Page| #[trigger] freed@.contains(p)
                    <==> (before.contains(p) || g[gi as int]@.subrange(0, k as int).contains(p)),
                freed@ == before + g[gi as int]@.subrange(0, k as int),
            decreases g[gi as int]@.len() - k,
        {
            let p = groups[gi][k];
            let ghost bf = freed@;
            freed.push(p);
            proof {
                assert(g[gi as int]@.subrange(0, k as int + 1) =~= g[gi as int]@.subrange(0, k as int).push(p));
                assert(freed@ =~= before + g[gi as int]@.subrange(0, k as int + 1));
                assert forall|q: Page| #[trigger] freed@.contains(q)
                    <==> (before.contains(q) || g[gi as int]@.subrange(0, k as int + 1).contains(q))
                by {
                    vstd::seq_lib::lemma_seq_contains_after_push(bf, p, q);
                    vstd::seq_lib::lemma_seq_contains_after_push(g[gi as int]@.subrange(0, k as int), p, q);
                };
            }
            k = k + 1;
        }
        proof {
            assert(g[gi as int]@.subrange(0, g[gi as int]@.len() as int) =~= g[gi as int]@);
            // The groups not yet appended are those before `gi`; group `gi` now follows `before`.
            assert(g.take(gi as int + 1) =~= g.take(gi as int).push(g[gi as int]));
            lemma_groups_pages_push(g.take(gi as int), g[gi as int]);
            assert(freed@ + groups_pages(g.take(gi as int))
                =~= before + (g[gi as int]@ + groups_pages(g.take(gi as int))));
            assert forall|p: Page| #[trigger] freed@.contains(p)
                <==> (pre_app.contains(p) || exists|j: int| gi <= j < g.len() && (#[trigger] g[j])@.contains(p))
            by {
                if exists|j: int| gi <= j < g.len() && (#[trigger] g[j])@.contains(p) {
                    let j = choose|j: int| gi <= j < g.len() && (#[trigger] g[j])@.contains(p);
                    if j != gi {
                        assert(gi + 1 <= j);
                    }
                }
                if before.contains(p) && !pre_app.contains(p) {
                    let j = choose|j: int| gi + 1 <= j < g.len() && (#[trigger] g[j])@.contains(p);
                    assert(gi <= j);
                }
            };
        }
    }
    proof {
        assert forall|p: Page| #[trigger] freed@.contains(p) <==> (pre_app.contains(p) || in_groups(g, p)) by {
            if in_groups(g, p) {
                let j = choose|j: int| 0 <= j < g.len() && (#[trigger] g[j])@.contains(p);
            }
        };
        assert(g.take(0) =~= Seq::<Vec<Page>>::empty());
        lemma_groups_pages_empty();
        assert(freed@ + groups_pages(g.take(0)) =~= freed@);
    }
}

/// The ranges ordered by offset: leaves in order, each holding between 1 and about [`LEAF`]
/// ranges, together with per-leaf retired/unheld summaries and bottom-up OR-segment trees so
/// both `running_reach` and `tail_past_bounded(..., skip_pinned_leaves = true)` run in `O(log N)`.
#[derive(Debug)]
pub(crate) struct Extents {
    leaves: Vec<Vec<Held>>,
    /// Per leaf, whether it may hold a retired range: a leaf that holds one is marked.
    retired: Vec<bool>,
    /// Per leaf, per-range unheld-evictable flag: `true` only when the corresponding range is
    /// `Hold::Live(_)` and the owning pool marked its block unheld device-cached or unheld
    /// imported-source.
    unheld: Vec<Vec<bool>>,
    /// Per leaf, exact maximum [`sat_end_spec`] among entries with `!unheld[i][j]`, or `0` when
    /// every entry in leaf `i` has `unheld[i][j] == true`.
    max_pinned_end: Vec<u64>,
    /// Per leaf, count of entries with `unheld[i][j] == true` (saturated at `u32::MAX`).
    unheld_count: Vec<u32>,
    /// Bottom-up OR-segment tree over `(unheld_count[i] > 0)`, length `2 * seg_cap` (empty when
    /// `seg_cap == 0`). Enables `O(log N)` predecessor jumps over pinned leaves.
    unheld_seg: Vec<bool>,
    /// Bottom-up OR-segment tree over `(max_pinned_end[i] > 0)`, length `2 * seg_cap` (empty when
    /// `seg_cap == 0`). Enables `O(log N)` lookup of the highest pinned leaf in `running_reach`.
    pinned_seg: Vec<bool>,
    /// Bottom-up OR-segment tree over `retired[i]`, length `2 * seg_cap` (empty when
    /// `seg_cap == 0`). Enables `O(1)` clean-arena skip and `O(k log N)` sparse compaction in
    /// [`Extents::compact`].
    retired_seg: Vec<bool>,
    /// Power-of-two leaf capacity of `unheld_seg`, `pinned_seg`, and `retired_seg` (`0` when
    /// `leaves` is empty).
    seg_cap: usize,
}

/// Whether `n` is a power of two (`1, 2, 4, ...`).
pub(crate) open spec fn is_pow2(n: nat) -> bool
    decreases n,
{
    if n == 0 {
        false
    } else if n == 1 {
        true
    } else {
        n % 2 == 0 && is_pow2(n / 2)
    }
}

/// Whether `q` is an ancestor of (or equal to) `p` in a 1-indexed binary heap tree.
spec fn is_ancestor(q: nat, p: nat) -> bool
    decreases p,
{
    if p == 0 {
        false
    } else if q == p {
        true
    } else {
        is_ancestor(q, p / 2)
    }
}

/// Per-leaf boolean summaries derived from `unheld_count` (`> 0`).
pub(crate) open spec fn unheld_leaf_bits(unheld_count: Seq<u32>) -> Seq<bool> {
    Seq::new(unheld_count.len(), |i: int| unheld_count[i] > 0)
}

/// Per-leaf boolean summaries derived from `max_pinned_end` (`> 0`).
pub(crate) open spec fn pinned_leaf_bits(max_pinned_end: Seq<u64>) -> Seq<bool> {
    Seq::new(max_pinned_end.len(), |i: int| max_pinned_end[i] > 0)
}

/// Well-formedness of a bottom-up OR-segment tree `(seg, cap)` indexing boolean leaf summaries
/// `bits`.
#[verifier::opaque]
pub(crate) open spec fn bool_seg_wf(bits: Seq<bool>, seg: Seq<bool>, cap: usize) -> bool {
    if cap == 0 {
        &&& seg.len() == 0
        &&& (bits.len() == 0 || bits.len() > usize::MAX / 4)
    } else {
        &&& is_pow2(cap as nat)
        &&& cap <= usize::MAX / 2
        &&& bits.len() > 0
        &&& bits.len() <= cap
        &&& seg.len() == 2 * cap
        &&& forall|i: int| 0 <= i < bits.len() ==> #[trigger] seg[cap + i] == bits[i]
        &&& forall|i: int| bits.len() <= i < cap ==> !#[trigger] seg[cap + i]
        &&& forall|p: int| 1 <= p < cap ==> #[trigger] seg[p] == (seg[2 * p] || seg[2 * p + 1])
    }
}

/// Well-formedness of all three summary segment trees on an [`Extents`].
pub(crate) open spec fn segs_wf(
    max_pinned_end: Seq<u64>,
    unheld_count: Seq<u32>,
    retired: Seq<bool>,
    unheld_seg: Seq<bool>,
    pinned_seg: Seq<bool>,
    retired_seg: Seq<bool>,
    seg_cap: usize,
) -> bool {
    &&& bool_seg_wf(unheld_leaf_bits(unheld_count), unheld_seg, seg_cap)
    &&& bool_seg_wf(pinned_leaf_bits(max_pinned_end), pinned_seg, seg_cap)
    &&& bool_seg_wf(retired, retired_seg, seg_cap)
}

/// The range that stands in a malformed tree's view: no ordered sequence holds an empty range.
pub(crate) open spec fn malformed() -> Seq<Held> {
    seq![Held { offset: 0, bytes: 0, align: 0, hold: Hold::Live(0) }]
}

/// Well-formedness of one leaf's parallel `unheld` flags and summary `(max_pin, unheld_cnt)`.
#[verifier::opaque]
pub(crate) open spec fn leaf_summary_wf(
    leaf: Seq<Held>,
    flags: Seq<bool>,
    max_pin: u64,
    unheld_cnt: u32,
) -> bool {
    &&& flags.len() == leaf.len()
    &&& forall|j: int| 0 <= j < leaf.len() && flags[j] ==> is_live((#[trigger] leaf[j]).hold)
    &&& forall|j: int| 0 <= j < leaf.len() && !flags[j] ==> sat_end_spec(#[trigger] leaf[j]) <= max_pin
    &&& (max_pin > 0 ==> exists|j: int| 0 <= j < leaf.len() && !flags[j] && sat_end_spec(#[trigger] leaf[j]) == max_pin)
    &&& (unheld_cnt == 0 ==> forall|j: int| 0 <= j < leaf.len() ==> !flags[j])
}

/// Exposes flag length and liveness of unheld entries for one leaf without unfolding
/// `leaf_summary_wf` across every leaf in `leaves_wf`.
proof fn lemma_leaf_summary_wf_flags(
    leaf: Seq<Held>,
    flags: Seq<bool>,
    max_pin: u64,
    unheld_cnt: u32,
)
    requires
        leaf_summary_wf(leaf, flags, max_pin, unheld_cnt),
    ensures
        flags.len() == leaf.len(),
        forall|j: int| 0 <= j < leaf.len() && flags[j] ==> is_live((#[trigger] leaf[j]).hold),
{
    reveal(leaf_summary_wf);
}

/// Whether range `h` is marked unheld-cached in `(leaves, unheld)`.
pub(crate) open spec fn leaves_unheld_contains(
    leaves: Seq<Vec<Held>>,
    unheld: Seq<Vec<bool>>,
    h: Held,
) -> bool {
    exists|li: int, lj: int|
        0 <= li < leaves.len()
        && 0 <= lj < leaves[li]@.len()
        && (#[trigger] leaves[li]@[lj]) == h
        && unheld[li]@[lj]
}

/// Leaves that are not empty, one mark and valid summary each, and every leaf that holds a
/// retired range marked.
pub(crate) open spec fn leaves_wf(
    leaves: Seq<Vec<Held>>,
    retired: Seq<bool>,
    unheld: Seq<Vec<bool>>,
    max_pinned_end: Seq<u64>,
    unheld_count: Seq<u32>,
) -> bool {
    &&& leaves.len() == retired.len()
    &&& leaves.len() == unheld.len()
    &&& leaves.len() == max_pinned_end.len()
    &&& leaves.len() == unheld_count.len()
    &&& forall|i: int| 0 <= i < leaves.len() ==> (#[trigger] leaves[i])@.len() > 0
    &&& forall|i: int| 0 <= i < leaves.len() ==> leaf_summary_wf(
        (#[trigger] leaves[i])@,
        unheld[i]@,
        max_pinned_end[i],
        unheld_count[i],
    )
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
        if leaves_wf(
            self.leaves@,
            self.retired@,
            self.unheld@,
            self.max_pinned_end@,
            self.unheld_count@,
        ) && segs_wf(
            self.max_pinned_end@,
            self.unheld_count@,
            self.retired@,
            self.unheld_seg@,
            self.pinned_seg@,
            self.retired_seg@,
            self.seg_cap,
        ) {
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

/// Computes `(max_pinned_end, unheld_count)` for one leaf in `O(LEAF)` time.
fn compute_leaf_summary(leaf: &Vec<Held>, flags: &Vec<bool>) -> (res: (u64, u32))
    requires
        flags@.len() == leaf@.len(),
        forall|j: int| 0 <= j < leaf@.len() && flags@[j] ==> is_live((#[trigger] leaf@[j]).hold),
    ensures
        leaf_summary_wf(leaf@, flags@, res.0, res.1),
{
    let mut max_pin: u64 = 0;
    let mut cnt: u32 = 0;
    let mut j: usize = 0;
    while j < leaf.len()
        invariant
            0 <= j <= leaf@.len(),
            flags@.len() == leaf@.len(),
            forall|m: int| 0 <= m < leaf@.len() && flags@[m] ==> is_live((#[trigger] leaf@[m]).hold),
            forall|m: int| 0 <= m < j && !flags@[m] ==> sat_end_spec(#[trigger] leaf@[m]) <= max_pin,
            max_pin > 0 ==> exists|m: int| 0 <= m < j && !flags@[m] && sat_end_spec(#[trigger] leaf@[m]) == max_pin,
            cnt == 0 ==> forall|m: int| 0 <= m < j ==> !flags@[m],
        decreases leaf@.len() - j,
    {
        if flags[j] {
            if cnt < u32::MAX {
                cnt = cnt + 1;
            }
        } else {
            let end = sat_end_exec(leaf[j]);
            if end > max_pin {
                max_pin = end;
            }
        }
        j = j + 1;
    }
    proof {
        reveal(leaf_summary_wf);
    }
    (max_pin, cnt)
}

/// If `a` and `b` are powers of two with `a <= b`, then `a` divides `b` and `b / a` is a power
/// of two.
proof fn lemma_pow2_divides(a: nat, b: nat)
    requires
        is_pow2(a),
        is_pow2(b),
        a <= b,
    ensures
        b % a == 0,
        is_pow2(b / a),
    decreases a,
{
    if a == 1 {
        assert(b / 1 == b);
        assert(b % 1 == 0);
    } else {
        assert(a >= 2 && a % 2 == 0);
        assert(b >= 2 && b % 2 == 0);
        lemma_pow2_divides(a / 2, b / 2);
        let a2 = a / 2;
        let b2 = b / 2;
        assert(a == 2 * a2 && b == 2 * b2);
        let q = b2 / a2;
        assert(b2 == q * a2) by (nonlinear_arith)
            requires
                b2 % a2 == 0,
                q == b2 / a2,
                a2 > 0,
        ;
        assert(b == q * a) by (nonlinear_arith)
            requires
                b == 2 * b2,
                a == 2 * a2,
                b2 == q * a2,
        ;
        assert(b / a == q && b % a == 0) by (nonlinear_arith)
            requires
                b == q * a,
                a > 0,
        ;
    }
}

/// If an OR-segment tree node `p` at height `span` is `false`, then every leaf index in
/// `[p * span, (p + 1) * span)` is `false`.
proof fn lemma_seg_node_false(seg: Seq<bool>, cap: usize, p: nat, span: nat)
    requires
        is_pow2(cap as nat),
        cap <= usize::MAX / 2,
        seg.len() == 2 * cap,
        forall|q: int| 1 <= q < cap ==> #[trigger] seg[q] == (seg[2 * q] || seg[2 * q + 1]),
        is_pow2(span),
        1 <= p,
        cap <= p * span,
        (p + 1) * span <= 2 * cap,
        p < 2 * cap,
        !seg[p as int],
    ensures
        forall|idx: int| p * span <= idx < (p + 1) * span ==> !#[trigger] seg[idx],
    decreases span,
{
    if span == 1 {
        assert(p * span == p && (p + 1) * span == p + 1) by (nonlinear_arith)
            requires
                span == 1,
        ;
    } else {
        assert(span >= 2 && span % 2 == 0);
        let half = span / 2;
        assert(span == 2 * half);
        assert(p < cap) by (nonlinear_arith)
            requires
                (p + 1) * span <= 2 * cap,
                span >= 2,
        ;
        assert(seg[p as int] == (seg[(2 * p) as int] || seg[(2 * p + 1) as int]));
        assert((2 * p) * half == p * span) by (nonlinear_arith)
            requires
                span == 2 * half,
        ;
        assert((2 * p + 1) * half == p * span + half) by (nonlinear_arith)
            requires
                span == 2 * half,
        ;
        assert((2 * p + 2) * half == (p + 1) * span) by (nonlinear_arith)
            requires
                span == 2 * half,
        ;
        assert((2 * p + 1) * half <= (2 * p + 2) * half) by (nonlinear_arith)
            requires
                half >= 1,
        ;
        lemma_seg_node_false(seg, cap, 2 * p, half);
        lemma_seg_node_false(seg, cap, 2 * p + 1, half);
    }
}

/// Builds all three bottom-up OR-segment trees `(unheld_seg, pinned_seg, retired_seg, seg_cap)`
/// from the per-leaf summary vectors in `O(num_leaves)` time.
fn build_segs(
    max_pinned_end: &Vec<u64>,
    unheld_count: &Vec<u32>,
    retired: &Vec<bool>,
) -> (res: (Vec<bool>, Vec<bool>, Vec<bool>, usize))
    requires
        max_pinned_end@.len() == unheld_count@.len(),
        retired@.len() == unheld_count@.len(),
    ensures
        segs_wf(max_pinned_end@, unheld_count@, retired@, res.0@, res.1@, res.2@, res.3),
{
    let n = unheld_count.len();
    if n == 0 || n > usize::MAX / 4 {
        proof {
            reveal(bool_seg_wf);
        }
        return (Vec::new(), Vec::new(), Vec::new(), 0);
    }
    let mut cap: usize = 1;
    while cap < n
        invariant
            0 < n <= usize::MAX / 4,
            1 <= cap <= usize::MAX / 2,
            is_pow2(cap as nat),
        decreases if cap < n { (n - cap) as nat } else { 0nat },
    {
        cap = cap * 2;
    }
    let total = 2 * cap;
    let mut u_seg: Vec<bool> = Vec::with_capacity(total);
    let mut p_seg: Vec<bool> = Vec::with_capacity(total);
    let mut r_seg: Vec<bool> = Vec::with_capacity(total);
    let mut k: usize = 0;
    while k < total
        invariant
            total == 2 * cap,
            0 <= k <= total,
            u_seg@.len() == k,
            p_seg@.len() == k,
            r_seg@.len() == k,
            forall|j: int| 0 <= j < k ==> !u_seg@[j] && !p_seg@[j] && !r_seg@[j],
        decreases total - k,
    {
        u_seg.push(false);
        p_seg.push(false);
        r_seg.push(false);
        k = k + 1;
    }
    let mut i: usize = 0;
    while i < n
        invariant
            0 < n <= cap <= usize::MAX / 2,
            n == unheld_count@.len(),
            n == max_pinned_end@.len(),
            n == retired@.len(),
            u_seg@.len() == 2 * cap,
            p_seg@.len() == 2 * cap,
            r_seg@.len() == 2 * cap,
            0 <= i <= n,
            forall|j: int| 0 <= j < i ==> #[trigger] u_seg@[cap + j] == (unheld_count@[j] > 0),
            forall|j: int| 0 <= j < i ==> #[trigger] p_seg@[cap + j] == (max_pinned_end@[j] > 0),
            forall|j: int| 0 <= j < i ==> #[trigger] r_seg@[cap + j] == retired@[j],
            forall|j: int| n <= j < cap ==> !#[trigger] u_seg@[cap + j],
            forall|j: int| n <= j < cap ==> !#[trigger] p_seg@[cap + j],
            forall|j: int| n <= j < cap ==> !#[trigger] r_seg@[cap + j],
        decreases n - i,
    {
        u_seg.set(cap + i, unheld_count[i] > 0);
        p_seg.set(cap + i, max_pinned_end[i] > 0);
        r_seg.set(cap + i, retired[i]);
        i = i + 1;
    }
    let mut p: usize = cap;
    while p > 1
        invariant
            0 < n <= cap <= usize::MAX / 2,
            n == unheld_count@.len(),
            n == max_pinned_end@.len(),
            n == retired@.len(),
            u_seg@.len() == 2 * cap,
            p_seg@.len() == 2 * cap,
            r_seg@.len() == 2 * cap,
            1 <= p <= cap,
            forall|j: int| 0 <= j < n ==> #[trigger] u_seg@[cap + j] == (unheld_count@[j] > 0),
            forall|j: int| 0 <= j < n ==> #[trigger] p_seg@[cap + j] == (max_pinned_end@[j] > 0),
            forall|j: int| 0 <= j < n ==> #[trigger] r_seg@[cap + j] == retired@[j],
            forall|j: int| n <= j < cap ==> !#[trigger] u_seg@[cap + j],
            forall|j: int| n <= j < cap ==> !#[trigger] p_seg@[cap + j],
            forall|j: int| n <= j < cap ==> !#[trigger] r_seg@[cap + j],
            forall|q: int| p <= q < cap ==> #[trigger] u_seg@[q] == (u_seg@[2 * q] || u_seg@[2 * q + 1]),
            forall|q: int| p <= q < cap ==> #[trigger] p_seg@[q] == (p_seg@[2 * q] || p_seg@[2 * q + 1]),
            forall|q: int| p <= q < cap ==> #[trigger] r_seg@[q] == (r_seg@[2 * q] || r_seg@[2 * q + 1]),
        decreases p,
    {
        p = p - 1;
        let uv = u_seg[2 * p] || u_seg[2 * p + 1];
        let pv = p_seg[2 * p] || p_seg[2 * p + 1];
        let rv = r_seg[2 * p] || r_seg[2 * p + 1];
        u_seg.set(p, uv);
        p_seg.set(p, pv);
        r_seg.set(p, rv);
    }
    proof {
        reveal(bool_seg_wf);
        let ub = unheld_leaf_bits(unheld_count@);
        let pb = pinned_leaf_bits(max_pinned_end@);
        assert forall|j: int| 0 <= j < ub.len() implies #[trigger] u_seg@[cap + j] == ub[j] by {
            assert(u_seg@[cap + j] == (unheld_count@[j] > 0));
        };
        assert forall|j: int| 0 <= j < pb.len() implies #[trigger] p_seg@[cap + j] == pb[j] by {
            assert(p_seg@[cap + j] == (max_pinned_end@[j] > 0));
        };
    }
    (u_seg, p_seg, r_seg, cap)
}

/// Point-updates leaf `idx` of a bottom-up OR-segment tree `(seg, cap)` to `val` in `O(log N)`.
fn update_bool_seg(
    seg: &mut Vec<bool>,
    cap: usize,
    idx: usize,
    val: bool,
    Ghost(pre_bits): Ghost<Seq<bool>>,
    Ghost(post_bits): Ghost<Seq<bool>>,
)
    requires
        bool_seg_wf(pre_bits, old(seg)@, cap),
        post_bits.len() == pre_bits.len(),
        (idx as int) < pre_bits.len(),
        post_bits =~= pre_bits.update(idx as int, val),
    ensures
        bool_seg_wf(post_bits, final(seg)@, cap),
{
    proof {
        reveal(bool_seg_wf);
    }
    if cap == 0 {
        return;
    }
    let mut p: usize = cap + idx;
    seg.set(p, val);
    proof {
        assert forall|q: int| 1 <= q < cap && !is_ancestor(q as nat, (p / 2) as nat)
            implies #[trigger] seg@[q] == (seg@[2 * q] || seg@[2 * q + 1])
        by {
            assert(q != p);
            if 2 * q == p || 2 * q + 1 == p {
                assert(q == p / 2);
                assert(p / 2 >= 1);
                assert(is_ancestor(q as nat, (p / 2) as nat));
            }
            assert(seg@[q] == old(seg)@[q]);
            assert(seg@[2 * q] == old(seg)@[2 * q]);
            assert(seg@[2 * q + 1] == old(seg)@[2 * q + 1]);
        };
    }
    while p > 1
        invariant
            is_pow2(cap as nat),
            cap <= usize::MAX / 2,
            post_bits.len() > 0,
            post_bits.len() <= cap,
            seg@.len() == 2 * cap,
            1 <= p < 2 * cap,
            forall|i: int| 0 <= i < post_bits.len() ==> #[trigger] seg@[cap + i] == post_bits[i],
            forall|i: int| post_bits.len() <= i < cap ==> !#[trigger] seg@[cap + i],
            forall|q: int| 1 <= q < cap && !is_ancestor(q as nat, (p / 2) as nat)
                ==> #[trigger] seg@[q] == (seg@[2 * q] || seg@[2 * q + 1]),
        decreases p,
    {
        let ghost pre_seg = seg@;
        let parent: usize = p / 2;
        let v = seg[2 * parent] || seg[2 * parent + 1];
        seg.set(parent, v);
        proof {
            assert(1 <= parent < cap);
            assert forall|q: int| 1 <= q < cap && !is_ancestor(q as nat, (parent / 2) as nat)
                implies #[trigger] seg@[q] == (seg@[2 * q] || seg@[2 * q + 1])
            by {
                if q == parent {
                    assert(2 * parent != parent && 2 * parent + 1 != parent);
                    assert(seg@[2 * parent] == pre_seg[2 * parent]);
                    assert(seg@[2 * parent + 1] == pre_seg[2 * parent + 1]);
                } else {
                    assert(!is_ancestor(q as nat, parent as nat));
                    assert(pre_seg[q] == (pre_seg[2 * q] || pre_seg[2 * q + 1]));
                    if 2 * q == parent || 2 * q + 1 == parent {
                        assert(q == parent / 2);
                        assert(parent / 2 >= 1);
                        assert(is_ancestor(q as nat, (parent / 2) as nat));
                    }
                    assert(seg@[q] == pre_seg[q]);
                    assert(seg@[2 * q] == pre_seg[2 * q]);
                    assert(seg@[2 * q + 1] == pre_seg[2 * q + 1]);
                }
            };
        }
        p = parent;
    }
    proof {
        assert((p / 2) as nat == 0);
        assert forall|q: int| 1 <= q < cap implies #[trigger] seg@[q] == (seg@[2 * q] || seg@[2 * q + 1]) by {
            assert(!is_ancestor(q as nat, 0nat));
        };
    }
}

/// Finds the largest leaf index `li <= hi` with `bits[li] == true` in `O(log N)` using the
/// bottom-up OR-segment tree `(seg, cap)`.
fn prev_true_leaf(
    seg: &Vec<bool>,
    cap: usize,
    hi: usize,
    Ghost(bits): Ghost<Seq<bool>>,
) -> (res: Option<usize>)
    requires
        bool_seg_wf(bits, seg@, cap),
        cap > 0,
        (hi as int) < bits.len(),
    ensures
        match res {
            Some(li) => {
                &&& li <= hi
                &&& bits[li as int]
                &&& forall|k: int| li < k <= hi ==> !bits[k]
            }
            None => forall|k: int| 0 <= k <= hi ==> !bits[k],
        },
{
    proof {
        reveal(bool_seg_wf);
    }
    let start_pos: usize = cap + hi;
    if seg[start_pos] {
        return Some(hi);
    }
    let mut p: usize = start_pos;
    let ghost mut span: nat = 1;
    let mut found: bool = false;
    while p > 1
        invariant_except_break
            !found,
            p * span <= cap + hi,
            forall|idx: int| p * span <= idx <= cap + hi ==> !#[trigger] seg@[idx],
        invariant
            is_pow2(cap as nat),
            cap <= usize::MAX / 2,
            bits.len() > 0,
            bits.len() <= cap,
            (hi as int) < bits.len(),
            seg@.len() == 2 * cap,
            forall|i: int| 0 <= i < bits.len() ==> #[trigger] seg@[cap + i] == bits[i],
            forall|i: int| bits.len() <= i < cap ==> !#[trigger] seg@[cap + i],
            forall|q: int| 1 <= q < cap ==> #[trigger] seg@[q] == (seg@[2 * q] || seg@[2 * q + 1]),
            is_pow2(span),
            1 <= p < 2 * cap,
            cap <= p * span,
            (p + 1) * span <= 2 * cap,
        ensures
            found ==> {
                &&& seg@[p as int]
                &&& (p + 1) * span <= cap + hi
                &&& forall|idx: int| (p + 1) * span <= idx <= cap + hi ==> !#[trigger] seg@[idx]
            },
            !found ==> {
                &&& p == 1
                &&& forall|idx: int| p * span <= idx <= cap + hi ==> !#[trigger] seg@[idx]
            },
        decreases p,
    {
        proof {
            assert(span < cap) by (nonlinear_arith)
                requires
                    p >= 2,
                    (p + 1) * span <= 2 * cap,
                    cap >= 1,
                    span >= 1,
            ;
            lemma_pow2_divides(span, cap as nat);
            let q = (cap as nat) / span;
            assert(q >= 2 && q % 2 == 0) by (nonlinear_arith)
                requires
                    is_pow2(q),
                    (cap as nat) % span == 0,
                    span < cap,
                    span >= 1,
                    q == (cap as nat) / span,
            ;
            let r = q / 2;
            assert(cap as nat == 2 * r * span) by (nonlinear_arith)
                requires
                    q == 2 * r,
                    (cap as nat) % span == 0,
                    q == (cap as nat) / span,
                    span >= 1,
            ;
            assert(2 * r <= p as nat && (p as nat) + 1 <= 4 * r) by (nonlinear_arith)
                requires
                    cap as nat == 2 * r * span,
                    cap <= p * span,
                    (p + 1) * span <= 2 * cap,
                    span >= 1,
            ;
        }
        if p % 2 == 1 {
            if seg[p - 1] {
                proof {
                    let q = (cap as nat) / span;
                    let r = q / 2;
                    assert(cap as nat == 2 * r * span) by (nonlinear_arith)
                        requires
                            q == 2 * r,
                            (cap as nat) % span == 0,
                            q == (cap as nat) / span,
                            span >= 1,
                    ;
                    assert(2 * r <= (p as nat) - 1) by (nonlinear_arith)
                        requires
                            2 * r <= p as nat,
                            p % 2 == 1,
                    ;
                    assert(cap <= ((p as nat) - 1) * span) by (nonlinear_arith)
                        requires
                            cap as nat == 2 * r * span,
                            2 * r <= (p as nat) - 1,
                            span >= 1,
                    ;
                    assert((((p as nat) - 1) + 1) * span == p * span);
                }
                p = p - 1;
                found = true;
                break;
            }
            proof {
                let q = (cap as nat) / span;
                let r = q / 2;
                assert(cap as nat == 2 * r * span) by (nonlinear_arith)
                    requires
                        q == 2 * r,
                        (cap as nat) % span == 0,
                        q == (cap as nat) / span,
                        span >= 1,
                ;
                assert(2 * r <= (p as nat) - 1) by (nonlinear_arith)
                    requires
                        2 * r <= p as nat,
                        p % 2 == 1,
                ;
                assert(cap <= ((p as nat) - 1) * span) by (nonlinear_arith)
                    requires
                        cap as nat == 2 * r * span,
                        2 * r <= (p as nat) - 1,
                        span >= 1,
                ;
                lemma_seg_node_false(seg@, cap, (p - 1) as nat, span);
                assert(((p as nat) - 1) * span <= (p as nat) * span) by (nonlinear_arith)
                    requires
                        p >= 1,
                        span >= 1,
                ;
                assert(((p / 2) as nat) * (2 * span) == ((p as nat) - 1) * span) by (nonlinear_arith)
                    requires
                        p % 2 == 1,
                ;
                assert((((p / 2) as nat) + 1) * (2 * span) == ((p as nat) + 1) * span) by (nonlinear_arith)
                    requires
                        p % 2 == 1,
                ;
                assert(is_pow2(2 * span)) by {
                    assert((2 * span) % 2 == 0);
                    assert((2 * span) / 2 == span);
                };
            }
            p = p / 2;
            proof {
                span = 2 * span;
            }
        } else {
            proof {
                let q = (cap as nat) / span;
                let r = q / 2;
                assert(cap as nat == 2 * r * span) by (nonlinear_arith)
                    requires
                        q == 2 * r,
                        (cap as nat) % span == 0,
                        q == (cap as nat) / span,
                        span >= 1,
                ;
                assert((p as nat) + 2 <= 4 * r) by (nonlinear_arith)
                    requires
                        (p as nat) + 1 <= 4 * r,
                        p % 2 == 0,
                ;
                assert(((p / 2) as nat) * (2 * span) == (p as nat) * span) by (nonlinear_arith)
                    requires
                        p % 2 == 0,
                ;
                assert((((p / 2) as nat) + 1) * (2 * span) <= 2 * cap) by (nonlinear_arith)
                    requires
                        cap as nat == 2 * r * span,
                        (p as nat) + 2 <= 4 * r,
                        p % 2 == 0,
                        span >= 1,
                ;
                assert(is_pow2(2 * span)) by {
                    assert((2 * span) % 2 == 0);
                    assert((2 * span) / 2 == span);
                };
            }
            p = p / 2;
            proof {
                span = 2 * span;
            }
        }
    }
    if !found {
        proof {
            assert(p == 1);
            assert(span == cap as nat) by (nonlinear_arith)
                requires
                    cap <= 1 * span,
                    2 * span <= 2 * cap,
            ;
            assert(p * span == cap as nat);
            assert forall|k: int| 0 <= k <= hi implies !bits[k] by {
                assert(cap + k >= p * span);
                assert(!seg@[cap + k]);
            };
        }
        return None;
    }
    while p < cap
        invariant
            is_pow2(cap as nat),
            cap <= usize::MAX / 2,
            bits.len() > 0,
            bits.len() <= cap,
            (hi as int) < bits.len(),
            seg@.len() == 2 * cap,
            forall|i: int| 0 <= i < bits.len() ==> #[trigger] seg@[cap + i] == bits[i],
            forall|i: int| bits.len() <= i < cap ==> !#[trigger] seg@[cap + i],
            forall|q: int| 1 <= q < cap ==> #[trigger] seg@[q] == (seg@[2 * q] || seg@[2 * q + 1]),
            is_pow2(span),
            1 <= p < 2 * cap,
            cap <= p * span,
            (p + 1) * span <= cap + hi,
            seg@[p as int],
            forall|idx: int| (p + 1) * span <= idx <= cap + hi ==> !#[trigger] seg@[idx],
        decreases 2 * cap - p,
    {
        proof {
            assert(span >= 2) by (nonlinear_arith)
                requires
                    p < cap,
                    cap <= p * span,
                    is_pow2(span),
            ;
            assert(span % 2 == 0);
            let half = span / 2;
            assert(span == 2 * half);
            assert(seg@[p as int] == (seg@[2 * p] || seg@[2 * p + 1]));
            assert((2 * p) * half == p * span) by (nonlinear_arith)
                requires
                    span == 2 * half,
            ;
            assert((2 * p + 1) * half == p * span + half) by (nonlinear_arith)
                requires
                    span == 2 * half,
            ;
            assert((2 * p + 2) * half == (p + 1) * span) by (nonlinear_arith)
                requires
                    span == 2 * half,
            ;
            assert((2 * p + 1) * half <= (p + 1) * span) by (nonlinear_arith)
                requires
                    span == 2 * half,
                    half >= 1,
            ;
        }
        if seg[2 * p + 1] {
            p = 2 * p + 1;
            proof {
                span = span / 2;
            }
        } else {
            proof {
                let half = span / 2;
                lemma_seg_node_false(seg@, cap, (2 * p + 1) as nat, half);
            }
            p = 2 * p;
            proof {
                span = span / 2;
            }
        }
    }
    let li = p - cap;
    proof {
        assert(span == 1) by (nonlinear_arith)
            requires
                p >= cap,
                (p + 1) * span <= cap + hi,
                hi < cap,
                span >= 1,
        ;
        assert(cap + li == p);
        assert(li < hi);
        assert(seg@[cap + li]);
        assert((li as int) < bits.len()) by {
            if (li as int) >= bits.len() {
                assert(!seg@[cap + li]);
            }
        };
        assert(bits[li as int]);
        assert forall|k: int| li < k <= hi implies !bits[k] by {
            assert(cap + k >= (p + 1) * span);
            assert(!seg@[cap + k]);
        };
    }
    Some(li)
}

/// Leaves that stay as they were except leaf `i`, which holds a range, has a valid summary, and
/// is marked if it holds a retired range, are well formed.
proof fn lemma_leaf_changed(
    s: Seq<Vec<Held>>,
    r0: Seq<bool>,
    f0: Seq<Vec<bool>>,
    mp0: Seq<u64>,
    uc0: Seq<u32>,
    i: int,
    u: Seq<Vec<Held>>,
    r1: Seq<bool>,
    f1: Seq<Vec<bool>>,
    mp1: Seq<u64>,
    uc1: Seq<u32>,
)
    requires
        leaves_wf(s, r0, f0, mp0, uc0),
        0 <= i < s.len(),
        u.len() == s.len(),
        r1.len() == r0.len(),
        f1.len() == f0.len(),
        mp1.len() == mp0.len(),
        uc1.len() == uc0.len(),
        forall|k: int| 0 <= k < s.len() && k != i ==> u[k] == s[k] && r1[k] == r0[k]
            && f1[k] == f0[k] && mp1[k] == mp0[k] && uc1[k] == uc0[k],
        u[i]@.len() > 0,
        leaf_summary_wf(u[i]@, f1[i]@, mp1[i], uc1[i]),
        !r1[i] ==> forall|q: int| 0 <= q < u[i]@.len() ==> !is_retired((#[trigger] u[i]@[q]).hold),
    ensures
        leaves_wf(u, r1, f1, mp1, uc1),
{
    assert forall|k: int| 0 <= k < u.len() implies (#[trigger] u[k])@.len() > 0 by {
        if k != i {
            assert(u[k] == s[k]);
        }
    };
    assert forall|k: int| 0 <= k < u.len() implies leaf_summary_wf(
        (#[trigger] u[k])@,
        f1[k]@,
        mp1[k],
        uc1[k],
    ) by {
        if k != i {
            assert(u[k] == s[k]);
            assert(f1[k] == f0[k]);
            assert(mp1[k] == mp0[k]);
            assert(uc1[k] == uc0[k]);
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

/// Every flat index `0 <= k < flat(s).len()` falls inside some leaf `0 <= m < s.len()`.
proof fn lemma_flat_leaf_of(s: Seq<Vec<Held>>, k: int) -> (m: int)
    requires
        0 <= k < flat(s).len(),
    ensures
        0 <= m < s.len(),
        start(s, m) <= k < start(s, m + 1),
    decreases s.len(),
{
    let n = s.len() as int;
    lemma_index(s, n - 1);
    lemma_start_le(s, n, n);
    if k >= start(s, n - 1) {
        n - 1
    } else {
        let m = lemma_flat_leaf_of(s.drop_last(), k);
        assert(s.drop_last().take(m) =~= s.take(m));
        assert(s.drop_last().take(m + 1) =~= s.take(m + 1));
        m
    }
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
proof fn lemma_leaves_ordered(
    s: Seq<Vec<Held>>,
    retired: Seq<bool>,
    unheld: Seq<Vec<bool>>,
    max_pin: Seq<u64>,
    unheld_cnt: Seq<u32>,
    k: int,
    m: int,
)
    requires
        leaves_wf(s, retired, unheld, max_pin, unheld_cnt),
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
proof fn lemma_seek_end(
    s: Seq<Vec<Held>>,
    retired: Seq<bool>,
    unheld: Seq<Vec<bool>>,
    max_pin: Seq<u64>,
    unheld_cnt: Seq<u32>,
    x: u64,
)
    requires
        leaves_wf(s, retired, unheld, max_pin, unheld_cnt),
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
proof fn lemma_seek_in(
    s: Seq<Vec<Held>>,
    retired: Seq<bool>,
    unheld: Seq<Vec<bool>>,
    max_pin: Seq<u64>,
    unheld_cnt: Seq<u32>,
    x: u64,
    i: int,
    j: int,
)
    requires
        leaves_wf(s, retired, unheld, max_pin, unheld_cnt),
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
    /// Whether `h` is marked unheld-cached in this tree.
    pub(crate) closed spec fn unheld_contains_spec(&self, h: Held) -> bool {
        leaves_wf(
            self.leaves@,
            self.retired@,
            self.unheld@,
            self.max_pinned_end@,
            self.unheld_count@,
        ) && leaves_unheld_contains(self.leaves@, self.unheld@, h)
    }

    /// A tree whose view is ordered is well formed, and its view is its leaves' ranges.
    proof fn lemma_wf(&self)
        requires
            ordered(self@),
        ensures
            leaves_wf(
                self.leaves@,
                self.retired@,
                self.unheld@,
                self.max_pinned_end@,
                self.unheld_count@,
            ),
            segs_wf(
                self.max_pinned_end@,
                self.unheld_count@,
                self.retired@,
                self.unheld_seg@,
                self.pinned_seg@,
                self.retired_seg@,
                self.seg_cap,
            ),
            self@ == flat(self.leaves@),
    {
        if !(leaves_wf(
            self.leaves@,
            self.retired@,
            self.unheld@,
            self.max_pinned_end@,
            self.unheld_count@,
        ) && segs_wf(
            self.max_pinned_end@,
            self.unheld_count@,
            self.retired@,
            self.unheld_seg@,
            self.pinned_seg@,
            self.retired_seg@,
            self.seg_cap,
        )) {
            assert(malformed()[0].bytes == 0);
        }
    }

    /// No range.
    pub(crate) fn new() -> (t: Extents)
        ensures
            t@ == Seq::<Held>::empty(),
            forall|h: Held| !t.unheld_contains_spec(h),
    {
        let t = Extents {
            leaves: Vec::new(),
            retired: Vec::new(),
            unheld: Vec::new(),
            max_pinned_end: Vec::new(),
            unheld_count: Vec::new(),
            unheld_seg: Vec::new(),
            pinned_seg: Vec::new(),
            retired_seg: Vec::new(),
            seg_cap: 0,
        };
        proof {
            reveal(bool_seg_wf);
            assert(leaves_wf(
                t.leaves@,
                t.retired@,
                t.unheld@,
                t.max_pinned_end@,
                t.unheld_count@,
            ));
            assert(segs_wf(
                t.max_pinned_end@,
                t.unheld_count@,
                t.retired@,
                t.unheld_seg@,
                t.pinned_seg@,
                t.retired_seg@,
                t.seg_cap,
            ));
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

    /// Per-leaf maximum pinned exclusive end (spec).
    pub(crate) closed spec fn leaf_max_pinned_end_spec(&self, i: int) -> u64 {
        self.max_pinned_end@[i]
    }

    /// Per-leaf maximum pinned exclusive end (`0` iff every entry in leaf `i` is marked
    /// unheld). Allows `running_reach` to inspect the winning leaf in `O(1)` after
    /// [`Self::last_pinned_leaf`] locates it in `O(log N)`.
    pub(crate) fn leaf_max_pinned_end(&self, i: usize) -> (end: u64)
        requires
            ordered(self@),
            (i as nat) < self.leaf_count_spec(),
        ensures
            end == self.leaf_max_pinned_end_spec(i as int),
            forall|j: int| 0 <= j < self.leaf_spec(i as int).len()
                && !self.unheld_contains_spec(#[trigger] self.leaf_spec(i as int)[j])
                ==> sat_end_spec(self.leaf_spec(i as int)[j]) <= end,
            end > 0 ==> exists|j: int| 0 <= j < self.leaf_spec(i as int).len()
                && sat_end_spec(#[trigger] self.leaf_spec(i as int)[j]) == end,
            end == 0 ==> forall|j: int| 0 <= j < self.leaf_spec(i as int).len()
                ==> self.unheld_contains_spec(#[trigger] self.leaf_spec(i as int)[j]),
    {
        proof {
            self.lemma_wf();
            lemma_leaf_ordered(self.leaves@, i as int);
        }
        let end = self.max_pinned_end[i];
        proof {
            reveal(leaf_summary_wf);
            assert(leaf_summary_wf(
                self.leaves@[i as int]@,
                self.unheld@[i as int]@,
                end,
                self.unheld_count@[i as int],
            ));
            assert forall|j: int| 0 <= j < self.leaf_spec(i as int).len()
                && !self.unheld_contains_spec(#[trigger] self.leaf_spec(i as int)[j])
            implies sat_end_spec(self.leaf_spec(i as int)[j]) <= end by {
                if self.unheld@[i as int]@[j] {
                    assert(self.leaves@[i as int]@[j] == self.leaf_spec(i as int)[j]);
                    assert(leaves_unheld_contains(self.leaves@, self.unheld@, self.leaf_spec(i as int)[j]));
                }
            };
            if end == 0 {
                assert forall|j: int| 0 <= j < self.leaf_spec(i as int).len()
                implies self.unheld_contains_spec(#[trigger] self.leaf_spec(i as int)[j]) by {
                    let h = self.leaves@[i as int]@[j];
                    assert(h.bytes > 0);
                    assert(sat_end_spec(h) > 0);
                    assert(self.unheld@[i as int]@[j]);
                    assert(leaves_unheld_contains(self.leaves@, self.unheld@, h));
                };
            }
        }
        end
    }

    /// Returns the leaf index `m` containing flat index `k` (`0 <= k < self@.len()`).
    pub(crate) proof fn lemma_leaf_of_index(&self, k: int) -> (m: int)
        requires
            ordered(self@),
            0 <= k < self@.len(),
        ensures
            0 <= m < self.leaf_count_spec(),
            self.leaf_start_spec(m) <= k < self.leaf_start_spec(m + 1),
    {
        self.lemma_wf();
        lemma_flat_leaf_of(self.leaves@, k)
    }

    /// Proof counterpart of the `end == 0` case of [`Self::leaf_max_pinned_end`]: any leaf whose
    /// `leaf_max_pinned_end_spec` is `0` contains only entries marked unheld.
    pub(crate) proof fn lemma_leaf_zero_pinned_is_unheld(&self, i: int)
        requires
            ordered(self@),
            0 <= i < self.leaf_count_spec(),
            self.leaf_max_pinned_end_spec(i) == 0,
        ensures
            forall|j: int| 0 <= j < self.leaf_spec(i).len()
                ==> self.unheld_contains_spec(#[trigger] self.leaf_spec(i)[j]),
    {
        self.lemma_wf();
        lemma_leaf_ordered(self.leaves@, i);
        reveal(leaf_summary_wf);
        assert(leaf_summary_wf(
            self.leaves@[i]@,
            self.unheld@[i]@,
            self.max_pinned_end@[i],
            self.unheld_count@[i],
        ));
        assert forall|j: int| 0 <= j < self.leaf_spec(i).len()
            implies self.unheld_contains_spec(#[trigger] self.leaf_spec(i)[j])
        by {
            let h = self.leaves@[i]@[j];
            assert(h.bytes > 0);
            assert(sat_end_spec(h) > 0);
            assert(self.unheld@[i]@[j]);
            assert(leaves_unheld_contains(self.leaves@, self.unheld@, h));
        };
    }

    /// Returns the largest leaf index `li <= hi` that holds at least one unheld entry
    /// (`unheld_count[li] > 0`), in `O(log N)` via `unheld_seg`.
    fn prev_unheld_leaf(&self, hi: usize) -> (res: Option<usize>)
        requires
            ordered(self@),
            (hi as nat) < self.leaf_count_spec(),
        ensures
            match res {
                Some(li) => {
                    &&& li <= hi
                    &&& self.unheld_count@[li as int] > 0
                    &&& forall|k: int| li < k <= hi ==> self.unheld_count@[k] == 0
                }
                None => forall|k: int| 0 <= k <= hi ==> self.unheld_count@[k] == 0,
            },
    {
        proof {
            self.lemma_wf();
        }
        if self.seg_cap > 0 {
            let res = prev_true_leaf(
                &self.unheld_seg,
                self.seg_cap,
                hi,
                Ghost(unheld_leaf_bits(self.unheld_count@)),
            );
            proof {
                let bits = unheld_leaf_bits(self.unheld_count@);
                match res {
                    Some(li) => {
                        assert(bits[li as int]);
                        assert forall|k: int| li < k <= hi implies self.unheld_count@[k] == 0 by {
                            assert(!bits[k]);
                        };
                    }
                    None => {
                        assert forall|k: int| 0 <= k <= hi implies self.unheld_count@[k] == 0 by {
                            assert(!bits[k]);
                        };
                    }
                }
            }
            return res;
        }
        let mut idx: usize = hi;
        loop
            invariant
                ordered(self@),
                leaves_wf(
                    self.leaves@,
                    self.retired@,
                    self.unheld@,
                    self.max_pinned_end@,
                    self.unheld_count@,
                ),
                idx <= hi < self.leaves@.len(),
                forall|k: int| idx < k <= hi ==> self.unheld_count@[k] == 0,
            decreases idx,
        {
            if self.unheld_count[idx] > 0 {
                return Some(idx);
            }
            if idx == 0 {
                return None;
            }
            idx = idx - 1;
        }
    }

    /// Returns the highest leaf index whose `max_pinned_end` is non-zero, in `O(log N)` via
    /// `pinned_seg`, or `None` when every range in the tree is marked unheld.
    pub(crate) fn last_pinned_leaf(&self) -> (res: Option<usize>)
        requires
            ordered(self@),
        ensures
            match res {
                Some(li) => {
                    &&& (li as nat) < self.leaf_count_spec()
                    &&& self.leaf_max_pinned_end_spec(li as int) > 0
                    &&& forall|k: int| li < k < self.leaf_count_spec()
                        ==> self.leaf_max_pinned_end_spec(k) == 0
                }
                None => forall|k: int| 0 <= k < self.leaf_count_spec()
                    ==> self.leaf_max_pinned_end_spec(k) == 0,
            },
    {
        proof {
            self.lemma_wf();
        }
        let n = self.leaves.len();
        if n == 0 {
            return None;
        }
        if self.seg_cap > 0 {
            let res = prev_true_leaf(
                &self.pinned_seg,
                self.seg_cap,
                n - 1,
                Ghost(pinned_leaf_bits(self.max_pinned_end@)),
            );
            proof {
                let bits = pinned_leaf_bits(self.max_pinned_end@);
                match res {
                    Some(li) => {
                        assert(bits[li as int]);
                        assert forall|k: int| li < k < n implies self.max_pinned_end@[k] == 0 by {
                            assert(!bits[k]);
                        };
                    }
                    None => {
                        assert forall|k: int| 0 <= k < n implies self.max_pinned_end@[k] == 0 by {
                            assert(!bits[k]);
                        };
                    }
                }
            }
            return res;
        }
        let mut idx: usize = n - 1;
        loop
            invariant
                ordered(self@),
                leaves_wf(
                    self.leaves@,
                    self.retired@,
                    self.unheld@,
                    self.max_pinned_end@,
                    self.unheld_count@,
                ),
                idx < n == self.leaves@.len(),
                forall|k: int| idx < k < n ==> self.max_pinned_end@[k] == 0,
            decreases idx,
        {
            if self.max_pinned_end[idx] > 0 {
                return Some(idx);
            }
            if idx == 0 {
                return None;
            }
            idx = idx - 1;
        }
    }

    /// Whether any live extent marked unheld reaches strictly past `bound_bytes`, in `O(log N)`
    /// via `prev_unheld_leaf` (plus at most one leaf scan when `bound_bytes` falls inside the
    /// highest unheld leaf).
    pub(crate) fn has_unheld_past(&self, bound_bytes: u64) -> bool
        requires
            ordered(self@),
    {
        proof {
            self.lemma_wf();
        }
        let n = self.leaves.len();
        if n == 0 {
            return false;
        }
        let li = match self.prev_unheld_leaf(n - 1) {
            Some(li) => li,
            None => return false,
        };
        let leaf = &self.leaves[li];
        proof {
            lemma_leaf_summary_wf_flags(
                self.leaves@[li as int]@,
                self.unheld@[li as int]@,
                self.max_pinned_end@[li as int],
                self.unheld_count@[li as int],
            );
        }
        let mut j = leaf.len();
        while j > 0
            invariant
                ordered(self@),
                leaves_wf(
                    self.leaves@,
                    self.retired@,
                    self.unheld@,
                    self.max_pinned_end@,
                    self.unheld_count@,
                ),
                li < self.leaves@.len(),
                leaf == &self.leaves@[li as int],
                self.unheld@[li as int]@.len() == leaf@.len(),
                0 <= j <= leaf@.len(),
            decreases j,
        {
            j = j - 1;
            let e = leaf[j];
            if (e.offset as u128) + (e.bytes as u128) <= (bound_bytes as u128) {
                return false;
            }
            if self.unheld[li][j] {
                return true;
            }
        }
        false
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
                leaves_wf(
                    self.leaves@,
                    self.retired@,
                    self.unheld@,
                    self.max_pinned_end@,
                    self.unheld_count@,
                ),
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

    /// Walks held ranges reaching strictly past `bound_bytes` (`offset + bytes > bound_bytes`)
    /// in **reverse offset order** (tail leaf first) starting strictly before `upper_exclusive`
    /// (or at the arena tail when `None`), returning at most `limit` ranges.
    ///
    /// When `skip_pinned_leaves` is `true`, any leaf with `unheld_count == 0` is jumped over in
    /// `O(log N)` via [`Self::prev_unheld_leaf`] (`unheld_seg`), and total loop steps are capped
    /// at `limit * LEAF` so mixed pinned/unheld leaves never cause unbounded scanning.
    /// Returns `(batch, has_more, next_upper_exclusive)`.
    pub(crate) fn tail_past_bounded(
        &self,
        bound_bytes: u64,
        upper_exclusive: Option<u64>,
        limit: usize,
        skip_pinned_leaves: bool,
    ) -> (res: (Vec<Held>, bool, Option<u64>))
        requires
            ordered(self@),
        ensures
            res.0@.len() <= limit,
    {
        proof {
            self.lemma_wf();
        }
        let n = self.leaves.len();
        if n == 0 {
            return (Vec::new(), false, None);
        }
        // Position `(li, lj)` at the first entry strictly before `upper_exclusive`, or at the
        // very last entry when `upper_exclusive` is `None`.
        let (mut li, mut lj, mut have_pos): (usize, usize, bool) = match upper_exclusive {
            None => {
                let last_leaf = n - 1;
                let last_len = self.leaves[last_leaf].len();
                (last_leaf, last_len - 1, true)
            }
            Some(upper) => {
                let (i0, j0) = self.seek(upper);
                if i0 < n && j0 > 0 {
                    (i0, j0 - 1, true)
                } else if i0 > 0 {
                    let prev_leaf = i0 - 1;
                    let prev_len = self.leaves[prev_leaf].len();
                    (prev_leaf, prev_len - 1, true)
                } else {
                    (0, 0, false)
                }
            }
        };
        let mut v: Vec<Held> = Vec::new();
        let max_steps: usize = if limit <= usize::MAX / LEAF {
            limit * LEAF
        } else {
            usize::MAX
        };
        let mut steps: usize = 0;
        while have_pos && v.len() < limit && steps < max_steps
            invariant
                ordered(self@),
                leaves_wf(
                    self.leaves@,
                    self.retired@,
                    self.unheld@,
                    self.max_pinned_end@,
                    self.unheld_count@,
                ),
                segs_wf(
                    self.max_pinned_end@,
                    self.unheld_count@,
                    self.retired@,
                    self.unheld_seg@,
                    self.pinned_seg@,
                    self.retired_seg@,
                    self.seg_cap,
                ),
                n == self.leaves@.len(),
                have_pos ==> li < n && lj < self.leaves@[li as int]@.len(),
                v@.len() <= limit,
                steps <= max_steps,
            decreases max_steps - steps,
        {
            if skip_pinned_leaves && self.unheld_count[li] == 0 {
                if li == 0 {
                    have_pos = false;
                    break;
                }
                match self.prev_unheld_leaf(li - 1) {
                    Some(prev_li) => {
                        li = prev_li;
                        lj = self.leaves[li].len() - 1;
                    }
                    None => {
                        have_pos = false;
                        break;
                    }
                }
                steps = steps + 1;
                continue;
            }
            let e = self.leaves[li][lj];
            if (e.offset as u128) + (e.bytes as u128) <= (bound_bytes as u128) {
                // Ranges are strictly ordered: every earlier range also ends at or below `bound_bytes`.
                have_pos = false;
                break;
            }
            proof {
                lemma_leaf_summary_wf_flags(
                    self.leaves@[li as int]@,
                    self.unheld@[li as int]@,
                    self.max_pinned_end@[li as int],
                    self.unheld_count@[li as int],
                );
            }
            if !skip_pinned_leaves || self.unheld[li][lj] {
                v.push(e);
            }
            if lj > 0 {
                lj = lj - 1;
            } else if li > 0 {
                li = li - 1;
                lj = self.leaves[li].len() - 1;
            } else {
                have_pos = false;
            }
            steps = steps + 1;
        }
        if have_pos && skip_pinned_leaves && self.unheld_count[li] == 0 {
            if li == 0 {
                have_pos = false;
            } else {
                match self.prev_unheld_leaf(li - 1) {
                    Some(prev_li) => {
                        li = prev_li;
                        lj = self.leaves[li].len() - 1;
                    }
                    None => {
                        have_pos = false;
                    }
                }
            }
        }
        if have_pos {
            let next_e = self.leaves[li][lj];
            if (next_e.offset as u128) + (next_e.bytes as u128) > (bound_bytes as u128) {
                let next_upper = if next_e.offset < u64::MAX {
                    Some(next_e.offset + 1)
                } else {
                    None
                };
                (v, true, next_upper)
            } else {
                (v, false, None)
            }
        } else {
            (v, false, None)
        }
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
            forall|h: Held| !t.unheld_contains_spec(h),
    {
        let mut leaves: Vec<Vec<Held>> = Vec::new();
        let mut retired: Vec<bool> = Vec::new();
        let mut unheld: Vec<Vec<bool>> = Vec::new();
        let mut max_pinned_end: Vec<u64> = Vec::new();
        let mut unheld_count: Vec<u32> = Vec::new();
        let mut leaf: Vec<Held> = Vec::new();
        let mut flags: Vec<bool> = Vec::new();
        let mut marked = false;
        let mut k: usize = 0;
        while k < v.len()
            invariant
                0 <= k <= v@.len(),
                leaves_wf(leaves@, retired@, unheld@, max_pinned_end@, unheld_count@),
                forall|h: Held| !leaves_unheld_contains(leaves@, unheld@, h),
                flat(leaves@) + leaf@ == v@.subrange(0, k as int),
                leaf@.len() < LEAF / 2,
                flags@.len() == leaf@.len(),
                forall|j: int| 0 <= j < flags@.len() ==> !flags@[j],
                !marked ==> forall|j: int| 0 <= j < leaf@.len() ==> !is_retired((#[trigger] leaf@[j]).hold),
            decreases v@.len() - k,
        {
            if is_retired_exec(v[k].hold) {
                marked = true;
            }
            leaf.push(v[k]);
            flags.push(false);
            proof {
                assert(v@.subrange(0, k + 1) =~= v@.subrange(0, k as int).push(v@[k as int]));
                assert(flat(leaves@) + leaf@ =~= v@.subrange(0, k + 1));
            }
            if leaf.len() == LEAF / 2 {
                let ghost before = leaves@;
                let ghost before_u = unheld@;
                let ghost before_r = retired@;
                let ghost before_mp = max_pinned_end@;
                let ghost before_uc = unheld_count@;
                let mut full: Vec<Held> = Vec::new();
                let mut full_flags: Vec<bool> = Vec::new();
                core::mem::swap(&mut leaf, &mut full);
                core::mem::swap(&mut flags, &mut full_flags);
                let (mp, uc) = compute_leaf_summary(&full, &full_flags);
                let leaf_marked = marked;
                marked = false;
                leaves.push(full);
                retired.push(leaf_marked);
                unheld.push(full_flags);
                max_pinned_end.push(mp);
                unheld_count.push(uc);
                proof {
                    lemma_flat_push(before, full);
                    lemma_pushed_wf(before, before_r, before_u, before_mp, before_uc, full, leaf_marked, full_flags, mp, uc);
                    assert(leaves@ =~= before.push(full));
                    assert(retired@ =~= before_r.push(leaf_marked));
                    assert(unheld@ =~= before_u.push(full_flags));
                    assert(max_pinned_end@ =~= before_mp.push(mp));
                    assert(unheld_count@ =~= before_uc.push(uc));
                    assert forall|h: Held| !leaves_unheld_contains(leaves@, unheld@, h) by {
                        if leaves_unheld_contains(leaves@, unheld@, h) {
                            let (li, lj) = choose|li: int, lj: int|
                                0 <= li < leaves@.len()
                                && 0 <= lj < leaves@[li]@.len()
                                && leaves@[li]@[lj] == h
                                && unheld@[li]@[lj];
                            if li < before.len() {
                                assert(before[li]@[lj] == h && before_u[li]@[lj]);
                                assert(leaves_unheld_contains(before, before_u, h));
                            }
                        }
                    };
                    assert(flat(leaves@) + leaf@ =~= flat(leaves@));
                }
            }
            k = k + 1;
        }
        if leaf.len() > 0 {
            let ghost before = leaves@;
            let ghost before_u = unheld@;
            let ghost before_r = retired@;
            let ghost before_mp = max_pinned_end@;
            let ghost before_uc = unheld_count@;
            let (mp, uc) = compute_leaf_summary(&leaf, &flags);
            let ghost last = leaf;
            let ghost last_flags = flags;
            leaves.push(leaf);
            retired.push(marked);
            unheld.push(flags);
            max_pinned_end.push(mp);
            unheld_count.push(uc);
            proof {
                lemma_flat_push(before, last);
                lemma_pushed_wf(before, before_r, before_u, before_mp, before_uc, last, marked, last_flags, mp, uc);
                assert(leaves@ =~= before.push(last));
                assert(retired@ =~= before_r.push(marked));
                assert(unheld@ =~= before_u.push(last_flags));
                assert(max_pinned_end@ =~= before_mp.push(mp));
                assert(unheld_count@ =~= before_uc.push(uc));
                assert forall|h: Held| !leaves_unheld_contains(leaves@, unheld@, h) by {
                    if leaves_unheld_contains(leaves@, unheld@, h) {
                        let (li, lj) = choose|li: int, lj: int|
                            0 <= li < leaves@.len()
                            && 0 <= lj < leaves@[li]@.len()
                            && leaves@[li]@[lj] == h
                            && unheld@[li]@[lj];
                        if li < before.len() {
                            assert(before[li]@[lj] == h && before_u[li]@[lj]);
                            assert(leaves_unheld_contains(before, before_u, h));
                        }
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
        let (unheld_seg, pinned_seg, retired_seg, seg_cap) = build_segs(&max_pinned_end, &unheld_count, &retired);
        Extents {
            leaves,
            retired,
            unheld,
            max_pinned_end,
            unheld_count,
            unheld_seg,
            pinned_seg,
            retired_seg,
            seg_cap,
        }
    }

    /// The first leaf whose last range starts at or after `x`: every leaf before it lies wholly
    /// before `x`.
    fn leaf_lower(&self, x: u64) -> (i: usize)
        requires
            leaves_wf(
                self.leaves@,
                self.retired@,
                self.unheld@,
                self.max_pinned_end@,
                self.unheld_count@,
            ),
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
                leaves_wf(
                    s,
                    self.retired@,
                    self.unheld@,
                    self.max_pinned_end@,
                    self.unheld_count@,
                ),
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
                            lemma_leaves_ordered(
                                s,
                                self.retired@,
                                self.unheld@,
                                self.max_pinned_end@,
                                self.unheld_count@,
                                k,
                                mid as int,
                            );
                        }
                    };
                }
                lo = mid + 1;
            } else {
                proof {
                    assert forall|k: int| mid <= k < s.len() implies (#[trigger] s[k])@.last().offset >= x by {
                        if k > mid {
                            lemma_leaves_ordered(
                                s,
                                self.retired@,
                                self.unheld@,
                                self.max_pinned_end@,
                                self.unheld_count@,
                                mid as int,
                                k,
                            );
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
            leaves_wf(
                self.leaves@,
                self.retired@,
                self.unheld@,
                self.max_pinned_end@,
                self.unheld_count@,
            ),
            segs_wf(
                self.max_pinned_end@,
                self.unheld_count@,
                self.retired@,
                self.unheld_seg@,
                self.pinned_seg@,
                self.retired_seg@,
                self.seg_cap,
            ),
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
                lemma_seek_end(
                    s,
                    self.retired@,
                    self.unheld@,
                    self.max_pinned_end@,
                    self.unheld_count@,
                    x,
                );
                lemma_start_le(s, i as int, i as int);
            }
            return (i, 0);
        }
        proof {
            lemma_leaf_ordered(s, i as int);
        }
        let j = super::lower(&self.leaves[i], x);
        proof {
            lemma_seek_in(
                s,
                self.retired@,
                self.unheld@,
                self.max_pinned_end@,
                self.unheld_count@,
                x,
                i as int,
                j as int,
            );
        }
        (i, j)
    }

    /// The range at place `g` of the whole, which is place `j` of leaf `i`.
    proof fn lemma_at(&self, i: int, j: int)
        requires
            leaves_wf(
                self.leaves@,
                self.retired@,
                self.unheld@,
                self.max_pinned_end@,
                self.unheld_count@,
            ),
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
    #[verifier::spinoff_prover]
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

    /// Splits leaf `i` into two halves; the ranges and their unheld flags stay as they were.
    fn split(&mut self, i: usize)
        requires
            leaves_wf(
                old(self).leaves@,
                old(self).retired@,
                old(self).unheld@,
                old(self).max_pinned_end@,
                old(self).unheld_count@,
            ),
            i < old(self).leaves@.len(),
            i < usize::MAX,
            old(self).leaves@[i as int]@.len() >= 2,
        ensures
            leaves_wf(
                final(self).leaves@,
                final(self).retired@,
                final(self).unheld@,
                final(self).max_pinned_end@,
                final(self).unheld_count@,
            ),
            segs_wf(
                final(self).max_pinned_end@,
                final(self).unheld_count@,
                final(self).retired@,
                final(self).unheld_seg@,
                final(self).pinned_seg@,
                final(self).retired_seg@,
                final(self).seg_cap,
            ),
            flat(final(self).leaves@) == flat(old(self).leaves@),
            forall|h: Held| leaves_unheld_contains(final(self).leaves@, final(self).unheld@, h)
                ==> leaves_unheld_contains(old(self).leaves@, old(self).unheld@, h),
    {
        let ghost s = self.leaves@;
        let ghost r0 = self.retired@;
        let ghost f0 = self.unheld@;
        let ghost mp0 = self.max_pinned_end@;
        let ghost uc0 = self.unheld_count@;
        let half = self.leaves[i].len() / 2;
        let mut left: Vec<Held> = Vec::new();
        let mut left_flags: Vec<bool> = Vec::new();
        core::mem::swap(&mut left, &mut self.leaves[i]);
        core::mem::swap(&mut left_flags, &mut self.unheld[i]);
        let ghost whole = left@;
        let ghost whole_flags = left_flags@;
        proof {
            lemma_leaf_summary_wf_flags(s[i as int]@, f0[i as int]@, mp0[i as int], uc0[i as int]);
        }
        let right = left.split_off(half);
        let right_flags = left_flags.split_off(half);
        let marked = self.retired[i];
        proof {
            assert(whole =~= left@ + right@);
            assert(whole_flags =~= left_flags@ + right_flags@);
            assert forall|j: int| 0 <= j < left@.len() && left_flags@[j] implies is_live((#[trigger] left@[j]).hold) by {
                assert(left@[j] == whole[j] && left_flags@[j] == whole_flags[j]);
                assert(s[i as int]@[j] == whole[j] && f0[i as int]@[j] == whole_flags[j]);
            };
            assert forall|j: int| 0 <= j < right@.len() && right_flags@[j] implies is_live((#[trigger] right@[j]).hold) by {
                assert(right@[j] == whole[half + j] && right_flags@[j] == whole_flags[half + j]);
                assert(s[i as int]@[half + j] == whole[half + j] && f0[i as int]@[half + j] == whole_flags[half + j]);
            };
        }
        let (l_mp, l_uc) = compute_leaf_summary(&left, &left_flags);
        let (r_mp, r_uc) = compute_leaf_summary(&right, &right_flags);
        self.leaves.set(i, left);
        self.leaves.insert(i + 1, right);
        self.retired.insert(i + 1, marked);
        self.unheld.set(i, left_flags);
        self.unheld.insert(i + 1, right_flags);
        self.max_pinned_end.set(i, l_mp);
        self.max_pinned_end.insert(i + 1, r_mp);
        self.unheld_count.set(i, l_uc);
        self.unheld_count.insert(i + 1, r_uc);
        let (u_seg, p_seg, r_seg, cap) = build_segs(&self.max_pinned_end, &self.unheld_count, &self.retired);
        self.unheld_seg = u_seg;
        self.pinned_seg = p_seg;
        self.retired_seg = r_seg;
        self.seg_cap = cap;
        proof {
            let u = self.leaves@;
            let uf = self.unheld@;
            assert(u =~= s.update(i as int, left).insert(i + 1, right));
            assert(uf =~= f0.update(i as int, left_flags).insert(i + 1, right_flags));
            lemma_flat_split(s, i as int, left, right);
            lemma_flat_at(s, i as int);
            assert(flat(u) =~= flat(s));
            assert(self.retired@ =~= r0.insert(i + 1, marked));
            assert(self.max_pinned_end@ =~= mp0.update(i as int, l_mp).insert(i + 1, r_mp));
            assert(self.unheld_count@ =~= uc0.update(i as int, l_uc).insert(i + 1, r_uc));
            assert forall|k: int| 0 <= k < u.len() implies (#[trigger] u[k])@.len() > 0 by {
                if k < i {
                    assert(u[k] == s[k]);
                } else if k > i + 1 {
                    assert(u[k] == s[k - 1]);
                }
            };
            assert forall|k: int| 0 <= k < u.len() implies leaf_summary_wf(
                (#[trigger] u[k])@,
                uf[k]@,
                self.max_pinned_end@[k],
                self.unheld_count@[k],
            ) by {
                if k < i {
                    assert(u[k] == s[k] && uf[k] == f0[k] && self.max_pinned_end@[k] == mp0[k] && self.unheld_count@[k] == uc0[k]);
                } else if k > i + 1 {
                    assert(u[k] == s[k - 1] && uf[k] == f0[k - 1] && self.max_pinned_end@[k] == mp0[k - 1] && self.unheld_count@[k] == uc0[k - 1]);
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
            assert forall|h: Held| leaves_unheld_contains(u, uf, h)
                implies leaves_unheld_contains(s, f0, h) by {
                let (li, lj) = choose|li: int, lj: int|
                    0 <= li < u.len() && 0 <= lj < u[li]@.len() && u[li]@[lj] == h && uf[li]@[lj];
                if li < i {
                    assert(s[li]@[lj] == h && f0[li]@[lj]);
                } else if li == i {
                    assert(s[i as int]@[lj] == h && f0[i as int]@[lj]);
                } else if li == i + 1 {
                    assert(s[i as int]@[half + lj] == h && f0[i as int]@[half + lj]);
                } else {
                    assert(s[li - 1]@[lj] == h && f0[li - 1]@[lj]);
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
            forall|h: Held| final(self).unheld_contains_spec(h) ==> old(self).unheld_contains_spec(h),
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
            forall|h: Held| !final(self).unheld_contains_spec(h),
    {
        proof {
            self.lemma_wf();
            assert(self.leaves@ =~= Seq::<Vec<Held>>::empty());
        }
        let mut leaf: Vec<Held> = Vec::new();
        leaf.push(e);
        let mut flags: Vec<bool> = Vec::new();
        flags.push(false);
        let end = sat_end_exec(e);
        self.leaves.push(leaf);
        self.retired.push(is_retired_exec(e.hold));
        self.unheld.push(flags);
        self.max_pinned_end.push(end);
        self.unheld_count.push(0);
        let (u_seg, p_seg, r_seg, cap) = build_segs(&self.max_pinned_end, &self.unheld_count, &self.retired);
        self.unheld_seg = u_seg;
        self.pinned_seg = p_seg;
        self.retired_seg = r_seg;
        self.seg_cap = cap;
        proof {
            reveal(leaf_summary_wf);
            assert(self.leaves@ =~= seq![leaf]);
            lemma_flat_one(leaf);
            assert(leaf@ =~= seq![e]);
            assert(leaf@[0] == e && !flags@[0] && sat_end_spec(leaf@[0]) == end);
            assert(leaf_summary_wf(leaf@, flags@, end, 0));
            assert(leaves_wf(
                self.leaves@,
                self.retired@,
                self.unheld@,
                self.max_pinned_end@,
                self.unheld_count@,
            ));
            self.lemma_wf_view();
        }
    }

    /// Adds `e` at place `j` of leaf `i`, which is place `g` of the whole; returns the leaf's
    /// new number of ranges.
    fn insert_in(&mut self, i: usize, j: usize, e: Held, Ghost(g): Ghost<int>) -> (grown: usize)
        requires
            leaves_wf(
                old(self).leaves@,
                old(self).retired@,
                old(self).unheld@,
                old(self).max_pinned_end@,
                old(self).unheld_count@,
            ),
            segs_wf(
                old(self).max_pinned_end@,
                old(self).unheld_count@,
                old(self).retired@,
                old(self).unheld_seg@,
                old(self).pinned_seg@,
                old(self).retired_seg@,
                old(self).seg_cap,
            ),
            i < old(self).leaves@.len(),
            j <= old(self).leaves@[i as int]@.len(),
            g == start(old(self).leaves@, i as int) + j,
        ensures
            leaves_wf(
                final(self).leaves@,
                final(self).retired@,
                final(self).unheld@,
                final(self).max_pinned_end@,
                final(self).unheld_count@,
            ),
            segs_wf(
                final(self).max_pinned_end@,
                final(self).unheld_count@,
                final(self).retired@,
                final(self).unheld_seg@,
                final(self).pinned_seg@,
                final(self).retired_seg@,
                final(self).seg_cap,
            ),
            flat(final(self).leaves@) == flat(old(self).leaves@).insert(g, e),
            i < final(self).leaves@.len(),
            grown == final(self).leaves@[i as int]@.len(),
            grown >= 2 || final(self).leaves@[i as int]@.len() >= 1,
            forall|h: Held| leaves_unheld_contains(final(self).leaves@, final(self).unheld@, h)
                ==> leaves_unheld_contains(old(self).leaves@, old(self).unheld@, h),
    {
        let ghost s = self.leaves@;
        let ghost r0 = self.retired@;
        let ghost f0 = self.unheld@;
        let ghost mp0 = self.max_pinned_end@;
        let ghost uc0 = self.unheld_count@;
        let mut leaf: Vec<Held> = Vec::new();
        let mut flags: Vec<bool> = Vec::new();
        core::mem::swap(&mut leaf, &mut self.leaves[i]);
        core::mem::swap(&mut flags, &mut self.unheld[i]);
        proof {
            lemma_leaf_summary_wf_flags(s[i as int]@, f0[i as int]@, mp0[i as int], uc0[i as int]);
        }
        leaf.insert(j, e);
        flags.insert(j, false);
        proof {
            assert forall|q: int| 0 <= q < leaf@.len() && flags@[q] implies is_live((#[trigger] leaf@[q]).hold) by {
                if q < j {
                    assert(leaf@[q] == s[i as int]@[q] && flags@[q] == f0[i as int]@[q]);
                } else if q > j {
                    assert(leaf@[q] == s[i as int]@[q - 1] && flags@[q] == f0[i as int]@[q - 1]);
                }
            };
        }
        let (mp, uc) = compute_leaf_summary(&leaf, &flags);
        let grown = leaf.len();
        self.leaves.set(i, leaf);
        self.unheld.set(i, flags);
        self.max_pinned_end.set(i, mp);
        self.unheld_count.set(i, uc);
        update_bool_seg(
            &mut self.unheld_seg,
            self.seg_cap,
            i,
            uc > 0,
            Ghost(unheld_leaf_bits(uc0)),
            Ghost(unheld_leaf_bits(self.unheld_count@)),
        );
        update_bool_seg(
            &mut self.pinned_seg,
            self.seg_cap,
            i,
            mp > 0,
            Ghost(pinned_leaf_bits(mp0)),
            Ghost(pinned_leaf_bits(self.max_pinned_end@)),
        );
        if is_retired_exec(e.hold) {
            self.retired.set(i, true);
            update_bool_seg(
                &mut self.retired_seg,
                self.seg_cap,
                i,
                true,
                Ghost(r0),
                Ghost(self.retired@),
            );
        }
        proof {
            let u = self.leaves@;
            let uf = self.unheld@;
            assert(u =~= s.update(i as int, leaf));
            assert(uf =~= f0.update(i as int, flags));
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
            lemma_leaf_changed(s, r0, f0, mp0, uc0, i as int, u, self.retired@, uf, self.max_pinned_end@, self.unheld_count@);
            assert forall|h: Held| leaves_unheld_contains(u, uf, h)
                implies leaves_unheld_contains(s, f0, h) by {
                let (li, lj) = choose|li: int, lj: int|
                    0 <= li < u.len() && 0 <= lj < u[li]@.len() && u[li]@[lj] == h && uf[li]@[lj];
                if li != i {
                    assert(s[li]@[lj] == h && f0[li]@[lj]);
                } else if lj < j {
                    assert(s[i as int]@[lj] == h && f0[i as int]@[lj]);
                } else {
                    assert(lj > j);
                    assert(s[i as int]@[lj - 1] == h && f0[i as int]@[lj - 1]);
                }
            };
        }
        grown
    }

    /// The view of a tree with well-formed leaves and segment trees is their ranges.
    proof fn lemma_wf_view(&self)
        requires
            leaves_wf(
                self.leaves@,
                self.retired@,
                self.unheld@,
                self.max_pinned_end@,
                self.unheld_count@,
            ),
            segs_wf(
                self.max_pinned_end@,
                self.unheld_count@,
                self.retired@,
                self.unheld_seg@,
                self.pinned_seg@,
                self.retired_seg@,
                self.seg_cap,
            ),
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
            leaves_wf(
                self.leaves@,
                self.retired@,
                self.unheld@,
                self.max_pinned_end@,
                self.unheld_count@,
            ),
            segs_wf(
                self.max_pinned_end@,
                self.unheld_count@,
                self.retired@,
                self.unheld_seg@,
                self.pinned_seg@,
                self.retired_seg@,
                self.seg_cap,
            ),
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

    /// Sets or clears the per-range unheld-cached flag for the range starting at `offset` (if
    /// present), updating its leaf summary (`max_pinned_end`, `unheld_count`) in `O(log n + LEAF)`
    /// without altering `self@`.
    pub(crate) fn set_unheld(&mut self, offset: u64, flag: bool)
        requires
            ordered(old(self)@),
        ensures
            final(self)@ == old(self)@,
            forall|h: Held| final(self).unheld_contains_spec(h) ==> {
                if h.offset == offset {
                    flag && is_live(h.hold)
                } else {
                    old(self).unheld_contains_spec(h)
                }
            },
            !flag ==> forall|h: Held| final(self).unheld_contains_spec(h)
                ==> old(self).unheld_contains_spec(h) && h.offset != offset,
    {
        let ghost pre = self@;
        let (i, j) = self.seek(offset);
        if i >= self.leaves.len() || self.leaves[i][j].offset != offset {
            proof {
                if i < self.leaves.len() {
                    self.lemma_at(i as int, j as int);
                }
                assert forall|h: Held| self.unheld_contains_spec(h) implies h.offset != offset by {
                    let (li, lj) = choose|li: int, lj: int|
                        0 <= li < self.leaves@.len()
                        && 0 <= lj < self.leaves@[li]@.len()
                        && self.leaves@[li]@[lj] == h
                        && self.unheld@[li]@[lj];
                    self.lemma_at(li, lj);
                    let g = start(self.leaves@, i as int) + j;
                    let idx = start(self.leaves@, li) + lj;
                    if idx < g {
                        assert(self@[idx].offset < offset);
                    } else if idx > g {
                        lemma_ordered_before(self@, g, idx);
                    }
                };
            }
            return;
        }
        let ghost s = self.leaves@;
        let ghost r0 = self.retired@;
        let ghost f0 = self.unheld@;
        let ghost mp0 = self.max_pinned_end@;
        let ghost uc0 = self.unheld_count@;
        let target = self.leaves[i][j];
        proof {
            lemma_leaf_summary_wf_flags(s[i as int]@, f0[i as int]@, mp0[i as int], uc0[i as int]);
        }
        let eff = flag && is_live_exec(target.hold);
        if self.unheld[i][j] == eff {
            proof {
                self.lemma_at(i as int, j as int);
                let g = start(s, i as int) + j;
                assert forall|h: Held| self.unheld_contains_spec(h) && h.offset == offset
                    implies flag && is_live(h.hold) by {
                    let (li, lj) = choose|li: int, lj: int|
                        0 <= li < s.len() && 0 <= lj < s[li]@.len() && s[li]@[lj] == h && f0[li]@[lj];
                    self.lemma_at(li, lj);
                    let idx = start(s, li) + lj;
                    lemma_ordered_unique(self@, idx, g);
                    assert(h == target);
                    assert(li == i && lj == j) by {
                        if li < i {
                            lemma_start_le(s, li + 1, i as int);
                            lemma_index(s, li);
                        } else if li > i {
                            lemma_start_le(s, i + 1, li);
                            lemma_index(s, i as int);
                        }
                    };
                };
            }
            return;
        }
        let mut flags: Vec<bool> = Vec::new();
        core::mem::swap(&mut flags, &mut self.unheld[i]);
        flags.set(j, eff);
        proof {
            assert forall|q: int| 0 <= q < self.leaves@[i as int]@.len() && flags@[q]
                implies is_live((#[trigger] self.leaves@[i as int]@[q]).hold) by {
                if q != j {
                    assert(flags@[q] == f0[i as int]@[q]);
                }
            };
        }
        let (mp, uc) = compute_leaf_summary(&self.leaves[i], &flags);
        self.unheld.set(i, flags);
        self.max_pinned_end.set(i, mp);
        self.unheld_count.set(i, uc);
        update_bool_seg(
            &mut self.unheld_seg,
            self.seg_cap,
            i,
            uc > 0,
            Ghost(unheld_leaf_bits(uc0)),
            Ghost(unheld_leaf_bits(self.unheld_count@)),
        );
        update_bool_seg(
            &mut self.pinned_seg,
            self.seg_cap,
            i,
            mp > 0,
            Ghost(pinned_leaf_bits(mp0)),
            Ghost(pinned_leaf_bits(self.max_pinned_end@)),
        );
        proof {
            let uf = self.unheld@;
            assert(uf =~= f0.update(i as int, flags));
            lemma_leaf_changed(s, r0, f0, mp0, uc0, i as int, self.leaves@, self.retired@, uf, self.max_pinned_end@, self.unheld_count@);
            self.lemma_wf_view();
            assert(self@ == pre);
            self.lemma_at(i as int, j as int);
            let g = start(s, i as int) + j;
            assert forall|h: Held| self.unheld_contains_spec(h) implies {
                if h.offset == offset {
                    flag && is_live(h.hold)
                } else {
                    old(self).unheld_contains_spec(h)
                }
            } by {
                let (li, lj) = choose|li: int, lj: int|
                    0 <= li < s.len() && 0 <= lj < s[li]@.len() && s[li]@[lj] == h && uf[li]@[lj];
                self.lemma_at(li, lj);
                let idx = start(s, li) + lj;
                if h.offset == offset {
                    lemma_ordered_unique(self@, idx, g);
                    assert(li == i && lj == j) by {
                        if li < i {
                            lemma_start_le(s, li + 1, i as int);
                            lemma_index(s, li);
                        } else if li > i {
                            lemma_start_le(s, i + 1, li);
                            lemma_index(s, i as int);
                        }
                    };
                    assert(uf[i as int]@[j as int] == eff);
                } else {
                    if li == i {
                        assert(lj != j);
                        assert(f0[i as int]@[lj]);
                    } else {
                        assert(f0[li]@[lj]);
                    }
                    assert(leaves_unheld_contains(s, f0, h));
                }
            };
        }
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
            forall|h: Held| final(self).unheld_contains_spec(h) ==> old(self).unheld_contains_spec(h),
    {
        let ghost pre = self@;
        let (i, j) = self.locate(offset, Ghost(k));
        proof {
            lemma_set_hold(pre, k, hold);
        }
        let ghost s = self.leaves@;
        let ghost r0 = self.retired@;
        let ghost f0 = self.unheld@;
        let ghost mp0 = self.max_pinned_end@;
        let ghost uc0 = self.unheld_count@;
        let mut leaf: Vec<Held> = Vec::new();
        let mut flags: Vec<bool> = Vec::new();
        core::mem::swap(&mut leaf, &mut self.leaves[i]);
        core::mem::swap(&mut flags, &mut self.unheld[i]);
        proof {
            lemma_leaf_summary_wf_flags(s[i as int]@, f0[i as int]@, mp0[i as int], uc0[i as int]);
        }
        let e = leaf[j];
        leaf.set(j, Held { offset: e.offset, bytes: e.bytes, align: e.align, hold });
        flags.set(j, false);
        proof {
            assert forall|q: int| 0 <= q < leaf@.len() && flags@[q] implies is_live((#[trigger] leaf@[q]).hold) by {
                if q != j {
                    assert(leaf@[q] == s[i as int]@[q] && flags@[q] == f0[i as int]@[q]);
                }
            };
        }
        let (mp, uc) = compute_leaf_summary(&leaf, &flags);
        self.leaves.set(i, leaf);
        self.unheld.set(i, flags);
        self.max_pinned_end.set(i, mp);
        self.unheld_count.set(i, uc);
        update_bool_seg(
            &mut self.unheld_seg,
            self.seg_cap,
            i,
            uc > 0,
            Ghost(unheld_leaf_bits(uc0)),
            Ghost(unheld_leaf_bits(self.unheld_count@)),
        );
        update_bool_seg(
            &mut self.pinned_seg,
            self.seg_cap,
            i,
            mp > 0,
            Ghost(pinned_leaf_bits(mp0)),
            Ghost(pinned_leaf_bits(self.max_pinned_end@)),
        );
        if is_retired_exec(hold) {
            self.retired.set(i, true);
            update_bool_seg(
                &mut self.retired_seg,
                self.seg_cap,
                i,
                true,
                Ghost(r0),
                Ghost(self.retired@),
            );
        }
        proof {
            let u = self.leaves@;
            let uf = self.unheld@;
            let post = pre.update(k, Held { offset: pre[k].offset, bytes: pre[k].bytes, align: pre[k].align, hold });
            assert(u =~= s.update(i as int, leaf));
            assert(uf =~= f0.update(i as int, flags));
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
            lemma_leaf_changed(s, r0, f0, mp0, uc0, i as int, u, self.retired@, uf, self.max_pinned_end@, self.unheld_count@);
            self.lemma_wf_view();
            assert forall|h: Held| self.unheld_contains_spec(h) implies old(self).unheld_contains_spec(h) by {
                let (li, lj) = choose|li: int, lj: int|
                    0 <= li < u.len() && 0 <= lj < u[li]@.len() && u[li]@[lj] == h && uf[li]@[lj];
                if li != i {
                    assert(s[li]@[lj] == h && f0[li]@[lj]);
                } else {
                    assert(lj != j);
                    assert(s[i as int]@[lj] == h && f0[i as int]@[lj]);
                }
            };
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
            forall|h: Held| final(self).unheld_contains_spec(h) ==> old(self).unheld_contains_spec(h),
    {
        let ghost pre = self@;
        let (i, j) = self.locate(offset, Ghost(k));
        proof {
            lemma_remove(pre, k);
        }
        let count = self.leaves.len();
        let ghost s = self.leaves@;
        let ghost r0 = self.retired@;
        let ghost f0 = self.unheld@;
        let ghost mp0 = self.max_pinned_end@;
        let ghost uc0 = self.unheld_count@;
        let mut leaf: Vec<Held> = Vec::new();
        let mut flags: Vec<bool> = Vec::new();
        core::mem::swap(&mut leaf, &mut self.leaves[i]);
        core::mem::swap(&mut flags, &mut self.unheld[i]);
        proof {
            lemma_leaf_summary_wf_flags(s[i as int]@, f0[i as int]@, mp0[i as int], uc0[i as int]);
        }
        let gone = leaf.remove(j);
        let _ = flags.remove(j);
        let left = leaf.len();
        self.leaves.set(i, leaf);
        self.unheld.set(i, flags);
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
            self.unheld.remove(i);
            self.max_pinned_end.remove(i);
            self.unheld_count.remove(i);
            let (u_seg, p_seg, r_seg, cap) = build_segs(&self.max_pinned_end, &self.unheld_count, &self.retired);
            self.unheld_seg = u_seg;
            self.pinned_seg = p_seg;
            self.retired_seg = r_seg;
            self.seg_cap = cap;
            proof {
                lemma_flat_drop(u, i as int);
                assert(self.leaves@ =~= u.remove(i as int));
                assert(self.retired@ =~= r0.remove(i as int));
                assert(self.unheld@ =~= f0.remove(i as int));
                assert(self.max_pinned_end@ =~= mp0.remove(i as int));
                assert(self.unheld_count@ =~= uc0.remove(i as int));
                assert forall|m: int| 0 <= m < self.leaves@.len() implies (#[trigger] self.leaves@[m])@.len() > 0 by {
                    if m < i {
                        assert(self.leaves@[m] == s[m]);
                    } else {
                        assert(self.leaves@[m] == s[m + 1]);
                    }
                };
                assert forall|m: int| 0 <= m < self.leaves@.len() implies leaf_summary_wf(
                    (#[trigger] self.leaves@[m])@,
                    self.unheld@[m]@,
                    self.max_pinned_end@[m],
                    self.unheld_count@[m],
                ) by {
                    if m < i {
                        assert(self.leaves@[m] == s[m] && self.unheld@[m] == f0[m] && self.max_pinned_end@[m] == mp0[m] && self.unheld_count@[m] == uc0[m]);
                    } else {
                        assert(self.leaves@[m] == s[m + 1] && self.unheld@[m] == f0[m + 1] && self.max_pinned_end@[m] == mp0[m + 1] && self.unheld_count@[m] == uc0[m + 1]);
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
                assert forall|h: Held| leaves_unheld_contains(self.leaves@, self.unheld@, h)
                    implies leaves_unheld_contains(s, f0, h) by {
                    let (li, lj) = choose|li: int, lj: int|
                        0 <= li < self.leaves@.len() && 0 <= lj < self.leaves@[li]@.len()
                        && self.leaves@[li]@[lj] == h && self.unheld@[li]@[lj];
                    if li < i {
                        assert(s[li]@[lj] == h && f0[li]@[lj]);
                    } else {
                        assert(s[li + 1]@[lj] == h && f0[li + 1]@[lj]);
                    }
                };
            }
        } else {
            proof {
                assert forall|q: int| 0 <= q < self.leaves@[i as int]@.len() && self.unheld@[i as int]@[q]
                    implies is_live((#[trigger] self.leaves@[i as int]@[q]).hold) by {
                    if q < j {
                        assert(self.leaves@[i as int]@[q] == s[i as int]@[q] && self.unheld@[i as int]@[q] == f0[i as int]@[q]);
                    } else {
                        assert(self.leaves@[i as int]@[q] == s[i as int]@[q + 1] && self.unheld@[i as int]@[q] == f0[i as int]@[q + 1]);
                    }
                };
            }
            let (mp, uc) = compute_leaf_summary(&self.leaves[i], &self.unheld[i]);
            self.max_pinned_end.set(i, mp);
            self.unheld_count.set(i, uc);
            update_bool_seg(
                &mut self.unheld_seg,
                self.seg_cap,
                i,
                uc > 0,
                Ghost(unheld_leaf_bits(uc0)),
                Ghost(unheld_leaf_bits(self.unheld_count@)),
            );
            update_bool_seg(
                &mut self.pinned_seg,
                self.seg_cap,
                i,
                mp > 0,
                Ghost(pinned_leaf_bits(mp0)),
                Ghost(pinned_leaf_bits(self.max_pinned_end@)),
            );
            proof {
                let u = self.leaves@;
                let uf = self.unheld@;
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
                lemma_leaf_changed(s, r0, f0, mp0, uc0, i as int, u, self.retired@, uf, self.max_pinned_end@, self.unheld_count@);
                assert forall|h: Held| leaves_unheld_contains(u, uf, h)
                    implies leaves_unheld_contains(s, f0, h) by {
                    let (li, lj) = choose|li: int, lj: int|
                        0 <= li < u.len() && 0 <= lj < u[li]@.len() && u[li]@[lj] == h && uf[li]@[lj];
                    if li != i {
                        assert(s[li]@[lj] == h && f0[li]@[lj]);
                    } else if lj < j {
                        assert(s[i as int]@[lj] == h && f0[i as int]@[lj]);
                    } else {
                        assert(s[i as int]@[lj + 1] == h && f0[i as int]@[lj + 1]);
                    }
                };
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

    /// Joins leaf `i + 1` to leaf `i`; the ranges and their unheld flags stay as they were.
    fn join(&mut self, i: usize)
        requires
            leaves_wf(
                old(self).leaves@,
                old(self).retired@,
                old(self).unheld@,
                old(self).max_pinned_end@,
                old(self).unheld_count@,
            ),
            i + 1 < old(self).leaves@.len(),
            i + 1 <= usize::MAX,
        ensures
            leaves_wf(
                final(self).leaves@,
                final(self).retired@,
                final(self).unheld@,
                final(self).max_pinned_end@,
                final(self).unheld_count@,
            ),
            segs_wf(
                final(self).max_pinned_end@,
                final(self).unheld_count@,
                final(self).retired@,
                final(self).unheld_seg@,
                final(self).pinned_seg@,
                final(self).retired_seg@,
                final(self).seg_cap,
            ),
            flat(final(self).leaves@) == flat(old(self).leaves@),
            forall|h: Held| leaves_unheld_contains(final(self).leaves@, final(self).unheld@, h)
                ==> leaves_unheld_contains(old(self).leaves@, old(self).unheld@, h),
    {
        let ghost s = self.leaves@;
        let ghost r0 = self.retired@;
        let ghost f0 = self.unheld@;
        let ghost mp0 = self.max_pinned_end@;
        let ghost uc0 = self.unheld_count@;
        let mut next = self.leaves.remove(i + 1);
        let marked = self.retired.remove(i + 1);
        let mut next_flags = self.unheld.remove(i + 1);
        let _ = self.max_pinned_end.remove(i + 1);
        let _ = self.unheld_count.remove(i + 1);
        let mut leaf: Vec<Held> = Vec::new();
        let mut flags: Vec<bool> = Vec::new();
        core::mem::swap(&mut leaf, &mut self.leaves[i]);
        core::mem::swap(&mut flags, &mut self.unheld[i]);
        let ghost first = leaf@;
        let ghost second = next@;
        let ghost first_flags = flags@;
        let ghost second_flags = next_flags@;
        leaf.append(&mut next);
        flags.append(&mut next_flags);
        proof {
            lemma_leaf_summary_wf_flags(s[i as int]@, f0[i as int]@, mp0[i as int], uc0[i as int]);
            lemma_leaf_summary_wf_flags(s[i + 1]@, f0[i + 1]@, mp0[i + 1], uc0[i + 1]);
            assert(first == s[i as int]@);
            assert(second == s[i + 1]@);
            assert(first_flags == f0[i as int]@);
            assert(second_flags == f0[i + 1]@);
            assert(leaf@ =~= first + second);
            assert(flags@ =~= first_flags + second_flags);
            assert forall|q: int| 0 <= q < leaf@.len() && flags@[q] implies is_live((#[trigger] leaf@[q]).hold) by {
                if q < first.len() {
                    assert(leaf@[q] == s[i as int]@[q] && flags@[q] == f0[i as int]@[q]);
                } else {
                    assert(leaf@[q] == s[i + 1]@[q - first.len()] && flags@[q] == f0[i + 1]@[q - first.len()]);
                }
            };
        }
        let (mp, uc) = compute_leaf_summary(&leaf, &flags);
        self.leaves.set(i, leaf);
        self.unheld.set(i, flags);
        self.max_pinned_end.set(i, mp);
        self.unheld_count.set(i, uc);
        if marked {
            self.retired.set(i, true);
        }
        let (u_seg, p_seg, r_seg, cap) = build_segs(&self.max_pinned_end, &self.unheld_count, &self.retired);
        self.unheld_seg = u_seg;
        self.pinned_seg = p_seg;
        self.retired_seg = r_seg;
        self.seg_cap = cap;
        proof {
            let u = self.leaves@;
            let uf = self.unheld@;
            assert(u =~= s.update(i as int, leaf).remove(i + 1));
            assert(uf =~= f0.update(i as int, flags).remove(i + 1));
            lemma_flat_join(s, i as int, leaf);
            assert(flat(u) =~= flat(s));
            assert forall|m: int| 0 <= m < u.len() implies (#[trigger] u[m])@.len() > 0 by {
                if m < i {
                    assert(u[m] == s[m]);
                } else if m > i {
                    assert(u[m] == s[m + 1]);
                }
            };
            assert forall|m: int| 0 <= m < u.len() implies leaf_summary_wf(
                (#[trigger] u[m])@,
                uf[m]@,
                self.max_pinned_end@[m],
                self.unheld_count@[m],
            ) by {
                if m < i {
                    assert(u[m] == s[m] && uf[m] == f0[m] && self.max_pinned_end@[m] == mp0[m] && self.unheld_count@[m] == uc0[m]);
                } else if m > i {
                    assert(u[m] == s[m + 1] && uf[m] == f0[m + 1] && self.max_pinned_end@[m] == mp0[m + 1] && self.unheld_count@[m] == uc0[m + 1]);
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
            assert forall|h: Held| leaves_unheld_contains(u, uf, h)
                implies leaves_unheld_contains(s, f0, h) by {
                let (li, lj) = choose|li: int, lj: int|
                    0 <= li < u.len() && 0 <= lj < u[li]@.len() && u[li]@[lj] == h && uf[li]@[lj];
                if li < i {
                    assert(s[li]@[lj] == h && f0[li]@[lj]);
                } else if li > i {
                    assert(s[li + 1]@[lj] == h && f0[li + 1]@[lj]);
                } else if lj < first.len() {
                    assert(s[i as int]@[lj] == h && f0[i as int]@[lj]);
                } else {
                    assert(s[i + 1]@[lj - first.len()] == h && f0[i + 1]@[lj - first.len()]);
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
            forall|h: Held| final(self).unheld_contains_spec(h) ==> old(self).unheld_contains_spec(h),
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
                forall|h: Held| self.unheld_contains_spec(h) ==> old(self).unheld_contains_spec(h),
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
    /// `freed`. Skips clean arenas in `O(1)` via `retired_seg`, compacts non-emptying marked
    /// leaves in place in `O(k log N)` without rebuilding segment trees, and falls back to a
    /// single `O(N)` pass ([`Self::compact_full`]) only when an entire leaf empties. Whichever
    /// path it takes, it pushes exactly the pages of the due ranges in the order of their
    /// offsets ([`due_pages`], [`ascending`]): what it frees, and in which order, depends on the
    /// ranges alone, not on their division into leaves.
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
            forall|h: Held| final(self).unheld_contains_spec(h) ==> old(self).unheld_contains_spec(h),
            final(freed)@ == old(freed)@ + due_pages(old(self)@, due@, index),
            ascending(due_pages(old(self)@, due@, index)),
    {
        proof {
            self.lemma_wf();
            lemma_due_pages_ascending(self@, due@, index);
        }
        if self.leaves.len() == 0 {
            proof {
                assert(self@ =~= Seq::<Held>::empty());
                lemma_due_pages_empty(due@, index);
                assert(old(freed)@ + due_pages(self@, due@, index) =~= old(freed)@);
            }
            return;
        }
        if self.seg_cap == 0 {
            self.compact_full(due, due_set, index, freed);
            return;
        }
        proof {
            reveal(bool_seg_wf);
        }
        if !self.retired_seg[1] {
            proof {
                lemma_seg_node_false(self.retired_seg@, self.seg_cap, 1, self.seg_cap as nat);
                assert forall|x: Held| self@.contains(x) implies !is_due(x.hold, due@) by {
                    let (li, lj) = lemma_flat_contains_leaf(self.leaves@, x);
                    assert(!self.retired_seg@[self.seg_cap + li]);
                    assert(!self.retired@[li]);
                    assert(!is_retired(self.leaves@[li]@[lj].hold));
                };
                lemma_due_pages_none(self@, due@, index);
                assert(old(freed)@ + due_pages(self@, due@, index) =~= old(freed)@);
            }
            return;
        }
        let ghost orig = self@;
        let ghost orig_s = self.leaves@;
        let ghost orig_f = self.unheld@;
        // The pages of each leaf compacted in place, one group per leaf, in the order the leaves
        // are taken (from the last leaf down); they reach `freed` in offset order at the end.
        let mut groups: Vec<Vec<Page>> = Vec::new();
        proof {
            reveal(leaf_compacted);
            assert(orig_s.skip(orig_s.len() as int) =~= Seq::<Vec<Held>>::empty());
            assert(flat(orig_s.skip(orig_s.len() as int)) =~= Seq::<Held>::empty());
            assert(groups@ =~= Seq::<Vec<Page>>::empty());
            lemma_due_pages_empty(due@, index);
            lemma_groups_pages_empty();
        }
        let mut hi: usize = self.leaves.len() - 1;
        let mut done = false;
        let mut need_full = false;
        while !done
            invariant
                ordered(orig),
                orig == flat(orig_s),
                due_set.wf(due@),
                ordered(self@),
                leaves_wf(
                    self.leaves@,
                    self.retired@,
                    self.unheld@,
                    self.max_pinned_end@,
                    self.unheld_count@,
                ),
                segs_wf(
                    self.max_pinned_end@,
                    self.unheld_count@,
                    self.retired@,
                    self.unheld_seg@,
                    self.pinned_seg@,
                    self.retired_seg@,
                    self.seg_cap,
                ),
                self@ == flat(self.leaves@),
                self.leaves@.len() == orig_s.len(),
                self.seg_cap > 0,
                0 <= hi < self.leaves@.len(),
                !done ==> !need_full,
                !done ==> forall|m: int| 0 <= m <= hi ==> #[trigger] self.leaves@[m] == orig_s[m],
                !done ==> forall|m: int|
                    hi < m < orig_s.len() ==> leaf_compacted(orig_s[m]@, (#[trigger] self.leaves@[m])@, due@),
                !done ==> forall|m: int, x: Held|
                    hi < m < orig_s.len() && #[trigger] orig_s[m]@.contains(x) && is_due(x.hold, due@)
                        ==> in_groups(groups@, page_of(index, x)),
                done && !need_full ==> forall|m: int|
                    0 <= m < orig_s.len() ==> leaf_compacted(orig_s[m]@, (#[trigger] self.leaves@[m])@, due@),
                done && !need_full ==> forall|m: int, x: Held|
                    0 <= m < orig_s.len() && #[trigger] orig_s[m]@.contains(x) && is_due(x.hold, due@)
                        ==> in_groups(groups@, page_of(index, x)),
                done && need_full ==> forall|m: int| 0 <= m <= hi ==> #[trigger] self.leaves@[m] == orig_s[m],
                done && need_full ==> forall|m: int|
                    hi < m < orig_s.len() ==> leaf_compacted(orig_s[m]@, (#[trigger] self.leaves@[m])@, due@),
                done && need_full ==> forall|m: int, x: Held|
                    hi < m < orig_s.len() && #[trigger] orig_s[m]@.contains(x) && is_due(x.hold, due@)
                        ==> in_groups(groups@, page_of(index, x)),
                forall|p: Page| #[trigger] in_groups(groups@, p)
                    ==> exists|x: Held| orig.contains(x) && is_due(x.hold, due@) && p == page_of(index, x),
                // The groups hold the due pages of the leaves above `hi` in offset order, once
                // they are appended, or of every leaf once no leaf is left to compact.
                !(done && !need_full) ==> groups_pages(groups@)
                    == due_pages(flat(orig_s.skip(hi as int + 1)), due@, index),
                done && !need_full ==> groups_pages(groups@) == due_pages(orig, due@, index),
                freed@ == old(freed)@,
                forall|h: Held| self.unheld_contains_spec(h) ==> leaves_unheld_contains(orig_s, orig_f, h),
            decreases if done { 0int } else { hi as int + 1 },
        {
            proof {
                reveal(leaf_compacted);
            }
            let ghost old_hi = hi;
            match prev_true_leaf(&self.retired_seg, self.seg_cap, hi, Ghost(self.retired@)) {
                None => {
                    proof {
                        assert forall|m: int| 0 <= m < orig_s.len() implies leaf_compacted(orig_s[m]@, (#[trigger] self.leaves@[m])@, due@) by {
                            if m <= old_hi {
                                assert(self.leaves@[m] == orig_s[m]);
                                assert(!self.retired@[m]);
                                assert forall|x: Held| (#[trigger] self.leaves@[m]@.contains(x)) <==> (orig_s[m]@.contains(x) && !is_due(x.hold, due@)) by {
                                    if orig_s[m]@.contains(x) {
                                        let q = choose|q: int| 0 <= q < orig_s[m]@.len() && orig_s[m]@[q] == x;
                                        assert(!is_retired(self.leaves@[m]@[q].hold));
                                    }
                                };
                            }
                        };
                        assert forall|m: int, x: Held|
                            0 <= m < orig_s.len() && #[trigger] orig_s[m]@.contains(x) && is_due(x.hold, due@)
                                implies in_groups(groups@, page_of(index, x))
                        by {
                            if m <= old_hi {
                                assert(self.leaves@[m] == orig_s[m]);
                                assert(!self.retired@[m]);
                                let q = choose|q: int| 0 <= q < orig_s[m]@.len() && orig_s[m]@[q] == x;
                                assert(!is_retired(self.leaves@[m]@[q].hold));
                            }
                        };
                        // No leaf up to `hi` holds a due range: the groups hold every due page.
                        assert forall|m: int, x: Held|
                            0 <= m < old_hi + 1 && #[trigger] orig_s[m]@.contains(x) implies !is_due(x.hold, due@)
                        by {
                            assert(self.leaves@[m] == orig_s[m]);
                            assert(!self.retired@[m]);
                            let q = choose|q: int| 0 <= q < orig_s[m]@.len() && orig_s[m]@[q] == x;
                            assert(!is_retired(self.leaves@[m]@[q].hold));
                        };
                        lemma_due_pages_clean(orig_s, 0, old_hi + 1, due@, index);
                        assert(orig_s.skip(0) =~= orig_s);
                    }
                    done = true;
                },
                Some(li) => {
                    proof {
                        assert forall|m: int| li < m <= old_hi implies leaf_compacted(orig_s[m]@, (#[trigger] self.leaves@[m])@, due@) by {
                            assert(self.leaves@[m] == orig_s[m]);
                            assert(!self.retired@[m]);
                            assert forall|x: Held| (#[trigger] self.leaves@[m]@.contains(x)) <==> (orig_s[m]@.contains(x) && !is_due(x.hold, due@)) by {
                                if orig_s[m]@.contains(x) {
                                    let q = choose|q: int| 0 <= q < orig_s[m]@.len() && orig_s[m]@[q] == x;
                                    assert(!is_retired(self.leaves@[m]@[q].hold));
                                }
                            };
                        };
                        assert forall|m: int, x: Held|
                            li < m <= old_hi && #[trigger] orig_s[m]@.contains(x) && is_due(x.hold, due@)
                                implies in_groups(groups@, page_of(index, x))
                        by {
                            assert(self.leaves@[m] == orig_s[m]);
                            assert(!self.retired@[m]);
                            let q = choose|q: int| 0 <= q < orig_s[m]@.len() && orig_s[m]@[q] == x;
                            assert(!is_retired(self.leaves@[m]@[q].hold));
                        };
                        // The unmarked leaves between `li` and `hi` hold no due range.
                        assert forall|m: int, x: Held|
                            li + 1 <= m < old_hi + 1 && #[trigger] orig_s[m]@.contains(x)
                            implies !is_due(x.hold, due@)
                        by {
                            assert(self.leaves@[m] == orig_s[m]);
                            assert(!self.retired@[m]);
                            let q = choose|q: int| 0 <= q < orig_s[m]@.len() && orig_s[m]@[q] == x;
                            assert(!is_retired(self.leaves@[m]@[q].hold));
                        };
                        lemma_due_pages_clean(orig_s, li as int + 1, old_hi + 1, due@, index);
                        lemma_due_pages_leaf(orig_s, li as int, due@, index);
                    }
                    if !leaf_has_due(&self.leaves[li], due, due_set) {
                        proof {
                            assert(self.leaves@[li as int] == orig_s[li as int]);
                            assert(leaf_compacted(orig_s[li as int]@, self.leaves@[li as int]@, due@)) by {
                                assert forall|x: Held| (#[trigger] self.leaves@[li as int]@.contains(x)) <==> (orig_s[li as int]@.contains(x) && !is_due(x.hold, due@)) by {
                                    if orig_s[li as int]@.contains(x) {
                                        let q = choose|q: int| 0 <= q < orig_s[li as int]@.len() && orig_s[li as int]@[q] == x;
                                        assert(!is_due(self.leaves@[li as int]@[q].hold, due@));
                                    }
                                };
                            };
                            assert forall|m: int, x: Held|
                                li <= m < orig_s.len() && #[trigger] orig_s[m]@.contains(x) && is_due(x.hold, due@)
                                    implies in_groups(groups@, page_of(index, x))
                            by {
                                if m == li {
                                    let q = choose|q: int| 0 <= q < orig_s[li as int]@.len() && orig_s[li as int]@[q] == x;
                                    assert(!is_due(self.leaves@[li as int]@[q].hold, due@));
                                }
                            };
                            assert forall|x: Held| orig_s[li as int]@.contains(x) implies !is_due(x.hold, due@) by {
                                let q = choose|q: int| 0 <= q < orig_s[li as int]@.len() && orig_s[li as int]@[q] == x;
                                assert(!is_due(self.leaves@[li as int]@[q].hold, due@));
                            };
                            lemma_due_pages_none(orig_s[li as int]@, due@, index);
                            let rest = due_pages(flat(orig_s.skip(li as int + 1)), due@, index);
                            assert(Seq::<Page>::empty() + rest =~= rest);
                            assert(orig_s.skip(0) =~= orig_s);
                        }
                        if li == 0 {
                            done = true;
                        } else {
                            hi = li - 1;
                            proof {
                                assert forall|m: int| 0 <= m <= hi implies #[trigger] self.leaves@[m] == orig_s[m] by {
                                    assert(m <= old_hi);
                                };
                            }
                        }
                    } else {
                        let ghost cur_s = self.leaves@;
                        let ghost cur_r = self.retired@;
                        let ghost cur_f = self.unheld@;
                        let ghost cur_mp = self.max_pinned_end@;
                        let ghost cur_uc = self.unheld_count@;
                        proof {
                            lemma_leaf_ordered(cur_s, li as int);
                            lemma_leaf_summary_wf_flags(
                                cur_s[li as int]@,
                                cur_f[li as int]@,
                                cur_mp[li as int],
                                cur_uc[li as int],
                            );
                        }
                        let mut leaf_freed: Vec<Page> = Vec::new();
                        let (kept, kept_flags) = compact_leaf_with_flags(
                            &self.leaves[li],
                            &self.unheld[li],
                            due,
                            due_set,
                            index,
                            &mut leaf_freed,
                        );
                        if kept.len() == 0 {
                            hi = li;
                            need_full = true;
                            done = true;
                            proof {
                                assert forall|m: int| 0 <= m <= hi implies #[trigger] self.leaves@[m] == orig_s[m] by {
                                    assert(m <= old_hi);
                                };
                                assert forall|m: int| hi < m < orig_s.len() implies leaf_compacted(orig_s[m]@, (#[trigger] self.leaves@[m])@, due@) by {};
                            }
                        } else {
                            let ghost pre_groups = groups@;
                            let ghost lf = leaf_freed@;
                            let ghost group = leaf_freed;
                            groups.push(leaf_freed);
                            proof {
                                lemma_in_groups_push(pre_groups, groups@, lf);
                                lemma_compact_leaf_in_place(cur_s, li as int, kept, due@);
                                // The leaf's due pages come before those of the leaves above it.
                                lemma_groups_pages_push(pre_groups, group);
                                assert(Seq::<Page>::empty() + due_pages(cur_s[li as int]@, due@, index)
                                    =~= due_pages(cur_s[li as int]@, due@, index));
                                assert(cur_s[li as int] == orig_s[li as int]);
                                assert(groups_pages(groups@) == due_pages(flat(orig_s.skip(li as int)), due@, index));
                                assert(orig_s.skip(0) =~= orig_s);
                            }
                            let (kept_mp, kept_uc) = compute_leaf_summary(&kept, &kept_flags);
                            let mark = holds_retired(&kept);
                            let ghost kept_v = kept;
                            self.leaves.set(li, kept);
                            self.unheld.set(li, kept_flags);
                            self.retired.set(li, mark);
                            self.max_pinned_end.set(li, kept_mp);
                            self.unheld_count.set(li, kept_uc);
                            update_bool_seg(
                                &mut self.unheld_seg,
                                self.seg_cap,
                                li,
                                kept_uc > 0,
                                Ghost(unheld_leaf_bits(cur_uc)),
                                Ghost(unheld_leaf_bits(self.unheld_count@)),
                            );
                            update_bool_seg(
                                &mut self.pinned_seg,
                                self.seg_cap,
                                li,
                                kept_mp > 0,
                                Ghost(pinned_leaf_bits(cur_mp)),
                                Ghost(pinned_leaf_bits(self.max_pinned_end@)),
                            );
                            update_bool_seg(
                                &mut self.retired_seg,
                                self.seg_cap,
                                li,
                                mark,
                                Ghost(cur_r),
                                Ghost(self.retired@),
                            );
                            proof {
                                let u = self.leaves@;
                                let uf = self.unheld@;
                                assert(u =~= cur_s.update(li as int, kept_v));
                                lemma_leaf_changed(
                                    cur_s,
                                    cur_r,
                                    cur_f,
                                    cur_mp,
                                    cur_uc,
                                    li as int,
                                    u,
                                    self.retired@,
                                    uf,
                                    self.max_pinned_end@,
                                    self.unheld_count@,
                                );
                                self.lemma_wf_view();
                                assert forall|i: int| 0 <= i < u.len() implies uf[i]@.len() == u[i]@.len() by {
                                    lemma_leaf_summary_wf_flags(
                                        u[i]@,
                                        uf[i]@,
                                        self.max_pinned_end@[i],
                                        self.unheld_count@[i],
                                    );
                                };
                                assert forall|h: Held| self.unheld_contains_spec(h)
                                    implies leaves_unheld_contains(orig_s, orig_f, h)
                                by {
                                    let (ui, uj) = choose|ui: int, uj: int|
                                        0 <= ui < u.len() && 0 <= uj < u[ui]@.len()
                                        && u[ui]@[uj] == h && uf[ui]@[uj];
                                    lemma_leaf_summary_wf_flags(
                                        u[ui]@,
                                        uf[ui]@,
                                        self.max_pinned_end@[ui],
                                        self.unheld_count@[ui],
                                    );
                                    if ui != li {
                                        lemma_leaf_summary_wf_flags(
                                            cur_s[ui]@,
                                            cur_f[ui]@,
                                            cur_mp[ui],
                                            cur_uc[ui],
                                        );
                                        assert(cur_s[ui]@[uj] == h && cur_f[ui]@[uj]);
                                        assert(leaves_unheld_contains(cur_s, cur_f, h));
                                    } else {
                                        let j0 = choose|j0: int| 0 <= j0 < cur_s[li as int]@.len()
                                            && cur_s[li as int]@[j0] == h && cur_f[li as int]@[j0];
                                        assert(leaves_unheld_contains(cur_s, cur_f, h));
                                    }
                                };
                                assert forall|p: Page| #[trigger] in_groups(groups@, p)
                                    implies exists|x: Held| orig.contains(x) && is_due(x.hold, due@) && p == page_of(index, x)
                                by {
                                    if !in_groups(pre_groups, p) {
                                        assert(lf.contains(p));
                                        let x = choose|x: Held| cur_s[li as int]@.contains(x) && is_due(x.hold, due@) && p == page_of(index, x);
                                        assert(orig_s[li as int]@.contains(x));
                                        lemma_leaf_in_flat(orig_s, li as int, x);
                                    }
                                };
                                assert forall|m: int| li <= m < orig_s.len() implies leaf_compacted(orig_s[m]@, (#[trigger] self.leaves@[m])@, due@) by {
                                    if m == li {
                                        assert(self.leaves@[m] == kept_v);
                                        assert(cur_s[m] == orig_s[m]);
                                    } else {
                                        assert(self.leaves@[m] == cur_s[m]);
                                    }
                                };
                                assert forall|m: int, x: Held|
                                    li <= m < orig_s.len() && #[trigger] orig_s[m]@.contains(x) && is_due(x.hold, due@)
                                        implies in_groups(groups@, page_of(index, x))
                                by {
                                    if m == li {
                                        assert(cur_s[li as int] == orig_s[li as int]);
                                        assert(lf.contains(page_of(index, x)));
                                    } else {
                                        assert(in_groups(pre_groups, page_of(index, x)));
                                    }
                                };
                            }
                            if li == 0 {
                                done = true;
                            } else {
                                hi = li - 1;
                                proof {
                                    assert forall|m: int| 0 <= m <= hi implies #[trigger] self.leaves@[m] == orig_s[m] by {
                                        assert(m < li && m <= old_hi);
                                    };
                                }
                            }
                        }
                    }
                },
            }
        }
        if need_full {
            let ghost mid = self@;
            let ghost mid_leaves = self.leaves@;
            let ghost mid_freed = freed@;
            proof {
                assert forall|x: Held| #[trigger] mid.contains(x) <==> (
                    orig.contains(x) && (
                        !is_due(x.hold, due@)
                        || exists|m: int| 0 <= m <= hi && (#[trigger] orig_s[m])@.contains(x)
                    )
                ) by {
                    if mid.contains(x) {
                        let (m, q) = lemma_flat_contains_leaf(self.leaves@, x);
                        if m <= hi {
                            assert(orig_s[m] == self.leaves@[m]);
                            assert(orig_s[m]@.contains(x));
                            lemma_leaf_in_flat(orig_s, m, x);
                        } else {
                            assert(leaf_compacted(orig_s[m]@, self.leaves@[m]@, due@));
                            assert(orig_s[m]@.contains(x) && !is_due(x.hold, due@));
                            lemma_leaf_in_flat(orig_s, m, x);
                        }
                    }
                    if orig.contains(x) {
                        let (m, q) = lemma_flat_contains_leaf(orig_s, x);
                        if m <= hi {
                            assert(self.leaves@[m] == orig_s[m]);
                            assert(self.leaves@[m]@.contains(x));
                            lemma_leaf_in_flat(self.leaves@, m, x);
                        } else if !is_due(x.hold, due@) {
                            assert(leaf_compacted(orig_s[m]@, self.leaves@[m]@, due@));
                            assert(self.leaves@[m]@.contains(x));
                            lemma_leaf_in_flat(self.leaves@, m, x);
                        } else {
                            // `x` is due and lives in `orig_s[m]` with `m > hi`; because `orig`
                            // is ordered, no earlier leaf `m2 <= hi` can also contain `x`.
                            assert forall|m2: int| 0 <= m2 <= hi implies !orig_s[m2]@.contains(x) by {
                                if orig_s[m2]@.contains(x) {
                                    let q2 = choose|q2: int| 0 <= q2 < orig_s[m2]@.len() && orig_s[m2]@[q2] == x;
                                    lemma_index(orig_s, m2);
                                    lemma_index(orig_s, m);
                                    lemma_start_le(orig_s, m2 + 1, m);
                                    let idx1 = start(orig_s, m2) + q2;
                                    let idx2 = start(orig_s, m) + q;
                                    assert(idx1 < idx2);
                                    assert(orig[idx1] == x && orig[idx2] == x);
                                    lemma_ordered_unique(orig, idx1, idx2);
                                }
                            };
                        }
                    }
                };
            }
            self.compact_full(due, due_set, index, freed);
            proof {
                assert forall|x: Held| #[trigger] self@.contains(x) <==> (orig.contains(x) && !is_due(x.hold, due@)) by {
                    assert(self@.contains(x) <==> (mid.contains(x) && !is_due(x.hold, due@)));
                };
                assert forall|x: Held| orig.contains(x) && is_due(x.hold, due@) implies {
                    &&& (freed@.contains(page_of(index, x)) || in_groups(groups@, page_of(index, x)))
                    &&& free_in(self@, x.offset as int, x.bytes as int)
                } by {
                    let (m, _) = lemma_flat_contains_leaf(orig_s, x);
                    if m <= hi {
                        assert(mid.contains(x));
                    } else {
                        assert(in_groups(groups@, page_of(index, x)));
                    }
                    assert forall|y: Held| self@.contains(y) implies orig.contains(y) && y.offset != x.offset by {
                        assert(self@.contains(y));
                        assert(orig.contains(y) && !is_due(y.hold, due@));
                        let a = choose|a: int| 0 <= a < orig.len() && orig[a] == x;
                        let b = choose|b: int| 0 <= b < orig.len() && orig[b] == y;
                        if y.offset == x.offset {
                            lemma_ordered_unique(orig, a, b);
                        }
                    };
                    lemma_free_without(orig, self@, x);
                };
                assert forall|p: Page| #[trigger] freed@.contains(p) implies old(freed)@.contains(p)
                    || exists|x: Held| orig.contains(x) && is_due(x.hold, due@) && p == page_of(index, x)
                by {
                    if !mid_freed.contains(p) {
                        let x = choose|x: Held| mid.contains(x) && is_due(x.hold, due@) && p == page_of(index, x);
                        assert(orig.contains(x));
                    }
                };
                // The full pass freed the due pages of the leaves up to `hi`, the only leaves that
                // still held due ranges; the groups hold those of the leaves above it.
                reveal(leaf_compacted);
                let n = mid_leaves.len() as int;
                assert forall|m: int, x: Held|
                    hi + 1 <= m < n && #[trigger] mid_leaves[m]@.contains(x) implies !is_due(x.hold, due@)
                by {
                    assert(leaf_compacted(orig_s[m]@, mid_leaves[m]@, due@));
                };
                lemma_due_pages_clean(mid_leaves, hi as int + 1, n, due@, index);
                assert(mid_leaves.skip(n) =~= Seq::<Vec<Held>>::empty());
                assert(flat(mid_leaves.skip(n)) =~= Seq::<Held>::empty());
                lemma_due_pages_empty(due@, index);
                lemma_due_pages_split(mid_leaves, hi as int + 1, due@, index);
                assert(mid_leaves.take(hi as int + 1) =~= orig_s.take(hi as int + 1));
                let below = due_pages(flat(orig_s.take(hi as int + 1)), due@, index);
                assert(below + Seq::<Page>::empty() =~= below);
                lemma_due_pages_split(orig_s, hi as int + 1, due@, index);
                assert(freed@ + groups_pages(groups@) =~= old(freed)@ + due_pages(orig, due@, index));
            }
        } else {
            proof {
                assert forall|x: Held| #[trigger] self@.contains(x) <==> (orig.contains(x) && !is_due(x.hold, due@)) by {
                    if self@.contains(x) {
                        let (m, _) = lemma_flat_contains_leaf(self.leaves@, x);
                        assert(leaf_compacted(orig_s[m]@, self.leaves@[m]@, due@));
                        assert(orig_s[m]@.contains(x) && !is_due(x.hold, due@));
                        lemma_leaf_in_flat(orig_s, m, x);
                    }
                    if orig.contains(x) && !is_due(x.hold, due@) {
                        let (m, _) = lemma_flat_contains_leaf(orig_s, x);
                        assert(leaf_compacted(orig_s[m]@, self.leaves@[m]@, due@));
                        assert(self.leaves@[m]@.contains(x));
                        lemma_leaf_in_flat(self.leaves@, m, x);
                    }
                };
                assert forall|x: Held| orig.contains(x) && is_due(x.hold, due@) implies {
                    &&& (freed@.contains(page_of(index, x)) || in_groups(groups@, page_of(index, x)))
                    &&& free_in(self@, x.offset as int, x.bytes as int)
                } by {
                    let (m, _) = lemma_flat_contains_leaf(orig_s, x);
                    assert(in_groups(groups@, page_of(index, x)));
                    assert forall|y: Held| self@.contains(y) implies orig.contains(y) && y.offset != x.offset by {
                        assert(self@.contains(y));
                        assert(orig.contains(y) && !is_due(y.hold, due@));
                        let a = choose|a: int| 0 <= a < orig.len() && orig[a] == x;
                        let b = choose|b: int| 0 <= b < orig.len() && orig[b] == y;
                        if y.offset == x.offset {
                            lemma_ordered_unique(orig, a, b);
                        }
                    };
                    lemma_free_without(orig, self@, x);
                };
                assert(freed@ + groups_pages(groups@) =~= old(freed)@ + due_pages(orig, due@, index));
            }
        }
        // The groups reach `freed` from the last one pushed, the lowest leaf, up: after the full
        // pass's pages, which come from the leaves below every leaf compacted in place, the pages
        // of this compaction are in the order of their offsets whatever the leaves' division.
        let ghost pre_app = freed@;
        let ghost g = groups@;
        append_groups(freed, &groups);
        proof {
            assert(freed@ == old(freed)@ + due_pages(orig, due@, index));
            assert forall|x: Held| old(self)@.contains(x) && is_due(x.hold, due@) implies {
                &&& freed@.contains(page_of(index, x))
                &&& free_in(self@, x.offset as int, x.bytes as int)
            } by {
                assert(orig.contains(x));
            };
            assert forall|p: Page| #[trigger] freed@.contains(p) implies old(freed)@.contains(p)
                || exists|x: Held| old(self)@.contains(x) && is_due(x.hold, due@) && p == page_of(index, x)
            by {
                if !pre_app.contains(p) {
                    assert(in_groups(g, p));
                }
            };
        }
    }

    /// Full `O(N)` compaction pass that drops every range retired under `due` and removes any
    /// leaves that become completely empty, rebuilding the summary segment trees once at the end.
    /// It pushes the pages of the due ranges leaf after leaf, in the order of the ranges.
    fn compact_full(&mut self, due: &Vec<u64>, due_set: &DueSet, index: u32, freed: &mut Vec<Page>)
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
            forall|h: Held| final(self).unheld_contains_spec(h) ==> old(self).unheld_contains_spec(h),
            final(freed)@ == old(freed)@ + due_pages(old(self)@, due@, index),
    {
        proof {
            self.lemma_wf();
        }
        let ghost w = self@;
        let ghost s = self.leaves@;
        let ghost r = self.retired@;
        let ghost f = self.unheld@;
        let ghost mp0 = self.max_pinned_end@;
        let ghost uc0 = self.unheld_count@;
        let mut old_leaves: Vec<Vec<Held>> = Vec::new();
        let mut old_marks: Vec<bool> = Vec::new();
        let mut old_unheld: Vec<Vec<bool>> = Vec::new();
        let mut old_mp: Vec<u64> = Vec::new();
        let mut old_uc: Vec<u32> = Vec::new();
        core::mem::swap(&mut old_leaves, &mut self.leaves);
        core::mem::swap(&mut old_marks, &mut self.retired);
        core::mem::swap(&mut old_unheld, &mut self.unheld);
        core::mem::swap(&mut old_mp, &mut self.max_pinned_end);
        core::mem::swap(&mut old_uc, &mut self.unheld_count);
        proof {
            assert(s.take(0) =~= Seq::<Vec<Held>>::empty());
            assert(flat(s.take(0)) =~= Seq::<Held>::empty());
            lemma_due_pages_empty(due@, index);
            assert(old(freed)@ + due_pages(flat(s.take(0)), due@, index) =~= old(freed)@);
        }
        let mut i: usize = 0;
        while i < old_leaves.len()
            invariant
                0 <= i <= s.len(),
                old_leaves@.len() == s.len(),
                old_marks@ == r,
                old_unheld@.len() == f.len(),
                old_mp@ == mp0,
                old_uc@ == uc0,
                forall|m: int| i <= m < s.len() ==> #[trigger] old_leaves@[m] == s[m],
                forall|m: int| i <= m < s.len() ==> #[trigger] old_unheld@[m] == f[m],
                leaves_wf(s, r, f, mp0, uc0),
                w == flat(s),
                ordered(w),
                due_set.wf(due@),
                leaves_wf(
                    self.leaves@,
                    self.retired@,
                    self.unheld@,
                    self.max_pinned_end@,
                    self.unheld_count@,
                ),
                forall|h: Held| leaves_unheld_contains(self.leaves@, self.unheld@, h)
                    ==> leaves_unheld_contains(s, f, h),
                compacted(s, due@, i as int, flat(self.leaves@)),
                forall|x: Held| flat(s.take(i as int)).contains(x) && is_due(x.hold, due@) ==> freed@.contains(page_of(index, x)),
                forall|p: Page| #[trigger] freed@.contains(p) ==> old(freed)@.contains(p)
                    || exists|x: Held| w.contains(x) && is_due(x.hold, due@) && p == page_of(index, x),
                forall|p: Page| old(freed)@.contains(p) ==> freed@.contains(p),
                freed@ == old(freed)@ + due_pages(flat(s.take(i as int)), due@, index),
            decreases s.len() - i,
        {
            let mut leaf: Vec<Held> = Vec::new();
            let mut flags: Vec<bool> = Vec::new();
            core::mem::swap(&mut leaf, &mut old_leaves[i]);
            core::mem::swap(&mut flags, &mut old_unheld[i]);
            let marked = old_marks[i];
            let prev_mp = old_mp[i];
            let prev_uc = old_uc[i];
            let ghost cur = self.leaves@;
            let ghost cur_r = self.retired@;
            let ghost cur_f = self.unheld@;
            let ghost cur_mp = self.max_pinned_end@;
            let ghost cur_uc = self.unheld_count@;
            let ghost src = s[i as int]@;
            let ghost src_f = f[i as int]@;
            proof {
                assert(leaf@ == src);
                assert(flags@ == src_f);
                lemma_leaf_summary_wf_flags(src, src_f, mp0[i as int], uc0[i as int]);
                lemma_compact_leaf(s, r, f, mp0, uc0, i as int);
            }
            let ghost pre_freed = freed@;
            let (kept, kept_flags, kept_mp, kept_uc) = if marked {
                let (kl, kf) = compact_leaf_with_flags(&leaf, &flags, due, due_set, index, freed);
                let (kmp, kuc) = compute_leaf_summary(&kl, &kf);
                proof {
                    assert(forall|x: Held| kl@.contains(x) <==> (src.contains(x) && !is_due(x.hold, due@)));
                }
                (kl, kf, kmp, kuc)
            } else {
                proof {
                    assert forall|x: Held| src.contains(x) implies !is_due(x.hold, due@) by {
                        let j = choose|j: int| 0 <= j < src.len() && src[j] == x;
                        assert(!is_retired(s[i as int]@[j].hold));
                    };
                    assert(forall|x: Held| leaf@.contains(x) <==> (src.contains(x) && !is_due(x.hold, due@)));
                }
                proof {
                    lemma_due_pages_none(src, due@, index);
                    assert(freed@ =~= pre_freed + due_pages(src, due@, index));
                }
                (leaf, flags, prev_mp, prev_uc)
            };
            proof {
                // The pages of leaf `i` follow those of the leaves before it.
                assert(s.take(i as int + 1) =~= s.take(i as int).push(s[i as int]));
                lemma_flat_push(s.take(i as int), s[i as int]);
                lemma_due_pages_add(flat(s.take(i as int)), src, due@, index);
                assert(freed@ =~= old(freed)@ + due_pages(flat(s.take(i as int + 1)), due@, index));
                assert(forall|x: Held| kept@.contains(x) <==> (s[i as int]@.contains(x) && !is_due(x.hold, due@)));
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
                let ghost kfv = kept_flags@;
                self.leaves.push(kept);
                self.retired.push(mark);
                self.unheld.push(kept_flags);
                self.max_pinned_end.push(kept_mp);
                self.unheld_count.push(kept_uc);
                proof {
                    lemma_flat_push(cur, kept);
                    assert(self.leaves@ =~= cur.push(kept));
                    assert(self.retired@ =~= cur_r.push(mark));
                    assert(self.unheld@ =~= cur_f.push(kept_flags));
                    assert(self.max_pinned_end@ =~= cur_mp.push(kept_mp));
                    assert(self.unheld_count@ =~= cur_uc.push(kept_uc));
                    lemma_pushed_wf(cur, cur_r, cur_f, cur_mp, cur_uc, kept, mark, kept_flags, kept_mp, kept_uc);
                    lemma_compact_step(s, r, f, mp0, uc0, due@, i as int, flat(cur), kv);
                    assert forall|h: Held| leaves_unheld_contains(self.leaves@, self.unheld@, h)
                        implies leaves_unheld_contains(s, f, h) by {
                        let (li, lj) = choose|li: int, lj: int|
                            0 <= li < self.leaves@.len() && 0 <= lj < self.leaves@[li]@.len()
                            && self.leaves@[li]@[lj] == h && self.unheld@[li]@[lj];
                        if li < cur.len() {
                            assert(cur[li]@[lj] == h && cur_f[li]@[lj]);
                            assert(leaves_unheld_contains(cur, cur_f, h));
                        } else {
                            assert(kv[lj] == h && kfv[lj]);
                            if !marked {
                                assert(s[i as int]@[lj] == h && f[i as int]@[lj]);
                            } else {
                                let j0 = choose|j0: int| 0 <= j0 < src.len() && src[j0] == h && src_f[j0];
                                assert(s[i as int]@[j0] == h && f[i as int]@[j0]);
                            }
                        }
                    };
                }
            } else {
                proof {
                    assert(flat(cur) + kept@ =~= flat(cur));
                    lemma_compact_step(s, r, f, mp0, uc0, due@, i as int, flat(cur), kept@);
                }
            }
            i = i + 1;
        }
        let (u_seg, p_seg, r_seg, cap) = build_segs(&self.max_pinned_end, &self.unheld_count, &self.retired);
        self.unheld_seg = u_seg;
        self.pinned_seg = p_seg;
        self.retired_seg = r_seg;
        self.seg_cap = cap;
        proof {
            assert(s.take(i as int) =~= s);
            let ff = flat(self.leaves@);
            self.lemma_wf_view();
            assert(self@ == ff);
            assert forall|x: Held| w.contains(x) && is_due(x.hold, due@) implies free_in(ff, x.offset as int, x.bytes as int) by {
                assert forall|y: Held| ff.contains(y) implies w.contains(y) && y.offset != x.offset by {
                    let a = choose|a: int| 0 <= a < w.len() && w[a] == x;
                    let b = choose|b: int| 0 <= b < w.len() && w[b] == y;
                    if y.offset == x.offset {
                        lemma_ordered_unique(w, a, b);
                    }
                };
                lemma_free_without(w, ff, x);
            };
        }
    }
}

/// Whether `cur_leaf` retains exactly the non-due ranges of `orig_leaf`.
#[verifier::opaque]
spec fn leaf_compacted(orig_leaf: Seq<Held>, cur_leaf: Seq<Held>, due: Seq<u64>) -> bool {
    forall|x: Held| #[trigger] cur_leaf.contains(x) <==> (orig_leaf.contains(x) && !is_due(x.hold, due))
}

/// Returns whether leaf `s` contains at least one range retired under `due`, avoiding heap
/// allocation when a marked leaf only carries non-due retirements.
fn leaf_has_due(s: &Vec<Held>, due: &Vec<u64>, due_set: &DueSet) -> (yes: bool)
    requires
        due_set.wf(due@),
    ensures
        yes <==> exists|j: int| 0 <= j < s@.len() && is_due((#[trigger] s@[j]).hold, due@),
{
    let mut i: usize = 0;
    while i < s.len()
        invariant
            0 <= i <= s@.len(),
            due_set.wf(due@),
            forall|j: int| 0 <= j < i ==> !is_due((#[trigger] s@[j]).hold, due@),
        decreases s@.len() - i,
    {
        let gone = match s[i].hold {
            Hold::Retired { retirement } => due_set.contains(due, retirement),
            _ => false,
        };
        if gone {
            return true;
        }
        i = i + 1;
    }
    false
}

/// Every element of `flat(s)` lies at some leaf `(m, q)` of `s`.
proof fn lemma_flat_contains_leaf(s: Seq<Vec<Held>>, x: Held) -> (pos: (int, int))
    requires
        flat(s).contains(x),
    ensures
        0 <= pos.0 < s.len(),
        0 <= pos.1 < s[pos.0]@.len(),
        s[pos.0]@[pos.1] == x,
        s[pos.0]@.contains(x),
    decreases s.len(),
{
    if s.len() == 0 {
        assert(false);
        (0, 0)
    } else {
        let last = s.len() - 1;
        let head = flat(s.drop_last());
        let tail = s.last()@;
        assert(flat(s) == head + tail);
        let k = choose|k: int| 0 <= k < flat(s).len() && flat(s)[k] == x;
        if k < head.len() {
            assert(head[k] == x);
            assert(head.contains(x));
            let (m, q) = lemma_flat_contains_leaf(s.drop_last(), x);
            assert(s.drop_last()[m] == s[m]);
            (m, q)
        } else {
            let q = k - head.len();
            assert(tail[q] == x);
            (last, q)
        }
    }
}

/// Every element of leaf `s[m]` appears in `flat(s)`.
proof fn lemma_leaf_in_flat(s: Seq<Vec<Held>>, m: int, x: Held)
    requires
        0 <= m < s.len(),
        s[m]@.contains(x),
    ensures
        flat(s).contains(x),
{
    lemma_flat_at(s, m);
    let j = choose|j: int| 0 <= j < s[m]@.len() && s[m]@[j] == x;
    let pre = flat(s.take(m));
    assert(flat(s)[pre.len() + j] == x);
}

/// Replacing leaf `li` in an ordered leaf sequence `s` with a non-empty ordered subset `kept` of
/// `s[li]` preserves `ordered(flat(s.update(li, kept)))`.
proof fn lemma_compact_leaf_in_place(s: Seq<Vec<Held>>, li: int, kept: Vec<Held>, due: Seq<u64>)
    requires
        ordered(flat(s)),
        0 <= li < s.len(),
        ordered(kept@),
        kept@.len() > 0,
        forall|x: Held| kept@.contains(x) <==> (s[li]@.contains(x) && !is_due(x.hold, due)),
    ensures
        ordered(flat(s.update(li, kept))),
{
    let pre = flat(s.take(li));
    let mid = s[li]@;
    let post = flat(s.skip(li + 1));
    let u = s.update(li, kept);
    lemma_flat_update(s, li, kept);
    assert(flat(s) == pre + mid + post);
    assert(flat(u) == pre + kept@ + post);
    let w = flat(s);
    let f = flat(u);
    assert forall|a: int| 0 <= a < f.len() implies (#[trigger] f[a]).bytes > 0 by {
        if a < pre.len() {
            assert(f[a] == w[a]);
        } else if a < pre.len() + kept@.len() {
            let k = a - pre.len();
            assert(f[a] == kept@[k]);
        } else {
            let k = a - pre.len() - kept@.len();
            assert(f[a] == w[pre.len() + mid.len() + k]);
        }
    };
    assert forall|a: int, b: int| #![trigger f[a], f[b]] 0 <= a < b < f.len() implies held_end(f[a]) <= f[b].offset as int by {
        if a < pre.len() {
            assert(f[a] == w[a]);
            if b < pre.len() {
                assert(f[b] == w[b]);
                lemma_ordered_before(w, a, b);
            } else if b < pre.len() + kept@.len() {
                let kb = b - pre.len();
                assert(kept@.contains(kept@[kb]));
                let j = choose|j: int| 0 <= j < mid.len() && mid[j] == kept@[kb];
                assert(f[b] == w[pre.len() + j]);
                lemma_ordered_before(w, a, pre.len() + j);
            } else {
                let kb = b - pre.len() - kept@.len();
                assert(f[b] == w[pre.len() + mid.len() + kb]);
                lemma_ordered_before(w, a, pre.len() + mid.len() + kb);
            }
        } else if a < pre.len() + kept@.len() {
            let ka = a - pre.len();
            assert(f[a] == kept@[ka]);
            if b < pre.len() + kept@.len() {
                let kb = b - pre.len();
                assert(f[b] == kept@[kb]);
                lemma_ordered_before(kept@, ka, kb);
            } else {
                assert(kept@.contains(kept@[ka]));
                let j = choose|j: int| 0 <= j < mid.len() && mid[j] == kept@[ka];
                let kb = b - pre.len() - kept@.len();
                assert(f[a] == w[pre.len() + j]);
                assert(f[b] == w[pre.len() + mid.len() + kb]);
                lemma_ordered_before(w, pre.len() + j, pre.len() + mid.len() + kb);
            }
        } else {
            let ka = a - pre.len() - kept@.len();
            let kb = b - pre.len() - kept@.len();
            assert(f[a] == w[pre.len() + mid.len() + ka]);
            assert(f[b] == w[pre.len() + mid.len() + kb]);
            lemma_ordered_before(w, pre.len() + mid.len() + ka, pre.len() + mid.len() + kb);
        }
    };
}

/// Compacts one leaf alongside its parallel `unheld` flags so surviving live ranges keep their
/// unheld flags without invalidating summaries, pushing the pages of the leaf's due ranges in
/// the order of the ranges.
fn compact_leaf_with_flags(
    s: &Vec<Held>,
    flags: &Vec<bool>,
    due: &Vec<u64>,
    due_set: &DueSet,
    index: u32,
    freed: &mut Vec<Page>,
) -> (res: (Vec<Held>, Vec<bool>))
    requires
        ordered(s@),
        flags@.len() == s@.len(),
        forall|j: int| 0 <= j < s@.len() && flags@[j] ==> is_live((#[trigger] s@[j]).hold),
        due_set.wf(due@),
    ensures
        ordered(res.0@),
        res.1@.len() == res.0@.len(),
        forall|j: int| 0 <= j < res.0@.len() && res.1@[j] ==> {
            &&& is_live((#[trigger] res.0@[j]).hold)
            &&& exists|j0: int| 0 <= j0 < s@.len() && s@[j0] == res.0@[j] && flags@[j0]
        },
        forall|x: Held| res.0@.contains(x) <==> (s@.contains(x) && !is_due(x.hold, due@)),
        forall|x: Held| s@.contains(x) && is_due(x.hold, due@) ==> final(freed)@.contains(page_of(index, x)),
        forall|p: Page| #[trigger] final(freed)@.contains(p) ==> old(freed)@.contains(p)
            || exists|x: Held| s@.contains(x) && is_due(x.hold, due@) && p == page_of(index, x),
        forall|p: Page| old(freed)@.contains(p) ==> final(freed)@.contains(p),
        final(freed)@ == old(freed)@ + due_pages(s@, due@, index),
{
    proof {
        assert(s@.subrange(0, 0) =~= Seq::<Held>::empty());
        lemma_due_pages_empty(due@, index);
        assert(old(freed)@ + due_pages(s@.subrange(0, 0), due@, index) =~= old(freed)@);
    }
    let mut t: Vec<Held> = Vec::new();
    let mut tf: Vec<bool> = Vec::new();
    let mut i: usize = 0;
    while i < s.len()
        invariant
            0 <= i <= s@.len(),
            ordered(s@),
            flags@.len() == s@.len(),
            forall|j: int| 0 <= j < s@.len() && flags@[j] ==> is_live((#[trigger] s@[j]).hold),
            due_set.wf(due@),
            ordered(t@),
            tf@.len() == t@.len(),
            forall|j: int| 0 <= j < t@.len() && tf@[j] ==> {
                &&& is_live((#[trigger] t@[j]).hold)
                &&& exists|j0: int| 0 <= j0 < s@.len() && s@[j0] == t@[j] && flags@[j0]
            },
            forall|x: Held| t@.contains(x) <==> (s@.subrange(0, i as int).contains(x) && !is_due(x.hold, due@)),
            forall|k: int| 0 <= k < t@.len() && i < s@.len() ==> held_end(#[trigger] t@[k]) <= s@[i as int].offset as int,
            forall|x: Held| s@.subrange(0, i as int).contains(x) && is_due(x.hold, due@) ==> freed@.contains(page_of(index, x)),
            forall|p: Page| #[trigger] freed@.contains(p) ==> old(freed)@.contains(p)
                || exists|x: Held| s@.contains(x) && is_due(x.hold, due@) && p == page_of(index, x),
            forall|p: Page| old(freed)@.contains(p) ==> freed@.contains(p),
            freed@ == old(freed)@ + due_pages(s@.subrange(0, i as int), due@, index),
        decreases s@.len() - i,
    {
        let e = s[i];
        let fl = flags[i];
        proof {
            lemma_due_pages_prefix(s@, i as int, due@, index);
        }
        let gone = match e.hold {
            Hold::Retired { retirement } => due_set.contains(due, retirement),
            _ => false,
        };
        let ghost pre_t = t@;
        let ghost pre_tf = tf@;
        let ghost pre_freed = freed@;
        proof {
            assert(s@.subrange(0, i as int + 1) =~= s@.subrange(0, i as int).push(e));
            assert(s@.contains(e));
        }
        if gone {
            freed.push(Page { arena: index, offset: e.offset, bytes: e.bytes });
            proof {
                assert(freed@ =~= old(freed)@ + due_pages(s@.subrange(0, i as int + 1), due@, index));
                assert forall|x: Held| t@.contains(x) <==> (s@.subrange(0, i as int + 1).contains(x) && !is_due(x.hold, due@)) by {
                    vstd::seq_lib::lemma_seq_contains_after_push(s@.subrange(0, i as int), e, x);
                };
                assert forall|x: Held| s@.subrange(0, i as int + 1).contains(x) && is_due(x.hold, due@) implies freed@.contains(page_of(index, x)) by {
                    vstd::seq_lib::lemma_seq_contains_after_push(s@.subrange(0, i as int), e, x);
                    vstd::seq_lib::lemma_seq_contains_after_push(pre_freed, page_of(index, e), page_of(index, x));
                };
                assert forall|p: Page| #[trigger] freed@.contains(p) implies old(freed)@.contains(p)
                    || exists|x: Held| s@.contains(x) && is_due(x.hold, due@) && p == page_of(index, x) by {
                    vstd::seq_lib::lemma_seq_contains_after_push(pre_freed, page_of(index, e), p);
                };
                assert forall|p: Page| old(freed)@.contains(p) implies freed@.contains(p) by {
                    vstd::seq_lib::lemma_seq_contains_after_push(pre_freed, page_of(index, e), p);
                };
                assert forall|k: int| 0 <= k < t@.len() && i + 1 < s@.len() implies held_end(#[trigger] t@[k]) <= s@[i as int + 1].offset as int by {
                    lemma_ordered_before(s@, i as int, i as int + 1);
                };
            }
        } else {
            t.push(e);
            tf.push(fl);
            proof {
                assert forall|x: Held| t@.contains(x) <==> (s@.subrange(0, i as int + 1).contains(x) && !is_due(x.hold, due@)) by {
                    vstd::seq_lib::lemma_seq_contains_after_push(s@.subrange(0, i as int), e, x);
                    vstd::seq_lib::lemma_seq_contains_after_push(pre_t, e, x);
                };
                assert forall|x: Held| s@.subrange(0, i as int + 1).contains(x) && is_due(x.hold, due@) implies freed@.contains(page_of(index, x)) by {
                    vstd::seq_lib::lemma_seq_contains_after_push(s@.subrange(0, i as int), e, x);
                };
                assert(s@[i as int].bytes > 0);
                assert forall|k: int| 0 <= k < t@.len() && i + 1 < s@.len() implies held_end(#[trigger] t@[k]) <= s@[i as int + 1].offset as int by {
                    lemma_ordered_before(s@, i as int, i as int + 1);
                };
                assert forall|j: int| 0 <= j < t@.len() && tf@[j] implies {
                    &&& is_live((#[trigger] t@[j]).hold)
                    &&& exists|j0: int| 0 <= j0 < s@.len() && s@[j0] == t@[j] && flags@[j0]
                } by {
                    if j < pre_t.len() {
                        assert(t@[j] == pre_t[j] && tf@[j] == pre_tf[j]);
                    } else {
                        assert(s@[i as int] == t@[j] && flags@[i as int]);
                    }
                };
            }
        }
        i = i + 1;
    }
    proof {
        assert(s@.subrange(0, s@.len() as int) =~= s@);
    }
    (t, tf)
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
proof fn lemma_compact_leaf(
    s: Seq<Vec<Held>>,
    r: Seq<bool>,
    f: Seq<Vec<bool>>,
    mp: Seq<u64>,
    uc: Seq<u32>,
    i: int,
)
    requires
        leaves_wf(s, r, f, mp, uc),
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
proof fn lemma_compact_step(
    s: Seq<Vec<Held>>,
    r: Seq<bool>,
    fu: Seq<Vec<bool>>,
    mp: Seq<u64>,
    uc: Seq<u32>,
    due: Seq<u64>,
    i: int,
    f: Seq<Held>,
    kept: Seq<Held>,
)
    requires
        leaves_wf(s, r, fu, mp, uc),
        ordered(flat(s)),
        0 <= i < s.len(),
        compacted(s, due, i, f),
        ordered(kept),
        forall|x: Held| kept.contains(x) <==> (s[i]@.contains(x) && !is_due(x.hold, due)),
    ensures
        compacted(s, due, i + 1, f + kept),
{
    let src = s[i]@;
    lemma_compact_leaf(s, r, fu, mp, uc, i);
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
proof fn lemma_pushed_wf(
    cur: Seq<Vec<Held>>,
    r: Seq<bool>,
    f: Seq<Vec<bool>>,
    mp: Seq<u64>,
    uc: Seq<u32>,
    leaf: Vec<Held>,
    mark: bool,
    flags: Vec<bool>,
    leaf_mp: u64,
    leaf_uc: u32,
)
    requires
        leaves_wf(cur, r, f, mp, uc),
        leaf@.len() > 0,
        leaf_summary_wf(leaf@, flags@, leaf_mp, leaf_uc),
        !mark ==> forall|j: int| 0 <= j < leaf@.len() ==> !is_retired((#[trigger] leaf@[j]).hold),
    ensures
        leaves_wf(
            cur.push(leaf),
            r.push(mark),
            f.push(flags),
            mp.push(leaf_mp),
            uc.push(leaf_uc),
        ),
{
    let u = cur.push(leaf);
    let m = r.push(mark);
    let uf = f.push(flags);
    let ump = mp.push(leaf_mp);
    let uuc = uc.push(leaf_uc);
    assert forall|k: int| 0 <= k < u.len() implies (#[trigger] u[k])@.len() > 0 by {
        if k < cur.len() {
            assert(u[k] == cur[k]);
        }
    };
    assert forall|k: int| 0 <= k < u.len() implies leaf_summary_wf(
        (#[trigger] u[k])@,
        uf[k]@,
        ump[k],
        uuc[k],
    ) by {
        if k < cur.len() {
            assert(u[k] == cur[k] && uf[k] == f[k] && ump[k] == mp[k] && uuc[k] == uc[k]);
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

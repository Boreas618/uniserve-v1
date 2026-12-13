//! Arena ledger invariants, abstract step relation (`spec_take`), range helpers, and fixity lemmas.

use vstd::prelude::*;

use crate::collections::DenseMap;
#[cfg(verus_keep_ghost)]
use crate::storage::Location;
use crate::storage::{GroupId, Page};

#[cfg(verus_keep_ghost)]
use super::alloc::staged_run;
#[cfg(verus_keep_ghost)]
use super::migrate::{is_page, move_ended, page_in};
#[cfg(verus_keep_ghost)]
use super::types::{
    Allocate, Answered, ArenaView, ArenasView, Deallocate, ExternalEnded, Finished, Fixed, Flight,
    Input, Migrate, Migrated, Move, Output, PagePin, Place, Question, Refused, Repointed,
    Retirement, Shortage, Unpublished,
};
use super::types::{ArenaState, Demand, Held, Hold, Stamp};
use super::{BlockId, ClientId, QueueId};

verus! {

// ---------------------------------------------------------------------------------------------
// I1: held ranges are apart, inside their arena, and aligned
// ---------------------------------------------------------------------------------------------

/// The byte after a held range's last.
pub open spec fn held_end(h: Held) -> int {
    h.offset as int + h.bytes as int
}

/// The range `h` and the bytes `[offset, offset + bytes)` share no byte.
pub open spec fn apart(h: Held, offset: int, bytes: int) -> bool {
    held_end(h) <= offset || offset + bytes <= h.offset as int
}

/// Ranges in order of offset, each ending at or before the next starts, none empty: pairwise
/// apart.
pub open spec fn ordered(s: Seq<Held>) -> bool {
    &&& forall|i: int| 0 <= i < s.len() ==> (#[trigger] s[i]).bytes > 0
    &&& forall|i: int, j: int|
        #![trigger s[i], s[j]]
        0 <= i < j < s.len() ==> held_end(s[i]) <= s[j].offset as int
}

/// One range lies inside an arena of `bytes` at a multiple of its alignment.
pub open spec fn within(h: Held, bytes: u64) -> bool {
    &&& held_end(h) <= bytes as int
    &&& h.align > 0
    &&& h.offset % h.align == 0
}

/// Every range lies inside an arena of `bytes` at a multiple of its alignment.
pub open spec fn bounded(s: Seq<Held>, bytes: u64) -> bool {
    forall|i: int| 0 <= i < s.len() ==> within(#[trigger] s[i], bytes)
}

/// I1 of one arena: its held ranges are pairwise apart, inside it, and aligned.
pub open spec fn arena_wf(s: Seq<Held>, bytes: u64) -> bool {
    ordered(s) && bounded(s, bytes)
}

/// No range of `s` meets the bytes `[offset, offset + bytes)`.
pub open spec fn free_in(s: Seq<Held>, offset: int, bytes: int) -> bool {
    forall|i: int| 0 <= i < s.len() ==> apart(#[trigger] s[i], offset, bytes)
}

/// Every range of `s` is apart from every range of `t`.
pub open spec fn apart_all(s: Seq<Held>, t: Seq<Held>) -> bool {
    forall|i: int, j: int|
        #![trigger s[i], t[j]]
        0 <= i < s.len() && 0 <= j < t.len() ==> apart(s[i], t[j].offset as int, t[j].bytes as int)
}

/// The page of the range `h` of arena `index`.
pub open spec fn page_of(index: u32, h: Held) -> Page {
    Page { arena: index, offset: h.offset, bytes: h.bytes }
}

pub(crate) proof fn lemma_ordered_before(s: Seq<Held>, i: int, j: int)
    requires
        ordered(s),
        0 <= i < j < s.len(),
    ensures
        s[i].offset < s[j].offset,
        held_end(s[i]) <= s[j].offset as int,
        apart(s[i], s[j].offset as int, s[j].bytes as int),
        apart(s[j], s[i].offset as int, s[i].bytes as int),
{
    assert(s[i].bytes > 0);
    assert(s[j].bytes > 0);
}

/// Two ranges of an ordered sequence at one offset are one range.
pub(super) proof fn lemma_ordered_unique(s: Seq<Held>, i: int, j: int)
    requires
        ordered(s),
        0 <= i < s.len(),
        0 <= j < s.len(),
        s[i].offset == s[j].offset,
    ensures
        i == j,
{
    if i < j {
        lemma_ordered_before(s, i, j);
    } else if j < i {
        lemma_ordered_before(s, j, i);
    }
}

/// A sequence whose every range is one of `s` or of `t` lies within `bytes` when they do.
pub(super) proof fn lemma_bounded_cover(u: Seq<Held>, s: Seq<Held>, t: Seq<Held>, bytes: u64)
    requires
        bounded(s, bytes),
        bounded(t, bytes),
        forall|x: Held| u.contains(x) ==> s.contains(x) || t.contains(x),
    ensures
        bounded(u, bytes),
{
    assert forall|i: int| 0 <= i < u.len() implies within(#[trigger] u[i], bytes) by {
        assert(u.contains(u[i]));
        if s.contains(u[i]) {
            let k = choose|k: int| 0 <= k < s.len() && s[k] == u[i];
            assert(within(s[k], bytes));
        } else {
            let k = choose|k: int| 0 <= k < t.len() && t[k] == u[i];
            assert(within(t[k], bytes));
        }
    };
}

/// Bytes free in `s` and `t` are free in a sequence whose every range is one of theirs.
pub(super) proof fn lemma_free_cover(u: Seq<Held>, s: Seq<Held>, t: Seq<Held>, offset: int, bytes: int)
    requires
        free_in(s, offset, bytes),
        free_in(t, offset, bytes),
        forall|x: Held| u.contains(x) ==> s.contains(x) || t.contains(x),
    ensures
        free_in(u, offset, bytes),
{
    assert forall|i: int| 0 <= i < u.len() implies apart(#[trigger] u[i], offset, bytes) by {
        assert(u.contains(u[i]));
        if s.contains(u[i]) {
            let k = choose|k: int| 0 <= k < s.len() && s[k] == u[i];
            assert(apart(s[k], offset, bytes));
        } else {
            let k = choose|k: int| 0 <= k < t.len() && t[k] == u[i];
            assert(apart(t[k], offset, bytes));
        }
    };
}

/// The first range at or after `offset`: every range before it starts before `offset`.
pub(super) fn lower(s: &Vec<Held>, offset: u64) -> (idx: usize)
    requires
        ordered(s@),
    ensures
        idx <= s@.len(),
        forall|k: int| 0 <= k < idx ==> (#[trigger] s@[k]).offset < offset,
        forall|k: int| idx <= k < s@.len() ==> (#[trigger] s@[k]).offset >= offset,
{
    let mut lo: usize = 0;
    let mut hi: usize = s.len();
    while lo < hi
        invariant
            0 <= lo <= hi <= s@.len(),
            ordered(s@),
            forall|k: int| 0 <= k < lo ==> (#[trigger] s@[k]).offset < offset,
            forall|k: int| hi <= k < s@.len() ==> (#[trigger] s@[k]).offset >= offset,
        decreases hi - lo,
    {
        let mid = lo + (hi - lo) / 2;
        if s[mid].offset < offset {
            proof {
                assert forall|k: int| 0 <= k < mid + 1 implies (#[trigger] s@[k]).offset < offset by {
                    if k < mid {
                        lemma_ordered_before(s@, k, mid as int);
                    }
                };
            }
            lo = mid + 1;
        } else {
            proof {
                assert forall|k: int| mid <= k < s@.len() implies (#[trigger] s@[k]).offset >= offset by {
                    if k > mid {
                        lemma_ordered_before(s@, mid as int, k);
                    }
                };
            }
            hi = mid;
        }
    }
    lo
}

/// Whether the bytes `[offset, offset + bytes)` meet no range of `s`.
pub(super) fn fits(s: &Vec<Held>, offset: u64, bytes: u64) -> (ok: bool)
    requires
        ordered(s@),
        bytes > 0,
    ensures
        ok <==> free_in(s@, offset as int, bytes as int),
{
    let idx = lower(s, offset);
    // The range before `idx` starts before `offset`, so it must end by it; the range at `idx`
    // starts at or after `offset`, so the bytes must end by its start.
    let left = idx == 0 || s[idx - 1].bytes <= offset - s[idx - 1].offset;
    let right = idx == s.len() || (offset as u128) + (bytes as u128) <= s[idx].offset as u128;
    proof {
        let v = s@;
        if left && right {
            assert forall|k: int| 0 <= k < v.len() implies apart(#[trigger] v[k], offset as int, bytes as int) by {
                if k < idx as int - 1 {
                    lemma_ordered_before(v, k, idx as int - 1);
                } else if k > idx as int {
                    lemma_ordered_before(v, idx as int, k);
                }
            };
        }
        if !left {
            assert(!apart(v[idx as int - 1], offset as int, bytes as int));
        }
        if !right {
            assert(v[idx as int].bytes > 0);
            assert(!apart(v[idx as int], offset as int, bytes as int));
        }
    }
    left && right
}

pub(super) proof fn lemma_contains_insert(s: Seq<Held>, idx: int, e: Held, x: Held)
    requires
        0 <= idx <= s.len(),
    ensures
        s.insert(idx, e).contains(x) <==> (s.contains(x) || x == e),
{
    s.insert_ensures(idx, e);
    let t = s.insert(idx, e);
    if t.contains(x) {
        let k = choose|k: int| 0 <= k < t.len() && t[k] == x;
        if k < idx {
            assert(s[k] == x);
        } else if k > idx {
            assert(t[(k - 1) + 1] == s[k - 1]);
            assert(s[k - 1] == x);
        }
    }
    if s.contains(x) {
        let k = choose|k: int| 0 <= k < s.len() && s[k] == x;
        if k < idx {
            assert(t[k] == x);
        } else {
            assert(t[k + 1] == x);
        }
    }
    if x == e {
        assert(t[idx] == x);
    }
}

/// Inserts `e`, whose bytes meet no range of `s`, at its place in order.
pub(super) fn insert(s: &mut Vec<Held>, e: Held)
    requires
        ordered(old(s)@),
        e.bytes > 0,
        free_in(old(s)@, e.offset as int, e.bytes as int),
    ensures
        ordered(final(s)@),
        final(s)@.len() == old(s)@.len() + 1,
        forall|x: Held| final(s)@.contains(x) <==> (old(s)@.contains(x) || x == e),
{
    let idx = lower(s, e.offset);
    let ghost pre = s@;
    s.insert(idx, e);
    proof {
        let t = s@;
        pre.insert_ensures(idx as int, e);
        assert(t == pre.insert(idx as int, e));
        assert forall|i: int| 0 <= i < t.len() implies (#[trigger] t[i]).bytes > 0 by {
            if i < idx as int {
                assert(t[i] == pre[i]);
            } else if i > idx as int {
                assert(t[(i - 1) + 1] == pre[i - 1]);
            }
        };
        assert forall|i: int, j: int|
            #![trigger t[i], t[j]]
            0 <= i < j < t.len() implies held_end(t[i]) <= t[j].offset as int by {
            if j < idx as int {
                assert(t[i] == pre[i] && t[j] == pre[j]);
            } else if j == idx as int {
                // `pre[i]` starts before `e` and is apart from it.
                assert(t[i] == pre[i]);
                assert(apart(pre[i], e.offset as int, e.bytes as int));
            } else if i == idx as int {
                assert(t[(j - 1) + 1] == pre[j - 1]);
                assert(apart(pre[j - 1], e.offset as int, e.bytes as int));
                assert(pre[j - 1].offset >= e.offset);
                assert(pre[j - 1].bytes > 0);
            } else if i < idx as int {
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
            lemma_contains_insert(pre, idx as int, e, x);
        };
    }
}

/// Whether `h` is retired under one of the retirements `due`.
pub open spec fn is_due(h: Hold, due: Seq<u64>) -> bool {
    match h {
        Hold::Retired { retirement } => due.contains(retirement),
        _ => false,
    }
}

/// Spec helper for `contains_id` in loop invariants.
pub open spec fn contains_id_spec(s: Seq<u64>, x: u64) -> bool {
    s.contains(x)
}

pub(super) fn contains_id(s: &Vec<u64>, x: u64) -> (found: bool)
    ensures
        found <==> s@.contains(x),
{
    let mut i: usize = 0;
    while i < s.len()
        invariant
            0 <= i <= s@.len(),
            forall|k: int| 0 <= k < i ==> s@[k] != x,
        decreases s@.len() - i,
    {
        if s[i] == x {
            return true;
        }
        i = i + 1;
    }
    false
}

/// Fast membership table for a `due: Vec<u64>` retirement list: uses direct linear scan for
/// tiny lists (`<= 16`, avoiding heap allocation on steady-state flushes) and an O(1)
/// `DenseMap<u64, ()>` for bulk flushes so retirement compaction stays O(N) instead of O(N^2).
pub(super) struct DueSet {
    map: Option<DenseMap<u64, ()>>,
}

impl DueSet {
    pub(super) closed spec fn wf(&self, list: Seq<u64>) -> bool {
        match self.map {
            Some(m) => m.wf()
                && forall|r: u64| #[trigger] m.dom_spec().contains(r) <==> list.contains(r),
            None => true,
        }
    }

    pub(super) fn new(list: &Vec<u64>) -> (res: Self)
        ensures
            res.wf(list@),
    {
        if list.len() <= 16 {
            return DueSet { map: None };
        }
        let mut map: DenseMap<u64, ()> = DenseMap::new();
        let mut i: usize = 0;
        while i < list.len()
            invariant
                0 <= i <= list@.len(),
                map.wf(),
                forall|r: u64| #[trigger] map.dom_spec().contains(r)
                    <==> list@.subrange(0, i as int).contains(r),
            decreases list@.len() - i,
        {
            let id = list[i];
            let ghost pre_dom = map.dom_spec();
            let _ = map.insert(id, ());
            proof {
                assert(list@.subrange(0, i + 1) =~= list@.subrange(0, i as int).push(id));
                assert forall|r: u64| #[trigger] map.dom_spec().contains(r)
                    <==> list@.subrange(0, i + 1).contains(r)
                by {
                    vstd::seq_lib::lemma_seq_contains_after_push(list@.subrange(0, i as int), id, r);
                    assert(map.dom_spec().contains(r) <==> (pre_dom.contains(r) || r == id));
                };
            }
            i = i + 1;
        }
        proof {
            assert(list@.subrange(0, list@.len() as int) =~= list@);
        }
        DueSet { map: Some(map) }
    }

    pub(super) fn contains(&self, list: &Vec<u64>, x: u64) -> (found: bool)
        requires
            self.wf(list@),
        ensures
            found <==> list@.contains(x),
    {
        match &self.map {
            Some(m) => m.contains_key(&x),
            None => contains_id(list, x),
        }
    }
}

/// A range of an ordered sequence is free in any sequence of its other ranges.
pub(super) proof fn lemma_free_without(s: Seq<Held>, t: Seq<Held>, x: Held)
    requires
        ordered(s),
        s.contains(x),
        forall|y: Held| t.contains(y) ==> s.contains(y) && y.offset != x.offset,
    ensures
        free_in(t, x.offset as int, x.bytes as int),
{
    let i = choose|i: int| 0 <= i < s.len() && s[i] == x;
    assert forall|k: int| 0 <= k < t.len() implies apart(#[trigger] t[k], x.offset as int, x.bytes as int) by {
        assert(t.contains(t[k]));
        let j = choose|j: int| 0 <= j < s.len() && s[j] == t[k];
        if j < i {
            lemma_ordered_before(s, j, i);
        } else if i < j {
            lemma_ordered_before(s, i, j);
        }
    };
}

/// Distinct positions of an ordered sequence hold distinct ranges.
pub(super) proof fn lemma_ordered_distinct(s: Seq<Held>, i: int, j: int)
    requires
        ordered(s),
        0 <= i < s.len(),
        0 <= j < s.len(),
        i != j,
    ensures
        s[i] != s[j],
        s[i].offset != s[j].offset,
{
    if i < j {
        lemma_ordered_before(s, i, j);
    } else {
        lemma_ordered_before(s, j, i);
    }
}

/// Appends `src` to `dst`.
pub(super) fn append_stamps(dst: &mut Vec<Stamp>, src: &Vec<Stamp>)
    ensures
        final(dst)@ == old(dst)@ + src@,
{
    let ghost start = dst@;
    let mut i: usize = 0;
    while i < src.len()
        invariant
            0 <= i <= src@.len(),
            dst@ == start + src@.subrange(0, i as int),
        decreases src@.len() - i,
    {
        dst.push(src[i]);
        proof {
            assert(src@.subrange(0, i as int + 1) =~= src@.subrange(0, i as int).push(src@[i as int]));
            assert(dst@ =~= start + src@.subrange(0, i as int + 1));
        }
        i = i + 1;
    }
    proof {
        assert(src@.subrange(0, i as int) =~= src@);
    }
}

/// Removes the first `id` from `ids`; whether there was one.
pub(super) fn remove_id(ids: &mut Vec<u64>, id: u64) -> (found: bool) {
    let mut i: usize = 0;
    while i < ids.len()
        decreases ids@.len() - i,
    {
        if ids[i] == id {
            ids.remove(i);
            return true;
        }
        i = i + 1;
    }
    false
}

/// Whether the bytes `[offset, offset + bytes)` are apart from every candidate of `run` in the
/// arena at position `p`.
pub(super) fn run_apart(run: &Vec<(usize, Held)>, p: usize, offset: u64, bytes: u64) -> (ok: bool)
    ensures
        ok == forall|j: int| 0 <= j < run@.len() && (#[trigger] run@[j]).0 == p ==> apart(run@[j].1, offset as int, bytes as int),
{
    let mut j: usize = 0;
    while j < run.len()
        invariant
            0 <= j <= run@.len(),
            forall|k: int| 0 <= k < j && (#[trigger] run@[k]).0 == p ==> apart(run@[k].1, offset as int, bytes as int),
        decreases run@.len() - j,
    {
        let (q, e) = run[j];
        if q == p {
            let apart_now = (e.offset as u128) + (e.bytes as u128) <= offset as u128 || (offset as u128) + (bytes as u128)
                <= e.offset as u128;
            if !apart_now {
                return false;
            }
        }
        j = j + 1;
    }
    true
}

/// Stages the candidates of `run` into `target`, each in its arena's sequence.
pub(super) fn stage(target: &mut Vec<Vec<Held>>, run: &Vec<(usize, Held)>)
    requires
        forall|p: int| 0 <= p < old(target)@.len() ==> ordered(#[trigger] old(target)@[p]@),
        forall|j: int| 0 <= j < run@.len() ==> {
            &&& (#[trigger] run@[j]).0 < old(target)@.len()
            &&& run@[j].1.bytes > 0
            &&& free_in(old(target)@[run@[j].0 as int]@, run@[j].1.offset as int, run@[j].1.bytes as int)
        },
        forall|j: int, k: int|
            #![trigger run@[j], run@[k]]
            0 <= j < run@.len() && 0 <= k < run@.len() && j != k && run@[j].0 == run@[k].0 ==> apart(
                run@[j].1,
                run@[k].1.offset as int,
                run@[k].1.bytes as int,
            ),
    ensures
        staged_run(old(target)@, final(target)@, run@),
{
    let ghost t0 = target@;
    let mut k: usize = 0;
    while k < run.len()
        invariant
            0 <= k <= run@.len(),
            target@.len() == t0.len(),
            t0 == old(target)@,
            forall|j: int| 0 <= j < run@.len() ==> (#[trigger] run@[j]).0 < t0.len() && run@[j].1.bytes > 0,
            forall|j: int, l: int|
                #![trigger run@[j], run@[l]]
                0 <= j < run@.len() && 0 <= l < run@.len() && j != l && run@[j].0 == run@[l].0 ==> apart(
                    run@[j].1,
                    run@[l].1.offset as int,
                    run@[l].1.bytes as int,
                ),
            forall|p: int| 0 <= p < target@.len() ==> ordered(#[trigger] target@[p]@),
            forall|p: int, x: Held|
                0 <= p < target@.len() ==> (#[trigger] target@[p]@.contains(x) <==> (t0[p]@.contains(x) || exists|j: int|
                    0 <= j < k && run@[j].0 == p && (#[trigger] run@[j]).1 == x)),
            forall|j: int|
                k <= j < run@.len() ==> free_in(target@[(#[trigger] run@[j]).0 as int]@, run@[j].1.offset as int, run@[j].1.bytes as int),
        decreases run@.len() - k,
    {
        let (p, e) = run[k];
        let ghost before = target@;
        insert(&mut target[p], e);
        proof {
            let after = target@;
            assert forall|q: int| 0 <= q < after.len() && q != p implies after[q] == before[q] by {};
            assert forall|q: int, x: Held|
                0 <= q < after.len() implies (#[trigger] after[q]@.contains(x) <==> (t0[q]@.contains(x) || exists|j: int|
                    0 <= j < k + 1 && run@[j].0 == q && (#[trigger] run@[j]).1 == x)) by {
                if q == p as int {
                    if x == e {
                        assert(run@[k as int].1 == x);
                    }
                    if exists|j: int| 0 <= j < k + 1 && run@[j].0 == q && (#[trigger] run@[j]).1 == x {
                        let j = choose|j: int| 0 <= j < k + 1 && run@[j].0 == q && (#[trigger] run@[j]).1 == x;
                        if j < k {
                            assert(exists|jj: int| 0 <= jj < k && run@[jj].0 == q && (#[trigger] run@[jj]).1 == x);
                        }
                    }
                } else {
                    if exists|j: int| 0 <= j < k + 1 && run@[j].0 == q && (#[trigger] run@[j]).1 == x {
                        let j = choose|j: int| 0 <= j < k + 1 && run@[j].0 == q && (#[trigger] run@[j]).1 == x;
                        assert(j != k);
                    }
                }
            };
            assert forall|j: int| k + 1 <= j < run@.len() implies free_in(after[(#[trigger] run@[j]).0 as int]@, run@[j].1.offset as int, run@[j].1.bytes as int) by {
                let q = run@[j].0 as int;
                assert(free_in(before[q]@, run@[j].1.offset as int, run@[j].1.bytes as int));
                if q == p as int {
                    assert(apart(e, run@[j].1.offset as int, run@[j].1.bytes as int));
                    assert forall|i: int| 0 <= i < after[q]@.len() implies apart(#[trigger] after[q]@[i], run@[j].1.offset as int, run@[j].1.bytes as int) by {
                        let y = after[q]@[i];
                        assert(after[q]@.contains(y));
                        if before[q]@.contains(y) {
                            let r = choose|r: int| 0 <= r < before[q]@.len() && before[q]@[r] == y;
                            assert(apart(before[q]@[r], run@[j].1.offset as int, run@[j].1.bytes as int));
                        }
                    };
                }
            };
        }
        k = k + 1;
    }
}

pub(super) fn page_of_exec(index: u32, h: Held) -> (p: Page)
    ensures
        p == page_of(index, h),
{
    Page { arena: index, offset: h.offset, bytes: h.bytes }
}


/// `x` raised by one, saturating.
pub open spec fn spec_inc(x: u64) -> u64 {
    if x < u64::MAX { (x + 1) as u64 } else { x }
}

/// Arena position `a` is the arena numbered `index`.
pub open spec fn at_arena(v: ArenasView, a: int, index: u32) -> bool {
    0 <= a < v.arenas.len() && v.arenas[a].index == index
}

/// The arena numbered `p.arena` holds a range at the page's offset, of its bytes, as `hold`.
pub open spec fn holds(v: ArenasView, p: Page, hold: Hold) -> bool {
    exists|a: int, k: int|
        #![trigger v.arenas[a].held[k]]
        at_arena(v, a, p.arena) && 0 <= k < v.arenas[a].held.len() && v.arenas[a].held[k].offset
            == p.offset && v.arenas[a].held[k].bytes == p.bytes && v.arenas[a].held[k].hold == hold
}

/// No range of the arena numbered `p.arena` meets the page's bytes.
pub open spec fn free_page(v: ArenasView, p: Page) -> bool {
    forall|a: int| #[trigger] at_arena(v, a, p.arena) ==> free_in(v.arenas[a].held, p.offset as int, p.bytes as int)
}

/// The names `names` say that queue pair `q`'s tables, or a copy of them, name block `b`'s pages.
pub open spec fn names_has(names: Map<BlockId, Vec<QueueId>>, b: BlockId, q: QueueId) -> bool {
    names.dom().contains(b) && names[b]@.contains(q)
}

/// Queue pair `q` names block `b` in the ledger `v`.
pub open spec fn named(v: ArenasView, b: BlockId, q: QueueId) -> bool {
    names_has(v.names, b, q)
}

/// Bijective hash key for [`Page`] inside verified O(1) page indices.
pub open spec fn spec_page_key(p: Page) -> (u32, u64, u64) {
    (p.arena, p.offset, p.bytes)
}

/// Runtime bijective key for [`Page`].
pub(super) fn page_key(p: Page) -> (k: (u32, u64, u64))
    ensures
        k == spec_page_key(p),
{
    (p.arena, p.offset, p.bytes)
}

/// [`spec_page_key`] is injective on [`Page`].
pub(super) proof fn lemma_page_key_injective(a: Page, b: Page)
    requires
        spec_page_key(a) == spec_page_key(b),
    ensures
        a == b,
{
    assert(a.arena == b.arena && a.offset == b.offset && a.bytes == b.bytes);
}

/// Well-formedness of per-page compaction pins: every present entry holds at least one active
/// publish or copy-write pin.
#[verifier::opaque]
pub open spec fn page_pins_wf(m: Map<(u32, u64, u64), PagePin>) -> bool {
    forall|k: (u32, u64, u64)| #[trigger] m.dom().contains(k) ==> (m[k].publish || m[k].writes > 0)
}

/// Whether page `p` is individually pinned against compaction while an active cross-ledger publish
/// copy or copy writer targets it.
pub open spec fn page_pinned(v: ArenasView, p: Page) -> bool {
    v.page_pins.dom().contains(spec_page_key(p))
}

/// The name of queue pair `q` fixes a block while `lessee` holds the lease: `q` is not the
/// lessee, whose workers alone repoint tables at a move's end.
pub open spec fn fixes(q: QueueId, lessee: QueueId) -> bool {
    q != lessee
}

/// The name of queue pair `q` stays when the session of `client` closes: `q` is not one of its
/// queue pairs.
pub open spec fn survives_close(q: QueueId, client: ClientId) -> bool {
    q.0 != client
}

/// Block `b` is fixed under the names `names` and the lessee `lessee`: a queue pair whose name
/// fixes it while `lessee` holds the lease names it ([`fixes`]).
pub open spec fn fixed_by(names: Map<BlockId, Vec<QueueId>>, lessee: QueueId, b: BlockId) -> bool {
    exists|q: QueueId| #[trigger] names_has(names, b, q) && fixes(q, lessee)
}

/// Block `b` is fixed in the ledger `v`: a queue pair other than the lessee names its pages, and
/// only the lessee's workers repoint tables at a move's end, so no move of it may start.
pub open spec fn fixed(v: ArenasView, b: BlockId) -> bool {
    fixed_by(v.names, v.lessee, b)
}

/// Whether held page `p` is unmovable in `v`: a live page of a fixed block, a live page
/// currently moving as a flight's source, a live page individually pinned for cross-ledger
/// publish, a retired page awaiting readers, or a flight's moving destination.
pub open spec fn page_fixed(v: ArenasView, p: Page) -> bool {
    ||| (exists|b: BlockId| #[trigger] holds(v, p, Hold::Live(b))
        && (fixed_by(v.names, v.lessee, b) || moving_from(v, p) || page_pinned(v, p)))
    ||| (exists|r: u64| #[trigger] holds(v, p, Hold::Retired { retirement: r }))
    ||| (exists|m: u64| #[trigger] holds(v, p, Hold::Moving { move_id: m }))
}

/// The page `p`'s fixity in `v` is `fixed`: what an [`Output::Fixed`] states of each of its
/// pages. `fixed == true` holds for any unmovable held page ([`page_fixed`]); `fixed == false`
/// holds for a live page whose block is not fixed by another queue pair, which is not moving, and
/// which is not individually publish-pinned.
pub open spec fn stated_fixity(v: ArenasView, p: Page, fixed: bool) -> bool {
    if fixed {
        page_fixed(v, p)
    } else {
        exists|b: BlockId| #[trigger] holds(v, p, Hold::Live(b))
            && !fixed_by(v.names, v.lessee, b)
            && !moving_from(v, p)
            && !page_pinned(v, p)
    }
}

/// Sequence produced by swap-removing element `j` (matching `DenseMap::remove_at`).
#[verifier::opaque]
pub(super) open spec fn swap_removed<T>(s: Seq<T>, j: int) -> Seq<T> {
    if j == s.len() - 1 {
        s.drop_last()
    } else {
        s.update(j, s.last()).drop_last()
    }
}

/// Opaque key-value correspondence for the `flights: DenseMap<u64, Flight>` map:
/// every dense slot's key is its flight's unique identifier `id`.
#[verifier::opaque]
pub(super) open spec fn spec_flights_map_wf(keys: Seq<u64>, vals: Seq<Flight>) -> bool {
    &&& keys.len() == vals.len()
    &&& forall|j: int| 0 <= j < keys.len() ==> #[trigger] keys[j] == vals[j].id
}

/// Opaque O(1) index invariant tying `all_flight_pages` (source page -> flight id) and
/// `external_flight_pages` to `flights`.
#[verifier::opaque]
pub(super) open spec fn spec_flight_index_wf(
    flights: Seq<Flight>,
    all_flight_pages: Map<(u32, u64, u64), u64>,
    external_flight_pages: Map<(u32, u64, u64), u8>,
) -> bool {
    &&& forall|k: (u32, u64, u64)| #[trigger] all_flight_pages.dom().contains(k) <==> (
        exists|j: int| 0 <= j < flights.len() && spec_page_key((#[trigger] flights[j]).from) == k
    )
    &&& forall|j: int| 0 <= j < flights.len() ==>
        all_flight_pages[spec_page_key((#[trigger] flights[j]).from)] == flights[j].id
    &&& forall|k: (u32, u64, u64)| #[trigger] external_flight_pages.dom().contains(k) <==> (
        exists|j: int| 0 <= j < flights.len() && (#[trigger] flights[j]).external
            && spec_page_key(flights[j].from) == k
    )
}

/// Count of demands in `ds` whose `copy_of` references page key `k`.
pub(super) open spec fn spec_demands_page_count(ds: Seq<(BlockId, Demand)>, k: (u32, u64, u64)) -> nat
    decreases ds.len(),
{
    if ds.len() == 0 {
        0
    } else {
        let hit: nat = match ds.last().1.copy_of {
            Some(Location::Page(p)) if spec_page_key(p) == k => 1,
            _ => 0,
        };
        spec_demands_page_count(ds.drop_last(), k) + hit
    }
}

/// Count of queued publish demands across `batches` whose `copy_of` references page key `k`.
pub(super) open spec fn spec_batches_page_count(bs: Seq<Vec<(BlockId, Demand)>>, k: (u32, u64, u64)) -> nat
    decreases bs.len(),
{
    if bs.len() == 0 {
        0
    } else {
        spec_demands_page_count(bs[0]@, k) + spec_batches_page_count(bs.subrange(1, bs.len() as int), k)
    }
}

/// Count of open `Question::Publish` demands whose `copy_of` references page key `k`.
pub(super) open spec fn spec_question_page_count(q: Question, k: (u32, u64, u64)) -> nat {
    match q {
        Question::Publish { demands, .. } => spec_demands_page_count(demands@, k),
        _ => 0,
    }
}

/// Opaque O(1) index invariant tying `publish_demand_counts` to `question` and `pending_publishes`.
/// Counts stay exact below `u64::MAX` and saturate soundly at `u64::MAX` (never false-negative).
#[verifier::opaque]
pub(super) open spec fn spec_publish_index_wf(
    q: Question,
    pending_publishes: Seq<Vec<(BlockId, Demand)>>,
    counts: Map<(u32, u64, u64), u64>,
) -> bool {
    forall|k: (u32, u64, u64)| {
        let c = spec_question_page_count(q, k) + spec_batches_page_count(pending_publishes, k);
        &&& (c > 0 ==> #[trigger] counts.dom().contains(k))
        &&& (counts.dom().contains(k) ==> counts[k] > 0)
        &&& (counts.dom().contains(k) && counts[k] < u64::MAX ==> counts[k] as nat == c)
        &&& (!counts.dom().contains(k) ==> c == 0)
    }
}

/// Adding a batch at the tail of `bs` adds its page counts cleanly.
pub(super) proof fn lemma_batches_page_count_push(
    bs: Seq<Vec<(BlockId, Demand)>>,
    batch: Vec<(BlockId, Demand)>,
    k: (u32, u64, u64),
)
    ensures
        spec_batches_page_count(bs.push(batch), k)
            == spec_batches_page_count(bs, k) + spec_demands_page_count(batch@, k),
    decreases bs.len(),
{
    if bs.len() == 0 {
        let p = bs.push(batch);
        assert(p.len() == 1);
        assert(p[0] == batch);
        assert(p.subrange(1, 1) =~= Seq::<Vec<(BlockId, Demand)>>::empty());
        assert(spec_batches_page_count(Seq::<Vec<(BlockId, Demand)>>::empty(), k) == 0);
        assert(spec_batches_page_count(p, k) == spec_demands_page_count(p[0]@, k) + spec_batches_page_count(p.subrange(1, 1), k));
    } else {
        let p = bs.push(batch);
        assert(p.len() == bs.len() + 1);
        assert(p[0] == bs[0]);
        assert(p.subrange(1, p.len() as int) =~= bs.subrange(1, bs.len() as int).push(batch));
        lemma_batches_page_count_push(bs.subrange(1, bs.len() as int), batch, k);
    }
}

/// Preserves [`spec_flight_index_wf`] across pushing a new flight `fl` (whose `from` page is not
/// already in flight) and updating the maps.
pub(super) proof fn lemma_flight_index_push(
    pre_flights: Seq<Flight>,
    post_flights: Seq<Flight>,
    pre_all: Map<(u32, u64, u64), u64>,
    post_all: Map<(u32, u64, u64), u64>,
    pre_ext: Map<(u32, u64, u64), u8>,
    post_ext: Map<(u32, u64, u64), u8>,
    fl: Flight,
)
    requires
        spec_flight_index_wf(pre_flights, pre_all, pre_ext),
        forall|f: int| 0 <= f < pre_flights.len() ==> (#[trigger] pre_flights[f]).from != fl.from,
        post_flights == pre_flights.push(fl),
        post_all == pre_all.insert(spec_page_key(fl.from), fl.id),
        fl.external ==> post_ext == pre_ext.insert(spec_page_key(fl.from), 1u8),
        !fl.external ==> post_ext == pre_ext,
    ensures
        spec_flight_index_wf(post_flights, post_all, post_ext),
{
    reveal(spec_flight_index_wf);
    let fl_key = spec_page_key(fl.from);
    assert forall|k: (u32, u64, u64)| #[trigger] post_all.dom().contains(k) <==> (
        exists|f: int| 0 <= f < post_flights.len() && spec_page_key((#[trigger] post_flights[f]).from) == k
    ) by {
        if k == fl_key {
            assert(post_flights[pre_flights.len() as int] == fl);
        } else {
            assert(post_all.dom().contains(k) == pre_all.dom().contains(k));
            if pre_all.dom().contains(k) {
                let f = choose|f: int| 0 <= f < pre_flights.len() && spec_page_key((#[trigger] pre_flights[f]).from) == k;
                assert(post_flights[f] == pre_flights[f]);
            }
            if exists|f: int| 0 <= f < post_flights.len() && spec_page_key((#[trigger] post_flights[f]).from) == k {
                let f = choose|f: int| 0 <= f < post_flights.len() && spec_page_key((#[trigger] post_flights[f]).from) == k;
                assert(f < pre_flights.len());
                assert(pre_flights[f] == post_flights[f]);
            }
        }
    };
    assert forall|f: int| 0 <= f < post_flights.len() implies
        post_all[spec_page_key((#[trigger] post_flights[f]).from)] == post_flights[f].id
    by {
        if f < pre_flights.len() {
            assert(post_flights[f] == pre_flights[f]);
            if spec_page_key(pre_flights[f].from) == fl_key {
                lemma_page_key_injective(pre_flights[f].from, fl.from);
            }
            assert(post_all[spec_page_key(pre_flights[f].from)] == pre_all[spec_page_key(pre_flights[f].from)]);
        } else {
            assert(post_flights[f] == fl);
        }
    };
    assert forall|k: (u32, u64, u64)| #[trigger] post_ext.dom().contains(k) <==> (
        exists|f: int| 0 <= f < post_flights.len() && (#[trigger] post_flights[f]).external && spec_page_key(post_flights[f].from) == k
    ) by {
        if fl.external && k == fl_key {
            assert(post_flights[pre_flights.len() as int] == fl);
        } else {
            assert(post_ext.dom().contains(k) == pre_ext.dom().contains(k));
            if pre_ext.dom().contains(k) {
                let f = choose|f: int| 0 <= f < pre_flights.len() && (#[trigger] pre_flights[f]).external && spec_page_key(pre_flights[f].from) == k;
                assert(post_flights[f] == pre_flights[f]);
            }
            if exists|f: int| 0 <= f < post_flights.len() && (#[trigger] post_flights[f]).external && spec_page_key(post_flights[f].from) == k {
                let f = choose|f: int| 0 <= f < post_flights.len() && (#[trigger] post_flights[f]).external && spec_page_key(post_flights[f].from) == k;
                assert(f < pre_flights.len());
                assert(pre_flights[f] == post_flights[f]);
            }
        }
    };
}

/// Preserves [`spec_flight_index_wf`] across swap-removing flight `j` (with unique `from` pages).
pub(super) proof fn lemma_flight_index_remove(
    pre_flights: Seq<Flight>,
    post_flights: Seq<Flight>,
    pre_all: Map<(u32, u64, u64), u64>,
    post_all: Map<(u32, u64, u64), u64>,
    pre_ext: Map<(u32, u64, u64), u8>,
    post_ext: Map<(u32, u64, u64), u8>,
    j: int,
)
    requires
        spec_flight_index_wf(pre_flights, pre_all, pre_ext),
        0 <= j < pre_flights.len(),
        post_flights == swap_removed(pre_flights, j),
        forall|a: int, b: int|
            0 <= a < pre_flights.len() && 0 <= b < pre_flights.len() && a != b
            ==> (#[trigger] pre_flights[a]).from != (#[trigger] pre_flights[b]).from,
        post_all == pre_all.remove(spec_page_key(pre_flights[j].from)),
        pre_flights[j].external ==> post_ext == pre_ext.remove(spec_page_key(pre_flights[j].from)),
        !pre_flights[j].external ==> post_ext == pre_ext,
    ensures
        spec_flight_index_wf(post_flights, post_all, post_ext),
{
    reveal(spec_flight_index_wf);
    reveal(swap_removed);
    let fl = pre_flights[j];
    let fl_key = spec_page_key(fl.from);
    let last = pre_flights.len() - 1;
    assert forall|k: (u32, u64, u64)| #[trigger] post_all.dom().contains(k) <==> (
        exists|i: int| 0 <= i < post_flights.len() && spec_page_key((#[trigger] post_flights[i]).from) == k
    ) by {
        if k == fl_key {
            assert(!post_all.dom().contains(k));
            assert forall|i: int| 0 <= i < post_flights.len() implies spec_page_key((#[trigger] post_flights[i]).from) != k by {
                let orig = if i == j { last } else { i };
                assert(post_flights[i] == pre_flights[orig]);
                if spec_page_key(post_flights[i].from) == k {
                    lemma_page_key_injective(pre_flights[orig].from, fl.from);
                }
            };
        } else {
            assert(post_all.dom().contains(k) == pre_all.dom().contains(k));
            if pre_all.dom().contains(k) {
                let orig = choose|orig: int| 0 <= orig < pre_flights.len() && spec_page_key((#[trigger] pre_flights[orig]).from) == k;
                assert(orig != j);
                let idx = if orig == last { j } else { orig };
                assert(post_flights[idx] == pre_flights[orig]);
            }
            if exists|i: int| 0 <= i < post_flights.len() && spec_page_key((#[trigger] post_flights[i]).from) == k {
                let i = choose|i: int| 0 <= i < post_flights.len() && spec_page_key((#[trigger] post_flights[i]).from) == k;
                let orig = if i == j { last } else { i };
                assert(pre_flights[orig] == post_flights[i]);
            }
        }
    };
    assert forall|i: int| 0 <= i < post_flights.len() implies
        post_all[spec_page_key((#[trigger] post_flights[i]).from)] == post_flights[i].id
    by {
        let orig = if i == j { last } else { i };
        assert(post_flights[i] == pre_flights[orig]);
        assert(orig != j);
        if spec_page_key(pre_flights[orig].from) == fl_key {
            lemma_page_key_injective(pre_flights[orig].from, fl.from);
        }
        assert(post_all[spec_page_key(pre_flights[orig].from)] == pre_all[spec_page_key(pre_flights[orig].from)]);
    };
    assert forall|k: (u32, u64, u64)| #[trigger] post_ext.dom().contains(k) <==> (
        exists|i: int| 0 <= i < post_flights.len() && (#[trigger] post_flights[i]).external && spec_page_key(post_flights[i].from) == k
    ) by {
        if k == fl_key {
            assert forall|i: int| 0 <= i < post_flights.len() implies !(#[trigger] post_flights[i]).external || spec_page_key(post_flights[i].from) != k by {
                let orig = if i == j { last } else { i };
                assert(post_flights[i] == pre_flights[orig]);
                if spec_page_key(post_flights[i].from) == k {
                    lemma_page_key_injective(pre_flights[orig].from, fl.from);
                }
            };
            if !fl.external && pre_ext.dom().contains(k) {
                let orig = choose|orig: int| 0 <= orig < pre_flights.len() && (#[trigger] pre_flights[orig]).external && spec_page_key(pre_flights[orig].from) == k;
                assert(orig != j);
                lemma_page_key_injective(pre_flights[orig].from, fl.from);
            }
        } else {
            assert(post_ext.dom().contains(k) == pre_ext.dom().contains(k));
            if pre_ext.dom().contains(k) {
                let orig = choose|orig: int| 0 <= orig < pre_flights.len() && (#[trigger] pre_flights[orig]).external && spec_page_key(pre_flights[orig].from) == k;
                assert(orig != j);
                let idx = if orig == last { j } else { orig };
                assert(post_flights[idx] == pre_flights[orig]);
            }
            if exists|i: int| 0 <= i < post_flights.len() && (#[trigger] post_flights[i]).external && spec_page_key(post_flights[i].from) == k {
                let i = choose|i: int| 0 <= i < post_flights.len() && (#[trigger] post_flights[i]).external && spec_page_key(post_flights[i].from) == k;
                let orig = if i == j { last } else { i };
                assert(pre_flights[orig] == post_flights[i]);
            }
        }
    };
}

/// Preserves `swap_removed`, [`spec_flights_map_wf`], and [`spec_flight_index_wf`] across
/// `DenseMap::remove_at(j)` and removing `fl.from` from the O(1) source-page indices.
pub(super) proof fn lemma_flights_remove_wf(
    pre_map: crate::collections::DenseMap<u64, Flight>,
    post_map: crate::collections::DenseMap<u64, Flight>,
    pre_all: Map<(u32, u64, u64), u64>,
    post_all: Map<(u32, u64, u64), u64>,
    pre_ext: Map<(u32, u64, u64), u8>,
    post_ext: Map<(u32, u64, u64), u8>,
    j: int,
    fl: Flight,
)
    requires
        pre_map.wf(),
        post_map.wf(),
        spec_flights_map_wf(pre_map.keys_spec(), pre_map.vals_spec()),
        spec_flight_index_wf(pre_map.vals_spec(), pre_all, pre_ext),
        0 <= j < pre_map.vals_spec().len(),
        pre_map.vals_spec().len() == pre_map.keys_spec().len(),
        fl == pre_map.vals_spec()[j],
        forall|a: int, b: int|
            0 <= a < pre_map.vals_spec().len() && 0 <= b < pre_map.vals_spec().len() && a != b
            ==> (#[trigger] pre_map.vals_spec()[a]).from != (#[trigger] pre_map.vals_spec()[b]).from,
        post_map.map_view() =~= pre_map.map_view().remove(pre_map.keys_spec()[j]),
        post_map.keys_spec().len() + 1 == pre_map.keys_spec().len(),
        post_map.vals_spec() =~= if j == pre_map.vals_spec().len() - 1 {
            pre_map.vals_spec().drop_last()
        } else {
            pre_map.vals_spec().update(j, pre_map.vals_spec().last()).drop_last()
        },
        post_all == pre_all.remove(spec_page_key(fl.from)),
        fl.external ==> post_ext == pre_ext.remove(spec_page_key(fl.from)),
        !fl.external ==> post_ext == pre_ext,
    ensures
        post_map.vals_spec() == swap_removed(pre_map.vals_spec(), j),
        spec_flights_map_wf(post_map.keys_spec(), post_map.vals_spec()),
        spec_flight_index_wf(post_map.vals_spec(), post_all, post_ext),
{
    reveal(spec_flights_map_wf);
    reveal(swap_removed);
    let pre_keys = pre_map.keys_spec();
    let pre_vals = pre_map.vals_spec();
    assert(post_map.vals_spec() =~= swap_removed(pre_vals, j));
    assert(post_map.keys_spec().len() == post_map.vals_spec().len());
    assert forall|k: int| 0 <= k < post_map.keys_spec().len() implies
        #[trigger] post_map.keys_spec()[k] == post_map.vals_spec()[k].id
    by {
        post_map.lemma_map_view_at(k);
        let key_k = post_map.keys_spec()[k];
        assert(post_map.map_view()[key_k] == post_map.vals_spec()[k]);
        assert(key_k != fl.id);
        assert(pre_map.map_view().dom().contains(key_k));
        assert(pre_map.map_view()[key_k] == post_map.vals_spec()[k]);
        let w = choose|w: int| 0 <= w < pre_keys.len() && pre_keys[w] == key_k;
        pre_map.lemma_map_view_at(w);
        assert(pre_vals[w] == pre_map.map_view()[key_k]);
        assert(pre_vals[w].id == key_k);
        assert(post_map.vals_spec()[k].id == pre_vals[w].id);
    };
    lemma_flight_index_remove(
        pre_vals,
        post_map.vals_spec(),
        pre_all,
        post_all,
        pre_ext,
        post_ext,
        j,
    );
}

/// Preserves [`spec_flight_index_wf`] when flight metadata (such as `released`) changes while
/// every flight keeps its `id`, `from` page, and `external` bit.
pub(super) proof fn lemma_flight_index_same_sources(
    pre_flights: Seq<Flight>,
    post_flights: Seq<Flight>,
    all: Map<(u32, u64, u64), u64>,
    ext: Map<(u32, u64, u64), u8>,
)
    requires
        spec_flight_index_wf(pre_flights, all, ext),
        post_flights.len() == pre_flights.len(),
        forall|i: int| 0 <= i < pre_flights.len() ==> (
            (#[trigger] post_flights[i]).id == pre_flights[i].id
            && post_flights[i].from == pre_flights[i].from
            && post_flights[i].external == pre_flights[i].external
        ),
    ensures
        spec_flight_index_wf(post_flights, all, ext),
{
    reveal(spec_flight_index_wf);
    assert forall|k: (u32, u64, u64)| #[trigger] all.dom().contains(k) <==> (
        exists|j: int| 0 <= j < post_flights.len() && spec_page_key((#[trigger] post_flights[j]).from) == k
    ) by {
        if all.dom().contains(k) {
            let j = choose|j: int| 0 <= j < pre_flights.len() && spec_page_key((#[trigger] pre_flights[j]).from) == k;
            assert(post_flights[j].from == pre_flights[j].from);
        }
        if exists|j: int| 0 <= j < post_flights.len() && spec_page_key((#[trigger] post_flights[j]).from) == k {
            let j = choose|j: int| 0 <= j < post_flights.len() && spec_page_key((#[trigger] post_flights[j]).from) == k;
            assert(pre_flights[j].from == post_flights[j].from);
        }
    };
    assert forall|j: int| 0 <= j < post_flights.len() implies
        all[spec_page_key((#[trigger] post_flights[j]).from)] == post_flights[j].id
    by {
        assert(post_flights[j].from == pre_flights[j].from && post_flights[j].id == pre_flights[j].id);
    };
    assert forall|k: (u32, u64, u64)| #[trigger] ext.dom().contains(k) <==> (
        exists|j: int| 0 <= j < post_flights.len() && (#[trigger] post_flights[j]).external && spec_page_key(post_flights[j].from) == k
    ) by {
        if ext.dom().contains(k) {
            let j = choose|j: int| 0 <= j < pre_flights.len() && (#[trigger] pre_flights[j]).external && spec_page_key(pre_flights[j].from) == k;
            assert(post_flights[j].from == pre_flights[j].from && post_flights[j].external == pre_flights[j].external);
        }
        if exists|j: int| 0 <= j < post_flights.len() && (#[trigger] post_flights[j]).external && spec_page_key(post_flights[j].from) == k {
            let j = choose|j: int| 0 <= j < post_flights.len() && (#[trigger] post_flights[j]).external && spec_page_key(post_flights[j].from) == k;
            assert(pre_flights[j].from == post_flights[j].from && pre_flights[j].external == post_flights[j].external);
        }
    };
}

/// A demand slice whose `spec_demands_page_count(ds, k) == 0` contains no demand referencing `k`.
pub(super) proof fn lemma_demands_page_count_zero(
    ds: Seq<(BlockId, Demand)>,
    k: (u32, u64, u64),
    i: int,
)
    requires
        spec_demands_page_count(ds, k) == 0,
        0 <= i < ds.len(),
    ensures
        match ds[i].1.copy_of {
            Some(Location::Page(p)) => spec_page_key(p) != k,
            _ => true,
        },
    decreases ds.len(),
{
    if i == ds.len() - 1 {
        assert(ds.last() == ds[i]);
    } else {
        assert(ds.drop_last()[i] == ds[i]);
        lemma_demands_page_count_zero(ds.drop_last(), k, i);
    }
}

/// A batch queue whose `spec_batches_page_count(bs, k) == 0` has count 0 in every batch.
pub(super) proof fn lemma_batches_page_count_zero(
    bs: Seq<Vec<(BlockId, Demand)>>,
    k: (u32, u64, u64),
    b: int,
)
    requires
        spec_batches_page_count(bs, k) == 0,
        0 <= b < bs.len(),
    ensures
        spec_demands_page_count(bs[b]@, k) == 0,
    decreases bs.len(),
{
    if b > 0 {
        assert(bs.subrange(1, bs.len() as int)[b - 1] == bs[b]);
        lemma_batches_page_count_zero(bs.subrange(1, bs.len() as int), k, b - 1);
    }
}

/// Every name of `pre` is a name of `post`.
pub open spec fn names_kept(pre: Map<BlockId, Vec<QueueId>>, post: Map<BlockId, Vec<QueueId>>) -> bool {
    forall|b: BlockId, q: QueueId| #[trigger] names_has(pre, b, q) ==> names_has(post, b, q)
}

/// Some live range of `v` is a page of `b`.
pub open spec fn live_block(v: ArenasView, b: BlockId) -> bool {
    exists|a: int, k: int|
        #![trigger v.arenas[a].held[k]]
        0 <= a < v.arenas.len() && 0 <= k < v.arenas[a].held.len() && v.arenas[a].held[k].hold == Hold::Live(b)
}

/// The stamp `s` is reached in the table of sequences `table`.
pub open spec fn reached(s: Stamp, table: Seq<Stamp>) -> bool {
    s.2 == 0 || exists|i: int|
        0 <= i < table.len() && (#[trigger] table[i]).0 == s.0 && table[i].1 == s.1 && table[i].2 >= s.2
}

/// Every stamp of `readers` is reached in `table`.
pub open spec fn all_reached(readers: Seq<Stamp>, table: Seq<Stamp>) -> bool {
    forall|k: int| 0 <= k < readers.len() ==> reached(#[trigger] readers[k], table)
}

/// `post` is the table `pre` with the group `(client, group)` raised to `seq`: a stamp is reached
/// in `post` exactly when it is in `pre`, or it is of that group and at most `seq`.
pub open spec fn raised(pre: Seq<Stamp>, post: Seq<Stamp>, client: ClientId, group: GroupId, seq: u64) -> bool {
    forall|s: Stamp| reached(s, post) <==> (reached(s, pre) || (s.0 == client && s.1 == group && s.2 <= seq))
}

/// The retirement `r` waits for exactly `readers`.
pub open spec fn retired_with(v: ArenasView, r: u64, readers: Seq<Stamp>) -> bool {
    exists|i: int| 0 <= i < v.retirements.len() && (#[trigger] v.retirements[i]).id == r && v.retirements[i].readers@ == readers
}

/// The retirement `r` waits for exactly `readers` and records previous mover `mover`.
pub open spec fn retired_with_mover(v: ArenasView, r: u64, readers: Seq<Stamp>, mover: Option<QueueId>) -> bool {
    exists|i: int|
        0 <= i < v.retirements.len()
            && (#[trigger] v.retirements[i]).id == r
            && v.retirements[i].readers@ == readers
            && v.retirements[i].mover == mover
}

/// The mover recorded for a successful move's retirement, `None` for a failed-move release.
pub open spec fn finish_mover(f: Finished, fl: Flight) -> Option<QueueId> {
    if f.spec_ok() { Some(fl.owner) } else { None }
}

/// A `Deallocate` queued by the step notifies foreign previous mover `m` about `p` strictly
/// before any lessee-targeted `Deallocate` (`mover == None`) queued by the step.
pub open spec fn mover_notified_before_reuse(pre: ArenasView, post: ArenasView, p: Page, m: QueueId) -> bool {
    exists|k: int|
        pre.outputs.len() <= k < post.outputs.len()
            && match #[trigger] post.outputs[k] {
                Output::Deallocate(d) => d.spec_mover() == Some(m) && d.spec_pages().contains(p),
                _ => false,
            }
            && forall|l: int|
                pre.outputs.len() <= l < k ==> match #[trigger] post.outputs[l] {
                    Output::Deallocate(dl) => dl.spec_mover() is Some,
                    _ => false,
                }
}

/// Every stamp the retirement `r` waits for is reached in `table`.
pub open spec fn readers_ended(v: ArenasView, r: u64, table: Seq<Stamp>) -> bool {
    exists|i: int|
        0 <= i < v.retirements.len() && (#[trigger] v.retirements[i]).id == r && all_reached(v.retirements[i].readers@, table)
}

/// The page is the source of a move in flight.
pub open spec fn moving_from(v: ArenasView, p: Page) -> bool {
    exists|j: int| 0 <= j < v.flights.len() && (#[trigger] v.flights[j]).from == p
}

/// The stamps a move's source and destination wait for once it ends: its readers, and those of a
/// release of its block while it moved.
pub open spec fn finish_readers(f: Finished, fl: Flight) -> Seq<Stamp> {
    match fl.released {
        Some(rs) => f.spec_after() + rs@,
        None => f.spec_after(),
    }
}

pub open spec fn question_below(q: Question, n: u64) -> bool {
    match q {
        Question::Allocate { id, .. } => id < n,
        Question::Migrate { id, .. } => id < n,
        Question::Publish { id, .. } => id < n,
        _ => true,
    }
}

pub open spec fn is_publish_question(q: Question) -> bool {
    match q {
        Question::Publish { .. } => true,
        _ => false,
    }
}

pub open spec fn is_idle(q: Question) -> bool {
    match q {
        Question::Idle => true,
        _ => false,
    }
}

pub open spec fn is_answered(input: Input) -> bool {
    match input {
        Input::Answered(_) => true,
        _ => false,
    }
}

pub open spec fn is_migrated(input: Input) -> bool {
    match input {
        Input::Migrated(_) => true,
        _ => false,
    }
}

pub open spec fn is_repoint(input: Input) -> bool {
    match input {
        Input::Repoint { .. } => true,
        _ => false,
    }
}

/// Whether flight `fl` holds a freshly allocated `Hold::Moving` destination range in this
/// ledger's arenas (copying moves to a page, excluding zero-copy `repoint` flights).
pub open spec fn has_moving_dst(fl: Flight) -> bool {
    !fl.repoint && is_page(fl.to)
}

pub open spec fn is_advance(input: Input) -> bool {
    match input {
        Input::Advance { .. } => true,
        _ => false,
    }
}

pub open spec fn is_lease(input: Input) -> bool {
    match input {
        Input::Lease { .. } => true,
        _ => false,
    }
}

/// I1 of every arena, and arenas of one owner under distinct numbers.
pub open spec fn spec_arenas_wf(v: ArenasView) -> bool {
    &&& forall|a: int| 0 <= a < v.arenas.len() ==> {
        &&& arena_wf((#[trigger] v.arenas[a]).held, v.arenas[a].bytes)
    }
    &&& forall|a: int, b: int|
        #![trigger v.arenas[a], v.arenas[b]]
        0 <= a < v.arenas.len() && 0 <= b < v.arenas.len() && a != b ==> v.arenas[a].index != v.arenas[b].index
}

/// Numbers are issued once: every question, move and retirement has its own.
pub open spec fn spec_ids_wf(v: ArenasView) -> bool {
    &&& forall|i: int| 0 <= i < v.retirements.len() ==> (#[trigger] v.retirements[i]).id < v.next_id
    &&& forall|j: int| 0 <= j < v.flights.len() ==> (#[trigger] v.flights[j]).id < v.next_id
    &&& forall|i: int, k: int|
        #![trigger v.retirements[i], v.retirements[k]]
        0 <= i < v.retirements.len() && 0 <= k < v.retirements.len() && i != k ==> v.retirements[i].id != v.retirements[k].id
    &&& forall|j: int, k: int|
        #![trigger v.flights[j], v.flights[k]]
        0 <= j < v.flights.len() && 0 <= k < v.flights.len() && j != k ==> v.flights[j].id != v.flights[k].id
            && v.flights[j].from != v.flights[k].from
    &&& forall|i: int, j: int|
        #![trigger v.retirements[i], v.flights[j]]
        0 <= i < v.retirements.len() && 0 <= j < v.flights.len() ==> v.retirements[i].id != v.flights[j].id
    &&& question_below(v.question, v.next_id)
}

/// No arena of `v` has index `index`.
pub open spec fn external_arena(v: ArenasView, index: u32) -> bool {
    forall|a: int| 0 <= a < v.arenas.len() ==> (#[trigger] v.arenas[a]).index != index
}

/// A move's source is its block's live page (or lies outside this ledger's arenas for an external
/// cross-ledger publish), and its destination in an arena is held for it (unless it is a zero-copy
/// repoint targeting an already-resident shared page).
pub open spec fn spec_flights_wf(v: ArenasView) -> bool {
    forall|j: int| 0 <= j < v.flights.len() ==> {
        &&& (!v.flights[j].external ==> holds(v, (#[trigger] v.flights[j]).from, Hold::Live(v.flights[j].block)))
        &&& (v.flights[j].external ==> external_arena(v, v.flights[j].from.arena) && !v.flights[j].repoint)
        &&& match v.flights[j].to {
            Location::Page(q) => v.flights[j].repoint || holds(v, q, Hold::Moving { move_id: v.flights[j].id }),
            Location::Tier(_) => !v.flights[j].external && !v.flights[j].repoint,
        }
    }
}

/// A retired range waits for a retirement that exists, and a moving range is the destination of
/// a move in flight: neither is held for ever.
pub open spec fn spec_holds_wf(v: ArenasView) -> bool {
    forall|a: int, k: int|
        #![trigger v.arenas[a].held[k]]
        0 <= a < v.arenas.len() && 0 <= k < v.arenas[a].held.len() ==> match v.arenas[a].held[k].hold {
            Hold::Retired { retirement } => exists|i: int|
                0 <= i < v.retirements.len() && (#[trigger] v.retirements[i]).id == retirement,
            Hold::Moving { move_id } => exists|j: int|
                0 <= j < v.flights.len() && (#[trigger] v.flights[j]).id == move_id
                    && !v.flights[j].repoint
                    && v.flights[j].to == Location::Page(page_of(v.arenas[a].index, v.arenas[a].held[k])),
            Hold::Live(_) => true,
        }
}

/// The ledger's invariant over its abstraction.
pub open spec fn spec_inv(v: ArenasView) -> bool {
    &&& spec_arenas_wf(v)
    &&& spec_ids_wf(v)
    &&& spec_flights_wf(v)
    &&& spec_holds_wf(v)
    &&& (is_idle(v.question) ==> v.pending.len() == 0 && v.pending_publishes.len() == 0)
}

// ---------------------------------------------------------------------------------------------
// The step relation
// ---------------------------------------------------------------------------------------------

/// The retirements a step keeps and adds: a retirement goes only on an `Advance` that reaches
/// its readers, and a new one has a new number, or the number of the move whose end makes it.
pub open spec fn spec_records(pre: ArenasView, post: ArenasView, input: Input) -> bool {
    &&& forall|i: int| 0 <= i < pre.retirements.len() ==> {
        ||| post.retirements.contains(#[trigger] pre.retirements[i])
        ||| (is_advance(input) && all_reached(pre.retirements[i].readers@, post.completed))
    }
    &&& forall|k: int| 0 <= k < post.retirements.len() ==> {
        ||| pre.retirements.contains(#[trigger] post.retirements[k])
        ||| post.retirements[k].id >= pre.next_id
        ||| match input {
            Input::Finished(f) => post.retirements[k].id == f.spec_id(),
            _ => false,
        }
    }
}

/// A release of its block while it moves marks a move; the move otherwise stays as it was.
pub open spec fn marked(f0: Flight, f1: Flight, block: BlockId, pages: Seq<Page>, after: Seq<Stamp>) -> bool {
    &&& f1.id == f0.id
    &&& f1.block == f0.block
    &&& f0.block == block
    &&& f1.from == f0.from
    &&& f1.to == f0.to
    &&& f1.align == f0.align
    &&& f1.owner == f0.owner
    &&& f1.external == f0.external
    &&& f1.repoint == f0.repoint
    &&& f0.released.is_none()
    &&& match f1.released {
        Some(rs) => rs@ == after,
        None => false,
    }
    &&& pages.contains(f0.from)
}

/// The moves a step keeps, adds, ends and marks.
pub open spec fn spec_flights(pre: ArenasView, post: ArenasView, input: Input) -> bool {
    match input {
        Input::Migrated(_) => {
            &&& forall|i: int| 0 <= i < pre.flights.len() ==> post.flights.contains(#[trigger] pre.flights[i])
            &&& forall|k: int| 0 <= k < post.flights.len() ==> pre.flights.contains(#[trigger] post.flights[k]) || (
            post.flights[k].id >= pre.next_id && post.flights[k].released.is_none()
                && !fixed(pre, post.flights[k].block)
                && !page_pinned(pre, post.flights[k].from)
                && post.flights[k].owner == pre.lessee)
        },
        Input::Answered(_) if is_publish_question(pre.question) => {
            &&& forall|i: int| 0 <= i < pre.flights.len() ==> post.flights.contains(#[trigger] pre.flights[i])
            &&& forall|k: int| 0 <= k < post.flights.len() ==> pre.flights.contains(#[trigger] post.flights[k]) || (
            post.flights[k].id >= pre.next_id && post.flights[k].released.is_none()
                && !fixed(pre, post.flights[k].block)
                && !page_pinned(pre, post.flights[k].from)
                && post.flights[k].owner == pre.lessee)
        },
        Input::Repoint { .. } => {
            &&& forall|i: int| 0 <= i < pre.flights.len() ==> post.flights.contains(#[trigger] pre.flights[i])
            &&& forall|k: int| 0 <= k < post.flights.len() ==> pre.flights.contains(#[trigger] post.flights[k]) || (
            post.flights[k].id >= pre.next_id && post.flights[k].released.is_none()
                && post.flights[k].repoint && !post.flights[k].external
                && !fixed(pre, post.flights[k].block)
                && !page_pinned(pre, post.flights[k].from)
                && post.flights[k].owner == pre.lessee)
        },
        Input::Finished(f) => {
            &&& forall|k: int| 0 <= k < post.flights.len() ==> pre.flights.contains(#[trigger] post.flights[k])
                && post.flights[k].id != f.spec_id()
            &&& forall|i: int| 0 <= i < pre.flights.len() && (#[trigger] pre.flights[i]).id != f.spec_id()
                ==> post.flights.contains(pre.flights[i])
        },
        Input::Release { block, pages, after } => {
            &&& post.flights.len() == pre.flights.len()
            &&& forall|i: int| 0 <= i < pre.flights.len() ==> #[trigger] post.flights[i] == pre.flights[i] || marked(
                pre.flights[i],
                post.flights[i],
                block,
                pages@,
                after@,
            )
        },
        _ => post.flights == pre.flights,
    }
}

/// The names after a step of queue pair `queue`: every name is kept, and a step of a session that
/// does not hold the lease names the blocks it asks pages for, since `queue`'s tables name them
/// and the lessee's workers repoint none of them at a move's end; nothing else is named. Opaque:
/// only a step's proof reveals it, so the proofs of the other inputs do not instantiate its
/// quantifiers.
#[verifier::opaque]
pub open spec fn step_named(pre: ArenasView, post: ArenasView, stamp: Stamp, queue: QueueId, demands: Seq<(BlockId, Demand)>) -> bool {
    &&& names_kept(pre.names, post.names)
    &&& stamp.0 != pre.lessee.0 ==> forall|i: int| 0 <= i < demands.len() ==> named(post, #[trigger] demands[i].0, queue)
    &&& forall|b: BlockId, q: QueueId| #[trigger] named(post, b, q) ==> named(pre, b, q) || (q == queue && stamp.0 != pre.lessee.0
        && exists|i: int| 0 <= i < demands.len() && (#[trigger] demands[i]).0 == b)
}

/// The names after a pin of `block` by queue pair `queue`: every name is kept, and a queue pair
/// that does not hold the lease names the block; nothing else is named.
#[verifier::opaque]
pub open spec fn pin_named(pre: ArenasView, post: ArenasView, queue: QueueId, block: BlockId) -> bool {
    &&& names_kept(pre.names, post.names)
    &&& queue != pre.lessee ==> named(post, block, queue)
    &&& forall|b: BlockId, q: QueueId| #[trigger] named(post, b, q) ==> named(pre, b, q) || (b == block && q == queue
        && queue != pre.lessee)
}

/// Per-page publish pins after `PinPages { block, pages }`: every previously pinned page stays
/// pinned, every live page of `block` in `pages` becomes pinned, and no other page is pinned.
#[verifier::opaque]
pub open spec fn pin_pages_updated(pre: ArenasView, post: ArenasView, block: BlockId, pages: Seq<Page>) -> bool {
    &&& page_pins_wf(post.page_pins)
    &&& forall|p: Page|
        #[trigger] page_pinned(post, p) <==> (
            page_pinned(pre, p) || (pages.contains(p) && holds(pre, p, Hold::Live(block)))
        )
}

/// Per-page publish pins after `UnpinPages { pages }`: every page outside `pages` keeps its pin
/// state unchanged, and every page in `pages` drops its publish bit while retaining any active
/// copy-write pins.
#[verifier::opaque]
pub open spec fn unpin_pages_updated(pre: ArenasView, post: ArenasView, pages: Seq<Page>) -> bool {
    &&& page_pins_wf(post.page_pins)
    &&& forall|p: Page|
        #[trigger] page_pinned(post, p) <==> (
            if pages.contains(p) {
                pre.page_pins.dom().contains(spec_page_key(p)) && pre.page_pins[spec_page_key(p)].writes > 0
            } else {
                page_pinned(pre, p)
            }
        )
}

/// Per-page copy-write pins after `PinWrite { block, pages }`: every previously pinned page stays
/// pinned, every live page of `block` in `pages` becomes pinned, and no other page is pinned.
#[verifier::opaque]
pub open spec fn pin_write_updated(pre: ArenasView, post: ArenasView, block: BlockId, pages: Seq<Page>) -> bool {
    &&& page_pins_wf(post.page_pins)
    &&& forall|p: Page|
        #[trigger] page_pinned(post, p) <==> (
            page_pinned(pre, p) || (pages.contains(p) && holds(pre, p, Hold::Live(block)))
        )
}

/// Per-page copy-write pins after `UnpinWrite { pages }`: every page outside `pages` keeps its pin
/// state unchanged, no unpinned page becomes pinned, and any page in `pages` with an active
/// publish pin remains pinned.
#[verifier::opaque]
pub open spec fn unpin_write_updated(pre: ArenasView, post: ArenasView, pages: Seq<Page>) -> bool {
    &&& page_pins_wf(post.page_pins)
    &&& forall|p: Page| #[trigger] page_pinned(post, p) ==> page_pinned(pre, p)
    &&& forall|p: Page| !pages.contains(p) ==> (#[trigger] page_pinned(post, p) == page_pinned(pre, p))
    &&& forall|p: Page|
        pre.page_pins.dom().contains(spec_page_key(p)) && pre.page_pins[spec_page_key(p)].publish
            ==> #[trigger] page_pinned(post, p)
}

/// The names after a lease passes from `pre.lessee`: every name is kept, and while the previous
/// lessee's session is open its tables name every block live now (and every block with a move in
/// flight), which it names from now on; nothing else is named.
#[verifier::opaque]
pub open spec fn lease_named(pre: ArenasView, post: ArenasView) -> bool {
    &&& names_kept(pre.names, post.names)
    &&& pre.lessee_open ==> forall|b: BlockId| #[trigger] live_block(pre, b) ==> named(post, b, pre.lessee)
    &&& pre.lessee_open ==> forall|j: int| 0 <= j < pre.flights.len() ==> named(post, (#[trigger] pre.flights[j]).block, pre.lessee)
    &&& forall|b: BlockId, q: QueueId| #[trigger] named(post, b, q) ==> named(pre, b, q) || (q == pre.lessee && pre.lessee_open
        && (live_block(pre, b) || exists|j: int| 0 <= j < pre.flights.len() && (#[trigger] pre.flights[j]).block == b))
}

/// The names after the session of `client` closed: exactly those of its queue pairs are gone
/// ([`survives_close`]).
#[verifier::opaque]
pub open spec fn close_named(pre: ArenasView, post: ArenasView, client: ClientId) -> bool {
    forall|b: BlockId, q: QueueId| #[trigger] named(post, b, q) <==> (named(pre, b, q) && survives_close(q, client))
}

/// What a step leaves as it was, or only lets grow.
pub open spec fn spec_frame(pre: ArenasView, post: ArenasView, input: Input) -> bool {
    &&& post.owner == pre.owner
    &&& post.tag == pre.tag
    &&& match input {
        Input::Lease { .. } => true,
        Input::Step { stamp, queue, demands } => post.lessee == pre.lessee && post.lessee_open == pre.lessee_open
            && step_named(pre, post, stamp, queue, demands@)
            && post.page_pins == pre.page_pins,
        Input::Pin { queue, block } => post.lessee == pre.lessee
            && post.lessee_open == pre.lessee_open && pin_named(pre, post, queue, block)
            && post.page_pins == pre.page_pins,
        Input::PinPages { block, pages } => post.lessee == pre.lessee
            && post.lessee_open == pre.lessee_open && post.names == pre.names
            && pin_pages_updated(pre, post, block, pages@),
        Input::UnpinPages { pages, .. } => post.lessee == pre.lessee
            && post.lessee_open == pre.lessee_open && post.names == pre.names
            && unpin_pages_updated(pre, post, pages@),
        Input::PinWrite { block, pages } => post.lessee == pre.lessee
            && post.lessee_open == pre.lessee_open && post.names == pre.names
            && pin_write_updated(pre, post, block, pages@),
        Input::UnpinWrite { pages, .. } => post.lessee == pre.lessee
            && post.lessee_open == pre.lessee_open && post.names == pre.names
            && unpin_write_updated(pre, post, pages@),
        Input::Close { client } => post.lessee == pre.lessee && post.lessee_open == (pre.lessee_open && client
            != pre.lessee.0) && close_named(pre, post, client)
            && post.page_pins == pre.page_pins,
        _ => post.lessee == pre.lessee && post.lessee_open == pre.lessee_open && post.names == pre.names
            && post.page_pins == pre.page_pins,
    }
    &&& post.arenas.len() == pre.arenas.len()
    &&& forall|a: int| 0 <= a < pre.arenas.len() ==> {
        &&& (#[trigger] post.arenas[a]).index == pre.arenas[a].index
        &&& post.arenas[a].medium == pre.arenas[a].medium
        &&& (post.arenas[a].bytes == pre.arenas[a].bytes || resizes(input, pre.arenas[a].index))
    }
    &&& super::seq_extends(pre.outputs, post.outputs)
    &&& pre.refusals <= post.refusals
    &&& pre.next_id <= post.next_id
    &&& match input {
        Input::Advance { client, group, completed } => raised(pre.completed, post.completed, client, group, completed),
        _ => post.completed == pre.completed,
    }
    &&& match input {
        Input::Step { stamp, .. } => raised(pre.writers, post.writers, stamp.0, stamp.1, stamp.2),
        _ => post.writers == pre.writers,
    }
    &&& spec_records(pre, post, input)
    &&& spec_flights(pre, post, input)
}

/// The holds a range may turn into, at its place, by `input`: a live page is retired by its
/// block's release (unless it is moving) or by the end of its move; a move's destination becomes
/// the block's page only when the move ends well (and its block is not released).
pub open spec fn turn(pre: ArenasView, post: ArenasView, input: Input, p: Page, from: Hold, to: Hold) -> bool {
    match input {
        Input::Release { block, pages, after } => {
            &&& from == Hold::Live(block)
            &&& pages@.contains(p)
            &&& !moving_from(pre, p)
            &&& match to {
                Hold::Retired { retirement } => retired_with(post, retirement, after@),
                _ => false,
            }
        },
        Input::Finished(f) => exists|j: int|
            0 <= j < pre.flights.len() && (#[trigger] pre.flights[j]).id == f.spec_id() && turn_by(
                post,
                f,
                pre.flights[j],
                p,
                from,
                to,
            ),
        _ => false,
    }
}

/// The holds the end `f` of the move `fl` turns its source and destination into.
pub open spec fn turn_by(post: ArenasView, f: Finished, fl: Flight, p: Page, from: Hold, to: Hold) -> bool {
    let retired = to == Hold::Retired { retirement: fl.id } && retired_with(post, fl.id, finish_readers(f, fl));
    ||| (fl.from == p && from == Hold::Live(fl.block) && (f.spec_ok() || fl.released.is_some()) && retired)
    ||| (!fl.repoint && fl.to == Location::Page(p) && from == Hold::Moving { move_id: fl.id } && f.spec_ok()
        && fl.released.is_none() && to == Hold::Live(fl.block))
    ||| (!fl.repoint && fl.to == Location::Page(p) && from == Hold::Moving { move_id: fl.id } && f.spec_ok()
        && fl.released.is_some() && retired)
}

/// I2 and I3: a retired range returns only on an `Advance` that reaches its readers; a move's
/// destination returns only when the move fails.
pub open spec fn freed_ok(pre: ArenasView, post: ArenasView, input: Input, from: Hold) -> bool {
    match input {
        Input::Advance { .. } => match from {
            Hold::Retired { retirement } => readers_ended(pre, retirement, post.completed),
            _ => false,
        },
        Input::Finished(f) => !f.spec_ok() && from == Hold::Moving { move_id: f.spec_id() },
        _ => false,
    }
}

/// A `Deallocate` the step queued names the page.
pub open spec fn deallocated(pre: ArenasView, post: ArenasView, p: Page) -> bool {
    exists|k: int|
        pre.outputs.len() <= k < post.outputs.len() && match #[trigger] post.outputs[k] {
            Output::Deallocate(d) => d.spec_pages().contains(p),
            _ => false,
        }
}

/// What became of one range `e` the arena at position `a` held before the step: it is held as it
/// was, or its hold turned as `turn` allows, or its bytes are free, as `freed_ok` allows, and a
/// `Deallocate` names it.
pub open spec fn kept_one(pre: ArenasView, post: ArenasView, input: Input, a: int, e: Held) -> bool {
    let held = post.arenas[a].held;
    let p = page_of(pre.arenas[a].index, e);
    ||| held.contains(e)
    ||| exists|k: int|
        0 <= k < held.len() && (#[trigger] held[k]).offset == e.offset && held[k].bytes == e.bytes
            && held[k].align == e.align && held[k].hold != e.hold && turn(pre, post, input, p, e.hold, held[k].hold)
    ||| (free_in(held, e.offset as int, e.bytes as int) && freed_ok(pre, post, input, e.hold) && deallocated(
        pre,
        post,
        p,
    ))
}

pub open spec fn spec_kept(pre: ArenasView, post: ArenasView, input: Input) -> bool {
    forall|a: int, i: int|
        #![trigger pre.arenas[a].held[i]]
        0 <= a < pre.arenas.len() && 0 <= i < pre.arenas[a].held.len() ==> kept_one(pre, post, input, a, pre.arenas[a].held[i])
}

/// Some range of `s` starts at `offset`.
pub open spec fn starts_in(s: Seq<Held>, offset: u64) -> bool {
    exists|i: int| 0 <= i < s.len() && (#[trigger] s[i]).offset == offset
}

/// A range the step placed: in bytes no range held before the step meets (so bytes a page left
/// are reused only once its readers ended), as the open question's answer: a live page of an
/// asked demand, or the destination of a new move.
pub open spec fn fresh_one(pre: ArenasView, post: ArenasView, input: Input, a: int, x: Held) -> bool {
    &&& free_in(pre.arenas[a].held, x.offset as int, x.bytes as int)
    &&& match x.hold {
        Hold::Live(b) => match input {
            Input::Answered(ans) => match pre.question {
                Question::Allocate { id, demands, .. } => id == ans.spec_id() && exists|d: int|
                    0 <= d < demands@.len() && (#[trigger] demands@[d]).0 == b && demands@[d].1.arena
                        == pre.arenas[a].index && demands@[d].1.bytes == x.bytes && demands@[d].1.align == x.align,
                _ => false,
            },
            _ => false,
        },
        Hold::Moving { move_id } => match input {
            Input::Migrated(mig) => match pre.question {
                Question::Migrate { id, .. } => id == mig.spec_id() && move_id >= pre.next_id && exists|j: int|
                    0 <= j < post.flights.len() && (#[trigger] post.flights[j]).id == move_id && post.flights[j].to
                        == Location::Page(page_of(pre.arenas[a].index, x)),
                _ => false,
            },
            Input::Answered(ans) => match pre.question {
                Question::Publish { id, .. } => id == ans.spec_id() && move_id >= pre.next_id && exists|j: int|
                    0 <= j < post.flights.len() && (#[trigger] post.flights[j]).id == move_id && post.flights[j].to
                        == Location::Page(page_of(pre.arenas[a].index, x)),
                _ => false,
            },
            _ => false,
        },
        Hold::Retired { .. } => false,
    }
}

pub open spec fn spec_fresh(pre: ArenasView, post: ArenasView, input: Input) -> bool {
    forall|a: int, k: int|
        #![trigger post.arenas[a].held[k]]
        0 <= a < post.arenas.len() && 0 <= k < post.arenas[a].held.len() && !starts_in(
            pre.arenas[a].held,
            post.arenas[a].held[k].offset,
        ) ==> fresh_one(pre, post, input, a, post.arenas[a].held[k])
}

/// What one output the step queued states of the ledger after it.
pub open spec fn emitted_one(pre: ArenasView, post: ArenasView, input: Input, o: Output) -> bool {
    match o {
        Output::Allocate(q) => pre.next_id <= q.spec_id() < post.next_id && q.spec_ledger() == (post.owner, post.tag)
            && match post.question {
            Question::Allocate { id, demands, .. } | Question::Publish { id, demands } =>
                id == q.spec_id() && demands@ == q.spec_demands(),
            _ => false,
        },
        Output::Migrate(q) => pre.next_id <= q.spec_id() < post.next_id && q.spec_ledger() == (post.owner, post.tag)
            && match post.question {
            Question::Migrate { id, unplaced, .. } => id == q.spec_id() && unplaced@ == q.spec_unplaced(),
            _ => false,
        },
        Output::Place(pl) => is_answered(input) && forall|j: int|
            0 <= j < pl.spec_pages().len() ==> holds(post, #[trigger] pl.spec_pages()[j], Hold::Live(pl.spec_block())),
        Output::Move(m) => {
            &&& (is_migrated(input) || is_answered(input) || is_repoint(input))
            &&& pre.next_id <= m.spec_id()
            &&& m.spec_ledger() == (post.owner, post.tag)
            &&& m.spec_after() == post.writers
            &&& exists|j: int|
                0 <= j < post.flights.len() && (#[trigger] post.flights[j]).id == m.spec_id() && post.flights[j].block
                    == m.spec_block() && post.flights[j].from == m.spec_page() && post.flights[j].to == m.spec_to()
                    && post.flights[j].released.is_none()
                    && post.flights[j].repoint == m.spec_repoint()
                    && (!post.flights[j].external ==> holds(post, m.spec_page(), Hold::Live(m.spec_block())))
            &&& (!m.spec_repoint() ==> match m.spec_to() {
                Location::Page(q) => holds(post, q, Hold::Moving { move_id: m.spec_id() }),
                Location::Tier(_) => true,
            })
        },
        Output::Repointed(r) => match input {
            Input::Finished(f) => f.spec_ok() && exists|j: int|
                0 <= j < pre.flights.len() && (#[trigger] pre.flights[j]).id == f.spec_id()
                    && !pre.flights[j].repoint
                    && pre.flights[j].released.is_none() && pre.flights[j].block == r.spec_block()
                    && pre.flights[j].from == r.spec_from() && pre.flights[j].to == r.spec_to(),
            _ => false,
        },
        Output::ExternalEnded(e) => match input {
            Input::Finished(f) => exists|j: int|
                0 <= j < pre.flights.len() && (#[trigger] pre.flights[j]).id == f.spec_id()
                    && pre.flights[j].external
                    && (!f.spec_ok() || pre.flights[j].released.is_some())
                    && pre.flights[j].block == e.spec_block()
                    && pre.flights[j].from == e.spec_from()
                    && e.spec_released() == pre.flights[j].released.is_some(),
            _ => false,
        },
        Output::Deallocate(d) => forall|j: int|
            0 <= j < d.spec_pages().len() ==> free_page(post, #[trigger] d.spec_pages()[j]) && (is_answered(input)
                || !free_page(pre, d.spec_pages()[j])),
        Output::Fixed(f) => f.spec_owner() == post.lessee && forall|j: int|
            0 <= j < f.spec_pages().len() ==> stated_fixity(post, #[trigger] f.spec_pages()[j], f.spec_fixed()),
        Output::Shortage(_) => post.next_id == u64::MAX || is_lease(input) || match input {
            Input::Answered(ans) => match pre.question {
                Question::Allocate { id, second, .. } => id == ans.spec_id() && second,
                _ => false,
            },
            _ => false,
        },
        Output::Unpublished(_) => is_answered(input) || is_lease(input),
        Output::Refused(r) => r.spec_count() > 0,
    }
}

pub open spec fn spec_emitted(pre: ArenasView, post: ArenasView, input: Input) -> bool {
    forall|k: int| pre.outputs.len() <= k < post.outputs.len() ==> emitted_one(pre, post, input, #[trigger] post.outputs[k])
}

/// I3 at a move's end: the source is retired under its readers when the move ended well (or its
/// block was released), and is the block's page otherwise; the destination is the block's page
/// when the move ended well (unreleased), is free when it failed.
pub open spec fn end_ok(post: ArenasView, f: Finished, fl: Flight) -> bool {
    let readers = finish_readers(f, fl);
    let mover = finish_mover(f, fl);
    &&& forall|k: int| 0 <= k < post.flights.len() ==> (#[trigger] post.flights[k]).id != fl.id
    &&& if !fl.external {
        if f.spec_ok() || fl.released.is_some() {
            holds(post, fl.from, Hold::Retired { retirement: fl.id }) && retired_with_mover(post, fl.id, readers, mover)
        } else {
            holds(post, fl.from, Hold::Live(fl.block))
        }
    } else {
        (f.spec_ok() || fl.released.is_some()) ==> retired_with_mover(post, fl.id, readers, mover)
    }
    &&& if !fl.repoint {
        match fl.to {
            Location::Page(q) => if !f.spec_ok() {
                free_page(post, q)
            } else if fl.released.is_none() {
                holds(post, q, Hold::Live(fl.block))
            } else {
                holds(post, q, Hold::Retired { retirement: fl.id }) && retired_with_mover(post, fl.id, readers, mover)
            },
            Location::Tier(_) => true,
        }
    } else {
        true
    }
}

pub open spec fn spec_ends(pre: ArenasView, post: ArenasView, input: Input) -> bool {
    match input {
        Input::Finished(f) => forall|j: int|
            0 <= j < pre.flights.len() && (#[trigger] pre.flights[j]).id == f.spec_id() ==> end_ok(post, f, pre.flights[j]),
        _ => true,
    }
}

/// I2's other half: an `Advance` frees every retired range whose readers it reached, and notifies
/// any foreign previous mover (`mover == Some(m)` with `m != pre.lessee`) strictly before the
/// current lessee's `Deallocate` can expose the page for reallocation (`NoStaleCarryReuse`).
pub open spec fn spec_frees(pre: ArenasView, post: ArenasView, input: Input) -> bool {
    match input {
        Input::Advance { .. } => {
            &&& forall|a: int, i: int|
                #![trigger pre.arenas[a].held[i]]
                0 <= a < pre.arenas.len() && 0 <= i < pre.arenas[a].held.len() ==> match pre.arenas[a].held[i].hold {
                    Hold::Retired { retirement } => readers_ended(pre, retirement, post.completed) ==> free_in(
                        post.arenas[a].held,
                        pre.arenas[a].held[i].offset as int,
                        pre.arenas[a].held[i].bytes as int,
                    ),
                    _ => true,
                }
            &&& forall|a: int, i: int, ri: int|
                #![trigger pre.arenas[a].held[i], pre.retirements[ri]]
                0 <= a < pre.arenas.len()
                    && 0 <= i < pre.arenas[a].held.len()
                    && 0 <= ri < pre.retirements.len()
                    && pre.arenas[a].held[i].hold == (Hold::Retired { retirement: pre.retirements[ri].id })
                    && all_reached(pre.retirements[ri].readers@, post.completed)
                    && pre.retirements[ri].mover is Some
                    && pre.retirements[ri].mover.unwrap() != pre.lessee
                    ==> mover_notified_before_reuse(
                        pre,
                        post,
                        page_of(pre.arenas[a].index, pre.arenas[a].held[i]),
                        pre.retirements[ri].mover.unwrap(),
                    )
        },
        _ => true,
    }
}

/// An offset that breaks I1 against what the arena held: the demand names no arena, or the page
/// would be empty, reach past the arena, sit off its alignment, or meet a held range.
pub open spec fn breaks(pre: ArenasView, d: (BlockId, Demand), offset: Option<u64>) -> bool {
    match offset {
        Some(o) => !exists|a: int| {
            &&& #[trigger] at_arena(pre, a, d.1.arena)
            &&& d.1.bytes > 0
            &&& within(Held { offset: o, bytes: d.1.bytes, align: d.1.align, hold: Hold::Live(d.0) }, pre.arenas[a].bytes)
            &&& free_in(pre.arenas[a].held, o as int, d.1.bytes as int)
        },
        None => false,
    }
}

/// An offset that breaks I1 is refused and counted: it costs room, never a page.
pub open spec fn spec_counts(pre: ArenasView, post: ArenasView, input: Input) -> bool {
    match input {
        Input::Answered(ans) => match pre.question {
            Question::Allocate { id, demands, .. } | Question::Publish { id, demands } => (id == ans.spec_id() && exists|i: int|
                0 <= i < demands@.len() && i < ans.spec_offsets().len() && breaks(pre, #[trigger] demands@[i], ans.spec_offsets()[i]))
                ==> (post.refusals > pre.refusals || pre.refusals == u64::MAX),
            _ => true,
        },
        _ => true,
    }
}

/// An answer or a report of nothing the ledger asked for.
pub open spec fn unasked(pre: ArenasView, input: Input) -> bool {
    match input {
        Input::Answered(ans) => match pre.question {
            Question::Allocate { id, .. } | Question::Publish { id, .. } => id != ans.spec_id(),
            _ => true,
        },
        Input::Migrated(mig) => match pre.question {
            Question::Migrate { id, .. } => id != mig.spec_id(),
            _ => true,
        },
        Input::Finished(f) => forall|j: int| 0 <= j < pre.flights.len() ==> (#[trigger] pre.flights[j]).id != f.spec_id(),
        _ => false,
    }
}

/// The ledger as it was, with one refusal counted and noticed.
pub open spec fn ignored(pre: ArenasView, post: ArenasView) -> bool {
    post == ArenasView { refusals: spec_inc(pre.refusals), outputs: pre.outputs.push(Output::spec_refused(1)), ..pre }
}

/// The input resizes the arena numbered `index`.
pub open spec fn resizes(input: Input, index: u32) -> bool {
    match input {
        Input::Resize { arena, .. } => arena == index,
        _ => false,
    }
}

/// No range of `s` reaches past `bytes`.
pub open spec fn within_end(s: Seq<Held>, bytes: u64) -> bool {
    forall|i: int| 0 <= i < s.len() ==> held_end(#[trigger] s[i]) <= bytes as int
}

/// A resize takes its bytes exactly when no range of its arena reaches past them, and changes
/// nothing else.
pub open spec fn spec_resized(pre: ArenasView, post: ArenasView, input: Input) -> bool {
    match input {
        Input::Resize { arena, bytes } => {
            &&& post == (ArenasView { arenas: post.arenas, ..pre })
            &&& post.arenas.len() == pre.arenas.len()
            &&& forall|a: int| 0 <= a < pre.arenas.len() ==> {
                &&& (#[trigger] post.arenas[a]).held == pre.arenas[a].held
                &&& post.arenas[a].bytes == if pre.arenas[a].index == arena && within_end(pre.arenas[a].held, bytes) {
                    bytes
                } else {
                    pre.arenas[a].bytes
                }
            }
        },
        _ => true,
    }
}

/// A lease to the queue pair that holds it changes nothing. A lease to another withdraws the
/// question open and the demands waiting (shortages are queued, naming them), so that an answer
/// of the previous lessee's allocator names no question open; the next question states every
/// place held; the previous lessee names every block live while its session is open
/// (`lease_named`), and the new lessee's session is open; only the fixity of live pages is
/// stated besides. No range, retirement or move changes.
pub open spec fn spec_leased(pre: ArenasView, post: ArenasView, input: Input) -> bool {
    match input {
        Input::Lease { lessee } => if lessee == pre.lessee {
            post == pre
        } else {
            &&& post == (ArenasView {
                lessee,
                names: post.names,
                lessee_open: true,
                question: Question::Idle,
                pending: Seq::empty(),
                pending_publishes: Seq::empty(),
                fresh: true,
                outputs: post.outputs,
                ..pre
            })
            &&& super::seq_extends(pre.outputs, post.outputs)
            &&& forall|k: int| pre.outputs.len() <= k < post.outputs.len() ==> match #[trigger] post.outputs[k] {
                Output::Shortage(_) => true,
                Output::Unpublished(_) => true,
                Output::Fixed(_) => true,
                _ => false,
            }
            &&& lease_named(pre, post)
        },
        _ => true,
    }
}

/// The close of a session changes its names and states the fixity of live pages, and nothing
/// else: no range, retirement, move or question changes.
pub open spec fn spec_closed(pre: ArenasView, post: ArenasView, input: Input) -> bool {
    match input {
        Input::Close { .. } => {
            &&& post == (ArenasView { names: post.names, lessee_open: post.lessee_open, outputs: post.outputs, ..pre })
            &&& super::seq_extends(pre.outputs, post.outputs)
            &&& forall|k: int| pre.outputs.len() <= k < post.outputs.len() ==> match #[trigger] post.outputs[k] {
                Output::Fixed(_) => true,
                _ => false,
            }
        },
        _ => true,
    }
}

/// An arena for which `input` is an `Answered` reply to the open `Allocate` or `Publish` question
/// that returned `None` (or omitted the offset) for at least one demand targeting `arena`.
pub open spec fn spec_arena_refused(pre: ArenasView, input: Input, arena: u32) -> bool {
    match input {
        Input::Answered(ans) => match pre.question {
            Question::Publish { id, demands } | Question::Allocate { id, demands, .. } => {
                id == ans.spec_id()
                    && exists|i: int|
                        0 <= i < demands@.len()
                            && (#[trigger] demands@[i]).1.arena == arena
                            && (i >= ans.spec_offsets().len() || ans.spec_offsets()[i] is None)
            },
            _ => false,
        },
        _ => false,
    }
}

/// Every demand in `batch` targets an arena refused by `(pre, input)`.
pub open spec fn spec_batch_all_refused(
    pre: ArenasView,
    input: Input,
    batch: Seq<(BlockId, Demand)>,
) -> bool {
    batch.len() > 0
        && forall|j: int| 0 <= j < batch.len() ==> spec_arena_refused(pre, input, (#[trigger] batch[j]).1.arena)
}

/// Publish backpressure invariant: after an `Answered` reply refuses room in an arena (and the
/// ledger is not entering `Question::Migrate` to compact room first), no queued publish batch whose
/// demands all target refused arenas may remain in `pending_publishes` or immediately open as
/// `Question::Publish`. Those doomed batches are drained to `Output::Unpublished` so the pool
/// cannot spin in a zero-progress `Output::Allocate` upcall storm.
pub open spec fn spec_publish_backpressure(pre: ArenasView, post: ArenasView, input: Input) -> bool {
    match input {
        Input::Answered(_) => !(post.question is Migrate) ==> (
            (match post.question {
                Question::Publish { demands, .. } => !spec_batch_all_refused(pre, input, demands@),
                _ => true,
            })
            && forall|p: int|
                0 <= p < post.pending_publishes.len()
                    ==> !spec_batch_all_refused(pre, input, (#[trigger] post.pending_publishes[p])@)
        ),
        _ => true,
    }
}

/// One step of the ledger for `input`, from `pre` to `post`.
pub open spec fn spec_take(pre: ArenasView, post: ArenasView, input: Input) -> bool {
    &&& spec_leased(pre, post, input)
    &&& spec_resized(pre, post, input)
    &&& spec_closed(pre, post, input)
    &&& spec_frame(pre, post, input)
    &&& spec_arenas_wf(post)
    &&& spec_kept(pre, post, input)
    &&& spec_fresh(pre, post, input)
    &&& spec_emitted(pre, post, input)
    &&& spec_ends(pre, post, input)
    &&& spec_frees(pre, post, input)
    &&& spec_counts(pre, post, input)
    &&& spec_publish_backpressure(pre, post, input)
    &&& (unasked(pre, input) ==> ignored(pre, post))
}

/// A `Lease` handoff while the previous lessee's session is open fixes every block with a move in
/// flight so the new lessee cannot start a competing move of its source or destination block.
pub proof fn lemma_lease_fixes_flights(pre: ArenasView, post: ArenasView, lessee: QueueId)
    requires
        spec_inv(pre),
        lessee != pre.lessee,
        pre.lessee_open,
        spec_take(pre, post, Input::Lease { lessee }),
    ensures
        forall|j: int| 0 <= j < post.flights.len() ==> {
            let fl = #[trigger] post.flights[j];
            named(post, fl.block, pre.lessee) && fixed(post, fl.block)
        },
{
    reveal(lease_named);
    assert(post.flights == pre.flights);
    assert(post.lessee == lessee);
    assert(lease_named(pre, post));
    assert forall|j: int| 0 <= j < post.flights.len() implies {
        let fl = #[trigger] post.flights[j];
        named(post, fl.block, pre.lessee) && fixed(post, fl.block)
    } by {
        let fl = pre.flights[j];
        assert(named(post, fl.block, pre.lessee));
        assert(pre.lessee != post.lessee);
    };
}

/// A step that keeps every arena's ranges and number keeps every range, places none, and states
/// the same holds.
pub(super) proof fn lemma_same_held(pre: ArenasView, post: ArenasView, input: Input)
    requires
        post.arenas.len() == pre.arenas.len(),
        forall|a: int| 0 <= a < pre.arenas.len() ==> (#[trigger] post.arenas[a]).held == pre.arenas[a].held
            && post.arenas[a].index == pre.arenas[a].index,
    ensures
        spec_kept(pre, post, input),
        spec_fresh(pre, post, input),
        forall|p: Page, h: Hold| holds(pre, p, h) <==> #[trigger] holds(post, p, h),
{
    assert forall|a: int, i: int|
        #![trigger pre.arenas[a].held[i]]
        0 <= a < pre.arenas.len() && 0 <= i < pre.arenas[a].held.len() implies kept_one(
        pre,
        post,
        input,
        a,
        pre.arenas[a].held[i],
    ) by {
        assert(post.arenas[a].held[i] == pre.arenas[a].held[i]);
        assert(post.arenas[a].held.contains(pre.arenas[a].held[i]));
    };
    assert forall|a: int, k: int|
        #![trigger post.arenas[a].held[k]]
        0 <= a < post.arenas.len() && 0 <= k < post.arenas[a].held.len() implies starts_in(
        pre.arenas[a].held,
        post.arenas[a].held[k].offset,
    ) by {
        assert(pre.arenas[a].held[k].offset == post.arenas[a].held[k].offset);
    };
    assert forall|p: Page, h: Hold| holds(pre, p, h) <==> #[trigger] holds(post, p, h) by {
        if holds(pre, p, h) {
            let (a, k) = choose|a: int, k: int|
                #![trigger pre.arenas[a].held[k]]
                at_arena(pre, a, p.arena) && 0 <= k < pre.arenas[a].held.len() && pre.arenas[a].held[k].offset == p.offset
                    && pre.arenas[a].held[k].bytes == p.bytes && pre.arenas[a].held[k].hold == h;
            assert(post.arenas[a].held[k] == pre.arenas[a].held[k]);
            assert(at_arena(post, a, p.arena));
        }
        if holds(post, p, h) {
            let (a, k) = choose|a: int, k: int|
                #![trigger post.arenas[a].held[k]]
                at_arena(post, a, p.arena) && 0 <= k < post.arenas[a].held.len() && post.arenas[a].held[k].offset == p.offset
                    && post.arenas[a].held[k].bytes == p.bytes && post.arenas[a].held[k].hold == h;
            assert(pre.arenas[a].held[k] == post.arenas[a].held[k]);
            assert(at_arena(pre, a, p.arena));
        }
    };
}

/// A step that leaves every arena as it was keeps every range and places none.
pub(super) proof fn lemma_held_unchanged(pre: ArenasView, post: ArenasView, input: Input)
    requires
        post.arenas == pre.arenas,
    ensures
        spec_kept(pre, post, input),
        spec_fresh(pre, post, input),
{
    assert forall|a: int, i: int|
        #![trigger pre.arenas[a].held[i]]
        0 <= a < pre.arenas.len() && 0 <= i < pre.arenas[a].held.len() implies kept_one(
        pre,
        post,
        input,
        a,
        pre.arenas[a].held[i],
    ) by {
        assert(post.arenas[a].held[i] == pre.arenas[a].held[i]);
        assert(post.arenas[a].held.contains(pre.arenas[a].held[i]));
    };
    assert forall|a: int, k: int|
        #![trigger post.arenas[a].held[k]]
        0 <= a < post.arenas.len() && 0 <= k < post.arenas[a].held.len() implies starts_in(
        pre.arenas[a].held,
        post.arenas[a].held[k].offset,
    ) by {
        assert(pre.arenas[a].held[k].offset == post.arenas[a].held[k].offset);
    };
}

/// Two ledgers with the same arenas state the same holds and the same I1.
pub(super) proof fn lemma_same_arenas(pre: ArenasView, post: ArenasView)
    requires
        post.arenas == pre.arenas,
        post.owner == pre.owner,
        spec_arenas_wf(pre),
    ensures
        spec_arenas_wf(post),
        forall|p: Page, h: Hold| holds(pre, p, h) ==> #[trigger] holds(post, p, h),
{
    assert forall|p: Page, h: Hold| holds(pre, p, h) implies #[trigger] holds(post, p, h) by {
        let (a, k) = choose|a: int, k: int|
            #![trigger pre.arenas[a].held[k]]
            at_arena(pre, a, p.arena) && 0 <= k < pre.arenas[a].held.len() && pre.arenas[a].held[k].offset == p.offset
                && pre.arenas[a].held[k].bytes == p.bytes && pre.arenas[a].held[k].hold == h;
        assert(post.arenas[a].held[k] == pre.arenas[a].held[k]);
        assert(at_arena(post, a, p.arena));
    };
}

/// The arena numbered `index` is at one position at most.
pub(super) proof fn lemma_arena_unique(v: ArenasView, a: int, b: int, index: u32)
    requires
        spec_arenas_wf(v),
        at_arena(v, a, index),
        at_arena(v, b, index),
    ensures
        a == b,
{
    if a != b {
        assert(v.arenas[a].index != v.arenas[b].index);
    }
}

pub(super) fn position(arenas: &Vec<ArenaState>, index: u32) -> (res: Option<usize>)
    ensures
        match res {
            Some(a) => a < arenas@.len() && arenas@[a as int].index == index,
            None => forall|a: int| 0 <= a < arenas@.len() ==> (#[trigger] arenas@[a]).index != index,
        },
{
    let mut a: usize = 0;
    while a < arenas.len()
        invariant
            0 <= a <= arenas@.len(),
            forall|b: int| 0 <= b < a ==> (#[trigger] arenas@[b]).index != index,
        decreases arenas@.len() - a,
    {
        if arenas[a].index == index {
            return Some(a);
        }
        a = a + 1;
    }
    None
}

pub(super) fn copy_stamps(s: &Vec<Stamp>) -> (t: Vec<Stamp>)
    ensures
        t@ == s@,
{
    let mut t: Vec<Stamp> = Vec::new();
    let mut i: usize = 0;
    while i < s.len()
        invariant
            0 <= i <= s@.len(),
            t@ == s@.subrange(0, i as int),
        decreases s@.len() - i,
    {
        t.push(s[i]);
        proof {
            assert(s@.subrange(0, i as int + 1) =~= s@.subrange(0, i as int).push(s@[i as int]));
        }
        i = i + 1;
    }
    proof {
        assert(s@.subrange(0, i as int) =~= s@);
    }
    t
}

/// Whether `b` is one of `blocks`.
pub(super) fn contains_block(blocks: &Vec<BlockId>, b: BlockId) -> (yes: bool)
    ensures
        yes == blocks@.contains(b),
{
    let mut i: usize = 0;
    while i < blocks.len()
        invariant
            0 <= i <= blocks@.len(),
            forall|j: int| 0 <= j < i ==> blocks@[j] != b,
        decreases blocks@.len() - i,
    {
        if blocks[i] == b {
            proof {
                assert(blocks@[i as int] == b);
            }
            return true;
        }
        i = i + 1;
    }
    false
}

pub(super) fn copy_demands(s: &Vec<(BlockId, Demand)>) -> (t: Vec<(BlockId, Demand)>)
    ensures
        t@ == s@,
{
    let mut t: Vec<(BlockId, Demand)> = Vec::new();
    let mut i: usize = 0;
    while i < s.len()
        invariant
            0 <= i <= s@.len(),
            t@ == s@.subrange(0, i as int),
        decreases s@.len() - i,
    {
        t.push(s[i]);
        proof {
            assert(s@.subrange(0, i as int + 1) =~= s@.subrange(0, i as int).push(s@[i as int]));
        }
        i = i + 1;
    }
    proof {
        assert(s@.subrange(0, i as int) =~= s@);
    }
    t
}

/// Raises the group `(client, group)` of `table` to `seq`; whether its sequence grew.
pub(super) fn raise(table: &mut Vec<Stamp>, client: ClientId, group: GroupId, seq: u64) -> (grew: bool)
    ensures
        raised(old(table)@, final(table)@, client, group, seq),
{
    let ghost pre = table@;
    let mut i: usize = 0;
    while i < table.len()
        invariant
            0 <= i <= table@.len(),
            table@ == pre,
            pre == old(table)@,
            forall|k: int| 0 <= k < i ==> !((#[trigger] table@[k]).0 == client && table@[k].1 == group),
        decreases table@.len() - i,
    {
        if table[i].0 == client && table[i].1.0 == group.0 {
            proof {
                assert(table@[i as int].1 == group);
            }
            if table[i].2 < seq {
                table.set(i, (client, group, seq));
                proof {
                    let post = table@;
                    assert forall|s: Stamp| reached(s, post) <==> (reached(s, pre) || (s.0 == client && s.1 == group
                        && s.2 <= seq)) by {
                        if s.2 != 0 {
                            if reached(s, post) {
                                let j = choose|j: int|
                                    0 <= j < post.len() && (#[trigger] post[j]).0 == s.0 && post[j].1 == s.1 && post[j].2 >= s.2;
                                if j != i {
                                    assert(pre[j] == post[j]);
                                }
                            }
                            if reached(s, pre) {
                                let j = choose|j: int|
                                    0 <= j < pre.len() && (#[trigger] pre[j]).0 == s.0 && pre[j].1 == s.1 && pre[j].2 >= s.2;
                                if j != i {
                                    assert(pre[j] == post[j]);
                                } else {
                                    assert(post[j].2 >= s.2);
                                }
                            }
                            if s.0 == client && s.1 == group && s.2 <= seq {
                                assert(post[i as int].0 == s.0 && post[i as int].1 == s.1 && post[i as int].2 >= s.2);
                            }
                        }
                    };
                }
                return true;
            }
            proof {
                assert forall|s: Stamp| reached(s, pre) <==> (reached(s, pre) || (s.0 == client && s.1 == group && s.2
                    <= seq)) by {
                    if s.0 == client && s.1 == group && s.2 <= seq && s.2 != 0 {
                        assert(pre[i as int].0 == s.0 && pre[i as int].1 == s.1 && pre[i as int].2 >= s.2);
                    }
                };
            }
            return false;
        }
        i = i + 1;
    }
    table.push((client, group, seq));
    proof {
        let post = table@;
        assert forall|s: Stamp| reached(s, post) <==> (reached(s, pre) || (s.0 == client && s.1 == group && s.2
            <= seq)) by {
            if s.2 != 0 {
                if reached(s, post) {
                    let j = choose|j: int|
                        0 <= j < post.len() && (#[trigger] post[j]).0 == s.0 && post[j].1 == s.1 && post[j].2 >= s.2;
                    if j < pre.len() {
                        assert(pre[j] == post[j]);
                    }
                }
                if reached(s, pre) {
                    let j = choose|j: int|
                        0 <= j < pre.len() && (#[trigger] pre[j]).0 == s.0 && pre[j].1 == s.1 && pre[j].2 >= s.2;
                    assert(post[j] == pre[j]);
                }
                if s.0 == client && s.1 == group && s.2 <= seq {
                    assert(post[pre.len() as int] == (client, group, seq));
                }
            }
        };
    }
    true
}

/// Whether the stamp is reached in `table`.
pub(super) fn reached_exec(s: Stamp, table: &Vec<Stamp>) -> (yes: bool)
    ensures
        yes == reached(s, table@),
{
    if s.2 == 0 {
        return true;
    }
    let mut i: usize = 0;
    while i < table.len()
        invariant
            0 <= i <= table@.len(),
            forall|k: int| 0 <= k < i ==> !((#[trigger] table@[k]).0 == s.0 && table@[k].1 == s.1 && table@[k].2 >= s.2),
        decreases table@.len() - i,
    {
        if table[i].0 == s.0 && table[i].1.0 == s.1.0 && table[i].2 >= s.2 {
            return true;
        }
        i = i + 1;
    }
    false
}

/// Whether every stamp of `readers` is reached in `table`.
pub(super) fn all_reached_exec(readers: &Vec<Stamp>, table: &Vec<Stamp>) -> (yes: bool)
    ensures
        yes == all_reached(readers@, table@),
{
    let mut k: usize = 0;
    while k < readers.len()
        invariant
            0 <= k <= readers@.len(),
            forall|j: int| 0 <= j < k ==> reached(#[trigger] readers@[j], table@),
        decreases readers@.len() - k,
    {
        if !reached_exec(readers[k], table) {
            return false;
        }
        k = k + 1;
    }
    true
}

pub(super) fn hold_is_live(h: Hold, block: BlockId) -> (yes: bool)
    ensures
        yes == (h == Hold::Live(block)),
{
    match h {
        Hold::Live(b) => b == block,
        _ => false,
    }
}

pub(super) fn page_eq(p: Page, q: Page) -> (yes: bool)
    ensures
        yes == (p == q),
{
    p.arena == q.arena && p.offset == q.offset && p.bytes == q.bytes
}

/// `post` is `pre` with `allocate(demands)` asked under `pre`'s next number: the question is open
/// and its one output queued (the waiting demands are stated apart).
pub open spec fn asked_allocate(pre: ArenasView, post: ArenasView, demands: Seq<(BlockId, Demand)>, second: bool) -> bool {
    &&& post == (ArenasView {
        question: post.question,
        next_id: (pre.next_id + 1) as u64,
        fresh: false,
        outputs: post.outputs,
        pending: post.pending,
        pending_publishes: post.pending_publishes,
        ..pre
    })
    &&& pre.next_id < u64::MAX
    &&& match post.question {
        Question::Allocate { id, demands: d, second: s } => id == pre.next_id && d@ == demands && s == second,
        _ => false,
    }
    &&& post.outputs.len() == pre.outputs.len() + 1
    &&& super::seq_extends(pre.outputs, post.outputs)
    &&& match post.outputs.last() {
        Output::Allocate(q) => q.spec_id() == pre.next_id && q.spec_ledger() == (pre.owner, pre.tag) && q.spec_demands() == demands,
        _ => false,
    }
}

/// `post` is `pre` with publish relocation `allocate(demands)` asked under `pre`'s next number:
/// the question is open and its one output queued (the waiting demands are stated apart).
pub open spec fn asked_publish(pre: ArenasView, post: ArenasView, demands: Seq<(BlockId, Demand)>) -> bool {
    &&& post == (ArenasView {
        question: post.question,
        next_id: (pre.next_id + 1) as u64,
        fresh: false,
        outputs: post.outputs,
        pending: post.pending,
        pending_publishes: post.pending_publishes,
        ..pre
    })
    &&& pre.next_id < u64::MAX
    &&& match post.question {
        Question::Publish { id, demands: d } => id == pre.next_id && d@ == demands,
        _ => false,
    }
    &&& post.outputs.len() == pre.outputs.len() + 1
    &&& super::seq_extends(pre.outputs, post.outputs)
    &&& match post.outputs.last() {
        Output::Allocate(q) => q.spec_id() == pre.next_id && q.spec_ledger() == (pre.owner, pre.tag) && q.spec_demands() == demands,
        _ => false,
    }
}

/// `post` is `pre` with `migrate(unplaced)` asked under `pre`'s next number, `allocate(retry)` to
/// be asked again once its moves are done.
pub open spec fn asked_migrate(pre: ArenasView, post: ArenasView, unplaced: Seq<(BlockId, Demand)>, retry: Seq<(BlockId, Demand)>) -> bool {
    &&& post == (ArenasView { question: post.question, next_id: (pre.next_id + 1) as u64, outputs: post.outputs, ..pre })
    &&& pre.next_id < u64::MAX
    &&& match post.question {
        Question::Migrate { id, unplaced: u, retry: r } => id == pre.next_id && u@ == unplaced && r@ == retry,
        _ => false,
    }
    &&& post.outputs.len() == pre.outputs.len() + 1
    &&& super::seq_extends(pre.outputs, post.outputs)
    &&& match post.outputs.last() {
        Output::Migrate(q) => q.spec_id() == pre.next_id && q.spec_ledger() == (pre.owner, pre.tag) && q.spec_unplaced() == unplaced,
        _ => false,
    }
}

/// Whether the shortage episode waits for nothing more: its moves ended and their sources'
/// retirements are gone.
pub open spec fn settled(v: ArenasView) -> bool {
    match v.question {
        Question::Waiting { flights, retirements, .. } => flights@.len() == 0 && forall|k: int, i: int|
            0 <= k < retirements@.len() && 0 <= i < v.retirements.len() ==> (#[trigger] v.retirements[i]).id
                != #[trigger] retirements@[k],
        _ => false,
    }
}

/// The ledger once numbers ran out: no question is open, nothing waits, and every demand that
/// would have been asked is reported short.
pub open spec fn exhausted(pre: ArenasView, post: ArenasView) -> bool {
    &&& post == (ArenasView {
        question: Question::Idle,
        pending: Seq::empty(),
        pending_publishes: Seq::empty(),
        outputs: post.outputs,
        ..pre
    })
    &&& pre.next_id == u64::MAX
    &&& super::seq_extends(pre.outputs, post.outputs)
    &&& forall|k: int| pre.outputs.len() <= k < post.outputs.len() ==> match #[trigger] post.outputs[k] {
        Output::Shortage(_) => true,
        _ => false,
    }
}

/// The demands the shortage episode asks for again.
pub open spec fn waiting_demands(q: Question) -> Seq<(BlockId, Demand)> {
    match q {
        Question::Waiting { retry, .. } => retry@,
        _ => Seq::empty(),
    }
}



/// The invariant holds of a ledger whose arenas, retirements and moves are those of one that
/// holds it, whose question is numbered below its next number, and that waits for nothing while
/// idle.
pub(super) proof fn lemma_inv_kept(pre: ArenasView, post: ArenasView)
    requires
        spec_inv(pre),
        post.owner == pre.owner,
        post.arenas == pre.arenas,
        post.retirements == pre.retirements,
        post.flights == pre.flights,
        pre.next_id <= post.next_id,
        question_below(post.question, post.next_id),
        is_idle(post.question) ==> post.pending.len() == 0 && post.pending_publishes.len() == 0,
    ensures
        spec_inv(post),
{
    assert forall|i: int| 0 <= i < post.retirements.len() implies (#[trigger] post.retirements[i]).id < post.next_id by {
        assert(pre.retirements[i].id < pre.next_id);
    };
    assert forall|j: int| 0 <= j < post.flights.len() implies (#[trigger] post.flights[j]).id < post.next_id by {
        assert(pre.flights[j].id < pre.next_id);
    };
}

/// The ledger's invariant but its question's holds of a ledger whose arenas, retirements and
/// moves are those of one that holds the invariant.
pub(super) proof fn lemma_ledger_kept(pre: ArenasView, post: ArenasView)
    requires
        spec_inv(pre),
        post.owner == pre.owner,
        post.arenas == pre.arenas,
        post.retirements == pre.retirements,
        post.flights == pre.flights,
        pre.next_id <= post.next_id,
        question_below(post.question, post.next_id),
    ensures
        spec_arenas_wf(post),
        spec_ids_wf(post),
        spec_flights_wf(post),
        spec_holds_wf(post),
{
    assert forall|i: int| 0 <= i < post.retirements.len() implies (#[trigger] post.retirements[i]).id < post.next_id by {
        assert(pre.retirements[i].id < pre.next_id);
    };
    assert forall|j: int| 0 <= j < post.flights.len() implies (#[trigger] post.flights[j]).id < post.next_id by {
        assert(pre.flights[j].id < pre.next_id);
    };
}

/// A step that keeps every retirement keeps the retirements as `spec_records` states.
pub(super) proof fn lemma_records_same(pre: ArenasView, post: ArenasView, input: Input)
    requires
        post.retirements == pre.retirements,
    ensures
        spec_records(pre, post, input),
{
    assert forall|i: int| 0 <= i < pre.retirements.len() implies post.retirements.contains(
        #[trigger] pre.retirements[i],
    ) by {
        assert(post.retirements[i] == pre.retirements[i]);
    };
    assert forall|k: int| 0 <= k < post.retirements.len() implies pre.retirements.contains(
        #[trigger] post.retirements[k],
    ) by {
        assert(post.retirements[k] == pre.retirements[k]);
    };
}

/// Ranges at the places of the ranges of an arena that keeps I1 keep it.
pub(super) proof fn lemma_same_places(s: Seq<Held>, t: Seq<Held>, bytes: u64)
    requires
        arena_wf(s, bytes),
        t.len() == s.len(),
        forall|k: int|
            0 <= k < s.len() ==> (#[trigger] t[k]).offset == s[k].offset && t[k].bytes == s[k].bytes && t[k].align
                == s[k].align,
    ensures
        arena_wf(t, bytes),
{
    assert forall|i: int, j: int| #![trigger t[i], t[j]] 0 <= i < j < t.len() implies held_end(t[i]) <= t[j].offset as int by {
        assert(held_end(s[i]) <= s[j].offset as int);
    };
    assert forall|i: int| 0 <= i < t.len() implies within(#[trigger] t[i], bytes) && t[i].bytes > 0 by {
        assert(within(s[i], bytes) && s[i].bytes > 0);
    };
}

/// The range a page names in an arena that keeps I1 is the one at its offset.
pub(super) proof fn lemma_holds_at(v: ArenasView, p: Page, h: Hold, a: int, k: int)
    requires
        spec_arenas_wf(v),
        holds(v, p, h),
        at_arena(v, a, p.arena),
        0 <= k < v.arenas[a].held.len(),
        v.arenas[a].held[k].offset == p.offset,
    ensures
        v.arenas[a].held[k].bytes == p.bytes,
        v.arenas[a].held[k].hold == h,
{
    let (b, j) = choose|b: int, j: int|
        #![trigger v.arenas[b].held[j]]
        at_arena(v, b, p.arena) && 0 <= j < v.arenas[b].held.len() && v.arenas[b].held[j].offset == p.offset
            && v.arenas[b].held[j].bytes == p.bytes && v.arenas[b].held[j].hold == h;
    lemma_arena_unique(v, a, b, p.arena);
    assert(arena_wf(v.arenas[a].held, v.arenas[a].bytes));
    lemma_ordered_unique(v.arenas[a].held, j, k);
}


/// An answer or a report the ledger did not ask for, refused: the step of `ignored`.
pub(super) proof fn lemma_ignored(pre: ArenasView, post: ArenasView, input: Input)
    requires
        spec_inv(pre),
        unasked(pre, input),
        post == (ArenasView { refusals: spec_inc(pre.refusals), outputs: pre.outputs.push(Output::spec_refused(1)), ..pre }),
    ensures
        spec_inv(post),
        spec_take(pre, post, input),
{
    lemma_held_unchanged(pre, post, input);
    lemma_records_same(pre, post, input);
    lemma_inv_kept(pre, post);
    assert(post.arenas == pre.arenas);
    assert forall|k: int| pre.outputs.len() <= k < post.outputs.len() implies emitted_one(
        pre,
        post,
        input,
        #[trigger] post.outputs[k],
    ) by {
        assert(k == pre.outputs.len());
        assert(post.outputs[k] == Output::spec_refused(1));
    };
    match input {
        Input::Finished(f) => {
            assert forall|j: int| 0 <= j < pre.flights.len() && (#[trigger] pre.flights[j]).id == f.spec_id() implies end_ok(
                post,
                f,
                pre.flights[j],
            ) by {
                assert(false);
            };
        },
        Input::Answered(_) => {
            assert forall|batch: Seq<(BlockId, Demand)>| !spec_batch_all_refused(pre, input, batch) by {
                if batch.len() > 0 {
                    assert(!spec_arena_refused(pre, input, batch[0].1.arena));
                }
            };
        },
        _ => {},
    }
}

/// The ledger's invariant but its question's: what holds while an answer is taken apart.
pub open spec fn spec_ledger_wf(v: ArenasView) -> bool {
    &&& spec_arenas_wf(v)
    &&& spec_ids_wf(v)
    &&& spec_flights_wf(v)
    &&& spec_holds_wf(v)
}

// ---------------------------------------------------------------------------------------------
// Names: the queue pairs whose tables name a block, and the fixity they make
// ---------------------------------------------------------------------------------------------

/// Names kept keep a fixed block fixed while the lessee stays.
pub(super) proof fn lemma_fixed_kept(pre: Map<BlockId, Vec<QueueId>>, post: Map<BlockId, Vec<QueueId>>, lessee: QueueId, b: BlockId)
    requires
        names_kept(pre, post),
        fixed_by(pre, lessee, b),
    ensures
        fixed_by(post, lessee, b),
{
    let q = choose|q: QueueId| #[trigger] names_has(pre, b, q) && fixes(q, lessee);
    assert(names_has(post, b, q));
}

/// A move's end that also states the fixity of live pages is still a move's end.
pub(super) proof fn lemma_end_fixed(
    pre: ArenasView,
    s1: ArenasView,
    s2: ArenasView,
    f: Finished,
    fl: Flight,
    j: int,
    sa: int,
    src: Held,
    da: int,
    dst: Held,
)
    requires
        move_ended(pre, s1, f, fl, j, sa, src, da, dst),
        fixity_stated(s1, s2, s1),
        s2 == (ArenasView { outputs: s2.outputs, ..s1 }),
    ensures
        move_ended(pre, s2, f, fl, j, sa, src, da, dst),
{
    assert forall|k: int| pre.outputs.len() <= k < s2.outputs.len() implies match #[trigger] s2.outputs[k] {
        Output::Deallocate(d) => has_moving_dst(fl) && !f.spec_ok() && d.spec_pages() == seq![page_in(fl.to)],
        Output::Repointed(r) => f.spec_ok() && fl.released.is_none() && !fl.repoint && r.spec_block() == fl.block && r.spec_from()
            == fl.from && r.spec_to() == fl.to,
        Output::ExternalEnded(e) => fl.external && (!f.spec_ok() || fl.released.is_some()) && e.spec_block() == fl.block
            && e.spec_from() == fl.from && e.spec_released() == fl.released.is_some(),
        Output::Fixed(x) => x.spec_owner() == pre.lessee && forall|i: int|
            0 <= i < x.spec_pages().len() ==> stated_fixity(s2, #[trigger] x.spec_pages()[i], x.spec_fixed()),
        _ => false,
    } by {
        if k < s1.outputs.len() {
            assert(s2.outputs[k] == s1.outputs[k]);
        }
        match s2.outputs[k] {
            Output::Fixed(x) => {
                assert forall|i: int| 0 <= i < x.spec_pages().len() implies stated_fixity(
                    s2,
                    #[trigger] x.spec_pages()[i],
                    x.spec_fixed(),
                ) by {
                    lemma_stated_same(s1, s2, x.spec_pages()[i], x.spec_fixed());
                };
            },
            _ => {},
        }
    };
    assert(super::seq_extends(pre.outputs, s2.outputs));
    if has_moving_dst(fl) && !f.spec_ok() {
        assert(deallocated(pre, s2, page_in(fl.to))) by {
            assert(deallocated(pre, s1, page_in(fl.to)));
            let k = choose|k: int| pre.outputs.len() <= k < s1.outputs.len() && match #[trigger] s1.outputs[k] {
                Output::Deallocate(d) => d.spec_pages().contains(page_in(fl.to)),
                _ => false,
            };
            assert(s2.outputs[k] == s1.outputs[k]);
        };
    }
}

/// The fixity stated of a page holds of every ledger with the same arenas, names, page pins,
/// lessee and flights.
pub(super) proof fn lemma_stated_same(v: ArenasView, w: ArenasView, p: Page, fixed: bool)
    requires
        stated_fixity(v, p, fixed),
        w.arenas == v.arenas,
        w.names == v.names,
        w.page_pins == v.page_pins,
        w.lessee == v.lessee,
        w.flights == v.flights,
    ensures
        stated_fixity(w, p, fixed),
{
    if fixed {
        if exists|b: BlockId| #[trigger] holds(v, p, Hold::Live(b)) && (fixed_by(v.names, v.lessee, b) || moving_from(v, p) || page_pinned(v, p)) {
            let b = choose|b: BlockId| #[trigger] holds(v, p, Hold::Live(b)) && (fixed_by(v.names, v.lessee, b) || moving_from(v, p) || page_pinned(v, p));
            let (a, k) = choose|a: int, k: int|
                #![trigger v.arenas[a].held[k]]
                at_arena(v, a, p.arena) && 0 <= k < v.arenas[a].held.len() && v.arenas[a].held[k].offset == p.offset
                    && v.arenas[a].held[k].bytes == p.bytes && v.arenas[a].held[k].hold == Hold::Live(b);
            assert(w.arenas[a].held[k] == v.arenas[a].held[k]);
            assert(at_arena(w, a, p.arena));
            assert(holds(w, p, Hold::Live(b)));
            if moving_from(v, p) {
                let j = choose|j: int| 0 <= j < v.flights.len() && (#[trigger] v.flights[j]).from == p;
                assert(w.flights[j] == v.flights[j]);
                assert(moving_from(w, p));
            }
        } else if exists|r: u64| #[trigger] holds(v, p, Hold::Retired { retirement: r }) {
            let r = choose|r: u64| #[trigger] holds(v, p, Hold::Retired { retirement: r });
            let (a, k) = choose|a: int, k: int|
                #![trigger v.arenas[a].held[k]]
                at_arena(v, a, p.arena) && 0 <= k < v.arenas[a].held.len() && v.arenas[a].held[k].offset == p.offset
                    && v.arenas[a].held[k].bytes == p.bytes && v.arenas[a].held[k].hold == Hold::Retired { retirement: r };
            assert(w.arenas[a].held[k] == v.arenas[a].held[k]);
            assert(at_arena(w, a, p.arena));
            assert(holds(w, p, Hold::Retired { retirement: r }));
        } else {
            let m = choose|m: u64| #[trigger] holds(v, p, Hold::Moving { move_id: m });
            let (a, k) = choose|a: int, k: int|
                #![trigger v.arenas[a].held[k]]
                at_arena(v, a, p.arena) && 0 <= k < v.arenas[a].held.len() && v.arenas[a].held[k].offset == p.offset
                    && v.arenas[a].held[k].bytes == p.bytes && v.arenas[a].held[k].hold == Hold::Moving { move_id: m };
            assert(w.arenas[a].held[k] == v.arenas[a].held[k]);
            assert(at_arena(w, a, p.arena));
            assert(holds(w, p, Hold::Moving { move_id: m }));
        }
    } else {
        let b = choose|b: BlockId| #[trigger] holds(v, p, Hold::Live(b)) && !fixed_by(v.names, v.lessee, b) && !moving_from(v, p) && !page_pinned(v, p);
        let (a, k) = choose|a: int, k: int|
            #![trigger v.arenas[a].held[k]]
            at_arena(v, a, p.arena) && 0 <= k < v.arenas[a].held.len() && v.arenas[a].held[k].offset == p.offset
                && v.arenas[a].held[k].bytes == p.bytes && v.arenas[a].held[k].hold == Hold::Live(b);
        assert(w.arenas[a].held[k] == v.arenas[a].held[k]);
        assert(at_arena(w, a, p.arena));
        assert(holds(w, p, Hold::Live(b)));
        if moving_from(w, p) {
            let j = choose|j: int| 0 <= j < w.flights.len() && (#[trigger] w.flights[j]).from == p;
            assert(v.flights[j] == w.flights[j]);
            assert(moving_from(v, p));
        }
    }
}

/// Adding a flight and inserting a `Hold::Moving` destination preserves `stated_fixity(v, p, true)`.
pub(super) proof fn lemma_stated_fixed_preserved_by_move(v: ArenasView, w: ArenasView, p: Page)
    requires
        stated_fixity(v, p, true),
        w.arenas.len() == v.arenas.len(),
        w.names == v.names,
        w.page_pins == v.page_pins,
        w.lessee == v.lessee,
        forall|a: int| 0 <= a < v.arenas.len() ==> (#[trigger] w.arenas[a]).index == v.arenas[a].index,
        forall|a: int, x: Held| 0 <= a < v.arenas.len() && v.arenas[a].held.contains(x) ==> #[trigger] w.arenas[a].held.contains(x),
        forall|j: int| 0 <= j < v.flights.len() ==> w.flights.contains(#[trigger] v.flights[j]),
    ensures
        stated_fixity(w, p, true),
{
    if exists|b: BlockId| #[trigger] holds(v, p, Hold::Live(b)) && (fixed_by(v.names, v.lessee, b) || moving_from(v, p) || page_pinned(v, p)) {
        let b = choose|b: BlockId| #[trigger] holds(v, p, Hold::Live(b)) && (fixed_by(v.names, v.lessee, b) || moving_from(v, p) || page_pinned(v, p));
        let (a, k) = choose|a: int, k: int|
            #![trigger v.arenas[a].held[k]]
            at_arena(v, a, p.arena) && 0 <= k < v.arenas[a].held.len() && v.arenas[a].held[k].offset == p.offset
                && v.arenas[a].held[k].bytes == p.bytes && v.arenas[a].held[k].hold == Hold::Live(b);
        let x = v.arenas[a].held[k];
        assert(v.arenas[a].held.contains(x));
        assert(w.arenas[a].held.contains(x));
        let kk = choose|kk: int| 0 <= kk < w.arenas[a].held.len() && w.arenas[a].held[kk] == x;
        assert(at_arena(w, a, p.arena));
        assert(w.arenas[a].held[kk] == x);
        assert(holds(w, p, Hold::Live(b)));
        if moving_from(v, p) {
            let j = choose|j: int| 0 <= j < v.flights.len() && (#[trigger] v.flights[j]).from == p;
            assert(w.flights.contains(v.flights[j]));
            let jj = choose|jj: int| 0 <= jj < w.flights.len() && w.flights[jj] == v.flights[j];
            assert(w.flights[jj].from == p);
            assert(moving_from(w, p));
        }
    } else if exists|r: u64| #[trigger] holds(v, p, Hold::Retired { retirement: r }) {
        let r = choose|r: u64| #[trigger] holds(v, p, Hold::Retired { retirement: r });
        let (a, k) = choose|a: int, k: int|
            #![trigger v.arenas[a].held[k]]
            at_arena(v, a, p.arena) && 0 <= k < v.arenas[a].held.len() && v.arenas[a].held[k].offset == p.offset
                && v.arenas[a].held[k].bytes == p.bytes && v.arenas[a].held[k].hold == Hold::Retired { retirement: r };
        let x = v.arenas[a].held[k];
        assert(v.arenas[a].held.contains(x));
        assert(w.arenas[a].held.contains(x));
        let kk = choose|kk: int| 0 <= kk < w.arenas[a].held.len() && w.arenas[a].held[kk] == x;
        assert(at_arena(w, a, p.arena));
        assert(w.arenas[a].held[kk] == x);
        assert(holds(w, p, Hold::Retired { retirement: r }));
    } else {
        let m = choose|m: u64| #[trigger] holds(v, p, Hold::Moving { move_id: m });
        let (a, k) = choose|a: int, k: int|
            #![trigger v.arenas[a].held[k]]
            at_arena(v, a, p.arena) && 0 <= k < v.arenas[a].held.len() && v.arenas[a].held[k].offset == p.offset
                && v.arenas[a].held[k].bytes == p.bytes && v.arenas[a].held[k].hold == Hold::Moving { move_id: m };
        let x = v.arenas[a].held[k];
        assert(v.arenas[a].held.contains(x));
        assert(w.arenas[a].held.contains(x));
        let kk = choose|kk: int| 0 <= kk < w.arenas[a].held.len() && w.arenas[a].held[kk] == x;
        assert(at_arena(w, a, p.arena));
        assert(w.arenas[a].held[kk] == x);
        assert(holds(w, p, Hold::Moving { move_id: m }));
    }
}

/// Two ledgers with the same names name the same blocks.
pub(super) proof fn lemma_named_same(v: ArenasView, w: ArenasView)
    requires
        v.names == w.names,
    ensures
        forall|b: BlockId, q: QueueId|
            #![trigger named(v, b, q)]
            #![trigger named(w, b, q)]
            named(v, b, q) == named(w, b, q),
{
}

/// A page live for block `b` makes `b` a live block.
pub(super) proof fn lemma_holds_live(v: ArenasView, p: Page, b: BlockId)
    requires
        holds(v, p, Hold::Live(b)),
    ensures
        live_block(v, b),
{
    let (a, k) = choose|a: int, k: int|
        #![trigger v.arenas[a].held[k]]
        at_arena(v, a, p.arena) && 0 <= k < v.arenas[a].held.len() && v.arenas[a].held[k].offset == p.offset
            && v.arenas[a].held[k].bytes == p.bytes && v.arenas[a].held[k].hold == Hold::Live(b);
    assert(v.arenas[a].held[k].hold == Hold::Live(b));
}

/// Every output `v` queued after those of `v0` states the fixity of live pages, as `emitted_one`
/// states it of a ledger with the arenas, names and lessee of `s`.
pub open spec fn fixity_stated(v0: ArenasView, v: ArenasView, s: ArenasView) -> bool {
    &&& super::seq_extends(v0.outputs, v.outputs)
    &&& forall|k: int| v0.outputs.len() <= k < v.outputs.len() ==> match #[trigger] v.outputs[k] {
        Output::Fixed(f) => f.spec_owner() == s.lessee && forall|j: int|
            0 <= j < f.spec_pages().len() ==> stated_fixity(s, #[trigger] f.spec_pages()[j], f.spec_fixed()),
        _ => false,
    }
}

/// Statements of fixity queued one after another.
pub(super) proof fn lemma_fixity_chain(v0: ArenasView, v1: ArenasView, v2: ArenasView, s: ArenasView)
    requires
        fixity_stated(v0, v1, s),
        fixity_stated(v1, v2, s),
    ensures
        fixity_stated(v0, v2, s),
{
    assert forall|k: int| v0.outputs.len() <= k < v2.outputs.len() implies match #[trigger] v2.outputs[k] {
        Output::Fixed(f) => f.spec_owner() == s.lessee && forall|j: int|
            0 <= j < f.spec_pages().len() ==> stated_fixity(s, #[trigger] f.spec_pages()[j], f.spec_fixed()),
        _ => false,
    } by {
        if k < v1.outputs.len() {
            assert(v2.outputs[k] == v1.outputs[k]);
        }
    };
}

/// The statements of fixity queued in `v` after `v0` are outputs of a step to `post`, whose
/// arenas, names and lessee are those of `s`, as `emitted_one` states them.
pub(super) proof fn lemma_fixity_emitted(v0: ArenasView, v: ArenasView, s: ArenasView, pre: ArenasView, post: ArenasView, input: Input)
    requires
        fixity_stated(v0, v, s),
        super::seq_extends(v.outputs, post.outputs),
        post.arenas == s.arenas,
        post.names == s.names,
        post.page_pins == s.page_pins,
        post.lessee == s.lessee,
        post.flights == s.flights,
    ensures
        forall|k: int| v0.outputs.len() <= k < v.outputs.len() ==> emitted_one(pre, post, input, #[trigger] post.outputs[k]),
{
    assert forall|k: int| v0.outputs.len() <= k < v.outputs.len() implies emitted_one(pre, post, input, #[trigger] post.outputs[k]) by {
        assert(post.outputs[k] == v.outputs[k]);
        match v.outputs[k] {
            Output::Fixed(f) => {
                assert forall|j: int| 0 <= j < f.spec_pages().len() implies stated_fixity(
                    post,
                    #[trigger] f.spec_pages()[j],
                    f.spec_fixed(),
                ) by {
                    lemma_stated_same(s, post, f.spec_pages()[j], f.spec_fixed());
                };
            },
            _ => {},
        }
    };
}

/// Some entry of `pages` is of block `b`.
pub open spec fn lists_block(pages: Seq<(BlockId, Page)>, b: BlockId) -> bool {
    exists|i: int| 0 <= i < pages.len() && (#[trigger] pages[i]).0 == b
}

/// Whether `queues` holds `queue`.
pub(super) fn contains_queue(queues: &Vec<QueueId>, queue: QueueId) -> (yes: bool)
    ensures
        yes == queues@.contains(queue),
{
    let mut i: usize = 0;
    while i < queues.len()
        invariant
            0 <= i <= queues@.len(),
            forall|j: int| 0 <= j < i ==> queues@[j] != queue,
        decreases queues@.len() - i,
    {
        let q = queues[i];
        if q.0 == queue.0 && q.1 == queue.1 {
            proof {
                assert(queues@[i as int] == queue);
            }
            return true;
        }
        i = i + 1;
    }
    false
}

/// Whether a queue pair whose name fixes block `b` while `lessee` holds the lease names it in
/// `names` ([`fixed_by`]): O(1) for the block, then the few queue pairs that name it.
pub(super) fn fixed_in(names: &DenseMap<BlockId, Vec<QueueId>>, lessee: QueueId, b: BlockId) -> (yes: bool)
    requires
        names.wf(),
    ensures
        yes == fixed_by(names.map_view(), lessee, b),
{
    match names.get(&b) {
        None => false,
        Some(queues) => {
            let mut i: usize = 0;
            while i < queues.len()
                invariant
                    0 <= i <= queues@.len(),
                    names.wf(),
                    names.dom_spec().contains(b),
                    *queues == names.map_view()[b],
                    forall|j: int| 0 <= j < i ==> !fixes(queues@[j], lessee),
                decreases queues@.len() - i,
            {
                let q = queues[i];
                if q.0 != lessee.0 || q.1 != lessee.1 {
                    proof {
                        assert(queues@[i as int] == q);
                        assert(queues@.contains(q));
                        assert(names.map_view()[b]@.contains(q));
                        assert(names_has(names.map_view(), b, q));
                    }
                    return true;
                }
                i = i + 1;
            }
            proof {
                assert forall|q: QueueId| #[trigger] names_has(names.map_view(), b, q) implies !fixes(q, lessee) by {
                    let j = choose|j: int| 0 <= j < queues@.len() && queues@[j] == q;
                };
            }
            false
        },
    }
}

/// Names block `block` for queue pair `queue` in `names`, unless it already does.
pub(super) fn name_block(names: &mut DenseMap<BlockId, Vec<QueueId>>, block: BlockId, queue: QueueId)
    requires
        old(names).wf(),
    ensures
        final(names).wf(),
        forall|b: BlockId, q: QueueId| #[trigger] names_has(final(names).map_view(), b, q) <==> (names_has(
            old(names).map_view(),
            b,
            q,
        ) || (b == block && q == queue)),
{
    let ghost m0 = names.map_view();
    let mut queues = match names.remove(&block) {
        Some(queues) => queues,
        None => Vec::new(),
    };
    let ghost m1 = names.map_view();
    proof {
        assert(m1 == m0.remove(block));
        assert forall|q: QueueId| queues@.contains(q) <==> names_has(m0, block, q) by {};
    }
    let had = contains_queue(&queues, queue);
    let ghost q0 = queues@;
    if !had {
        queues.push(queue);
    }
    let ghost listed = queues@;
    proof {
        assert forall|q: QueueId| listed.contains(q) <==> (names_has(m0, block, q) || q == queue) by {
            if had {
                assert(listed == q0);
                assert(q0.contains(queue));
            } else {
                assert(listed == q0.push(queue));
                if listed.contains(q) {
                    let j = choose|j: int| 0 <= j < listed.len() && listed[j] == q;
                    if j < q0.len() {
                        assert(q0[j] == q);
                        assert(q0.contains(q));
                    }
                }
                if q0.contains(q) {
                    let j = choose|j: int| 0 <= j < q0.len() && q0[j] == q;
                    assert(listed[j] == q);
                }
                if q == queue {
                    assert(listed[q0.len() as int] == queue);
                }
            }
        };
    }
    let _ = names.insert(block, queues);
    proof {
        let m = names.map_view();
        assert(m == m1.insert(block, m[block]));
        assert(m[block]@ == listed);
        assert forall|b: BlockId, q: QueueId| #[trigger] names_has(m, b, q) <==> (names_has(m0, b, q) || (b == block
            && q == queue)) by {
            if b != block {
                assert(m.dom().contains(b) == m0.dom().contains(b));
                if m0.dom().contains(b) {
                    assert(m[b] == m0[b]);
                }
            }
        };
    }
}

/// The names of `names` but those of the queue pairs of `client` ([`survives_close`]), together
/// with whether any block stopped being fixed by a non-lessee queue pair of `client`.
pub(super) fn names_without(
    names: &DenseMap<BlockId, Vec<QueueId>>,
    client: ClientId,
    lessee: QueueId,
) -> (res: (DenseMap<BlockId, Vec<QueueId>>, bool))
    requires
        names.wf(),
    ensures
        res.0.wf(),
        forall|b: BlockId, q: QueueId| #[trigger] names_has(res.0.map_view(), b, q)
            <==> (names_has(names.map_view(), b, q) && survives_close(q, client)),
        !res.1 ==> forall|b: BlockId| #[trigger] fixed_by(names.map_view(), lessee, b)
            ==> fixed_by(res.0.map_view(), lessee, b),
{
    let mut kept: DenseMap<BlockId, Vec<QueueId>> = DenseMap::new();
    let mut unfixed_any = false;
    proof {
        names.lemma_wf_facts();
    }
    let mut i: usize = 0;
    while i < names.len()
        invariant
            names.wf(),
            kept.wf(),
            0 <= i <= names.keys_spec().len(),
            names.vals_spec().len() == names.keys_spec().len(),
            forall|x: int, y: int|
                0 <= x < names.keys_spec().len() && 0 <= y < names.keys_spec().len() && x != y ==> names.keys_spec()[x]
                    != names.keys_spec()[y],
            forall|b: BlockId, q: QueueId| #[trigger] names_has(kept.map_view(), b, q) ==> names_has(names.map_view(), b, q)
                && q.0 != client,
            forall|j: int, q: QueueId|
                #![trigger names.vals_spec()[j]@.contains(q)]
                0 <= j < i && names.vals_spec()[j]@.contains(q) && q.0 != client ==> names_has(
                    kept.map_view(),
                    names.keys_spec()[j],
                    q,
                ),
            forall|b: BlockId| #[trigger] kept.map_view().dom().contains(b) ==> exists|j: int|
                0 <= j < i && names.keys_spec()[j] == b,
            !unfixed_any ==> forall|j: int|
                0 <= j < i && fixed_by(names.map_view(), lessee, #[trigger] names.keys_spec()[j])
                    ==> fixed_by(kept.map_view(), lessee, names.keys_spec()[j]),
        decreases names.keys_spec().len() - i,
    {
        let b = *names.key_at(i);
        let queues = names.val_at(i);
        proof {
            names.lemma_map_view_at(i as int);
        }
        let mut left: Vec<QueueId> = Vec::new();
        let mut had_fixer = false;
        let mut kept_fixer = false;
        let mut k: usize = 0;
        while k < queues.len()
            invariant
                0 <= k <= queues@.len(),
                forall|q: QueueId| left@.contains(q) <==> (exists|j: int| 0 <= j < k && queues@[j] == q) && q.0 != client,
                had_fixer <==> exists|j: int| 0 <= j < k && fixes(#[trigger] queues@[j], lessee),
                kept_fixer <==> exists|j: int| 0 <= j < k && queues@[j].0 != client && fixes(#[trigger] queues@[j], lessee),
            decreases queues@.len() - k,
        {
            let q = queues[k];
            let ghost before = left@;
            let keep = q.0 != client;
            let is_fixer = q.0 != lessee.0 || q.1 != lessee.1;
            if is_fixer {
                had_fixer = true;
            }
            if keep {
                left.push(q);
                if is_fixer {
                    kept_fixer = true;
                }
            }
            proof {
                assert forall|x: QueueId| left@.contains(x) <==> (exists|j: int| 0 <= j < k + 1 && queues@[j] == x) && x.0 != client by {
                    if left@.contains(x) && !before.contains(x) {
                        let j = choose|j: int| 0 <= j < left@.len() && left@[j] == x;
                        assert(j == before.len());
                        assert(queues@[k as int] == x);
                    }
                    if before.contains(x) {
                        let j = choose|j: int| 0 <= j < before.len() && before[j] == x;
                        assert(left@[j] == x);
                    }
                    if (exists|j: int| 0 <= j < k + 1 && queues@[j] == x) && x.0 != client {
                        let j = choose|j: int| 0 <= j < k + 1 && queues@[j] == x;
                        if j == k {
                            assert(left@[left@.len() - 1] == x);
                        } else {
                            assert(before.contains(x));
                            let m = choose|m: int| 0 <= m < before.len() && before[m] == x;
                            assert(left@[m] == x);
                        }
                    }
                };
                if is_fixer {
                    assert(fixes(queues@[k as int], lessee));
                }
            }
            k = k + 1;
        }
        if had_fixer && !kept_fixer {
            unfixed_any = true;
        }
        proof {
            assert forall|q: QueueId| left@.contains(q) <==> (queues@.contains(q) && q.0 != client) by {
                if queues@.contains(q) {
                    let j = choose|j: int| 0 <= j < queues@.len() && queues@[j] == q;
                }
            };
            assert(names.map_view()[b] == *queues);
            assert(names.map_view().dom().contains(b));
            assert forall|q: QueueId| left@.contains(q) implies names_has(names.map_view(), b, q) && q.0 != client by {};
        }
        if left.len() > 0 {
            let ghost before = kept.map_view();
            let ghost listed = left@;
            let _ = kept.insert(b, left);
            proof {
                let m = kept.map_view();
                assert(m == before.insert(b, m[b]));
                assert(m[b]@ == listed);
                assert forall|c: BlockId, q: QueueId| #[trigger] names_has(m, c, q) implies names_has(names.map_view(), c, q)
                    && q.0 != client by {
                    if c != b {
                        assert(names_has(before, c, q));
                    }
                };
                assert(!before.dom().contains(b)) by {
                    if before.dom().contains(b) {
                        let j = choose|j: int| 0 <= j < i && names.keys_spec()[j] == b;
                        assert(names.keys_spec()[j] == names.keys_spec()[i as int]);
                    }
                };
                if !unfixed_any {
                    assert forall|j: int|
                        0 <= j < i + 1 && fixed_by(names.map_view(), lessee, #[trigger] names.keys_spec()[j])
                        implies fixed_by(m, lessee, names.keys_spec()[j])
                    by {
                        let bj = names.keys_spec()[j];
                        if j < i {
                            assert(fixed_by(before, lessee, bj));
                            let q = choose|q: QueueId| names_has(before, bj, q) && fixes(q, lessee);
                            assert(bj != b);
                            assert(names_has(m, bj, q));
                        } else {
                            assert(bj == b);
                            let q = choose|q: QueueId| names_has(names.map_view(), b, q) && fixes(q, lessee);
                            let idx_q = choose|idx_q: int| 0 <= idx_q < queues@.len() && queues@[idx_q] == q;
                            assert(fixes(queues@[idx_q], lessee));
                            assert(had_fixer);
                            assert(kept_fixer);
                            let idx_k = choose|idx_k: int|
                                0 <= idx_k < queues@.len()
                                    && queues@[idx_k].0 != client
                                    && fixes(queues@[idx_k], lessee);
                            assert(queues@.contains(queues@[idx_k]));
                            assert(listed.contains(queues@[idx_k]));
                            assert(names_has(m, b, queues@[idx_k]));
                        }
                    };
                }
            }
        } else {
            proof {
                assert forall|q: QueueId| !(queues@.contains(q) && q.0 != client) by {
                    if queues@.contains(q) && q.0 != client {
                        assert(left@.contains(q));
                    }
                };
                if !unfixed_any {
                    assert(!fixed_by(names.map_view(), lessee, b)) by {
                        if fixed_by(names.map_view(), lessee, b) {
                            let q = choose|q: QueueId| names_has(names.map_view(), b, q) && fixes(q, lessee);
                            let idx_q = choose|idx_q: int| 0 <= idx_q < queues@.len() && queues@[idx_q] == q;
                            assert(fixes(queues@[idx_q], lessee));
                            assert(had_fixer);
                            assert(kept_fixer);
                            let idx_k = choose|idx_k: int|
                                0 <= idx_k < queues@.len()
                                    && queues@[idx_k].0 != client
                                    && fixes(queues@[idx_k], lessee);
                            assert(queues@.contains(queues@[idx_k]));
                        }
                    };
                }
            }
        }
        i = i + 1;
    }
    proof {
        assert forall|b: BlockId, q: QueueId| names_has(names.map_view(), b, q) && q.0 != client implies #[trigger] names_has(
            kept.map_view(),
            b,
            q,
        ) by {
            assert(names.dom_spec().contains(b));
            let j = choose|j: int| 0 <= j < names.keys_spec().len() && names.keys_spec()[j] == b;
            names.lemma_map_view_at(j);
            assert(names.vals_spec()[j]@.contains(q));
        };
        if !unfixed_any {
            assert forall|b: BlockId| #[trigger] fixed_by(names.map_view(), lessee, b)
                implies fixed_by(kept.map_view(), lessee, b)
            by {
                let q = choose|q: QueueId| names_has(names.map_view(), b, q) && fixes(q, lessee);
                assert(names.dom_spec().contains(b));
                let j = choose|j: int| 0 <= j < names.keys_spec().len() && names.keys_spec()[j] == b;
                assert(names.keys_spec()[j] == b);
            };
        }
    }
    (kept, unfixed_any)
}

} // verus!

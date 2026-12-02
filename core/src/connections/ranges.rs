//! The closed connection identities: inclusive, sorted ranges `(lo, hi)` that adjacent closes
//! coalesce into, with lookup, insertion and the check of their well-formedness.

// The machine's imports, types and specification.
use super::*;

verus! {

/// Inclusive closed-ID ranges `(lo, hi)` are non-empty, strictly sorted, and separated
/// by at least one gap (`r[i].1 + 1 < r[i + 1].0`) so adjacent closes always coalesce.
///
/// Opaque: only the range operations and lemmas that build or search the ranges reveal it, and
/// everything else carries it as one fact of `inv`. Its gap conjunct is triggered by `r[i]` and
/// mentions `r[i + 1]`, a matching loop along the ranges in every query that unfolds it.
#[verifier::opaque]
pub(super) open spec fn ranges_wf(r: Seq<(ConnId, ConnId)>) -> bool {
    &&& forall|i: int| 0 <= i < r.len() ==> (#[trigger] r[i]).0 <= r[i].1
    &&& forall|i: int| 0 <= i < r.len() - 1 ==> ((#[trigger] r[i]).1 as int) + 1 < (r[i + 1].0 as int)
}

#[verifier::opaque]
pub(super) open spec fn ranges_contains(r: Seq<(ConnId, ConnId)>, id: ConnId) -> bool {
    exists|i: int| 0 <= i < r.len() && (#[trigger] r[i]).0 <= id <= r[i].1
}

pub(super) proof fn lemma_ranges_ordered(r: Seq<(ConnId, ConnId)>, i: int, j: int)
    requires
        ranges_wf(r),
        0 <= i < j < r.len(),
    ensures
        (r[i].1 as int) + 1 < (r[j].0 as int),
    decreases j - i,
{
    reveal(ranges_wf);
    if j == i + 1 {
        assert((r[i].1 as int) + 1 < (r[i + 1].0 as int));
    } else {
        lemma_ranges_ordered(r, i, j - 1);
        assert(r[j - 1].0 <= r[j - 1].1);
        assert((r[j - 1].1 as int) + 1 < (r[j].0 as int));
    }
}

pub(super) proof fn lemma_ranges_empty_absent(r: Seq<(ConnId, ConnId)>, id: ConnId)
    requires
        r.len() == 0,
    ensures
        !ranges_contains(r, id),
{
    reveal(ranges_contains);
}

pub(super) proof fn lemma_range_contains_at(r: Seq<(ConnId, ConnId)>, idx: int, x: ConnId)
    requires
        0 <= idx < r.len(),
        r[idx].0 <= x <= r[idx].1,
    ensures
        ranges_contains(r, x),
{
    reveal(ranges_contains);
}

pub(super) proof fn lemma_range_contains_elim(r: Seq<(ConnId, ConnId)>, x: ConnId) -> (idx: int)
    requires
        ranges_contains(r, x),
    ensures
        0 <= idx < r.len(),
        r[idx].0 <= x <= r[idx].1,
{
    reveal(ranges_contains);
    choose|i: int| 0 <= i < r.len() && (#[trigger] r[i]).0 <= x <= r[i].1
}

pub(super) fn range_contains(ranges: &Vec<(ConnId, ConnId)>, id: ConnId) -> (res: Result<usize, usize>)
    requires
        ranges_wf(ranges@),
    ensures
        match res {
            Ok(idx) => {
                &&& idx < ranges@.len()
                &&& ranges@[idx as int].0 <= id <= ranges@[idx as int].1
                &&& ranges_contains(ranges@, id)
            }
            Err(ins) => {
                &&& ins <= ranges@.len()
                &&& forall|i: int| 0 <= i < ins ==> ranges@[i].1 < id
                &&& forall|i: int| ins <= i < ranges@.len() ==> id < ranges@[i].0
                &&& !ranges_contains(ranges@, id)
            }
        }
{
    proof {
        reveal(ranges_wf);
    }
    let mut lo: usize = 0;
    let mut hi: usize = ranges.len();
    while lo < hi
        invariant
            lo <= hi <= ranges@.len(),
            ranges_wf(ranges@),
            forall|i: int| 0 <= i < lo ==> ranges@[i].1 < id,
            forall|i: int| hi <= i < ranges@.len() ==> id < ranges@[i].0,
        decreases hi - lo,
    {
        proof {
            reveal(ranges_wf);
        }
        let mid = lo + (hi - lo) / 2;
        let r = ranges[mid];
        if r.1 < id {
            proof {
                assert forall|i: int| 0 <= i < mid + 1 implies ranges@[i].1 < id by {
                    if i < mid as int {
                        lemma_ranges_ordered(ranges@, i, mid as int);
                        assert(ranges@[i].1 < ranges@[mid as int].0);
                        assert(ranges@[mid as int].0 <= ranges@[mid as int].1);
                    }
                };
            }
            lo = mid + 1;
        } else if id < r.0 {
            proof {
                assert forall|i: int| mid <= i < ranges@.len() implies id < ranges@[i].0 by {
                    if i > mid as int {
                        lemma_ranges_ordered(ranges@, mid as int, i);
                        assert(ranges@[mid as int].0 <= ranges@[mid as int].1);
                        assert(ranges@[mid as int].1 < ranges@[i].0);
                    }
                };
            }
            hi = mid;
        } else {
            proof {
                reveal(ranges_contains);
                assert(ranges@[mid as int].0 <= id <= ranges@[mid as int].1);
            }
            return Ok(mid);
        }
    }
    proof {
        reveal(ranges_contains);
        assert forall|i: int| 0 <= i < ranges@.len() implies
            !((#[trigger] ranges@[i]).0 <= id <= ranges@[i].1)
        by {
            if i < lo as int {
                assert(ranges@[i].1 < id);
            } else {
                assert(id < ranges@[i].0);
            }
        };
    }
    Err(lo)
}

/// Merging ranges `ins - 1` and `ins` across `id` keeps the range set well formed.
pub(super) proof fn lemma_range_merge_both_wf(
    old_r: Seq<(ConnId, ConnId)>,
    new_r: Seq<(ConnId, ConnId)>,
    ins: int,
    id: ConnId,
)
    requires
        ranges_wf(old_r),
        0 < ins < old_r.len(),
        (old_r[ins - 1].1 as int) + 1 == id as int,
        (id as int) + 1 == old_r[ins].0 as int,
        new_r =~= old_r.update(ins - 1, (old_r[ins - 1].0, old_r[ins].1)).remove(ins),
    ensures
        ranges_wf(new_r),
{
    reveal(ranges_wf);
    assert(new_r.len() == old_r.len() - 1);
    assert forall|i: int| 0 <= i < new_r.len() implies
        (#[trigger] new_r[i]).0 <= new_r[i].1
    by {
        if i < ins - 1 {
            assert(new_r[i] == old_r[i]);
        } else if i == ins - 1 {
            assert(old_r[ins - 1].0 <= old_r[ins - 1].1);
            assert(old_r[ins].0 <= old_r[ins].1);
        } else {
            assert(new_r[i] == old_r[i + 1]);
        }
    };
    assert forall|i: int| 0 <= i < new_r.len() - 1 implies
        ((#[trigger] new_r[i]).1 as int) + 1 < (new_r[i + 1].0 as int)
    by {
        if i < ins - 1 {
            assert(new_r[i] == old_r[i]);
            if i + 1 == ins - 1 {
                assert(new_r[i + 1].0 == old_r[ins - 1].0);
            } else {
                assert(new_r[i + 1] == old_r[i + 1]);
            }
        } else if i == ins - 1 {
            assert(new_r[i].1 == old_r[ins].1);
            assert(new_r[i + 1] == old_r[ins + 1]);
        } else {
            assert(new_r[i] == old_r[i + 1]);
            assert(new_r[i + 1] == old_r[i + 2]);
        }
    };
}

/// Merging ranges `ins - 1` and `ins` across `id` adds exactly `id` to the covered identities.
///
/// Only the two merged ranges need to be non-empty, so `ranges_wf` is not in this query: with it
/// unfolded, its gap conjunct (triggered by `r[i]`, mentioning `r[i + 1]`) chains along every
/// indexed term of the membership proof.
pub(super) proof fn lemma_range_merge_both_contains(
    old_r: Seq<(ConnId, ConnId)>,
    new_r: Seq<(ConnId, ConnId)>,
    ins: int,
    id: ConnId,
)
    requires
        0 < ins < old_r.len(),
        (old_r[ins - 1].1 as int) + 1 == id as int,
        (id as int) + 1 == old_r[ins].0 as int,
        new_r =~= old_r.update(ins - 1, (old_r[ins - 1].0, old_r[ins].1)).remove(ins),
        old_r[ins - 1].0 <= old_r[ins - 1].1,
        old_r[ins].0 <= old_r[ins].1,
    ensures
        forall|x: ConnId|
            #[trigger] ranges_contains(new_r, x) <==> (ranges_contains(old_r, x) || x == id),
{
    reveal(ranges_contains);
    assert forall|x: ConnId|
        #[trigger] ranges_contains(new_r, x) <==> (ranges_contains(old_r, x) || x == id)
    by {
        if ranges_contains(new_r, x) {
            let i = choose|i: int| 0 <= i < new_r.len() && (#[trigger] new_r[i]).0 <= x <= new_r[i].1;
            if i < ins - 1 {
                assert(old_r[i] == new_r[i]);
            } else if i == ins - 1 {
                if x < id {
                    assert(old_r[ins - 1].0 <= x <= old_r[ins - 1].1);
                } else if x > id {
                    assert(old_r[ins].0 <= x <= old_r[ins].1);
                }
            } else {
                assert(old_r[i + 1] == new_r[i]);
            }
        }
        if x == id {
            assert(new_r[ins - 1].0 <= id <= new_r[ins - 1].1);
        } else if ranges_contains(old_r, x) {
            let i = choose|i: int| 0 <= i < old_r.len() && (#[trigger] old_r[i]).0 <= x <= old_r[i].1;
            if i < ins - 1 {
                assert(new_r[i] == old_r[i]);
            } else if i == ins - 1 || i == ins {
                assert(new_r[ins - 1].0 <= x <= new_r[ins - 1].1);
            } else {
                assert(new_r[i - 1] == old_r[i]);
            }
        }
    };
}

/// Merging ranges `ins - 1` and `ins` across `id`: the well-formedness and the membership are
/// proved by their own lemmas.
pub(super) proof fn lemma_range_merge_both(
    old_r: Seq<(ConnId, ConnId)>,
    new_r: Seq<(ConnId, ConnId)>,
    ins: int,
    id: ConnId,
)
    requires
        ranges_wf(old_r),
        0 < ins < old_r.len(),
        (old_r[ins - 1].1 as int) + 1 == id as int,
        (id as int) + 1 == old_r[ins].0 as int,
        new_r =~= old_r.update(ins - 1, (old_r[ins - 1].0, old_r[ins].1)).remove(ins),
    ensures
        ranges_wf(new_r),
        forall|x: ConnId|
            #[trigger] ranges_contains(new_r, x) <==> (ranges_contains(old_r, x) || x == id),
{
    lemma_range_merge_both_wf(old_r, new_r, ins, id);
    assert(old_r[ins - 1].0 <= old_r[ins - 1].1 && old_r[ins].0 <= old_r[ins].1) by {
        reveal(ranges_wf);
    };
    lemma_range_merge_both_contains(old_r, new_r, ins, id);
}

pub(super) proof fn lemma_range_merge_left(
    old_r: Seq<(ConnId, ConnId)>,
    new_r: Seq<(ConnId, ConnId)>,
    ins: int,
    id: ConnId,
)
    requires
        ranges_wf(old_r),
        0 < ins <= old_r.len(),
        (old_r[ins - 1].1 as int) + 1 == id as int,
        ins < old_r.len() ==> (id as int) + 1 < (old_r[ins].0 as int),
        new_r =~= old_r.update(ins - 1, (old_r[ins - 1].0, id)),
    ensures
        ranges_wf(new_r),
        forall|x: ConnId|
            #[trigger] ranges_contains(new_r, x) <==> (ranges_contains(old_r, x) || x == id),
{
    reveal(ranges_wf);
    reveal(ranges_contains);
    assert forall|i: int| 0 <= i < new_r.len() - 1 implies
        ((#[trigger] new_r[i]).1 as int) + 1 < (new_r[i + 1].0 as int)
    by {
        if i == ins - 1 {
            assert(new_r[i].1 == id);
            assert(new_r[i + 1] == old_r[ins]);
        }
    };
    assert forall|x: ConnId|
        #[trigger] ranges_contains(new_r, x) <==> (ranges_contains(old_r, x) || x == id)
    by {
        if ranges_contains(new_r, x) {
            let i = choose|i: int| 0 <= i < new_r.len() && (#[trigger] new_r[i]).0 <= x <= new_r[i].1;
            if i == ins - 1 {
                if x != id {
                    assert(old_r[i].0 <= x <= old_r[i].1);
                }
            } else {
                assert(old_r[i] == new_r[i]);
            }
        }
        if x == id {
            assert(new_r[ins - 1].0 <= id <= new_r[ins - 1].1);
        } else if ranges_contains(old_r, x) {
            let i = choose|i: int| 0 <= i < old_r.len() && (#[trigger] old_r[i]).0 <= x <= old_r[i].1;
            assert(new_r[i].0 <= x <= new_r[i].1);
        }
    };
}

pub(super) proof fn lemma_range_merge_right(
    old_r: Seq<(ConnId, ConnId)>,
    new_r: Seq<(ConnId, ConnId)>,
    ins: int,
    id: ConnId,
)
    requires
        ranges_wf(old_r),
        0 <= ins < old_r.len(),
        (id as int) + 1 == old_r[ins].0 as int,
        ins > 0 ==> (old_r[ins - 1].1 as int) + 1 < (id as int),
        new_r =~= old_r.update(ins, (id, old_r[ins].1)),
    ensures
        ranges_wf(new_r),
        forall|x: ConnId|
            #[trigger] ranges_contains(new_r, x) <==> (ranges_contains(old_r, x) || x == id),
{
    reveal(ranges_wf);
    reveal(ranges_contains);
    assert forall|i: int| 0 <= i < new_r.len() - 1 implies
        ((#[trigger] new_r[i]).1 as int) + 1 < (new_r[i + 1].0 as int)
    by {
        if i + 1 == ins {
            assert(new_r[i] == old_r[ins - 1]);
            assert(new_r[i + 1].0 == id);
        }
    };
    assert forall|x: ConnId|
        #[trigger] ranges_contains(new_r, x) <==> (ranges_contains(old_r, x) || x == id)
    by {
        if ranges_contains(new_r, x) {
            let i = choose|i: int| 0 <= i < new_r.len() && (#[trigger] new_r[i]).0 <= x <= new_r[i].1;
            if i == ins {
                if x != id {
                    assert(old_r[i].0 <= x <= old_r[i].1);
                }
            } else {
                assert(old_r[i] == new_r[i]);
            }
        }
        if x == id {
            assert(new_r[ins].0 <= id <= new_r[ins].1);
        } else if ranges_contains(old_r, x) {
            let i = choose|i: int| 0 <= i < old_r.len() && (#[trigger] old_r[i]).0 <= x <= old_r[i].1;
            assert(new_r[i].0 <= x <= new_r[i].1);
        }
    };
}

/// Inserting the isolated singleton range `(id, id)` at `ins` keeps the range set well formed and
/// adds exactly `id` to the covered identities.
///
/// The two conclusions are proved by separate lemmas, each in its own SMT query. `ranges_wf`'s
/// adjacency quantifier is triggered by `r[i]` and itself mentions `r[i + 1]`, so in a query that
/// knows `ranges_wf` every indexed term starts a chain of instantiations along the sequence. The
/// membership proof indexes both sequences many times but needs no well-formedness, so it is proved
/// without `ranges_wf` in context, and the well-formedness proof does not share its query with
/// those indexed terms.
pub(super) proof fn lemma_range_insert_isolated(
    old_r: Seq<(ConnId, ConnId)>,
    new_r: Seq<(ConnId, ConnId)>,
    ins: int,
    id: ConnId,
)
    requires
        ranges_wf(old_r),
        0 <= ins <= old_r.len(),
        ins > 0 ==> (old_r[ins - 1].1 as int) + 1 < (id as int),
        ins < old_r.len() ==> (id as int) + 1 < (old_r[ins].0 as int),
        new_r =~= old_r.insert(ins, (id, id)),
    ensures
        ranges_wf(new_r),
        forall|x: ConnId|
            #[trigger] ranges_contains(new_r, x) <==> (ranges_contains(old_r, x) || x == id),
{
    lemma_range_insert_isolated_wf(old_r, new_r, ins, id);
    lemma_range_insert_contains(old_r, new_r, ins, id);
}

/// Well-formedness half of [`lemma_range_insert_isolated`]: the gaps to both neighbours of `ins`
/// keep every adjacent pair of the extended sequence separated.
pub(super) proof fn lemma_range_insert_isolated_wf(
    old_r: Seq<(ConnId, ConnId)>,
    new_r: Seq<(ConnId, ConnId)>,
    ins: int,
    id: ConnId,
)
    requires
        ranges_wf(old_r),
        0 <= ins <= old_r.len(),
        ins > 0 ==> (old_r[ins - 1].1 as int) + 1 < (id as int),
        ins < old_r.len() ==> (id as int) + 1 < (old_r[ins].0 as int),
        new_r =~= old_r.insert(ins, (id, id)),
    ensures
        ranges_wf(new_r),
{
    reveal(ranges_wf);
    assert forall|i: int| 0 <= i < new_r.len() implies
        (#[trigger] new_r[i]).0 <= new_r[i].1
    by {
        if i < ins {
            assert(new_r[i] == old_r[i]);
        } else if i > ins {
            assert(new_r[i] == old_r[i - 1]);
        }
    };
    assert forall|i: int| 0 <= i < new_r.len() - 1 implies
        ((#[trigger] new_r[i]).1 as int) + 1 < (new_r[i + 1].0 as int)
    by {
        if i + 1 < ins {
            assert(new_r[i] == old_r[i]);
            assert(new_r[i + 1] == old_r[i + 1]);
        } else if i + 1 == ins {
            assert(new_r[i] == old_r[i]);
            assert(new_r[i + 1].0 == id);
        } else if i == ins {
            assert(new_r[i].1 == id);
            assert(new_r[i + 1] == old_r[ins]);
        } else {
            assert(new_r[i] == old_r[i - 1]);
            assert(new_r[i + 1] == old_r[i]);
        }
    };
}

/// Membership half of [`lemma_range_insert_isolated`]: inserting `(id, id)` at any position adds
/// exactly `id`, whatever the shape of the other ranges, so `ranges_wf` is deliberately absent.
pub(super) proof fn lemma_range_insert_contains(
    old_r: Seq<(ConnId, ConnId)>,
    new_r: Seq<(ConnId, ConnId)>,
    ins: int,
    id: ConnId,
)
    requires
        0 <= ins <= old_r.len(),
        new_r =~= old_r.insert(ins, (id, id)),
    ensures
        forall|x: ConnId|
            #[trigger] ranges_contains(new_r, x) <==> (ranges_contains(old_r, x) || x == id),
{
    assert forall|x: ConnId|
        #[trigger] ranges_contains(new_r, x) <==> (ranges_contains(old_r, x) || x == id)
    by {
        if ranges_contains(new_r, x) {
            let i = lemma_range_contains_elim(new_r, x);
            if i < ins {
                assert(old_r[i] == new_r[i]);
                lemma_range_contains_at(old_r, i, x);
            } else if i > ins {
                assert(old_r[i - 1] == new_r[i]);
                lemma_range_contains_at(old_r, i - 1, x);
            } else {
                assert(x == id);
            }
        }
        if x == id {
            lemma_range_contains_at(new_r, ins, id);
        } else if ranges_contains(old_r, x) {
            let i = lemma_range_contains_elim(old_r, x);
            if i < ins {
                assert(new_r[i] == old_r[i]);
                lemma_range_contains_at(new_r, i, x);
            } else {
                assert(new_r[i + 1] == old_r[i]);
                lemma_range_contains_at(new_r, i + 1, x);
            }
        }
    };
}

pub(super) fn range_insert(ranges: &mut Vec<(ConnId, ConnId)>, id: ConnId)
    requires
        ranges_wf(old(ranges)@),
    ensures
        ranges_wf(final(ranges)@),
        forall|x: ConnId|
            #[trigger] ranges_contains(final(ranges)@, x)
                <==> (ranges_contains(old(ranges)@, x) || x == id),
{
    proof {
        reveal(ranges_wf);
    }
    let Err(ins) = range_contains(ranges, id) else {
        return;
    };
    let old_len = ranges.len();
    let merge_left = ins > 0 && ranges[ins - 1].1 + 1 == id;
    let merge_right = ins < old_len && id + 1 == ranges[ins].0;

    if merge_left && merge_right {
        let left_lo = ranges[ins - 1].0;
        let right_hi = ranges[ins].1;
        ranges.set(ins - 1, (left_lo, right_hi));
        let _ = ranges.remove(ins);
        proof {
            lemma_range_merge_both(old(ranges)@, ranges@, ins as int, id);
        }
    } else if merge_left {
        let left_lo = ranges[ins - 1].0;
        ranges.set(ins - 1, (left_lo, id));
        proof {
            lemma_range_merge_left(old(ranges)@, ranges@, ins as int, id);
        }
    } else if merge_right {
        let right_hi = ranges[ins].1;
        ranges.set(ins, (id, right_hi));
        proof {
            lemma_range_merge_right(old(ranges)@, ranges@, ins as int, id);
        }
    } else {
        ranges.insert(ins, (id, id));
        proof {
            lemma_range_insert_isolated(old(ranges)@, ranges@, ins as int, id);
        }
    }
}

/// Whether `r` is a well-formed closed-identity range set (`ranges_wf`), as one handed across an
/// exec must be before the next image adopts it.
pub(super) fn ranges_check(r: &Vec<(ConnId, ConnId)>) -> (ok: bool)
    ensures
        ok == ranges_wf(r@),
{
    proof {
        reveal(ranges_wf);
    }
    let n = r.len();
    let mut i: usize = 0;
    while i < n
        invariant
            n == r@.len(),
            i <= n,
            forall|k: int| 0 <= k < i ==> (#[trigger] r@[k]).0 <= r@[k].1,
            forall|k: int|
                0 <= k < i && k + 1 < n ==> ((#[trigger] r@[k]).1 as int) + 1 < (r@[k + 1].0 as int),
        decreases n - i,
    {
        let (lo, hi) = r[i];
        if lo > hi {
            proof {
                reveal(ranges_wf);
                assert(!((r@[i as int]).0 <= r@[i as int].1));
            }
            return false;
        }
        if i + 1 < n {
            let next_lo = r[i + 1].0;
            if hi == u64::MAX || hi + 1 >= next_lo {
                proof {
                    reveal(ranges_wf);
                    assert(!(((r@[i as int]).1 as int) + 1 < (r@[i as int + 1].0 as int)));
                }
                return false;
            }
        }
        i += 1;
    }
    true
}

} // verus!

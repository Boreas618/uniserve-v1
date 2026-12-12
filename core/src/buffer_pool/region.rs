//! Runs of units and the regions they are taken from.
//!
//! A [`Run`] stands for a contiguous range of units of one region. A unit of a
//! region is in one place at a time: the region's free runs, the runs outside
//! the region, or a live block in the pool's arena. Every region maintains
//! verified run-disjointness, exact `free_units` accounting, and exact unit
//! conservation (`units + sum(outside) == span.1 - span.0`).

use vstd::prelude::*;

use crate::storage::Medium;

#[cfg(verus_keep_ghost)]
use super::util::{byte_interval, ranges_byte_set, ranges_wf};
use super::util::{insert_range, sat_add_u32, take_units};

verus! {

/// A contiguous range of units of one region.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), derive(serde::Serialize, serde::Deserialize))]
pub(crate) struct Run {
    pub(crate) region: u8,
    pub(crate) first: u32,
    pub(crate) count: u32,
}

impl Run {
    /// End unit (exclusive) as a mathematical integer.
    pub(crate) open spec fn end_spec(&self) -> int {
        self.first as int + self.count as int
    }

    /// Well-formedness of a run within `[span_lo, span_hi)` of `expected_region`.
    pub(crate) open spec fn wf(&self, expected_region: u8, span_lo: u32, span_hi: u32) -> bool {
        &&& self.region == expected_region
        &&& self.count > 0
        &&& span_lo as int <= self.first as int
        &&& self.end_spec() <= span_hi as int
    }

    /// Set of unit indices covered by this run.
    pub(crate) open spec fn unit_set(&self) -> ISet<int> {
        unit_interval(self.first as int, self.count as int)
    }

    pub(crate) fn region(&self) -> (res: u8)
        ensures
            res == self.region,
    {
        self.region
    }

    pub(crate) fn first(&self) -> (res: u32)
        ensures
            res == self.first,
    {
        self.first
    }

    pub(crate) fn count(&self) -> (res: u32)
        ensures
            res == self.count,
    {
        self.count
    }

    /// Splits off the first `count` units; the rest stays in `self`.
    fn split(&mut self, count: u32) -> (head: Run)
        requires
            0 < count < old(self).count,
            old(self).first as int + old(self).count as int <= u32::MAX as int,
        ensures
            head.region == old(self).region,
            head.first == old(self).first,
            head.count == count,
            final(self).region == old(self).region,
            final(self).first == (old(self).first + count) as u32,
            final(self).count == (old(self).count - count) as u32,
            head.unit_set().disjoint(final(self).unit_set()),
            head.unit_set().union(final(self).unit_set()) =~= old(self).unit_set(),
    {
        let head = Run {
            region: self.region,
            first: self.first,
            count,
        };
        self.first = self.first + count;
        self.count = self.count - count;
        head
    }
}

/// Set of integer unit indices `[first, first + count)`.
pub(crate) open spec fn unit_interval(first: int, count: int) -> ISet<int> {
    ISet::new(|u: int| first <= u < first + count)
}

/// Well-formedness of a sorted, disjoint, non-adjacent sequence of runs in a region.
pub(crate) open spec fn runs_wf(s: Seq<Run>, region_id: u8, span_lo: u32, span_hi: u32) -> bool {
    &&& forall|i: int| 0 <= i < s.len() ==> (#[trigger] s[i]).wf(region_id, span_lo, span_hi)
    &&& forall|i: int, j: int|
        #![trigger s[i], s[j]]
        0 <= i < j < s.len() ==> s[i].end_spec() < s[j].first as int
}

/// Whether unit `u` is covered by some run in `s`.
pub(crate) open spec fn runs_contains_unit(s: Seq<Run>, u: int) -> bool {
    exists|i: int| 0 <= i < s.len()
        && (#[trigger] s[i]).first as int <= u < s[i].end_spec()
}

/// Set of unit indices covered by `s`.
pub(crate) open spec fn runs_unit_set(s: Seq<Run>) -> ISet<int> {
    ISet::new(|u: int| runs_contains_unit(s, u))
}

/// Total unit count across all runs in `s`.
pub(crate) open spec fn runs_sum(s: Seq<Run>) -> int
    decreases s.len(),
{
    if s.len() == 0 {
        0
    } else {
        runs_sum(s.drop_last()) + s.last().count as int
    }
}

/// Sum of counts of a well-formed run list is bounded by its span.
pub(crate) proof fn lemma_runs_sum_bounds(s: Seq<Run>, region_id: u8, span_lo: u32, span_hi: u32)
    requires
        runs_wf(s, region_id, span_lo, span_hi),
        span_lo <= span_hi,
    ensures
        0 <= runs_sum(s) <= span_hi as int - span_lo as int,
        s.len() > 0 ==> runs_sum(s) <= s.last().end_spec() - span_lo as int,
    decreases s.len(),
{
    if s.len() == 0 {
    } else if s.len() == 1 {
        assert(s.drop_last() =~= Seq::<Run>::empty());
        assert(runs_sum(Seq::<Run>::empty()) == 0);
        assert(s.last() == s[0]);
        assert(s[0].wf(region_id, span_lo, span_hi));
    } else {
        let prefix = s.drop_last();
        let last = s.last();
        assert(runs_wf(prefix, region_id, span_lo, span_hi)) by {
            assert forall|i: int| 0 <= i < prefix.len() implies (#[trigger] prefix[i]).wf(region_id, span_lo, span_hi) by {
                assert(prefix[i] == s[i]);
            };
            assert forall|i: int, j: int|
                #![trigger prefix[i], prefix[j]]
                0 <= i < j < prefix.len() implies prefix[i].end_spec() < prefix[j].first as int
            by {
                assert(prefix[i] == s[i] && prefix[j] == s[j]);
            };
        };
        lemma_runs_sum_bounds(prefix, region_id, span_lo, span_hi);
        assert(s[s.len() - 2].end_spec() < s[s.len() - 1].first as int);
        assert(prefix.last() == s[s.len() - 2]);
        assert(last.wf(region_id, span_lo, span_hi));
    }
}

/// When a well-formed run list in `[lo, hi)` sums to `hi - lo`, it covers every unit in `[lo, hi)`.
pub(crate) proof fn lemma_full_outside_covers_span(s: Seq<Run>, id: u8, lo: u32, hi: u32)
    requires
        runs_wf(s, id, lo, hi),
        lo <= hi,
        runs_sum(s) == hi as int - lo as int,
    ensures
        forall|u: int| lo as int <= u < hi as int ==> runs_unit_set(s).contains(u),
{
    if lo == hi {
        return;
    }
    assert(s.len() >= 1);
    if s.len() >= 2 {
        let prefix = s.drop_last();
        let last = s.last();
        assert(runs_wf(prefix, id, lo, (last.first - 1) as u32)) by {
            assert forall|i: int| 0 <= i < prefix.len() implies (#[trigger] prefix[i]).wf(id, lo, (last.first - 1) as u32) by {
                assert(prefix[i] == s[i]);
                assert(s[i].end_spec() < last.first as int);
            };
            assert forall|i: int, j: int|
                #![trigger prefix[i], prefix[j]]
                0 <= i < j < prefix.len() implies prefix[i].end_spec() < prefix[j].first as int
            by {
                assert(prefix[i] == s[i] && prefix[j] == s[j]);
            };
        };
        assert(s[s.len() - 2].end_spec() < last.first as int);
        assert(lo as int <= (last.first as int) - 1);
        lemma_runs_sum_bounds(prefix, id, lo, (last.first - 1) as u32);
        assert(runs_sum(prefix) <= (last.first as int) - 1 - lo as int);
        assert(runs_sum(s) == runs_sum(prefix) + last.count as int);
        assert(last.end_spec() <= hi as int);
        assert(runs_sum(s) <= hi as int - lo as int - 1);
        assert(false);
    }
    assert(s.len() == 1);
    assert(s.drop_last() =~= Seq::<Run>::empty());
    assert(runs_sum(Seq::<Run>::empty()) == 0);
    assert(s.last() == s[0]);
    assert(s[0].count as int == hi as int - lo as int);
    assert(s[0].first == lo);
    assert(s[0].end_spec() == hi as int);
    assert forall|u: int| lo as int <= u < hi as int implies runs_unit_set(s).contains(u) by {
        assert(s[0].first as int <= u < s[0].end_spec());
        assert(runs_contains_unit(s, u));
    };
}

/// Additivity of `runs_sum` under concatenation.
pub(crate) proof fn lemma_runs_sum_concat(a: Seq<Run>, b: Seq<Run>)
    ensures
        runs_sum(a + b) == runs_sum(a) + runs_sum(b),
    decreases b.len(),
{
    if b.len() == 0 {
        assert(a + b =~= a);
    } else {
        assert((a + b).drop_last() =~= a + b.drop_last());
        assert((a + b).last() == b.last());
        lemma_runs_sum_concat(a, b.drop_last());
    }
}

/// Sum of a single-element run sequence.
pub(crate) proof fn lemma_runs_sum_single(r: Run)
    ensures
        runs_sum(seq![r]) == r.count as int,
{
    let s = seq![r];
    assert(s.drop_last() =~= Seq::<Run>::empty());
    assert(s.last() == r);
    assert(runs_sum(Seq::<Run>::empty()) == 0);
}

/// Pushing a strictly higher run onto a well-formed run list preserves `runs_wf`,
/// updates `runs_sum`, and unions `runs_unit_set`.
pub(crate) proof fn lemma_runs_push(old_s: Seq<Run>, run: Run, id: u8, lo: u32, hi: u32)
    requires
        runs_wf(old_s, id, lo, hi),
        run.wf(id, lo, hi),
        old_s.len() > 0 ==> old_s.last().end_spec() < run.first as int,
    ensures
        runs_wf(old_s.push(run), id, lo, hi),
        runs_sum(old_s.push(run)) == runs_sum(old_s) + run.count as int,
        runs_unit_set(old_s.push(run)) =~= runs_unit_set(old_s).union(run.unit_set()),
        runs_unit_set(old_s).disjoint(run.unit_set()),
{
    let new_s = old_s.push(run);
    assert(new_s.drop_last() =~= old_s);
    assert(new_s.last() == run);
    assert(runs_wf(new_s, id, lo, hi)) by {
        assert forall|a: int| 0 <= a < new_s.len() implies (#[trigger] new_s[a]).wf(id, lo, hi) by {
            if a < old_s.len() { assert(new_s[a] == old_s[a]); }
        };
        assert forall|a: int, b: int|
            #![trigger new_s[a], new_s[b]]
            0 <= a < b < new_s.len() implies new_s[a].end_spec() < new_s[b].first as int
        by {
            if b < old_s.len() {
                assert(new_s[a] == old_s[a] && new_s[b] == old_s[b]);
            } else {
                assert(new_s[b] == run);
                assert(new_s[a] == old_s[a]);
                if a < old_s.len() - 1 {
                    assert(old_s[a].end_spec() < old_s[old_s.len() - 1].first as int);
                }
            }
        };
    };
    assert(runs_unit_set(new_s) =~= runs_unit_set(old_s).union(run.unit_set())) by {
        assert forall|u: int|
            runs_unit_set(new_s).contains(u) <==> runs_unit_set(old_s).union(run.unit_set()).contains(u)
        by {
            if runs_unit_set(new_s).contains(u) {
                let k = choose|k: int| 0 <= k < new_s.len() && (#[trigger] new_s[k]).first as int <= u < new_s[k].end_spec();
                if k < old_s.len() {
                    assert(old_s[k] == new_s[k]);
                }
            }
            if runs_unit_set(old_s).contains(u) {
                let k = choose|k: int| 0 <= k < old_s.len() && (#[trigger] old_s[k]).first as int <= u < old_s[k].end_spec();
                assert(new_s[k] == old_s[k]);
                assert(runs_contains_unit(new_s, u));
            }
            if run.unit_set().contains(u) {
                assert(new_s[old_s.len() as int] == run);
                assert(runs_contains_unit(new_s, u));
            }
        };
    };
    assert(runs_unit_set(old_s).disjoint(run.unit_set())) by {
        assert forall|u: int| !(runs_unit_set(old_s).contains(u) && run.unit_set().contains(u)) by {
            if runs_unit_set(old_s).contains(u) {
                let k = choose|k: int| 0 <= k < old_s.len() && (#[trigger] old_s[k]).first as int <= u < old_s[k].end_spec();
                if k < old_s.len() - 1 {
                    assert(old_s[k].end_spec() < old_s[old_s.len() - 1].first as int);
                }
                assert(old_s[k].end_spec() < run.first as int);
            }
        };
    };
}

/// Peels off the head `s[i]` from suffix `s[i..n]` of a well-formed run list.
pub(crate) proof fn lemma_runs_tail_step(s: Seq<Run>, i: int, id: u8, lo: u32, hi: u32)
    requires
        runs_wf(s, id, lo, hi),
        lo <= hi,
        0 <= i < s.len(),
    ensures
        ({
            let run = s[i];
            let tail = s.subrange(i, s.len() as int);
            let next_tail = s.subrange(i + 1, s.len() as int);
            &&& runs_wf(next_tail, id, lo, hi)
            &&& 0 <= runs_sum(next_tail)
            &&& runs_sum(tail) == run.count as int + runs_sum(next_tail)
            &&& runs_unit_set(tail) =~= run.unit_set().union(runs_unit_set(next_tail))
            &&& run.unit_set().disjoint(runs_unit_set(next_tail))
        }),
{
    let run = s[i];
    let tail = s.subrange(i, s.len() as int);
    let next_tail = s.subrange(i + 1, s.len() as int);
    assert(tail =~= seq![run] + next_tail);
    lemma_runs_sum_concat(seq![run], next_tail);
    lemma_runs_sum_single(run);
    assert(runs_wf(next_tail, id, lo, hi)) by {
        assert forall|a: int| 0 <= a < next_tail.len() implies (#[trigger] next_tail[a]).wf(id, lo, hi) by {
            assert(next_tail[a] == s[i + 1 + a]);
        };
        assert forall|a: int, b: int|
            #![trigger next_tail[a], next_tail[b]]
            0 <= a < b < next_tail.len() implies next_tail[a].end_spec() < next_tail[b].first as int
        by {
            assert(next_tail[a] == s[i + 1 + a] && next_tail[b] == s[i + 1 + b]);
        };
    };
    lemma_runs_sum_bounds(next_tail, id, lo, hi);
    assert(runs_unit_set(tail) =~= run.unit_set().union(runs_unit_set(next_tail))) by {
        assert forall|u: int|
            runs_unit_set(tail).contains(u) <==> run.unit_set().union(runs_unit_set(next_tail)).contains(u)
        by {
            if runs_unit_set(tail).contains(u) {
                let k = choose|k: int| 0 <= k < tail.len() && (#[trigger] tail[k]).first as int <= u < tail[k].end_spec();
                if k == 0 {
                    assert(tail[0] == run);
                } else {
                    assert(next_tail[k - 1] == tail[k]);
                    assert(runs_contains_unit(next_tail, u));
                }
            }
            if run.unit_set().contains(u) {
                assert(tail[0] == run);
                assert(runs_contains_unit(tail, u));
            }
            if runs_unit_set(next_tail).contains(u) {
                let k = choose|k: int| 0 <= k < next_tail.len() && (#[trigger] next_tail[k]).first as int <= u < next_tail[k].end_spec();
                assert(tail[k + 1] == next_tail[k]);
                assert(runs_contains_unit(tail, u));
            }
        };
    };
    assert(run.unit_set().disjoint(runs_unit_set(next_tail))) by {
        assert forall|u: int| !(run.unit_set().contains(u) && runs_unit_set(next_tail).contains(u)) by {
            if runs_unit_set(next_tail).contains(u) {
                let k = choose|k: int| 0 <= k < next_tail.len() && (#[trigger] next_tail[k]).first as int <= u < next_tail[k].end_spec();
                assert(s[i].end_spec() < s[i + 1 + k].first as int);
                assert(next_tail[k] == s[i + 1 + k]);
            }
        };
    };
}

/// Two disjoint well-formed run lists in `[span_lo, span_hi)` have combined sum `<= span_hi - span_lo`.
pub(crate) proof fn lemma_disjoint_runs_sum_bound(
    a: Seq<Run>,
    b: Seq<Run>,
    region_id: u8,
    span_lo: u32,
    span_hi: u32,
)
    requires
        runs_wf(a, region_id, span_lo, span_hi),
        runs_wf(b, region_id, span_lo, span_hi),
        runs_unit_set(a).disjoint(runs_unit_set(b)),
        span_lo <= span_hi,
    ensures
        runs_sum(a) + runs_sum(b) <= span_hi as int - span_lo as int,
    decreases a.len() + b.len(),
{
    if a.len() == 0 {
        lemma_runs_sum_bounds(b, region_id, span_lo, span_hi);
    } else if b.len() == 0 {
        lemma_runs_sum_bounds(a, region_id, span_lo, span_hi);
    } else {
        let la = a.last();
        let lb = b.last();
        if la.end_spec() >= lb.end_spec() {
            // `lb` must end <= `la.first`, otherwise `lb.end - 1` lies in both `la` and `lb`.
            assert(lb.end_spec() <= la.first as int) by {
                if lb.end_spec() > la.first as int {
                    let u = lb.end_spec() - 1;
                    assert(lb.first as int <= u < lb.end_spec());
                    assert(runs_contains_unit(b, u)) by {
                        assert(b[b.len() - 1] == lb);
                    };
                    if lb.end_spec() <= la.end_spec() {
                        assert(la.first as int <= u < la.end_spec());
                        assert(runs_contains_unit(a, u)) by {
                            assert(a[a.len() - 1] == la);
                        };
                        assert(runs_unit_set(a).contains(u) && runs_unit_set(b).contains(u));
                    }
                }
            };
            let ap = a.drop_last();
            let hi2 = la.first;
            assert(runs_wf(ap, region_id, span_lo, hi2)) by {
                assert forall|i: int| 0 <= i < ap.len() implies (#[trigger] ap[i]).wf(region_id, span_lo, hi2) by {
                    assert(ap[i] == a[i]);
                    assert(a[i].end_spec() < a[a.len() - 1].first as int);
                };
                assert forall|i: int, j: int|
                    #![trigger ap[i], ap[j]]
                    0 <= i < j < ap.len() implies ap[i].end_spec() < ap[j].first as int
                by {
                    assert(ap[i] == a[i] && ap[j] == a[j]);
                };
            };
            assert(runs_wf(b, region_id, span_lo, hi2)) by {
                assert forall|i: int| 0 <= i < b.len() implies (#[trigger] b[i]).wf(region_id, span_lo, hi2) by {
                    if i < b.len() - 1 {
                        assert(b[i].end_spec() < b[b.len() - 1].first as int);
                    }
                };
            };
            assert(runs_unit_set(ap).disjoint(runs_unit_set(b))) by {
                assert forall|u: int| !(runs_unit_set(ap).contains(u) && runs_unit_set(b).contains(u)) by {
                    if runs_unit_set(ap).contains(u) {
                        let k = choose|k: int| 0 <= k < ap.len() && (#[trigger] ap[k]).first as int <= u < ap[k].end_spec();
                        assert(a[k] == ap[k]);
                        assert(runs_unit_set(a).contains(u));
                    }
                };
            };
            lemma_disjoint_runs_sum_bound(ap, b, region_id, span_lo, hi2);
        } else {
            // Symmetric case: `lb.end_spec() > la.end_spec()`, so `la.end_spec() <= lb.first`.
            assert(la.end_spec() <= lb.first as int) by {
                if la.end_spec() > lb.first as int {
                    let u = la.end_spec() - 1;
                    assert(la.first as int <= u < la.end_spec());
                    assert(runs_contains_unit(a, u)) by {
                        assert(a[a.len() - 1] == la);
                    };
                    assert(lb.first as int <= u < lb.end_spec());
                    assert(runs_contains_unit(b, u)) by {
                        assert(b[b.len() - 1] == lb);
                    };
                    assert(runs_unit_set(a).contains(u) && runs_unit_set(b).contains(u));
                }
            };
            let bp = b.drop_last();
            let hi2 = lb.first;
            assert(runs_wf(a, region_id, span_lo, hi2)) by {
                assert forall|i: int| 0 <= i < a.len() implies (#[trigger] a[i]).wf(region_id, span_lo, hi2) by {
                    if i < a.len() - 1 {
                        assert(a[i].end_spec() < a[a.len() - 1].first as int);
                    }
                };
            };
            assert(runs_wf(bp, region_id, span_lo, hi2)) by {
                assert forall|i: int| 0 <= i < bp.len() implies (#[trigger] bp[i]).wf(region_id, span_lo, hi2) by {
                    assert(bp[i] == b[i]);
                    assert(b[i].end_spec() < b[b.len() - 1].first as int);
                };
                assert forall|i: int, j: int|
                    #![trigger bp[i], bp[j]]
                    0 <= i < j < bp.len() implies bp[i].end_spec() < bp[j].first as int
                by {
                    assert(bp[i] == b[i] && bp[j] == b[j]);
                };
            };
            assert(runs_unit_set(a).disjoint(runs_unit_set(bp))) by {
                assert forall|u: int| !(runs_unit_set(a).contains(u) && runs_unit_set(bp).contains(u)) by {
                    if runs_unit_set(bp).contains(u) {
                        let k = choose|k: int| 0 <= k < bp.len() && (#[trigger] bp[k]).first as int <= u < bp[k].end_spec();
                        assert(b[k] == bp[k]);
                        assert(runs_unit_set(b).contains(u));
                    }
                };
            };
            lemma_disjoint_runs_sum_bound(a, bp, region_id, span_lo, hi2);
        }
    }
}

/// Proof helper 1 for [`insert_joined`]: `runs_sum`.
proof fn lemma_insert_joined_sum(
    old_s: Seq<Run>,
    new_s: Seq<Run>,
    run: Run,
    merged: Run,
    pos: int,
    keep_left: int,
    skip_right: int,
    merge_prev: bool,
    merge_next: bool,
)
    requires
        0 <= pos <= old_s.len(),
        merge_prev ==> pos > 0,
        merge_next ==> pos < old_s.len(),
        keep_left == (if merge_prev { pos - 1 } else { pos }),
        skip_right == (if merge_next { pos + 1 } else { pos }),
        merged.count as int == run.count as int
            + (if merge_prev { old_s[pos - 1].count as int } else { 0 })
            + (if merge_next { old_s[pos].count as int } else { 0 }),
        new_s.len() == keep_left + 1 + (old_s.len() - skip_right),
        forall|k: int| 0 <= k < keep_left ==> new_s[k] == old_s[k],
        new_s[keep_left] == merged,
        forall|k: int| skip_right <= k < old_s.len() ==> new_s[keep_left + 1 + (k - skip_right)] == old_s[k],
    ensures
        runs_sum(new_s) == runs_sum(old_s) + run.count as int,
{
    let left_seq = old_s.subrange(0, keep_left);
    let mid_old = old_s.subrange(keep_left, skip_right);
    let right_seq = old_s.subrange(skip_right, old_s.len() as int);
    assert(old_s =~= (left_seq + mid_old) + right_seq);
    assert(new_s =~= (left_seq + seq![merged]) + right_seq);

    lemma_runs_sum_concat(left_seq + mid_old, right_seq);
    lemma_runs_sum_concat(left_seq, mid_old);
    lemma_runs_sum_concat(left_seq + seq![merged], right_seq);
    lemma_runs_sum_concat(left_seq, seq![merged]);
    lemma_runs_sum_single(merged);

    if !merge_prev && !merge_next {
        assert(mid_old.len() == 0);
        assert(runs_sum(mid_old) == 0);
    } else if merge_prev && !merge_next {
        assert(mid_old =~= seq![old_s[pos - 1]]);
        lemma_runs_sum_single(old_s[pos - 1]);
    } else if !merge_prev && merge_next {
        assert(mid_old =~= seq![old_s[pos]]);
        lemma_runs_sum_single(old_s[pos]);
    } else {
        let r1 = old_s[pos - 1];
        let r2 = old_s[pos];
        assert(mid_old =~= seq![r1] + seq![r2]);
        lemma_runs_sum_concat(seq![r1], seq![r2]);
        lemma_runs_sum_single(r1);
        lemma_runs_sum_single(r2);
    }
}

/// Proof helper 2 for [`insert_joined`]: `runs_wf`.
proof fn lemma_insert_joined_wf(
    old_s: Seq<Run>,
    new_s: Seq<Run>,
    run: Run,
    merged: Run,
    region_id: u8,
    span_lo: u32,
    span_hi: u32,
    pos: int,
    keep_left: int,
    skip_right: int,
    merge_prev: bool,
    merge_next: bool,
)
    requires
        runs_wf(old_s, region_id, span_lo, span_hi),
        run.wf(region_id, span_lo, span_hi),
        0 <= pos <= old_s.len(),
        forall|k: int| 0 <= k < pos ==> old_s[k].end_spec() <= run.first as int,
        forall|k: int| pos <= k < old_s.len() ==> run.end_spec() <= old_s[k].first as int,
        merge_prev <==> (pos > 0 && old_s[pos - 1].end_spec() == run.first as int),
        merge_next <==> (pos < old_s.len() && run.end_spec() == old_s[pos].first as int),
        keep_left == (if merge_prev { pos - 1 } else { pos }),
        skip_right == (if merge_next { pos + 1 } else { pos }),
        merged.region == region_id,
        merged.first == (if merge_prev { old_s[pos - 1].first } else { run.first }),
        merged.count as int == run.count as int
            + (if merge_prev { old_s[pos - 1].count as int } else { 0 })
            + (if merge_next { old_s[pos].count as int } else { 0 }),
        new_s.len() == keep_left + 1 + (old_s.len() - skip_right),
        forall|k: int| 0 <= k < keep_left ==> new_s[k] == old_s[k],
        new_s[keep_left] == merged,
        forall|k: int| skip_right <= k < old_s.len() ==> new_s[keep_left + 1 + (k - skip_right)] == old_s[k],
    ensures
        runs_wf(new_s, region_id, span_lo, span_hi),
{
    assert(merged.wf(region_id, span_lo, span_hi));
    assert forall|a: int| 0 <= a < new_s.len() implies (#[trigger] new_s[a]).wf(region_id, span_lo, span_hi) by {
        if a < keep_left {
            assert(new_s[a] == old_s[a]);
        } else if a == keep_left {
            assert(new_s[a] == merged);
        } else {
            assert(new_s[a] == old_s[skip_right + (a - keep_left - 1)]);
        }
    };
    assert forall|a: int, b: int|
        #![trigger new_s[a], new_s[b]]
        0 <= a < b < new_s.len() implies new_s[a].end_spec() < new_s[b].first as int
    by {
        if b < keep_left {
            assert(new_s[a] == old_s[a] && new_s[b] == old_s[b]);
        } else if b == keep_left {
            assert(new_s[a] == old_s[a]);
            if merge_prev {
                assert(old_s[a].end_spec() < old_s[pos - 1].first as int);
            } else {
                assert(old_s[a].end_spec() <= run.first as int);
                if a < pos - 1 {
                    assert(old_s[a].end_spec() < old_s[pos - 1].first as int);
                }
            }
        } else if a == keep_left {
            let rb = skip_right + (b - keep_left - 1);
            assert(new_s[b] == old_s[rb]);
            if merge_next {
                assert(old_s[pos].end_spec() < old_s[rb].first as int);
            } else {
                assert(run.end_spec() <= old_s[rb].first as int);
                if rb > pos {
                    assert(old_s[pos].end_spec() < old_s[rb].first as int);
                }
            }
        } else if a > keep_left {
            let ra = skip_right + (a - keep_left - 1);
            let rb = skip_right + (b - keep_left - 1);
            assert(new_s[a] == old_s[ra] && new_s[b] == old_s[rb]);
        } else {
            let rb = skip_right + (b - keep_left - 1);
            assert(new_s[a] == old_s[a] && new_s[b] == old_s[rb]);
            assert(a < rb);
        }
    };
}

/// Proof helper 3 for [`insert_joined`]: `runs_unit_set`.
proof fn lemma_insert_joined_set(
    old_s: Seq<Run>,
    new_s: Seq<Run>,
    run: Run,
    merged: Run,
    pos: int,
    keep_left: int,
    skip_right: int,
    merge_prev: bool,
    merge_next: bool,
)
    requires
        0 <= pos <= old_s.len(),
        merge_prev ==> (pos > 0 && old_s[pos - 1].end_spec() == run.first as int),
        merge_next ==> (pos < old_s.len() && run.end_spec() == old_s[pos].first as int),
        keep_left == (if merge_prev { pos - 1 } else { pos }),
        skip_right == (if merge_next { pos + 1 } else { pos }),
        merged.first == (if merge_prev { old_s[pos - 1].first } else { run.first }),
        merged.count as int == run.count as int
            + (if merge_prev { old_s[pos - 1].count as int } else { 0 })
            + (if merge_next { old_s[pos].count as int } else { 0 }),
        new_s.len() == keep_left + 1 + (old_s.len() - skip_right),
        forall|k: int| 0 <= k < keep_left ==> new_s[k] == old_s[k],
        new_s[keep_left] == merged,
        forall|k: int| skip_right <= k < old_s.len() ==> new_s[keep_left + 1 + (k - skip_right)] == old_s[k],
    ensures
        runs_unit_set(new_s) =~= runs_unit_set(old_s).union(run.unit_set()),
{
    assert forall|u: int|
        runs_unit_set(new_s).contains(u) <==> runs_unit_set(old_s).union(run.unit_set()).contains(u)
    by {
        if runs_unit_set(new_s).contains(u) {
            let idx = choose|idx: int| 0 <= idx < new_s.len()
                && (#[trigger] new_s[idx]).first as int <= u < new_s[idx].end_spec();
            if idx < keep_left {
                assert(old_s[idx] == new_s[idx]);
            } else if idx > keep_left {
                let ridx = skip_right + (idx - keep_left - 1);
                assert(old_s[ridx] == new_s[idx]);
            } else {
                if run.first as int <= u < run.end_spec() {
                    assert(run.unit_set().contains(u));
                } else if u < run.first as int {
                    assert(merge_prev);
                    assert(old_s[pos - 1].first as int <= u < old_s[pos - 1].end_spec());
                    assert(runs_contains_unit(old_s, u));
                } else {
                    assert(merge_next);
                    assert(old_s[pos].first as int <= u < old_s[pos].end_spec());
                    assert(runs_contains_unit(old_s, u));
                }
            }
        }
        if runs_unit_set(old_s).union(run.unit_set()).contains(u) {
            if run.unit_set().contains(u) {
                assert(new_s[keep_left].first as int <= u < new_s[keep_left].end_spec());
                assert(runs_contains_unit(new_s, u));
            } else {
                let idx = choose|idx: int| 0 <= idx < old_s.len()
                    && (#[trigger] old_s[idx]).first as int <= u < old_s[idx].end_spec();
                if idx < keep_left {
                    assert(new_s[idx] == old_s[idx]);
                    assert(runs_contains_unit(new_s, u));
                } else if idx >= skip_right {
                    let oidx = keep_left + 1 + (idx - skip_right);
                    assert(new_s[oidx] == old_s[idx]);
                    assert(runs_contains_unit(new_s, u));
                } else {
                    assert(new_s[keep_left].first as int <= u < new_s[keep_left].end_spec());
                    assert(runs_contains_unit(new_s, u));
                }
            }
        }
    };
}

/// Inserts a run disjoint from `runs` into a sorted, non-adjacent list of runs, joining
/// immediate neighbours.
fn insert_joined(
    runs: &mut Vec<Run>,
    run: Run,
    Ghost(span_lo): Ghost<u32>,
    Ghost(span_hi): Ghost<u32>,
)
    requires
        runs_wf(old(runs)@, run.region, span_lo, span_hi),
        run.wf(run.region, span_lo, span_hi),
        runs_unit_set(old(runs)@).disjoint(run.unit_set()),
    ensures
        runs_wf(final(runs)@, run.region, span_lo, span_hi),
        runs_unit_set(final(runs)@) =~= runs_unit_set(old(runs)@).union(run.unit_set()),
        runs_sum(final(runs)@) == runs_sum(old(runs)@) + run.count as int,
{
    let ghost region_id = run.region;
    let ghost old_s = runs@;
    let mut pos: usize = 0;
    while pos < runs.len() && runs[pos].first < run.first
        invariant
            runs_wf(runs@, region_id, span_lo, span_hi),
            run.wf(region_id, span_lo, span_hi),
            runs_unit_set(runs@).disjoint(run.unit_set()),
            0 <= pos <= runs@.len(),
            forall|k: int| 0 <= k < pos as int ==> runs@[k].first < run.first,
        decreases runs@.len() - pos,
    {
        pos = pos + 1;
    }

    proof {
        assert forall|k: int| 0 <= k < pos as int implies old_s[k].end_spec() <= run.first as int by {
            if old_s[k].end_spec() > run.first as int {
                let u = run.first as int;
                assert(old_s[k].first as int <= u < old_s[k].end_spec());
                assert(runs_unit_set(old_s).contains(u) && run.unit_set().contains(u));
            }
        };
        assert forall|k: int| pos as int <= k < old_s.len() implies run.end_spec() <= old_s[k].first as int by {
            if k > pos as int {
                assert(old_s[pos as int].end_spec() < old_s[k].first as int);
            }
            assert(old_s[k].first >= run.first);
            if (old_s[k].first as int) < run.end_spec() {
                let u = old_s[k].first as int;
                assert(old_s[k].first as int <= u < old_s[k].end_spec());
                assert(run.first as int <= u < run.end_spec());
                assert(runs_unit_set(old_s).contains(u) && run.unit_set().contains(u));
            }
        };
    }

    let merge_prev = pos > 0 && runs[pos - 1].first + runs[pos - 1].count == run.first;
    let merge_next = pos < runs.len() && run.first + run.count == runs[pos].first;

    let mut merged_first = run.first;
    let mut merged_count = run.count;
    let keep_left: usize = if merge_prev {
        merged_first = runs[pos - 1].first;
        merged_count = runs[pos - 1].count + merged_count;
        pos - 1
    } else {
        pos
    };
    let skip_right: usize = if merge_next {
        merged_count = merged_count + runs[pos].count;
        pos + 1
    } else {
        pos
    };

    let merged = Run {
        region: run.region,
        first: merged_first,
        count: merged_count,
    };

    let mut out: Vec<Run> = Vec::new();
    let mut i: usize = 0;
    while i < keep_left
        invariant
            0 <= i <= keep_left <= skip_right <= runs@.len(),
            out@.len() == i as int,
            forall|k: int| 0 <= k < i as int ==> out@[k] == runs@[k],
        decreases keep_left - i,
    {
        out.push(runs[i]);
        i = i + 1;
    }
    out.push(merged);
    let mut j: usize = skip_right;
    while j < runs.len()
        invariant
            0 <= keep_left <= skip_right <= j <= runs@.len(),
            out@.len() == keep_left as int + 1 + (j as int - skip_right as int),
            forall|k: int| 0 <= k < keep_left as int ==> out@[k] == runs@[k],
            out@[keep_left as int] == merged,
            forall|k: int| skip_right as int <= k < j as int ==>
                out@[keep_left as int + 1 + (k - skip_right as int)] == runs@[k],
        decreases runs@.len() - j,
    {
        out.push(runs[j]);
        j = j + 1;
    }

    proof {
        lemma_insert_joined_sum(
            old_s,
            out@,
            run,
            merged,
            pos as int,
            keep_left as int,
            skip_right as int,
            merge_prev,
            merge_next,
        );
        lemma_insert_joined_wf(
            old_s,
            out@,
            run,
            merged,
            region_id,
            span_lo,
            span_hi,
            pos as int,
            keep_left as int,
            skip_right as int,
            merge_prev,
            merge_next,
        );
        lemma_insert_joined_set(
            old_s,
            out@,
            run,
            merged,
            pos as int,
            keep_left as int,
            skip_right as int,
            merge_prev,
            merge_next,
        );
    }

    *runs = out;
}

/// Combined post-step proof for carving a sub-run `taken` out of `old_s[idx]`.
proof fn lemma_carve_run_post(
    old_s: Seq<Run>,
    new_s: Seq<Run>,
    outside: Seq<Run>,
    idx: int,
    taken: Run,
    id: u8,
    lo: u32,
    hi: u32,
)
    requires
        runs_wf(old_s, id, lo, hi),
        runs_unit_set(old_s).disjoint(runs_unit_set(outside)),
        0 <= idx < old_s.len(),
        taken.region == id,
        taken.count > 0,
        old_s[idx].first <= taken.first,
        taken.end_spec() <= old_s[idx].end_spec(),
        ({
            let orig = old_s[idx];
            let has_left = taken.first > orig.first;
            let has_right = taken.end_spec() < orig.end_spec();
            let added: int = (if has_left { 1int } else { 0int }) + (if has_right { 1int } else { 0int });
            &&& new_s.len() == old_s.len() - 1 + added
            &&& forall|k: int| 0 <= k < idx ==> new_s[k] == old_s[k]
            &&& forall|k: int| idx + 1 <= k < old_s.len() ==> new_s[k - 1 + added] == old_s[k]
            &&& (has_left ==> new_s[idx] == Run { region: orig.region, first: orig.first, count: (taken.first - orig.first) as u32 })
            &&& (has_right ==> new_s[idx + (if has_left { 1int } else { 0int })] == Run {
                region: orig.region,
                first: (taken.first + taken.count) as u32,
                count: (orig.end_spec() - taken.end_spec()) as u32,
            })
        }),
    ensures
        runs_sum(new_s) == runs_sum(old_s) - taken.count as int,
        runs_wf(new_s, id, lo, hi),
        taken.wf(id, lo, hi),
        taken.unit_set().subset_of(runs_unit_set(old_s)),
        runs_unit_set(new_s) =~= runs_unit_set(old_s).difference(taken.unit_set()),
        0 <= runs_sum(new_s) <= hi as int - lo as int,
        runs_unit_set(new_s).disjoint(runs_unit_set(outside)),
{
    lemma_carve_run_sum(old_s, new_s, idx, taken);
    lemma_carve_run_wf(old_s, new_s, idx, taken, id, lo, hi);
    lemma_carve_run_set(old_s, new_s, idx, taken, id, lo, hi);
    lemma_runs_sum_bounds(new_s, id, lo, hi);
    assert(runs_unit_set(new_s).disjoint(runs_unit_set(outside))) by {
        assert forall|u: int| !(runs_unit_set(new_s).contains(u) && runs_unit_set(outside).contains(u)) by {
            if runs_unit_set(new_s).contains(u) {
                assert(runs_unit_set(old_s).contains(u));
            }
        };
    };
}

/// Proof helper 1 for carving sub-run `taken` out of `old_s[idx]`: `runs_sum`.
proof fn lemma_carve_run_sum(
    old_s: Seq<Run>,
    new_s: Seq<Run>,
    idx: int,
    taken: Run,
)
    requires
        0 <= idx < old_s.len(),
        taken.count > 0,
        old_s[idx].first <= taken.first,
        taken.end_spec() <= old_s[idx].end_spec(),
        ({
            let orig = old_s[idx];
            let has_left = taken.first > orig.first;
            let has_right = taken.end_spec() < orig.end_spec();
            let added: int = (if has_left { 1int } else { 0int }) + (if has_right { 1int } else { 0int });
            &&& new_s.len() == old_s.len() - 1 + added
            &&& forall|k: int| 0 <= k < idx ==> new_s[k] == old_s[k]
            &&& forall|k: int| idx + 1 <= k < old_s.len() ==> new_s[k - 1 + added] == old_s[k]
            &&& (has_left ==> new_s[idx] == Run { region: orig.region, first: orig.first, count: (taken.first - orig.first) as u32 })
            &&& (has_right ==> new_s[idx + (if has_left { 1int } else { 0int })] == Run {
                region: orig.region,
                first: (taken.first + taken.count) as u32,
                count: (orig.end_spec() - taken.end_spec()) as u32,
            })
        }),
    ensures
        runs_sum(new_s) == runs_sum(old_s) - taken.count as int,
{
    let orig = old_s[idx];
    let has_left = taken.first > orig.first;
    let has_right = taken.end_spec() < orig.end_spec();
    let added: int = (if has_left { 1int } else { 0int }) + (if has_right { 1int } else { 0int });
    let left_seq = old_s.subrange(0, idx);
    let right_seq = old_s.subrange(idx + 1, old_s.len() as int);
    let mid_new = new_s.subrange(idx, idx + added);
    assert(old_s =~= (left_seq + seq![orig]) + right_seq);
    assert(new_s =~= (left_seq + mid_new) + right_seq);

    lemma_runs_sum_concat(left_seq + seq![orig], right_seq);
    lemma_runs_sum_concat(left_seq, seq![orig]);
    lemma_runs_sum_single(orig);
    lemma_runs_sum_concat(left_seq + mid_new, right_seq);
    lemma_runs_sum_concat(left_seq, mid_new);

    if !has_left && !has_right {
        assert(mid_new.len() == 0);
        assert(runs_sum(mid_new) == 0);
    } else if has_left && !has_right {
        let lr = Run { region: orig.region, first: orig.first, count: (taken.first - orig.first) as u32 };
        assert(mid_new =~= seq![lr]);
        lemma_runs_sum_single(lr);
    } else if !has_left && has_right {
        let rr = Run { region: orig.region, first: (taken.first + taken.count) as u32, count: (orig.end_spec() - taken.end_spec()) as u32 };
        assert(mid_new =~= seq![rr]);
        lemma_runs_sum_single(rr);
    } else {
        let lr = Run { region: orig.region, first: orig.first, count: (taken.first - orig.first) as u32 };
        let rr = Run { region: orig.region, first: (taken.first + taken.count) as u32, count: (orig.end_spec() - taken.end_spec()) as u32 };
        assert(mid_new =~= seq![lr] + seq![rr]);
        lemma_runs_sum_concat(seq![lr], seq![rr]);
        lemma_runs_sum_single(lr);
        lemma_runs_sum_single(rr);
    }
}

/// Proof helper 2 for carving sub-run `taken` out of `old_s[idx]`: `runs_wf`.
proof fn lemma_carve_run_wf(
    old_s: Seq<Run>,
    new_s: Seq<Run>,
    idx: int,
    taken: Run,
    id: u8,
    lo: u32,
    hi: u32,
)
    requires
        runs_wf(old_s, id, lo, hi),
        0 <= idx < old_s.len(),
        taken.region == id,
        taken.count > 0,
        old_s[idx].first <= taken.first,
        taken.end_spec() <= old_s[idx].end_spec(),
        ({
            let orig = old_s[idx];
            let has_left = taken.first > orig.first;
            let has_right = taken.end_spec() < orig.end_spec();
            let added: int = (if has_left { 1int } else { 0int }) + (if has_right { 1int } else { 0int });
            &&& new_s.len() == old_s.len() - 1 + added
            &&& forall|k: int| 0 <= k < idx ==> new_s[k] == old_s[k]
            &&& forall|k: int| idx + 1 <= k < old_s.len() ==> new_s[k - 1 + added] == old_s[k]
            &&& (has_left ==> new_s[idx] == Run { region: orig.region, first: orig.first, count: (taken.first - orig.first) as u32 })
            &&& (has_right ==> new_s[idx + (if has_left { 1int } else { 0int })] == Run {
                region: orig.region,
                first: (taken.first + taken.count) as u32,
                count: (orig.end_spec() - taken.end_spec()) as u32,
            })
        }),
    ensures
        runs_wf(new_s, id, lo, hi),
        taken.wf(id, lo, hi),
{
    let orig = old_s[idx];
    let has_left = taken.first > orig.first;
    let has_right = taken.end_spec() < orig.end_spec();
    let added: int = (if has_left { 1int } else { 0int }) + (if has_right { 1int } else { 0int });
    assert forall|a: int| 0 <= a < new_s.len() implies (#[trigger] new_s[a]).wf(id, lo, hi) by {
        if a < idx {
            assert(new_s[a] == old_s[a]);
        } else if a >= idx + added {
            assert(new_s[a] == old_s[a + 1 - added]);
        }
    };
    assert forall|a: int, b: int|
        #![trigger new_s[a], new_s[b]]
        0 <= a < b < new_s.len() implies new_s[a].end_spec() < new_s[b].first as int
    by {
        if b < idx {
            assert(new_s[a] == old_s[a] && new_s[b] == old_s[b]);
        } else if a >= idx + added {
            assert(new_s[a] == old_s[a + 1 - added] && new_s[b] == old_s[b + 1 - added]);
        } else if a < idx && b >= idx + added {
            assert(new_s[a] == old_s[a] && new_s[b] == old_s[b + 1 - added]);
        } else if a < idx {
            assert(new_s[a] == old_s[a]);
            assert(old_s[a].end_spec() < old_s[idx].first as int);
        } else if b >= idx + added {
            assert(new_s[b] == old_s[b + 1 - added]);
            assert(old_s[idx].end_spec() < old_s[b + 1 - added].first as int);
        } else {
            assert(has_left && has_right && a == idx && b == idx + 1);
        }
    };
}

/// Proof helper 3 for carving sub-run `taken` out of `old_s[idx]`: `runs_unit_set`.
proof fn lemma_carve_run_set(
    old_s: Seq<Run>,
    new_s: Seq<Run>,
    idx: int,
    taken: Run,
    id: u8,
    lo: u32,
    hi: u32,
)
    requires
        runs_wf(old_s, id, lo, hi),
        0 <= idx < old_s.len(),
        taken.count > 0,
        old_s[idx].first <= taken.first,
        taken.end_spec() <= old_s[idx].end_spec(),
        ({
            let orig = old_s[idx];
            let has_left = taken.first > orig.first;
            let has_right = taken.end_spec() < orig.end_spec();
            let added: int = (if has_left { 1int } else { 0int }) + (if has_right { 1int } else { 0int });
            &&& new_s.len() == old_s.len() - 1 + added
            &&& forall|k: int| 0 <= k < idx ==> new_s[k] == old_s[k]
            &&& forall|k: int| idx + 1 <= k < old_s.len() ==> new_s[k - 1 + added] == old_s[k]
            &&& (has_left ==> new_s[idx] == Run { region: orig.region, first: orig.first, count: (taken.first - orig.first) as u32 })
            &&& (has_right ==> new_s[idx + (if has_left { 1int } else { 0int })] == Run {
                region: orig.region,
                first: (taken.first + taken.count) as u32,
                count: (orig.end_spec() - taken.end_spec()) as u32,
            })
        }),
    ensures
        taken.unit_set().subset_of(runs_unit_set(old_s)),
        runs_unit_set(new_s) =~= runs_unit_set(old_s).difference(taken.unit_set()),
{
    let orig = old_s[idx];
    let has_left = taken.first > orig.first;
    let has_right = taken.end_spec() < orig.end_spec();
    let added: int = (if has_left { 1int } else { 0int }) + (if has_right { 1int } else { 0int });
    assert forall|u: int| taken.unit_set().contains(u) implies runs_unit_set(old_s).contains(u) by {
        assert(old_s[idx] == orig);
    };
    assert forall|u: int|
        runs_unit_set(new_s).contains(u)
            <==> runs_unit_set(old_s).difference(taken.unit_set()).contains(u)
    by {
        if runs_unit_set(new_s).contains(u) {
            let k = choose|k: int| 0 <= k < new_s.len() && (#[trigger] new_s[k]).first as int <= u < new_s[k].end_spec();
            if k < idx {
                assert(old_s[k] == new_s[k]);
                assert(old_s[k].end_spec() < orig.first as int);
            } else if k >= idx + added {
                let ok = k + 1 - added;
                assert(old_s[ok] == new_s[k]);
                assert(orig.end_spec() < old_s[ok].first as int);
            } else {
                assert(orig.first as int <= u < orig.end_spec());
                assert(!taken.unit_set().contains(u));
            }
        }
        if runs_unit_set(old_s).difference(taken.unit_set()).contains(u) {
            let k = choose|k: int| 0 <= k < old_s.len() && (#[trigger] old_s[k]).first as int <= u < old_s[k].end_spec();
            if k < idx {
                assert(new_s[k] == old_s[k]);
                assert(runs_contains_unit(new_s, u));
            } else if k > idx {
                assert(new_s[k - 1 + added] == old_s[k]);
                assert(runs_contains_unit(new_s, u));
            } else {
                if u < taken.first as int {
                    assert(has_left);
                    assert(new_s[idx].first as int <= u < new_s[idx].end_spec());
                    assert(runs_contains_unit(new_s, u));
                } else {
                    assert(u >= taken.end_spec());
                    assert(has_right);
                    let rpos = idx + (if has_left { 1int } else { 0int });
                    assert(new_s[rpos].first as int <= u < new_s[rpos].end_spec());
                    assert(runs_contains_unit(new_s, u));
                }
            }
        }
    };
}

/// The memory blocks are taken from, on one tier and in one layout.
/// Whether `s` is a well-formed run list of region `region_id` in `[lo, hi)`: every run of
/// that region, non-empty and inside the span, and the runs ascending, disjoint and
/// non-adjacent.
pub(crate) fn runs_well_formed(s: &Vec<Run>, region_id: u8, lo: u32, hi: u32) -> (res: bool)
    ensures
        res ==> runs_wf(s@, region_id, lo, hi),
{
    let mut i: usize = 0;
    while i < s.len()
        invariant
            0 <= i <= s@.len(),
            forall|k: int| 0 <= k < i ==> (#[trigger] s@[k]).wf(region_id, lo, hi),
            forall|a: int, b: int|
                #![trigger s@[a], s@[b]]
                0 <= a < b < i ==> s@[a].end_spec() < s@[b].first as int,
        decreases s@.len() - i,
    {
        let run = s[i];
        if run.region != region_id || run.count == 0 || run.first < lo
            || run.first as u64 + run.count as u64 > hi as u64
        {
            return false;
        }
        if i > 0 && s[i - 1].first as u64 + s[i - 1].count as u64 >= run.first as u64 {
            return false;
        }
        proof {
            assert forall|a: int, b: int|
                #![trigger s@[a], s@[b]]
                0 <= a < b < i + 1 implies s@[a].end_spec() < s@[b].first as int
            by {
                if b == i as int && a < i - 1 {
                    assert(s@[a].end_spec() < s@[i - 1].first as int);
                    assert(s@[i - 1].wf(region_id, lo, hi));
                }
            };
        }
        i = i + 1;
    }
    true
}

/// Whether a run of `s` shares a unit with `[first, first + count)`, by a binary search of the
/// ascending ends of `s`'s runs: `s` is ascending, disjoint, and of non-empty runs.
pub(crate) fn runs_overlap(s: &Vec<Run>, first: u32, count: u32) -> (res: bool)
    requires
        forall|k: int| 0 <= k < s@.len() ==> (#[trigger] s@[k]).count > 0,
        forall|a: int, b: int|
            #![trigger s@[a], s@[b]]
            0 <= a < b < s@.len() ==> s@[a].end_spec() < s@[b].first as int,
    ensures
        !res ==> unit_interval(first as int, count as int).disjoint(runs_unit_set(s@)),
{
    // `lo` is the first run that ends past `first`: every run before it ends at or before it.
    let mut lo: usize = 0;
    let mut hi: usize = s.len();
    while lo < hi
        invariant
            0 <= lo <= hi <= s@.len(),
            forall|k: int| 0 <= k < s@.len() ==> (#[trigger] s@[k]).count > 0,
            forall|a: int, b: int|
                #![trigger s@[a], s@[b]]
                0 <= a < b < s@.len() ==> s@[a].end_spec() < s@[b].first as int,
            forall|k: int| 0 <= k < lo ==> (#[trigger] s@[k]).end_spec() <= first as int,
            forall|k: int| hi <= k < s@.len() ==> (#[trigger] s@[k]).end_spec() > first as int,
        decreases hi - lo,
    {
        let mid = lo + (hi - lo) / 2;
        if s[mid].first as u64 + s[mid].count as u64 <= first as u64 {
            proof {
                assert forall|k: int| 0 <= k < mid + 1 implies (#[trigger] s@[k]).end_spec() <= first as int by {
                    if k < mid {
                        assert(s@[k].end_spec() < s@[mid as int].first as int);
                    }
                };
            }
            lo = mid + 1;
        } else {
            proof {
                assert forall|k: int| mid <= k < s@.len() implies (#[trigger] s@[k]).end_spec() > first as int by {
                    if k > mid {
                        assert(s@[mid as int].end_spec() < s@[k].first as int);
                    }
                };
            }
            hi = mid;
        }
    }
    if lo < s.len() && (s[lo].first as u64) < first as u64 + count as u64 {
        return true;
    }
    proof {
        assert forall|u: int|
            !(unit_interval(first as int, count as int).contains(u) && runs_unit_set(s@).contains(u))
        by {
            if unit_interval(first as int, count as int).contains(u) && runs_unit_set(s@).contains(u) {
                let k = choose|k: int| 0 <= k < s@.len() && (#[trigger] s@[k]).first as int <= u < s@[k].end_spec();
                if k < lo {
                    assert(s@[k].end_spec() <= first as int);
                } else if k > lo {
                    assert(s@[lo as int].end_spec() < s@[k].first as int);
                }
            }
        };
    }
    false
}

/// The units of a well-formed run list of region `region_id` in `[lo, hi)`.
pub(crate) fn runs_total(s: &Vec<Run>, Ghost(region_id): Ghost<u8>, Ghost(lo): Ghost<u32>, Ghost(hi): Ghost<u32>) -> (res: u32)
    requires
        runs_wf(s@, region_id, lo, hi),
        lo <= hi,
    ensures
        res as int == runs_sum(s@),
{
    let mut sum: u32 = 0;
    let mut i: usize = 0;
    while i < s.len()
        invariant
            lo <= hi,
            runs_wf(s@, region_id, lo, hi),
            0 <= i <= s@.len(),
            sum as int == runs_sum(s@.subrange(0, i as int)),
            sum as int <= hi as int - lo as int,
        decreases s@.len() - i,
    {
        let ghost prefix = s@.subrange(0, i as int);
        let ghost next_prefix = s@.subrange(0, (i + 1) as int);
        proof {
            assert(next_prefix.drop_last() =~= prefix);
            assert(next_prefix.last() == s@[i as int]);
            assert(runs_wf(next_prefix, region_id, lo, hi)) by {
                assert forall|a: int| 0 <= a < next_prefix.len() implies (#[trigger] next_prefix[a]).wf(region_id, lo, hi) by {
                    assert(next_prefix[a] == s@[a]);
                };
                assert forall|a: int, b: int|
                    #![trigger next_prefix[a], next_prefix[b]]
                    0 <= a < b < next_prefix.len() implies next_prefix[a].end_spec() < next_prefix[b].first as int
                by {
                    assert(next_prefix[a] == s@[a] && next_prefix[b] == s@[b]);
                };
            };
            lemma_runs_sum_bounds(next_prefix, region_id, lo, hi);
        }
        sum = sum + s[i].count;
        i = i + 1;
    }
    proof {
        assert(s@.subrange(0, s@.len() as int) =~= s@);
    }
    sum
}

/// A reservation of a host region's free units: the units one session set aside for the stores
/// of one operation (a reclaim's demotion, a request's swap out), which only stores naming the
/// reservation take. `units` is what the reservation still holds; each reserved store takes its
/// units from it, and its end returns what is left to the unreserved free units.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), derive(serde::Serialize, serde::Deserialize))]
pub(crate) struct Reservation {
    /// The pool-wide number the reservation was issued under.
    pub(crate) id: u64,
    /// The session whose stores may take its units.
    pub(crate) session: u32,
    /// The free units it still holds.
    pub(crate) units: u32,
}

/// Total units the reservations of `s` still hold.
pub(crate) open spec fn reserved_sum(s: Seq<Reservation>) -> int
    decreases s.len(),
{
    if s.len() == 0 {
        0
    } else {
        reserved_sum(s.drop_last()) + s.last().units as int
    }
}

/// Appending a reservation adds its units.
pub(crate) proof fn lemma_reserved_sum_push(s: Seq<Reservation>, r: Reservation)
    ensures
        reserved_sum(s.push(r)) == reserved_sum(s) + r.units as int,
{
    assert(s.push(r).drop_last() =~= s);
}

/// The units of reservations are never negative in sum.
pub(crate) proof fn lemma_reserved_sum_nonneg(s: Seq<Reservation>)
    ensures
        reserved_sum(s) >= 0,
    decreases s.len(),
{
    if s.len() > 0 {
        lemma_reserved_sum_nonneg(s.drop_last());
    }
}

/// Replacing the reservation at `i` changes the sum by the difference of their units.
pub(crate) proof fn lemma_reserved_sum_update(s: Seq<Reservation>, i: int, r: Reservation)
    requires
        0 <= i < s.len(),
    ensures
        reserved_sum(s.update(i, r)) == reserved_sum(s) - s[i].units as int + r.units as int,
    decreases s.len(),
{
    if i == s.len() - 1 {
        assert(s.update(i, r).drop_last() =~= s.drop_last());
    } else {
        assert(s.update(i, r).drop_last() =~= s.drop_last().update(i, r));
        lemma_reserved_sum_update(s.drop_last(), i, r);
    }
}

/// Removing the reservation at `i` takes its units out of the sum.
pub(crate) proof fn lemma_reserved_sum_remove(s: Seq<Reservation>, i: int)
    requires
        0 <= i < s.len(),
    ensures
        reserved_sum(s.remove(i)) == reserved_sum(s) - s[i].units as int,
        s[i].units as int <= reserved_sum(s),
    decreases s.len(),
{
    if i == s.len() - 1 {
        assert(s.remove(i) =~= s.drop_last());
        lemma_reserved_sum_nonneg(s.drop_last());
    } else {
        assert(s.remove(i).drop_last() =~= s.drop_last().remove(i));
        assert(s.remove(i).last() == s.last());
        lemma_reserved_sum_remove(s.drop_last(), i);
    }
}

/// A prefix of the reservations holds no more than all of them.
pub(crate) proof fn lemma_reserved_sum_prefix_le(s: Seq<Reservation>, i: int)
    requires
        0 <= i <= s.len(),
    ensures
        reserved_sum(s.subrange(0, i)) <= reserved_sum(s),
    decreases s.len(),
{
    if i == s.len() {
        assert(s.subrange(0, i) =~= s);
    } else {
        assert(s.drop_last().subrange(0, i) =~= s.subrange(0, i));
        lemma_reserved_sum_prefix_le(s.drop_last(), i);
    }
}

/// The first `i + 1` reservations hold those of the first `i` and the `i`-th.
pub(crate) proof fn lemma_reserved_sum_prefix(s: Seq<Reservation>, i: int)
    requires
        0 <= i < s.len(),
    ensures
        reserved_sum(s.subrange(0, i + 1)) == reserved_sum(s.subrange(0, i)) + s[i].units as int,
{
    assert(s.subrange(0, i + 1).drop_last() =~= s.subrange(0, i));
}

#[derive(Debug)]
#[cfg_attr(not(verus_keep_ghost), derive(Clone))]
#[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), derive(serde::Serialize, serde::Deserialize))]
pub(crate) struct Region {
    /// This region's index in `BufferPool::regions`.
    pub(crate) id: u8,
    /// The name sessions state it under.
    pub(crate) name: String,
    pub(crate) tier: Medium,
    /// The memory space whose bytes the region's units occupy.
    pub(crate) space: u8,
    pub(crate) unit_bytes: u64,
    /// The bytes of one rank's part of a unit.
    pub(crate) part_bytes: u64,
    /// The memory bit the region lies in when its units exist once; `None` when in every memory.
    pub(crate) memory: Option<u8>,
    /// Whether the region was closed and its number is free for reuse.
    pub(crate) closed: bool,
    /// Free runs in ascending `first` order, disjoint and non-adjacent.
    pub(crate) free: Vec<Run>,
    /// Runs outside the region in ascending `first` order, disjoint and non-adjacent.
    pub(crate) outside: Vec<Run>,
    /// Units currently in the region (free or held by a live block).
    pub(crate) units: u32,
    /// `(reserved, limit)`: first allocatable unit and exclusive upper limit.
    pub(crate) span: (u32, u32),
    /// Slot rows given back, last-returned last.
    pub(crate) returned: Vec<u32>,
    /// Cached sum of units in `free`.
    pub(crate) free_units: u32,
    /// Paired immutable (`kv_ro`) region when this region is the mutable (`kv_rw`) half of an
    /// open group's `[rw, ro]` dual-arena pair; derived from open groups and maintained in `inv()`.
    pub(crate) immutable_partner: Option<u8>,
    /// Persisted background withdrawal ceiling (in units) for an unnamed or closed-session
    /// retained device region (`shrink_unnamed_for_withdraw`); cleared on region close/reopen or
    /// whenever an open session acquires a lease. Active-lessee arenas synchronize shrinks
    /// strictly via explicit `Request::SetTarget -> Completion::Resized` handshakes.
    pub(crate) target_units: Option<u32>,
    /// The reservations of the region's free units ([`Reservation`]), each set aside for the
    /// stores of one operation of one session. Only a host region of one unit a block holds any.
    /// An image leaves both fields out while the region holds none: they are the last of the
    /// region's, which a positional image of a format before reservations ends without.
    #[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), serde(default, skip_serializing_if = "Vec::is_empty"))]
    pub(crate) reserved: Vec<Reservation>,
    /// Cached sum of the units `reserved` still holds; never above `free_units`, so every
    /// reservation can take its units whatever the stores without a reservation took.
    #[cfg_attr(all(not(verus_keep_ghost), feature = "serde"), serde(default, skip_serializing_if = "crate::buffer_pool::image::is_zero"))]
    pub(crate) reserved_units: u32,
}

impl Region {
    /// Structural inductive invariant of a region.
    pub(crate) open spec fn wf(&self, expected_id: u8) -> bool {
        &&& self.id == expected_id
        &&& self.span.0 <= self.span.1
        &&& runs_wf(self.free@, expected_id, self.span.0, self.span.1)
        &&& runs_wf(self.outside@, expected_id, self.span.0, self.span.1)
        &&& runs_unit_set(self.free@).disjoint(runs_unit_set(self.outside@))
        &&& self.free_units as int == runs_sum(self.free@)
        &&& self.units as int + runs_sum(self.outside@) == self.span.1 as int - self.span.0 as int
        &&& self.free_units <= self.units
        &&& self.reserved_units as int == reserved_sum(self.reserved@)
        &&& self.reserved_units <= self.free_units
    }

    /// Set of free units in this region.
    pub(crate) open spec fn free_set(&self) -> ISet<int> {
        runs_unit_set(self.free@)
    }

    /// Set of units currently outside this region.
    pub(crate) open spec fn outside_set(&self) -> ISet<int> {
        runs_unit_set(self.outside@)
    }

    /// Span `[reserved, limit)` as a unit set.
    pub(crate) open spec fn span_set(&self) -> ISet<int> {
        unit_interval(self.span.0 as int, self.span.1 as int - self.span.0 as int)
    }

    /// Set of units currently in this region (`span \ outside`).
    pub(crate) open spec fn member_set(&self) -> ISet<int> {
        self.span_set().difference(self.outside_set())
    }

    /// Byte set of all units currently in this region (`[span.0, span.1) \ outside`).
    pub(crate) open spec fn member_bytes(&self) -> ISet<int> {
        ISet::new(|b: int|
            self.unit_bytes > 0
            && exists|u: int|
                self.member_set().contains(u)
                && u * (self.unit_bytes as int) <= b < (u + 1) * (self.unit_bytes as int)
        )
    }

    /// Spec view of `units`.
    pub(crate) open spec fn units_spec(&self) -> u32 {
        self.units
    }

    /// Spec view of `free_units`.
    pub(crate) open spec fn free_units_spec(&self) -> u32 {
        self.free_units
    }

    /// Spec view of `span`.
    pub(crate) open spec fn span_spec(&self) -> (u32, u32) {
        self.span
    }

    /// Spec view of `memory`.
    pub(crate) open spec fn memory_spec(&self) -> Option<u8> {
        self.memory
    }

    /// Spec view of `closed`.
    pub(crate) open spec fn closed_spec(&self) -> bool {
        self.closed
    }

    /// Spec view of `free` run sequence.
    pub(crate) open spec fn free_seq(&self) -> Seq<Run> {
        self.free@
    }

    /// Spec view of `outside` run sequence.
    pub(crate) open spec fn outside_seq(&self) -> Seq<Run> {
        self.outside@
    }

    /// A region of `limit` units numbered from 0, of which `[reserved, reserved + units)` are
    /// in the region and free, and `[reserved + units, limit)` are outside.
    pub(crate) fn new(
        id: u8,
        name: &str,
        tier: Medium,
        space: u8,
        (unit_bytes, part_bytes): (u64, u64),
        (reserved, units, limit): (u32, u32, u32),
        memory: Option<u8>,
    ) -> (res: Self)
        requires
            reserved <= limit,
            units <= limit - reserved,
        ensures
            res.wf(id),
            res.span == (reserved, limit),
            res.units == units,
            res.free_units == units,
            res.space == space,
            res.unit_bytes == unit_bytes,
            res.part_bytes == part_bytes,
            res.memory == memory,
            !res.closed,
            res.immutable_partner == None::<u8>,
            res.free_set() =~= unit_interval(reserved as int, units as int),
            res.outside_set() =~= unit_interval(reserved as int + units as int, (limit - reserved - units) as int),
    {
        let mut free: Vec<Run> = Vec::new();
        let mut outside: Vec<Run> = Vec::new();
        if units > 0 {
            free.push(Run {
                region: id,
                first: reserved,
                count: units,
            });
        }
        let rest = limit - reserved - units;
        if rest > 0 {
            outside.push(Run {
                region: id,
                first: reserved + units,
                count: rest,
            });
        }
        let res = Self {
            id,
            name: name.to_owned(),
            tier,
            space,
            unit_bytes,
            part_bytes,
            memory,
            closed: false,
            free,
            outside,
            units,
            span: (reserved, limit),
            returned: Vec::new(),
            free_units: units,
            immutable_partner: None,
            target_units: None,
            reserved: Vec::new(),
            reserved_units: 0,
        };
        proof {
            assert(res.reserved@ =~= Seq::<Reservation>::empty());
            if units > 0 {
                lemma_runs_sum_single(res.free@[0]);
            }
            if rest > 0 {
                lemma_runs_sum_single(res.outside@[0]);
            }
            assert(res.free_set() =~= unit_interval(reserved as int, units as int)) by {
                assert forall|u: int|
                    res.free_set().contains(u) <==> unit_interval(reserved as int, units as int).contains(u)
                by {
                    if units > 0 {
                        if res.free_set().contains(u) {
                            let i = choose|i: int| 0 <= i < 1 && (#[trigger] res.free@[i]).first as int <= u < res.free@[i].end_spec();
                            assert(i == 0);
                        }
                        if unit_interval(reserved as int, units as int).contains(u) {
                            assert(res.free@[0].first as int <= u < res.free@[0].end_spec());
                        }
                    }
                };
            };
            assert(res.outside_set() =~= unit_interval(reserved as int + units as int, rest as int)) by {
                assert forall|u: int|
                    res.outside_set().contains(u) <==> unit_interval(reserved as int + units as int, rest as int).contains(u)
                by {
                    if rest > 0 {
                        if res.outside_set().contains(u) {
                            let i = choose|i: int| 0 <= i < 1 && (#[trigger] res.outside@[i]).first as int <= u < res.outside@[i].end_spec();
                            assert(i == 0);
                        }
                        if unit_interval(reserved as int + units as int, rest as int).contains(u) {
                            assert(res.outside@[0].first as int <= u < res.outside@[0].end_spec());
                        }
                    }
                };
            };
        }
        res
    }

    /// The region an image states, numbered `id`.
    ///
    /// `None` unless the image's runs make a region: its free and its outside runs are each
    /// well formed in its span (runs of region `id`, non-empty, inside the span, ascending,
    /// disjoint and non-adjacent), no free run shares a unit with an outside run, its units and
    /// the outside runs fill the span, and its free units are among its units.
    pub(crate) fn from_snapshot(raw: Region) -> (res: Option<Self>)
        ensures
            match res {
                Some(region) => {
                    &&& region.wf(raw.id)
                    &&& region.id == raw.id
                    &&& region.name == raw.name
                    &&& region.tier == raw.tier
                    &&& region.space == raw.space
                    &&& region.unit_bytes == raw.unit_bytes
                    &&& region.part_bytes == raw.part_bytes
                    &&& region.memory == raw.memory
                    &&& region.closed == raw.closed
                    &&& region.free@ == raw.free@
                    &&& region.outside@ == raw.outside@
                    &&& region.units == raw.units
                    &&& region.span == raw.span
                    &&& region.returned@ == raw.returned@
                    &&& region.immutable_partner == None::<u8>
                },
                None => true,
            },
    {
        let id = raw.id;
        let name = raw.name;
        let tier = raw.tier;
        let space = raw.space;
        let unit_bytes = raw.unit_bytes;
        let part_bytes = raw.part_bytes;
        let memory = raw.memory;
        let closed = raw.closed;
        let free = raw.free;
        let outside = raw.outside;
        let units = raw.units;
        let span = raw.span;
        let returned = raw.returned;
        if span.0 > span.1 {
            return None;
        }
        if !runs_well_formed(&free, id, span.0, span.1) || !runs_well_formed(&outside, id, span.0, span.1) {
            return None;
        }
        // No free unit lies outside the region.
        let mut i: usize = 0;
        while i < free.len()
            invariant
                0 <= i <= free@.len(),
                runs_wf(free@, id, span.0, span.1),
                runs_wf(outside@, id, span.0, span.1),
                forall|k: int| 0 <= k < i ==> (#[trigger] free@[k]).unit_set().disjoint(runs_unit_set(outside@)),
            decreases free@.len() - i,
        {
            if runs_overlap(&outside, free[i].first, free[i].count) {
                return None;
            }
            i = i + 1;
        }
        proof {
            assert forall|u: int| !(runs_unit_set(free@).contains(u) && runs_unit_set(outside@).contains(u)) by {
                if runs_unit_set(free@).contains(u) && runs_unit_set(outside@).contains(u) {
                    let k = choose|k: int| 0 <= k < free@.len() && (#[trigger] free@[k]).first as int <= u < free@[k].end_spec();
                    assert(free@[k].unit_set().contains(u));
                }
            };
        }
        let free_units = runs_total(&free, Ghost(id), Ghost(span.0), Ghost(span.1));
        let outside_units = runs_total(&outside, Ghost(id), Ghost(span.0), Ghost(span.1));
        if units as u64 + outside_units as u64 != (span.1 - span.0) as u64 || free_units > units {
            return None;
        }
        // The reservations the image states hold no more than the free units.
        let reserved = raw.reserved;
        let mut reserved_units: u32 = 0;
        let mut k: usize = 0;
        while k < reserved.len()
            invariant
                0 <= k <= reserved@.len(),
                reserved_units as int == reserved_sum(reserved@.subrange(0, k as int)),
                reserved_units <= free_units,
            decreases reserved@.len() - k,
        {
            proof {
                lemma_reserved_sum_prefix(reserved@, k as int);
            }
            if reserved[k].units > free_units - reserved_units {
                return None;
            }
            reserved_units = reserved_units + reserved[k].units;
            k = k + 1;
        }
        proof {
            assert(reserved@.subrange(0, reserved@.len() as int) =~= reserved@);
        }
        Some(Self {
            id,
            name,
            tier,
            space,
            unit_bytes,
            part_bytes,
            memory,
            closed,
            free,
            outside,
            units,
            span,
            returned,
            free_units,
            immutable_partner: None,
            target_units: raw.target_units,
            reserved,
            reserved_units,
        })
    }

    /// The units in the region.
    pub(crate) fn units(&self) -> (res: u32)
        ensures
            res == self.units,
    {
        self.units
    }

    /// The memory bit the region lies in, when its units exist once.
    pub(crate) fn memory(&self) -> (res: Option<u8>)
        ensures
            res == self.memory,
    {
        self.memory
    }

    /// Whether the region was closed and its number is free for reuse.
    pub(crate) fn is_closed(&self) -> (res: bool)
        ensures
            res == self.closed,
    {
        self.closed
    }

    /// Persisted background withdrawal ceiling (in units) for an unnamed retained region, if any.
    pub(crate) fn target_units(&self) -> (res: Option<u32>)
        ensures
            res == self.target_units,
    {
        self.target_units
    }

    /// Updates the background withdrawal ceiling (in units) without changing region runs or unit
    /// conservation.
    pub(crate) fn set_target_units(&mut self, target: Option<u32>)
        requires
            old(self).wf(old(self).id),
        ensures
            final(self).tier == old(self).tier,
            final(self).wf(old(self).id),
            final(self).state() == old(self).state(),
            final(self).free@ == old(self).free@,
            final(self).outside@ == old(self).outside@,
            final(self).units == old(self).units,
            final(self).free_units == old(self).free_units,
            final(self).span == old(self).span,
            final(self).memory == old(self).memory,
            final(self).closed == old(self).closed,
            final(self).immutable_partner == old(self).immutable_partner,
            final(self).target_units == target,
    {
        self.target_units = target;
    }

    /// Updates the derived paired immutable region (`kv_ro`) cached on this region.
    pub(crate) fn set_immutable_partner(&mut self, partner: Option<u8>)
        requires
            old(self).wf(old(self).id),
        ensures
            final(self).tier == old(self).tier,
            final(self).wf(old(self).id),
            final(self).state() == old(self).state(),
            final(self).free@ == old(self).free@,
            final(self).outside@ == old(self).outside@,
            final(self).units == old(self).units,
            final(self).free_units == old(self).free_units,
            final(self).span == old(self).span,
            final(self).memory == old(self).memory,
            final(self).closed == old(self).closed,
            final(self).immutable_partner == partner,
    {
        self.immutable_partner = partner;
    }

    /// Reopens a previously closed region under its existing number and layout.
    pub(crate) fn reopen(&mut self)
        requires
            old(self).wf(old(self).id),
        ensures
            final(self).tier == old(self).tier,
            final(self).wf(old(self).id),
            !final(self).closed,
            final(self).free@ =~= old(self).free@,
            final(self).outside@ =~= old(self).outside@,
            final(self).units == old(self).units,
            final(self).free_units == old(self).free_units,
            final(self).span == old(self).span,
            final(self).memory == old(self).memory,
            final(self).immutable_partner == old(self).immutable_partner,
            final(self).target_units == None,
    {
        self.closed = false;
        self.target_units = None;
    }

    /// Ends every reservation, shrinks all free units out of the region and marks it closed,
    /// returning the freed byte ranges.
    pub(crate) fn close(&mut self) -> (left: Vec<(u64, u64)>)
        requires
            old(self).wf(old(self).id),
            (old(self).span.1 as int) * (old(self).unit_bytes as int) <= u64::MAX as int,
        ensures
            final(self).tier == old(self).tier,
            final(self).wf(old(self).id),
            final(self).closed,
            final(self).reserved_units == 0,
            final(self).free_units == 0,
            final(self).free@.len() == 0,
            final(self).free_set().union(final(self).outside_set()) =~= old(self).free_set().union(old(self).outside_set()),
            final(self).units <= old(self).units,
            final(self).units as int - final(self).free_units as int == old(self).units as int - old(self).free_units as int,
            final(self).span == old(self).span,
            final(self).memory == old(self).memory,
            final(self).immutable_partner == old(self).immutable_partner,
            final(self).target_units == None,
            forall|k: int| 0 <= k < left@.len() ==> left@[k].0 as int + left@[k].1 as int <= u64::MAX as int,
    {
        self.reserved = Vec::new();
        self.reserved_units = 0;
        proof {
            assert(self.reserved@ =~= Seq::<Reservation>::empty());
        }
        let left = self.shrink_from(0);
        self.closed = true;
        self.target_units = None;
        left
    }

    /// The first unit that can be allocated and the limit of the numbering.
    pub(crate) fn span(&self) -> (res: (u32, u32))
        ensures
            res == self.span,
    {
        self.span
    }

    /// The free units, as counted.
    #[cfg(any(verus_keep_ghost, test, feature = "verification"))]
    pub(crate) fn free_units(&self) -> (res: u32)
        ensures
            res == self.free_units,
    {
        self.free_units
    }

    /// The free units, by a scan of the free runs.
    #[cfg(any(verus_keep_ghost, test, feature = "verification"))]
    pub(crate) fn free_scanned(&self) -> (res: u32)
        requires
            self.wf(self.id),
        ensures
            res as int == runs_sum(self.free@),
            res == self.free_units,
    {
        runs_total(&self.free, Ghost(self.id), Ghost(self.span.0), Ghost(self.span.1))
    }

    /// Recounts the free units from the free runs (for image assembly).
    pub(crate) fn recount(&mut self)
        requires
            old(self).wf(old(self).id),
        ensures
            final(self).tier == old(self).tier,
            final(self).wf(old(self).id),
            final(self).state() == old(self).state(),
            final(self).free@ =~= old(self).free@,
            final(self).outside@ =~= old(self).outside@,
            final(self).span == old(self).span,
            final(self).memory == old(self).memory,
            final(self).units == old(self).units,
            final(self).free_units as int == runs_sum(final(self).free@),
            final(self).immutable_partner == old(self).immutable_partner,
    {
        self.free_units =
            runs_total(&self.free, Ghost(self.id), Ghost(self.span.0), Ghost(self.span.1));
    }

    /// Whether a free run holds `count` units: a run of `count` can be taken.
    pub(crate) fn holds_free_run(&self, count: u32) -> bool {
        let mut i: usize = 0;
        while i < self.free.len()
            invariant
                0 <= i <= self.free@.len(),
            decreases self.free@.len() - i,
        {
            if self.free[i].count >= count {
                return true;
            }
            i = i + 1;
        }
        false
    }

    /// Slice of free runs.
    pub(crate) fn free_slice(&self) -> (res: &[Run])
        ensures
            res@ == self.free@,
    {
        self.free.as_slice()
    }

    /// Slice of outside runs.
    pub(crate) fn outside_slice(&self) -> (res: &[Run])
        ensures
            res@ == self.outside@,
    {
        self.outside.as_slice()
    }

    /// Takes a run of `count` unreserved units from the free list: the lowest free run that
    /// holds it, as long as the free units past what the reservations hold number `count`.
    pub(crate) fn take(&mut self, count: u32) -> (res: Option<Run>)
        requires
            old(self).wf(old(self).id),
            count > 0,
        ensures
            final(self).tier == old(self).tier,
            final(self).wf(old(self).id),
            final(self).outside@ =~= old(self).outside@,
            final(self).units == old(self).units,
            final(self).span == old(self).span,
            final(self).memory == old(self).memory,
            final(self).immutable_partner == old(self).immutable_partner,
            (old(self).free_units as int) - (old(self).reserved_units as int) < count as int ==> res.is_none(),
            match res {
                None => {
                    &&& final(self).free@ =~= old(self).free@
                    &&& final(self).free_units == old(self).free_units
                }
                Some(taken) => {
                    &&& taken.wf(old(self).id, old(self).span.0, old(self).span.1)
                    &&& taken.count == count
                    &&& taken.unit_set().subset_of(old(self).free_set())
                    &&& final(self).free_set() =~= old(self).free_set().difference(taken.unit_set())
                    &&& final(self).free_units as int == old(self).free_units as int - count as int
                }
            },
    {
        if self.free_units - self.reserved_units < count {
            return None;
        }
        self.carve(count)
    }

    /// Takes `count` units of reservation `id` of session `session`: a run of them from the free
    /// list, the lowest free run that holds it, which the reservation no longer holds. Fails,
    /// changing nothing, when the region holds no such reservation, the reservation holds fewer
    /// than `count` units, or no free run holds `count` units; a store of one unit a block
    /// reaches the last only past its reservation, as every reserved unit is a free one.
    pub(crate) fn take_reserved(&mut self, id: u64, session: u32, count: u32) -> (res: Option<Run>)
        requires
            old(self).wf(old(self).id),
            count > 0,
        ensures
            final(self).tier == old(self).tier,
            final(self).wf(old(self).id),
            final(self).outside@ =~= old(self).outside@,
            final(self).units == old(self).units,
            final(self).span == old(self).span,
            final(self).memory == old(self).memory,
            final(self).immutable_partner == old(self).immutable_partner,
            match res {
                None => {
                    &&& final(self).free@ =~= old(self).free@
                    &&& final(self).free_units == old(self).free_units
                    &&& final(self).reserved_units == old(self).reserved_units
                }
                Some(taken) => {
                    &&& taken.wf(old(self).id, old(self).span.0, old(self).span.1)
                    &&& taken.count == count
                    &&& taken.unit_set().subset_of(old(self).free_set())
                    &&& final(self).free_set() =~= old(self).free_set().difference(taken.unit_set())
                    &&& final(self).free_units as int == old(self).free_units as int - count as int
                    &&& final(self).reserved_units as int == old(self).reserved_units as int - count as int
                }
            },
    {
        let mut found: Option<usize> = None;
        let mut i: usize = 0;
        while i < self.reserved.len()
            invariant_except_break
                found.is_none(),
            invariant
                self.wf(old(self).id),
                *self == *old(self),
                0 <= i <= self.reserved@.len(),
            ensures
                match found {
                    Some(idx) => idx < self.reserved@.len(),
                    None => true,
                },
            decreases self.reserved@.len() - i,
        {
            if self.reserved[i].id == id && self.reserved[i].session == session {
                found = Some(i);
                break;
            }
            i = i + 1;
        }
        let idx = match found {
            Some(idx) => idx,
            None => return None,
        };
        let held = self.reserved[idx];
        if held.units < count {
            return None;
        }
        // The reservation gives the units up first, so the free units it leaves behind still
        // cover every other reservation once the run is taken.
        let ghost old_reserved = self.reserved@;
        proof {
            lemma_reserved_sum_remove(old_reserved, idx as int);
            lemma_reserved_sum_update(old_reserved, idx as int, Reservation { units: (held.units - count) as u32, ..held });
        }
        self.reserved.set(idx, Reservation { units: held.units - count, ..held });
        self.reserved_units = self.reserved_units - count;
        match self.carve(count) {
            Some(run) => Some(run),
            None => {
                proof {
                    lemma_reserved_sum_update(self.reserved@, idx as int, held);
                    assert(self.reserved@.update(idx as int, held) =~= old_reserved);
                }
                self.reserved.set(idx, held);
                self.reserved_units = self.reserved_units + count;
                None
            }
        }
    }

    /// Reserves `count` of the region's unreserved free units under the new reservation `id`
    /// of session `session` ([`Reservation`]). Changes nothing and returns `false` when fewer
    /// than `count` free units are unreserved: a reservation is whole or none.
    pub(crate) fn reserve(&mut self, id: u64, session: u32, count: u32) -> (ok: bool)
        requires
            old(self).wf(old(self).id),
        ensures
            final(self).tier == old(self).tier,
            final(self).wf(old(self).id),
            final(self).state() == old(self).state(),
            final(self).free@ == old(self).free@,
            final(self).outside@ == old(self).outside@,
            final(self).units == old(self).units,
            final(self).free_units == old(self).free_units,
            final(self).span == old(self).span,
            final(self).memory == old(self).memory,
            final(self).closed == old(self).closed,
            final(self).immutable_partner == old(self).immutable_partner,
            final(self).target_units == old(self).target_units,
            ok <==> (old(self).free_units as int) - (old(self).reserved_units as int) >= count as int,
    {
        if self.free_units - self.reserved_units < count {
            return false;
        }
        let entry = Reservation { id, session, units: count };
        proof {
            lemma_reserved_sum_push(self.reserved@, entry);
        }
        self.reserved.push(entry);
        self.reserved_units = self.reserved_units + count;
        true
    }

    /// Ends reservation `id` of session `session`: the units it still holds return to the
    /// unreserved free units. Returns them, `None` when the region holds no such reservation.
    pub(crate) fn end_reservation(&mut self, id: u64, session: u32) -> (res: Option<u32>)
        requires
            old(self).wf(old(self).id),
        ensures
            final(self).tier == old(self).tier,
            final(self).wf(old(self).id),
            final(self).state() == old(self).state(),
            final(self).free@ == old(self).free@,
            final(self).outside@ == old(self).outside@,
            final(self).units == old(self).units,
            final(self).free_units == old(self).free_units,
            final(self).span == old(self).span,
            final(self).memory == old(self).memory,
            final(self).closed == old(self).closed,
            final(self).immutable_partner == old(self).immutable_partner,
            final(self).target_units == old(self).target_units,
    {
        let mut i: usize = 0;
        while i < self.reserved.len()
            invariant
                self.wf(old(self).id),
                *self == *old(self),
                0 <= i <= self.reserved@.len(),
            decreases self.reserved@.len() - i,
        {
            if self.reserved[i].id == id && self.reserved[i].session == session {
                let ghost old_reserved = self.reserved@;
                proof {
                    lemma_reserved_sum_remove(old_reserved, i as int);
                }
                let ended = self.reserved.remove(i);
                self.reserved_units = self.reserved_units - ended.units;
                return Some(ended.units);
            }
            i = i + 1;
        }
        None
    }

    /// Ends every reservation of session `session` ([`Self::end_reservation`]), as its session
    /// closes or lets go of the region.
    pub(crate) fn end_reservations_of(&mut self, session: u32)
        requires
            old(self).wf(old(self).id),
        ensures
            final(self).tier == old(self).tier,
            final(self).wf(old(self).id),
            final(self).state() == old(self).state(),
            final(self).free@ == old(self).free@,
            final(self).outside@ == old(self).outside@,
            final(self).units == old(self).units,
            final(self).free_units == old(self).free_units,
            final(self).span == old(self).span,
            final(self).memory == old(self).memory,
            final(self).closed == old(self).closed,
            final(self).immutable_partner == old(self).immutable_partner,
            final(self).target_units == old(self).target_units,
    {
        let mut kept: Vec<Reservation> = Vec::new();
        let mut kept_units: u32 = 0;
        let mut i: usize = 0;
        while i < self.reserved.len()
            invariant
                self.wf(old(self).id),
                self.reserved@ == old(self).reserved@,
                self.reserved_units == old(self).reserved_units,
                0 <= i <= self.reserved@.len(),
                kept_units as int == reserved_sum(kept@),
                kept_units as int <= reserved_sum(self.reserved@.subrange(0, i as int)),
            decreases self.reserved@.len() - i,
        {
            proof {
                lemma_reserved_sum_prefix(self.reserved@, i as int);
                lemma_reserved_sum_prefix_le(self.reserved@, i as int + 1);
            }
            let entry = self.reserved[i];
            if entry.session != session {
                proof {
                    lemma_reserved_sum_push(kept@, entry);
                }
                kept.push(entry);
                kept_units = kept_units + entry.units;
            }
            i = i + 1;
        }
        proof {
            assert(self.reserved@.subrange(0, self.reserved@.len() as int) =~= self.reserved@);
        }
        self.reserved = kept;
        self.reserved_units = kept_units;
    }

    /// The free units no reservation holds: what stores without a reservation may take.
    pub(crate) fn unreserved(&self) -> (res: u32)
        requires
            self.wf(self.id),
        ensures
            res as int == self.free_units as int - self.reserved_units as int,
    {
        self.free_units - self.reserved_units
    }

    /// Whether the region holds reservation `id` of session `session`.
    pub(crate) fn holds_reservation(&self, id: u64, session: u32) -> bool {
        let mut i: usize = 0;
        while i < self.reserved.len()
            invariant
                0 <= i <= self.reserved@.len(),
            decreases self.reserved@.len() - i,
        {
            if self.reserved[i].id == id && self.reserved[i].session == session {
                return true;
            }
            i = i + 1;
        }
        false
    }

    /// The units the region's reservations still hold.
    pub(crate) fn reserved_units(&self) -> (res: u32)
        ensures
            res == self.reserved_units,
    {
        self.reserved_units
    }

    /// Takes a run of `count` units from the free list: the lowest free run that holds it. The
    /// caller leaves the reservations their units: `count` lies within the unreserved ones.
    fn carve(&mut self, count: u32) -> (res: Option<Run>)
        requires
            old(self).wf(old(self).id),
            count > 0,
            old(self).reserved_units as int + count as int <= old(self).free_units as int,
        ensures
            final(self).tier == old(self).tier,
            final(self).wf(old(self).id),
            final(self).reserved@ == old(self).reserved@,
            final(self).reserved_units == old(self).reserved_units,
            final(self).outside@ =~= old(self).outside@,
            final(self).units == old(self).units,
            final(self).span == old(self).span,
            final(self).memory == old(self).memory,
            final(self).immutable_partner == old(self).immutable_partner,
            match res {
                None => {
                    &&& final(self).free@ =~= old(self).free@
                    &&& final(self).free_units == old(self).free_units
                }
                Some(taken) => {
                    &&& taken.wf(old(self).id, old(self).span.0, old(self).span.1)
                    &&& taken.count == count
                    &&& taken.unit_set().subset_of(old(self).free_set())
                    &&& final(self).free_set() =~= old(self).free_set().difference(taken.unit_set())
                    &&& final(self).free_units as int == old(self).free_units as int - count as int
                }
            },
    {
        let mut found: Option<usize> = None;
        let mut i: usize = 0;
        while i < self.free.len()
            invariant_except_break
                found.is_none(),
            invariant
                self.wf(self.id),
                0 <= i <= self.free@.len(),
            ensures
                match found {
                    Some(idx) => idx < self.free@.len() && self.free@[idx as int].count >= count,
                    None => true,
                },
            decreases self.free@.len() - i,
        {
            if self.free[i].count >= count {
                found = Some(i);
                break;
            }
            i = i + 1;
        }
        let idx = match found {
            Some(idx) => idx,
            None => return None,
        };

        let _ = self.free.len();
        let ghost old_s = self.free@;

        if self.free[idx].count == count {
            let taken = self.free.remove(idx);
            proof {
                lemma_carve_run_sum(old_s, self.free@, idx as int, taken);
                lemma_carve_run_wf(old_s, self.free@, idx as int, taken, self.id, self.span.0, self.span.1);
                lemma_carve_run_set(old_s, self.free@, idx as int, taken, self.id, self.span.0, self.span.1);
                lemma_runs_sum_bounds(self.free@, self.id, self.span.0, self.span.1);
                assert(runs_unit_set(self.free@).disjoint(runs_unit_set(self.outside@))) by {
                    assert forall|u: int| !(runs_unit_set(self.free@).contains(u) && runs_unit_set(self.outside@).contains(u)) by {
                        if runs_unit_set(self.free@).contains(u) {
                            assert(runs_unit_set(old_s).contains(u));
                        }
                    };
                };
            }
            self.free_units = self.free_units - taken.count;
            Some(taken)
        } else {
            let mut run = self.free[idx];
            let head = run.split(count);
            self.free[idx] = run;
            proof {
                lemma_carve_run_sum(old_s, self.free@, idx as int, head);
                lemma_carve_run_wf(old_s, self.free@, idx as int, head, self.id, self.span.0, self.span.1);
                lemma_carve_run_set(old_s, self.free@, idx as int, head, self.id, self.span.0, self.span.1);
                lemma_runs_sum_bounds(self.free@, self.id, self.span.0, self.span.1);
                assert(runs_unit_set(self.free@).disjoint(runs_unit_set(self.outside@))) by {
                    assert forall|u: int| !(runs_unit_set(self.free@).contains(u) && runs_unit_set(self.outside@).contains(u)) by {
                        if runs_unit_set(self.free@).contains(u) {
                            assert(runs_unit_set(old_s).contains(u));
                        }
                    };
                };
            }
            self.free_units = self.free_units - head.count;
            Some(head)
        }
    }

    /// Carves a single unit `unit` out of `self.free[idx]` and decrements `self.free_units`.
    fn carve_free_unit(&mut self, idx: usize, unit: u32) -> (row: Run)
        requires
            old(self).wf(old(self).id),
            old(self).reserved_units < old(self).free_units,
            idx < old(self).free@.len(),
            old(self).free@[idx as int].first <= unit,
            (unit as int) < old(self).free@[idx as int].end_spec(),
        ensures
            final(self).tier == old(self).tier,
            final(self).wf(old(self).id),
            final(self).reserved@ == old(self).reserved@,
            final(self).reserved_units == old(self).reserved_units,
            final(self).outside@ =~= old(self).outside@,
            final(self).units == old(self).units,
            final(self).span == old(self).span,
            final(self).memory == old(self).memory,
            final(self).immutable_partner == old(self).immutable_partner,
            row.wf(old(self).id, old(self).span.0, old(self).span.1),
            row.count == 1,
            row.first == unit,
            row.unit_set().subset_of(old(self).free_set()),
            final(self).free_set() =~= old(self).free_set().difference(row.unit_set()),
            final(self).free_units as int == old(self).free_units as int - 1,
    {
        let _ = self.free.len();
        let ghost old_s = self.free@;
        let orig = self.free[idx];
        let first = orig.first;
        let end = first + orig.count;
        let row = Run {
            region: orig.region,
            first: unit,
            count: 1,
        };
        let has_left = unit > first;
        let has_right = end > unit + 1;

        if !has_left && !has_right {
            self.free.remove(idx);
            proof {
                let new_s = self.free@;
                assert(new_s.len() == old_s.len() - 1);
                assert forall|k: int| 0 <= k < idx as int implies new_s[k] == old_s[k] by {};
                assert forall|k: int| idx as int + 1 <= k < old_s.len() implies new_s[k - 1] == old_s[k] by {};
                lemma_carve_run_post(old_s, new_s, self.outside@, idx as int, row, self.id, self.span.0, self.span.1);
            }
        } else if has_left && !has_right {
            self.free.set(
                idx,
                Run {
                    region: orig.region,
                    first,
                    count: unit - first,
                },
            );
            proof {
                let new_s = self.free@;
                assert(new_s.len() == old_s.len());
                assert forall|k: int| 0 <= k < idx as int implies new_s[k] == old_s[k] by {};
                assert forall|k: int| idx as int + 1 <= k < old_s.len() implies new_s[k] == old_s[k] by {};
                lemma_carve_run_post(old_s, new_s, self.outside@, idx as int, row, self.id, self.span.0, self.span.1);
            }
        } else if !has_left && has_right {
            self.free.set(
                idx,
                Run {
                    region: orig.region,
                    first: unit + 1,
                    count: end - (unit + 1),
                },
            );
            proof {
                let new_s = self.free@;
                assert(new_s.len() == old_s.len());
                assert forall|k: int| 0 <= k < idx as int implies new_s[k] == old_s[k] by {};
                assert forall|k: int| idx as int + 1 <= k < old_s.len() implies new_s[k] == old_s[k] by {};
                lemma_carve_run_post(old_s, new_s, self.outside@, idx as int, row, self.id, self.span.0, self.span.1);
            }
        } else {
            self.free.set(
                idx,
                Run {
                    region: orig.region,
                    first,
                    count: unit - first,
                },
            );
            self.free.insert(
                idx + 1,
                Run {
                    region: orig.region,
                    first: unit + 1,
                    count: end - (unit + 1),
                },
            );
            proof {
                let new_s = self.free@;
                assert(new_s.len() == old_s.len() + 1);
                assert forall|k: int| 0 <= k < idx as int implies new_s[k] == old_s[k] by {};
                assert forall|k: int| idx as int + 1 <= k < old_s.len() implies new_s[k + 1] == old_s[k] by {};
                lemma_carve_run_post(old_s, new_s, self.outside@, idx as int, row, self.id, self.span.0, self.span.1);
            }
        }
        self.free_units = self.free_units - 1;
        row
    }

    /// Takes one unreserved unit: the one given back last that is still free, otherwise the
    /// lowest free one.
    pub(crate) fn take_row(&mut self) -> (res: Option<Run>)
        requires
            old(self).wf(old(self).id),
        ensures
            final(self).tier == old(self).tier,
            final(self).wf(old(self).id),
            final(self).reserved@ == old(self).reserved@,
            final(self).reserved_units == old(self).reserved_units,
            final(self).outside@ =~= old(self).outside@,
            final(self).units == old(self).units,
            final(self).span == old(self).span,
            final(self).memory == old(self).memory,
            final(self).immutable_partner == old(self).immutable_partner,
            match res {
                None => {
                    &&& final(self).free@ =~= old(self).free@
                    &&& final(self).free_units == old(self).free_units
                }
                Some(taken) => {
                    &&& taken.wf(old(self).id, old(self).span.0, old(self).span.1)
                    &&& taken.count == 1
                    &&& taken.unit_set().subset_of(old(self).free_set())
                    &&& final(self).free_set() =~= old(self).free_set().difference(taken.unit_set())
                    &&& final(self).free_units as int == old(self).free_units as int - 1
                }
            },
    {
        if self.free_units - self.reserved_units < 1 {
            return None;
        }
        while self.returned.len() > 0
            invariant
                self.wf(old(self).id),
                self.tier == old(self).tier,
                self.reserved@ == old(self).reserved@,
                self.reserved_units == old(self).reserved_units,
                self.reserved_units < self.free_units,
                self.free@ =~= old(self).free@,
                self.outside@ =~= old(self).outside@,
                self.units == old(self).units,
                self.free_units == old(self).free_units,
                self.span == old(self).span,
                self.memory == old(self).memory,
                self.immutable_partner == old(self).immutable_partner,
            decreases self.returned@.len(),
        {
            let unit = match self.returned.pop() {
                Some(u) => u,
                None => break,
            };
            // Find free run containing `unit`.
            let mut found: Option<usize> = None;
            let mut i: usize = 0;
            while i < self.free.len()
                invariant_except_break
                    found.is_none(),
                invariant
                    self.wf(self.id),
                    0 <= i <= self.free@.len(),
                ensures
                    match found {
                        Some(idx) => idx < self.free@.len()
                            && self.free@[idx as int].first <= unit
                            && unit < self.free@[idx as int].first + self.free@[idx as int].count,
                        None => true,
                    },
                decreases self.free@.len() - i,
            {
                let r = self.free[i];
                if r.first <= unit && unit < r.first + r.count {
                    found = Some(i);
                    break;
                }
                i = i + 1;
            }
            let idx = match found {
                Some(idx) => idx,
                None => continue,
            };

            let row = self.carve_free_unit(idx, unit);
            return Some(row);
        }
        // An unreserved unit is free past the reservations (checked above): carve it.
        self.carve(1)
    }

    /// Returns a run to the free list (R2: only `BufferPool::reclaim` calls this).
    pub(crate) fn give(&mut self, run: Run)
        requires
            old(self).wf(old(self).id),
            run.wf(old(self).id, old(self).span.0, old(self).span.1),
            old(self).free_set().disjoint(run.unit_set()),
            old(self).outside_set().disjoint(run.unit_set()),
        ensures
            final(self).tier == old(self).tier,
            final(self).wf(old(self).id),
            final(self).outside@ =~= old(self).outside@,
            final(self).units == old(self).units,
            final(self).span == old(self).span,
            final(self).memory == old(self).memory,
            final(self).immutable_partner == old(self).immutable_partner,
            final(self).free_set() =~= old(self).free_set().union(run.unit_set()),
            final(self).free_units as int == old(self).free_units as int + run.count as int,
    {
        let count = run.count;
        let ghost id = self.id;
        let ghost lo = self.span.0;
        let ghost hi = self.span.1;
        insert_joined(&mut self.free, run, Ghost(self.span.0), Ghost(self.span.1));
        proof {
            assert(runs_unit_set(self.free@).disjoint(runs_unit_set(self.outside@)));
            lemma_disjoint_runs_sum_bound(self.free@, self.outside@, id, lo, hi);
        }
        self.free_units = self.free_units + count;
    }

    /// As [`Self::give`], for a slot row: reused next by [`Self::take_row`].
    pub(crate) fn give_row(&mut self, run: Run)
        requires
            old(self).wf(old(self).id),
            run.wf(old(self).id, old(self).span.0, old(self).span.1),
            old(self).free_set().disjoint(run.unit_set()),
            old(self).outside_set().disjoint(run.unit_set()),
        ensures
            final(self).tier == old(self).tier,
            final(self).wf(old(self).id),
            final(self).outside@ =~= old(self).outside@,
            final(self).units == old(self).units,
            final(self).span == old(self).span,
            final(self).memory == old(self).memory,
            final(self).immutable_partner == old(self).immutable_partner,
            final(self).free_set() =~= old(self).free_set().union(run.unit_set()),
            final(self).free_units as int == old(self).free_units as int + run.count as int,
    {
        self.returned.push(run.first);
        self.give(run);
    }

    /// First unit past the region's first `units` allocatable units.
    pub(crate) fn tail_of(&self, units: u32) -> (res: u32)
        ensures
            res <= self.span.1,
    {
        let sum = sat_add_u32(self.span.0, units);
        if sum < self.span.1 { sum } else { self.span.1 }
    }

    /// Whether `run` has a unit at or past `end`.
    pub(crate) fn lies_past(run: &Run, end: u32) -> (res: bool)
        requires
            run.first as int + run.count as int <= u32::MAX as int,
        ensures
            res <==> run.end_spec() > end as int,
    {
        run.first + run.count > end
    }

    /// Shrinks the region to its units below `end`: every free unit at or past `end` leaves
    /// the region, moving from `free` to `outside` and returning its byte ranges. Reserved units
    /// stay: a free run past `end` whose leaving would take the free units below what the
    /// reservations hold stays whole, so the shrink never breaks a reservation's promise.
    pub(crate) fn shrink_from(&mut self, end: u32) -> (left: Vec<(u64, u64)>)
        requires
            old(self).wf(old(self).id),
            (old(self).span.1 as int) * (old(self).unit_bytes as int) <= u64::MAX as int,
        ensures
            final(self).tier == old(self).tier,
            final(self).wf(old(self).id),
            final(self).span == old(self).span,
            final(self).memory == old(self).memory,
            final(self).immutable_partner == old(self).immutable_partner,
            final(self).reserved@ == old(self).reserved@,
            final(self).reserved_units == old(self).reserved_units,
            final(self).free_set().union(final(self).outside_set()) =~= old(self).free_set().union(old(self).outside_set()),
            final(self).units <= old(self).units,
            final(self).units as int - final(self).free_units as int == old(self).units as int - old(self).free_units as int,
            end == 0 && old(self).reserved_units == 0 ==> final(self).free_units == 0 && final(self).free@.len() == 0,
            forall|k: int| 0 <= k < left@.len() ==> left@[k].0 as int + left@[k].1 as int <= u64::MAX as int,
    {
        let mut left: Vec<(u64, u64)> = Vec::new();
        let ghost id = self.id;
        let ghost lo = self.span.0;
        let ghost hi = self.span.1;
        let mut kept: Vec<Run> = Vec::new();
        let mut kept_sum: u32 = 0;

        let mut i: usize = 0;
        let n = self.free.len();
        proof {
            assert(self.free@.subrange(0, n as int) =~= self.free@);
            assert(runs_unit_set(kept@) =~= ISet::empty());
            assert(runs_sum(kept@) == 0);
        }
        while i < n
            invariant
                self.id == id,
                self.span == (lo, hi),
                lo <= hi,
                (hi as int) * (self.unit_bytes as int) <= u64::MAX as int,
                n == self.free@.len(),
                0 <= i <= n,
                runs_wf(self.free@, id, lo, hi),
                runs_wf(kept@, id, lo, hi),
                runs_wf(self.outside@, id, lo, hi),
                kept_sum as int == runs_sum(kept@),
                kept@.len() > 0 && i < n ==> kept@.last().end_spec() < self.free@[i as int].first as int,
                runs_unit_set(kept@).disjoint(runs_unit_set(self.outside@)),
                runs_unit_set(self.free@.subrange(i as int, n as int)).disjoint(runs_unit_set(kept@)),
                runs_unit_set(self.free@.subrange(i as int, n as int)).disjoint(runs_unit_set(self.outside@)),
                runs_unit_set(kept@).union(runs_unit_set(self.free@.subrange(i as int, n as int))).union(runs_unit_set(self.outside@))
                    =~= old(self).free_set().union(old(self).outside_set()),
                kept_sum as int + runs_sum(self.free@.subrange(i as int, n as int)) + runs_sum(self.outside@)
                    == old(self).free_units as int + runs_sum(old(self).outside@),
                self.units as int + runs_sum(self.outside@) == hi as int - lo as int,
                self.units <= old(self).units,
                self.free_units as int == kept_sum as int + runs_sum(self.free@.subrange(i as int, n as int)),
                self.free_units <= self.units,
                self.reserved@ == old(self).reserved@,
                self.reserved_units == old(self).reserved_units,
                self.reserved_units <= self.free_units,
                end == 0 && old(self).reserved_units == 0 ==> kept@.len() == 0 && kept_sum == 0,
                forall|k: int| 0 <= k < left@.len() ==> left@[k].0 as int + left@[k].1 as int <= u64::MAX as int,
                // preserve unrelated fields
            decreases n - i,
        {
            let mut run = self.free[i];
            let ghost rem = self.free@.subrange(i as int, n as int);
            let ghost next_rem = self.free@.subrange(i as int + 1, n as int);
            proof {
                lemma_runs_tail_step(self.free@, i as int, id, lo, hi);
                assert(run.unit_set().disjoint(runs_unit_set(self.outside@))) by {
                    assert forall|u: int| !(run.unit_set().contains(u) && runs_unit_set(self.outside@).contains(u)) by {
                        if run.unit_set().contains(u) {
                            assert(runs_unit_set(rem).contains(u));
                        }
                    };
                };
                assert(run.unit_set().disjoint(runs_unit_set(kept@))) by {
                    assert forall|u: int| !(run.unit_set().contains(u) && runs_unit_set(kept@).contains(u)) by {
                        if run.unit_set().contains(u) {
                            assert(runs_unit_set(rem).contains(u));
                        }
                    };
                };
            }

            // The units of the run at or past `end`, which leave unless a reservation needs them.
            let past = if run.first + run.count <= end {
                0
            } else if run.first < end {
                run.first + run.count - end
            } else {
                run.count
            };
            proof {
                assert(run.count <= self.free_units);
            }
            if !Self::lies_past(&run, end) || self.free_units - past < self.reserved_units {
                let ghost old_kept = kept@;
                kept.push(run);
                proof {
                    lemma_runs_push(old_kept, run, id, lo, hi);
                    lemma_runs_sum_bounds(kept@, id, lo, hi);
                }
                kept_sum = kept_sum + run.count;
            } else {
                if run.first < end {
                    let head = run.split(end - run.first);
                    let ghost old_kept = kept@;
                    kept.push(head);
                    proof {
                        lemma_runs_push(old_kept, head, id, lo, hi);
                        lemma_runs_sum_bounds(kept@, id, lo, hi);
                    }
                    kept_sum = kept_sum + head.count;
                }
                proof {
                    assert(run.first as int + run.count as int <= hi as int);
                    assert((run.first as int) * (self.unit_bytes as int) + (run.count as int) * (self.unit_bytes as int)
                        == (run.first as int + run.count as int) * (self.unit_bytes as int)) by (nonlinear_arith);
                    assert((run.first as int + run.count as int) * (self.unit_bytes as int)
                        <= (hi as int) * (self.unit_bytes as int)) by (nonlinear_arith)
                        requires run.first as int + run.count as int <= hi as int;
                    assert(run.count <= self.free_units);
                }
                self.units = self.units - run.count;
                self.free_units = self.free_units - run.count;
                left.push((
                    (run.first as u64) * self.unit_bytes,
                    (run.count as u64) * self.unit_bytes,
                ));
                insert_joined(&mut self.outside, run, Ghost(self.span.0), Ghost(self.span.1));
            }
            proof {
                if kept@.len() > 0 && i + 1 < n {
                    assert(kept@.last().end_spec() <= self.free@[i as int].end_spec());
                    assert(self.free@[i as int].end_spec() < self.free@[i as int + 1].first as int);
                }
            }
            i = i + 1;
        }
        self.free = kept;
        proof {
            assert(old(self).free@.subrange(n as int, n as int) =~= Seq::<Run>::empty());
            assert(runs_unit_set(Seq::<Run>::empty()) =~= ISet::empty());
            assert(runs_sum(Seq::<Run>::empty()) == 0);
        }
        left
    }

    /// Collects sorted disjoint byte ranges for up to `count` lowest units currently in `outside`.
    pub(crate) fn outside_byte_ranges(&self, count: u32) -> (res: (u32, Vec<(u64, u64)>))
        requires
            self.wf(self.id),
            (self.span.1 as int) * (self.unit_bytes as int) <= u64::MAX as int,
        ensures
            ranges_wf(res.1@),
            res.0 <= count,
    {
        let mut out: Vec<(u64, u64)> = Vec::new();
        if self.unit_bytes == 0 || count == 0 {
            return (0, out);
        }
        let mut acc: u32 = 0;
        let mut i: usize = 0;
        while i < self.outside.len() && acc < count
            invariant
                self.wf(self.id),
                (self.span.1 as int) * (self.unit_bytes as int) <= u64::MAX as int,
                ranges_wf(out@),
                0 <= i <= self.outside@.len(),
                acc <= count,
            decreases self.outside@.len() - i,
        {
            let run = self.outside[i];
            let rem = count - acc;
            let take = if run.count < rem { run.count } else { rem };
            proof {
                assert(run.first as int + take as int <= self.span.1 as int);
                assert((run.first as int) * (self.unit_bytes as int)
                    + (take as int) * (self.unit_bytes as int)
                    == (run.first as int + take as int) * (self.unit_bytes as int))
                    by (nonlinear_arith);
                assert((run.first as int + take as int) * (self.unit_bytes as int)
                    <= (self.span.1 as int) * (self.unit_bytes as int))
                    by (nonlinear_arith)
                    requires
                        run.first as int + take as int <= self.span.1 as int;
            }
            let off = (run.first as u64) * self.unit_bytes;
            let bytes = (take as u64) * self.unit_bytes;
            insert_range(&mut out, off, bytes);
            acc = acc + take;
            i = i + 1;
        }
        (acc, out)
    }

    /// Grows the region by up to `count` units from `outside` whose bytes `quota` grants
    /// (R10: bytes that have left every other region), lowest first.
    pub(crate) fn grow_from_quota(
        &mut self,
        count: u32,
        quota: &mut Vec<(u64, u64)>,
    ) -> (grown: u32)
        requires
            old(self).wf(old(self).id),
            ranges_wf(old(quota)@),
            (old(self).span.1 as int) * (old(self).unit_bytes as int) <= u64::MAX as int,
        ensures
            final(self).wf(old(self).id),
            final(self).tier == old(self).tier,
            ranges_wf(final(quota)@),
            grown <= count,
            final(self).span == old(self).span,
            final(self).memory == old(self).memory,
            final(self).immutable_partner == old(self).immutable_partner,
            final(self).units as int == old(self).units as int + grown as int,
            final(self).free_units as int == old(self).free_units as int + grown as int,
            final(self).free_set().union(final(self).outside_set()) =~= old(self).free_set().union(old(self).outside_set()),
            ranges_byte_set(final(quota)@).subset_of(ranges_byte_set(old(quota)@)),
    {
        let mut grown: u32 = 0;
        let ghost id = self.id;
        let ghost lo = self.span.0;
        let ghost hi = self.span.1;

        let mut remaining_outside: Vec<Run> = Vec::new();
        let mut rem_out_sum: u32 = 0;
        let mut i: usize = 0;
        let n = self.outside.len();
        proof {
            assert(self.outside@.subrange(0, n as int) =~= self.outside@);
            assert(runs_unit_set(remaining_outside@) =~= ISet::empty());
            assert(runs_sum(remaining_outside@) == 0);
        }
        while i < n
            invariant
                self.id == id,
                self.span == (lo, hi),
                lo <= hi,
                (hi as int) * (self.unit_bytes as int) <= u64::MAX as int,
                ranges_wf(quota@),
                ranges_byte_set(quota@).subset_of(ranges_byte_set(old(quota)@)),
                n == self.outside@.len(),
                0 <= i <= n,
                grown <= count,
                runs_wf(self.outside@, id, lo, hi),
                runs_wf(remaining_outside@, id, lo, hi),
                runs_wf(self.free@, id, lo, hi),
                rem_out_sum as int == runs_sum(remaining_outside@),
                remaining_outside@.len() > 0 && i < n ==>
                    remaining_outside@.last().end_spec() < self.outside@[i as int].first as int,
                runs_unit_set(remaining_outside@).disjoint(runs_unit_set(self.free@)),
                runs_unit_set(self.outside@.subrange(i as int, n as int)).disjoint(runs_unit_set(remaining_outside@)),
                runs_unit_set(self.outside@.subrange(i as int, n as int)).disjoint(runs_unit_set(self.free@)),
                runs_unit_set(remaining_outside@).union(runs_unit_set(self.outside@.subrange(i as int, n as int))).union(runs_unit_set(self.free@))
                    =~= old(self).free_set().union(old(self).outside_set()),
                runs_sum(self.free@) == old(self).free_units as int + grown as int,
                rem_out_sum as int + runs_sum(self.outside@.subrange(i as int, n as int))
                    == runs_sum(old(self).outside@) - grown as int,
                self.units as int == old(self).units as int,
                self.free_units as int == old(self).free_units as int,
                self.reserved@ == old(self).reserved@,
                self.reserved_units == old(self).reserved_units,
            decreases n - i,
        {
            let mut run = self.outside[i];
            let ghost tail = self.outside@.subrange(i as int, n as int);
            let ghost next_tail = self.outside@.subrange(i as int + 1, n as int);
            proof {
                lemma_runs_tail_step(self.outside@, i as int, id, lo, hi);
                assert(run.unit_set().disjoint(runs_unit_set(self.free@))) by {
                    assert forall|u: int| !(run.unit_set().contains(u) && runs_unit_set(self.free@).contains(u)) by {
                        if run.unit_set().contains(u) {
                            assert(runs_unit_set(tail).contains(u));
                        }
                    };
                };
                assert(run.unit_set().disjoint(runs_unit_set(remaining_outside@))) by {
                    assert forall|u: int| !(run.unit_set().contains(u) && runs_unit_set(remaining_outside@).contains(u)) by {
                        if run.unit_set().contains(u) {
                            assert(runs_unit_set(tail).contains(u));
                        }
                    };
                };
            }

            let mut joined: u32 = 0;
            while joined < run.count && grown < count
                invariant
                    0 <= joined <= run.count,
                    grown <= count,
                    run.wf(id, lo, hi),
                    (hi as int) * (self.unit_bytes as int) <= u64::MAX as int,
                    ranges_wf(quota@),
                    ranges_byte_set(quota@).subset_of(ranges_byte_set(old(quota)@)),
                    grown as int - joined as int <= runs_sum(old(self).outside@) - run.count as int,
                    old(self).free_units as int + (grown as int - joined as int) == runs_sum(self.free@),
                decreases run.count - joined,
            {
                let unit = run.first + joined;
                let rem_run = run.count - joined;
                let rem_want = count - grown;
                let wanted = if rem_run < rem_want { rem_run } else { rem_want };
                proof {
                    assert(unit as int <= hi as int);
                    assert((unit as int) * (self.unit_bytes as int) <= (hi as int) * (self.unit_bytes as int)) by (nonlinear_arith)
                        requires unit as int <= hi as int;
                }
                let taken = take_units(quota, (unit as u64) * self.unit_bytes, self.unit_bytes, wanted);
                if taken == 0 {
                    break;
                }
                joined = joined + taken;
                grown = grown + taken;
            }

            if joined == run.count {
                insert_joined(&mut self.free, run, Ghost(self.span.0), Ghost(self.span.1));
            } else if joined > 0 {
                let head = run.split(joined);
                insert_joined(&mut self.free, head, Ghost(self.span.0), Ghost(self.span.1));
                let ghost old_rem = remaining_outside@;
                remaining_outside.push(run);
                proof {
                    lemma_runs_push(old_rem, run, id, lo, hi);
                    lemma_runs_sum_bounds(remaining_outside@, id, lo, hi);
                }
                rem_out_sum = rem_out_sum + run.count;
            } else {
                let ghost old_rem = remaining_outside@;
                remaining_outside.push(run);
                proof {
                    lemma_runs_push(old_rem, run, id, lo, hi);
                    lemma_runs_sum_bounds(remaining_outside@, id, lo, hi);
                }
                rem_out_sum = rem_out_sum + run.count;
            }

            proof {
                if remaining_outside@.len() > 0 && i + 1 < n {
                    assert(remaining_outside@.last().end_spec() <= self.outside@[i as int].end_spec());
                    assert(self.outside@[i as int].end_spec() < self.outside@[i as int + 1].first as int);
                }
            }
            i = i + 1;
        }

        self.outside = remaining_outside;
        proof {
            assert(old(self).outside@.subrange(n as int, n as int) =~= Seq::<Run>::empty());
            assert(runs_unit_set(Seq::<Run>::empty()) =~= ISet::empty());
            assert(runs_sum(Seq::<Run>::empty()) == 0);
            lemma_runs_sum_bounds(self.free@, id, lo, hi);
            lemma_runs_sum_bounds(self.outside@, id, lo, hi);
            assert(old(self).units as int + grown as int <= hi as int - lo as int);
            assert(old(self).free_units as int + grown as int <= old(self).units as int + grown as int);
        }
        self.units = self.units + grown;
        self.free_units = self.free_units + grown;
        grown
    }

    /// Whether every unit of `[first, end)` that the region numbers is outside it.
    pub(crate) fn outside_holds(&self, first: u32, end: u32) -> (res: bool)
        requires
            self.wf(self.id),
        ensures
            res <==> forall|u: int|
                (if first > self.span.0 { first as int } else { self.span.0 as int }) <= u
                && u < (if end < self.span.1 { end as int } else { self.span.1 as int })
                    ==> self.outside_set().contains(u),
    {
        let from = if first > self.span.0 { first } else { self.span.0 };
        let to = if end < self.span.1 { end } else { self.span.1 };
        if from >= to {
            return true;
        }
        let mut unit = from;
        while unit < to
            invariant
                self.wf(self.id),
                from == (if first > self.span.0 { first } else { self.span.0 }),
                to == (if end < self.span.1 { end } else { self.span.1 }),
                from <= unit <= to,
                from >= self.span.0,
                to <= self.span.1,
                forall|u: int| from as int <= u < unit as int ==> self.outside_set().contains(u),
            decreases to - unit,
        {
            let mut next_end: Option<u32> = None;
            let mut i: usize = 0;
            while i < self.outside.len()
                invariant_except_break
                    next_end.is_none(),
                invariant
                    self.wf(self.id),
                    0 <= i <= self.outside@.len(),
                    forall|k: int| 0 <= k < i as int ==>
                        !(self.outside@[k].first <= unit && unit < self.outside@[k].first + self.outside@[k].count),
                ensures
                    match next_end {
                        Some(run_end) => i < self.outside@.len()
                            && self.outside@[i as int].first <= unit
                            && unit < self.outside@[i as int].first + self.outside@[i as int].count
                            && run_end == self.outside@[i as int].first + self.outside@[i as int].count,
                        None => forall|k: int| 0 <= k < self.outside@.len() ==>
                            !(self.outside@[k].first <= unit && unit < self.outside@[k].first + self.outside@[k].count),
                    },
                decreases self.outside@.len() - i,
            {
                let r = self.outside[i];
                if r.first <= unit && unit < r.first + r.count {
                    next_end = Some(r.first + r.count);
                    break;
                }
                i = i + 1;
            }
            match next_end {
                Some(run_end) => {
                    proof {
                        assert forall|u: int| from as int <= u < (if run_end < to { run_end as int } else { to as int })
                            implies self.outside_set().contains(u)
                        by {
                            if u >= unit as int {
                                assert(self.outside@[i as int].first as int <= u < self.outside@[i as int].end_spec());
                                assert(runs_contains_unit(self.outside@, u));
                            }
                        };
                    }
                    unit = if run_end < to { run_end } else { to };
                }
                None => {
                    proof {
                        assert(!self.outside_set().contains(unit as int)) by {
                            if self.outside_set().contains(unit as int) {
                                let k = choose|k: int| 0 <= k < self.outside@.len()
                                    && (#[trigger] self.outside@[k]).first as int <= (unit as int) && (unit as int) < self.outside@[k].end_spec();
                                assert(self.outside@[k].first <= unit && unit < self.outside@[k].first + self.outside@[k].count);
                            }
                        };
                        assert(from as int <= unit as int && (unit as int) < to as int);
                        if forall|u: int|
                            (if first > self.span.0 { first as int } else { self.span.0 as int }) <= u
                            && u < (if end < self.span.1 { end as int } else { self.span.1 as int })
                                ==> self.outside_set().contains(u)
                        {
                            assert(self.outside_set().contains(unit as int));
                        }
                    }
                    return false;
                }
            }
        }
        true
    }

}

} // verus!

#[cfg(any(test, feature = "verification"))]
impl Region {
    /// The rows given back and not taken again, the last one last.
    pub(super) fn returned(&self) -> &[u32] {
        &self.returned
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn region(units: u32, limit: u32) -> Region {
        Region::new(
            0,
            "units",
            Medium::Device,
            0,
            (64, 64),
            (1, units, limit),
            None,
        )
    }

    fn free_pairs(region: &Region) -> Vec<(u32, u32)> {
        region
            .free_slice()
            .iter()
            .map(|r| (r.first(), r.count()))
            .collect()
    }

    fn outside_pairs(region: &Region) -> Vec<(u32, u32)> {
        region
            .outside_slice()
            .iter()
            .map(|r| (r.first(), r.count()))
            .collect()
    }

    #[test]
    fn reserved_units_stay_through_a_shrink_and_leave_at_close() {
        let mut region = region(4, 5);
        assert!(region.reserve(1, 7, 3));
        assert!(!region.reserve(2, 7, 2));
        assert_eq!(region.unreserved(), 1);
        // The free run past the shrink's end would take the free units below the reservation.
        let left = region.shrink_from(region.tail_of(1));
        assert!(left.is_empty());
        assert_eq!((region.units(), region.free_units()), (4, 4));
        assert!(region.take(2).is_none());
        assert_eq!(
            region.take_reserved(1, 7, 2).map(|run| run.count()),
            Some(2)
        );
        assert!(
            region.take_reserved(1, 8, 1).is_none(),
            "another session's store takes none"
        );
        region.end_reservations_of(7);
        assert_eq!(region.unreserved(), 2);
        assert!(region.reserve(3, 7, 2));
        let _ = region.close();
        assert_eq!((region.reserved_units(), region.free_units()), (0, 0));
    }

    #[test]
    fn runs_are_taken_lowest_first_and_joined_when_given_back() {
        let mut region = region(8, 9);
        let first = region.take(3).unwrap();
        let second = region.take(2).unwrap();
        assert_eq!(
            (first.first, first.count, second.first, second.count),
            (1, 3, 4, 2)
        );
        assert_eq!(region.free_units(), 3);

        region.give(second);
        assert_eq!(free_pairs(&region), [(4, 5)]);
        region.give(first);
        assert_eq!(free_pairs(&region), [(1, 8)]);
    }

    #[test]
    fn a_run_is_refused_when_no_free_run_holds_it() {
        let mut region = region(4, 5);
        let head = region.take(1).unwrap();
        let middle = region.take(2).unwrap();
        region.give(head);

        assert_eq!(region.free_units(), 2);
        assert!(region.take(2).is_none());
        region.give(middle);
        assert!(region.take(4).is_some());
    }

    #[test]
    fn a_row_is_the_one_given_back_last_and_otherwise_the_lowest() {
        let mut region = region(4, 5);
        let rows: Vec<Run> = (0..3).map(|_| region.take_row().unwrap()).collect();
        assert_eq!(rows.iter().map(Run::first).collect::<Vec<_>>(), [1, 2, 3]);

        let mut rows = rows.into_iter();
        let (first, second, third) = (
            rows.next().unwrap(),
            rows.next().unwrap(),
            rows.next().unwrap(),
        );
        region.give_row(first);
        region.give_row(third);
        assert_eq!(region.take_row().unwrap().first(), 3);
        assert_eq!(region.take_row().unwrap().first(), 1);
        assert_eq!(region.take_row().unwrap().first(), 4);
        assert!(region.take_row().is_none());
        region.give_row(second);
        assert_eq!(free_pairs(&region), [(2, 1)]);
    }

    #[test]
    fn a_shrink_takes_free_units_from_the_top_and_a_grow_puts_granted_ones_back() {
        let mut region = region(6, 7);
        let held = region.take(2).unwrap();

        let left = region.shrink_from(region.tail_of(0));
        assert_eq!(left, [(3 * 64, 4 * 64)]);
        assert_eq!((region.units(), region.free_units()), (2, 0));
        assert_eq!(outside_pairs(&region), [(3, 4)]);

        let mut quota: Vec<(u64, u64)> = vec![(0, 5 * 64)];
        let grown = region.grow_from_quota(4, &mut quota);
        assert_eq!(grown, 2);
        assert_eq!((region.units(), region.free_units()), (4, 2));
        assert_eq!(outside_pairs(&region), [(5, 2)]);
        region.give(held);
        assert_eq!(free_pairs(&region), [(1, 4)]);
    }

    #[test]
    fn a_shrink_gives_back_the_tail_and_a_block_there_holds_its_units_until_given_back() {
        let mut region = region(8, 9);
        let low = region.take(2).unwrap();
        let high = region.take(4).unwrap();
        region.give(low);
        assert_eq!((high.first, high.count), (3, 4));

        let left = region.shrink_from(region.tail_of(4));
        assert_eq!(left, [(7 * 64, 2 * 64)]);
        assert_eq!((region.units(), region.free_units()), (6, 2));
        assert_eq!(free_pairs(&region), [(1, 2)]);

        region.give(high);
        let left = region.shrink_from(region.tail_of(4));
        assert_eq!(left, [(5 * 64, 2 * 64)]);
        assert_eq!((region.units(), region.free_units()), (4, 4));
        assert_eq!(free_pairs(&region), [(1, 4)]);
        assert_eq!(outside_pairs(&region), [(5, 4)]);
    }
}

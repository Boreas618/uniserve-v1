//! Verified deployment-level region retirement, blocked-tail, and segment-ownership state machine.
//!
//! Tracks the non-pool deployment metadata that drives host-region retirement notices, tail
//! reclaim wakeups, and orphaned-segment judgment:
//! - `retiring`: host regions asked to retire whose blocks were still held;
//! - `blocked_tails`: at most one occupied tail segment per region awaiting unit return;
//! - `granted`: the epoch whose head granted each `(region, segment)` entry;
//! - `seen`: `(region, segment)` entries whose storage this host's ledger held at grant time.
//!
//! Every mutation passes exclusively through [`Machine::take`]; all read queries are pure.

use vstd::prelude::*;

use crate::collections::FifoQueue;
use crate::machine::Machine;
use crate::storage::Segment;

verus! {

/// Inputs accepted by [`RegionBook`] through [`Machine::take`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RegionBookInput {
    /// Regions named by a newly opened or host-attached session are no longer retiring.
    ReopenRegions { regions: Vec<String> },
    /// Result of retiring or detaching an unnamed host region: cleared if retired, tracked
    /// otherwise until the pool reports it retired.
    RecordRetire { region: String, retired: bool },
    /// A segment run was granted to `region` on behalf of `epoch`; each entry pairs its
    /// [`Segment`] with whether this host's ledger held `epoch`'s storage for it at the grant.
    /// Clears any blocked tail recorded for `region`.
    RecordGrant {
        region: String,
        epoch: u64,
        entries: Vec<(Segment, bool)>,
    },
    /// `segment` was withdrawn from `region`: clears its granter, `seen` mark, and any blocked
    /// tail on `region`.
    RecordWithdraw { region: String, segment: Segment },
    /// Tail withdrawal of `segment` in `region` was refused because units remain occupied.
    RecordBlockedTail { region: String, segment: Segment },
    /// Reconcile blocked tails and retiring host regions against current pool observations:
    /// - `cleared_tails`: regions no longer present in the pool (dropped silently);
    /// - `freed_tails`: regions whose recorded blocked tail is now free (emits one
    ///   [`RegionBookOutput::TailFreed`] if any);
    /// - `retired_regions`: retiring host regions now retired in the pool (emits one
    ///   [`RegionBookOutput::HostRegionRetired`] per region).
    Reconcile {
        cleared_tails: Vec<String>,
        freed_tails: Vec<String>,
        retired_regions: Vec<String>,
    },
    /// Restore full state from a handover boundary, deduplicating any duplicate wire entries so
    /// the machine invariant always holds.
    Restore {
        retiring: Vec<String>,
        blocked_tails: Vec<(String, Segment)>,
        granted: Vec<((String, Segment), u64)>,
        seen: Vec<(String, Segment)>,
    },
}

/// Outputs emitted by [`RegionBook`] through [`Machine::next`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RegionBookOutput {
    /// A previously retiring host region is now fully retired in the buffer pool.
    HostRegionRetired { region: String },
    /// One or more previously occupied tail segments became free for reclamation.
    TailFreed,
}

/// Exact structural equality on [`Segment`].
pub open spec fn seg_eq_spec(a: Segment, b: Segment) -> bool {
    a.epoch == b.epoch && a.ordinal == b.ordinal
}

fn clone_string(src: &String) -> (res: String)
    ensures
        res@ == src@,
{
    let mut out = String::new();
    out.push_str(src.as_str());
    out
}

fn seg_eq(a: Segment, b: Segment) -> (res: bool)
    ensures
        res <==> (a == b),
{
    a.epoch == b.epoch && a.ordinal == b.ordinal
}

fn str_eq(a: &str, b: &str) -> (res: bool)
    ensures
        res <==> (a@ == b@),
{
    let ab = a.as_bytes();
    let bb = b.as_bytes();
    proof {
        assert(ab@ == vstd::utf8::encode_utf8(a@));
        assert(bb@ == vstd::utf8::encode_utf8(b@));
    }
    if ab.len() != bb.len() {
        return false;
    }
    let mut i: usize = 0;
    while i < ab.len()
        invariant
            0 <= i <= ab@.len(),
            ab@.len() == bb@.len(),
            ab@ == vstd::utf8::encode_utf8(a@),
            bb@ == vstd::utf8::encode_utf8(b@),
            forall|k: int| 0 <= k < i ==> ab@[k] == bb@[k],
        decreases ab@.len() - i,
    {
        if ab[i] != bb[i] {
            return false;
        }
        i = i + 1;
    }
    proof {
        assert(ab@ =~= bb@);
        vstd::utf8::encode_utf8_valid_utf8(a@);
        vstd::utf8::encode_utf8_valid_utf8(b@);
        vstd::utf8::encode_utf8_decode_utf8(a@);
        vstd::utf8::encode_utf8_decode_utf8(b@);
        assert(vstd::utf8::decode_utf8(ab@) == a@);
        assert(vstd::utf8::decode_utf8(bb@) == b@);
    }
    true
}

/// Specification predicate: `v` contains a string with view `target`.
pub open spec fn seq_contains_str(v: Seq<String>, target: Seq<char>) -> bool {
    exists|i: int| 0 <= i < v.len() && (#[trigger] v[i])@ == target
}

/// Specification predicate: `entries` contains a grant entry for `segment`.
pub open spec fn entries_has_seg(entries: Seq<(Segment, bool)>, segment: Segment) -> bool {
    exists|i: int| 0 <= i < entries.len() && (#[trigger] entries[i]).0 == segment
}

/// Specification predicate: `entries` contains a held-at-grant entry for `segment`.
pub open spec fn entries_has_held_seg(entries: Seq<(Segment, bool)>, segment: Segment) -> bool {
    exists|i: int|
        0 <= i < entries.len() && (#[trigger] entries[i]).0 == segment && entries[i].1
}

/// Specification predicate: `v` contains no duplicate region names.
pub open spec fn unique_strings(v: Seq<String>) -> bool {
    forall|i: int, j: int|
        0 <= i < v.len() && 0 <= j < v.len() && i != j ==> v[i]@ != v[j]@
}

/// Specification predicate: `v` has at most one blocked tail per region name.
pub open spec fn unique_tails(v: Seq<(String, Segment)>) -> bool {
    forall|i: int, j: int|
        0 <= i < v.len() && 0 <= j < v.len() && i != j ==> v[i].0@ != v[j].0@
}

/// Specification predicate: `v` has at most one granter epoch per `(region, segment)`.
pub open spec fn unique_granted(v: Seq<(String, Segment, u64)>) -> bool {
    forall|i: int, j: int|
        0 <= i < v.len() && 0 <= j < v.len() && i != j
            ==> !(v[i].0@ == v[j].0@ && v[i].1 == v[j].1)
}

/// Specification predicate: `v` has no duplicate `(region, segment)` pairs.
pub open spec fn unique_seen(v: Seq<(String, Segment)>) -> bool {
    forall|i: int, j: int|
        0 <= i < v.len() && 0 <= j < v.len() && i != j
            ==> !(v[i].0@ == v[j].0@ && v[i].1 == v[j].1)
}

/// Verified state machine owning deployment-level host-region retirement, blocked tail segments,
/// and segment granter/`seen` ownership.
#[derive(Clone, Debug)]
pub struct RegionBook {
    retiring: Vec<String>,
    blocked_tails: Vec<(String, Segment)>,
    granted: Vec<(String, Segment, u64)>,
    seen: Vec<(String, Segment)>,
    out: FifoQueue<RegionBookOutput>,
}

impl Default for RegionBook {
    fn default() -> Self {
        Self::new()
    }
}

impl RegionBook {
    /// Creates an empty [`RegionBook`].
    pub fn new() -> (res: Self)
        ensures
            res.inv(),
            res.retiring_len_spec() == 0,
            res.blocked_tails_len_spec() == 0,
            res.granted_len_spec() == 0,
            res.seen_len_spec() == 0,
    {
        Self {
            retiring: Vec::new(),
            blocked_tails: Vec::new(),
            granted: Vec::new(),
            seen: Vec::new(),
            out: FifoQueue::new(),
        }
    }

    /// Inductive invariant: every tracked table has unique keys and the output queue is valid.
    pub closed spec fn inv_spec(&self) -> bool {
        &&& unique_strings(self.retiring@)
        &&& unique_tails(self.blocked_tails@)
        &&& unique_granted(self.granted@)
        &&& unique_seen(self.seen@)
        &&& self.out.wf()
    }

    pub closed spec fn retiring_len_spec(&self) -> nat {
        self.retiring@.len()
    }

    pub closed spec fn blocked_tails_len_spec(&self) -> nat {
        self.blocked_tails@.len()
    }

    pub closed spec fn granted_len_spec(&self) -> nat {
        self.granted@.len()
    }

    pub closed spec fn seen_len_spec(&self) -> nat {
        self.seen@.len()
    }

    /// Pending output queue view.
    pub closed spec fn out_view_spec(&self) -> Seq<RegionBookOutput> {
        self.out.view()
    }

    /// Whether `region` is currently tracked as retiring.
    pub closed spec fn retiring_contains_spec(&self, region: Seq<char>) -> bool {
        exists|i: int| 0 <= i < self.retiring@.len() && (#[trigger] self.retiring@[i])@ == region
    }

    /// Blocked tail segment currently recorded for `region`, if any.
    pub closed spec fn blocked_tail_spec(&self, region: Seq<char>) -> Option<Segment> {
        if exists|i: int|
            0 <= i < self.blocked_tails@.len() && (#[trigger] self.blocked_tails@[i]).0@ == region
        {
            let i = choose|i: int|
                0 <= i < self.blocked_tails@.len()
                    && (#[trigger] self.blocked_tails@[i]).0@ == region;
            Some(self.blocked_tails@[i].1)
        } else {
            None
        }
    }

    /// Whether `(region, segment)` is currently marked as seen on this host.
    pub closed spec fn seen_contains_spec(&self, region: Seq<char>, segment: Segment) -> bool {
        exists|i: int|
            0 <= i < self.seen@.len()
                && (#[trigger] self.seen@[i]).0@ == region
                && self.seen@[i].1 == segment
    }

    /// Granter epoch currently recorded for `(region, segment)`, if any.
    pub closed spec fn granter_spec(&self, region: Seq<char>, segment: Segment) -> Option<u64> {
        if exists|i: int|
            0 <= i < self.granted@.len()
                && (#[trigger] self.granted@[i]).0@ == region
                && self.granted@[i].1 == segment
        {
            let i = choose|i: int|
                0 <= i < self.granted@.len()
                    && (#[trigger] self.granted@[i]).0@ == region
                    && self.granted@[i].1 == segment;
            Some(self.granted@[i].2)
        } else {
            None
        }
    }

    /// Returns the epoch recorded as granter of `(region, segment)`, if any.
    pub fn granter(&self, region: &str, segment: Segment) -> (res: Option<u64>)
        requires
            self.inv(),
        ensures
            res == self.granter_spec(region@, segment),
    {
        let mut i: usize = 0;
        while i < self.granted.len()
            invariant
                self.inv(),
                0 <= i <= self.granted@.len(),
                forall|k: int|
                    0 <= k < i ==> !((#[trigger] self.granted@[k]).0@ == region@
                        && self.granted@[k].1 == segment),
            decreases self.granted@.len() - i,
        {
            if str_eq(self.granted[i].0.as_str(), region) && seg_eq(self.granted[i].1, segment) {
                proof {
                    let chosen = choose|j: int|
                        0 <= j < self.granted@.len()
                            && (#[trigger] self.granted@[j]).0@ == region@
                            && self.granted@[j].1 == segment;
                    assert(chosen == i as int);
                }
                return Some(self.granted[i].2);
            }
            i = i + 1;
        }
        None
    }

    /// Returns whether this host's ledger held storage for `(region, segment)` at its grant.
    pub fn is_seen(&self, region: &str, segment: Segment) -> (res: bool)
        requires
            self.inv(),
        ensures
            res <==> self.seen_contains_spec(region@, segment),
    {
        let mut i: usize = 0;
        while i < self.seen.len()
            invariant
                self.inv(),
                0 <= i <= self.seen@.len(),
                forall|k: int|
                    0 <= k < i ==> !((#[trigger] self.seen@[k]).0@ == region@
                        && self.seen@[k].1 == segment),
            decreases self.seen@.len() - i,
        {
            if str_eq(self.seen[i].0.as_str(), region) && seg_eq(self.seen[i].1, segment) {
                return true;
            }
            i = i + 1;
        }
        false
    }

    /// Exact orphan judgment for `(region, segment)`:
    /// returns `true` iff this host can observe the region's storage (`sees_region` or `is_seen`)
    /// and neither its granter epoch nor any other live holder holds storage for it.
    pub fn is_orphaned(
        &self,
        region: &str,
        segment: Segment,
        sees_region: bool,
        granter_live: bool,
        held_live: bool,
    ) -> (res: bool)
        requires
            self.inv(),
        ensures
            res <==> ((sees_region || self.seen_contains_spec(region@, segment))
                && !granter_live
                && !held_live),
    {
        if !sees_region && !self.is_seen(region, segment) {
            return false;
        }
        !granter_live && !held_live
    }

    /// Snapshot of currently retiring host region names.
    pub fn retiring_regions(&self) -> (res: Vec<String>)
        requires
            self.inv(),
        ensures
            res@.len() == self.retiring_len_spec(),
    {
        let mut out: Vec<String> = Vec::new();
        let mut i: usize = 0;
        while i < self.retiring.len()
            invariant
                0 <= i <= self.retiring@.len(),
                out@.len() == i,
            decreases self.retiring@.len() - i,
        {
            out.push(self.retiring[i].clone());
            i = i + 1;
        }
        out
    }

    /// Snapshot of currently blocked tail segments by region name.
    pub fn blocked_tails(&self) -> (res: Vec<(String, Segment)>)
        requires
            self.inv(),
        ensures
            res@.len() == self.blocked_tails_len_spec(),
    {
        let mut out: Vec<(String, Segment)> = Vec::new();
        let mut i: usize = 0;
        while i < self.blocked_tails.len()
            invariant
                0 <= i <= self.blocked_tails@.len(),
                out@.len() == i,
            decreases self.blocked_tails@.len() - i,
        {
            out.push((self.blocked_tails[i].0.clone(), self.blocked_tails[i].1));
            i = i + 1;
        }
        out
    }

    /// Snapshot of segment granter entries for handover boundary serialization.
    pub fn granted_entries(&self) -> (res: Vec<((String, Segment), u64)>)
        requires
            self.inv(),
        ensures
            res@.len() == self.granted_len_spec(),
    {
        let mut out: Vec<((String, Segment), u64)> = Vec::new();
        let mut i: usize = 0;
        while i < self.granted.len()
            invariant
                0 <= i <= self.granted@.len(),
                out@.len() == i,
            decreases self.granted@.len() - i,
        {
            out.push(((self.granted[i].0.clone(), self.granted[i].1), self.granted[i].2));
            i = i + 1;
        }
        out
    }

    /// Snapshot of `seen` entries for handover boundary serialization.
    pub fn seen_entries(&self) -> (res: Vec<(String, Segment)>)
        requires
            self.inv(),
        ensures
            res@.len() == self.seen_len_spec(),
    {
        let mut out: Vec<(String, Segment)> = Vec::new();
        let mut i: usize = 0;
        while i < self.seen.len()
            invariant
                0 <= i <= self.seen@.len(),
                out@.len() == i,
            decreases self.seen@.len() - i,
        {
            out.push((self.seen[i].0.clone(), self.seen[i].1));
            i = i + 1;
        }
        out
    }

    proof fn lemma_same_tables(a: Self, b: Self)
        ensures
            a.retiring@ == b.retiring@ ==> forall|r: Seq<char>|
                a.retiring_contains_spec(r) <==> b.retiring_contains_spec(r),
            a.blocked_tails@ == b.blocked_tails@ ==> forall|r: Seq<char>|
                a.blocked_tail_spec(r) == b.blocked_tail_spec(r),
            a.granted@ == b.granted@ ==> forall|r: Seq<char>, s: Segment|
                a.granter_spec(r, s) == b.granter_spec(r, s),
            a.seen@ == b.seen@ ==> forall|r: Seq<char>, s: Segment|
                a.seen_contains_spec(r, s) <==> b.seen_contains_spec(r, s),
    {
    }

    fn insert_retiring(&mut self, region: String)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            forall|r: Seq<char>|
                final(self).retiring_contains_spec(r) <==> (old(self).retiring_contains_spec(r)
                    || r == region@),
            final(self).blocked_tails@ == old(self).blocked_tails@,
            forall|r: Seq<char>|
                final(self).blocked_tail_spec(r) == old(self).blocked_tail_spec(r),
            final(self).granted@ == old(self).granted@,
            forall|r: Seq<char>, s: Segment|
                final(self).granter_spec(r, s) == old(self).granter_spec(r, s),
            final(self).seen@ == old(self).seen@,
            forall|r: Seq<char>, s: Segment|
                final(self).seen_contains_spec(r, s) <==> old(self).seen_contains_spec(r, s),
            final(self).out.view() == old(self).out.view(),
    {
        let mut i: usize = 0;
        while i < self.retiring.len()
            invariant
                self.inv(),
                0 <= i <= self.retiring@.len(),
                self.retiring@ == old(self).retiring@,
                forall|k: int| 0 <= k < i ==> (#[trigger] self.retiring@[k])@ != region@,
            decreases self.retiring@.len() - i,
        {
            if str_eq(self.retiring[i].as_str(), region.as_str()) {
                proof {
                    assert(old(self).retiring@[i as int]@ == region@);
                }
                return;
            }
            i = i + 1;
        }
        let ghost prev = self.retiring@;
        self.retiring.push(region);
        proof {
            assert forall|r: Seq<char>|
                self.retiring_contains_spec(r) <==> (old(self).retiring_contains_spec(r)
                    || r == region@) by {
                if self.retiring_contains_spec(r) {
                    let idx = choose|j: int|
                        0 <= j < self.retiring@.len() && (#[trigger] self.retiring@[j])@ == r;
                    if idx < prev.len() {
                        assert(old(self).retiring@[idx]@ == r);
                    } else {
                        assert(r == region@);
                    }
                }
                if old(self).retiring_contains_spec(r) {
                    let idx = choose|j: int|
                        0 <= j < prev.len() && (#[trigger] prev[j])@ == r;
                    assert(self.retiring@[idx]@ == r);
                } else if r == region@ {
                    assert(self.retiring@[prev.len() as int]@ == r);
                }
            };
        }
    }

    fn remove_retiring(&mut self, region: &str) -> (removed: bool)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            removed <==> old(self).retiring_contains_spec(region@),
            forall|r: Seq<char>|
                final(self).retiring_contains_spec(r) <==> (old(self).retiring_contains_spec(r)
                    && r != region@),
            final(self).blocked_tails@ == old(self).blocked_tails@,
            forall|r: Seq<char>|
                final(self).blocked_tail_spec(r) == old(self).blocked_tail_spec(r),
            final(self).granted@ == old(self).granted@,
            forall|r: Seq<char>, s: Segment|
                final(self).granter_spec(r, s) == old(self).granter_spec(r, s),
            final(self).seen@ == old(self).seen@,
            forall|r: Seq<char>, s: Segment|
                final(self).seen_contains_spec(r, s) <==> old(self).seen_contains_spec(r, s),
            final(self).out.view() == old(self).out.view(),
    {
        let mut i: usize = 0;
        while i < self.retiring.len()
            invariant
                self.inv(),
                0 <= i <= self.retiring@.len(),
                self.retiring@ == old(self).retiring@,
                forall|k: int| 0 <= k < i ==> (#[trigger] self.retiring@[k])@ != region@,
            decreases self.retiring@.len() - i,
        {
            if str_eq(self.retiring[i].as_str(), region) {
                let ghost prev = self.retiring@;
                self.retiring.remove(i);
                proof {
                    assert(old(self).retiring@[i as int]@ == region@);
                    assert forall|r: Seq<char>|
                        self.retiring_contains_spec(r) <==> (old(self).retiring_contains_spec(r)
                            && r != region@) by {
                        if self.retiring_contains_spec(r) {
                            let idx = choose|j: int|
                                0 <= j < self.retiring@.len()
                                    && (#[trigger] self.retiring@[j])@ == r;
                            if idx < i as int {
                                assert(prev[idx]@ == r);
                                assert(idx != i as int);
                                assert(r != region@);
                            } else {
                                assert(prev[idx + 1]@ == r);
                                assert(idx + 1 != i as int);
                                assert(r != region@);
                            }
                        }
                        if old(self).retiring_contains_spec(r) && r != region@ {
                            let idx = choose|j: int|
                                0 <= j < prev.len() && (#[trigger] prev[j])@ == r;
                            assert(idx != i as int);
                            if idx < i as int {
                                assert(self.retiring@[idx]@ == r);
                            } else {
                                assert(self.retiring@[idx - 1]@ == r);
                            }
                        }
                    };
                }
                return true;
            }
            i = i + 1;
        }
        false
    }

    fn set_blocked_tail(&mut self, region: String, segment: Segment)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            forall|r: Seq<char>|
                final(self).blocked_tail_spec(r) == if r == region@ {
                    Some(segment)
                } else {
                    old(self).blocked_tail_spec(r)
                },
            final(self).retiring@ == old(self).retiring@,
            forall|r: Seq<char>|
                final(self).retiring_contains_spec(r) <==> old(self).retiring_contains_spec(r),
            final(self).granted@ == old(self).granted@,
            forall|r: Seq<char>, s: Segment|
                final(self).granter_spec(r, s) == old(self).granter_spec(r, s),
            final(self).seen@ == old(self).seen@,
            forall|r: Seq<char>, s: Segment|
                final(self).seen_contains_spec(r, s) <==> old(self).seen_contains_spec(r, s),
            final(self).out.view() == old(self).out.view(),
    {
        let mut i: usize = 0;
        while i < self.blocked_tails.len()
            invariant
                self.inv(),
                0 <= i <= self.blocked_tails@.len(),
                self.blocked_tails@ == old(self).blocked_tails@,
                forall|k: int| 0 <= k < i ==> (#[trigger] self.blocked_tails@[k]).0@ != region@,
            decreases self.blocked_tails@.len() - i,
        {
            if str_eq(self.blocked_tails[i].0.as_str(), region.as_str()) {
                let ghost prev = self.blocked_tails@;
                self.blocked_tails.set(i, (region, segment));
                proof {
                    assert forall|r: Seq<char>|
                        self.blocked_tail_spec(r) == if r == region@ {
                            Some(segment)
                        } else {
                            old(self).blocked_tail_spec(r)
                        } by {
                        if r == region@ {
                            assert(self.blocked_tails@[i as int].0@ == region@);
                            let chosen = choose|j: int|
                                0 <= j < self.blocked_tails@.len()
                                    && (#[trigger] self.blocked_tails@[j]).0@ == region@;
                            assert(chosen == i as int);
                        } else {
                            if exists|j: int|
                                0 <= j < prev.len() && (#[trigger] prev[j]).0@ == r
                            {
                                let j0 = choose|j: int|
                                    0 <= j < prev.len() && (#[trigger] prev[j]).0@ == r;
                                assert(j0 != i as int);
                                assert(self.blocked_tails@[j0] == prev[j0]);
                                let j1 = choose|j: int|
                                    0 <= j < self.blocked_tails@.len()
                                        && (#[trigger] self.blocked_tails@[j]).0@ == r;
                                assert(j1 == j0);
                            } else {
                                assert(!exists|j: int|
                                    0 <= j < self.blocked_tails@.len()
                                        && (#[trigger] self.blocked_tails@[j]).0@ == r);
                            }
                        }
                    };
                }
                return;
            }
            i = i + 1;
        }
        let ghost prev = self.blocked_tails@;
        self.blocked_tails.push((region, segment));
        proof {
            assert forall|r: Seq<char>|
                self.blocked_tail_spec(r) == if r == region@ {
                    Some(segment)
                } else {
                    old(self).blocked_tail_spec(r)
                } by {
                if r == region@ {
                    assert(self.blocked_tails@[prev.len() as int].0@ == region@);
                    let chosen = choose|j: int|
                        0 <= j < self.blocked_tails@.len()
                            && (#[trigger] self.blocked_tails@[j]).0@ == region@;
                    assert(chosen == prev.len() as int);
                } else {
                    if exists|j: int| 0 <= j < prev.len() && (#[trigger] prev[j]).0@ == r {
                        let j0 = choose|j: int|
                            0 <= j < prev.len() && (#[trigger] prev[j]).0@ == r;
                        assert(self.blocked_tails@[j0] == prev[j0]);
                        let j1 = choose|j: int|
                            0 <= j < self.blocked_tails@.len()
                                && (#[trigger] self.blocked_tails@[j]).0@ == r;
                        assert(j1 == j0);
                    } else {
                        assert(!exists|j: int|
                            0 <= j < self.blocked_tails@.len()
                                && (#[trigger] self.blocked_tails@[j]).0@ == r);
                    }
                }
            };
        }
    }

    fn remove_blocked_tail(&mut self, region: &str) -> (removed: bool)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            removed <==> old(self).blocked_tail_spec(region@).is_some(),
            forall|r: Seq<char>|
                final(self).blocked_tail_spec(r) == if r == region@ {
                    None
                } else {
                    old(self).blocked_tail_spec(r)
                },
            final(self).retiring@ == old(self).retiring@,
            forall|r: Seq<char>|
                final(self).retiring_contains_spec(r) <==> old(self).retiring_contains_spec(r),
            final(self).granted@ == old(self).granted@,
            forall|r: Seq<char>, s: Segment|
                final(self).granter_spec(r, s) == old(self).granter_spec(r, s),
            final(self).seen@ == old(self).seen@,
            forall|r: Seq<char>, s: Segment|
                final(self).seen_contains_spec(r, s) <==> old(self).seen_contains_spec(r, s),
            final(self).out.view() == old(self).out.view(),
    {
        let mut i: usize = 0;
        while i < self.blocked_tails.len()
            invariant
                self.inv(),
                0 <= i <= self.blocked_tails@.len(),
                self.blocked_tails@ == old(self).blocked_tails@,
                forall|k: int| 0 <= k < i ==> (#[trigger] self.blocked_tails@[k]).0@ != region@,
            decreases self.blocked_tails@.len() - i,
        {
            if str_eq(self.blocked_tails[i].0.as_str(), region) {
                let ghost prev = self.blocked_tails@;
                self.blocked_tails.remove(i);
                proof {
                    assert(prev[i as int].0@ == region@);
                    assert forall|r: Seq<char>|
                        self.blocked_tail_spec(r) == if r == region@ {
                            None
                        } else {
                            old(self).blocked_tail_spec(r)
                        } by {
                        if r == region@ {
                            assert(!exists|j: int|
                                0 <= j < self.blocked_tails@.len()
                                    && (#[trigger] self.blocked_tails@[j]).0@ == region@) by {
                                if exists|j: int|
                                    0 <= j < self.blocked_tails@.len()
                                        && (#[trigger] self.blocked_tails@[j]).0@ == region@
                                {
                                    let j = choose|j: int|
                                        0 <= j < self.blocked_tails@.len()
                                            && (#[trigger] self.blocked_tails@[j]).0@ == region@;
                                    if j < i as int {
                                        assert(prev[j].0@ == region@);
                                    } else {
                                        assert(prev[j + 1].0@ == region@);
                                    }
                                }
                            };
                        } else {
                            if exists|j: int|
                                0 <= j < prev.len() && (#[trigger] prev[j]).0@ == r
                            {
                                let j0 = choose|j: int|
                                    0 <= j < prev.len() && (#[trigger] prev[j]).0@ == r;
                                assert(j0 != i as int);
                                let j_new = if j0 < i as int { j0 } else { j0 - 1 };
                                assert(self.blocked_tails@[j_new] == prev[j0]);
                                let j1 = choose|j: int|
                                    0 <= j < self.blocked_tails@.len()
                                        && (#[trigger] self.blocked_tails@[j]).0@ == r;
                                assert(j1 == j_new);
                            } else {
                                assert(!exists|j: int|
                                    0 <= j < self.blocked_tails@.len()
                                        && (#[trigger] self.blocked_tails@[j]).0@ == r) by {
                                    if exists|j: int|
                                        0 <= j < self.blocked_tails@.len()
                                            && (#[trigger] self.blocked_tails@[j]).0@ == r
                                    {
                                        let j = choose|j: int|
                                            0 <= j < self.blocked_tails@.len()
                                                && (#[trigger] self.blocked_tails@[j]).0@ == r;
                                        if j < i as int {
                                            assert(prev[j].0@ == r);
                                        } else {
                                            assert(prev[j + 1].0@ == r);
                                        }
                                    }
                                };
                            }
                        }
                    };
                }
                return true;
            }
            i = i + 1;
        }
        false
    }

    fn upsert_granted(&mut self, region: String, segment: Segment, epoch: u64)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            forall|r: Seq<char>, s: Segment|
                final(self).granter_spec(r, s) == if r == region@ && s == segment {
                    Some(epoch)
                } else {
                    old(self).granter_spec(r, s)
                },
            final(self).retiring@ == old(self).retiring@,
            forall|r: Seq<char>|
                final(self).retiring_contains_spec(r) <==> old(self).retiring_contains_spec(r),
            final(self).blocked_tails@ == old(self).blocked_tails@,
            forall|r: Seq<char>|
                final(self).blocked_tail_spec(r) == old(self).blocked_tail_spec(r),
            final(self).seen@ == old(self).seen@,
            forall|r: Seq<char>, s: Segment|
                final(self).seen_contains_spec(r, s) <==> old(self).seen_contains_spec(r, s),
            final(self).out.view() == old(self).out.view(),
    {
        let mut i: usize = 0;
        while i < self.granted.len()
            invariant
                self.inv(),
                0 <= i <= self.granted@.len(),
                self.granted@ == old(self).granted@,
                forall|k: int|
                    0 <= k < i ==> !((#[trigger] self.granted@[k]).0@ == region@
                        && self.granted@[k].1 == segment),
            decreases self.granted@.len() - i,
        {
            if str_eq(self.granted[i].0.as_str(), region.as_str())
                && seg_eq(self.granted[i].1, segment)
            {
                let ghost prev = self.granted@;
                self.granted.set(i, (region, segment, epoch));
                proof {
                    assert forall|r: Seq<char>, s: Segment|
                        self.granter_spec(r, s) == if r == region@ && s == segment {
                            Some(epoch)
                        } else {
                            old(self).granter_spec(r, s)
                        } by {
                        if r == region@ && s == segment {
                            assert(self.granted@[i as int].0@ == r
                                && self.granted@[i as int].1 == s);
                            let chosen = choose|j: int|
                                0 <= j < self.granted@.len()
                                    && (#[trigger] self.granted@[j]).0@ == r
                                    && self.granted@[j].1 == s;
                            assert(chosen == i as int);
                        } else {
                            if exists|j: int|
                                0 <= j < prev.len() && (#[trigger] prev[j]).0@ == r
                                    && prev[j].1 == s
                            {
                                let j0 = choose|j: int|
                                    0 <= j < prev.len() && (#[trigger] prev[j]).0@ == r
                                        && prev[j].1 == s;
                                assert(j0 != i as int);
                                assert(self.granted@[j0] == prev[j0]);
                                let j1 = choose|j: int|
                                    0 <= j < self.granted@.len()
                                        && (#[trigger] self.granted@[j]).0@ == r
                                        && self.granted@[j].1 == s;
                                assert(j1 == j0);
                            } else {
                                assert(!exists|j: int|
                                    0 <= j < self.granted@.len()
                                        && (#[trigger] self.granted@[j]).0@ == r
                                        && self.granted@[j].1 == s);
                            }
                        }
                    };
                }
                return;
            }
            i = i + 1;
        }
        let ghost prev = self.granted@;
        self.granted.push((region, segment, epoch));
        proof {
            assert forall|r: Seq<char>, s: Segment|
                self.granter_spec(r, s) == if r == region@ && s == segment {
                    Some(epoch)
                } else {
                    old(self).granter_spec(r, s)
                } by {
                if r == region@ && s == segment {
                    assert(self.granted@[prev.len() as int].0@ == r
                        && self.granted@[prev.len() as int].1 == s);
                    let chosen = choose|j: int|
                        0 <= j < self.granted@.len()
                            && (#[trigger] self.granted@[j]).0@ == r
                            && self.granted@[j].1 == s;
                    assert(chosen == prev.len() as int);
                } else {
                    if exists|j: int|
                        0 <= j < prev.len() && (#[trigger] prev[j]).0@ == r && prev[j].1 == s
                    {
                        let j0 = choose|j: int|
                            0 <= j < prev.len() && (#[trigger] prev[j]).0@ == r
                                && prev[j].1 == s;
                        assert(self.granted@[j0] == prev[j0]);
                        let j1 = choose|j: int|
                            0 <= j < self.granted@.len()
                                && (#[trigger] self.granted@[j]).0@ == r
                                && self.granted@[j].1 == s;
                        assert(j1 == j0);
                    } else {
                        assert(!exists|j: int|
                            0 <= j < self.granted@.len()
                                && (#[trigger] self.granted@[j]).0@ == r
                                && self.granted@[j].1 == s);
                    }
                }
            };
        }
    }

    fn remove_granted(&mut self, region: &str, segment: Segment)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            forall|r: Seq<char>, s: Segment|
                final(self).granter_spec(r, s) == if r == region@ && s == segment {
                    None
                } else {
                    old(self).granter_spec(r, s)
                },
            final(self).retiring@ == old(self).retiring@,
            forall|r: Seq<char>|
                final(self).retiring_contains_spec(r) <==> old(self).retiring_contains_spec(r),
            final(self).blocked_tails@ == old(self).blocked_tails@,
            forall|r: Seq<char>|
                final(self).blocked_tail_spec(r) == old(self).blocked_tail_spec(r),
            final(self).seen@ == old(self).seen@,
            forall|r: Seq<char>, s: Segment|
                final(self).seen_contains_spec(r, s) <==> old(self).seen_contains_spec(r, s),
            final(self).out.view() == old(self).out.view(),
    {
        let mut i: usize = 0;
        while i < self.granted.len()
            invariant
                self.inv(),
                0 <= i <= self.granted@.len(),
                self.granted@ == old(self).granted@,
                forall|k: int|
                    0 <= k < i ==> !((#[trigger] self.granted@[k]).0@ == region@
                        && self.granted@[k].1 == segment),
            decreases self.granted@.len() - i,
        {
            if str_eq(self.granted[i].0.as_str(), region) && seg_eq(self.granted[i].1, segment) {
                let ghost prev = self.granted@;
                self.granted.remove(i);
                proof {
                    assert forall|r: Seq<char>, s: Segment|
                        self.granter_spec(r, s) == if r == region@ && s == segment {
                            None
                        } else {
                            old(self).granter_spec(r, s)
                        } by {
                        if r == region@ && s == segment {
                            assert(!exists|j: int|
                                0 <= j < self.granted@.len()
                                    && (#[trigger] self.granted@[j]).0@ == r
                                    && self.granted@[j].1 == s) by {
                                if exists|j: int|
                                    0 <= j < self.granted@.len()
                                        && (#[trigger] self.granted@[j]).0@ == r
                                        && self.granted@[j].1 == s
                                {
                                    let j = choose|j: int|
                                        0 <= j < self.granted@.len()
                                            && (#[trigger] self.granted@[j]).0@ == r
                                            && self.granted@[j].1 == s;
                                    if j < i as int {
                                        assert(prev[j].0@ == r && prev[j].1 == s);
                                    } else {
                                        assert(prev[j + 1].0@ == r && prev[j + 1].1 == s);
                                    }
                                }
                            };
                        } else {
                            if exists|j: int|
                                0 <= j < prev.len() && (#[trigger] prev[j]).0@ == r
                                    && prev[j].1 == s
                            {
                                let j0 = choose|j: int|
                                    0 <= j < prev.len() && (#[trigger] prev[j]).0@ == r
                                        && prev[j].1 == s;
                                assert(j0 != i as int);
                                let j_new = if j0 < i as int { j0 } else { j0 - 1 };
                                assert(self.granted@[j_new] == prev[j0]);
                                let j1 = choose|j: int|
                                    0 <= j < self.granted@.len()
                                        && (#[trigger] self.granted@[j]).0@ == r
                                        && self.granted@[j].1 == s;
                                assert(j1 == j_new);
                            } else {
                                assert(!exists|j: int|
                                    0 <= j < self.granted@.len()
                                        && (#[trigger] self.granted@[j]).0@ == r
                                        && self.granted@[j].1 == s) by {
                                    if exists|j: int|
                                        0 <= j < self.granted@.len()
                                            && (#[trigger] self.granted@[j]).0@ == r
                                            && self.granted@[j].1 == s
                                    {
                                        let j = choose|j: int|
                                            0 <= j < self.granted@.len()
                                                && (#[trigger] self.granted@[j]).0@ == r
                                                && self.granted@[j].1 == s;
                                        if j < i as int {
                                            assert(prev[j].0@ == r && prev[j].1 == s);
                                        } else {
                                            assert(prev[j + 1].0@ == r && prev[j + 1].1 == s);
                                        }
                                    }
                                };
                            }
                        }
                    };
                }
                return;
            }
            i = i + 1;
        }
    }

    fn insert_seen(&mut self, region: String, segment: Segment)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            forall|r: Seq<char>, s: Segment|
                final(self).seen_contains_spec(r, s) <==> (old(self).seen_contains_spec(r, s)
                    || (r == region@ && s == segment)),
            final(self).retiring@ == old(self).retiring@,
            forall|r: Seq<char>|
                final(self).retiring_contains_spec(r) <==> old(self).retiring_contains_spec(r),
            final(self).blocked_tails@ == old(self).blocked_tails@,
            forall|r: Seq<char>|
                final(self).blocked_tail_spec(r) == old(self).blocked_tail_spec(r),
            final(self).granted@ == old(self).granted@,
            forall|r: Seq<char>, s: Segment|
                final(self).granter_spec(r, s) == old(self).granter_spec(r, s),
            final(self).out.view() == old(self).out.view(),
    {
        let mut i: usize = 0;
        while i < self.seen.len()
            invariant
                self.inv(),
                0 <= i <= self.seen@.len(),
                self.seen@ == old(self).seen@,
                forall|k: int|
                    0 <= k < i ==> !((#[trigger] self.seen@[k]).0@ == region@
                        && self.seen@[k].1 == segment),
            decreases self.seen@.len() - i,
        {
            if str_eq(self.seen[i].0.as_str(), region.as_str()) && seg_eq(self.seen[i].1, segment) {
                proof {
                    assert(old(self).seen@[i as int].0@ == region@
                        && old(self).seen@[i as int].1 == segment);
                }
                return;
            }
            i = i + 1;
        }
        let ghost prev = self.seen@;
        self.seen.push((region, segment));
        proof {
            assert forall|r: Seq<char>, s: Segment|
                self.seen_contains_spec(r, s) <==> (old(self).seen_contains_spec(r, s)
                    || (r == region@ && s == segment)) by {
                if self.seen_contains_spec(r, s) {
                    let idx = choose|j: int|
                        0 <= j < self.seen@.len() && (#[trigger] self.seen@[j]).0@ == r
                            && self.seen@[j].1 == s;
                    if idx < prev.len() {
                        assert(prev[idx].0@ == r && prev[idx].1 == s);
                    } else {
                        assert(r == region@ && s == segment);
                    }
                }
                if old(self).seen_contains_spec(r, s) {
                    let idx = choose|j: int|
                        0 <= j < prev.len() && (#[trigger] prev[j]).0@ == r && prev[j].1 == s;
                    assert(self.seen@[idx].0@ == r && self.seen@[idx].1 == s);
                } else if r == region@ && s == segment {
                    assert(self.seen@[prev.len() as int].0@ == r
                        && self.seen@[prev.len() as int].1 == s);
                }
            };
        }
    }

    fn remove_seen(&mut self, region: &str, segment: Segment)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            forall|r: Seq<char>, s: Segment|
                final(self).seen_contains_spec(r, s) <==> (old(self).seen_contains_spec(r, s)
                    && !(r == region@ && s == segment)),
            final(self).retiring@ == old(self).retiring@,
            forall|r: Seq<char>|
                final(self).retiring_contains_spec(r) <==> old(self).retiring_contains_spec(r),
            final(self).blocked_tails@ == old(self).blocked_tails@,
            forall|r: Seq<char>|
                final(self).blocked_tail_spec(r) == old(self).blocked_tail_spec(r),
            final(self).granted@ == old(self).granted@,
            forall|r: Seq<char>, s: Segment|
                final(self).granter_spec(r, s) == old(self).granter_spec(r, s),
            final(self).out.view() == old(self).out.view(),
    {
        let mut i: usize = 0;
        while i < self.seen.len()
            invariant
                self.inv(),
                0 <= i <= self.seen@.len(),
                self.seen@ == old(self).seen@,
                forall|k: int|
                    0 <= k < i ==> !((#[trigger] self.seen@[k]).0@ == region@
                        && self.seen@[k].1 == segment),
            decreases self.seen@.len() - i,
        {
            if str_eq(self.seen[i].0.as_str(), region) && seg_eq(self.seen[i].1, segment) {
                let ghost prev = self.seen@;
                self.seen.remove(i);
                proof {
                    assert forall|r: Seq<char>, s: Segment|
                        self.seen_contains_spec(r, s) <==> (old(self).seen_contains_spec(r, s)
                            && !(r == region@ && s == segment)) by {
                        if self.seen_contains_spec(r, s) {
                            let idx = choose|j: int|
                                0 <= j < self.seen@.len() && (#[trigger] self.seen@[j]).0@ == r
                                    && self.seen@[j].1 == s;
                            if idx < i as int {
                                assert(prev[idx].0@ == r && prev[idx].1 == s);
                                assert(idx != i as int);
                                assert(!(r == region@ && s == segment));
                            } else {
                                assert(prev[idx + 1].0@ == r && prev[idx + 1].1 == s);
                                assert(idx + 1 != i as int);
                                assert(!(r == region@ && s == segment));
                            }
                        }
                        if old(self).seen_contains_spec(r, s) && !(r == region@ && s == segment) {
                            let idx = choose|j: int|
                                0 <= j < prev.len() && (#[trigger] prev[j]).0@ == r
                                    && prev[j].1 == s;
                            assert(idx != i as int);
                            if idx < i as int {
                                assert(self.seen@[idx].0@ == r && self.seen@[idx].1 == s);
                            } else {
                                assert(self.seen@[idx - 1].0@ == r && self.seen@[idx - 1].1 == s);
                            }
                        }
                    };
                }
                return;
            }
            i = i + 1;
        }
    }
}

impl Machine for RegionBook {
    type Input = RegionBookInput;
    type Output = RegionBookOutput;

    open spec fn inv(&self) -> bool {
        self.inv_spec()
    }

    open spec fn spec_step(pre: Self, post: Self, input: Self::Input) -> bool {
        &&& pre.inv()
        &&& post.inv()
        &&& match input {
            RegionBookInput::ReopenRegions { regions } => {
                &&& forall|r: Seq<char>|
                    post.retiring_contains_spec(r) <==> (pre.retiring_contains_spec(r)
                        && !seq_contains_str(regions@, r))
                &&& forall|r: Seq<char>| post.blocked_tail_spec(r) == pre.blocked_tail_spec(r)
                &&& forall|r: Seq<char>, s: Segment|
                    post.granter_spec(r, s) == pre.granter_spec(r, s)
                &&& forall|r: Seq<char>, s: Segment|
                    post.seen_contains_spec(r, s) <==> pre.seen_contains_spec(r, s)
                &&& post.out_view_spec() == pre.out_view_spec()
            }
            RegionBookInput::RecordRetire { region, retired } => {
                &&& forall|r: Seq<char>|
                    post.retiring_contains_spec(r) <==> if retired {
                        pre.retiring_contains_spec(r) && r != region@
                    } else {
                        pre.retiring_contains_spec(r) || r == region@
                    }
                &&& forall|r: Seq<char>| post.blocked_tail_spec(r) == pre.blocked_tail_spec(r)
                &&& forall|r: Seq<char>, s: Segment|
                    post.granter_spec(r, s) == pre.granter_spec(r, s)
                &&& forall|r: Seq<char>, s: Segment|
                    post.seen_contains_spec(r, s) <==> pre.seen_contains_spec(r, s)
                &&& post.out_view_spec() == pre.out_view_spec()
            }
            RegionBookInput::RecordGrant {
                region,
                epoch,
                entries,
            } => {
                &&& forall|r: Seq<char>|
                    post.retiring_contains_spec(r) <==> pre.retiring_contains_spec(r)
                &&& forall|r: Seq<char>|
                    post.blocked_tail_spec(r) == if r == region@ {
                        None
                    } else {
                        pre.blocked_tail_spec(r)
                    }
                &&& forall|r: Seq<char>, s: Segment|
                    post.granter_spec(r, s) == if r == region@ && entries_has_seg(entries@, s) {
                        Some(epoch)
                    } else {
                        pre.granter_spec(r, s)
                    }
                &&& forall|r: Seq<char>, s: Segment|
                    post.seen_contains_spec(r, s) <==> (pre.seen_contains_spec(r, s)
                        || (r == region@ && entries_has_held_seg(entries@, s)))
                &&& post.out_view_spec() == pre.out_view_spec()
            }
            RegionBookInput::RecordWithdraw { region, segment } => {
                &&& forall|r: Seq<char>|
                    post.retiring_contains_spec(r) <==> pre.retiring_contains_spec(r)
                &&& forall|r: Seq<char>|
                    post.blocked_tail_spec(r) == if r == region@ {
                        None
                    } else {
                        pre.blocked_tail_spec(r)
                    }
                &&& forall|r: Seq<char>, s: Segment|
                    post.granter_spec(r, s) == if r == region@ && s == segment {
                        None
                    } else {
                        pre.granter_spec(r, s)
                    }
                &&& forall|r: Seq<char>, s: Segment|
                    post.seen_contains_spec(r, s) <==> (pre.seen_contains_spec(r, s)
                        && !(r == region@ && s == segment))
                &&& post.out_view_spec() == pre.out_view_spec()
            }
            RegionBookInput::RecordBlockedTail { region, segment } => {
                &&& forall|r: Seq<char>|
                    post.retiring_contains_spec(r) <==> pre.retiring_contains_spec(r)
                &&& forall|r: Seq<char>|
                    post.blocked_tail_spec(r) == if r == region@ {
                        Some(segment)
                    } else {
                        pre.blocked_tail_spec(r)
                    }
                &&& forall|r: Seq<char>, s: Segment|
                    post.granter_spec(r, s) == pre.granter_spec(r, s)
                &&& forall|r: Seq<char>, s: Segment|
                    post.seen_contains_spec(r, s) <==> pre.seen_contains_spec(r, s)
                &&& post.out_view_spec() == pre.out_view_spec()
            }
            RegionBookInput::Reconcile {
                cleared_tails,
                freed_tails,
                retired_regions,
            } => {
                let any_freed = exists|r: Seq<char>|
                    pre.blocked_tail_spec(r).is_some()
                        && !seq_contains_str(cleared_tails@, r)
                        && seq_contains_str(freed_tails@, r);
                let out_before = pre.out_view_spec();
                let out_after = post.out_view_spec();
                let emitted = out_after.subrange(out_before.len() as int, out_after.len() as int);
                &&& forall|r: Seq<char>|
                    post.blocked_tail_spec(r) == if seq_contains_str(cleared_tails@, r)
                        || seq_contains_str(freed_tails@, r)
                    {
                        None
                    } else {
                        pre.blocked_tail_spec(r)
                    }
                &&& forall|r: Seq<char>|
                    post.retiring_contains_spec(r) <==> (pre.retiring_contains_spec(r)
                        && !seq_contains_str(retired_regions@, r))
                &&& forall|r: Seq<char>, s: Segment|
                    post.granter_spec(r, s) == pre.granter_spec(r, s)
                &&& forall|r: Seq<char>, s: Segment|
                    post.seen_contains_spec(r, s) <==> pre.seen_contains_spec(r, s)
                &&& out_after.len() >= out_before.len()
                &&& out_after.subrange(0, out_before.len() as int) == out_before
                &&& (any_freed <==> (emitted.len() > 0
                    && emitted.last() == RegionBookOutput::TailFreed))
                &&& forall|r: Seq<char>|
                    (pre.retiring_contains_spec(r) && seq_contains_str(retired_regions@, r))
                        <==> exists|idx: int|
                            0 <= idx < emitted.len()
                                && match #[trigger] emitted[idx] {
                                    RegionBookOutput::HostRegionRetired { region } => region@ == r,
                                    RegionBookOutput::TailFreed => false,
                                }
            }
            RegionBookInput::Restore {
                retiring,
                blocked_tails,
                granted,
                seen,
            } => {
                &&& forall|r: Seq<char>|
                    post.retiring_contains_spec(r) <==> seq_contains_str(retiring@, r)
                &&& forall|r: Seq<char>|
                    post.blocked_tail_spec(r).is_some() <==> exists|i: int|
                        0 <= i < blocked_tails@.len() && (#[trigger] blocked_tails@[i]).0@ == r
                &&& forall|r: Seq<char>, s: Segment|
                    post.granter_spec(r, s).is_some() <==> exists|i: int|
                        0 <= i < granted@.len() && (#[trigger] granted@[i]).0.0@ == r
                            && granted@[i].0.1 == s
                &&& forall|r: Seq<char>, s: Segment|
                    post.seen_contains_spec(r, s) <==> exists|i: int|
                        0 <= i < seen@.len() && (#[trigger] seen@[i]).0@ == r && seen@[i].1 == s
                &&& post.out_view_spec().len() == 0
            }
        }
    }

    fn take(&mut self, input: Self::Input) {
        let ghost pre = *self;
        match input {
            RegionBookInput::ReopenRegions { regions } => {
                let mut i: usize = 0;
                while i < regions.len()
                    invariant
                        self.inv(),
                        0 <= i <= regions@.len(),
                        forall|r: Seq<char>|
                            #[trigger] self.retiring_contains_spec(r) <==> (pre.retiring_contains_spec(r)
                                && !seq_contains_str(regions@.subrange(0, i as int), r)),
                        self.blocked_tails@ == pre.blocked_tails@,
                        self.granted@ == pre.granted@,
                        self.seen@ == pre.seen@,
                        self.out.view() == pre.out.view(),
                    decreases regions@.len() - i,
                {
                    let ghost before = *self;
                    let s = regions[i].as_str();
                    let _ = self.remove_retiring(s);
                    i = i + 1;
                    proof {
                        assert(s@ == regions@[(i - 1) as int]@);
                        assert forall|r: Seq<char>|
                            #[trigger] self.retiring_contains_spec(r) <==> (pre.retiring_contains_spec(r)
                                && !seq_contains_str(regions@.subrange(0, i as int), r)) by {
                            assert(before.retiring_contains_spec(r)
                                <==> (pre.retiring_contains_spec(r)
                                    && !seq_contains_str(
                                        regions@.subrange(0, (i - 1) as int),
                                        r,
                                    )));
                            assert(seq_contains_str(regions@.subrange(0, i as int), r)
                                <==> (seq_contains_str(regions@.subrange(0, (i - 1) as int), r)
                                    || regions@[(i - 1) as int]@ == r)) by {
                                if seq_contains_str(regions@.subrange(0, i as int), r) {
                                    let idx = choose|k: int|
                                        0 <= k < i && (#[trigger] regions@.subrange(
                                            0,
                                            i as int,
                                        )[k])@ == r;
                                    if idx < (i - 1) as int {
                                        assert(regions@.subrange(0, (i - 1) as int)[idx]@ == r);
                                    } else {
                                        assert(regions@[(i - 1) as int]@ == r);
                                    }
                                }
                                if seq_contains_str(regions@.subrange(0, (i - 1) as int), r) {
                                    let idx = choose|k: int|
                                        0 <= k < i - 1 && (#[trigger] regions@.subrange(
                                            0,
                                            (i - 1) as int,
                                        )[k])@ == r;
                                    assert(regions@.subrange(0, i as int)[idx]@ == r);
                                } else if regions@[(i - 1) as int]@ == r {
                                    assert(regions@.subrange(0, i as int)[(i - 1) as int]@ == r);
                                }
                            };
                        };
                    }
                }
                proof {
                    assert(regions@.subrange(0, regions@.len() as int) =~= regions@);
                    Self::lemma_same_tables(pre, *self);
                }
            }
            RegionBookInput::RecordRetire { region, retired } => {
                if retired {
                    let _ = self.remove_retiring(region.as_str());
                } else {
                    self.insert_retiring(region);
                }
            }
            RegionBookInput::RecordGrant {
                region,
                epoch,
                entries,
            } => {
                let mut i: usize = 0;
                while i < entries.len()
                    invariant
                        self.inv(),
                        0 <= i <= entries@.len(),
                        self.retiring@ == pre.retiring@,
                        self.blocked_tails@ == pre.blocked_tails@,
                        self.out.view() == pre.out.view(),
                        forall|r: Seq<char>, s: Segment|
                            self.granter_spec(r, s) == if r == region@
                                && entries_has_seg(entries@.subrange(0, i as int), s)
                            {
                                Some(epoch)
                            } else {
                                pre.granter_spec(r, s)
                            },
                        forall|r: Seq<char>, s: Segment|
                            #[trigger] self.seen_contains_spec(r, s) <==> (pre.seen_contains_spec(r, s)
                                || (r == region@
                                    && entries_has_held_seg(entries@.subrange(0, i as int), s))),
                    decreases entries@.len() - i,
                {
                    let ghost before_i = *self;
                    let (segment, held_at_grant) = entries[i];
                    if held_at_grant {
                        self.insert_seen(clone_string(&region), segment);
                    }
                    self.upsert_granted(clone_string(&region), segment, epoch);
                    i = i + 1;
                    proof {
                        assert forall|s: Segment|
                            entries_has_seg(entries@.subrange(0, i as int), s)
                                <==> (entries_has_seg(entries@.subrange(0, (i - 1) as int), s)
                                    || segment == s) by {
                            if entries_has_seg(entries@.subrange(0, i as int), s) {
                                let idx = choose|k: int|
                                    0 <= k < i && (#[trigger] entries@.subrange(
                                        0,
                                        i as int,
                                    )[k]).0 == s;
                                if idx < (i - 1) as int {
                                    assert(entries@.subrange(0, (i - 1) as int)[idx].0 == s);
                                }
                            }
                            if entries_has_seg(entries@.subrange(0, (i - 1) as int), s) {
                                let idx = choose|k: int|
                                    0 <= k < i - 1 && (#[trigger] entries@.subrange(0, (i - 1) as int)[k]).0
                                        == s;
                                assert(entries@.subrange(0, i as int)[idx].0 == s);
                            } else if segment == s {
                                assert(entries@.subrange(0, i as int)[(i - 1) as int].0 == s);
                            }
                        };
                        assert forall|s: Segment|
                            entries_has_held_seg(entries@.subrange(0, i as int), s)
                                <==> (entries_has_held_seg(entries@.subrange(0, (i - 1) as int), s)
                                    || (held_at_grant && segment == s)) by {
                            if entries_has_held_seg(entries@.subrange(0, i as int), s) {
                                let idx = choose|k: int|
                                    0 <= k < i
                                        && (#[trigger] entries@.subrange(0, i as int)[k]).0
                                            == s
                                        && entries@.subrange(0, i as int)[k].1;
                                if idx < (i - 1) as int {
                                    assert(entries@.subrange(0, (i - 1) as int)[idx].0 == s
                                        && entries@.subrange(0, (i - 1) as int)[idx].1);
                                }
                            }
                            if entries_has_held_seg(entries@.subrange(0, (i - 1) as int), s) {
                                let idx = choose|k: int|
                                    0 <= k < i - 1 && (#[trigger] entries@.subrange(0, (i - 1) as int)[k]).0
                                        == s
                                        && entries@.subrange(0, (i - 1) as int)[k].1;
                                assert(entries@.subrange(0, i as int)[idx].0 == s
                                    && entries@.subrange(0, i as int)[idx].1);
                            } else if held_at_grant && segment == s {
                                assert(entries@.subrange(0, i as int)[(i - 1) as int].0 == s
                                    && entries@.subrange(0, i as int)[(i - 1) as int].1);
                            }
                        };
                        assert forall|r: Seq<char>, s: Segment|
                            #[trigger] self.seen_contains_spec(r, s) <==> (pre.seen_contains_spec(r, s)
                                || (r == region@
                                    && entries_has_held_seg(entries@.subrange(0, i as int), s))) by {
                            assert(before_i.seen_contains_spec(r, s)
                                <==> (pre.seen_contains_spec(r, s)
                                    || (r == region@
                                        && entries_has_held_seg(
                                            entries@.subrange(0, (i - 1) as int),
                                            s,
                                        ))));
                        };
                    }
                }
                let _ = self.remove_blocked_tail(region.as_str());
                proof {
                    assert(entries@.subrange(0, entries@.len() as int) =~= entries@);
                    Self::lemma_same_tables(pre, *self);
                }
            }
            RegionBookInput::RecordWithdraw { region, segment } => {
                let _ = self.remove_blocked_tail(region.as_str());
                self.remove_granted(region.as_str(), segment);
                self.remove_seen(region.as_str(), segment);
            }
            RegionBookInput::RecordBlockedTail { region, segment } => {
                self.set_blocked_tail(region, segment);
            }
            RegionBookInput::Reconcile {
                cleared_tails,
                freed_tails,
                retired_regions,
            } => {
                let mut i: usize = 0;
                while i < cleared_tails.len()
                    invariant
                        self.inv(),
                        0 <= i <= cleared_tails@.len(),
                        self.retiring@ == pre.retiring@,
                        self.granted@ == pre.granted@,
                        self.seen@ == pre.seen@,
                        self.out.view() == pre.out.view(),
                        forall|r: Seq<char>|
                            self.blocked_tail_spec(r) == if seq_contains_str(
                                cleared_tails@.subrange(0, i as int),
                                r,
                            ) {
                                None
                            } else {
                                pre.blocked_tail_spec(r)
                            },
                    decreases cleared_tails@.len() - i,
                {
                    let _ = self.remove_blocked_tail(cleared_tails[i].as_str());
                    proof {
                        assert forall|r: Seq<char>|
                            seq_contains_str(cleared_tails@.subrange(0, (i + 1) as int), r)
                                <==> (seq_contains_str(cleared_tails@.subrange(0, i as int), r)
                                    || cleared_tails@[i as int]@ == r) by {
                            if seq_contains_str(cleared_tails@.subrange(0, (i + 1) as int), r) {
                                let idx = choose|k: int|
                                    0 <= k < i + 1 && (#[trigger] cleared_tails@.subrange(
                                        0,
                                        (i + 1) as int,
                                    )[k])@ == r;
                                if idx < i as int {
                                    assert(cleared_tails@.subrange(0, i as int)[idx]@ == r);
                                }
                            }
                            if seq_contains_str(cleared_tails@.subrange(0, i as int), r) {
                                let idx = choose|k: int|
                                    0 <= k < i && (#[trigger] cleared_tails@.subrange(
                                        0,
                                        i as int,
                                    )[k])@ == r;
                                assert(cleared_tails@.subrange(0, (i + 1) as int)[idx]@ == r);
                            } else if cleared_tails@[i as int]@ == r {
                                assert(cleared_tails@.subrange(0, (i + 1) as int)[i as int]@ == r);
                            }
                        };
                    }
                    i = i + 1;
                }
                proof {
                    assert(cleared_tails@.subrange(0, cleared_tails@.len() as int)
                        =~= cleared_tails@);
                }

                let mut any_freed = false;
                let mut j: usize = 0;
                while j < freed_tails.len()
                    invariant
                        self.inv(),
                        0 <= j <= freed_tails@.len(),
                        self.retiring@ == pre.retiring@,
                        self.granted@ == pre.granted@,
                        self.seen@ == pre.seen@,
                        self.out.view() == pre.out.view(),
                        forall|r: Seq<char>|
                            self.blocked_tail_spec(r) == if seq_contains_str(cleared_tails@, r)
                                || seq_contains_str(freed_tails@.subrange(0, j as int), r)
                            {
                                None
                            } else {
                                pre.blocked_tail_spec(r)
                            },
                        any_freed <==> exists|r: Seq<char>|
                            pre.blocked_tail_spec(r).is_some()
                                && !seq_contains_str(cleared_tails@, r)
                                && seq_contains_str(freed_tails@.subrange(0, j as int), r),
                    decreases freed_tails@.len() - j,
                {
                    let ghost prev_any = any_freed;
                    let removed = self.remove_blocked_tail(freed_tails[j].as_str());
                    if removed {
                        any_freed = true;
                    }
                    proof {
                        assert forall|r: Seq<char>|
                            seq_contains_str(freed_tails@.subrange(0, (j + 1) as int), r)
                                <==> (seq_contains_str(freed_tails@.subrange(0, j as int), r)
                                    || freed_tails@[j as int]@ == r) by {
                            if seq_contains_str(freed_tails@.subrange(0, (j + 1) as int), r) {
                                let idx = choose|k: int|
                                    0 <= k < j + 1 && (#[trigger] freed_tails@.subrange(
                                        0,
                                        (j + 1) as int,
                                    )[k])@ == r;
                                if idx < j as int {
                                    assert(freed_tails@.subrange(0, j as int)[idx]@ == r);
                                }
                            }
                            if seq_contains_str(freed_tails@.subrange(0, j as int), r) {
                                let idx = choose|k: int|
                                    0 <= k < j && (#[trigger] freed_tails@.subrange(
                                        0,
                                        j as int,
                                    )[k])@ == r;
                                assert(freed_tails@.subrange(0, (j + 1) as int)[idx]@ == r);
                            } else if freed_tails@[j as int]@ == r {
                                assert(freed_tails@.subrange(0, (j + 1) as int)[j as int]@ == r);
                            }
                        };
                        assert(any_freed <==> exists|r: Seq<char>|
                            pre.blocked_tail_spec(r).is_some()
                                && !seq_contains_str(cleared_tails@, r)
                                && seq_contains_str(freed_tails@.subrange(0, (j + 1) as int), r))
                        by {
                            if prev_any {
                                let r0 = choose|r: Seq<char>|
                                    pre.blocked_tail_spec(r).is_some()
                                        && !seq_contains_str(cleared_tails@, r)
                                        && seq_contains_str(
                                            freed_tails@.subrange(0, j as int),
                                            r,
                                        );
                                assert(seq_contains_str(
                                    freed_tails@.subrange(0, (j + 1) as int),
                                    r0,
                                ));
                            } else if removed {
                                let r0 = freed_tails@[j as int]@;
                                assert(pre.blocked_tail_spec(r0).is_some());
                                assert(!seq_contains_str(cleared_tails@, r0));
                                assert(seq_contains_str(
                                    freed_tails@.subrange(0, (j + 1) as int),
                                    r0,
                                ));
                            } else {
                                if exists|r: Seq<char>|
                                    pre.blocked_tail_spec(r).is_some()
                                        && !seq_contains_str(cleared_tails@, r)
                                        && seq_contains_str(
                                            freed_tails@.subrange(0, (j + 1) as int),
                                            r,
                                        )
                                {
                                    let r0 = choose|r: Seq<char>|
                                        pre.blocked_tail_spec(r).is_some()
                                            && !seq_contains_str(cleared_tails@, r)
                                            && seq_contains_str(
                                                freed_tails@.subrange(0, (j + 1) as int),
                                                r,
                                            );
                                    assert(r0 == freed_tails@[j as int]@);
                                    assert(false);
                                }
                            }
                        };
                    }
                    j = j + 1;
                }
                proof {
                    assert(freed_tails@.subrange(0, freed_tails@.len() as int) =~= freed_tails@);
                }

                let ghost out_before = pre.out.view();
                let mut k: usize = 0;
                while k < retired_regions.len()
                    invariant
                        self.inv(),
                        0 <= k <= retired_regions@.len(),
                        self.granted@ == pre.granted@,
                        self.seen@ == pre.seen@,
                        forall|r: Seq<char>|
                            self.blocked_tail_spec(r) == if seq_contains_str(cleared_tails@, r)
                                || seq_contains_str(freed_tails@, r)
                            {
                                None
                            } else {
                                pre.blocked_tail_spec(r)
                            },
                        forall|r: Seq<char>|
                            #[trigger] self.retiring_contains_spec(r) <==> (pre.retiring_contains_spec(r)
                                && !seq_contains_str(retired_regions@.subrange(0, k as int), r)),
                        self.out.view().len() >= out_before.len(),
                        self.out.view().subrange(0, out_before.len() as int) == out_before,
                        forall|idx: int|
                            out_before.len() <= idx < self.out.view().len() ==> match #[trigger] self.out.view()[idx] {
                                RegionBookOutput::HostRegionRetired { region } => pre.retiring_contains_spec(region@)
                                    && seq_contains_str(
                                        retired_regions@.subrange(0, k as int),
                                        region@,
                                    ),
                                RegionBookOutput::TailFreed => false,
                            },
                        forall|r: Seq<char>|
                            (pre.retiring_contains_spec(r)
                                && seq_contains_str(retired_regions@.subrange(0, k as int), r))
                                ==> exists|idx: int|
                                    out_before.len() <= idx < self.out.view().len()
                                        && match #[trigger] self.out.view()[idx] {
                                            RegionBookOutput::HostRegionRetired { region } => region@ == r,
                                            RegionBookOutput::TailFreed => false,
                                        },
                    decreases retired_regions@.len() - k,
                {
                    let ghost before_k = *self;
                    let ghost prev_out = self.out.view();
                    let removed = self.remove_retiring(retired_regions[k].as_str());
                    let ghost after_rm = *self;
                    if removed {
                        self.out.push_back(RegionBookOutput::HostRegionRetired {
                            region: clone_string(&retired_regions[k]),
                        });
                    }
                    k = k + 1;
                    proof {
                        Self::lemma_same_tables(after_rm, *self);
                        assert forall|r: Seq<char>|
                            seq_contains_str(retired_regions@.subrange(0, k as int), r)
                                <==> (seq_contains_str(
                                    retired_regions@.subrange(0, (k - 1) as int),
                                    r,
                                ) || retired_regions@[(k - 1) as int]@ == r) by {
                            if seq_contains_str(retired_regions@.subrange(0, k as int), r) {
                                let idx = choose|m: int|
                                    0 <= m < k && (#[trigger] retired_regions@.subrange(
                                        0,
                                        k as int,
                                    )[m])@ == r;
                                if idx < (k - 1) as int {
                                    assert(retired_regions@.subrange(0, (k - 1) as int)[idx]@
                                        == r);
                                }
                            }
                            if seq_contains_str(retired_regions@.subrange(0, (k - 1) as int), r) {
                                let idx = choose|m: int|
                                    0 <= m < k - 1 && (#[trigger] retired_regions@.subrange(
                                        0,
                                        (k - 1) as int,
                                    )[m])@ == r;
                                assert(retired_regions@.subrange(0, k as int)[idx]@ == r);
                            } else if retired_regions@[(k - 1) as int]@ == r {
                                assert(retired_regions@.subrange(0, k as int)[(k - 1) as int]@
                                    == r);
                            }
                        };
                        assert forall|r: Seq<char>|
                            #[trigger] self.retiring_contains_spec(r) <==> (pre.retiring_contains_spec(r)
                                && !seq_contains_str(
                                    retired_regions@.subrange(0, k as int),
                                    r,
                                )) by {
                            assert(before_k.retiring_contains_spec(r)
                                <==> (pre.retiring_contains_spec(r)
                                    && !seq_contains_str(
                                        retired_regions@.subrange(0, (k - 1) as int),
                                        r,
                                    )));
                            assert(after_rm.retiring_contains_spec(r)
                                <==> (before_k.retiring_contains_spec(r)
                                    && r != retired_regions@[(k - 1) as int]@));
                        };
                        assert(self.out.view().subrange(0, out_before.len() as int)
                            =~= out_before);
                        assert forall|idx: int|
                            out_before.len() <= idx < self.out.view().len() implies match #[trigger] self.out.view()[idx] {
                                RegionBookOutput::HostRegionRetired { region } => pre.retiring_contains_spec(region@)
                                    && seq_contains_str(
                                        retired_regions@.subrange(0, k as int),
                                        region@,
                                    ),
                                RegionBookOutput::TailFreed => false,
                            } by {
                            if idx < prev_out.len() {
                                assert(self.out.view()[idx] == prev_out[idx]);
                            } else {
                                assert(removed);
                                match self.out.view()[idx] {
                                    RegionBookOutput::HostRegionRetired { region } => {
                                        assert(region@ == retired_regions@[(k - 1) as int]@);
                                        assert(before_k.retiring_contains_spec(region@));
                                        assert(pre.retiring_contains_spec(region@));
                                        assert(seq_contains_str(
                                            retired_regions@.subrange(0, k as int),
                                            region@,
                                        ));
                                    }
                                    RegionBookOutput::TailFreed => {
                                        assert(false);
                                    }
                                }
                            }
                        };
                        assert forall|r: Seq<char>|
                            (pre.retiring_contains_spec(r)
                                && seq_contains_str(retired_regions@.subrange(0, k as int), r))
                                implies exists|idx: int|
                                    out_before.len() <= idx < self.out.view().len()
                                        && match #[trigger] self.out.view()[idx] {
                                            RegionBookOutput::HostRegionRetired { region } => region@ == r,
                                            RegionBookOutput::TailFreed => false,
                                        } by {
                            if seq_contains_str(retired_regions@.subrange(0, (k - 1) as int), r) {
                                let idx0 = choose|idx: int|
                                    out_before.len() <= idx < prev_out.len()
                                        && match #[trigger] prev_out[idx] {
                                            RegionBookOutput::HostRegionRetired { region } => region@ == r,
                                            RegionBookOutput::TailFreed => false,
                                        };
                                assert(self.out.view()[idx0] == prev_out[idx0]);
                            } else {
                                assert(r == retired_regions@[(k - 1) as int]@);
                                assert(removed);
                                let last_idx = prev_out.len() as int;
                                match self.out.view()[last_idx] {
                                    RegionBookOutput::HostRegionRetired { region } => {
                                        assert(region@ == r);
                                    }
                                    RegionBookOutput::TailFreed => {
                                        assert(false);
                                    }
                                }
                            }
                        };
                    }
                }
                proof {
                    assert(retired_regions@.subrange(0, retired_regions@.len() as int)
                        =~= retired_regions@);
                    Self::lemma_same_tables(pre, *self);
                }

                let ghost before_tail = *self;
                let ghost pre_tail_out = self.out.view();
                if any_freed {
                    self.out.push_back(RegionBookOutput::TailFreed);
                }
                proof {
                    Self::lemma_same_tables(before_tail, *self);
                    let out_after = self.out.view();
                    let emitted =
                        out_after.subrange(out_before.len() as int, out_after.len() as int);
                    assert(out_after.subrange(0, out_before.len() as int) =~= out_before);
                    if any_freed {
                        assert(emitted.len() > 0);
                        assert(emitted.last() == RegionBookOutput::TailFreed);
                    } else if emitted.len() > 0 {
                        let last_idx = out_after.len() - 1;
                        assert(emitted.last() == out_after[last_idx]);
                        assert(out_after[last_idx] != RegionBookOutput::TailFreed);
                    }
                    assert forall|r: Seq<char>|
                        (pre.retiring_contains_spec(r) && seq_contains_str(retired_regions@, r))
                            <==> exists|idx: int|
                                0 <= idx < emitted.len()
                                    && match #[trigger] emitted[idx] {
                                        RegionBookOutput::HostRegionRetired { region } => region@ == r,
                                        RegionBookOutput::TailFreed => false,
                                    } by {
                        if pre.retiring_contains_spec(r) && seq_contains_str(retired_regions@, r) {
                            let idx0 = choose|idx: int|
                                out_before.len() <= idx < pre_tail_out.len()
                                    && match #[trigger] pre_tail_out[idx] {
                                        RegionBookOutput::HostRegionRetired { region } => region@ == r,
                                        RegionBookOutput::TailFreed => false,
                                    };
                            let rel = idx0 - out_before.len() as int;
                            assert(emitted[rel] == pre_tail_out[idx0]);
                        }
                        if exists|idx: int|
                            0 <= idx < emitted.len()
                                && match #[trigger] emitted[idx] {
                                    RegionBookOutput::HostRegionRetired { region } => region@ == r,
                                    RegionBookOutput::TailFreed => false,
                                }
                        {
                            let idx = choose|idx: int|
                                0 <= idx < emitted.len()
                                    && match #[trigger] emitted[idx] {
                                        RegionBookOutput::HostRegionRetired { region } => region@ == r,
                                        RegionBookOutput::TailFreed => false,
                                    };
                            let abs = out_before.len() as int + idx;
                            assert(out_after[abs] == emitted[idx]);
                            if any_freed {
                                assert(abs < pre_tail_out.len());
                            }
                            assert(pre_tail_out[abs] == emitted[idx]);
                        }
                    };
                }
            }
            RegionBookInput::Restore {
                retiring,
                blocked_tails,
                granted,
                seen,
            } => {
                self.retiring = Vec::new();
                self.blocked_tails = Vec::new();
                self.granted = Vec::new();
                self.seen = Vec::new();
                self.out = FifoQueue::new();

                let mut i: usize = 0;
                while i < retiring.len()
                    invariant
                        self.inv(),
                        0 <= i <= retiring@.len(),
                        self.blocked_tails@.len() == 0,
                        self.granted@.len() == 0,
                        self.seen@.len() == 0,
                        self.out.view().len() == 0,
                        forall|r: Seq<char>|
                            self.retiring_contains_spec(r) <==> seq_contains_str(
                                retiring@.subrange(0, i as int),
                                r,
                            ),
                    decreases retiring@.len() - i,
                {
                    let ghost before_i = *self;
                    self.insert_retiring(clone_string(&retiring[i]));
                    i = i + 1;
                    proof {
                        assert forall|r: Seq<char>|
                            seq_contains_str(retiring@.subrange(0, i as int), r)
                                <==> (seq_contains_str(retiring@.subrange(0, (i - 1) as int), r)
                                    || retiring@[(i - 1) as int]@ == r) by {
                            if seq_contains_str(retiring@.subrange(0, i as int), r) {
                                let idx = choose|m: int|
                                    0 <= m < i && (#[trigger] retiring@.subrange(
                                        0,
                                        i as int,
                                    )[m])@ == r;
                                if idx < (i - 1) as int {
                                    assert(retiring@.subrange(0, (i - 1) as int)[idx]@ == r);
                                }
                            }
                            if seq_contains_str(retiring@.subrange(0, (i - 1) as int), r) {
                                let idx = choose|m: int|
                                    0 <= m < i - 1 && (#[trigger] retiring@.subrange(
                                        0,
                                        (i - 1) as int,
                                    )[m])@ == r;
                                assert(retiring@.subrange(0, i as int)[idx]@ == r);
                            } else if retiring@[(i - 1) as int]@ == r {
                                assert(retiring@.subrange(0, i as int)[(i - 1) as int]@ == r);
                            }
                        };
                        assert forall|r: Seq<char>|
                            self.retiring_contains_spec(r) <==> seq_contains_str(
                                retiring@.subrange(0, i as int),
                                r,
                            ) by {
                            assert(before_i.retiring_contains_spec(r)
                                <==> seq_contains_str(retiring@.subrange(0, (i - 1) as int), r));
                        };
                    }
                }
                proof {
                    assert(retiring@.subrange(0, retiring@.len() as int) =~= retiring@);
                }

                let mut j: usize = 0;
                while j < blocked_tails.len()
                    invariant
                        self.inv(),
                        0 <= j <= blocked_tails@.len(),
                        self.granted@.len() == 0,
                        self.seen@.len() == 0,
                        self.out.view().len() == 0,
                        forall|r: Seq<char>|
                            self.retiring_contains_spec(r) <==> seq_contains_str(retiring@, r),
                        forall|r: Seq<char>|
                            self.blocked_tail_spec(r).is_some() <==> exists|idx: int|
                                0 <= idx < j && (#[trigger] blocked_tails@[idx]).0@ == r,
                    decreases blocked_tails@.len() - j,
                {
                    self.set_blocked_tail(clone_string(&blocked_tails[j].0), blocked_tails[j].1);
                    proof {
                        assert forall|r: Seq<char>|
                            self.blocked_tail_spec(r).is_some() <==> exists|idx: int|
                                0 <= idx < j + 1 && (#[trigger] blocked_tails@[idx]).0@ == r by {
                            if r == blocked_tails@[j as int].0@ {
                                assert(0 <= j < j + 1 && blocked_tails@[j as int].0@ == r);
                            } else {
                                if exists|idx: int|
                                    0 <= idx < j + 1 && (#[trigger] blocked_tails@[idx]).0@ == r
                                {
                                    let idx = choose|idx: int|
                                        0 <= idx < j + 1 && (#[trigger] blocked_tails@[idx]).0@
                                            == r;
                                    assert(idx < j);
                                }
                            }
                        };
                    }
                    j = j + 1;
                }

                let mut k: usize = 0;
                while k < granted.len()
                    invariant
                        self.inv(),
                        0 <= k <= granted@.len(),
                        self.seen@.len() == 0,
                        self.out.view().len() == 0,
                        forall|r: Seq<char>|
                            self.retiring_contains_spec(r) <==> seq_contains_str(retiring@, r),
                        forall|r: Seq<char>|
                            self.blocked_tail_spec(r).is_some() <==> exists|idx: int|
                                0 <= idx < blocked_tails@.len()
                                    && (#[trigger] blocked_tails@[idx]).0@ == r,
                        forall|r: Seq<char>, s: Segment|
                            self.granter_spec(r, s).is_some() <==> exists|idx: int|
                                0 <= idx < k && (#[trigger] granted@[idx]).0.0@ == r
                                    && granted@[idx].0.1 == s,
                    decreases granted@.len() - k,
                {
                    self.upsert_granted(clone_string(&granted[k].0.0), granted[k].0.1, granted[k].1);
                    proof {
                        assert forall|r: Seq<char>, s: Segment|
                            self.granter_spec(r, s).is_some() <==> exists|idx: int|
                                0 <= idx < k + 1 && (#[trigger] granted@[idx]).0.0@ == r
                                    && granted@[idx].0.1 == s by {
                            if r == granted@[k as int].0.0@ && s == granted@[k as int].0.1 {
                                assert(0 <= k < k + 1 && granted@[k as int].0.0@ == r
                                    && granted@[k as int].0.1 == s);
                            } else {
                                if exists|idx: int|
                                    0 <= idx < k + 1 && (#[trigger] granted@[idx]).0.0@ == r
                                        && granted@[idx].0.1 == s
                                {
                                    let idx = choose|idx: int|
                                        0 <= idx < k + 1 && (#[trigger] granted@[idx]).0.0@ == r
                                            && granted@[idx].0.1 == s;
                                    assert(idx < k);
                                }
                            }
                        };
                    }
                    k = k + 1;
                }

                let mut m: usize = 0;
                while m < seen.len()
                    invariant
                        self.inv(),
                        0 <= m <= seen@.len(),
                        self.out.view().len() == 0,
                        forall|r: Seq<char>|
                            self.retiring_contains_spec(r) <==> seq_contains_str(retiring@, r),
                        forall|r: Seq<char>|
                            self.blocked_tail_spec(r).is_some() <==> exists|idx: int|
                                0 <= idx < blocked_tails@.len()
                                    && (#[trigger] blocked_tails@[idx]).0@ == r,
                        forall|r: Seq<char>, s: Segment|
                            self.granter_spec(r, s).is_some() <==> exists|idx: int|
                                0 <= idx < granted@.len() && (#[trigger] granted@[idx]).0.0@ == r
                                    && granted@[idx].0.1 == s,
                        forall|r: Seq<char>, s: Segment|
                            self.seen_contains_spec(r, s) <==> exists|idx: int|
                                0 <= idx < m && (#[trigger] seen@[idx]).0@ == r
                                    && seen@[idx].1 == s,
                    decreases seen@.len() - m,
                {
                    self.insert_seen(clone_string(&seen[m].0), seen[m].1);
                    proof {
                        assert forall|r: Seq<char>, s: Segment|
                            self.seen_contains_spec(r, s) <==> exists|idx: int|
                                0 <= idx < m + 1 && (#[trigger] seen@[idx]).0@ == r
                                    && seen@[idx].1 == s by {
                            if r == seen@[m as int].0@ && s == seen@[m as int].1 {
                                assert(0 <= m < m + 1 && seen@[m as int].0@ == r
                                    && seen@[m as int].1 == s);
                            } else {
                                if exists|idx: int|
                                    0 <= idx < m + 1 && (#[trigger] seen@[idx]).0@ == r
                                        && seen@[idx].1 == s
                                {
                                    let idx = choose|idx: int|
                                        0 <= idx < m + 1 && (#[trigger] seen@[idx]).0@ == r
                                            && seen@[idx].1 == s;
                                    assert(idx < m);
                                }
                            }
                        };
                    }
                    m = m + 1;
                }
            }
        }
    }

    fn next(&mut self) -> Option<Self::Output> {
        self.out.pop_front()
    }
}

} // verus!

#[cfg(test)]
mod tests {
    use super::*;
    use crate::machine::drain;

    #[test]
    fn retiring_blocked_tails_and_orphan_ownership_lifecycle() {
        let mut book = RegionBook::new();
        let seg_a = Segment {
            epoch: 1,
            ordinal: 0,
        };
        let seg_b = Segment {
            epoch: 1,
            ordinal: 1,
        };

        // Retiring a busy host region records it; reopening clears it without emitting a notice.
        book.take(RegionBookInput::RecordRetire {
            region: "host-a".to_owned(),
            retired: false,
        });
        assert_eq!(book.retiring_regions(), vec!["host-a".to_owned()]);
        book.take(RegionBookInput::ReopenRegions {
            regions: vec!["host-a".to_owned()],
        });
        assert!(book.retiring_regions().is_empty());

        // Retiring again then reconciling emits HostRegionRetired once.
        book.take(RegionBookInput::RecordRetire {
            region: "host-a".to_owned(),
            retired: false,
        });
        book.take(RegionBookInput::RecordBlockedTail {
            region: "dev-a".to_owned(),
            segment: seg_a,
        });
        book.take(RegionBookInput::Reconcile {
            cleared_tails: Vec::new(),
            freed_tails: vec!["dev-a".to_owned()],
            retired_regions: vec!["host-a".to_owned()],
        });
        assert_eq!(
            drain(&mut book),
            vec![
                RegionBookOutput::HostRegionRetired {
                    region: "host-a".to_owned(),
                },
                RegionBookOutput::TailFreed,
            ]
        );
        assert!(book.retiring_regions().is_empty());
        assert!(book.blocked_tails().is_empty());

        // Grant records granter + seen; orphan judgment obeys sees / seen / granter_live / held_live.
        book.take(RegionBookInput::RecordGrant {
            region: "dev-a".to_owned(),
            epoch: 7,
            entries: vec![(seg_a, true), (seg_b, false)],
        });
        assert_eq!(book.granter("dev-a", seg_a), Some(7));
        assert!(book.is_seen("dev-a", seg_a));
        assert!(!book.is_seen("dev-a", seg_b));
        assert!(book.is_orphaned("dev-a", seg_a, false, false, false));
        assert!(!book.is_orphaned("dev-a", seg_b, false, false, false));
        assert!(book.is_orphaned("dev-a", seg_b, true, false, false));
        assert!(!book.is_orphaned("dev-a", seg_a, true, true, false));
        assert!(!book.is_orphaned("dev-a", seg_a, true, false, true));

        // Withdraw clears granter, seen, and any blocked tail on that region.
        book.take(RegionBookInput::RecordBlockedTail {
            region: "dev-a".to_owned(),
            segment: seg_a,
        });
        book.take(RegionBookInput::RecordWithdraw {
            region: "dev-a".to_owned(),
            segment: seg_a,
        });
        assert_eq!(book.granter("dev-a", seg_a), None);
        assert!(!book.is_seen("dev-a", seg_a));
        assert!(book.blocked_tails().is_empty());

        // Restore deduplicates wire entries and preserves exact queries.
        book.take(RegionBookInput::Restore {
            retiring: vec!["h".to_owned(), "h".to_owned()],
            blocked_tails: vec![("r".to_owned(), seg_a), ("r".to_owned(), seg_b)],
            granted: vec![(("r".to_owned(), seg_b), 2), (("r".to_owned(), seg_b), 9)],
            seen: vec![("r".to_owned(), seg_b), ("r".to_owned(), seg_b)],
        });
        assert_eq!(book.retiring_regions(), vec!["h".to_owned()]);
        assert_eq!(book.blocked_tails(), vec![("r".to_owned(), seg_b)]);
        assert_eq!(book.granter("r", seg_b), Some(9));
        assert!(book.is_seen("r", seg_b));
    }
}

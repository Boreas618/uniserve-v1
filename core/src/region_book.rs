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

    fn insert_retiring(&mut self, region: String)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self).blocked_tails@ == old(self).blocked_tails@,
            final(self).granted@ == old(self).granted@,
            final(self).seen@ == old(self).seen@,
            final(self).out.view() == old(self).out.view(),
    {
        let mut i: usize = 0;
        while i < self.retiring.len()
            invariant
                self.inv(),
                0 <= i <= self.retiring@.len(),
                forall|k: int| 0 <= k < i ==> self.retiring@[k]@ != region@,
            decreases self.retiring@.len() - i,
        {
            if str_eq(self.retiring[i].as_str(), region.as_str()) {
                return;
            }
            i = i + 1;
        }
        self.retiring.push(region);
    }

    fn remove_retiring(&mut self, region: &str) -> (removed: bool)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self).blocked_tails@ == old(self).blocked_tails@,
            final(self).granted@ == old(self).granted@,
            final(self).seen@ == old(self).seen@,
            final(self).out.view() == old(self).out.view(),
    {
        let mut i: usize = 0;
        while i < self.retiring.len()
            invariant
                self.inv(),
                0 <= i <= self.retiring@.len(),
            decreases self.retiring@.len() - i,
        {
            if str_eq(self.retiring[i].as_str(), region) {
                self.retiring.remove(i);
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
            final(self).retiring@ == old(self).retiring@,
            final(self).granted@ == old(self).granted@,
            final(self).seen@ == old(self).seen@,
            final(self).out.view() == old(self).out.view(),
    {
        let mut i: usize = 0;
        while i < self.blocked_tails.len()
            invariant
                self.inv(),
                0 <= i <= self.blocked_tails@.len(),
                forall|k: int| 0 <= k < i ==> self.blocked_tails@[k].0@ != region@,
            decreases self.blocked_tails@.len() - i,
        {
            if str_eq(self.blocked_tails[i].0.as_str(), region.as_str()) {
                self.blocked_tails.set(i, (region, segment));
                return;
            }
            i = i + 1;
        }
        self.blocked_tails.push((region, segment));
    }

    fn remove_blocked_tail(&mut self, region: &str) -> (removed: bool)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self).retiring@ == old(self).retiring@,
            final(self).granted@ == old(self).granted@,
            final(self).seen@ == old(self).seen@,
            final(self).out.view() == old(self).out.view(),
    {
        let mut i: usize = 0;
        while i < self.blocked_tails.len()
            invariant
                self.inv(),
                0 <= i <= self.blocked_tails@.len(),
            decreases self.blocked_tails@.len() - i,
        {
            if str_eq(self.blocked_tails[i].0.as_str(), region) {
                self.blocked_tails.remove(i);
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
            final(self).retiring@ == old(self).retiring@,
            final(self).blocked_tails@ == old(self).blocked_tails@,
            final(self).seen@ == old(self).seen@,
            final(self).out.view() == old(self).out.view(),
    {
        let mut i: usize = 0;
        while i < self.granted.len()
            invariant
                self.inv(),
                0 <= i <= self.granted@.len(),
                forall|k: int|
                    0 <= k < i ==> !(self.granted@[k].0@ == region@
                        && self.granted@[k].1 == segment),
            decreases self.granted@.len() - i,
        {
            if str_eq(self.granted[i].0.as_str(), region.as_str())
                && seg_eq(self.granted[i].1, segment)
            {
                self.granted.set(i, (region, segment, epoch));
                return;
            }
            i = i + 1;
        }
        self.granted.push((region, segment, epoch));
    }

    fn remove_granted(&mut self, region: &str, segment: Segment)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self).retiring@ == old(self).retiring@,
            final(self).blocked_tails@ == old(self).blocked_tails@,
            final(self).seen@ == old(self).seen@,
            final(self).out.view() == old(self).out.view(),
    {
        let mut i: usize = 0;
        while i < self.granted.len()
            invariant
                self.inv(),
                0 <= i <= self.granted@.len(),
            decreases self.granted@.len() - i,
        {
            if str_eq(self.granted[i].0.as_str(), region) && seg_eq(self.granted[i].1, segment) {
                self.granted.remove(i);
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
            final(self).retiring@ == old(self).retiring@,
            final(self).blocked_tails@ == old(self).blocked_tails@,
            final(self).granted@ == old(self).granted@,
            final(self).out.view() == old(self).out.view(),
    {
        let mut i: usize = 0;
        while i < self.seen.len()
            invariant
                self.inv(),
                0 <= i <= self.seen@.len(),
                forall|k: int|
                    0 <= k < i ==> !(self.seen@[k].0@ == region@ && self.seen@[k].1 == segment),
            decreases self.seen@.len() - i,
        {
            if str_eq(self.seen[i].0.as_str(), region.as_str()) && seg_eq(self.seen[i].1, segment) {
                return;
            }
            i = i + 1;
        }
        self.seen.push((region, segment));
    }

    fn remove_seen(&mut self, region: &str, segment: Segment)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self).retiring@ == old(self).retiring@,
            final(self).blocked_tails@ == old(self).blocked_tails@,
            final(self).granted@ == old(self).granted@,
            final(self).out.view() == old(self).out.view(),
    {
        let mut i: usize = 0;
        while i < self.seen.len()
            invariant
                self.inv(),
                0 <= i <= self.seen@.len(),
            decreases self.seen@.len() - i,
        {
            if str_eq(self.seen[i].0.as_str(), region) && seg_eq(self.seen[i].1, segment) {
                self.seen.remove(i);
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

    open spec fn spec_step(pre: Self, post: Self, _input: Self::Input) -> bool {
        pre.inv() && post.inv()
    }

    fn take(&mut self, input: Self::Input) {
        match input {
            RegionBookInput::ReopenRegions { regions } => {
                let mut i: usize = 0;
                while i < regions.len()
                    invariant
                        self.inv(),
                        0 <= i <= regions@.len(),
                    decreases regions@.len() - i,
                {
                    let _ = self.remove_retiring(regions[i].as_str());
                    i = i + 1;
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
                    decreases entries@.len() - i,
                {
                    let (segment, held_at_grant) = entries[i];
                    if held_at_grant {
                        self.insert_seen(region.clone(), segment);
                    }
                    self.upsert_granted(region.clone(), segment, epoch);
                    i = i + 1;
                }
                let _ = self.remove_blocked_tail(region.as_str());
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
                    decreases cleared_tails@.len() - i,
                {
                    let _ = self.remove_blocked_tail(cleared_tails[i].as_str());
                    i = i + 1;
                }

                let mut any_freed = false;
                let mut j: usize = 0;
                while j < freed_tails.len()
                    invariant
                        self.inv(),
                        0 <= j <= freed_tails@.len(),
                    decreases freed_tails@.len() - j,
                {
                    if self.remove_blocked_tail(freed_tails[j].as_str()) {
                        any_freed = true;
                    }
                    j = j + 1;
                }

                let mut k: usize = 0;
                while k < retired_regions.len()
                    invariant
                        self.inv(),
                        0 <= k <= retired_regions@.len(),
                    decreases retired_regions@.len() - k,
                {
                    if self.remove_retiring(retired_regions[k].as_str()) {
                        self.out.push_back(RegionBookOutput::HostRegionRetired {
                            region: retired_regions[k].clone(),
                        });
                    }
                    k = k + 1;
                }

                if any_freed {
                    self.out.push_back(RegionBookOutput::TailFreed);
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
                    decreases retiring@.len() - i,
                {
                    self.insert_retiring(retiring[i].clone());
                    i = i + 1;
                }

                let mut j: usize = 0;
                while j < blocked_tails.len()
                    invariant
                        self.inv(),
                        0 <= j <= blocked_tails@.len(),
                    decreases blocked_tails@.len() - j,
                {
                    self.set_blocked_tail(blocked_tails[j].0.clone(), blocked_tails[j].1);
                    j = j + 1;
                }

                let mut k: usize = 0;
                while k < granted.len()
                    invariant
                        self.inv(),
                        0 <= k <= granted@.len(),
                    decreases granted@.len() - k,
                {
                    self.upsert_granted(granted[k].0.0.clone(), granted[k].0.1, granted[k].1);
                    k = k + 1;
                }

                let mut m: usize = 0;
                while m < seen.len()
                    invariant
                        self.inv(),
                        0 <= m <= seen@.len(),
                    decreases seen@.len() - m,
                {
                    self.insert_seen(seen[m].0.clone(), seen[m].1);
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

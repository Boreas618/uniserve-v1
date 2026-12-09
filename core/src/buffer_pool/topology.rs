//! Region/quota lifecycle, session/class/trial tables, and layout/visibility queries.

use vstd::prelude::*;

#[cfg(verus_keep_ghost)]
use crate::collections::seq_sum;
#[cfg(verus_keep_ghost)]
use crate::key::Key;
use crate::storage::{Cause, Class, GroupId, Stamps};
#[cfg(verus_keep_ghost)]
use crate::storage::{OwnerId, RequestId};

use super::BufferPool;
#[cfg(verus_keep_ghost)]
use super::image::{regions_state, same_state};
#[cfg(verus_keep_ghost)]
use super::invariants::*;
#[cfg(verus_keep_ghost)]
use super::proofs::*;
use super::types::*;
use super::util;
#[cfg(verus_keep_ghost)]
use super::util::ranges_wf;
use super::util::{sat_add_u64, sat_sub_u32, take_quota_from_high};

verus! {

impl BufferPool {
    // -------------------------------------------------------------------------
    // Region lifecycle wrappers preserving `BufferPool::inv`
    // -------------------------------------------------------------------------

    /// Grows `region` by up to `count` units from its space's quota.
    pub(crate) fn grow_region_from_quota(&mut self, region: u8, count: u32) -> (grown: u32)
        requires
            old(self).inv(),
        ensures
            final(self).sessions == old(self).sessions,
            final(self).inv(),
            final(self).ghost_held@ == old(self).ghost_held@,
            final(self).ghost_priv@ == old(self).ghost_priv@,
            final(self).ghost_commit@ == old(self).ghost_commit@,
            keeps_outputs(*old(self), *final(self)),
            final(self).now == old(self).now,
            final(self).regions@.len() == old(self).regions@.len(),
            grown <= count,
            (region as int) < old(self).regions@.len() ==>
                final(self).regions@[region as int].units_spec() as int
                    == old(self).regions@[region as int].units_spec() as int + grown as int,
            final(self).groups == old(self).groups,
            final(self).blocks@.len() == old(self).blocks@.len(),
            forall|b: int| 0 <= b < final(self).blocks@.len() ==>
                final(self).blocks@[b].is_some() == old(self).blocks@[b].is_some(),
    {
        let r_idx = region as usize;
        if r_idx >= self.regions.len() || count == 0 {
            return 0;
        }
        let space = self.regions[r_idx].space as usize;
        let unit_bytes = self.regions[r_idx].unit_bytes;
        let limit = self.regions[r_idx].span().1;
        if space >= self.quota.len() || (unit_bytes > 0 && (limit as u64) > u64::MAX / unit_bytes) {
            return 0;
        }
        proof {
            if unit_bytes > 0 {
                assert((limit as int) * (unit_bytes as int) <= u64::MAX as int) by (nonlinear_arith)
                    requires
                        unit_bytes > 0,
                        (limit as u64) <= u64::MAX / unit_bytes;
            }
        }
        let ghost old_regions = self.regions@;
        let mut ranges: Vec<(u64, u64)> = Vec::new();
        self.quota.set_and_swap(space, &mut ranges);
        let grown = self.regions[r_idx].grow_from_quota(count, &mut ranges);
        self.quota.set_and_swap(space, &mut ranges);
        proof {
            lemma_immutable_partners_wf_frame(old_regions, self.regions@, self.groups.vals_spec(), self.groups.vals_spec());
            assert(self.regions@[r_idx as int].free_set().union(self.regions@[r_idx as int].outside_set())
                =~= old_regions[r_idx as int].free_set().union(old_regions[r_idx as int].outside_set()));
            lemma_regions_covered_same_nonfree(old_regions, self.regions@, self.blocks@, r_idx as int);
            assert forall|bid: int| 0 <= bid < self.blocks@.len() implies
                match #[trigger] self.blocks@[bid] {
                    None => true,
                    Some(b) => b.wf(self.regions@),
                }
            by {
                if let Some(b) = self.blocks@[bid] {
                    assert forall|k: int| 0 <= k < b.runs@.len() implies {
                        let br = #[trigger] b.runs@[k];
                        &&& (br.region as int) < self.regions@.len()
                        &&& br.wf(
                            br.region,
                            self.regions@[br.region as int].span_spec().0,
                            self.regions@[br.region as int].span_spec().1,
                        )
                        &&& self.regions@[br.region as int].free_set().disjoint(br.unit_set())
                        &&& self.regions@[br.region as int].outside_set().disjoint(br.unit_set())
                    } by {
                        let br = b.runs@[k];
                        if br.region as int == r_idx as int {
                            assert(old_regions[r_idx as int].free_set().disjoint(br.unit_set()));
                            assert(old_regions[r_idx as int].outside_set().disjoint(br.unit_set()));
                            assert(self.regions@[r_idx as int].free_set().disjoint(br.unit_set())) by {
                                assert forall|u: int| !(self.regions@[r_idx as int].free_set().contains(u) && br.unit_set().contains(u)) by {
                                    if self.regions@[r_idx as int].free_set().contains(u) {
                                        assert(old_regions[r_idx as int].free_set().union(old_regions[r_idx as int].outside_set()).contains(u));
                                    }
                                };
                            };
                            assert(self.regions@[r_idx as int].outside_set().disjoint(br.unit_set())) by {
                                assert forall|u: int| !(self.regions@[r_idx as int].outside_set().contains(u) && br.unit_set().contains(u)) by {
                                    if self.regions@[r_idx as int].outside_set().contains(u) {
                                        assert(old_regions[r_idx as int].free_set().union(old_regions[r_idx as int].outside_set()).contains(u));
                                    }
                                };
                            };
                        }
                    };
                }
            };
        }
        grown
    }

    /// Grows dual-arena region `region` by up to `count` units by borrowing whole units from the
    /// high end of its partner `peer`'s space quota (so sequential low-end growth of `peer` never
    /// collides) and recording exact borrowed intervals in `self.dual_borrowed` for LIFO return.
    pub(crate) fn grow_dual_from_peer(&mut self, region: u8, peer: u8, count: u32) -> (grown: u32)
        requires
            old(self).inv(),
        ensures
            final(self).sessions == old(self).sessions,
            final(self).inv(),
            final(self).ghost_held@ == old(self).ghost_held@,
            final(self).ghost_priv@ == old(self).ghost_priv@,
            final(self).ghost_commit@ == old(self).ghost_commit@,
            keeps_outputs(*old(self), *final(self)),
            final(self).now == old(self).now,
            final(self).regions@.len() == old(self).regions@.len(),
            final(self).groups == old(self).groups,
            final(self).blocks@.len() == old(self).blocks@.len(),
            forall|b: int| 0 <= b < final(self).blocks@.len() ==>
                final(self).blocks@[b].is_some() == old(self).blocks@[b].is_some(),
            grown <= count,
            (region as int) < old(self).regions@.len() ==>
                final(self).regions@[region as int].units_spec() as int
                    == old(self).regions@[region as int].units_spec() as int + grown as int,
    {
        let r_idx = region as usize;
        let p_idx = peer as usize;
        if r_idx >= self.regions.len() || p_idx >= self.regions.len() || r_idx == p_idx || count == 0 {
            return 0;
        }
        let r_space = self.regions[r_idx].space;
        let p_space = self.regions[p_idx].space;
        let unit_bytes = self.regions[r_idx].unit_bytes;
        let span = self.regions[r_idx].span();
        if r_space == p_space
            || unit_bytes == 0
            || self.regions[p_idx].unit_bytes != unit_bytes
            || (p_space as usize) >= self.quota.len()
            || (span.1 as u64) > u64::MAX / unit_bytes
        {
            return 0;
        }
        let cap_units = sat_sub_u32(sat_sub_u32(span.1, span.0), self.regions[r_idx].units());
        let want = if count < cap_units { count } else { cap_units };
        if want == 0 {
            return 0;
        }
        proof {
            assert((span.1 as int) * (unit_bytes as int) <= u64::MAX as int) by (nonlinear_arith)
                requires
                    unit_bytes > 0,
                    (span.1 as u64) <= u64::MAX / unit_bytes;
        }
        let mut peer_ranges: Vec<(u64, u64)> = Vec::new();
        self.quota.set_and_swap(p_space as usize, &mut peer_ranges);
        let (borrowed, lent) = take_quota_from_high(&mut peer_ranges, unit_bytes, want);
        self.quota.set_and_swap(p_space as usize, &mut peer_ranges);
        if borrowed == 0 {
            return 0;
        }
        let (_, mut temp_quota) = self.regions[r_idx].outside_byte_ranges(borrowed);
        let ghost old_regions = self.regions@;
        let grown = self.regions[r_idx].grow_from_quota(borrowed, &mut temp_quota);
        proof {
            lemma_immutable_partners_wf_frame(old_regions, self.regions@, self.groups.vals_spec(), self.groups.vals_spec());
            assert(self.regions@[r_idx as int].free_set().union(self.regions@[r_idx as int].outside_set())
                =~= old_regions[r_idx as int].free_set().union(old_regions[r_idx as int].outside_set()));
            lemma_regions_covered_same_nonfree(old_regions, self.regions@, self.blocks@, r_idx as int);
            assert forall|bid: int| 0 <= bid < self.blocks@.len() implies
                match #[trigger] self.blocks@[bid] {
                    None => true,
                    Some(b) => b.wf(self.regions@),
                }
            by {
                if let Some(b) = self.blocks@[bid] {
                    assert forall|k: int| 0 <= k < b.runs@.len() implies {
                        let br = #[trigger] b.runs@[k];
                        &&& (br.region as int) < self.regions@.len()
                        &&& br.wf(
                            br.region,
                            self.regions@[br.region as int].span_spec().0,
                            self.regions@[br.region as int].span_spec().1,
                        )
                        &&& self.regions@[br.region as int].free_set().disjoint(br.unit_set())
                        &&& self.regions@[br.region as int].outside_set().disjoint(br.unit_set())
                    } by {
                        let br = b.runs@[k];
                        if br.region as int == r_idx as int {
                            assert(old_regions[r_idx as int].free_set().disjoint(br.unit_set()));
                            assert(old_regions[r_idx as int].outside_set().disjoint(br.unit_set()));
                            assert(self.regions@[r_idx as int].free_set().disjoint(br.unit_set())) by {
                                assert forall|u: int| !(self.regions@[r_idx as int].free_set().contains(u) && br.unit_set().contains(u)) by {
                                    if self.regions@[r_idx as int].free_set().contains(u) {
                                        assert(old_regions[r_idx as int].free_set().union(old_regions[r_idx as int].outside_set()).contains(u));
                                    }
                                };
                            };
                            assert(self.regions@[r_idx as int].outside_set().disjoint(br.unit_set())) by {
                                assert forall|u: int| !(self.regions@[r_idx as int].outside_set().contains(u) && br.unit_set().contains(u)) by {
                                    if self.regions@[r_idx as int].outside_set().contains(u) {
                                        assert(old_regions[r_idx as int].free_set().union(old_regions[r_idx as int].outside_set()).contains(u));
                                    }
                                };
                            };
                        }
                    };
                }
            };
        }
        let mut keep_bytes = util::sat_mul_u64(grown as u64, unit_bytes);
        let mut i: usize = 0;
        while i < lent.len()
            invariant
                self.sessions == old(self).sessions,
                self.inv(),
                self.ghost_held@ == old(self).ghost_held@,
                self.ghost_priv@ == old(self).ghost_priv@,
                self.ghost_commit@ == old(self).ghost_commit@,
                keeps_outputs(*old(self), *self),
                self.now == old(self).now,
                self.regions@.len() == old(self).regions@.len(),
                self.regions@[r_idx as int].units_spec() as int
                    == old(self).regions@[r_idx as int].units_spec() as int + grown as int,
                self.groups == old(self).groups,
                self.blocks@ == old(self).blocks@,
                (p_space as usize) < self.quota@.len(),
                0 <= i <= lent@.len(),
                forall|k: int| 0 <= k < lent@.len() ==> lent@[k].0 as int + lent@[k].1 as int <= u64::MAX as int,
            decreases lent@.len() - i,
        {
            let (off, len) = lent[i];
            if keep_bytes >= len {
                if len > 0 {
                    self.dual_borrowed.push((region, p_space, off, len));
                }
                keep_bytes = keep_bytes - len;
            } else if keep_bytes > 0 {
                // Keep the high slice borrowed and return the unused low slice to `p_space`.
                let ret = len - keep_bytes;
                let kept_off = off + ret;
                self.grant_in_space(p_space as usize, off, ret);
                self.dual_borrowed.push((region, p_space, kept_off, keep_bytes));
                keep_bytes = 0;
            } else if len > 0 {
                self.grant_in_space(p_space as usize, off, len);
            }
            i = i + 1;
        }
        grown
    }

    /// Returns freed byte ranges `left` from shrinking or closing `region`: borrowed bytes return
    /// LIFO (from each borrowed range's low end, matching the partner's sequential growth frontier)
    /// to their original lender space, and any remaining lowest bytes return to `space`.
    fn return_region_left_to_quota(&mut self, region: u8, space: u8, left: Vec<(u64, u64)>)
        requires
            old(self).inv(),
            forall|k: int| 0 <= k < left@.len() ==> left@[k].0 as int + left@[k].1 as int <= u64::MAX as int,
        ensures
            final(self).sessions == old(self).sessions,
            final(self).imports == old(self).imports,
            final(self).imported_sources == old(self).imported_sources,
            final(self).inv(),
            final(self).ghost_held@ == old(self).ghost_held@,
            final(self).ghost_priv@ == old(self).ghost_priv@,
            final(self).ghost_commit@ == old(self).ghost_commit@,
            keeps_outputs(*old(self), *final(self)),
            final(self).now == old(self).now,
            final(self).regions@ == old(self).regions@,
            final(self).groups == old(self).groups,
            final(self).owners == old(self).owners,
            final(self).cache == old(self).cache,
            final(self).copies == old(self).copies,
            final(self).blocks@ == old(self).blocks@,
    {
        let mut total_left: u64 = 0;
        let mut li: usize = 0;
        while li < left.len()
            invariant
                0 <= li <= left@.len(),
            decreases left@.len() - li,
        {
            total_left = sat_add_u64(total_left, left[li].1);
            li = li + 1;
        }
        let mut rem_borrow = total_left;
        let mut borrowed_returned: u64 = 0;
        while rem_borrow > 0
            invariant
                self.sessions == old(self).sessions,
                self.imports == old(self).imports,
                self.imported_sources == old(self).imported_sources,
                self.inv(),
                self.ghost_held@ == old(self).ghost_held@,
                self.ghost_priv@ == old(self).ghost_priv@,
                self.ghost_commit@ == old(self).ghost_commit@,
                keeps_outputs(*old(self), *self),
                self.now == old(self).now,
                self.regions@ == old(self).regions@,
                self.groups == old(self).groups,
                self.owners == old(self).owners,
                self.cache == old(self).cache,
                self.copies == old(self).copies,
                self.blocks@ == old(self).blocks@,
                borrowed_returned <= total_left,
                rem_borrow == total_left - borrowed_returned,
            decreases rem_borrow, self.dual_borrowed@.len(),
        {
            let mut found: Option<usize> = None;
            let mut idx = self.dual_borrowed.len();
            while idx > 0
                invariant_except_break
                    found.is_none(),
                invariant
                    0 <= idx <= self.dual_borrowed@.len(),
                ensures
                    match found {
                        Some(p) => p < self.dual_borrowed@.len(),
                        None => true,
                    },
                decreases idx,
            {
                idx = idx - 1;
                if self.dual_borrowed[idx].0 == region {
                    found = Some(idx);
                    break;
                }
            }
            let p = match found {
                Some(p) => p,
                None => break,
            };
            let (reg, lender_space, off, len) = self.dual_borrowed[p];
            if len == 0 {
                let _ = self.dual_borrowed.remove(p);
                continue;
            }
            let take = if len <= rem_borrow { len } else { rem_borrow };
            if take == len {
                let _ = self.dual_borrowed.remove(p);
            } else {
                self.dual_borrowed.set(p, (reg, lender_space, sat_add_u64(off, take), len - take));
            }
            if take <= u64::MAX - off {
                self.ensure_quota_space(lender_space);
                self.grant_in_space(lender_space as usize, off, take);
            }
            rem_borrow = rem_borrow - take;
            borrowed_returned = borrowed_returned + take;
        }
        self.ensure_quota_space(space);
        let mut rem_own = total_left - borrowed_returned;
        let mut i: usize = 0;
        while i < left.len() && rem_own > 0
            invariant
                self.sessions == old(self).sessions,
                self.imports == old(self).imports,
                self.imported_sources == old(self).imported_sources,
                self.inv(),
                self.ghost_held@ == old(self).ghost_held@,
                self.ghost_priv@ == old(self).ghost_priv@,
                self.ghost_commit@ == old(self).ghost_commit@,
                keeps_outputs(*old(self), *self),
                self.now == old(self).now,
                self.regions@ == old(self).regions@,
                self.groups == old(self).groups,
                self.owners == old(self).owners,
                self.cache == old(self).cache,
                self.copies == old(self).copies,
                self.blocks@ == old(self).blocks@,
                (space as usize) < self.quota@.len(),
                0 <= i <= left@.len(),
                forall|k: int| 0 <= k < left@.len() ==> left@[k].0 as int + left@[k].1 as int <= u64::MAX as int,
            decreases left@.len() - i,
        {
            let (off, len) = left[i];
            let give = if len <= rem_own { len } else { rem_own };
            if give > 0 {
                self.grant_in_space(space as usize, off, give);
            }
            rem_own = rem_own - give;
            i = i + 1;
        }
    }

    /// Shrinks `region` to units below `end`, returning freed byte ranges to its space's quota
    /// (and returning any borrowed dual-arena units LIFO to their lender space).
    pub(crate) fn shrink_region_to_quota(&mut self, region: u8, end: u32)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self).ghost_held@ == old(self).ghost_held@,
            final(self).ghost_priv@ == old(self).ghost_priv@,
            final(self).ghost_commit@ == old(self).ghost_commit@,
            keeps_outputs(*old(self), *final(self)),
            final(self).now == old(self).now,
            final(self).regions@.len() == old(self).regions@.len(),
            regions_units_le(old(self).regions@, final(self).regions@),
            final(self).groups == old(self).groups,
            final(self).blocks@.len() == old(self).blocks@.len(),
            forall|b: int| 0 <= b < final(self).blocks@.len() ==>
                final(self).blocks@[b].is_some() == old(self).blocks@[b].is_some(),
    {
        let r_idx = region as usize;
        if r_idx >= self.regions.len() {
            return;
        }
        let space = self.regions[r_idx].space;
        let unit_bytes = self.regions[r_idx].unit_bytes;
        let limit = self.regions[r_idx].span().1;
        if unit_bytes > 0 && (limit as u64) > u64::MAX / unit_bytes {
            return;
        }
        proof {
            if unit_bytes > 0 {
                assert((limit as int) * (unit_bytes as int) <= u64::MAX as int) by (nonlinear_arith)
                    requires
                        unit_bytes > 0,
                        (limit as u64) <= u64::MAX / unit_bytes;
            }
        }
        let ghost old_regions = self.regions@;
        let left = self.regions[r_idx].shrink_from(end);
        proof {
            lemma_immutable_partners_wf_frame(old_regions, self.regions@, self.groups.vals_spec(), self.groups.vals_spec());
            assert(self.regions@[r_idx as int].free_set().union(self.regions@[r_idx as int].outside_set())
                =~= old_regions[r_idx as int].free_set().union(old_regions[r_idx as int].outside_set()));
            lemma_regions_covered_same_nonfree(old_regions, self.regions@, self.blocks@, r_idx as int);
            assert forall|bid: int| 0 <= bid < self.blocks@.len() implies
                match #[trigger] self.blocks@[bid] {
                    None => true,
                    Some(b) => b.wf(self.regions@),
                }
            by {
                if let Some(b) = self.blocks@[bid] {
                    assert forall|k: int| 0 <= k < b.runs@.len() implies {
                        let br = #[trigger] b.runs@[k];
                        &&& (br.region as int) < self.regions@.len()
                        &&& br.wf(
                            br.region,
                            self.regions@[br.region as int].span_spec().0,
                            self.regions@[br.region as int].span_spec().1,
                        )
                        &&& self.regions@[br.region as int].free_set().disjoint(br.unit_set())
                        &&& self.regions@[br.region as int].outside_set().disjoint(br.unit_set())
                    } by {
                        let br = b.runs@[k];
                        if br.region as int == r_idx as int {
                            assert(old_regions[r_idx as int].free_set().disjoint(br.unit_set()));
                            assert(old_regions[r_idx as int].outside_set().disjoint(br.unit_set()));
                            assert(self.regions@[r_idx as int].free_set().disjoint(br.unit_set())) by {
                                assert forall|u: int| !(self.regions@[r_idx as int].free_set().contains(u) && br.unit_set().contains(u)) by {
                                    if self.regions@[r_idx as int].free_set().contains(u) {
                                        assert(old_regions[r_idx as int].free_set().union(old_regions[r_idx as int].outside_set()).contains(u));
                                    }
                                };
                            };
                            assert(self.regions@[r_idx as int].outside_set().disjoint(br.unit_set())) by {
                                assert forall|u: int| !(self.regions@[r_idx as int].outside_set().contains(u) && br.unit_set().contains(u)) by {
                                    if self.regions@[r_idx as int].outside_set().contains(u) {
                                        assert(old_regions[r_idx as int].free_set().union(old_regions[r_idx as int].outside_set()).contains(u));
                                    }
                                };
                            };
                        }
                    };
                }
            };
        }
        self.return_region_left_to_quota(region, space, left);
    }

    /// Closes `region` and returns its freed byte ranges to its space's quota (and borrowed
    /// dual-arena units LIFO to their lender space).
    pub(crate) fn close_region_and_return_quota(&mut self, region: u8)
        requires
            old(self).inv(),
        ensures
            final(self).sessions == old(self).sessions,
            final(self).imports == old(self).imports,
            final(self).imported_sources == old(self).imported_sources,
            final(self).inv(),
            final(self).ghost_held@ == old(self).ghost_held@,
            final(self).ghost_priv@ == old(self).ghost_priv@,
            final(self).ghost_commit@ == old(self).ghost_commit@,
            keeps_outputs(*old(self), *final(self)),
            final(self).now == old(self).now,
            final(self).regions@.len() == old(self).regions@.len(),
            regions_units_le(old(self).regions@, final(self).regions@),
            final(self).groups == old(self).groups,
            final(self).owners == old(self).owners,
            final(self).cache == old(self).cache,
            final(self).copies == old(self).copies,
            final(self).blocks@ == old(self).blocks@,
    {
        let r_idx = region as usize;
        if r_idx >= self.regions.len() {
            return;
        }
        let space = self.regions[r_idx].space;
        let unit_bytes = self.regions[r_idx].unit_bytes;
        let limit = self.regions[r_idx].span().1;
        if unit_bytes > 0 && (limit as u64) > u64::MAX / unit_bytes {
            return;
        }
        proof {
            if unit_bytes > 0 {
                assert((limit as int) * (unit_bytes as int) <= u64::MAX as int) by (nonlinear_arith)
                    requires
                        unit_bytes > 0,
                        (limit as u64) <= u64::MAX / unit_bytes;
            }
        }
        let ghost old_regions = self.regions@;
        let left = self.regions[r_idx].close();
        proof {
            lemma_immutable_partners_wf_frame(old_regions, self.regions@, self.groups.vals_spec(), self.groups.vals_spec());
            assert(self.regions@[r_idx as int].free_set().union(self.regions@[r_idx as int].outside_set())
                =~= old_regions[r_idx as int].free_set().union(old_regions[r_idx as int].outside_set()));
            lemma_regions_covered_same_nonfree(old_regions, self.regions@, self.blocks@, r_idx as int);
            assert forall|bid: int| 0 <= bid < self.blocks@.len() implies
                match #[trigger] self.blocks@[bid] {
                    None => true,
                    Some(b) => b.wf(self.regions@),
                }
            by {
                if let Some(b) = self.blocks@[bid] {
                    assert forall|k: int| 0 <= k < b.runs@.len() implies {
                        let br = #[trigger] b.runs@[k];
                        &&& (br.region as int) < self.regions@.len()
                        &&& br.wf(
                            br.region,
                            self.regions@[br.region as int].span_spec().0,
                            self.regions@[br.region as int].span_spec().1,
                        )
                        &&& self.regions@[br.region as int].free_set().disjoint(br.unit_set())
                        &&& self.regions@[br.region as int].outside_set().disjoint(br.unit_set())
                    } by {
                        let br = b.runs@[k];
                        if br.region as int == r_idx as int {
                            assert(old_regions[r_idx as int].free_set().disjoint(br.unit_set()));
                            assert(old_regions[r_idx as int].outside_set().disjoint(br.unit_set()));
                            assert(self.regions@[r_idx as int].free_set().disjoint(br.unit_set())) by {
                                assert forall|u: int| !(self.regions@[r_idx as int].free_set().contains(u) && br.unit_set().contains(u)) by {
                                    if self.regions@[r_idx as int].free_set().contains(u) {
                                        assert(old_regions[r_idx as int].free_set().union(old_regions[r_idx as int].outside_set()).contains(u));
                                    }
                                };
                            };
                            assert(self.regions@[r_idx as int].outside_set().disjoint(br.unit_set())) by {
                                assert forall|u: int| !(self.regions@[r_idx as int].outside_set().contains(u) && br.unit_set().contains(u)) by {
                                    if self.regions@[r_idx as int].outside_set().contains(u) {
                                        assert(old_regions[r_idx as int].free_set().union(old_regions[r_idx as int].outside_set()).contains(u));
                                    }
                                };
                            };
                        }
                    };
                }
            };
        }
        self.return_region_left_to_quota(region, space, left);
    }

    pub(crate) fn region_reopen(&mut self, idx: usize)
        requires
            old(self).inv(),
            idx < old(self).regions@.len(),
        ensures
            final(self).sessions == old(self).sessions,
            final(self).inv(),
            final(self).ghost_held@ == old(self).ghost_held@,
            final(self).ghost_priv@ == old(self).ghost_priv@,
            final(self).ghost_commit@ == old(self).ghost_commit@,
            keeps_outputs(*old(self), *final(self)),
            final(self).now == old(self).now,
            final(self).regions@.len() == old(self).regions@.len(),
            final(self).groups == old(self).groups,
    {
        let ghost old_regions = self.regions@;
        self.regions[idx].reopen();
        proof {
            lemma_regions_covered_same_nonfree(old_regions, self.regions@, self.blocks@, idx as int);
            lemma_immutable_partners_wf_frame(old_regions, self.regions@, self.groups.vals_spec(), self.groups.vals_spec());
        }
    }

    pub(crate) fn recount_all_regions(&mut self)
        requires
            old(self).struct_inv(),
        ensures
            final(self).struct_inv(),
            old(self).refs_balanced() ==> final(self).refs_balanced(),
            regions_covered(old(self).regions@, old(self).blocks@)
                ==> regions_covered(final(self).regions@, final(self).blocks@),
            old(self).roles_inv() ==> final(self).roles_inv(),
            final(self).ghost_held@ == old(self).ghost_held@,
            final(self).ghost_priv@ == old(self).ghost_priv@,
            final(self).ghost_commit@ == old(self).ghost_commit@,
            same_state(*old(self), *final(self)),
            keeps_outputs(*old(self), *final(self)),
            final(self).now == old(self).now,
            final(self).regions@.len() == old(self).regions@.len(),
            final(self).groups == old(self).groups,
            final(self).blocks@ == old(self).blocks@,
            final(self).cache == old(self).cache,
            final(self).owners == old(self).owners,
            final(self).holds == old(self).holds,
            final(self).borrows == old(self).borrows,
            final(self).placing == old(self).placing,
            final(self).copies == old(self).copies,
    {
        let mut i: usize = 0;
        while i < self.regions.len()
            invariant
                self.struct_inv(),
                old(self).refs_balanced() ==> self.refs_balanced(),
                regions_covered(old(self).regions@, old(self).blocks@)
                    ==> regions_covered(self.regions@, self.blocks@),
                old(self).roles_inv() ==> self.roles_inv(),
                self.ghost_held@ == old(self).ghost_held@,
                self.ghost_priv@ == old(self).ghost_priv@,
                self.ghost_commit@ == old(self).ghost_commit@,
                same_state(*old(self), *self),
                keeps_outputs(*old(self), *self),
                self.now == old(self).now,
                self.regions@.len() == old(self).regions@.len(),
                self.groups == old(self).groups,
                self.blocks@ == old(self).blocks@,
                self.cache == old(self).cache,
                self.owners == old(self).owners,
                self.holds == old(self).holds,
                self.borrows == old(self).borrows,
                self.placing == old(self).placing,
                self.copies == old(self).copies,
                0 <= i <= self.regions@.len(),
            decreases self.regions@.len() - i,
        {
            let ghost prev_regions = self.regions@;
            self.regions[i].recount();
            proof {
                lemma_immutable_partners_wf_frame(prev_regions, self.regions@, self.groups.vals_spec(), self.groups.vals_spec());
                assert(regions_state(self.regions@) =~= regions_state(old(self).regions@));
                if regions_covered(prev_regions, self.blocks@) {
                    lemma_regions_covered_same_nonfree(prev_regions, self.regions@, self.blocks@, i as int);
                }
            }
            i = i + 1;
        }
    }

    pub(crate) fn classes_find(&self, client: ClientId) -> (res: Option<usize>)
        requires
            self.classes.wf(),
        ensures
            match res {
                Some(idx) => {
                    &&& idx < self.classes.keys_spec().len()
                    &&& self.classes.keys_spec()[idx as int] == client
                },
                None => !self.classes.dom_spec().contains(client),
            },
    {
        self.classes.find(&client)
    }

    pub(crate) fn classes_insert(&mut self, client: ClientId, classes: Vec<Class>, trajectory: u8)
        requires
            old(self).inv(),
        ensures
            final(self).sessions == old(self).sessions,
            final(self).inv(),
            final(self).ghost_held@ == old(self).ghost_held@,
            final(self).ghost_priv@ == old(self).ghost_priv@,
            final(self).ghost_commit@ == old(self).ghost_commit@,
            keeps_outputs(*old(self), *final(self)),
            final(self).now == old(self).now,
            final(self).regions@ == old(self).regions@,
            final(self).groups == old(self).groups,
    {
        let _ = self.classes.insert(client, (classes, trajectory));
    }

    pub(crate) fn classes_remove(&mut self, client: ClientId)
        requires
            old(self).inv(),
        ensures
            final(self).inv(),
            final(self).ghost_held@ == old(self).ghost_held@,
            final(self).ghost_priv@ == old(self).ghost_priv@,
            final(self).ghost_commit@ == old(self).ghost_commit@,
            keeps_outputs(*old(self), *final(self)),
            final(self).now == old(self).now,
            final(self).regions@ == old(self).regions@,
            final(self).groups == old(self).groups,
    {
        let _ = self.classes.remove(&client);
    }

    pub(crate) fn sessions_find(&self, client: ClientId) -> (res: Option<usize>)
        requires
            self.sessions.wf(),
        ensures
            match res {
                Some(idx) => idx < self.sessions.keys_spec().len()
                    && self.sessions.keys_spec()[idx as int] == client
                    && self.sessions.dom_spec().contains(client),
                None => !self.sessions.dom_spec().contains(client),
            },
    {
        self.sessions.find(&client)
    }

    pub(crate) fn sessions_insert(&mut self, client: ClientId, epoch: u64)
        requires
            old(self).inv(),
            old(self).trial.dom_spec().contains(epoch),
            !old(self).sessions.dom_spec().contains(client),
        ensures
            final(self).inv(),
            final(self).ghost_held@ == old(self).ghost_held@,
            final(self).ghost_priv@ == old(self).ghost_priv@,
            final(self).ghost_commit@ == old(self).ghost_commit@,
            keeps_outputs(*old(self), *final(self)),
            final(self).now == old(self).now,
            final(self).regions@ == old(self).regions@,
            final(self).groups == old(self).groups,
            final(self).owners == old(self).owners,
            final(self).copies == old(self).copies,
            final(self).imports == old(self).imports,
            final(self).trial == old(self).trial,
            final(self).sessions.map_view() =~= old(self).sessions.map_view().insert(client, epoch),
    {
        let ghost pre_sessions = self.sessions.map_view();
        let _ = self.sessions.insert(client, epoch);
        proof {
            // A client without a session pins no device copy an epoch on trial made (P5), so its
            // new epoch leaves every pin visible.
            reveal(pins_visible_wf);
            let sm = self.sessions.map_view();
            assert(pre_sessions.dom() =~= old(self).sessions.dom_spec());
            assert forall|k: Key, d: int|
                self.cache.map_view().dom().contains(k) && 0 <= d < self.cache.map_view()[k].device@.len()
            implies device_pins_visible(self.owners.map_view(), sm, #[trigger] self.cache.map_view()[k].device@[d])
            by {
                let copy = self.cache.map_view()[k].device@[d];
                assert(device_pins_visible(self.owners.map_view(), pre_sessions, copy));
                assert forall|o: (ClientId, OwnerId)| #[trigger] owner_pins(self.owners.map_view(), o, copy.0)
                    implies spec_visible_client(sm, copy.1, o.0)
                by {
                    assert(spec_visible_client(pre_sessions, copy.1, o.0));
                };
            };
            // Every existing session keeps its epoch, so every load fill stays visible.
            lemma_fills_visible_sessions(self.copies.map_view(), self.cache.map_view(), pre_sessions, sm);
            reveal(imported_sources_wf);
            assert forall|i: int| 0 <= i < self.imported_sources.keys_spec().len() implies
                imported_entry_wf(
                    #[trigger] self.imported_sources.keys_spec()[i],
                    self.imported_sources.vals_spec()[i],
                    self.blocks@,
                    self.owners.map_view(),
                    sm,
                )
            by {
                let ik = old(self).imported_sources.keys_spec()[i];
                let bid = old(self).imported_sources.vals_spec()[i];
                assert(imported_entry_wf(ik, bid, self.blocks@, self.owners.map_view(), pre_sessions));
                assert(pre_sessions.dom().contains(ik.client));
            };
        }
    }

    pub(crate) fn sessions_remove(&mut self, client: ClientId)
        requires
            old(self).inv(),
            forall|g: GroupId| !old(self).groups.dom_spec().contains((client, g)),
            forall|o: OwnerId| !old(self).owners.dom_spec().contains((client, o)),
            forall|k: ImportSourceKey| old(self).imported_sources.dom_spec().contains(k) ==> k.client != client,
            forall|task: (QueueId, RequestId), ci: int|
                old(self).copies.dom_spec().contains(task)
                    && task.0.0 == client
                    && 0 <= ci < old(self).copies.map_view()[task]@.len()
                ==> !is_worker_copy(#[trigger] old(self).copies.map_view()[task]@[ci]),
        ensures
            final(self).inv(),
            final(self).ghost_held@ == old(self).ghost_held@,
            final(self).ghost_priv@ == old(self).ghost_priv@,
            final(self).ghost_commit@ == old(self).ghost_commit@,
            keeps_outputs(*old(self), *final(self)),
            final(self).now == old(self).now,
            final(self).regions@ == old(self).regions@,
            final(self).groups == old(self).groups,
            final(self).owners == old(self).owners,
            final(self).copies == old(self).copies,
            final(self).imports == old(self).imports,
            final(self).trial == old(self).trial,
            final(self).sessions.map_view() =~= old(self).sessions.map_view().remove(client),
    {
        let ghost pre = *self;
        let _ = self.sessions.remove(&client);
        proof {
            // Only `sessions` changed: every other conjunct of `inv` is about untouched fields,
            // and `sessions_meta_wf` keeps holding because no group, owner or worker copy of
            // `client` remains to need its session.
            let sm = self.sessions.map_view();
            assert(sm =~= pre.sessions.map_view().remove(client));
            assert(pre.groups.map_view().dom() =~= pre.groups.dom_spec());
            assert(pre.owners.map_view().dom() =~= pre.owners.dom_spec());
            assert(pre.copies.map_view().dom() =~= pre.copies.dom_spec());
            assert forall|c: ClientId| #[trigger] sm.dom().contains(c)
                implies self.trial.map_view().dom().contains(sm[c])
            by {
                assert(pre.sessions.map_view().dom().contains(c));
            };
            assert forall|k: (ClientId, GroupId)| #[trigger] self.groups.map_view().dom().contains(k)
                implies sm.dom().contains(k.0)
            by {
                assert(pre.sessions.map_view().dom().contains(k.0));
                if k.0 == client {
                    assert(!pre.groups.dom_spec().contains((client, k.1)));
                }
            };
            // No owner of `client` remains, so every pin's session is kept (P5).
            reveal(pins_visible_wf);
            assert forall|k: Key, d: int|
                self.cache.map_view().dom().contains(k) && 0 <= d < self.cache.map_view()[k].device@.len()
            implies device_pins_visible(self.owners.map_view(), sm, #[trigger] self.cache.map_view()[k].device@[d])
            by {
                let copy = self.cache.map_view()[k].device@[d];
                assert(device_pins_visible(self.owners.map_view(), pre.sessions.map_view(), copy));
                assert forall|o: (ClientId, OwnerId)| #[trigger] owner_pins(self.owners.map_view(), o, copy.0)
                    implies spec_visible_client(sm, copy.1, o.0)
                by {
                    if o.0 == client {
                        assert(!pre.owners.dom_spec().contains((client, o.1)));
                    }
                    assert(spec_visible_client(pre.sessions.map_view(), copy.1, o.0));
                };
            };
            // A load fill is a worker copy and `client` has none, so every task with a load fill
            // keeps its session.
            assert forall|t: (QueueId, RequestId), j: int|
                pre.copies.map_view().dom().contains(t) && 0 <= j < pre.copies.map_view()[t]@.len()
                    && is_load_fill(#[trigger] pre.copies.map_view()[t]@[j])
                    && pre.sessions.map_view().dom().contains(t.0.0)
                implies sm.dom().contains(t.0.0) && sm[t.0.0] == pre.sessions.map_view()[t.0.0]
            by {
                reveal(fills_visible_wf);
                if t.0.0 == client {
                    assert(is_worker_copy(pre.copies.map_view()[t]@[j]));
                }
            };
            lemma_fills_visible_sessions(self.copies.map_view(), self.cache.map_view(), pre.sessions.map_view(), sm);
            // Every `imported_sources` entry for `client` was cleared before `sessions_remove`.
            reveal(imported_sources_wf);
            assert forall|i: int| 0 <= i < self.imported_sources.keys_spec().len() implies
                imported_entry_wf(
                    #[trigger] self.imported_sources.keys_spec()[i],
                    self.imported_sources.vals_spec()[i],
                    self.blocks@,
                    self.owners.map_view(),
                    sm,
                )
            by {
                self.imported_sources.lemma_map_view_at(i);
                let ik = pre.imported_sources.keys_spec()[i];
                let bid = pre.imported_sources.vals_spec()[i];
                assert(imported_entry_wf(ik, bid, self.blocks@, self.owners.map_view(), pre.sessions.map_view()));
                assert(pre.imported_sources.dom_spec().contains(ik));
                assert(ik.client != client);
                assert(pre.sessions.map_view().dom().contains(ik.client));
            };
            assert forall|k: (ClientId, OwnerId)| #[trigger] self.owners.map_view().dom().contains(k)
                implies sm.dom().contains(k.0)
            by {
                assert(pre.sessions.map_view().dom().contains(k.0));
                if k.0 == client {
                    assert(!pre.owners.dom_spec().contains((client, k.1)));
                }
            };
            assert forall|task: (QueueId, RequestId), ci: int|
                self.copies.map_view().dom().contains(task)
                    && 0 <= ci < (#[trigger] self.copies.map_view()[task])@.len()
                    && is_worker_copy((#[trigger] self.copies.map_view()[task]@[ci]))
            implies sm.dom().contains(task.0.0)
            by {
                assert(pre.sessions.map_view().dom().contains(task.0.0));
                if task.0.0 == client {
                    assert(!is_worker_copy(pre.copies.map_view()[task]@[ci]));
                }
            };
            assert(sessions_meta_wf(
                self.sessions.map_view(),
                self.trial.map_view(),
                self.groups.map_view(),
                self.owners.map_view(),
                self.copies.map_view(),
                self.imports.dom_spec(),
                self.ghost_closing@,
            ));
        }
    }

    pub(crate) fn trial_find(&self, epoch: u64) -> (res: Option<usize>)
        requires
            self.trial.wf(),
        ensures
            match res {
                Some(idx) => idx < self.trial.keys_spec().len() && self.trial.keys_spec()[idx as int] == epoch,
                None => !self.trial.dom_spec().contains(epoch),
            },
    {
        self.trial.find(&epoch)
    }

    /// A class of a session (R1).
    pub(crate) fn class(&self, client: ClientId, class: u8) -> Result<&Class, Cause>
        requires
            self.classes.wf(),
    {
        let idx = match self.classes_find(client) {
            Some(i) => i,
            None => return Err(Cause::Class),
        };
        let classes = &self.classes.val_at(idx).0;
        if (class as usize) < classes.len() {
            Ok(&classes[class as usize])
        } else {
            Err(Cause::Class)
        }
    }

    /// The representation the blocks session `client` writes for class `class` hold
    /// ([`Block::encoding`]): the class's content and layout digests, zero for a class the
    /// session does not state.
    pub(crate) fn representation(&self, client: ClientId, class: u8) -> Encoding
        requires
            self.classes.wf(),
    {
        match self.class(client, class) {
            Ok(found) => (found.tensors, found.encoding),
            Err(_) => ([0u8; 32], [0u8; 32]),
        }
    }

    /// Whether a copy made by `maker`, an epoch on trial or none, may be used
    /// by the session (R8).
    pub(crate) fn visible(&self, maker: Option<u64>, client: ClientId) -> (res: bool)
        requires
            self.sessions.wf(),
        ensures
            res <==> spec_visible_client(self.sessions.map_view(), maker, client),
    {
        match maker {
            None => true,
            Some(m) => match self.sessions.find(&client) {
                Some(idx) => {
                    proof {
                        self.sessions.lemma_map_view_at(idx as int);
                    }
                    *self.sessions.val_at(idx) == m
                }
                None => false,
            },
        }
    }

    /// The visibility of a copy that the session's epoch makes: its own while
    /// it is on trial.
    pub(crate) fn made_by(&self, client: ClientId) -> (res: Option<u64>)
        requires
            self.sessions.wf(),
            self.trial.wf(),
        ensures
            res == spec_made_by_client(self.sessions.map_view(), self.trial.map_view(), client),
    {
        let sidx = self.sessions.find(&client)?;
        proof {
            self.sessions.lemma_map_view_at(sidx as int);
        }
        let epoch = *self.sessions.val_at(sidx);
        match self.trial.find(&epoch) {
            Some(tidx) => {
                proof {
                    self.trial.lemma_map_view_at(tidx as int);
                }
                if !*self.trial.val_at(tidx) {
                    None
                } else {
                    Some(epoch)
                }
            }
            None => Some(epoch),
        }
    }

    /// Spec form of [`Self::memory`].
    pub(crate) open spec fn memory_spec(&self, client: ClientId, group: GroupId) -> Memories {
        if self.groups.dom_spec().contains((client, group)) {
            Memories::one_spec(self.groups.map_view()[(client, group)].memory)
        } else {
            Memories::NONE
        }
    }

    /// A group's device memory.
    pub(crate) fn memory(&self, client: ClientId, group: GroupId) -> (res: Memories)
        requires
            self.groups.wf(),
        ensures
            res == self.memory_spec(client, group),
            self.groups.dom_spec().contains((client, group))
                && memories_indices_wf(self.groups.vals_spec(), self.regions@)
                ==> res.0 != 0,
    {
        match self.groups_find(client, group) {
            Some(idx) => {
                proof {
                    self.groups.lemma_map_view_at(idx as int);
                }
                Memories::one(self.groups.val_at(idx).memory)
            }
            None => Memories::NONE,
        }
    }

    /// Spec form of [`Self::lies_in`].
    pub(crate) open spec fn lies_in_spec(&self, region: u8, own: Memories) -> Memories {
        if (region as int) < self.regions@.len() {
            match self.regions@[region as int].memory_spec() {
                Some(m) => Memories::one_spec(m),
                None => own,
            }
        } else {
            own
        }
    }

    /// The memory in which a block's run in `region` lies, for a group whose
    /// memory is `own`.
    pub(crate) fn lies_in(&self, region: u8, own: Memories) -> (res: Memories)
        ensures
            res == self.lies_in_spec(region, own),
            own.0 != 0 && memories_indices_wf(self.groups.vals_spec(), self.regions@)
                ==> res.0 != 0,
    {
        if (region as usize) < self.regions.len() {
            match self.regions[region as usize].memory() {
                Some(m) => Memories::one(m),
                None => own,
            }
        } else {
            own
        }
    }

    /// The memories in which runs in `regions` lie, for a group whose
    /// memory is `own`.
    pub(crate) fn spread(&self, regions: &[u8], own: Memories) -> Memories {
        let mut all = Memories::NONE;
        let mut i: usize = 0;
        while i < regions.len()
            invariant
                0 <= i <= regions@.len(),
            decreases regions@.len() - i,
        {
            all = all.union(self.lies_in(regions[i], own));
            i = i + 1;
        }
        all
    }

    /// The host parts a group copies a class with.
    pub(crate) fn parts(&self, client: ClientId, group: GroupId, class: u8) -> Memories
        requires
            self.groups.wf(),
    {
        match self.groups_find(client, group) {
            Some(idx) => {
                let parts = &self.groups.val_at(idx).parts;
                if (class as usize) < parts.len() {
                    parts[class as usize]
                } else {
                    Memories::NONE
                }
            }
            None => Memories::NONE,
        }
    }

    /// The host parts `written` as a copy's response names them (`Completion::Copy::parts`): a
    /// bit for each host part the group copies the class with, in the order of their hosts'
    /// names and then their part indices, set where `written` holds it.
    pub(crate) fn stated_parts(
        &self,
        client: ClientId,
        group: GroupId,
        class: u8,
        written: Memories,
    ) -> u64
        requires
            self.groups.wf(),
    {
        let mut parts = self.parts(client, group, class).to_vec();
        // Insertion-sort `parts` by `self.memories[part]`.
        let n = parts.len();
        let mut i: usize = 1;
        while i < n
            invariant
                parts@.len() == n,
                1 <= i <= n || n == 0,
            decreases if n > i { n - i } else { 0 },
        {
            let mut j = i;
            while j > 0
                invariant
                    parts@.len() == n,
                    0 <= j <= i < n,
                decreases j,
            {
                let a = parts[j] as usize;
                let b = parts[j - 1] as usize;
                let lt = if a < self.memories.len() && b < self.memories.len() {
                    util::memory_desc_lt(&self.memories[a], &self.memories[b])
                } else {
                    a < b
                };
                if lt {
                    let prev = parts[j - 1];
                    let cur = parts[j];
                    parts.set(j - 1, cur);
                    parts.set(j, prev);
                    j = j - 1;
                } else {
                    break;
                }
            }
            i = i + 1;
        }
        let mut mask: u64 = 0;
        let mut k: usize = 0;
        while k < parts.len() && k < 64
            invariant
                0 <= k <= parts@.len(),
            decreases parts@.len() - k,
        {
            if written.meets(Memories::one(parts[k])) {
                mask = mask | (1u64 << (k as u64));
            }
            k = k + 1;
        }
        mask
    }

    /// R11: whether a group's owners may load or restore a host copy: it
    /// holds every host part the group copies the class with.
    pub(crate) fn loadable(
        &self,
        client: ClientId,
        group: GroupId,
        class: u8,
        host_id: BlockId,
    ) -> bool
        requires
            self.groups.wf(),
    {
        self.block_valid(host_id)
            .holds(self.parts(client, group, class))
    }

    /// The primary writable device region of a group for a class (the single arena in single-arena
    /// mode, or `arena_rw` at index 0 in dual-arena `[arena_rw, arena_ro]` mode).
    pub(crate) fn region(&self, client: ClientId, group: GroupId, class: u8) -> (res: Result<u8, Cause>)
        requires
            self.groups.wf(),
        ensures
            res.is_ok() ==> self.groups.dom_spec().contains((client, group)),
    {
        let gidx = match self.groups_find(client, group) {
            Some(i) => i,
            None => return Err(Cause::Group),
        };
        proof {
            self.groups.lemma_map_view_at(gidx as int);
        }
        let regs = &self.groups.val_at(gidx).regions;
        if (class as usize) < regs.len()
            && (regs[class as usize].len() == 1 || regs[class as usize].len() == 2)
        {
            Ok(regs[class as usize][0])
        } else {
            Err(Cause::Class)
        }
    }

    /// The immutable read-only device region (`arena_ro`, index 1) of a group for a class when
    /// opened in dual-arena mode (`[arena_rw, arena_ro]`), or `None` in single-arena mode.
    pub fn immutable_region(
        &self,
        client: ClientId,
        group: GroupId,
        class: u8,
    ) -> (res: Option<u8>)
        requires
            self.inv(),
    {
        let gidx = match self.groups_find(client, group) {
            Some(i) => i,
            None => return None,
        };
        let regs = &self.groups.val_at(gidx).regions;
        if (class as usize) < regs.len() && regs[class as usize].len() == 2 {
            Some(regs[class as usize][1])
        } else {
            None
        }
    }

    /// R1: every stamp names a group of the request's session.
    pub(crate) fn stamped(&self, client: ClientId, after: &Stamps) -> Result<(), Cause>
        requires
            self.groups.wf(),
    {
        let mut i: usize = 0;
        while i < after.len()
            invariant
                self.groups.wf(),
                0 <= i <= after@.len(),
            decreases after@.len() - i,
        {
            if self.groups_find(client, after[i].0).is_none() {
                return Err(Cause::Group);
            }
            i = i + 1;
        }
        Ok(())
    }


}

} // verus!
